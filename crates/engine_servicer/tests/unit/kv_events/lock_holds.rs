//! How long one thread holds the relay's lock at a time, on however busy a machine.

use std::{
    io::ErrorKind, mem::ManuallyDrop, ops::Deref, path::PathBuf, sync::atomic::AtomicUsize, thread,
};

use tokio::{
    runtime::{Builder, Handle, Runtime},
    sync::oneshot,
    task::{spawn_blocking, JoinHandle},
};

use super::*;

/// Of the 50 ms that are too long, 5 for a kernel that tells a thread's time late.
const LONG: Duration = Duration::from_millis(45);
/// Wall-clock limit for one snapshot build through its first chunk.
const BUILD_DEADLINE: Duration = Duration::from_secs(60);
const ESRCH: i32 = 3;

struct OsThread(PathBuf);

impl OsThread {
    fn current() -> Self {
        let thread = std::fs::read_link("/proc/thread-self").expect("this thread");
        Self(PathBuf::from("/proc").join(thread))
    }

    fn stat_waits(&self) -> std::io::Result<bool> {
        let stat = std::fs::read_to_string(self.0.join("stat"))?;
        Ok(tells_of_a_wait(&stat))
    }

    fn waits_checked(&self, cancelled: &AtomicBool) -> Result<bool, String> {
        match self.stat_waits() {
            Ok(waits) => Ok(waits),
            Err(err) if thread_ended(&err, cancelled) => Ok(false),
            Err(err) => Err(format!("{}: {err}", self.0.join("stat").display())),
        }
    }

    fn status_vol(&self, cancelled: &AtomicBool) -> Result<(bool, u64), String> {
        let path = self.0.join("status");
        let status = match std::fs::read_to_string(&path) {
            Ok(status) => status,
            Err(err) if thread_ended(&err, cancelled) => return Ok((false, 0)),
            Err(err) => return Err(format!("{}: {err}", path.display())),
        };
        let field = |name| status.lines().find_map(|line| line.strip_prefix(name));
        let state = field("State:").expect("State in /proc/<tid>/status").trim();
        let vol = field("voluntary_ctxt_switches:")
            .expect("voluntary_ctxt_switches in /proc/<tid>/status")
            .trim()
            .parse()
            .expect("voluntary_ctxt_switches count");
        Ok((!state.starts_with('R'), vol))
    }

    /// Running time on CPU (field 1) and run-queue delay off CPU (field 2).
    fn sched(&self) -> [Duration; 2] {
        let times = std::fs::read_to_string(self.0.join("schedstat"))
            .expect("/proc/<tid>/schedstat unreadable (needs CONFIG_SCHED_INFO)");
        let mut fields = times.split_whitespace().map(|ns| {
            let ns: u64 = ns.parse().expect("schedstat nanoseconds");
            Duration::from_nanos(ns)
        });
        [
            fields.next().expect("schedstat run time"),
            fields.next().expect("schedstat run-queue delay"),
        ]
    }
}

fn thread_ended(err: &std::io::Error, cancelled: &AtomicBool) -> bool {
    cancelled.load(Ordering::SeqCst)
        && (err.kind() == ErrorKind::NotFound || err.raw_os_error() == Some(ESRCH))
}

/// Whether a thread waits for anything but a CPU: a lock, a timer, another thread, a disk.
fn tells_of_a_wait(stat: &str) -> bool {
    let state = stat.rsplit_once(") ").map(|(_, state)| state);
    state.is_some_and(|state| !state.starts_with('R'))
}

struct CancelOnExit<'a>(&'a AtomicBool);

impl Drop for CancelOnExit<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy)]
struct Handoff {
    turn: u64,
    at: Instant,
    ran: Duration,
    vol: u64,
}

/// Three takers pass the relay's lock on, each only once the others wait for it. So one of them is
/// next in the queue whenever the holder lets go, even after an unfair release, which takes one
/// out of the queue: no hold goes unseen.
#[derive(Default)]
struct Takers {
    holder: OnceLock<OsThread>,
    threads: [OnceLock<OsThread>; 3],
    /// Odd while a taker has the lock.
    turns: AtomicU64,
    /// How many nanoseconds the holder had run when a taker last let go.
    ran: AtomicU64,
    handoff: parking_lot::Mutex<Option<Handoff>>,
    watch: parking_lot::Mutex<Watch>,
    slots_left: AtomicUsize,
    most_slots: AtomicUsize,
    all_slots: AtomicUsize,
    over: AtomicBool,
}

impl Takers {
    fn take_turns(&self, me: usize, shared: &RelayCore, slots: usize, deadline: Instant) {
        let _cancel = CancelOnExit(&self.over);
        let mine = self.threads[me].get_or_init(OsThread::current);
        while !self.over.load(Ordering::SeqCst) {
            let my_queued_before = mine.sched()[1];
            let Some(guard) = shared.global.0.try_lock_until(deadline) else {
                return;
            };
            let reclaimed_at = Instant::now();
            let ended_turn = self.turns.fetch_add(1, Ordering::SeqCst);
            let left = guard.state.slots_uncopied();
            let before = self.slots_left.swap(left, Ordering::SeqCst);
            let copied = if left > before { slots } else { before }.saturating_sub(left);
            self.most_slots.fetch_max(copied, Ordering::SeqCst);
            self.all_slots.fetch_add(copied, Ordering::SeqCst);
            if self.over.load(Ordering::SeqCst) {
                return;
            }
            if let Some(prev) = self.handoff.lock().take() {
                if prev.turn == ended_turn {
                    if let Some(holder) = self.holder.get() {
                        let my_queued = mine.sched()[1].saturating_sub(my_queued_before);
                        let net_wall = reclaimed_at
                            .saturating_duration_since(prev.at)
                            .saturating_sub(my_queued);
                        let ran_delta = holder.sched()[0].saturating_sub(prev.ran);
                        let (waiting_now, vol_now) = holder
                            .status_vol(&self.over)
                            .unwrap_or_else(|err| panic!("{err}"));
                        let in_hold_vol = vol_now
                            .saturating_sub(prev.vol)
                            .saturating_sub(u64::from(waiting_now));
                        self.watch.lock().finish_hold(
                            ended_turn,
                            prev.at,
                            reclaimed_at,
                            net_wall,
                            ran_delta,
                            in_hold_vol,
                        );
                    }
                }
            }
            while !self.others_wait(me).unwrap_or_else(|err| panic!("{err}")) {
                if self.over.load(Ordering::SeqCst) || Instant::now() >= deadline {
                    return;
                }
                thread::sleep(Duration::from_micros(100));
            }
            if self.over.load(Ordering::SeqCst) || Instant::now() >= deadline {
                return;
            }
            let (ran, vol) = match self.holder.get() {
                Some(holder) => (
                    holder.sched()[0],
                    holder
                        .status_vol(&self.over)
                        .unwrap_or_else(|err| panic!("{err}"))
                        .1,
                ),
                None => (Duration::ZERO, 0),
            };
            self.ran.store(ran.as_nanos() as u64, Ordering::SeqCst);
            let next_turn = self.turns.fetch_add(1, Ordering::SeqCst) + 1;
            *self.handoff.lock() = Some(Handoff {
                turn: next_turn,
                at: Instant::now(),
                ran,
                vol,
            });
            MutexGuard::unlock_fair(guard);
        }
    }

    fn thread_waits(&self, slot: &OnceLock<OsThread>) -> Result<bool, String> {
        let Some(thread) = slot.get() else {
            return Ok(false);
        };
        thread.waits_checked(&self.over)
    }

    fn others_wait(&self, me: usize) -> Result<bool, String> {
        for taker in (0..self.threads.len()).filter(|&taker| taker != me) {
            if !self.thread_waits(&self.threads[taker])? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn held_since(&self, turn: u64) -> Result<bool, String> {
        if turn == 0 || !turn.is_multiple_of(2) {
            return Ok(false);
        }
        for slot in &self.threads {
            if !self.thread_waits(slot)? {
                return Ok(false);
            }
        }
        Ok(self.turns.load(Ordering::SeqCst) == turn)
    }
}

/// The longest hold. Each accepted look subtracts CPU run time and run-queue delay from elapsed
/// wall time between accepted samples before capping wait at 4 ms, and each hold is checked for
/// observation gaps that could hide a long hold.
#[derive(Default)]
struct Watch {
    turn: u64,
    turn_looks: usize,
    turn_first_at: Option<Instant>,
    turn_last_at: Option<Instant>,
    turn_missed: Duration,
    turn_longest: Duration,
    last_ran: Duration,
    last_queued: Duration,
    waited: Duration,
    longest: Duration,
    unobserved: usize,
}

impl Watch {
    fn look(&mut self, turn: u64, at: Instant, ran: Duration, queued: Duration, waits: bool) {
        if turn == self.turn {
            let since = self
                .turn_last_at
                .map_or(Duration::ZERO, |prev| at.saturating_duration_since(prev));
            let active =
                ran.saturating_sub(self.last_ran) + queued.saturating_sub(self.last_queued);
            self.turn_looks += 1;
            self.turn_missed += since.saturating_sub(Duration::from_millis(4));
            self.turn_last_at = Some(at);
            self.last_ran = ran;
            self.last_queued = queued;
            if waits {
                let step_waited = since.saturating_sub(active);
                self.waited += step_waited.min(Duration::from_millis(4));
            }
        } else {
            self.turn = turn;
            self.turn_looks = 1;
            self.turn_first_at = Some(at);
            self.turn_last_at = Some(at);
            self.turn_missed = Duration::ZERO;
            self.turn_longest = Duration::ZERO;
            self.last_ran = ran;
            self.last_queued = queued;
            self.waited = Duration::ZERO;
        }
        let hold = ran + self.waited;
        self.turn_longest = self.turn_longest.max(hold);
        self.longest = self.longest.max(hold);
    }

    fn finish_hold(
        &mut self,
        turn: u64,
        handed_at: Instant,
        reclaimed_at: Instant,
        net_wall: Duration,
        ran_delta: Duration,
        vol_delta: u64,
    ) {
        if net_wall < LONG || (ran_delta < LONG && vol_delta == 0) {
            return;
        }
        let tight = self.turn == turn
            && self.turn_looks > 0
            && self
                .turn_first_at
                .zip(self.turn_last_at)
                .is_some_and(|(first, last)| {
                    let head = first.saturating_duration_since(handed_at);
                    let tail = reclaimed_at.saturating_duration_since(last);
                    self.turn_longest + head + self.turn_missed + tail < LONG
                });
        let seen_long = self.turn == turn && self.turn_longest >= LONG;
        if !tight && !seen_long {
            self.unobserved += 1;
        }
    }
}

#[derive(Debug)]
struct Holds {
    longest: Duration,
    unobserved: usize,
    most_slots: usize,
    all_slots: usize,
}

impl Holds {
    fn observed(&self) -> bool {
        self.unobserved == 0
    }
}

/// Runs `work` and any follow-up queued on the runtime's one blocking thread, measuring holds of
/// the relay's lock up to `deadline`. Returns `Err` if `deadline` expires before the work finishes.
async fn try_holds_of<T: Send + 'static>(
    shared: &Arc<RelayCore>,
    slots: usize,
    deadline: Instant,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<(Holds, T), &'static str> {
    let me = OsThread::current();
    let _ = me
        .stat_waits()
        .unwrap_or_else(|err| panic!("{}: {err}", me.0.join("stat").display()));
    let _ = me.sched();
    let takers = Arc::new(Takers::default());
    let threads = [0, 1, 2].map(|me| {
        let (takers, shared) = (Arc::clone(&takers), Arc::clone(shared));
        thread::spawn(move || takers.take_turns(me, &shared, slots, deadline))
    });
    let begun = Arc::clone(&takers);
    let mut work = Some(spawn_blocking(move || {
        begun.holder.get_or_init(OsThread::current);
        while begun.turns.load(Ordering::SeqCst) == 0 {
            if begun.over.load(Ordering::SeqCst) || Instant::now() >= deadline {
                return None;
            }
            thread::sleep(Duration::from_micros(100));
        }
        Some(work())
    }));
    let mut rest: Option<JoinHandle<()>> = None;
    let mut outcome = None;
    let mut timed_out = false;
    let mut probe_err: Option<String> = None;
    while !takers.over.load(Ordering::SeqCst) && !rest.as_ref().is_some_and(JoinHandle::is_finished)
    {
        if Instant::now() >= deadline {
            timed_out = true;
            break;
        }
        if work.as_ref().is_some_and(JoinHandle::is_finished) {
            outcome = Some(work.take().expect("work").await);
            if outcome.as_ref().is_some_and(Result::is_err) {
                break;
            }
            rest = Some(spawn_blocking(|| ()));
        }
        thread::sleep(Duration::from_millis(1));
        let turn = takers.turns.load(Ordering::SeqCst);
        let Some(holder) = takers.holder.get() else {
            continue;
        };
        let held = match takers.held_since(turn) {
            Ok(held) => held,
            Err(err) => {
                probe_err = Some(err);
                break;
            }
        };
        if held {
            let waits = match holder.waits_checked(&takers.over) {
                Ok(waits) => waits,
                Err(err) => {
                    probe_err = Some(err);
                    break;
                }
            };
            let at = Instant::now();
            let [ran, queued] = holder.sched();
            let ran_before = Duration::from_nanos(takers.ran.load(Ordering::SeqCst));
            match takers.held_since(turn) {
                Ok(true) => takers.watch.lock().look(
                    turn,
                    at,
                    ran.saturating_sub(ran_before),
                    queued,
                    waits,
                ),
                Ok(false) => {}
                Err(err) => {
                    probe_err = Some(err);
                    break;
                }
            }
        }
    }
    let cancelled = takers.over.swap(true, Ordering::SeqCst);
    for thread in threads {
        thread.join().expect("a taker");
    }
    if let Some(err) = probe_err {
        drop(outcome);
        panic!("stat probe failed: {err}");
    }
    if timed_out || Instant::now() >= deadline && cancelled {
        drop(outcome);
        return Err("work exceeded deadline");
    }
    assert!(!cancelled, "a taker exited before the work finished");
    let value = outcome
        .expect("work finished")
        .expect("the work")
        .expect("work started");
    let watch = takers.watch.lock();
    let holds = Holds {
        longest: watch.longest,
        unobserved: watch.unobserved,
        most_slots: takers.most_slots.load(Ordering::SeqCst),
        all_slots: takers.all_slots.load(Ordering::SeqCst),
    };
    Ok((holds, value))
}

async fn holds_of<T: Send + 'static>(
    shared: &Arc<RelayCore>,
    slots: usize,
    deadline: Instant,
    work: impl FnOnce() -> T + Send + 'static,
) -> (Holds, T) {
    try_holds_of(shared, slots, deadline, work)
        .await
        .expect("work finished before deadline")
}

/// Drops the runtime without blocking on a stuck blocking task if a test fails or times out.
struct TestRuntime(Option<Runtime>);

impl Deref for TestRuntime {
    type Target = Runtime;

    fn deref(&self) -> &Runtime {
        self.0.as_ref().expect("live runtime")
    }
}

impl Drop for TestRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

fn one_blocking_thread() -> TestRuntime {
    let mut runtime = Builder::new_multi_thread();
    runtime.worker_threads(2).max_blocking_threads(1);
    TestRuntime(Some(runtime.enable_all().build().expect("a runtime")))
}

/// While a snapshot is asked for, built and first read, the relay's other takers (a publisher task,
/// a joining subscribe call) get its lock after at most 16,384 slots, and after no long hold. The
/// slots are a number of this test's own, so that a larger `SNAPSHOT_COPY_STEP` fails: whoever
/// raises it on purpose changes both. Two observed builds of three must do.
#[test]
fn a_snapshot_copy_holds_the_relay_lock_one_step_at_a_time() {
    const RANKS: usize = 4;
    const SLOTS: usize = 1_048_576;
    const MAX_ATTEMPTS: u64 = 6;
    one_blocking_thread().block_on(async {
        let lab = ManuallyDrop::new(start_rank_lab(RANKS as i32, 50).await);
        let mut batches = ranked_batches(RANKS as i32, (SLOTS / RANKS / 64) as u64, 64);
        // Without most of the history, whose encoding would take most of the test.
        for batch in batches.by_ref().take(SLOTS / 64 - RANKS) {
            lab.relay.shared.global().state.apply(&batch);
        }
        lab.relay.preload(batches);
        let (mut good, mut bad, mut unseen) = (0usize, Vec::new(), Vec::new());
        for build in 1..=MAX_ATTEMPTS {
            let deadline = Instant::now() + BUILD_DEADLINE;
            let relay = Arc::clone(&lab.relay);
            let (mut holds, stream) = holds_of(&lab.relay.shared, SLOTS, deadline, move || {
                relay.subscribe(common::SubscribeKvEventsRequest::default())
            })
            .await;
            let mut stream = stream.expect("a snapshot");
            let (read_holds, first) = holds_of(&lab.relay.shared, 0, deadline, move || {
                let left = deadline.saturating_duration_since(Instant::now());
                Handle::current().block_on(async move {
                    timeout(left, stream.next())
                        .await
                        .expect("first chunk in time")
                        .expect("stream open")
                        .expect("a batch")
                })
            })
            .await;
            holds.longest = holds.longest.max(read_holds.longest);
            holds.unobserved += read_holds.unobserved;
            assert_eq!(first.snapshot.map(|marker| marker.index), Some(0));
            assert_eq!(lab.relay.counts().snapshots_built, build);
            assert_eq!(holds.all_slots, SLOTS, "copied in holds that a taker saw");
            if holds.most_slots > 16_384 || holds.longest >= LONG {
                bad.push(holds);
            } else if holds.observed() {
                good += 1;
            } else {
                unseen.push(holds);
            }
            if bad.len() >= 2 || good + bad.len() >= 3 {
                break;
            }
        }
        assert!(
            good >= 2 && bad.len() < 2,
            "good: {good}, bad: {bad:?}, unobserved: {unseen:?}"
        );
        drop(ManuallyDrop::into_inner(lab));
    });
}

#[test]
fn a_look_tells_a_wait_from_a_run_and_whose_the_lock_is() {
    for (state, tells) in [("R", false), ("S", true), ("D", true)] {
        assert_eq!(tells_of_a_wait(&format!("7 (a) b) {state} 1")), tells);
    }
    let active = AtomicBool::new(false);
    let stopped = AtomicBool::new(true);
    let missing = OsThread(PathBuf::from("/proc/self/task/0"));
    let err = missing.waits_checked(&active).unwrap_err();
    assert!(err.contains("/proc/self/task/0/stat"), "{err}");
    assert_eq!(missing.waits_checked(&stopped), Ok(false));
    let bad_dir = OsThread(PathBuf::from("/dev/null"));
    let err = bad_dir.waits_checked(&stopped).unwrap_err();
    assert!(err.contains("/dev/null/stat"), "{err}");

    let mut parked = Vec::new();
    let mut asleep = || {
        let (tell, told) = oneshot::channel();
        let handle = thread::spawn(move || {
            tell.send(OsThread::current()).ok();
            thread::park();
        });
        let thread = told.blocking_recv().expect("parked helper sent tid");
        let ready_by = Instant::now() + Duration::from_secs(5);
        while !thread.stat_waits().expect("parked helper /proc/<tid>/stat") {
            assert!(!handle.is_finished(), "parked helper exited early");
            assert!(Instant::now() < ready_by, "parked helper never waited");
            thread::yield_now();
        }
        parked.push(handle);
        OnceLock::from(thread)
    };
    let takers = |threads, turns| Takers {
        threads,
        turns: AtomicU64::new(turns),
        ..Takers::default()
    };
    assert_eq!(
        takers([asleep(), asleep(), asleep()], 0).held_since(0),
        Ok(false)
    );
    assert_eq!(
        takers([asleep(), asleep(), asleep()], 2).held_since(2),
        Ok(true)
    );
    assert_eq!(
        takers([asleep(), asleep(), asleep()], 3).held_since(3),
        Ok(false)
    );
    assert_eq!(
        takers([asleep(), asleep(), asleep()], 4).held_since(2),
        Ok(false)
    );
    let broken = takers([asleep(), asleep(), OnceLock::from(missing)], 2);
    assert!(broken.held_since(2).is_err());
    let woken = takers([asleep(), asleep(), OnceLock::from(OsThread::current())], 2);
    assert_eq!(woken.held_since(2), Ok(false));
    assert_eq!(
        [0, 2].map(|me| woken.others_wait(me)),
        [Ok(false), Ok(true)]
    );
    for handle in parked {
        handle.thread().unpark();
        handle.join().expect("parked");
    }

    let base = Instant::now();
    // Timestamp aligns with the first accepted sample, not an earlier pre-delay read.
    let mut aligned = Watch::default();
    aligned.look(
        2,
        base + Duration::from_millis(42),
        Duration::from_millis(42),
        Duration::ZERO,
        true,
    );
    aligned.look(
        2,
        base + Duration::from_millis(43),
        Duration::from_millis(42),
        Duration::ZERO,
        true,
    );
    assert_eq!(aligned.longest, Duration::from_millis(43));

    // Turn reset, 4 ms stall cap, and subtracting both CPU run time and run-queue delay.
    let mut watch = Watch::default();
    for turn in [2, 4] {
        let mut at = base;
        watch.look(turn, at, Duration::ZERO, Duration::ZERO, true);
        at += Duration::from_secs(10);
        watch.look(turn, at, Duration::ZERO, Duration::ZERO, true);
        for step in 1..=12 {
            at += Duration::from_millis(4);
            watch.look(
                turn,
                at,
                Duration::from_millis(step),
                Duration::from_millis(step * 2),
                true,
            );
        }
        at += Duration::from_millis(4);
        watch.look(
            turn,
            at,
            Duration::from_millis(12),
            Duration::from_millis(24),
            false,
        );
    }
    assert_eq!(watch.longest, Duration::from_millis(28));

    // Per-hold observation: short or throttled pure-CPU holds pass; hidden sleeps/burns fail.
    let mut obs = Watch::default();
    obs.finish_hold(
        2,
        base,
        base + Duration::from_millis(20),
        Duration::from_millis(20),
        Duration::ZERO,
        1,
    );
    obs.finish_hold(
        4,
        base,
        base + Duration::from_millis(60),
        Duration::from_millis(60),
        Duration::from_millis(5),
        0,
    );
    assert_eq!(obs.unobserved, 0);
    obs.finish_hold(
        6,
        base,
        base + Duration::from_millis(60),
        Duration::from_millis(60),
        Duration::ZERO,
        1,
    );
    assert_eq!(obs.unobserved, 1);
    obs.finish_hold(
        8,
        base,
        base + Duration::from_millis(60),
        Duration::from_millis(60),
        Duration::from_millis(60),
        0,
    );
    assert_eq!(obs.unobserved, 2);
    obs.look(
        10,
        base + Duration::from_millis(30),
        Duration::from_millis(5),
        Duration::ZERO,
        true,
    );
    obs.finish_hold(
        10,
        base,
        base + Duration::from_millis(60),
        Duration::from_millis(60),
        Duration::from_millis(5),
        1,
    );
    assert_eq!(obs.unobserved, 3);

    // Real three-taker panic inside take_turns cancels surviving takers well before BUILD_DEADLINE.
    let bad_holder = OsThread(PathBuf::from("/proc/self/task/0"));
    let failing = Arc::new(Takers {
        holder: OnceLock::from(bad_holder),
        ..Takers::default()
    });
    let shared = Arc::new(RelayCore::new(1, 1, 1024));
    let started = Instant::now();
    let handles = [0, 1, 2].map(|me| {
        let (takers, shared) = (Arc::clone(&failing), Arc::clone(&shared));
        thread::spawn(move || takers.take_turns(me, &shared, 0, started + BUILD_DEADLINE))
    });
    let results = handles.map(thread::JoinHandle::join);
    assert!(
        results.iter().any(Result::is_err),
        "expected a taker to panic on unreadable schedstat"
    );
    assert!(failing.over.load(Ordering::SeqCst));
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "peers must stop on cancellation, not wait for the 60 s deadline"
    );
    assert!(shared.global.0.try_lock().is_some(), "lock released");
}

/// On holds that are known. A busy machine leaves few looks at one, so the long ones grow from try
/// to try.
#[test]
fn a_hold_of_the_relay_lock_is_as_long_as_its_holder_ran_and_waited() {
    type Work = fn(u64, Instant);
    fn run(ms: u64, stop_at: Instant) {
        let me = OsThread::current();
        let end = me.sched()[0] + Duration::from_millis(ms);
        while me.sched()[0] < end && Instant::now() < stop_at {}
    }
    fn spin(ms: u64, stop_at: Instant) {
        let end = (Instant::now() + Duration::from_millis(ms)).min(stop_at);
        while Instant::now() < end {}
    }
    fn wait(ms: u64, _stop_at: Instant) {
        thread::sleep(Duration::from_millis(ms));
    }
    let works: [(Work, Work, bool); 6] = [
        (|n, stop| run(60 * n, stop), |_, _| (), true),
        (|n, stop| wait(60 * n, stop), |_, _| (), true),
        (
            |n, stop| (0..60 * n).for_each(|_| wait(1, stop)),
            |_, _| (),
            true,
        ),
        (
            |n, stop| (0..10 * n).for_each(|_| (run(4, stop), wait(4, stop)).0),
            |_, _| (),
            true,
        ),
        (
            |_, stop| (0..3).for_each(|_| (spin(1, stop), wait(1, stop)).0),
            |_, _| (),
            false,
        ),
        (
            |_, stop| (spin(2, stop), wait(4, stop)).0,
            |_, stop| (run(60, stop), wait(110, stop)).0,
            false,
        ),
    ];
    let shared = Arc::new(RelayCore::new(1, 50, 64 << 20));
    for batch in ranked_batches(1, 3, 64) {
        shared.global().state.apply(&batch);
    }
    one_blocking_thread().block_on(async {
        for (held, free, long) in works {
            let mut tries = Vec::new();
            for longer in (0..9).map(|power| 1 << power) {
                let core = Arc::clone(&shared);
                let deadline = Instant::now() + BUILD_DEADLINE;
                let (holds, ()) = holds_of(&shared, 0, deadline, move || {
                    for _ in 0..2 {
                        let guard = core.global();
                        held(longer, deadline);
                        MutexGuard::unlock_fair(guard);
                        free(longer, deadline);
                    }
                })
                .await;
                let matched = (holds.longest >= LONG) == long && (long || holds.observed());
                tries.push((holds.longest, holds.unobserved));
                if matched {
                    break;
                }
                if !long {
                    thread::sleep(Duration::from_millis(13));
                }
            }
            let told = tries.last().is_some_and(|&(longest, unseen)| {
                (longest >= LONG) == long && (long || unseen == 0)
            });
            assert!(told, "long: {long}, {tries:?}");
        }
        for first in [1, 2] {
            let core = Arc::clone(&shared);
            let deadline = Instant::now() + BUILD_DEADLINE;
            let (holds, ()) = holds_of(&shared, 192, deadline, move || {
                let (mut copy, mut slots, mut done) = (None, first, false);
                while !done {
                    let mut guard = core.global();
                    let copy = copy.get_or_insert_with(|| guard.state.begin_snapshot());
                    done = guard.state.copy_snapshot(copy, slots).0;
                    slots = 1;
                    MutexGuard::unlock_fair(guard);
                }
            })
            .await;
            assert_eq!((holds.most_slots, holds.all_slots), (first, 192));
        }

        let lone = Takers::default();
        lone.take_turns(0, &shared, 0, Instant::now() + Duration::from_millis(20));
        assert!(lone.over.load(Ordering::SeqCst));
        drop(shared.global());
    });

    let (release, stuck) = oneshot::channel::<()>();
    let locked = Arc::new(AtomicBool::new(false));
    let core = Arc::new(RelayCore::new(1, 1, 1024));
    let (held, mark) = (Arc::clone(&core), Arc::clone(&locked));
    let runtime = one_blocking_thread();
    let stalled = runtime.block_on(try_holds_of(
        &core,
        0,
        Instant::now() + Duration::from_millis(300),
        move || {
            let _guard = held.global();
            mark.store(true, Ordering::SeqCst);
            let _ = stuck.blocking_recv();
        },
    ));
    assert!(stalled.is_err());
    assert!(
        locked.load(Ordering::SeqCst),
        "stalled closure acquired lock"
    );
    assert!(
        core.global.0.try_lock().is_none(),
        "stalled closure still holds lock after takers joined"
    );
    drop(runtime);
    assert!(
        core.global.0.try_lock().is_none(),
        "stalled closure still holds lock after runtime shutdown"
    );
    let _ = release.send(());
}
