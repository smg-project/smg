//! How long one thread holds the relay's lock at a time, on however busy a machine.

use std::{path::PathBuf, sync::atomic::AtomicUsize, thread};

use tokio::{
    runtime::{Builder, Handle, Runtime},
    sync::oneshot,
    task::{spawn_blocking, JoinHandle},
};

use super::*;

/// Of the 50 ms that are too long, 5 for a kernel that tells a thread's time late.
const LONG: Duration = Duration::from_millis(45);

struct OsThread(PathBuf);

impl OsThread {
    fn current() -> Self {
        let thread = std::fs::read_link("/proc/thread-self").expect("this thread");
        Self(PathBuf::from("/proc").join(thread))
    }

    fn waits(&self) -> bool {
        let stat = std::fs::read_to_string(self.0.join("stat"));
        stat.is_ok_and(|stat| tells_of_a_wait(&stat))
    }

    fn ran(&self) -> Duration {
        let times = std::fs::read_to_string(self.0.join("schedstat")).expect("a live thread");
        let ran = times.split(' ').next().and_then(|ns| ns.parse().ok());
        Duration::from_nanos(ran.expect("nanoseconds"))
    }
}

/// Whether a thread waits for anything but a CPU: a lock, a timer, another thread, a disk.
fn tells_of_a_wait(stat: &str) -> bool {
    let state = stat.rsplit_once(") ").map(|(_, state)| state);
    state.is_some_and(|state| !state.starts_with('R'))
}

fn waits(thread: &OnceLock<OsThread>) -> bool {
    thread.get().is_some_and(OsThread::waits)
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
    slots_left: AtomicUsize,
    most_slots: AtomicUsize,
    all_slots: AtomicUsize,
    over: AtomicBool,
}

impl Takers {
    fn take_turns(&self, me: usize, shared: &RelayCore, slots: usize) {
        self.threads[me].get_or_init(OsThread::current);
        while !self.over.load(Ordering::SeqCst) {
            let guard = shared.global();
            self.turns.fetch_add(1, Ordering::SeqCst);
            let left = guard.state.slots_uncopied();
            let before = self.slots_left.swap(left, Ordering::SeqCst);
            let copied = if left > before { slots } else { before }.saturating_sub(left);
            self.most_slots.fetch_max(copied, Ordering::SeqCst);
            self.all_slots.fetch_add(copied, Ordering::SeqCst);
            while !self.others_wait(me) {
                if self.over.load(Ordering::SeqCst) {
                    return;
                }
                thread::sleep(Duration::from_micros(100));
            }
            if self.over.load(Ordering::SeqCst) {
                return;
            }
            let ran = self.holder.get().map_or(Duration::ZERO, OsThread::ran);
            self.ran.store(ran.as_nanos() as u64, Ordering::SeqCst);
            self.turns.fetch_add(1, Ordering::SeqCst);
            MutexGuard::unlock_fair(guard);
        }
    }

    fn others_wait(&self, me: usize) -> bool {
        let mut others = (0..self.threads.len()).filter(|&taker| taker != me);
        others.all(|taker| waits(&self.threads[taker]))
    }

    fn held_since(&self, turn: u64) -> bool {
        turn > 0
            && turn.is_multiple_of(2)
            && self.threads.iter().all(waits)
            && self.turns.load(Ordering::SeqCst) == turn
    }
}

/// The longest hold. Each look at a waiting holder adds the time since the last look, capped so a
/// machine that stalls between two looks makes no hold long.
#[derive(Default)]
struct Watch {
    turn: u64,
    waited: Duration,
    longest: Duration,
}

impl Watch {
    fn look(&mut self, turn: u64, ran: Duration, waits: bool, since: Duration) {
        if turn != self.turn {
            (self.turn, self.waited) = (turn, Duration::ZERO);
        } else if waits {
            self.waited += since.min(Duration::from_millis(4));
        }
        self.longest = self.longest.max(ran + self.waited);
    }
}

#[derive(Debug)]
struct Holds {
    longest: Duration,
    most_slots: usize,
    all_slots: usize,
}

/// Runs `work`, and what it leaves to the runtime's one blocking thread, on that thread, and
/// measures its holds of the relay's lock, in which it copies `slots`: how long it ran and waited
/// in one, not how long it had no CPU.
async fn holds_of<T: Send + 'static>(
    shared: &Arc<RelayCore>,
    slots: usize,
    work: impl FnOnce() -> T + Send + 'static,
) -> (Holds, T) {
    let takers = Arc::new(Takers::default());
    let threads = [0, 1, 2].map(|me| {
        let (takers, shared) = (Arc::clone(&takers), Arc::clone(shared));
        thread::spawn(move || takers.take_turns(me, &shared, slots))
    });
    let begun = Arc::clone(&takers);
    let work = spawn_blocking(move || {
        begun.holder.get_or_init(OsThread::current);
        while begun.turns.load(Ordering::SeqCst) == 0 {
            thread::sleep(Duration::from_micros(100));
        }
        work()
    });
    let mut rest: Option<JoinHandle<()>> = None;
    let mut watch = Watch::default();
    let mut looked = Instant::now();
    while !rest.as_ref().is_some_and(JoinHandle::is_finished) {
        if rest.is_none() && work.is_finished() {
            rest = Some(spawn_blocking(|| ()));
        }
        thread::sleep(Duration::from_millis(1));
        let since = looked.elapsed();
        looked = Instant::now();
        let turn = takers.turns.load(Ordering::SeqCst);
        let Some(holder) = takers.holder.get() else {
            continue;
        };
        if takers.held_since(turn) {
            let (waits, ran) = (holder.waits(), holder.ran());
            let ran_before = Duration::from_nanos(takers.ran.load(Ordering::SeqCst));
            if takers.held_since(turn) {
                watch.look(turn, ran.saturating_sub(ran_before), waits, since);
            }
        }
    }
    takers.over.store(true, Ordering::SeqCst);
    for thread in threads {
        thread.join().expect("a taker");
    }
    let holds = Holds {
        longest: watch.longest,
        most_slots: takers.most_slots.load(Ordering::SeqCst),
        all_slots: takers.all_slots.load(Ordering::SeqCst),
    };
    (holds, work.await.expect("the work"))
}

fn one_blocking_thread() -> Runtime {
    let mut runtime = Builder::new_multi_thread();
    runtime.worker_threads(2).max_blocking_threads(1);
    runtime.enable_all().build().expect("a runtime")
}

/// While a snapshot is asked for, built and first read, the relay's other takers (a publisher task,
/// a joining subscribe call) get its lock after at most 16,384 slots, and after no long hold. The
/// slots are a number of this test's own, so that a larger `SNAPSHOT_COPY_STEP` fails: whoever
/// raises it on purpose changes both. Two builds of three must do.
#[test]
fn a_snapshot_copy_holds_the_relay_lock_one_step_at_a_time() {
    const RANKS: usize = 4;
    const SLOTS: usize = 1_048_576;
    one_blocking_thread().block_on(async {
        let lab = start_rank_lab(RANKS as i32, 50).await;
        let mut batches = ranked_batches(RANKS as i32, (SLOTS / RANKS / 64) as u64, 64);
        // Without most of the history, whose encoding would take most of the test.
        for batch in batches.by_ref().take(SLOTS / 64 - RANKS) {
            lab.relay.shared.global().state.apply(&batch);
        }
        lab.relay.preload(batches);
        let mut bad = Vec::new();
        for build in 1..=3 {
            let relay = Arc::clone(&lab.relay);
            let (holds, first) = holds_of(&lab.relay.shared, SLOTS, move || {
                let mut stream = relay.subscribe(common::SubscribeKvEventsRequest::default())?;
                // Behind the build, which waits for the same thread.
                Ok::<_, Status>(spawn_blocking(move || {
                    Handle::current().block_on(read(&mut stream))
                }))
            })
            .await;
            let first = first.expect("a snapshot").await.expect("its first chunk");
            assert_eq!(first.snapshot.map(|marker| marker.index), Some(0));
            assert_eq!(lab.relay.counts().snapshots_built, build);
            assert_eq!(holds.all_slots, SLOTS, "copied in holds that a taker saw");
            if holds.most_slots > 16_384 || holds.longest >= LONG {
                bad.push(holds);
            }
        }
        assert!(bad.len() < 2, "{bad:?}");
    });
}

#[test]
fn a_look_tells_a_wait_from_a_run_and_whose_the_lock_is() {
    for (state, tells) in [("R", false), ("S", true), ("D", true)] {
        assert_eq!(tells_of_a_wait(&format!("7 (a) b) {state} 1")), tells);
    }
    let mut parked = Vec::new();
    let mut asleep = || {
        let (tell, told) = oneshot::channel();
        parked.push(thread::spawn(move || {
            tell.send(OsThread::current()).ok();
            thread::park();
        }));
        let thread = OnceLock::from(told.blocking_recv().expect("a thread"));
        while !waits(&thread) {
            thread::yield_now();
        }
        thread
    };
    let takers = |threads, turns| Takers {
        threads,
        turns: AtomicU64::new(turns),
        ..Takers::default()
    };
    assert!(!takers([asleep(), asleep(), asleep()], 0).held_since(0));
    assert!(takers([asleep(), asleep(), asleep()], 2).held_since(2));
    assert!(!takers([asleep(), asleep(), asleep()], 3).held_since(3));
    assert!(!takers([asleep(), asleep(), asleep()], 4).held_since(2));
    let woken = takers([asleep(), asleep(), OnceLock::from(OsThread::current())], 2);
    assert!(!woken.held_since(2));
    assert_eq!([0, 2].map(|me| woken.others_wait(me)), [false, true]);
    for handle in parked {
        handle.thread().unpark();
        handle.join().expect("parked");
    }

    let mut watch = Watch::default();
    for turn in [2, 4] {
        watch.look(
            turn,
            Duration::from_millis(20),
            true,
            Duration::from_secs(10),
        );
        watch.look(
            turn,
            Duration::from_millis(20),
            true,
            Duration::from_secs(10),
        );
        (0..26).for_each(|_| {
            watch.look(
                turn,
                Duration::from_millis(20),
                true,
                Duration::from_millis(1),
            );
        });
        watch.look(
            turn,
            Duration::from_millis(20),
            false,
            Duration::from_millis(1),
        );
    }
    assert_eq!(watch.longest, Duration::from_millis(50));
}

/// On holds that are known. A busy machine leaves few looks at one, so the long ones grow from try
/// to try.
#[test]
fn a_hold_of_the_relay_lock_is_as_long_as_its_holder_ran_and_waited() {
    type Work = fn(u64);
    fn run(ms: u64) {
        let me = OsThread::current();
        let end = me.ran() + Duration::from_millis(ms);
        while me.ran() < end {}
    }
    fn wait(ms: u64) {
        thread::sleep(Duration::from_millis(ms));
    }
    let works: [(Work, Work, bool); 4] = [
        (|n| run(60 * n), |_| (), true),
        (|n| wait(60 * n), |_| (), true),
        (|n| (0..60 * n).for_each(|_| wait(1)), |_| (), true),
        (|_| (run(8), wait(24)).0, |_| (run(60), wait(60)).0, false),
    ];
    one_blocking_thread().block_on(async {
        let lab = start_rank_lab(1, 50).await;
        lab.relay.preload(ranked_batches(1, 3, 64));
        let shared = &lab.relay.shared;
        for (held, free, long) in works {
            let mut tries = Vec::new();
            for longer in (0..9).map(|power| 1 << power) {
                let core = Arc::clone(shared);
                let (holds, ()) = holds_of(shared, 0, move || {
                    for _ in 0..2 {
                        let guard = core.global();
                        held(longer);
                        MutexGuard::unlock_fair(guard);
                        free(longer);
                    }
                })
                .await;
                tries.push(holds.longest);
                if (holds.longest >= LONG) == long {
                    break;
                }
            }
            let told = tries
                .last()
                .is_some_and(|longest| (*longest >= LONG) == long);
            assert!(told, "long: {long}, {tries:?}");
        }
        for first in [1, 2] {
            let core = Arc::clone(shared);
            let (holds, ()) = holds_of(shared, 192, move || {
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
    });
}
