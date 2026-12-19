use std::{
    collections::VecDeque,
    io::Write,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tokio::sync::watch;

use super::{
    elector, give_up, identity, publish_end, run_loop, split_identity, start, start_term,
    ElectionConfig, ElectionNotifier, ElectionObservation, LeaseError, LeasePlace, Pace, Running,
    StepFailures, Word, TERMS_FROM,
};
use crate::{
    service::{
        controller::replication::tests::journaled_from,
        elector::{
            ConditionalWriteOutcome, ElectError, ElectionSettings, Elector, Fence, LeaseBackend,
            LeaseRecord, MemoryLease, Take, TickOutcome, TERM_CEILING,
        },
    },
    store::{MemoryStore, Position},
};

mod followed_term;
mod lease_place;
mod log_lines;
mod named_successor;
mod slow_store;
mod standing;
mod start_term;
mod step_failures;
mod stop;
mod take_step;
mod takeovers;
mod unproven_list;
mod word_to_leave;

/// No listener thread runs here. Each query drains all pending words in order, even those it skips.
pub(in crate::service::controller) struct Said {
    /// Keep the sender alive because the notifier holds only a weak reference.
    _words: Arc<mpsc::Sender<Word>>,
    heard: mpsc::Receiver<Word>,
}

impl Said {
    pub(in crate::service::controller) fn door() -> (ElectionNotifier, Self) {
        Self::with_clock(None)
    }

    pub(in crate::service::controller) fn with_clock(
        floor_clock: Option<Pace>,
    ) -> (ElectionNotifier, Self) {
        let (words, heard) = mpsc::channel();
        let words = Arc::new(words);
        let door = ElectionNotifier {
            words: Arc::downgrade(&words),
            floor_clock,
        };
        let said = Self {
            _words: words,
            heard,
        };
        (door, said)
    }

    pub(in crate::service::controller) fn terms(&self) -> Vec<u64> {
        self.heard
            .try_iter()
            .filter_map(|word| match word {
                Word::StepDown(above) => above,
                Word::HandOver(..) | Word::Named(..) | Word::Stop => None,
            })
            .collect()
    }

    /// Whether each named successor was this replica.
    pub(in crate::service::controller) fn names(&self) -> Vec<bool> {
        self.heard
            .try_iter()
            .filter_map(|word| match word {
                Word::Named(own, ..) => Some(own),
                Word::StepDown(_) | Word::HandOver(..) | Word::Stop => None,
            })
            .collect()
    }

    /// For each named successor, return the same flag as `names` with its term and take.
    pub(in crate::service::controller) fn named(&self) -> Vec<(bool, u64, Take)> {
        self.heard
            .try_iter()
            .filter_map(|word| match word {
                Word::Named(own, under, take) => Some((own, under, take)),
                Word::StepDown(_) | Word::HandOver(..) | Word::Stop => None,
            })
            .collect()
    }

    /// Each hand-over's term and whether the sender requested an answer.
    pub(in crate::service::controller) fn hand_overs(&self) -> Vec<(u64, bool)> {
        self.heard
            .try_iter()
            .filter_map(|word| match word {
                Word::HandOver(under, told) => Some((under, told.is_some())),
                Word::StepDown(_) | Word::Named(..) | Word::Stop => None,
            })
            .collect()
    }
}

/// Runs the loop through its normal cleanup for cases that call it directly.
fn run(
    mut elector: Elector,
    store: &Arc<MemoryStore>,
    standing: &watch::Sender<ElectionObservation>,
    words: &mpsc::Receiver<Word>,
) {
    let failed = StepFailures::default();
    let seen = run_loop(&mut elector, store, standing, words, &failed);
    give_up(&mut elector, &failed);
    publish_end(&elector, standing, seen);
}

/// Read each fence at its own instant. A single timestamp can make a hand-over look
/// like two leaders because the taker's stamp falls after that timestamp. An open second
/// fence bracketed by the same open term on the first would establish overlap.
fn wait_for(what: &str, fences: [&Fence; 2], met: impl Fn() -> bool) {
    let started = Instant::now();
    loop {
        let before = fences[0].leader_term(Instant::now());
        let between = fences[1].leader_term(Instant::now());
        let after = fences[0].leader_term(Instant::now());
        assert!(
            before.is_none() || between.is_none() || before != after,
            "two open fences while waiting for {what}"
        );
        if met() {
            return;
        }
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "{what} did not happen in 20 s"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

/// Polls until `met`, bounded.
pub(in crate::service::controller) fn until(what: &str, mut met: impl FnMut() -> bool) {
    let started = Instant::now();
    while !met() {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "{what} did not happen in 20 s"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

/// Waits, bounded, for an election thread to signal that it is gone.
pub(in crate::service::controller) fn ended(running: Running) {
    let mut end = running.end.expect("the end was not seen yet");
    let started = Instant::now();
    while end.try_recv().is_err() {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the election thread did not signal its end in 20 s"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

const TRIES: u32 = 3;

struct Late(String);

/// Unwind as `Late` without running the panic hook so `unheld` can report the failure.
macro_rules! bound {
    ($met:expr, $($said:tt)+) => {
        if !$met {
            let said = format!("{}:{}: {}", file!(), line!(), format_args!($($said)+));
            std::panic::resume_unwind(Box::new(Late(said)));
        }
    };
}
// Expose the macro to earlier child modules through `use super::*`.
use bound;

/// Estimate host delays by the longest excess over a 5 ms sleep beside the test.
struct Witness {
    end: mpsc::Sender<()>,
    naps: thread::JoinHandle<Duration>,
}

impl Witness {
    fn start() -> Self {
        let (end, ended) = mpsc::channel();
        // Start timing before spawning so consecutive intervals cover thread startup too.
        let mut began = Instant::now();
        let naps = thread::spawn(move || {
            let nap = Duration::from_millis(5);
            let mut longest = Duration::ZERO;
            loop {
                let over = ended.recv_timeout(nap) != Err(mpsc::RecvTimeoutError::Timeout);
                let woke = Instant::now();
                // Count the last interval even if the test ends before the witness wakes.
                longest = longest.max(woke.duration_since(began).saturating_sub(nap));
                if over {
                    return longest;
                }
                began = woke;
            }
        });
        Self { end, naps }
    }

    fn held(self) -> Duration {
        drop(self.end);
        self.naps.join().expect("the witness returns")
    }
}

/// Retry only a failed `bound!` when the witness saw a delay of at least half the
/// test's timing margin (`room`). A delay never excuses a failure on the last try.
fn unheld(name: &str, room: Duration, case: fn()) {
    for tried in 1..=TRIES {
        let witness = Witness::start();
        let failed = std::panic::catch_unwind(case);
        let held = witness.held();
        let Err(failure) = failed else {
            return;
        };
        let late = match failure.downcast::<Late>() {
            Ok(late) => late,
            Err(failure) => std::panic::resume_unwind(failure),
        };
        assert!(held >= room / 2 && tried < TRIES, "{}", late.0);
        writeln!(
            std::io::stdout(),
            "{name}: made again in this run: the host held the test {held:?}: {}",
            late.0
        )
        .expect("the test's output");
    }
}

/// A lease whose first `failing` releases fail, the first of them after
/// `stalled`; every release is stamped as its write begins.
struct FailsReleases {
    lease: MemoryLease,
    failing: u32,
    stalled: Duration,
    releases: Arc<Mutex<Vec<Instant>>>,
}

impl LeaseBackend for FailsReleases {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if !record.holder.is_empty() {
            return self.lease.write(expected, record);
        }
        self.releases.lock().push(Instant::now());
        if self.failing == 0 {
            return self.lease.write(expected, record);
        }
        self.failing -= 1;
        thread::sleep(std::mem::take(&mut self.stalled));
        Err(ElectError::Io {
            place: self.place(),
            source: std::io::Error::other("the store is away"),
        })
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[derive(Clone)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Each look publishes once, so observing `count` changes covers at least that many looks.
fn looks(stood: &mut watch::Receiver<ElectionObservation>, count: u32) {
    stood.borrow_and_update();
    let mut seen = 0;
    until("the looks", || {
        if stood.has_changed().expect("the loop runs") {
            stood.borrow_and_update();
            seen += 1;
        }
        seen >= count
    });
}

/// A store whose log followed `term` before any take.
fn followed(term: u64) -> Arc<MemoryStore> {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    log.restart(Position { seq: 9, term })
        .expect("a place the log takes");
    store
}

const RETAKES: &str = "alone over its lease, tries again at its next step";

fn lines_with(text: &str, what: &str) -> usize {
    text.lines().filter(|line| line.contains(what)).count()
}

/// Test identities must omit ` above=`. A step-down line without that field yields
/// `None`. If present, the last ` above=` must be followed immediately by digits.
fn left_under(text: &str) -> Vec<Option<u64>> {
    text.lines()
        .filter(|line| line.contains("stepped down"))
        .map(|line| {
            let (_, said) = line.rsplit_once(" above=")?;
            let digits = said.split(|at: char| !at.is_ascii_digit()).next()?;
            Some(digits.parse().expect("a number behind the line's `above`"))
        })
        .collect()
}

struct WritesSlowly {
    lease: MemoryLease,
    takes: Duration,
    slow: Arc<AtomicBool>,
    began: Arc<Mutex<Vec<Instant>>>,
}

impl LeaseBackend for WritesSlowly {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.began.lock().push(Instant::now());
        if self.slow.load(Ordering::SeqCst) {
            thread::sleep(self.takes);
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

/// The loop reports each take's term to its store.
/// Keep a second dispatch registered so a thread without a subscriber cannot disable
/// logging for the loop by reaching a callsite first.
struct Looping {
    lines: Logged,
    stop: mpsc::Sender<Word>,
    thread: thread::JoinHandle<()>,
    _beside: tracing::Dispatch,
}

fn looping(elector: Elector, standing: watch::Sender<ElectionObservation>) -> Looping {
    looping_over(elector, Arc::new(MemoryStore::new()), standing)
}

fn looping_over(
    elector: Elector,
    store: Arc<MemoryStore>,
    standing: watch::Sender<ElectionObservation>,
) -> Looping {
    looping_behind(elector, store, standing, Vec::new())
}

fn looping_behind(
    elector: Elector,
    store: Arc<MemoryStore>,
    standing: watch::Sender<ElectionObservation>,
    ahead: Vec<Word>,
) -> Looping {
    looping_on(elector, store, standing, ahead, false)
}

/// Queue `ahead` before starting the thread so the clock cannot decide which step sees each word.
/// Closing the channel models dropping the handle with no notifier holding the sender.
/// Use `Looping::ended` for a closed channel, since the retained sender reaches nobody.
fn looping_on(
    elector: Elector,
    store: Arc<MemoryStore>,
    standing: watch::Sender<ElectionObservation>,
    ahead: Vec<Word>,
    closed: bool,
) -> Looping {
    let lines = Logged(Arc::new(Mutex::new(Vec::new())));
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let (stop, stopped) = mpsc::channel();
    for word in ahead {
        stop.send(word)
            .expect("the channel's other end stands here");
    }
    let stop = if closed {
        drop(stop);
        mpsc::channel().0
    } else {
        stop
    };
    let thread = thread::spawn(move || {
        tracing::subscriber::with_default(subscriber, || {
            run(elector, &store, &standing, &stopped);
        });
    });
    Looping {
        lines,
        stop,
        thread,
        _beside: beside,
    }
}

impl Looping {
    fn said(&self, words: &str) -> bool {
        String::from_utf8_lossy(&self.lines.0.lock()).contains(words)
    }

    fn count(&self, words: &str) -> usize {
        lines_with(&String::from_utf8_lossy(&self.lines.0.lock()), words)
    }

    /// Wait for a queued stop or channel closure without sending another word.
    fn ended(self) -> String {
        until("the loop's end at its stop or its channel's end", || {
            self.thread.is_finished()
        });
        self.thread.join().expect("the loop ends");
        String::from_utf8(self.lines.0.lock().clone()).expect("the lines are text")
    }

    /// Return the full log alongside the count for failure messages.
    fn stopped_with(self, words: &str) -> (usize, String) {
        self.stop.send(Word::Stop).expect("the loop runs");
        until("the loop's end after its stop", || {
            self.thread.is_finished()
        });
        self.thread.join().expect("the loop ends");
        let text = String::from_utf8(self.lines.0.lock().clone()).expect("the lines are text");
        (lines_with(&text, words), text)
    }
}

/// Simulate deletion of a lease file or object. Count successful candidate writes.
#[derive(Clone, Default)]
struct Losable {
    lease: MemoryLease,
    landed: Arc<AtomicU32>,
    ahead: Arc<Mutex<VecDeque<Ahead>>>,
    fails: Arc<AtomicBool>,
}

/// Simulate a rival's actions in order. The front action waits for a matching call.
enum Ahead {
    /// Before a read, `Some` replaces the record and `None` leaves it alone.
    Read(Option<LeaseRecord>),
    /// Before a write: a record stored, so the write comes back moved.
    Write(LeaseRecord),
}

impl Losable {
    fn lose(&self) {
        self.lease.lose();
    }

    /// A renewal can race the conditional write, so retry the read and write together.
    fn put(&self, record: &LeaseRecord) {
        let mut lease = self.lease.clone();
        until("a record stored over the one there", || {
            let stored = lease.read().expect("a read");
            lease.write(stored.as_ref(), record).expect("a write") == ConditionalWriteOutcome::Done
        });
    }

    fn put_before_the_next_looks(&self, records: impl IntoIterator<Item = LeaseRecord>) {
        self.ahead(records.into_iter().map(|record| Ahead::Read(Some(record))));
    }

    fn ahead(&self, steps: impl IntoIterator<Item = Ahead>) {
        self.ahead.lock().extend(steps);
    }

    /// While enabled, unscripted writes fail without storing. An `Ahead::Write` still
    /// gets the lease's answer after the rival writes.
    fn fail_writes(&self, fail: bool) {
        self.fails.store(fail, Ordering::SeqCst);
    }

    fn landed(&self) -> u32 {
        self.landed.load(Ordering::SeqCst)
    }
}

impl LeaseBackend for Losable {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        let next = {
            let mut ahead = self.ahead.lock();
            match ahead.front() {
                Some(Ahead::Read(_)) => ahead.pop_front(),
                _ => None,
            }
        };
        if let Some(Ahead::Read(Some(record))) = next {
            self.put(&record);
        }
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let next = {
            let mut ahead = self.ahead.lock();
            match ahead.front() {
                Some(Ahead::Write(_)) => ahead.pop_front(),
                _ => None,
            }
        };
        if let Some(Ahead::Write(rival)) = next {
            self.put(&rival);
        } else if self.fails.load(Ordering::SeqCst) {
            return Err(ElectError::Io {
                place: self.place(),
                source: std::io::Error::other("the store is away"),
            });
        }
        let written = self.lease.write(expected, record)?;
        if written == ConditionalWriteOutcome::Done {
            self.landed.fetch_add(1, Ordering::SeqCst);
        }
        Ok(written)
    }

    fn place(&self) -> String {
        "a store that can lose its record".to_owned()
    }
}

/// One fifth of the default duration and deadline, with a short renewal period.
fn brisk() -> ElectionSettings {
    ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    }
}

/// The minute between renewals exceeds the test waits, isolating steps triggered by words.
fn unhurried() -> ElectionSettings {
    ElectionSettings {
        duration: Duration::from_secs(180),
        renew_period: Duration::from_secs(60),
        renew_deadline: Duration::from_secs(120),
    }
}
