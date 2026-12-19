//! The failed steps the election's thread counts: each step, release or write of a told term
//! that returned an error, by whether this replica held the lease, and each late renewal.

use super::*;
use crate::{
    service::controller::{
        decision_slots::DecideStats,
        metrics::{LoadTotals, Metrics},
        readiness::State,
    },
    store::StoreStats,
};

/// How a scripted lease answers one write.
#[derive(Clone, Copy)]
enum Answer {
    Lands,
    Fails,
    /// Lands twice the renew deadline after it began.
    LandsLate,
}

/// A lease that answers its writes by `script`, one a step, and stops the loop behind the last.
struct Scripted {
    lease: MemoryLease,
    script: VecDeque<Answer>,
    late: Duration,
    stop: mpsc::Sender<Word>,
    /// Of each write that failed: whether its record is a release, and the record's term.
    unwritten: Arc<Mutex<Vec<(bool, u64)>>>,
}

impl LeaseBackend for Scripted {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        let answer = self.script.pop_front().expect("a write past the script");
        if self.script.is_empty() {
            self.stop.send(Word::Stop).expect("the loop runs");
        }
        match answer {
            Answer::Lands => self.lease.write(expected, record),
            Answer::LandsLate => {
                thread::sleep(self.late);
                self.lease.write(expected, record)
            }
            Answer::Fails => {
                let unwritten = (record.is_released(), record.term);
                self.unwritten.lock().push(unwritten);
                Err(ElectError::Io {
                    place: self.place(),
                    source: std::io::Error::other("the store is away"),
                })
            }
        }
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

/// What one run of the loop counts over a lease that follows `script`.
fn counted(script: &[Answer]) -> Arc<StepFailures> {
    counted_behind(MemoryLease::new(), script, Vec::new()).0
}

/// [`counted`] over a `lease` that holds a record, with `ahead` queued before the first step.
/// The second value is what the [`Scripted`] lease kept of each write that failed.
fn counted_behind(
    lease: MemoryLease,
    script: &[Answer],
    ahead: Vec<Word>,
) -> (Arc<StepFailures>, Vec<(bool, u64)>) {
    let settings = ElectionSettings {
        duration: Duration::from_millis(90),
        renew_period: Duration::from_millis(10),
        renew_deadline: Duration::from_millis(30),
    };
    let (stop, words) = mpsc::channel();
    for word in ahead {
        stop.send(word).expect("the loop's channel");
    }
    let unwritten = Arc::default();
    let lease = Scripted {
        lease,
        script: script.iter().copied().collect(),
        late: settings.renew_deadline * 2,
        stop,
        unwritten: Arc::clone(&unwritten),
    };
    let mut elector = Elector::new(Box::new(lease), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let (standing, _) = watch::channel(ElectionObservation::default());
    let failed = Arc::new(StepFailures::default());
    let store = Arc::new(MemoryStore::new());
    run_loop(&mut elector, &store, &standing, &words, &failed);
    let unwritten = unwritten.lock().clone();
    (failed, unwritten)
}

#[test]
fn each_failed_step_of_a_streak_counts_by_whether_this_replica_held_the_lease() {
    use Answer::{Fails, Lands, LandsLate};

    // The counts: renewals that failed, renewals that landed late, looks and takes that failed.
    assert_eq!(counted(&[Fails, Fails, Fails]).read(), [0, 0, 3]);
    assert_eq!(counted(&[Lands, Fails, Fails]).read(), [2, 0, 0]);
    assert_eq!(counted(&[Lands, LandsLate]).read(), [0, 1, 0]);
    assert_eq!(counted(&[Lands, LandsLate, LandsLate]).read(), [0, 2, 0]);
}

/// The release fails at the word and lands at the next step, in a renewal's place.
#[test]
fn a_release_that_fails_on_a_word_counts_as_the_holders() {
    use Answer::{Fails, Lands};

    let told = vec![Word::StepDown(None)];
    let (failed, unwritten) = counted_behind(MemoryLease::new(), &[Lands, Fails, Lands], told);
    assert_eq!(unwritten, [(true, 1)], "the release of term 1 fails");
    assert_eq!(failed.read(), [1, 0, 0]);
}

/// The lease stands released for a minute under a term below the one said, so this replica
/// takes nothing: its one write raises the release's term. A stop waits behind the word, so a
/// run that writes no term ends there too.
#[test]
fn a_term_a_word_says_that_fails_to_be_written_counts_as_a_take() {
    let mut lease = MemoryLease::new();
    let released = LeaseRecord {
        term: 5,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let told = vec![Word::StepDown(Some(9)), Word::Stop];
    let (failed, unwritten) = counted_behind(lease, &[Answer::Fails], told);
    assert_eq!(unwritten, [(true, 9)], "the release raised to term 9 fails");
    assert_eq!(failed.read(), [0, 0, 1]);
}

/// The stop's first two releases fail and its third lands. No renewal fails here, so the
/// count is the releases' alone.
#[test]
fn each_release_that_fails_at_the_stop_counts_as_the_holders() {
    let identity = "a@127.0.0.1:1";
    let lease = FailsReleases {
        lease: MemoryLease::new(),
        failing: 2,
        stalled: Duration::ZERO,
        releases: Arc::default(),
    };
    let elector =
        Elector::new(Box::new(lease), identity, brisk()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || stood.borrow().holder == identity);
    let failed = running.failed_steps();
    running.stop();
    ended(running);
    assert_eq!(failed.read()[0], 2);
}

#[test]
fn a_scrape_tells_the_failed_steps_of_the_election_it_is_bound_to() {
    let metrics = Metrics::new();
    let scraped = || {
        let scrape = metrics.render(
            || State::Follower,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        ["renew", "renew_late", "take"].map(|kind| {
            let series =
                format!("smg_grand_central_election_step_failures_total{{kind=\"{kind}\"}} ");
            let line = scrape.lines().find(|line| line.starts_with(&series))?;
            line.rsplit(' ').next()?.parse::<u64>().ok()
        })
    };
    assert_eq!(scraped(), [Some(0); 3], "before the election runs");
    metrics.election(counted(&[Answer::Lands, Answer::Fails]));
    assert_eq!(scraped(), [Some(1), Some(0), Some(0)]);
}
