//! The stream waits for the hand-over answer before naming a successor. Even on write failure,
//! the loop tries to answer only after the release attempt returns. A name cannot grant a lease.

use tokio::sync::oneshot;

use super::*;
use crate::service::elector::FileLease;

const LEADER: &str = "a@127.0.0.1:1";
const NAMED: &str = "b@127.0.0.1:2";
const OTHER: &str = "c@127.0.0.1:3";
const THIRD: &str = "d@127.0.0.1:4";

const PERIOD: Duration = Duration::from_millis(400);

fn timed() -> ElectionSettings {
    ElectionSettings {
        duration: PERIOD * 4,
        renew_period: PERIOD,
        renew_deadline: PERIOD * 2,
    }
}

/// Allow slack for a step two periods after last seeing the take held. To skip the wait,
/// the first matching release read must finish within one renew deadline of that sight.
fn roomy() -> ElectionSettings {
    ElectionSettings {
        duration: PERIOD * 6,
        renew_period: PERIOD,
        renew_deadline: PERIOD * 4,
    }
}

/// With no lease record, this take waits one renew deadline from the later of the step time
/// and the write's return. Run two deadlines ahead so a plain release at `at` owes no wait.
/// The standby sees only the lease record.
struct Leads {
    elector: Elector,
    at: Instant,
}

impl Leads {
    fn take(&self) -> Take {
        self.elector
            .fence()
            .take_under(1, self.at)
            .expect("the take leads")
    }

    fn releases(&mut self) {
        let released = self.elector.step_down(None, self.at);
        assert!(released.expect("the release"));
    }

    /// Request the half-period wait before releasing. Standbys with a binding name can skip
    /// that wait on a matching release. A candidate without the name waits from first sight.
    fn leaves_for_a_successor(&mut self) {
        assert!(self.elector.names_a_successor(), "its take owes nothing");
        self.releases();
    }
}

/// With no wait on this term 1 release, the next take can lead immediately under term 2.
fn left_once(lease: &MemoryLease) {
    let released = LeaseRecord {
        holder: String::new(),
        term: 1,
        acquired_at_micros: 1,
        renewed_at_micros: 1,
        duration_ms: 0,
        ..LeaseRecord::default()
    };
    let written = lease.clone().write(None, &released).expect("a write");
    assert_eq!(written, ConditionalWriteOutcome::Done);
}

fn leader(lease: Box<dyn LeaseBackend>, settings: ElectionSettings) -> Leads {
    let at = Instant::now() + settings.renew_deadline * 2;
    let mut elector = Elector::new(lease, LEADER, settings).expect("the settings are in order");
    elector.lead_at(at);
    Leads { elector, at }
}

struct Standby {
    fence: Arc<Fence>,
    stood: watch::Receiver<ElectionObservation>,
    running: Running,
}

impl Standby {
    fn leads(&self) -> bool {
        self.fence.leader_term(Instant::now()) == Some(2)
    }

    fn stop(self) {
        self.running.stop();
        ended(self.running);
    }
}

fn standby(lease: Box<dyn LeaseBackend>, identity: &str, settings: ElectionSettings) -> Standby {
    let elector = Elector::new(lease, identity, settings).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the standby follows the leader", || {
        stood.borrow().holder == LEADER
    });
    Standby {
        fence,
        stood,
        running,
    }
}

#[test]
fn a_hand_over_is_answered_behind_the_releases_write() {
    let takes = Duration::from_millis(300);
    let (lease, began) = (MemoryLease::new(), Arc::new(Mutex::new(Vec::new())));
    left_once(&lease);
    let slow = Arc::new(AtomicBool::new(false));
    let store = WritesSlowly {
        lease: lease.clone(),
        takes,
        slow: Arc::clone(&slow),
        began: Arc::clone(&began),
    };
    let elector =
        Elector::new(Box::new(store), LEADER, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || stood.borrow().holder == LEADER);
    slow.store(true, Ordering::SeqCst);
    let (left, mut answer) = oneshot::channel();
    running.door().hand_over_told(2, left);
    until("the answer", || answer.try_recv().is_ok());
    let writes = began.lock().clone();
    assert_eq!(writes.len(), 2, "{writes:?}");
    assert!(
        writes[1].elapsed() >= takes,
        "answered {:?} into a write that takes {takes:?}",
        writes[1].elapsed()
    );
    let stored = lease.clone().read().expect("a read");
    let stored = stored.expect("the release");
    assert!(stored.is_released());
    assert_eq!(
        stored.duration(),
        unhurried().renew_period / 2,
        "{stored:?}"
    );
    running.stop();
    ended(running);
}

/// A closed channel alone cannot distinguish a dropped answer from one already received.
fn answer_told(answer: &mut oneshot::Receiver<()>) -> bool {
    let mut told = false;
    until("the answer's end", || match answer.try_recv() {
        Ok(()) => {
            told = true;
            true
        }
        Err(oneshot::error::TryRecvError::Closed) => true,
        Err(oneshot::error::TryRecvError::Empty) => false,
    });
    told
}

/// The wait may cover an unseen holder. Every candidate must inherit the remainder.
#[test]
fn a_take_that_still_waits_to_lead_tells_no_name_at_a_hand_over() {
    let lease = MemoryLease::new();
    let elector = Elector::new(Box::new(lease.clone()), LEADER, unhurried())
        .expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || stood.borrow().holder == LEADER);
    assert_eq!(fence.term(), 1, "the take's term");
    assert_eq!(fence.leader_term(Instant::now()), None, "it waits to lead");
    // Let the remaining wait shrink even in whole milliseconds.
    thread::sleep(Duration::from_millis(5));
    let (left, mut answer) = oneshot::channel();
    running.door().hand_over_told(1, left);
    assert!(
        !answer_told(&mut answer),
        "a take that still waits to lead tells no name"
    );
    until("the leave", || {
        let stored = lease.clone().read().expect("a read");
        stored.is_some_and(|record| record.is_released())
    });
    let stored = lease.clone().read().expect("a read").expect("the release");
    let (owed, whole) = (stored.duration(), unhurried().renew_deadline);
    assert!(
        owed > whole / 2 && owed < whole,
        "the release says {owed:?} of the take's wait of {whole:?}"
    );
    running.stop();
    ended(running);
}

/// The fence closes before the write can fail. A hand-over for an unheld term gets no answer.
#[test]
fn a_hand_over_is_answered_behind_a_release_that_failed_and_dropped_where_none_was_made() {
    let stalled = Duration::from_millis(300);
    let (lease, releases) = (MemoryLease::new(), Arc::new(Mutex::new(Vec::new())));
    left_once(&lease);
    let store = FailsReleases {
        lease: lease.clone(),
        failing: 1,
        stalled,
        releases: Arc::clone(&releases),
    };
    let elector =
        Elector::new(Box::new(store), LEADER, unhurried()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || stood.borrow().holder == LEADER);
    let held = |lease: &MemoryLease| {
        let stored = lease.clone().read().expect("a read");
        stored.is_some_and(|record| record.holder == LEADER)
    };

    let (left, mut answer) = oneshot::channel();
    running.door().hand_over_told(7, left);
    assert!(
        !answer_told(&mut answer),
        "a word of another term is dropped untold"
    );
    assert!(held(&lease) && releases.lock().is_empty());

    let (left, mut answer) = oneshot::channel();
    running.door().hand_over_told(2, left);
    until("the answer", || answer.try_recv().is_ok());
    let wrote = releases.lock().clone();
    assert_eq!(wrote.len(), 1, "{wrote:?}");
    assert!(
        wrote[0].elapsed() >= stalled,
        "answered {:?} into a write that fails after {stalled:?}",
        wrote[0].elapsed()
    );
    assert_eq!(fence.leader_term(Instant::now()), None);
    assert!(held(&lease), "the release failed: the record stands held");
    running.stop();
    ended(running);
}

/// Both the minute between steps and the half-minute release wait exceed `until`'s timeout.
fn the_named_replica_takes_at_its_first_step(lease: &dyn Fn() -> Box<dyn LeaseBackend>) {
    let mut leader = leader(lease(), unhurried());
    let mut named = standby(lease(), NAMED, unhurried());
    let take = leader.take();
    leader.leaves_for_a_successor();
    let stored = lease().read().expect("a read").expect("the release");
    assert_eq!(
        stored.duration(),
        unhurried().renew_period / 2,
        "{stored:?}"
    );
    named.stood.borrow_and_update();
    named.running.door().named(true, 1, take);
    until("the named replica's first step behind the name", || {
        named.stood.has_changed().expect("the loop runs")
    });
    let first = named.stood.borrow_and_update().clone();
    assert_eq!((first.holder.as_str(), first.term), (NAMED, 2));
    assert!(named.leads());
    named.stop();
}

#[test]
fn the_named_replica_steps_at_once_and_takes_the_release() {
    let lease = MemoryLease::new();
    the_named_replica_takes_at_its_first_step(&|| Box::new(lease.clone()));
}

#[test]
fn the_named_replica_takes_a_lease_file_at_its_first_step() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    the_named_replica_takes_at_its_first_step(&|| Box::new(FileLease::new(&path)));
}

/// A plain release isolates a half-period error either way, early on schedule or late on restart.
#[test]
fn another_replica_holds_its_next_step_back_one_renew_period() {
    unheld(
        "another_replica_holds_its_next_step_back_one_renew_period",
        PERIOD / 2,
        || {
            let lease = MemoryLease::new();
            let mut leader = leader(Box::new(lease.clone()), timed());
            let other = standby(Box::new(lease.clone()), OTHER, timed());
            let door = other.running.door();
            let take = leader.take();
            thread::sleep(PERIOD / 2);
            let told = Instant::now();
            door.named(false, 1, take.clone());
            leader.releases();
            thread::sleep(PERIOD / 2);
            door.named(false, 1, take);
            until("the take behind the wait", || other.leads());
            let took = told.elapsed();
            other.stop();
            assert!(
                took >= PERIOD,
                "took {took:?} behind the name: inside one renew period"
            );
            bound!(
                took < PERIOD + PERIOD / 2,
                "took {took:?} behind the first name: the second name started the wait again"
            );
        },
    );
}

/// Charging the release wait from the delayed step would cost both standbys another period.
#[test]
fn a_name_of_a_replica_that_is_gone_leaves_one_leader() {
    unheld(
        "a_name_of_a_replica_that_is_gone_leaves_one_leader",
        PERIOD / 2,
        || {
            let lease = MemoryLease::new();
            let mut leader = leader(Box::new(lease.clone()), roomy());
            let first = standby(Box::new(lease.clone()), OTHER, roomy());
            let second = standby(Box::new(lease.clone()), THIRD, roomy());
            let take = leader.take();
            leader.leaves_for_a_successor();
            let told = Instant::now();
            first.running.door().named(false, 1, take.clone());
            second.running.door().named(false, 1, take);
            let fences = [&*first.fence, &*second.fence];
            wait_for("a take behind the name", fences, || {
                first.leads() || second.leads()
            });
            let took = told.elapsed();
            let watched = Instant::now();
            wait_for("three periods under one leader", fences, || {
                watched.elapsed() >= PERIOD * 3
            });
            let (one, other) = (first.leads(), second.leads());
            first.stop();
            second.stop();
            assert!(!(one && other), "two leaders three periods behind the take");
            assert!(
                took >= PERIOD,
                "took {took:?} behind the name: a step inside one renew period of it"
            );
            bound!(
                took < PERIOD + PERIOD / 2,
                "took {took:?} behind the name: the stated wait was waited out"
            );
            bound!(
                one || other,
                "neither replica leads three periods behind the take: a lead lapsed"
            );
        },
    );
}

/// A disconnected or older standby can miss the name and need an extra step.
#[test]
fn a_replica_that_reads_no_name_waits_out_the_wait_the_leave_states() {
    unheld(
        "a_replica_that_reads_no_name_waits_out_the_wait_the_leave_states",
        PERIOD / 2,
        || {
            let lease = MemoryLease::new();
            let mut leader = leader(Box::new(lease.clone()), timed());
            let mut unread = standby(Box::new(lease.clone()), OTHER, timed());
            // The wait starts at the next look, due a quarter period after release.
            looks(&mut unread.stood, 1);
            thread::sleep(PERIOD * 3 / 4);
            leader.leaves_for_a_successor();
            let released = Instant::now();
            until("a take behind the stated wait", || unread.leads());
            let took = released.elapsed();
            unread.stop();
            assert!(
                took >= PERIOD,
                "took {took:?} behind the release: at its first sight, inside the wait it states"
            );
            bound!(
                took < PERIOD * 2,
                "took {took:?} behind the release: more than one look past its first sight"
            );
        },
    );
}

#[test]
fn a_name_that_comes_behind_another_replicas_take_follows_the_taker() {
    let lease = MemoryLease::new();
    let mut leader = leader(Box::new(lease.clone()), unhurried());
    let mut named = standby(Box::new(lease.clone()), NAMED, unhurried());
    let taker = standby(Box::new(lease.clone()), OTHER, brisk());
    let take = leader.take();
    leader.releases();
    let fences = [&*taker.fence, &*named.fence];
    wait_for("the other replica's take", fences, || taker.leads());
    named.stood.borrow_and_update();
    named.running.door().named(true, 1, take);
    wait_for("the named replica's early step", fences, || {
        named.stood.has_changed().expect("the loop runs")
    });
    let first = named.stood.borrow().clone();
    assert_eq!((first.holder.as_str(), first.term), (OTHER, 2));
    assert_eq!(named.fence.leader_term(Instant::now()), None);
    named.stop();
    taker.stop();
}

/// A holder ignores both its own name and another's without logging either as a nomination.
#[test]
fn a_replica_that_holds_the_lease_keeps_its_steps_at_a_name() {
    let elector = Elector::alone(LEADER, brisk()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the lead", || fence.leader_term(Instant::now()) == Some(1));
    for own in [false, true] {
        looping
            .stop
            .send(Word::Named(own, 1, Take::default()))
            .expect("the loop runs");
    }
    looks(&mut stood, 3);
    assert_eq!(fence.leader_term(Instant::now()), Some(1));
    let (named, text) = looping.stopped_with("its successor");
    assert_eq!(named, 0, "{text}");
}
