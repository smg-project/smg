//! A successor named at a leader's leave: the hand-over's answer behind the
//! release's write, the named replica's step made sooner, another replica's
//! made later, and a replica that reads no name.

use tokio::sync::oneshot;

use super::*;
use crate::service::elector::FileLease;

const LEADER: &str = "a@127.0.0.1:1";
const NAMED: &str = "b@127.0.0.1:2";
const OTHER: &str = "c@127.0.0.1:3";
const THIRD: &str = "d@127.0.0.1:4";

/// A renew period a case can time.
const PERIOD: Duration = Duration::from_millis(400);

/// The design's order of settings around [`PERIOD`].
fn timed() -> ElectionSettings {
    ElectionSettings {
        duration: PERIOD * 4,
        renew_period: PERIOD,
        renew_deadline: PERIOD * 2,
    }
}

/// A leader the case steps itself: it leads under term 1 at `at`, and
/// leaves at the case's word. A take with no holder to wait for leads
/// one renew deadline later, and a release inside that wait hands the
/// wait on. So this leader's instants run two renew deadlines ahead of
/// the clock: its wait is over at `at`, and its release says none. A
/// standby reads its record alone.
struct Leads {
    elector: Elector,
    at: Instant,
}

impl Leads {
    /// The planned release of a holder that leads: its record says no
    /// wait, and a candidate's next step takes it.
    fn releases(&mut self) {
        let released = self.elector.step_down(None, self.at);
        assert!(released.expect("the release"));
    }
}

/// The leader over `lease`.
fn leader(lease: Box<dyn LeaseBackend>, settings: ElectionSettings) -> Leads {
    let at = Instant::now() + settings.renew_deadline * 2;
    let mut elector = Elector::new(lease, LEADER, settings).expect("the settings are in order");
    elector.lead_at(at);
    Leads { elector, at }
}

/// A standby's election thread over the leader's lease.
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

/// The standby `identity` over `lease`, started behind the leader's take:
/// its first step read the leader's record, and it follows.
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

/// The answer to a hand-over is told behind the leave: once the release's
/// write returned. The store here takes 300 ms to store a write, and the
/// answer comes no sooner than that behind the release's start, with the
/// release in the record. A stream's end that names a successor waits for
/// this answer, so a standby that steps at the name reads the release.
#[test]
fn a_hand_over_is_answered_behind_the_releases_write() {
    let takes = Duration::from_millis(300);
    let (lease, began) = (MemoryLease::new(), Arc::new(Mutex::new(Vec::new())));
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
    running.door().hand_over_told(1, left);
    until("the answer", || answer.try_recv().is_ok());
    // The take, then the release: no renewal stands inside the case.
    let writes = began.lock().clone();
    assert_eq!(writes.len(), 2, "{writes:?}");
    assert!(
        writes[1].elapsed() >= takes,
        "answered {:?} into a write that takes {takes:?}",
        writes[1].elapsed()
    );
    let stored = lease.clone().read().expect("a read");
    assert!(stored.is_some_and(|record| record.is_released()));
    running.stop();
    ended(running);
}

/// The answer comes behind a release whose write failed too: the leave is
/// made, the fence is closed, and the record still names the holder. A
/// hand-over of a term the replica does not hold the lease under leaves
/// nothing, and its answer is dropped untold.
#[test]
fn a_hand_over_is_answered_behind_a_release_that_failed_and_dropped_where_none_was_made() {
    let stalled = Duration::from_millis(300);
    let (lease, releases) = (MemoryLease::new(), Arc::new(Mutex::new(Vec::new())));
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

    // A term this replica holds no lease under: no leave, and no answer.
    let (left, mut answer) = oneshot::channel();
    running.door().hand_over_told(7, left);
    until("the word of another term dropped", || {
        answer.try_recv() == Err(oneshot::error::TryRecvError::Closed)
    });
    assert!(held(&lease) && releases.lock().is_empty());

    let (left, mut answer) = oneshot::channel();
    running.door().hand_over_told(1, left);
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

/// The named replica's step follows the name at once and takes the lease
/// the leader released: its first step behind the name, under the next
/// term. The settings step once a minute, so no step of the replica's own
/// cadence stands inside the case.
fn the_named_replica_takes_at_its_first_step(lease: &dyn Fn() -> Box<dyn LeaseBackend>) {
    let mut leader = leader(lease(), unhurried());
    let mut named = standby(lease(), NAMED, unhurried());
    leader.releases();
    named.stood.borrow_and_update();
    named.running.door().named(true);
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

/// The same over a lease file: the early step is the election's own step,
/// against the store the replicas of one host share.
#[test]
fn the_named_replica_takes_a_lease_file_at_its_first_step() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("lease");
    the_named_replica_takes_at_its_first_step(&|| Box::new(FileLease::new(&path)));
}

/// A replica that reads another's name makes its next step no sooner than
/// one renew period from there, and takes the released lease at that step.
/// The name comes half a period into the replica's own wait: its own next
/// step would fall half a period behind the name. A second name inside the
/// wait starts nothing: the step comes one period behind the first name,
/// not behind the second.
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
            thread::sleep(PERIOD / 2);
            let told = Instant::now();
            door.named(false);
            leader.releases();
            thread::sleep(PERIOD / 2);
            door.named(false);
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

/// The name of a replica that is gone moves no lease. The replicas that
/// read it hold back one renew period, then one of them takes by the
/// election's rules: inside two renew periods of the name, and with no
/// instant of two leaders.
#[test]
fn a_name_of_a_replica_that_is_gone_leaves_one_leader() {
    unheld(
        "a_name_of_a_replica_that_is_gone_leaves_one_leader",
        PERIOD / 2,
        || {
            let lease = MemoryLease::new();
            let mut leader = leader(Box::new(lease.clone()), timed());
            let first = standby(Box::new(lease.clone()), OTHER, timed());
            let second = standby(Box::new(lease.clone()), THIRD, timed());
            let told = Instant::now();
            first.running.door().named(false);
            second.running.door().named(false);
            leader.releases();
            let fences = [&*first.fence, &*second.fence];
            wait_for("a take behind the wait", fences, || {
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
                "took {took:?} behind the name: inside one renew period"
            );
            bound!(
                took < PERIOD * 2,
                "took {took:?} behind the name: more than one renew period over a step's wait"
            );
            bound!(
                one || other,
                "neither replica leads three periods behind the take: a lead lapsed"
            );
        },
    );
}

/// A replica that reads no name steps as ever: one of an earlier build,
/// and one whose stream did not stand at the leave. It takes the released
/// lease at its own next step, here a quarter of a period behind the
/// release, though a replica beside it holds back for a name.
#[test]
fn a_replica_that_reads_no_name_takes_at_its_own_next_step() {
    unheld(
        "a_replica_that_reads_no_name_takes_at_its_own_next_step",
        PERIOD / 2,
        || {
            let lease = MemoryLease::new();
            let mut leader = leader(Box::new(lease.clone()), timed());
            let mut unread = standby(Box::new(lease.clone()), OTHER, timed());
            let waits = standby(Box::new(lease.clone()), THIRD, timed());
            // A step of its own just ended: the next is one period on.
            looks(&mut unread.stood, 1);
            thread::sleep(PERIOD * 3 / 4);
            waits.running.door().named(false);
            leader.releases();
            let released = Instant::now();
            let fences = [&*unread.fence, &*waits.fence];
            wait_for("the take of the replica that read no name", fences, || {
                unread.leads()
            });
            let took = released.elapsed();
            unread.stop();
            waits.stop();
            bound!(
                took < PERIOD * 3 / 4,
                "took {took:?} behind the release: later than its own next step"
            );
        },
    );
}

/// A name that reaches its replica behind another replica's take moves no
/// lease: the named replica's early step finds the lease held, and follows
/// the taker. Its fence never opens.
#[test]
fn a_name_that_comes_behind_another_replicas_take_follows_the_taker() {
    let lease = MemoryLease::new();
    let mut leader = leader(Box::new(lease.clone()), unhurried());
    let mut named = standby(Box::new(lease.clone()), NAMED, unhurried());
    let taker = standby(Box::new(lease.clone()), OTHER, brisk());
    leader.releases();
    let fences = [&*taker.fence, &*named.fence];
    wait_for("the other replica's take", fences, || taker.leads());
    named.stood.borrow_and_update();
    named.running.door().named(true);
    wait_for("the named replica's early step", fences, || {
        named.stood.has_changed().expect("the loop runs")
    });
    let first = named.stood.borrow().clone();
    assert_eq!((first.holder.as_str(), first.term), (OTHER, 2));
    assert_eq!(named.fence.leader_term(Instant::now()), None);
    named.stop();
    taker.stop();
}

/// A replica that holds the lease keeps its steps at a name, its own or
/// another's: it renews on, and no line says that a name was counted.
#[test]
fn a_replica_that_holds_the_lease_keeps_its_steps_at_a_name() {
    let elector = Elector::alone(LEADER, brisk()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the lead", || fence.leader_term(Instant::now()) == Some(1));
    for own in [false, true] {
        looping.stop.send(Word::Named(own)).expect("the loop runs");
    }
    looks(&mut stood, 3);
    assert_eq!(fence.leader_term(Instant::now()), Some(1));
    let (named, text) = looping.stopped_with("its successor");
    assert_eq!(named, 0, "{text}");
}
