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

/// The same period under a renew deadline of four. A step two periods
/// behind a replica's last sight of a take held then stands well inside
/// a word's lapse, whatever the host's timer adds.
fn roomy() -> ElectionSettings {
    ElectionSettings {
        duration: PERIOD * 6,
        renew_period: PERIOD,
        renew_deadline: PERIOD * 4,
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
    /// The planned release of a holder that leads, with no name: its
    /// record says no wait, and a candidate's next step takes it.
    /// The take this holder leads under term 1: the one its leave names.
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

    /// The leave of a holder that leads, for a successor it names, as the
    /// election thread makes it: the word of the name, then the leave. Its
    /// record says a wait of half a renew period. A standby that reads the
    /// name waits none of it out, and a candidate that reads none waits it
    /// out from its own first sight.
    fn leaves_for_a_successor(&mut self) {
        assert!(self.elector.names_a_successor(), "its take owes nothing");
        self.releases();
    }
}

/// A lease that a holder left by a plain release under term 1: the next
/// take is under term 2, owes no wait and leads at once.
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
///
/// The take here owes no wait: it is of a holder's plain release, so it
/// leads at once, under term 2. The release behind the word says the wait
/// a named leave states: half a renew period.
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
    // The take, then the release: no renewal stands inside the case.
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

/// Waits for a hand-over's answer to end, and says whether it was told:
/// `false` for an answer dropped untold. A told answer reads closed too
/// once it is taken, so a wait for the close alone cannot tell the two
/// apart.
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

/// A take that still waits to lead names nobody. Its lease is one with no
/// holder to wait for, so a holder nobody saw may lead until the take's
/// opening, and the take's wait is all that covers it. A hand-over for a
/// named successor at such a holder is made as one with no name. Its
/// answer is dropped untold, so no stream's end names a successor. Its
/// release says what the take still owed, to every candidate alike.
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
    // Some of the take's wait is over at the word: what it still owes is
    // less than the whole of it, in the record's whole milliseconds too.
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

/// The answer comes behind a release whose write failed too: the leave is
/// made, the fence is closed, and the record still names the holder. A
/// hand-over of a term the replica does not hold the lease under leaves
/// nothing, and its answer is dropped untold. The take owes no wait, as
/// in the case above: it leads under term 2.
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

    // A term this replica holds no lease under: no leave, and no answer.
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

/// The named replica's step follows the name at once and takes the lease
/// the leader released: its first step behind the name, under the next
/// term. The settings step once a minute, so no step of the replica's own
/// cadence stands inside the case. The leader's release states a wait of
/// half a minute, and the named replica waits none of it: a replica that
/// waited it out would not lead inside the case.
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
/// not behind the second. The release here states no wait, so the step's
/// own delay is all the case times.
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

/// The name of a replica that is gone moves no lease. The replicas that
/// read it are handed the word all the same. Each makes no step inside one
/// renew period of the name, and at that step takes the release with none
/// of the wait it states. So one of them leads no sooner than one renew
/// period behind the name, and inside a period and a half. No instant has
/// two leaders. That is the time of a leave with no stated wait: one that
/// waited the stated wait from that step's sight would lead a period later.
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
            // The release, then the name: the order a leader's leave has.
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

/// A replica that reads no name steps as ever: one whose stream did not
/// stand at the leave, or one of an earlier build. Its own next step reads
/// the release, here a quarter of a period behind it. It waits the wait
/// the leave states from that sight and takes at its next step: one look
/// later than at a leave that states none. So it leads no sooner than one
/// renew period behind the release, and inside two.
#[test]
fn a_replica_that_reads_no_name_waits_out_the_wait_the_leave_states() {
    unheld(
        "a_replica_that_reads_no_name_waits_out_the_wait_the_leave_states",
        PERIOD / 2,
        || {
            let lease = MemoryLease::new();
            let mut leader = leader(Box::new(lease.clone()), timed());
            let mut unread = standby(Box::new(lease.clone()), OTHER, timed());
            // A step of its own just ended: the next is one period on.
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

/// A name that reaches its replica behind another replica's take moves no
/// lease: the named replica's early step finds the lease held, and follows
/// the taker. Its fence never opens.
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
