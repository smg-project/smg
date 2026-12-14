use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::Mutex;
use tokio::task::JoinSet;
use tonic::Code;

use super::*;
use crate::{
    engine::view::WorkerId,
    service::{
        controller::{
            decision_slots::tests::holder,
            floor::FLOOR_BELIEVED,
            replication::election::{
                self,
                tests::{ended, until, Said},
                ElectionObservation,
            },
            service::successor,
        },
        elector::{ElectionSettings, Elector, TickOutcome},
        proto::replication_event::Event as Sent,
        replication,
    },
    stages::registry,
    store::{LeadWord, MembershipChange, Registrant, WorkerFacts, WorkerRow, WorkerStatus},
    worker_host::tests::stand,
};

mod rate_limits;
mod restores;
mod synced_waits;
mod wakes;

impl Feed {
    pub(super) fn look(&mut self, now: Instant) -> Step {
        self.look_with(|| now)
    }
}

/// The same over one file of leases with the log's places starting after
/// `first`: zero in the cases, whose tables read a log's places from one.
pub(in crate::service::controller) fn journaled_from(
    place: &LeasePlace,
    first: u64,
) -> (Arc<MemoryStore>, Arc<Log>, watch_workers::Feed) {
    journaled_at(place, first, 1)
}

impl Replication {
    /// A restore's hold as a stream that took no part since `at` leaves
    /// it, over the cut at the head with no admission: a served case's own.
    pub(in crate::service::controller) fn stalled_since(&self, at: Instant) {
        let cut = self.cuts.at_head(&self.objects, &self.store, &self.log);
        self.cuts.stalled(cut, at);
    }

    /// How many restores this leader holds: a served case's own.
    pub(in crate::service::controller) fn held(&self) -> usize {
        self.cuts.held()
    }
}

impl Wakes {
    /// Wakes told by nobody: the clock alone wakes a stream.
    pub(in crate::service::controller) fn none() -> Self {
        Self::new(watch::channel(()).1, watch::channel(None).1)
    }
}

impl Hold {
    /// A hold of `cut` from `now`, with no room taken first: a case's own.
    fn of(cut: Arc<StoreCheckpoint>, now: Instant) -> Self {
        Self {
            held: Mutex::new(Held::Cut(cut, now, Pages::default())),
            freed: watch::Sender::default(),
        }
    }
}

impl Kept {
    /// A hold of `cut` as a stream that took no part since `at` leaves
    /// it, with no room counted: a case's own.
    fn stalled(&self, cut: Arc<StoreCheckpoint>, at: Instant) {
        self.holds.lock().push(Arc::new(Hold::of(cut, at)));
    }

    /// How many holds stand: a case's own.
    fn held(&self) -> usize {
        self.holds.lock().len()
    }
}

impl Parts {
    /// The parts of `cut` from `now`, counted by no leader: a case's own.
    fn of(cut: Arc<StoreCheckpoint>, now: Instant) -> Self {
        Self::held(Reservation(Arc::new(Hold::of(cut, now))))
    }
}

/// Every part of the snapshot of `cut`, as sent at `now`: the cases'
/// leader.
pub(in crate::service::controller) fn parts(
    cut: Arc<StoreCheckpoint>,
    now: Instant,
) -> Vec<proto::ReplicationBatch> {
    let mut parts = Parts::of(cut, now);
    let mut sent = Vec::new();
    while let Some((batch, ends)) = parts.next(now) {
        sent.push(batch);
        if ends.is_some() {
            break;
        }
    }
    sent
}

pub(super) fn successor_snapshot() -> Vec<proto::ReplicationBatch> {
    let mut leader = Leader::leading();
    assert!(leader.elector.release().expect("the old term"));
    let Ok(TickOutcome::Acquired { term }) = leader.elector.tick(leader.at) else {
        panic!("the successor's term");
    };
    leader.store.set_term(term);
    leader.writes(0);
    let source = rate_limits::source(&leader);
    let (mut parts, _) = source
        .restore(term, || leader.at, true)
        .expect("the successor leads")
        .expect("room for its cut");
    std::iter::from_fn(|| parts.next(leader.at).map(|(batch, _)| batch)).collect()
}

pub(super) fn standby_policies(
    store: &Arc<MemoryStore>,
    policy: Option<&proto::GenerationEvent>,
) -> Arc<Generations> {
    let door = rate_limits::policies(store);
    if let Some(policy) = policy {
        door.following(policy)
            .expect("the leader's policy")
            .land(None)
            .expect("installed");
    }
    door
}

#[test]
fn a_decision_before_its_lease_must_finish_before_the_first_copy_lands() {
    use std::{sync::mpsc, thread};

    use self::rate_limits::{passes, receive_baseline, source_with, POLICY};
    use super::standby::{Follower, Halt};
    use crate::engine::DecisionSlot;

    let requests = "requests_per_minute";
    let tokens = "tokens_per_minute";
    for policy in [
        POLICY.replace(tokens, requests),
        POLICY.replace(requests, tokens),
    ] {
        for snapshot in [false, true] {
            let mut old = Leader::over(journaled_at(&LeasePlace::File("shared".into()), 0, 2));
            old.store.set_term(old.term);
            let door = source_with(&old, &policy).documents.expect("the policy");
            let store = &old.store;
            let follower =
                Follower::new(Arc::clone(store), Arc::clone(&old.log), old.objects()).through(door);
            follower.expect_copies(true);
            let mut next = Leader::leading();
            let source = source_with(&next, &policy);
            assert_eq!(next.log.head(), follower.place());
            assert!(next.elector.release().expect("the first term"));
            let Ok(TickOutcome::Acquired { term }) = next.elector.tick(next.at) else {
                panic!("the next term");
            };
            next.term = term;
            next.store.set_term(term);
            assert!(passes(&next.store, 17, 1, next.at));
            let receive = || receive_baseline(&source, &next, &follower, snapshot, next.at);

            let blocked = thread::scope(|scope| {
                let (started, ready) = mpsc::channel();
                let (resume, paused) = mpsc::channel();
                let at = old.at;
                scope.spawn(move || {
                    let _slot = DecisionSlot::new(1).enter();
                    let _deciding = store.at_work();
                    started.send(()).expect("past the first fence check");
                    if paused.recv().is_ok() {
                        assert!(passes(store, 7, 1, at));
                    }
                });
                ready.recv().expect("a decision in progress");
                assert!(old.elector.release().expect("the old term"));
                assert!(!store.longest_on_file(0, None).1);
                let result = receive();
                resume.send(()).expect("finish the decision");
                result
            });
            if snapshot {
                assert_eq!(blocked, Ok(false));
            } else {
                let Err(Halt::Lost(at)) = blocked else {
                    panic!("replay must stop before installing either copy, got {blocked:?}");
                };
                assert_eq!(at.seq, next.log.head().seq - 1);
            }
            assert_eq!(receive(), Ok(true));
            assert!(election::taken(store, term + 1));
            assert!(!passes(store, 17, 1, next.at), "the successor's spending");
            assert!(
                passes(store, 7, 1, next.at),
                "the stale charge was replaced"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_named_hand_off_waits_for_every_copy_of_a_policy_sent_on_an_open_stream() {
    use self::rate_limits::{follows_from, passes, redial, source_with, standby, PLAIN, POLICY};
    use crate::service::controller::policy::generations::Format;

    #[derive(Debug)]
    enum Later {
        Nothing,
        Spending,
        Policy,
        Removal,
    }

    let prior = POLICY.replace("tokens_per_minute: 10", "tokens_per_minute: 9");
    for (initial, later, frames, met) in [
        (PLAIN, Later::Nothing, 1, false),
        (PLAIN, Later::Nothing, 2, false),
        (PLAIN, Later::Nothing, 3, true),
        (PLAIN, Later::Spending, 3, false),
        (PLAIN, Later::Spending, 4, true),
        (PLAIN, Later::Policy, 1, false),
        (PLAIN, Later::Policy, 4, true),
        (PLAIN, Later::Removal, 1, false),
        (PLAIN, Later::Removal, 2, true),
        (prior.as_str(), Later::Removal, 1, false),
        (prior.as_str(), Later::Removal, 2, true),
    ] {
        let leader = Leader::leading();
        let removing = matches!(later, Later::Removal);
        let source = source_with(&leader, initial);
        let (store, follower) = standby();
        let mut feed = follows_from(&source, &leader, START, true);
        let first = batch(feed.look(leader.at));
        follower.apply(&first, leader.at).expect("original policy");
        let before = follower.place().seq;
        feed.ack(before);
        feed.backlog = 1;
        let door = source.documents.as_ref().expect("the door");
        door.apply(POLICY.into(), Format::Yaml).expect("limits");
        let target = leader.log.head();
        assert_eq!(target.seq, before + 1);
        let (result, ()) = tokio::join!(
            biased;
            source.synced_standby(leader.term, STANDBY, 2 * RECHECK),
            async {
                if matches!(later, Later::Policy) {
                    let newer = POLICY.replace("round-robin", "random");
                    door.apply(newer.into_bytes(), Format::Yaml).expect("a later policy");
                }
                assert!(passes(&leader.store, 7, 10, leader.at));
                if removing {
                    door.apply(PLAIN.into(), Format::Yaml).expect("limits removed");
                    leader.writes(0);
                }
                for frame in 0..frames {
                    if frame == 1 && matches!(later, Later::Spending) {
                        assert!(passes(&leader.store, 8, 0, leader.at));
                        drop(follows_from(&source, &leader, START, true));
                    }
                    let sent = batch(feed.look(leader.at));
                    assert_eq!(sent.events.len(), 1);
                    if frame == 0 {
                        assert_eq!(cases(&sent), ["generation"]);
                        assert_eq!(sent.first_seq, target.seq);
                    }
                    follower.apply(&sent, leader.at).expect("one event");
                    feed.ack(follower.place().seq);
                }
            }
        );
        let expected = if met { Ok(()) } else { Err(Unsynced::Behind) };
        assert_eq!(result, expected, "{later:?}, {frames} frames");
        if removing {
            let (policy, mark) = if met { (3, before + 2) } else { (1, before) };
            assert_eq!(store.snapshot().spec().generation(), policy);
            assert_eq!(feed.said.load(Ordering::Relaxed), mark);
            assert_eq!(leader.log.head().seq - feed.place.seq, 3 - frames);
            drop(feed);
            let resumed = redial(&source, &leader, &follower);
            assert_eq!(resumed.said.load(Ordering::Relaxed) >= target.seq, met);
        } else if met {
            assert!(election::taken(&store, leader.term + 1));
            assert!(!passes(&store, 7, 0, leader.at));
            assert!(!passes(&store, 9, 1, leader.at));
        } else {
            assert_eq!(feed.said.load(Ordering::Relaxed), before);
        }
    }
}

#[test]
fn a_redial_needs_a_new_baseline_after_a_term_or_policy_change() {
    use self::rate_limits::{receive_baseline, redial, source, standby, POLICY};
    use crate::service::controller::policy::generations::Format;

    for retake in [false, true] {
        let mut leader = Leader::leading();
        let source = source(&leader);
        let (_, follower) = standby();
        assert_eq!(
            receive_baseline(&source, &leader, &follower, false, leader.at),
            Ok(true)
        );
        if retake {
            assert!(leader.elector.release().expect("the first term"));
            let Ok(TickOutcome::Acquired { term }) = leader.elector.tick(leader.at) else {
                panic!("the next term");
            };
            leader.term = term;
            leader.store.set_term(term);
        } else {
            let changed = POLICY.replace("tokens_per_minute: 10", "tokens_per_minute: 9");
            let documents = source.documents.as_ref().expect("the policy");
            documents
                .apply(changed.into_bytes(), Format::Yaml)
                .expect("the next policy");
        }
        let before = leader.log.head();
        let mut feed = redial(&source, &leader, &follower);
        let head = leader.log.head();
        assert_eq!(head.seq, before.seq + 2);
        feed.backlog = 1;
        for _ in follower.place().seq..head.seq {
            assert_eq!(feed.said.load(Ordering::Relaxed), 0, "retake {retake}");
            follower
                .apply(&batch(feed.look(leader.at)), leader.at)
                .expect("replay under the new term or policy");
            feed.ack(follower.place().seq);
        }
        assert_eq!(feed.said.load(Ordering::Relaxed), head.seq);
    }
}

#[test]
fn a_reconnect_can_only_report_positions_between_each_baseline_and_its_hello() {
    let leader = Leader::leading();
    let source = rate_limits::source(&leader);
    let generation = leader.store.snapshot().spec().generation();
    let policy = leader.log.head();
    let report = |at, words: &[u64], trailing| {
        let mut bytes: Vec<_> = words.iter().copied().flat_map(u64::to_be_bytes).collect();
        if trailing {
            bytes.push(0);
        }
        let header = BinaryMetadataValue::from_bytes(&bytes);
        let feed = feed_from(&source, &leader, at, true, Some(&header));
        feed.said.load(Ordering::Relaxed)
    };
    assert_eq!(
        report(policy, &[generation, policy.seq, policy.seq], false),
        0
    );
    let head = leader.log.head();
    let h = head.seq;
    assert_eq!(h, policy.seq + 2);
    assert!(rate_limits::passes(&leader.store, 7, 1, leader.at));
    for (words, trailing, expected) in [
        (vec![generation, h, h], false, h),
        (vec![generation, h, h], true, 0),
        (vec![generation, h], false, 0),
        (vec![generation, h, h, h], false, 0),
        (vec![generation + 1, h, h], false, 0),
        (vec![generation, h, h + 1], false, 0),
        (vec![generation, h, h - 1], false, 0),
        (vec![generation, h - 1, h], false, h - 1),
    ] {
        assert_eq!(report(head, &words, trailing), expected, "{words:?}");
    }
}

const IDENTITY: &str = "controller-0@10.0.0.7:30100";

/// The standby the cases' feeds name.
const STANDBY: &str = "controller-1";

fn standby_identity() -> ReplicaIdentity {
    ReplicaIdentity::Stated(STANDBY.to_owned())
}

fn feed_from(
    source: &Replication,
    leader: &Leader,
    place: Position,
    copies: bool,
    reported: Option<&BinaryMetadataValue>,
) -> Feed {
    let hello = proto::ReplicaHello {
        replica_id: STANDBY.to_owned(),
        last_applied_seq: place.seq,
        last_applied_term: place.term,
        rate_limit_copies: copies,
        ..proto::ReplicaHello::default()
    };
    source
        .joins(
            &Floors::default(),
            leader.term,
            &standby_identity(),
            &hello,
            reported,
            || leader.at,
        )
        .expect("the leader accepts the hello")
}

/// A replica that took a free lease of its own at `at`, and a store
/// that journals as a run's does under a shared lease.
struct Leader {
    elector: Elector,
    store: Arc<MemoryStore>,
    /// The holder of the leader's worker objects: the cases write its
    /// rows through it, and its cuts are taken from it.
    objects: Arc<Objects<Members>>,
    log: Arc<Log>,
    feed: watch_workers::Feed,
    role: watch::Sender<Option<u64>>,
    term: u64,
    at: Instant,
}

impl Leader {
    /// The take, not yet told to the store, over a log whose places
    /// start at the start: the cases' tables read them from one.
    fn elected() -> Self {
        Self::over(journaled_from(&LeasePlace::File("shared".into()), 0))
    }

    /// The same over a store, its log and its feed as a run builds them.
    fn over((store, log, feed): (Arc<MemoryStore>, Arc<Log>, watch_workers::Feed)) -> Self {
        let mut elector = Elector::alone(IDENTITY, ElectionSettings::default())
            .expect("the default settings are in order");
        let at = Instant::now();
        let Ok(TickOutcome::Acquired { term }) = elector.tick(at) else {
            panic!("a free lease is taken at the first tick");
        };
        Self {
            elector,
            objects: holder(&store),
            store,
            log,
            feed,
            role: watch::channel(Some(term)).0,
            term,
            at,
        }
    }

    /// The take with its write: the store is under the leader's term.
    fn leading() -> Self {
        let leader = Self::elected();
        leader.store.set_term(leader.term);
        leader
    }

    /// The holder of the leader's worker objects, for a cut.
    fn objects(&self) -> Arc<Objects<Members>> {
        Arc::clone(&self.objects)
    }

    /// `facts` written through the leader's holder, as its registration
    /// call writes a row: the row's id.
    fn registers(&self, facts: WorkerFacts) -> WorkerId {
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    }

    fn replication(&self) -> Replication {
        Replication::new(
            Arc::clone(&self.store),
            Arc::clone(&self.log),
            self.elector.fence(),
            self.objects(),
            Wakes::new(self.feed.moved(), self.role.subscribe()),
        )
    }

    /// A standby's feed from `place`.
    fn feed(&self, place: Position, backlog: u64) -> Feed {
        Feed {
            term: self.term,
            take: Take {
                holder: "leader-0@10.0.0.1:50051".to_owned(),
                stamp: 1,
            },
            place,
            acked: place.seq,
            backlog,
            full: None,
            beat: self.at,
            next_look: self.at + BEAT,
            room: None,
            entries: Vec::new(),
            rate_limit_copies: false,
            copying: None,
            source: self.replication(),
            standby: STANDBY.to_owned(),
            restore: Restore::No,
            restored: None,
            cuts: VecDeque::new(),
            said: Arc::default(),
            owed: Vec::new(),
            vouched: true,
        }
    }

    /// One worker and `more` watched writes behind it: generations by
    /// their numbers alone, each one small entry of the log.
    fn writes(&self, more: u32) -> WorkerId {
        let id = self.registers(WorkerFacts {
            key: "http://a:8000".to_owned(),
            engine: "http://a:8000".to_owned(),
            incarnation: 1,
            models: vec!["m".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        });
        for generation in 1..=more {
            Journal::generation(&*self.log, None, u64::from(generation));
        }
        id
    }

    /// Rows for a snapshot of two parts: one more than a page of
    /// rows holds, which is 128.
    fn writes_a_page_and_one(&self) {
        for n in 0..129 {
            let key = format!("http://w{n:03}:8000");
            let facts = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec!["m".to_owned()],
                dp_size: 1,
                ..WorkerFacts::default()
            };
            let _id = self.registers(facts);
        }
    }
}

const START: Position = Position { seq: 0, term: 0 };
const RING: u64 = WATCHED_EVENTS as u64;

/// `standby`'s feed as `joins` opens it: admitted under `term` at `now`.
fn joined(
    source: &Replication,
    standby: &str,
    term: u64,
    place: Position,
    max_backlog: u32,
    now: Instant,
) -> Feed {
    let take = leads(&source.fence, term, now).expect("the replica leads the term");
    let hello = proto::ReplicaHello {
        last_applied_seq: place.seq,
        last_applied_term: place.term,
        max_backlog,
        ..proto::ReplicaHello::default()
    };
    Feed::join(source, standby, term, take, &hello, now)
}

fn batch(step: Step) -> proto::ReplicationBatch {
    match step {
        Step::Batch(batch) => batch,
        other => panic!("a batch, not {other:?}"),
    }
}

/// Why the look at `at` says the word to re-sync: a batch that says
/// it, the log's head and nothing else.
fn resync(feed: &mut Feed, at: Instant) -> Why {
    let word = proto::ReplicationBatch {
        resync_required: true,
        head_seq: feed.source.log.head().seq,
        acquired_at_micros: feed.take.stamp,
        acquired_by: feed.take.holder.clone(),
        acquired_term: feed.term,
        ..proto::ReplicationBatch::default()
    };
    match (feed.look(at), &feed.restore) {
        (Step::Batch(said), Restore::Cut(why)) if said == word => *why,
        other => panic!("the word to re-sync and its reason, not {other:?}"),
    }
}

fn cases(batch: &proto::ReplicationBatch) -> Vec<&'static str> {
    batch
        .events
        .iter()
        .map(|event| match &event.event {
            Some(Sent::Membership(_)) => "membership",
            Some(Sent::Load(_)) => "load",
            Some(Sent::TermStart(_)) => "term",
            Some(Sent::Generation(_)) => "generation",
            Some(_) => "another",
            None => "unset",
        })
        .collect()
}

#[test]
fn a_batch_follows_its_readers_place_one_position_each() {
    let at = |seq| Entry {
        at: Position { seq, term: 3 },
        event: replication::Event::Term,
    };
    let place = Position { seq: 7, term: 3 };
    assert!(follows(place, &[]));
    assert!(follows(place, &[at(8), at(9), at(10)]));
    assert!(
        !follows(place, &[at(7), at(8)]),
        "the reader's own place again"
    );
    assert!(
        !follows(place, &[at(9), at(10)]),
        "a position was passed over"
    );
    assert!(!follows(place, &[at(8), at(10)]), "a gap inside the batch");
    assert!(!follows(place, &[at(8), at(8)]), "a position twice");
}

#[test]
fn a_burst_above_one_batch_arrives_in_consecutive_batches_with_no_idle_look_between() {
    let leader = Leader::leading();
    // The take, the registration and a thousand generations.
    leader.writes(1_000);
    let mut feed = leader.feed(START, RING);
    let mut sizes = Vec::new();
    let mut next = 1;
    // Four batches and the idle look; a feed that never rested would
    // be looked at without end.
    for _ in 0..8 {
        match feed.look(leader.at) {
            Step::Batch(batch) => {
                assert_eq!(batch.first_seq, next, "a batch starts where the last ended");
                assert_eq!(batch.term, leader.term);
                next += batch.events.len() as u64;
                sizes.push(batch.events.len());
            }
            Step::Idle => break,
            other @ Step::Close(_) => panic!("a batch or the end of the burst, not {other:?}"),
        }
    }
    assert_eq!(sizes, [256, 256, 256, 234]);
    assert_eq!(feed.place, leader.log.head());
}

#[test]
fn a_catch_up_across_a_terms_start_is_two_batches_each_under_its_write_term() {
    let leader = Leader::leading();
    leader.writes(2);
    // The store writes on under a later term: the log holds both.
    let later = leader.term + 3;
    leader.store.set_term(later);
    leader.writes(1);
    let mut feed = leader.feed(START, RING);
    let first = batch(feed.look(leader.at));
    assert_eq!((first.first_seq, first.term), (1, leader.term));
    assert_eq!(
        cases(&first),
        ["term", "membership", "generation", "generation"]
    );
    let second = batch(feed.look(leader.at));
    assert_eq!((second.first_seq, second.term), (5, later));
    // The same registration again is a relabel: a membership event.
    assert_eq!(
        cases(&second),
        ["term", "membership", "generation"],
        "the start is the first event of its batch"
    );
    assert!(matches!(feed.look(leader.at), Step::Idle));
}

#[test]
fn a_feed_is_closed_once_the_fence_no_longer_says_leader() {
    let leader = Leader::leading();
    leader.writes(1);
    let mut feed = leader.feed(START, RING);
    let past = leader.at + ElectionSettings::default().renew_deadline + Duration::from_millis(1);
    match feed.look(past) {
        Step::Close(status) => assert_eq!(status.code(), Code::Aborted),
        other => panic!("the stream's end, not {other:?}"),
    }
    assert_eq!(feed.place, START, "nothing was sent past the fence");
}

#[test]
fn events_follow_a_place_at_the_positions_after_it_one_each_or_not_at_all() {
    let leader = Leader::leading();
    leader.writes(3);
    let mut entries = Vec::new();
    leader
        .log
        .read(START, Log::BATCH, &mut entries)
        .expect("the log holds its start");
    assert!(entries.len() > 2, "{}", entries.len());
    assert!(follows(START, &entries));
    assert!(follows(START, &[]), "no event leaves no gap");
    assert!(follows(entries[0].at, &entries[1..]));
    // A gap, a repeat and a start past the place: each is another
    // history, which a batch's first position alone would not show.
    let mut gap = entries.clone();
    gap.remove(1);
    assert!(!follows(START, &gap));
    let mut twice = entries.clone();
    twice.insert(1, entries[0].clone());
    assert!(!follows(START, &twice));
    assert!(!follows(START, &entries[1..]));
}

#[test]
fn a_replica_deposed_while_it_awaited_the_hello_joins_no_feed() {
    let leader = Leader::leading();
    leader.writes(4);
    let replication = leader.replication();
    let held = leader.log.head();
    let lost = Position {
        seq: held.seq + 1,
        ..held
    };
    let says = |replica: &str, place: Position, seen: u64| proto::ReplicaHello {
        replica_id: replica.to_owned(),
        last_applied_seq: place.seq,
        term_seen: seen,
        last_applied_term: place.term,
        ..Default::default()
    };
    // No election listens here: a term above the leader's is said nowhere.
    let floors = Floors::default();
    let joins = |hello: &proto::ReplicaHello, now| {
        replication
            .joins(
                &floors,
                leader.term,
                &standby_identity(),
                hello,
                None,
                || now,
            )
            .map(|feed| feed.restore)
            .map_err(|status| status.code())
    };
    // While the fence stands each hello meets its own rule.
    let term = held.term;
    let stands = leader.at;
    assert!(matches!(
        joins(&says(STANDBY, held, term), stands),
        Ok(Restore::No)
    ));
    assert!(matches!(
        joins(&says(STANDBY, lost, term), stands),
        Ok(Restore::Word(_))
    ));
    assert!(matches!(
        joins(&says(STANDBY, held, term + 1), stands),
        Err(Code::FailedPrecondition)
    ));
    // Once it closed, inside the wait for the hello, each is refused
    // alike: no feed is joined and no standby is told to re-sync.
    let past = leader.at + ElectionSettings::default().renew_deadline + Duration::from_millis(1);
    for (place, seen) in [(held, term), (lost, term), (held, term + 1)] {
        assert!(
            matches!(joins(&says(STANDBY, place, seen), past), Err(Code::Aborted)),
            "{place:?} under a floor of {seen}"
        );
    }
    // The principal is judged before the fence is read.
    for now in [stands, past] {
        assert!(matches!(
            joins(&says("controller-2", held, term), now),
            Err(Code::Unauthenticated)
        ));
    }
}

#[test]
fn a_tls_standby_must_prove_its_controller_id_before_the_leader_reads_its_term() {
    let leader = Leader::leading();
    let replication = leader.replication();
    let floors = Floors::default();
    let (door, said) = Said::door();
    floors.open(door);
    let names = ["", "::1", "NodeA", "*.replicas.test", STANDBY].map(str::to_owned);
    let identity = rcgen::generate_simple_self_signed(names).expect("a replica certificate");
    let peer = ReplicaIdentity::Certified(Arc::new(vec![identity.cert.into()]));
    let above = leader.term + 1;
    let join = |id: &str, term_seen| {
        let hello = proto::ReplicaHello {
            replica_id: id.to_owned(),
            term_seen,
            ..proto::ReplicaHello::default()
        };
        replication
            .joins(&floors, leader.term, &peer, &hello, None, || leader.at)
            .map(|_| ())
            .map_err(|status| status.code())
    };
    for id in [
        "",
        "::1",
        "controller-2",
        "nodea",
        "NodeA.",
        "one.replicas.test",
    ] {
        assert_eq!(join(id, above), Err(Code::Unauthenticated), "{id}");
    }
    assert!(said.terms().is_empty());
    assert_eq!(join("NodeA", leader.term), Ok(()));
    assert_eq!(join(STANDBY, leader.term), Ok(()));
    assert_eq!(join(STANDBY, above), Err(Code::FailedPrecondition));
    assert_eq!(said.terms(), [above]);
}

#[test]
fn a_tls_standby_can_use_a_literal_controller_id_that_is_not_a_hostname() {
    let certificate = |names| {
        rcgen::generate_simple_self_signed(names)
            .expect("a certificate")
            .cert
            .into()
    };
    let leaf = certificate(["127.0.0.2", "replica.1"].map(str::to_owned));
    let issuer = certificate(["127.0.0.3", "replica.2"].map(str::to_owned));
    let peer = ReplicaIdentity::Certified(Arc::new(vec![leaf, issuer]));
    assert!(peer.matches("replica.1"));
    assert!(peer.matches("127.0.0.2"));
    assert!(!peer.matches("replica.2"));
    assert!(!peer.matches("127.0.0.3"));
}

/// A hello that states a term above the leader's is refused in the words
/// it always was, and its term is said to the election through the floors'
/// one door: once a rising term, as a gateway's floor is. A term at or
/// under the leader's says nothing. A term past the believed range is
/// refused in the same words and says nothing.
#[test]
fn a_hello_above_the_leaders_term_says_its_term_to_the_election() {
    let leader = Leader::leading();
    leader.writes(2);
    let replication = leader.replication();
    let floors = Floors::default();
    let (door, said) = Said::door();
    floors.open(door);
    let held = leader.log.head();
    let term = leader.term;
    let says = |place: Position, seen: u64| proto::ReplicaHello {
        replica_id: STANDBY.to_owned(),
        last_applied_seq: place.seq,
        term_seen: seen,
        last_applied_term: place.term,
        ..Default::default()
    };
    let joins = |hello: &proto::ReplicaHello| {
        replication
            .joins(&floors, term, &standby_identity(), hello, None, || {
                leader.at
            })
            .map(|_| ())
            .map_err(|status| (status.code(), status.message().to_owned()))
    };
    let refusal = |seen: u64| {
        Err((
            Code::FailedPrecondition,
            format!("the standby has seen term {seen}, above this replica's {term}"),
        ))
    };
    // At the leader's term, and under it: a feed, and nothing said.
    assert_eq!(joins(&says(held, term)), Ok(()));
    assert_eq!(joins(&says(Position::default(), 0)), Ok(()));
    assert!(said.terms().is_empty());

    // Above it: the refusal stands as it was, and the term is said.
    let above = term + 3;
    assert_eq!(joins(&says(held, above)), refusal(above));
    assert_eq!(said.terms(), [above]);
    // Said once a rising term. A place applied under a later term was
    // seen under it: that term is the one said.
    assert_eq!(joins(&says(held, above)), refusal(above));
    assert!(said.terms().is_empty());
    let later = Position {
        term: above + 1,
        ..held
    };
    assert_eq!(joins(&says(later, term)), refusal(above + 1));
    assert_eq!(said.terms(), [above + 1]);

    // Past the believed range: the same refusal, and nothing said.
    let far = term + FLOOR_BELIEVED + 1;
    assert_eq!(joins(&says(held, far)), refusal(far));
    assert!(said.terms().is_empty());
}

/// A hello at the last believed term, the leader's term and the whole
/// believed range above it, is refused in the same words and says its term
/// to the election: the range holds its last term. It is the first hello to
/// say that term here: a floor as high as one said already is not said
/// again.
#[test]
fn a_hello_at_the_last_believed_term_says_its_term_to_the_election() {
    let leader = Leader::leading();
    leader.writes(2);
    let replication = leader.replication();
    let floors = Floors::default();
    let (door, said) = Said::door();
    floors.open(door);
    let held = leader.log.head();
    let term = leader.term;
    let last = term + FLOOR_BELIEVED;
    let hello = proto::ReplicaHello {
        replica_id: STANDBY.to_owned(),
        last_applied_seq: held.seq,
        term_seen: last,
        last_applied_term: held.term,
        ..Default::default()
    };
    let refused = replication
        .joins(&floors, term, &standby_identity(), &hello, None, || {
            leader.at
        })
        .map(|_| ())
        .map_err(|status| (status.code(), status.message().to_owned()));
    assert_eq!(
        refused,
        Err((
            Code::FailedPrecondition,
            format!("the standby has seen term {last}, above this replica's {term}"),
        ))
    );
    assert_eq!(said.terms(), [last]);
}

/// The word reaches the election's thread: a leader shown a hello above
/// its term leaves its lease at that word, and the next take stands above
/// the hello's term. Alone over its lease here, the replica takes again at
/// once, and its log leads the new term.
#[test]
fn a_leader_shown_a_hello_above_its_term_leaves_for_a_take_above_it() {
    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let elector = Elector::alone(IDENTITY, ElectionSettings::default())
        .expect("the default settings are in order");
    let fence = elector.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = election::start(elector, Arc::clone(&store), standing).expect("a thread");
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1) && store.term() == 1
    });
    let floors = Floors::default();
    floors.open(running.door());
    let replication = Replication::new(
        Arc::clone(&store),
        log,
        Arc::clone(&fence),
        holder(&store),
        Wakes::none(),
    );
    let hello = proto::ReplicaHello {
        replica_id: STANDBY.to_owned(),
        last_applied_seq: 0,
        term_seen: 4,
        last_applied_term: 0,
        ..Default::default()
    };
    let refused = replication
        .joins(&floors, 1, &standby_identity(), &hello, None, Instant::now)
        .map(|_| ())
        .map_err(|status| status.code());
    assert_eq!(refused, Err(Code::FailedPrecondition));
    until("the take above the hello's term", || {
        fence.leader_term(Instant::now()) == Some(5) && store.term() == 5
    });
    assert_eq!(store.followed(), None);
    running.stop();
    ended(running);
}

#[test]
fn a_standby_is_fed_no_further_than_its_backlog_and_cut_a_beat_after_it_fills() {
    let leader = Leader::leading();
    leader.writes(1_000);
    let mut feed = leader.feed(START, 300);
    // One batch, then the 44 events of room the bound leaves.
    assert_eq!(batch(feed.look(leader.at)).events.len(), 256);
    let rest = batch(feed.look(leader.at));
    assert_eq!((rest.first_seq, rest.events.len()), (257, 44));
    // A full backlog is read no further. It waits one beat for an
    // acknowledgement, then the standby is told to re-sync.
    assert!(matches!(feed.look(leader.at), Step::Idle));
    assert_eq!(feed.next_look, leader.at + BEAT);
    let short = leader.at + BEAT - Duration::from_millis(1);
    assert!(matches!(feed.look(short), Step::Idle));
    assert_eq!(feed.next_look, leader.at + BEAT);
    assert_eq!(feed.place.seq, 300);
    assert!(matches!(
        resync(&mut feed, leader.at + BEAT),
        Why::Backlog(_)
    ));

    // An acknowledgement makes room, and the wait starts again at the
    // look that finds the backlog full.
    let mut feed = leader.feed(START, 300);
    assert_eq!(batch(feed.look(leader.at)).events.len(), 256);
    assert_eq!(batch(feed.look(leader.at)).events.len(), 44);
    assert!(matches!(feed.look(leader.at), Step::Idle));
    feed.ack(100);
    let later = leader.at + BEAT;
    let more = batch(feed.look(later));
    assert_eq!((more.first_seq, more.events.len()), (301, 100));
    assert!(matches!(feed.look(later), Step::Idle));
    assert_eq!(feed.next_look, later + BEAT, "the wait starts again");
    let short = later + BEAT - Duration::from_millis(1);
    assert!(matches!(feed.look(short), Step::Idle));
    assert!(matches!(resync(&mut feed, later + BEAT), Why::Backlog(_)));

    // One event acknowledged is room for one.
    let mut feed = leader.feed(START, 300);
    assert_eq!(batch(feed.look(leader.at)).events.len(), 256);
    assert_eq!(batch(feed.look(leader.at)).events.len(), 44);
    feed.ack(1);
    let one = batch(feed.look(leader.at));
    assert_eq!((one.first_seq, one.events.len()), (301, 1));
    assert!(matches!(feed.look(leader.at), Step::Idle));

    // An ack never runs past what was sent.
    let mut feed = leader.feed(START, 300);
    assert_eq!(batch(feed.look(leader.at)).events.len(), 256);
    feed.ack(u64::MAX);
    assert_eq!(feed.acked, 256);
    assert_eq!(batch(feed.look(leader.at)).first_seq, 257);
    // An older acknowledgement moves nothing back.
    feed.ack(100);
    assert_eq!(feed.acked, 256);
}

#[test]
fn a_bound_under_one_batch_is_fed_in_its_own_steps_to_the_head() {
    let leader = Leader::leading();
    // The take, the registration and a thousand generations against a
    // bound of 64, each batch acknowledged.
    leader.writes(1_000);
    let mut feed = leader.feed(START, 64);
    let mut sent = 0;
    for _ in 0..64 {
        match feed.look(leader.at) {
            Step::Batch(batch) => {
                assert_eq!(batch.first_seq, sent + 1);
                assert!(batch.events.len() <= 64, "{}", batch.events.len());
                sent += batch.events.len() as u64;
                feed.ack(sent);
            }
            Step::Idle => break,
            other @ Step::Close(_) => panic!("a batch or the head, not {other:?}"),
        }
    }
    assert_eq!(sent, 1_002);
}

#[test]
fn a_batch_of_wide_replacements_is_cut_at_one_message() {
    let leader = Leader::leading();
    // 257 registrations of one worker, each a later incarnation of a row
    // that holds three labels at a value's bound: an event carries the
    // row it replaced beside the row it wrote.
    for incarnation in 1..=257 {
        leader.registers(WorkerFacts {
            key: "http://a:8000".to_owned(),
            engine: "http://a:8000".to_owned(),
            incarnation,
            models: vec!["m".to_owned()],
            dp_size: 1,
            labels: ["a", "b", "c"]
                .map(|key| (key.to_owned(), "v".repeat(4_096)))
                .into(),
            ..WorkerFacts::default()
        });
    }
    let mut feed = leader.feed(START, RING);
    let mut sizes = Vec::new();
    let mut next = 1;
    for _ in 0..8 {
        match feed.look(leader.at) {
            Step::Batch(batch) => {
                assert_eq!(batch.first_seq, next, "a batch starts where the last ended");
                next += batch.events.len() as u64;
                sizes.push(batch.encoded_len());
            }
            Step::Idle => break,
            other @ Step::Close(_) => panic!("a batch or the head, not {other:?}"),
        }
    }
    // Every event was sent. Together they weigh more than one message
    // and less than two: two batches, each one the transport reads.
    assert_eq!(next, 259);
    let whole: usize = sizes.iter().sum();
    assert!(
        (MESSAGE_BYTES..2 * MESSAGE_BYTES).contains(&whole),
        "{whole}"
    );
    assert_eq!(sizes.len(), 2, "{sizes:?}");
    assert!(sizes.iter().all(|size| *size <= MESSAGE_BYTES), "{sizes:?}");
}

#[test]
fn a_batch_stops_at_its_bound_to_the_byte_and_holds_its_first_event_whatever_it_weighs() {
    let leader = Leader::leading();
    // The take, the registration and three generations: five events.
    leader.writes(3);
    let mut entries = Vec::new();
    let read = leader.log.read(START, Log::BATCH, &mut entries);
    assert!(read.is_ok());
    let first = entries.first().expect("the take's event").at;
    let head = leader.log.head();
    let (all, last) =
        fitting(first, head.seq, &entries, usize::MAX, None, None).expect("no copies");
    assert_eq!((all.len(), last), (5, head));
    // What a batch of the first `count` events weighs on the wire.
    let weighs = |count: usize| {
        proto::ReplicationBatch {
            first_seq: first.seq,
            term: first.term,
            events: all.iter().take(count).cloned().collect(),
            resync_required: false,
            snapshot: None,
            head_seq: head.seq,
            // The widest take a frame states.
            acquired_at_micros: u64::MAX,
            acquired_by: String::new(),
            acquired_term: u64::MAX,
        }
        .encoded_len()
    };
    for count in 2..=5 {
        let (fits, last) =
            fitting(first, head.seq, &entries, weighs(count), None, None).expect("no copies");
        assert_eq!(fits.len(), count);
        assert_eq!(last.seq, first.seq + count as u64 - 1);
        let (short, _) =
            fitting(first, head.seq, &entries, weighs(count) - 1, None, None).expect("no copies");
        assert_eq!(short.len(), count - 1, "one byte under {count} events");
    }
    // No bound is under the first event: a batch always moves the place.
    let (alone, last) = fitting(first, head.seq, &entries, 0, None, None).expect("no copies");
    assert_eq!((alone.len(), last), (1, first));
}

#[test]
fn a_standby_that_joins_far_along_owes_nothing_it_applied() {
    let leader = Leader::leading();
    leader.writes(1_000);
    // 900 events applied and a bound of 64: the bound counts from the
    // standby's place.
    let place = Position {
        seq: 900,
        term: leader.term,
    };
    let mut feed = joined(
        &leader.replication(),
        STANDBY,
        leader.term,
        place,
        64,
        leader.at,
    );
    assert!(matches!(feed.restore, Restore::No));
    assert_eq!(feed.acked, 900);
    // The room is the bound's own: 64 events, not the batch's 256.
    let first = batch(feed.look(leader.at));
    assert_eq!((first.first_seq, first.events.len()), (901, 64));
}

#[test]
fn a_hello_joins_where_the_log_holds_its_place_under_a_term() {
    // Written before the take: positions under no term, which the log
    // holds and no standby may stand at.
    let leader = Leader::elected();
    leader.writes(1);
    leader.store.set_term(leader.term);
    let head = leader.log.head();
    let join = |place| {
        joined(
            &leader.replication(),
            STANDBY,
            leader.term,
            place,
            0,
            leader.at,
        )
    };
    assert!(matches!(join(head).restore, Restore::No));
    assert!(matches!(join(START).restore, Restore::No));
    for place in [
        Position { seq: 1, term: 0 },
        Position {
            seq: head.seq + 1,
            ..head
        },
        Position {
            term: head.term + 1,
            ..head
        },
    ] {
        // The word is owed, and the feed's first look says it.
        let mut feed = join(place);
        assert!(
            matches!(feed.restore, Restore::Word(why) if why == Why::Place(place)),
            "{place:?} is no place to join at"
        );
        assert_eq!(resync(&mut feed, leader.at), Why::Place(place));
    }
}

/// A shared lease whose record was lost counts its terms again, so two
/// runs lead under one term. Each run's log starts after a number of
/// its own: a standby's place of the run before, or a watcher's, names
/// no write of this run and is told to start again, where one count of
/// places would have continued it.
#[test]
fn a_place_of_the_run_before_under_an_equal_term_is_told_to_start_again() {
    let run = || {
        let leader = Leader::over(journaled(&LeasePlace::File("shared".into()), 1));
        leader.store.set_term(leader.term);
        leader.writes(3);
        leader
    };
    let (before, after) = (run(), run());
    let held = before.log.head();
    let head = after.log.head();
    assert_eq!(held.term, head.term, "one term, two runs");
    let join = |place| {
        joined(
            &after.replication(),
            STANDBY,
            after.term,
            place,
            0,
            after.at,
        )
    };
    match join(held).restore {
        Restore::Word(why) => assert_eq!(why, Why::Place(held)),
        _ => panic!("{held:?} is a place of the run before, this run's head is {head:?}"),
    }
    assert!(matches!(join(head).restore, Restore::No));
    // The log is a watcher's judge as well, and a generation's place is
    // one it holds: this run's head, and no place of the run before.
    assert!(after.log.holds(head), "{head:?}");
    assert!(!after.log.holds(held), "{held:?}");

    // A standby that applied nothing names no place of either run: it
    // stands at this run's first place and reads its writes from there.
    let first = after.log.first().expect("every write is retained");
    assert_eq!(first.term, 0, "{first:?}");
    let mut feed = join(START);
    assert!(matches!(feed.restore, Restore::No));
    assert_eq!(feed.place, first);
    let sent = batch(feed.look(after.at));
    assert_eq!((sent.first_seq, sent.term), (first.seq + 1, after.term));
    assert_eq!(
        cases(&sent),
        [
            "term",
            "membership",
            "generation",
            "generation",
            "generation"
        ]
    );
    // Position zero under a named term states a place, and no run wrote
    // one there: it is no standby that applied nothing.
    let named = Position {
        seq: 0,
        term: head.term,
    };
    assert!(matches!(join(named).restore, Restore::Word(_)));
    // A log that restarted at a snapshot's place is no longer its
    // store's whole history: that standby starts from a snapshot.
    after
        .log
        .restart(Position {
            seq: head.seq + 9,
            term: head.term + 1,
        })
        .expect("a place the log takes");
    assert!(matches!(join(START).restore, Restore::Word(_)));
}

#[test]
fn a_bound_of_zero_is_the_logs_own_and_no_bound_is_above_it() {
    let leader = Leader::leading();
    let bound = |asked| {
        joined(
            &leader.replication(),
            STANDBY,
            leader.term,
            START,
            asked,
            leader.at,
        )
        .backlog
    };
    assert_eq!(bound(0), RING);
    assert_eq!(bound(300), 300);
    assert_eq!(bound(u32::MAX), RING);
}

#[test]
fn a_feed_ends_when_its_replica_leads_again_under_a_later_term() {
    let mut leader = Leader::leading();
    leader.writes(1);
    let mut feed = leader.feed(START, RING);
    // The lease is given up and taken again: a later term.
    assert!(leader.elector.release().expect("the lease's own store"));
    let Ok(TickOutcome::Acquired { term }) = leader.elector.tick(leader.at) else {
        panic!("a released lease is taken at the next tick");
    };
    assert!(term > leader.term);
    match feed.look(leader.at) {
        Step::Close(status) => assert_eq!(status.code(), Code::Aborted),
        other => panic!("the stream's end, not {other:?}"),
    }
}

#[test]
fn every_frame_states_the_logs_head_as_its_look_found_it() {
    let leader = Leader::leading();
    // The take, the registration and 300 generations: more than a batch.
    leader.writes(300);
    let head = leader.log.head();
    let ends = |batch: &proto::ReplicationBatch| batch.first_seq + batch.events.len() as u64 - 1;
    let mut feed = leader.feed(START, RING);
    // A batch short of the head states a head past its last event: a
    // standby that applied it is not there yet.
    let first = batch(feed.look(leader.at));
    assert_eq!(first.events.len(), Log::BATCH);
    assert!(ends(&first) < head.seq);
    assert_eq!(first.head_seq, head.seq);
    // The batch that ends at the head states its own last position,
    let second = batch(feed.look(leader.at));
    assert_eq!((ends(&second), second.head_seq), (head.seq, head.seq));
    // and the heartbeat the position before its own.
    let beat = batch(feed.look(leader.at + BEAT));
    assert!(beat.events.is_empty());
    assert_eq!((beat.first_seq - 1, beat.head_seq), (head.seq, head.seq));
    // The word to re-sync and a snapshot's part read no event of the
    // log: each states the head of its own instant.
    let nowhere = Position {
        seq: head.seq + 9,
        term: head.term,
    };
    let mut lost = leader.feed(nowhere, RING);
    let word = batch(lost.look(leader.at));
    assert!(word.resync_required);
    assert_eq!(word.head_seq, head.seq);
    let part = batch(lost.look(leader.at));
    assert!(part.snapshot.is_some());
    assert_eq!(part.head_seq, head.seq);
}

#[test]
fn a_batch_puts_the_heartbeat_off_a_second() {
    let leader = Leader::leading();
    let mut feed = leader.feed(START, RING);
    // The take's own event, sent 600 ms after the hello.
    let sent = leader.at + Duration::from_millis(600);
    assert!(!batch(feed.look(sent)).events.is_empty());
    // A second after the hello, 600 ms after the batch: silent still.
    assert!(matches!(
        feed.look(leader.at + Duration::from_millis(1_200)),
        Step::Idle
    ));
    assert!(batch(feed.look(sent + BEAT)).events.is_empty());
}

#[test]
fn a_place_the_log_does_not_hold_is_told_to_resync() {
    let leader = Leader::leading();
    leader.writes(4);
    let held = leader.log.head();
    for place in [
        Position {
            term: held.term + 1,
            ..held
        },
        Position {
            seq: held.seq + 1,
            ..held
        },
    ] {
        let mut feed = leader.feed(place, RING);
        assert_eq!(resync(&mut feed, leader.at), Why::Place(place));
    }
    assert!(matches!(
        leader.feed(held, RING).look(leader.at),
        Step::Idle
    ));
}

/// A place past the head of `leader`'s log: one its log does not hold.
fn past_the_head(leader: &Leader) -> Position {
    let head = leader.log.head();
    Position {
        seq: head.seq + 9,
        ..head
    }
}

#[test]
fn events_written_under_no_term_are_never_sent() {
    let leader = Leader::elected();
    // The store wrote before the take reached it.
    leader.writes(1);
    leader.store.set_term(leader.term);
    let mut feed = leader.feed(START, RING);
    assert_eq!(resync(&mut feed, leader.at), Why::NoTerm);
}

/// The rows and the load rows the parts hold together, in their order.
fn whole(sent: &[proto::ReplicationBatch]) -> (Vec<proto::WorkerRow>, Vec<proto::LoadSample>) {
    let parts = sent.iter().filter_map(|batch| batch.snapshot.as_ref());
    let rows = parts.clone().flat_map(|part| part.workers.clone());
    let loads = parts.flat_map(|part| part.loads.clone());
    (rows.collect(), loads.collect())
}

#[test]
fn a_silent_second_is_answered_with_the_heartbeat_at_the_head() {
    let leader = Leader::leading();
    leader.writes(1);
    let mut feed = leader.feed(START, RING);
    let sent = batch(feed.look(leader.at));
    let head = leader.log.head();
    assert_eq!(sent.first_seq + sent.events.len() as u64 - 1, head.seq);
    // Silent under a second: nothing. At the second: the heartbeat.
    let second = leader.at + BEAT;
    assert!(matches!(
        feed.look(second - Duration::from_millis(1)),
        Step::Idle
    ));
    let beat = batch(feed.look(second));
    assert_eq!((beat.first_seq, beat.term), (head.seq + 1, head.term));
    assert!(beat.events.is_empty() && !beat.resync_required);
    assert_eq!(feed.place, head, "a heartbeat moves no place");
    // The next is a second after it, and a write is sent at once.
    assert!(matches!(
        feed.look(second + Duration::from_millis(1)),
        Step::Idle
    ));
    leader.writes(0);
    let next = batch(feed.look(second + Duration::from_millis(2)));
    assert_eq!((next.first_seq, next.events.len()), (head.seq + 1, 1));
}

#[test]
fn a_leader_that_has_not_written_under_its_term_is_not_yet_served() {
    let leader = Leader::elected();
    let refused = leader
        .replication()
        .cut(leader.term)
        .expect_err("the take has not reached the store");
    assert_eq!(refused.code(), Code::Unavailable);
    assert!(
        refused.message().contains("not yet written under term 1"),
        "{}",
        refused.message()
    );
    // A replica that led before: its log leads the earlier term still,
    // and has seen no term as high as the later take's.
    leader.store.set_term(leader.term);
    let refused = leader
        .replication()
        .cut(leader.term + 1)
        .expect_err("the later take has not reached the store");
    assert_eq!(refused.code(), Code::Unavailable);
    assert!(
        refused.message().contains("not yet written under term 2"),
        "{}",
        refused.message()
    );
}

#[test]
fn a_leader_whose_take_started_no_term_in_its_log_serves_no_standby() {
    // The log followed term 7 before the take of term 1. The answer is
    // one before the store is told the take and after it: no write of
    // that take starts the term.
    let leader = Leader::elected();
    leader
        .log
        .restart(Position { seq: 9, term: 7 })
        .expect("a place the log takes");
    for told in [false, true] {
        if told {
            leader.store.set_term(leader.term);
        }
        let refused = leader
            .replication()
            .cut(leader.term)
            .expect_err("its writes stand under no term");
        assert_eq!(refused.code(), Code::Unavailable);
        let said = refused.message();
        assert!(
            said.contains("took term 1") && said.contains("followed term 7"),
            "the store told its take: {told}: {said}"
        );
    }

    // The same where the store holds the followed term, as a standby
    // that applied that term's start does: a take does not lower it,
    // and the refusal names both terms, never a write still to come.
    let leader = Leader::elected();
    leader
        .log
        .restart(Position { seq: 9, term: 7 })
        .expect("a place the log takes");
    leader.store.set_term(7);
    leader.store.set_term(leader.term);
    assert_eq!(leader.store.term(), 7);
    let refused = leader
        .replication()
        .cut(leader.term)
        .expect_err("its writes stand under no term");
    assert_eq!(refused.code(), Code::Unavailable);
    let said = refused.message();
    assert!(
        said.contains("took term 1") && said.contains("followed term 7"),
        "{said}"
    );
}

#[test]
fn a_store_under_a_later_term_than_the_calls_serves_no_call() {
    // The store took term 7 after the take of term 1 and its log
    // followed neither: a call admitted under term 1 is told so.
    let leader = Leader::leading();
    leader.writes(1);
    leader.store.set_term(7);
    let replication = leader.replication();
    let refused = replication.serves(leader.term).expect_err("a later take");
    assert_eq!(refused.code(), Code::Unavailable);
    let said = refused.message();
    assert!(
        said.contains("under term 7") && said.contains("a later take than term 1"),
        "{said}"
    );
    let refused = replication.cut(leader.term).expect_err("a later take");
    assert_eq!(refused.code(), Code::Unavailable);
    // The later term's own call is served, at that take's place.
    let served = replication.cut(7).expect("the later term's snapshot");
    assert_eq!(served.at.term, 7);
}

#[test]
fn a_controller_whose_lease_lives_in_its_process_serves_no_standby() {
    let leader = Leader::elected();
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    store.set_term(leader.term);
    assert!(log.alone());
    let cut_from = holder(&store);
    let refused = Replication::new(store, log, leader.elector.fence(), cut_from, Wakes::none())
        .cut(leader.term)
        .expect_err("no standby follows it");
    assert_eq!(refused.code(), Code::FailedPrecondition);
    assert_eq!(
        refused.message(),
        "this controller's lease lives in its own process: no standby follows it"
    );
}

#[test]
fn a_controller_under_a_shared_lease_serves_a_standby_from_a_log_of_the_watched_kinds() {
    let leader = Leader::elected();
    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    store.set_term(leader.term);
    // The lease's place alone says whether a standby may follow the
    // log.
    assert!(!log.alone());
    let head = log.head();
    let cut_from = holder(&store);
    let cut = Replication::new(store, log, leader.elector.fence(), cut_from, Wakes::none())
        .cut(leader.term)
        .expect("a standby may follow it");
    assert_eq!(cut.at, head);
}

/// The stock door over the leader's store.
fn door(leader: &Leader) -> Arc<Generations> {
    let catalog = Arc::new(registry::StageRegistry::builtin());
    Arc::new(Generations::new(Arc::clone(&leader.store), catalog))
}

/// The generation an event states.
fn generation(event: &proto::ReplicationEvent) -> proto::GenerationEvent {
    match &event.event {
        Some(Sent::Generation(told)) => told.clone(),
        other => panic!("a generation, not {other:?}"),
    }
}

#[test]
fn a_stream_sends_a_generation_with_the_document_its_door_holds() {
    use crate::service::controller::policy::generations::{
        tests::{LEAST_LOAD, RANDOM},
        Format,
    };

    let leader = Leader::leading();
    let documents = door(&leader);
    let apply = |document: &str| documents.apply(document.into(), Format::Yaml);
    apply(RANDOM).expect("a valid document");
    apply(LEAST_LOAD).expect("a changed document");
    let mut feed = leader.feed(START, RING);
    feed.source = feed.source.telling(Arc::clone(&documents));
    let sent = batch(feed.look(leader.at));
    assert_eq!(cases(&sent), ["term", "generation", "generation"]);
    // The first stood no longer at the send: its number alone.
    assert_eq!(generation(&sent.events[1]), worker_wire::generation_told(1));
    assert_eq!(Some(generation(&sent.events[2])), documents.standing_sent());
    // A source with no door sends each by its number alone.
    let sent = batch(leader.feed(START, RING).look(leader.at));
    assert_eq!(generation(&sent.events[2]), worker_wire::generation_told(2));
}

#[test]
fn a_snapshots_first_part_states_the_generation_that_stands_at_its_send() {
    use crate::service::controller::policy::generations::{tests::LEAST_LOAD, Format};

    let leader = Leader::leading();
    let documents = door(&leader);
    leader.writes_a_page_and_one();
    let lost = past_the_head(&leader);
    let mut feed = leader.feed(lost, RING);
    feed.source = feed.source.telling(Arc::clone(&documents));
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    // No document is held: the part states none.
    let rows = batch(feed.look(leader.at));
    let part = rows.snapshot.as_ref().expect("the rows' part");
    assert_eq!((part.part, part.generation.as_ref()), (0, None));
    // Applied inside the restore: the parts behind the first state none.
    documents
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let rest = batch(feed.look(leader.at));
    let part = rest.snapshot.as_ref().expect("the rows' second part");
    assert_eq!((part.part, part.generation.as_ref()), (1, None));
    // The log follows from the cut's place, the generation's event in it.
    let next = batch(feed.look(leader.at));
    assert_eq!(cases(&next), ["generation"]);
    assert_eq!(Some(generation(&next.events[0])), documents.standing_sent());

    // A restore that starts behind the apply states it on its first part.
    let mut feed = leader.feed(past_the_head(&leader), RING);
    feed.source = feed.source.telling(Arc::clone(&documents));
    resync(&mut feed, leader.at);
    let rows = batch(feed.look(leader.at));
    let part = rows.snapshot.as_ref().expect("the rows' part");
    assert_eq!(part.part, 0);
    assert_eq!(
        part.generation.as_deref(),
        documents.standing_sent().as_ref()
    );
}

/// A leader's first copy as the holder of its worker objects cuts it:
/// its place, which is the log's head, and its rows.
fn first_copy(leader: &Leader, objects: &Objects<Members>) -> (Position, Vec<WorkerRow>) {
    let cut = objects.checkpoint(&leader.store);
    assert_eq!(cut.at, leader.log.head(), "a copy stands at the log's head");
    (cut.at, cut.rows)
}

/// A first copy is cut in the turn of the worker objects' holder, which
/// every writer of a row's facts holds to the journal's telling. A
/// generation's apply moves the log's place with no turn of the holder.
/// It changes no row: a copy cut behind it holds every row, at the new
/// place.
#[test]
fn a_copy_behind_a_generations_apply_holds_every_row_at_the_new_place() {
    use crate::service::controller::policy::generations::{tests::LEAST_LOAD, Format};

    let leader = Leader::leading();
    leader.writes_a_page_and_one();
    let objects = leader.objects();
    let (before, rows) = first_copy(&leader, &objects);
    assert_eq!(rows.len(), 129);
    door(&leader)
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let (behind, held) = first_copy(&leader, &objects);
    assert!(behind.seq > before.seq, "the apply moved the place");
    assert_eq!(held, rows);
}

/// A term's start moves the log's place with no turn of the holder, and
/// changes no row either.
#[test]
fn a_copy_behind_a_terms_start_holds_every_row_under_the_new_term() {
    let leader = Leader::leading();
    leader.writes_a_page_and_one();
    let objects = leader.objects();
    let (before, rows) = first_copy(&leader, &objects);
    let later = leader.term + 1;
    leader.store.set_term(later);
    let (behind, held) = first_copy(&leader, &objects);
    assert_eq!((before.term, behind.term), (leader.term, later));
    assert_eq!(held, rows);
}

/// A status tell takes no turn of the holder. It changes no fact of a
/// row, and a copy reads the told statuses with the place in one hold of
/// the store's lock: a copy cut behind the tell stands at the tell's
/// place and holds its status.
#[test]
fn a_copy_behind_a_status_tell_holds_the_told_status_at_its_place() {
    let leader = Leader::leading();
    let id = leader.writes(0);
    let objects = leader.objects();
    let (before, rows) = first_copy(&leader, &objects);
    let [row] = rows.as_slice() else {
        panic!("one row was written");
    };
    assert_eq!(row.status, WorkerStatus::Pending);
    // The store's entry a holder's tell ends in, with no turn here: the
    // models are the row's, as a holder reads them off its object.
    let (ready, models) = (WorkerStatus::Ready, row.facts.models.as_slice().into());
    let word = LeadWord::FREE;
    let told = leader
        .store
        .status_told(id, ready, row.revision, word, Some(models));
    assert!(told.moved().is_some(), "the store took the status");
    let (behind, held) = first_copy(&leader, &objects);
    assert!(behind.seq > before.seq, "the tell moved the place");
    let told = WorkerRow {
        status: ready,
        ..row.clone()
    };
    assert_eq!(held, [told]);
}

/// A status entry names the models its worker object served at the
/// write, and no row: the holder reads them under the object's lock
/// and hands them ahead of the store's. A row whose models change in
/// place behind a told status leaves that entry as it was told, and
/// the row's next status names the new ones.
#[test]
fn a_status_entry_names_the_models_its_row_served_at_the_write() {
    let leader = Leader::leading();
    let id = leader.writes(0);
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    // The row's models change in place, and its object moves again.
    let stood = leader.objects.read_row(id).expect("the row");
    let mut wider = stood.facts;
    wider.models.push("n".to_owned());
    assert_eq!(leader.registers(wider), id, "a change in place");
    stand(&leader.objects, &leader.store, id, WorkerStatus::NotReady);
    let mut entries = Vec::new();
    leader
        .log
        .read(START, Log::BATCH, &mut entries)
        .expect("the log holds its start");
    let statuses = entries.iter().filter_map(|entry| match &entry.event {
        Written::Status { to, models, .. } => Some((*to, models.to_vec())),
        Written::Member { .. }
        | Written::Term
        | Written::Generation { .. }
        | Written::RateLimits { .. } => None,
    });
    let (m, n) = ("m".to_owned(), "n".to_owned());
    let told = [
        (WorkerStatus::Ready, vec![m.clone()]),
        (WorkerStatus::NotReady, vec![m, n]),
    ];
    assert_eq!(statuses.collect::<Vec<_>>(), told);
}

/// A standby's stream on a replica's `Replicate`, with no transport under
/// it: its feed, for a case of the service's.
pub(in crate::service::controller) struct Stood(Feed);

impl Stood {
    /// The stream of `standby` under `term`, joined at the log's head: the
    /// hello's place is the standby's own word that it holds the head.
    pub(in crate::service::controller) fn at_the_head(
        replication: &Replication,
        standby: &str,
        term: u64,
    ) -> Self {
        let head = replication.log.head();
        Self(joined(replication, standby, term, head, 0, Instant::now()))
    }

    /// The stream of `standby` under `term`, joined before every write: it
    /// stands, and its standby has said nothing of the head.
    pub(in crate::service::controller) fn behind(
        replication: &Replication,
        standby: &str,
        term: u64,
    ) -> Self {
        Self(joined(replication, standby, term, START, 0, Instant::now()))
    }

    /// One look now: the status the stream ends under, or `None` where the
    /// look ends nothing.
    pub(in crate::service::controller) fn ended(&mut self) -> Option<Status> {
        end_of(&mut self.0, Instant::now())
    }
}

/// How a look at `at` ends the stream: the status, or `None` where the
/// look ends nothing.
fn end_of(feed: &mut Feed, at: Instant) -> Option<Status> {
    match feed.look(at) {
        Step::Close(status) => Some(status),
        Step::Idle | Step::Batch(_) => None,
    }
}

/// Every frame of a feed states the take its leader led at the join, as
/// the lease record states it. A take of the lease again comes under a
/// new term: the feed of the last one is closed at its next look, before
/// any frame, and a feed joined under the new term states the new take.
#[test]
fn every_frame_of_a_feed_states_the_take_it_joined_under() {
    let mut leader = Leader::leading();
    leader.writes(3);
    let replication = leader.replication();
    let take = leader
        .elector
        .observed()
        .expect("the take")
        .acquired_at_micros;
    assert_ne!(take, 0);
    let mut feed = joined(&replication, STANDBY, leader.term, START, 0, leader.at);
    let events = batch(feed.look(leader.at));
    assert!(!events.events.is_empty());
    assert_eq!(events.acquired_at_micros, take, "a batch of events");
    let beat = batch(feed.look(leader.at + BEAT));
    assert!(beat.events.is_empty());
    assert_eq!(beat.acquired_at_micros, take, "a heartbeat");
    // The lease is left and taken again.
    let again = leader.at + Duration::from_secs(1);
    assert!(leader.elector.release().expect("the release"));
    let took = leader.elector.tick(again).expect("the take again");
    let TickOutcome::Acquired { term } = took else {
        panic!("taken again, not {took:?}");
    };
    assert!(term > leader.term);
    assert!(
        matches!(feed.look(again), Step::Close(_)),
        "the last take's feed"
    );
    let retaken = leader
        .elector
        .observed()
        .expect("the take")
        .acquired_at_micros;
    assert_ne!(retaken, take);
    let mut next = joined(&replication, STANDBY, term, START, 0, again);
    assert_eq!(batch(next.look(again)).acquired_at_micros, retaken);
}

/// A hello admitted before a late renewal joins a feed that states the
/// take the admission read: the renewal opens a new window after the
/// hello's instant, and no second read of the fence finds none.
#[test]
fn a_feed_admitted_before_a_late_renewal_states_its_take() {
    let mut leader = Leader::leading();
    leader.writes(1);
    let replication = leader.replication();
    let take = leader
        .elector
        .observed()
        .expect("the take")
        .acquired_at_micros;
    let deadline = ElectionSettings::default().renew_deadline;
    let hello = leader.at + deadline - Duration::from_millis(100);
    let admitted = leads(&replication.fence, leader.term, hello).expect("admitted");
    // The renewal lands past the window the hello was admitted in.
    let late = leader.at + deadline + Duration::from_millis(500);
    let renewed = leader.elector.tick(late).expect("the renewal");
    assert!(
        matches!(renewed, TickOutcome::Renewed { .. }),
        "{renewed:?}"
    );
    assert_eq!(replication.fence.leader_term(hello), None);
    let mut feed = Feed::join(
        &replication,
        STANDBY,
        leader.term,
        admitted,
        &proto::ReplicaHello::default(),
        hello,
    );
    assert_eq!(batch(feed.look(late)).acquired_at_micros, take);
}

/// A take the log rejects leads nothing, so no feed is admitted under it
/// and no frame states its stamp. After a hand-over and a take the log
/// starts, a standby is synced with that take's frames alone.
#[test]
fn a_take_the_log_rejects_admits_no_feed_and_syncs_no_standby() {
    use crate::service::{
        controller::replication::standby::Lag,
        elector::{MemoryLease, Take},
    };
    let lease = MemoryLease::new();
    let mut a = Elector::new(
        Box::new(lease.clone()),
        IDENTITY,
        ElectionSettings::default(),
    )
    .expect("valid settings");
    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let replication = Replication::new(
        Arc::clone(&store),
        log,
        a.fence(),
        holder(&store),
        Wakes::none(),
    );
    let (writer, lag) = Lag::new(Duration::from_secs(10));
    writer.follow();
    // z's release: the next take has no holder to wait for, so a lead
    // would open at once.
    let mut z = Elector::new(
        Box::new(lease.clone()),
        "z@host:9",
        ElectionSettings::default(),
    )
    .expect("valid settings");
    let at = Instant::now() + Duration::from_secs(3);
    z.lead_at(at);
    assert!(z.release().expect("z's release"));
    let rejected = a.tick_taking(at, |_| false).expect("the take");
    assert_eq!(rejected, TickOutcome::Acquired { term: 2 });
    let refused = a.observed().expect("the take").acquired_at_micros;
    for late in [0, 1, 3, 10] {
        let look = at + Duration::from_secs(late);
        assert!(leads(&replication.fence, 2, look).is_err(), "{late} s on");
    }
    // The hand-over, then a take the log starts: a take that never led
    // hands its wait on, so the next take waits it out.
    assert!(a.release().expect("the release"));
    let (mut again, mut took) = (at, None);
    for step in 1..=10 {
        again = at + Duration::from_secs(step);
        let tick = a.tick_taking(again, |term| {
            store.set_term(term);
            true
        });
        if let TickOutcome::Acquired { term } = tick.expect("a step") {
            took = Some(term);
            break;
        }
    }
    assert_eq!(took, Some(3));
    let real = a.observed().expect("the take").acquired_at_micros;
    assert_ne!(real, refused);
    let take = leads(&replication.fence, 3, again).expect("the take leads");
    assert_eq!(take.stamp, real);
    let mut feed = Feed::join(
        &replication,
        STANDBY,
        3,
        take,
        &proto::ReplicaHello::default(),
        again,
    );
    let frame = batch(feed.look(again + BEAT));
    assert_eq!(frame.acquired_at_micros, real);
    let of = |stamp| Take {
        holder: IDENTITY.to_owned(),
        stamp,
    };
    writer.follow_take(&of(frame.acquired_at_micros), frame.acquired_term);
    writer.applied(again);
    lag.tell(Some((&of(real), 3)));
    assert!(!lag.unsynced_at(again));
    lag.tell(Some((&of(refused), 2)));
    assert!(lag.unsynced_at(again), "the rejected take");
}
