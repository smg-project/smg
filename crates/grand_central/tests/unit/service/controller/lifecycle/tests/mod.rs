mod breaker;
mod kept_stages;
mod lease_on_file;
mod pair_on_file;
mod restored;
mod restored_pairs;
mod second_lead;

use std::{
    cell::RefCell,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use tonic::{Code, Status};

use super::{
    class, dispatch, dispatched, outcome, reason, release, released, side, tells, told, OwnFailed,
};
use crate::{
    document::spec::{AppliedSpec, Assignment, PolicySpec, Recovery, RulePlaced},
    engine::{
        decision::{Decision, Pair, Target, Targets},
        framework::{Picker, TieBand},
        sticky_sessions::{Claim, SessionRule, SessionSides, SessionVerdict},
        view::{
            Candidate, Health, LoadRow, Phase, RequestFacts, Role, Session, WireModes, WorkerId,
        },
        Constraints, PoolFacts, Scratch,
    },
    policies::random::Random,
    service::{
        controller::{
            decision_slots::tests::{holder, ready},
            gateways::tests::lease,
        },
        proto::{
            self,
            completed::Class,
            released::{Reason, What},
        },
    },
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
    store::{
        memory::seam, DecodeSide, GatewayId, Hand, LeaseRecord, LeaseState, MemoryStore,
        PickRecord, WorkerFacts,
    },
    tracking::{
        lease::{
            Dispatch, EventKind, EventSet, Lease, LeaseId, Outcome, ReleaseReason, Side,
            TransportClass,
        },
        rank_credit::MAX_PREFILL_WINDOW_MICROS,
        DispatchCredit,
    },
    worker_host::Objects,
};

const A: GatewayId = GatewayId(11);
const B: GatewayId = GatewayId(12);
const KEY: Session = Session::from_raw(41);
/// The fixtures claim keys by hand because their specs have no sessions rule.
/// An hour of idle time keeps those entries live throughout each case.
const IDLES: SessionRule = SessionRule {
    assignment: Assignment::Delegate,
    inflight_cap: 0,
    ttl_micros: Some(3_600_000_000),
    sweep_micros: 60_000_000,
    recovery: Recovery::Original,
    rule_placed: RulePlaced::Told,
    sides: SessionSides::Any,
};
/// The lease whose release the hearing stage panics at.
const BURSTS: u64 = 99;

thread_local! {
    /// The next `Hears` release callback on this thread consumes this hook before returning.
    static AT_RELEASE: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Installs the engine's tell callback if the store has none.
/// The fallback has no worker objects and counts sends even for unknown ranks.
pub(crate) fn open(store: &MemoryStore, gateway: GatewayId) -> Hand {
    store.tell_through(|store, world, found, said, by| {
        told(store, world, found, said, by, |_, _| true);
    });
    Hand::new(gateway)
}

/// A leased completion goes through the store's tell callback.
/// Use `super::completed` with real worker objects and session counts for a gateway's own ID.
pub(crate) fn completed(
    store: &MemoryStore,
    hand: &Hand,
    frame: &proto::Completed,
) -> Result<(), Status> {
    let (objects, mut said) = (Objects::new(Arc::default()), OwnFailed::default());
    super::completed(store, hand, &objects, &mut said, frame).map(drop)
}

fn stated(key: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

pub(crate) fn worker(store: &MemoryStore, key: &str) -> WorkerId {
    store.upsert(stated(key)).id()
}

pub(crate) fn a_dispatched(lease: u64) -> proto::Dispatched {
    proto::Dispatched {
        lease_id: lease,
        target_index: 0,
        side: proto::Side::Single.into(),
        since_decision_micros: 250,
    }
}

pub(crate) fn a_completed(lease: u64, served: WorkerId) -> proto::Completed {
    proto::Completed {
        lease_id: lease,
        side: proto::Side::Single.into(),
        served: served.0,
        status: 200,
        class: Class::Ok.into(),
        ttft_micros: 1_000,
        tokens_in: 12,
        tokens_out: 34,
        duration_micros: 5_000,
        tokens_cached: 0,
    }
}

pub(crate) fn a_released(lease: u64) -> proto::Released {
    proto::Released {
        what: Some(What::LeaseId(lease)),
        reason: Reason::ClientGone.into(),
        side: proto::Side::Unspecified.into(),
    }
}

fn state(store: &MemoryStore, gateway: GatewayId, lease: u64) -> Option<LeaseState> {
    MemoryStore::get(store, gateway, LeaseId(lease)).map(|record| record.state)
}

/// A release names its side in the call and no worker (`WorkerId(0)`).
type Heard = Vec<(&'static str, u64, WorkerId)>;

type Indexes = Arc<Mutex<Vec<(u8, u16)>>>;

#[derive(Debug)]
struct Hears(Arc<Mutex<Heard>>, Indexes);

impl Lifecycle for Hears {
    fn on_dispatched(&self, lease: &Lease, target: &Target, _: Side, _: u32) {
        self.0.lock().push(("dispatched", lease.id.0, target.id));
        self.1.lock().push((lease.target_index, target.dp_rank));
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        self.0
            .lock()
            .push(("completed", lease.id.0, outcome.served));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        let call = match lease.side {
            Side::Prefill => "released prefill",
            Side::Decode => "released decode",
            _ => "released",
        };
        self.0.lock().push((call, lease.id.0, WorkerId(0)));
        if let Some(step) = AT_RELEASE.take() {
            step();
        }
        assert_ne!(lease.id.0, BURSTS, "the stage's call panics");
    }

    fn hears(&self) -> EventSet {
        EventSet::of([
            EventKind::Dispatched,
            EventKind::Completed,
            EventKind::Released,
        ])
    }
}

impl Picker for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

fn hearing(store: &MemoryStore, generation: u64) -> Arc<Mutex<Heard>> {
    hearing_indexes(store, generation).0
}

fn hearing_indexes(store: &MemoryStore, generation: u64) -> (Arc<Mutex<Heard>>, Indexes) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let indexes = Indexes::default();
    let kept = (Arc::clone(&heard), Arc::clone(&indexes));
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("hears", move || {
            Box::new(Hears(Arc::clone(&kept.0), Arc::clone(&kept.1)))
        })
        .expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a preset of this build");
    document.generation = generation;
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "hears".into();
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    store.apply(spec).expect("a later generation");
    (heard, indexes)
}

fn issued(store: &MemoryStore, id: u64, generation: u64, now: Instant) {
    let mut record = lease(A, id, now);
    record.lease.generation = generation;
    store.issue(record).expect("a lease");
}

#[test]
fn a_frame_tells_the_engine_that_issued_its_lease() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let heard = hearing(&store, 1);
    let served = worker(&store, "http://a:8000");
    for id in 1..=2 {
        issued(&store, id, 1, t0);
    }
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(*heard.lock(), [("dispatched", 1, WorkerId(7))]);
    completed(&store, &open(&store, A), &a_completed(1, served)).expect("the frame reads");
    released(&store, &open(&store, A), &a_released(2)).expect("the frame reads");
    assert_eq!(
        heard.lock()[1..],
        [("completed", 1, served), ("released", 2, WorkerId(0))]
    );
}

/// With no decider at work, the panic is held where the engine is told, after the lease left.
#[test]
fn a_stages_call_that_panics_is_held_and_the_next_frame_is_told() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let heard = hearing(&store, 1);
    for id in [BURSTS, 2] {
        issued(&store, id, 1, t0);
    }
    let hand = open(&store, A);
    released(&store, &hand, &a_released(BURSTS)).expect("the frame reads");
    assert_eq!(state(&store, A, BURSTS), None);
    assert_eq!(store.lifecycle_faults(), 1);
    released(&store, &hand, &a_released(2)).expect("the frame reads");
    let told = [BURSTS, 2].map(|lease| ("released", lease, WorkerId(0)));
    assert_eq!(*heard.lock(), told);
    assert_eq!(store.lifecycle_faults(), 1);
    assert_eq!(store.live(A), 0);
}

/// Both live sides update the session table before either stage callback, as
/// with a guard's release.
#[test]
fn a_pairs_whole_release_takes_back_its_decodes_claim_ahead_of_a_stage_that_panics() {
    let store = Arc::new(MemoryStore::new());
    let now = Instant::now();
    let heard = hearing(&store, 1);
    let key = Session::from_raw(43);
    let (prefill, decode, none) = (WorkerId(3), WorkerId(7), WorkerId(0));
    // Use one timestamp for the lease and the claim it must undo.
    let issued = 1_000;
    let pins = move |store: &MemoryStore| {
        let read = store.with_snapshot(|world| world.spec().engine().sessions().pins(key));
        read.unwrap_or_default()
    };
    let claimed = store.with_snapshot(|world| {
        let table = world.spec().engine().sessions();
        table.claim(key, [none, none], decode, issued, &IDLES)
    });
    assert_eq!(claimed, Claim::Made(decode));
    let mut record = lease(A, BURSTS, now);
    record.lease = Lease {
        side: Side::Prefill,
        generation: 1,
        issued_micros: issued,
        ..record.lease
    };
    record.target = prefill;
    let side = DecodeSide {
        target: decode,
        picked: PickRecord::default(),
        session: key,
        session_verdict: SessionVerdict::Claimed(decode),
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    };
    MemoryStore::issue_pair(&store, record, side).expect("the key is free");
    assert_eq!(pins(&store), [decode, none], "the claim is the key's pin");

    // Read inside the prefill callback. Its panic prevents the decode callback from running.
    let inside = Arc::new(Mutex::new(None));
    let (reads, kept) = (Arc::clone(&store), Arc::clone(&inside));
    AT_RELEASE.set(Some(Box::new(move || {
        *kept.lock() = Some(pins(&reads));
    })));
    let frame = proto::Released {
        reason: Reason::CommitFailed.into(),
        ..a_released(BURSTS)
    };
    released(&store, &open(&store, A), &frame).expect("the frame reads");
    assert_eq!(store.lifecycle_faults(), 1, "the stage's call panicked");
    assert_eq!(*heard.lock(), [("released prefill", BURSTS, none)]);
    let inside = inside.lock().take();
    assert_eq!(
        inside,
        Some([none, none]),
        "the table heard both ahead of the stage"
    );
    assert_eq!(pins(&store), [none, none], "the claim went with the commit");
}

#[test]
fn a_lease_is_told_dispatched_once_and_nothing_once_it_left_the_file() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let heard = hearing(&store, 1);
    issued(&store, 1, 1, t0);
    for _ in 0..2 {
        dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    }
    assert_eq!(heard.lock().len(), 1, "a second dispatch of one lease");
    dispatched(&store, &open(&store, A), &a_dispatched(2), t0).expect("no error");
    released(&store, &open(&store, A), &a_released(2)).expect("no error");
    released(&store, &open(&store, A), &a_released(1)).expect("the frame reads");
    released(&store, &open(&store, A), &a_released(1)).expect("no error");
    assert_eq!(heard.lock()[1..], [("released", 1, WorkerId(0))]);
}

#[test]
fn a_pairs_frames_tell_the_engine_once_a_side_on_that_sides_worker() {
    let store = MemoryStore::new();
    let [p, d0, d1] = ["p", "d0", "d1"].map(|key| worker(&store, key));
    let heard = hearing(&store, 1);
    let now = Instant::now();
    let mut targets = Targets::new();
    for decode_id in [d0, d1] {
        let pair = Pair {
            decode_id,
            ..Pair::default()
        };
        targets.push(Target {
            id: p,
            pair: Some(pair),
            ..Target::default()
        });
    }
    let side = DecodeSide {
        target: d0,
        picked: PickRecord::of_decodes(&targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    };
    let pair = |id: u64| LeaseRecord {
        lease: Lease {
            id: LeaseId(id),
            side: Side::Prefill,
            generation: 1,
            ..Lease::default()
        },
        gateway: A,
        request: id,
        target: p,
        picked: PickRecord::of(&targets),
        decode: None,
        untold: false,
        term: 0,
        issued_at: now,
        dispatch_deadline: now + Duration::from_secs(5),
        state: LeaseState::ISSUED,
    };
    MemoryStore::issue_pair(&store, pair(1), side).expect("the key is free");
    let frame = |side: proto::Side, index: u32| proto::Dispatched {
        side: side.into(),
        target_index: index,
        ..a_dispatched(1)
    };
    for (side, index) in [
        (proto::Side::Decode, 1),
        (proto::Side::Prefill, 0),
        (proto::Side::Decode, 0),
        (proto::Side::Single, 0),
    ] {
        dispatched(&store, &open(&store, A), &frame(side, index), now).expect("the frame reads");
    }
    assert_eq!(*heard.lock(), [("dispatched", 1, d1), ("dispatched", 1, p)]);
    let ended = |side: proto::Side, served: WorkerId| proto::Completed {
        side: side.into(),
        ..a_completed(1, served)
    };
    for _ in 0..2 {
        completed(&store, &open(&store, A), &ended(proto::Side::Prefill, p))
            .expect("the frame reads");
    }
    assert_eq!(heard.lock()[2..], [("completed", 1, p)]);
    released(&store, &open(&store, A), &a_released(1)).expect("the frame reads");
    assert_eq!(heard.lock()[3..], [("released decode", 1, WorkerId(0))]);
    assert_eq!(MemoryStore::get(&store, A, LeaseId(1)), None);
    // The stages hear a pair given up whole once a side.
    MemoryStore::issue_pair(&store, pair(2), side).expect("the key is free");
    released(&store, &open(&store, A), &a_released(2)).expect("the frame reads");
    let whole = ["released prefill", "released decode"].map(|call| (call, 2, WorkerId(0)));
    assert_eq!(heard.lock()[4..], whole);
}

#[test]
fn a_lease_of_a_generation_that_left_tells_no_engine() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let first = hearing(&store, 1);
    issued(&store, 1, 1, t0);
    // A later generation's stages never saw the issue.
    let second = hearing(&store, 2);
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    released(&store, &open(&store, A), &a_released(1)).expect("the frame reads");
    assert!(first.lock().is_empty() && second.lock().is_empty());
    assert_eq!(
        state(&store, A, 1),
        None,
        "the file is written all the same"
    );
}

fn issued_pair(
    store: &MemoryStore,
    (id, generation): (u64, u64),
    (prefill, decode): (WorkerId, WorkerId),
    stands: LeaseState,
    now: Instant,
) {
    let mut record = lease(A, id, now);
    (record.lease.side, record.lease.generation) = (Side::Prefill, generation);
    record.target = prefill;
    MemoryStore::issue_pair(store, record, decode_on(decode, stands)).expect("the key is free");
}

fn decode_on(decode: WorkerId, stands: LeaseState) -> DecodeSide {
    DecodeSide {
        target: decode,
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: stands,
        tokens: 0,
        target_index: 0,
        untold: false,
    }
}

/// The issuing-generation rule also covers a chosen decode whose dispatch is its issue.
#[test]
fn a_pairs_lease_of_a_generation_that_left_tells_no_engine() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let first = hearing(&store, 1);
    let workers = (WorkerId(7), WorkerId(8));
    issued_pair(&store, (1, 1), workers, LeaseState::ISSUED, t0);
    issued_pair(&store, (2, 1), workers, LeaseState::Chosen, t0);
    let second = hearing(&store, 2);
    for id in [1, 2] {
        let sent = proto::Dispatched {
            side: proto::Side::Decode.into(),
            ..a_dispatched(id)
        };
        dispatched(&store, &open(&store, A), &sent, t0).expect("the frame reads");
        let ended = proto::Completed {
            side: proto::Side::Decode.into(),
            ..a_completed(id, workers.1)
        };
        completed(&store, &open(&store, A), &ended).expect("the frame reads");
        released(&store, &open(&store, A), &a_released(id)).expect("the frame reads");
    }
    assert!(first.lock().is_empty() && second.lock().is_empty());
    assert_eq!(
        state(&store, A, 1),
        None,
        "the file is written all the same"
    );
}

/// A take carries one world, but each frame resolves stage delivery against the
/// generation in force.
#[test]
fn a_takes_second_frame_is_told_by_the_generation_that_started_inside_its_first() {
    let store = Arc::new(MemoryStore::new());
    let t0 = Instant::now();
    let first = hearing(&store, 1);
    for id in 1..=3 {
        issued(&store, id, 1, t0);
    }
    let hand = open(&store, A);
    // Apply generation 2 from inside the first callback, while the take still holds generation 1.
    let second = Arc::new(Mutex::new(None));
    let (applies, kept) = (Arc::clone(&store), Arc::clone(&second));
    AT_RELEASE.set(Some(Box::new(move || {
        *kept.lock() = Some(hearing(&applies, 2));
    })));
    let at_work = store.at_work();
    for id in 1..=2 {
        released(&store, &hand, &a_released(id)).expect("the frame reads");
    }
    at_work.apply();
    // Release 1 was under way when generation 2 started, so the old stage hears it and no more.
    let told = [("released", 1, WorkerId(0))];
    assert_eq!(*first.lock(), told);
    released(&store, &hand, &a_released(3)).expect("the frame reads");
    at_work.apply();
    let second = second.lock().take();
    let second = second.expect("the first release applied generation 2");
    assert_eq!((first.lock().len(), second.lock().len()), (1, 0));
    assert_eq!(
        state(&store, A, 2),
        None,
        "the file is written all the same"
    );
}

#[test]
fn a_dispatch_that_names_no_target_of_the_pick_is_not_told() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let heard = hearing(&store, 1);
    issued(&store, 1, 1, t0);
    let mut second_target = a_dispatched(1);
    second_target.target_index = 1;
    dispatched(&store, &open(&store, A), &second_target, t0).expect("the frame reads");
    assert!(heard.lock().is_empty());
    assert_eq!(state(&store, A, 1), Some(LeaseState::Dispatched { at: t0 }));
}

fn two_targets() -> PickRecord {
    let mut targets = Targets::new();
    for (id, dp_rank) in [(7, 0), (9, 2)] {
        targets.push(Target {
            id: WorkerId(id),
            dp_rank,
            ..Target::default()
        });
    }
    PickRecord::of(&targets)
}

#[test]
fn a_dispatch_on_another_target_of_the_pick_is_told_on_that_target() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let (heard, indexes) = hearing_indexes(&store, 1);
    let session = Session::from_raw(41);
    let mut record = lease(A, 1, t0);
    record.lease.generation = 1;
    record.lease.session = session;
    record.lease.session_verdict = SessionVerdict::Claimed(WorkerId(7));
    record.picked = two_targets();
    store.issue(record).expect("a lease");
    let mut second_target = a_dispatched(1);
    second_target.target_index = 1;
    dispatched(&store, &open(&store, A), &second_target, t0).expect("the frame reads");
    assert_eq!(*heard.lock(), [("dispatched", 1, WorkerId(9))]);
    // The stage sees the dispatched index and rank even though the file was read before
    // the index was written.
    assert_eq!(*indexes.lock(), [(1, 2)]);
    let pins = store.with_snapshot(|world| world.spec().engine().sessions().pins(session));
    assert_eq!(pins, Some([WorkerId(9), WorkerId(0)]));
    let filed = MemoryStore::get(&store, A, LeaseId(1)).expect("on file");
    assert_eq!((filed.target, filed.lease.target_index), (WorkerId(9), 1));
    assert_eq!(filed.target_at(1), Some((WorkerId(9), 2)));
}

fn under_bucket() -> MemoryStore {
    let store = MemoryStore::new();
    let mut document = PolicySpec::preset("bucket").expect("a preset of this build");
    document.generation = 1;
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(spec).expect("a later generation");
    store
}

fn decided(store: &MemoryStore, tokens: u32, seed: u64, now_micros: u64) -> Decision {
    let view: Vec<Candidate> = [7, 9]
        .iter()
        .zip(0..)
        .map(|(&id, position)| Candidate {
            position,
            id: WorkerId(id),
            health: Health {
                healthy: true,
                ..Health::default()
            },
            ..Candidate::default()
        })
        .collect();
    let facts = RequestFacts {
        model: "m",
        phase: Phase::Prefill,
        prompt_tokens: tokens,
        seed,
        now_micros,
        ..RequestFacts::default()
    };
    let pool = PoolFacts {
        pool_size: 2,
        generation: 1,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    store.with_snapshot(|world| {
        let engine = world.spec().engine();
        engine.decide(&facts, &pool, &view, &Constraints::default(), &mut scratch)
    })
}

/// Returns the next bucket choice and the original worker order after dispatch
/// on the second target.
fn led_after_a_dispatch_on_the_second_target(
    tokens: u32,
    another_rank: bool,
) -> (WorkerId, [WorkerId; 2]) {
    let store = under_bucket();
    let t0 = Instant::now();
    let decision = decided(&store, tokens, 1, 1_000_000);
    let pick = decision.pick().expect("a pick");
    let [owner, other] = [0, 1].map(|at| pick.targets.as_slice()[at].id);
    assert_ne!(owner, other);
    // Model a two-rank pick when the fixture needs both targets to name the same worker.
    let mut targets = pick.targets;
    if another_rank {
        targets = Targets::new();
        for dp_rank in 0..2 {
            targets.push(Target {
                id: owner,
                dp_rank,
                ..Target::default()
            });
        }
    }
    // The store reconstructs the booked worker from the record when telling dispatch.
    // The fixture first tells the issuing stage so it books the original worker.
    let mut record = lease(A, 1, t0);
    record.lease.generation = 1;
    record.lease.tokens = tokens;
    record.lease.issued_micros = 1_000_000;
    record.target = owner;
    record.picked = PickRecord::of(&targets);
    let issued = record.lease;
    store.with_snapshot(|world| {
        let engine = world.spec().engine();
        engine.on_decision_issued(&issued, &decision);
    });
    store.issue(record).expect("a lease");
    let mut second_target = a_dispatched(1);
    second_target.target_index = 1;
    dispatched(&store, &open(&store, A), &second_target, t0).expect("the frame reads");
    let next = decided(&store, tokens, 2, 1_000_000);
    let led = next.pick().expect("a pick").targets.as_slice()[0].id;
    (led, [owner, other])
}

#[test]
fn a_dispatch_on_another_target_is_booked_by_a_stage_that_books_at_the_issue() {
    // At 3,000 tokens, the range owner wins with both workers booked. Booking only the owner would
    // favor the other.
    let (led, [owner, _]) = led_after_a_dispatch_on_the_second_target(3_000, false);
    assert_eq!(led, owner);
}

#[test]
fn a_dispatch_on_another_rank_of_the_leases_worker_is_booked_once() {
    // One booking holds 50 tokens below the balance cutoff of 64.
    // A second booking would reach 100 and send the next request to the other worker.
    let (led, [owner, _]) = led_after_a_dispatch_on_the_second_target(50, true);
    assert_eq!(led, owner);
}

#[test]
fn a_dispatched_frame_books_a_keyed_leases_pin_in_its_engines_table() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let _heard = hearing(&store, 1);
    let session = Session::from_raw(41);
    let pins = || store.with_snapshot(|world| world.spec().engine().sessions().pins(session));
    let mut record = lease(A, 1, t0);
    record.lease.generation = 1;
    record.lease.session = session;
    record.lease.session_verdict = SessionVerdict::Claimed(WorkerId(7));
    store.issue(record).expect("a lease");
    assert_eq!(pins(), None, "an issue books no pin");
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(pins(), Some([WorkerId(7), WorkerId(0)]));
}

fn keyed(store: &MemoryStore, id: u64, target: u64, verdict: SessionVerdict, now: Instant) {
    let mut record = lease(A, id, now);
    record.lease.generation = 1;
    record.lease.session = KEY;
    record.lease.session_verdict = verdict;
    record.target = WorkerId(target);
    store.issue(record).expect("a lease");
}

/// The session table spans generations. The hand-filed lease has no earlier claim, so dispatch
/// makes its first pin.
#[test]
fn a_dispatch_of_a_lease_whose_generation_left_pins_its_key_in_the_standing_table() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let first = hearing(&store, 1);
    keyed(&store, 1, 7, SessionVerdict::Claimed(WorkerId(7)), t0);
    let second = hearing(&store, 2);
    let pins = || store.with_snapshot(|world| world.spec().engine().sessions().pins(KEY));
    assert_eq!(pins(), None, "no decision claimed the key");
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(pins(), Some([WorkerId(7), WorkerId(0)]));
    assert!(first.lock().is_empty() && second.lock().is_empty());
}

#[test]
fn a_dispatched_frame_moves_its_gateways_issued_lease_to_dispatched() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    store.issue(lease(A, 1, t0)).expect("a lease");
    let at = t0 + Duration::from_millis(3);
    dispatched(&store, &open(&store, A), &a_dispatched(1), at).expect("the frame reads");
    assert_eq!(state(&store, A, 1), Some(LeaseState::Dispatched { at }));
}

#[test]
fn a_completed_frame_ends_the_lease() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let served = worker(&store, "http://a:8000");
    store.issue(lease(A, 1, t0)).expect("a lease");
    completed(&store, &open(&store, A), &a_completed(1, served)).expect("the frame reads");
    assert_eq!(state(&store, A, 1), None, "the lease ended");
}

#[test]
fn a_released_frame_ends_the_lease() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    store.issue(lease(A, 1, t0)).expect("a lease");
    released(&store, &open(&store, A), &a_released(1)).expect("the frame reads");
    assert_eq!(state(&store, A, 1), None);
}

#[test]
fn a_lease_not_on_file_is_no_error_and_changes_nothing() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    store.issue(lease(A, 1, t0)).expect("a lease");
    dispatched(&store, &open(&store, A), &a_dispatched(2), t0).expect("no error");
    completed(&store, &open(&store, A), &a_completed(2, WorkerId(7))).expect("no error");
    released(&store, &open(&store, A), &a_released(2)).expect("no error");
    assert_eq!(state(&store, A, 1), Some(LeaseState::ISSUED));
    assert_eq!(store.live(A), 1);
}

/// Even an unissued ticket must pass frame validation and leave a lease with
/// the same number intact.
#[test]
fn a_released_ticket_is_no_error_and_writes_nothing() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    store.issue(lease(A, 1, t0)).expect("a lease");
    let ticket = proto::Released {
        what: Some(What::Ticket(1)),
        ..a_released(1)
    };
    assert_eq!(
        release(&ticket).expect("the frame reads"),
        (None, None, ReleaseReason::ClientGone)
    );
    released(&store, &open(&store, A), &ticket).expect("no error");
    assert_eq!(state(&store, A, 1), Some(LeaseState::ISSUED));

    let no_reason = proto::Released {
        reason: 0,
        ..ticket
    };
    let status =
        released(&store, &open(&store, A), &no_reason).expect_err("the frame is read whole");
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::InvalidArgument,
            "Released.reason is 0, which names none this version knows"
        )
    );
}

#[test]
fn a_gateway_reaches_no_lease_of_another() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    store.issue(lease(B, 1, t0)).expect("a lease");
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("no error");
    completed(&store, &open(&store, A), &a_completed(1, WorkerId(7))).expect("no error");
    released(&store, &open(&store, A), &a_released(1)).expect("no error");
    assert_eq!(state(&store, B, 1), Some(LeaseState::ISSUED));
}

#[test]
fn a_frame_reads_whole_into_what_the_store_is_handed() {
    let read = dispatch(&proto::Dispatched {
        lease_id: 5,
        target_index: 255,
        side: proto::Side::Decode.into(),
        since_decision_micros: 250,
    })
    .expect("the frame reads");
    assert_eq!(
        read,
        (
            LeaseId(5),
            Dispatch {
                target_index: 255,
                side: Side::Decode,
                since_decision_micros: 250,
            }
        )
    );
    let read = outcome(&proto::Completed {
        lease_id: 6,
        side: proto::Side::Prefill.into(),
        served: 7,
        status: 65_535,
        class: Class::Timeout.into(),
        ttft_micros: 1,
        tokens_in: 2,
        tokens_out: 3,
        duration_micros: 4,
        tokens_cached: 5,
    })
    .expect("the frame reads");
    assert_eq!(
        read,
        (
            LeaseId(6),
            Outcome {
                side: Side::Prefill,
                served: WorkerId(7),
                status: 65_535,
                class: TransportClass::Timeout,
                ttft_micros: 1,
                tokens_in: 2,
                tokens_out: 3,
                duration_micros: 4,
                tokens_cached: 5,
            }
        )
    );
    // An omitted cached count means all the input is uncached, including from older gateways.
    let (_, older) = outcome(&a_completed(6, WorkerId(7))).expect("the frame reads");
    assert_eq!((older.tokens_in, older.tokens_cached), (12, 0));
    assert_eq!(
        release(&a_released(8)).expect("the frame reads"),
        (Some(LeaseId(8)), None, ReleaseReason::ClientGone)
    );
    let one = proto::Released {
        side: proto::Side::Prefill.into(),
        reason: Reason::Expired.into(),
        ..a_released(8)
    };
    assert_eq!(
        release(&one).expect("the frame reads"),
        (
            Some(LeaseId(8)),
            Some(Side::Prefill),
            ReleaseReason::Expired
        )
    );
}

#[test]
fn every_side_class_and_reason_reads_as_its_own() {
    for (wire, read) in [
        (proto::Side::Single, Side::Single),
        (proto::Side::Prefill, Side::Prefill),
        (proto::Side::Decode, Side::Decode),
        (proto::Side::Encode, Side::Encode),
    ] {
        assert_eq!(side("a side", wire.into()).expect("a side"), read);
    }
    for (wire, read) in [
        (Class::Ok, TransportClass::Ok),
        (Class::ClientError, TransportClass::ClientError),
        (Class::ServerError, TransportClass::ServerError),
        (Class::ConnectFailed, TransportClass::ConnectFailed),
        (Class::Timeout, TransportClass::Timeout),
        (Class::Cancelled, TransportClass::Cancelled),
    ] {
        assert_eq!(class(wire.into()).expect("a class"), read);
    }
    for (wire, read) in [
        (Reason::Abandoned, ReleaseReason::Abandoned),
        (Reason::LateDecision, ReleaseReason::LateDecision),
        (Reason::ClientGone, ReleaseReason::ClientGone),
        (Reason::CommitFailed, ReleaseReason::CommitFailed),
        (Reason::Expired, ReleaseReason::Expired),
        (Reason::WorkerRemoved, ReleaseReason::WorkerRemoved),
        (Reason::Preempted, ReleaseReason::Preempted),
    ] {
        assert_eq!(reason(wire.into()).expect("a reason"), read);
    }
}

#[test]
fn a_frame_that_reads_wrong_is_refused_by_its_fields_name_and_writes_nothing() {
    let store = MemoryStore::new();
    let t0 = Instant::now();
    let served = worker(&store, "http://a:8000");
    store.issue(lease(A, 1, t0)).expect("a lease");
    let refused = |result: Result<(), Status>, code: Code, message: &str| {
        let status = result.expect_err("the frame is refused");
        assert_eq!((status.code(), status.message()), (code, message));
    };
    let none = |field: &str, number: i32| {
        format!("{field} is {number}, which names none this version knows")
    };
    for number in [0, 99] {
        let frame = proto::Dispatched {
            side: number,
            ..a_dispatched(1)
        };
        refused(
            dispatched(&store, &open(&store, A), &frame, t0),
            Code::InvalidArgument,
            &none("Dispatched.side", number),
        );
        let frame = proto::Completed {
            side: number,
            ..a_completed(1, served)
        };
        refused(
            completed(&store, &open(&store, A), &frame),
            Code::InvalidArgument,
            &none("Completed.side", number),
        );
        let frame = proto::Completed {
            class: number,
            ..a_completed(1, served)
        };
        refused(
            completed(&store, &open(&store, A), &frame),
            Code::InvalidArgument,
            &none("Completed.class", number),
        );
        let frame = proto::Released {
            reason: number,
            ..a_released(1)
        };
        refused(
            released(&store, &open(&store, A), &frame),
            Code::InvalidArgument,
            &none("Released.reason", number),
        );
    }
    let frame = proto::Released {
        side: 99,
        ..a_released(1)
    };
    refused(
        released(&store, &open(&store, A), &frame),
        Code::InvalidArgument,
        &none("Released.side", 99),
    );
    let frame = proto::Dispatched {
        target_index: 256,
        ..a_dispatched(1)
    };
    refused(
        dispatched(&store, &open(&store, A), &frame, t0),
        Code::InvalidArgument,
        "Dispatched.target_index is 256: 255 is the most it holds",
    );
    let frame = proto::Completed {
        status: 65_536,
        ..a_completed(1, served)
    };
    refused(
        completed(&store, &open(&store, A), &frame),
        Code::InvalidArgument,
        "Completed.status is 65536: 65535 is the most it holds",
    );
    let frame = proto::Released {
        what: None,
        ..a_released(1)
    };
    refused(
        released(&store, &open(&store, A), &frame),
        Code::InvalidArgument,
        "Released.what names neither a lease nor a ticket",
    );
    assert_eq!(state(&store, A, 1), Some(LeaseState::ISSUED));
}

const COUNTED: &str = "counted";

fn counted(generation: u64) -> AppliedSpec {
    counted_under(generation, None)
}

/// Changing a profile's send time limit builds a new profile and count.
fn counted_under(generation: u64, limit: Option<u32>) -> AppliedSpec {
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    document.generation = generation;
    let profile = document.profiles.get_mut("least_load");
    profile.expect("the preset's profile").sent_ttl_ms = limit;
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("a preset of this build validates")
}

fn counting(store: &MemoryStore, generation: u64) -> Arc<DispatchCredit> {
    counting_under(store, generation, None)
}

fn counting_under(store: &MemoryStore, generation: u64, limit: Option<u32>) -> Arc<DispatchCredit> {
    store
        .apply(counted_under(generation, limit))
        .expect("a later generation");
    store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]))
}

fn issued_on(store: &MemoryStore, id: u64, generation: u64, target: WorkerId, now: Instant) {
    let mut record = lease(A, id, now);
    record.lease.generation = generation;
    record.target = target;
    store.issue(record).expect("a lease");
}

/// Read without a report at time zero so sends are neither ended nor aged out.
fn sends(count: &DispatchCredit, worker: WorkerId) -> u32 {
    let row = Candidate {
        id: worker,
        ..Candidate::default()
    };
    count.read(&RequestFacts::default(), &row).requests
}

#[test]
fn a_dispatch_of_an_older_generations_lease_enters_the_standing_generations_sends() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let first = counting(&store, 1);
    issued_on(&store, 1, 1, served, t0);
    let standing = counting_under(&store, 2, Some(60_000));
    assert!(!Arc::ptr_eq(&first, &standing), "a count built new");
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(sends(&standing, served), 1);
    assert_eq!(sends(&first, served), 0, "the generation that left");
}

/// A late dispatch for the old generation must enter the shared count only once.
#[test]
fn an_apply_keeps_the_count_of_an_unchanged_profile_with_its_sends() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let first = counting(&store, 1);
    for id in 1..=2 {
        issued_on(&store, id, 1, served, t0);
    }
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    let kept = counting(&store, 2);
    assert!(Arc::ptr_eq(&first, &kept), "the count stands as one object");
    assert_eq!(sends(&kept, served), 1);
    dispatched(&store, &open(&store, A), &a_dispatched(2), t0).expect("the frame reads");
    assert_eq!(sends(&kept, served), 2);
}

fn counting_and_hearing(
    store: &MemoryStore,
    generation: u64,
) -> (Arc<DispatchCredit>, Arc<Mutex<Heard>>) {
    let heard = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&heard);
    let mut catalog = StageRegistry::builtin();
    let stage =
        move || -> Box<dyn Picker> { Box::new(Hears(Arc::clone(&kept), Indexes::default())) };
    catalog.picker("hears", stage).expect("a free name");
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    document.generation = generation;
    let profile = document.profiles.get_mut("least_load");
    profile.expect("the preset's profile").pick = "hears".into();
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    store.apply(spec).expect("a later generation");
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    (count, heard)
}

/// The fixture files this lease by hand because decisions use published generations, which only
/// rise on a replica.
#[test]
fn a_lease_above_the_generation_in_force_tells_no_stage_and_its_send_is_counted() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let (count, heard) = counting_and_hearing(&store, 1);
    let mut record = lease(A, 1, t0);
    record.lease.generation = 2;
    record.lease.session = KEY;
    record.lease.session_verdict = SessionVerdict::Claimed(served);
    record.target = served;
    store.issue(record).expect("a lease");
    let hand = open(&store, A);
    dispatched(&store, &hand, &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(sends(&count, served), 1, "a send of the host's");
    completed(&store, &hand, &a_completed(1, served)).expect("the frame reads");
    assert_eq!(state(&store, A, 1), None, "the lease ended on file");
    assert!(heard.lock().is_empty(), "no stage booked the lease");
    let pins = store.with_snapshot(|world| world.spec().engine().sessions().pins(KEY));
    assert_eq!(pins, None, "and the session table took no pin");
    assert_eq!(store.lifecycle_faults(), 0);
}

/// Sends after the engine turn and before publication belong to the count in the still-published
/// world. Cover both an existing entry and a rank first seen in that window. `apply` hands back the
/// new generation's count; the answer is whether it is the count before, what it reads, then what
/// the count before reads. The later ends leave both counts intact.
fn said_inside_an_apply(
    apply: impl FnOnce(&MemoryStore) -> Arc<DispatchCredit>,
) -> (bool, [[u32; 2]; 2]) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let known = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let fresh = ready(
        &store,
        &objects,
        "b",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let first = counting(&store, 1);
    for (id, target) in [(1, known), (2, known), (3, fresh)] {
        issued_on(&store, id, 1, target, t0);
    }
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    let inside = Arc::clone(&store);
    seam::on_turn(move || {
        let turned = inside.deciding(|world| !world.front().still_in_force());
        assert!(
            turned,
            "the engine holds the generation, the world does not"
        );
        for id in 2..=3 {
            let said = dispatched(&inside, &open(&inside, A), &a_dispatched(id), t0);
            said.expect("the frame reads");
        }
    });
    let standing = apply(&store);
    let reads = |count: &DispatchCredit| [sends(count, known), sends(count, fresh)];
    let read = [reads(&standing), reads(&first)];
    for (id, served) in [(2, known), (3, fresh)] {
        completed(&store, &open(&store, A), &a_completed(id, served)).expect("the frame reads");
    }
    let behind_the_ends = [reads(&standing), reads(&first)];
    assert_eq!(behind_the_ends, read, "an end takes no send out");
    (Arc::ptr_eq(&first, &standing), read)
}

#[test]
fn a_send_said_inside_an_apply_is_read_by_the_count_that_goes_on() {
    let (same, read) = said_inside_an_apply(|store| counting_and_hearing(store, 2).0);
    assert!(same, "the count before goes on");
    assert_eq!(read, [[2, 1], [2, 1]]);
}

/// A new count copies entries at the engine turn, before either in-window send.
#[test]
fn a_send_said_inside_an_apply_is_in_no_copy_of_a_count_under_other_settings() {
    let (same, read) = said_inside_an_apply(|store| counting_under(store, 2, Some(60_000)));
    assert!(!same, "a count built new");
    assert_eq!(read, [[1, 0], [2, 1]]);
}

/// The second profile uses the same stages and an unused model. `limits` are the two profiles'
/// send time limits in ms; distinct limits give each a separate count.
fn counted_twice(generation: u64, limits: [u32; 2]) -> AppliedSpec {
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    document.generation = generation;
    let mut late = document.profiles["least_load"].clone();
    late.sent_ttl_ms = Some(limits[1]);
    document.profiles.insert("late".into(), late);
    let stock = document.profiles.get_mut("least_load");
    stock.expect("the preset's profile").sent_ttl_ms = Some(limits[0]);
    let elsewhere = r#"{"match":{"model":"elsewhere"},"profile":"late"}"#;
    let elsewhere = serde_json::from_str(elsewhere).expect("a binding");
    document.bindings.insert(0, elsewhere);
    let digest = document.digest().expect("the document digests");
    AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("the document validates")
}

fn sends_under(store: &MemoryStore, limit_ms: u32, worker: WorkerId, now_micros: u64) -> u32 {
    let row = Candidate {
        id: worker,
        ..Candidate::default()
    };
    let facts = RequestFacts {
        now_micros,
        ..RequestFacts::default()
    };
    store.deciding(|world| {
        let mut counts = world.spec().engine().sent_credits.iter();
        let count = counts.find(|count| count.settings.ttl_ms == Some(limit_ms));
        let count = count.expect("a count under the limit");
        count.read(&facts, &row).requests
    })
}

/// A new count uses its own time limit even when another standing count has aged the send out.
#[test]
fn a_generation_under_other_limits_keeps_the_sends_those_limits_count() {
    const ISSUED: u64 = 91_300;
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let applied = store.apply(counted_twice(1, [1, 9]));
    applied.expect("a later generation");
    let mut record = lease(A, 1, t0);
    record.lease.generation = 1;
    record.lease.issued_micros = ISSUED;
    record.target = served;
    store.issue(record).expect("a lease");
    let frame = a_dispatched(1);
    dispatched(&store, &open(&store, A), &frame, t0).expect("the frame reads");
    let later = ISSUED + u64::from(frame.since_decision_micros) + 2_000;
    assert_eq!(sends_under(&store, 1, served, later), 0, "past one");
    assert_eq!(sends_under(&store, 9, served, later), 1, "inside nine");

    let applied = store.apply(counted_twice(2, [9, 43]));
    applied.expect("a later generation");
    let held = [9, 43].map(|limit| sends_under(&store, limit, served, later));
    assert_eq!(held, [1, 1], "under the limit that stood and a longer one");
}

#[derive(Debug)]
struct Bursts;

impl Lifecycle for Bursts {
    fn on_dispatched(&self, lease: &Lease, _: &Target, _: Side, _: u32) {
        assert_eq!(lease.id.0, 0, "the stage's call panics");
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Dispatched])
    }
}

impl Picker for Bursts {
    fn name(&self) -> &'static str {
        "bursts"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

/// A single's dispatch handles send counts before session pins, then calls stages.
#[test]
fn a_stage_that_panics_at_a_dispatch_leaves_the_send_counted_and_the_pin_moved() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("bursts", || Box::new(Bursts))
        .expect("a free name");
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    document.generation = 1;
    let profile = document.profiles.get_mut("least_load");
    profile.expect("the preset's profile").pick = "bursts".into();
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    store.apply(spec).expect("a later generation");
    let count = store.deciding(|world| Arc::clone(&world.spec().engine().sent_credits[0]));
    let mut record = lease(A, 1, t0);
    record.lease.generation = 1;
    record.lease.session = KEY;
    record.lease.session_verdict = SessionVerdict::Claimed(served);
    record.target = served;
    store.issue(record).expect("a lease");
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(store.lifecycle_faults(), 1, "the stage's call panicked");
    assert_eq!(sends(&count, served), 1);
    let pins = store.with_snapshot(|world| world.spec().engine().sessions().pins(KEY));
    assert_eq!(pins.map(|pins| pins[0]), Some(served));
}

/// A count asks the worker objects whether a rank is listed, and the removal took the worker's
/// object out after the store's approval.
#[test]
fn a_late_dispatch_enters_no_rank_of_a_worker_that_left() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    tells(&store, &objects);
    let t0 = Instant::now();
    let left = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let stays = ready(
        &store,
        &objects,
        "b",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let count = counting(&store, 1);
    issued_on(&store, 1, 1, left, t0);
    issued_on(&store, 2, 1, stays, t0);
    let row = objects.read_row(left).expect("the row");
    let removed = objects.remove(&store, left, row.revision);
    assert!(removed.is_some(), "the row leaves");
    let hand = Hand::new(A);
    dispatched(&store, &hand, &a_dispatched(1), t0).expect("the frame reads");
    dispatched(&store, &hand, &a_dispatched(2), t0).expect("the frame reads");
    assert!(matches!(
        state(&store, A, 1),
        Some(LeaseState::Dispatched { .. })
    ));
    assert_eq!(sends(&count, left), 0);
    assert_eq!(sends(&count, stays), 1);
}

/// A chosen decode's dispatch is its issue. A decode issued with its prefill counts when that issue
/// is told, not at its dispatch.
#[test]
fn a_pairs_dispatch_is_counted_by_the_standing_generation_where_its_worker_stands() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    tells(&store, &objects);
    let t0 = Instant::now();
    let [prefill, stays, left] = ["p", "a", "b"].map(|key| {
        ready(
            &store,
            &objects,
            key,
            COUNTED,
            Role::Single,
            WireModes::HTTP,
        )
    });
    let first = counting(&store, 1);
    for (id, decode) in [(1, stays), (2, left)] {
        issued_pair(&store, (id, 1), (prefill, decode), LeaseState::Chosen, t0);
    }
    issued_pair(&store, (3, 1), (prefill, stays), LeaseState::ISSUED, t0);
    let standing = counting_under(&store, 2, Some(60_000));
    assert!(!Arc::ptr_eq(&first, &standing), "a count built new");
    let row = objects.read_row(left).expect("the row");
    let removed = objects.remove(&store, left, row.revision);
    assert!(removed.is_some(), "the row leaves");
    let hand = Hand::new(A);
    for id in [1, 2, 3] {
        let frame = proto::Dispatched {
            side: proto::Side::Decode.into(),
            ..a_dispatched(id)
        };
        dispatched(&store, &hand, &frame, t0).expect("the frame reads");
    }
    assert_eq!(sends(&standing, stays), 1, "the chosen decode's alone");
    assert_eq!(sends(&standing, left), 0);
    assert_eq!(sends(&standing, prefill), 0, "no prefill was sent");
    assert_eq!(sends(&first, stays), 0, "the generation that left");
}

/// Reissue counts the decode once. Prefill counts at its own dispatch.
#[test]
fn a_pair_filed_again_counts_its_decode_at_the_issue_told_again() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    tells(&store, &objects);
    let t0 = Instant::now();
    let [prefill, decode] = ["p", "a"].map(|key| {
        ready(
            &store,
            &objects,
            key,
            COUNTED,
            Role::Single,
            WireModes::HTTP,
        )
    });
    let count = counting(&store, 1);
    issued_pair(&store, (1, 1), (prefill, decode), LeaseState::ISSUED, t0);
    // Sweep after the dispatch deadline to expire both waiting sides while retaining the record.
    let end = t0 + Duration::from_secs(6);
    MemoryStore::expire(&store, end);
    let late = end + Duration::from_secs(30);
    let hand = Hand::new(A);
    let said = |side: proto::Side| proto::Dispatched {
        side: side.into(),
        ..a_dispatched(1)
    };
    dispatched(&store, &hand, &said(proto::Side::Prefill), late).expect("the frame reads");
    assert_eq!(sends(&count, prefill), 1, "the prefill's own dispatch");
    assert_eq!(sends(&count, decode), 1, "the decode's issue told again");
    dispatched(&store, &hand, &said(proto::Side::Decode), late).expect("the frame reads");
    assert_eq!(
        sends(&count, decode),
        1,
        "the decode's dispatch enters none"
    );
}

/// Transfer counts by profile name only after the store accepts the generation.
#[test]
fn an_apply_hands_the_standing_sends_to_the_generation_it_takes() {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let served = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let first = counting(&store, 1);
    issued_on(&store, 1, 1, served, t0);
    dispatched(&store, &open(&store, A), &a_dispatched(1), t0).expect("the frame reads");
    assert_eq!(sends(&first, served), 1);
    let stale = counted(1);
    let refused = Arc::clone(&stale.engine().sent_credits[0]);
    assert!(store.apply(stale).is_err());
    assert_eq!(sends(&refused, served), 0, "a refused generation");
    let next = counting(&store, 2);
    assert_eq!(sends(&next, served), 1);
}

/// A host's own completions all read, even under one ID: refusing one would end the session.
#[cfg(feature = "follower")]
#[test]
fn a_hosts_word_of_a_request_it_placed_itself_reads_whole() {
    use crate::{service::client::wire, tracking::lease::Said};

    let store = MemoryStore::new();
    let hand = open(&store, A);
    let own = LeaseId((1 << 63) | 7);
    let classes = [
        TransportClass::Ok,
        TransportClass::ClientError,
        TransportClass::ServerError,
        TransportClass::ConnectFailed,
        TransportClass::Timeout,
        TransportClass::Cancelled,
    ];
    for class in classes {
        for side in [Side::Single, Side::Prefill, Side::Decode] {
            for status in [0, 200, 503, u16::MAX] {
                let outcome = Outcome {
                    side,
                    served: WorkerId(3),
                    ..Outcome::reported(status, class)
                };
                let said = wire::frame(own, side, Said::Completed(outcome));
                let proto::gateway_frame::Frame::Completed(frame) = said else {
                    panic!("a completion");
                };
                let read = completed(&store, &hand, &frame);
                assert!(read.is_ok(), "{class:?} {side:?} {status}: {read:?}");
            }
        }
    }
    assert_eq!(state(&store, A, own.0), None, "no lease is found");
}

/// Controller wire `Dispatched` frames bound their prefill anchor at controller receipt
/// time (blocking `u32::MAX` future pinning), and releasing a single lease retires its
/// provisional prefill reservation on `target_at(0)` even without stored fallback targets.
#[test]
fn a_prefill_window_retires_provisional_on_release_and_clamps_wire_dispatch_skew() {
    use crate::tracking::dispatch_credit::ReportedSends;

    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let t0 = Instant::now();
    let w0 = ready(
        &store,
        &objects,
        "a",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let w1 = ready(
        &store,
        &objects,
        "b",
        COUNTED,
        Role::Single,
        WireModes::HTTP,
    );
    let count = counting(&store, 1);
    let hand = open(&store, A);
    let prefill_done = |w: WorkerId| {
        let row = Candidate {
            id: w,
            load: Some(LoadRow::default()),
            ..Candidate::default()
        };
        count.reads_unlimited().rows().reported_with_prefill(&row).1
    };

    // 1. Provisional prefill on `w0` is retired when a targetless single lease is released.
    let now_us = store.with_snapshot(|world| world.micros(t0));
    let mut targetless = lease(A, 1, t0);
    targetless.lease.generation = 1;
    targetless.lease.issued_micros = now_us;
    targetless.lease.tokens = 8_192;
    targetless.target = w0;
    targetless.picked = PickRecord::default();
    store.issue(targetless).expect("targetless lease");
    store.with_snapshot(|world| {
        world
            .spec()
            .engine()
            .prefill_reserved((w0, 0), 1, now_us, 8_192, 0, || true);
    });
    assert!(
        prefill_done(w0) > now_us,
        "provisional prefill should be visible before release"
    );
    released(&store, &hand, &a_released(1)).expect("release targetless");
    assert_eq!(
        prefill_done(w0),
        0,
        "releasing a targetless single must retire its provisional prefill on target_at(0)"
    );

    // 2. Wire `Dispatched` with `since_decision_micros = u32::MAX` (~71 min) is clamped
    // to controller receipt time so it cannot future-pin `w1`.
    let mut skewed = lease(A, 2, t0);
    skewed.lease.generation = 1;
    skewed.lease.issued_micros = now_us;
    skewed.lease.tokens = 8_192;
    skewed.target = w1;
    let mut targets = Targets::new();
    targets.push(Target {
        id: w1,
        dp_rank: 0,
        ..Target::default()
    });
    skewed.picked = PickRecord::of(&targets);
    store.issue(skewed).expect("skewed lease");
    let frame = proto::Dispatched {
        since_decision_micros: u32::MAX,
        ..a_dispatched(2)
    };
    let receipt = t0 + Duration::from_millis(5);
    let receipt_us = store.with_snapshot(|world| world.micros(receipt));
    dispatched(&store, &hand, &frame, receipt).expect("skewed dispatch reads");
    let done = prefill_done(w1);
    assert!(
        done > receipt_us,
        "clamped dispatch still opens a prefill window"
    );
    assert!(
        done <= receipt_us + MAX_PREFILL_WINDOW_MICROS,
        "wire u32::MAX skew must be clamped to controller receipt time (done={done}, receipt={receipt_us})"
    );

    // 3. A dispatch redirected outside the pick (`target_index` past picked targets)
    // skips `with_held_single`'s closure, yet must still retire target 0's provisional
    // prefill reservation immediately instead of leaving it active until expiry.
    let mut redirected = lease(A, 3, t0);
    redirected.lease.generation = 1;
    redirected.lease.issued_micros = now_us;
    redirected.lease.tokens = 8_192;
    redirected.target = w0;
    let mut w0_targets = Targets::new();
    w0_targets.push(Target {
        id: w0,
        dp_rank: 0,
        ..Target::default()
    });
    redirected.picked = PickRecord::of(&w0_targets);
    store.issue(redirected).expect("redirected lease");
    store.with_snapshot(|world| {
        world
            .spec()
            .engine()
            .prefill_reserved((w0, 0), 3, now_us, 8_192, 0, || true);
    });
    assert!(
        prefill_done(w0) > now_us,
        "provisional prefill should be visible before out-of-pick dispatch"
    );
    let outside = proto::Dispatched {
        target_index: 5,
        ..a_dispatched(3)
    };
    dispatched(&store, &hand, &outside, t0 + Duration::from_millis(1))
        .expect("out-of-pick dispatch reads");
    assert_eq!(
        prefill_done(w0),
        0,
        "out-of-pick dispatch must immediately retire target 0's provisional prefill"
    );

    // 4. Completing an absent side (`Side::Single` or `Side::Encode`) on a
    // paired lease must NOT retire the pair's pending prefill reservation;
    // only `Side::Prefill` retires it.
    let mut paired = lease(A, 4, t0);
    paired.lease.generation = 1;
    paired.lease.issued_micros = now_us;
    paired.lease.tokens = 8_192;
    paired.target = w0;
    let mut pair_targets = Targets::new();
    pair_targets.push(Target {
        id: w0,
        dp_rank: 0,
        pair: Some(Pair {
            decode_id: w1,
            decode_dp_rank: 0,
            ..Pair::default()
        }),
        ..Target::default()
    });
    paired.picked = PickRecord::of(&pair_targets);
    let decode = DecodeSide {
        target: w1,
        target_index: 0,
        picked: PickRecord::of_decodes(&pair_targets),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 8_192,
        untold: false,
    };
    store.issue_pair(paired, decode).expect("paired lease");
    store.with_snapshot(|world| {
        world
            .spec()
            .engine()
            .prefill_reserved((w0, 0), 4, now_us, 8_192, 0, || true);
    });
    assert!(
        prefill_done(w0) > now_us,
        "paired provisional prefill should be visible before absent-side completions"
    );
    for absent in [proto::Side::Single, proto::Side::Encode] {
        let frame = proto::Completed {
            side: absent.into(),
            ..a_completed(4, w0)
        };
        completed(&store, &hand, &frame).expect("absent-side completion on pair");
        assert!(
            prefill_done(w0) > now_us,
            "absent-side completion ({absent:?}) must not retire paired prefill reservation"
        );
    }
    let prefill_done_frame = proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(4, w0)
    };
    completed(&store, &hand, &prefill_done_frame).expect("prefill completion on pair");
    assert_eq!(
        prefill_done(w0),
        0,
        "Prefill completion on pair must retire its provisional prefill reservation"
    );
}
