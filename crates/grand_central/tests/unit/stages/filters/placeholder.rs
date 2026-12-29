use std::{
    cell::Cell,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::Worker,
    load::state::LoadSnapshot,
    test_support::{
        without_runtime_state, BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry,
    },
    worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType},
};

use super::HasRoomRule;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::Target,
        records::{decide as decide_pool, worker_id, DecisionClock, Live, PoolRecords},
        view::{Candidate, Constraints, Identity, Phase, RequestFacts},
        Decides, InProcess, LendsLists, PairAdmission, PairLists, PartnerClasses, PublishedList,
        Request, RequestMaker, WorkerLists,
    },
    stages::{
        cost_terms::{CostTerm, LoadField},
        lifecycle::Lifecycle,
    },
    store::GatewayId,
    tracking::{
        decision_guard::DecisionGuard,
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{Lease, Side},
    },
};

fn make_grpc_worker(registry: &Arc<WorkerRegistry>, url: &str, ty: WorkerType) -> Arc<dyn Worker> {
    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(ty)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&w)).expect("register");
    w
}

fn new_monitor(registry: &Arc<WorkerRegistry>) -> Arc<WorkerMonitor> {
    Arc::new(WorkerMonitor::new(
        Arc::clone(registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ))
}

fn spec_from_json(value: Value) -> AppliedSpec {
    let doc: PolicySpec = serde_json::from_value(value).expect("parse policy spec");
    AppliedSpec::validate(&doc).expect("validate policy spec")
}

fn has_room_spec_with_filters(filters: Value) -> AppliedSpec {
    spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": filters,
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
}

fn has_room_spec(w_wait: f64, w_sent: f64, cap: f64, fused: bool) -> AppliedSpec {
    let has_room = json!({
        "has-room": {
            "used": {
                "load.waiting_uncached_tokens": w_wait,
                "sent.tokens": w_sent
            },
            "capacity_per_worker": cap
        }
    });
    let filters = if fused {
        json!(["healthy", has_room])
    } else {
        json!(["healthy", "not-overloaded", has_room])
    };
    has_room_spec_with_filters(filters)
}

fn send_to(spec: &AppliedSpec, worker: &Arc<dyn Worker>, at_micros: u64, tokens: u32) {
    let lease = Lease {
        issued_micros: at_micros,
        tokens,
        ..Lease::default()
    };
    let target = Target {
        position: 0,
        id: worker_id(worker.as_ref()),
        dp_rank: 0,
        pair: None,
    };
    spec.engine()
        .on_dispatched(&lease, &target, Side::Single, 0);
}

fn pick_pos(
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    loads: &Arc<LoadSnapshot>,
    clock: &DecisionClock,
    now: Instant,
) -> Option<u32> {
    let records = PoolRecords::new(workers, spec, clock);
    let live = Live::at(spec.engine(), clock, now, Some(loads), None);
    let mut facts = RequestFacts::default();
    decide_pool(
        spec.engine(),
        &records,
        workers,
        &live,
        &mut facts,
        &Constraints::default(),
    )
    .pick()
    .and_then(|p| p.targets.first())
    .map(|t| t.position)
}

/// A placeholder of a servicer that states `ranks` as its own.
fn estimate(waiting_tokens: u32, ranks: Option<u64>) -> EngineLoad {
    EngineLoad {
        waiting_uncached_tokens: Some(waiting_tokens),
        dp_rank_count: Some(0),
        dp_rank_mask: ranks,
        ..Default::default()
    }
}

fn lone_estimate(waiting_tokens: u32) -> EngineLoad {
    estimate(waiting_tokens, Some(0b1))
}

fn idle_load() -> EngineLoad {
    EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    }
}

#[derive(Debug)]
struct OpenGates;

impl PairAdmission for OpenGates {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }
    fn has_room(&self, _: usize) -> bool {
        true
    }
}

#[tokio::test]
async fn single_placeholder_has_room_reconciles_weights_visibility_fallback_and_custom_worker() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://hr-a.invalid:50051", WorkerType::Regular);
    let b = make_grpc_worker(&registry, "grpc://hr-b.invalid:50051", WorkerType::Regular);
    b.increment_load();
    b.increment_load();
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);

    monitor.apply_pushed_load(&a, 0, &lone_estimate(4_000), t_ph);
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let bare_has_room = json!({
        "has-room": {
            "used": {
                "load.waiting_uncached_tokens": 1.0,
                "sent.tokens": 1.0
            },
            "capacity_per_worker": 5_000.0
        }
    });
    for (label, filters) in [
        ("healthy+has-room", json!(["healthy", bare_has_room])),
        (
            "healthy+not-overloaded+has-room",
            json!(["healthy", "not-overloaded", bare_has_room]),
        ),
    ] {
        let spec = has_room_spec_with_filters(filters);
        send_to(&spec, &a, clock.micros(t_send), 4_000);
        assert_eq!(
            pick_pos(&spec, &workers, &snap, &clock, now),
            Some(0),
            "{label}: 4k placeholder + 4k send must reconcile to 4k <= 5k"
        );
    }

    // Unequal weights: (2.0, 1.0) charges 8k; (1.0, 3.0) charges 12k.
    for ((w_wait, w_sent), (admit, refuse)) in [
        ((2.0, 1.0), (8_500.0, 7_500.0)),
        ((1.0, 3.0), (12_500.0, 11_500.0)),
    ] {
        let ok_spec = has_room_spec(w_wait, w_sent, admit, true);
        send_to(&ok_spec, &a, clock.micros(t_send), 4_000);
        assert_eq!(pick_pos(&ok_spec, &workers, &snap, &clock, now), Some(0));

        let tight_spec = has_room_spec(w_wait, w_sent, refuse, true);
        send_to(&tight_spec, &a, clock.micros(t_send), 4_000);
        assert_eq!(pick_pos(&tight_spec, &workers, &snap, &clock, now), Some(1));
    }

    // Independent gateway with zero local credit still sees 4k and refuses a 3.5k cap.
    let other_gw = has_room_spec(1.0, 1.0, 3_500.0, true);
    assert_eq!(pick_pos(&other_gw, &workers, &snap, &clock, now), Some(1));

    // A post-observe send is not absorbed: 4k + 4k = 8k > 5k refuses worker a.
    let post_spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    send_to(
        &post_spec,
        &a,
        clock.micros(t_ph + Duration::from_millis(2)),
        4_000,
    );
    assert_eq!(pick_pos(&post_spec, &workers, &snap, &clock, now), Some(1));

    // A placeholder that counts requests keeps the former sum: 8,000.
    let counted_mon = new_monitor(&registry);
    let counted_ph = EngineLoad {
        waiting_requests: 1,
        ..lone_estimate(4_000)
    };
    counted_mon.apply_pushed_load(&a, 0, &counted_ph, t_ph);
    counted_mon.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    counted_mon.flush_pushed_for_test();
    let snap_counted = counted_mon.load_snapshot();
    let fb_spec = has_room_spec(1.0, 1.0, 6_500.0, true);
    send_to(&fb_spec, &a, clock.micros(t_send), 4_000);
    assert_eq!(
        pick_pos(&fb_spec, &workers, &snap_counted, &clock, now),
        Some(1)
    );

    // A worker of another type, whose report is found by its address.
    let reg_custom = Arc::new(WorkerRegistry::new());
    let raw_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://hr-custom-a.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    raw_a.set_status(WorkerStatus::Ready);
    let wrapped_a = without_runtime_state(raw_a);
    reg_custom
        .register(Arc::clone(&wrapped_a))
        .expect("register");
    let raw_b = make_grpc_worker(
        &reg_custom,
        "grpc://hr-custom-b.invalid:50051",
        WorkerType::Regular,
    );
    raw_b.increment_load();
    raw_b.increment_load();
    let custom_mon = new_monitor(&reg_custom);
    custom_mon.apply_pushed_load(&wrapped_a, 0, &lone_estimate(4_000), t_ph);
    custom_mon.apply_pushed_load(&raw_b, 0, &idle_load(), t_ph);
    custom_mon.flush_pushed_for_test();
    let custom_snap = custom_mon.load_snapshot();
    let custom_workers = [Arc::clone(&wrapped_a), Arc::clone(&raw_b)];
    for (capacity, picked) in [(3_999.0, 1), (4_000.0, 0)] {
        let custom_spec = has_room_spec(1.0, 1.0, capacity, true);
        send_to(&custom_spec, &wrapped_a, clock.micros(t_send), 4_000);
        assert_eq!(
            pick_pos(&custom_spec, &custom_workers, &custom_snap, &clock, now),
            Some(picked),
            "capacity {capacity}"
        );
    }
}

#[tokio::test]
async fn buffered_grpc_placeholder_stalled_reader_observe_at_bounded_by_sent_by_in_has_room() {
    let registry = Arc::new(WorkerRegistry::new());
    let stalled = make_grpc_worker(
        &registry,
        "grpc://stall-hr-a.invalid:50051",
        WorkerType::Regular,
    );
    let peer = make_grpc_worker(
        &registry,
        "grpc://stall-hr-b.invalid:50051",
        WorkerType::Regular,
    );
    peer.increment_load();
    peer.increment_load();
    let workers = [Arc::clone(&stalled), Arc::clone(&peer)];
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();

    let t_wake = Instant::now() + Duration::from_secs(10);
    let t_before_wake = t_wake - Duration::from_millis(5);
    let t_after_wake = t_wake + Duration::from_millis(100);
    let t_read = t_wake + Duration::from_millis(300);
    let now = t_read + Duration::from_millis(10);

    monitor.apply_pushed_load_sent_by(&stalled, 0, &lone_estimate(4_000), t_read, t_wake);
    monitor.apply_pushed_load(&peer, 0, &idle_load(), t_read);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    // Send after t_wake but before t_read cannot be in the buffered placeholder (8k > 5k).
    let after_spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    send_to(&after_spec, &stalled, clock.micros(t_after_wake), 4_000);
    assert_eq!(pick_pos(&after_spec, &workers, &snap, &clock, now), Some(1));

    // Send 5 ms before t_wake (inside the 20 ms gRPC margin) reconciles to 4k <= 5k.
    let before_spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    send_to(&before_spec, &stalled, clock.micros(t_before_wake), 4_000);
    assert_eq!(
        pick_pos(&before_spec, &workers, &snap, &clock, now),
        Some(0)
    );
}

struct PairAsk<'a> {
    lists: PairLists<'a>,
    loads: &'a Arc<LoadSnapshot>,
    tokens: u32,
    seed: u64,
    session: &'static str,
}

impl RequestMaker for PairAsk<'_> {
    fn model(&self) -> &str {
        "m"
    }
    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        Request {
            id: b"pd",
            facts: RequestFacts {
                model: "m",
                phase: Phase::Prefill,
                prompt_tokens: self.tokens,
                seed: self.seed,
                session_key: Identity::plain(self.session),
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        }
    }
    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        Some(self.loads)
    }
}

impl LendsLists for PairAsk<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Pair(self.lists)
    }
}

#[tokio::test]
async fn an_estimate_covers_a_booked_decode_only_past_the_profiles_report_delay() {
    // The delay, how long after the booking the estimate arrives, and the next pair's decode.
    for (delay_ms, arrives_after_ms, decode) in [
        (None, 5, 1),
        (None, 19, 1),
        (None, 21, 0),
        (Some(100), 5, 1),
        (Some(100), 99, 1),
        (Some(100), 101, 0),
        (Some(100), 119, 0),
    ] {
        assert_eq!(
            decode_after_a_booking(delay_ms, arrives_after_ms),
            Some(decode),
            "a delay of {delay_ms:?}, an estimate {arrives_after_ms} ms after the booking"
        );
    }
}

/// `d0` is booked 4,000 tokens and then estimates 4,000: 8,000 of its 5,000 if they are two
/// requests'. `d1` is empty with more requests in flight.
fn decode_after_a_booking(delay_ms: Option<u32>, arrives_after_ms: u64) -> Option<u32> {
    let registry = Arc::new(WorkerRegistry::new());
    let p0 = make_grpc_worker(
        &registry,
        "grpc://pd-hr-p0.invalid:50051",
        WorkerType::Prefill,
    );
    let d0 = make_grpc_worker(
        &registry,
        "grpc://pd-hr-d0.invalid:50051",
        WorkerType::Decode,
    );
    let d1 = make_grpc_worker(
        &registry,
        "grpc://pd-hr-d1.invalid:50051",
        WorkerType::Decode,
    );
    d1.increment_load();
    d1.increment_load();
    let monitor = new_monitor(&registry);

    let spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "sessions": { "sticky": {} },
        "profiles": {
            "prefill": { "filter": ["healthy"], "pick": "round-robin" },
            "decode": {
                "sent_report_delay_ms": delay_ms,
                "filter": [
                    {
                        "has-room": {
                            "used": {
                                "load.waiting_uncached_tokens": 1.0,
                                "sent.tokens": 1.0
                            },
                            "capacity_per_worker": 5_000.0
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "sessions": "sticky",
            "profile": { "prefill": "prefill", "decode": "decode" }
        }]
    }));
    let engine = InProcess::new(spec);
    let p_list = PublishedList::new(Arc::from([Arc::clone(&p0)]));
    let d_list = PublishedList::new(Arc::from([Arc::clone(&d0), Arc::clone(&d1)]));
    let classes = PartnerClasses::number(2, [&[0u32, 1][..]]);
    let gates = OpenGates;
    let pair_lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &gates);

    let t_issue = Instant::now() + Duration::from_secs(10);
    monitor.apply_pushed_load(&p0, 0, &idle_load(), t_issue);
    monitor.apply_pushed_load(&d0, 0, &idle_load(), t_issue);
    monitor.apply_pushed_load(&d1, 0, &idle_load(), t_issue);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();

    let decode_of = |loads: &Arc<LoadSnapshot>, tokens, seed, session, at| {
        engine
            .decide_under(
                GatewayId::LOCAL,
                &PairAsk {
                    lists: pair_lists,
                    loads,
                    tokens,
                    seed,
                    session,
                },
                at,
            )
            .expect("pd decision")
            .whole()
            .expect("whole")
            .0
            .decision
            .pick()
            .and_then(|p| p.targets.first()?.pair)
            .map(|p| p.decode_position)
    };
    assert_eq!(decode_of(&snap1, 4_000, 1, "pd-s1", t_issue), Some(0));
    d0.increment_load();

    let arrived = t_issue + Duration::from_millis(arrives_after_ms);
    monitor.apply_pushed_load(&d0, 0, &lone_estimate(4_000), arrived);
    monitor.apply_pushed_load(&d1, 0, &idle_load(), arrived);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    let next = arrived + Duration::from_millis(1);
    decode_of(&snap2, 1_000, 2, "pd-s2", next)
}

/// The first pick books a decode on one worker. The host sends the pair to the alternate, whose
/// decode is then credited at its dispatch, 5 ms before the alternate's estimate of it.
#[tokio::test]
async fn a_decode_sent_to_an_alternate_is_in_the_estimate_that_follows_it() {
    let registry = Arc::new(WorkerRegistry::new());
    let made = |name: &str, ty| {
        let url = format!("grpc://alternate-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, ty)
    };
    let prefills = ["p0", "p1"].map(|name| made(name, WorkerType::Prefill));
    let decodes = ["d0", "d1"].map(|name| made(name, WorkerType::Decode));
    let monitor = new_monitor(&registry);
    let engine = InProcess::new(spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "prefill": { "score": ["least-requests"], "pick": "best" },
            "decode": {
                "filter": [{ "has-room": {
                    "used": { "load.waiting_uncached_tokens": 1.0, "sent.tokens": 1.0 },
                    "capacity_per_worker": 5_000.0
                } }],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "pd-pair",
            "profile": { "prefill": "prefill", "decode": "decode" }
        }]
    })));
    let p_list = PublishedList::new(Arc::from(prefills.clone()));
    let d_list = PublishedList::new(Arc::from(decodes.clone()));
    let classes = PartnerClasses::number(2, [&[0u32, 1][..]; 2]);
    let gates = OpenGates;
    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &gates);
    let sent_at = Instant::now() + Duration::from_secs(10);
    for worker in prefills.iter().chain(&decodes) {
        monitor.apply_pushed_load(worker, 0, &idle_load(), sent_at);
    }
    monitor.flush_pushed_for_test();
    let guard_at = |loads: &Arc<LoadSnapshot>, seed, at| {
        let ask = PairAsk {
            lists,
            loads,
            tokens: 4_000,
            seed,
            session: "",
        };
        DecisionGuard::decide_under(&engine, GatewayId::LOCAL, &ask, at).expect("a decision")
    };
    let decode_of = |target: &Target| target.pair.expect("a pair").decode_position;

    let mut guard = guard_at(&monitor.load_snapshot(), 1, sent_at);
    let first = decode_of(&guard.decision().pick().expect("a pick").targets.as_slice()[0]);
    let taken = decode_of(&guard.take(1).expect("the alternate target"));
    assert_ne!(taken, first, "the alternate names the other decode");
    guard.dispatched(sent_at);
    guard.dispatched_decode(sent_at);

    let [taken_worker, first_worker] = [taken, first].map(|at| &decodes[at as usize]);
    taken_worker.increment_load();
    let arrived = sent_at + Duration::from_millis(5);
    monitor.apply_pushed_load(taken_worker, 0, &lone_estimate(4_000), arrived);
    monitor.apply_pushed_load(first_worker, 0, &waiting_load(1, 5_500), arrived);
    monitor.flush_pushed_for_test();
    let next = guard_at(
        &monitor.load_snapshot(),
        2,
        arrived + Duration::from_millis(1),
    );
    let picked = next
        .decision()
        .pick()
        .map(|pick| decode_of(&pick.targets.as_slice()[0]));
    assert_eq!(picked, Some(taken), "it holds 4,000 of its 5,000");
}

/// The estimate arrives 5 ms behind the word of a send of 4,000 tokens, and holds 4,000.
#[cfg(feature = "controller")]
#[tokio::test]
async fn a_send_counted_at_its_issue_is_in_no_estimate_but_by_the_report_delay() {
    use crate::engine::framework::admission::booked::Key;

    let registry = Arc::new(WorkerRegistry::new());
    let workers = ["a", "b"].map(|name| {
        let url = format!("grpc://issued-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    });
    workers[1].increment_load();
    let clock = DecisionClock::new();
    let told = Instant::now() + Duration::from_secs(10);
    let arrived = told + Duration::from_millis(5);
    let monitor = new_monitor(&registry);
    monitor.apply_pushed_load(&workers[0], 0, &lone_estimate(4_000), arrived);
    monitor.apply_pushed_load(&workers[1], 0, &idle_load(), arrived);
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();
    let issues = ["a single", "a decode", "a booked decode"];
    let early = issues.map(|told| [(told, None, 1), (told, Some(4), 0), (told, Some(6), 1)]);
    let sent = [("a dispatch", None, 0)];
    for (told_of, delay_ms, picked) in early.into_iter().flatten().chain(sent) {
        let spec = spec_from_json(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": { "p": {
                "sent_report_delay_ms": delay_ms,
                "filter": ["healthy", { "has-room": {
                    "used": { "load.waiting_uncached_tokens": 1.0, "sent.tokens": 1.0 },
                    "capacity_per_worker": 5_000.0
                } }],
                "score": ["least-requests"],
                "pick": "best"
            } },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }));
        let lease = Lease {
            issued_micros: clock.micros(told),
            tokens: 4_000,
            ..Lease::default()
        };
        let target = Target {
            id: worker_id(workers[0].as_ref()),
            ..Target::default()
        };
        let engine = spec.engine();
        match told_of {
            "a single" => engine.single_issued(&lease, &target, || true, || 0),
            "a decode" => engine.decode_issued(&lease, &target, || true),
            "a booked decode" => {
                let key = (lease.generation, Key::Lease(lease.id.0));
                engine.decode_issued_booked(&lease, &target, || true, key);
            }
            _ => engine.dispatched_sent(&lease, &target, Side::Single, 0, || true),
        }
        let now = arrived + Duration::from_millis(1);
        assert_eq!(
            pick_pos(&spec, &workers, &loads, &clock, now),
            Some(picked),
            "{told_of}, a delay of {delay_ms:?}"
        );
    }
}

#[tokio::test]
async fn folded_token_mass_credits_compatible_placeholder_without_256_clip() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(
        &registry,
        "grpc://fold-hr-a.invalid:50051",
        WorkerType::Regular,
    );
    let b = make_grpc_worker(
        &registry,
        "grpc://fold-hr-b.invalid:50051",
        WorkerType::Regular,
    );
    b.increment_load();
    b.increment_load();
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_send = t0 + Duration::from_millis(95);
    let t_ph = t0 + Duration::from_millis(100);
    let now = t0 + Duration::from_millis(110);

    let monitor = new_monitor(&registry);
    monitor.apply_pushed_load(&a, 0, &lone_estimate(9_000), t_ph);
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let spec = has_room_spec(1.0, 1.0, 9_100.0, true);
    for _ in 0..9_000 {
        send_to(&spec, &a, clock.micros(t_send), 1);
    }
    assert_eq!(pick_pos(&spec, &workers, &snap, &clock, now), Some(0));

    // With a post-cutoff send forcing the O(n) path, folded mass must still credit the placeholder.
    let spec_post = has_room_spec(1.0, 1.0, 9_600.0, true);
    for _ in 0..9_000 {
        send_to(&spec_post, &a, clock.micros(t_send), 1);
    }
    send_to(
        &spec_post,
        &a,
        clock.micros(t_ph + Duration::from_millis(5)),
        500,
    );
    assert_eq!(pick_pos(&spec_post, &workers, &snap, &clock, now), Some(0));
}

fn waiting_load(waiting_requests: u32, waiting_tokens: u32) -> EngineLoad {
    EngineLoad {
        waiting_requests,
        waiting_uncached_tokens: Some(waiting_tokens),
        dp_rank_count: Some(1),
        ..Default::default()
    }
}

#[tokio::test]
async fn a_sum_on_the_bound_keeps_its_worker_while_a_placeholder_waits() {
    let registry = Arc::new(WorkerRegistry::new());
    let named = |name: &str| {
        let url = format!("grpc://bound-hr-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    };
    let (placeholder, ordinary, other) = (named("ph"), named("plain"), named("other"));
    other.increment_load();
    other.increment_load();
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);
    monitor.apply_pushed_load(&placeholder, 0, &lone_estimate(1_024), t_ph);
    monitor.apply_pushed_load(&ordinary, 0, &waiting_load(1, 1), t_send);
    monitor.apply_pushed_load(&other, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let rule = |used: Value, capacity: f64, headroom: f64| {
        has_room_spec_with_filters(json!([
            "healthy",
            { "has-room": {
                "used": used, "capacity_per_worker": capacity, "headroom": headroom
            } }
        ]))
    };

    // All 1,024 tokens are shared, so the dearer price alone counts: 921.6, the bound itself.
    let shared = [(0.3, 0.9), (0.9, 0.3)].map(|(waiting, sent)| {
        let used = json!({ "load.waiting_uncached_tokens": waiting, "sent.tokens": sent });
        let spec = rule(used, 1_024.0, 0.1);
        send_to(&spec, &placeholder, clock.micros(t_send), 1_024);
        let workers = [Arc::clone(&placeholder), Arc::clone(&other)];
        pick_pos(&spec, &workers, &snap, &clock, now)
    });

    // (0.1 + 0.2) + 2.7 is 3 and 0.1 + (0.2 + 2.7) is above it: another worker's placeholder must
    // not change the order an ordinary worker's sum is taken in.
    let used = json!({
        "load.waiting_uncached_tokens": 0.1, "sent.requests": 0.2, "sent.tokens": 2.7
    });
    let spec = rule(used, 3.0, 0.0);
    send_to(&spec, &ordinary, clock.micros(t_ph), 1);
    let workers = [Arc::clone(&ordinary), Arc::clone(&other)];
    let ordinary = pick_pos(&spec, &workers, &snap, &clock, now);
    assert_eq!((shared, ordinary), ([Some(0); 2], Some(0)));
}

/// What `rule` makes of the row before its bound, or `None` where the row lacks a named value.
fn charged(rule: &HasRoomRule, facts: &RequestFacts<'_>, row: &Candidate) -> Option<f64> {
    let sum = Cell::new(None);
    // Refused, so that the row is asked for its last sum.
    let within = |used| {
        sum.set(Some(used));
        false
    };
    by_names!(rule, keep_row(facts, row, within));
    sum.get()
}

#[tokio::test]
async fn shared_tokens_leave_the_cheaper_term_and_other_rows_keep_their_sum_to_the_bit() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let at = |ms: u64| t0 + Duration::from_millis(ms);
    let now = at(200);
    // The ranks' reports, the sends, and the tokens that a report and the sends share.
    type Case = (
        &'static str,
        Vec<(EngineLoad, u64)>,
        &'static [(u64, u32)],
        u32,
    );
    let cases: [Case; 7] = [
        (
            "whole",
            vec![(lone_estimate(1_024), 100)],
            &[(90, 1_024)],
            1_024,
        ),
        (
            "part",
            vec![(lone_estimate(777), 100)],
            &[(90, 333), (150, 41)],
            333,
        ),
        (
            "capped",
            vec![(lone_estimate(333), 100)],
            &[(90, 1_001)],
            333,
        ),
        (
            "of two ranks",
            vec![(estimate(777, Some(0b11)), 100)],
            &[(90, 333)],
            0,
        ),
        (
            "sent after",
            vec![(lone_estimate(777), 100)],
            &[(150, 333)],
            0,
        ),
        (
            "ordinary",
            vec![(waiting_load(1, 777), 100)],
            &[(150, 333)],
            0,
        ),
        ("no send", vec![(lone_estimate(777), 100)], &[], 0),
    ];
    let credit = Arc::new(DispatchCredit::new(SentSettings::default()));
    let workers: Vec<Arc<dyn Worker>> = (0..cases.len())
        .zip(&cases)
        .map(|(i, (_, ranks, sends, _))| {
            let url = format!("grpc://bits-hr-{i}.invalid:50051");
            let worker = make_grpc_worker(&registry, &url, WorkerType::Regular);
            for (rank, (load, ms)) in (0..).zip(ranks) {
                monitor.apply_pushed_load(&worker, rank, load, at(*ms));
            }
            for &(ms, tokens) in *sends {
                let lease = Lease {
                    issued_micros: clock.micros(at(ms)),
                    tokens,
                    ..Lease::default()
                };
                let target = Target {
                    position: 0,
                    id: worker_id(worker.as_ref()),
                    dp_rank: 0,
                    pair: None,
                };
                credit.dispatched(&lease, &target, Side::Single, 0, || true);
            }
            worker
        })
        .collect();
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let spec = has_room_spec(1.0, 1.0, 1.0, true);
    let live = Live::at(spec.engine(), &clock, now, Some(&snap), None);
    let records = PoolRecords::new(&workers, &spec, &clock);
    let facts = RequestFacts {
        now_micros: live.now_micros(),
        ..RequestFacts::default()
    };

    // Under a price below zero no token leaves a term: that would raise the sum.
    let prices = [-0.7, 0.1, 0.2, 0.3, 0.7, 0.9, 1.0, 1.1, 2.7, 3.0];
    let waiting = CostTerm::Load(LoadField::WaitingUncachedTokens);
    let mut lower = 0;
    for w in prices {
        for s in prices {
            for r in prices {
                let terms = [
                    (waiting, w),
                    (CostTerm::SentRequests, r),
                    (CostTerm::SentTokens, s),
                ];
                let rule = HasRoomRule::new(&terms, 0.0, 0.0, 1.0, 0.0, Some(Arc::clone(&credit)));
                for (i, (name, _, sends, shared)) in (0u32..).zip(&cases) {
                    let row = records.read(&workers, &live, i).expect("a row");
                    let held = row.load.expect("a report").waiting_uncached_tokens;
                    let sent: u32 = sends.iter().map(|&(_, tokens)| tokens).sum();
                    let shared = if w > 0.0 && s > 0.0 { *shared } else { 0 };
                    let (from_waiting, from_sent) = if w < s { (shared, 0) } else { (0, shared) };
                    let right = f64::from(held - from_waiting) * w
                        + sends.len() as f64 * r
                        + f64::from(sent - from_sent) * s;
                    // The same row as a stage makes one: it does not say whose estimate it holds.
                    let mut made = row;
                    made.load.as_mut().expect("a report").lone_estimate_lead_ms = 0;
                    let [once, twice] =
                        [row, made].map(|row| charged(&rule, &facts, &row).expect("a sum"));
                    let what = format!("{name}: waiting {w}, sent {s}, request {r}");
                    assert_eq!(
                        once.to_bits(),
                        right.to_bits(),
                        "{what}: {once} for {right}"
                    );
                    if shared == 0 {
                        assert_eq!(
                            once.to_bits(),
                            twice.to_bits(),
                            "{what}: {once} for {twice}"
                        );
                    } else {
                        assert!(once < twice, "{what}: {once} for {twice}");
                        lower += 1;
                    }
                }
            }
        }
    }
    assert_eq!(lower, 3 * 9 * 9 * prices.len());
}

#[tokio::test]
async fn only_the_estimate_of_a_lone_rank_covers_a_send_made_before_it_arrived() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let read_at = Instant::now() + Duration::from_secs(5);
    let after = |ms| read_at + Duration::from_millis(ms);
    let now = after(15);
    let other = make_grpc_worker(
        &registry,
        "grpc://lone-hr-other.invalid:50051",
        WorkerType::Regular,
    );
    other.increment_load();
    monitor.apply_pushed_load(&other, 0, &idle_load(), after(10));

    // A servicer reads all its ranks before it sends the first. With two, rank 0's estimate was read
    // at 0 ms, waited for the read of rank 1 and arrived at 10 ms: it cannot hold a send of 5 ms.
    type Case = (
        &'static str,
        Option<(usize, usize)>,
        Vec<(i32, EngineLoad)>,
        bool,
    );
    let (one, two) = (Some(0b1), Some(0b11));
    let cases: [Case; 7] = [
        ("one rank", None, vec![(0, estimate(4_000, one))], true),
        (
            "the first of two",
            None,
            vec![(0, estimate(4_000, two)), (1, estimate(0, two))],
            false,
        ),
        (
            "the second of two",
            None,
            vec![(0, estimate(0, two)), (1, estimate(4_000, two))],
            false,
        ),
        (
            "one of two, the other silent",
            None,
            vec![(0, estimate(4_000, two))],
            false,
        ),
        (
            "a count of ranks that is not stated",
            None,
            vec![(0, estimate(4_000, None))],
            false,
        ),
        (
            "a worker pinned to one of two",
            Some((0, 2)),
            vec![(0, estimate(4_000, two))],
            false,
        ),
        (
            "a worker pinned to the only one",
            Some((0, 1)),
            vec![(0, estimate(4_000, one))],
            true,
        ),
    ];
    let workers: Vec<Arc<dyn Worker>> = (0..)
        .zip(&cases)
        .map(|(i, (_, pinned, records, _))| {
            let mut builder = BasicWorkerBuilder::new(format!("grpc://lone-hr-{i}.invalid:50051"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm);
            if let Some((rank, size)) = pinned {
                builder = builder.dp_config(*rank, *size);
            }
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("register");
            for (rank, record) in records {
                monitor.apply_pushed_load(&worker, *rank, record, after(10));
            }
            worker
        })
        .collect();
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let picked: Vec<_> = (cases.iter().zip(&workers))
        .map(|((name, ..), worker)| {
            let picks = [5_000.0, 7_999.0, 8_000.0].map(|capacity| {
                let spec = has_room_spec(1.0, 1.0, capacity, true);
                send_to(&spec, worker, clock.micros(after(5)), 4_000);
                let workers = [Arc::clone(worker), Arc::clone(&other)];
                pick_pos(&spec, &workers, &snap, &clock, now)
            });
            (*name, picks)
        })
        .collect();
    let right: Vec<_> = (cases.iter())
        .map(|(name, .., lone)| {
            let below = Some(u32::from(!lone));
            (*name, [below, below, Some(0)])
        })
        .collect();
    assert_eq!(picked, right);
}

#[tokio::test]
async fn an_estimate_older_than_the_clock_covers_no_send() {
    let registry = Arc::new(WorkerRegistry::new());
    let named = |name: &str| {
        let url = format!("grpc://old-hr-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    };
    let (worker, other) = (named("a"), named("b"));
    other.increment_load();
    let monitor = new_monitor(&registry);
    let origin = Instant::now() + Duration::from_secs(5);
    let clock = DecisionClock::from_origin(origin);
    let arrived = origin - Duration::from_secs(1);
    monitor.apply_pushed_load(&worker, 0, &lone_estimate(4_000), arrived);
    monitor.apply_pushed_load(&other, 0, &idle_load(), arrived);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    // The row's date reads 0 on this clock, and the send came 5 ms after that.
    let spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    let sent_at = origin + Duration::from_millis(5);
    send_to(&spec, &worker, clock.micros(sent_at), 4_000);
    let now = origin + Duration::from_millis(10);
    let workers = [worker, other];
    assert_eq!(pick_pos(&spec, &workers, &snap, &clock, now), Some(1));
}
