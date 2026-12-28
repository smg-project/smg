use std::{
    borrow::Cow,
    cell::Cell,
    fmt,
    sync::{
        atomic::{AtomicU32, AtomicUsize, Ordering},
        Arc, Barrier, Mutex,
    },
    time::{Duration, Instant},
};

use kv_index::{record_in, PlacementMap};
use serde_json::{json, Value};
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::Worker,
    load::state::{LoadSnapshot, OverlapRank},
    runtime::PoolRoutingSummary,
    test_support::{
        count_worker_reads, without_runtime_state, BasicWorkerBuilder, LoadReaders, WorkerMonitor,
        WorkerRegistry,
    },
    worker::{
        ConnectionMode, RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus,
        WorkerType,
    },
};

use super::HasRoomRule;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{LiftedVeto, ShadowKind, Target},
        explain::shadow::{Shadow, Shadowed},
        framework::{Filter, Scratch, ShadowRows},
        records::{
            decide as decide_pool, decide_by_canary, decide_or_again, with_shadow, worker_id,
            DecisionClock, Live, PoolRecords,
        },
        view::{
            AffinityHolder, AffinityRows, Candidate, Cap, Constraints, Identity, LoadRow,
            MediaCounts, OverlapView, Phase, PoolFacts, RequestFacts, Role,
        },
        CacheIndex, CacheIndexes, Decides, DecisionEngine, EncodeItems, EncodeLists, EncodePlaced,
        EncoderFacts, FixedFacts, InProcess, LendsLists, PairAdmission, PairLists, PartnerClasses,
        PublishedList, Request, RequestMaker, TokenKey, WorkerLists,
    },
    load::load_report::single_placeholder_cap,
    stages::{
        cost_terms::{CostTerm, LoadField},
        lifecycle::Lifecycle,
        StageRegistry,
    },
    store::GatewayId,
    tracking::{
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

fn ph_load(waiting_tokens: u32, age_ms: u32) -> EngineLoad {
    EngineLoad {
        waiting_uncached_tokens: Some(waiting_tokens),
        dp_rank_count: Some(0),
        age_ms,
        ..Default::default()
    }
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

struct MapHost(Arc<PlacementMap>);

impl CacheIndexes for MapHost {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        None
    }
    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }
    fn placement_map(&self, _: &str, _: Phase) -> Option<Arc<PlacementMap>> {
        Some(Arc::clone(&self.0))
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

    monitor.apply_pushed_load(&a, 0, &ph_load(4_000, 0), t_ph);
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

    // Two active waiting ranks (m >= 2) fall back safely to additive accounting (never over-admit).
    let two_mon = new_monitor(&registry);
    two_mon.apply_pushed_load(&a, 0, &ph_load(2_000, 0), t_ph);
    two_mon.apply_pushed_load(&a, 1, &ph_load(2_000, 0), t_ph);
    two_mon.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    two_mon.flush_pushed_for_test();
    let snap_two = two_mon.load_snapshot();
    let fb_spec = has_room_spec(1.0, 1.0, 6_500.0, true);
    send_to(&fb_spec, &a, clock.micros(t_send), 4_000);
    assert_eq!(
        pick_pos(&fb_spec, &workers, &snap_two, &clock, now),
        Some(1)
    );

    // Counted placeholder (waiting_reqs > 0) also falls back safely to additive accounting.
    let counted_mon = new_monitor(&registry);
    let counted_ph = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    counted_mon.apply_pushed_load(&a, 0, &counted_ph, t_ph);
    counted_mon.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    counted_mon.flush_pushed_for_test();
    let snap_counted = counted_mon.load_snapshot();
    assert_eq!(
        pick_pos(&fb_spec, &workers, &snap_counted, &clock, now),
        Some(1)
    );

    // A list with a worker of another type keeps the former sum: 8,000.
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
    custom_mon.apply_pushed_load(&wrapped_a, 0, &ph_load(4_000, 0), t_ph);
    custom_mon.apply_pushed_load(&raw_b, 0, &idle_load(), t_ph);
    custom_mon.flush_pushed_for_test();
    let custom_snap = custom_mon.load_snapshot();
    let custom_workers = [Arc::clone(&wrapped_a), Arc::clone(&raw_b)];
    for (capacity, picked) in [(7_999.0, 1), (8_000.0, 0)] {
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

    monitor.apply_pushed_load_sent_by(&stalled, 0, &ph_load(4_000, 0), t_read, t_wake);
    monitor.apply_pushed_load(&peer, 0, &idle_load(), t_read);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let ranks = snap
        .overlap_ranks_for(stalled.as_ref())
        .expect("overlap ranks");
    assert_eq!(ranks[0].observe_at, t_wake);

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

#[tokio::test]
async fn pd_decode_booking_inside_sent_report_delay_is_not_absorbed_by_placeholder() {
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
                "sent_report_delay_ms": 100,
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

    // Inside the 100 ms delay, d0's pending 4k booking must not match the 4k placeholder (8k > 5k).
    let t_early = t_issue + Duration::from_millis(20);
    monitor.apply_pushed_load(&d0, 0, &ph_load(4_000, 0), t_early);
    monitor.apply_pushed_load(&d1, 0, &idle_load(), t_early);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();
    assert_eq!(
        decode_of(
            &snap2,
            1_000,
            2,
            "pd-s2",
            t_early + Duration::from_millis(5)
        ),
        Some(1)
    );

    // Past the 100 ms delay (inside the 20 ms gRPC margin), d0 reconciles to 4k <= 5k.
    let t_after = t_issue + Duration::from_millis(105);
    monitor.apply_pushed_load(&d0, 0, &ph_load(4_000, 0), t_after);
    monitor.apply_pushed_load(&d1, 0, &idle_load(), t_after);
    monitor.flush_pushed_for_test();
    let snap3 = monitor.load_snapshot();
    assert_eq!(
        decode_of(
            &snap3,
            1_000,
            3,
            "pd-s3",
            t_after + Duration::from_millis(5)
        ),
        Some(0)
    );
}

#[tokio::test]
async fn encoder_class_filtering_keeps_each_encoders_own_placeholder_overlap() {
    let registry = Arc::new(WorkerRegistry::new());
    let p0 = make_grpc_worker(
        &registry,
        "grpc://epd-hr-p0.invalid:50051",
        WorkerType::Regular,
    );
    let d0 = make_grpc_worker(
        &registry,
        "grpc://epd-hr-d0.invalid:50051",
        WorkerType::Regular,
    );
    let e0 = make_grpc_worker(
        &registry,
        "grpc://epd-hr-e0.invalid:50051",
        WorkerType::Regular,
    );
    let e1 = make_grpc_worker(
        &registry,
        "grpc://epd-hr-e1.invalid:50051",
        WorkerType::Regular,
    );
    let e2 = make_grpc_worker(
        &registry,
        "grpc://epd-hr-e2.invalid:50051",
        WorkerType::Regular,
    );
    e2.increment_load();
    e2.increment_load();
    let monitor = new_monitor(&registry);

    let spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "enc": {
                "filter": [
                    "healthy",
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
            },
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "bindings": [{
            "match": { "model": "*" },
            "plan": "epd",
            "profile": { "encode": "enc", "prefill": "rr", "decode": "rr" }
        }]
    }));
    let engine = InProcess::new(spec);
    let p_list = PublishedList::new(Arc::from([Arc::clone(&p0)]));
    let d_list = PublishedList::new(Arc::from([Arc::clone(&d0)]));
    let e_list = PublishedList::with_facts(
        // One encoder is listed twice, so no id of the list tells a place.
        Arc::from([
            Arc::clone(&e0),
            Arc::clone(&e1),
            Arc::clone(&e2),
            Arc::clone(&e0),
        ]),
        |_| FixedFacts {
            vision: true,
            ..FixedFacts::default()
        },
    );
    let classes = PartnerClasses::number(1, [&[0u32][..]]);
    let gates = OpenGates;
    let enc_facts = [
        EncoderFacts {
            class: 1,
            ..EncoderFacts::default()
        },
        EncoderFacts {
            class: 2,
            ..EncoderFacts::default()
        },
        EncoderFacts {
            class: 2,
            ..EncoderFacts::default()
        },
        EncoderFacts {
            class: 1,
            ..EncoderFacts::default()
        },
    ];
    let prefill_classes = [2u32];
    let pair = PairLists::of(p_list.lent(), d_list.lent(), &classes, &gates);
    let lists = EncodeLists::of(pair, e_list.lent(), &enc_facts, &prefill_classes);

    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);
    for w in [&p0, &d0, &e0, &e1, &e2] {
        monitor.apply_pushed_load(w, 0, &idle_load(), t_send);
    }
    monitor.flush_pushed_for_test();
    let snap_seed = monitor.load_snapshot();

    let keys = [Identity::plain("img-1")];
    let make_req = |id: &'static [u8], tokens| Request {
        id,
        facts: RequestFacts {
            model: "m",
            phase: Phase::Prefill,
            prompt_tokens: tokens,
            media: MediaCounts {
                images: 1,
                ..MediaCounts::NONE
            },
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let mut seed_req = make_req(b"epd-seed", 4_000);
    let mut placed_seed = EncodePlaced::default();
    let _ = lists.decide(
        &engine,
        Some(&snap_seed),
        t_send,
        &mut seed_req,
        EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        },
        &mut placed_seed,
    );
    assert_eq!(placed_seed.encoders().first().map(|t| t.position), Some(1));
    let lease = Lease {
        issued_micros: seed_req.facts.now_micros,
        tokens: 4_000,
        ..Lease::default()
    };
    engine.with_spec(|s| {
        s.engine()
            .on_dispatched(&lease, &placed_seed.encoders()[0], Side::Encode, 0);
    });
    e1.increment_load();

    monitor.apply_pushed_load(&e0, 0, &ph_load(9_000, 2_000), t_ph);
    monitor.apply_pushed_load(&e1, 0, &ph_load(4_000, 0), t_ph);
    monitor.apply_pushed_load(&e2, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let mut req = make_req(b"epd-2", 1_000);
    let mut placed = EncodePlaced::default();
    let _ = lists.decide(
        &engine,
        Some(&snap),
        now,
        &mut req,
        EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        },
        &mut placed,
    );
    assert_eq!(placed.encoders().first().map(|t| t.position), Some(1));
}

#[tokio::test]
async fn affinity_holder_preselection_reconciles_placeholder_overlap_under_has_room() {
    struct TokenAsk<'a> {
        list: &'a PublishedList,
        loads: &'a Arc<LoadSnapshot>,
        ids: &'a [u32],
        tokens: u32,
        seed: u64,
    }
    impl RequestMaker for TokenAsk<'_> {
        fn model(&self) -> &str {
            "m"
        }
        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request {
                id: b"aff",
                facts: RequestFacts {
                    model: "m",
                    phase: Phase::Single,
                    prompt_tokens: self.tokens,
                    seed: self.seed,
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            }
        }
        fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
            Some(TokenKey::of(Cow::Borrowed(self.ids), 0))
        }
        fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
            Some(self.loads)
        }
    }
    impl LendsLists for TokenAsk<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.list.lent())
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let w0 = make_grpc_worker(
        &registry,
        "grpc://aff-hr-0.invalid:50051",
        WorkerType::Regular,
    );
    let w1 = make_grpc_worker(
        &registry,
        "grpc://aff-hr-1.invalid:50051",
        WorkerType::Regular,
    );
    let monitor = new_monitor(&registry);

    let spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "boundaries": [16, 48] },
        "index": { "*": { "kind": "hash" } },
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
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
                "score": [
                    { "prefix-affinity": { "weight": 3.0, "threshold": 0.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    let map = Arc::new(PlacementMap::new());
    let engine = InProcess::new(spec);
    engine
        .affinity()
        .set_indexes(Arc::new(MapHost(Arc::clone(&map))));
    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));

    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);
    let ids: Vec<u32> = (1..=48).collect();
    let ttl = Duration::from_secs(60);
    record_in(
        &map,
        None::<[u32; 2]>,
        &ids,
        &[16, 48],
        w0.url(),
        t_send,
        ttl,
    );
    record_in(&map, None::<[u32; 2]>, &ids, &[16], w1.url(), t_send, ttl);

    monitor.apply_pushed_load(&w0, 0, &idle_load(), t_send);
    monitor.apply_pushed_load(&w1, 0, &idle_load(), t_send);
    monitor.flush_pushed_for_test();
    let snap_seed = monitor.load_snapshot();
    let first = engine
        .decide_under(
            GatewayId::LOCAL,
            &TokenAsk {
                list: &list,
                loads: &snap_seed,
                ids: &ids,
                tokens: 4_000,
                seed: 1,
            },
            t_send,
        )
        .expect("seed")
        .whole()
        .expect("whole")
        .0;
    let t0 = *first
        .decision
        .pick()
        .and_then(|p| p.targets.first())
        .expect("target");
    assert_eq!(t0.position, 0);
    let lease = first.lease.expect("lease").lease;
    engine.with_spec(|s| s.engine().on_dispatched(&lease, &t0, Side::Single, 0));
    w0.increment_load();

    monitor.apply_pushed_load(&w0, 0, &ph_load(4_000, 0), t_ph);
    monitor.apply_pushed_load(&w1, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let second = engine
        .decide_under(
            GatewayId::LOCAL,
            &TokenAsk {
                list: &list,
                loads: &snap,
                ids: &ids,
                tokens: 1_000,
                seed: 2,
            },
            now,
        )
        .expect("second")
        .whole()
        .expect("whole")
        .0;
    assert_eq!(
        second
            .decision
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );
}

#[tokio::test]
async fn resumed_cache_aware_draw_reconciles_a_holder_that_the_first_ask_did_not_offer() {
    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..24)
        .map(|i| {
            let url = format!("grpc://resume-hr-{i}.invalid:50051");
            make_grpc_worker(&registry, &url, WorkerType::Regular)
        })
        .collect();
    // Two holders that no filter keeps, one with a placeholder and no request, and ordinary rows.
    let (refused, offered) = ([0, 1], 2);
    for row in refused {
        workers[row as usize].set_overloaded(true);
    }
    for worker in &workers[3..] {
        worker.increment_load();
        worker.increment_load();
    }
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);
    for (i, worker) in (0..).zip(&workers) {
        let load = if i == offered {
            ph_load(4_000, 0)
        } else {
            idle_load()
        };
        monitor.apply_pushed_load(worker, 0, &load, t_ph);
    }
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let has_room = json!({ "has-room": {
        "used": { "load.waiting_uncached_tokens": 1.0, "sent.tokens": 1.0 },
        "capacity_per_worker": 5_000.0
    } });
    let spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": {
            "filter": ["healthy", "not-overloaded", has_room],
            "score": [
                { "prefix-affinity": { "weight": 0.1, "threshold": 0.0 } },
                { "least-requests": { "weight": 1.0 } }
            ],
            "pick": { "best": { "sample": 2 } }
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    send_to(
        &spec,
        &workers[offered as usize],
        clock.micros(t_send),
        4_000,
    );
    let holder = |row, overlap_blocks| AffinityHolder {
        row,
        overlap_blocks,
        predicted_blocks: 0,
    };
    let (full, behind) = (refused.map(|row| holder(row, 4)), [holder(offered, 2)]);

    let records = PoolRecords::new(&workers, &spec, &clock);
    let live = Live::at(spec.engine(), &clock, now, Some(&loads), None);
    let mut resumed = 0;
    for seed in 0..64u64 {
        let ask = |holders, cap| {
            let mut facts = RequestFacts {
                seed,
                named: Some(AffinityRows {
                    holders,
                    cap,
                    ..AffinityRows::default()
                }),
                ..RequestFacts::default()
            };
            let cx = Constraints::default();
            decide_or_again(spec.engine(), &records, &workers, &live, &mut facts, &cx)
        };
        if ask(&full, Cap::Filled).asks_again() != Some(true) {
            continue;
        }
        let second = ask(&behind, Cap::ReadPast);
        let pick = second.pick().expect("resumed pick");
        let first = pick.targets.first().map(|target| target.position);
        assert!(pick.trace.drew_first());
        assert_eq!(first, Some(offered), "seed {seed}");
        resumed += 1;
    }
    assert!(resumed > 32, "{resumed}");
}

#[tokio::test]
async fn drawn_canary_shadow_and_concurrent_conversion_reconcile_placeholder_overlap() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(
        &registry,
        "grpc://cs-hr-a.invalid:50051",
        WorkerType::Regular,
    );
    let b = make_grpc_worker(
        &registry,
        "grpc://cs-hr-b.invalid:50051",
        WorkerType::Regular,
    );
    b.increment_load();
    b.increment_load();
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);

    monitor.apply_pushed_load(&a, 0, &ph_load(4_000, 0), t_ph);
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();

    // Observed 4 ms before the send: under this snapshot worker a holds 8k and worker b is picked.
    monitor.apply_pushed_load(&a, 0, &ph_load(4_000, 10), t_ph + Duration::from_millis(1));
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph + Duration::from_millis(1));
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();

    let hr_profile = json!({
        "filter": [
            "healthy",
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
    });

    // Canary path (`decide_by_canary`).
    let canary_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "live": hr_profile, "can": hr_profile },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "live",
            "canary": { "profile": "can", "percent": 100 }
        }]
    }));
    send_to(&canary_spec, &a, clock.micros(t_send), 4_000);
    let c_rec = PoolRecords::new(&workers, &canary_spec, &clock);
    let c_live = Live::at(canary_spec.engine(), &clock, now, Some(&snap_a), None);
    let mut c_facts = RequestFacts::default();
    let c_dec = decide_by_canary(
        canary_spec.engine(),
        &c_rec,
        &workers,
        &c_live,
        &mut c_facts,
        &Constraints::default(),
    );
    assert_eq!(
        c_dec
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );

    // Shadow path (`with_shadow::decide`): both live and shadow must pick worker a.
    let shadow_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "live": hr_profile, "sh": hr_profile },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "live",
            "shadow": "sh"
        }]
    }));
    send_to(&shadow_spec, &a, clock.micros(t_send), 4_000);
    let s_rec = PoolRecords::new(&workers, &shadow_spec, &clock);
    let s_live = Live::at(shadow_spec.engine(), &clock, now, Some(&snap_a), None);
    let mut s_facts = RequestFacts::default();
    let no_lends = |_: u16| None;
    let (s_dec, s_shadow) = with_shadow::decide(
        shadow_spec.engine(),
        &s_rec,
        &workers,
        &s_live,
        &mut s_facts,
        &Constraints::default(),
        (0, ShadowRows::Same, &no_lends),
    );
    assert_eq!(
        s_dec
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );
    assert_eq!(
        s_shadow,
        Shadow::Said(Shadowed {
            binding: 0,
            kind: ShadowKind::Agreed,
            first: Some(worker_id(a.as_ref())),
        })
    );

    // Drawn `power-of-two` + `has-room` (`Live::at` sets `rest = false` -> `Singly::write_fast_regular`).
    let pot_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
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
                "pick": { "best": { "sample": 2 } }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    let pool16: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| {
            let w = make_grpc_worker(
                &registry,
                &format!("grpc://pot-hr-{i}.invalid:50051"),
                WorkerType::Regular,
            );
            if i < 8 {
                monitor.apply_pushed_load(&w, 0, &ph_load(4_000, 0), t_ph);
                send_to(&pot_spec, &w, clock.micros(t_send), 4_000);
            } else {
                monitor.apply_pushed_load(&w, 0, &idle_load(), t_ph);
                w.increment_load();
                w.increment_load();
            }
            w
        })
        .collect();
    monitor.flush_pushed_for_test();
    let pot_snap = monitor.load_snapshot();
    let pot_summary = PoolRoutingSummary::from_workers(&pool16).expect("summary");
    let pot_live = Live::at(pot_spec.engine(), &clock, now, Some(&pot_snap), None);
    let mut drawn_from_ph = 0usize;
    for seed in 0..32u64 {
        let mut pot_rec = PoolRecords::new(&pool16, &pot_spec, &clock);
        pot_rec.set_summary(&pot_summary);
        let mut drawn_facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let drawn_dec = decide_pool(
            pot_spec.engine(),
            &pot_rec,
            &pool16,
            &pot_live,
            &mut drawn_facts,
            &Constraints::default(),
        );
        let drawn_pick = drawn_dec.pick().expect("drawn power-of-two pick");
        if drawn_pick.trace.drew_first()
            && drawn_pick.trace.lifted == LiftedVeto::None
            && drawn_pick.targets.first().is_some_and(|t| t.position < 8)
        {
            drawn_from_ph += 1;
        }
    }
    assert!(
        drawn_from_ph >= 18,
        "expected >= 18 drawn placeholder picks across 32 seeds, got {drawn_from_ph}"
    );

    // Concurrent conversion contention (`hold_conversion` + 2-thread barrier).
    let race_spec = Arc::new(has_room_spec(1.0, 1.0, 5_000.0, true));
    send_to(&race_spec, &a, clock.micros(t_send), 4_000);
    let race_rec = Arc::new(PoolRecords::new(&workers, &race_spec, &clock));
    let held_guard = race_rec.hold_conversion();
    let live_contended = Live::at(race_spec.engine(), &clock, now, Some(&snap_a), None);
    let mut f_contended = RequestFacts::default();
    assert_eq!(
        decide_pool(
            race_spec.engine(),
            &race_rec,
            &workers,
            &live_contended,
            &mut f_contended,
            &Constraints::default(),
        )
        .pick()
        .and_then(|p| p.targets.first())
        .map(|t| t.position),
        Some(0)
    );
    drop(held_guard);

    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for tid in 0..2usize {
            let (spec, rec, bar) = (
                Arc::clone(&race_spec),
                Arc::clone(&race_rec),
                Arc::clone(&barrier),
            );
            let (sa, sb) = (Arc::clone(&snap_a), Arc::clone(&snap_b));
            let ws = workers.clone();
            let clk = &clock;
            scope.spawn(move || {
                bar.wait();
                for iter in 0..32usize {
                    let (s, right) = if (iter + tid).is_multiple_of(2) {
                        (&sa, 0)
                    } else {
                        (&sb, 1)
                    };
                    let live = Live::at(
                        spec.engine(),
                        clk,
                        now + Duration::from_millis(iter as u64),
                        Some(s),
                        None,
                    );
                    let mut f = RequestFacts::default();
                    let d = decide_pool(
                        spec.engine(),
                        &rec,
                        &ws,
                        &live,
                        &mut f,
                        &Constraints::default(),
                    );
                    assert_eq!(
                        d.pick().and_then(|p| p.targets.first()).map(|t| t.position),
                        Some(right)
                    );
                }
            });
        }
    });
}

#[tokio::test]
async fn nested_decision_rebinds_overlap_for_inner_snapshot_and_clock() {
    const NONE_POS: u32 = u32::MAX;

    struct NestedAsk<'a> {
        list: &'a PublishedList,
        loads: &'a Arc<LoadSnapshot>,
        facts: RequestFacts<'a>,
        ids: &'a [u32],
    }
    impl RequestMaker for NestedAsk<'_> {
        fn model(&self) -> &str {
            "m"
        }
        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request {
                id: b"nested",
                facts: self.facts,
                constraints: Constraints::default(),
            }
        }
        fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
            Some(TokenKey::of(Cow::Borrowed(self.ids), 0))
        }
        fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
            Some(self.loads)
        }
    }
    impl LendsLists for NestedAsk<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.list.lent())
        }
    }

    #[derive(Clone)]
    struct Reentrant {
        inner_spec: Arc<AppliedSpec>,
        inner_pool: Arc<PoolRecords>,
        inner_host: Arc<InProcess>,
        inner_list: Arc<PublishedList>,
        workers: Arc<[Arc<dyn Worker>]>,
        snap_a: Arc<LoadSnapshot>,
        snap_b: Arc<LoadSnapshot>,
        snap_inner: Arc<LoadSnapshot>,
        snap_plain: Arc<LoadSnapshot>,
        outer_clock: Arc<DecisionClock>,
        inner_clock: Arc<DecisionClock>,
        clock_spec: Arc<AppliedSpec>,
        clock_pool: Arc<PoolRecords>,
        ids: Arc<[u32]>,
        now: Instant,
        arm1: Arc<AtomicU32>,
        arm2: Arc<AtomicU32>,
        clock_pick: Arc<AtomicU32>,
        clear_pick: Arc<AtomicU32>,
    }

    impl fmt::Debug for Reentrant {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("Reentrant")
        }
    }

    impl Filter for Reentrant {
        fn name(&self) -> &'static str {
            "reentrant-overlap"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
        fn retain(
            &self,
            facts: &RequestFacts<'_>,
            _: &[Candidate],
            _: &Constraints<'_>,
            _: &mut Vec<u32>,
        ) {
            assert!(facts.overlap.is_some());

            // Arm 1: inner snapshot B ages worker a's placeholder so 4k + 4k = 8k > 5k.
            let live_b = Live::at(
                self.inner_spec.engine(),
                &self.outer_clock,
                self.now,
                Some(&self.snap_b),
                None,
            );
            let mut f1 = *facts;
            let d1 = decide_pool(
                self.inner_spec.engine(),
                &self.inner_pool,
                &self.workers,
                &live_b,
                &mut f1,
                &Constraints::default(),
            );
            self.arm1.store(
                d1.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );

            // Affinity holder preselection (`in_process/single.rs::looked_up`): inner snapshot covers inner send.
            let d2 = self
                .inner_host
                .decide_under(
                    GatewayId::LOCAL,
                    &NestedAsk {
                        list: &self.inner_list,
                        loads: &self.snap_inner,
                        facts: *facts,
                        ids: &self.ids,
                    },
                    self.now,
                )
                .expect("nested affinity")
                .whole()
                .expect("whole")
                .0
                .decision;
            self.arm2.store(
                d2.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );

            // Different DecisionClock origin on the same snapshot must rebind origin.
            let live_clk = Live::at(
                self.clock_spec.engine(),
                &self.inner_clock,
                self.now,
                Some(&self.snap_a),
                None,
            );
            let mut f3 = *facts;
            let d3 = decide_pool(
                self.clock_spec.engine(),
                &self.clock_pool,
                &self.workers,
                &live_clk,
                &mut f3,
                &Constraints::default(),
            );
            self.clock_pick.store(
                d3.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );

            // Inner snapshot with no placeholder must clear outer facts.overlap.
            let live_plain = Live::at(
                self.inner_spec.engine(),
                &self.outer_clock,
                self.now,
                Some(&self.snap_plain),
                None,
            );
            let mut f4 = *facts;
            let d4 = decide_pool(
                self.inner_spec.engine(),
                &self.inner_pool,
                &self.workers,
                &live_plain,
                &mut f4,
                &Constraints::default(),
            );
            self.clear_pick.store(
                d4.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(
        &registry,
        "grpc://nest-hr-a.invalid:50051",
        WorkerType::Regular,
    );
    let b = make_grpc_worker(
        &registry,
        "grpc://nest-hr-b.invalid:50051",
        WorkerType::Regular,
    );
    b.increment_load();
    b.increment_load();
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a), Arc::clone(&b)]);
    let monitor = new_monitor(&registry);

    let t_ph = Instant::now() + Duration::from_secs(10);
    let t_send = t_ph - Duration::from_millis(5);
    let t_send_inner = t_ph + Duration::from_millis(5);
    let t_ph_inner = t_ph + Duration::from_millis(15);
    let now = t_ph + Duration::from_millis(25);
    let outer_clock = Arc::new(DecisionClock::from_origin(
        t_ph - Duration::from_millis(200),
    ));
    let inner_clock = Arc::new(DecisionClock::from_origin(
        t_ph - Duration::from_millis(500),
    ));

    let aff_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "boundaries": [16, 48] },
        "index": { "*": { "kind": "hash" } },
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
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
                "score": [
                    { "prefix-affinity": { "weight": 3.0, "threshold": 0.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    let map = Arc::new(PlacementMap::new());
    let ids: Arc<[u32]> = Arc::from((1..=48u32).collect::<Vec<_>>());
    let ttl = Duration::from_secs(60);
    record_in(
        &map,
        None::<[u32; 2]>,
        &ids,
        &[48],
        a.url(),
        t_send_inner,
        ttl,
    );
    record_in(
        &map,
        None::<[u32; 2]>,
        &ids,
        &[16],
        b.url(),
        t_send_inner,
        ttl,
    );
    let inner_host = Arc::new(InProcess::new(aff_spec));
    inner_host
        .affinity()
        .set_indexes(Arc::new(MapHost(Arc::clone(&map))));
    let inner_list = Arc::new(PublishedList::new(Arc::clone(&workers)));

    monitor.apply_pushed_load(&a, 0, &idle_load(), t_ph - Duration::from_millis(50));
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph - Duration::from_millis(50));
    monitor.flush_pushed_for_test();
    let snap_seed = monitor.load_snapshot();
    let seeded = inner_host
        .decide_under(
            GatewayId::LOCAL,
            &NestedAsk {
                list: &inner_list,
                loads: &snap_seed,
                facts: RequestFacts {
                    model: "m",
                    phase: Phase::Single,
                    prompt_tokens: 4_000,
                    seed: 1,
                    ..RequestFacts::default()
                },
                ids: &ids,
            },
            t_send_inner,
        )
        .expect("seed nested affinity")
        .whole()
        .expect("whole")
        .0;
    let seed_t = *seeded
        .decision
        .pick()
        .and_then(|p| p.targets.first())
        .expect("seed target");
    assert_eq!(seed_t.position, 0);
    let seed_lease = seeded.lease.expect("lease").lease;
    inner_host.with_spec(|s| {
        s.engine()
            .on_dispatched(&seed_lease, &seed_t, Side::Single, 0);
    });

    monitor.apply_pushed_load(&a, 0, &ph_load(4_000, 0), t_ph);
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();

    monitor.apply_pushed_load(
        &a,
        0,
        &ph_load(4_000, 2_000),
        t_ph + Duration::from_millis(1),
    );
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();

    monitor.apply_pushed_load(&a, 0, &ph_load(4_000, 0), t_ph_inner);
    monitor.flush_pushed_for_test();
    let snap_inner = monitor.load_snapshot();

    let partial_aged = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t_ph - Duration::from_secs(2)),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_waiting_reqs: 1,
            num_waiting_uncached_tokens: 4_000,
            sampled_at: Some(t_ph - Duration::from_secs(2)),
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap_plain = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (a.url().to_owned(), partial_aged),
            (
                b.url().to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    sampled_at: Some(t_ph),
                    loads: vec![SchedulerLoadSnapshot {
                        dp_rank: 0,
                        sampled_at: Some(t_ph),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
        ],
        |url| registry.get_by_url(url),
    );

    let inner_spec = Arc::new(has_room_spec(1.0, 1.0, 5_000.0, true));
    send_to(&inner_spec, &a, outer_clock.micros(t_send), 4_000);
    let inner_pool = Arc::new(PoolRecords::new(&workers, &inner_spec, &outer_clock));

    let clock_spec = Arc::new(has_room_spec(1.0, 1.0, 5_000.0, true));
    send_to(&clock_spec, &a, inner_clock.micros(t_send), 4_000);
    let clock_pool = Arc::new(PoolRecords::new(&workers, &clock_spec, &inner_clock));

    let arm1 = Arc::new(AtomicU32::new(NONE_POS));
    let arm2 = Arc::new(AtomicU32::new(NONE_POS));
    let clock_pick = Arc::new(AtomicU32::new(NONE_POS));
    let clear_pick = Arc::new(AtomicU32::new(NONE_POS));
    let reentrant = Reentrant {
        inner_spec: Arc::clone(&inner_spec),
        inner_pool,
        inner_host,
        inner_list,
        workers: Arc::clone(&workers),
        snap_a: Arc::clone(&snap_a),
        snap_b,
        snap_inner,
        snap_plain,
        outer_clock: Arc::clone(&outer_clock),
        inner_clock,
        clock_spec,
        clock_pool,
        ids,
        now,
        arm1: Arc::clone(&arm1),
        arm2: Arc::clone(&arm2),
        clock_pick: Arc::clone(&clock_pick),
        clear_pick: Arc::clone(&clear_pick),
    };
    let mut stages = StageRegistry::builtin();
    stages
        .filter("reentrant-overlap", move || Box::new(reentrant.clone()))
        .expect("register reentrant filter");
    let outer_doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
                    "reentrant-overlap",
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
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("outer doc");
    let outer_spec = AppliedSpec::validate_in(&outer_doc, &stages, &[]).expect("outer spec");
    send_to(&outer_spec, &a, outer_clock.micros(t_send), 4_000);
    let outer_pool = PoolRecords::new(&workers, &outer_spec, &outer_clock);
    let outer_live = Live::at(outer_spec.engine(), &outer_clock, now, Some(&snap_a), None);
    let mut outer_facts = RequestFacts::default();
    let outer_dec = decide_pool(
        outer_spec.engine(),
        &outer_pool,
        &workers,
        &outer_live,
        &mut outer_facts,
        &Constraints::default(),
    );
    assert_eq!(
        outer_dec
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0)
    );
    assert_eq!(arm1.load(Ordering::Relaxed), 1);
    assert_eq!(arm2.load(Ordering::Relaxed), 0);
    assert_eq!(clock_pick.load(Ordering::Relaxed), 0);
    assert_eq!(clear_pick.load(Ordering::Relaxed), 1);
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
    let t_rel = t0 + Duration::from_millis(80);
    let t_send = t0 + Duration::from_millis(95);
    let t_ph = t0 + Duration::from_millis(100);
    let now = t0 + Duration::from_millis(110);

    let grouped = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t_rel),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: true,
                num_waiting_uncached_tokens: 9_000,
                sampled_at: Some(t_ph),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                sampled_at: Some(t_rel),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let idle = WorkerLoadResponse {
        dp_rank_count: 1,
        sampled_at: Some(t_ph),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            sampled_at: Some(t_ph),
            ..Default::default()
        }],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![(a.url().to_owned(), grouped), (b.url().to_owned(), idle)],
        |url| registry.get_by_url(url),
    );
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

#[tokio::test]
async fn replacement_worker_at_same_url_never_reads_old_incarnations_overlap_slot() {
    let registry = Arc::new(WorkerRegistry::new());
    let old_a = make_grpc_worker(
        &registry,
        "grpc://repl-hr-a.invalid:50051",
        WorkerType::Regular,
    );
    let b = make_grpc_worker(
        &registry,
        "grpc://repl-hr-b.invalid:50051",
        WorkerType::Regular,
    );
    b.increment_load();
    b.increment_load();
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);

    monitor.apply_pushed_load(&old_a, 0, &ph_load(4_000, 0), t_ph);
    monitor.apply_pushed_load(&b, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let new_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://repl-hr-a.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    new_a.set_status(WorkerStatus::Ready);
    assert_eq!(
        old_a
            .runtime_state()
            .expect("old runtime")
            .load_key()
            .slot(),
        new_a
            .runtime_state()
            .expect("new runtime")
            .load_key()
            .slot()
    );

    let spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    let live = Live::at(spec.engine(), &clock, now, Some(&snap), None);
    let repl_workers = [Arc::clone(&new_a), Arc::clone(&b)];
    let records = PoolRecords::new(&repl_workers, &spec, &clock);
    let row = records.read(&repl_workers, &live, 0).expect("row 0");
    let view = live
        .overlap([&records; 3])
        .expect("old_a placeholder active");
    assert!(row.load.is_none());
    // The address keeps its slot, so only the number of its report says whose entry stands there.
    let told = |load_publication| Candidate {
        load: Some(LoadRow::default()),
        load_publication,
        ..row
    };
    let old = snap.scored_row_for(old_a.as_ref()).expect("old_a's row");
    assert!(view.ranks_of(&told(old.publication.get())).is_some());
    assert!(view.ranks_of(&told(0)).is_none());
    assert!(single_placeholder_cap(&view, &row, 0, |at| at).is_none());
    assert_eq!(pick_pos(&spec, &repl_workers, &snap, &clock, now), Some(1));

    let wrapped_new = count_worker_reads(new_a, Arc::new(AtomicUsize::new(0)));
    let wrapped_workers = [Arc::clone(&wrapped_new), Arc::clone(&b)];
    let wrapped_records = PoolRecords::new(&wrapped_workers, &spec, &clock);
    let wrapped_row = wrapped_records
        .read(&wrapped_workers, &live, 0)
        .expect("wrapped row 0");
    assert!(wrapped_row.load.is_none());
    let view = live
        .overlap([&wrapped_records; 3])
        .expect("old_a placeholder active");
    assert!(single_placeholder_cap(&view, &wrapped_row, 0, |at| at).is_none());
    assert_eq!(
        pick_pos(&spec, &wrapped_workers, &snap, &clock, now),
        Some(1)
    );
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
    monitor.apply_pushed_load(&placeholder, 0, &ph_load(1_024, 0), t_ph);
    monitor.apply_pushed_load(&ordinary, 0, &waiting_load(1, 1), t_send);
    monitor.apply_pushed_load(&other, 0, &idle_load(), t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    assert!(snap.has_placeholder_waiting());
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
    let within = |used| {
        sum.set(Some(used));
        true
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
    let old_queue = EngineLoad {
        waiting_requests: 3,
        dp_rank_count: Some(2),
        ..Default::default()
    };
    // The ranks' reports, the sends, and the tokens that a report and the sends share.
    type Case = (
        &'static str,
        Vec<(EngineLoad, u64)>,
        &'static [(u64, u32)],
        u32,
    );
    let cases: [Case; 8] = [
        (
            "whole",
            vec![(ph_load(1_024, 0), 100)],
            &[(90, 1_024)],
            1_024,
        ),
        (
            "part",
            vec![(ph_load(777, 0), 100)],
            &[(90, 333), (150, 41)],
            333,
        ),
        ("capped", vec![(ph_load(333, 0), 100)], &[(90, 1_001)], 333),
        (
            "beside a queue told by depth",
            vec![(ph_load(1_024, 0), 100), (old_queue, 50)],
            &[(90, 1_024)],
            1_024,
        ),
        ("sent after", vec![(ph_load(777, 0), 100)], &[(150, 333)], 0),
        (
            "two that wait",
            vec![(ph_load(777, 0), 100), (ph_load(11, 0), 100)],
            &[(90, 333)],
            0,
        ),
        (
            "ordinary",
            vec![(waiting_load(1, 777), 100)],
            &[(150, 333)],
            0,
        ),
        ("no send", vec![(ph_load(777, 0), 100)], &[], 0),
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
    let view = live.overlap([&records; 3]);
    let plain = RequestFacts {
        now_micros: live.now_micros(),
        ..RequestFacts::default()
    };
    let bound = RequestFacts {
        overlap: view.as_ref(),
        ..plain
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
                    let once = charged(&rule, &bound, &row).expect("a sum");
                    let twice = charged(&rule, &plain, &row).expect("a sum");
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
    assert_eq!(lower, 4 * 9 * 9 * prices.len());
}

/// The rule read off every rank, which the newest two must answer alike.
fn cap_by_a_scan(
    ranks: &[OverlapRank],
    origin: Instant,
    rel: u64,
    through: impl Fn(u64) -> u64,
) -> Option<(u64, u32)> {
    let cutoff = |rank: &OverlapRank| {
        let at = if rank.is_placeholder {
            rank.observe_at
        } else {
            rank.sampled_at
        };
        through(at.saturating_duration_since(origin).as_micros() as u64)
    };
    let past = |rank: &&OverlapRank| {
        (rank.waiting_tokens > 0 || rank.waiting_reqs > 0) && cutoff(rank) > rel
    };
    let past: Vec<&OverlapRank> = ranks.iter().filter(past).collect();
    match past[..] {
        [rank] if rank.is_placeholder && rank.dp_rank == 0 && rank.waiting_reqs == 0 => {
            Some((cutoff(rank), rank.waiting_tokens))
        }
        _ => None,
    }
}

#[tokio::test]
async fn the_newest_two_ranks_answer_as_a_scan_of_every_rank_does() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |n: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % n
    };
    let workers: Vec<Arc<dyn Worker>> = (0..600)
        .map(|i| {
            let url = format!("grpc://scan-hr-{i}.invalid:50051");
            let worker = make_grpc_worker(&registry, &url, WorkerType::Regular);
            for rank in 0..1 + below(5) as i32 {
                let load = EngineLoad {
                    waiting_requests: [0, 0, 1][below(3) as usize],
                    waiting_uncached_tokens: Some([0, 700, 4_000][below(3) as usize]),
                    dp_rank_count: Some([0, 0, 5][below(3) as usize]),
                    // A placeholder sheds the 20 ms margin, so these ages make ranks of one instant.
                    age_ms: 10 * below(5) as u32,
                    ..Default::default()
                };
                monitor.apply_pushed_load(&worker, rank, &load, t0);
            }
            worker
        })
        .collect();
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    let live = Live::at(spec.engine(), &clock, t0, Some(&snap), None);
    let records = PoolRecords::new(&workers, &spec, &clock);
    let view = live.overlap([&records; 3]).expect("placeholders wait");
    let origin = t0 - Duration::from_micros(clock.micros(t0));
    let ms = |ms: u64| clock.micros(t0) - ms * 1_000;

    let (mut ties, mut found, mut crowded) = (0, 0, 0);
    for (place, worker) in (0..).zip(&workers) {
        let Some(ranks) = snap.overlap_ranks_for(worker.as_ref()) else {
            continue;
        };
        ties += usize::from(ranks.windows(2).any(|w| w[0].observe_at == w[1].observe_at));
        let row = records.read(&workers, &live, place).expect("a row");
        // Cutoffs stand on whole tens: some of these are cutoffs and some lie between two.
        for rel in [0, 10, 20, 25, 30, 35, 40, 55, 100].map(ms) {
            for delay in [0, 10_000] {
                for floor in [0, ms(30)] {
                    let through = |at: u64| at.saturating_sub(delay).max(floor);
                    let scanned = cap_by_a_scan(ranks, origin, rel, through);
                    let read = single_placeholder_cap(&view, &row, rel, through);
                    assert_eq!(
                        read, scanned,
                        "rel {rel}, delay {delay}, floor {floor}: {ranks:?}"
                    );
                    found += usize::from(read.is_some());
                    crowded += usize::from(read.is_none() && ranks.len() > 2);
                }
            }
        }
    }
    assert!(
        ties > 50 && found > 500 && crowded > 500,
        "{ties}, {found}, {crowded}"
    );
}

#[tokio::test]
async fn a_report_that_sums_below_its_placeholder_shares_its_sum_at_most() {
    let registry = Arc::new(WorkerRegistry::new());
    let named = |name: &str| {
        let url = format!("grpc://below-hr-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    };
    let (worker, other) = (named("a"), named("b"));
    other.increment_load();
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_ph = t0 + Duration::from_millis(100);
    let rank = |dp_rank, waiting_tokens, at| SchedulerLoadSnapshot {
        dp_rank,
        is_placeholder: dp_rank == 0,
        num_waiting_uncached_tokens: waiting_tokens,
        sampled_at: Some(at),
        ..Default::default()
    };
    let report = |loads: Vec<SchedulerLoadSnapshot>| WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        loads,
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (
                worker.url().to_owned(),
                report(vec![rank(0, 4_000, t_ph), rank(1, -1_000, t0)]),
            ),
            (other.url().to_owned(), report(vec![rank(0, 0, t_ph)])),
        ],
        |url| registry.get_by_url(url),
    );
    // The row waits with 3,000 tokens, all of them sent: the 4,000 sent alone are priced.
    let spec = has_room_spec(1.0, 2.0, 8_000.0, true);
    let t_send = t0 + Duration::from_millis(90);
    send_to(&spec, &worker, clock.micros(t_send), 4_000);
    let now = t_ph + Duration::from_millis(10);
    let workers = [worker, other];
    assert_eq!(pick_pos(&spec, &workers, &snap, &clock, now), Some(0));
}

#[tokio::test]
async fn facts_bound_over_another_list_numbering_snapshot_or_clock_are_bound_again() {
    let registry = Arc::new(WorkerRegistry::new());
    let named = |name: &str| {
        let url = format!("grpc://again-hr-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    };
    let (worker, other) = (named("a"), named("b"));
    other.increment_load();
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(5);
    // The older snapshot's placeholder was observed before the send, the newer one's after it.
    let [older, snap] = [(t_send, 10), (t_ph, 0)].map(|(received, age_ms)| {
        monitor.apply_pushed_load(&worker, 0, &ph_load(4_000, age_ms), received);
        monitor.apply_pushed_load(&other, 0, &idle_load(), received);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    });
    let spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    send_to(&spec, &worker, clock.micros(t_send), 4_000);
    let workers = [worker, Arc::clone(&other)];
    let records = PoolRecords::new(&workers, &spec, &clock);
    let elsewhere = PoolRecords::new(&[other], &spec, &clock);
    let later = DecisionClock::from_origin(t_ph + Duration::from_secs(1));

    let at = |clock, snap| Live::at(spec.engine(), clock, t_ph, Some(snap), None);
    let live = at(&clock, &snap);
    let numbered = live.overlap([&records; 3]).map(|view| OverlapView {
        from: &[1, 0],
        ..view
    });
    for (bound, view) in [
        ("list", live.overlap([&elsewhere; 3])),
        ("numbering", numbered),
        ("snapshot", at(&clock, &older).overlap([&records; 3])),
        ("clock", at(&later, &snap).overlap([&records; 3])),
    ] {
        assert!(view.is_some());
        let mut facts = RequestFacts {
            overlap: view.as_ref(),
            ..RequestFacts::default()
        };
        let cx = Constraints::default();
        let decided = decide_pool(spec.engine(), &records, &workers, &live, &mut facts, &cx);
        let pick = decided.pick().expect("a pick");
        let first = pick.targets.first().map(|target| target.position);
        assert_eq!(first, Some(0), "bound over another {bound}");
    }
}

/// What each list of rows, by its name, was decided to.
type Picks = Arc<Mutex<Vec<(&'static str, Option<u32>)>>>;

/// Decides each of its lists of rows under the facts of the decision that asks it.
#[derive(Clone, Debug)]
struct DecidesWithin {
    spec: Arc<AppliedSpec>,
    lists: Arc<[(&'static str, Vec<Candidate>)]>,
    picks: Picks,
}

impl Filter for DecidesWithin {
    fn name(&self) -> &'static str {
        "decides-within"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        cx: &Constraints<'_>,
        _: &mut Vec<u32>,
    ) {
        assert!(facts.overlap.is_some());
        let picks = self.lists.iter().map(|(name, rows)| {
            let (engine, mut scratch) = (self.spec.engine(), Scratch::default());
            let decided = engine.decide(facts, &PoolFacts::default(), rows, cx, &mut scratch);
            let first = decided.pick().and_then(|pick| pick.targets.first());
            (*name, first.map(|target| target.position))
        });
        self.picks.lock().expect("the picks").extend(picks);
    }
}

#[tokio::test]
async fn a_nested_decision_reconciles_only_rows_that_hold_the_report_of_the_outer_snapshot() {
    let registry = Arc::new(WorkerRegistry::new());
    let named = |name: &str| {
        let url = format!("grpc://within-hr-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    };
    let (worker, other) = (named("a"), named("b"));
    other.increment_load();
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let (before, after) = (Duration::from_millis(5), Duration::from_millis(5));
    let (t_queue, t_ph) = (t_send - before, t_send + after);
    let now = t_ph + Duration::from_millis(5);
    let snapshot = |monitor: &Arc<WorkerMonitor>, reported| {
        monitor.apply_pushed_load(&other, 0, &idle_load(), reported);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };
    let monitor = new_monitor(&registry);
    monitor.apply_pushed_load(&worker, 0, &ph_load(4_000, 0), t_ph);
    let outer = snapshot(&monitor, t_ph);
    // Only the other worker reports again, so this one's report stands.
    let later = snapshot(&monitor, now);
    // A real queue of 4,000, reported ahead of the send by one of the engine's two ranks.
    let queue = EngineLoad {
        dp_rank_count: Some(2),
        ..waiting_load(1, 4_000)
    };
    let second = new_monitor(&registry);
    second.apply_pushed_load(&worker, 0, &queue, t_queue);
    let second = snapshot(&second, t_ph);

    let inner = Arc::new(has_room_spec(1.0, 1.0, 5_000.0, true));
    send_to(&inner, &worker, clock.micros(t_send), 4_000);
    let workers = [Arc::clone(&worker), Arc::clone(&other)];
    let records = PoolRecords::new(&workers, &inner, &clock);
    let read_from = |snapshot: &Arc<LoadSnapshot>| {
        let live = Live::at(inner.engine(), &clock, now, Some(snapshot), None);
        let row = |place| records.read(&workers, &live, place).expect("a row");
        vec![row(0), row(1)]
    };
    let made = |place: u32, waiting_uncached_tokens| Candidate {
        in_flight: place,
        load: Some(LoadRow {
            waiting_uncached_tokens,
            queued: 1,
            ..LoadRow::default()
        }),
        load_sampled_at_micros: clock.micros(t_queue),
        ..Candidate::ready(
            place,
            worker_id(workers[place as usize].as_ref()),
            Role::Single,
        )
    };
    let nested = DecidesWithin {
        spec: Arc::clone(&inner),
        lists: Arc::from([
            ("made by hand", vec![made(0, 4_000), made(1, 1)]),
            ("another monitor's", read_from(&second)),
            ("a later snapshot's", read_from(&later)),
            ("the outer snapshot's", read_from(&outer)),
        ]),
        picks: Arc::default(),
    };
    let picks = Arc::clone(&nested.picks);
    let mut stages = StageRegistry::builtin();
    stages
        .filter("decides-within", move || Box::new(nested.clone()))
        .expect("register the filter");
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": {
            "filter": ["healthy", "decides-within"], "score": ["least-requests"], "pick": "best"
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("the outer document");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]).expect("the outer spec");
    assert_eq!(pick_pos(&spec, &workers, &outer, &clock, now), Some(0));
    let publication = |snapshot: &LoadSnapshot| {
        [&workers[0], &workers[1]].map(|one| {
            snapshot
                .scored_row_for(one.as_ref())
                .expect("a row")
                .publication
        })
    };
    let (outer, later) = (publication(&outer), publication(&later));
    assert!(outer[0] == later[0] && outer[1] < later[1]);

    // The queue and the send are 8,000 for the first two lists: over the capacity.
    let picks = picks.lock().expect("the picks");
    assert_eq!(
        picks[..],
        [
            ("made by hand", Some(1)),
            ("another monitor's", Some(1)),
            ("a later snapshot's", Some(0)),
            ("the outer snapshot's", Some(0)),
        ]
    );
}

#[tokio::test]
async fn an_estimate_that_waited_behind_another_rank_covers_no_send_made_meanwhile() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = |name: &str| {
        let url = format!("grpc://waited-hr-{name}.invalid:50051");
        make_grpc_worker(&registry, &url, WorkerType::Regular)
    };
    let pinned: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://waited-hr-pinned.invalid:50051")
            .dp_config(1, 2)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    pinned.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&pinned)).expect("register");
    let other = grouped("other");
    other.increment_load();
    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let read_at = Instant::now() + Duration::from_secs(5);
    let after = |ms| read_at + Duration::from_millis(ms);
    let now = after(15);

    // Both ranks are read at once. Rank 0's record leaves then; rank 1's leaves 10 ms later and says
    // no age, and the 4,000 tokens it holds were sent long before.
    let (first, second) = (grouped("first"), grouped("second"));
    monitor.apply_pushed_load(&first, 0, &ph_load(4_000, 0), after(10));
    monitor.apply_pushed_load(&second, 0, &ph_load(0, 0), read_at);
    monitor.apply_pushed_load(&second, 1, &ph_load(4_000, 0), after(10));
    monitor.apply_pushed_load(&pinned, 1, &ph_load(4_000, 0), after(10));
    monitor.apply_pushed_load(&other, 0, &idle_load(), after(10));
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let picked = [(&first, 0), (&second, 0), (&pinned, 1)].map(|(worker, dp_rank)| {
        [5_000.0, 7_999.0, 8_000.0].map(|capacity| {
            let spec = has_room_spec(1.0, 1.0, capacity, true);
            let lease = Lease {
                issued_micros: clock.micros(after(5)),
                tokens: 4_000,
                ..Lease::default()
            };
            let target = Target {
                position: 0,
                id: worker_id(worker.as_ref()),
                dp_rank,
                pair: None,
            };
            let engine = spec.engine();
            engine.on_dispatched(&lease, &target, Side::Single, 0);
            let workers = [Arc::clone(worker), Arc::clone(&other)];
            pick_pos(&spec, &workers, &snap, &clock, now)
        })
    });
    // Rank 0's estimate was read behind the send. The others stand for 8,000.
    let refused_below = [Some(1), Some(1), Some(0)];
    assert_eq!(picked, [[Some(0); 3], refused_below, refused_below]);
}
