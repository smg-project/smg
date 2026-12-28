use std::{
    borrow::Cow,
    fmt,
    sync::{
        atomic::{AtomicU32, AtomicUsize, Ordering},
        Arc, Barrier,
    },
    time::{Duration, Instant},
};

use kv_index::{record_in, PlacementMap};
use serde_json::{json, Value};
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::Worker,
    load::state::LoadSnapshot,
    runtime::PoolRoutingSummary,
    test_support::{
        count_worker_reads, BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry,
    },
    worker::{
        ConnectionMode, RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus,
        WorkerType,
    },
};

use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{LiftedVeto, ShadowKind, Target},
        explain::shadow::{Shadow, Shadowed},
        framework::{Filter, ShadowRows},
        records::{
            decide as decide_pool, decide_by_canary, decide_or_again, with_shadow, worker_id,
            DecisionClock, Live, PoolRecords,
        },
        view::{
            AffinityHolder, AffinityRows, Candidate, Cap, Constraints, Identity, MediaCounts,
            Phase, RequestFacts,
        },
        CacheIndex, CacheIndexes, Decides, DecisionEngine, EncodeItems, EncodeLists, EncodePlaced,
        EncoderFacts, FixedFacts, InProcess, LendsLists, PairAdmission, PairLists, PartnerClasses,
        PublishedList, Request, RequestMaker, TokenKey, WorkerLists,
    },
    stages::{lifecycle::Lifecycle, StageRegistry},
    store::GatewayId,
    tracking::lease::{Lease, Side},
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

    // Custom non-BasicWorker wrapper (no WorkerRuntime) reconciles via scored_by_url.
    let reg_custom = Arc::new(WorkerRegistry::new());
    let raw_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://hr-custom-a.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    raw_a.set_status(WorkerStatus::Ready);
    let wrapped_a = count_worker_reads(raw_a, Arc::new(AtomicUsize::new(0)));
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
    let custom_spec = has_room_spec(1.0, 1.0, 5_000.0, true);
    send_to(&custom_spec, &wrapped_a, clock.micros(t_send), 4_000);
    assert_eq!(
        pick_pos(
            &custom_spec,
            &[Arc::clone(&wrapped_a), raw_b],
            &custom_snap,
            &clock,
            now
        ),
        Some(0)
    );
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
        Arc::from([Arc::clone(&e0), Arc::clone(&e1), Arc::clone(&e2)]),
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
async fn resumed_cache_aware_draw_preserves_placeholder_overlap_for_kept_rows() {
    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..24)
        .map(|i| {
            make_grpc_worker(
                &registry,
                &format!("grpc://resume-hr-{i}.invalid:50051"),
                WorkerType::Regular,
            )
        })
        .collect();
    workers[0].set_overloaded(true);
    workers[1].set_overloaded(true);
    for w in &workers[12..24] {
        w.increment_load();
        w.increment_load();
    }

    let monitor = new_monitor(&registry);
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);

    for (i, w) in workers.iter().enumerate() {
        let load = if (2..12).contains(&i) {
            ph_load(4_000, 0)
        } else {
            idle_load()
        };
        monitor.apply_pushed_load(w, 0, &load, t_ph);
    }
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": [
                    "healthy",
                    "not-overloaded",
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
                    { "prefix-affinity": { "weight": 0.1, "threshold": 0.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": { "best": { "sample": 2 } }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    for w in &workers[2..12] {
        send_to(&spec, w, clock.micros(t_send), 4_000);
    }
    let full = [
        AffinityHolder {
            row: 0,
            overlap_blocks: 4,
            predicted_blocks: 0,
        },
        AffinityHolder {
            row: 1,
            overlap_blocks: 4,
            predicted_blocks: 0,
        },
    ];
    let behind = [AffinityHolder {
        row: 0,
        overlap_blocks: 2,
        predicted_blocks: 0,
    }];

    let mut resumed_mixed = 0usize;
    for seed in 0..64u64 {
        let records = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, now, Some(&loads), None);
        let mut first_facts = RequestFacts {
            seed,
            named: Some(AffinityRows {
                holders: &full,
                cap: Cap::Filled,
                ..AffinityRows::default()
            }),
            ..RequestFacts::default()
        };
        let first = decide_or_again(
            spec.engine(),
            &records,
            &workers,
            &live,
            &mut first_facts,
            &Constraints::default(),
        );
        if first.asks_again() != Some(true) {
            continue;
        }
        let mut second_facts = RequestFacts {
            seed,
            named: Some(AffinityRows {
                holders: &behind,
                cap: Cap::ReadPast,
                ..AffinityRows::default()
            }),
            ..RequestFacts::default()
        };
        let second = decide_or_again(
            spec.engine(),
            &records,
            &workers,
            &live,
            &mut second_facts,
            &Constraints::default(),
        );
        let pick = second.pick().expect("resumed pick");
        let chosen = pick.targets.first().expect("target").position as usize;
        if pick.trace.drew_first() && (2..12).contains(&chosen) {
            resumed_mixed += 1;
        }
    }
    assert!(resumed_mixed > 0);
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

    monitor.apply_pushed_load(&a, 0, &ph_load(4_000, 0), t_ph + Duration::from_millis(1));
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
                    let s = if (iter + tid).is_multiple_of(2) {
                        &sa
                    } else {
                        &sb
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
                        Some(0)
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
                sampled_at: Some(t_rel),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                num_waiting_uncached_tokens: 9_000,
                sampled_at: Some(t_ph),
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
    use crate::load::load_report::single_placeholder_cap;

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
    let view = live.overlap().expect("old_a placeholder active");

    let repl_workers = [Arc::clone(&new_a), Arc::clone(&b)];
    let records = PoolRecords::new(&repl_workers, &spec, &clock);
    let row = records.read(&repl_workers, &live, 0).expect("row 0");
    assert!(row.load.is_none());
    assert!(row.overlap_slot.is_none());
    assert!(single_placeholder_cap(&view, &row, (0, 0, 0)).is_none());
    assert_eq!(pick_pos(&spec, &repl_workers, &snap, &clock, now), Some(1));

    let wrapped_new = count_worker_reads(new_a, Arc::new(AtomicUsize::new(0)));
    let wrapped_workers = [Arc::clone(&wrapped_new), Arc::clone(&b)];
    let wrapped_records = PoolRecords::new(&wrapped_workers, &spec, &clock);
    let wrapped_row = wrapped_records
        .read(&wrapped_workers, &live, 0)
        .expect("wrapped row 0");
    assert!(wrapped_row.load.is_none());
    assert!(wrapped_row.overlap_slot.is_none());
    assert!(single_placeholder_cap(&view, &wrapped_row, (0, 0, 0)).is_none());
    assert_eq!(
        pick_pos(&spec, &wrapped_workers, &snap, &clock, now),
        Some(1)
    );
}
