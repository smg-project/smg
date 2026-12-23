use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::json;
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::Worker,
    load::{monitor::WorkerMonitor, state::LoadSnapshot},
    test_support::{BasicWorkerBuilder, LoadReaders, WorkerRegistry},
    worker::{
        ConnectionMode, NamedValue, RuntimeType, SchedulerLoadSnapshot, WorkerLoadResponse,
        WorkerStatus,
    },
};

use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, ShadowKind, Target},
        explain::shadow::{Shadow, Shadowed},
        records::{decide as decide_pool, worker_id, DecisionClock, Live, PoolRecords},
        view::{Constraints, Identity, Phase, RequestFacts},
    },
    stages::lifecycle::Lifecycle,
    tracking::{
        lease::{Lease, Side},
        rank_credit::{RankCredit, SendSize},
    },
};

fn make_grpc_worker(registry: &Arc<WorkerRegistry>, url: &str) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).expect("register");
    worker
}

fn reported_load(waiting_reqs: i32, waiting_tokens: i32, at: Instant) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_waiting_reqs: waiting_reqs,
            num_waiting_uncached_tokens: waiting_tokens,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn reported_with_signal(
    waiting_reqs: i32,
    waiting_tokens: i32,
    at: Instant,
    held: f64,
) -> WorkerLoadResponse {
    let mut load = reported_load(waiting_reqs, waiting_tokens, at);
    load.loads[0].values = vec![NamedValue {
        name: Arc::from("held"),
        unit: Arc::from("tokens"),
        value: held,
        age_ms: None,
    }];
    load
}

fn placeholder_load(waiting_tokens: i32, at: Instant) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(at),
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            is_placeholder: true,
            num_waiting_uncached_tokens: waiting_tokens,
            sampled_at: Some(at),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn placeholder_with_signal(waiting_tokens: i32, at: Instant, held: f64) -> WorkerLoadResponse {
    let mut load = placeholder_load(waiting_tokens, at);
    load.dp_rank_count = 1;
    load.loads[0].values = vec![NamedValue {
        name: Arc::from("held"),
        unit: Arc::from("tokens"),
        value: held,
        age_ms: None,
    }];
    load
}

fn least_load_spec(delay_ms: Option<u32>) -> AppliedSpec {
    let mut doc = PolicySpec::preset("least_load").expect("preset");
    if let Some(ms) = delay_ms {
        let profile = doc
            .profiles
            .values_mut()
            .next()
            .expect("least_load profile");
        profile.sent_report_delay_ms = Some(ms);
    }
    AppliedSpec::validate(&doc).expect("valid least_load spec")
}

fn spec_from_json(value: serde_json::Value) -> AppliedSpec {
    let doc: PolicySpec = serde_json::from_value(value).expect("parse spec");
    AppliedSpec::validate(&doc).expect("valid spec")
}

fn send_to_worker(
    spec: &AppliedSpec,
    worker: &Arc<dyn Worker>,
    position: u32,
    at_micros: u64,
    tokens: u32,
) {
    let lease = Lease {
        issued_micros: at_micros,
        tokens,
        ..Lease::default()
    };
    let target = Target {
        position,
        id: worker_id(worker.as_ref()),
        dp_rank: 0,
        pair: None,
    };
    spec.engine()
        .dispatched_sent(&lease, &target, Side::Single, 0, || true);
}

fn pick_position(
    spec: &AppliedSpec,
    workers: &[Arc<dyn Worker>],
    loads: &Arc<LoadSnapshot>,
    clock: &DecisionClock,
    now: Instant,
    facts: &RequestFacts<'_>,
) -> Option<u32> {
    let records = PoolRecords::new(workers, spec, clock);
    let live = Live::at(spec.engine(), clock, now, Some(loads), None);
    let held = spec
        .needs()
        .signal_cells
        .then(|| records.cells(workers, &live))
        .flatten();
    let mut local = RequestFacts {
        signal_cells: held.as_ref().and_then(|c| c.cells()),
        ..*facts
    };
    let decision = decide_pool(
        spec.engine(),
        &records,
        workers,
        &live,
        &mut local,
        &Constraints::default(),
    );
    match decision {
        Decision::Pick(pick) => pick.targets.first().map(|t| t.position),
        Decision::Shed(_) | Decision::Queue(_) => None,
    }
}

#[tokio::test]
async fn placeholder_waiting_reconciles_via_max_and_stays_visible_across_gateways() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://ph-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://ph-b.invalid:50051");
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let base = Instant::now() + Duration::from_secs(5);
    let t_send = base;
    let t_ph = base + Duration::from_millis(5);
    let now = base + Duration::from_millis(10);

    let snap = |ph_tokens: u32, peer_tokens: u32, ph_at: Instant| {
        let ph = EngineLoad {
            waiting_uncached_tokens: Some(ph_tokens),
            dp_rank_count: Some(0),
            age_ms: 0,
            ..Default::default()
        };
        let peer = EngineLoad {
            waiting_requests: 1,
            waiting_uncached_tokens: Some(peer_tokens),
            dp_rank_count: Some(1),
            age_ms: 0,
            ..Default::default()
        };
        monitor.apply_pushed_load(&a, 0, &ph, ph_at);
        monitor.apply_pushed_load(&b, 0, &peer, ph_at);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };

    let gw_a = least_load_spec(None);
    a.increment_load();
    send_to_worker(&gw_a, &a, 0, clock.micros(t_send), 4_000);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(
            &gw_a,
            &workers,
            &snap(4_000, 5_000, t_ph),
            &clock,
            now,
            &facts
        ),
        Some(0),
        "local credit overlapping placeholder must reconcile via max (4000 < 5000)"
    );

    let gw_b = least_load_spec(None);
    a.decrement_load();
    assert_eq!(
        pick_position(
            &gw_b,
            &workers,
            &snap(4_000, 2_000, t_ph),
            &clock,
            now,
            &facts
        ),
        Some(1),
        "independent gateway with zero credit must still see 4000 placeholder tokens"
    );
    a.increment_load();

    assert_eq!(
        pick_position(
            &gw_a,
            &workers,
            &snap(7_000, 8_000, t_ph),
            &clock,
            now,
            &facts
        ),
        Some(0),
        "max(4000, 7000) = 7000 beats 8000"
    );
    assert_eq!(
        pick_position(
            &gw_a,
            &workers,
            &snap(7_000, 6_000, t_ph),
            &clock,
            now,
            &facts
        ),
        Some(1),
        "max(4000, 7000) = 7000 loses to 6000"
    );

    let fresh_at = now + Duration::from_millis(200);
    assert_eq!(
        pick_position(
            &gw_a,
            &workers,
            &snap(4_000, 4_500, fresh_at),
            &clock,
            fresh_at,
            &facts
        ),
        Some(0),
        "released placeholder credit must reconcile unaccounted floor instead of adding +1024"
    );
}

#[tokio::test]
async fn grouped_aged_placeholder_does_not_double_count_indexed_siblings_fresh_waiter() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://grouped-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://peer-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(10);
    let t1 = t0 + Duration::from_secs(2);
    let t_send_b = t1 - Duration::from_millis(100);

    let opaque_placeholder = EngineLoad {
        waiting_uncached_tokens: Some(2_000),
        dp_rank_count: Some(0),
        age_ms: 2_000,
        ..Default::default()
    };
    let indexed_fresh = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(2),
        age_ms: 0,
        ..Default::default()
    };
    let peer_load = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(7_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&grouped, 0, &indexed_fresh, t1);
    monitor.apply_pushed_load(
        &grouped,
        1,
        &opaque_placeholder,
        t1 + Duration::from_millis(5),
    );
    monitor.apply_pushed_load(&peer, 0, &peer_load, t1);
    monitor.flush_pushed_for_test();

    grouped.increment_load();
    grouped.increment_load();
    let loads = monitor.load_snapshot();
    let spec = least_load_spec(None);
    send_to_worker(&spec, &grouped, 0, clock.micros(t0), 2_000);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_send_b), 4_000);

    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(
            &spec,
            &workers,
            &loads,
            &clock,
            t1 + Duration::from_millis(10),
            &facts
        ),
        Some(0),
        "grouped worker true work (4000 indexed + 2000 opaque = 6000) must beat peer's 7000"
    );
}

#[test]
fn aged_oldest_placeholder_does_not_absorb_post_placeholder_sends() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://aged-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://aged-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_secs(1);
    let t2 = t0 + Duration::from_secs(2);

    let aged_mixed = |ph_tok: i32, rep_tok: i32| WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t2),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: rep_tok,
                sampled_at: Some(t2),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                num_waiting_uncached_tokens: ph_tok,
                sampled_at: Some(t0),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    for _ in 0..3 {
        grouped.increment_load();
    }
    let spec = least_load_spec(None);
    for _ in 0..3 {
        send_to_worker(&spec, &grouped, 0, clock.micros(t1), 2_000);
    }
    let snap = |peer_tok: i32| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), aged_mixed(8_000, 1_000)),
                (peer.url().to_owned(), reported_load(1, peer_tok, t2)),
            ],
            |url| registry.get_by_url(url),
        )
    };
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &snap(10_000), &clock, t2, &facts),
        Some(1),
        "8000 aged placeholder + max(1000 rep, 6000 sends) = 14000 must lose to 10000 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap(14_500), &clock, t2, &facts),
        Some(0),
        "8000 aged placeholder + max(1000 rep, 6000 sends) = 14000 must beat 14500 peer"
    );

    let room_spec = |cap: f64| {
        spec_from_json(json!({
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
                                    "sent.tokens": 1.0,
                                    "request.prompt_tokens": 1.0
                                },
                                "capacity_per_worker": cap
                            }
                        }
                    ],
                    "score": ["least-requests"],
                    "pick": "best"
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }))
    };

    for _ in 0..10 {
        peer.increment_load();
    }
    let snap_room = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), aged_mixed(3_000, 200)),
            (peer.url().to_owned(), reported_load(0, 0, t2)),
        ],
        |url| registry.get_by_url(url),
    );
    let room_5k = room_spec(5_000.0);
    send_to_worker(&room_5k, &grouped, 0, clock.micros(t1), 1_000);
    send_to_worker(&room_5k, &grouped, 0, clock.micros(t1), 1_000);
    let prompt_1k = RequestFacts {
        prompt_tokens: 1_000,
        ..RequestFacts::default()
    };
    assert_eq!(
        pick_position(&room_5k, &workers, &snap_room, &clock, t2, &prompt_1k),
        Some(1),
        "3200 + 2000 - 200 + 1000 = 6000 must be refused at 5000 capacity"
    );

    let room_6k = room_spec(6_000.0);
    send_to_worker(&room_6k, &grouped, 0, clock.micros(t1), 1_000);
    send_to_worker(&room_6k, &grouped, 0, clock.micros(t1), 1_000);
    assert_eq!(
        pick_position(&room_6k, &workers, &snap_room, &clock, t2, &prompt_1k),
        Some(0),
        "3200 + 2000 - 200 + 1000 = 6000 must fit at 6000 capacity"
    );

    let snap_codex = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), aged_mixed(3_000, 1_000)),
            (peer.url().to_owned(), reported_load(0, 0, t2)),
        ],
        |url| registry.get_by_url(url),
    );
    let room_codex = room_spec(5_000.0);
    send_to_worker(&room_codex, &grouped, 0, clock.micros(t1), 2_000);
    assert_eq!(
        pick_position(&room_codex, &workers, &snap_codex, &clock, t2, &prompt_1k),
        Some(1),
        "4000 + 2000 - 1000 + 1000 = 6000 must be refused at 5000 capacity"
    );
}

#[test]
fn staggered_three_rank_overlap_bounds_each_rank_by_its_own_sample_time() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://stag-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://stag-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_millis(50);
    let t2 = t0 + Duration::from_millis(100);
    grouped.increment_load();
    grouped.increment_load();

    for third_is_placeholder in [false, true] {
        let three_ranks = WorkerLoadResponse {
            dp_rank_count: 3,
            dp_rank_count_unverified: true,
            sampled_at: Some(t2),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    is_placeholder: true,
                    num_waiting_uncached_tokens: 4_000,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    is_placeholder: third_is_placeholder,
                    num_waiting_reqs: i32::from(!third_is_placeholder),
                    num_waiting_uncached_tokens: 4_000,
                    sampled_at: Some(t2),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let spec = least_load_spec(None);
        send_to_worker(&spec, &grouped, 0, clock.micros(t1), 4_000);
        send_to_worker(&spec, &grouped, 0, clock.micros(t1), 4_000);

        let snap = |peer_tok: i32| {
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![
                    (grouped.url().to_owned(), three_ranks.clone()),
                    (peer.url().to_owned(), reported_load(1, peer_tok, t2)),
                ],
                |url| registry.get_by_url(url),
            )
        };
        let facts = RequestFacts::default();
        assert_eq!(
            pick_position(&spec, &workers, &snap(13_000), &clock, t2, &facts),
            Some(0),
            "third_is_placeholder={third_is_placeholder}: 12000 must beat 13000"
        );
        assert_eq!(
            pick_position(&spec, &workers, &snap(11_000), &clock, t2, &facts),
            Some(1),
            "third_is_placeholder={third_is_placeholder}: 12000 must lose to 11000"
        );
    }
}

#[tokio::test]
async fn fast_grpc_placeholder_push_reconciles_within_one_way_margin_and_charges_post_observe_sends(
) {
    let registry = Arc::new(WorkerRegistry::new());
    let fast = make_grpc_worker(&registry, "grpc://fast-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://fast-b.invalid:50051");
    let workers = [Arc::clone(&fast), Arc::clone(&peer)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_push = t_send + Duration::from_millis(5);
    let t_post = t_send + Duration::from_millis(10);

    let ph = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let peer_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&fast, 0, &ph, t_push);
    monitor.apply_pushed_load(&peer, 0, &peer_5k, t_push);
    monitor.flush_pushed_for_test();

    fast.increment_load();
    let spec = least_load_spec(None);
    send_to_worker(&spec, &fast, 0, clock.micros(t_send), 4_000);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(
            &spec,
            &workers,
            &monitor.load_snapshot(),
            &clock,
            t_post,
            &facts
        ),
        Some(0),
        "send 5ms before age-0 gRPC placeholder push must reconcile to 4000 < 5000"
    );

    fast.increment_load();
    send_to_worker(&spec, &fast, 0, clock.micros(t_post), 1_000);
    let peer_4500 = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(4_500),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&peer, 0, &peer_4500, t_post);
    monitor.flush_pushed_for_test();
    assert_eq!(
        pick_position(
            &spec,
            &workers,
            &monitor.load_snapshot(),
            &clock,
            t_post + Duration::from_millis(5),
            &facts
        ),
        Some(1),
        "post-observe 1000-token send must charge in full (5000 > 4500)"
    );
}

#[test]
fn reported_overlap_honors_sent_report_delay_for_pending_decodes() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://delay-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://delay-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_booked = t0 + Duration::from_millis(10);
    let t_rep = t0 + Duration::from_millis(20);

    let mixed = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t_rep),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 4_000,
                sampled_at: Some(t_rep),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                sampled_at: Some(t0),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), mixed),
            (peer.url().to_owned(), reported_load(1, 6_000, t_rep)),
        ],
        |url| registry.get_by_url(url),
    );

    grouped.increment_load();
    let spec_pending = least_load_spec(Some(100));
    send_to_worker(&spec_pending, &grouped, 0, clock.micros(t_booked), 4_000);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec_pending, &workers, &loads, &clock, t_rep, &facts),
        Some(1),
        "decode booked within 100ms sent_report_delay_ms must not overlap sibling (8000 > 6000)"
    );

    let spec_covered = least_load_spec(Some(100));
    send_to_worker(
        &spec_covered,
        &grouped,
        0,
        clock.micros(t0 - Duration::from_millis(90)),
        4_000,
    );
    assert_eq!(
        pick_position(&spec_covered, &workers, &loads, &clock, t_rep, &facts),
        Some(0),
        "send older than t_rep - 100ms overlaps reported sibling (4000 < 6000)"
    );
}

#[test]
fn unaccounted_in_flight_floor_reconciles_against_placeholder_work_only() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://floor-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://floor-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_millis(50);

    let mixed = WorkerLoadResponse {
        dp_rank_count: 3,
        dp_rank_count_unverified: true,
        sampled_at: Some(t1),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                sampled_at: Some(t0),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 4_000,
                sampled_at: Some(t1),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 2,
                is_placeholder: true,
                num_waiting_uncached_tokens: 1_000,
                sampled_at: Some(t1),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    for _ in 0..4 {
        grouped.increment_load();
    }
    let spec = least_load_spec(None);
    let snap = |peer_tok: i32| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), mixed.clone()),
                (peer.url().to_owned(), reported_load(1, peer_tok, t1)),
            ],
            |url| registry.get_by_url(url),
        )
    };
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &snap(7_500), &clock, t1, &facts),
        Some(0),
        "4000 + max(1000, 3*1024) = 7072 must beat 7500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap(6_500), &clock, t1, &facts),
        Some(1),
        "4000 + max(1000, 3*1024) = 7072 must lose to 6500 peer"
    );
}

#[test]
fn fresh_idle_reported_sibling_does_not_release_uncovered_send_on_older_placeholder() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://uncov-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://uncov-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_millis(50);
    let t2 = t0 + Duration::from_millis(100);

    let mixed_idle = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t2),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                sampled_at: Some(t2),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                sampled_at: Some(t0),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), mixed_idle),
            (peer.url().to_owned(), reported_load(1, 5_000, t2)),
        ],
        |url| registry.get_by_url(url),
    );
    grouped.increment_load();
    let spec = least_load_spec(None);
    send_to_worker(&spec, &grouped, 0, clock.micros(t1), 8_192);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &loads, &clock, t2, &facts),
        Some(1),
        "uncovered 8192-token send on older placeholder must stay credited and lose to 5000 peer"
    );
}

#[test]
fn depth_only_reported_sibling_keeps_depth_fallback_beside_placeholder() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://depth-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://depth-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_millis(50);
    let t2 = t0 + Duration::from_millis(100);

    let depth_mixed = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t2),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 4,
                num_waiting_uncached_tokens: 0,
                sampled_at: Some(t2),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                num_waiting_uncached_tokens: 1_000,
                sampled_at: Some(t0),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let snap = |peer_tok: i32| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), depth_mixed.clone()),
                (peer.url().to_owned(), reported_load(1, peer_tok, t2)),
            ],
            |url| registry.get_by_url(url),
        )
    };
    for _ in 0..4 {
        grouped.increment_load();
    }
    let spec_held = least_load_spec(None);
    for _ in 0..4 {
        send_to_worker(&spec_held, &grouped, 0, clock.micros(t1), 1_024);
    }
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec_held, &workers, &snap(4_000), &clock, t2, &facts),
        Some(1),
        "1000 placeholder + 4*1024 depth-only queue = 5096 must lose to 4000 peer"
    );
    assert_eq!(
        pick_position(&spec_held, &workers, &snap(6_000), &clock, t2, &facts),
        Some(0),
        "1000 placeholder + 4*1024 depth-only queue = 5096 must beat 6000 peer"
    );

    let spec_released = least_load_spec(None);
    assert_eq!(
        pick_position(&spec_released, &workers, &snap(4_000), &clock, t2, &facts),
        Some(1),
        "depth-only reported queue with released sends must still price 4*1024 + 1000 = 5096"
    );
}

#[test]
fn post_sample_dispatches_are_charged_in_full_against_placeholder() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://post-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://post-b.invalid:50051");
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_millis(10);
    let now = t0 + Duration::from_millis(20);

    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (a.url().to_owned(), placeholder_load(4_000, t0)),
            (b.url().to_owned(), reported_load(1, 4_500, now)),
        ],
        |url| registry.get_by_url(url),
    );
    let loads_room = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (a.url().to_owned(), placeholder_load(4_000, t0)),
            (b.url().to_owned(), reported_load(0, 0, now)),
        ],
        |url| registry.get_by_url(url),
    );
    let loads_sig = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (a.url().to_owned(), placeholder_with_signal(4_000, t0, 0.0)),
            (b.url().to_owned(), reported_with_signal(1, 4_500, now, 0.0)),
        ],
        |url| registry.get_by_url(url),
    );
    a.increment_load();
    b.increment_load();
    b.increment_load();

    let room = spec_from_json(json!({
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
                                "sent.tokens": 1.0,
                                "request.prompt_tokens": 1.0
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
    }));
    let prompt = RequestFacts {
        prompt_tokens: 1_000,
        ..RequestFacts::default()
    };
    assert_eq!(
        pick_position(&room, &workers, &loads_room, &clock, now, &prompt),
        Some(0),
        "first 1000-token prompt fits: 4000 + 1000 <= 5000"
    );
    send_to_worker(&room, &a, 0, clock.micros(t1), 1_000);
    assert_eq!(
        pick_position(&room, &workers, &loads_room, &clock, now, &prompt),
        Some(1),
        "second 1000-token prompt against same snapshot must be refused: 4000 + 1000 + 1000 > 5000"
    );
    b.decrement_load();
    b.decrement_load();

    let ll = least_load_spec(None);
    send_to_worker(&ll, &a, 0, clock.micros(t1), 1_000);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&ll, &workers, &loads, &clock, now, &facts),
        Some(1),
        "post-sample 1000-token dispatch makes 4000 + 1000 = 5000 lose to 4500 peer"
    );

    let cost = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "score": [{
                    "least-cost": {
                        "terms": { "load.waiting_uncached_tokens": 1.0, "sent.tokens": 1.0 },
                        "unreported": "missing-as-zero"
                    }
                }],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    send_to_worker(&cost, &a, 0, clock.micros(t1), 1_000);
    assert_eq!(
        pick_position(&cost, &workers, &loads, &clock, now, &facts),
        Some(1),
        "least-cost must charge post-sample 1000 tokens in full (5000 > 4500)"
    );

    let sig = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "signals": { "held": { "unit": "tokens" } },
        "profiles": {
            "p": {
                "score": [{
                    "least-cost": {
                        "terms": {
                            "load.waiting_uncached_tokens": 1.0,
                            "sent.tokens": 1.0,
                            "signal.held": 1.0
                        },
                        "unreported": "missing-as-zero"
                    }
                }],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    send_to_worker(&sig, &a, 0, clock.micros(t1), 1_000);
    assert_eq!(
        pick_position(&sig, &workers, &loads_sig, &clock, now, &facts),
        Some(1),
        "least-cost-signals must charge post-sample 1000 tokens in full (5000 > 4500)"
    );
}

#[test]
fn has_room_and_least_cost_reconcile_placeholder_waiting_with_equal_and_unequal_terms() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://cost-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://cost-b.invalid:50051");
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let clock = DecisionClock::new();
    let t_old = Instant::now() + Duration::from_secs(5);
    let t_send = t_old + Duration::from_millis(20);
    let t0 = t_send + Duration::from_millis(20);
    let now = t_send + Duration::from_millis(100);
    b.increment_load();

    let check = |ph: i32, sent: u32, w_coeff: f64, s_coeff: f64, expected: f64| {
        let below = (expected - 500.0) as i32;
        let above = (expected + 500.0) as i32;
        let snap_for = |peer_cost: i32, with_sig: bool| {
            let peer_tokens = (f64::from(peer_cost) / w_coeff).round() as i32;
            let mixed_ph = |vals: Vec<NamedValue>| WorkerLoadResponse {
                dp_rank_count: 2,
                dp_rank_count_unverified: true,
                sampled_at: Some(t0),
                loads: vec![
                    SchedulerLoadSnapshot {
                        dp_rank: 0,
                        sampled_at: Some(t_old),
                        values: vals.clone(),
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        dp_rank: 1,
                        is_placeholder: true,
                        num_waiting_uncached_tokens: ph,
                        sampled_at: Some(t0),
                        values: vals,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            let (la, lb) = if with_sig {
                (
                    mixed_ph(vec![NamedValue {
                        name: Arc::from("held"),
                        value: 0.0,
                        unit: Arc::from("tokens"),
                        age_ms: None,
                    }]),
                    reported_with_signal(1, peer_tokens, now, 0.0),
                )
            } else {
                (
                    mixed_ph(Vec::new()),
                    reported_load(i32::from(peer_tokens > 0), peer_tokens, now),
                )
            };
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![(a.url().to_owned(), la), (b.url().to_owned(), lb)],
                |url| registry.get_by_url(url),
            )
        };
        let room_spec = |cap: f64| {
            spec_from_json(json!({
                "apiVersion": "smg.policy/v1",
                "generation": 1,
                "profiles": {
                    "p": {
                        "filter": [
                            "healthy",
                            {
                                "has-room": {
                                    "used": {
                                        "load.waiting_uncached_tokens": w_coeff,
                                        "sent.tokens": s_coeff
                                    },
                                    "capacity_per_worker": cap
                                }
                            }
                        ],
                        "score": ["least-requests"],
                        "pick": "best"
                    }
                },
                "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
            }))
        };
        let facts = RequestFacts::default();
        let snap_room = snap_for(0, false);
        let snap_above = snap_for(above, false);
        let snap_below = snap_for(below, false);

        let ok = room_spec(expected + 1.0);
        send_to_worker(&ok, &a, 0, clock.micros(t_send), sent);
        assert_eq!(
            pick_position(&ok, &workers, &snap_room, &clock, now, &facts),
            Some(0),
            "has-room ok: ph={ph} sent={sent} ({w_coeff},{s_coeff}) expected {expected}"
        );
        let full = room_spec(expected - 1.0);
        send_to_worker(&full, &a, 0, clock.micros(t_send), sent);
        assert_eq!(
            pick_position(&full, &workers, &snap_room, &clock, now, &facts),
            Some(1),
            "has-room full: ph={ph} sent={sent} ({w_coeff},{s_coeff}) expected {expected}"
        );

        let cost = spec_from_json(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "p": {
                    "score": [{
                        "least-cost": {
                            "terms": {
                                "load.waiting_uncached_tokens": w_coeff,
                                "sent.tokens": s_coeff
                            },
                            "unreported": "missing-as-zero"
                        }
                    }],
                    "pick": "best"
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }));
        send_to_worker(&cost, &a, 0, clock.micros(t_send), sent);
        assert_eq!(
            pick_position(&cost, &workers, &snap_above, &clock, now, &facts),
            Some(0),
            "least-cost: {expected} beats {above}"
        );
        assert_eq!(
            pick_position(&cost, &workers, &snap_below, &clock, now, &facts),
            Some(1),
            "least-cost: {expected} loses to {below}"
        );

        let sig = spec_from_json(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "signals": { "held": { "unit": "tokens" } },
            "profiles": {
                "p": {
                    "score": [{
                        "least-cost": {
                            "terms": {
                                "load.waiting_uncached_tokens": w_coeff,
                                "sent.tokens": s_coeff,
                                "signal.held": 1.0
                            },
                            "unreported": "missing-as-zero"
                        }
                    }],
                    "pick": "best"
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }));
        send_to_worker(&sig, &a, 0, clock.micros(t_send), sent);
        assert_eq!(
            pick_position(&sig, &workers, &snap_for(above, true), &clock, now, &facts),
            Some(0),
            "least-cost-signals: {expected} beats {above}"
        );
        assert_eq!(
            pick_position(&sig, &workers, &snap_for(below, true), &clock, now, &facts),
            Some(1),
            "least-cost-signals: {expected} loses to {below}"
        );
    };

    check(4_000, 4_000, 1.0, 1.0, 4_000.0);
    check(4_000, 6_000, 1.0, 1.0, 6_000.0);
    check(4_000, 2_000, 1.0, 1.0, 4_000.0);
    check(4_000, 6_000, 2.0, 1.0, 10_000.0);
    check(4_000, 3_000, 1.0, 2.0, 7_000.0);
}

#[tokio::test]
async fn drawn_and_keyed_paths_reconcile_placeholder_overlap_before_list_conversion() {
    use crate::{
        engine::{
            Decides, DecisionEngine, InProcess, LendsLists, PublishedList, Request, RequestMaker,
            SessionVerdict, WorkerLists,
        },
        store::GatewayId,
    };

    struct KeyAsk<'a> {
        list: &'a PublishedList,
        loads: &'a Arc<LoadSnapshot>,
        tokens: u32,
        seed: u64,
    }
    impl RequestMaker for KeyAsk<'_> {
        fn model(&self) -> &str {
            "m"
        }
        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request {
                id: b"key",
                facts: RequestFacts {
                    model: "m",
                    phase: Phase::Single,
                    prompt_tokens: self.tokens,
                    seed: self.seed,
                    session_key: Identity::plain("sess-ph"),
                    ..RequestFacts::default()
                },
                constraints: Constraints::default(),
            }
        }
        fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
            Some(self.loads)
        }
    }
    impl LendsLists for KeyAsk<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.list.lent())
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| make_grpc_worker(&registry, &format!("grpc://draw-{i}.invalid:50051")))
        .collect();
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);

    let drawn_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": ["least-load"],
                "pick": "power-of-two"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let peer_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    for (i, w) in workers.iter().enumerate() {
        let l = if i == 0 { &ph_4k } else { &peer_5k };
        monitor.apply_pushed_load(w, 0, l, t_ph);
    }
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();
    workers[0].increment_load();
    send_to_worker(&drawn_spec, &workers[0], 0, clock.micros(t_send), 4_000);

    let mut saw_placeholder_win = false;
    for seed in 1u64..=64 {
        let records = PoolRecords::new(&workers, &drawn_spec, &clock);
        let live = Live::at(drawn_spec.engine(), &clock, now, Some(&loads), None);
        let mut facts = RequestFacts {
            seed,
            ..RequestFacts::default()
        };
        let decision = decide_pool(
            drawn_spec.engine(),
            &records,
            &workers,
            &live,
            &mut facts,
            &Constraints::default(),
        );
        let Decision::Pick(pick) = decision else {
            panic!("drawn decision must pick");
        };
        if pick.targets.first().expect("target").position == 0 {
            saw_placeholder_win = true;
            break;
        }
    }
    assert!(
        saw_placeholder_win,
        "uncached power-of-two draw must reconcile 4000 placeholder to beat 5000 peer"
    );

    let keyed_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "sessions": { "sticky": {} },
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
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "sessions": "sticky" }]
    }));
    let engine = InProcess::new(keyed_spec);
    let pair = PublishedList::new(Arc::from([
        Arc::clone(&workers[1]),
        Arc::clone(&workers[2]),
    ]));
    workers[2].increment_load();
    workers[2].increment_load();

    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&workers[1], 0, &idle, t_send);
    monitor.apply_pushed_load(&workers[2], 0, &idle, t_send);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();

    let first = engine
        .decide_under(
            GatewayId::LOCAL,
            &KeyAsk {
                list: &pair,
                loads: &snap1,
                tokens: 4_000,
                seed: 1,
            },
            t_send,
        )
        .expect("establish pin")
        .whole()
        .expect("whole")
        .0;
    let t0 = *first
        .decision
        .pick()
        .and_then(|p| p.targets.first())
        .expect("pin target");
    assert_eq!(t0.position, 0, "first request must pin workers[1]");
    let lease = first.lease.expect("lease").lease;
    engine.with_spec(|s| s.engine().on_dispatched(&lease, &t0, Side::Single, 0));
    workers[1].increment_load();
    workers[2].decrement_load();
    workers[2].decrement_load();

    monitor.apply_pushed_load(&workers[1], 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&workers[2], 0, &idle, t_ph);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();

    let second = engine
        .decide_under(
            GatewayId::LOCAL,
            &KeyAsk {
                list: &pair,
                loads: &snap2,
                tokens: 1_000,
                seed: 2,
            },
            now,
        )
        .expect("replay pin")
        .whole()
        .expect("whole")
        .0;
    let pick = second.decision.pick().expect("pinned pick");
    assert_eq!(
        pick.targets.first().map(|t| t.position),
        Some(0),
        "keyed sticky pin replay must reconcile 4000 placeholder to fit 5000 cap"
    );
    assert_eq!(
        pick.session_verdict,
        SessionVerdict::Pinned,
        "keyed replay must follow established sticky pin through keys::decide_pin"
    );
}

#[test]
fn read_overlap_is_coherent_across_unsized_sends_post_window_sends_and_unaccounted_floor() {
    use crate::load::load_report::OverlapCap;

    let row = RankCredit::default();
    row.record(100, SendSize::stated(2_000));
    row.record(150, SendSize::estimated(600));
    row.record(250, SendSize::stated(3_000));
    row.record(400, SendSize::stated(5_000));

    let mut caps = vec![
        OverlapCap {
            cutoff: 100,
            cap: 1_500,
            reqs: 0,
            ph: true,
            depth: false,
        },
        OverlapCap {
            cutoff: 200,
            cap: 2_000,
            reqs: 0,
            ph: true,
            depth: false,
        },
        OverlapCap {
            cutoff: 300,
            cap: 2_500,
            reqs: 1,
            ph: false,
            depth: false,
        },
    ];
    let mut buckets = Default::default();
    let rd = row.read_overlap(
        (100, Some(1_000)),
        (&mut caps, &mut buckets),
        Some((6, 1, 1_000)),
        None,
    );
    assert_eq!(rd.ended, 0);
    assert_eq!(rd.sent.requests, 3);
    assert_eq!(rd.sent.tokens, 8_000);
    assert_eq!(rd.sent.unsized_requests, 1);
    assert_eq!(rd.est, 600);
    assert_eq!(rd.matched_reqs, 1);
    assert_eq!(rd.rem, 500);
    assert_eq!(rd.matched, 3_500);
    assert_eq!(rd.matched - rd.rem, 3_000);

    let mut caps_running = vec![
        OverlapCap {
            cutoff: 100,
            cap: 1_500,
            reqs: 0,
            ph: true,
            depth: false,
        },
        OverlapCap {
            cutoff: 200,
            cap: 2_000,
            reqs: 0,
            ph: true,
            depth: false,
        },
        OverlapCap {
            cutoff: 300,
            cap: 2_500,
            reqs: 0,
            ph: false,
            depth: false,
        },
    ];
    let rd_running = row.read_overlap(
        (100, Some(1_000)),
        (&mut caps_running, &mut buckets),
        Some((6, 1, 1_000)),
        None,
    );
    assert_eq!(rd_running.matched_reqs, 0);
    assert_eq!(rd_running.rem, 0);
    assert_eq!(rd_running.matched, 3_500);

    let row2 = RankCredit::default();
    row2.record(150, SendSize::estimated(600));
    row2.record(400, SendSize::stated(5_000));
    let mut caps2 = vec![OverlapCap {
        cutoff: 200,
        cap: 1_000,
        reqs: 0,
        ph: true,
        depth: false,
    }];
    let rd2 = row2.read_overlap((100, None), (&mut caps2, &mut buckets), None, None);
    assert_eq!(rd2.sent.requests, 2);
    assert_eq!(rd2.sent.tokens + rd2.est, 5_600);
    assert_eq!(rd2.matched, 600);
    assert_eq!(rd2.rem, 0);
}

#[tokio::test]
async fn buffered_grpc_placeholder_observe_at_is_bounded_by_sent_by() {
    let registry = Arc::new(WorkerRegistry::new());
    let stalled = make_grpc_worker(&registry, "grpc://stall-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://stall-b.invalid:50051");
    let workers = [Arc::clone(&stalled), Arc::clone(&peer)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_wake = Instant::now() + Duration::from_secs(10);
    let t_send = t_wake + Duration::from_millis(100);
    let t_read = t_wake + Duration::from_millis(300);
    let now = t_read + Duration::from_millis(10);

    let ph = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let peer_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load_sent_by(&stalled, 0, &ph, t_read, t_wake);
    monitor.apply_pushed_load(&peer, 0, &peer_5k, t_read);
    monitor.flush_pushed_for_test();

    stalled.increment_load();
    let spec = least_load_spec(None);
    send_to_worker(&spec, &stalled, 0, clock.micros(t_send), 4_000);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(
            &spec,
            &workers,
            &monitor.load_snapshot(),
            &clock,
            now,
            &facts
        ),
        Some(1),
        "send between t_wake and t_read cannot be in buffered placeholder (8000 > 5000)"
    );
}

#[tokio::test]
async fn depth_only_placeholder_keeps_queue_price_monotonic_beside_sibling() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://depth-ph-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://depth-ph-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t1 = t0 + Duration::from_millis(50);

    let mixed = WorkerLoadResponse {
        dp_rank_count: 2,
        dp_rank_count_unverified: true,
        sampled_at: Some(t1),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_waiting_reqs: 2,
                num_waiting_uncached_tokens: 0,
                sampled_at: Some(t1),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                is_placeholder: true,
                num_waiting_reqs: 3,
                num_waiting_uncached_tokens: 0,
                sampled_at: Some(t0),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    for _ in 0..5 {
        grouped.increment_load();
    }
    let snap = |peer_tok: i32| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), mixed.clone()),
                (peer.url().to_owned(), reported_load(1, peer_tok, t1)),
            ],
            |url| registry.get_by_url(url),
        )
    };
    let spec = least_load_spec(None);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &snap(4_000), &clock, t1, &facts),
        Some(1),
        "2 reported + 3 depth-only placeholder = 5*1024 = 5120 must lose to 4000 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap(6_000), &clock, t1, &facts),
        Some(0),
        "5*1024 = 5120 must beat 6000 peer"
    );
    grouped.increment_load();
    grouped.increment_load();
    assert_eq!(
        pick_position(&spec, &workers, &snap(6_500), &clock, t1, &facts),
        Some(1),
        "5 queued + 2 unaccounted in-flight = 7*1024 = 7168 must lose to 6500 peer"
    );

    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let w_ph = make_grpc_worker(&registry, "grpc://depth-ph-grpc-a.invalid:50051");
    let w_peer = make_grpc_worker(&registry, "grpc://depth-ph-grpc-b.invalid:50051");
    let g_workers = [Arc::clone(&w_ph), Arc::clone(&w_peer)];
    let t_send = t1 + Duration::from_secs(1);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);
    let ph_depth = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: None,
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let push_pair = |peer_tok: u32| {
        let peer_load = EngineLoad {
            waiting_requests: 1,
            waiting_uncached_tokens: Some(peer_tok),
            dp_rank_count: Some(1),
            age_ms: 0,
            ..Default::default()
        };
        monitor.apply_pushed_load(&w_ph, 0, &ph_depth, t_ph);
        monitor.apply_pushed_load(&w_peer, 0, &peer_load, t_ph);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };
    w_ph.increment_load();
    w_ph.increment_load();
    let g_spec = least_load_spec(None);
    send_to_worker(&g_spec, &w_ph, 0, clock.micros(t_send), 0);
    assert_eq!(
        pick_position(&g_spec, &g_workers, &push_pair(1_500), &clock, now, &facts),
        Some(1),
        "2 in-flight with 1 unsized send matching 1-request depth-only placeholder must price 2048 > 1500 peer"
    );
    assert_eq!(
        pick_position(&g_spec, &g_workers, &push_pair(2_500), &clock, now, &facts),
        Some(0),
        "2 in-flight with 1 matched depth-only placeholder must price 2048 < 2500 peer"
    );
    w_ph.decrement_load();
    assert_eq!(
        pick_position(&g_spec, &g_workers, &push_pair(1_500), &clock, now, &facts),
        Some(0),
        "1 in-flight matching 1-request depth-only placeholder must price 1024 < 1500 peer"
    );
    w_ph.increment_load();
    let g_spec_small = least_load_spec(None);
    send_to_worker(&g_spec_small, &w_ph, 0, clock.micros(t_send), 100);
    assert_eq!(
        pick_position(
            &g_spec_small,
            &g_workers,
            &push_pair(1_500),
            &clock,
            now,
            &facts
        ),
        Some(1),
        "2 in-flight with 100-token send matching 1-request depth-only placeholder must price 2048 > 1500 peer"
    );
}

#[tokio::test]
async fn pd_decode_booking_inside_sent_report_delay_is_not_absorbed_by_placeholder() {
    use smg_worker::worker::WorkerType;

    use crate::{
        engine::{
            Decides, InProcess, LendsLists, PairAdmission, PairLists, PartnerClasses,
            PublishedList, Request, RequestMaker, WorkerLists,
        },
        store::GatewayId,
    };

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

    struct PairAsk<'a> {
        lists: PairLists<'a>,
        loads: &'a Arc<LoadSnapshot>,
        tokens: u32,
        seed: u64,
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
    let make = |url: &str, ty: WorkerType| {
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
    };
    let p0 = make("grpc://pd-p0.invalid:50051", WorkerType::Prefill);
    let d0 = make("grpc://pd-d0.invalid:50051", WorkerType::Decode);
    let d1 = make("grpc://pd-d1.invalid:50051", WorkerType::Decode);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let mut doc = PolicySpec::pair_presets("round_robin", "least_load").expect("pair preset");
    doc.generation = 1;
    doc.profiles
        .get_mut("decode")
        .expect("decode profile")
        .sent_report_delay_ms = Some(100);
    let spec = AppliedSpec::validate(&doc).expect("valid pair spec");
    let engine = InProcess::new(spec);
    let p_list = PublishedList::new(Arc::from([Arc::clone(&p0)]));
    let d_list = PublishedList::new(Arc::from([Arc::clone(&d0), Arc::clone(&d1)]));
    let classes = PartnerClasses::number(2, [&[0u32, 1][..]]);
    let gates = OpenGates;
    let pair_lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &gates);

    let t_issue = Instant::now() + Duration::from_secs(10);
    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    let peer_6k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(6_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&p0, 0, &idle, t_issue);
    monitor.apply_pushed_load(&d0, 0, &idle, t_issue);
    monitor.apply_pushed_load(&d1, 0, &peer_6k, t_issue);
    monitor.flush_pushed_for_test();
    let snap1 = monitor.load_snapshot();

    let first = engine
        .decide_under(
            GatewayId::LOCAL,
            &PairAsk {
                lists: pair_lists,
                loads: &snap1,
                tokens: 4_000,
                seed: 1,
            },
            t_issue,
        )
        .expect("pd issue")
        .whole()
        .expect("whole")
        .0;
    let first_decode = first
        .decision
        .pick()
        .and_then(|p| p.targets.first()?.pair)
        .map(|p| p.decode_position);
    assert_eq!(first_decode, Some(0), "first PD request books d0");
    d0.increment_load();

    let t_ph = t_issue + Duration::from_millis(20);
    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&d0, 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&d1, 0, &peer_6k, t_ph);
    monitor.flush_pushed_for_test();
    let snap2 = monitor.load_snapshot();

    let second = engine
        .decide_under(
            GatewayId::LOCAL,
            &PairAsk {
                lists: pair_lists,
                loads: &snap2,
                tokens: 1_000,
                seed: 2,
            },
            t_ph + Duration::from_millis(5),
        )
        .expect("pd second")
        .whole()
        .expect("whole")
        .0;
    let second_decode = second
        .decision
        .pick()
        .and_then(|p| p.targets.first()?.pair)
        .map(|p| p.decode_position);
    assert_eq!(
        second_decode,
        Some(1),
        "undispatched 4000-token PD decode booking inside 100ms delay must not be absorbed by 4000 placeholder (8000 > 6000)"
    );

    let t_after = t_issue + Duration::from_millis(105);
    monitor.apply_pushed_load(&d0, 0, &ph_4k, t_after);
    monitor.apply_pushed_load(&d1, 0, &peer_6k, t_after);
    monitor.flush_pushed_for_test();
    let snap3 = monitor.load_snapshot();
    let third = engine
        .decide_under(
            GatewayId::LOCAL,
            &PairAsk {
                lists: pair_lists,
                loads: &snap3,
                tokens: 1_000,
                seed: 3,
            },
            t_after + Duration::from_millis(5),
        )
        .expect("pd third")
        .whole()
        .expect("whole")
        .0;
    let third_decode = third
        .decision
        .pick()
        .and_then(|p| p.targets.first()?.pair)
        .map(|p| p.decode_position);
    assert_eq!(
        third_decode,
        Some(0),
        "past 100ms delay, booking within 20ms gRPC margin reconciles with placeholder (4000 < 6000)"
    );
}

#[tokio::test]
async fn encoder_class_filtering_keeps_each_encoders_own_placeholder_overlap() {
    use crate::engine::{
        DecisionEngine, EncodeItems, EncodeLists, EncodePlaced, EncoderFacts, InProcess,
        MediaCounts, PairAdmission, PairLists, PartnerClasses, PublishedList, Request,
    };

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

    let registry = Arc::new(WorkerRegistry::new());
    let p0 = make_grpc_worker(&registry, "grpc://epd-p0.invalid:50051");
    let d0 = make_grpc_worker(&registry, "grpc://epd-d0.invalid:50051");
    let e0 = make_grpc_worker(&registry, "grpc://epd-e0.invalid:50051");
    let e1 = make_grpc_worker(&registry, "grpc://epd-e1.invalid:50051");
    let e2 = make_grpc_worker(&registry, "grpc://epd-e2.invalid:50051");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let mut doc =
        PolicySpec::epd_presets("least_load", "round_robin", "round_robin").expect("epd preset");
    doc.generation = 1;
    let spec = AppliedSpec::validate(&doc).expect("valid epd spec");
    let engine = InProcess::new(spec);
    let p_list = PublishedList::new(Arc::from([Arc::clone(&p0)]));
    let d_list = PublishedList::new(Arc::from([Arc::clone(&d0)]));
    let e_list = PublishedList::with_facts(
        Arc::from([Arc::clone(&e0), Arc::clone(&e1), Arc::clone(&e2)]),
        |_| crate::engine::FixedFacts {
            vision: true,
            ..crate::engine::FixedFacts::default()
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

    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    let e0_aged_ph = EngineLoad {
        waiting_uncached_tokens: Some(9_000),
        dp_rank_count: Some(0),
        age_ms: 2_000,
        ..Default::default()
    };
    let e1_ph = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let e2_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&p0, 0, &idle, t_send);
    monitor.apply_pushed_load(&d0, 0, &idle, t_send);
    monitor.apply_pushed_load(&e0, 0, &idle, t_send);
    monitor.apply_pushed_load(&e1, 0, &idle, t_send);
    monitor.apply_pushed_load(&e2, 0, &e2_5k, t_send);
    monitor.flush_pushed_for_test();
    let snap_seed = monitor.load_snapshot();

    let keys = [Identity::plain("img-1")];
    let mut seed_req = Request {
        id: b"epd-seed",
        facts: RequestFacts {
            model: "m",
            phase: Phase::Prefill,
            prompt_tokens: 4_000,
            media: MediaCounts {
                images: 1,
                ..MediaCounts::NONE
            },
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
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

    monitor.apply_pushed_load(&e0, 0, &e0_aged_ph, t_ph);
    monitor.apply_pushed_load(&e1, 0, &e1_ph, t_ph);
    monitor.apply_pushed_load(&e2, 0, &e2_5k, t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let mut req = Request {
        id: b"epd-2",
        facts: RequestFacts {
            model: "m",
            phase: Phase::Prefill,
            prompt_tokens: 1_000,
            media: MediaCounts {
                images: 1,
                ..MediaCounts::NONE
            },
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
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
    assert_eq!(
        placed.encoders().first().map(|t| t.position),
        Some(1),
        "class-filtered encoder e1 (compact pos 0) must read its own placeholder overlap (4000 < 5000), not e0's"
    );
}

#[tokio::test]
async fn affinity_holder_preselection_reconciles_placeholder_overlap_under_has_room() {
    use kv_index::{record_in, PlacementMap};

    use crate::{
        engine::{
            CacheIndex, CacheIndexes, Decides, DecisionEngine, InProcess, LendsLists,
            PublishedList, Request, RequestMaker, TokenKey, WorkerLists,
        },
        store::GatewayId,
    };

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
            Some(TokenKey::of(std::borrow::Cow::Borrowed(self.ids), 0))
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
    let w0 = make_grpc_worker(&registry, "grpc://aff-w0.invalid:50051");
    let w1 = make_grpc_worker(&registry, "grpc://aff-w1.invalid:50051");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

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

    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&w0, 0, &idle, t_send);
    monitor.apply_pushed_load(&w1, 0, &idle, t_send);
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

    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&w0, 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&w1, 0, &idle, t_ph);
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
        Some(0),
        "affinity holder preselection must reconcile w0's 4000 placeholder to keep depth-48 prefix under 5000 has-room cap"
    );
}

#[tokio::test]
async fn resumed_cache_aware_draw_preserves_placeholder_overlap_for_kept_rows() {
    use crate::engine::{
        records::decide_or_again,
        view::{AffinityHolder, AffinityRows, Cap},
    };

    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..24)
        .map(|i| make_grpc_worker(&registry, &format!("grpc://resume-{i}.invalid:50051")))
        .collect();
    workers[0].set_overloaded(true);
    workers[1].set_overloaded(true);

    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);

    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let peer_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    for (i, w) in workers.iter().enumerate() {
        let load = if (2..12).contains(&i) {
            &ph_4k
        } else {
            &peer_5k
        };
        monitor.apply_pushed_load(w, 0, load, t_ph);
    }
    monitor.flush_pushed_for_test();
    let loads = monitor.load_snapshot();

    let spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", "not-overloaded"],
                "score": [
                    { "prefix-affinity": { "weight": 0.1, "threshold": 0.0 } },
                    { "least-load": { "weight": 1.0 } }
                ],
                "pick": { "best": { "sample": 2 } }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    for w in &workers[2..12] {
        w.increment_load();
        send_to_worker(&spec, w, 0, clock.micros(t_send), 4_000);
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
        if pick.trace.drew_first() {
            let fresh_records = PoolRecords::new(&workers, &spec, &clock);
            let mut ref_facts = RequestFacts {
                seed,
                named: Some(AffinityRows {
                    holders: &behind,
                    cap: Cap::default(),
                    ..AffinityRows::default()
                }),
                ..RequestFacts::default()
            };
            let reference = decide_pool(
                spec.engine(),
                &fresh_records,
                &workers,
                &live,
                &mut ref_facts,
                &Constraints::default(),
            );
            let ref_chosen = reference
                .pick()
                .and_then(|p| p.targets.first())
                .map(|t| t.position as usize)
                .expect("ref target");
            if (2..12).contains(&ref_chosen) {
                resumed_mixed += 1;
                assert_eq!(
                    chosen, ref_chosen,
                    "seed {seed}: resumed draw lost placeholder overlap on kept row (picked {chosen}, expected {ref_chosen})"
                );
            }
        }
    }
    assert!(
        resumed_mixed > 0,
        "must exercise at least one resumed draw containing a placeholder candidate"
    );
}

#[tokio::test]
async fn canary_shadow_drawn_pair_and_concurrent_conversion_reconcile_placeholder_overlap() {
    use std::sync::Barrier;

    use smg_worker::worker::WorkerType;

    use crate::engine::{
        framework::ShadowRows,
        records::{decide_by_canary, with_shadow},
        DecisionEngine, InProcess, PairAdmission, PairLists, PartnerClasses, PublishedList,
        Request,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://cs-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://cs-b.invalid:50051");
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(10);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_send + Duration::from_millis(10);

    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let peer_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&a, 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&b, 0, &peer_5k, t_ph);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();

    monitor.apply_pushed_load(&a, 0, &ph_4k, t_ph + Duration::from_millis(1));
    monitor.apply_pushed_load(&b, 0, &peer_5k, t_ph + Duration::from_millis(1));
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    a.increment_load();

    let canary_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "live": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "can": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "live",
            "canary": { "profile": "can", "percent": 100 }
        }]
    }));
    send_to_worker(&canary_spec, &a, 0, clock.micros(t_send), 4_000);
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
        Some(0),
        "canary path must reconcile 4000 placeholder < 5000 peer"
    );

    let shadow_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "live": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" },
            "sh": { "filter": ["healthy"], "score": ["least-load"], "pick": "best" }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "live",
            "shadow": "sh"
        }]
    }));
    send_to_worker(&shadow_spec, &a, 0, clock.micros(t_send), 4_000);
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
        Some(0),
        "shadow live pick must reconcile 4000 placeholder < 5000 peer"
    );
    assert_eq!(
        s_shadow,
        Shadow::Said(Shadowed {
            binding: 0,
            kind: ShadowKind::Agreed,
            first: Some(worker_id(a.as_ref())),
        }),
        "shadow decision must reconcile 4000 placeholder < 5000 peer and name worker a first"
    );

    let race_spec = Arc::new(least_load_spec(None));
    send_to_worker(&race_spec, &a, 0, clock.micros(t_send), 4_000);
    let race_rec = Arc::new(PoolRecords::new(&workers, &race_spec, &clock));
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..2usize {
            let (spec, rec, bar) = (
                Arc::clone(&race_spec),
                Arc::clone(&race_rec),
                Arc::clone(&barrier),
            );
            let (sa, sb) = (Arc::clone(&snap_a), Arc::clone(&snap_b));
            let ws = workers.clone();
            let clk = &clock;
            handles.push(scope.spawn(move || {
                bar.wait();
                for iter in 0..64usize {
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
                        Some(0),
                        "concurrent snapshot conversion must never lose placeholder overlap"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("thread");
        }
    });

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
    let pd_reg = Arc::new(WorkerRegistry::new());
    let mk_pd = |url: &str, ty: WorkerType| {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(ty)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        pd_reg.register(Arc::clone(&w)).expect("register");
        w
    };
    let pd_mon = Arc::new(WorkerMonitor::new(
        Arc::clone(&pd_reg),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let prefills: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| {
            mk_pd(
                &format!("grpc://pdd-p{i}.invalid:50051"),
                WorkerType::Prefill,
            )
        })
        .collect();
    let decodes: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| {
            mk_pd(
                &format!("grpc://pdd-d{i}.invalid:50051"),
                WorkerType::Decode,
            )
        })
        .collect();
    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    for w in &prefills {
        pd_mon.apply_pushed_load(w, 0, &idle, t_ph);
    }
    for (i, w) in decodes.iter().enumerate() {
        let l = if i == 0 { &ph_4k } else { &peer_5k };
        pd_mon.apply_pushed_load(w, 0, l, t_ph);
    }
    pd_mon.flush_pushed_for_test();
    let pd_snap = pd_mon.load_snapshot();

    let mut pd_doc = PolicySpec::pair_presets("power_of_two", "least_load").expect("pair preset");
    pd_doc.generation = 1;
    pd_doc.profiles.get_mut("decode").expect("decode").pick = "power-of-two".into();
    let pd_spec = AppliedSpec::validate(&pd_doc).expect("valid drawn pair");
    let pd_engine = InProcess::new(pd_spec);
    let p_list = PublishedList::new(Arc::from(prefills));
    let d_list = PublishedList::new(Arc::from(decodes.clone()));
    let all_d: Vec<u32> = (0..16).collect();
    let classes = PartnerClasses::number(16, (0..16).map(|_| all_d.as_slice()));
    let gates = OpenGates;
    let lists = PairLists::of(p_list.lent(), d_list.lent(), &classes, &gates);

    let mut seed_req = Request {
        id: b"pdd-0",
        facts: RequestFacts {
            model: "m",
            phase: Phase::Prefill,
            prompt_tokens: 4_000,
            seed: 1,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    };
    let _ = lists.decide(&pd_engine, Some(&pd_snap), t_send, &mut seed_req, None);
    let lease = Lease {
        issued_micros: seed_req.facts.now_micros,
        tokens: 4_000,
        ..Lease::default()
    };
    let target = Target {
        id: worker_id(decodes[0].as_ref()),
        ..Target::default()
    };
    pd_engine.with_spec(|s| s.engine().on_dispatched(&lease, &target, Side::Decode, 0));
    decodes[0].increment_load();

    let mut saw_d0 = false;
    for seed in 1..=64u64 {
        let mut req = Request {
            id: b"pdd",
            facts: RequestFacts {
                model: "m",
                phase: Phase::Prefill,
                prompt_tokens: 1_000,
                seed,
                ..RequestFacts::default()
            },
            constraints: Constraints::default(),
        };
        let dec = lists.decide(&pd_engine, Some(&pd_snap), now, &mut req, None);
        if dec
            .pick()
            .and_then(|p| p.targets.first()?.pair)
            .map(|p| p.decode_position)
            == Some(0)
        {
            saw_d0 = true;
            break;
        }
    }
    assert!(
        saw_d0,
        "drawn PD pair must reconcile decode placeholder (4000 < 5000)"
    );
}

#[tokio::test]
async fn empty_credit_fast_path_does_not_double_count_concurrent_in_window_dispatch() {
    use crate::tracking::rank_credit::tests::on_next_overlap_fast_check_pause;

    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://empty-race-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://empty-race-b.invalid:50051");
    b.increment_load();
    b.increment_load();
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_old = Instant::now() + Duration::from_secs(5);
    let t_ph = t_old + Duration::from_millis(100);
    let t_send = t_ph - Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);

    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&a, 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&b, 0, &idle, t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();

    let spec = Arc::new(spec_from_json(json!({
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
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    })));
    let facts = RequestFacts::default();

    send_to_worker(&spec, &a, 0, clock.micros(t_old), 100);
    assert_eq!(
        pick_position(&spec, &workers, &snap, &clock, now, &facts),
        Some(0),
        "warmup releases old dispatch and leaves RankCredit empty"
    );

    let spec_hook = Arc::clone(&spec);
    let a_hook = Arc::clone(&a);
    let t_send_micros = clock.micros(t_send);
    on_next_overlap_fast_check_pause(move || {
        send_to_worker(&spec_hook, &a_hook, 0, t_send_micros, 4_000);
    });
    assert_eq!(
        pick_position(&spec, &workers, &snap, &clock, now, &facts),
        Some(0),
        "concurrent in-window 4000-token send after empty fast check must not double-count against 4000 placeholder under 5000 has-room cap"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap, &clock, now, &facts),
        Some(0),
        "subsequent decision with held 4000-token send must still reconcile against 4000 placeholder"
    );
}

#[tokio::test]
async fn nested_decision_rebinds_overlap_for_inner_snapshot_and_clock() {
    use std::sync::atomic::{AtomicU32, Ordering};

    use kv_index::{record_in, PlacementMap};

    use crate::{
        engine::{
            framework::Filter, view::Candidate, CacheIndex, CacheIndexes, Decides, DecisionEngine,
            InProcess, LendsLists, PublishedList, Request, RequestMaker, TokenKey, WorkerLists,
        },
        stages::StageRegistry,
        store::GatewayId,
    };

    const NONE_POS: u32 = u32::MAX;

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
            Some(TokenKey::of(std::borrow::Cow::Borrowed(self.ids), 0))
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

    struct ReentrantOverlap {
        inner_spec: Arc<AppliedSpec>,
        inner_pool: Arc<PoolRecords>,
        inner_host: Arc<InProcess>,
        inner_list: Arc<PublishedList>,
        workers: Arc<[Arc<dyn Worker>]>,
        snap_a: Arc<LoadSnapshot>,
        snap_b: Arc<LoadSnapshot>,
        snap_inner: Arc<LoadSnapshot>,
        snap_c: Arc<LoadSnapshot>,
        outer_clock: Arc<DecisionClock>,
        inner_clock: Arc<DecisionClock>,
        clock_spec: Arc<AppliedSpec>,
        clock_pool: Arc<PoolRecords>,
        ids: Arc<[u32]>,
        now: Instant,
        arm1_pick: Arc<AtomicU32>,
        arm2_pick: Arc<AtomicU32>,
        clock_pick: Arc<AtomicU32>,
        clear_pick: Arc<AtomicU32>,
    }

    impl std::fmt::Debug for ReentrantOverlap {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("ReentrantOverlap")
        }
    }

    impl Filter for ReentrantOverlap {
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
            assert!(
                facts.overlap.is_some(),
                "outer decision must bind overlap before filter runs"
            );

            // Macro arm 1 (`records::decide`): inner snapshot B reuses worker `a`'s slot (4000 -> 8000).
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
            self.arm1_pick.store(
                d1.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );

            // Macro arm 2 (`in_process/single.rs::by_facts`): affinity holder `has-room` check in `looked_up`.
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
                .expect("nested InProcess affinity decision")
                .whole()
                .expect("whole")
                .0
                .decision;
            self.arm2_pick.store(
                d2.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );

            // Different DecisionClock origin on the EXACT same snapshot: must rebind origin.
            let live_clock = Live::at(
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
                &live_clock,
                &mut f3,
                &Constraints::default(),
            );
            self.clock_pick.store(
                d3.pick()
                    .and_then(|p| p.targets.first())
                    .map_or(NONE_POS, |t| t.position),
                Ordering::Relaxed,
            );

            // Inner snapshot C with no placeholder waiting: must clear stale outer overlap.
            let live_c = Live::at(
                self.inner_spec.engine(),
                &self.outer_clock,
                self.now,
                Some(&self.snap_c),
                None,
            );
            let mut f4 = *facts;
            let d4 = decide_pool(
                self.inner_spec.engine(),
                &self.inner_pool,
                &self.workers,
                &live_c,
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
    let a = make_grpc_worker(&registry, "grpc://nest-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://nest-b.invalid:50051");
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&a), Arc::clone(&b)]);
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let inner_host_spec = spec_from_json(json!({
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
    let inner_host = Arc::new(InProcess::new(inner_host_spec));
    inner_host
        .affinity()
        .set_indexes(Arc::new(MapHost(Arc::clone(&map))));
    let inner_list = Arc::new(PublishedList::new(Arc::clone(&workers)));

    let t_ph = Instant::now() + Duration::from_secs(10);
    let t_send = t_ph - Duration::from_millis(5);
    let t_send_inner = t_ph + Duration::from_millis(5);
    let t_ph_b = t_ph + Duration::from_millis(10);
    let t_ph_inner = t_ph + Duration::from_millis(15);
    let now = t_ph + Duration::from_millis(25);
    let outer_clock = Arc::new(DecisionClock::from_origin(
        t_ph - Duration::from_millis(200),
    ));
    let inner_clock = Arc::new(DecisionClock::from_origin(
        t_ph - Duration::from_millis(500),
    ));

    let ids: Arc<[u32]> = (1..=48).collect();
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

    let idle = EngineLoad {
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    let peer_5k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(5_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };
    let ph_4k = EngineLoad {
        waiting_uncached_tokens: Some(4_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let ph_8k = EngineLoad {
        waiting_uncached_tokens: Some(8_000),
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    let rep_8k = EngineLoad {
        waiting_requests: 1,
        waiting_uncached_tokens: Some(8_000),
        dp_rank_count: Some(1),
        age_ms: 0,
        ..Default::default()
    };

    monitor.apply_pushed_load(&a, 0, &idle, t_ph - Duration::from_millis(50));
    monitor.apply_pushed_load(&b, 0, &idle, t_ph - Duration::from_millis(50));
    monitor.flush_pushed_for_test();
    let snap_seed = monitor.load_snapshot();
    let seed = inner_host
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
        .expect("seed nested affinity host")
        .whole()
        .expect("whole")
        .0;
    let t0 = *seed
        .decision
        .pick()
        .and_then(|p| p.targets.first())
        .expect("seed target");
    assert_eq!(t0.position, 0);
    let lease = seed.lease.expect("lease").lease;
    inner_host.with_spec(|s| s.engine().on_dispatched(&lease, &t0, Side::Single, 0));

    monitor.apply_pushed_load(&a, 0, &ph_4k, t_ph);
    monitor.apply_pushed_load(&b, 0, &peer_5k, t_ph);
    monitor.flush_pushed_for_test();
    let snap_a = monitor.load_snapshot();
    let slot_a = snap_a
        .scored_with_baseline_for(a.as_ref())
        .and_then(|s| s.overlap_slot)
        .expect("worker a gets overlap slot in snap_a");

    monitor.apply_pushed_load(&a, 0, &ph_8k, t_ph_b);
    monitor.apply_pushed_load(&b, 0, &peer_5k, t_ph_b);
    monitor.flush_pushed_for_test();
    let snap_b = monitor.load_snapshot();
    assert_eq!(
        snap_b
            .scored_with_baseline_for(a.as_ref())
            .and_then(|s| s.overlap_slot),
        Some(slot_a),
        "snap_b must reuse worker a's overlap slot"
    );

    monitor.apply_pushed_load(&a, 0, &ph_4k, t_ph_inner);
    monitor.apply_pushed_load(&b, 0, &idle, t_ph_inner);
    monitor.flush_pushed_for_test();
    let snap_inner = monitor.load_snapshot();
    assert_eq!(
        snap_inner
            .scored_with_baseline_for(a.as_ref())
            .and_then(|s| s.overlap_slot),
        Some(slot_a),
        "snap_inner must reuse worker a's overlap slot"
    );

    monitor.apply_pushed_load(&a, 0, &rep_8k, t_ph + Duration::from_millis(20));
    monitor.apply_pushed_load(&b, 0, &peer_5k, t_ph + Duration::from_millis(20));
    monitor.flush_pushed_for_test();
    let snap_c = monitor.load_snapshot();
    assert!(!snap_c.has_placeholder_waiting());

    let inner_spec = Arc::new(least_load_spec(None));
    let inner_pool = Arc::new(PoolRecords::new(&workers, &inner_spec, &outer_clock));

    let clock_spec = Arc::new(least_load_spec(None));
    send_to_worker(&clock_spec, &a, 0, inner_clock.micros(t_send), 4_000);
    let clock_pool = Arc::new(PoolRecords::new(&workers, &clock_spec, &inner_clock));

    let arm1_pick = Arc::new(AtomicU32::new(NONE_POS));
    let arm2_pick = Arc::new(AtomicU32::new(NONE_POS));
    let clock_pick = Arc::new(AtomicU32::new(NONE_POS));
    let clear_pick = Arc::new(AtomicU32::new(NONE_POS));

    let mut stage_reg = StageRegistry::builtin();
    let (a1, a2, cp, cl) = (
        Arc::clone(&arm1_pick),
        Arc::clone(&arm2_pick),
        Arc::clone(&clock_pick),
        Arc::clone(&clear_pick),
    );
    let (is, ip, ih, il, ws, sa, sb, si, sc, oc, ic, cs, cpool, id_ref) = (
        Arc::clone(&inner_spec),
        Arc::clone(&inner_pool),
        Arc::clone(&inner_host),
        Arc::clone(&inner_list),
        Arc::clone(&workers),
        Arc::clone(&snap_a),
        Arc::clone(&snap_b),
        Arc::clone(&snap_inner),
        Arc::clone(&snap_c),
        Arc::clone(&outer_clock),
        Arc::clone(&inner_clock),
        Arc::clone(&clock_spec),
        Arc::clone(&clock_pool),
        Arc::clone(&ids),
    );
    stage_reg
        .filter("reentrant-overlap", move || {
            Box::new(ReentrantOverlap {
                inner_spec: Arc::clone(&is),
                inner_pool: Arc::clone(&ip),
                inner_host: Arc::clone(&ih),
                inner_list: Arc::clone(&il),
                workers: Arc::clone(&ws),
                snap_a: Arc::clone(&sa),
                snap_b: Arc::clone(&sb),
                snap_inner: Arc::clone(&si),
                snap_c: Arc::clone(&sc),
                outer_clock: Arc::clone(&oc),
                inner_clock: Arc::clone(&ic),
                clock_spec: Arc::clone(&cs),
                clock_pool: Arc::clone(&cpool),
                ids: Arc::clone(&id_ref),
                now,
                arm1_pick: Arc::clone(&a1),
                arm2_pick: Arc::clone(&a2),
                clock_pick: Arc::clone(&cp),
                clear_pick: Arc::clone(&cl),
            })
        })
        .expect("register reentrant-overlap filter");

    let outer_doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy", "reentrant-overlap"],
                "score": ["least-load"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }))
    .expect("parse outer spec");
    let outer_spec =
        AppliedSpec::validate_in(&outer_doc, &stage_reg, &[]).expect("validate outer spec");
    let outer_pool = PoolRecords::new(&workers, &outer_spec, &outer_clock);
    let outer_live = Live::at(outer_spec.engine(), &outer_clock, now, Some(&snap_a), None);
    let mut outer_facts = RequestFacts {
        model: "m",
        phase: Phase::Single,
        prompt_tokens: 1_000,
        seed: 2,
        ..RequestFacts::default()
    };
    let outer_dec = decide_pool(
        outer_spec.engine(),
        &outer_pool,
        &workers,
        &outer_live,
        &mut outer_facts,
        &Constraints::default(),
    );

    assert_eq!(
        arm1_pick.load(Ordering::Relaxed),
        1,
        "nested records::decide must rebind overlap to snap_b (8000 > 5000 peer, not stale 4000)"
    );
    assert_eq!(
        arm2_pick.load(Ordering::Relaxed),
        0,
        "nested InProcess affinity preselection (arm 2) must rebind overlap to snap_inner so depth-48 holder fits 5000 has-room cap"
    );
    assert_eq!(
        clock_pick.load(Ordering::Relaxed),
        0,
        "nested decision on a different DecisionClock origin must rebind origin to reconcile 4000 < 5000"
    );
    assert_eq!(
        clear_pick.load(Ordering::Relaxed),
        1,
        "nested decision on non-placeholder snap_c must clear outer overlap and pick peer (8000 > 5000)"
    );
    assert_eq!(
        outer_dec
            .pick()
            .and_then(|p| p.targets.first())
            .map(|t| t.position),
        Some(0),
        "outer decision must keep snap_a overlap (4000 < 5000 peer)"
    );
}

#[tokio::test]
async fn token_only_placeholder_does_not_mismatch_small_send_onto_sibling_waiter() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://ph-small-sib-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://ph-small-sib-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_send_old = t0 + Duration::from_millis(70);
    let t_send_small = t0 + Duration::from_millis(95);
    let t_ph = t0 + Duration::from_millis(100);
    let t_sib = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    let grouped_load = |ph_tokens: i32| WorkerLoadResponse {
        dp_rank_count: 3,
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
                num_waiting_reqs: 0,
                num_waiting_uncached_tokens: ph_tokens,
                sampled_at: Some(t_ph),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 2,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 4_000,
                sampled_at: Some(t_sib),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let snap = |ph_tokens: i32, peer_tok: i32| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), grouped_load(ph_tokens)),
                (peer.url().to_owned(), reported_load(1, peer_tok, t_sib)),
            ],
            |url| registry.get_by_url(url),
        )
    };

    grouped.increment_load();
    grouped.increment_load();
    let spec = least_load_spec(None);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_send_old), 4_000);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_send_small), 100);
    let facts = RequestFacts::default();

    assert_eq!(
        pick_position(&spec, &workers, &snap(100, 4_500), &clock, now, &facts),
        Some(0),
        "100-token send at 95ms matches 100-token placeholder at 100ms, not sibling waiter -> priced 4100 < 4500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap(100, 4_000), &clock, now, &facts),
        Some(1),
        "4100 grouped price must still lose to 4000 peer"
    );

    let spec_split = least_load_spec(None);
    send_to_worker(&spec_split, &grouped, 0, clock.micros(t_send_small), 4_000);
    assert_eq!(
        pick_position(&spec_split, &workers, &snap(100, 5_050), &clock, now, &facts),
        Some(0),
        "4000-token send with 100-token placeholder and 4000-token sibling must price 5024 < 5050 peer"
    );
    assert_eq!(
        pick_position(&spec_split, &workers, &snap(3_999, 8_050), &clock, now, &facts),
        Some(0),
        "4000-token send with 3999-token placeholder and 4000-token sibling must price 7999 < 8050 peer"
    );
}

#[tokio::test]
async fn depth_only_queue_price_stays_monotonic_as_depth_grows_above_matched_sends() {
    let registry = Arc::new(WorkerRegistry::new());
    let w_ph = make_grpc_worker(&registry, "grpc://depth-mono-a.invalid:50051");
    let w_peer = make_grpc_worker(&registry, "grpc://depth-mono-b.invalid:50051");
    let workers = [Arc::clone(&w_ph), Arc::clone(&w_peer)];
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(5);
    let now = t_ph + Duration::from_millis(5);

    let snap_for = |depth: u32, peer_tok: u32| {
        let ph = EngineLoad {
            waiting_requests: depth,
            waiting_uncached_tokens: None,
            dp_rank_count: Some(0),
            age_ms: 0,
            ..Default::default()
        };
        let peer_load = EngineLoad {
            waiting_requests: 1,
            waiting_uncached_tokens: Some(peer_tok),
            dp_rank_count: Some(1),
            age_ms: 0,
            ..Default::default()
        };
        monitor.apply_pushed_load(&w_ph, 0, &ph, t_ph);
        monitor.apply_pushed_load(&w_peer, 0, &peer_load, t_ph);
        monitor.flush_pushed_for_test();
        monitor.load_snapshot()
    };

    w_ph.increment_load();
    w_ph.increment_load();
    let spec = least_load_spec(None);
    send_to_worker(&spec, &w_ph, 0, clock.micros(t_send), 4_000);
    let facts = RequestFacts::default();

    assert_eq!(
        pick_position(&spec, &workers, &snap_for(1, 4_500), &clock, now, &facts),
        Some(1),
        "2 in-flight, 1 eligible 4000-token send, depth 1 -> 5024 > 4500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(1, 5_500), &clock, now, &facts),
        Some(0),
        "depth 1 -> 5024 < 5500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(2, 4_500), &clock, now, &facts),
        Some(1),
        "depth 2 must not drop from 5024 to 4000: only 1 matched share deducted -> 5024 > 4500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(2, 5_500), &clock, now, &facts),
        Some(0),
        "depth 2 -> 5024 < 5500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(3, 5_500), &clock, now, &facts),
        Some(1),
        "depth 3 -> 6048 > 5500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(3, 6_500), &clock, now, &facts),
        Some(0),
        "depth 3 -> 6048 < 6500 peer"
    );

    w_ph.decrement_load();
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(1, 4_500), &clock, now, &facts),
        Some(0),
        "1 in-flight, depth 1 -> 4000 < 4500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(2, 4_500), &clock, now, &facts),
        Some(1),
        "1 in-flight, depth 2 -> 5024 > 4500 peer"
    );
    assert_eq!(
        pick_position(&spec, &workers, &snap_for(3, 5_500), &clock, now, &facts),
        Some(1),
        "1 in-flight, depth 3 -> 6048 > 5500 peer"
    );
}

#[cfg(feature = "controller")]
#[tokio::test]
async fn empty_credit_fast_path_revalidates_after_reading_done_for_post_window_booking_and_completion(
) {
    use smg_worker::worker::WorkerType;

    use crate::{
        engine::view::{LoadRow, OverlapView, Role},
        stages::scorers::tests::{candidate, kept, report},
        tracking::rank_credit::tests::on_next_overlap_fast_check_pause,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let dec_w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://empty-done-dec.invalid:50051")
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .worker_type(WorkerType::Decode)
            .build(),
    );
    dec_w.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&dec_w)).expect("register");
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Aware),
        1,
        false,
        false,
    ));

    let t_ph = Instant::now() + Duration::from_secs(5);
    let origin = t_ph - Duration::from_millis(100);
    let clock = DecisionClock::from_origin(origin);
    let ph_depth = EngineLoad {
        waiting_requests: 2,
        waiting_uncached_tokens: None,
        dp_rank_count: Some(0),
        age_ms: 0,
        ..Default::default()
    };
    monitor.apply_pushed_load(&dec_w, 0, &ph_depth, t_ph);
    monitor.flush_pushed_for_test();
    let snap = monitor.load_snapshot();
    let sample = snap
        .scored_with_baseline_for(dec_w.as_ref())
        .expect("decode placeholder sample");
    let slot = sample.overlap_slot.expect("overlap slot");
    let rel = clock.micros(sample.sample.sampled_at);
    let t_ph_us = clock.micros(t_ph);
    let pub_num = sample.sample.publication;

    let mut dec = candidate(0, 1);
    dec.role = Role::Decode;
    dec.load = Some(LoadRow {
        queued: 2,
        queue_complete: false,
        ..report(0, 0)
    });
    dec.load_sampled_at_micros = rel;
    dec.load_publication = pub_num;
    dec.overlap_slot = Some(slot);

    let peer_with = |tokens: u32| {
        let mut p = candidate(1, 1);
        p.role = Role::Decode;
        p.load = Some(LoadRow {
            queued: 1,
            waiting_uncached_tokens: tokens,
            queue_complete: true,
            ..report(0, 0)
        });
        p.load_sampled_at_micros = rel;
        p.load_publication = pub_num;
        p
    };

    let ll = super::LeastLoad::new(0.15, 1_024, 2_000.0);
    let view = OverlapView {
        pages: snap.overlap_pages(),
        origin,
    };
    let facts = RequestFacts {
        now_micros: clock.micros(t_ph + Duration::from_millis(20)),
        overlap: Some(&view),
        ..RequestFacts::default()
    };
    let score_pair = |peer_tok: u32| {
        let mut out = [0.0f32; 2];
        super::Scorer::score(&ll, &facts, &[dec, peer_with(peer_tok)], &kept(2), &mut out);
        out
    };

    let t_old = rel - 10_000;
    super::send_to(&ll, &dec, t_old, 100);
    let warmup = score_pair(1_500);
    assert!(
        warmup[0] < warmup[1],
        "before booking or completion, 2 depth-only waiters must price 2048 > 1500 peer: {warmup:?}"
    );

    let tally = ll.sent.credits().tally.load_full();
    let key = (dec.id, dec.dp_rank);
    let since = tally.get(&key).expect("decode rank credit");
    since.count_behind(pub_num, || rel, (1, 0), t_ph_us + 100);

    let before = score_pair(2_500);
    assert!(
        before[0] > before[1],
        "before either event, 2 depth-only waiters must price 2048 < 2500 peer: {before:?}"
    );

    let tally_hook = Arc::clone(&tally);
    let t_post = t_ph_us + 5_000;
    on_next_overlap_fast_check_pause(move || {
        let row = tally_hook.get(&key).expect("decode rank credit");
        row.record(t_post, SendSize::stated(4_000));
        row.completed(t_old, t_ph_us + 200);
    });

    let raced = score_pair(1_500);
    assert!(
        raced[0] < raced[1],
        "post-window 4000-token booking + completion on empty fast path must price 5024 > 1500 peer, not 1024: {raced:?}"
    );
    let after_low = score_pair(4_000);
    assert!(
        after_low[0] < after_low[1],
        "settled post-window booking + completion must price 5024 > 4000 peer: {after_low:?}"
    );
    let after_high = score_pair(5_500);
    assert!(
        after_high[0] > after_high[1],
        "settled post-window booking + completion must price 5024 < 5500 peer: {after_high:?}"
    );
}

#[tokio::test]
async fn counted_cap_saturating_tokens_retains_leftover_requests_for_later_sibling() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://sat-ret-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://sat-ret-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_s1 = t0 + Duration::from_millis(90);
    let t_s2 = t0 + Duration::from_millis(95);
    let t_r1 = t0 + Duration::from_millis(100);
    let t_r2 = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    let snap_for = |r1_tokens: i32, peer_tok: i32| {
        let grouped_load = WorkerLoadResponse {
            dp_rank_count: 3,
            dp_rank_count_unverified: true,
            sampled_at: Some(t_rel),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    is_placeholder: true,
                    num_waiting_reqs: 0,
                    num_waiting_uncached_tokens: 500,
                    sampled_at: Some(t_rel),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_waiting_reqs: 1,
                    num_waiting_uncached_tokens: r1_tokens,
                    sampled_at: Some(t_r1),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    num_waiting_reqs: 1,
                    num_waiting_uncached_tokens: 4_000,
                    sampled_at: Some(t_r2),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), grouped_load),
                (peer.url().to_owned(), reported_load(1, peer_tok, t_r2)),
            ],
            |url| registry.get_by_url(url),
        )
    };

    for _ in 0..4 {
        grouped.increment_load();
    }
    let spec = least_load_spec(None);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_s1), 4_000);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_s2), 4_000);
    let facts = RequestFacts::default();

    assert_eq!(
        pick_position(&spec, &workers, &snap_for(8_000, 13_500), &clock, now, &facts),
        Some(1),
        "4 in-flight, 500 aged ph + R1(1 req, 8000) + R2(1 req, 4000) + two 4000 sends must price 14048 > 13500 peer"
    );
    assert_eq!(
        pick_position(
            &spec,
            &workers,
            &snap_for(8_000, 14_500),
            &clock,
            now,
            &facts
        ),
        Some(0),
        "14048 grouped price must beat 14500 peer"
    );
    assert_eq!(
        pick_position(
            &spec,
            &workers,
            &snap_for(7_999, 13_500),
            &clock,
            now,
            &facts
        ),
        Some(1),
        "R1=7999 must price 14047 > 13500 peer (monotonic into 8000 -> 14048)"
    );
}

#[tokio::test]
async fn equal_cutoff_waiter_and_placeholder_price_identically_in_both_rank_orders() {
    use crate::load::load_report::OverlapCap;

    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://eq-order-a.invalid:50051");
    let peer_room = make_grpc_worker(&registry, "grpc://eq-order-b.invalid:50051");
    let peer_ll = make_grpc_worker(&registry, "grpc://eq-order-c.invalid:50051");
    let workers_room = [Arc::clone(&grouped), Arc::clone(&peer_room)];
    let workers_ll = [Arc::clone(&grouped), Arc::clone(&peer_ll)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_send = t0 + Duration::from_millis(95);
    let t_cut = t0 + Duration::from_millis(100);
    let now = t0 + Duration::from_millis(110);

    let room_spec = |cap: f64| {
        spec_from_json(json!({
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
                                "capacity_per_worker": cap
                            }
                        }
                    ],
                    "score": ["least-requests"],
                    "pick": "best"
                }
            },
            "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
        }))
    };

    for _ in 0..2 {
        grouped.increment_load();
    }
    for _ in 0..10 {
        peer_room.increment_load();
    }
    let facts = RequestFacts::default();

    for waiter_first in [true, false] {
        let waiter = SchedulerLoadSnapshot {
            dp_rank: if waiter_first { 1 } else { 2 },
            num_waiting_reqs: 1,
            num_waiting_uncached_tokens: 100,
            sampled_at: Some(t_cut),
            ..Default::default()
        };
        let ph = SchedulerLoadSnapshot {
            dp_rank: if waiter_first { 2 } else { 1 },
            is_placeholder: true,
            num_waiting_reqs: 0,
            num_waiting_uncached_tokens: 4_000,
            sampled_at: Some(t_cut),
            ..Default::default()
        };
        let mut loads = vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            sampled_at: Some(t_rel),
            ..Default::default()
        }];
        if waiter_first {
            loads.push(waiter);
            loads.push(ph);
        } else {
            loads.push(ph);
            loads.push(waiter);
        }
        let grouped_load = WorkerLoadResponse {
            dp_rank_count: 3,
            dp_rank_count_unverified: true,
            sampled_at: Some(t_rel),
            loads,
            ..Default::default()
        };
        let snap_room = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (grouped.url().to_owned(), grouped_load.clone()),
                (peer_room.url().to_owned(), reported_load(0, 0, t_cut)),
            ],
            |url| registry.get_by_url(url),
        );
        let snap_ll = |peer_tok: i32| {
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![
                    (grouped.url().to_owned(), grouped_load.clone()),
                    (peer_ll.url().to_owned(), reported_load(1, peer_tok, t_cut)),
                ],
                |url| registry.get_by_url(url),
            )
        };

        let room_5k = room_spec(5_000.0);
        send_to_worker(&room_5k, &grouped, 0, clock.micros(t_send), 4_000);
        assert_eq!(
            pick_position(&room_5k, &workers_room, &snap_room, &clock, now, &facts),
            Some(0),
            "waiter_first={waiter_first}: has-room must charge 4100 <= 5000 (not 8000)"
        );

        let room_4k = room_spec(4_000.0);
        send_to_worker(&room_4k, &grouped, 0, clock.micros(t_send), 4_000);
        assert_eq!(
            pick_position(&room_4k, &workers_room, &snap_room, &clock, now, &facts),
            Some(1),
            "waiter_first={waiter_first}: has-room 4100 must exceed 4000 capacity"
        );

        let ll = least_load_spec(None);
        send_to_worker(&ll, &grouped, 0, clock.micros(t_send), 4_000);
        assert_eq!(
            pick_position(&ll, &workers_ll, &snap_ll(4_500), &clock, now, &facts),
            Some(0),
            "waiter_first={waiter_first}: least-load must price 4100 < 4500 peer"
        );
        assert_eq!(
            pick_position(&ll, &workers_ll, &snap_ll(4_000), &clock, now, &facts),
            Some(1),
            "waiter_first={waiter_first}: least-load 4100 must lose to 4000 peer"
        );
    }

    let row = RankCredit::default();
    row.record(95, SendSize::stated(4_000));
    let w_cap = OverlapCap {
        cutoff: 100,
        cap: 100,
        reqs: 1,
        ph: false,
        depth: false,
    };
    let p_cap = OverlapCap {
        cutoff: 100,
        cap: 4_000,
        reqs: 0,
        ph: true,
        depth: false,
    };
    let mut scratch = Default::default();
    for mut caps in [vec![w_cap, p_cap], vec![p_cap, w_cap]] {
        let rd_room = row.read_overlap((80, None), (&mut caps, &mut scratch), None, None);
        assert_eq!(
            rd_room.matched, 4_000,
            "direct has-room read_overlap must match 4000 in both rank orders"
        );
    }
    for mut caps in [vec![w_cap, p_cap], vec![p_cap, w_cap]] {
        let rd_ll = row.read_overlap(
            (80, Some(1_024)),
            (&mut caps, &mut scratch),
            Some((2, 1, 1_024)),
            None,
        );
        assert_eq!(
            (rd_ll.matched, rd_ll.rem),
            (4_000, 0),
            "direct least-load read_overlap must price 4100 (matched=4000, rem=0) in both rank orders"
        );
    }
}

#[tokio::test]
async fn two_depth_one_ranks_match_two_small_sends_without_dropping_second_request() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://two-d1-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://two-d1-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_s1 = t0 + Duration::from_millis(90);
    let t_s2 = t0 + Duration::from_millis(95);
    let t_c1 = t0 + Duration::from_millis(100);
    let t_c2 = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    for _ in 0..3 {
        grouped.increment_load();
    }
    let spec = least_load_spec(None);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_s1), 512);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_s2), 512);
    let facts = RequestFacts::default();

    let layouts = [
        (
            "two depth-1 equal cutoff",
            WorkerLoadResponse {
                dp_rank_count: 3,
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
                        num_waiting_reqs: 1,
                        sampled_at: Some(t_c1),
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        dp_rank: 2,
                        num_waiting_reqs: 1,
                        sampled_at: Some(t_c1),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ),
        (
            "two depth-1 staggered cutoff",
            WorkerLoadResponse {
                dp_rank_count: 3,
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
                        num_waiting_reqs: 1,
                        sampled_at: Some(t_c1),
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        dp_rank: 2,
                        num_waiting_reqs: 1,
                        sampled_at: Some(t_c2),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ),
        (
            "single depth-2 baseline",
            WorkerLoadResponse {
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
                        num_waiting_reqs: 2,
                        sampled_at: Some(t_c1),
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        ),
    ];

    for (label, load) in layouts {
        let snap = |peer_tok: i32| {
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![
                    (grouped.url().to_owned(), load.clone()),
                    (peer.url().to_owned(), reported_load(1, peer_tok, t_c2)),
                ],
                |url| registry.get_by_url(url),
            )
        };
        assert_eq!(
            pick_position(&spec, &workers, &snap(2_500), &clock, now, &facts),
            Some(1),
            "{label}: 3 in-flight + two 512 sends must price 3072 > 2500 peer (never 2048)"
        );
        assert_eq!(
            pick_position(&spec, &workers, &snap(3_500), &clock, now, &facts),
            Some(0),
            "{label}: 3072 must beat 3500 peer"
        );
    }
}

#[tokio::test]
async fn advancing_placeholder_cutoff_never_raises_price() {
    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://ph-mono-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://ph-mono-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_s1 = t0 + Duration::from_millis(95);
    let t_s2 = t0 + Duration::from_millis(102);
    let t_w = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    for _ in 0..3 {
        grouped.increment_load();
    }
    let spec = least_load_spec(None);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_s1), 2_000);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_s2), 4_000);
    let facts = RequestFacts::default();

    for ph_ms in [100u64, 104u64] {
        let t_ph = t0 + Duration::from_millis(ph_ms);
        let grouped_load = WorkerLoadResponse {
            dp_rank_count: 3,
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
                    num_waiting_reqs: 0,
                    num_waiting_uncached_tokens: 4_000,
                    sampled_at: Some(t_ph),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    num_waiting_reqs: 1,
                    num_waiting_uncached_tokens: 4_000,
                    sampled_at: Some(t_w),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let snap = |peer_tok: i32| {
            LoadSnapshot::from_loads_with_sources_for_test(
                vec![
                    (grouped.url().to_owned(), grouped_load.clone()),
                    (peer.url().to_owned(), reported_load(1, peer_tok, t_w)),
                ],
                |url| registry.get_by_url(url),
            )
        };
        assert_eq!(
            pick_position(&spec, &workers, &snap(8_500), &clock, now, &facts),
            Some(0),
            "placeholder cutoff {ph_ms}ms must price 8000 < 8500 peer (never 9024)"
        );
        assert_eq!(
            pick_position(&spec, &workers, &snap(7_500), &clock, now, &facts),
            Some(1),
            "placeholder cutoff {ph_ms}ms must lose to 7500 peer"
        );
    }
}

#[test]
fn read_overlap_preserves_order_invariance_monotonicity_and_valid_assignment_bound() {
    use crate::load::load_report::OverlapCap;

    const MEAN: u32 = 1_024;
    const REL: u64 = 80;
    const SEND_WEIGHTS: [u32; 8] = [100, 512, 999, 1_024, 1_500, 2_000, 3_999, 4_000];
    const CAP_VALS: [u64; 6] = [100, 500, 1_500, 2_500, 4_000, 8_000];
    const CUTS: [u64; 4] = [92, 98, 104, 110];

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut scratch = Default::default();
    let price_of = |row: &RankCredit,
                    caps: &[OverlapCap],
                    inf: Option<(u32, u64)>,
                    s_tok: u64,
                    scratch: &mut _|
     -> (u64, u64, u32, u64) {
        let mut c = caps.to_vec();
        let q: u64 = c.iter().map(|x| x.cap).sum();
        let mean = inf.map(|_| MEAN);
        let unacct = inf.map(|(i, k)| (i, k, MEAN));
        let rd = row.read_overlap((REL, mean), (&mut c, scratch), unacct, None);
        let price = q + s_tok + rd.rem - rd.matched;
        (price, rd.matched, rd.matched_reqs, rd.rem)
    };

    let min_valid_price =
        |sends: &[(u64, u32)], caps: &[OverlapCap], inf: u32, k: u64| -> (u64, u64) {
            let q: u64 = caps.iter().map(|c| c.cap).sum();
            let s_tok: u64 = sends.iter().map(|&(_, w)| u64::from(w)).sum();
            let s_req = sends.len() as u64;
            let p_tot: u64 = caps.iter().filter(|c| c.ph).map(|c| c.cap).sum();
            let mut st = [(0u32, 0u64, 0u64); 4];
            fn walk(
                idx: usize,
                sends: &[(u64, u32)],
                caps: &[OverlapCap],
                st: &mut [(u32, u64, u64); 4],
                out: &mut (u64, u64),
                params: (u64, u64, u64, u64, u32, u64),
            ) {
                let (q, s_tok, s_req, p_tot, inf, k) = params;
                if idx == sends.len() {
                    let (mut matched, mut m_req, mut m_ph) = (0u64, 0u64, 0u64);
                    for (j, c) in caps.iter().enumerate() {
                        let mj = if c.depth { st[j].2 } else { st[j].1.min(c.cap) };
                        matched += mj;
                        if c.reqs > 0 {
                            m_req += u64::from(st[j].0);
                        }
                        if c.ph {
                            m_ph += mj;
                        }
                    }
                    let d = (k + s_req).saturating_sub(m_req);
                    let rem = (u64::from(inf).saturating_sub(d) * u64::from(MEAN))
                        .saturating_sub(p_tot - m_ph);
                    out.0 = out.0.min(q + s_tok + rem - matched);
                    out.1 = out.1.max(matched);
                    return;
                }
                let (at, w) = sends[idx];
                let w64 = u64::from(w);
                walk(idx + 1, sends, caps, st, out, params);
                for (j, c) in caps.iter().enumerate() {
                    if c.cutoff <= REL || at > c.cutoff {
                        continue;
                    }
                    if c.reqs > 0 && st[j].0 >= c.reqs {
                        continue;
                    }
                    if c.reqs > 0 {
                        st[j].0 += 1;
                    }
                    if c.depth {
                        st[j].2 += w64.min(u64::from(MEAN));
                    } else {
                        st[j].1 += w64;
                    }
                    walk(idx + 1, sends, caps, st, out, params);
                    if c.depth {
                        st[j].2 -= w64.min(u64::from(MEAN));
                    } else {
                        st[j].1 -= w64;
                    }
                    if c.reqs > 0 {
                        st[j].0 -= 1;
                    }
                }
            }
            let mut out = (u64::MAX, 0u64);
            walk(
                0,
                sends,
                caps,
                &mut st,
                &mut out,
                (q, s_tok, s_req, p_tot, inf, k),
            );
            out
        };

    for trial in 0..10_000usize {
        let small_oracle = trial < 1_500;
        let n = if small_oracle {
            (next() % 4) as usize + 1
        } else {
            (next() % 6) as usize + 1
        };
        let m_active = if small_oracle {
            (next() % 3) as usize + 1
        } else {
            (next() % 4) as usize + 1
        };

        let row = RankCredit::default();
        let mut sends = Vec::with_capacity(n);
        let mut s_tok = 0u64;
        for _ in 0..n {
            let at = REL + 1 + (next() % 32);
            let w = SEND_WEIGHTS[(next() as usize) % SEND_WEIGHTS.len()];
            row.record(at, SendSize::stated(w));
            sends.push((at, w));
            s_tok += u64::from(w);
        }

        let mut caps = Vec::with_capacity(m_active + 1);
        if next() % 3 == 0 && !small_oracle {
            caps.push(OverlapCap {
                cutoff: REL,
                cap: CAP_VALS[(next() as usize) % 3],
                reqs: 0,
                ph: true,
                depth: false,
            });
        }
        for _ in 0..m_active {
            let cutoff = CUTS[(next() as usize) % CUTS.len()];
            let cap = match next() % 4 {
                0 => OverlapCap {
                    cutoff,
                    cap: CAP_VALS[(next() as usize) % CAP_VALS.len()],
                    reqs: 0,
                    ph: true,
                    depth: false,
                },
                1 => OverlapCap {
                    cutoff,
                    cap: CAP_VALS[(next() as usize) % CAP_VALS.len()],
                    reqs: (next() % 2) as u32 + 1,
                    ph: false,
                    depth: false,
                },
                2 => {
                    let reqs = (next() % 2) as u32 + 1;
                    OverlapCap {
                        cutoff,
                        cap: u64::from(reqs) * u64::from(MEAN),
                        reqs,
                        ph: false,
                        depth: true,
                    }
                }
                _ => OverlapCap {
                    cutoff,
                    cap: CAP_VALS[(next() as usize) % 4],
                    reqs: 0,
                    ph: false,
                    depth: false,
                },
            };
            caps.push(cap);
        }
        caps.sort_by_key(|c| c.cutoff);

        let k: u64 = caps.iter().map(|c| u64::from(c.reqs)).sum();
        let inf = k as u32 + (next() % (n as u64 + 3)) as u32;
        let base = price_of(&row, &caps, Some((inf, k)), s_tok, &mut scratch);

        // (a) Rank-order invariance for equal cutoffs (reverse every equal-cutoff group).
        let mut perm = caps.clone();
        let mut i = 0;
        while i < perm.len() {
            let mut j = i + 1;
            while j < perm.len() && perm[j].cutoff == perm[i].cutoff {
                j += 1;
            }
            perm[i..j].reverse();
            i = j;
        }
        let rev = price_of(&row, &perm, Some((inf, k)), s_tok, &mut scratch);
        assert_eq!(
            rev, base,
            "trial {trial}: equal-cutoff rank order must not change least-load result"
        );

        let has_depth_any = caps.iter().any(|c| c.depth);
        let base_room = (!has_depth_any).then(|| price_of(&row, &caps, None, s_tok, &mut scratch));
        if let Some(br) = base_room {
            let rr = price_of(&row, &perm, None, s_tok, &mut scratch);
            assert_eq!(
                rr, br,
                "trial {trial}: equal-cutoff rank order must not change has-room result"
            );
        }

        // (b) Monotonicity when advancing cutoffs.
        let all_ge_mean = sends.iter().all(|&(_, w)| w >= MEAN);
        for j in 0..caps.len() {
            if caps[j].cutoff <= REL {
                continue;
            }
            let mut adv = caps.clone();
            adv[j].cutoff += 8;
            adv.sort_by_key(|c| c.cutoff);
            let next_res = price_of(&row, &adv, Some((inf, k)), s_tok, &mut scratch);
            if !caps[j].depth || all_ge_mean {
                assert!(
                    next_res.0 <= base.0,
                    "trial {trial} cap {j}: advancing cutoff raised price {} -> {} (caps={caps:?}, sends={sends:?}, inf={inf})",
                    base.0,
                    next_res.0
                );
            }
            if let Some(br) = base_room {
                let nr = price_of(&row, &adv, None, s_tok, &mut scratch);
                assert!(
                    nr.1 >= br.1,
                    "trial {trial} cap {j}: advancing cutoff lowered has-room matched {} -> {}",
                    br.1,
                    nr.1
                );
            }
        }

        // (c) Monotonicity when raising depth on any depth-only cap.
        for j in 0..caps.len() {
            if caps[j].depth {
                let mut deeper = caps.clone();
                deeper[j].reqs += 1;
                deeper[j].cap += u64::from(MEAN);
                let deep_res = price_of(&row, &deeper, Some((inf, k + 1)), s_tok, &mut scratch);
                assert!(
                    deep_res.0 >= base.0,
                    "trial {trial} cap {j}: raising depth lowered price {} -> {} (caps={caps:?}, sends={sends:?}, inf={inf})",
                    base.0,
                    deep_res.0
                );
            }
        }

        // (d) Never pricing below any valid discrete send-to-rank assignment.
        if small_oracle {
            let (min_p, max_m) = min_valid_price(&sends, &caps, inf, k);
            assert!(
                base.0 >= min_p,
                "trial {trial}: price {} fell below minimum valid assignment price {min_p} (caps={caps:?}, sends={sends:?}, inf={inf})",
                base.0
            );
            if let Some(br) = base_room {
                assert!(
                    br.1 <= max_m,
                    "trial {trial}: has-room matched {} exceeded max valid assignment {max_m}",
                    br.1
                );
            }
        }
    }
}

#[test]
fn five_rank_ten_send_placeholder_cutoff_advance_prices_29372_without_budget_cutoff() {
    use crate::load::load_report::OverlapCap;

    const MEAN: u32 = 1_024;
    let row = RankCredit::default();
    let raw_sends = [
        (33u64, 4_500u32),
        (43, 2_000),
        (40, 2_000),
        (76, 3_000),
        (20, 1_200),
        (47, 4_500),
        (57, 600),
        (51, 3_000),
        (61, 2_000),
        (82, 3_000),
    ];
    let mut s_tok = 0u64;
    for (at, w) in raw_sends {
        row.record(at, SendSize::stated(w));
        s_tok += u64::from(w);
    }

    let mut scratch = Default::default();
    for ph_cut in [60u64, 80u64] {
        let mut caps = vec![
            OverlapCap {
                cutoff: 40,
                cap: 3_000,
                reqs: 2,
                ph: false,
                depth: false,
            },
            OverlapCap {
                cutoff: 60,
                cap: 1_500,
                reqs: 1,
                ph: false,
                depth: false,
            },
            OverlapCap {
                cutoff: ph_cut,
                cap: 4_000,
                reqs: 0,
                ph: true,
                depth: false,
            },
            OverlapCap {
                cutoff: 80,
                cap: 1_500,
                reqs: 1,
                ph: false,
                depth: false,
            },
            OverlapCap {
                cutoff: 100,
                cap: 5_000,
                reqs: 2,
                ph: false,
                depth: false,
            },
        ];
        caps.sort_by_key(|c| c.cutoff);
        let q: u64 = caps.iter().map(|c| c.cap).sum();
        let rd = row.read_overlap(
            (0, Some(MEAN)),
            (&mut caps, &mut scratch),
            Some((15, 6, MEAN)),
            None,
        );
        let price = q + s_tok + rd.rem - rd.matched;
        assert_eq!(
            price, 29_372,
            "placeholder cutoff {ph_cut}ms must price 29372 (not 29896 from early DFS budget)"
        );
    }
}

#[tokio::test]
async fn twenty_five_sends_reassign_across_high_and_low_req_caps_under_has_room() {
    use crate::load::load_report::OverlapCap;

    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://reass-25-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://reass-25-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_send = t0 + Duration::from_millis(90);
    let t_r1 = t0 + Duration::from_millis(100);
    let t_r2 = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    let grouped_load = WorkerLoadResponse {
        dp_rank_count: 3,
        dp_rank_count_unverified: true,
        sampled_at: Some(t_rel),
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                is_placeholder: true,
                num_waiting_reqs: 0,
                num_waiting_uncached_tokens: 0,
                sampled_at: Some(t_rel),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_waiting_reqs: 24,
                num_waiting_uncached_tokens: 2_400,
                sampled_at: Some(t_r1),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 2,
                num_waiting_reqs: 1,
                num_waiting_uncached_tokens: 400,
                sampled_at: Some(t_r2),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), grouped_load),
            (peer.url().to_owned(), reported_load(0, 0, t_r2)),
        ],
        |url| registry.get_by_url(url),
    );

    grouped.increment_load();
    for _ in 0..10 {
        peer.increment_load();
    }
    let spec = spec_from_json(json!({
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
                            "capacity_per_worker": 3_000.0
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    for _ in 0..24 {
        send_to_worker(&spec, &grouped, 0, clock.micros(t_send), 100);
    }
    send_to_worker(&spec, &grouped, 0, clock.micros(t_send), 400);
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &snap, &clock, now, &facts),
        Some(0),
        "25 sends (24x100 + 1x400) against (24/2400) + (1/400) must match 2800 and price 2800 <= 3000 (not 3100)"
    );

    let row = RankCredit::default();
    for _ in 0..24 {
        row.record(90, SendSize::stated(100));
    }
    row.record(90, SendSize::stated(400));
    let mut caps = vec![
        OverlapCap {
            cutoff: 100,
            cap: 2_400,
            reqs: 24,
            ph: false,
            depth: false,
        },
        OverlapCap {
            cutoff: 105,
            cap: 400,
            reqs: 1,
            ph: false,
            depth: false,
        },
    ];
    let mut scratch = Default::default();
    let rd = row.read_overlap((80, None), (&mut caps, &mut scratch), None, None);
    assert_eq!(
        rd.matched, 2_800,
        "direct 25-send reassignment must match all 2800 tokens"
    );
}

#[tokio::test]
async fn folded_heterogeneous_sends_do_not_invent_unachievable_overlap() {
    use crate::load::load_report::OverlapCap;

    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://fold-het-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://fold-het-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_old = t0 + Duration::from_millis(90);
    let t_cut = t0 + Duration::from_millis(100);
    let t_post = t0 + Duration::from_millis(105);
    let now = t0 + Duration::from_millis(110);

    let grouped_load = WorkerLoadResponse {
        dp_rank_count: 3,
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
                num_waiting_reqs: 2,
                num_waiting_uncached_tokens: 2_000,
                sampled_at: Some(t_cut),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 2,
                is_placeholder: true,
                num_waiting_reqs: 0,
                num_waiting_uncached_tokens: 2_000,
                sampled_at: Some(t_cut),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), grouped_load),
            (peer.url().to_owned(), reported_load(0, 0, t_cut)),
        ],
        |url| registry.get_by_url(url),
    );

    grouped.increment_load();
    for _ in 0..10 {
        peer.increment_load();
    }
    let spec = spec_from_json(json!({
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
                            "capacity_per_worker": 13_000.0
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    send_to_worker(&spec, &grouped, 0, clock.micros(t_old), 3_900);
    send_to_worker(&spec, &grouped, 0, clock.micros(t_old), 100);
    for _ in 0..8_191 {
        send_to_worker(&spec, &grouped, 0, clock.micros(t_post), 1);
    }
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &snap, &clock, now, &facts),
        Some(1),
        "folded [3900, 100] + 8191 post-cutoff 1-token sends must charge >= 14091 > 13000 cap (not 12191)"
    );

    let row = RankCredit::default();
    row.record(90, SendSize::stated(3_900));
    row.record(90, SendSize::stated(100));
    for _ in 0..8_191 {
        row.record(105, SendSize::stated(1));
    }
    let mut caps = vec![
        OverlapCap {
            cutoff: 100,
            cap: 2_000,
            reqs: 2,
            ph: false,
            depth: false,
        },
        OverlapCap {
            cutoff: 100,
            cap: 2_000,
            reqs: 0,
            ph: true,
            depth: false,
        },
    ];
    let mut scratch = Default::default();
    let rd = row.read_overlap((80, None), (&mut caps, &mut scratch), None, None);
    let charged = 4_000 + rd.sent.tokens - rd.matched;
    assert!(
        rd.matched <= 2_100 && charged >= 14_091,
        "folded [3900, 100] must match <= 2100 and charge >= 14091, got matched={} charged={}",
        rd.matched,
        charged
    );
}

#[tokio::test]
async fn folded_token_mass_credits_compatible_placeholder_without_256_clip() {
    use crate::load::load_report::OverlapCap;

    let registry = Arc::new(WorkerRegistry::new());
    let grouped = make_grpc_worker(&registry, "grpc://fold-mass-a.invalid:50051");
    let peer = make_grpc_worker(&registry, "grpc://fold-mass-b.invalid:50051");
    let workers = [Arc::clone(&grouped), Arc::clone(&peer)];
    let clock = DecisionClock::new();
    let t0 = Instant::now() + Duration::from_secs(5);
    let t_rel = t0 + Duration::from_millis(80);
    let t_send = t0 + Duration::from_millis(95);
    let t_ph = t0 + Duration::from_millis(100);
    let now = t0 + Duration::from_millis(110);

    let grouped_load = WorkerLoadResponse {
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
                num_waiting_reqs: 0,
                num_waiting_uncached_tokens: 9_000,
                sampled_at: Some(t_ph),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let snap = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (grouped.url().to_owned(), grouped_load),
            (peer.url().to_owned(), reported_load(0, 0, t_ph)),
        ],
        |url| registry.get_by_url(url),
    );

    grouped.increment_load();
    for _ in 0..10 {
        peer.increment_load();
    }
    let spec = spec_from_json(json!({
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
                            "capacity_per_worker": 9_100.0
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    for _ in 0..9_000 {
        send_to_worker(&spec, &grouped, 0, clock.micros(t_send), 1);
    }
    let facts = RequestFacts::default();
    assert_eq!(
        pick_position(&spec, &workers, &snap, &clock, now, &facts),
        Some(0),
        "9000x1-token sends against 9000-token placeholder must price 9000 <= 9100 cap (not 9552)"
    );

    let row = RankCredit::default();
    for _ in 0..9_000 {
        row.record(95, SendSize::stated(1));
    }
    let mut caps = vec![OverlapCap {
        cutoff: 100,
        cap: 9_000,
        reqs: 0,
        ph: true,
        depth: false,
    }];
    let mut scratch = Default::default();
    let rd = row.read_overlap((80, None), (&mut caps, &mut scratch), None, None);
    let charged = 9_000 + rd.sent.tokens - rd.matched;
    assert_eq!(
        (rd.matched, charged),
        (9_000, 9_000),
        "folded token mass must reconcile all 9000 tokens (not 8448 / 9552)"
    );

    let row_10k = RankCredit::default();
    for _ in 0..10_000 {
        row_10k.record(95, SendSize::stated(1_024));
    }
    let mut caps_10k = vec![OverlapCap {
        cutoff: 100,
        cap: 10_240_000,
        reqs: 0,
        ph: true,
        depth: false,
    }];
    let rd_10k = row_10k.read_overlap((80, None), (&mut caps_10k, &mut scratch), None, None);
    assert_eq!(
        rd_10k.matched, 10_240_000,
        "10000 uniform 1024-token sends must reconcile full 10240000 folded weight"
    );

    let mut caps_hi_req = vec![OverlapCap {
        cutoff: 100,
        cap: 5_000_000,
        reqs: 500,
        ph: false,
        depth: false,
    }];
    let row_hi = RankCredit::default();
    for _ in 0..10_000 {
        row_hi.record(95, SendSize::stated(1_024));
    }
    let rd_hi = row_hi.read_overlap((80, None), (&mut caps_hi_req, &mut scratch), None, None);
    assert_eq!(
        rd_hi.matched,
        500 * 1_024,
        "request capacities above 256 must not be clipped on folded sends"
    );

    // 4-send heterogeneous fold [3900, 2000, 2000, 100] + 8191 post-cutoff singles:
    // never over-deduct against two (1-req, 3900) caps (<= 5900), and full 8000 into single ph(8000).
    let row_het4 = RankCredit::default();
    for tok in [3_900u32, 2_000, 2_000, 100] {
        row_het4.record(90, SendSize::stated(tok));
    }
    for _ in 0..8_191 {
        row_het4.record(105, SendSize::stated(1));
    }
    let mut two_3900 = vec![
        OverlapCap {
            cutoff: 100,
            cap: 3_900,
            reqs: 1,
            ph: false,
            depth: false,
        },
        OverlapCap {
            cutoff: 100,
            cap: 3_900,
            reqs: 1,
            ph: false,
            depth: false,
        },
    ];
    let rd_het4 = row_het4.read_overlap((80, None), (&mut two_3900, &mut scratch), None, None);
    assert!(
        rd_het4.matched <= 5_900,
        "4-send heterogeneous fold must not invent a second 3900 send: matched={}",
        rd_het4.matched
    );
    let mut ph_8k = vec![OverlapCap {
        cutoff: 100,
        cap: 8_000,
        reqs: 0,
        ph: true,
        depth: false,
    }];
    let rd_het4_ph = row_het4.read_overlap((80, None), (&mut ph_8k, &mut scratch), None, None);
    assert_eq!(
        rd_het4_ph.matched, 8_000,
        "4-send heterogeneous fold fits single 8000-token placeholder completely"
    );
}

#[test]
fn match_overlap_work_stays_polynomially_bounded_for_wide_ranks_and_many_sends() {
    use crate::{load::load_report::OverlapCap, tracking::rank_credit::last_overlap_steps};

    const MEAN: u32 = 1_024;
    const SEND_WEIGHTS: [u32; 8] = [100, 512, 999, 1_024, 1_500, 2_000, 3_999, 4_000];
    const CAP_VALS: [u64; 6] = [100, 500, 1_500, 2_500, 4_000, 8_000];

    let mut rng = 0x517c_c1b7_2722_0a95u64;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut scratch = Default::default();

    for &(m_ranks, n_sends, step_cap) in &[
        (8usize, 16usize, 12_000u32),
        (8, 24, 16_000),
        (16, 8, 12_000),
    ] {
        let mut worst = 0u32;
        for _ in 0..40 {
            let row = RankCredit::default();
            for _ in 0..n_sends {
                let at = 81 + (next() % 100);
                let w = SEND_WEIGHTS[(next() as usize) % SEND_WEIGHTS.len()];
                row.record(at, SendSize::stated(w));
            }
            let mut caps = Vec::with_capacity(m_ranks);
            for _ in 0..m_ranks {
                let cutoff = 100 + ((next() % 5) * 20);
                let cap = if next() % 3 == 0 {
                    OverlapCap {
                        cutoff,
                        cap: CAP_VALS[(next() as usize) % CAP_VALS.len()],
                        reqs: 0,
                        ph: true,
                        depth: false,
                    }
                } else {
                    OverlapCap {
                        cutoff,
                        cap: CAP_VALS[(next() as usize) % CAP_VALS.len()],
                        reqs: (next() % 3) as u32 + 1,
                        ph: false,
                        depth: false,
                    }
                };
                caps.push(cap);
            }
            caps.sort_by_key(|c| c.cutoff);
            let k: u64 = caps.iter().map(|c| u64::from(c.reqs)).sum();
            let inf = k as u32 + (next() % (n_sends as u64 + 3)) as u32;
            let _ = row.read_overlap(
                (80, Some(MEAN)),
                (&mut caps, &mut scratch),
                Some((inf, k, MEAN)),
                None,
            );
            worst = worst.max(last_overlap_steps());
        }
        assert!(
            worst <= step_cap,
            "{m_ranks} ranks x {n_sends} sends exceeded polynomial step bound: worst={worst} > {step_cap}"
        );
    }

    // 25 sends with advancing placeholder cutoff must not lower matched total.
    let row25 = RankCredit::default();
    for i in 0..24u64 {
        row25.record(85 + (i % 10), SendSize::stated(100));
    }
    row25.record(90, SendSize::stated(400));
    let mut c_before = vec![
        OverlapCap {
            cutoff: 96,
            cap: 500,
            reqs: 0,
            ph: true,
            depth: false,
        },
        OverlapCap {
            cutoff: 100,
            cap: 2_400,
            reqs: 24,
            ph: false,
            depth: false,
        },
        OverlapCap {
            cutoff: 105,
            cap: 400,
            reqs: 1,
            ph: false,
            depth: false,
        },
    ];
    let mut c_after = c_before.clone();
    c_after[0].cutoff = 110;
    c_after.sort_by_key(|c| c.cutoff);
    let m_before = row25
        .read_overlap((80, None), (&mut c_before, &mut scratch), None, None)
        .matched;
    let m_after = row25
        .read_overlap((80, None), (&mut c_after, &mut scratch), None, None)
        .matched;
    assert_eq!(
        (m_before, m_after),
        (2_800, 2_800),
        "advancing placeholder cutoff across 25 sends must preserve full 2800 match"
    );
}
