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
        decision::{Decision, Target},
        records::{decide as decide_pool, worker_id, DecisionClock, Live, PoolRecords},
        view::{Constraints, Identity, Phase, RequestFacts},
    },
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

#[test]
fn placeholder_waiting_reconciles_via_max_and_stays_visible_across_gateways() {
    let registry = Arc::new(WorkerRegistry::new());
    let a = make_grpc_worker(&registry, "grpc://ph-a.invalid:50051");
    let b = make_grpc_worker(&registry, "grpc://ph-b.invalid:50051");
    let workers = [Arc::clone(&a), Arc::clone(&b)];
    let clock = DecisionClock::new();
    let base = Instant::now() + Duration::from_secs(5);
    let t_send = base;
    let t_ph = base + Duration::from_millis(20);
    let now = base + Duration::from_millis(100);

    let snap = |ph_tokens: i32, peer_tokens: i32, ph_at: Instant| {
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (a.url().to_owned(), placeholder_load(ph_tokens, ph_at)),
                (b.url().to_owned(), reported_load(1, peer_tokens, now)),
            ],
            |url| registry.get_by_url(url),
        )
    };

    let gw_a = least_load_spec(Some(100));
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
    let t_send = Instant::now() + Duration::from_secs(5);
    let t0 = t_send + Duration::from_millis(20);
    let now = t_send + Duration::from_millis(100);
    b.increment_load();

    let check = |ph: i32, sent: u32, w_coeff: f64, s_coeff: f64, expected: f64| {
        let below = (expected - 500.0) as i32;
        let above = (expected + 500.0) as i32;
        let snap_for = |peer_cost: i32, with_sig: bool| {
            let peer_tokens = (f64::from(peer_cost) / w_coeff).round() as i32;
            let (la, lb) = if with_sig {
                (
                    placeholder_with_signal(ph, t0, 0.0),
                    reported_with_signal(1, peer_tokens, now, 0.0),
                )
            } else {
                (
                    placeholder_load(ph, t0),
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
                        "pick": "best",
                        "sent_report_delay_ms": 100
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
                    "pick": "best",
                    "sent_report_delay_ms": 100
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
                    "pick": "best",
                    "sent_report_delay_ms": 100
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

#[test]
fn drawn_and_keyed_paths_reconcile_placeholder_overlap_before_list_conversion() {
    let registry = Arc::new(WorkerRegistry::new());
    let workers: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| make_grpc_worker(&registry, &format!("grpc://draw-{i}.invalid:50051")))
        .collect();
    let clock = DecisionClock::new();
    let t_send = Instant::now() + Duration::from_secs(5);
    let t_ph = t_send + Duration::from_millis(20);
    let now = t_send + Duration::from_millis(100);

    let drawn_spec = spec_from_json(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": {
                "filter": ["healthy"],
                "score": ["least-load"],
                "pick": "power-of-two",
                "sent_report_delay_ms": 100
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let load = if i == 0 {
                    placeholder_load(4_000, t_ph)
                } else {
                    reported_load(1, 5_000, now)
                };
                (w.url().to_owned(), load)
            })
            .collect(),
        |url| registry.get_by_url(url),
    );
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
        let pos = pick.targets.first().expect("target").position as usize;
        if pos == 0 {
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
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best",
                "sent_report_delay_ms": 100
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p" }]
    }));
    let pair = [Arc::clone(&workers[0]), Arc::clone(&workers[8])];
    pair[1].increment_load();
    pair[1].increment_load();
    let pair_loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (pair[0].url().to_owned(), placeholder_load(4_000, t_ph)),
            (pair[1].url().to_owned(), reported_load(0, 0, now)),
        ],
        |url| registry.get_by_url(url),
    );
    send_to_worker(&keyed_spec, &pair[0], 0, clock.micros(t_send), 4_000);
    let mut pin_facts = RequestFacts {
        phase: Phase::Single,
        session_key: Identity::plain("sess-ph"),
        ..RequestFacts::default()
    };
    let records = PoolRecords::new(&pair, &keyed_spec, &clock);
    let live = Live::at(keyed_spec.engine(), &clock, now, Some(&pair_loads), None);
    let picked = decide_pool(
        keyed_spec.engine(),
        &records,
        &pair,
        &live,
        &mut pin_facts,
        &Constraints::default(),
    );
    assert!(
        matches!(picked, Decision::Pick(ref p) if p.targets.first().map(|t| t.position) == Some(0)),
        "keyed/session has-room must reconcile 4000 placeholder to fit 5000 cap"
    );
}

#[test]
fn read_overlap_is_coherent_across_unsized_sends_post_window_sends_and_unaccounted_floor() {
    let row = RankCredit::default();
    row.record(100, SendSize::stated(2_000));
    row.record(150, SendSize::estimated(600));
    row.record(250, SendSize::stated(3_000));
    row.record(400, SendSize::stated(5_000));

    let mut caps = vec![(100, 1_500, true), (200, 2_000, true), (300, 2_500, false)];
    let (sent, est, matched, rem, ended) =
        row.read_overlap((100, Some(1_000)), &mut caps, Some((6, 1, 1_000)), None);
    assert_eq!(ended, 0);
    assert_eq!(sent.requests, 3);
    assert_eq!(sent.tokens, 8_000);
    assert_eq!(sent.unsized_requests, 1);
    assert_eq!(est, 600);
    assert_eq!(rem, 0);
    assert_eq!(matched, 3_500);

    let row2 = RankCredit::default();
    row2.record(150, SendSize::estimated(600));
    row2.record(400, SendSize::stated(5_000));
    let mut caps2 = vec![(200, 1_000, true)];
    let (sent2, est2, matched2, rem2, _) = row2.read_overlap((100, None), &mut caps2, None, None);
    assert_eq!(sent2.requests, 2);
    assert_eq!(sent2.tokens + est2, 5_600);
    assert_eq!(matched2, 600);
    assert_eq!(rem2, 0);
}
