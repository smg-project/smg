use std::cell::Cell;

use axum::http::StatusCode;
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_worker::identity::basic::{ConnectionMode, WorkerType};

use super::*;
use crate::routers::{
    common::retry::{is_retryable_response, is_retryable_status},
    error::extract_error_code_from_response,
    grpc::backend_client::BasicWorkerBuilder,
};

thread_local! {
    static SELECTION_OVERLOADED_SCAN_STEPS: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn note_selection_scan_step() {
    SELECTION_OVERLOADED_SCAN_STEPS.with(|steps| steps.set(steps.get() + 1));
}

pub(crate) fn take_selection_overloaded_scan_steps() -> usize {
    SELECTION_OVERLOADED_SCAN_STEPS.with(|steps| steps.replace(0))
}

fn worker(url: &str, model_id: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model_id))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

#[test]
fn unready_unvetoed_worker_does_not_block_the_ready_pool_verdict() {
    let dead = worker("http://127.0.0.1:9850", "m");
    let a = worker("http://127.0.0.1:9851", "m");
    let b = worker("http://127.0.0.1:9852", "m");
    let c = worker("http://127.0.0.1:9853", "m");
    dead.set_status(openai_protocol::worker::WorkerStatus::NotReady);
    assert!(!dead.is_overloaded());
    assert!(dead.stall_reason().is_none());
    for w in [&a, &b, &c] {
        w.set_overloaded(true);
        w.increment_load();
    }
    a.increment_load();
    c.increment_load();
    let pool = vec![dead, Arc::clone(&a), Arc::clone(&b), c];
    assert!(all_vetoed(&pool));
    assert!(all_overloaded(&pool));
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false)
        .expect("the least-loaded healthy overloaded worker is still routable");
    assert!(Arc::ptr_eq(&picked, &b));
    let shed = shed_if_all_overloaded(&pool, "m", true).expect("explicit overload shed");
    assert_eq!(shed.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&shed),
        "worker_overload_protection_shed"
    );
    assert!(fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, true).is_none());

    a.set_overloaded(false);
    assert!(!all_vetoed(&pool));
    assert!(!all_overloaded(&pool));
    assert!(fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none());
    assert!(shed_if_all_overloaded(&pool, "m", true).is_none());
}

#[test]
fn an_unready_pool_is_neither_a_fallback_nor_an_overload_shed() {
    let a = worker("http://127.0.0.1:9861", "m");
    let b = worker("http://127.0.0.1:9862", "m");
    let pool = vec![a, b];
    for w in &pool {
        w.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        w.set_overloaded(true);
    }
    assert!(!all_vetoed(&pool));
    assert!(!all_overloaded(&pool));
    assert!(fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none());
    assert!(shed_if_all_overloaded(&pool, "m", true).is_none());
}

#[test]
fn fallback_respects_open_and_half_open_circuit_execution() {
    use smg_worker::health::circuit_breaker::{CircuitBreakerConfig, CircuitState};

    let w: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9871")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: std::time::Duration::from_secs(3600),
                ..Default::default()
            })
            .build(),
    );
    w.set_overloaded(true);
    w.record_circuit_breaker_outcome(false);
    let pool = vec![Arc::clone(&w)];
    assert_eq!(w.circuit_breaker_state(), CircuitState::Open);
    assert!(!all_vetoed(&pool));
    assert!(!all_overloaded(&pool));
    assert!(fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none());
    assert!(shed_if_all_overloaded(&pool, "m", true).is_none());

    assert!(w.readmit_circuit_breaker());
    assert_eq!(w.circuit_breaker_state(), CircuitState::HalfOpen);
    assert!(w.circuit_breaker_can_execute());
    assert!(all_vetoed(&pool));
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false)
        .expect("half-open uses the existing circuit execution permission");
    assert!(Arc::ptr_eq(&picked, &w));
    assert_eq!(w.circuit_breaker_state(), CircuitState::HalfOpen);
    assert!(fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, true).is_none());
    assert!(shed_if_all_overloaded(&pool, "m", true).is_some());
    w.record_circuit_breaker_outcome(false);
    assert_eq!(w.circuit_breaker_state(), CircuitState::Open);
    assert!(fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none());
}

#[test]
fn all_overloaded_sheds_with_distinct_503_code() {
    let a = worker("http://127.0.0.1:9801", "m");
    let b = worker("http://127.0.0.1:9802", "m");
    let pool = vec![Arc::clone(&a), Arc::clone(&b)];

    a.set_overloaded(true);
    assert!(
        shed_if_all_overloaded(&pool, "m", true).is_none(),
        "one eligible worker left is not a shed"
    );

    b.set_overloaded(true);
    assert!(
        shed_if_all_overloaded(&pool, "m", false).is_none(),
        "without shedding an all-overloaded pool is steered, not refused"
    );
    let response = shed_if_all_overloaded(&pool, "m", true).expect("shed");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "worker_overload_protection_shed"
    );
    assert_eq!(
        response
            .headers()
            .get(error::HEADER_X_SMG_ERROR_CODE)
            .expect("gateway error code header"),
        "worker_overload_protection_shed"
    );
}

/// A shed must be terminal for the retry layer, or "shed immediately"
/// becomes six pipeline runs and ~400 ms of backoff per request.
#[test]
fn shed_responses_are_not_retried() {
    let a = worker("http://127.0.0.1:9811", "m");
    a.set_overloaded(true);

    let selection = shed_if_all_overloaded(std::slice::from_ref(&a), "m", true).expect("shed");
    assert!(
        is_retryable_status(selection.status()),
        "the status stays the retryable 503 clients already understand"
    );
    assert!(
        !is_retryable_response(&selection),
        "but the retry layer must decline it"
    );

    let dispatch = shed_if_worker_overloaded(a.as_ref(), "m", true).expect("shed");
    assert!(!is_retryable_response(&dispatch));
}

#[test]
fn shed_responses_carry_retry_after() {
    let a = worker("http://127.0.0.1:9821", "m");
    a.set_overloaded(true);

    let selection = shed_if_all_overloaded(std::slice::from_ref(&a), "m", true).expect("shed");
    let dispatch = shed_if_worker_overloaded(a.as_ref(), "m", true).expect("shed");
    for response in [&selection, &dispatch] {
        let value = response
            .headers()
            .get(RETRY_AFTER)
            .expect("Retry-After present")
            .to_str()
            .expect("ascii");
        assert!(
            value.parse::<u64>().is_ok_and(|secs| secs >= 1),
            "Retry-After must be whole seconds >= 1, got {value}"
        );
        assert!(!is_retryable_response(response));
    }
}

#[test]
fn empty_pool_is_not_a_shed() {
    assert!(shed_if_all_overloaded(&[], "nobody", true).is_none());
    assert!(fallback_if_all_vetoed(&[], "nobody", STAGE_SELECTION, false).is_none());
    assert!(!all_overloaded(&[]));
}

#[test]
fn equally_loaded_workers_share_the_fallback_and_a_lighter_one_wins() {
    use rand::{rngs::StdRng, SeedableRng};
    let pool: Vec<Arc<dyn Worker>> = (0..128)
        .map(|i| worker(&format!("http://127.0.0.1:{}", 20000 + i), "m"))
        .collect();
    let mut rng = StdRng::seed_from_u64(7);
    let mut hits = vec![0usize; pool.len()];
    for _ in 0..1000 {
        let picked = least_loaded_uniform(pool.iter(), &mut rng).expect("a worker");
        hits[pool.iter().position(|w| Arc::ptr_eq(w, picked)).unwrap()] += 1;
    }
    assert!(hits.iter().all(|&h| h >= 1), "{hits:?}");
    assert!(*hits.iter().max().unwrap() <= 24, "{hits:?}");
    for (i, w) in pool.iter().enumerate() {
        if i != 5 {
            w.increment_load();
        }
    }
    for _ in 0..100 {
        let picked = least_loaded_uniform(pool.iter(), &mut rng).expect("a worker");
        assert!(Arc::ptr_eq(picked, &pool[5]));
    }
}

#[test]
fn all_overloaded_falls_back_to_the_least_loaded_routable_worker() {
    let a = worker("http://127.0.0.1:9831", "m");
    let b = worker("http://127.0.0.1:9832", "m");
    let c = worker("http://127.0.0.1:9833", "m");
    let pool = vec![Arc::clone(&a), Arc::clone(&b), Arc::clone(&c)];
    for _ in 0..3 {
        a.increment_load();
    }
    b.increment_load();

    a.set_overloaded(true);
    b.set_overloaded(true);
    assert!(
        fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none(),
        "an eligible worker left means selection handles it"
    );

    c.set_overloaded(true);
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).expect("fallback");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9833",
        "the least-loaded wins"
    );

    c.set_status(openai_protocol::worker::WorkerStatus::NotReady);
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).expect("fallback");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9832",
        "an unhealthy worker is not routable even as the fallback"
    );

    a.set_status(openai_protocol::worker::WorkerStatus::NotReady);
    b.set_status(openai_protocol::worker::WorkerStatus::NotReady);
    assert!(
        fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none(),
        "nothing routable: the caller's unavailable answer stands"
    );
}

#[test]
fn all_stalled_falls_back_to_the_least_loaded_ready_worker() {
    use smg_worker::identity::basic::StallReason;

    let a = worker("http://127.0.0.1:9841", "m");
    let b = worker("http://127.0.0.1:9842", "m");
    let pool = vec![Arc::clone(&a), Arc::clone(&b)];
    for _ in 0..2 {
        a.increment_load();
    }

    assert!(a.set_stall(Some(StallReason::Wedged)));
    assert!(
        fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none(),
        "a worker free of both vetoes means selection handles it"
    );

    assert!(b.set_stall(Some(StallReason::Unreachable)));
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).expect("fallback");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9842",
        "the least-loaded of the vetoed is taken"
    );
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, true).expect("under shedding");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9842",
        "a liveness veto steers under shedding too"
    );

    assert!(b.set_stall(None));
    b.set_overloaded(true);
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).expect("fallback");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9842",
        "overload alone outranks a liveness veto"
    );
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, true).expect("under shedding");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9841",
        "under shedding the overloaded worker is never taken"
    );

    a.set_overloaded(true);
    assert!(
        fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, true).is_none(),
        "all overloaded under shedding: the caller sheds"
    );

    b.set_status(openai_protocol::worker::WorkerStatus::NotReady);
    a.set_overloaded(false);
    let picked = fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).expect("fallback");
    assert_eq!(
        picked.url(),
        "http://127.0.0.1:9841",
        "an unhealthy worker is never the fallback; the stalled ready one is"
    );

    a.set_status(openai_protocol::worker::WorkerStatus::NotReady);
    assert!(
        fallback_if_all_vetoed(&pool, "m", STAGE_SELECTION, false).is_none(),
        "nothing ready: the caller's unavailable answer stands"
    );
}

#[test]
fn dispatch_recheck_sheds_only_for_a_flagged_worker() {
    let w = worker("http://127.0.0.1:9803", "m");
    assert!(shed_if_worker_overloaded(w.as_ref(), "m", true).is_none());

    w.set_overloaded(true);
    let response = shed_if_worker_overloaded(w.as_ref(), "m", true).expect("shed");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "worker_overload_protection_shed"
    );
    assert_eq!(
        response
            .headers()
            .get(error::HEADER_X_SMG_ERROR_CODE)
            .expect("gateway error code header"),
        "worker_overload_protection_shed"
    );
}

#[test]
fn evaluate_veto_miss_returns_all_outcomes() {
    use smg_worker::identity::basic::StallReason;

    for read in [VetoRead::Published, VetoRead::Live] {
        assert!(matches!(
            evaluate_veto_miss(&[], "m", STAGE_SELECTION, true, false, false, read),
            VetoOutcome::Unavailable
        ));

        let a = worker("http://127.0.0.1:9901", "m");
        let b = worker("http://127.0.0.1:9902", "m");
        a.increment_load();
        let pool = vec![Arc::clone(&a), Arc::clone(&b)];

        match evaluate_veto_miss(&pool, "m", STAGE_SELECTION, true, false, false, read) {
            VetoOutcome::AvailableNow(workers, any_unvetoed) => {
                assert!(workers.is_empty());
                assert!(any_unvetoed);
            }
            other => panic!("expected uncollected AvailableNow, got {other:?}"),
        }
        match evaluate_veto_miss(&pool, "m", STAGE_SELECTION, true, false, true, read) {
            VetoOutcome::AvailableNow(workers, any_unvetoed) => {
                assert_eq!(workers.len(), 2);
                assert!(Arc::ptr_eq(&workers[0], &a));
                assert!(Arc::ptr_eq(&workers[1], &b));
                assert!(any_unvetoed);
            }
            other => panic!("expected collected AvailableNow([a, b]), got {other:?}"),
        }

        a.set_overloaded(true);
        b.set_overloaded(true);
        assert!(matches!(
            evaluate_veto_miss(&pool, "m", STAGE_SELECTION, true, false, false, read),
            VetoOutcome::AllOverloaded
        ));
        match evaluate_veto_miss(&pool, "m", STAGE_SELECTION, false, false, false, read) {
            VetoOutcome::Steered(w) => assert!(Arc::ptr_eq(&w, &b)),
            other => panic!("expected Steered(b), got {other:?}"),
        }
        match evaluate_veto_miss(&pool, "m", STAGE_SELECTION, false, true, true, read) {
            VetoOutcome::AvailableNow(workers, any_unvetoed) => {
                assert_eq!(workers.len(), 2);
                assert!(Arc::ptr_eq(&workers[0], &a));
                assert!(Arc::ptr_eq(&workers[1], &b));
                assert!(!any_unvetoed);
            }
            other => panic!("expected overload-lifted AvailableNow([a, b]), got {other:?}"),
        }

        a.set_overloaded(false);
        assert!(a.set_stall(Some(StallReason::Wedged)));
        match evaluate_veto_miss(&pool, "m", STAGE_SELECTION, true, false, false, read) {
            VetoOutcome::Steered(w) => assert!(Arc::ptr_eq(&w, &a)),
            other => panic!("expected Steered(a) stalled worker under shedding, got {other:?}"),
        }

        a.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        b.set_status(openai_protocol::worker::WorkerStatus::NotReady);
        assert!(matches!(
            evaluate_veto_miss(&pool, "m", STAGE_SELECTION, true, false, false, read),
            VetoOutcome::Unavailable
        ));
    }
}

#[test]
fn refusal_verdict_reads_summary_without_scanning_workers() {
    use openai_protocol::worker::WorkerStatus;
    use smg_worker::registry::RoutingPool;

    use crate::routers::common::{
        placement::{single_failure, PlacementFailure, SingleMiss},
        snapshot::WorkerRegistry,
    };

    let registry = WorkerRegistry::new();
    let workers: Vec<Arc<dyn Worker>> = (0..64)
        .map(|i| worker(&format!("http://127.0.0.1:{}", 19000 + i), "m"))
        .collect();
    for w in &workers {
        w.set_overloaded(true);
        registry.register(Arc::clone(w)).expect("register");
    }
    registry.set_overload_shed(true);

    let _ = take_selection_overloaded_scan_steps();
    for _ in 0..10 {
        assert!(matches!(
            single_failure(
                &registry,
                "m",
                RoutingPool::HttpRegular,
                None,
                SingleMiss::UNSAID,
            ),
            PlacementFailure::AllOverloaded(_)
        ));
    }
    assert_eq!(
        take_selection_overloaded_scan_steps(),
        0,
        "all-overloaded refusal verdict must not scan the 64-worker pool"
    );

    for w in &workers {
        w.set_status(WorkerStatus::NotReady);
    }
    for _ in 0..10 {
        assert!(matches!(
            single_failure(
                &registry,
                "m",
                RoutingPool::HttpRegular,
                None,
                SingleMiss::UNSAID,
            ),
            PlacementFailure::Unavailable
        ));
    }
    assert_eq!(
        take_selection_overloaded_scan_steps(),
        0,
        "all-unready refusal verdict must not scan the 64-worker pool"
    );
}

#[test]
fn refusal_verdict_tracks_membership_swaps_wire_pins_and_pair_summaries_without_scanning() {
    use std::time::Duration;

    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::{
        document::{AppliedSpec, OverloadSpec, PolicySpec},
        engine::{InProcess, PairSide},
    };
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig, identity::basic::RuntimeType,
        pd::pairing::PdPairingMode, registry::RoutingPool,
    };

    use crate::{
        config::PolicyConfig,
        policies::{PolicyRegistry, WorkerRole},
        routers::common::{
            pair_index::PdWire,
            placement::{
                miss_failure, select_pair, single_failure, PipelinePin, PlacementFailure,
                PlacementInputs, SingleMiss, Stated, WireConstraint,
            },
            snapshot::{WorkerRegistry, WorkerRegistryExt},
        },
    };

    // Membership updates and generation swaps preserve O(1) parity without locking summaries.
    let registry = WorkerRegistry::new();
    let workers: Vec<Arc<dyn Worker>> = (0..16)
        .map(|i| worker(&format!("http://127.0.0.1:{}", 19200 + i), "m"))
        .collect();
    for w in &workers {
        w.set_overloaded(true);
        registry.register(Arc::clone(w)).expect("register");
    }
    registry.set_overload_shed(true);
    let _ = take_selection_overloaded_scan_steps();

    let runtimes: Vec<_> = workers
        .iter()
        .map(|w| w.runtime_state().expect("basic worker runtime"))
        .collect();
    {
        let _guards: Vec<_> = runtimes
            .iter()
            .map(|rt| rt.lock_routing_summaries_for_test())
            .collect();
        assert!(matches!(
            single_failure(
                &registry,
                "m",
                RoutingPool::HttpRegular,
                None,
                SingleMiss::UNSAID,
            ),
            PlacementFailure::AllOverloaded(_)
        ));
    }
    assert_eq!(take_selection_overloaded_scan_steps(), 0);

    let fresh = worker("http://127.0.0.1:19299", "m");
    let fresh_id = registry
        .register(Arc::clone(&fresh))
        .expect("register fresh");
    assert!(matches!(
        single_failure(
            &registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::Unavailable
    ));
    assert!(matches!(
        single_failure(
            &registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::Shed("not-overloaded"),
        ),
        PlacementFailure::AllOverloaded(_)
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);

    registry.remove(&fresh_id).expect("remove fresh");
    assert!(matches!(
        single_failure(
            &registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::AllOverloaded(_)
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);

    // Mixed-wire gRPC pool: wire-pinned refusal reads its own wire summary in O(1).
    let grpc_reg = WorkerRegistry::new();
    grpc_reg.set_overload_shed(true);
    let grpc = |url: &str, runtime: RuntimeType, wtype: WorkerType| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("g"))
                .worker_type(wtype)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(runtime)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    };
    for i in 0..8 {
        let s = grpc(
            &format!("grpc://127.0.0.1:{}", 19300 + i),
            RuntimeType::Sglang,
            WorkerType::Regular,
        );
        s.set_overloaded(true);
        grpc_reg.register(s).expect("register sglang");
        let v = grpc(
            &format!("grpc://127.0.0.1:{}", 19400 + i),
            RuntimeType::Vllm,
            WorkerType::Regular,
        );
        grpc_reg.register(v).expect("register vllm");
    }
    let wire = |runtime| {
        Some(WireConstraint {
            runtime,
            connection: ConnectionMode::Grpc,
            requires_media_refs: false,
            pipeline: PipelinePin::Any,
            hints: false,
            detail: false,
        })
    };
    let _ = take_selection_overloaded_scan_steps();
    assert!(matches!(
        single_failure(
            &grpc_reg,
            "g",
            RoutingPool::GrpcPipelineRegular,
            wire(RuntimeType::Sglang),
            SingleMiss::UNSAID,
        ),
        PlacementFailure::AllOverloaded(_)
    ));
    assert!(matches!(
        single_failure(
            &grpc_reg,
            "g",
            RoutingPool::GrpcPipelineRegular,
            wire(RuntimeType::Vllm),
            SingleMiss::UNSAID,
        ),
        PlacementFailure::Unavailable
    ));
    assert!(matches!(
        single_failure(
            &grpc_reg,
            "g",
            RoutingPool::GrpcPipelineRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::Unavailable
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);

    // PD pair summaries answer prefill/decode refusals and availability in O(1) via pair_unplaced.
    let pd_reg = WorkerRegistry::new();
    pd_reg.set_overload_shed(true);
    let mut pd_prefills = Vec::new();
    for i in 0..4 {
        let p = grpc(
            &format!("grpc://127.0.0.1:{}", 19500 + i),
            RuntimeType::Sglang,
            WorkerType::Prefill,
        );
        p.set_overloaded(true);
        pd_reg.register(Arc::clone(&p)).expect("register prefill");
        pd_prefills.push(p);
        let d = grpc(
            &format!("grpc://127.0.0.1:{}", 19600 + i),
            RuntimeType::Sglang,
            WorkerType::Decode,
        );
        pd_reg.register(d).expect("register decode");
    }
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let mut sheds = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut overload = OverloadSpec::default();
    overload.shed_when_all_vetoed = true;
    sheds.bindings[0].overload = Some(overload);
    policies.set_engine(Box::leak(Box::new(InProcess::new(
        AppliedSpec::validate(&sheds).expect("valid pair spec"),
    ))));
    let snap = pd_reg.get_routing_snapshot("g");
    let pairs = snap.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
    let _ = take_selection_overloaded_scan_steps();
    assert!(!any_available_with(
        &pairs.prefill,
        pairs.side_summary(PairSide::Prefill)
    ));
    assert!(any_available_with(
        &pairs.decode_pool,
        pairs.side_summary(PairSide::Decode)
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);

    // Production PD refusal (`select_pair` -> `pair_unplaced`) avoids availability, partner, and overload scans.
    let failure = select_pair(
        &pd_reg,
        &policies,
        "g",
        &pairs,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    )
    .err()
    .expect("all-overloaded prefills must refuse pair");
    assert_eq!(failure.role, WorkerRole::Prefill);
    assert!(matches!(
        failure.verdict,
        PlacementFailure::AllOverloaded(_)
    ));
    assert_eq!(
        take_selection_overloaded_scan_steps(),
        0,
        "production PD refusal must not scan availability, partners, or overload"
    );

    // Availability fallback and partner fallback walks are counted by the scan counter.
    assert!(!any_available_with(&pairs.prefill, None));
    assert!(take_selection_overloaded_scan_steps() > 0);
    // An open-breaker prefill leaves the summaries undecided, so the availability and partner walks run.
    let no_shed_reg = WorkerRegistry::new();
    let p_open: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:19650")
            .model(ModelCard::new("g"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::from_secs(3600),
                ..Default::default()
            })
            .build(),
    );
    p_open.set_status(WorkerStatus::Ready);
    p_open.record_circuit_breaker_outcome(false);
    no_shed_reg.register(p_open).expect("register open prefill");
    let d_ok = grpc(
        "grpc://127.0.0.1:19651",
        RuntimeType::Sglang,
        WorkerType::Decode,
    );
    no_shed_reg.register(d_ok).expect("register decode");
    let open_snap = no_shed_reg.get_routing_snapshot("g");
    let open_pairs = open_snap.pd_pairs(PdWire::Grpc, PdPairingMode::Off);
    let _ = take_selection_overloaded_scan_steps();
    let open_fail = select_pair(
        &no_shed_reg,
        &policies,
        "g",
        &open_pairs,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    )
    .err()
    .expect("open prefill refuses pair");
    assert_eq!(open_fail.role, WorkerRole::Prefill);
    assert!(matches!(
        open_fail.verdict,
        PlacementFailure::Unavailable | PlacementFailure::ShedUnder(_)
    ));
    assert!(
        take_selection_overloaded_scan_steps() > 0,
        "open-breaker fallback must count availability/partner scan steps"
    );

    // Direct helper checks also stay zero-scan.
    for p in &pd_prefills {
        p.set_status(WorkerStatus::NotReady);
    }
    let _ = take_selection_overloaded_scan_steps();
    let unready_fail = select_pair(
        &pd_reg,
        &policies,
        "g",
        &pairs,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    )
    .err()
    .expect("all-unready prefills must refuse pair");
    assert_eq!(unready_fail.role, WorkerRole::Prefill);
    assert!(matches!(
        unready_fail.verdict,
        PlacementFailure::Unavailable | PlacementFailure::ShedUnder(_)
    ));
    assert!(matches!(
        miss_failure(
            SingleMiss::UNSAID,
            &pairs.decode_pool,
            pairs.side_summary(PairSide::Decode),
            "g",
            true,
        ),
        PlacementFailure::Unavailable
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);

    // Expired open breaker falls back once to half-open, then stays O(1).
    let exp_reg = WorkerRegistry::new();
    exp_reg.set_overload_shed(true);
    let exp: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:19700")
            .model(ModelCard::new("e"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                timeout_duration: Duration::ZERO,
                ..Default::default()
            })
            .build(),
    );
    exp.set_status(WorkerStatus::Ready);
    exp.set_overloaded(true);
    exp.record_circuit_breaker_outcome(false);
    exp_reg.register(Arc::clone(&exp)).expect("register exp");
    let _ = take_selection_overloaded_scan_steps();
    assert!(matches!(
        single_failure(
            &exp_reg,
            "e",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::AllOverloaded(_)
    ));
    assert!(take_selection_overloaded_scan_steps() > 0);
    assert!(matches!(
        single_failure(
            &exp_reg,
            "e",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::AllOverloaded(_)
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);
}

#[test]
fn paused_not_ready_transition_does_not_report_stale_overload() {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{registry::RoutingPool, runtime::PoolRoutingSummary};

    use crate::routers::common::{
        placement::{single_failure, PlacementFailure, SingleMiss},
        snapshot::WorkerRegistry,
    };

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let w = worker("http://127.0.0.1:19801", "m");
    w.set_overloaded(true);
    registry.register(Arc::clone(&w)).expect("register");
    assert!(matches!(
        single_failure(
            &registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::AllOverloaded(_)
    ));

    let rt = w.runtime_state().expect("basic worker runtime");
    let publish_guard = rt.publish_lock();
    let w_bg = Arc::clone(&w);
    let handle = thread::spawn(move || {
        w_bg.set_status(WorkerStatus::NotReady);
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    while w.status() != WorkerStatus::NotReady {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for status store before publish_lock"
        );
        thread::yield_now();
    }
    assert!(!w.routing_state().healthy);

    let fresh_during_pause = PoolRoutingSummary::from_workers(&[Arc::clone(&w)]).expect("summary");
    let verdict = single_failure(
        &registry,
        "m",
        RoutingPool::HttpRegular,
        None,
        SingleMiss::UNSAID,
    );
    let fresh_snap = fresh_during_pause.try_snapshot();
    drop(publish_guard);
    handle.join().expect("status transition finished");

    assert!(
        matches!(verdict, PlacementFailure::Unavailable),
        "unnamed miss after NotReady store must not report stale overload"
    );
    assert!(
        fresh_snap.is_none(),
        "summary attached mid-transition must stay invalid until publication completes"
    );

    let _ = take_selection_overloaded_scan_steps();
    assert!(matches!(
        single_failure(
            &registry,
            "m",
            RoutingPool::HttpRegular,
            None,
            SingleMiss::UNSAID,
        ),
        PlacementFailure::Unavailable
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);
}

#[test]
fn retained_candidates_do_not_use_replacement_workers_circuit_breaker() {
    use std::time::Duration;

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{health::circuit_breaker::CircuitBreakerConfig, registry::RoutingPool};

    use crate::routers::common::{
        placement::{miss_failure, Candidates, PlacementFailure, SingleMiss},
        snapshot::{WorkerRegistry, WorkerRegistryExt},
    };

    let make = |url: &str, failure_threshold: u32| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    timeout_duration: Duration::from_secs(3600),
                    ..Default::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let registry = WorkerRegistry::new();
    registry.set_overload_shed(true);
    let overloaded = make("http://127.0.0.1:19810", 1);
    assert!(overloaded.set_overloaded(true));
    let peer = make("http://127.0.0.1:19811", 1);
    peer.record_circuit_breaker_outcome(false);
    registry.register(Arc::clone(&overloaded)).expect("reg 1");
    registry.register(Arc::clone(&peer)).expect("reg 2");

    let retained_snap = registry.get_routing_snapshot("m");
    let retained = Candidates::of(&retained_snap, RoutingPool::HttpRegular, None);

    // Replace peer with a differently configured closed circuit breaker.
    let replacement = make("http://127.0.0.1:19811", 2);
    registry.register_or_replace(Arc::clone(&replacement));

    assert!(
        matches!(
            miss_failure(
                SingleMiss::UNSAID,
                retained.as_slice(),
                retained.summary(),
                "m",
                true,
            ),
            PlacementFailure::AllOverloaded(_)
        ),
        "retained candidates must still exclude the old peer's open circuit breaker"
    );

    let current_snap = registry.get_routing_snapshot("m");
    let current = Candidates::of(&current_snap, RoutingPool::HttpRegular, None);
    let _ = take_selection_overloaded_scan_steps();
    assert!(matches!(
        miss_failure(
            SingleMiss::UNSAID,
            current.as_slice(),
            current.summary(),
            "m",
            true,
        ),
        PlacementFailure::Unavailable
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);
}

#[test]
fn concurrent_registration_during_breaker_replacement_does_not_suppress_overload() {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig, registry::RoutingPool,
        runtime::PoolRoutingSummary,
    };

    use crate::routers::common::{
        placement::{miss_failure, Candidates, PlacementFailure, SingleMiss},
        snapshot::{WorkerRegistry, WorkerRegistryExt},
    };

    let make = |url: &str, model: &str, failure_threshold: u32| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold,
                    timeout_duration: Duration::from_secs(3600),
                    ..Default::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let registry = Arc::new(WorkerRegistry::new());
    registry.set_overload_shed(true);
    let overloaded = make("http://127.0.0.1:19820", "m", 1);
    assert!(overloaded.set_overloaded(true));
    let peer = make("http://127.0.0.1:19821", "m", 1);
    peer.record_circuit_breaker_outcome(false);
    registry.register(Arc::clone(&overloaded)).expect("reg 1");
    registry.register(Arc::clone(&peer)).expect("reg 2");

    let before_snap = registry.get_routing_snapshot("m");
    let before = Candidates::of(&before_snap, RoutingPool::HttpRegular, None);
    let before_summary = before.summary().expect("initial summary");
    assert!(before_summary.try_snapshot().is_some());

    // Pause replacement after `invalidate_routing_summaries` and before `publish_state`/retirement.
    let rt = peer.runtime_state().expect("basic worker runtime");
    let publish_guard = rt.publish_lock();
    let replacement = make("http://127.0.0.1:19821", "m", 2);
    let reg_bg = Arc::clone(&registry);
    let rep_bg = Arc::clone(&replacement);
    let handle = thread::spawn(move || {
        reg_bg.register_or_replace(rep_bg);
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    while rt.live_routing_summary_count() != 0 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for replacement to invalidate existing summaries"
        );
        thread::yield_now();
    }
    assert!(before_summary.try_snapshot().is_none());

    // Concurrent registration on the same model rebuilds its snapshot while `peer` is still indexed.
    let extra = make("http://127.0.0.1:19822", "m", 1);
    extra.set_status(WorkerStatus::NotReady);
    registry
        .register(extra)
        .expect("concurrent same-model registration");
    let mid_snap = registry.get_routing_snapshot("m");
    let mid = Candidates::of(&mid_snap, RoutingPool::HttpRegular, None);
    assert_eq!(mid.as_slice().len(), 3);

    drop(publish_guard);
    handle.join().expect("replacement finished");

    assert!(
        mid.summary()
            .and_then(PoolRoutingSummary::try_snapshot)
            .is_none(),
        "concurrent registration must not attach a valid summary to the replaced peer"
    );
    assert!(
        matches!(
            miss_failure(SingleMiss::UNSAID, mid.as_slice(), mid.summary(), "m", true),
            PlacementFailure::AllOverloaded(_)
        ),
        "retained candidates from concurrent registration must still report AllOverloaded"
    );

    let current_snap = registry.get_routing_snapshot("m");
    let current = Candidates::of(&current_snap, RoutingPool::HttpRegular, None);
    let _ = take_selection_overloaded_scan_steps();
    assert!(matches!(
        miss_failure(
            SingleMiss::UNSAID,
            current.as_slice(),
            current.summary(),
            "m",
            true,
        ),
        PlacementFailure::Unavailable
    ));
    assert_eq!(take_selection_overloaded_scan_steps(), 0);
}

#[tokio::test]
async fn a_transport_cooldown_reads_as_a_liveness_doubt() {
    use smg_worker::health::liveness::on_request_transport_failure;

    let steered = |pool: &[Arc<dyn Worker>], read| match evaluate_veto_miss(
        pool,
        "m",
        STAGE_SELECTION,
        false,
        false,
        false,
        read,
    ) {
        VetoOutcome::Steered(worker) => worker.url().to_owned(),
        other => panic!("{other:?}"),
    };
    let failed = worker("http://127.0.0.1:9891", "m");
    on_request_transport_failure(&failed, "connection lost");
    let sole = [Arc::clone(&failed)];
    for read in [VetoRead::Published, VetoRead::Live] {
        assert_eq!(
            steered(&sole, read),
            failed.url(),
            "a sole worker still takes it"
        );
    }

    let busy = worker("http://127.0.0.1:9892", "m");
    busy.increment_load();
    for worker in [&failed, &busy] {
        worker.set_overloaded(true);
    }
    let both = [failed, Arc::clone(&busy)];
    for read in [VetoRead::Published, VetoRead::Live] {
        assert_eq!(steered(&both, read), busy.url(), "overload is lifted first");
    }
}
