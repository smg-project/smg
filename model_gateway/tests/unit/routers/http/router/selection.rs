use smg_worker::{
    dispatch::{DispatchGate, DrainState},
    registry::Generation,
    test_support::{fence_http, tracked_http_gate, BasicWorkerBuilder},
    worker::WorkerStatus,
};

use super::{
    holds::worker_of,
    tests::{streaming_router, streaming_router_with_registry},
    *,
};
use crate::{config::PolicyConfig, routers::common::placement::tests::placing};

fn ready(url: &str) -> BasicWorker {
    let worker = worker_of(url, "m");
    worker.set_status(WorkerStatus::Ready);
    worker
}

fn round_robin(workers: Vec<BasicWorker>, engine: bool) -> Router {
    let policies = if engine {
        placing("round_robin")
    } else {
        PolicyRegistry::new(PolicyConfig::RoundRobin)
    };
    streaming_router_with_registry(Arc::new(policies), 1024, workers)
}

pub(super) fn select(
    router: &Router,
    model: &str,
    inputs: PlacementInputs<'_>,
) -> HttpSelection<placement::Placed> {
    router
        .select_worker_for_model(
            placement::OwnPlacer(router.policy_registry.engine()),
            None,
            model,
            inputs,
            None,
            placement::Stated::nothing,
        )
        .expect("a ready worker")
}

fn bind(
    snapshot: &ModelWorkerSnapshot,
    worker: Arc<dyn Worker>,
) -> Result<HttpSelection<placement::Placed>, MissingHttpDispatch> {
    bind_placement(snapshot, placement::Placed::from(worker))
}

pub(super) fn gate<T>(selection: &HttpSelection<T>) -> &Arc<DispatchGate> {
    selection.tracked_gate().expect("a tracked registration")
}

#[test]
fn selection_binds_the_filtered_winner_in_the_original_pool() {
    for engine in [false, true] {
        let router = round_robin(vec![ready("http://a:8000"), ready("http://b:8000")], engine);
        let registry = &router.worker_registry;
        let snapshot = registry.get_routing_snapshot("m");
        let pool = snapshot.pool(RoutingPool::HttpRegular);
        let second = &pool[1];
        let accept = |worker: &dyn Worker| worker.url() == second.url();
        let inputs = PlacementInputs {
            candidate_filter: Some(&accept),
            ..Default::default()
        };
        let selected = select(&router, "m", inputs);
        let captured = gate(&selected);
        assert!(Arc::ptr_eq(selected.target().worker(), second));
        assert!(Arc::ptr_eq(
            captured,
            tracked_http_gate(snapshot.routing(), second)
        ));
        assert!(!Arc::ptr_eq(
            captured,
            tracked_http_gate(snapshot.routing(), &pool[0])
        ));

        let fleet = registry.global_generation();
        let unnamed = select(&router, UNKNOWN_MODEL_ID, inputs);
        assert!(Arc::ptr_eq(unnamed.target().worker(), second));
        assert!(Arc::ptr_eq(
            gate(&unnamed),
            tracked_http_gate(fleet.routing(), second)
        ));
        drop(unnamed);

        let id = registry.get_id_by_url(second.url()).unwrap();
        registry
            .transition_status(&id, WorkerStatus::Draining)
            .unwrap();
        assert!(
            selected.reserve().is_ok(),
            "ordinary draining does not fence a winner"
        );
        registry
            .transition_status(&id, WorkerStatus::Ready)
            .unwrap();
        assert!(registry.replace(&id, Arc::new(ready(second.url()))));
        assert!(
            selected.reserve().is_ok(),
            "replacement alone does not fence a winner"
        );
        let fresh = select(&router, "m", inputs);
        assert!(!Arc::ptr_eq(fresh.target().worker(), second));
        assert!(!Arc::ptr_eq(captured, gate(&fresh)));
        assert!(Arc::clone(gate(&fresh)).try_reserve().is_some());
    }
}

#[test]
fn selection_reregistration_inside_the_filter_cannot_rebind_the_winner() {
    for engine in [false, true] {
        let router = round_robin(vec![ready("http://a:8000")], engine);
        let registry = &router.worker_registry;
        let before = registry.get_routing_snapshot("m");
        let worker = &before.pool(RoutingPool::HttpRegular)[0];
        let original = tracked_http_gate(before.routing(), worker);
        // The placer has borrowed its candidates but has not yet returned the winner.
        let replace = std::sync::Once::new();
        let accept = |_: &dyn Worker| {
            replace.call_once(|| worker_drain::rejoin(registry, worker.url()));
            true
        };
        let selected = select(
            &router,
            "m",
            PlacementInputs {
                candidate_filter: Some(&accept),
                ..Default::default()
            },
        );
        let after = registry.get_routing_snapshot("m");
        let fresh = tracked_http_gate(after.routing(), worker);
        assert!(!Arc::ptr_eq(original, fresh));
        assert!(Arc::ptr_eq(selected.target().worker(), worker));
        assert!(Arc::ptr_eq(gate(&selected), original));
        assert!(Arc::clone(gate(&selected)).try_reserve().is_none());
        assert!(Arc::clone(fresh).try_reserve().is_some());
    }
}

#[test]
fn selection_neither_pins_the_generation_nor_reserves_a_send() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![ready("http://a:8000")]);
    let registry = &router.worker_registry;
    let generation = Arc::downgrade(&registry.get_routing_snapshot("m"));
    let selected = select(&router, "m", PlacementInputs::default());
    let worker = selected.target().worker();
    fence_http(registry, worker.url());
    registry.remove_by_url(worker.url()).unwrap();
    assert!(generation.upgrade().is_none());
    assert_eq!(gate(&selected).state(), DrainState::Drained);
}

#[test]
fn selection_refuses_foreign_objects_and_unpublished_bindings() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![ready("http://a:8000")]);
    let snapshot = router.worker_registry.get_routing_snapshot("m");
    let worker = &snapshot.pool(RoutingPool::HttpRegular)[0];
    let foreign: Arc<dyn Worker> = Arc::new(ready(worker.url()));
    assert!(matches!(bind(&snapshot, foreign), Err(MissingHttpDispatch)));
    let unpublished = ModelWorkerSnapshot::of(Arc::from([Arc::clone(worker)]));
    let selected = bind(&unpublished, Arc::clone(worker));
    assert!(matches!(selected, Err(MissingHttpDispatch)));
    let refusal = router
        .selected_or_refusal(
            "Router::route_typed_request",
            "m",
            "m",
            None,
            selected.map_err(HttpSelectionError::Missing),
        )
        .unwrap_err();
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&refusal),
        "no_available_workers"
    );
    assert_eq!(
        placement::refusal_reason(&refusal),
        Some("Selected HTTP worker has no dispatch binding")
    );
    assert!(refusal.extensions().get::<ReportedRefusal>().is_some());
    assert!(refusal.headers().contains_key(http::header::RETRY_AFTER));
    assert!(!is_retryable_response(&refusal));
}

fn external() -> BasicWorker {
    let worker = BasicWorkerBuilder::new("http://external:8000")
        .runtime_type(RuntimeType::External)
        .build();
    worker.set_status(WorkerStatus::Ready);
    worker
}

fn decode() -> BasicWorker {
    BasicWorkerBuilder::new("http://decode:8000")
        .worker_type(WorkerType::Decode)
        .build()
}

#[test]
fn selection_cancel_distinguishes_external_exemption_from_decode() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![decode(), external()]);
    let selected = select(&router, UNKNOWN_MODEL_ID, PlacementInputs::default());
    assert!(matches!(selected.reserve(), Ok(None)));
    let fleet = router.worker_registry.global_generation();
    let targets = cancellation_targets(&fleet, None).unwrap();
    let [CancelTarget::Regular(regular), CancelTarget::Decode(decode)] = targets.as_slice() else {
        panic!("expected the external regular worker followed by decode");
    };
    assert!(matches!(regular.reserve(), Ok(None)));
    assert!(Arc::ptr_eq(decode, &fleet.pool(RoutingPool::HttpDecode)[0]));
}

#[test]
fn selection_cancel_skips_unbound_workers_without_losing_decode() {
    let regular: Arc<dyn Worker> = Arc::new(ready("http://a:8000"));
    let fleet = ModelWorkerSnapshot::of(Arc::from([Arc::clone(&regular)]));
    assert!(matches!(regular_at(&fleet, 0), Err(MissingHttpDispatch)));
    assert!(matches!(
        cancellation_targets(&fleet, None),
        Err(MissingHttpDispatch)
    ));

    let decode: Arc<dyn Worker> = Arc::new(decode());
    let mixed = ModelWorkerSnapshot::of(Arc::from([regular, Arc::clone(&decode)]));
    let targets = cancellation_targets(&mixed, None).unwrap();
    assert!(matches!(
        targets.as_slice(),
        [CancelTarget::Decode(worker)] if Arc::ptr_eq(worker, &decode)
    ));
}
