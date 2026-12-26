use smg_grand_central::document::{AppliedSpec, PolicySpec};
use smg_worker::{
    http_dispatch::{HttpDispatchGate, HttpDrainState},
    registry::Generation,
    test_support::{tracked_http_gate, BasicWorkerBuilder},
    worker::WorkerStatus,
};

use super::{holds::worker_of, tests::streaming_router, *};
use crate::{
    config::PolicyConfig,
    routers::common::placement::{hold::until, tests::engine_on},
};

fn ready(url: &str) -> BasicWorker {
    let worker = worker_of(url, "m");
    worker.set_status(WorkerStatus::Ready);
    worker
}

fn round_robin(workers: Vec<BasicWorker>, engine: bool) -> Router {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, workers);
    if engine {
        let document = PolicySpec::preset("round_robin").unwrap();
        engine_on(
            &router.policy_registry,
            AppliedSpec::validate(&document).unwrap(),
        );
    }
    router
}

fn select(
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

pub(super) fn gate<T>(selection: &HttpSelection<T>) -> &Arc<HttpDispatchGate> {
    let HttpDispatch::Tracked(gate) = &selection.dispatch else {
        panic!("expected a tracked registration");
    };
    gate
}

#[test]
fn issue_9777_selection_binds_the_filtered_winner_in_the_original_pool() {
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
        assert!(Arc::ptr_eq(selected.target.worker(), second));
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
        assert!(Arc::ptr_eq(unnamed.target.worker(), second));
        assert!(Arc::ptr_eq(
            gate(&unnamed),
            tracked_http_gate(fleet.routing(), second)
        ));
        drop(unnamed);

        let id = registry.get_id_by_url(second.url()).unwrap();
        registry
            .transition_status(&id, WorkerStatus::Draining)
            .unwrap();
        assert!(Arc::clone(captured).try_reserve().is_none());
        registry
            .transition_status(&id, WorkerStatus::Ready)
            .unwrap();
        assert!(Arc::clone(captured).try_reserve().is_some());
        assert!(registry.replace(&id, Arc::new(ready(second.url()))));
        assert_eq!(captured.state(), HttpDrainState::Superseded);
        assert!(Arc::clone(captured).try_reserve().is_none());
        let fresh = select(&router, "m", inputs);
        assert!(!Arc::ptr_eq(fresh.target.worker(), second));
        assert!(!Arc::ptr_eq(captured, gate(&fresh)));
        assert!(Arc::clone(gate(&fresh)).try_reserve().is_some());
    }
}

#[test]
fn issue_9777_selection_reregistration_inside_the_filter_cannot_rebind_the_winner() {
    for engine in [false, true] {
        let router = round_robin(vec![ready("http://a:8000")], engine);
        let registry = &router.worker_registry;
        let before = registry.get_routing_snapshot("m");
        let worker = &before.pool(RoutingPool::HttpRegular)[0];
        let original = tracked_http_gate(before.routing(), worker);
        // The placer has borrowed its candidates but has not yet returned the winner.
        let replace = std::sync::Once::new();
        let accept = |_: &dyn Worker| {
            replace.call_once(|| {
                registry.remove_by_url(worker.url()).unwrap();
                worker.set_status(WorkerStatus::Ready);
                registry.register(Arc::clone(worker)).unwrap();
            });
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
        assert!(Arc::ptr_eq(selected.target.worker(), worker));
        assert!(Arc::ptr_eq(gate(&selected), original));
        assert!(Arc::clone(gate(&selected)).try_reserve().is_none());
        assert!(Arc::clone(fresh).try_reserve().is_some());
    }
}

#[test]
fn issue_9777_selection_neither_pins_the_generation_nor_reserves_a_send() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![ready("http://a:8000")]);
    let registry = &router.worker_registry;
    let generation = Arc::downgrade(&registry.get_routing_snapshot("m"));
    let selected = select(&router, "m", PlacementInputs::default());
    let worker = selected.target.worker();
    let id = registry.get_id_by_url(worker.url()).unwrap();
    registry.remove(&id).unwrap();
    assert!(generation.upgrade().is_none());
    assert_eq!(gate(&selected).state(), HttpDrainState::Drained);

    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(worker)).unwrap();
    let fresh = select(&router, "m", PlacementInputs::default());
    assert!(Arc::ptr_eq(worker, fresh.target.worker()));
    assert!(!Arc::ptr_eq(gate(&selected), gate(&fresh)));
    assert!(Arc::clone(gate(&selected)).try_reserve().is_none());
    assert!(Arc::clone(gate(&fresh)).try_reserve().is_some());
}

#[test]
fn issue_9777_selection_refuses_foreign_objects_and_unpublished_bindings() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![ready("http://a:8000")]);
    let snapshot = router.worker_registry.get_routing_snapshot("m");
    let worker = &snapshot.pool(RoutingPool::HttpRegular)[0];
    let foreign: Arc<dyn Worker> = Arc::new(ready(worker.url()));
    assert!(matches!(
        bind_placement(&snapshot, placement::Placed::from(foreign)),
        Err(MissingHttpDispatch)
    ));
    let unpublished = ModelWorkerSnapshot::of(Arc::from([Arc::clone(worker)]));
    let selected = bind_placement(&unpublished, placement::Placed::from(Arc::clone(worker)));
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
    assert_missing_dispatch(&refusal);
}

fn assert_missing_dispatch(refusal: &Response) {
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(refusal),
        "no_available_workers"
    );
    assert_eq!(
        placement::refusal_reason(refusal),
        Some("Selected HTTP worker has no dispatch binding")
    );
    assert!(refusal.extensions().get::<ReportedRefusal>().is_some());
    assert!(refusal.headers().contains_key(http::header::RETRY_AFTER));
    assert!(!is_retryable_response(refusal));
}

#[tokio::test]
async fn issue_9777_selection_unpublished_winners_refuse_streams_and_forms_without_holding_admission(
) {
    for engine in [false, true] {
        let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![ready("http://a:8000")]);
        if engine {
            realtime_sessions::holding_on(&router, 60_000).await;
        }
        let own = placement::OwnPlacer(router.policy_registry.engine());
        let registry = &router.worker_registry;
        let model = if engine { "m" } else { UNKNOWN_MODEL_ID };
        let published = registry.get_routing_snapshot(model);
        let unpublished =
            ModelWorkerSnapshot::of(Arc::clone(published.pool(RoutingPool::HttpRegular)));
        let place = |model| {
            let placed = own
                .select_single_of(
                    registry,
                    &router.policy_registry,
                    model,
                    &unpublished,
                    RoutingPool::HttpRegular,
                    None,
                    PlacementInputs::default(),
                    placement::Stated::nothing,
                    None,
                )
                .expect("membership is enough for placement");
            if engine {
                assert_eq!(holds::line(&router), [(1.0, 1.0)]);
            }
            placed
        };

        let miss = HttpSelectionError::Placement(placement::SingleMiss::UNSAID);
        assert!(
            router
                .streamed_refusal(miss, own, model, None, false)
                .is_none(),
            "an ordinary miss before waiting must return the unread request for buffering"
        );
        let missing = bind_placement(&unpublished, place(model)).unwrap_err();
        let refusal = router
            .streamed_refusal(
                HttpSelectionError::Missing(missing),
                own,
                model,
                None,
                false,
            )
            .expect("a missing binding must not fall back to buffering");
        let response = router.selection_answer(STREAMED_SITE, model, refusal);
        assert_missing_dispatch(&response);
        if engine {
            until("the stream's unsent booking is released", || {
                holds::line(&router) == [(0.0, 1.0)]
            })
            .await;
        }

        let form = router.transcription_selection("m", &unpublished, None, Ok(place("m")));
        assert_missing_dispatch(&form.unwrap_err());
        if engine {
            until("the form's unsent booking is released", || {
                holds::line(&router) == [(0.0, 1.0)]
            })
            .await;
        }
        let empty = ModelWorkerSnapshot::of(Arc::from([]));
        let miss = router
            .transcription_selection("m", &empty, None, Err(placement::SingleMiss::UNSAID))
            .unwrap_err();
        assert_eq!(miss.status(), StatusCode::NOT_FOUND);
        assert_eq!(extract_error_code_from_response(&miss), "model_not_found");
    }
}

fn external() -> BasicWorker {
    let worker = BasicWorkerBuilder::new("http://external:8000")
        .runtime_type(RuntimeType::External)
        .build();
    worker.set_status(WorkerStatus::Ready);
    worker
}

#[test]
fn issue_9777_selection_accepts_a_published_external_exemption() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![external()]);
    let selected = select(&router, UNKNOWN_MODEL_ID, PlacementInputs::default());
    assert!(matches!(selected.dispatch, HttpDispatch::Exempt));
}

#[test]
fn issue_9777_selection_get_and_cancel_keep_each_registration_until_send() {
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024,
        vec![ready("http://a:8000"), ready("http://b:8000")],
    );
    let registry = &router.worker_registry;
    let fleet = registry.global_generation();
    let get = router.select_first_worker(None).unwrap();
    let targets = cancellation_targets(&fleet, None).unwrap();
    let [CancelTarget::Regular(first), CancelTarget::Regular(other)] = targets.as_slice() else {
        panic!("both regular workers should receive cancellation");
    };
    assert!(Arc::ptr_eq(&get.target, &first.target));
    assert!(Arc::ptr_eq(gate(&get), gate(first)));
    for target in [first, other] {
        assert!(Arc::ptr_eq(
            gate(target),
            tracked_http_gate(fleet.routing(), &target.target),
        ));
    }
    drop(fleet);
    registry.remove_by_url(get.target.url()).unwrap();
    assert!(Arc::clone(gate(&get)).try_reserve().is_none());
    assert!(Arc::clone(gate(first)).try_reserve().is_none());
    assert!(Arc::clone(gate(other)).try_reserve().is_some());
}

fn decode() -> BasicWorker {
    BasicWorkerBuilder::new("http://decode:8000")
        .worker_type(WorkerType::Decode)
        .build()
}

#[test]
fn issue_9777_selection_cancel_distinguishes_external_exemption_from_decode() {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![decode(), external()]);
    let fleet = router.worker_registry.global_generation();
    let targets = cancellation_targets(&fleet, None).unwrap();
    let [CancelTarget::Regular(regular), CancelTarget::Decode(decode)] = targets.as_slice() else {
        panic!("expected the external regular worker followed by decode");
    };
    assert!(matches!(regular.dispatch, HttpDispatch::Exempt));
    assert!(Arc::ptr_eq(decode, &fleet.pool(RoutingPool::HttpDecode)[0]));
}

#[test]
fn issue_9777_selection_cancel_skips_unbound_workers_without_losing_decode() {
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
