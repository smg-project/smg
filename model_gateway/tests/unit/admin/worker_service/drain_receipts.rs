use std::time::Duration;

use openai_protocol::worker::HealthCheckConfig;
use smg_worker::{dispatch::DispatchGate, registry::event::WorkerEvent};
use tokio::{
    sync::{broadcast, oneshot},
    time::{advance, timeout},
};

use super::*;
use crate::{
    admin::worker_drains::{RECEIPT_CAPACITY, RECEIPT_TTL},
    app_context::AppContext,
    workflow::WorkflowEngines,
};

const URL: &str = "http://receipt:8000";

fn register(registry: &WorkerRegistry, url: &str, drain_settle_secs: u64) -> WorkerId {
    let worker = BasicWorkerBuilder::new(url)
        .model(ModelCard::new("served"))
        .health_config(HealthCheckConfig {
            drain_settle_secs,
            ..Default::default()
        })
        .build();
    registry.register(Arc::new(worker)).unwrap()
}

fn registered() -> (Arc<WorkerRegistry>, WorkerId) {
    let registry = Arc::new(WorkerRegistry::new());
    let id = register(&registry, URL, 0);
    (registry, id)
}

fn setup(config: RouterConfig) -> (Arc<AppContext>, WorkerId) {
    let (registry, id) = registered();
    (app_context_for_tests(config, registry), id)
}

fn recording(app: &Arc<AppContext>) -> (Arc<JobQueue>, impl FnMut() -> Option<Job>) {
    let (queue, next) = QueueTest::recording(app);
    app.worker_job_queue.set(queue.clone()).unwrap();
    (queue, next)
}

fn gate(registry: &WorkerRegistry, id: &WorkerId) -> Arc<DispatchGate> {
    registry.observe_http_drain(id).unwrap().into_parts().2
}

async fn accepted(service: &WorkerService, id: &WorkerId) -> DrainReceipt {
    service
        .delete_worker_strict(id.as_str())
        .await
        .unwrap()
        .drain
        .unwrap()
}

fn status(service: &WorkerService, receipt: &DrainReceipt) -> DrainStatus {
    service
        .get_worker_drain(receipt.gateway_instance_id, receipt.receipt_id)
        .unwrap()
}

fn finish_update(queue: &JobQueue) {
    QueueTest::<AppContext>::record_job_completion(
        "UpdateWorker",
        URL,
        Duration::ZERO,
        &Ok(String::new()),
        QueueTest::state(queue).status_map,
    );
}

async fn removed(events: &mut broadcast::Receiver<WorkerEvent>, id: &WorkerId) {
    while !matches!(events.recv().await.unwrap(), WorkerEvent::Removed { worker_id, .. } if worker_id == *id)
    {
    }
}

fn queued(engines: bool) -> (Arc<AppContext>, WorkerId, Arc<JobQueue>) {
    let (app, id) = setup(RouterConfig::default());
    if engines {
        assert!(app
            .workflow_engines
            .set(WorkflowEngines::new(&app.router_config))
            .is_ok());
    }
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&app),
    );
    app.worker_job_queue.set(queue.clone()).unwrap();
    (app, id, queue)
}

#[tokio::test]
async fn drain_receipt_requires_one_eligible_worker_without_cancelling_a_post() {
    for config in [
        RouterConfig::builder().grpc_connection().build_unchecked(),
        RouterConfig::builder()
            .prefill_decode_mode(vec![], vec![])
            .build_unchecked(),
        RouterConfig::builder()
            .openai_mode(vec![])
            .build_unchecked(),
        RouterConfig::builder().igw(true).build_unchecked(),
    ] {
        // Provider modes have no placement document. Admission checks need
        // only the registry and the service's routing configuration.
        let (registry, id) = registered();
        let service = WorkerService::new(registry, Arc::default(), config);
        let absent = Uuid::nil().to_string();
        assert!(matches!(
            service.delete_worker_strict("bad").await,
            Err(WorkerServiceError::InvalidId { .. })
        ));
        assert!(matches!(
            service.delete_worker_strict(&absent).await,
            Err(WorkerServiceError::DrainUnsupported)
        ));
        assert!(matches!(
            service.delete_worker(&absent).await,
            Err(WorkerServiceError::NotFound { .. })
        ));
        assert!(matches!(
            service.delete_worker_strict(id.as_str()).await,
            Err(WorkerServiceError::DrainUnsupported)
        ));
    }
    let (app, id) = setup(RouterConfig::default());
    let service = &app.worker_service;
    assert!(matches!(
        service.delete_worker_strict(id.as_str()).await,
        Err(WorkerServiceError::QueueNotInitialized)
    ));
    let (queue, mut next) = recording(&app);
    let pending = "http://pending:8000";
    let reserved = app.worker_registry.reserve_id_for_url(pending);
    assert!(queue.claim_if_idle(&registration(pending)));
    let discovered = app
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://found:8000")
                .label(DISCOVERY_PROVIDER_LABEL, "file")
                .build(),
        ))
        .unwrap();
    for ineligible in [reserved.as_str(), discovered.as_str()] {
        let error = service.delete_worker_strict(ineligible).await.unwrap_err();
        let (status, body, retry) = answer(error).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["code"], "WORKER_DRAIN_UNSUPPORTED");
        assert!(retry.is_none());
    }
    assert_eq!(
        app.worker_registry.get_id_by_url_or_reservation(pending),
        Some(reserved)
    );
    assert!(QueueTest::state(&queue).cancelled_before_start.is_empty());
    assert!(!QueueTest::kept_for(&queue, pending));
    assert!(next().is_none());
    drop(next);
    assert!(matches!(
        service.delete_worker_strict(id.as_str()).await,
        Err(WorkerServiceError::QueueSubmitFailed { .. })
    ));
    assert!(queue.get_status(URL).is_none());
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 0);
}

#[tokio::test]
async fn strict_settle_must_fit_the_workflow_even_before_readiness() {
    for (seconds, ready) in [(86400, true), (90000, false), (86399, true)] {
        let (app, _) = setup(RouterConfig::default());
        let (_, mut next) = recording(&app);
        let registry = &app.worker_registry;
        let id = register(registry, "http://settle:8000", seconds);
        if ready {
            registry
                .transition_status(&id, WorkerStatus::Ready)
                .unwrap();
        }
        let service = &app.worker_service;
        let result = service.delete_worker_strict(id.as_str()).await;
        if seconds < 86400 {
            assert!(result.unwrap().drain.is_some());
            assert!(matches!(next(), Some(Job::RemoveWorker { .. })));
            continue;
        }
        let (status, body, _) = answer(result.unwrap_err()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["code"], "BAD_REQUEST");
        assert!(body["error"]
            .as_str()
            .unwrap()
            .contains("below 86400 seconds"));
        assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 0);
        assert!(next().is_none());
        assert!(gate(registry, &id).try_reserve().is_some());
        let patch = serde_json::from_value(json!({"labels":{"tier":"a"}})).unwrap();
        assert_eq!(
            service
                .update_worker(id.as_str(), patch)
                .await
                .unwrap()
                .worker_id,
            id
        );
    }
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_full_store_refuses_before_submission_then_reclaims_capacity() {
    let (app, id) = setup(
        RouterConfig::builder()
            .regular_mode(vec![URL.into()])
            .build_unchecked(),
    );
    let service = &app.worker_service;
    let (queue, mut next) = recording(&app);
    let observed = app.worker_registry.observe_http_drain(&id).unwrap();
    let store = &service.drain_receipts;
    let registry = &app.worker_registry;
    registry.batch_membership(RECEIPT_CAPACITY, || {
        for index in 0..RECEIPT_CAPACITY {
            let url = format!("http://pending-{index}:8000");
            let pending = registry
                .register(Arc::new(BasicWorkerBuilder::new(&url).build()))
                .unwrap();
            store
                .reserve(&pending, gate(registry, &pending))
                .unwrap()
                .commit();
        }
    });
    let (status, body, _) =
        answer(service.delete_worker_strict(id.as_str()).await.unwrap_err()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["code"], "WORKER_DRAIN_RECEIPTS_FULL");
    assert_eq!(store.metrics_snapshot().refusals, 1);
    assert!(queue.get_status(URL).is_none() && !QueueTest::kept_for(&queue, URL));
    assert!(next().is_none());
    assert!(observed.gate().clone().try_reserve().is_some());
    advance(RECEIPT_TTL).await;
    let result = service.delete_worker_strict(id.as_str()).await.unwrap();
    assert!(
        matches!(next(), Some(Job::RemoveWorker { selection: RemovalSelection::Exact(target), url, asker: WorkerJobAsker::Api }) if &target == observed.target() && url == URL)
    );
    let receipt = result.drain.unwrap();
    assert_eq!(
        service
            .get_worker_drain(receipt.gateway_instance_id, receipt.receipt_id)
            .unwrap()
            .state,
        "pending"
    );
    assert_eq!(store.metrics_snapshot().occupied, 1);
}

#[tokio::test]
async fn drain_receipt_cancellation_before_channel_acceptance_releases_the_slot() {
    let (app, id, queue) = queued(false);
    let service = &app.worker_service;
    let permit = QueueTest::reserve_slot(&queue).await.unwrap();
    let mut delete = Box::pin(service.delete_worker_strict(id.as_str()));
    assert!(futures::poll!(&mut delete).is_pending());
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
    assert_eq!(queue.get_status(URL).unwrap().status, "pending");
    drop(delete);
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 0);
    assert!(queue.get_status(URL).is_none() && !QueueTest::kept_for(&queue, URL));
    drop(permit);
    assert_eq!(queue.get_load_info().0, 0);
    assert!(gate(&app.worker_registry, &id).try_reserve().is_some());
}

#[tokio::test]
async fn drain_receipt_failed_resubmission_keeps_the_accepted_receipt() {
    let (app, id) = setup(RouterConfig::default());
    let (queue, mut next) = recording(&app);
    let service = &app.worker_service;
    let receipt = accepted(service, &id).await;
    let job = next().unwrap();
    QueueTest::<AppContext>::record_job_completion(
        job.job_type(),
        URL,
        Duration::ZERO,
        &Err("failed".into()),
        QueueTest::state(&queue).status_map,
    );
    drop(next);
    assert!(matches!(
        service.delete_worker_strict(id.as_str()).await,
        Err(WorkerServiceError::QueueSubmitFailed { .. })
    ));
    assert_eq!(status(service, &receipt).state, "pending");
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
}

#[tokio::test]
async fn drain_receipt_survives_cancellation_of_a_reclaimed_removal() {
    let (app, id, queue) = queued(true);
    let registry = &app.worker_registry;
    let gate = gate(registry, &id);
    let owner = gate.clone().try_reserve().unwrap().first_polled();
    let mut events = registry.subscribe_events();
    let _permit = QueueTest::reserve_slot(&queue).await.unwrap();
    QueueTest::hold_url_for_tests(&queue, URL, "UpdateWorker");
    let holder = queue.clone();
    let mut delete = Box::pin(QueueTest::<AppContext>::after_failed_claim(
        move || finish_update(&holder),
        app.worker_service.delete_worker_strict(id.as_str()),
    ));
    assert!(futures::poll!(&mut delete).is_pending());
    drop(delete);
    timeout(Duration::from_secs(5), removed(&mut events, &id))
        .await
        .unwrap();

    let store = &app.worker_service.drain_receipts;
    assert_eq!(store.metrics_snapshot().occupied, 1);
    let receipt = store.committed_id(gate.registration_revision()).unwrap();
    let status = || {
        store
            .lookup(app.inflight_tracker.instance_id(), receipt)
            .unwrap()
    };
    assert_eq!(status().state, "stopped");
    drop(owner);
    assert_eq!(status().state, "drained");
}

#[tokio::test]
async fn drain_receipt_deferred_acceptance_survives_first_submitter_cancellation() {
    let (app, id, queue) = queued(true);
    let service = &app.worker_service;
    let permit = QueueTest::reserve_slot(&queue).await.unwrap();
    let mut first = Box::pin(service.delete_worker_strict(id.as_str()));
    assert!(futures::poll!(&mut first).is_pending());
    let receipt = accepted(service, &id).await;
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
    let lookup = || status(service, &receipt);
    assert_eq!(lookup().state, "pending");
    let mut events = app.worker_registry.subscribe_events();
    drop(first);
    drop(permit);
    timeout(Duration::from_secs(5), removed(&mut events, &id))
        .await
        .unwrap();
    assert_eq!(lookup().state, "drained");
}

#[tokio::test(start_paused = true)]
async fn patch_rejects_a_fenced_registration_but_allows_ordinary_draining() {
    let (app, paused, queue) = queued(true);
    let registry = &app.worker_registry;
    let service = &app.worker_service;
    let id = register(registry, "http://fenced:8000", 30);
    // Only workers that could have served traffic enter the settle window.
    registry
        .transition_status(&id, WorkerStatus::Ready)
        .unwrap();
    let mut events = registry.subscribe_events();
    service.delete_worker_strict(id.as_str()).await.unwrap();
    QueueTest::state(&queue).concurrency_limit.add_permits(1);
    timeout(Duration::from_secs(5), async {
        while !matches!(events.recv().await.unwrap(), WorkerEvent::StatusChanged { worker_id, new_status: WorkerStatus::Draining, .. } if worker_id == id) {}
    }).await.unwrap();
    let patch = || serde_json::from_value(json!({"labels":{"tier":"a"}})).unwrap();
    let error = service
        .update_worker(id.as_str(), patch())
        .await
        .unwrap_err();
    let (status, body, retry_after) = answer(error).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(retry_after.as_deref(), Some("30"));
    assert_eq!(body["code"], "WORKER_ALREADY_EXISTS");
    let message = body["error"].as_str().unwrap();
    assert!(message.contains("PATCH remains blocked even if removal fails"));
    assert!(message.contains("only if removal failed and this registration is still current"));
    assert!(message.contains(&format!(
        "Retry DELETE /workers/{}?drain_mode=strict",
        id.as_str()
    )));
    registry.transition_status(&paused, WorkerStatus::Draining);
    let accepted = service
        .update_worker(paused.as_str(), patch())
        .await
        .unwrap();
    assert_eq!(accepted.worker_id, paused);
}

#[tokio::test]
async fn drain_receipt_deferred_duplicates_follow_only_the_observed_gate() {
    let (app, id, queue) = queued(true);
    let service = &app.worker_service;
    let registry = &app.worker_registry;
    let handoff = gate(registry, &id).try_reserve().unwrap();
    QueueTest::hold_url_for_tests(&queue, URL, "UpdateWorker");
    let first = accepted(service, &id).await;
    let retry = accepted(service, &id).await;
    assert_eq!(first.receipt_id, retry.receipt_id);
    let lookup = || status(service, &first);
    assert_eq!(lookup().state, "pending");
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
    let state = QueueTest::state(&queue);
    assert_eq!(state.kept.get(URL).unwrap().removals.len(), 1);
    finish_update(&queue);
    QueueTest::run_kept(
        URL,
        &app,
        state.status_map,
        state.kept,
        state.cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, URL));
    assert!(registry.get(&id).is_none());
    assert_eq!(lookup().state, "pending");
    let active = handoff.first_polled();
    assert_eq!(lookup().state, "stopped");
    drop(active);
    let status = serde_json::to_value(lookup()).unwrap();
    assert_eq!(status["state"], "drained");
    assert_eq!(status["worker_id"], id.as_str());
    assert!(status.get("reason").is_none());
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_response_loss_and_job_failure_do_not_undo_acceptance() {
    for succeeds in [true, false] {
        let (app, id, queue) = queued(succeeds);
        let service = &app.worker_service;
        let mut events = app.worker_registry.subscribe_events();
        let (send, receive) = oneshot::channel();
        let mut response = Box::pin(async {
            send.send(accepted(service, &id).await).unwrap();
            std::future::pending::<()>().await;
        });
        assert!(futures::poll!(&mut response).is_pending());
        let receipt = receive.await.unwrap();
        drop(response);
        let lookup = || service.get_worker_drain(receipt.gateway_instance_id, receipt.receipt_id);
        assert_eq!(lookup().unwrap().state, "pending");
        QueueTest::state(&queue).concurrency_limit.add_permits(1);
        timeout(Duration::from_secs(5), async {
            if !succeeds {
                while queue.get_status(URL).is_some_and(|s| s.status != "failed") {
                    advance(Duration::from_millis(1)).await;
                }
                assert_eq!(
                    queue.get_status(URL).unwrap().message.as_deref(),
                    Some("Workflow engines not initialized")
                );
                assert!(gate(&app.worker_registry, &id).try_reserve().is_some());
                assert_eq!(lookup().unwrap().state, "pending");
                assert!(app
                    .workflow_engines
                    .set(WorkflowEngines::new(&app.router_config))
                    .is_ok());
                let retry = accepted(service, &id).await;
                assert_eq!(retry.receipt_id, receipt.receipt_id);
            }
            removed(&mut events, &id).await;
            assert_eq!(lookup().unwrap().state, "drained");
        })
        .await
        .unwrap();
        assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
        advance(RECEIPT_TTL).await;
        assert!(matches!(lookup(), Err(WorkerServiceError::DrainNotFound)));
        assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 0);
    }
}
