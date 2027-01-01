use std::time::Duration;

use openai_protocol::worker::HealthCheckConfig;
use smg_worker::registry::event::WorkerEvent;
use tokio::time::{advance, timeout};

use super::*;
use crate::{
    admin::worker_drains::{RECEIPT_CAPACITY, RECEIPT_TTL},
    app_context::AppContext,
    workflow::WorkflowEngines,
};

const URL: &str = "http://receipt:8000";

fn registered() -> (Arc<WorkerRegistry>, WorkerId) {
    let registry = Arc::new(WorkerRegistry::new());
    let worker = BasicWorkerBuilder::new(URL)
        .model(ModelCard::new("served"))
        .health_config(HealthCheckConfig {
            drain_settle_secs: 0,
            ..Default::default()
        })
        .build();
    let id = registry.register(Arc::new(worker)).unwrap();
    (registry, id)
}

fn setup(config: RouterConfig) -> (Arc<AppContext>, WorkerId) {
    let (registry, id) = registered();
    (app_context_for_tests(config, registry), id)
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
    let (queue, mut next) = QueueTest::recording(&app);
    app.worker_job_queue.set(queue.clone()).unwrap();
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
    for (raw, code) in [
        ("bad", "BAD_REQUEST"),
        (Uuid::nil().to_string().as_str(), "WORKER_NOT_FOUND"),
    ] {
        assert_eq!(
            service
                .delete_worker_strict(raw)
                .await
                .unwrap_err()
                .error_code(),
            code
        );
    }
    assert!(next().is_none());
    drop(next);
    assert!(matches!(
        service.delete_worker_strict(id.as_str()).await,
        Err(WorkerServiceError::QueueSubmitFailed { .. })
    ));
    assert!(queue.get_status(URL).is_none());
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 0);
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_full_store_refuses_before_submission_then_reclaims_capacity() {
    let (app, id) = setup(
        RouterConfig::builder()
            .regular_mode(vec![URL.into()])
            .build_unchecked(),
    );
    let service = &app.worker_service;
    let (queue, mut next) = QueueTest::recording(&app);
    app.worker_job_queue.set(queue.clone()).unwrap();
    let observed = app.worker_registry.observe_http_drain(&id).unwrap();
    let store = &service.drain_receipts;
    let registry = &app.worker_registry;
    registry.batch_membership(RECEIPT_CAPACITY, || {
        for index in 0..RECEIPT_CAPACITY {
            let url = format!("http://pending-{index}:8000");
            let pending = registry
                .register(Arc::new(BasicWorkerBuilder::new(&url).build()))
                .unwrap();
            let (_, _, gate) = registry.observe_http_drain(&pending).unwrap().into_parts();
            store.reserve(&pending, gate).unwrap().commit();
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
    let receipt = result.drain.as_ref().unwrap();
    let (instance, key) = (receipt.gateway_instance_id, receipt.receipt_id);
    let mut expected = json!({"status":"accepted", "worker_id":id, "message":"Worker removal queued for background processing"});
    let plain = service.delete_worker(id.as_str()).await.unwrap();
    assert_eq!(
        answer(plain).await,
        (StatusCode::ACCEPTED, expected.clone(), None)
    );
    expected["drain"] = json!({
        "worker_id": id, "registration_revision": observed.target().registration_revision(),
        "gateway_instance_id": instance, "receipt_id": key,
        "status_url": format!("/worker-drains/{instance}/{key}"),
    });
    assert_eq!(answer(result).await, (StatusCode::ACCEPTED, expected, None));
    assert_eq!(store.metrics_snapshot().occupied, 1);
    let other = make_service(app.worker_registry.clone());
    for error in [
        service.get_worker_drain(Uuid::nil(), key).unwrap_err(),
        service.get_worker_drain(instance, Uuid::nil()).unwrap_err(),
        other.get_worker_drain(instance, key).unwrap_err(),
    ] {
        let (status, body, _) = answer(error).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(
            body,
            json!({"code":"WORKER_DRAIN_NOT_FOUND", "error":"Worker drain receipt not found"})
        );
    }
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
    assert!(app
        .worker_registry
        .observe_http_drain(&id)
        .unwrap()
        .gate()
        .clone()
        .try_reserve()
        .is_some());
}

#[tokio::test]
async fn drain_receipt_failed_resubmission_keeps_the_accepted_receipt() {
    let (app, id) = setup(RouterConfig::default());
    let (queue, mut next) = QueueTest::recording(&app);
    app.worker_job_queue.set(queue.clone()).unwrap();
    let service = &app.worker_service;
    let receipt = service
        .delete_worker_strict(id.as_str())
        .await
        .unwrap()
        .drain
        .unwrap();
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
    let status = service
        .get_worker_drain(receipt.gateway_instance_id, receipt.receipt_id)
        .unwrap();
    assert_eq!(status.state, "pending");
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
}

#[tokio::test]
async fn drain_receipt_deferred_acceptance_survives_first_submitter_cancellation() {
    let (app, id, queue) = queued(true);
    let service = &app.worker_service;
    let permit = QueueTest::reserve_slot(&queue).await.unwrap();
    let mut first = Box::pin(service.delete_worker_strict(id.as_str()));
    assert!(futures::poll!(&mut first).is_pending());
    let receipt = service
        .delete_worker_strict(id.as_str())
        .await
        .unwrap()
        .drain
        .unwrap();
    assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
    let lookup = || {
        service
            .get_worker_drain(receipt.gateway_instance_id, receipt.receipt_id)
            .unwrap()
    };
    assert_eq!(lookup().state, "pending");
    let mut events = app.worker_registry.subscribe_events();
    drop(first);
    drop(permit);
    timeout(Duration::from_secs(5), async {
        while !matches!(events.recv().await.unwrap(), WorkerEvent::Removed { worker_id, .. } if worker_id == id) {}
    }).await.unwrap();
    assert_eq!(lookup().state, "drained");
}

#[tokio::test(start_paused = true)]
async fn patch_rejects_a_fenced_registration_but_allows_an_ordinary_pause() {
    let (app, paused, queue) = queued(true);
    let registry = &app.worker_registry;
    let service = &app.worker_service;
    let url = "http://fenced:8000";
    let id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("served"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 30,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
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
    for replace in [false, true] {
        let (app, id, queue) = queued(true);
        let service = &app.worker_service;
        let registry = &app.worker_registry;
        let handoff = registry
            .observe_http_drain(&id)
            .unwrap()
            .gate()
            .clone()
            .try_reserve()
            .unwrap();
        QueueTest::hold_url_for_tests(&queue, URL, "UpdateWorker");
        let first = service
            .delete_worker_strict(id.as_str())
            .await
            .unwrap()
            .drain
            .unwrap();
        let retry = service
            .delete_worker_strict(id.as_str())
            .await
            .unwrap()
            .drain
            .unwrap();
        assert_eq!(first.receipt_id, retry.receipt_id);
        let lookup = || {
            service
                .get_worker_drain(first.gateway_instance_id, first.receipt_id)
                .unwrap()
        };
        assert_eq!(lookup().state, "pending");
        assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
        let state = QueueTest::state(&queue);
        assert_eq!(state.kept.get(URL).unwrap().removals.len(), 1);
        if replace {
            assert!(registry.replace(&id, Arc::new(BasicWorkerBuilder::new(URL).build())));
        }
        QueueTest::<AppContext>::record_job_completion(
            "UpdateWorker",
            URL,
            Duration::ZERO,
            &Ok(String::new()),
            state.status_map,
        );
        QueueTest::run_kept(
            URL,
            &app,
            state.status_map,
            state.kept,
            state.cancelled_before_start,
        )
        .await;
        assert!(!QueueTest::kept_for(&queue, URL));
        if replace {
            let status = lookup();
            assert_eq!(
                (status.state, status.reason),
                ("not_proven", Some("registration_changed"))
            );
            assert!(registry
                .observe_http_drain(&id)
                .unwrap()
                .gate()
                .clone()
                .try_reserve()
                .is_some());
        } else {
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
    }
}

#[tokio::test(start_paused = true)]
async fn drain_receipt_response_loss_and_job_failure_do_not_undo_acceptance() {
    for succeeds in [true, false] {
        let (app, id, queue) = queued(succeeds);
        let service = &app.worker_service;
        let mut events = app.worker_registry.subscribe_events();
        let (send, receive) = tokio::sync::oneshot::channel();
        let mut response = Box::pin(async {
            let result = service.delete_worker_strict(id.as_str()).await.unwrap();
            send.send(result.drain.unwrap()).unwrap();
            std::future::pending::<()>().await;
        });
        assert!(futures::poll!(&mut response).is_pending());
        let receipt = receive.await.unwrap();
        drop(response);
        let lookup = || service.get_worker_drain(receipt.gateway_instance_id, receipt.receipt_id);
        assert_eq!(lookup().unwrap().state, "pending");
        QueueTest::state(&queue).concurrency_limit.add_permits(1);
        timeout(Duration::from_secs(5), async {
            if succeeds {
                while !matches!(events.recv().await.unwrap(), WorkerEvent::Removed { worker_id, .. } if worker_id == id) {}
                assert_eq!(lookup().unwrap().state, "drained");
            } else {
                while queue.get_status(URL).is_some_and(|s| s.status != "failed") {
                    advance(Duration::from_millis(1)).await;
                }
                assert_eq!(queue.get_status(URL).unwrap().message.as_deref(), Some("Workflow engines not initialized"));
                assert!(app.worker_registry.observe_http_drain(&id).unwrap().gate().clone().try_reserve().is_some());
                assert_eq!(lookup().unwrap().state, "pending");
                assert!(app.workflow_engines.set(WorkflowEngines::new(&app.router_config)).is_ok());
                let retry = service.delete_worker_strict(id.as_str()).await.unwrap().drain.unwrap();
                assert_eq!(retry.receipt_id, receipt.receipt_id);
                while !matches!(events.recv().await.unwrap(), WorkerEvent::Removed { worker_id, .. } if worker_id == id) {}
                assert_eq!(lookup().unwrap().state, "drained");
            }
        }).await.unwrap();
        assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 1);
        advance(RECEIPT_TTL).await;
        assert!(matches!(lookup(), Err(WorkerServiceError::DrainNotFound)));
        assert_eq!(service.drain_receipts.metrics_snapshot().occupied, 0);
    }
}
