use openai_protocol::model_card::ModelCard;
use smg_worker::{identity::basic::WorkerType, jobs::queue::testing::QueueTest};

use super::*;
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    routers::grpc::backend_client::BasicWorkerBuilder,
    workflow::{job_queue::recording_for_tests, JobQueueConfig},
};

fn make_service(registry: Arc<WorkerRegistry>) -> WorkerService {
    WorkerService::new(
        registry,
        Arc::new(std::sync::OnceLock::new()),
        RouterConfig::default(),
    )
}

fn register_worker(registry: &WorkerRegistry, url: &str, model: Option<&str>) {
    let mut builder = BasicWorkerBuilder::new(url).worker_type(WorkerType::Regular);
    if let Some(model) = model {
        builder = builder.model(ModelCard::new(model));
    }
    registry.register(Arc::new(builder.build())).unwrap();
}

#[test]
fn test_list_workers_unfiltered_returns_all() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "http://kimi:30000", Some("moonshotai/Kimi-K2.5"));
    register_worker(
        &registry,
        "http://llama:30000",
        Some("meta-llama/Llama-3.1-8B"),
    );
    let service = make_service(registry);

    let result = service.list_workers(None, None);
    assert_eq!(result.workers.len(), 2);
    assert_eq!(result.total, 2);
    assert_eq!(result.regular_count, 2);
}

#[test]
fn test_list_workers_filters_by_model() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "http://kimi:30000", Some("moonshotai/Kimi-K2.5"));
    register_worker(
        &registry,
        "http://llama:30000",
        Some("meta-llama/Llama-3.1-8B"),
    );
    let service = make_service(registry);

    let result = service.list_workers(Some("moonshotai/Kimi-K2.5"), None);
    assert_eq!(result.workers.len(), 1);
    assert_eq!(
        result.workers[0].model_id.as_deref(),
        Some("moonshotai/Kimi-K2.5")
    );
    assert_eq!(result.total, 1);
    assert_eq!(result.regular_count, 1);

    let result = service.list_workers(Some("no-such-model"), None);
    assert!(result.workers.is_empty());
    assert_eq!(result.total, 0);
    assert_eq!(result.regular_count, 0);
}

#[test]
fn test_list_workers_wildcard_worker_matches_any_model() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "http://wildcard:30000", None);
    let service = make_service(registry);

    let result = service.list_workers(Some("moonshotai/Kimi-K2.5"), None);
    assert_eq!(result.workers.len(), 1);
    assert_eq!(result.total, 1);
}

fn worker_spec(url: &str) -> WorkerSpec {
    serde_json::from_value(json!({ "url": url })).expect("worker spec")
}

#[tokio::test]
async fn the_worker_api_asks_as_api() {
    use crate::app_context::testing::create_test_app_context;

    let context = create_test_app_context();
    let (queue, mut next_job) = recording_for_tests(&context);
    context.worker_job_queue.set(queue).unwrap();
    let registry = &context.worker_registry;
    let registered = |url| {
        register_worker(registry, url, Some("served"));
        registry.get_id_by_url(url).unwrap()
    };
    let replace_url = "http://replace:8000";
    let replace = registered(replace_url);
    let update = registered("http://update:8000");
    let delete = registered("http://delete:8000");
    let service = &context.worker_service;

    service
        .create_worker(worker_spec("http://create:8000"))
        .await
        .unwrap();
    assert!(matches!(
        next_job(),
        Job::AddWorker {
            registration_mode: WorkerRegistrationMode::CreateOnly,
            asker: WorkerJobAsker::Api,
            ..
        }
    ));
    service
        .replace_worker(replace.as_str(), worker_spec(replace_url))
        .await
        .unwrap();
    assert!(matches!(
        next_job(),
        Job::AddWorker {
            registration_mode: WorkerRegistrationMode::ReplaceById { .. },
            asker: WorkerJobAsker::Api,
            ..
        }
    ));
    let request = serde_json::from_value(json!({"priority": 2})).unwrap();
    service
        .update_worker(update.as_str(), request)
        .await
        .unwrap();
    assert!(matches!(
        next_job(),
        Job::UpdateWorker {
            asker: WorkerJobAsker::Api,
            ..
        }
    ));
    service.delete_worker(delete.as_str()).await.unwrap();
    assert!(matches!(
        next_job(),
        Job::RemoveWorker {
            asker: WorkerJobAsker::Api,
            ..
        }
    ));
}

#[tokio::test]
async fn create_worker_rejects_schemeless_url_before_reserving() {
    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(registry);

    let err = service
        .create_worker(worker_spec("10.0.0.5:8000"))
        .await
        .expect_err("schemeless URL must be rejected at the boundary");

    assert!(matches!(err, WorkerServiceError::BadRequest { .. }));
    assert_eq!(err.error_code(), "BAD_REQUEST");
    assert_eq!(err.status_code(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn create_worker_rejects_mixed_case_scheme() {
    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(registry);

    let err = service
        .create_worker(worker_spec("HTTP://10.0.0.5:8000"))
        .await
        .expect_err("mixed-case scheme must be rejected at the boundary");

    assert!(matches!(err, WorkerServiceError::BadRequest { .. }));
}

#[tokio::test]
async fn create_worker_refuses_an_address_read_two_ways() {
    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(registry);
    for url in [
        "http://127.0.0.1:35099@2130706433",
        "http://user:s3cret@127.0.0.1:52605@2130706433",
        "grpc://127.0.0.1:61845@2130706433",
        "http://s3cret-token@8080",
        "http://s3cret-user:8080@2130706433",
    ] {
        let err = service
            .create_worker(worker_spec(url))
            .await
            .expect_err(url);
        assert_eq!(err.status_code(), StatusCode::BAD_REQUEST, "{url}");
        let WorkerServiceError::BadRequest { message } = err else {
            panic!("expected a bad request, got {err}");
        };
        assert!(
            message.contains("cannot end in '@' and digits"),
            "{url}: {message}"
        );
        assert!(!message.contains("s3cret"), "{url}: {message}");
    }
}

#[tokio::test]
async fn create_worker_accepts_schemed_url() {
    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(registry);

    let err = service
        .create_worker(worker_spec("grpc://10.0.0.5:8000"))
        .await
        .expect_err("queue is uninitialized in the test harness");

    assert!(matches!(err, WorkerServiceError::QueueNotInitialized));
}

#[tokio::test]
async fn create_worker_releases_reservation_when_submission_fails() {
    let registry = Arc::new(WorkerRegistry::new());
    let queue = Arc::new(std::sync::OnceLock::new());
    queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            std::sync::Weak::new(),
        ))
        .ok();
    let service = WorkerService::new(Arc::clone(&registry), queue, RouterConfig::default());
    // Idempotent, so this is the id create_worker will hand out.
    let reserved = registry.reserve_id_for_url("grpc://10.0.0.5:8000");

    let err = service
        .create_worker(worker_spec("grpc://10.0.0.5:8000"))
        .await
        .expect_err("submission must fail without an AppContext");
    assert!(matches!(err, WorkerServiceError::QueueSubmitFailed { .. }));

    // The 202 was never sent, so nothing may keep the URL reserved (#1533).
    assert!(registry.get_url_by_id(&reserved).is_none());
}

#[tokio::test]
async fn get_worker_reads_a_registered_data_parallel_group_by_the_id_of_its_post() {
    let registry = Arc::new(WorkerRegistry::new());
    let queue = Arc::new(std::sync::OnceLock::new());
    queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            std::sync::Weak::new(),
        ))
        .ok();
    let service = WorkerService::new(Arc::clone(&registry), queue, RouterConfig::default());
    let url = "grpc://10.0.0.7:8000";
    let id = registry.reserve_id_for_url(url);
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .dp_config(rank, 2)
            .build();
        worker.set_status(WorkerStatus::Ready);
        registry
            .register(Arc::new(worker))
            .expect("a rank registers");
    }

    let GetWorkerResponse(group) = service
        .get_worker(id.as_str())
        .expect("the ranks answer for the id of the POST");
    assert_eq!(group.id, id.as_str());
    assert!(group.is_healthy, "every rank is ready");

    // The second rank: a read of only the first rank found would still say healthy.
    let not_ready = find_workers_by_url(&registry, url)[1].clone();
    not_ready.set_status(WorkerStatus::NotReady);
    let GetWorkerResponse(group) = service
        .get_worker(id.as_str())
        .expect("the ranks answer for the id of the POST");
    assert!(!group.is_healthy, "one rank is not ready");
    assert_eq!(
        group.spec.url,
        not_ready.url(),
        "the view is the not-ready rank's"
    );
}

fn registration(url: &str) -> Job {
    Job::AddWorker {
        config: Box::new(worker_spec(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    }
}

#[tokio::test]
async fn a_post_under_a_posts_registration_in_flight_is_told_to_poll_its_id_and_leaves_it() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "grpc://10.0.0.5:8000";
    let queue = JobQueue::new(JobQueueConfig::default(), std::sync::Weak::new());
    // The first POST's claim, then its reservation: create_worker's order.
    assert!(queue.claim_if_idle(&registration(url)));
    let reserved = registry.reserve_id_for_url(url);
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(queue).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());
    let err = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("another POST's registration is in flight");
    let WorkerServiceError::CreateInProgress { worker_id, .. } = err else {
        panic!("expected CreateInProgress, got {err:?}");
    };
    assert_eq!(
        worker_id,
        Some(reserved.clone()),
        "the id in flight is the one to poll"
    );
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(reserved),
        "the refused POST released a mapping that is not its own"
    );
}

#[tokio::test]
async fn a_post_refused_for_a_registration_of_another_kind_leaves_no_reservation() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "grpc://10.0.0.5:8000";
    let queue = JobQueue::new(JobQueueConfig::default(), std::sync::Weak::new());
    assert!(queue.claim_if_idle(&registration(url)));
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(queue).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());
    let err = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("the discovery registration is in flight");
    let WorkerServiceError::CreateInProgress { worker_id, .. } = err else {
        panic!("expected CreateInProgress, got {err:?}");
    };
    assert_eq!(worker_id, None, "no id of a POST's is in flight to poll");
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        None,
        "the refused POST's reservation outlived the refusal"
    );
}

#[tokio::test]
async fn a_post_over_a_leftover_reservation_is_admitted_under_an_id_of_its_own() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "grpc://10.0.0.5:8000";
    let reserved = registry.reserve_id_for_url(url);
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    // A queue that accepts a job and never runs it: no slot to run one in.
    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 0,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(queue).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());
    let admitted = service
        .create_worker(worker_spec(url))
        .await
        .expect("a leftover reservation is no registration in flight");
    assert_ne!(
        admitted.worker_id, reserved,
        "a removal can still be kept for the group that left the id"
    );
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(admitted.worker_id)
    );
}

#[tokio::test]
async fn a_patch_of_a_registration_in_flight_is_told_to_poll_it_and_leaves_its_claim() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "grpc://10.0.0.5:8000";
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 0,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(queue).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());
    let id = service
        .create_worker(worker_spec(url))
        .await
        .expect("the first POST is admitted")
        .worker_id;
    let patch: WorkerUpdateRequest =
        serde_json::from_value(json!({"labels": {"tier": "a"}})).expect("an update");
    let err = service
        .update_worker(id.as_str(), patch)
        .await
        .expect_err("the registration is in flight");
    assert!(
        matches!(&err, WorkerServiceError::CreateInProgress { worker_id: Some(in_flight), .. } if *in_flight == id),
        "{err:?}"
    );
    let err = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("the registration still holds the URL");
    assert!(
        matches!(&err, WorkerServiceError::CreateInProgress { worker_id: Some(in_flight), .. } if *in_flight == id),
        "a second POST was admitted beside the registration: {err:?}"
    );
}

#[tokio::test]
async fn a_patch_of_a_completed_data_parallel_group_by_its_post_id_reaches_every_rank() {
    use crate::workflow::WorkflowEngines;

    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://10.0.0.6:8000";
    let router_config = RouterConfig::default();
    let context = app_context_for_tests(router_config.clone(), Arc::clone(&registry));
    assert!(
        context
            .workflow_engines
            .set(WorkflowEngines::new(&router_config))
            .is_ok(),
        "the engines are set once"
    );
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    assert!(
        context.worker_job_queue.set(Arc::clone(&queue)).is_ok(),
        "the queue is set once"
    );
    let id = registry.reserve_id_for_url(url);
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("served"))
            .dp_config(rank, 2)
            .build();
        registry
            .register(Arc::new(worker))
            .expect("a rank registers");
    }
    assert!(
        registry.get_by_url(url).is_none(),
        "nothing stands under the base URL itself"
    );
    assert_eq!(find_workers_by_url(&registry, url).len(), 2);

    let patch: WorkerUpdateRequest =
        serde_json::from_value(json!({"labels": {"tier": "a"}})).expect("an update");
    let updated = context
        .worker_service
        .update_worker(id.as_str(), patch)
        .await
        .expect("the group's PATCH is admitted");
    assert_eq!(updated.worker_id, id);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let ranks = find_workers_by_url(&registry, url);
        if ranks.len() == 2
            && ranks.iter().all(|worker| {
                worker
                    .metadata()
                    .spec
                    .labels
                    .get("tier")
                    .map(String::as_str)
                    == Some("a")
            })
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the update did not reach every rank: {:?}",
            queue.get_status(url)
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn a_delete_behind_a_removal_in_flight_keeps_its_removal() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "http://10.0.0.7:8000";
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 0,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(Arc::clone(&queue)).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("served"))
        .build();
    let id = registry
        .register(Arc::new(worker))
        .expect("the worker registers");
    let cleanup = Job::RemoveWorker {
        url: url.to_string(),
        expected_revisions: Some(HashMap::from([(id.as_str().to_string(), Some(1))])),
        asker: WorkerJobAsker::Api,
    };
    assert!(queue.claim_if_idle(&cleanup), "the cleanup holds the URL");
    let deleted = service
        .delete_worker(id.as_str())
        .await
        .expect("the DELETE is admitted");
    assert_eq!(deleted.worker_id, id);
    assert!(
        QueueTest::kept_for(&queue, url),
        "the DELETE's removal is kept for the removal in flight to run on its heels"
    );
}

async fn answer(err: WorkerServiceError) -> (StatusCode, serde_json::Value, Option<String>) {
    let response = err.into_response();
    let status = response.status();
    let retry_after = response
        .headers()
        .get(http::header::RETRY_AFTER)
        .map(|value| value.to_str().expect("a visible header").to_string());
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("a body");
    (
        status,
        serde_json::from_slice(&bytes).expect("a JSON body"),
        retry_after,
    )
}

#[tokio::test]
async fn create_worker_names_the_removal_in_progress_of_a_draining_worker() {
    use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};

    let registry = Arc::new(WorkerRegistry::new());
    let queue = Arc::new(std::sync::OnceLock::new());
    queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            std::sync::Weak::new(),
        ))
        .ok();
    let service = WorkerService::new(Arc::clone(&registry), queue, RouterConfig::default());
    let url = "grpc://10.0.0.8:8000";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                drain_settle_secs: 7,
                ..Default::default()
            })
            .build(),
    );
    registry.register(Arc::clone(&worker)).unwrap();
    let id = registry.reserve_id_for_url(url);

    let (status, body, retry_after) = answer(
        service
            .create_worker(worker_spec(url))
            .await
            .expect_err("a live worker holds the URL"),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["code"], "WORKER_ALREADY_EXISTS", "{body}");
    let message = body["error"].as_str().expect("a message");
    assert!(
        message.contains(&format!("Use PUT /workers/{}", id.as_str())),
        "a live worker's refusal hints at the replacement: {message}"
    );
    assert_eq!(retry_after, None, "a live worker's refusal has no retry");

    worker.set_status(WorkerStatus::Draining);
    let (status, body, retry_after) = answer(
        service
            .create_worker(worker_spec(url))
            .await
            .expect_err("a draining worker holds the URL for its drain"),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["code"], "WORKER_ALREADY_EXISTS", "{body}");
    let message = body["error"].as_str().expect("a message");
    assert!(
        message.contains("is being removed")
            && message.contains("for 7s, the worker's configured drain"),
        "the refusal names the removal and its drain: {message}"
    );
    assert!(
        message.contains(&format!("GET /workers/{} answers 404", id.as_str())),
        "the refusal says when to retry: {message}"
    );
    assert!(
        !message.contains("PUT"),
        "no replacement of a worker that is leaving: {message}"
    );
    assert_eq!(
        retry_after.as_deref(),
        Some("7"),
        "Retry-After carries the drain window"
    );
}

#[tokio::test]
async fn a_put_is_refused_for_a_rank_worker_and_for_no_other() {
    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(Arc::clone(&registry));
    let plain_url = "http://10.0.0.9:8000";
    register_worker(&registry, plain_url, Some("m"));
    let plain = registry.get_id_by_url(plain_url).expect("the plain worker");
    let engine = "http://10.0.0.10:8000";
    let rank = registry
        .register(Arc::new(
            BasicWorkerBuilder::new(engine)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("m"))
                .dp_config(1, 2)
                .build(),
        ))
        .expect("a rank registers");

    let refused = service
        .replace_worker(rank.as_str(), worker_spec(engine))
        .await;
    assert!(
        matches!(
            &refused,
            Err(WorkerServiceError::BadRequest { message })
                if message.contains("belongs to a data-parallel group")
        ),
        "a rank worker's PUT was not refused as one: {refused:?}"
    );
    let passed = service
        .replace_worker(plain.as_str(), worker_spec(plain_url))
        .await;
    assert!(
        matches!(&passed, Err(WorkerServiceError::QueueNotInitialized)),
        "a plain worker's PUT stopped short of the queue: {passed:?}"
    );
}

#[tokio::test]
async fn a_put_does_not_bring_a_draining_worker_back() {
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use crate::workflow::{create_worker_workflow_data, ActivateWorkersStep, RegisterWorkersStep};

    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(Arc::clone(&registry));
    let url = "http://10.0.0.8:8000";
    let build = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("m"))
                .build(),
        )
    };
    let worker = build();
    let id = registry.register(Arc::clone(&worker)).unwrap();
    let run_of_a_put = |replacement: &Arc<dyn Worker>| {
        let mut data = create_worker_workflow_data(
            worker_spec(url),
            WorkerRegistrationMode::ReplaceById {
                worker_id: id.as_str().to_string(),
                expected_revision: worker.revision(),
            },
            app_context_for_tests(RouterConfig::default(), Arc::clone(&registry)),
            WorkerJobAsker::Api,
        );
        data.actual_workers = Some(vec![Arc::clone(replacement)]);
        WorkflowContext::new(WorkflowInstanceId::new(), data)
    };

    let written = build();
    let mut run = run_of_a_put(&written);
    RegisterWorkersStep
        .execute(&mut run)
        .await
        .expect("the PUT writes its replacement");
    // A probe promotes the worker and a removal marks it after the PUT's
    // activation chose Ready, before it takes the worker's lock.
    let lost = registry.with_another_write_before_the_lock(
        |_| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a runtime for the step")
                .block_on(ActivateWorkersStep.execute(&mut run))
        },
        |registry| {
            registry.transition_status(&id, WorkerStatus::Ready);
            registry.transition_status(&id, WorkerStatus::Draining);
        },
    );
    assert!(
        matches!(&lost, Err(error) if error.to_string().contains("was not activated"))
            && written.status() == WorkerStatus::Draining,
        "a removal's mark behind the write of a PUT stands and fails its activation"
    );

    assert!(
        matches!(
            service.replace_worker(id.as_str(), worker_spec(url)).await,
            Err(WorkerServiceError::RemovalInProgress { .. })
        ),
        "a PUT of a draining worker is refused as a POST of its URL is"
    );

    let dropped = RegisterWorkersStep
        .execute(&mut run_of_a_put(&build()))
        .await;
    assert!(
        matches!(&dropped, Err(error) if error.to_string().contains("is being removed")),
        "the registry step of a PUT answered before the removal drops its replacement"
    );

    // The same revision is written without the Draining test: the refusal
    // above was the removal's, not a stale revision's.
    let rebuilt = build();
    assert!(registry.replace_claiming_local(&id, Arc::clone(&rebuilt), worker.revision()));
    ActivateWorkersStep
        .execute(&mut run)
        .await
        .expect("a superseded PUT has nothing to activate");
    assert_eq!(
        rebuilt.status(),
        WorkerStatus::Draining,
        "the activation of a PUT superseded since leaves its successor's status alone"
    );
}

#[tokio::test]
async fn create_worker_refuses_the_address_of_a_registered_data_parallel_group() {
    use openai_protocol::worker::HealthCheckConfig;

    let registry = Arc::new(WorkerRegistry::new());
    let queue = Arc::new(std::sync::OnceLock::new());
    queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            std::sync::Weak::new(),
        ))
        .ok();
    let service = WorkerService::new(Arc::clone(&registry), queue, RouterConfig::default());
    let url = "grpc://10.0.0.9:8000";
    let id = registry.reserve_id_for_url(url);
    for (rank, drain_settle_secs) in [3, 9].into_iter().enumerate() {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .health_config(HealthCheckConfig {
                drain_settle_secs,
                ..Default::default()
            })
            .dp_config(rank, 2)
            .build();
        registry
            .register(Arc::new(worker))
            .expect("a rank registers");
    }
    let ranks = find_workers_by_url(&registry, url);

    ranks[0].set_status(WorkerStatus::Draining);
    let err = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("the rank that stays holds the address");
    assert!(
        matches!(&err, WorkerServiceError::Conflict { worker_id, .. } if *worker_id == id),
        "the refusal of a registered worker, with the id of the first POST: {err}"
    );

    ranks[1].set_status(WorkerStatus::Draining);
    let err = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("the draining ranks hold the address");
    assert!(
        matches!(
            &err,
            WorkerServiceError::RemovalInProgress { worker_id, drain_secs: 9, .. }
                if *worker_id == id
        ),
        "a group whose every rank is leaving is being removed, for its longest drain: {err}"
    );

    assert!(service
        .get_job_queue()
        .expect("the queue is set")
        .claim_if_idle(&registration(url)));
    let err = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("a registration in flight holds the address");
    assert!(
        matches!(&err, WorkerServiceError::CreateInProgress { worker_id: Some(in_flight), .. } if *in_flight == id),
        "a registration in flight answers with its id to poll, not for the ranks: {err}"
    );
}

#[tokio::test]
async fn a_control_character_in_a_string_the_log_writes_is_refused_on_post_and_put() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "grpc://10.0.0.8:8000", Some("m"));
    let id = registry.reserve_id_for_url("grpc://10.0.0.8:8000");
    let service = make_service(Arc::clone(&registry));
    let url = "grpc://10.0.0.9:8000";
    let refused = [
        (
            "url",
            json!({"url": "grpc://10.0.0.9:8000/\nINJECTED level=ERROR forged"}),
        ),
        ("url", json!({"url": "grpc://10.0.0.9:8000/\rINJECTED"})),
        (
            "models[].id",
            json!({"url": url, "models": [{"id": "m\nINJECTED"}]}),
        ),
        (
            "models[].reasoning_parser",
            json!({"url": url, "models": [{"id": "m", "reasoning_parser": "p\nINJECTED"}]}),
        ),
        (
            "models[].tool_parser",
            json!({"url": url, "models": [{"id": "m", "tool_parser": "p\nINJECTED"}]}),
        ),
    ];
    for (field, body) in refused {
        let wanted = format!("{field} must not contain control characters");
        let spec = || serde_json::from_value::<WorkerSpec>(body.clone()).expect("a spec");
        let post = service.create_worker(spec()).await.expect_err("POST");
        let put = service
            .replace_worker(id.as_str(), spec())
            .await
            .expect_err("PUT");
        for (verb, err) in [("POST", post), ("PUT", put)] {
            assert!(
                matches!(&err, WorkerServiceError::BadRequest { message } if *message == wanted),
                "{verb} {field}: {err}"
            );
        }
    }
    let taken: WorkerSpec = serde_json::from_value(json!({
        "url": url,
        "models": [{"id": "m", "reasoning_parser": "p", "tool_parser": "p"}]
    }))
    .expect("a spec");
    assert!(matches!(
        service
            .create_worker(taken)
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
}

#[tokio::test]
async fn create_worker_refuses_labels_and_fields_the_routers_cannot_read() {
    let service = make_service(Arc::new(WorkerRegistry::new()));
    let url = "grpc://10.0.0.5:8000";
    let thousand: serde_json::Map<String, serde_json::Value> =
        (0..1000).map(|i| (format!("k{i}"), json!("v"))).collect();
    let refused = [
        (
            json!({"url": url, "labels": {"max_running_requests": "abc"}}),
            "max_running_requests",
        ),
        (
            json!({"url": url, "labels": {"max_running_requests": "0"}}),
            "max_running_requests",
        ),
        (
            json!({"url": url, "labels": {"dp_size": "zero"}}),
            "dp_size",
        ),
        (
            json!({"url": url, "labels": {"supports_vision": "maybe"}}),
            "supports_vision",
        ),
        (
            json!({"url": url, "labels": {"note": "x".repeat(4097)}}),
            "note",
        ),
        (json!({"url": url, "labels": thousand}), "labels"),
        (
            json!({"url": url, "labels": {"key with space\nnewline": "v"}}),
            "label key",
        ),
        (json!({"url": url, "cost": 0}), "cost"),
        (json!({"url": url, "cost": -1.0}), "cost"),
        (json!({"url": url, "kv_block_size": 0}), "kv_block_size"),
        (json!({"url": url, "dp_rank": 1}), "dp_rank"),
        (json!({"url": url, "dp_rank": 2, "dp_size": 2}), "dp_rank"),
        (json!({"url": url, "bootstrap_port": 0}), "bootstrap_port"),
        (
            json!({"url": url, "resilience": {"cb_failure_threshold": 0}}),
            "'resilience.cb_failure_threshold': 0 - Must be >= 1 (set to u32::MAX to effectively disable CB)",
        ),
        (
            json!({"url": url, "resilience": {"cb_success_threshold": 0}}),
            "'resilience.cb_success_threshold': 0 - Must be >= 1",
        ),
        (
            json!({"url": url, "resilience": {"cb_timeout_secs": 0}}),
            "'resilience.cb_timeout_secs': 0 - Must be > 0",
        ),
        (
            json!({"url": url, "resilience": {"cb_window_secs": 0}}),
            "'resilience.cb_window_secs': 0 - Must be > 0",
        ),
        (
            json!({"url": format!("grpc://{}:1", "a".repeat(2049))}),
            "url",
        ),
    ];
    for (body, field) in refused {
        let spec: WorkerSpec = serde_json::from_value(body.clone()).expect("a spec the type takes");
        let err = service
            .create_worker(spec)
            .await
            .expect_err(&body.to_string());
        assert!(
            matches!(err, WorkerServiceError::BadRequest { .. }),
            "{body}: {err}"
        );
        assert!(err.to_string().contains(field), "{body}: {err}");
    }
    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": url, "cost": 2.5, "kv_block_size": 16, "dp_rank": 1, "dp_size": 2,
        "resilience": {"cb_failure_threshold": 1, "cb_success_threshold": 1, "cb_timeout_secs": 1, "cb_window_secs": 1},
        "labels": {
            // `max_num_seqs` over 65535 on purpose: it passes, and the routers saturate it.
            "max_running_requests": "256", "max_num_seqs": "70000",
            "supports_vision": "true", "served_model_name": "m"
        }
    }))
    .expect("a valid spec");
    assert!(matches!(
        service
            .create_worker(spec)
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
}

#[tokio::test]
async fn create_worker_validates_resilience_retry_overrides() {
    let registry = Arc::new(WorkerRegistry::new());
    let service = make_service(registry);
    let url = "grpc://10.0.0.1:8000";

    let refused_json = [
        (
            json!({"url": url, "resilience": {"backoff_multiplier": 0.8}}),
            "resilience.backoff_multiplier",
        ),
        (
            json!({"url": url, "resilience": {"backoff_multiplier": 0.0}}),
            "resilience.backoff_multiplier",
        ),
        (
            json!({"url": url, "resilience": {"backoff_multiplier": -1.5}}),
            "resilience.backoff_multiplier",
        ),
        (
            json!({"url": url, "resilience": {"jitter_factor": -0.01}}),
            "resilience.jitter_factor",
        ),
        (
            json!({"url": url, "resilience": {"jitter_factor": 1.01}}),
            "resilience.jitter_factor",
        ),
        (
            json!({"url": url, "resilience": {"jitter_factor": 1.5}}),
            "resilience.jitter_factor",
        ),
        (
            json!({"url": url, "resilience": {"max_retries": 0}}),
            "resilience.max_retries",
        ),
        (
            json!({"url": url, "resilience": {"initial_backoff_ms": 0}}),
            "resilience.initial_backoff_ms",
        ),
        (
            json!({"url": url, "resilience": {"max_backoff_ms": 0}}),
            "resilience.max_backoff_ms",
        ),
        (
            json!({"url": url, "resilience": {"initial_backoff_ms": 500, "max_backoff_ms": 100}}),
            "resilience.max_backoff_ms",
        ),
        (
            json!({"url": url, "resilience": {"max_backoff_ms": 10}}),
            "resilience.max_backoff_ms",
        ),
        (
            json!({"url": url, "resilience": {"initial_backoff_ms": 30_001}}),
            "resilience.max_backoff_ms",
        ),
    ];
    for (body, field) in refused_json {
        let spec: WorkerSpec = serde_json::from_value(body.clone()).expect("valid JSON spec");
        let err = service
            .create_worker(spec)
            .await
            .expect_err(&body.to_string());
        assert!(
            matches!(err, WorkerServiceError::BadRequest { .. }),
            "{body}: {err}"
        );
        assert!(err.to_string().contains(field), "{body}: {err}");
    }

    // Non-finite floats constructed programmatically also fail loudly with 400.
    for (bad_backoff, bad_jitter, field) in [
        (Some(f32::NAN), None, "resilience.backoff_multiplier"),
        (Some(f32::INFINITY), None, "resilience.backoff_multiplier"),
        (
            Some(f32::NEG_INFINITY),
            None,
            "resilience.backoff_multiplier",
        ),
        (None, Some(f32::NAN), "resilience.jitter_factor"),
        (None, Some(f32::INFINITY), "resilience.jitter_factor"),
        (None, Some(f32::NEG_INFINITY), "resilience.jitter_factor"),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.resilience.backoff_multiplier = bad_backoff;
        spec.resilience.jitter_factor = bad_jitter;
        let err = service
            .create_worker(spec)
            .await
            .expect_err("non-finite retry override must fail validation");
        assert!(
            matches!(err, WorkerServiceError::BadRequest { .. }),
            "{err}"
        );
        assert!(err.to_string().contains(field), "{err}");
    }

    // Valid, boundary, single-sided, and omitted retry overrides pass validate_spec.
    let accepted = [
        json!({"url": url}),
        json!({"url": url, "resilience": {"max_retries": 1, "backoff_multiplier": 1.0, "jitter_factor": 0.0, "initial_backoff_ms": 1, "max_backoff_ms": 1}}),
        json!({"url": url, "resilience": {"backoff_multiplier": 2.5, "jitter_factor": 1.0, "initial_backoff_ms": 50, "max_backoff_ms": 500}}),
        json!({"url": url, "resilience": {"initial_backoff_ms": 500}}),
        json!({"url": url, "resilience": {"initial_backoff_ms": 30_000}}),
        json!({"url": url, "resilience": {"max_backoff_ms": 50}}),
        json!({"url": url, "resilience": {"max_backoff_ms": 100}}),
    ];
    for body in accepted {
        let spec: WorkerSpec = serde_json::from_value(body.clone()).expect("valid JSON spec");
        assert!(
            matches!(
                service
                    .create_worker(spec)
                    .await
                    .expect_err("queue is uninitialized"),
                WorkerServiceError::QueueNotInitialized
            ),
            "{body} should pass validate_spec"
        );
    }

    // Single-sided overrides validate against the service's configured router retry bounds.
    let custom_router = RouterConfig {
        retry: RetryConfig {
            initial_backoff_ms: 200,
            max_backoff_ms: 1_000,
            ..RetryConfig::default()
        },
        ..RouterConfig::default()
    };
    let custom_service = WorkerService::new(
        Arc::new(WorkerRegistry::new()),
        Arc::new(std::sync::OnceLock::new()),
        custom_router,
    );
    for body in [
        json!({"url": url, "resilience": {"max_backoff_ms": 150}}),
        json!({"url": url, "resilience": {"initial_backoff_ms": 1_500}}),
    ] {
        let spec: WorkerSpec = serde_json::from_value(body.clone()).expect("valid JSON spec");
        let err = custom_service
            .create_worker(spec)
            .await
            .expect_err(&body.to_string());
        assert!(
            matches!(err, WorkerServiceError::BadRequest { .. }),
            "{body}: {err}"
        );
        assert!(
            err.to_string().contains("resilience.max_backoff_ms"),
            "{body}: {err}"
        );
    }
    for body in [
        json!({"url": url, "resilience": {"max_backoff_ms": 200}}),
        json!({"url": url, "resilience": {"initial_backoff_ms": 1_000}}),
    ] {
        let spec: WorkerSpec = serde_json::from_value(body.clone()).expect("valid JSON spec");
        assert!(
            matches!(
                custom_service
                    .create_worker(spec)
                    .await
                    .expect_err("queue is uninitialized"),
                WorkerServiceError::QueueNotInitialized
            ),
            "{body} should pass validate_spec against custom router retry bounds"
        );
    }
}

#[tokio::test]
async fn update_worker_refuses_a_cost_or_labels_the_routers_cannot_read() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "grpc://10.0.0.5:8000", Some("m"));
    let id = registry.reserve_id_for_url("grpc://10.0.0.5:8000");
    let service = make_service(Arc::clone(&registry));
    for body in [
        json!({"cost": 0}),
        json!({"cost": -2.0}),
        json!({"labels": {"supports_vision": "yes"}}),
        json!({"labels": {"max_running_requests": "many"}}),
    ] {
        let update: WorkerUpdateRequest =
            serde_json::from_value(body.clone()).expect("an update the type takes");
        let err = service
            .update_worker(id.as_str(), update)
            .await
            .expect_err(&body.to_string());
        assert!(
            matches!(err, WorkerServiceError::BadRequest { .. }),
            "{body}: {err}"
        );
    }
    let update: WorkerUpdateRequest =
        serde_json::from_value(json!({"cost": 1.5, "labels": {"max_running_requests": "64"}}))
            .expect("a valid update");
    assert!(matches!(
        service
            .update_worker(id.as_str(), update)
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
}

#[test]
fn the_early_cap_check_counts_the_labels_the_merge_leaves() {
    let mut full: HashMap<String, String> = (1..MAX_WORKER_LABELS)
        .map(|i| (format!("k{i}"), "v".to_string()))
        .collect();
    full.insert("max_num_seqs".to_string(), "256".to_string());
    assert_eq!(full.len(), MAX_WORKER_LABELS);
    let swap = HashMap::from([("max_running_requests".to_string(), "512".to_string())]);
    assert!(validate_merged_labels(&full, &swap).is_ok());
    assert_eq!(merge_labels(&full, &swap).len(), MAX_WORKER_LABELS);
    let new_key = HashMap::from([("k_new".to_string(), "v".to_string())]);
    let message = validate_merged_labels(&full, &new_key)
        .expect_err("a 129th label")
        .to_string();
    assert!(
        message.contains("129 labels on the worker after this update (128 now, 1 new)"),
        "{message}"
    );
    assert!(
        message.contains("new); at most 128 are accepted"),
        "{message}"
    );
}

#[tokio::test]
async fn update_worker_holds_the_label_cap_over_the_merged_labels() {
    let registry = Arc::new(WorkerRegistry::new());
    let full: HashMap<String, String> = (0..MAX_WORKER_LABELS)
        .map(|i| (format!("k{i}"), "v".to_string()))
        .collect();
    let worker = BasicWorkerBuilder::new("grpc://10.0.0.6:8000")
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("m"))
        .labels(full)
        .build();
    registry.register(Arc::new(worker)).unwrap();
    let id = registry.reserve_id_for_url("grpc://10.0.0.6:8000");
    let service = make_service(Arc::clone(&registry));
    let one_more: WorkerUpdateRequest =
        serde_json::from_value(json!({"labels": {"k_new": "v"}})).expect("an update");
    let err = service
        .update_worker(id.as_str(), one_more)
        .await
        .expect_err("a 129th label");
    assert!(
        matches!(&err, WorkerServiceError::BadRequest { message } if message.contains("129 labels on the worker")),
        "{err}"
    );
    let rewrite: WorkerUpdateRequest =
        serde_json::from_value(json!({"labels": {"k0": "w", "k1": "w"}})).expect("an update");
    assert!(matches!(
        service
            .update_worker(id.as_str(), rewrite)
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
}

#[tokio::test]
async fn update_worker_over_the_cap_takes_a_rewrite_through_the_endpoint() {
    let registry = Arc::new(WorkerRegistry::new());
    let over: HashMap<String, String> = (0..MAX_WORKER_LABELS + 20)
        .map(|i| (format!("k{i}"), "v".to_string()))
        .collect();
    let worker = BasicWorkerBuilder::new("grpc://10.0.0.7:8000")
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("m"))
        .labels(over)
        .build();
    registry.register(Arc::new(worker)).unwrap();
    let id = registry.reserve_id_for_url("grpc://10.0.0.7:8000");
    let service = make_service(Arc::clone(&registry));
    let rewrite: WorkerUpdateRequest =
        serde_json::from_value(json!({"labels": {"k3": "w"}})).expect("an update");
    assert!(matches!(
        service
            .update_worker(id.as_str(), rewrite)
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
    let adds: WorkerUpdateRequest =
        serde_json::from_value(json!({"labels": {"k_new": "v"}})).expect("an update");
    let err = service
        .update_worker(id.as_str(), adds)
        .await
        .expect_err("a new key on a worker over the cap");
    assert!(
        matches!(&err, WorkerServiceError::BadRequest { message } if message.contains("149 labels on the worker") && message.contains("1 new")),
        "{err}"
    );
}

#[tokio::test]
async fn a_label_under_the_discovery_prefix_is_refused_on_post_put_and_patch() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "grpc://10.0.0.8:8000", Some("m"));
    let id = registry.reserve_id_for_url("grpc://10.0.0.8:8000");
    let service = make_service(Arc::clone(&registry));
    let refused = |err: WorkerServiceError, key: &str| {
        assert!(
            matches!(&err, WorkerServiceError::BadRequest { message }
                if message.contains(&format!("'{key}'"))
                    && message.contains("reserved for worker discovery")),
            "{key}: {err}"
        );
    };
    for key in [
        "smg.ai/discovery-provider",
        "smg.ai/discovery-id",
        "smg.ai/discovery-spec-hash",
        "smg.ai/discovery-anything",
    ] {
        let labels = json!({ key: "file" });
        let post: WorkerSpec =
            serde_json::from_value(json!({"url": "grpc://10.0.0.9:8000", "labels": labels}))
                .expect("a spec");
        refused(service.create_worker(post).await.expect_err("POST"), key);
        let put: WorkerSpec =
            serde_json::from_value(json!({"url": "grpc://10.0.0.8:8000", "labels": labels}))
                .expect("a spec");
        refused(
            service
                .replace_worker(id.as_str(), put)
                .await
                .expect_err("PUT"),
            key,
        );
        let patch: WorkerUpdateRequest =
            serde_json::from_value(json!({ "labels": labels })).expect("an update");
        refused(
            service
                .update_worker(id.as_str(), patch)
                .await
                .expect_err("PATCH"),
            key,
        );
    }
    let lookalikes = json!({
        "smg.ai/discovery": "v",
        "smg.ai/discoveryid": "v",
        "x/smg.ai/discovery-id": "v",
    });
    let post: WorkerSpec =
        serde_json::from_value(json!({"url": "grpc://10.0.0.9:8000", "labels": lookalikes}))
            .expect("a spec");
    assert!(matches!(
        service
            .create_worker(post)
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
}

fn service_with_live_queue(
    capacity: usize,
) -> (
    Arc<AppContext>,
    Arc<JobQueue>,
    Arc<WorkerRegistry>,
    WorkerService,
) {
    use std::sync::OnceLock;

    use crate::workflow::WorkflowEngines;

    let registry = Arc::new(WorkerRegistry::new());
    let router_config = RouterConfig::default();
    let context = app_context_for_tests(router_config.clone(), Arc::clone(&registry));
    assert!(context
        .workflow_engines
        .set(WorkflowEngines::new(&router_config))
        .is_ok());
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: capacity,
            max_concurrent_jobs: 4,
        },
        Arc::downgrade(&context),
    );
    assert!(context.worker_job_queue.set(Arc::clone(&queue)).is_ok());
    let held = Arc::new(OnceLock::new());
    assert!(held.set(Arc::clone(&queue)).is_ok());
    let service = WorkerService::new(Arc::clone(&registry), held, router_config);
    (context, queue, registry, service)
}

async fn wait_for_rebuild(
    registry: &WorkerRegistry,
    queue: &JobQueue,
    url: &str,
    before_rev: u64,
) -> Arc<dyn Worker> {
    use std::time::Duration;

    use tokio::time::{sleep, Instant};

    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(worker) = registry.get_by_url(url) {
            if worker.revision() > before_rev {
                return worker;
            }
        }
        if let Some(status) = queue.get_status(url) {
            assert_ne!(status.status, "failed", "{url}: {status:?}");
        }
        assert!(
            Instant::now() < deadline,
            "{url} stayed at revision {before_rev}; job={:?}",
            queue.get_status(url)
        );
        sleep(Duration::from_millis(10)).await;
    }
}

#[cfg(all(feature = "provider-anthropic", feature = "provider-openai"))]
#[tokio::test]
async fn the_labels_a_read_of_a_discovered_proxy_shows_are_taken_by_put_and_patch() {
    use openai_protocol::worker::{ProviderType, WorkerModels};
    use smg_worker::{identity::basic::RuntimeType, labels::DECLARED_PROVIDER_LABEL};

    let (_context, queue, registry, service) = service_with_live_queue(16);
    let claude = ModelCard::new("claude-x").with_provider(ProviderType::Anthropic);
    let gpt = ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI);
    let declared = WorkerModels::from(vec![claude.clone()]);
    let mixed = vec![claude.clone(), gpt.clone()];
    let register = |url: &str, found: Vec<ModelCard>, decl: &WorkerModels| {
        let proxy = BasicWorkerBuilder::new(url)
            .runtime_type(RuntimeType::External)
            .models(found)
            .discovered_models(true)
            .declared_models(decl)
            .build();
        let id = registry.register(Arc::new(proxy)).expect("registered");
        let rev = registry.get_by_url(url).expect("present").revision();
        (service.get_worker(id.as_str()).expect("a read").0, rev)
    };
    let (r0, rev0) = register("http://10.0.0.20:8000", mixed.clone(), &declared);
    let (r1, rev1) = register("http://10.0.0.21:8000", mixed.clone(), &declared);
    let (r2, rev2) = register("http://10.0.0.22:8000", mixed.clone(), &declared);
    let (r3, rev3) = register("http://10.0.0.23:8000", mixed.clone(), &declared);
    let (r4, rev4) = register(
        "http://10.0.0.24:8000",
        vec![claude.clone()],
        &WorkerModels::Wildcard,
    );
    let (r5, rev5) = register(
        "http://10.0.0.26:8000",
        vec![claude],
        &WorkerModels::Wildcard,
    );
    let (r6, rev6) = register("http://10.0.0.27:8000", mixed, &declared);
    assert_eq!(
        r0.spec
            .labels
            .get(DECLARED_PROVIDER_LABEL)
            .map(String::as_str),
        Some("anthropic")
    );
    assert_eq!(
        r4.spec
            .labels
            .get(DECLARED_PROVIDER_LABEL)
            .map(String::as_str),
        Some("")
    );

    let mut echo_put = (*r0.spec).clone();
    echo_put.priority = 25;
    let mut changed_put = (*r1.spec).clone();
    changed_put.priority = 25;
    changed_put.models = WorkerModels::from(vec![gpt]);
    let mut echo_empty_put = (*r4.spec).clone();
    echo_empty_put.priority = 25;
    let mut label_free_put = (*r5.spec).clone();
    label_free_put.priority = 25;
    label_free_put.labels.clear();
    let mut other_mark_put = (*r6.spec).clone();
    other_mark_put.priority = 25;
    other_mark_put
        .labels
        .insert(DECLARED_PROVIDER_LABEL.to_owned(), "openai".to_owned());
    let patch = |labels| {
        serde_json::from_value(json!({ "priority": 25, "labels": labels })).expect("an update")
    };

    let jobs = [
        (
            "PUT echoing read with standing mark",
            &r0,
            rev0,
            service.replace_worker(&r0.id, echo_put).await,
            Some(ProviderType::Anthropic),
        ),
        (
            "PUT with changed models declares anew",
            &r1,
            rev1,
            service.replace_worker(&r1.id, changed_put).await,
            Some(ProviderType::OpenAI),
        ),
        (
            "PATCH sending back read labels",
            &r2,
            rev2,
            service
                .update_worker(&r2.id, patch(json!(r2.spec.labels)))
                .await,
            Some(ProviderType::Anthropic),
        ),
        (
            "PATCH with a client's own mark changes nothing",
            &r3,
            rev3,
            service
                .update_worker(&r3.id, patch(json!({ DECLARED_PROVIDER_LABEL: "openai" })))
                .await,
            Some(ProviderType::Anthropic),
        ),
        (
            "PUT echoing read with standing empty mark",
            &r4,
            rev4,
            service.replace_worker(&r4.id, echo_empty_put).await,
            None,
        ),
        (
            "PUT without mark declares matching cards anew",
            &r5,
            rev5,
            service.replace_worker(&r5.id, label_free_put).await,
            Some(ProviderType::Anthropic),
        ),
        (
            "PUT with another mark ignores it and declares anew",
            &r6,
            rev6,
            service.replace_worker(&r6.id, other_mark_put).await,
            None,
        ),
    ];
    let mut wrong = Vec::new();
    for (case, info, rev, answer, expected) in jobs {
        assert!(
            answer.is_ok(),
            "{case}: {}",
            answer.err().map(|err| err.to_string()).unwrap_or_default()
        );
        let rebuilt = wait_for_rebuild(&registry, &queue, &info.spec.url, rev).await;
        assert_eq!(rebuilt.priority(), 25, "{case}");
        if rebuilt.registered_provider() != expected.as_ref() {
            wrong.push((case, rebuilt.registered_provider().cloned(), expected));
        }
    }
    assert_eq!(wrong, []);
}

#[tokio::test]
async fn the_declared_provider_label_is_not_counted_against_the_label_cap() {
    use openai_protocol::worker::{ProviderType, WorkerModels};
    use smg_worker::{identity::basic::RuntimeType, labels::DECLARED_PROVIDER_LABEL};
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use crate::workflow::steps::{
        create_worker_update_workflow_data, FindWorkerToUpdateStep, UpdateWorkerPropertiesStep,
    };

    let (context, queue, registry, service) = service_with_live_queue(10);
    let url = "http://10.0.0.25:8000";
    let card = ModelCard::new("claude-x").with_provider(ProviderType::Anthropic);
    let declared = WorkerModels::from(vec![card.clone()]);
    let almost_full: HashMap<String, String> = (0..MAX_WORKER_LABELS - 1)
        .map(|i| (format!("k{i}"), "v".to_string()))
        .collect();
    let proxy = BasicWorkerBuilder::new(url)
        .runtime_type(RuntimeType::External)
        .models(vec![card])
        .discovered_models(true)
        .declared_models(&declared)
        .labels(almost_full)
        .build();
    assert_eq!(proxy.metadata().spec.labels.len(), MAX_WORKER_LABELS);
    let existing = proxy.metadata().spec.labels.clone();
    let id = registry.register(Arc::new(proxy)).expect("registered");
    let before_rev = registry.get_by_url(url).expect("present").revision();

    let to_128: WorkerUpdateRequest =
        serde_json::from_value(json!({ "labels": { "k_128": "v" } })).expect("an update");
    let admin_128 =
        validate_merged_labels(&existing, &HashMap::from([("k_128".into(), "v".into())]))
            .err()
            .map(|e| e.to_string());
    let data = create_worker_update_workflow_data(
        url.to_owned(),
        to_128,
        Arc::clone(&context),
        WorkerJobAsker::Api,
    );
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        FindWorkerToUpdateStep
            .execute(&mut ctx)
            .await
            .expect("find"),
        StepResult::Success
    );
    let step_128 = UpdateWorkerPropertiesStep
        .execute(&mut ctx)
        .await
        .err()
        .map(|e| e.to_string());
    assert_eq!(
        (admin_128, step_128),
        (None, None),
        "128th client label beside the mark must pass both merge checks"
    );

    let at_128 = wait_for_rebuild(&registry, &queue, url, before_rev).await;
    assert_eq!(at_128.metadata().spec.labels.len(), MAX_WORKER_LABELS + 1);
    assert!(at_128
        .metadata()
        .spec
        .labels
        .contains_key(DECLARED_PROVIDER_LABEL));
    assert_eq!(at_128.registered_provider(), Some(&ProviderType::Anthropic));

    let mut full = at_128.metadata().spec.labels.clone();
    assert!(validate_labels(&full).is_ok());
    full.insert("k_129".to_owned(), "v".to_owned());
    let err = validate_labels(&full)
        .expect_err("129 client labels")
        .to_string();
    assert!(err.contains("129 labels; at most 128"), "{err}");

    let to_129: WorkerUpdateRequest =
        serde_json::from_value(json!({ "labels": { "k_129": "v" } })).expect("an update");
    let err = service
        .update_worker(id.as_str(), to_129.clone())
        .await
        .expect_err("129th client label refused by admin");
    assert!(
        err.to_string()
            .contains("129 labels on the worker after this update (128 now, 1 new)"),
        "{err}"
    );

    let data = create_worker_update_workflow_data(
        url.to_owned(),
        to_129,
        Arc::clone(&context),
        WorkerJobAsker::Api,
    );
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        FindWorkerToUpdateStep
            .execute(&mut ctx)
            .await
            .expect("find"),
        StepResult::Success
    );
    let err = UpdateWorkerPropertiesStep
        .execute(&mut ctx)
        .await
        .expect_err("129th client label refused by queued step")
        .to_string();
    assert!(
        err.contains("129 labels on worker") && err.contains("(128 now, 1 new)"),
        "{err}"
    );
}

#[tokio::test]
async fn a_probe_delay_past_the_schedules_bound_is_refused_on_post_put_and_patch() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "grpc://10.0.0.8:8000", Some("m"));
    let id = registry.reserve_id_for_url("grpc://10.0.0.8:8000");
    let service = make_service(Arc::clone(&registry));
    for field in ["check_interval_secs", "timeout_secs"] {
        let refused = |err: WorkerServiceError, verb: &str| {
            assert!(
                matches!(&err, WorkerServiceError::BadRequest { message }
                    if message.contains(&format!("health.{field} is"))),
                "{verb} {field}: {err}"
            );
        };
        for secs in [946_080_001, u64::MAX] {
            let health = json!({ field: secs });
            let post: WorkerSpec =
                serde_json::from_value(json!({"url": "grpc://10.0.0.9:8000", "health": health}))
                    .expect("a spec");
            refused(service.create_worker(post).await.expect_err("POST"), "POST");
            let put: WorkerSpec =
                serde_json::from_value(json!({"url": "grpc://10.0.0.8:8000", "health": health}))
                    .expect("a spec");
            refused(
                service
                    .replace_worker(id.as_str(), put)
                    .await
                    .expect_err("PUT"),
                "PUT",
            );
            let patch: WorkerUpdateRequest =
                serde_json::from_value(json!({ "health": health })).expect("an update");
            refused(
                service
                    .update_worker(id.as_str(), patch)
                    .await
                    .expect_err("PATCH"),
                "PATCH",
            );
        }
        let longest: WorkerSpec = serde_json::from_value(json!({
            "url": "grpc://10.0.0.9:8000",
            "health": { field: 946_080_000_u64 }
        }))
        .expect("a spec");
        assert!(matches!(
            service
                .create_worker(longest)
                .await
                .expect_err("queue is uninitialized"),
            WorkerServiceError::QueueNotInitialized
        ));
    }
}

#[tokio::test]
async fn a_keyed_grpc_worker_requires_a_grpc_url_on_post_put_and_patch() {
    use openai_protocol::worker::ConnectionMode;

    let registry = Arc::new(WorkerRegistry::new());
    let url = "engine:50051";
    let bare = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .build();
    registry.register(Arc::new(bare)).expect("bare gRPC worker");
    let id = registry.reserve_id_for_url(url);
    let dial_url = "http://scheduler:50051";
    let scheduler = BasicWorkerBuilder::new(dial_url)
        .connection_mode(ConnectionMode::Grpc)
        .build();
    registry.register(Arc::new(scheduler)).expect("scheduler");
    let scheduler_id = registry.reserve_id_for_url(dial_url);
    let group_url = "http://group:50051";
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(group_url)
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(rank, 2)
            .build();
        registry.register(Arc::new(worker)).expect("a rank");
    }
    let group_id = registry.reserve_id_for_url(group_url);
    let service = make_service(registry);
    let keyed = |url: &str| {
        let mut spec = worker_spec(url);
        spec.api_key = Some("worker-secret".to_owned());
        spec
    };
    let patch = || serde_json::from_value(json!({"api_key": "worker-secret"})).expect("PATCH");
    let mut declared = keyed(dial_url);
    declared.connection_mode = ConnectionMode::Grpc;
    let mut ranked = keyed("grpc://other:50051@0");
    ranked.dp_base_url = Some("http://other:50051".to_owned());
    for error in [
        service
            .create_worker(ranked)
            .await
            .expect_err("POST with an HTTP dial URL"),
        service
            .replace_worker(id.as_str(), keyed(url))
            .await
            .expect_err("PUT"),
        service
            .update_worker(id.as_str(), patch())
            .await
            .expect_err("PATCH"),
        service
            .replace_worker(scheduler_id.as_str(), declared)
            .await
            .expect_err("PUT with a gRPC dial URL"),
        service
            .update_worker(scheduler_id.as_str(), patch())
            .await
            .expect_err("PATCH with a gRPC dial URL"),
        service
            .replace_worker(scheduler_id.as_str(), keyed(dial_url))
            .await
            .expect_err("PUT that omits the mode of a gRPC worker"),
        service
            .update_worker(group_id.as_str(), patch())
            .await
            .expect_err("PATCH of a gRPC data-parallel group"),
    ] {
        assert_eq!(error.status_code(), StatusCode::BAD_REQUEST, "{error}");
        assert!(
            error.to_string().contains("explicit grpc:// URL"),
            "{error}"
        );
        assert!(!error.to_string().contains("worker-secret"));
    }
    for url in ["https://other:50051", "grpc://other:50051"] {
        assert!(matches!(
            service.create_worker(keyed(url)).await,
            Err(WorkerServiceError::QueueNotInitialized)
        ));
    }
}

#[tokio::test]
async fn malformed_grpc_keys_reach_neither_reservations_nor_jobs() {
    use openai_protocol::worker::ConnectionMode;

    use crate::app_context::testing::create_test_app_context;

    let context = create_test_app_context();
    let (queue, mut next) = QueueTest::recording(&context);
    context.worker_job_queue.set(queue).expect("empty queue");
    let registry = &context.worker_registry;
    let service = &context.worker_service;
    let new = "grpc://new:50051";
    let live = "grpc://live:50051";
    let worker = BasicWorkerBuilder::new(live)
        .connection_mode(ConnectionMode::Grpc)
        .api_key("working")
        .build();
    let id = registry.register(Arc::new(worker)).expect("live worker");
    for key in ["secret ", "secret\t", "sec\nret", "secret\u{7f}"] {
        let spec = |url: &str| {
            let mut spec = worker_spec(url);
            spec.api_key = Some(key.to_owned());
            spec
        };
        let patch = serde_json::from_value(json!({"api_key": key})).expect("PATCH");
        for error in [
            service.create_worker(spec(new)).await.expect_err("POST"),
            service
                .replace_worker(id.as_str(), spec(live))
                .await
                .expect_err("PUT"),
            service
                .update_worker(id.as_str(), patch)
                .await
                .expect_err("PATCH"),
        ] {
            assert_eq!(error.status_code(), StatusCode::BAD_REQUEST, "{error}");
            assert!(error.to_string().contains("gRPC header"), "{error}");
            assert!(!error.to_string().contains("sec"));
        }
        assert!(registry.get_id_by_url_or_reservation(new).is_none());
        assert!(next().is_none());
    }
}

#[tokio::test]
async fn a_grpc_key_patch_is_checked_before_queueing() {
    use openai_protocol::worker::ConnectionMode;

    let registry = Arc::new(WorkerRegistry::new());
    let url = "grpc://encoder:50051";
    let rank = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Grpc)
        .dp_config(1, 2)
        .api_key("working")
        .build();
    let rank_id = registry.register(Arc::new(rank)).expect("rank");
    let group_id = registry.reserve_id_for_url(url);
    let bare_group_id = registry.reserve_id_for_url("encoder:50051");
    let http_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://encoder:50051").build(),
        ))
        .expect("HTTP worker");
    assert_eq!(
        registry.get_id_by_url("encoder:50051"),
        Some(http_id.clone())
    );
    let zmq = BasicWorkerBuilder::new("tcp://scheduler:50052")
        .connection_mode(ConnectionMode::Zmq)
        .build();
    let zmq_id = registry.register(Arc::new(zmq)).expect("ZMQ worker");
    let service = make_service(registry);
    for (id, needs_grpc_header) in [
        (rank_id, true),
        (group_id, true),
        (bare_group_id, true),
        (http_id, false),
        (zmq_id, false),
    ] {
        for (key, valid) in [
            ("replacement ", false),
            ("replacement\t", false),
            ("replacement\n", false),
            ("replacement\u{7f}", false),
            ("replacement", true),
            ("", true),
        ] {
            let patch = serde_json::from_value(json!({"api_key": key})).expect("PATCH");
            let error = service
                .update_worker(id.as_str(), patch)
                .await
                .expect_err("no job queue");
            if valid || !needs_grpc_header {
                assert!(matches!(error, WorkerServiceError::QueueNotInitialized));
            } else {
                assert_eq!(error.status_code(), StatusCode::BAD_REQUEST, "{error}");
                assert!(error.to_string().contains("gRPC header"), "{error}");
                assert!(!error.to_string().contains("replacement"));
            }
        }
    }
}

/// A discovered worker's spec and labels are changed at its discovery
/// source: a PUT of it is a 409 naming its provider, whatever the body —
/// the worker's own spec sent back included — and so is a PATCH that
/// carries labels, reserved ones included. A PATCH of what no provider
/// publishes, and a DELETE, are taken (the provider adds a deleted
/// worker back while it still publishes it).
#[tokio::test]
async fn put_and_a_label_patch_of_a_discovered_worker_are_refused_naming_its_provider() {
    let registry = Arc::new(WorkerRegistry::new());
    let url = "https://10.0.0.10:8000";
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .model(ModelCard::new("m"))
        .label(DISCOVERY_PROVIDER_LABEL, "consul")
        .label("smg.ai/discovery-id", "node-1:8000")
        .build();
    registry.register(Arc::new(worker)).unwrap();
    let id = registry.reserve_id_for_url(url);
    let service = make_service(Arc::clone(&registry));
    let owned = |err: WorkerServiceError| {
        assert_eq!(err.status_code(), StatusCode::CONFLICT, "{err}");
        assert_eq!(err.error_code(), "WORKER_DISCOVERY_OWNED");
        let message = err.to_string();
        assert!(message.contains("'consul' discovery provider"), "{message}");
        assert!(message.contains("discovery source"), "{message}");
    };
    let own_spec = (*registry.get(&id).expect("registered").metadata().spec).clone();
    for put in [worker_spec(url), own_spec] {
        owned(
            service
                .replace_worker(id.as_str(), put)
                .await
                .expect_err("PUT"),
        );
    }
    for body in [
        json!({"labels": {"env": "prod"}}),
        json!({"priority": 5, "labels": {"env": "prod"}}),
        json!({"labels": {DISCOVERY_PROVIDER_LABEL: "file"}}),
    ] {
        let patch: WorkerUpdateRequest = serde_json::from_value(body).expect("an update");
        owned(
            service
                .update_worker(id.as_str(), patch)
                .await
                .expect_err("PATCH"),
        );
    }
    for body in [
        json!({"priority": 5}),
        json!({"cost": 2.0}),
        json!({"api_key": "rotated"}),
        json!({"health": {"timeout_secs": 9}}),
    ] {
        let patch: WorkerUpdateRequest = serde_json::from_value(body.clone()).expect("an update");
        assert!(
            matches!(
                service.update_worker(id.as_str(), patch).await,
                Err(WorkerServiceError::QueueNotInitialized)
            ),
            "{body} reaches the queue"
        );
    }
    assert!(matches!(
        service
            .delete_worker(id.as_str())
            .await
            .expect_err("queue is uninitialized"),
        WorkerServiceError::QueueNotInitialized
    ));
}

#[test]
fn a_rejected_label_key_is_shown_truncated() {
    let long = "k".repeat(1 << 20);
    let labels: HashMap<String, String> = [(long.clone(), "v".to_string())].into();
    let err = validate_labels(&labels).expect_err("a key over the cap");
    let WorkerServiceError::BadRequest { message } = err else {
        panic!("expected a bad request, got {err}");
    };
    assert!(message.len() < 512, "{} bytes", message.len());
    assert!(
        message.contains(&format!("({} bytes)", long.len())),
        "{message}"
    );
    let short: HashMap<String, String> = [("has space".to_string(), "v".to_string())].into();
    let err = validate_labels(&short).expect_err("a key with a space");
    assert!(err.to_string().contains("\"has space\""), "{err}");
}

#[test]
fn a_set_of_shadow_workers_has_a_name() {
    let named = |name: &str| HashMap::from([(SHADOW_LABEL.to_string(), name.to_string())]);
    validate_labels(&named("new")).expect("a set's name");
    let err = validate_labels(&named("")).expect_err("an empty name");
    assert!(err.to_string().contains("must name"), "{err}");
}

#[test]
fn list_workers_by_origin_tells_local_from_discovered() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, "http://local:30000", None);
    let discovered: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://discovered:30000")
            .worker_type(WorkerType::Regular)
            .label(DISCOVERY_PROVIDER_LABEL, "file")
            .build(),
    );
    registry.register(discovered).unwrap();
    let service = make_service(registry);
    let urls = |result: ListWorkersResult| -> Vec<String> {
        result.workers.iter().map(|w| w.spec.url.clone()).collect()
    };

    assert_eq!(
        urls(service.list_workers(None, Some(WorkerListOrigin::Local))),
        ["http://local:30000"],
        "local: the worker the API registered"
    );
    assert_eq!(
        urls(service.list_workers(None, Some(WorkerListOrigin::Discovery))),
        ["http://discovered:30000"],
        "discovery: the worker a provider owns"
    );
    assert_eq!(service.list_workers(None, None).total, 2, "no origin: both");
}

#[tokio::test]
async fn the_reads_of_a_worker_show_an_address_that_is_not_plain_in_the_log_form() {
    let registry = Arc::new(WorkerRegistry::new());
    let live = "http://name:made-up@10.0.0.5:8000";
    register_worker(&registry, live, None);
    let queue = JobQueue::new(JobQueueConfig::default(), std::sync::Weak::new());
    assert!(queue.claim_if_idle(&registration(live)));
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(queue).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());

    let listed = service.list_workers(None, None);
    let id = listed.workers[0].id.clone();
    let read = service.get_worker(&id).expect("a read");
    let refused = service
        .create_worker(worker_spec(live))
        .await
        .expect_err("the address is registered")
        .to_string();
    let put = service
        .replace_worker(&id, worker_spec("http://10.0.0.6:8000"))
        .await
        .expect_err("a PUT with another address is refused")
        .to_string();

    assert_eq!(
        (
            listed.workers[0].spec.url.as_str(),
            read.0.spec.url.as_str()
        ),
        (live, live),
        "the load and the export read the registered address"
    );
    let mut written = Vec::new();
    for response in [listed.into_response(), read.into_response()] {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("a body");
        let body: serde_json::Value = serde_json::from_slice(&bytes).expect("a JSON body");
        let row = body.get("workers").map_or(&body, |rows| &rows[0]);
        written.push(row["url"].clone());
        written.extend(row["job_status"].get("worker_url").cloned());
    }
    let shown = worker_spec(live).redacted_url();
    assert_eq!(
        written,
        [json!(shown), json!(shown), json!(shown)],
        "url of the list's row, then url and job_status.worker_url of the read"
    );
    assert!(
        refused.contains(&shown) && !refused.contains("made-up"),
        "the refusal of a second registration: {refused}"
    );
    assert!(
        put.contains("URL mismatch") && !put.contains("10.0.0."),
        "the refusal of a PUT with another address names neither: {put}"
    );
}

fn register_ranks(registry: &WorkerRegistry, url: &str, ranks: usize) {
    for rank in 0..ranks {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("served"))
            .dp_config(rank, ranks)
            .build();
        registry
            .register(Arc::new(worker))
            .expect("a rank registers");
    }
}

#[tokio::test]
async fn a_late_patch_over_a_waiting_or_queued_post_still_blocks_a_duplicate_and_get_shows_pending()
{
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    use crate::workflow::WorkflowEngines;

    let registry = Arc::new(WorkerRegistry::new());
    let router_config = RouterConfig::default();
    let context = app_context_for_tests(router_config.clone(), Arc::clone(&registry));
    assert!(context
        .workflow_engines
        .set(WorkflowEngines::new(&router_config))
        .is_ok());
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 2,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&context),
    );
    assert!(context.worker_job_queue.set(Arc::clone(&queue)).is_ok());

    // Occupy the dispatcher's semaphore wait so rx stops draining and reserve_slot fills capacity.
    queue
        .submit(registration("http://dispatcher-blocker:8000"))
        .await
        .expect("blocker submits");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while queue.get_load_info().0 > 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "dispatcher did not pull blocker from channel"
        );
        tokio::task::yield_now().await;
    }

    let held = Arc::new(std::sync::OnceLock::new());
    assert!(held.set(Arc::clone(&queue)).is_ok());
    let service = WorkerService::new(Arc::clone(&registry), held, router_config);

    let url = "grpc://user:secret@10.0.0.52:8000";
    register_worker(&registry, url, Some("m"));
    let old_id = registry.get_id_by_url(url).expect("live worker id");

    let slot1 = QueueTest::reserve_slot(&queue)
        .await
        .expect("slot 1 reserved");
    let slot2 = QueueTest::reserve_slot(&queue)
        .await
        .expect("slot 2 reserved");

    let patch_body = || -> WorkerUpdateRequest {
        serde_json::from_value(json!({"priority": 2})).expect("valid patch")
    };
    let mut patch = Box::pin(service.update_worker(old_id.as_str(), patch_body()));
    assert!(
        poll_fn(|cx| Poll::Ready(patch.as_mut().poll(cx)))
            .await
            .is_pending(),
        "PATCH parks while queue is full"
    );

    assert!(registry.remove(&old_id).is_some());

    let mut first_post = Box::pin(service.create_worker(worker_spec(url)));
    assert!(
        poll_fn(|cx| Poll::Ready(first_post.as_mut().poll(cx)))
            .await
            .is_pending(),
        "first POST parks while queue is full"
    );
    let first_id = registry
        .get_id_by_url_or_reservation(url)
        .expect("first POST reserved an id");

    drop(slot1);
    patch.await.expect("late PATCH admits once slot 1 opens");

    // The first POST waits for its slot, then has it, then two of its ranks stand already.
    let mut waiting = Some((slot2, first_post));
    for (first, ranks) in [("waits", 0), ("is queued", 0), ("is queued", 2)] {
        if first == "is queued" {
            if let Some((slot, post)) = waiting.take() {
                drop(slot);
                let created = post.await.expect("first POST succeeds once slot 2 opens");
                assert_eq!(created.worker_id, first_id);
            }
        }
        register_ranks(&registry, url, ranks);
        // Polled once: the queue is full, so a POST that is let in would wait here for good.
        let mut second_post = Box::pin(service.create_worker(worker_spec(url)));
        let answer = poll_fn(|cx| Poll::Ready(second_post.as_mut().poll(cx))).await;
        let Poll::Ready(Err(refusal)) = answer else {
            panic!("a second POST is let in over one that {first}, with {ranks} ranks");
        };
        assert!(
            matches!(
                &refusal,
                WorkerServiceError::CreateInProgress {
                    worker_id: Some(id),
                    ..
                } if *id == first_id
            ),
            "a second POST meets the one that {first}, with {ranks} ranks: {refusal:?}"
        );
        let said = refusal.to_string();
        assert!(
            said.contains("grpc://***@10.0.0.52:8000") && !said.contains("secret"),
            "the refusal masks the address: {said}"
        );

        let mut patch = Box::pin(service.update_worker(first_id.as_str(), patch_body()));
        let answer = poll_fn(|cx| Poll::Ready(patch.as_mut().poll(cx))).await;
        assert!(
            matches!(
                answer,
                Poll::Ready(Err(WorkerServiceError::CreateInProgress { .. }))
            ),
            "a PATCH meets the POST that {first}"
        );
        let shown = service.get_worker(first_id.as_str()).map(|read| read.0);
        let shown = shown.ok().and_then(|worker| worker.job_status);
        assert_eq!(
            shown.map(|status| (status.job_type, status.status)),
            Some((Job::REGISTRATION_TYPE.to_string(), "pending".to_string())),
            "GET of the POST that {first}"
        );
    }

    // GET shows the registration that the 409 points to, whatever stands at the URL.
    let patch_entry = queue.get_status(url).expect("the PATCH's entry");
    assert_eq!(patch_entry.job_type, "UpdateWorker");
    let failed = |job_type| JobStatus::failed(job_type, url, "the worker left".to_string());
    for (entry, status) in [
        ("the PATCH's entry", Some(patch_entry)),
        ("a failed PATCH", Some(failed("UpdateWorker"))),
        ("a failed late PUT", Some(failed(Job::REGISTRATION_TYPE))),
        ("no entry", None),
    ] {
        let statuses = QueueTest::state(&queue).status_map;
        statuses.remove(url);
        if let Some(status) = status {
            statuses.insert(url.to_string(), status);
        }
        let shown = service
            .get_worker(first_id.as_str())
            .unwrap_or_else(|err| panic!("GET under {entry}: {err:?}"))
            .0
            .job_status
            .expect("a pending worker carries its job's status");
        assert_eq!(
            (shown.job_type.as_str(), shown.status.as_str()),
            (Job::REGISTRATION_TYPE, "pending"),
            "GET under {entry}"
        );
    }
}

/// A service over a queue of `capacity` slots that never runs a job, with its registry.
fn service_that_runs_no_job(
    capacity: usize,
) -> (
    Arc<AppContext>,
    Arc<JobQueue>,
    Arc<WorkerRegistry>,
    WorkerService,
) {
    use crate::workflow::WorkflowEngines;

    let registry = Arc::new(WorkerRegistry::new());
    let router_config = RouterConfig::default();
    let context = app_context_for_tests(router_config.clone(), Arc::clone(&registry));
    assert!(context
        .workflow_engines
        .set(WorkflowEngines::new(&router_config))
        .is_ok());
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: capacity,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&context),
    );
    let held = Arc::new(std::sync::OnceLock::new());
    assert!(held.set(Arc::clone(&queue)).is_ok());
    let service = WorkerService::new(Arc::clone(&registry), held, router_config);
    (context, queue, registry, service)
}

#[tokio::test]
async fn a_delete_during_a_registration_keeps_a_removal_of_its_ids_whole_group() {
    let (_context, queue, registry, service) = service_that_runs_no_job(10);
    let cases = [(0, false), (0, true), (2, false), (2, true)];
    for (port, (ranks, entry_gone)) in (8000..).zip(cases) {
        let case = format!("{ranks} ranks, entry gone: {entry_gone}");
        let url = format!("http://10.0.0.8:{port}");
        let id = registry.reserve_id_for_url(&url);
        let queued = queue.submit(registration(&url)).await;
        queued.expect("the registration is queued");
        register_ranks(&registry, &url, ranks);
        let state = QueueTest::state(&queue);
        // A late PATCH took the URL's entry and has ended.
        if entry_gone {
            state.status_map.remove(&url);
        }

        let deleted = service.delete_worker(id.as_str()).await;
        deleted.expect("the DELETE is admitted");
        assert_eq!(
            state.cancelled_before_start.contains(&id),
            !entry_gone,
            "{case}: the mark for a job that is still to start"
        );
        let kept = state.kept.get(&url).expect("the removal is kept");
        let Some(Job::RemoveWorker {
            expected_revisions: Some(pins),
            ..
        }) = kept.removals.front()
        else {
            panic!("{case}: the kept job is no pinned removal");
        };
        assert_eq!(
            *pins,
            HashMap::from([
                (id.as_str().to_string(), None),
                (WorkerRemovalRequest::group_pin(&id), None),
            ]),
            "{case}: the ranks that stand can be another registration's"
        );
    }
}

/// A group's `DELETE` is kept behind the job that holds the URL, and the ranks that it saw leave.
/// Whatever registers then came after the `DELETE`.
async fn a_kept_delete_takes_nothing_that_registers_after_it(holder: &'static str) {
    let url = "http://10.0.0.8:8000";
    for (later, new_ranks) in [("a startup", 2), ("a POST", 2), ("a POST", 0)] {
        let case = format!("behind {holder}, then {later} with {new_ranks} ranks");
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let ranks = || find_workers_by_url(&registry, url);
        let mut named = registry.reserve_id_for_url(url);
        register_ranks(&registry, url, 2);
        QueueTest::hold_url_for_tests(&queue, url, holder);
        let deleted = service.delete_worker(named.as_str()).await;
        deleted.expect("the DELETE is admitted");
        assert!(QueueTest::kept_for(&queue, url), "{case}");
        for rank in ranks() {
            registry.remove_by_url(rank.url());
        }

        if later == "a POST" {
            let posted = service.create_worker(worker_spec(url)).await;
            named = posted.expect("the POST is admitted").worker_id;
        }
        register_ranks(&registry, url, new_ranks);
        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(!QueueTest::kept_for(&queue, url), "{case}: it ran");
        assert_eq!(ranks().len(), new_ranks, "{case}");
        assert_eq!(
            registry.get_id_by_url_or_reservation(url),
            Some(named),
            "{case}"
        );
    }
}

#[tokio::test]
async fn a_second_delete_of_a_group_takes_nothing_that_registers_after_it() {
    a_kept_delete_takes_nothing_that_registers_after_it("RemoveWorker").await;
}

#[tokio::test]
async fn a_groups_delete_behind_a_patch_takes_nothing_that_registers_after_it() {
    a_kept_delete_takes_nothing_that_registers_after_it("UpdateWorker").await;
}

/// The removals of one URL that wait behind a job are merged into one. An older `DELETE` is kept, the
/// ranks that it saw leave, `later` registers the next group, and that one is deleted as well.
async fn a_kept_delete_hides_no_later_group_from_its_own_delete(later: WorkerRegistrationMode) {
    let url = "http://10.0.0.8:8000";
    let (context, queue, registry, service) = service_that_runs_no_job(10);
    let mut id = registry.reserve_id_for_url(url);
    register_ranks(&registry, url, 2);
    QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
    let deleted = service.delete_worker(id.as_str()).await;
    deleted.expect("the first DELETE is admitted");
    for rank in find_workers_by_url(&registry, url) {
        registry.remove_by_url(rank.url());
    }

    // The registration has its ranks and has not ended when the second DELETE comes.
    if matches!(later, WorkerRegistrationMode::CreateOnly) {
        let posted = service.create_worker(worker_spec(url)).await;
        id = posted.expect("the POST is admitted").worker_id;
    } else {
        let startup = Job::AddWorker {
            config: Box::new(worker_spec(url)),
            registration_mode: later,
            asker: WorkerJobAsker::Startup,
            expected_pool_tls_digest: None,
        };
        queue.submit(startup).await.expect("the startup is queued");
    }
    register_ranks(&registry, url, 2);
    let deleted = service.delete_worker(id.as_str()).await;
    deleted.expect("the second DELETE is admitted");
    let state = QueueTest::state(&queue);
    let removals = state.kept.get(url).map(|kept| kept.removals.len());
    assert_eq!(removals, Some(1), "one removal is kept for both");

    state.status_map.remove(url);
    let marks = state.cancelled_before_start;
    QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
    assert_eq!(find_workers_by_url(&registry, url).len(), 0);
    assert_eq!(registry.get_id_by_url_or_reservation(url), None);
    assert!(marks.is_empty(), "no job reads the mark any more");
}

#[tokio::test]
async fn a_kept_delete_of_one_group_hides_no_later_group_of_another_id() {
    a_kept_delete_hides_no_later_group_from_its_own_delete(WorkerRegistrationMode::CreateOnly)
        .await;
}

#[tokio::test]
async fn a_kept_delete_of_one_group_hides_no_later_group_of_the_same_id() {
    a_kept_delete_hides_no_later_group_from_its_own_delete(WorkerRegistrationMode::Upsert).await;
}

/// A failed registration keeps its failure for a reader of its id, then a `DELETE` sets its mark,
/// and the job ends while that `DELETE` runs.
#[tokio::test]
async fn a_delete_that_meets_the_end_of_a_failed_registration_leaves_no_failure() {
    use std::time::Duration;

    use crate::workflow::steps::shared::registration_hold;

    let url = "http://10.0.0.8:8000";
    let (_context, queue, registry, service) = service_that_runs_no_job(10);
    let id = registry.reserve_id_for_url(url);
    QueueTest::hold_url_for_tests(&queue, url, Job::REGISTRATION_TYPE);
    let state = QueueTest::state(&queue);
    let failure = JobStatus::failed(Job::REGISTRATION_TYPE, url, "refused".to_string());
    state.status_map.insert(id.as_str().to_string(), failure);
    let hold = registration_hold::place(id.as_str());
    let the_job_ends = async {
        let reached = tokio::time::timeout(Duration::from_secs(10), hold.reached.notified());
        reached.await.expect("the DELETE has set its mark");
        registry.release_reservation_if_id(url, &id);
        type Queue<'a> = QueueTest<'a, AppContext>;
        let (job, refused) = (Job::REGISTRATION_TYPE, Err("refused".to_string()));
        Queue::record_job_completion(job, url, Duration::ZERO, &refused, state.status_map);
        hold.release.notify_one();
    };
    let (deleted, ()) = tokio::join!(service.delete_worker(id.as_str()), the_job_ends);
    deleted.expect("the DELETE is admitted");

    // The last step of a job's end: its mark takes the failure along.
    if state.cancelled_before_start.remove(&id).is_some() {
        state.status_map.remove(id.as_str());
    }
    let shown = service.get_worker(id.as_str()).err();
    assert!(
        matches!(shown, Some(WorkerServiceError::NotFound { .. })),
        "the deleted registration still shows its failure"
    );
}

/// A registration's entry without its count is what a panic leaves (#14629).
#[tokio::test]
async fn a_delete_behind_a_panicked_registration_leaves_the_id_that_a_post_is_told() {
    let url = "http://10.0.0.8:8000";
    let (_context, queue, registry, service) = service_that_runs_no_job(10);
    let id = registry.reserve_id_for_url(url);
    QueueTest::hold_url_for_tests(&queue, url, Job::REGISTRATION_TYPE);
    let deleted = service.delete_worker(id.as_str()).await;
    deleted.expect("the DELETE is admitted");

    let shown = service.get_worker(id.as_str()).ok();
    let shown = shown.and_then(|read| read.0.job_status);
    assert_eq!(
        shown.map(|status| status.status).as_deref(),
        Some("processing"),
        "the id answers as long as the URL is blocked"
    );
    let refused = service.create_worker(worker_spec(url)).await;
    assert!(
        matches!(
            &refused,
            Err(WorkerServiceError::CreateInProgress {
                worker_id: Some(named),
                ..
            }) if *named == id
        ),
        "{refused:?}"
    );
}

#[tokio::test]
async fn a_delete_by_the_id_of_a_group_that_has_left_gives_the_id_back() {
    let url = "http://10.0.0.8:8000";
    for (holder, later_ranks) in [
        ("RemoveWorker", 0),
        ("RemoveWorker", 2),
        ("UpdateWorker", 0),
        ("UpdateWorker", 2),
    ] {
        let case = format!("behind {holder}, {later_ranks} ranks register after it");
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, holder);
        let deleted = service.delete_worker(id.as_str()).await;
        deleted.expect("the DELETE is admitted");
        assert!(QueueTest::kept_for(&queue, url), "{case}");
        register_ranks(&registry, url, later_ranks);

        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        let left = find_workers_by_url(&registry, url).len();
        assert_eq!(left, later_ranks, "{case}");
        let again = service.delete_worker(id.as_str()).await;
        assert_eq!(
            matches!(again, Err(WorkerServiceError::NotFound { .. })),
            later_ranks == 0,
            "{case}: {again:?}"
        );
    }
}

/// The registration of the id ends while the `DELETE` runs, and gives the id back.
#[tokio::test]
async fn a_delete_takes_no_worker_at_the_url_of_an_id_given_back_meanwhile() {
    use crate::workflow::steps::shared::registration_hold;

    let url = "http://10.0.0.8:8000";
    for (at_the_url, ranks) in [("a startup's ranks", 2), ("a retry's worker", 0)] {
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
        let hold = registration_hold::place(id.as_str());
        let given_back = async {
            let reached = hold.reached.notified();
            let reached = tokio::time::timeout(std::time::Duration::from_secs(10), reached);
            reached.await.expect("the DELETE has found its id");
            registry.release_reservation_if_id(url, &id);
            register_ranks(&registry, url, ranks);
            if ranks == 0 {
                register_worker(&registry, url, None);
            }
            hold.release.notify_one();
        };
        let (deleted, ()) = tokio::join!(service.delete_worker(id.as_str()), given_back);
        deleted.expect("the DELETE has nothing left to do");

        let stood = find_workers_by_url(&registry, url).len();
        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert_eq!(
            find_workers_by_url(&registry, url).len(),
            stood,
            "{at_the_url}"
        );
    }
}

#[tokio::test]
async fn a_post_dropped_in_its_wait_leaves_no_id_to_a_delete_or_a_retry() {
    use std::{future::Future, time::Duration};

    for entry_gone in [false, true] {
        let (_context, queue, registry, service) = service_that_runs_no_job(1);
        let blocker = queue.submit(registration("http://10.0.0.7:8000")).await;
        blocker.expect("the dispatcher's job");
        tokio::time::timeout(Duration::from_secs(5), async {
            while queue.get_load_info().0 > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the dispatcher takes its job");
        let slot = QueueTest::reserve_slot(&queue).await.expect("the slot");

        let url = "http://10.0.0.8:8000";
        let mut post = Box::pin(service.create_worker(worker_spec(url)));
        let waits =
            std::future::poll_fn(|cx| std::task::Poll::Ready(post.as_mut().poll(cx).is_pending()));
        assert!(waits.await, "the POST waits for the slot");
        let id = registry
            .get_id_by_url_or_reservation(url)
            .expect("the POST reserved an id");
        let state = QueueTest::state(&queue);
        if entry_gone {
            state.status_map.remove(url);
        }
        let deleted =
            tokio::time::timeout(Duration::from_secs(10), service.delete_worker(id.as_str())).await;
        assert!(
            matches!(deleted, Ok(Ok(_))),
            "entry gone: {entry_gone}: the DELETE waits for no slot: {deleted:?}"
        );
        assert_eq!(
            (
                state.cancelled_before_start.contains(&id),
                QueueTest::kept_for(&queue, url)
            ),
            (!entry_gone, true),
            "the DELETE marks the POST, and its removal waits behind it"
        );

        drop(post);
        assert_eq!(
            registry.get_id_by_url_or_reservation(url),
            None,
            "entry gone: {entry_gone}: the id has no job behind it"
        );
        assert!(state.cancelled_before_start.is_empty(), "no mark is left");
        let answers = [
            service.get_worker(id.as_str()).err(),
            service.delete_worker(id.as_str()).await.err(),
        ];
        for answer in answers {
            assert!(
                matches!(answer, Some(WorkerServiceError::NotFound { .. })),
                "{answer:?}"
            );
        }

        drop(slot);
        let retry = service.create_worker(worker_spec(url)).await;
        assert_ne!(retry.expect("the retry is accepted").worker_id, id);
    }
}

#[tokio::test]
async fn a_kept_delete_of_an_absent_id_keeps_a_single_worker_registered_under_it_and_releases_when_empty(
) {
    use std::sync::atomic::AtomicBool;

    use dashmap::DashSet;
    use smg_worker::jobs::queue::{JobHost, JobRun};

    use crate::workflow::WorkflowEngines;

    let url = "http://10.0.0.9:8000";
    for holder in ["RemoveWorker", "UpdateWorker"] {
        let case = format!("absent id deferred behind {holder}");
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, holder);
        service
            .delete_worker(id.as_str())
            .await
            .expect("the DELETE is admitted");
        assert!(QueueTest::kept_for(&queue, url), "{case}");

        let adopted = registry
            .register(Arc::new(BasicWorkerBuilder::new(url).build()))
            .expect("single worker adopts reserved id");
        assert_eq!(adopted, id, "{case}");

        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(
            registry.get(&id).is_some(),
            "{case}: new single worker must stay alive"
        );
        assert_eq!(registry.get_id_by_url(url), Some(id.clone()), "{case}");
        assert!(
            service.get_worker(id.as_str()).is_ok(),
            "{case}: GET still returns the live worker"
        );

        // A later DELETE targeting the now-live worker removes it cleanly.
        QueueTest::hold_url_for_tests(&queue, url, holder);
        service
            .delete_worker(id.as_str())
            .await
            .expect("live DELETE is admitted");
        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(
            registry.get(&id).is_none(),
            "{case}: live DELETE removes the worker"
        );
        assert!(
            registry.get_url_by_id(&id).is_none(),
            "{case}: live DELETE unbinds the id"
        );
    }

    // Direct queued removal (no holder) followed by single-worker registration before execution.
    {
        let registry = Arc::new(WorkerRegistry::new());
        let router_config = RouterConfig::default();
        let context = app_context_for_tests(router_config.clone(), Arc::clone(&registry));
        assert!(context
            .workflow_engines
            .set(WorkflowEngines::new(&router_config))
            .is_ok());
        let (queue, mut next_job) = recording_for_tests(&context);
        let held = Arc::new(std::sync::OnceLock::new());
        assert!(held.set(Arc::clone(&queue)).is_ok());
        let service = WorkerService::new(Arc::clone(&registry), held, router_config);

        let id = registry.reserve_id_for_url(url);
        service
            .delete_worker(id.as_str())
            .await
            .expect("direct DELETE is admitted");
        let removal = next_job();
        let adopted = registry
            .register(Arc::new(BasicWorkerBuilder::new(url).build()))
            .expect("single worker adopts reserved id");
        assert_eq!(adopted, id);

        let marks = DashSet::new();
        let ended_by_delete = AtomicBool::new(false);
        let run = JobRun {
            cancelled_before_start: &marks,
            own_id: None,
            ended_by_delete: &ended_by_delete,
        };
        context
            .execute(&removal, &run)
            .await
            .expect("queued removal completes");
        assert!(
            registry.get(&id).is_some(),
            "direct queued DELETE must keep new single worker"
        );
        assert_eq!(registry.get_id_by_url(url), Some(id));
    }

    // Absent id that stays empty releases its reservation.
    {
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
        service
            .delete_worker(id.as_str())
            .await
            .expect("empty DELETE is admitted");
        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(registry.get_url_by_id(&id).is_none());
        assert!(matches!(
            service.get_worker(id.as_str()),
            Err(WorkerServiceError::NotFound { .. })
        ));
        assert!(matches!(
            service.delete_worker(id.as_str()).await,
            Err(WorkerServiceError::NotFound { .. })
        ));
    }

    // Standing DP group: normal DELETE removes ranks and releases id; if ranks leave and a
    // single worker adopts the id before the kept removal runs, the new worker stays alive.
    for ranks_replaced in [false, true] {
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        register_ranks(&registry, url, 2);
        QueueTest::hold_url_for_tests(&queue, url, "RemoveWorker");
        service
            .delete_worker(id.as_str())
            .await
            .expect("group DELETE is admitted");
        if ranks_replaced {
            for rank in find_workers_by_url(&registry, url) {
                registry.remove_by_url(rank.url());
            }
            let adopted = registry
                .register(Arc::new(BasicWorkerBuilder::new(url).build()))
                .expect("single worker adopts group id");
            assert_eq!(adopted, id);
        }
        let state = QueueTest::state(&queue);
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        if ranks_replaced {
            assert!(
                registry.get(&id).is_some(),
                "deferred group DELETE must keep single worker that adopted its id"
            );
            assert_eq!(registry.get_id_by_url(url), Some(id));
        } else {
            assert!(find_workers_by_url(&registry, url).is_empty());
            assert!(registry.get_url_by_id(&id).is_none());
        }
    }
}

#[tokio::test]
async fn concurrent_deletes_of_an_absent_id_preserve_a_later_worker_and_a_live_delete_removes_it() {
    let url = "http://10.0.0.10:8000";

    // Two concurrent DELETEs of the same absent id merge without matching a later single worker.
    {
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
        service
            .delete_worker(id.as_str())
            .await
            .expect("first DELETE is admitted");
        service
            .delete_worker(id.as_str())
            .await
            .expect("second DELETE is admitted");
        let state = QueueTest::state(&queue);
        assert_eq!(state.kept.get(url).map(|kept| kept.removals.len()), Some(1));

        let adopted = registry
            .register(Arc::new(BasicWorkerBuilder::new(url).build()))
            .expect("single worker adopts reserved id");
        assert_eq!(adopted, id);

        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(
            registry.get(&id).is_some(),
            "merged absent-id DELETEs must keep new single worker"
        );
    }

    // Absent-id DELETE followed by single-worker registration and a live DELETE merges to remove.
    {
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
        service
            .delete_worker(id.as_str())
            .await
            .expect("absent DELETE is admitted");

        let adopted = registry
            .register(Arc::new(BasicWorkerBuilder::new(url).build()))
            .expect("single worker adopts reserved id");
        assert_eq!(adopted, id);

        service
            .delete_worker(id.as_str())
            .await
            .expect("live DELETE is admitted");
        let state = QueueTest::state(&queue);
        assert_eq!(state.kept.get(url).map(|kept| kept.removals.len()), Some(1));

        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(
            registry.get(&id).is_none(),
            "live DELETE merged after absent DELETE must remove the live worker"
        );
        assert!(registry.get_url_by_id(&id).is_none());
    }

    // Panicked AddWorker status (mark set while in_flight is false) clears its mark either way.
    for worker_registered in [false, true] {
        let (context, queue, registry, service) = service_that_runs_no_job(10);
        let id = registry.reserve_id_for_url(url);
        QueueTest::hold_url_for_tests(&queue, url, Job::REGISTRATION_TYPE);
        service
            .delete_worker(id.as_str())
            .await
            .expect("DELETE behind panicked entry is admitted");
        let state = QueueTest::state(&queue);
        assert!(state.cancelled_before_start.contains(&id));
        if worker_registered {
            let adopted = registry
                .register(Arc::new(BasicWorkerBuilder::new(url).build()))
                .expect("single worker adopts reserved id");
            assert_eq!(adopted, id);
        }
        state.status_map.remove(url);
        let marks = state.cancelled_before_start;
        QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
        assert!(
            !marks.contains(&id),
            "worker_registered={worker_registered}: cancel mark must not leak"
        );
        assert_eq!(
            registry.get(&id).is_some(),
            worker_registered,
            "worker_registered={worker_registered}: worker presence"
        );
        assert_eq!(
            registry.get_url_by_id(&id).is_some(),
            worker_registered,
            "worker_registered={worker_registered}: reservation presence"
        );
    }
}

#[tokio::test]
async fn a_reservation_only_delete_keeps_a_worker_that_adopts_its_id_during_admission() {
    use std::time::Duration;

    let url = "http://10.0.0.11:8000";
    for hold_prefix in ["", "cancel:"] {
        for ranks in [0, 2] {
            let case = format!("hold_prefix={hold_prefix:?}, standing ranks={ranks}");
            let (context, queue, registry, service) = service_that_runs_no_job(10);
            let id = registry.reserve_id_for_url(url);
            register_ranks(&registry, url, ranks);
            QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
            let hold = registration_hold::place(&format!("{hold_prefix}{}", id.as_str()));
            let adopt_during_admission = async {
                tokio::time::timeout(Duration::from_secs(30), hold.reached.notified())
                    .await
                    .expect("the DELETE reaches registration_hold before scanning the URL");
                let adopted = registry
                    .register(Arc::new(BasicWorkerBuilder::new(url).build()))
                    .expect("single worker adopts reserved id during admission");
                assert_eq!(adopted, id, "{case}");
                hold.release.notify_one();
            };
            let (deleted, ()) =
                tokio::join!(service.delete_worker(id.as_str()), adopt_during_admission);
            deleted.expect("the DELETE is admitted");

            let state = QueueTest::state(&queue);
            state.status_map.remove(url);
            let marks = state.cancelled_before_start;
            QueueTest::run_kept(url, &context, state.status_map, state.kept, marks).await;
            assert!(
                registry.get(&id).is_some(),
                "{case}: worker adopting reserved id during admission must stay alive"
            );
            assert_eq!(
                find_workers_by_url(&registry, url).len(),
                1,
                "{case}: standing ranks are removed while the adopting worker stays"
            );
            assert_eq!(registry.get_id_by_url(url), Some(id), "{case}");
        }
    }
}

#[tokio::test]
async fn zmq_worker_patch_disabling_health_checks_is_rejected_with_bad_request() {
    let registry = Arc::new(WorkerRegistry::new());
    let zmq_ipc_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/zmq-patch-reject.ipc")
                .connection_mode(ConnectionMode::Zmq)
                .build(),
        ))
        .expect("ZMQ ipc worker");
    let zmq_tcp_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://zmq-patch-reject:50052")
                .connection_mode(ConnectionMode::Zmq)
                .build(),
        ))
        .expect("ZMQ tcp worker");
    let zmq_dp_url = "ipc:///tmp/zmq-dp-patch-reject.ipc";
    let mut zmq_rank0_id = None;
    for rank in 0..2 {
        let id = registry
            .register(Arc::new(
                BasicWorkerBuilder::new(zmq_dp_url)
                    .connection_mode(ConnectionMode::Zmq)
                    .dp_config(rank, 2)
                    .build(),
            ))
            .expect("ZMQ DP rank");
        if rank == 0 {
            zmq_rank0_id = Some(id);
        }
    }
    let zmq_dp_group_id = registry.reserve_id_for_url(zmq_dp_url);
    let zmq_rank0_id = zmq_rank0_id.expect("rank 0 registered");

    let http_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://http-patch-allow:8000")
                .connection_mode(ConnectionMode::Http)
                .build(),
        ))
        .expect("HTTP worker");
    let grpc_id = registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://grpc-patch-allow:50051")
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ))
        .expect("gRPC worker");
    let grpc_dp_url = "grpc://grpc-dp-patch-allow:50051";
    for rank in 0..2 {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(grpc_dp_url)
                    .connection_mode(ConnectionMode::Grpc)
                    .dp_config(rank, 2)
                    .build(),
            ))
            .expect("gRPC DP rank");
    }
    let grpc_dp_group_id = registry.reserve_id_for_url(grpc_dp_url);

    let service = make_service(registry);
    let disable_bodies = [
        json!({"health": {"disable_health_check": true}}),
        json!({"health": {"disable_health_check": true, "timeout_secs": 7}}),
    ];

    for (label, id) in [
        ("zmq-ipc", &zmq_ipc_id),
        ("zmq-tcp", &zmq_tcp_id),
        ("zmq-dp-group", &zmq_dp_group_id),
        ("zmq-dp-rank", &zmq_rank0_id),
    ] {
        for body in &disable_bodies {
            let patch: WorkerUpdateRequest =
                serde_json::from_value(body.clone()).expect("valid update");
            let err = service
                .update_worker(id.as_str(), patch)
                .await
                .expect_err("ZMQ disable_health_check=true must fail");
            assert_eq!(
                err.status_code(),
                StatusCode::BAD_REQUEST,
                "{label} {body}: expected 400 BadRequest, got {err:?}"
            );
            assert!(
                err.to_string().contains("disable_health_check"),
                "{label}: {err}"
            );
        }
        for allowed in [
            json!({"health": {"timeout_secs": 7}}),
            json!({"health": {"disable_health_check": false}}),
        ] {
            let patch: WorkerUpdateRequest =
                serde_json::from_value(allowed.clone()).expect("valid update");
            assert!(
                matches!(
                    service.update_worker(id.as_str(), patch).await,
                    Err(WorkerServiceError::QueueNotInitialized)
                ),
                "{label} {allowed} should pass validation and reach the job queue"
            );
        }
    }

    for (label, id) in [
        ("http", &http_id),
        ("grpc", &grpc_id),
        ("grpc-dp-group", &grpc_dp_group_id),
    ] {
        let patch: WorkerUpdateRequest =
            serde_json::from_value(json!({"health": {"disable_health_check": true}}))
                .expect("valid update");
        assert!(
            matches!(
                service.update_worker(id.as_str(), patch).await,
                Err(WorkerServiceError::QueueNotInitialized)
            ),
            "{label} should still allow disable_health_check=true"
        );
    }
}

#[tokio::test]
async fn zmq_pending_registration_patch_disabling_health_checks_is_rejected_with_bad_request() {
    let (_context, queue, registry, service) = service_that_runs_no_job(10);
    let disable_mixed: WorkerUpdateRequest = serde_json::from_value(json!({
        "priority": 25,
        "health": {"disable_health_check": true, "timeout_secs": 7}
    }))
    .expect("valid update");

    for (label, url) in [
        ("zmq-ipc-pending", "ipc:///tmp/zmq-pending-patch.ipc"),
        ("zmq-tcp-pending", "tcp://zmq-pending-patch:50052"),
    ] {
        let id = registry.reserve_id_for_url(url);
        let err = service
            .update_worker(id.as_str(), disable_mixed.clone())
            .await
            .expect_err(
                "pending ZMQ disable_health_check=true must fail even without published ranks",
            );
        assert_eq!(
            err.status_code(),
            StatusCode::BAD_REQUEST,
            "{label} idle queue: expected 400 BadRequest, got {err:?}"
        );
        assert!(
            err.to_string().contains("disable_health_check"),
            "{label}: {err}"
        );
        assert!(
            queue.get_status(url).is_none(),
            "{label}: rejected PATCH must not enqueue an UpdateWorker job"
        );

        QueueTest::hold_url_for_tests(&queue, url, Job::REGISTRATION_TYPE);
        let held_err = service
            .update_worker(id.as_str(), disable_mixed.clone())
            .await
            .expect_err("in-flight ZMQ disable_health_check=true must fail with 400");
        assert_eq!(
            held_err.status_code(),
            StatusCode::BAD_REQUEST,
            "{label} held queue: expected 400 BadRequest, got {held_err:?}"
        );
        for allowed in [
            json!({"health": {"timeout_secs": 7}}),
            json!({"health": {"disable_health_check": false}}),
        ] {
            let patch: WorkerUpdateRequest =
                serde_json::from_value(allowed.clone()).expect("valid update");
            assert!(
                matches!(
                    service.update_worker(id.as_str(), patch).await,
                    Err(WorkerServiceError::CreateInProgress { .. })
                ),
                "{label} {allowed} should pass validation and hit CreateInProgress"
            );
        }
    }

    for (label, url) in [
        ("http-pending", "http://http-pending-patch:8000"),
        ("grpc-pending", "grpc://grpc-pending-patch:50051"),
    ] {
        let id = registry.reserve_id_for_url(url);
        service
            .update_worker(id.as_str(), disable_mixed.clone())
            .await
            .unwrap_or_else(|err| panic!("{label} idle queue should accept PATCH, got {err:?}"));

        QueueTest::hold_url_for_tests(&queue, url, Job::REGISTRATION_TYPE);
        assert!(
            matches!(
                service
                    .update_worker(id.as_str(), disable_mixed.clone())
                    .await,
                Err(WorkerServiceError::CreateInProgress { .. })
            ),
            "{label} held queue should reach CreateInProgress"
        );
    }
}
