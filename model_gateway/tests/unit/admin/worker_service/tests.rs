use openai_protocol::model_card::ModelCard;
use smg_worker::{identity::basic::WorkerType, jobs::queue::testing::QueueTest};

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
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
async fn a_leftover_reservation_with_no_job_in_flight_is_admitted_under_its_id() {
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
    assert_eq!(admitted.worker_id, reserved, "the 202 names the adopted id");
    assert_eq!(registry.get_id_by_url_or_reservation(url), Some(reserved));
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

fn one_slot_service() -> (
    Arc<WorkerRegistry>,
    Arc<crate::app_context::AppContext>,
    Arc<JobQueue>,
    WorkerService,
) {
    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&context),
    );
    let held = Arc::new(std::sync::OnceLock::new());
    held.set(Arc::clone(&queue)).ok();
    let service = WorkerService::new(Arc::clone(&registry), held, RouterConfig::default());
    (registry, context, queue, service)
}

#[tokio::test]
async fn cancelling_create_worker_while_awaiting_capacity_releases_claim_and_reservation() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let (registry, _context, queue, service) = one_slot_service();
    let url = "grpc://10.0.0.51:8000";
    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("queue slot reserved");

    let mut create = Box::pin(service.create_worker(worker_spec(url)));
    let polled = poll_fn(|cx| Poll::Ready(create.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "create_worker must park while the queue is full"
    );
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("pending".to_string()),
        "claim is pending while awaiting queue capacity"
    );
    let cancelled_id = registry
        .get_id_by_url_or_reservation(url)
        .expect("id is reserved while awaiting queue capacity");
    assert_eq!(
        registry.get_url_by_id(&cancelled_id).as_deref(),
        Some(url),
        "reserved id maps to url"
    );

    drop(create);

    assert!(
        queue.get_status(url).is_none(),
        "queue claim must be released on cancellation"
    );
    assert!(
        registry.get_id_by_url_or_reservation(url).is_none(),
        "url_to_id reservation must be released on cancellation"
    );
    assert!(
        registry.get_url_by_id(&cancelled_id).is_none(),
        "cancelled worker id must no longer resolve to url"
    );

    drop(held);
    let retry = service
        .create_worker(worker_spec(url))
        .await
        .expect("retry after cancellation must succeed once capacity opens");
    assert_ne!(
        retry.worker_id, cancelled_id,
        "retry must mint a fresh worker id"
    );
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(retry.worker_id),
        "retry keeps its own reservation"
    );
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("pending".to_string()),
        "retry job is queued"
    );
}

#[tokio::test]
async fn cancelling_create_worker_releases_reservation_before_queue_claim_drops() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
        time::{Duration, Instant},
    };

    use tokio::runtime::Handle;

    let (registry, _context, queue, service) = one_slot_service();
    let url = "grpc://10.0.0.52:8000";
    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("queue slot reserved");

    let mut create = Box::pin(service.create_worker(worker_spec(url)));
    let polled = poll_fn(|cx| Poll::Ready(create.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "create_worker must park while the queue is full"
    );
    assert!(
        registry.get_id_by_url_or_reservation(url).is_some(),
        "id is reserved before cancellation"
    );

    let claim_guard = QueueTest::state(&queue)
        .status_map
        .get(url)
        .expect("claim entry exists while awaiting queue capacity");
    assert_eq!(claim_guard.status, "pending");

    let started = std::sync::Barrier::new(2);
    let handle = Handle::current();
    let released_before_claim = std::thread::scope(|scope| {
        let dropper = scope.spawn(|| {
            let _enter = handle.enter();
            started.wait();
            drop(create);
        });
        started.wait();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if registry.get_id_by_url_or_reservation(url).is_none() {
                break;
            }
            std::thread::yield_now();
        }
        let released = registry.get_id_by_url_or_reservation(url).is_none();
        drop(claim_guard);
        dropper.join().expect("drop thread must not panic");
        released
    });

    assert!(
        released_before_claim,
        "reservation must be released while the queue claim is still held"
    );
    assert!(
        queue.get_status(url).is_none(),
        "queue claim is released once the drop completes"
    );
    drop(held);
}

#[tokio::test]
async fn cancelling_create_worker_preserves_live_worker_and_rebound_reservation() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let (registry, _context, queue, service) = one_slot_service();
    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("queue slot reserved");

    let concurrent_url = "grpc://10.0.0.54:8000";
    let mut create = Box::pin(service.create_worker(worker_spec(concurrent_url)));
    let polled = poll_fn(|cx| Poll::Ready(create.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "create_worker must park while the queue is full"
    );
    let adopted_id = registry
        .get_id_by_url_or_reservation(concurrent_url)
        .expect("id reserved before concurrent registration");
    register_worker(&registry, concurrent_url, Some("m"));
    assert_eq!(
        registry.get_id_by_url(concurrent_url),
        Some(adopted_id.clone()),
        "concurrent registration adopts the reserved id"
    );

    drop(create);

    assert!(
        queue.get_status(concurrent_url).is_none(),
        "unsubmitted claim is released on cancellation"
    );
    assert_eq!(
        registry.get_id_by_url(concurrent_url),
        Some(adopted_id.clone()),
        "cancelling create_worker must not unbind a live registered worker"
    );
    assert!(
        registry.get(&adopted_id).is_some(),
        "live registered worker remains present"
    );

    let rebound_url = "grpc://10.0.0.55:8000";
    let mut create = Box::pin(service.create_worker(worker_spec(rebound_url)));
    let polled = poll_fn(|cx| Poll::Ready(create.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "create_worker must park while the queue is full"
    );
    let old_id = registry
        .get_id_by_url_or_reservation(rebound_url)
        .expect("old reservation id");
    register_worker(&registry, rebound_url, Some("m"));
    assert!(
        registry.remove(&old_id).is_some(),
        "live worker removed so url can bind a new id"
    );
    let newer_id = registry.reserve_id_for_url(rebound_url);
    assert_ne!(newer_id, old_id, "new reservation has a distinct id");

    drop(create);

    assert!(
        queue.get_status(rebound_url).is_none(),
        "unsubmitted claim is released on cancellation"
    );
    assert_eq!(
        registry.get_id_by_url_or_reservation(rebound_url),
        Some(newer_id),
        "cancelling create_worker must not release a newer reservation id"
    );
    drop(held);
}

#[tokio::test]
async fn create_worker_disarms_reservation_guard_once_queue_accepts_job() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let (registry, _context, queue, service) = one_slot_service();
    let url = "grpc://10.0.0.56:8000";
    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("queue slot reserved");

    let mut create = Box::pin(service.create_worker(worker_spec(url)));
    let polled = poll_fn(|cx| Poll::Ready(create.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "create_worker must park while the queue is full"
    );
    let reserved_id = registry
        .get_id_by_url_or_reservation(url)
        .expect("id reserved while awaiting queue capacity");

    drop(held);
    let created = create
        .await
        .expect("create_worker must succeed once queue capacity opens");

    assert_eq!(
        created.worker_id, reserved_id,
        "accepted create_worker returns the reserved id"
    );
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(reserved_id),
        "disarmed guard keeps reservation owned by the enqueued job"
    );
    assert_eq!(
        queue.get_status(url).map(|status| status.status),
        Some("pending".to_string()),
        "enqueued job retains its queue status"
    );
}

#[tokio::test]
async fn late_patch_cannot_overwrite_parked_create_claim_or_expose_its_reservation() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 2,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(&context),
    );
    let held_queue = Arc::new(std::sync::OnceLock::new());
    held_queue.set(Arc::clone(&queue)).ok();
    let service = WorkerService::new(Arc::clone(&registry), held_queue, RouterConfig::default());

    let url = "grpc://10.0.0.57:8000";
    register_worker(&registry, url, Some("m"));
    let old_id = registry.get_id_by_url(url).expect("live worker id");

    let held1 = QueueTest::reserve_slot(&queue)
        .await
        .expect("first queue slot reserved");
    let held2 = QueueTest::reserve_slot(&queue)
        .await
        .expect("second queue slot reserved");

    let patch_body: WorkerUpdateRequest =
        serde_json::from_value(json!({"priority": 2})).expect("valid patch");
    let mut patch = Box::pin(service.update_worker(old_id.as_str(), patch_body));
    let patch_polled = poll_fn(|cx| Poll::Ready(patch.as_mut().poll(cx))).await;
    assert!(
        patch_polled.is_pending(),
        "PATCH must park while queue is full"
    );

    assert!(
        registry.remove(&old_id).is_some(),
        "worker removed while PATCH awaits capacity"
    );

    let mut first_post = Box::pin(service.create_worker(worker_spec(url)));
    let first_polled = poll_fn(|cx| Poll::Ready(first_post.as_mut().poll(cx))).await;
    assert!(
        first_polled.is_pending(),
        "first POST must park behind PATCH while queue is full"
    );
    let first_id = registry
        .get_id_by_url_or_reservation(url)
        .expect("first POST reserved an id");

    drop(held1);
    patch
        .await
        .expect("late PATCH completes once a queue slot opens");

    let status = queue
        .get_status(url)
        .expect("parked POST's registration claim must remain in status_map");
    assert_eq!(
        (status.job_type.as_str(), status.status.as_str()),
        ("AddWorker", "pending"),
        "late PATCH must not overwrite parked POST's AddWorker claim"
    );

    let mut second_post = Box::pin(service.create_worker(worker_spec(url)));
    let second_polled = poll_fn(|cx| Poll::Ready(second_post.as_mut().poll(cx))).await;
    assert!(
        matches!(
            second_polled,
            Poll::Ready(Err(WorkerServiceError::CreateInProgress {
                worker_id: Some(ref id),
                ..
            })) if *id == first_id
        ),
        "second POST must be rejected as CreateInProgress, got {second_polled:?}"
    );

    drop(first_post);
    assert!(
        queue.get_status(url).is_none(),
        "cancelling first POST releases its claim"
    );
    assert!(
        registry.get_id_by_url_or_reservation(url).is_none(),
        "cancelling first POST releases its reservation"
    );

    drop(held2);
    let retry = service
        .create_worker(worker_spec(url))
        .await
        .expect("retry after cancellation succeeds");
    assert_ne!(retry.worker_id, first_id, "retry mints a fresh id");
}

#[tokio::test]
async fn cancelling_create_worker_after_delete_retires_abandoned_cancel_mark() {
    use std::{
        future::{poll_fn, Future},
        sync::Barrier,
        task::Poll,
        time::{Duration, Instant},
    };

    use tokio::runtime::Handle;

    use crate::workflow::WorkflowEngines;

    let (registry, context, queue, service) = one_slot_service();
    assert!(
        context
            .workflow_engines
            .set(WorkflowEngines::new(&RouterConfig::default()))
            .is_ok(),
        "workflow engines initialized once"
    );
    let url = "grpc://10.0.0.58:8000";
    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("queue slot reserved");

    let mut create = Box::pin(service.create_worker(worker_spec(url)));
    let polled = poll_fn(|cx| Poll::Ready(create.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "create_worker must park while queue is full"
    );

    let duplicate = service
        .create_worker(worker_spec(url))
        .await
        .expect_err("duplicate POST must report CreateInProgress");
    let WorkerServiceError::CreateInProgress {
        worker_id: Some(cancelled_id),
        ..
    } = duplicate
    else {
        panic!("expected CreateInProgress with worker_id, got {duplicate:?}");
    };

    for _ in 0..2 {
        service
            .delete_worker(cancelled_id.as_str())
            .await
            .expect("DELETE of pending registration succeeds");
    }
    assert!(
        QueueTest::state(&queue)
            .cancelled_before_start
            .contains(&cancelled_id),
        "DELETE sets cancel mark for pending id"
    );
    assert_eq!(
        QueueTest::mark_holders(&queue)
            .get(&cancelled_id)
            .map(|count| *count),
        Some(2),
        "both DELETEs record mark holders for pending id"
    );

    let claim_guard = QueueTest::state(&queue)
        .status_map
        .get(url)
        .expect("claim entry held while awaiting capacity");
    let started = Barrier::new(2);
    let handle = Handle::current();
    let retired_before_claim = std::thread::scope(|scope| {
        let dropper = scope.spawn(|| {
            let _enter = handle.enter();
            started.wait();
            drop(create);
        });
        started.wait();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if registry.get_id_by_url_or_reservation(url).is_none()
                && !QueueTest::state(&queue)
                    .cancelled_before_start
                    .contains(&cancelled_id)
                && !QueueTest::mark_holders(&queue).contains_key(&cancelled_id)
            {
                break;
            }
            std::thread::yield_now();
        }
        let retired = registry.get_id_by_url_or_reservation(url).is_none()
            && !QueueTest::state(&queue)
                .cancelled_before_start
                .contains(&cancelled_id)
            && !QueueTest::mark_holders(&queue).contains_key(&cancelled_id);
        drop(claim_guard);
        dropper.join().expect("drop thread must not panic");
        retired
    });

    assert!(
        retired_before_claim,
        "cancel mark must be retired before queue claim drops"
    );
    assert!(
        QueueTest::state(&queue).cancelled_before_start.is_empty(),
        "no cancel mark may leak after cancelled POST"
    );
    assert!(
        QueueTest::mark_holders(&queue).is_empty(),
        "no mark holder count may leak after cancelled POST"
    );
    assert!(
        queue.get_status(url).is_none(),
        "queue claim is released once drop completes"
    );

    drop(held);
    let retry = service
        .create_worker(worker_spec(url))
        .await
        .expect("retry after cancelled POST succeeds");
    assert_ne!(retry.worker_id, cancelled_id, "retry mints a fresh id");
}

#[tokio::test]
async fn overlapping_failed_put_remains_visible_in_get_worker_after_first_put_clears_status() {
    use smg_worker::jobs::WorkerJobs;

    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 4,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&context),
    );
    let held_queue = Arc::new(std::sync::OnceLock::new());
    held_queue.set(Arc::clone(&queue)).ok();
    let service = WorkerService::new(Arc::clone(&registry), held_queue, RouterConfig::default());

    let url = "grpc://10.0.0.59:8000";
    register_worker(&registry, url, Some("m"));
    let worker_id = registry.get_id_by_url(url).expect("live worker id");

    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");
    let hold_permit = Arc::clone(QueueTest::state(&queue).concurrency_limit)
        .acquire_owned()
        .await
        .expect("dispatcher permit held");

    service
        .replace_worker(worker_id.as_str(), worker_spec(url))
        .await
        .expect("second PUT accepted with 202");

    QueueTest::<crate::app_context::AppContext>::record_job_completion(
        "AddWorker",
        url,
        std::time::Duration::ZERO,
        &Ok("first PUT succeeded".to_string()),
        QueueTest::state(&queue).status_map,
    );
    assert!(
        queue.job_in_flight(url),
        "queued second PUT must stay visible to job_in_flight after first PUT clears status"
    );

    drop(hold_permit);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while queue.job_in_flight(url) && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        !queue.job_in_flight(url),
        "second PUT must finish after permit drops"
    );

    let response = service
        .get_worker(worker_id.as_str())
        .expect("GET /workers/{id} succeeds for live worker");
    let job_status = response
        .0
        .job_status
        .expect("failed overlapping PUT must remain visible on GET /workers/{id}");
    assert_eq!(job_status.job_type, "AddWorker");
    assert_eq!(job_status.status, "failed");
}

#[tokio::test]
async fn stale_put_failure_does_not_leak_onto_successor_worker_at_same_url() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    use smg_worker::jobs::WorkerJobs;

    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&context),
    );
    let held_queue = Arc::new(std::sync::OnceLock::new());
    held_queue.set(Arc::clone(&queue)).ok();
    let service = WorkerService::new(Arc::clone(&registry), held_queue, RouterConfig::default());

    let url = "grpc://10.0.0.60:8000";
    register_worker(&registry, url, Some("m"));
    let worker_a_id = registry.get_id_by_url(url).expect("worker A id");

    let held_slot = QueueTest::reserve_slot(&queue)
        .await
        .expect("queue slot reserved");
    let hold_permit = Arc::clone(QueueTest::state(&queue).concurrency_limit)
        .acquire_owned()
        .await
        .expect("dispatcher permit held");

    let mut stale_put = Box::pin(service.replace_worker(worker_a_id.as_str(), worker_spec(url)));
    let polled = poll_fn(|cx| Poll::Ready(stale_put.as_mut().poll(cx))).await;
    assert!(
        polled.is_pending(),
        "stale PUT must park while queue is full"
    );

    assert!(
        registry.remove(&worker_a_id).is_some(),
        "worker A removed while stale PUT awaits capacity"
    );
    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");

    drop(held_slot);
    stale_put
        .await
        .expect("stale PUT admitted behind worker B's POST claim");

    register_worker(&registry, url, Some("m"));
    let worker_b_id = registry.get_id_by_url(url).expect("worker B id");
    assert_ne!(worker_b_id, worker_a_id);

    QueueTest::<crate::app_context::AppContext>::record_job_completion(
        "AddWorker",
        url,
        std::time::Duration::ZERO,
        &Ok("worker B registered".to_string()),
        QueueTest::state(&queue).status_map,
    );

    drop(hold_permit);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while queue.job_in_flight(url) && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(!queue.job_in_flight(url), "stale PUT must finish");

    let worker_b = service
        .get_worker(worker_b_id.as_str())
        .expect("GET /workers/{id_b} succeeds for live successor worker B");
    assert!(
        worker_b.0.job_status.is_none(),
        "stale PUT failure for worker A must not appear on successor worker B, got {:?}",
        worker_b.0.job_status
    );
    assert!(
        matches!(
            service.get_worker(worker_a_id.as_str()),
            Err(WorkerServiceError::NotFound { .. })
        ),
        "deleted worker A must remain NotFound after stale PUT failure"
    );
}

#[tokio::test]
async fn overlapping_put_failing_before_first_put_clears_status_remains_visible_in_get_worker() {
    use smg_worker::jobs::queue::JobOutcomeError;

    use crate::workflow::Job;

    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 4,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&context),
    );
    let held_queue = Arc::new(std::sync::OnceLock::new());
    held_queue.set(Arc::clone(&queue)).ok();
    let service = WorkerService::new(Arc::clone(&registry), held_queue, RouterConfig::default());

    let url = "grpc://10.0.0.61:8000";
    register_worker(&registry, url, Some("m"));
    let worker_id = registry.get_id_by_url(url).expect("live worker id");
    let revision = registry.get(&worker_id).expect("live worker").revision();

    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");
    let put2 = Job::AddWorker {
        config: Box::new(worker_spec(url)),
        registration_mode: WorkerRegistrationMode::ReplaceById {
            worker_id: worker_id.as_str().to_string(),
            expected_revision: revision,
        },
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let outcome = queue
        .submit_and_wait(put2, std::time::Duration::from_secs(5))
        .await;
    assert!(
        matches!(outcome, Err(JobOutcomeError::Failed(_))),
        "second PUT must fail before first PUT clears status, got {outcome:?}"
    );

    QueueTest::<crate::app_context::AppContext>::record_job_completion(
        "AddWorker",
        url,
        std::time::Duration::ZERO,
        &Ok("first PUT succeeded".to_string()),
        QueueTest::state(&queue).status_map,
    );

    let response = service
        .get_worker(worker_id.as_str())
        .expect("GET /workers/{id} succeeds for live worker");
    let job_status = response.0.job_status.expect(
        "second PUT failing before first PUT clears status must remain visible on GET /workers/{id}",
    );
    assert_eq!(job_status.job_type, "AddWorker");
    assert_eq!(job_status.status, "failed");
}
