use std::sync::{atomic::AtomicBool, Weak};

use dashmap::DashMap;
use openai_protocol::worker::JobStatus;
use smg_worker::{
    identity::basic::Worker,
    jobs::{
        queue::testing::{Kept, Outcomes, Waiter, WaiterSlot},
        WorkerJobs,
    },
};
use tokio::sync::{mpsc, oneshot};

use super::*;
use crate::{
    app_context::testing::create_test_app_context,
    wasm::{WasmModuleDescriptor, WasmModuleType},
};

type QueueTest<'a> = queue::testing::QueueTest<'a, AppContext>;

async fn execute_job(
    job: &Job,
    context: &Arc<AppContext>,
    cancelled_before_start: &DashSet<WorkerId>,
    own_id: Option<&WorkerId>,
) -> Result<String, String> {
    context
        .execute(
            job,
            &JobRun {
                cancelled_before_start,
                own_id,
                ended_by_delete: &AtomicBool::new(false),
                registered_fresh_id: &AtomicBool::new(false),
                registered_worker_ids: &std::sync::OnceLock::new(),
            },
        )
        .await
}

#[tokio::test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
async fn a_tokenizer_job_notes_its_load_when_it_is_accepted() {
    use crate::workflow::TokenizerLoadFailure;

    let context = create_test_app_context();
    let (queue, mut next_job) = QueueTest::recording(&context);
    let failures = &context.tokenizer_load_failures;
    let name = "model";
    let job = Job::AddTokenizer {
        config: Box::new(TokenizerConfigRequest {
            id: "tokenizer-id".to_string(),
            name: name.to_string(),
            source: "tokenizer.json".to_string(),
            chat_template_path: None,
            cache_config: None,
            fail_on_duplicate: false,
            for_worker: false,
        }),
    };

    assert!(failures.record(name, TokenizerLoadFailure::NoSource));
    queue.submit(job.clone()).await.unwrap();
    assert!(matches!(next_job(), Some(Job::AddTokenizer { .. })));
    assert!(failures.get(name).is_none());
    assert!(!failures.record(name, TokenizerLoadFailure::NoSource));
    assert!(failures.load_ended(name), "one load was counted");

    drop(next_job);
    assert!(failures.record(name, TokenizerLoadFailure::NoSource));
    assert_eq!(
        queue.submit(job).await,
        Err("Job queue closed: its dispatcher stopped".to_string()),
        "the receiver was closed"
    );
    assert_eq!(failures.get(name), Some(TokenizerLoadFailure::NoSource));
}

#[tokio::test]
async fn a_failed_create_releases_its_reservation_before_answering_its_waiter() {
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let url = "http://worker:8000";
    let id = context.worker_registry.reserve_id_for_url(url);
    let outcome = queue
        .submit_and_wait(
            Job::AddWorker {
                config: Box::new(WorkerSpec::new(url)),
                registration_mode: WorkerRegistrationMode::CreateOnly,
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
            Duration::from_secs(5),
        )
        .await;
    assert_eq!(
        outcome,
        Err(JobOutcomeError::Failed(
            "Workflow engines not initialized".to_string()
        ))
    );
    assert!(context.worker_registry.get_url_by_id(&id).is_none());
    assert_eq!(queue.get_status(url).unwrap().status, "failed");
}

#[tokio::test]
async fn a_failed_registration_reads_failed_with_its_reason_at_its_id() {
    use axum::response::IntoResponse;

    use crate::{
        admin::worker_service::{GetWorkerResponse, WorkerService},
        endpoints::tokenize::get_tokenizer_status,
    };

    async fn written(read: GetWorkerResponse) -> serde_json::Value {
        let bytes = axum::body::to_bytes(read.into_response().into_body(), usize::MAX)
            .await
            .expect("a body");
        serde_json::from_slice(&bytes).expect("a JSON body")
    }

    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();
    let service = WorkerService::new(
        Arc::clone(&context.worker_registry),
        Arc::clone(&context.worker_job_queue),
        context.router_config.clone(),
    );
    let url = "http://user:pass@worker:8000";
    let fail = || async {
        let id = context.worker_registry.reserve_id_for_url(url);
        let _ = queue
            .submit_and_wait(
                Job::AddWorker {
                    config: Box::new(WorkerSpec::new(url)),
                    registration_mode: WorkerRegistrationMode::CreateOnly,
                    asker: WorkerJobAsker::Api,
                    expected_pool_tls_digest: None,
                },
                Duration::from_secs(5),
            )
            .await;
        id
    };

    let id = fail().await;
    let read = service
        .get_worker(id.as_str())
        .expect("the id of a failed registration answers while its status is kept");
    assert_eq!(read.0.spec.url, url);
    let read = written(read).await;
    assert_eq!(read["job_status"]["status"], "failed");
    assert_eq!(
        read["job_status"]["message"],
        "Workflow engines not initialized"
    );
    assert_eq!(read["url"], Endpoint::redacted_str(url));
    assert_eq!(read["job_status"]["worker_url"], read["url"]);
    let at_tokenizers = get_tokenizer_status(&context, id.as_str()).await;
    assert_eq!(at_tokenizers.status().as_u16(), 404);

    let later = fail().await;
    assert!(service.get_worker(later.as_str()).is_ok());
    assert!(service.get_worker(id.as_str()).is_err());

    let held = context.worker_registry.reserve_id_for_url(url);
    assert_eq!(
        written(service.get_worker(held.as_str()).unwrap()).await["url"],
        read["url"]
    );

    let plain = "http://worker:8000/";
    let plain_id = context.worker_registry.reserve_id_for_url(plain);
    let _ = queue
        .submit_and_wait(
            Job::AddWorker {
                config: Box::new(WorkerSpec::new(plain)),
                registration_mode: WorkerRegistrationMode::CreateOnly,
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
            Duration::from_secs(5),
        )
        .await;
    assert_eq!(
        written(service.get_worker(plain_id.as_str()).unwrap()).await["url"],
        plain
    );
}

#[tokio::test]
async fn the_port_carries_the_callers_asker_into_the_job() {
    let context = create_test_app_context();
    let (queue, mut next_job) = recording_for_tests(&context);
    let jobs: &dyn WorkerJobs = &*queue;
    let asker = WorkerJobAsker::Discovery;
    let id = WorkerId::from_string("worker-id".to_string());
    assert_eq!(
        jobs.add_worker(
            WorkerSpec::new("http://add:8000"),
            WorkerRegistrationMode::Upsert,
            asker.clone(),
        )
        .await,
        Ok(true)
    );
    assert_eq!(
        jobs.refresh_worker_labels("http://refresh:8000".to_string(), asker.clone())
            .await,
        Ok(true)
    );
    jobs.remove_worker("http://remove:8000".to_string(), &id, 7, asker.clone())
        .await
        .unwrap();
    jobs.remove_workers_at("http://remove-many:8000".to_string(), vec![(id, 7)], asker)
        .await
        .unwrap();

    assert!(matches!(
        next_job(),
        Job::AddWorker {
            asker: WorkerJobAsker::Discovery,
            ..
        }
    ));
    assert!(matches!(
        next_job(),
        Job::RefreshWorkerLabels {
            asker: WorkerJobAsker::Discovery,
            ..
        }
    ));
    for url in ["http://remove:8000", "http://remove-many:8000"] {
        assert!(
            matches!(
                next_job(),
                Job::RemoveWorker { url: queued_url, asker: WorkerJobAsker::Discovery, .. } if queued_url == url
            ),
            "{url}"
        );
    }
}

#[tokio::test]
async fn the_startup_list_asks_as_startup() {
    let context = create_test_app_context();
    let (queue, mut next_job) = recording_for_tests(&context);
    context.worker_job_queue.set(queue).unwrap();
    let marks = DashSet::new();
    let url = "http://worker:8000";
    for mode in [
        RoutingMode::Regular {
            worker_urls: vec![url.to_string()],
        },
        RoutingMode::OpenAI {
            worker_urls: vec![url.to_string()],
        },
    ] {
        let job = Job::InitializeWorkersFromConfig {
            router_config: Box::new(RouterConfig {
                mode,
                ..RouterConfig::default()
            }),
        };
        execute_job(&job, &context, &marks, None).await.unwrap();
        assert!(matches!(
            next_job(),
            Job::AddWorker {
                asker: WorkerJobAsker::Startup,
                ..
            }
        ));
    }
}

#[tokio::test]
async fn kept_removals_of_one_asker_merge_and_of_two_stay_apart() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let context = create_test_app_context();
    let kept = DashMap::new();
    let status = Arc::new(DashMap::new());
    let url = "http://worker:8000";
    let removal = |asker, id, revision| Job::RemoveWorker {
        url: url.to_string(),
        expected_revisions: Some(pins(&[(id, Some(revision))])),
        asker,
    };
    QueueTest::keep(
        &kept,
        url,
        Job::RefreshWorkerLabels {
            url: url.to_string(),
            asker: WorkerJobAsker::Health,
        },
    );
    QueueTest::keep(&kept, url, removal(WorkerJobAsker::Health, "first", 1));
    QueueTest::keep(&kept, url, removal(WorkerJobAsker::Api, "second", 2));
    QueueTest::keep(&kept, url, removal(WorkerJobAsker::Health, "third", 3));
    QueueTest::keep(&kept, url, removal(WorkerJobAsker::Api, "fourth", 4));

    assert!(QueueTest::take_next(&kept, url, |_| false).is_none());
    {
        let slots = kept.get(url).unwrap();
        assert_eq!(slots.removals.len(), 2);
        assert!(matches!(
            &slots.removals[0],
            Job::RemoveWorker { asker: WorkerJobAsker::Health, expected_revisions: Some(guards), .. }
                if *guards == pins(&[("first", Some(1)), ("third", Some(3))])
        ));
        assert!(matches!(
            &slots.removals[1],
            Job::RemoveWorker { asker: WorkerJobAsker::Api, expected_revisions: Some(guards), .. }
                if *guards == pins(&[("second", Some(2)), ("fourth", Some(4))])
        ));
    }

    QueueTest::run_kept(url, &context, &status, &kept, &DashSet::new()).await;
    assert!(kept.is_empty());
    logs.assert(|lines| {
        let starts: Vec<_> = lines
            .iter()
            .filter(|line| line.contains(" job kept for worker=http://worker:8000 "))
            .collect();
        let expected = [
            ("RemoveWorker", "Health"),
            ("RemoveWorker", "Api"),
            ("RefreshWorkerLabels", "Health"),
        ];
        if starts.len() == expected.len()
            && starts.iter().zip(expected).all(|(line, (job, asker))| {
                line.contains(&format!("Running the {job} job kept"))
                    && line.contains(&format!("asker={asker}"))
            })
        {
            Ok(())
        } else {
            Err(format!("kept job starts in the wrong order: {starts:?}"))
        }
    });
}

#[tokio::test(start_paused = true)]
async fn a_run_reads_its_jobs_asker() {
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    fn record_asker<D: WorkflowData>(
        engine: &WorkflowEngine<D>,
        asker_of: fn(&D) -> &WorkerJobAsker,
    ) -> mpsc::UnboundedReceiver<WorkerJobAsker> {
        let (tx, rx) = mpsc::unbounded_channel();
        let step = FunctionStep::new(move |context: &mut WorkflowContext<D>| {
            let _ = tx.send(asker_of(&context.data).clone());
            Box::pin(async { Ok(StepResult::Success) })
        });
        engine
            .register_workflow(
                WorkflowDefinition::new(D::workflow_type(), "Read the asker").add_step(
                    StepDefinition::new("read_asker", "Read the asker", Arc::new(step)),
                ),
            )
            .unwrap();
        rx
    }

    let context = create_test_app_context();
    let (queue, _next_job) = recording_for_tests(&context);
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();
    let engines = WorkflowEngines::new(&context.router_config);
    let mut registrations = record_asker(&engines.worker_registration, |data| &data.asker);
    let mut removals = record_asker(&engines.worker_removal, |data| &data.asker);
    let mut updates = record_asker(&engines.worker_update, |data| &data.asker);
    context.workflow_engines.set(engines).unwrap();
    let url = "http://worker:8000";
    let jobs = [
        (
            Job::AddWorker {
                config: Box::new(WorkerSpec::new(url)),
                registration_mode: WorkerRegistrationMode::Upsert,
                asker: WorkerJobAsker::Discovery,
                expected_pool_tls_digest: None,
            },
            WorkerJobAsker::Discovery,
        ),
        (
            Job::RemoveWorker {
                url: url.to_string(),
                expected_revisions: None,
                asker: WorkerJobAsker::Health,
            },
            WorkerJobAsker::Health,
        ),
        (
            Job::UpdateWorker {
                url: url.to_string(),
                update: Box::new(serde_json::from_str("{}").unwrap()),
                asker: WorkerJobAsker::Startup,
                worker_id: None,
            },
            WorkerJobAsker::Startup,
        ),
        (
            Job::RefreshWorkerLabels {
                url: url.to_string(),
                asker: WorkerJobAsker::Health,
            },
            WorkerJobAsker::Health,
        ),
    ];
    let marks = DashSet::new();
    for (job, expected) in jobs {
        if matches!(job, Job::RemoveWorker { .. }) {
            QueueTest::hold_url_for_tests(&queue, url, "RemoveWorker");
        }
        execute_job(&job, &context, &marks, None).await.unwrap();
        let read = match job {
            Job::AddWorker { .. } => registrations.try_recv(),
            Job::RemoveWorker { .. } => {
                assert_eq!(queue.get_status(url).unwrap().status, "processing");
                removals.try_recv()
            }
            _ => updates.try_recv(),
        };
        assert_eq!(read, Ok(expected), "{}", job.job_type());
    }
}

#[tokio::test]
async fn a_cancelled_registration_cleans_up_for_the_delete_and_a_failed_one_for_its_caller() {
    use smg_worker::workflow::single_attempt;
    use tokio::sync::Notify;
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{routers::grpc::backend_client::BasicWorkerBuilder, workflow::WorkerWorkflowData};

    let context = create_test_app_context();
    let (queue, mut next_job) = recording_for_tests(&context);
    context.worker_job_queue.set(queue).unwrap();
    let engines = WorkflowEngines::new(&context.router_config);
    let engine = Arc::clone(&engines.worker_registration);
    context.workflow_engines.set(engines).unwrap();

    for (url, cancelled, expected) in [
        ("http://cancelled:8000", true, WorkerJobAsker::Api),
        ("http://failed:8000", false, WorkerJobAsker::Discovery),
    ] {
        let id = context.worker_registry.reserve_id_for_url(url);
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
        let reached = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let step = {
            let registry = Arc::clone(&context.worker_registry);
            let reached = Arc::clone(&reached);
            let release = Arc::clone(&release);
            FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
                run.data.actual_workers = Some(vec![Arc::clone(&worker)]);
                let registry = Arc::clone(&registry);
                let release = Arc::clone(&release);
                let worker = Arc::clone(&worker);
                reached.notify_one();
                Box::pin(async move {
                    release.notified().await;
                    registry.register(worker).unwrap();
                    Ok(StepResult::Failure)
                })
            })
        };
        engine
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Write the worker").add_step(
                    StepDefinition::new("write_worker", "Write the worker", Arc::new(step))
                        .with_retry(single_attempt()),
                ),
            )
            .unwrap();
        let job = Job::AddWorker {
            config: Box::new(WorkerSpec::new(url)),
            registration_mode: WorkerRegistrationMode::CreateOnly,
            asker: WorkerJobAsker::Discovery,
            expected_pool_tls_digest: None,
        };
        let marks = DashSet::new();
        let finish_write = async {
            tokio::time::timeout(Duration::from_secs(5), reached.notified())
                .await
                .unwrap();
            if cancelled {
                context
                    .worker_service
                    .delete_worker(id.as_str())
                    .await
                    .unwrap();
            }
            release.notify_one();
        };
        let (result, ()) =
            tokio::join!(execute_job(&job, &context, &marks, Some(&id)), finish_write,);
        assert!(result
            .unwrap_err()
            .contains("leave through a queued removal"));
        assert!(
            matches!(
                next_job(),
                Job::RemoveWorker { asker, expected_revisions: Some(_), .. } if asker == expected
            ),
            "{url}"
        );
    }
}

#[test]
fn a_job_line_masks_every_address_and_keeps_the_names() {
    let credentialed = "http://user:secret@127.0.0.1:8000";
    for job_type in [
        "AddWorker",
        "UpdateWorker",
        "RefreshWorkerLabels",
        "RemoveWorker",
        "ReplaceWorker",
    ] {
        let shown = Job::shown_worker(job_type, credentialed);
        assert!(!shown.contains("secret"), "{job_type}: {shown}");
        assert!(shown.contains("***@127.0.0.1:8000"), "{job_type}: {shown}");
    }
    for (job_type, name) in [
        ("InitializeWorkersFromConfig", "startup"),
        ("InitializeMcpServers", "startup"),
        ("RegisterMcpServer", "search-tools"),
        ("AddWasmModule", "my_module"),
        ("RemoveWasmModule", "0f1e2d3c"),
        ("AddTokenizer", "org/tokenizer"),
        ("RemoveTokenizer", "org/tokenizer"),
    ] {
        assert_eq!(Job::shown_worker(job_type, name), name, "{job_type}");
    }
}

#[tokio::test]
async fn a_refused_start_up_submission_names_its_worker_masked() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let refusing = JobQueue::new(JobQueueConfig::default(), Weak::new());
    assert!(context.worker_job_queue.set(refusing).is_ok());
    let worker_urls = vec!["http://user:s3cret@10.0.0.7:8000/?token=s3cret".to_string()];
    let marks = DashSet::new();
    let statuses = Arc::new(DashMap::new());
    for mode in [
        RoutingMode::Regular {
            worker_urls: worker_urls.clone(),
        },
        RoutingMode::OpenAI { worker_urls },
    ] {
        let job = Job::InitializeWorkersFromConfig {
            router_config: Box::new(RouterConfig::builder().mode(mode).build_unchecked()),
        };
        let result = execute_job(&job, &context, &marks, None).await;
        assert!(result.is_err(), "the queue took the submission: {result:?}");
        QueueTest::record_job_completion(
            job.job_type(),
            job.worker_url(),
            Duration::ZERO,
            &result,
            &statuses,
        );
    }
    logs.assert(|lines: &[&str]| {
        let failed: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("Failed job:"))
            .collect();
        let unmasked: Vec<_> = failed
            .iter()
            .filter(|line| line.contains("s3cret") || !line.contains("http://***@10.0.0.7:8000"))
            .collect();
        if failed.len() == 2 && unmasked.is_empty() {
            return Ok(());
        }
        Err(format!(
            "{} failed-job lines, wanted two; those that do not name their worker masked: \
                 {unmasked:#?}",
            failed.len()
        ))
    });
}

async fn a_registering_engine() -> String {
    use http::StatusCode;
    use serde_json::json;

    use crate::workflow::steps::local::test_support::serve_json_routes;
    let base = serve_json_routes(vec![
        ("/health", StatusCode::OK, json!({"status": "ok"})),
        (
            "/model_info",
            StatusCode::OK,
            json!({"model_path": "m", "is_generation": true}),
        ),
        ("/server_info", StatusCode::OK, json!({"version": "test"})),
    ])
    .await;
    base.trim_start_matches("http://").to_string()
}

#[tokio::test]
async fn a_worker_jobs_result_names_its_worker_masked() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::app_context::testing::live_app_context;
    let host = a_registering_engine().await;
    let first = format!("http://alice:s3cret-a@{host}");
    let second = format!("http://bob:s3cret-b@{host}");
    let context = live_app_context();
    let registry = &context.worker_registry;
    let add = |url: &str| Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::Upsert,
        expected_pool_tls_digest: None,
    };
    let update: WorkerUpdateRequest =
        serde_json::from_value(serde_json::json!({"labels": {"tier": "a"}})).expect("an update");
    let jobs = [
        add(&first),
        add(&second),
        Job::UpdateWorker {
            asker: WorkerJobAsker::Api,
            url: first.clone(),
            update: Box::new(update),
            worker_id: None,
        },
        Job::RefreshWorkerLabels {
            url: first.clone(),
            asker: WorkerJobAsker::Api,
        },
        Job::RemoveWorker {
            asker: WorkerJobAsker::Api,
            url: first.clone(),
            expected_revisions: None,
        },
    ];
    let done = format!("http://***@{host} completed successfully via workflow");
    let marks = DashSet::new();
    let statuses = Arc::new(DashMap::new());
    for job in &jobs {
        if matches!(job, Job::UpdateWorker { .. }) {
            assert!(
                registry.get_by_url(&first).is_some() && registry.get_by_url(&second).is_some(),
                "both registered, each under its own address"
            );
        }
        let result = execute_job(job, &context, &marks, None).await;
        assert_eq!(result.as_deref(), Ok(done.as_str()), "{}", job.job_type());
        QueueTest::record_job_completion(
            job.job_type(),
            job.worker_url(),
            Duration::ZERO,
            &result,
            &statuses,
        );
    }
    assert!(
        registry.get_by_url(&first).is_none(),
        "the removal found the first worker by its address"
    );
    assert!(
        registry.get_by_url(&second).is_some(),
        "the second worker, apart by its userinfo alone, stays registered"
    );
    logs.assert(|lines: &[&str]| {
        let completed = lines
            .iter()
            .filter(|line| line.contains("Completed job:"))
            .count();
        let masked = lines
            .iter()
            .filter(|line| line.contains(&format!("result={done}")))
            .count();
        let credentialed: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("s3cret"))
            .collect();
        if completed == 5 && masked == 5 && credentialed.is_empty() {
            return Ok(());
        }
        Err(format!(
            "{completed} completed-job lines, {masked} with the masked result, wanted five \
                 of five; the lines with a credential: {credentialed:#?}"
        ))
    });
}

#[tokio::test]
async fn a_registration_registers_one_worker_per_rank_the_engine_names() {
    use http::StatusCode;
    use serde_json::json;
    use smg_worker::workflow::find_workers_by_url;

    use crate::{
        app_context::testing::live_app_context,
        workflow::steps::local::test_support::serve_json_routes,
    };

    let context = live_app_context();
    let registry = &context.worker_registry;
    let marks = DashSet::new();
    let loads_of = |ranks: std::ops::Range<usize>| {
        let rows: Vec<_> = ranks.map(|rank| json!({"dp_rank": rank})).collect();
        (StatusCode::OK, json!({ "loads": rows }))
    };
    let unserved = (StatusCode::NOT_FOUND, json!({}));
    for (status, server_info, loads, ranks) in [
        (
            StatusCode::OK,
            json!({"dp_size": 2, "attn_dp_size": 2}),
            loads_of(0..4),
            4,
        ),
        (StatusCode::OK, json!({"dp_size": 4}), unserved, 1),
        (StatusCode::OK, json!({"dp_size": 4}), loads_of(0..3), 1),
        (StatusCode::OK, json!({"dp_size": 1}), loads_of(0..4), 1),
        (
            StatusCode::OK,
            json!({"version": "test"}),
            loads_of(0..4),
            1,
        ),
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"dp_size": 4}),
            loads_of(0..4),
            1,
        ),
    ] {
        let base = serve_json_routes(vec![
            ("/health", StatusCode::OK, json!({"status": "ok"})),
            (
                "/v1/models",
                StatusCode::OK,
                json!({"data": [{"id": "m", "owned_by": "sglang"}]}),
            ),
            (
                "/model_info",
                StatusCode::OK,
                json!({"model_path": "m", "is_generation": true}),
            ),
            ("/server_info", status, server_info.clone()),
            ("/v1/loads", loads.0, loads.1.clone()),
        ])
        .await;
        let job = Job::AddWorker {
            asker: WorkerJobAsker::Api,
            config: Box::new(WorkerSpec::new(base.as_str())),
            registration_mode: WorkerRegistrationMode::Upsert,
            expected_pool_tls_digest: None,
        };

        let result = execute_job(&job, &context, &marks, None).await;

        let case = format!("{status} {server_info}, loads {} {}", loads.0, loads.1);
        assert!(result.is_ok(), "{case}: {result:?}");
        let mut workers = find_workers_by_url(registry, &base);
        workers.sort_by_key(|worker| worker.dp_rank());
        let registered: Vec<(String, Option<usize>, Option<usize>)> = workers
            .iter()
            .map(|worker| (worker.url().to_string(), worker.dp_rank(), worker.dp_size()))
            .collect();
        let expected: Vec<(String, Option<usize>, Option<usize>)> = if ranks == 1 {
            vec![(base.clone(), None, None)]
        } else {
            (0..ranks)
                .map(|rank| (format!("{base}@{rank}"), Some(rank), Some(ranks)))
                .collect()
        };
        assert_eq!(registered, expected, "{case}");
        assert_eq!(
            registry.get_by_url(&base).is_some(),
            ranks == 1,
            "{case}: a worker stands at the base address only where the engine is one worker"
        );
    }
}

#[tokio::test]
async fn a_repeated_create_is_refused_for_rank_workers_whose_server_info_fails() {
    use std::sync::atomic::Ordering;

    use http::StatusCode;
    use serde_json::json;

    use crate::app_context::testing::live_app_context;

    let (base, failing) = engine_whose_server_info_turns(
        (StatusCode::OK, json!({"dp_size": 2})),
        (StatusCode::INTERNAL_SERVER_ERROR, json!({})),
    )
    .await;
    let context = live_app_context();
    let marks = DashSet::new();
    let create = add_worker(&base, WorkerRegistrationMode::CreateOnly);
    let ranks = vec![format!("{base}@0"), format!("{base}@1")];

    let first = execute_job(&create, &context, &marks, None).await;
    assert!(first.is_ok(), "{first:?}");
    assert_eq!(standing_at(&context, &base), ranks);

    failing.store(true, Ordering::Relaxed);
    let second = execute_job(&create, &context, &marks, None).await;
    assert!(
        matches!(&second, Err(said) if said.contains("already exists")),
        "{second:?}"
    );
    assert_eq!(
        standing_at(&context, &base),
        ranks,
        "no plain worker beside the ranks"
    );
}

#[tokio::test]
async fn an_upsert_that_reads_ranks_is_refused_where_a_plain_worker_stands() {
    use std::sync::atomic::Ordering;

    use http::StatusCode;
    use serde_json::json;

    use crate::app_context::testing::live_app_context;

    let (base, reads) = engine_whose_server_info_turns(
        (StatusCode::INTERNAL_SERVER_ERROR, json!({})),
        (StatusCode::OK, json!({"dp_size": 2})),
    )
    .await;
    let context = live_app_context();
    let marks = DashSet::new();
    let upsert = add_worker(&base, WorkerRegistrationMode::Upsert);
    let plain = vec![base.clone()];

    let first = execute_job(&upsert, &context, &marks, None).await;
    assert!(first.is_ok(), "{first:?}");
    assert_eq!(standing_at(&context, &base), plain);

    reads.store(true, Ordering::Relaxed);
    let second = execute_job(&upsert, &context, &marks, None).await;
    assert!(
        matches!(&second, Err(said) if said.contains(
            "stands as one worker and this registration read 2 data-parallel ranks"
        )),
        "{second:?}"
    );
    assert_eq!(
        standing_at(&context, &base),
        plain,
        "no rank worker beside the plain one"
    );
}

#[tokio::test]
async fn an_upsert_takes_a_peers_rank_workers_that_state_no_rank() {
    use http::StatusCode;
    use serde_json::json;
    use smg_worker::{
        registry::{RemoteWorkerState, WorkerOrigin},
        workflow::find_workers_by_url,
    };

    use crate::app_context::testing::live_app_context;

    let two_ranks = (StatusCode::OK, json!({"dp_size": 2}));
    let (base, _) = engine_whose_server_info_turns(two_ranks.clone(), two_ranks).await;
    let context = live_app_context();
    let registry = &context.worker_registry;
    for rank in 0..2 {
        let url = format!("{base}@{rank}");
        registry.on_remote_worker_state(&RemoteWorkerState {
            worker_id: format!("peer-rank-{rank}"),
            model_id: "m".to_string(),
            url: url.clone(),
            health: true,
            version: 1,
            spec: Vec::new(),
        });
        let id = registry.get_id_by_url(&url).expect("the import");
        assert_eq!(registry.origin_of(&id), Some(WorkerOrigin::Mesh));
        let imported = registry.get(&id).expect("the import");
        assert_eq!(imported.dp_rank(), None, "built from the address alone");
    }
    let marks = DashSet::new();
    let upsert = add_worker(&base, WorkerRegistrationMode::Upsert);

    let result = execute_job(&upsert, &context, &marks, None).await;

    assert!(result.is_ok(), "{result:?}");
    let mut standing: Vec<(String, Option<usize>, Option<WorkerOrigin>)> =
        find_workers_by_url(registry, &base)
            .iter()
            .map(|worker| {
                let id = registry.get_id_by_url(worker.url()).expect("its id");
                (
                    worker.url().to_string(),
                    worker.dp_rank(),
                    registry.origin_of(&id),
                )
            })
            .collect();
    standing.sort_by(|a, b| a.0.cmp(&b.0));
    let local = Some(WorkerOrigin::Local);
    assert_eq!(
        standing,
        [
            (format!("{base}@0"), Some(0), local),
            (format!("{base}@1"), Some(1), local)
        ]
    );
}

#[tokio::test]
async fn an_engine_at_a_bare_address_registers_its_ranks() {
    use http::StatusCode;
    use serde_json::json;

    use crate::app_context::testing::live_app_context;

    let two_ranks = (StatusCode::OK, json!({"dp_size": 2}));
    let (base, _) = engine_whose_server_info_turns(two_ranks.clone(), two_ranks).await;
    let context = live_app_context();
    let marks = DashSet::new();
    let bare = base.strip_prefix("http://").expect("an HTTP base");
    let upsert = add_worker(bare, WorkerRegistrationMode::Upsert);

    let result = execute_job(&upsert, &context, &marks, None).await;

    assert!(result.is_ok(), "{result:?}");
    assert_eq!(
        standing_at(&context, &base),
        [format!("{base}@0"), format!("{base}@1")]
    );
}

#[tokio::test]
async fn an_engine_keeps_its_first_shape_when_its_load_route_turns() {
    use std::sync::atomic::Ordering;

    use http::StatusCode;
    use serde_json::json;

    use crate::app_context::testing::live_app_context;

    let by_rank = (
        StatusCode::OK,
        json!({"loads": [{"dp_rank": 0}, {"dp_rank": 1}]}),
    );
    let unserved = (StatusCode::NOT_FOUND, json!({}));
    for (first, then, ranked, refusal) in [
        (
            by_rank.clone(),
            unserved.clone(),
            true,
            "stands as 2 rank workers and this registration read no data-parallel ranks",
        ),
        (
            unserved,
            by_rank,
            false,
            "stands as one worker and this registration read 2 data-parallel ranks",
        ),
    ] {
        let (base, turned) = engine_whose_route_turns("/v1/loads", first, then).await;
        let context = live_app_context();
        let marks = DashSet::new();
        let upsert = add_worker(&base, WorkerRegistrationMode::Upsert);
        let stands = if ranked {
            vec![format!("{base}@0"), format!("{base}@1")]
        } else {
            vec![base.clone()]
        };

        let first = execute_job(&upsert, &context, &marks, None).await;
        assert!(first.is_ok(), "{first:?}");
        assert_eq!(standing_at(&context, &base), stands);

        turned.store(true, Ordering::Relaxed);
        let second = execute_job(&upsert, &context, &marks, None).await;
        assert!(
            matches!(&second, Err(said) if said.contains(refusal)),
            "{second:?}"
        );
        assert_eq!(standing_at(&context, &base), stands, "the first shape");
    }
}

async fn engine_whose_server_info_turns(
    first: (http::StatusCode, serde_json::Value),
    then: (http::StatusCode, serde_json::Value),
) -> (String, Arc<AtomicBool>) {
    engine_whose_route_turns("/server_info", first, then).await
}

async fn engine_whose_route_turns(
    path: &'static str,
    first: (http::StatusCode, serde_json::Value),
    then: (http::StatusCode, serde_json::Value),
) -> (String, Arc<AtomicBool>) {
    use std::sync::atomic::Ordering;

    use axum::{routing::get, Json};
    use http::StatusCode;
    use serde_json::json;

    use crate::workflow::steps::local::test_support::{json_router, serve_router};

    let turned = Arc::new(AtomicBool::new(false));
    let turning = {
        let turned = Arc::clone(&turned);
        move || {
            let (status, body) = if turned.load(Ordering::Relaxed) {
                then.clone()
            } else {
                first.clone()
            };
            async move { (status, Json(body)) }
        }
    };
    let steady = vec![
        ("/health", StatusCode::OK, json!({"status": "ok"})),
        (
            "/v1/models",
            StatusCode::OK,
            json!({"data": [{"id": "m", "owned_by": "sglang"}]}),
        ),
        (
            "/model_info",
            StatusCode::OK,
            json!({"model_path": "m", "is_generation": true}),
        ),
        ("/server_info", StatusCode::OK, json!({"dp_size": 2})),
        (
            "/v1/loads",
            StatusCode::OK,
            json!({"loads": [{"dp_rank": 0}, {"dp_rank": 1}]}),
        ),
    ];
    let steady = steady.into_iter().filter(|(route, ..)| *route != path);
    let router = json_router(steady.collect()).route(path, get(turning));
    (serve_router(router).await, turned)
}

fn add_worker(base: &str, registration_mode: WorkerRegistrationMode) -> Job {
    Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(WorkerSpec::new(base)),
        registration_mode,
        expected_pool_tls_digest: None,
    }
}

fn standing_at(context: &AppContext, base: &str) -> Vec<String> {
    let mut urls: Vec<String> =
        smg_worker::workflow::find_workers_by_url(&context.worker_registry, base)
            .iter()
            .map(|worker| worker.url().to_string())
            .collect();
    urls.sort();
    urls
}

async fn registrations_running(context: &AppContext) -> usize {
    context
        .workflow_engines
        .get()
        .expect("the engines")
        .worker_registration
        .state_store()
        .list_all()
        .await
        .expect("the registration states")
        .iter()
        .filter(|state| {
            matches!(
                state.status,
                WorkflowStatus::Pending | WorkflowStatus::Running
            )
        })
        .count()
}

#[tokio::test]
async fn a_cancelled_registrations_warning_and_status_name_its_worker_masked() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use smg_worker::test_support::RefusedAddress;

    use crate::app_context::testing::live_app_context;
    // Held for the whole case: no other case's listener can draw the
    // port and answer a registration's probe.
    let refused = RefusedAddress::reserve();
    let port = refused.port();
    let first = format!("http://alice:s3cret-a@127.0.0.1:{port}");
    let second = format!("http://bob:s3cret-b@127.0.0.1:{port}");
    let context = live_app_context();
    let add = |url: &str| Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        expected_pool_tls_digest: None,
    };
    let jobs = [add(&first), add(&second)];
    let marks = DashSet::new();
    let cancel_one_then_the_other = async {
        tokio::time::timeout(Duration::from_secs(30), async {
            while registrations_running(&context).await < 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("two registrations running within the bound");
        let ended = cancel_registration_states(&context, &first).await;
        assert_eq!(ended, Ok((1, false)), "the first address ends its own");
        assert_eq!(
            registrations_running(&context).await,
            1,
            "the second, apart by its userinfo alone, still runs"
        );
        let ended = cancel_registration_states(&context, &second).await;
        assert_eq!(ended, Ok((1, false)), "the second address ends its own");
    };
    let [job_a, job_b] = &jobs;
    let (result_a, result_b, ()) = tokio::join!(
        execute_job(job_a, &context, &marks, None),
        execute_job(job_b, &context, &marks, None),
        cancel_one_then_the_other,
    );

    let cancelled = format!("Workflow cancelled for http://***@127.0.0.1:{port}");
    let statuses = Arc::new(DashMap::new());
    for (job, result) in [(job_a, &result_a), (job_b, &result_b)] {
        assert_eq!(result.as_ref().err(), Some(&cancelled));
        QueueTest::record_job_completion(
            job.job_type(),
            job.worker_url(),
            Duration::ZERO,
            result,
            &statuses,
        );
        let status = statuses
            .get(job.worker_url())
            .expect("each registration ends under its own status");
        assert_eq!(status.status, "failed");
        assert_eq!(status.message.as_deref(), Some(cancelled.as_str()));
    }
    assert_eq!(statuses.len(), 2, "one status an address");
    logs.assert(|lines: &[&str]| {
        let failed = lines
            .iter()
            .filter(|line| line.contains("Failed job:"))
            .count();
        let masked = lines
            .iter()
            .filter(|line| line.contains(&format!("error={cancelled}")))
            .count();
        let credentialed: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("s3cret"))
            .collect();
        if failed == 2 && masked == 2 && credentialed.is_empty() {
            return Ok(());
        }
        Err(format!(
            "{failed} failed-job lines, {masked} with the masked text, wanted two of two; \
                 the lines with a credential: {credentialed:#?}"
        ))
    });
}

#[test]
fn a_wasm_module_jobs_key_is_the_module_uuid() {
    let module_uuid = uuid::Uuid::now_v7();
    let descriptor = WasmModuleDescriptor {
        name: "twin".to_string(),
        file_path: "/tmp/twin.wasm".to_string(),
        module_type: WasmModuleType::Middleware,
        attach_points: Vec::new(),
        add_result: None,
    };
    let registration = Job::AddWasmModule {
        config: Box::new(WasmModuleConfigRequest::new(descriptor, module_uuid)),
    };
    assert_eq!(registration.worker_url(), module_uuid.to_string());
    let removal = Job::RemoveWasmModule {
        request: Box::new(WasmModuleRemovalRequest::new(module_uuid)),
    };
    assert_eq!(removal.worker_url(), module_uuid.to_string());
}

#[test]
fn a_waiter_slot_removes_its_own_waiter_alone() {
    let outcomes: Outcomes = Arc::new(DashMap::new());
    let (first, _first_rx) = oneshot::channel();
    outcomes.insert(
        "job-1".to_string(),
        Waiter {
            id: 1,
            sender: first,
        },
    );
    drop(WaiterSlot {
        outcomes: Arc::clone(&outcomes),
        key: "job-1".to_string(),
        id: 1,
    });
    assert!(outcomes.is_empty(), "the caller's own waiter goes with it");

    let (later, _later_rx) = oneshot::channel();
    outcomes.insert(
        "job-1".to_string(),
        Waiter {
            id: 2,
            sender: later,
        },
    );
    drop(WaiterSlot {
        outcomes: Arc::clone(&outcomes),
        key: "job-1".to_string(),
        id: 1,
    });
    assert_eq!(
        outcomes.get("job-1").map(|waiter| waiter.id),
        Some(2),
        "a later waiter under the key stays"
    );
}

#[tokio::test]
async fn a_second_waiter_under_a_held_key_is_refused_and_the_first_kept() {
    let queue = JobQueue::new(JobQueueConfig::default(), Weak::new());
    let key = "http://user:secret@127.0.0.1:8000".to_string();
    let (first, first_rx) = oneshot::channel();
    QueueTest::state(&queue).outcomes.insert(
        key.clone(),
        Waiter {
            id: 1,
            sender: first,
        },
    );
    let second = queue
        .submit_and_wait(
            Job::RefreshWorkerLabels {
                url: key.clone(),
                asker: WorkerJobAsker::Api,
            },
            Duration::from_secs(1),
        )
        .await;
    let shown = Job::shown_worker("RefreshWorkerLabels", &key);
    assert!(!shown.contains("secret"), "{shown}");
    assert_eq!(second, Err(JobOutcomeError::InFlight(shown)));
    assert_eq!(
        QueueTest::state(&queue)
            .outcomes
            .get(&key)
            .map(|waiter| waiter.id),
        Some(1)
    );
    QueueTest::deliver_outcome(
        QueueTest::state(&queue).outcomes,
        &key,
        Some(1),
        Ok("done".to_string()),
    );
    assert!(matches!(first_rx.await, Ok(Ok(ref message)) if message == "done"));
}

#[tokio::test]
async fn a_second_wait_under_a_freed_key_is_taken_and_answered_with_its_own_outcome() {
    use crate::app_context::testing::app_context_for_tests;

    let context = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&context),
    );
    let key = "http://worker:8000".to_string();
    let refresh = |url: &str| Job::RefreshWorkerLabels {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
    };
    let held = Arc::clone(QueueTest::state(&queue).concurrency_limit)
        .acquire_owned()
        .await
        .expect("the dispatcher's permit");

    let first = queue
        .submit_and_wait(refresh(&key), Duration::from_millis(20))
        .await;
    assert!(
        matches!(first, Err(JobOutcomeError::TimedOut(_))),
        "{first:?}"
    );
    assert!(
        QueueTest::state(&queue).outcomes.is_empty(),
        "the first caller's waiter left with it"
    );

    let second = queue.submit_and_wait(refresh(&key), Duration::from_secs(5));
    let release = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(
            QueueTest::state(&queue)
                .outcomes
                .get(&key)
                .map(|waiter| waiter.id),
            Some(2),
            "the second wait holds the key with the next id"
        );
        drop(held);
    };
    let (second, ()) = tokio::join!(second, release);
    assert!(
        matches!(second, Err(JobOutcomeError::Failed(ref reason)) if reason.contains("not initialized")),
        "{second:?}"
    );
    assert!(QueueTest::state(&queue).outcomes.is_empty());
}

#[tokio::test]
async fn an_outcome_reaches_its_waiter_once() {
    let outcomes: Outcomes = Arc::new(DashMap::new());
    let (tx, rx) = oneshot::channel();
    outcomes.insert("job-1".to_string(), Waiter { id: 1, sender: tx });
    QueueTest::deliver_outcome(&outcomes, "job-2", Some(1), Ok("stray".to_string()));
    QueueTest::deliver_outcome(&outcomes, "job-1", Some(1), Ok("done".to_string()));
    assert!(matches!(rx.await, Ok(Ok(ref message)) if message == "done"));
    assert!(outcomes.is_empty());
}

#[tokio::test]
async fn a_late_outcome_does_not_reach_a_later_waiter() {
    let outcomes: Outcomes = Arc::new(DashMap::new());
    let (tx, mut rx) = oneshot::channel();
    outcomes.insert("job-1".to_string(), Waiter { id: 2, sender: tx });
    QueueTest::deliver_outcome(
        &outcomes,
        "job-1",
        Some(1),
        Ok("the first job's".to_string()),
    );
    QueueTest::deliver_outcome(&outcomes, "job-1", None, Ok("a plain submit's".to_string()));
    assert_eq!(outcomes.get("job-1").map(|waiter| waiter.id), Some(2));
    assert!(matches!(
        rx.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    QueueTest::deliver_outcome(&outcomes, "job-1", Some(2), Ok("its own".to_string()));
    assert!(matches!(rx.await, Ok(Ok(ref message)) if message == "its own"));
    assert!(outcomes.is_empty());
}

#[tokio::test]
async fn a_refused_submission_leaves_no_waiter() {
    let queue = JobQueue::new(JobQueueConfig::default(), Weak::new());
    let job = Job::RemoveWasmModule {
        request: Box::new(WasmModuleRemovalRequest::new(uuid::Uuid::now_v7())),
    };
    let outcome = queue.submit_and_wait(job, Duration::from_secs(1)).await;
    assert!(
        matches!(outcome, Err(JobOutcomeError::NotQueued(ref reason)) if reason.contains("shutting down")),
        "{outcome:?}"
    );
    assert!(QueueTest::state(&queue).outcomes.is_empty());
}

#[tokio::test]
async fn a_wait_cancelled_under_a_full_queue_leaves_no_waiter() {
    use crate::{
        app_context::testing::app_context_for_tests, routers::common::snapshot::WorkerRegistry,
    };

    let context = app_context_for_tests(
        RouterConfig::builder().build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 1,
        },
        Arc::downgrade(&context),
    );
    let slot = QueueTest::reserve_slot(&queue)
        .await
        .expect("the queue is open");
    let key = "http://127.0.0.1:8000".to_string();

    let mut wait = Box::pin(queue.submit_and_wait(
        Job::RefreshWorkerLabels {
            url: key.clone(),
            asker: WorkerJobAsker::Api,
        },
        Duration::from_secs(5),
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut wait)
            .await
            .is_err(),
        "the submit parks on the held slot"
    );
    assert!(
        QueueTest::state(&queue).outcomes.contains_key(&key),
        "the waiter is under the key while the submit waits"
    );
    drop(wait);
    assert!(
        QueueTest::state(&queue).outcomes.is_empty(),
        "the caller leaving took its waiter"
    );

    let mut later = Box::pin(queue.submit_and_wait(
        Job::RefreshWorkerLabels {
            url: key.clone(),
            asker: WorkerJobAsker::Api,
        },
        Duration::from_secs(5),
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut later)
            .await
            .is_err(),
        "the later submit parks too"
    );
    assert!(
        QueueTest::state(&queue).outcomes.contains_key(&key),
        "a later caller takes the key"
    );
    drop(later);
    drop(slot);
}

fn spec_for(url: &str, router_config: &RouterConfig) -> WorkerSpec {
    let mut spec = WorkerSpec::new(url);
    apply_startup_worker_config(&mut spec, router_config);
    spec
}

#[test]
fn startup_runtime_is_pinned_only_when_configured() {
    let default_runtime = WorkerSpec::new("ipc:///tmp/smg/engine").runtime_type;

    let mut config = RouterConfig {
        startup_worker_runtime_type: Some(RuntimeType::Vllm),
        ..RouterConfig::default()
    };
    assert_eq!(
        spec_for("ipc:///tmp/smg/engine", &config).runtime_type,
        RuntimeType::Vllm
    );

    config.startup_worker_runtime_type = None;
    assert_eq!(
        spec_for("ipc:///tmp/smg/engine", &config).runtime_type,
        default_runtime
    );
}

#[test]
fn cleanup_never_expires_in_flight_statuses() {
    let pending = JobStatus::pending("AddWorker", "http://w:8000");
    let processing = JobStatus::processing("AddWorker", "http://w:8000");
    let far_future = pending.timestamp + 100_000;

    assert!(!QueueTest::status_expired(&pending, far_future, 300));
    assert!(!QueueTest::status_expired(&processing, far_future, 300));
}

#[test]
fn cleanup_expires_terminal_statuses_after_the_ttl() {
    let failed = JobStatus::failed("AddWorker", "http://w:8000", "boom".to_string());

    assert!(!QueueTest::status_expired(
        &failed,
        failed.timestamp + 299,
        300
    ));
    assert!(QueueTest::status_expired(
        &failed,
        failed.timestamp + 300,
        300
    ));
}

#[test]
fn claim_admits_one_in_flight_job_per_url() {
    let map = Arc::new(DashMap::new());
    let won: Vec<bool> = (0..16)
        .map(|_| {
            let map = Arc::clone(&map);
            std::thread::spawn(move || QueueTest::claim(&map, "http://w:8000", "AddWorker"))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().unwrap())
        .collect();
    assert_eq!(won.iter().filter(|&&w| w).count(), 1);

    map.insert(
        "http://w:8000".to_string(),
        JobStatus::failed("AddWorker", "http://w:8000", "boom".to_string()),
    );
    assert!(QueueTest::claim(&map, "http://w:8000", "AddWorker"));

    map.insert(
        "http://w:8000".to_string(),
        JobStatus::pending("RegisterMcpServer", "http://w:8000"),
    );
    assert!(QueueTest::claim(&map, "http://w:8000", "AddWorker"));
}

#[test]
fn claim_unless_in_flight_yields_to_a_job_of_another_type() {
    let map: DashMap<String, JobStatus> = DashMap::new();
    map.insert(
        "http://w:8000".to_string(),
        JobStatus::processing("AddWorker", "http://w:8000"),
    );
    assert!(!QueueTest::claim_unless_in_flight(
        &map,
        "http://w:8000",
        "RefreshWorkerLabels"
    ));
    assert_eq!(map.get("http://w:8000").unwrap().job_type, "AddWorker");

    map.insert(
        "http://w:8000".to_string(),
        JobStatus::failed("AddWorker", "http://w:8000", "boom".to_string()),
    );
    assert!(QueueTest::claim_unless_in_flight(
        &map,
        "http://w:8000",
        "RefreshWorkerLabels"
    ));
    assert_eq!(
        map.get("http://w:8000").unwrap().job_type,
        "RefreshWorkerLabels"
    );
}

#[test]
fn a_jobs_status_writes_leave_another_jobs_entry_alone() {
    let map: DashMap<String, JobStatus> = DashMap::new();
    let url = "http://w:8000";
    map.insert(url.to_string(), JobStatus::processing("RemoveWorker", url));
    for status in [
        Some(JobStatus::processing("RefreshWorkerLabels", url)),
        Some(JobStatus::failed(
            "RefreshWorkerLabels",
            url,
            "boom".to_string(),
        )),
        None,
    ] {
        QueueTest::record_own_status(&map, url, "RefreshWorkerLabels", status);
        let entry = map.get(url).expect("the other job's entry stays");
        assert_eq!(entry.job_type, "RemoveWorker");
        assert_eq!(entry.status, "processing");
    }

    map.insert(
        url.to_string(),
        JobStatus::pending("RefreshWorkerLabels", url),
    );
    QueueTest::record_own_status(
        &map,
        url,
        "RefreshWorkerLabels",
        Some(JobStatus::processing("RefreshWorkerLabels", url)),
    );
    assert_eq!(map.get(url).unwrap().status, "processing");
    QueueTest::record_own_status(&map, url, "RefreshWorkerLabels", None);
    assert!(map.get(url).is_none());
    QueueTest::record_own_status(
        &map,
        url,
        "RefreshWorkerLabels",
        Some(JobStatus::failed(
            "RefreshWorkerLabels",
            url,
            "boom".to_string(),
        )),
    );
    assert_eq!(map.get(url).unwrap().status, "failed");
}

#[test]
fn a_claimed_submissions_pending_write_leaves_another_jobs_entry_alone() {
    let map: DashMap<String, JobStatus> = DashMap::new();
    let url = "http://w:8000";
    map.insert(url.to_string(), JobStatus::pending("AddWorker", url));
    QueueTest::write_pending(&map, url, "RefreshWorkerLabels", true);
    assert_eq!(map.get(url).unwrap().job_type, "AddWorker");
    QueueTest::write_pending(&map, url, "RefreshWorkerLabels", false);
    assert_eq!(map.get(url).unwrap().job_type, "AddWorker");
    map.insert(url.to_string(), JobStatus::processing("AddWorker", url));
    QueueTest::write_pending(&map, url, "RefreshWorkerLabels", false);
    assert_eq!(map.get(url).unwrap().job_type, "AddWorker");
    map.insert(
        url.to_string(),
        JobStatus::failed("AddWorker", url, "boom".to_string()),
    );
    QueueTest::write_pending(&map, url, "RefreshWorkerLabels", false);
    assert_eq!(map.get(url).unwrap().job_type, "RefreshWorkerLabels");
    map.insert(url.to_string(), JobStatus::pending("RemoveWorker", url));
    QueueTest::write_pending(&map, url, "RefreshWorkerLabels", false);
    assert_eq!(map.get(url).unwrap().job_type, "RefreshWorkerLabels");
    map.remove(url);
    QueueTest::write_pending(&map, url, "RefreshWorkerLabels", true);
    let entry = map.get(url).expect("a vacant entry is written");
    assert_eq!(entry.job_type, "RefreshWorkerLabels");
    assert_eq!(entry.status, "pending");
}

#[tokio::test]
async fn failed_submit_unless_in_flight_releases_its_claim() {
    let queue = JobQueue::new(JobQueueConfig::default(), Weak::new());
    let url = "http://w:8000";
    let job = || Job::RefreshWorkerLabels {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
    };
    assert!(queue.submit_unless_in_flight(job()).await.is_err());
    assert!(QueueTest::state(&queue).status_map.get(url).is_none());
    assert!(queue.submit_unless_in_flight(job()).await.is_err());
}

#[tokio::test]
async fn a_job_kept_behind_the_in_flight_one_runs_when_it_ends() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let url = "http://w:8000";
    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");

    let removal = Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: None,
    };
    assert_eq!(queue.submit_or_defer(removal).await, Ok(false));
    assert!(
        QueueTest::kept_for(&queue, url),
        "the job is kept, not dropped"
    );
    assert_eq!(
        queue.get_status(url).expect("the holder's status").job_type,
        "AddWorker",
        "the holder's status is left to it"
    );

    QueueTest::record_job_completion(
        "AddWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, url));
    let status = queue.get_status(url).expect("the kept job's own status");
    assert_eq!(status.job_type, "RemoveWorker");
    assert_eq!(
        status.status, "failed",
        "the kept job ran once the holder ended"
    );
}

#[tokio::test]
async fn a_refresh_asked_through_the_workers_trait_is_the_queues_refresh() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let jobs: Arc<dyn WorkerJobs> = queue.clone();

    let free = "http://free:8000";
    assert_eq!(
        jobs.refresh_worker_labels(free.to_string(), WorkerJobAsker::Health)
            .await,
        Ok(true)
    );
    assert_eq!(
        queue
            .get_status(free)
            .expect("the refresh's status")
            .job_type,
        "RefreshWorkerLabels"
    );

    let held = "http://held:8000";
    QueueTest::hold_url_for_tests(&queue, held, "AddWorker");
    assert_eq!(
        jobs.refresh_worker_labels(held.to_string(), WorkerJobAsker::Health)
            .await,
        Ok(false)
    );
    assert!(
        QueueTest::kept_for(&queue, held),
        "kept behind the job that holds it"
    );
    assert_eq!(
        queue
            .get_status(held)
            .expect("the holder's status")
            .job_type,
        "AddWorker",
        "the holder's status is left to it"
    );
    QueueTest::record_job_completion(
        "AddWorker",
        held,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        held,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, held));
    assert_eq!(
        queue
            .get_status(held)
            .expect("the kept job's status")
            .job_type,
        "RefreshWorkerLabels",
        "the kept job is the refresh"
    );
}

#[tokio::test]
async fn an_address_reads_as_in_flight_until_its_job_ends() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let jobs: Arc<dyn WorkerJobs> = queue.clone();
    let url = "http://held:8000";
    assert!(!jobs.job_in_flight(url), "no job of the address");

    let ends: [Result<String, String>; 2] = [Ok("done".to_string()), Err("refused".to_string())];
    for (job_type, end) in ["AddWorker", "RemoveWorker"].into_iter().zip(ends) {
        QueueTest::hold_url_for_tests(&queue, url, job_type);
        assert!(jobs.job_in_flight(url), "{job_type} is processing");
        QueueTest::record_job_completion(
            job_type,
            url,
            Duration::ZERO,
            &end,
            QueueTest::state(&queue).status_map,
        );
        assert!(!jobs.job_in_flight(url), "{job_type} ended: {end:?}");
    }

    QueueTest::state(&queue)
        .status_map
        .insert(url.to_string(), JobStatus::pending("AddWorker", url));
    assert!(jobs.job_in_flight(url), "a pending job is in flight");
}

#[tokio::test]
async fn a_kept_job_runs_at_the_dispatcher_completion_of_its_holder() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let url = "http://w:8001";
    QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
    let kept = Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: None,
    };
    assert_eq!(queue.submit_or_defer(kept).await, Ok(false));
    assert!(QueueTest::kept_for(&queue, url));

    queue
        .submit(Job::RefreshWorkerLabels {
            asker: WorkerJobAsker::Api,
            url: url.to_string(),
        })
        .await
        .expect("the holder is queued");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let last = queue
            .get_status(url)
            .map(|status| (status.job_type.to_string(), status.status.to_string()));
        if !QueueTest::kept_for(&queue, url)
            && last == Some(("RemoveWorker".to_string(), "failed".to_string()))
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the kept job did not run at the holder's completion: kept={} last={last:?}",
            QueueTest::kept_for(&queue, url)
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    logs.assert(|lines| {
        for message in [
            "Processing job: type=RefreshWorkerLabels",
            "Running the RemoveWorker job kept",
        ] {
            if !lines
                .iter()
                .any(|line| line.contains(message) && line.contains("asker=Api"))
            {
                return Err(format!("missing asker on {message}"));
            }
        }
        Ok(())
    });
}

#[tokio::test]
async fn a_refresh_kept_beside_a_kept_removal_runs_after_it() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let url = "http://w:8002";
    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");
    let removal = Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: None,
    };
    assert_eq!(queue.submit_or_defer(removal).await, Ok(false));
    let refresh = Job::RefreshWorkerLabels {
        asker: WorkerJobAsker::Health,
        url: url.to_string(),
    };
    assert_eq!(
        queue.submit_or_defer(refresh).await,
        Ok(false),
        "the refresh is kept, neither submitted nor dropped"
    );
    assert!(QueueTest::kept_for(&queue, url));

    QueueTest::record_job_completion(
        "AddWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, url), "both kept jobs ran");
    assert_eq!(
        queue
            .get_status(url)
            .expect("the last kept job's own status")
            .job_type,
        "RefreshWorkerLabels",
        "the refresh ran after the removal, under its own status"
    );
}

#[tokio::test]
async fn a_removal_kept_beside_a_kept_refresh_runs_first() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let url = "http://w:8003";
    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");
    let refresh = Job::RefreshWorkerLabels {
        asker: WorkerJobAsker::Health,
        url: url.to_string(),
    };
    assert_eq!(queue.submit_or_defer(refresh).await, Ok(false));
    let removal = Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: None,
    };
    assert_eq!(queue.submit_or_defer(removal).await, Ok(false));
    assert!(QueueTest::kept_for(&queue, url));
    let first = QueueTest::take_next(QueueTest::state(&queue).kept, url, |_| true)
        .expect("the removal is next");
    let second = QueueTest::take_next(QueueTest::state(&queue).kept, url, |_| true)
        .expect("the refresh follows");
    assert_eq!(
        (first.job_type(), second.job_type()),
        ("RemoveWorker", "RefreshWorkerLabels"),
        "the removal runs first, the refresh after it"
    );
    assert!(
        QueueTest::take_next(QueueTest::state(&queue).kept, url, |_| true).is_none()
            && !QueueTest::kept_for(&queue, url),
        "two slots, nothing else"
    );
    QueueTest::put_back(QueueTest::state(&queue).kept, url, second);
    QueueTest::put_back(QueueTest::state(&queue).kept, url, first);

    QueueTest::record_job_completion(
        "AddWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, url), "both kept jobs ran");
    assert_eq!(
        queue
            .get_status(url)
            .expect("the last kept job's own status")
            .job_type,
        "RefreshWorkerLabels",
        "the refresh ran last: the removal ran first and did not displace it"
    );
}

#[tokio::test]
async fn a_fresh_workers_refresh_kept_beside_an_old_id_removal_runs_after_it() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    let url = "http://w:8005";
    QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
    let old_id_removal = Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: Some(HashMap::from([("old-id".to_string(), None)])),
    };
    assert_eq!(queue.submit_or_defer(old_id_removal).await, Ok(false));
    let fresh_workers_refresh = Job::RefreshWorkerLabels {
        asker: WorkerJobAsker::Health,
        url: url.to_string(),
    };
    assert_eq!(
        queue.submit_or_defer(fresh_workers_refresh).await,
        Ok(false),
        "the refresh is kept beside the removal, not dropped for it"
    );
    let next = QueueTest::take_next(QueueTest::state(&queue).kept, url, |_| true)
        .expect("the removal is next");
    assert!(
        matches!(
            next,
            Job::RemoveWorker {
                expected_revisions: Some(_),
                ..
            }
        ),
        "the old-id removal runs first"
    );
    QueueTest::put_back(QueueTest::state(&queue).kept, url, next);

    QueueTest::record_job_completion(
        "UpdateWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(
        !QueueTest::kept_for(&queue, url),
        "the removal and the refresh both ran"
    );
    assert_eq!(
        queue
            .get_status(url)
            .expect("the last kept job's own status")
            .job_type,
        "RefreshWorkerLabels",
        "the fresh worker's refresh ran after the removal"
    );
}

#[test]
fn a_kept_job_put_back_merges_with_the_removal_kept_meanwhile() {
    let url = "http://w:8004";
    let removal = || Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: None,
    };
    let refresh = || Job::RefreshWorkerLabels {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
    };
    let kinds = |kept: &DashMap<String, Kept<Job>>| {
        kept.get(url).map_or((None, None), |slots| {
            (
                slots.removals.front().map(Job::job_type),
                slots.other.as_ref().map(Job::job_type),
            )
        })
    };

    let kept: DashMap<String, Kept<Job>> = DashMap::new();
    QueueTest::put_back(&kept, url, refresh());
    assert_eq!(
        kinds(&kept),
        (None, Some("RefreshWorkerLabels")),
        "an empty slot takes the job back"
    );

    QueueTest::put_back(
        &kept,
        url,
        Job::RemoveWorker {
            asker: WorkerJobAsker::Api,
            url: url.to_string(),
            expected_revisions: Some(HashMap::new()),
        },
    );
    assert_eq!(
        kinds(&kept),
        (Some("RemoveWorker"), Some("RefreshWorkerLabels")),
        "a removal put back beside a kept refresh keeps both"
    );

    QueueTest::keep(
        &kept,
        url,
        Job::RemoveWorker {
            asker: WorkerJobAsker::Api,
            url: url.to_string(),
            expected_revisions: Some(HashMap::new()),
        },
    );
    QueueTest::put_back(&kept, url, removal());
    assert!(
        kept.get(url).is_some_and(|slots| matches!(
            slots.removals.front(),
            Some(Job::RemoveWorker {
                expected_revisions: None,
                ..
            })
        )),
        "a removal put back merges with the removal kept meanwhile, the unguarded side winning"
    );
    assert_eq!(
        kinds(&kept).1,
        Some("RefreshWorkerLabels"),
        "the other kind's slot is untouched"
    );

    assert_eq!(
        QueueTest::take_next(&kept, url, |_| true).map(|job| job.job_type()),
        Some("RemoveWorker"),
        "the removal is taken first"
    );
    assert_eq!(
        QueueTest::take_next(&kept, url, |_| true).map(|job| job.job_type()),
        Some("RefreshWorkerLabels"),
        "the refresh follows"
    );
    assert!(
        QueueTest::take_next(&kept, url, |_| true).is_none() && !kept.contains_key(url),
        "the URL's entry goes with its last job"
    );
}

#[test]
fn a_put_or_discovery_job_under_a_cancelled_posts_reservation_leaves_its_mark() {
    let registry = WorkerRegistry::new();
    let url = "http://w:8000";
    let reserved = registry.reserve_id_for_url(url);
    let marks: DashSet<WorkerId> = DashSet::new();
    marks.insert(reserved.clone());
    let job = |mode, asker| Job::AddWorker {
        asker,
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: mode,
        expected_pool_tls_digest: None,
    };
    for (kind, mode, asker) in [
        (
            "a PUT's",
            WorkerRegistrationMode::ReplaceById {
                worker_id: reserved.as_str().to_string(),
                expected_revision: 1,
            },
            WorkerJobAsker::Api,
        ),
        (
            "a discovery",
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Discovery,
        ),
    ] {
        let own = own_mark_id(&job(mode, asker), &registry);
        assert_eq!(own, None, "{kind} job owns no mark");
        assert!(!take_mark(&marks, own.as_ref()));
        assert!(marks.contains(&reserved), "{kind} job took the POST's mark");
    }
    let own = own_mark_id(
        &job(WorkerRegistrationMode::CreateOnly, WorkerJobAsker::Api),
        &registry,
    );
    assert_eq!(
        own.as_ref(),
        Some(&reserved),
        "the POST's job owns its reserved id"
    );
    assert!(take_mark(&marks, own.as_ref()));
    assert!(marks.is_empty());
}

#[tokio::test]
async fn a_registrations_cleanup_removal_is_queued_once_per_url() {
    use crate::{
        app_context::testing::app_context_for_tests, routers::common::snapshot::WorkerRegistry,
    };
    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    // A queue that accepts jobs and never runs one: no slot to run one in.
    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 0,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(queue).ok();
    let url = "http://w:8000";
    let entries = || HashMap::from([("worker-id".to_string(), 1u64)]);
    assert_eq!(
        queue_removal(&context, url, entries(), WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Queued)
    );
    assert_eq!(
        queue_removal(&context, url, entries(), WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Behind),
        "a removal in flight owns the URL; the second runs on its heels"
    );
    let status = context
        .worker_job_queue
        .get()
        .and_then(|queue| queue.get_status(url))
        .expect("the removal's entry");
    assert_eq!(status.job_type, "RemoveWorker");
    assert_eq!(status.status, "pending");
    let queue = context.worker_job_queue.get().expect("the queue");
    let slots = QueueTest::state(queue)
        .kept
        .get(url)
        .expect("a removal kept behind the one in flight");
    let Some(Job::RemoveWorker {
        expected_revisions: Some(pins),
        ..
    }) = slots.removals.front()
    else {
        panic!("the kept job is the cleanup's pinned removal")
    };
    assert_eq!(
        pins,
        &HashMap::from([("worker-id".to_string(), Some(1u64))]),
        "the kept removal carries the second cleanup's entries"
    );
}

#[tokio::test]
async fn a_cleanup_behind_a_removal_of_other_workers_keeps_its_own_pins() {
    use crate::{
        app_context::testing::app_context_for_tests, routers::common::snapshot::WorkerRegistry,
    };
    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 0,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(queue).ok();
    let url = "http://w:8000";
    let one = |id: &str, revision: u64| HashMap::from([(id.to_string(), revision)]);
    assert_eq!(
        queue_removal(&context, url, one("old", 1), WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Queued)
    );
    assert_eq!(
        queue_removal(&context, url, one("new", 3), WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Behind),
        "a removal of other workers in flight: the cleanup runs on its heels"
    );
    assert_eq!(
        queue_removal(&context, url, one("third", 5), WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Behind),
        "a later cleanup joins the kept removal"
    );
    let queue = context.worker_job_queue.get().expect("the queue");
    let slots = QueueTest::state(queue)
        .kept
        .get(url)
        .expect("a removal kept behind the one in flight");
    let Some(Job::RemoveWorker {
        expected_revisions: Some(pins),
        ..
    }) = slots.removals.front()
    else {
        panic!("the kept job is a pinned removal")
    };
    assert_eq!(
        pins,
        &HashMap::from([
            ("new".to_string(), Some(3u64)),
            ("third".to_string(), Some(5u64)),
        ]),
        "both cleanups' entries, none of the in-flight removal's"
    );
}

#[tokio::test]
async fn a_failed_claimed_submission_releases_its_claim() {
    let queue = JobQueue::new(JobQueueConfig::default(), Weak::new());
    let job = || Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(WorkerSpec::new("http://w:8000")),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        expected_pool_tls_digest: None,
    };
    let claim = queue.claim_if_idle(&job()).expect("claim acquired");
    assert!(queue.submit_claimed(job(), claim).await.is_err());
    assert!(
        queue.claim_if_idle(&job()).is_some(),
        "a failed submission left its claim"
    );
}

#[tokio::test]
async fn queue_sizing_comes_from_the_config() {
    let context: Weak<AppContext> = Weak::new();
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 7,
            max_concurrent_jobs: 3,
        },
        context,
    );

    assert_eq!(QueueTest::capacity(&queue), 7);
    let (queue_depth, available_permits) = queue.get_load_info();
    assert_eq!(queue_depth, 0);
    assert_eq!(available_permits, 3);
}

#[test]
fn connection_attempts_scale_with_the_success_threshold_floor() {
    let mut config = RouterConfig::default();
    config.health_check.success_threshold = 0;
    assert_eq!(
        spec_for("http://127.0.0.1:8000", &config).max_connection_attempts,
        10
    );
    assert_eq!(
        build_external_worker_config("https://api.example.com", None, &config)
            .max_connection_attempts,
        10
    );

    config.health_check.success_threshold = 3;
    assert_eq!(
        spec_for("http://127.0.0.1:8000", &config).max_connection_attempts,
        30
    );
    assert_eq!(
        build_external_worker_config("https://api.example.com", None, &config)
            .max_connection_attempts,
        config.connection_attempt_budget(RouterConfig::CONFIGURED_WORKER_ATTEMPTS_PER_SUCCESS)
    );
}

/// A PATCH's submission unless a registration is in flight: the check and
/// the claim are one entry operation, and the update's writes stay on its
/// own entry. A registration in flight refuses the update and keeps its
/// entry; a registration that claims the URL after the update's claim
/// keeps its entry through the update's writes.
#[tokio::test]
async fn an_update_submitted_unless_registering_leaves_a_registrations_entry() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    // A queue that accepts jobs and never runs one: no slot to run one in.
    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 0,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    let url = "http://w:8003";
    let update = || Job::UpdateWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        update: Box::new(WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        }),
        worker_id: None,
    };
    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");
    assert_eq!(queue.submit_unless_registering(update()).await, Ok(false));
    let entry = queue.get_status(url).expect("the registration's entry");
    assert_eq!(
        (entry.job_type.as_str(), entry.status.as_str()),
        ("AddWorker", "processing")
    );
    QueueTest::record_job_completion(
        "AddWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    assert_eq!(queue.submit_unless_registering(update()).await, Ok(true));
    let entry = queue.get_status(url).expect("the update's entry");
    assert_eq!(
        (entry.job_type.as_str(), entry.status.as_str()),
        ("UpdateWorker", "pending")
    );
    let registration = Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        expected_pool_tls_digest: None,
    };
    assert!(
        queue.claim_if_idle(&registration).is_some(),
        "the registration takes the entry"
    );
    QueueTest::record_job_completion(
        "UpdateWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    let entry = queue.get_status(url).expect("the registration's entry");
    assert_eq!(
        (entry.job_type.as_str(), entry.status.as_str()),
        ("AddWorker", "pending")
    );
}

fn an_update(url: &str) -> Job {
    Job::UpdateWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        update: Box::new(WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        }),
        worker_id: None,
    }
}

async fn a_full_one_slot_queue(context: &Arc<AppContext>) -> Arc<JobQueue> {
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 0,
        },
        Arc::downgrade(context),
    );
    queue
        .submit(an_update("http://w:8006"))
        .await
        .expect("the first job");
    for _ in 0..1000 {
        if queue.get_load_info().0 == 0 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(
        queue.get_load_info().0,
        0,
        "the dispatcher took the first job"
    );
    queue
        .submit(an_update("http://w:8007"))
        .await
        .expect("the slot");
    assert_eq!(queue.get_load_info().0, 1, "the queue is full");
    queue
}

#[tokio::test]
async fn a_claimed_submission_dropped_in_its_slot_wait_leaves_no_entry() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = a_full_one_slot_queue(&context).await;
    let url = "http://w:8008";
    let wait = Duration::from_millis(50);
    let dropped = tokio::time::timeout(wait, queue.submit_unless_registering(an_update(url))).await;
    assert!(dropped.is_err(), "the update's submission waits for a slot");
    assert!(
        queue.get_status(url).is_none(),
        "the update's claim went with its caller"
    );

    let registration = Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        expected_pool_tls_digest: None,
    };
    let claim = queue
        .claim_if_idle(&registration)
        .expect("the URL takes the next claim");
    let dropped = tokio::time::timeout(wait, queue.submit_claimed(registration, claim)).await;
    assert!(
        dropped.is_err(),
        "the registration's submission waits for a slot"
    );
    assert!(
        queue.get_status(url).is_none(),
        "the registration's claim went with its caller"
    );
}

#[tokio::test]
async fn a_plain_submission_dropped_in_its_slot_wait_leaves_the_entry_it_found() {
    use crate::app_context::testing::create_test_app_context;
    let context = create_test_app_context();
    let queue = a_full_one_slot_queue(&context).await;
    let url = "http://w:8009";
    QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
    let dropped =
        tokio::time::timeout(Duration::from_millis(50), queue.submit(an_update(url))).await;
    assert!(dropped.is_err(), "the plain submission waits for a slot");
    let entry = queue
        .get_status(url)
        .expect("the entry the other job holds");
    assert_eq!(
        (entry.job_type.as_str(), entry.status.as_str()),
        ("UpdateWorker", "processing"),
        "the entry survives the dropped plain submission"
    );
}

#[tokio::test]
async fn a_registration_cancelled_as_its_registry_step_writes_leaves_no_worker_under_its_url() {
    use http::StatusCode;

    use crate::{
        app_context::testing::app_context_for_tests,
        routers::common::snapshot::WorkerRegistry,
        workflow::{
            steps::{local::test_support::serve_json_routes, shared::registration_hold},
            WorkflowEngines,
        },
    };

    let url = serve_json_routes(vec![
        ("/health", StatusCode::OK, serde_json::json!({})),
        (
            "/get_server_info",
            StatusCode::OK,
            serde_json::json!({"model_path": "org/model"}),
        ),
        (
            "/v1/models",
            StatusCode::OK,
            serde_json::json!({"data": [{"id": "served"}]}),
        ),
    ])
    .await;
    let router_config = RouterConfig::default();
    let registry = Arc::new(WorkerRegistry::new());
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
    let hold = registration_hold::place(&url);

    let id = registry.reserve_id_for_url(&url);
    let mut spec = WorkerSpec::new(url.as_str());
    spec.runtime_type = RuntimeType::Sglang;
    let post = queue.submit_and_wait(
        Job::AddWorker {
            asker: WorkerJobAsker::Api,
            config: Box::new(spec),
            registration_mode: WorkerRegistrationMode::CreateOnly,
            expected_pool_tls_digest: None,
        },
        Duration::from_secs(60),
    );
    let delete = async {
        tokio::time::timeout(Duration::from_secs(30), hold.reached.notified())
            .await
            .expect("the registration reaches its registry step");
        assert!(
            registry.get(&id).is_none(),
            "the registry step wrote before its hold"
        );
        let deleted = context
            .worker_service
            .delete_worker(id.as_str())
            .await
            .expect("the DELETE ends a registration in flight");
        assert!(
            registry.get(&id).is_none(),
            "the DELETE found a worker to remove"
        );
        while queue.get_status(&url).is_some_and(|status| {
            status.job_type == "RemoveWorker"
                && matches!(status.status.as_str(), "pending" | "processing")
        }) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        hold.release.notify_one();
        deleted
    };
    let (outcome, deleted) = tokio::join!(post, delete);
    assert_eq!(deleted.url, url);

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (registry.get_by_url(&url).is_some() || queue.get_status(&url).is_some())
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        registry.get_by_url(&url).is_none(),
        "the worker stays under the URL after the DELETE: {outcome:?}"
    );
    assert!(
        registry.get_url_by_id(&id).is_none(),
        "the id still names the URL"
    );
    assert!(
        queue.get_status(&url).is_none(),
        "a job entry is left under the URL"
    );
    let failure = match outcome {
        Err(JobOutcomeError::Failed(reason)) => reason,
        other => panic!("the cancelled registration's job ended otherwise: {other:?}"),
    };
    assert!(
        failure.contains("leave through a queued removal"),
        "the outcome does not name the removal: {failure}"
    );
}

#[tokio::test(start_paused = true)]
async fn only_a_posts_registration_job_ends_the_run_it_stops_waiting_for() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{
        app_context::testing::app_context_for_tests, routers::common::snapshot::WorkerRegistry,
        workflow::WorkflowEngines,
    };

    for (kind, registration_mode, asker, delay_secs, deleted_at, cancels) in [
        (
            "a POST's",
            WorkerRegistrationMode::CreateOnly,
            WorkerJobAsker::Api,
            0,
            None,
            true,
        ),
        (
            "a startup",
            WorkerRegistrationMode::Upsert,
            WorkerJobAsker::Startup,
            0,
            None,
            false,
        ),
        (
            "a POST's, cancelled by a DELETE as its wait ends,",
            WorkerRegistrationMode::CreateOnly,
            WorkerJobAsker::Api,
            0,
            Some(Duration::from_millis(49_500)),
            true,
        ),
        // The engine counts a step's delay on the real clock, which the paused clock outruns, so
        // this run is cancelled before its first probe.
        (
            "a POST's, under a startup delay,",
            WorkerRegistrationMode::CreateOnly,
            WorkerJobAsker::Api,
            5,
            None,
            true,
        ),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port of the system's choice");
        let url = format!(
            "http://{}",
            listener.local_addr().expect("the bound address")
        );
        let probes = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&probes);
        #[expect(
            clippy::disallowed_methods,
            reason = "a test fixture: the stub lives as long as the test's runtime"
        )]
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((connection, _)) = listener.accept().await {
                seen.fetch_add(1, Ordering::SeqCst);
                held.push(connection);
            }
        });
        let router_config = RouterConfig {
            worker_startup_timeout_secs: 20,
            worker_startup_check_interval_secs: 2,
            worker_startup_delay_secs: delay_secs,
            ..RouterConfig::default()
        };
        let context = app_context_for_tests(router_config.clone(), Arc::new(WorkerRegistry::new()));
        assert!(
            context
                .workflow_engines
                .set(WorkflowEngines::new(&router_config))
                .is_ok(),
            "the engines are set once"
        );
        // Each probe outlasts its step's 20-second bound; with the 2-second pause between probes,
        // the third is out from second 44 to 64, across the end of the wait.
        let mut spec = WorkerSpec::new(url.as_str());
        spec.health.timeout_secs = Some(30);
        // The connect bound equals the probe's: the paused clock can leap past an unfinished
        // loopback handshake, and the default 10-second bound would end a probe at half its step's
        // bound.
        spec.http_pool.connect_timeout_secs = Some(30);
        let job = Job::AddWorker {
            asker,
            config: Box::new(spec),
            registration_mode,
            expected_pool_tls_digest: None,
        };

        let marks = DashSet::new();
        let (job_end, ()) = tokio::join!(execute_job(&job, &context, &marks, None), async {
            if let Some(at) = deleted_at {
                tokio::time::sleep(at).await;
                let engine = &workflow_engines(&context)
                    .expect("set above")
                    .worker_registration;
                let runs = engine
                    .state_store()
                    .list_all()
                    .await
                    .expect("the store lists its states");
                engine
                    .cancel_workflow(runs.first().expect("the run's state").instance_id)
                    .await
                    .expect("the run is in the store");
            }
        });
        let failure = job_end.expect_err("the wait ends before the run");

        let runs_left = workflow_engines(&context)
            .expect("set above")
            .worker_registration
            .state_store()
            .list_all()
            .await
            .expect("the store lists its states")
            .len();
        let probes_at_the_jobs_end = probes.load(Ordering::SeqCst);
        tokio::time::sleep(Duration::from_secs(60)).await;
        let probed_on = probes.load(Ordering::SeqCst) > probes_at_the_jobs_end;
        let waited_out = format!(
            "Workflow timeout after {}s for {}",
            50 + delay_secs,
            Job::workflow_label(&url)
        );
        let expected = if cancels {
            format!("{waited_out}; its run was cancelled")
        } else {
            waited_out
        };
        assert_eq!(
            (failure.as_str(), probed_on, runs_left),
            (expected.as_str(), !cancels, usize::from(!cancels)),
            "{kind} registration after its job failed"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_posts_run_that_completes_after_the_waits_last_read_keeps_its_worker() {
    use axum::routing::get;
    use http::StatusCode;
    use tokio::sync::watch;

    use crate::{
        app_context::testing::app_context_for_tests,
        routers::common::snapshot::WorkerRegistry,
        workflow::{
            steps::local::test_support::{json_router, serve_router},
            WorkflowEngines,
        },
    };

    let (open, gate) = watch::channel(false);
    let health = move || {
        let mut gate = gate.clone();
        async move {
            let _ = gate.wait_for(|opened| *opened).await;
            (StatusCode::OK, axum::Json(serde_json::json!({})))
        }
    };
    let router = json_router(vec![
        (
            "/get_server_info",
            StatusCode::OK,
            serde_json::json!({"model_path": "org/model"}),
        ),
        (
            "/v1/models",
            StatusCode::OK,
            serde_json::json!({"data": [{"id": "served"}]}),
        ),
    ])
    .route("/health", get(health));
    let url = serve_router(router).await;
    // With a 21-second startup timeout the job waits 51 seconds, between the wait's reads at
    // seconds 50 and 52; health attempts run from seconds 0, 23 and 46.
    let router_config = RouterConfig {
        worker_startup_timeout_secs: 21,
        worker_startup_check_interval_secs: 2,
        worker_startup_delay_secs: 0,
        ..RouterConfig::default()
    };
    let context = app_context_for_tests(router_config.clone(), Arc::new(WorkerRegistry::new()));
    assert!(
        context
            .workflow_engines
            .set(WorkflowEngines::new(&router_config))
            .is_ok(),
        "the engines are set once"
    );
    let mut spec = WorkerSpec::new(url.as_str());
    spec.health.timeout_secs = Some(30);
    spec.http_pool.connect_timeout_secs = Some(30);
    let job = Job::AddWorker {
        asker: WorkerJobAsker::Api,
        config: Box::new(spec),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        expected_pool_tls_digest: None,
    };

    let marks = DashSet::new();
    let (job_end, ()) = tokio::join!(execute_job(&job, &context, &marks, None), async {
        tokio::time::sleep(Duration::from_millis(50_500)).await;
        open.send_replace(true);
        // Yielding keeps the paused clock still while the loopback calls
        // of the third attempt end: the run completes at second 50.5.
        let engine = &workflow_engines(&context)
            .expect("set above")
            .worker_registration;
        for _ in 0..1_000_000 {
            let runs = engine
                .state_store()
                .list_all()
                .await
                .expect("the store lists its states");
            if runs
                .first()
                .is_some_and(|run| run.status == WorkflowStatus::Completed)
            {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("the run did not complete while the clock stood");
    });
    assert!(
        job_end.is_ok(),
        "a POST whose run completed before its deadline: {job_end:?}"
    );
    assert_eq!(
        standing_at(&context, &url).len(),
        1,
        "the worker the run registered stands"
    );
}

type DeleteSetting = (
    Arc<AppContext>,
    Arc<JobQueue>,
    Arc<WorkerRegistry>,
    Arc<dyn Worker>,
    WorkerId,
);

fn a_delete_setting(url: &str) -> DeleteSetting {
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::identity::basic::{Worker, WorkerType};

    use crate::{
        app_context::testing::app_context_for_tests,
        routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
        workflow::WorkflowEngines,
    };
    let router_config = RouterConfig::default();
    let registry = Arc::new(WorkerRegistry::new());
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
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("served"))
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..Default::default()
            })
            .build(),
    );
    let id = registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    (context, queue, registry, worker, id)
}

#[tokio::test]
async fn a_kept_delete_removal_removes_the_worker_the_delete_saw() {
    let url = "http://10.0.0.9:8000";
    let (context, queue, registry, _worker, id) = a_delete_setting(url);
    QueueTest::hold_url_for_tests(&queue, url, "RemoveWorker");
    context
        .worker_service
        .delete_worker(id.as_str())
        .await
        .expect("the DELETE is admitted");
    assert!(
        QueueTest::kept_for(&queue, url),
        "the DELETE's removal waits for the holder"
    );
    QueueTest::record_job_completion(
        "RemoveWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, url), "the kept removal ran");
    assert!(
        registry.get_by_url(url).is_none(),
        "the DELETE's removal removed the worker it saw"
    );
}

#[tokio::test]
async fn a_kept_delete_removal_removes_the_worker_rebuilt_under_its_id_since_the_delete() {
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::identity::basic::{Worker, WorkerType};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;
    let url = "http://10.0.0.10:8000";
    let (context, queue, registry, first, id) = a_delete_setting(url);
    QueueTest::hold_url_for_tests(&queue, url, "UpdateWorker");
    context
        .worker_service
        .delete_worker(id.as_str())
        .await
        .expect("the DELETE is admitted");
    assert!(
        QueueTest::kept_for(&queue, url),
        "the DELETE's removal waits for the holder"
    );
    let rebuilt: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("served"))
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..Default::default()
            })
            .build(),
    );
    assert!(
        registry.replace_claiming_local(&id, Arc::clone(&rebuilt), first.revision()),
        "the update replaces the worker"
    );
    QueueTest::record_job_completion(
        "UpdateWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, url), "the kept removal ran");
    assert!(
        registry.get_by_url(url).is_none(),
        "the DELETE's removal removed the worker rebuilt under the id it named"
    );
}

#[tokio::test]
async fn a_kept_delete_removal_leaves_a_worker_registered_under_a_fresh_id_since_the_delete() {
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::identity::basic::{Worker, WorkerType};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;
    let url = "http://10.0.0.11:8000";
    let (context, queue, registry, _first, id) = a_delete_setting(url);
    QueueTest::hold_url_for_tests(&queue, url, "RemoveWorker");
    context
        .worker_service
        .delete_worker(id.as_str())
        .await
        .expect("the DELETE is admitted");
    assert!(
        QueueTest::kept_for(&queue, url),
        "the DELETE's removal waits for the holder"
    );
    assert!(
        registry.remove(&id).is_some(),
        "the holder removes the worker the DELETE named"
    );
    let fresh: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("served"))
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..Default::default()
            })
            .build(),
    );
    let fresh_id = registry
        .register(Arc::clone(&fresh))
        .expect("the fresh registration lands");
    assert_ne!(
        fresh_id.as_str(),
        id.as_str(),
        "the registration has a fresh id"
    );
    QueueTest::record_job_completion(
        "RemoveWorker",
        url,
        Duration::ZERO,
        &Ok("done".to_string()),
        QueueTest::state(&queue).status_map,
    );
    QueueTest::run_kept(
        url,
        &context,
        QueueTest::state(&queue).status_map,
        QueueTest::state(&queue).kept,
        QueueTest::state(&queue).cancelled_before_start,
    )
    .await;
    assert!(!QueueTest::kept_for(&queue, url), "the kept removal ran");
    let standing = registry
        .get_by_url(url)
        .expect("the fresh worker stays under the URL");
    assert!(
        Arc::ptr_eq(&standing, &fresh),
        "the worker standing is the fresh registration"
    );
}

fn removal(url: &str, pins: Option<&[(&str, Option<u64>)]>) -> Job {
    Job::RemoveWorker {
        asker: WorkerJobAsker::Api,
        url: url.to_string(),
        expected_revisions: pins.map(|pins| {
            pins.iter()
                .map(|(id, revision)| (id.to_string(), *revision))
                .collect()
        }),
    }
}

fn pins(pins: &[(&str, Option<u64>)]) -> HashMap<String, Option<u64>> {
    pins.iter()
        .map(|(id, revision)| (id.to_string(), *revision))
        .collect()
}

fn kept_removal_pins(
    kept: &DashMap<String, Kept<Job>>,
    url: &str,
) -> Option<HashMap<String, Option<u64>>> {
    let slots = kept.get(url).expect("an entry kept for the URL");
    let Some(Job::RemoveWorker {
        expected_revisions, ..
    }) = slots.removals.front()
    else {
        panic!("a removal kept for the URL");
    };
    expected_revisions.clone()
}

#[test]
fn a_removal_kept_over_a_kept_removal_merges_the_pins_the_wider_pin_staying() {
    let kept = DashMap::new();
    let url = "http://w:8000";
    QueueTest::keep(
        &kept,
        url,
        removal(url, Some(&[("a", Some(1)), ("b", None)])),
    );
    QueueTest::keep(
        &kept,
        url,
        removal(url, Some(&[("b", Some(2)), ("c", Some(3))])),
    );
    assert_eq!(
        kept_removal_pins(&kept, url),
        Some(pins(&[("a", Some(1)), ("b", None), ("c", Some(3))]))
    );
    QueueTest::keep(&kept, url, removal(url, Some(&[("a", None)])));
    assert_eq!(
        kept_removal_pins(&kept, url),
        Some(pins(&[("a", None), ("b", None), ("c", Some(3))]))
    );
}

#[test]
fn an_unguarded_removal_kept_in_either_order_leaves_the_kept_removal_unguarded() {
    let url = "http://w:8000";
    let kept = DashMap::new();
    QueueTest::keep(&kept, url, removal(url, None));
    QueueTest::keep(&kept, url, removal(url, Some(&[("a", Some(1))])));
    assert_eq!(kept_removal_pins(&kept, url), None);
    let kept = DashMap::new();
    QueueTest::keep(&kept, url, removal(url, Some(&[("a", Some(1))])));
    QueueTest::keep(&kept, url, removal(url, None));
    assert_eq!(kept_removal_pins(&kept, url), None);
}

#[test]
fn a_removal_put_back_merges_with_the_removal_kept_since() {
    let kept = DashMap::new();
    let url = "http://w:8000";
    QueueTest::keep(&kept, url, removal(url, Some(&[("b", Some(2))])));
    QueueTest::put_back(&kept, url, removal(url, Some(&[("a", Some(1))])));
    assert_eq!(
        kept_removal_pins(&kept, url),
        Some(pins(&[("a", Some(1)), ("b", Some(2))]))
    );
}

#[tokio::test]
async fn a_health_removal_runs_under_the_revisions_it_names() {
    use crate::{
        app_context::testing::live_app_context, routers::grpc::backend_client::BasicWorkerBuilder,
    };

    async fn ended(queue: &JobQueue, url: &str) {
        while queue
            .get_status(url)
            .is_some_and(|status| matches!(status.status.as_str(), "pending" | "processing"))
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    let context = live_app_context();
    let registry = &context.worker_registry;
    let queue = context.worker_job_queue.get().expect("the live queue");
    let url = "http://w:8000";
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    let id = registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    for (revision, stays) in [(worker.revision() + 1, true), (worker.revision(), false)] {
        queue
            .remove_worker(url.to_string(), &id, revision, WorkerJobAsker::Health)
            .await
            .expect("the removal is queued");
        tokio::time::timeout(Duration::from_secs(30), ended(queue, url))
            .await
            .expect("the removal ends");
        assert_eq!(
            registry.get_by_url(url).is_some(),
            stays,
            "named at revision {revision}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_removal_job_holds_its_url_through_a_long_drain_window() {
    use openai_protocol::worker::HealthCheckConfig;
    use smg_worker::identity::basic::Worker;

    use crate::{
        app_context::testing::live_app_context, routers::grpc::backend_client::BasicWorkerBuilder,
    };

    let context = live_app_context();
    let registry = &context.worker_registry;
    let queue = context.worker_job_queue.get().expect("the live queue");
    let url = "http://w:8000";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .health_config(HealthCheckConfig {
                drain_settle_secs: 900,
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry
        .register(Arc::clone(&worker))
        .expect("the worker registers");
    queue
        .submit(removal(url, None))
        .await
        .expect("the removal is queued");

    tokio::time::sleep(Duration::from_secs(700)).await;
    let status = queue.get_status(url).expect("the job holds the URL");
    assert_eq!(status.status, "processing");
    assert!(
        registry.get_by_url(url).is_some(),
        "the worker drains through its window"
    );

    tokio::time::sleep(Duration::from_secs(300)).await;
    // Wait on real time from here: with the paused clock the cache purge's permit wait lets the
    // clock leap, and the run's bounds lie further off than the deadline.
    tokio::time::resume();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while queue
        .get_status(url)
        .is_some_and(|status| matches!(status.status.as_str(), "pending" | "processing"))
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        queue.get_status(url).is_none(),
        "the job ended without a failure"
    );
    assert!(
        registry.get_by_url(url).is_none(),
        "the removal took the worker"
    );
}

/// The wait counts the selection and registry removal at 10 seconds each, the settle bound, the
/// policy cleanup at the workflow's default 300 seconds and a 10-second tokenizer release.
#[test]
fn a_removal_job_waits_for_the_bound_of_every_step() {
    use smg_worker::workflow::SETTLE_STEP_TIMEOUT;

    assert_eq!(
        removal_wait(),
        SETTLE_STEP_TIMEOUT + Duration::from_secs(330)
    );
}

#[test]
fn an_update_job_waits_for_the_bound_of_every_step() {
    assert_eq!(update_wait(), Duration::from_secs(50));
}

#[test]
fn a_wasm_module_job_waits_for_the_bound_of_every_step() {
    assert_eq!(wasm_registration_wait(), Duration::from_secs(3 * 165));
}

#[test]
fn an_mcp_server_job_waits_for_the_bound_of_every_step() {
    assert_eq!(mcp_registration_wait(), Duration::from_secs(100 * 7200 + 3));
}

#[tokio::test(start_paused = true)]
async fn a_wasm_module_job_reports_a_run_that_ends_past_its_bound() {
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext};

    use crate::workflow::WasmRegistrationWorkflowData;

    let context = create_test_app_context();
    let engines = WorkflowEngines::new(&context.router_config);
    let compile = FunctionStep::new(|_: &mut WorkflowContext<WasmRegistrationWorkflowData>| {
        Box::pin(async {
            tokio::time::sleep(Duration::from_secs(600)).await;
            Ok(StepResult::Success)
        })
    });
    engines
        .wasm_registration
        .register_workflow(
            WorkflowDefinition::new("wasm_module_registration", "A long compile").add_step(
                StepDefinition::new("validate_wasm_component", "Compile", Arc::new(compile))
                    .with_timeout(Duration::from_secs(3600)),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();
    let descriptor = WasmModuleDescriptor {
        name: "late".to_string(),
        file_path: "/modules/late.wasm".to_string(),
        module_type: WasmModuleType::Middleware,
        attach_points: Vec::new(),
        add_result: None,
    };
    let job = Job::AddWasmModule {
        config: Box::new(WasmModuleConfigRequest::new(
            descriptor,
            uuid::Uuid::now_v7(),
        )),
    };

    let started = tokio::time::Instant::now();
    let end = execute_job(&job, &context, &DashSet::new(), None).await;
    assert_eq!(
        end,
        Ok("late completed successfully via workflow".to_string())
    );
    assert!(started.elapsed() >= Duration::from_secs(600));
}

/// After 485 seconds of backoff, the last attempt connects 282 seconds past the slice.
#[tokio::test(start_paused = true)]
async fn an_mcp_server_job_reports_a_connection_made_past_its_bound() {
    use std::sync::atomic::AtomicU32;

    use wfaas::{FunctionStep, StepId, StepResult, WorkflowContext};

    use crate::workflow::McpWorkflowData;

    let context = create_test_app_context();
    let engines = WorkflowEngines::new(&context.router_config);
    let attempts = Arc::new(AtomicU32::new(0));
    let connect = {
        let attempts = Arc::clone(&attempts);
        FunctionStep::new(move |run: &mut WorkflowContext<McpWorkflowData>| {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst) + 1;
            Box::pin(async move {
                if attempt < 100 {
                    std::future::pending::<()>().await;
                }
                tokio::time::sleep(Duration::from_secs(7000)).await;
                run.data.connected = true;
                Ok(StepResult::Success)
            })
        })
    };
    let mut workflow = create_mcp_registration_workflow();
    workflow
        .steps
        .iter_mut()
        .find(|step| step.id == StepId::new("connect_mcp_server"))
        .expect("the connection step")
        .executor = Arc::new(connect);
    engines.mcp.register_workflow(workflow).unwrap();
    context.workflow_engines.set(engines).unwrap();
    let job = Job::RegisterMcpServer {
        config: Box::new(McpServerConfigRequest {
            name: "late".to_string(),
            config: serde_json::from_value(serde_json::json!({
                "name": "late",
                "protocol": "streamable",
                "url": "http://127.0.0.1:9/mcp",
                "required": true,
            }))
            .unwrap(),
        }),
    };

    let started = tokio::time::Instant::now();
    let end = execute_job(&job, &context, &DashSet::new(), None).await;
    assert_eq!(
        end,
        Ok("late completed successfully via workflow".to_string())
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 100);
    assert!(started.elapsed() > mcp_registration_wait());
}

#[test]
fn a_runs_bound_counts_every_attempt_of_a_step() {
    use wfaas::{BackoffStrategy, RetryPolicy, StepId};

    let once = run_bound(&create_worker_removal_workflow());
    // The engine runs a step once even under a policy of no attempts.
    for (attempts, more) in [(2, 1), (1, 0), (0, 0)] {
        let mut workflow = create_worker_removal_workflow();
        let cleanup = workflow
            .steps
            .iter_mut()
            .find(|step| step.id == StepId::new("remove_from_policy_registry"))
            .expect("the policy cleanup step");
        cleanup.retry_policy = Some(RetryPolicy {
            max_attempts: attempts,
            backoff: BackoffStrategy::Fixed(Duration::ZERO),
        });

        assert_eq!(
            run_bound(&workflow),
            once + Duration::from_secs(300) * more,
            "{attempts} attempts"
        );
    }
}

#[test]
fn no_removal_step_retries_without_end() {
    use wfaas::FailureAction;

    for step in &create_worker_removal_workflow().steps {
        assert!(
            step.on_failure != FailureAction::RetryIndefinitely,
            "{} retries without end",
            step.name
        );
    }
}

#[test]
fn a_tokenizer_job_waits_for_the_bound_of_every_step() {
    assert_eq!(tokenizer_registration_wait(), Duration::from_secs(3 * 300));
}

/// After two 300-second timeouts and two 2-second backoffs, the third attempt finishes past the 900-second slice.
#[tokio::test(start_paused = true)]
async fn a_tokenizer_job_reports_a_run_that_ends_past_its_bound() {
    use std::sync::atomic::AtomicU32;

    use openai_protocol::{model_card::ModelCard, worker::WorkerType};
    use smg_worker::{
        identity::basic::ConnectionMode, test_support::no_health_check, worker::WorkerStatus,
    };
    use wfaas::{FunctionStep, StepId, StepResult, WorkflowContext};

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::TokenizerWorkflowData,
    };

    let context = create_test_app_context();
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31050")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    context.worker_registry.register(Arc::new(worker)).unwrap();

    let engines = WorkflowEngines::new(&context.router_config);
    let attempts = Arc::new(AtomicU32::new(0));
    let load = {
        let attempts = Arc::clone(&attempts);
        FunctionStep::new(move |_: &mut WorkflowContext<TokenizerWorkflowData>| {
            let attempt = attempts.fetch_add(1, Ordering::SeqCst) + 1;
            Box::pin(async move {
                if attempt < 3 {
                    std::future::pending::<()>().await;
                }
                tokio::time::sleep(Duration::from_secs(299)).await;
                Ok(StepResult::Success)
            })
        })
    };
    let mut workflow = create_tokenizer_registration_workflow();
    workflow
        .steps
        .iter_mut()
        .find(|step| step.id == StepId::new("load_tokenizer"))
        .expect("the load step")
        .executor = Arc::new(load);
    engines.tokenizer.register_workflow(workflow).unwrap();
    context.workflow_engines.set(engines).unwrap();

    let job = Job::AddTokenizer {
        config: Box::new(TokenizerConfigRequest {
            id: "tok-slow".to_string(),
            name: "m".to_string(),
            source: "m".to_string(),
            chat_template_path: None,
            cache_config: None,
            fail_on_duplicate: false,
            for_worker: true,
        }),
    };
    context.tokenizer_load_failures.load_started("m");

    let started = tokio::time::Instant::now();
    let end = execute_job(&job, &context, &DashSet::new(), None).await;
    assert_eq!(
        end,
        Ok("tok-slow completed successfully via workflow".to_string())
    );
    assert_eq!(attempts.load(Ordering::SeqCst), 3);
    assert!(started.elapsed() > tokenizer_registration_wait());
    assert_eq!(context.tokenizer_load_failures.get("m"), None);
}

#[tokio::test]
async fn a_failed_create_does_not_release_a_retrys_newer_reservation() {
    use std::sync::Mutex;

    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, WorkflowContext, WorkflowDefinition,
        WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerWorkflowData,
    };

    let context = create_test_app_context();
    let url = "http://late-release-retry:8000";
    let retry_slot: Arc<Mutex<Option<WorkerId>>> = Arc::new(Mutex::new(None));
    let step_registry = Arc::clone(&context.worker_registry);
    let step_retry = Arc::clone(&retry_slot);
    let step = FunctionStep::new(move |_: &mut WorkflowContext<WorkerWorkflowData>| {
        let registry = Arc::clone(&step_registry);
        let retry_slot = Arc::clone(&step_retry);
        Box::pin(async move {
            let worker = Arc::new(BasicWorkerBuilder::new(url).build());
            let old_id = registry.register(worker).expect("first worker registers");
            assert!(registry.remove(&old_id).is_some());
            let retry_id = registry.reserve_id_for_url(url);
            assert_ne!(retry_id, old_id);
            *retry_slot.lock().unwrap() = Some(retry_id);
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("fail"),
                message: "later step failed".to_string(),
            })
        })
    });
    let engines = WorkflowEngines::new(&context.router_config);
    let workflow = WorkflowDefinition::new("worker_registration", "test failed create").add_step(
        StepDefinition::new(
            "fail",
            "Fail after removal and retry reserve",
            Arc::new(step),
        )
        .with_retry(single_attempt())
        .with_failure_action(FailureAction::FailWorkflow),
    );
    engines
        .worker_registration
        .register_workflow(workflow)
        .unwrap();
    context.workflow_engines.set(engines).unwrap();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));

    let old_id = context.worker_registry.reserve_id_for_url(url);
    let outcome = queue
        .submit_and_wait(
            Job::AddWorker {
                config: Box::new(WorkerSpec::new(url)),
                registration_mode: WorkerRegistrationMode::CreateOnly,
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
            Duration::from_secs(5),
        )
        .await;
    match outcome {
        Err(JobOutcomeError::Failed(message)) => {
            assert!(
                message.contains("later step failed"),
                "unexpected failure message: {message}"
            );
        }
        other => panic!("expected JobOutcomeError::Failed, got {other:?}"),
    }

    let retry_id = retry_slot
        .lock()
        .unwrap()
        .clone()
        .expect("step reserved retry id");
    assert_ne!(retry_id, old_id);
    assert_eq!(
        context.worker_registry.get_id_by_url_or_reservation(url),
        Some(retry_id),
        "a failed create must not erase a retry's newer reservation"
    );
}

async fn recv_gate<T>(rx: &mut mpsc::UnboundedReceiver<T>, label: &str) -> T {
    tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {label}"))
        .unwrap_or_else(|| panic!("{label} channel closed"))
}

async fn wait_until(mut done: impl FnMut() -> bool, what: &str) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !done() {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn same_id_upsert_preserves_failed_delete_in_worker_status() {
    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
            RegisterWorkersStep,
        },
    };

    let context = create_test_app_context();
    let (reg_tx, mut reg_rx) = mpsc::unbounded_channel::<(String, oneshot::Sender<()>)>();
    let (rem_tx, mut rem_rx) =
        mpsc::unbounded_channel::<(String, oneshot::Sender<Result<(), String>>)>();

    let prep_step = FunctionStep::new(move |ctx: &mut WorkflowContext<WorkerWorkflowData>| {
        let reg_tx = reg_tx.clone();
        let url = ctx.data.config.url.clone();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&url).build());
        ctx.data.actual_workers = Some(vec![worker]);
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            reg_tx.send((url, tx)).unwrap();
            let _ = rx.await;
            Ok(StepResult::Success)
        })
    });
    let rem_step = FunctionStep::new(
        move |ctx: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
            let rem_tx = rem_tx.clone();
            let url = ctx.data.config.url.clone();
            Box::pin(async move {
                let (tx, rx) = oneshot::channel();
                rem_tx.send((url, tx)).unwrap();
                match rx.await {
                    Ok(Ok(())) => Ok(StepResult::Success),
                    Ok(Err(message)) => Err(WorkflowError::StepFailed {
                        step_id: StepId::new("gated_removal"),
                        message,
                    }),
                    Err(_) => Err(WorkflowError::StepFailed {
                        step_id: StepId::new("gated_removal"),
                        message: "gate closed".to_string(),
                    }),
                }
            })
        },
    );

    let engines = WorkflowEngines::new(&context.router_config);
    let reg_workflow = WorkflowDefinition::new("worker_registration", "gated upsert")
        .add_step(
            StepDefinition::new("prepare_worker", "Prepare worker", Arc::new(prep_step))
                .with_retry(single_attempt())
                .with_failure_action(FailureAction::FailWorkflow),
        )
        .add_step(
            StepDefinition::new(
                "register_workers",
                "Register workers",
                Arc::new(RegisterWorkersStep),
            )
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["prepare_worker"]),
        );
    let rem_workflow = WorkflowDefinition::new("worker_removal", "gated removal").add_step(
        StepDefinition::new("gated_removal", "Gated removal", Arc::new(rem_step))
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow),
    );
    engines
        .worker_registration
        .register_workflow(reg_workflow)
        .unwrap();
    engines
        .worker_removal
        .register_workflow(rem_workflow)
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));

    let url1 = "http://same-id-upsert-order1:8000";
    let id1 = context
        .worker_registry
        .register(Arc::new(BasicWorkerBuilder::new(url1).build()))
        .expect("worker registered");
    assert_eq!(
        queue
            .submit_or_defer(Job::RemoveWorker {
                url: url1.to_string(),
                expected_revisions: Some(HashMap::from([(id1.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            })
            .await,
        Ok(true)
    );
    let (rem_url1, del1_done) = recv_gate(&mut rem_rx, "same-id order1 removal").await;
    assert_eq!(rem_url1, url1);

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url1),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (reg_url1, reg1_release) = recv_gate(&mut reg_rx, "same-id order1 registration").await;
    assert_eq!(reg_url1, url1);
    reg1_release.send(()).unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.get_status(url1).is_some() {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert_eq!(
        context.worker_registry.get_id_by_url(url1),
        Some(id1.clone()),
        "in-place Upsert must retain standing worker id"
    );

    del1_done.send(Err("drain timed out".to_string())).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url1) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }

    let status1 = queue
        .get_worker_status(url1, id1.as_str())
        .expect("in-place same-ID Upsert must not hide later DELETE drain timeout");
    assert_eq!(status1.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status1.status, "failed");
    assert!(
        status1
            .message
            .as_deref()
            .is_some_and(|m| m.contains("drain timed out")),
        "unexpected removal failure message: {:?}",
        status1.message
    );

    let url2 = "http://same-id-upsert-order2:8000";
    let id2 = context
        .worker_registry
        .register(Arc::new(BasicWorkerBuilder::new(url2).build()))
        .expect("worker registered");
    let (del2_outcome, reg2_release) = tokio::join!(
        queue.submit_and_wait(
            Job::RemoveWorker {
                url: url2.to_string(),
                expected_revisions: Some(HashMap::from([(id2.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            },
            Duration::from_secs(5),
        ),
        async {
            let (rem_url2, del2_done) = recv_gate(&mut rem_rx, "same-id order2 removal").await;
            assert_eq!(rem_url2, url2);

            assert_eq!(
                queue
                    .add_worker(
                        WorkerSpec::new(url2),
                        WorkerRegistrationMode::Upsert,
                        WorkerJobAsker::Discovery,
                    )
                    .await,
                Ok(true)
            );
            let (reg_url2, reg2_release) =
                recv_gate(&mut reg_rx, "same-id order2 registration").await;
            assert_eq!(reg_url2, url2);

            del2_done.send(Err("drain timed out".to_string())).unwrap();
            reg2_release
        },
    );
    assert!(matches!(del2_outcome, Err(JobOutcomeError::Failed(_))));

    reg2_release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url2) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert_eq!(
        context.worker_registry.get_id_by_url(url2),
        Some(id2.clone())
    );

    let status2 = queue.get_worker_status(url2, id2.as_str()).expect(
        "in-place same-ID Upsert finishing after DELETE failed must restore DELETE failure",
    );
    assert_eq!(status2.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status2.status, "failed");
    assert!(
        status2
            .message
            .as_deref()
            .is_some_and(|m| m.contains("drain timed out")),
        "unexpected removal failure message: {:?}",
        status2.message
    );
}

#[tokio::test]
async fn fresh_id_upsert_retires_failed_delete_in_worker_status() {
    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
            RegisterWorkersStep,
        },
    };

    let context = create_test_app_context();
    let (reg_tx, mut reg_rx) = mpsc::unbounded_channel::<(String, oneshot::Sender<()>)>();
    let (rem_tx, mut rem_rx) =
        mpsc::unbounded_channel::<(String, oneshot::Sender<Result<(), String>>)>();

    let prep_step = FunctionStep::new(move |ctx: &mut WorkflowContext<WorkerWorkflowData>| {
        let reg_tx = reg_tx.clone();
        let url = ctx.data.config.url.clone();
        let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(&url).build());
        ctx.data.actual_workers = Some(vec![worker]);
        Box::pin(async move {
            let (tx, rx) = oneshot::channel();
            reg_tx.send((url, tx)).unwrap();
            let _ = rx.await;
            Ok(StepResult::Success)
        })
    });
    let rem_step = FunctionStep::new(
        move |ctx: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
            let rem_tx = rem_tx.clone();
            let url = ctx.data.config.url.clone();
            Box::pin(async move {
                let (tx, rx) = oneshot::channel();
                rem_tx.send((url, tx)).unwrap();
                match rx.await {
                    Ok(Ok(())) => Ok(StepResult::Success),
                    Ok(Err(message)) => Err(WorkflowError::StepFailed {
                        step_id: StepId::new("gated_removal"),
                        message,
                    }),
                    Err(_) => Err(WorkflowError::StepFailed {
                        step_id: StepId::new("gated_removal"),
                        message: "gate closed".to_string(),
                    }),
                }
            })
        },
    );

    let engines = WorkflowEngines::new(&context.router_config);
    let reg_workflow = WorkflowDefinition::new("worker_registration", "gated upsert")
        .add_step(
            StepDefinition::new("prepare_worker", "Prepare worker", Arc::new(prep_step))
                .with_retry(single_attempt())
                .with_failure_action(FailureAction::FailWorkflow),
        )
        .add_step(
            StepDefinition::new(
                "register_workers",
                "Register workers",
                Arc::new(RegisterWorkersStep),
            )
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["prepare_worker"]),
        );
    let rem_workflow = WorkflowDefinition::new("worker_removal", "gated removal").add_step(
        StepDefinition::new("gated_removal", "Gated removal", Arc::new(rem_step))
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow),
    );
    engines
        .worker_registration
        .register_workflow(reg_workflow)
        .unwrap();
    engines
        .worker_removal
        .register_workflow(rem_workflow)
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));

    let url1 = "http://fresh-id-upsert-order1:8000";
    let old_id1 = context
        .worker_registry
        .register(Arc::new(BasicWorkerBuilder::new(url1).build()))
        .expect("old worker registered");
    assert_eq!(
        queue
            .submit_or_defer(Job::RemoveWorker {
                url: url1.to_string(),
                expected_revisions: Some(HashMap::from([(old_id1.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            })
            .await,
        Ok(true)
    );
    let (rem_url1, del1_done) = recv_gate(&mut rem_rx, "fresh-id order1 removal").await;
    assert_eq!(rem_url1, url1);
    assert!(context.worker_registry.remove(&old_id1).is_some());

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url1),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (reg_url1, reg1_release) = recv_gate(&mut reg_rx, "fresh-id order1 registration").await;
    assert_eq!(reg_url1, url1);
    reg1_release.send(()).unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.get_status(url1).is_some() {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    let new_id1 = context
        .worker_registry
        .get_id_by_url(url1)
        .expect("fresh worker registered");
    assert_ne!(new_id1, old_id1, "fresh Upsert must assign a new worker id");

    del1_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url1) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }

    assert!(
        queue.get_worker_status(url1, new_id1.as_str()).is_none(),
        "fresh-ID Upsert must retire late DELETE failure for predecessor"
    );
    assert!(queue.get_status(url1).is_none());

    let url2 = "http://fresh-id-upsert-order2:8000";
    let old_id2 = context
        .worker_registry
        .register(Arc::new(BasicWorkerBuilder::new(url2).build()))
        .expect("old worker registered");
    let (del2_outcome, reg2_release) = tokio::join!(
        queue.submit_and_wait(
            Job::RemoveWorker {
                url: url2.to_string(),
                expected_revisions: Some(HashMap::from([(old_id2.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            },
            Duration::from_secs(5),
        ),
        async {
            let (rem_url2, del2_done) = recv_gate(&mut rem_rx, "fresh-id order2 removal").await;
            assert_eq!(rem_url2, url2);
            assert!(context.worker_registry.remove(&old_id2).is_some());

            assert_eq!(
                queue
                    .add_worker(
                        WorkerSpec::new(url2),
                        WorkerRegistrationMode::Upsert,
                        WorkerJobAsker::Discovery,
                    )
                    .await,
                Ok(true)
            );
            let (reg_url2, reg2_release) =
                recv_gate(&mut reg_rx, "fresh-id order2 registration").await;
            assert_eq!(reg_url2, url2);

            del2_done
                .send(Err("policy cleanup timed out".to_string()))
                .unwrap();
            reg2_release
        },
    );
    assert!(matches!(del2_outcome, Err(JobOutcomeError::Failed(_))));

    reg2_release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url2) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    let new_id2 = context
        .worker_registry
        .get_id_by_url(url2)
        .expect("fresh worker registered");
    assert_ne!(new_id2, old_id2);

    assert!(
        queue.get_worker_status(url2, new_id2.as_str()).is_none(),
        "fresh-ID Upsert finishing after predecessor DELETE failed must clear deferred failure"
    );
    assert!(queue.get_status(url2).is_none());
}

type GatedUpsertAndRemoval = (
    Arc<AppContext>,
    Arc<JobQueue>,
    mpsc::UnboundedReceiver<(String, oneshot::Sender<()>)>,
    mpsc::UnboundedReceiver<(String, oneshot::Sender<Result<(), String>>)>,
);

type BuildWorkers = fn(&WorkerRegistry, &str) -> Vec<Arc<dyn Worker>>;

fn one_plain_worker(_registry: &WorkerRegistry, url: &str) -> Vec<Arc<dyn Worker>> {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    vec![Arc::new(BasicWorkerBuilder::new(url).build())]
}

fn standing_ranks_rebuilt(registry: &WorkerRegistry, url: &str) -> Vec<Arc<dyn Worker>> {
    use smg_worker::workflow::find_workers_by_url;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    find_workers_by_url(registry, url)
        .iter()
        .map(|rank| Arc::new(BasicWorkerBuilder::carrying(rank).build()) as Arc<dyn Worker>)
        .collect()
}

async fn wait_at_gate(gate: &mpsc::UnboundedSender<(String, oneshot::Sender<()>)>, url: String) {
    let (release, released) = oneshot::channel();
    gate.send((url, release)).unwrap();
    let _ = released.await;
}

fn gated_upsert_and_removal() -> GatedUpsertAndRemoval {
    gated_registration_and_removal(one_plain_worker, false)
}

/// `after_write` holds a registration behind its registry write instead of before it.
fn gated_registration_and_removal(build: BuildWorkers, after_write: bool) -> GatedUpsertAndRemoval {
    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::workflow::{
        data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
        RegisterWorkersStep,
    };

    let context = create_test_app_context();
    let (reg_tx, reg_rx) = mpsc::unbounded_channel::<(String, oneshot::Sender<()>)>();
    let (rem_tx, rem_rx) =
        mpsc::unbounded_channel::<(String, oneshot::Sender<Result<(), String>>)>();

    let registry = Arc::clone(&context.worker_registry);
    let before_write = reg_tx.clone();
    let prep_step = FunctionStep::new(move |ctx: &mut WorkflowContext<WorkerWorkflowData>| {
        let gate = before_write.clone();
        let url = ctx.data.config.url.clone();
        ctx.data.actual_workers = Some(build(&registry, &url));
        Box::pin(async move {
            if !after_write {
                wait_at_gate(&gate, url).await;
            }
            Ok(StepResult::Success)
        })
    });
    let written_step = FunctionStep::new(move |ctx: &mut WorkflowContext<WorkerWorkflowData>| {
        let gate = reg_tx.clone();
        let url = ctx.data.config.url.clone();
        Box::pin(async move {
            if after_write {
                wait_at_gate(&gate, url).await;
            }
            Ok(StepResult::Success)
        })
    });
    let rem_step = FunctionStep::new(
        move |ctx: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
            let rem_tx = rem_tx.clone();
            let url = ctx.data.config.url.clone();
            Box::pin(async move {
                let (tx, rx) = oneshot::channel();
                rem_tx.send((url, tx)).unwrap();
                match rx.await {
                    Ok(Ok(())) => Ok(StepResult::Success),
                    Ok(Err(message)) => Err(WorkflowError::StepFailed {
                        step_id: StepId::new("gated_removal"),
                        message,
                    }),
                    Err(_) => Err(WorkflowError::StepFailed {
                        step_id: StepId::new("gated_removal"),
                        message: "gate closed".to_string(),
                    }),
                }
            })
        },
    );

    let engines = WorkflowEngines::new(&context.router_config);
    let reg_workflow = WorkflowDefinition::new("worker_registration", "gated upsert")
        .add_step(
            StepDefinition::new("prepare_worker", "Prepare worker", Arc::new(prep_step))
                .with_retry(single_attempt())
                .with_failure_action(FailureAction::FailWorkflow),
        )
        .add_step(
            StepDefinition::new(
                "register_workers",
                "Register workers",
                Arc::new(RegisterWorkersStep),
            )
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow)
            .depends_on(&["prepare_worker"]),
        )
        .add_step(
            StepDefinition::new("after_write", "After the write", Arc::new(written_step))
                .with_retry(single_attempt())
                .with_failure_action(FailureAction::FailWorkflow)
                .depends_on(&["register_workers"]),
        );
    let rem_workflow = WorkflowDefinition::new("worker_removal", "gated removal").add_step(
        StepDefinition::new("gated_removal", "Gated removal", Arc::new(rem_step))
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow),
    );
    engines
        .worker_registration
        .register_workflow(reg_workflow)
        .unwrap();
    engines
        .worker_removal
        .register_workflow(rem_workflow)
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    (context, queue, reg_rx, rem_rx)
}

#[tokio::test]
async fn upsert_first_health_removal_failure_does_not_land_on_fresh_successor() {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let (context, queue, mut reg_rx, mut rem_rx) = gated_upsert_and_removal();

    let url1 = "http://upsert-first-health-fail-first:8000";
    let worker_a1: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url1).build());
    let rev1 = worker_a1.revision();
    let old_id1 = context
        .worker_registry
        .register(worker_a1)
        .expect("old worker registered");

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url1),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (reg_url1, reg1_release) = recv_gate(&mut reg_rx, "upsert-first order1 reg").await;
    assert_eq!(reg_url1, url1);

    let (del1_outcome, ()) = tokio::join!(
        queue.submit_and_wait(
            Job::RemoveWorker {
                url: url1.to_string(),
                expected_revisions: Some(HashMap::from([(
                    old_id1.as_str().to_string(),
                    Some(rev1),
                )])),
                asker: WorkerJobAsker::Health,
            },
            Duration::from_secs(5),
        ),
        async {
            let (rem_url1, del1_done) = recv_gate(&mut rem_rx, "upsert-first order1 rem").await;
            assert_eq!(rem_url1, url1);
            assert!(context.worker_registry.remove(&old_id1).is_some());
            del1_done
                .send(Err("policy cleanup timed out".to_string()))
                .unwrap();
        },
    );
    assert!(matches!(del1_outcome, Err(JobOutcomeError::Failed(_))));

    reg1_release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url1) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    let new_id1 = context
        .worker_registry
        .get_id_by_url(url1)
        .expect("fresh worker registered");
    assert_ne!(new_id1, old_id1);
    assert!(
        queue.get_worker_status(url1, new_id1.as_str()).is_none(),
        "deferred health removal failure targeting predecessor A must not land on fresh successor B"
    );
    assert!(queue.get_status(url1).is_none());

    let url2 = "http://upsert-first-health-fail-late:8000";
    let worker_a2: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url2).build());
    let rev2 = worker_a2.revision();
    let old_id2 = context
        .worker_registry
        .register(worker_a2)
        .expect("old worker registered");

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url2),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (reg_url2, reg2_release) = recv_gate(&mut reg_rx, "upsert-first order2 reg").await;
    assert_eq!(reg_url2, url2);

    queue
        .remove_workers_at(
            url2.to_string(),
            vec![(old_id2.clone(), rev2)],
            WorkerJobAsker::Health,
        )
        .await
        .unwrap();
    let (rem_url2, del2_done) = recv_gate(&mut rem_rx, "upsert-first order2 rem").await;
    assert_eq!(rem_url2, url2);
    assert!(context.worker_registry.remove(&old_id2).is_some());

    reg2_release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.get_status(url2).is_some() {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    let new_id2 = context
        .worker_registry
        .get_id_by_url(url2)
        .expect("fresh worker registered");
    assert_ne!(new_id2, old_id2);

    del2_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url2) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert!(
        queue.get_worker_status(url2, new_id2.as_str()).is_none(),
        "late health removal failure targeting predecessor A must not land on fresh successor B"
    );
    assert!(queue.get_status(url2).is_none());

    let url3 = "http://upsert-first-same-id-health-fail:8000";
    let worker_a3: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url3).build());
    let rev3 = worker_a3.revision();
    let id3 = context
        .worker_registry
        .register(worker_a3)
        .expect("standing worker registered");

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url3),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (reg_url3, reg3_release) = recv_gate(&mut reg_rx, "upsert-first same-id reg").await;
    assert_eq!(reg_url3, url3);

    let (del3_outcome, ()) = tokio::join!(
        queue.submit_and_wait(
            Job::RemoveWorker {
                url: url3.to_string(),
                expected_revisions: Some(HashMap::from([(id3.as_str().to_string(), Some(rev3))])),
                asker: WorkerJobAsker::Health,
            },
            Duration::from_secs(5),
        ),
        async {
            let (rem_url3, del3_done) = recv_gate(&mut rem_rx, "upsert-first same-id rem").await;
            assert_eq!(rem_url3, url3);
            del3_done.send(Err("drain timed out".to_string())).unwrap();
        },
    );
    assert!(matches!(del3_outcome, Err(JobOutcomeError::Failed(_))));

    reg3_release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url3) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert_eq!(
        context.worker_registry.get_id_by_url(url3),
        Some(id3.clone())
    );
    let status3 = queue
        .get_worker_status(url3, id3.as_str())
        .expect("health removal failure targeting the same retained worker ID must survive upsert");
    assert_eq!(status3.job_type, WorkerJob::REMOVAL_TYPE);
    assert_eq!(status3.status, "failed");
    assert!(status3
        .message
        .as_deref()
        .is_some_and(|m| m.contains("drain timed out")));
}

#[tokio::test]
async fn mesh_id_retaining_upsert_retires_predecessor_delete_failure() {
    use smg_worker::registry::{RemoteWorkerState, WorkerOrigin};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let (context, queue, mut reg_rx, mut rem_rx) = gated_upsert_and_removal();

    let url1 = "http://mesh-id-upsert-order1:8000";
    let old_id1 = context
        .worker_registry
        .register(Arc::new(BasicWorkerBuilder::new(url1).build()))
        .expect("old worker registered");
    assert_eq!(
        queue
            .submit_or_defer(Job::RemoveWorker {
                url: url1.to_string(),
                expected_revisions: Some(HashMap::from([(old_id1.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            })
            .await,
        Ok(true)
    );
    let (rem_url1, del1_done) = recv_gate(&mut rem_rx, "mesh-id order1 rem").await;
    assert_eq!(rem_url1, url1);
    assert!(context.worker_registry.remove(&old_id1).is_some());

    let mesh_id1 = WorkerId::from_string("mesh-worker-b-1".to_string());
    context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: mesh_id1.as_str().to_string(),
            model_id: "m".to_string(),
            url: url1.to_string(),
            health: true,
            version: 1,
            spec: Vec::new(),
        });
    assert_eq!(
        context.worker_registry.get_id_by_url(url1),
        Some(mesh_id1.clone())
    );
    assert_eq!(
        context.worker_registry.origin_of(&mesh_id1),
        Some(WorkerOrigin::Mesh)
    );

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url1),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (reg_url1, reg1_release) = recv_gate(&mut reg_rx, "mesh-id order1 reg").await;
    assert_eq!(reg_url1, url1);
    reg1_release.send(()).unwrap();

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.get_status(url1).is_some() {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert_eq!(
        context.worker_registry.get_id_by_url(url1),
        Some(mesh_id1.clone()),
        "discovery upsert must retain mesh-imported worker B's ID"
    );
    assert_eq!(
        context.worker_registry.origin_of(&mesh_id1),
        Some(WorkerOrigin::Local)
    );

    del1_done
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url1) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert!(
        queue.get_worker_status(url1, mesh_id1.as_str()).is_none(),
        "late DELETE failure for predecessor A must not appear on mesh-imported worker B"
    );
    assert!(queue.get_status(url1).is_none());

    let url2 = "http://mesh-id-upsert-order2:8000";
    let old_id2 = context
        .worker_registry
        .register(Arc::new(BasicWorkerBuilder::new(url2).build()))
        .expect("old worker registered");
    let mesh_id2 = WorkerId::from_string("mesh-worker-b-2".to_string());

    let (del2_outcome, reg2_release) = tokio::join!(
        queue.submit_and_wait(
            Job::RemoveWorker {
                url: url2.to_string(),
                expected_revisions: Some(HashMap::from([(old_id2.as_str().to_string(), None)])),
                asker: WorkerJobAsker::Api,
            },
            Duration::from_secs(5),
        ),
        async {
            let (rem_url2, del2_done) = recv_gate(&mut rem_rx, "mesh-id order2 rem").await;
            assert_eq!(rem_url2, url2);
            assert!(context.worker_registry.remove(&old_id2).is_some());

            context
                .worker_registry
                .on_remote_worker_state(&RemoteWorkerState {
                    worker_id: mesh_id2.as_str().to_string(),
                    model_id: "m".to_string(),
                    url: url2.to_string(),
                    health: true,
                    version: 1,
                    spec: Vec::new(),
                });
            assert_eq!(
                context.worker_registry.get_id_by_url(url2),
                Some(mesh_id2.clone())
            );

            assert_eq!(
                queue
                    .add_worker(
                        WorkerSpec::new(url2),
                        WorkerRegistrationMode::Upsert,
                        WorkerJobAsker::Discovery,
                    )
                    .await,
                Ok(true)
            );
            let (reg_url2, reg2_release) = recv_gate(&mut reg_rx, "mesh-id order2 reg").await;
            assert_eq!(reg_url2, url2);

            del2_done
                .send(Err("policy cleanup timed out".to_string()))
                .unwrap();
            reg2_release
        },
    );
    assert!(matches!(del2_outcome, Err(JobOutcomeError::Failed(_))));

    reg2_release.send(()).unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while queue.job_in_flight(url2) {
        assert!(std::time::Instant::now() < deadline);
        tokio::task::yield_now().await;
    }
    assert_eq!(
        context.worker_registry.get_id_by_url(url2),
        Some(mesh_id2.clone()),
        "discovery upsert must retain mesh-imported worker B's ID"
    );
    assert_eq!(
        context.worker_registry.origin_of(&mesh_id2),
        Some(WorkerOrigin::Local)
    );
    assert!(
        queue.get_worker_status(url2, mesh_id2.as_str()).is_none(),
        "deferred DELETE failure for predecessor A must not restore onto mesh-imported worker B"
    );
    assert!(queue.get_status(url2).is_none());
}

#[tokio::test]
async fn a_failed_patch_shows_only_to_the_worker_it_names() {
    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, WorkflowContext, WorkflowDefinition,
        WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerUpdateWorkflowData,
    };

    let (context, queue, mut reg_rx, mut rem_rx) = gated_upsert_and_removal();
    assert!(context.worker_job_queue.set(Arc::clone(&queue)).is_ok());
    let (upd_tx, mut upd_rx) = mpsc::unbounded_channel::<(String, oneshot::Sender<String>)>();
    let upd_step = FunctionStep::new(move |ctx: &mut WorkflowContext<WorkerUpdateWorkflowData>| {
        let upd_tx = upd_tx.clone();
        let url = ctx.data.worker_url.clone();
        Box::pin(async move {
            let (fail, failed) = oneshot::channel();
            upd_tx.send((url, fail)).unwrap();
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("gated_update"),
                message: failed.await.unwrap_or_else(|_| "gate closed".to_string()),
            })
        })
    });
    let update = WorkflowDefinition::new("worker_update", "gated update").add_step(
        StepDefinition::new("gated_update", "Gated update", Arc::new(upd_step))
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow),
    );
    workflow_engines(&context)
        .unwrap()
        .worker_update
        .register_workflow(update)
        .unwrap();
    let patch = || -> WorkerUpdateRequest {
        serde_json::from_value(serde_json::json!({"priority": 2})).unwrap()
    };
    let registry = &context.worker_registry;
    let service = &context.worker_service;

    let url = "http://patch-of-a-replaced-worker:8000";
    let worker_a: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
    let rev_a = worker_a.revision();
    let id_a = registry.register(worker_a).expect("worker A registers");
    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (_, release_upsert) = recv_gate(&mut reg_rx, "the upsert").await;
    service
        .update_worker(id_a.as_str(), patch())
        .await
        .expect("the PATCH of A is admitted");
    let (_, fail_patch_a) = recv_gate(&mut upd_rx, "the PATCH of A").await;
    queue
        .remove_workers_at(
            url.to_string(),
            vec![(id_a.clone(), rev_a)],
            WorkerJobAsker::Health,
        )
        .await
        .unwrap();
    let (_, end_removal) = recv_gate(&mut rem_rx, "the health removal of A").await;

    assert!(registry.remove(&id_a).is_some());
    release_upsert.send(()).unwrap();
    wait_until(|| queue.get_status(url).is_none(), "the upsert to end").await;
    let id_b = registry.get_id_by_url(url).expect("successor B registers");
    assert_ne!(id_b, id_a);

    fail_patch_a
        .send("worker A was replaced".to_string())
        .unwrap();
    wait_until(
        || queue.get_worker_status(url, id_a.as_str()).is_some(),
        "the PATCH of A to fail",
    )
    .await;
    end_removal.send(Ok(())).unwrap();
    wait_until(|| !queue.job_in_flight(url), "the removal of A to end").await;
    assert!(
        queue.get_worker_status(url, id_b.as_str()).is_none(),
        "A's failed PATCH must not show on its successor B"
    );

    service
        .update_worker(id_b.as_str(), patch())
        .await
        .expect("the PATCH of B is admitted");
    let (_, fail_patch_b) = recv_gate(&mut upd_rx, "the PATCH of B").await;
    fail_patch_b
        .send("B refused the update".to_string())
        .unwrap();
    wait_until(|| !queue.job_in_flight(url), "the PATCH of B to fail").await;
    let status = queue
        .get_worker_status(url, id_b.as_str())
        .expect("B reads its own failed PATCH");
    assert_eq!(status.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(status.status, "failed");
    assert!(status
        .message
        .as_deref()
        .is_some_and(|m| m.contains("B refused the update")));
    assert!(queue.get_worker_status(url, id_a.as_str()).is_none());
}

#[tokio::test]
async fn an_upsert_that_keeps_expanded_zmq_ranks_keeps_their_delete_failure() {
    use smg_worker::test_support::connected_zmq_group;

    let (context, queue, mut reg_rx, mut rem_rx) =
        gated_registration_and_removal(standing_ranks_rebuilt, false);
    let registry = &context.worker_registry;

    for (url, fails_under_the_upsert) in [
        ("ipc:///tmp/smg-kept-ranks-deferred", true),
        ("ipc:///tmp/smg-kept-ranks-late", false),
    ] {
        let source = connected_zmq_group(url, 2);
        let group_id = registry
            .register(Arc::clone(&source))
            .expect("the pending group registers");
        let ranks = registry
            .expand_connected_zmq_ranks(&group_id, source.revision(), &source)
            .expect("the ranks publish");
        assert_eq!(ranks.len(), 2);
        let delete = Job::RemoveWorker {
            url: url.to_string(),
            expected_revisions: Some(HashMap::from([(group_id.as_str().to_string(), None)])),
            asker: WorkerJobAsker::Api,
        };

        let (deleted, held_upsert) = tokio::join!(
            queue.submit_and_wait(delete, Duration::from_secs(5)),
            async {
                let (_, end_delete) = recv_gate(&mut rem_rx, "the DELETE of the group").await;
                assert_eq!(
                    queue
                        .add_worker(
                            WorkerSpec::new(url),
                            WorkerRegistrationMode::Upsert,
                            WorkerJobAsker::Discovery,
                        )
                        .await,
                    Ok(true)
                );
                let (_, release_upsert) = recv_gate(&mut reg_rx, "the upsert of the group").await;
                if fails_under_the_upsert {
                    end_delete.send(Err("drain timed out".to_string())).unwrap();
                    return Some(release_upsert);
                }
                release_upsert.send(()).unwrap();
                wait_until(|| queue.get_status(url).is_none(), "the upsert to end").await;
                end_delete.send(Err("drain timed out".to_string())).unwrap();
                None
            },
        );
        assert!(matches!(deleted, Err(JobOutcomeError::Failed(_))));
        if let Some(release_upsert) = held_upsert {
            release_upsert.send(()).unwrap();
        }
        wait_until(
            || !queue.job_in_flight(url),
            "the upsert and the DELETE to end",
        )
        .await;

        for (rank_id, rank) in &ranks {
            assert_eq!(
                registry.get_id_by_url(rank.url()).as_ref(),
                Some(rank_id),
                "the upsert keeps each rank under its id"
            );
        }
        let status = queue
            .get_status(url)
            .expect("the DELETE failure of a group the upsert kept must stay");
        assert_eq!(status.job_type, WorkerJob::REMOVAL_TYPE);
        assert_eq!(status.status, "failed");
    }
}

#[tokio::test]
async fn a_registration_whose_worker_left_retires_no_removal_of_the_successor() {
    use smg_worker::registry::RemoteWorkerState;

    let (context, queue, mut reg_rx, mut rem_rx) =
        gated_registration_and_removal(one_plain_worker, true);
    let registry = &context.worker_registry;

    for (url, successor_from_mesh) in [
        ("http://successor-by-startup-upsert:8000", false),
        ("http://successor-by-mesh-import:8000", true),
    ] {
        assert_eq!(
            queue
                .add_worker(
                    WorkerSpec::new(url),
                    WorkerRegistrationMode::Upsert,
                    WorkerJobAsker::Discovery,
                )
                .await,
            Ok(true)
        );
        let (_, release_b) = recv_gate(&mut reg_rx, "the registration of B").await;
        let id_b = registry.get_id_by_url(url).expect("B is registered");
        assert!(registry.remove(&id_b).is_some());

        let release_c = if successor_from_mesh {
            registry.on_remote_worker_state(&RemoteWorkerState {
                worker_id: "mesh-successor-c".to_string(),
                model_id: "m".to_string(),
                url: url.to_string(),
                health: true,
                version: 1,
                spec: Vec::new(),
            });
            None
        } else {
            let startup = Job::AddWorker {
                config: Box::new(WorkerSpec::new(url)),
                registration_mode: WorkerRegistrationMode::Upsert,
                asker: WorkerJobAsker::Startup,
                expected_pool_tls_digest: None,
            };
            queue.submit(startup).await.unwrap();
            Some(recv_gate(&mut reg_rx, "the registration of C").await.1)
        };
        let id_c = registry
            .get_id_by_url(url)
            .expect("successor C is registered");
        assert_ne!(id_c, id_b);
        let rev_c = registry.get(&id_c).expect("C stands").revision();
        let removal = Job::RemoveWorker {
            url: url.to_string(),
            expected_revisions: Some(HashMap::from([(id_c.as_str().to_string(), Some(rev_c))])),
            asker: WorkerJobAsker::Health,
        };

        let (removed, ()) = tokio::join!(
            queue.submit_and_wait(removal, Duration::from_secs(5)),
            async {
                let (_, end_removal) = recv_gate(&mut rem_rx, "the removal of C").await;
                release_b.send(()).unwrap();
                wait_until(
                    || queue.get_status(url).is_none(),
                    "B's registration to end",
                )
                .await;
                end_removal
                    .send(Err("drain timed out".to_string()))
                    .unwrap();
            },
        );
        assert!(matches!(removed, Err(JobOutcomeError::Failed(_))));
        if let Some(release_c) = release_c {
            release_c.send(()).unwrap();
        }
        wait_until(|| !queue.job_in_flight(url), "every job at the URL to end").await;

        let status = queue
            .get_worker_status(url, id_c.as_str())
            .expect("the removal failure of successor C must stay");
        assert_eq!(status.job_type, WorkerJob::REMOVAL_TYPE);
        assert_eq!(status.status, "failed");
        assert!(queue.get_worker_status(url, id_b.as_str()).is_none());
    }
}

#[tokio::test]
async fn a_stale_patch_does_not_modify_a_replacement_worker() {
    use std::{
        future::{poll_fn, Future},
        task::Poll,
    };

    use smg_worker::test_support::connected_zmq_group;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let context = create_test_app_context();
    context
        .workflow_engines
        .set(WorkflowEngines::new(&context.router_config))
        .unwrap();
    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 4,
        },
        Arc::downgrade(&context),
    );
    assert!(context.worker_job_queue.set(Arc::clone(&queue)).is_ok());
    let registry = &context.worker_registry;
    let service = &context.worker_service;

    let url = "http://stale-patch-target:8000";
    let worker_a: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).priority(1).build());
    let id_a = registry.register(worker_a).expect("worker A registers");

    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("single queue slot reserved");
    let patch_a: WorkerUpdateRequest =
        serde_json::from_value(serde_json::json!({"priority": 2})).expect("valid patch");
    let mut parked = Box::pin(service.update_worker(id_a.as_str(), patch_a));
    let polled = poll_fn(|cx| Poll::Ready(parked.as_mut().poll(cx))).await;
    assert!(polled.is_pending(), "PATCH(A) parks on a full queue");

    assert!(registry.remove(&id_a).is_some());
    let worker_b: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).priority(1).build());
    let id_b = registry.register(worker_b).expect("worker B registers");
    assert_ne!(id_b, id_a);

    drop(held);
    parked
        .await
        .expect("PATCH(A) admits once queue capacity opens");
    wait_until(|| !queue.job_in_flight(url), "PATCH(A) to finish").await;

    let held_b = registry.get(&id_b).expect("worker B still stands");
    assert_eq!(
        held_b.priority(),
        1,
        "stale PATCH(A) must not modify replacement worker B"
    );
    assert!(
        queue.get_worker_status(url, id_b.as_str()).is_none(),
        "stale PATCH(A) failure must not show on B"
    );
    let status_a = queue
        .get_worker_status(url, id_a.as_str())
        .expect("stale PATCH(A) records its failure under A");
    assert_eq!(status_a.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(status_a.status, "failed");

    let patch_b: WorkerUpdateRequest =
        serde_json::from_value(serde_json::json!({"priority": 3})).expect("valid patch");
    service
        .update_worker(id_b.as_str(), patch_b)
        .await
        .expect("PATCH(B) admits");
    wait_until(
        || !queue.job_in_flight(url) && registry.get(&id_b).is_some_and(|w| w.priority() == 3),
        "PATCH(B) to update B",
    )
    .await;

    let zmq_url = "ipc:///tmp/smg-stale-patch-zmq";
    let group_p = connected_zmq_group(zmq_url, 2);
    let id_p = registry.register(Arc::clone(&group_p)).expect("group P");
    let ranks_p = registry
        .expand_connected_zmq_ranks(&id_p, group_p.revision(), &group_p)
        .expect("ranks P");

    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("single queue slot reserved");
    let patch_p: WorkerUpdateRequest =
        serde_json::from_value(serde_json::json!({"priority": 7})).expect("valid patch");
    let mut parked_p = Box::pin(service.update_worker(id_p.as_str(), patch_p));
    let polled_p = poll_fn(|cx| Poll::Ready(parked_p.as_mut().poll(cx))).await;
    assert!(polled_p.is_pending(), "PATCH(P) parks on a full queue");

    for (rank_id, _) in ranks_p {
        assert!(registry.remove(&rank_id).is_some());
    }
    let group_q = connected_zmq_group(zmq_url, 2);
    let id_q = registry.register(Arc::clone(&group_q)).expect("group Q");
    let ranks_q = registry
        .expand_connected_zmq_ranks(&id_q, group_q.revision(), &group_q)
        .expect("ranks Q");
    let orig_q_priority = ranks_q[0].1.priority();

    drop(held);
    parked_p.await.expect("PATCH(P) admits");
    wait_until(|| !queue.job_in_flight(zmq_url), "PATCH(P) to finish").await;
    for (rank_id, _) in &ranks_q {
        let held_rank = registry.get(rank_id).expect("rank Q still stands");
        assert_eq!(
            held_rank.priority(),
            orig_q_priority,
            "stale PATCH(P) must not modify replacement ZMQ rank group Q"
        );
    }

    let patch_q: WorkerUpdateRequest =
        serde_json::from_value(serde_json::json!({"priority": 9})).expect("valid patch");
    service
        .update_worker(id_q.as_str(), patch_q)
        .await
        .expect("PATCH(Q) admits");
    wait_until(
        || {
            !queue.job_in_flight(zmq_url)
                && ranks_q
                    .iter()
                    .all(|(rank_id, _)| registry.get(rank_id).is_some_and(|w| w.priority() == 9))
        },
        "PATCH(Q) to update every rank of Q",
    )
    .await;
}

#[tokio::test]
async fn a_deferred_delete_failure_does_not_erase_a_disjoint_workers_failed_patch() {
    use smg_worker::{registry::RemoteWorkerState, workflow::single_attempt};
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, WorkflowContext, WorkflowDefinition,
        WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerUpdateWorkflowData,
    };

    let (context, queue, _reg_rx, mut rem_rx) = gated_upsert_and_removal();
    assert!(context.worker_job_queue.set(Arc::clone(&queue)).is_ok());
    let (upd_tx, mut upd_rx) = mpsc::unbounded_channel::<(String, oneshot::Sender<String>)>();
    let upd_step = FunctionStep::new(move |ctx: &mut WorkflowContext<WorkerUpdateWorkflowData>| {
        let upd_tx = upd_tx.clone();
        let url = ctx.data.worker_url.clone();
        Box::pin(async move {
            let (fail, failed) = oneshot::channel();
            upd_tx.send((url, fail)).unwrap();
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("gated_update"),
                message: failed.await.unwrap_or_else(|_| "gate closed".to_string()),
            })
        })
    });
    let update = WorkflowDefinition::new("worker_update", "gated update").add_step(
        StepDefinition::new("gated_update", "Gated update", Arc::new(upd_step))
            .with_retry(single_attempt())
            .with_failure_action(FailureAction::FailWorkflow),
    );
    workflow_engines(&context)
        .unwrap()
        .worker_update
        .register_workflow(update)
        .unwrap();
    let patch = || -> WorkerUpdateRequest {
        serde_json::from_value(serde_json::json!({"priority": 2})).unwrap()
    };
    let registry = &context.worker_registry;
    let service = &context.worker_service;

    for (url, delete_fails_first) in [
        ("http://disjoint-del-first:8000", true),
        ("http://disjoint-patch-first:8000", false),
    ] {
        let worker_a: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new(url).build());
        let id_a = registry.register(worker_a).expect("worker A registers");
        let id_b = WorkerId::new();
        let delete = Job::RemoveWorker {
            url: url.to_string(),
            expected_revisions: Some(HashMap::from([(id_a.as_str().to_string(), None)])),
            asker: WorkerJobAsker::Api,
        };
        let (deleted, held_patch) = tokio::join!(
            queue.submit_and_wait(delete, Duration::from_secs(5)),
            async {
                let (_, end_delete) = recv_gate(&mut rem_rx, "DELETE(A)").await;

                assert!(registry.remove(&id_a).is_some());
                registry.on_remote_worker_state(&RemoteWorkerState {
                    worker_id: id_b.as_str().to_string(),
                    model_id: "m".to_string(),
                    url: url.to_string(),
                    health: true,
                    version: 1,
                    spec: Vec::new(),
                });

                service
                    .update_worker(id_b.as_str(), patch())
                    .await
                    .expect("PATCH(B) admits");
                let (_, fail_patch_b) = recv_gate(&mut upd_rx, "PATCH(B)").await;

                if delete_fails_first {
                    end_delete
                        .send(Err("cleanup timed out".to_string()))
                        .unwrap();
                    return Some(fail_patch_b);
                }
                fail_patch_b
                    .send("B refused the update".to_string())
                    .unwrap();
                wait_until(
                    || {
                        queue
                            .get_worker_status(url, id_b.as_str())
                            .is_some_and(|s| s.status == "failed")
                    },
                    "PATCH(B) to fail",
                )
                .await;
                end_delete
                    .send(Err("cleanup timed out".to_string()))
                    .unwrap();
                None
            },
        );
        assert!(matches!(deleted, Err(JobOutcomeError::Failed(_))));
        if let Some(fail_patch_b) = held_patch {
            fail_patch_b
                .send("B refused the update".to_string())
                .unwrap();
        }

        wait_until(|| !queue.job_in_flight(url), "both jobs to end").await;

        let status_b = queue
            .get_worker_status(url, id_b.as_str())
            .expect("disjoint DELETE(A) failure must not hide B's failed PATCH");
        assert_eq!(status_b.job_type, WorkerJob::UPDATE_TYPE);
        assert_eq!(status_b.status, "failed");
        assert!(status_b
            .message
            .as_deref()
            .is_some_and(|m| m.contains("B refused the update")));

        let status_a = queue
            .get_worker_status(url, id_a.as_str())
            .expect("DELETE(A) failure stays preserved separately for A");
        assert_eq!(status_a.job_type, WorkerJob::REMOVAL_TYPE);
        assert_eq!(status_a.status, "failed");
        assert!(status_a
            .message
            .as_deref()
            .is_some_and(|m| m.contains("cleanup timed out")));
    }

    let url_ok = "http://disjoint-del-ok-after-patch-fail:8000";
    let mesh_ok = WorkerId::new();
    registry.on_remote_worker_state(&RemoteWorkerState {
        worker_id: mesh_ok.as_str().to_string(),
        model_id: "m".to_string(),
        url: url_ok.to_string(),
        health: true,
        version: 1,
        spec: Vec::new(),
    });
    service
        .update_worker(mesh_ok.as_str(), patch())
        .await
        .expect("PATCH(B) admits");
    let (_, fail_patch_ok) = recv_gate(&mut upd_rx, "PATCH(B) before del ok").await;
    fail_patch_ok
        .send("B refused the update".to_string())
        .unwrap();
    wait_until(
        || !queue.job_in_flight(url_ok),
        "PATCH(B) to finish before stale removal",
    )
    .await;

    queue
        .remove_workers_at(
            url_ok.to_string(),
            vec![(WorkerId::new(), 0)],
            WorkerJobAsker::Health,
        )
        .await
        .unwrap();
    let (_, end_ok) = recv_gate(&mut rem_rx, "stale Health removal(A)").await;
    end_ok.send(Ok(())).unwrap();
    wait_until(|| !queue.job_in_flight(url_ok), "stale removal to end").await;

    let status_ok = queue
        .get_worker_status(url_ok, mesh_ok.as_str())
        .expect("successful removal pinned to A must not retire B's failed PATCH");
    assert_eq!(status_ok.job_type, WorkerJob::UPDATE_TYPE);
    assert_eq!(status_ok.status, "failed");
}

#[tokio::test]
async fn an_upsert_after_expanded_zmq_ranks_left_retires_their_delete_failure() {
    use smg_worker::test_support::connected_zmq_group;

    let (context, queue, mut reg_rx, mut rem_rx) =
        gated_registration_and_removal(standing_ranks_rebuilt, false);
    let registry = &context.worker_registry;

    let url = "ipc:///tmp/smg-departed-ranks-retire-delete";
    let source = connected_zmq_group(url, 2);
    let group_id = registry
        .register(Arc::clone(&source))
        .expect("the pending group registers");
    let ranks = registry
        .expand_connected_zmq_ranks(&group_id, source.revision(), &source)
        .expect("the ranks publish");

    assert_eq!(
        queue
            .add_worker(
                WorkerSpec::new(url),
                WorkerRegistrationMode::Upsert,
                WorkerJobAsker::Discovery,
            )
            .await,
        Ok(true)
    );
    let (_, release_upsert) = recv_gate(&mut reg_rx, "upsert carrying stale Expanded(P)").await;

    queue
        .submit(Job::RemoveWorker {
            url: url.to_string(),
            expected_revisions: Some(HashMap::from([(group_id.as_str().to_string(), None)])),
            asker: WorkerJobAsker::Api,
        })
        .await
        .unwrap();
    let (_, end_delete) = recv_gate(&mut rem_rx, "DELETE(P)").await;

    for (rank_id, _) in ranks {
        assert!(registry.remove(&rank_id).is_some());
    }
    assert!(registry.get_url_by_id(&group_id).is_none());

    release_upsert.send(()).unwrap();
    wait_until(|| queue.get_status(url).is_none(), "fresh upsert to end").await;

    end_delete
        .send(Err("policy cleanup timed out".to_string()))
        .unwrap();
    wait_until(|| !queue.job_in_flight(url), "DELETE(P) to end").await;

    assert!(
        queue.get_status(url).is_none(),
        "upsert registering fresh ranks after old ZMQ group left must retire old group's DELETE failure"
    );
}
