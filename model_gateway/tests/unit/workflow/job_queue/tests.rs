use std::sync::{atomic::AtomicBool, mpsc as std_mpsc, Weak};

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
        let ended = cancel_registration_states(&context, &first, None)
            .await
            .map(|scan| (scan.cancelled, scan.upsert_running));
        assert_eq!(ended, Ok((1, false)), "the first address ends its own");
        assert_eq!(
            registrations_running(&context).await,
            1,
            "the second, apart by its userinfo alone, still runs"
        );
        let ended = cancel_registration_states(&context, &second, None)
            .await
            .map(|scan| (scan.cancelled, scan.upsert_running));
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
    QueueTest::hold_url_for_tests(&queue, url, "AddWorker");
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
    assert!(queue.claim_if_idle(&job()));
    assert!(queue.submit_claimed(job()).await.is_err());
    assert!(
        queue.claim_if_idle(&job()),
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
        queue.claim_if_idle(&registration),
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
    assert!(
        queue.claim_if_idle(&registration),
        "the URL takes the next claim"
    );
    let dropped = tokio::time::timeout(wait, queue.submit_claimed(registration)).await;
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

#[tokio::test]
async fn a_failed_dp_create_preserves_a_retrys_adopted_base_url_reservation_and_location() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        },
        time::Instant,
    };

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::GetWorkerResponse,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    for claim_while_removal_in_flight in [false, true] {
        let context = create_test_app_context();
        let url = if claim_while_removal_in_flight {
            "http://dp-retry-past-removal:8000"
        } else {
            "http://dp-retry-same-base-id:8000"
        };
        let attempts = Arc::new(AtomicUsize::new(0));
        let retry_slot = Arc::new(Mutex::new(None));
        let ranks_removed = Arc::new(Notify::new());
        let allow_removal_finish = Arc::new(Notify::new());
        let removal_finished = Arc::new(Notify::new());
        let retry_started = Arc::new(Notify::new());
        let allow_retry_finish = Arc::new(Notify::new());
        let retry_finished = Arc::new(Notify::new());

        let step_context = Arc::clone(&context);
        let step_attempts = Arc::clone(&attempts);
        let step_retry = Arc::clone(&retry_slot);
        let step_ranks_removed = Arc::clone(&ranks_removed);
        let step_allow_removal_finish = Arc::clone(&allow_removal_finish);
        let step_retry_started = Arc::clone(&retry_started);
        let step_allow_retry_finish = Arc::clone(&allow_retry_finish);
        let step_retry_finished = Arc::clone(&retry_finished);
        let step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
            let context = Arc::clone(&step_context);
            let retry_slot = Arc::clone(&step_retry);
            let ranks_removed = Arc::clone(&step_ranks_removed);
            let allow_removal_finish = Arc::clone(&step_allow_removal_finish);
            let retry_started = Arc::clone(&step_retry_started);
            let allow_retry_finish = Arc::clone(&step_allow_retry_finish);
            let retry_finished = Arc::clone(&step_retry_finished);
            let zero_drain = HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            };
            if attempt == 0 {
                let mut ranks: Vec<Arc<dyn Worker>> = Vec::with_capacity(2);
                let mut entries = HashMap::new();
                for rank in 0..2 {
                    let worker: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new(url)
                            .model(ModelCard::new("m"))
                            .dp_config(rank, 2)
                            .health_config(zero_drain.clone())
                            .build(),
                    );
                    let rank_id = context
                        .worker_registry
                        .register(Arc::clone(&worker))
                        .expect("DP rank registers");
                    entries.insert(rank_id.as_str().to_string(), worker.revision());
                    ranks.push(worker);
                }
                run.data.actual_workers = Some(ranks);
                Box::pin(async move {
                    assert_eq!(
                        queue_removal(&context, url, entries, WorkerJobAsker::Api).await,
                        Ok(CleanupRemoval::Queued)
                    );
                    let queue = context
                        .worker_job_queue
                        .get()
                        .expect("job queue initialized");
                    if claim_while_removal_in_flight {
                        tokio::time::timeout(Duration::from_secs(5), ranks_removed.notified())
                            .await
                            .expect("in-flight removal clears DP ranks");
                        let status = queue
                            .get_status(url)
                            .expect("RemoveWorker status still active");
                        assert_eq!(status.job_type, "RemoveWorker");
                        assert_eq!(status.status, "processing");
                    } else {
                        let deadline = Instant::now() + Duration::from_secs(5);
                        while (!find_workers_by_url(&context.worker_registry, url).is_empty()
                            || queue.get_status(url).is_some())
                            && Instant::now() < deadline
                        {
                            tokio::task::yield_now().await;
                        }
                    }
                    assert!(
                        find_workers_by_url(&context.worker_registry, url).is_empty(),
                        "DP cleanup removal must clear all ranks"
                    );
                    let retry = context
                        .worker_service
                        .create_worker(WorkerSpec::new(url))
                        .await
                        .expect("retry POST admitted after DP ranks are removed");
                    *retry_slot.lock().unwrap() = Some(retry);
                    tokio::time::timeout(Duration::from_secs(5), retry_started.notified())
                        .await
                        .expect("retry job reaches processing");
                    if claim_while_removal_in_flight {
                        allow_removal_finish.notify_one();
                    }
                    Err(WorkflowError::StepFailed {
                        step_id: StepId::new("dp_step"),
                        message: "dp post-register step failed".to_string(),
                    })
                })
            } else {
                Box::pin(async move {
                    retry_started.notify_one();
                    tokio::time::timeout(Duration::from_secs(5), allow_retry_finish.notified())
                        .await
                        .expect("test releases retry job");
                    for rank in 0..2 {
                        let worker: Arc<dyn Worker> = Arc::new(
                            BasicWorkerBuilder::new(url)
                                .model(ModelCard::new("m"))
                                .dp_config(rank, 2)
                                .health_config(zero_drain.clone())
                                .status(WorkerStatus::Ready)
                                .build(),
                        );
                        context
                            .worker_registry
                            .register(worker)
                            .expect("retry DP rank registers");
                    }
                    retry_finished.notify_one();
                    Ok(StepResult::Success)
                })
            }
        });

        let engines = WorkflowEngines::new(&context.router_config);
        let workflow = WorkflowDefinition::new("worker_registration", "test DP retry race")
            .add_step(
                StepDefinition::new("dp_step", "DP registration race step", Arc::new(step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            );
        engines
            .worker_registration
            .register_workflow(workflow)
            .unwrap();
        if claim_while_removal_in_flight {
            let removal_context = Arc::clone(&context);
            let removal_ranks_removed = Arc::clone(&ranks_removed);
            let removal_allow_finish = Arc::clone(&allow_removal_finish);
            let removal_done = Arc::clone(&removal_finished);
            let removal_step =
                FunctionStep::new(move |_: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                    let context = Arc::clone(&removal_context);
                    let ranks_removed = Arc::clone(&removal_ranks_removed);
                    let allow_finish = Arc::clone(&removal_allow_finish);
                    let done = Arc::clone(&removal_done);
                    Box::pin(async move {
                        for rank in find_workers_by_url(&context.worker_registry, url) {
                            context.worker_registry.remove_by_url(rank.url());
                        }
                        ranks_removed.notify_one();
                        tokio::time::timeout(Duration::from_secs(5), allow_finish.notified())
                            .await
                            .expect("test releases removal");
                        done.notify_one();
                        Ok(StepResult::Success)
                    })
                });
            let removal_workflow =
                WorkflowDefinition::new("worker_removal", "test paused DP removal").add_step(
                    StepDefinition::new(
                        "remove_ranks",
                        "Remove DP ranks and hold RemoveWorker status",
                        Arc::new(removal_step),
                    )
                    .with_retry(single_attempt()),
                );
            engines
                .worker_removal
                .register_workflow(removal_workflow)
                .unwrap();
        }
        context.workflow_engines.set(engines).unwrap();
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
        context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

        let old_id = context.worker_registry.reserve_id_for_url(url);
        let outcome = queue
            .submit_and_wait(
                Job::AddWorker {
                    config: Box::new(WorkerSpec::new(url)),
                    registration_mode: WorkerRegistrationMode::CreateOnly,
                    asker: WorkerJobAsker::Api,
                    expected_pool_tls_digest: None,
                },
                Duration::from_secs(10),
            )
            .await;
        match outcome {
            Err(JobOutcomeError::Failed(message)) => {
                assert!(
                    message.contains("dp post-register step failed"),
                    "unexpected failure message: {message}"
                );
            }
            other => panic!("expected JobOutcomeError::Failed, got {other:?}"),
        }
        if claim_while_removal_in_flight {
            tokio::time::timeout(Duration::from_secs(5), removal_finished.notified())
                .await
                .expect("in-flight removal finishes");
        }

        let retry = retry_slot
            .lock()
            .unwrap()
            .take()
            .expect("retry POST succeeded before old create failure hook ran");
        assert_eq!(
            retry.worker_id, old_id,
            "retry must adopt the same base-URL id left behind by DP cleanup"
        );
        assert_eq!(retry.location, format!("/workers/{}", old_id.as_str()));
        assert_eq!(
            context.worker_registry.get_id_by_url_or_reservation(url),
            Some(retry.worker_id.clone()),
            "late failed DP create must not erase retry's adopted base-URL reservation (in_flight={claim_while_removal_in_flight})"
        );
        assert_eq!(
            context
                .worker_registry
                .get_url_by_id(&retry.worker_id)
                .as_deref(),
            Some(url),
            "reverse lookup for retry's 202 Location must remain intact"
        );

        let GetWorkerResponse(in_flight) = context
            .worker_service
            .get_worker(retry.worker_id.as_str())
            .expect("GET /workers/<id> must resolve retry while in flight");
        assert_eq!(
            in_flight
                .job_status
                .as_ref()
                .map(|status| status.status.as_str()),
            Some("processing"),
            "GET /workers/<id> must report retry's processing status, not the old create's failure"
        );

        allow_retry_finish.notify_one();
        tokio::time::timeout(Duration::from_secs(5), retry_finished.notified())
            .await
            .expect("retry workflow finishes");
        let deadline = Instant::now() + Duration::from_secs(5);
        while queue.get_status(url).is_some() && Instant::now() < deadline {
            tokio::task::yield_now().await;
        }

        let GetWorkerResponse(group) = context
            .worker_service
            .get_worker(retry.worker_id.as_str())
            .expect("GET /workers/<id> must resolve to the live DP group after retry succeeds");
        assert_eq!(group.id, retry.worker_id.as_str());
        assert!(group.is_healthy, "completed DP group must report healthy");
        assert!(
            group.job_status.is_none(),
            "old failed create must not leave a failed status shadowing the live DP group"
        );
    }
}

#[tokio::test]
async fn a_registry_rebind_without_a_replacement_queue_job_does_not_strand_processing_status() {
    use std::sync::Mutex;

    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, WorkflowContext, WorkflowDefinition,
        WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerWorkflowData,
    };

    for rebind_same_id in [true, false] {
        let context = create_test_app_context();
        let url = if rebind_same_id {
            "http://rebind-same-id-no-job:8000"
        } else {
            "http://rebind-fresh-id-no-job:8000"
        };
        let rebound_slot: Arc<Mutex<Option<WorkerId>>> = Arc::new(Mutex::new(None));
        let step_registry = Arc::clone(&context.worker_registry);
        let step_rebound = Arc::clone(&rebound_slot);
        let step = FunctionStep::new(move |_: &mut WorkflowContext<WorkerWorkflowData>| {
            let registry = Arc::clone(&step_registry);
            let rebound_slot = Arc::clone(&step_rebound);
            Box::pin(async move {
                if !rebind_same_id {
                    let worker = Arc::new(BasicWorkerBuilder::new(url).build());
                    let old_id = registry.register(worker).expect("worker registers");
                    assert!(registry.remove(&old_id).is_some());
                }
                let rebound_id = registry.reserve_id_for_url(url);
                *rebound_slot.lock().unwrap() = Some(rebound_id);
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("fail"),
                    message: "failed after registry rebind without queue job".to_string(),
                })
            })
        });
        let engines = WorkflowEngines::new(&context.router_config);
        let workflow = WorkflowDefinition::new("worker_registration", "test rebind without job")
            .add_step(
                StepDefinition::new("fail", "Rebind registry and fail", Arc::new(step))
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
        let add_job = || Job::AddWorker {
            config: Box::new(WorkerSpec::new(url)),
            registration_mode: WorkerRegistrationMode::CreateOnly,
            asker: WorkerJobAsker::Api,
            expected_pool_tls_digest: None,
        };
        let outcome = queue
            .submit_and_wait(add_job(), Duration::from_secs(5))
            .await;
        assert!(
            matches!(outcome, Err(JobOutcomeError::Failed(_))),
            "expected failed outcome, got {outcome:?}"
        );

        let rebound_id = rebound_slot
            .lock()
            .unwrap()
            .clone()
            .expect("step rebound reservation");
        assert_eq!(rebound_id == old_id, rebind_same_id);
        assert_eq!(
            context.worker_registry.get_id_by_url_or_reservation(url),
            Some(rebound_id),
            "rebound reservation must remain intact (same_id={rebind_same_id})"
        );
        let status = queue
            .get_status(url)
            .expect("completed failed job leaves terminal status");
        assert_eq!(
            status.status, "failed",
            "registry rebind without a replacement queue job must not strand AddWorker in processing (same_id={rebind_same_id})"
        );
        assert!(
            queue.claim_if_idle(&add_job()),
            "a later POST must be able to claim the URL after the job fails (same_id={rebind_same_id})"
        );
    }
}

#[tokio::test]
async fn a_failed_create_rebound_to_a_fresh_id_still_reports_failed_under_its_old_id() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        },
        time::Instant,
    };

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::GetWorkerResponse,
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerWorkflowData,
    };

    let context = create_test_app_context();
    let url = "http://rebound-fresh-id-keeps-old-failure:8000";
    let attempts = Arc::new(AtomicUsize::new(0));
    let retry_slot = Arc::new(Mutex::new(None));
    let third_slot = Arc::new(Mutex::new(None));
    let third_started = Arc::new(Notify::new());
    let allow_third_finish = Arc::new(Notify::new());
    let third_finished = Arc::new(Notify::new());

    let step_context = Arc::clone(&context);
    let step_attempts = Arc::clone(&attempts);
    let step_retry = Arc::clone(&retry_slot);
    let step_third = Arc::clone(&third_slot);
    let step_third_started = Arc::clone(&third_started);
    let step_allow_third_finish = Arc::clone(&allow_third_finish);
    let step_third_finished = Arc::clone(&third_finished);
    let step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
        let context = Arc::clone(&step_context);
        let retry_slot = Arc::clone(&step_retry);
        let third_slot = Arc::clone(&step_third);
        let third_started = Arc::clone(&step_third_started);
        let allow_third_finish = Arc::clone(&step_allow_third_finish);
        let third_finished = Arc::clone(&step_third_finished);
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        if attempt == 0 {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .health_config(zero_drain)
                    .build(),
            );
            let old_id = context
                .worker_registry
                .register(Arc::clone(&worker))
                .expect("first worker registers");
            let entries = HashMap::from([(old_id.as_str().to_string(), worker.revision())]);
            run.data.actual_workers = Some(vec![worker]);
            Box::pin(async move {
                assert_eq!(
                    queue_removal(&context, url, entries, WorkerJobAsker::Api).await,
                    Ok(CleanupRemoval::Queued)
                );
                let queue = context
                    .worker_job_queue
                    .get()
                    .expect("job queue initialized");
                let deadline = Instant::now() + Duration::from_secs(5);
                while (context.worker_registry.get_by_url(url).is_some()
                    || queue.get_status(url).is_some())
                    && Instant::now() < deadline
                {
                    tokio::task::yield_now().await;
                }
                let retry = context
                    .worker_service
                    .create_worker(WorkerSpec::new(url))
                    .await
                    .expect("second POST admitted with fresh id");
                let retry_id = retry.worker_id.clone();
                *retry_slot.lock().unwrap() = Some(retry);
                let deadline = Instant::now() + Duration::from_secs(5);
                while queue.get_status(retry_id.as_str()).is_none() && Instant::now() < deadline {
                    tokio::task::yield_now().await;
                }
                let third = context
                    .worker_service
                    .create_worker(WorkerSpec::new(url))
                    .await
                    .expect("third POST admitted with fresh id");
                *third_slot.lock().unwrap() = Some(third);
                tokio::time::timeout(Duration::from_secs(5), third_started.notified())
                    .await
                    .expect("third job reaches processing");
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("step"),
                    message: "first create failed after register".to_string(),
                })
            })
        } else if attempt == 1 {
            Box::pin(async move {
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("step"),
                    message: "second create failed cleanly".to_string(),
                })
            })
        } else {
            Box::pin(async move {
                third_started.notify_one();
                tokio::time::timeout(Duration::from_secs(5), allow_third_finish.notified())
                    .await
                    .expect("test releases third job");
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new("m"))
                        .health_config(zero_drain)
                        .status(WorkerStatus::Ready)
                        .build(),
                );
                context
                    .worker_registry
                    .register(worker)
                    .expect("third worker registers");
                third_finished.notify_one();
                Ok(StepResult::Success)
            })
        }
    });

    let engines = WorkflowEngines::new(&context.router_config);
    let workflow = WorkflowDefinition::new("worker_registration", "test rebound fresh id")
        .add_step(
            StepDefinition::new("step", "Rebound fresh id step", Arc::new(step))
                .with_retry(single_attempt())
                .with_failure_action(FailureAction::FailWorkflow),
        );
    engines
        .worker_registration
        .register_workflow(workflow)
        .unwrap();
    context.workflow_engines.set(engines).unwrap();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let old_id = context.worker_registry.reserve_id_for_url(url);
    let outcome = queue
        .submit_and_wait(
            Job::AddWorker {
                config: Box::new(WorkerSpec::new(url)),
                registration_mode: WorkerRegistrationMode::CreateOnly,
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
            Duration::from_secs(10),
        )
        .await;
    assert!(
        matches!(outcome, Err(JobOutcomeError::Failed(_))),
        "expected first create to fail, got {outcome:?}"
    );

    let retry = retry_slot.lock().unwrap().take().expect("second POST ran");
    let third = third_slot.lock().unwrap().take().expect("third POST ran");
    assert_ne!(retry.worker_id, old_id);
    assert_ne!(third.worker_id, old_id);
    assert_ne!(third.worker_id, retry.worker_id);

    let GetWorkerResponse(old_info) = context.worker_service.get_worker(old_id.as_str()).expect(
        "GET /workers/<old_id> must report failed instead of 404 when rebound to a fresh id",
    );
    assert_eq!(
        old_info.job_status.as_ref().map(|s| s.status.as_str()),
        Some("failed")
    );
    assert!(
        old_info
            .job_status
            .as_ref()
            .and_then(|s| s.message.as_deref())
            .is_some_and(|m| m.contains("first create failed after register")),
        "unexpected old failure status: {:?}",
        old_info.job_status
    );

    let GetWorkerResponse(second_info) = context
        .worker_service
        .get_worker(retry.worker_id.as_str())
        .expect("insert-only write for old id must not delete newer failure record");
    assert!(
        second_info
            .job_status
            .as_ref()
            .and_then(|s| s.message.as_deref())
            .is_some_and(|m| m.contains("second create failed cleanly")),
        "unexpected second failure status: {:?}",
        second_info.job_status
    );

    let GetWorkerResponse(third_info) = context
        .worker_service
        .get_worker(third.worker_id.as_str())
        .expect("GET /workers/<third_id> must remain processing");
    assert_eq!(
        third_info.job_status.as_ref().map(|s| s.status.as_str()),
        Some("processing")
    );

    allow_third_finish.notify_one();
    tokio::time::timeout(Duration::from_secs(5), third_finished.notified())
        .await
        .expect("third job finishes");
}

#[tokio::test(start_paused = true)]
async fn a_delete_after_dp_workflow_failure_does_not_cancel_a_same_id_retry() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::GetWorkerResponse,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    let context = create_test_app_context();
    let url = "http://dp-delete-does-not-cancel-retry:8000";
    let attempts = Arc::new(AtomicUsize::new(0));
    let first_running = Arc::new(Notify::new());
    let allow_first_fail = Arc::new(Notify::new());
    let ranks_removed = Arc::new(Notify::new());
    let retry_ran = Arc::new(AtomicBool::new(false));

    let step_context = Arc::clone(&context);
    let step_attempts = Arc::clone(&attempts);
    let step_first_running = Arc::clone(&first_running);
    let step_allow_first_fail = Arc::clone(&allow_first_fail);
    let step_retry_ran = Arc::clone(&retry_ran);
    let step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
        let context = Arc::clone(&step_context);
        let first_running = Arc::clone(&step_first_running);
        let allow_first_fail = Arc::clone(&step_allow_first_fail);
        let retry_ran = Arc::clone(&step_retry_ran);
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        if attempt == 0 {
            let mut ranks: Vec<Arc<dyn Worker>> = Vec::with_capacity(2);
            for rank in 0..2 {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new(url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .build(),
                );
                context
                    .worker_registry
                    .register(Arc::clone(&worker))
                    .expect("DP rank registers");
                ranks.push(worker);
            }
            run.data.actual_workers = Some(ranks);
            Box::pin(async move {
                first_running.notify_one();
                allow_first_fail.notified().await;
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("dp_step"),
                    message: "dp post-register step failed".to_string(),
                })
            })
        } else {
            Box::pin(async move {
                retry_ran.store(true, Ordering::SeqCst);
                for rank in 0..2 {
                    let worker: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new(url)
                            .model(ModelCard::new("m"))
                            .dp_config(rank, 2)
                            .health_config(zero_drain.clone())
                            .status(WorkerStatus::Ready)
                            .build(),
                    );
                    context
                        .worker_registry
                        .register(worker)
                        .expect("retry DP rank registers");
                }
                Ok(StepResult::Success)
            })
        }
    });

    let removal_context = Arc::clone(&context);
    let removal_ranks_removed = Arc::clone(&ranks_removed);
    let removal_step = FunctionStep::new(
        move |run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
            let context = Arc::clone(&removal_context);
            let ranks_removed = Arc::clone(&removal_ranks_removed);
            let expected = run.data.config.expected_revisions.clone();
            Box::pin(async move {
                for rank in find_workers_by_url(&context.worker_registry, url) {
                    let Some(id) = context.worker_registry.get_id_by_url(rank.url()) else {
                        continue;
                    };
                    if expected
                        .as_ref()
                        .is_none_or(|pins| pins.contains_key(id.as_str()))
                    {
                        context.worker_registry.remove(&id);
                    }
                }
                ranks_removed.notify_one();
                Ok(StepResult::Success)
            })
        },
    );

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test delete mark race").add_step(
                StepDefinition::new("dp_step", "DP step", Arc::new(step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    engines
        .worker_removal
        .register_workflow(
            WorkflowDefinition::new("worker_removal", "test fast DP removal").add_step(
                StepDefinition::new("remove", "Remove DP ranks", Arc::new(removal_step))
                    .with_retry(single_attempt()),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let old_id = context.worker_registry.reserve_id_for_url(url);
    let first_queue = Arc::clone(&queue);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned job handle before returning"
    )]
    let first_task = tokio::spawn(async move {
        first_queue
            .submit_and_wait(
                Job::AddWorker {
                    config: Box::new(WorkerSpec::new(url)),
                    registration_mode: WorkerRegistrationMode::CreateOnly,
                    asker: WorkerJobAsker::Api,
                    expected_pool_tls_digest: None,
                },
                Duration::from_secs(60),
            )
            .await
    });

    first_running.notified().await;
    tokio::time::advance(Duration::from_millis(1)).await;
    allow_first_fail.notify_one();

    let reg_engine = &context.workflow_engines.get().unwrap().worker_registration;
    loop {
        let states = reg_engine.state_store().list_all().await.unwrap();
        if states
            .iter()
            .any(|s| s.context.data.config.url == url && s.status == WorkflowStatus::Failed)
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        add_worker_in_flight(&queue, url),
        "first AddWorker must still be processing before cleanup is queued"
    );

    // DELETE arrives after the workflow transitions to Failed but before cleanup claims the URL.
    context
        .worker_service
        .delete_worker(old_id.as_str())
        .await
        .expect("DELETE succeeds and leaves a cancel mark for the first attempt");

    let entries: HashMap<String, u64> = find_workers_by_url(&context.worker_registry, url)
        .into_iter()
        .filter_map(|w| {
            context
                .worker_registry
                .get_id_by_url(w.url())
                .map(|id| (id.as_str().to_string(), w.revision()))
        })
        .collect();
    assert_eq!(entries.len(), 2);
    assert_eq!(
        queue_removal(&context, url, entries, WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Queued)
    );
    ranks_removed.notified().await;
    assert!(find_workers_by_url(&context.worker_registry, url).is_empty());

    // Hold all dispatcher permits so the retry claims and adopts the same ID before running, while
    // the old job finishes its failure hook first.
    let permits = Arc::clone(QueueTest::state(&queue).concurrency_limit)
        .acquire_many_owned(4)
        .await
        .unwrap();
    let retry = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("same-ID retry POST admitted after DP ranks are removed");
    assert_eq!(retry.worker_id, old_id);

    tokio::time::advance(Duration::from_millis(200)).await;
    let first_outcome = first_task.await.unwrap();
    assert!(
        matches!(first_outcome, Err(JobOutcomeError::Failed(_))),
        "expected first create to fail, got {first_outcome:?}"
    );

    drop(permits);
    for _ in 0..20 {
        if queue.get_status(url).is_none()
            || queue.get_status(url).is_some_and(|s| s.status == "failed")
        {
            break;
        }
        tokio::time::advance(Duration::from_millis(50)).await;
    }

    assert!(
        retry_ran.load(Ordering::SeqCst),
        "stale DELETE mark from the original DP create must not cancel its same-ID retry; status={:?}",
        queue.get_status(url)
    );
    let GetWorkerResponse(group) = context
        .worker_service
        .get_worker(retry.worker_id.as_str())
        .expect("retry DP group must complete and resolve via GET /workers/<id>");
    assert!(group.is_healthy);
    assert!(group.job_status.is_none());
}

#[tokio::test]
async fn a_retrys_earlier_failure_is_not_overwritten_by_an_older_creates_later_failure() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex,
        },
        time::Instant,
    };

    use smg_worker::{
        model_card::ModelCard,
        worker::HealthCheckConfig,
        workflow::{find_workers_by_url, single_attempt},
    };
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, WorkflowContext, WorkflowDefinition,
        WorkflowError,
    };

    use crate::{
        admin::worker_service::GetWorkerResponse,
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerWorkflowData,
    };

    for same_id_dp in [true, false] {
        let context = create_test_app_context();
        let url = if same_id_dp {
            "http://reverse-order-dp-same-id:8000"
        } else {
            "http://reverse-order-regular-fresh-id:8000"
        };
        let attempts = Arc::new(AtomicUsize::new(0));
        let retry_slot = Arc::new(Mutex::new(None));

        let step_context = Arc::clone(&context);
        let step_attempts = Arc::clone(&attempts);
        let step_retry = Arc::clone(&retry_slot);
        let step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
            let context = Arc::clone(&step_context);
            let retry_slot = Arc::clone(&step_retry);
            let zero_drain = HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            };
            if attempt == 0 {
                let mut entries = HashMap::new();
                let mut registered: Vec<Arc<dyn Worker>> = Vec::new();
                if same_id_dp {
                    for rank in 0..2 {
                        let worker: Arc<dyn Worker> = Arc::new(
                            BasicWorkerBuilder::new(url)
                                .model(ModelCard::new("m"))
                                .dp_config(rank, 2)
                                .health_config(zero_drain.clone())
                                .build(),
                        );
                        let id = context
                            .worker_registry
                            .register(Arc::clone(&worker))
                            .expect("DP rank registers");
                        entries.insert(id.as_str().to_string(), worker.revision());
                        registered.push(worker);
                    }
                } else {
                    let worker: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new(url)
                            .model(ModelCard::new("m"))
                            .health_config(zero_drain)
                            .build(),
                    );
                    let id = context
                        .worker_registry
                        .register(Arc::clone(&worker))
                        .expect("regular worker registers");
                    entries.insert(id.as_str().to_string(), worker.revision());
                    registered.push(worker);
                }
                run.data.actual_workers = Some(registered);
                Box::pin(async move {
                    assert_eq!(
                        queue_removal(&context, url, entries, WorkerJobAsker::Api).await,
                        Ok(CleanupRemoval::Queued)
                    );
                    let queue = context
                        .worker_job_queue
                        .get()
                        .expect("job queue initialized");
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while (!find_workers_by_url(&context.worker_registry, url).is_empty()
                        || queue.get_status(url).is_some())
                        && Instant::now() < deadline
                    {
                        tokio::task::yield_now().await;
                    }
                    let retry = context
                        .worker_service
                        .create_worker(WorkerSpec::new(url))
                        .await
                        .expect("retry POST admitted");
                    *retry_slot.lock().unwrap() = Some(retry);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while (context
                        .worker_registry
                        .get_id_by_url_or_reservation(url)
                        .is_some()
                        || !queue.get_status(url).is_some_and(|s| s.status == "failed"))
                        && Instant::now() < deadline
                    {
                        tokio::task::yield_now().await;
                    }
                    assert_eq!(
                        context.worker_registry.get_id_by_url_or_reservation(url),
                        None,
                        "retry must have failed and released its reservation first"
                    );
                    Err(WorkflowError::StepFailed {
                        step_id: StepId::new("step"),
                        message: "original create failure".to_string(),
                    })
                })
            } else {
                Box::pin(async move {
                    Err(WorkflowError::StepFailed {
                        step_id: StepId::new("step"),
                        message: "retry create failure".to_string(),
                    })
                })
            }
        });

        let engines = WorkflowEngines::new(&context.router_config);
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "test reverse completion order")
                    .add_step(
                        StepDefinition::new("step", "Reverse order step", Arc::new(step))
                            .with_retry(single_attempt())
                            .with_failure_action(FailureAction::FailWorkflow),
                    ),
            )
            .unwrap();
        context.workflow_engines.set(engines).unwrap();
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
        context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

        let old_id = context.worker_registry.reserve_id_for_url(url);
        let outcome = queue
            .submit_and_wait(
                Job::AddWorker {
                    config: Box::new(WorkerSpec::new(url)),
                    registration_mode: WorkerRegistrationMode::CreateOnly,
                    asker: WorkerJobAsker::Api,
                    expected_pool_tls_digest: None,
                },
                Duration::from_secs(10),
            )
            .await;
        assert!(
            matches!(outcome, Err(JobOutcomeError::Failed(_))),
            "expected original create to fail, got {outcome:?}"
        );

        let retry = retry_slot.lock().unwrap().take().expect("retry POST ran");
        assert_eq!(retry.worker_id == old_id, same_id_dp);

        let GetWorkerResponse(retry_info) = context
            .worker_service
            .get_worker(retry.worker_id.as_str())
            .expect("retry failure must remain readable under retry id");
        assert!(
            retry_info
                .job_status
                .as_ref()
                .and_then(|s| s.message.as_deref())
                .is_some_and(|m| m.contains("retry create failure")),
            "older failure must not overwrite retry's failure under its id (same_id_dp={same_id_dp}): {:?}",
            retry_info.job_status
        );
        let url_status = queue
            .get_status(url)
            .expect("URL status must keep retry's failure");
        assert!(
            url_status
                .message
                .as_deref()
                .is_some_and(|m| m.contains("retry create failure")),
            "older failure must not overwrite retry's URL-keyed failure (same_id_dp={same_id_dp}): {url_status:?}"
        );
        if !same_id_dp {
            let GetWorkerResponse(old_info) = context
                .worker_service
                .get_worker(old_id.as_str())
                .expect("original failure must still be readable under its distinct old id");
            assert!(
                old_info
                    .job_status
                    .as_ref()
                    .and_then(|s| s.message.as_deref())
                    .is_some_and(|m| m.contains("original create failure")),
                "unexpected old failure status: {:?}",
                old_info.job_status
            );
        }
    }
}

struct CancelScanHold {
    reached: tokio::sync::Notify,
    release: tokio::sync::Notify,
}

static CANCEL_SCAN_HOLDS: std::sync::LazyLock<DashMap<String, Arc<CancelScanHold>>> =
    std::sync::LazyLock::new(DashMap::new);

fn place_cancel_scan_hold(url: &str) -> Arc<CancelScanHold> {
    let hold = Arc::new(CancelScanHold {
        reached: tokio::sync::Notify::new(),
        release: tokio::sync::Notify::new(),
    });
    CANCEL_SCAN_HOLDS.insert(url.to_string(), Arc::clone(&hold));
    hold
}

pub(super) async fn honour_cancel_scan_hold(url: &str) {
    let Some((_, hold)) = CANCEL_SCAN_HOLDS.remove(url) else {
        return;
    };
    hold.reached.notify_one();
    hold.release.notified().await;
}

struct SyncHold {
    reached: tokio::sync::Notify,
    release: std::sync::Mutex<Option<std_mpsc::Receiver<()>>>,
}

static RELEASE_UNSUBMITTED_BEFORE_HOLDS: std::sync::LazyLock<DashMap<String, Arc<SyncHold>>> =
    std::sync::LazyLock::new(DashMap::new);
static RELEASE_UNSUBMITTED_AFTER_HOLDS: std::sync::LazyLock<DashMap<String, Arc<SyncHold>>> =
    std::sync::LazyLock::new(DashMap::new);

fn arm_sync_hold(
    table: &DashMap<String, Arc<SyncHold>>,
    url: &str,
) -> (Arc<SyncHold>, std_mpsc::Sender<()>) {
    let (tx, rx) = std_mpsc::channel();
    let hold = Arc::new(SyncHold {
        reached: tokio::sync::Notify::new(),
        release: std::sync::Mutex::new(Some(rx)),
    });
    table.insert(url.to_string(), Arc::clone(&hold));
    (hold, tx)
}

fn honour_sync_hold(table: &DashMap<String, Arc<SyncHold>>, url: &str) {
    let Some((_, hold)) = table.remove(url) else {
        return;
    };
    hold.reached.notify_one();
    let rx = hold.release.lock().unwrap().take();
    if let Some(rx) = rx {
        let _ = rx.recv_timeout(Duration::from_secs(30));
    }
}

pub(super) fn honour_release_unsubmitted_before(url: &str) {
    honour_sync_hold(&RELEASE_UNSUBMITTED_BEFORE_HOLDS, url);
}

pub(super) fn honour_release_unsubmitted_after(url: &str) {
    honour_sync_hold(&RELEASE_UNSUBMITTED_AFTER_HOLDS, url);
}

#[tokio::test(start_paused = true)]
async fn a_stale_delete_superseded_by_a_same_id_retry_does_not_remove_the_retrys_dp_ranks() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::GetWorkerResponse,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    let context = create_test_app_context();
    let url = "http://dp-stale-delete-superseded:8000";
    let attempts = Arc::new(AtomicUsize::new(0));
    let first_registered = Arc::new(Notify::new());
    let allow_first_fail = Arc::new(Notify::new());

    let step_context = Arc::clone(&context);
    let step_attempts = Arc::clone(&attempts);
    let step_first_registered = Arc::clone(&first_registered);
    let step_allow_first_fail = Arc::clone(&allow_first_fail);
    let reg_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
        let context = Arc::clone(&step_context);
        let first_registered = Arc::clone(&step_first_registered);
        let allow_first_fail = Arc::clone(&step_allow_first_fail);
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let mut registered: Vec<Arc<dyn Worker>> = Vec::new();
        for rank in 0..2 {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .dp_config(rank, 2)
                    .health_config(zero_drain.clone())
                    .status(WorkerStatus::Ready)
                    .build(),
            );
            context
                .worker_registry
                .register(Arc::clone(&worker))
                .expect("DP rank registers");
            registered.push(worker);
        }
        run.data.actual_workers = Some(registered);
        if attempt == 0 {
            Box::pin(async move {
                first_registered.notify_one();
                allow_first_fail.notified().await;
                Err(WorkflowError::StepFailed {
                    step_id: StepId::new("dp_step"),
                    message: "original dp failure".to_string(),
                })
            })
        } else {
            Box::pin(async move { Ok(StepResult::Success) })
        }
    });

    let removal_context = Arc::clone(&context);
    let removal_runs = Arc::new(AtomicUsize::new(0));
    let removal_done = Arc::new(Notify::new());
    let removal_runs_step = Arc::clone(&removal_runs);
    let removal_done_step = Arc::clone(&removal_done);
    let removal_step = FunctionStep::new(
        move |run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
            let context = Arc::clone(&removal_context);
            let runs = Arc::clone(&removal_runs_step);
            let done = Arc::clone(&removal_done_step);
            let expected = run.data.config.expected_revisions.clone();
            Box::pin(async move {
                runs.fetch_add(1, Ordering::SeqCst);
                for rank in find_workers_by_url(&context.worker_registry, url) {
                    let Some(id) = context.worker_registry.get_id_by_url(rank.url()) else {
                        continue;
                    };
                    if expected
                        .as_ref()
                        .is_none_or(|pins| pins.contains_key(id.as_str()))
                    {
                        context.worker_registry.remove(&id);
                    }
                }
                done.notify_one();
                Ok(StepResult::Success)
            })
        },
    );

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test stale delete superseded")
                .add_step(
                    StepDefinition::new("dp_step", "DP step", Arc::new(reg_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                ),
        )
        .unwrap();
    engines
        .worker_removal
        .register_workflow(
            WorkflowDefinition::new("worker_removal", "test pinned removal").add_step(
                StepDefinition::new("remove", "Remove pinned ranks", Arc::new(removal_step))
                    .with_retry(single_attempt()),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let first = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("first DP POST admitted");
    let base_id = first.worker_id;
    first_registered.notified().await;
    tokio::time::advance(Duration::from_millis(1)).await;
    allow_first_fail.notify_one();

    // Wait until attempt 0's workflow is Failed while its AddWorker job is still suspended in
    // wait_for_terminal_state (paused clock keeps base_id reserved).
    let reg_engine = &context.workflow_engines.get().unwrap().worker_registration;
    loop {
        let states = reg_engine.state_store().list_all().await.unwrap();
        if states
            .iter()
            .any(|s| s.context.data.config.url == url && s.status == WorkflowStatus::Failed)
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        add_worker_in_flight(&queue, url),
        "first AddWorker must still be in flight before cleanup is queued"
    );

    // Hold a stale DELETE right after its second workflow scan while attempt 0 still holds the
    // original reservation generation.
    let hold = place_cancel_scan_hold(url);
    let delete_context = Arc::clone(&context);
    let delete_id = base_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task = tokio::spawn(async move {
        delete_context
            .worker_service
            .delete_worker(&delete_id)
            .await
    });
    hold.reached.notified().await;

    // Clean up attempt 0's DP ranks while attempt 0's AddWorker is still waiting to finish.
    let first_entries: HashMap<String, u64> = find_workers_by_url(&context.worker_registry, url)
        .into_iter()
        .filter_map(|w| {
            context
                .worker_registry
                .get_id_by_url(w.url())
                .map(|id| (id.as_str().to_string(), w.revision()))
        })
        .collect();
    assert_eq!(first_entries.len(), 2);
    assert_eq!(
        queue_removal(&context, url, first_entries, WorkerJobAsker::Api).await,
        Ok(CleanupRemoval::Queued)
    );
    removal_done.notified().await;
    assert!(find_workers_by_url(&context.worker_registry, url).is_empty());

    // Wait for the cleanup RemoveWorker job itself to clear status_map[url] (still before attempt 0
    // wakes up to run failed_with_reservation, so base_id stays reserved for the retry to adopt).
    for _ in 0..20 {
        if queue.get_status(url).is_none() {
            break;
        }
        tokio::time::advance(Duration::from_millis(5)).await;
    }

    // Same-ID retry POST adopts `base_id`, bumps its generation, and registers fresh DP ranks.
    let retry = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("same-ID retry POST admitted");
    assert_eq!(
        retry.worker_id, base_id,
        "retry must adopt the same base ID"
    );
    for _ in 0..40 {
        if find_workers_by_url(&context.worker_registry, url).len() == 2
            && queue.get_status(url).is_none()
        {
            break;
        }
        tokio::time::advance(Duration::from_millis(25)).await;
    }
    let retry_rank_ids: Vec<String> = find_workers_by_url(&context.worker_registry, url)
        .into_iter()
        .filter_map(|w| {
            context
                .worker_registry
                .get_id_by_url(w.url())
                .map(|id| id.as_str().to_string())
        })
        .collect();
    assert_eq!(retry_rank_ids.len(), 2, "retry registered two DP ranks");
    let removals_before_release = removal_runs.load(Ordering::SeqCst);

    // Release the stale DELETE: it must see supersession and stop before the RemoveWorker fallback.
    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("stale DELETE returns Ok without failing");

    // Advance paused time so any wrongly queued RemoveWorker executes deterministically.
    for _ in 0..20 {
        tokio::time::advance(Duration::from_millis(25)).await;
    }

    assert_eq!(
        removal_runs.load(Ordering::SeqCst),
        removals_before_release,
        "stale superseded DELETE must not queue a fallback RemoveWorker against retry's DP ranks"
    );
    let remaining_ids: Vec<String> = find_workers_by_url(&context.worker_registry, url)
        .into_iter()
        .filter_map(|w| {
            context
                .worker_registry
                .get_id_by_url(w.url())
                .map(|id| id.as_str().to_string())
        })
        .collect();
    assert_eq!(
        remaining_ids.len(),
        2,
        "retry's newly registered DP ranks must survive a stale superseded DELETE"
    );
    let GetWorkerResponse(group) = context
        .worker_service
        .get_worker(base_id.as_str())
        .expect("retry's DP group must remain healthy");
    assert!(group.is_healthy);

    // Converse: a fresh DELETE targeting the live retry DP group still removes its ranks.
    context
        .worker_service
        .delete_worker(base_id.as_str())
        .await
        .expect("fresh DELETE of live DP group succeeds");
    for _ in 0..40 {
        if find_workers_by_url(&context.worker_registry, url).is_empty() {
            break;
        }
        tokio::time::advance(Duration::from_millis(25)).await;
    }
    assert!(
        find_workers_by_url(&context.worker_registry, url).is_empty(),
        "fresh DELETE of the live DP group must remove its ranks"
    );
}

#[tokio::test]
async fn a_delete_in_the_gap_between_claim_and_reservation_bump_cancels_the_pending_post() {
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        time::Instant,
    };

    use smg_worker::workflow::single_attempt;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{admin::worker_service::WorkerServiceError, workflow::data::WorkerWorkflowData};

    let context = create_test_app_context();
    let url = "http://dp-delete-in-claim-gap:8000";
    let workflow_ran = Arc::new(AtomicBool::new(false));
    let step_ran = Arc::clone(&workflow_ran);
    let step = FunctionStep::new(move |_: &mut WorkflowContext<WorkerWorkflowData>| {
        step_ran.store(true, Ordering::SeqCst);
        Box::pin(async move { Ok(StepResult::Success) })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test delete in claim gap").add_step(
                StepDefinition::new("step", "Mark ran", Arc::new(step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    // Leftover DP base-URL reservation with no live worker behind it.
    let leftover = context.worker_registry.reserve_for_url(url);
    let base_id = leftover.id().clone();

    let job = Job::AddWorker {
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };

    // Reproduce worker_service.rs:712 -> 726: pending claim is published before reserve_for_url.
    let claim_token = queue
        .claim_token_if_idle(&job)
        .expect("POST claims idle key");

    // DELETE arrives in that gap and acknowledges cancellation.
    context
        .worker_service
        .delete_worker(base_id.as_str())
        .await
        .expect("DELETE in claim/reserve gap acknowledges cancellation");

    // Pending POST now advances the reservation generation and submits with its claim token.
    let bumped = context.worker_registry.reserve_for_url(url);
    assert_eq!(bumped.id(), &base_id);
    assert!(bumped.generation() > leftover.generation());
    queue
        .submit_claimed_with_reservation(job, claim_token, bumped)
        .await
        .expect("claimed POST submits");

    let deadline = Instant::now() + Duration::from_secs(5);
    while queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        && Instant::now() < deadline
    {
        tokio::task::yield_now().await;
    }

    assert!(
        !workflow_ran.load(Ordering::SeqCst),
        "DELETE that acknowledged cancellation in the claim/reserve gap must actually cancel the POST"
    );
    assert_eq!(
        context.worker_registry.get_reservation_by_url(url),
        None,
        "cancelled pending POST must release its bumped reservation"
    );
    assert!(
        matches!(
            context.worker_service.get_worker(base_id.as_str()),
            Err(WorkerServiceError::NotFound { .. })
        ),
        "deleted registration id must return 404, not failed: {:?}",
        context
            .worker_service
            .get_worker(base_id.as_str())
            .map(|r| r.0.job_status)
    );
}

#[tokio::test(start_paused = true)]
async fn a_late_older_failure_does_not_resurrect_a_deleted_same_id_retry() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::{
        model_card::ModelCard,
        worker::HealthCheckConfig,
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::WorkerServiceError,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::data::{WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    for rebound_third_post in [true, false] {
        let context = create_test_app_context();
        let url = if rebound_third_post {
            "http://deleted-id-no-resurrect-rebound:8000"
        } else {
            "http://deleted-id-no-resurrect-unreserved:8000"
        };
        let attempts = Arc::new(AtomicUsize::new(0));
        let first_registered = Arc::new(Notify::new());
        let allow_first_fail = Arc::new(Notify::new());
        let third_started = Arc::new(Notify::new());
        let release_third = Arc::new(Notify::new());

        let step_context = Arc::clone(&context);
        let step_attempts = Arc::clone(&attempts);
        let step_first_registered = Arc::clone(&first_registered);
        let step_allow_first_fail = Arc::clone(&allow_first_fail);
        let step_third_started = Arc::clone(&third_started);
        let step_release_third = Arc::clone(&release_third);
        let step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
            let context = Arc::clone(&step_context);
            let first_registered = Arc::clone(&step_first_registered);
            let allow_first_fail = Arc::clone(&step_allow_first_fail);
            let third_started = Arc::clone(&step_third_started);
            let release_third = Arc::clone(&step_release_third);
            let zero_drain = HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            };
            if attempt == 0 {
                let mut registered: Vec<Arc<dyn Worker>> = Vec::new();
                for rank in 0..2 {
                    let worker: Arc<dyn Worker> = Arc::new(
                        BasicWorkerBuilder::new(url)
                            .model(ModelCard::new("m"))
                            .dp_config(rank, 2)
                            .health_config(zero_drain.clone())
                            .build(),
                    );
                    context
                        .worker_registry
                        .register(Arc::clone(&worker))
                        .expect("DP rank registers");
                    registered.push(worker);
                }
                run.data.actual_workers = Some(registered);
                Box::pin(async move {
                    first_registered.notify_one();
                    allow_first_fail.notified().await;
                    Err(WorkflowError::StepFailed {
                        step_id: StepId::new("step"),
                        message: "late original create failure".to_string(),
                    })
                })
            } else {
                Box::pin(async move {
                    third_started.notify_one();
                    release_third.notified().await;
                    Ok(StepResult::Success)
                })
            }
        });

        let removal_context = Arc::clone(&context);
        let ranks_removed = Arc::new(Notify::new());
        let removal_done = Arc::clone(&ranks_removed);
        let removal_step =
            FunctionStep::new(move |_: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                let context = Arc::clone(&removal_context);
                let removal_done = Arc::clone(&removal_done);
                Box::pin(async move {
                    for rank in find_workers_by_url(&context.worker_registry, url) {
                        context.worker_registry.remove_by_url(rank.url());
                    }
                    removal_done.notify_one();
                    Ok(StepResult::Success)
                })
            });

        let engines = WorkflowEngines::new(&context.router_config);
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "test deleted id stays 404")
                    .add_step(
                        StepDefinition::new("step", "Step", Arc::new(step))
                            .with_retry(single_attempt())
                            .with_failure_action(FailureAction::FailWorkflow),
                    ),
            )
            .unwrap();
        engines
            .worker_removal
            .register_workflow(
                WorkflowDefinition::new("worker_removal", "test fast DP removal").add_step(
                    StepDefinition::new("remove", "Remove DP ranks", Arc::new(removal_step))
                        .with_retry(single_attempt()),
                ),
            )
            .unwrap();
        context.workflow_engines.set(engines).unwrap();
        let queue = JobQueue::new(
            JobQueueConfig {
                max_concurrent_jobs: 4,
                ..JobQueueConfig::default()
            },
            Arc::downgrade(&context),
        );
        context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

        let old_id = context.worker_registry.reserve_id_for_url(url);
        let first_queue = Arc::clone(&queue);
        #[expect(
            clippy::disallowed_methods,
            reason = "test awaits the spawned job handle before returning"
        )]
        let first_task = tokio::spawn(async move {
            first_queue
                .submit_and_wait(
                    Job::AddWorker {
                        config: Box::new(WorkerSpec::new(url)),
                        registration_mode: WorkerRegistrationMode::CreateOnly,
                        asker: WorkerJobAsker::Api,
                        expected_pool_tls_digest: None,
                    },
                    Duration::from_secs(60),
                )
                .await
        });

        first_registered.notified().await;
        // Let attempt 0's wait_for_terminal_state pass its 100ms poll while still Running so its
        // next poll backs off to 300ms (t=400ms), giving cleanup + retry + DELETE + third POST a
        // deterministic window before attempt 0 wakes up.
        tokio::time::advance(Duration::from_millis(110)).await;
        allow_first_fail.notify_one();

        // Wait for attempt 0's workflow to reach Failed while its job waits in
        // wait_for_terminal_state (paused clock keeps old_id reserved).
        let reg_engine = &context.workflow_engines.get().unwrap().worker_registration;
        loop {
            let states = reg_engine.state_store().list_all().await.unwrap();
            if states
                .iter()
                .any(|s| s.context.data.config.url == url && s.status == WorkflowStatus::Failed)
            {
                break;
            }
            tokio::task::yield_now().await;
        }

        // Cleanup removes attempt 0's ranks and clears status_map[url].
        let entries: HashMap<String, u64> = find_workers_by_url(&context.worker_registry, url)
            .into_iter()
            .filter_map(|w| {
                context
                    .worker_registry
                    .get_id_by_url(w.url())
                    .map(|id| (id.as_str().to_string(), w.revision()))
            })
            .collect();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            queue_removal(&context, url, entries, WorkerJobAsker::Api).await,
            Ok(CleanupRemoval::Queued)
        );
        ranks_removed.notified().await;
        for _ in 0..40 {
            if queue.get_status(url).is_none() {
                break;
            }
            tokio::time::advance(Duration::from_millis(5)).await;
        }
        assert!(
            !first_task.is_finished(),
            "attempt 0 must still be suspended when retry claims"
        );

        // Same-ID retry adopts old_id while queued (permits held), DELETE cancels it before start,
        // and once permits drop the retry releases its reservation.
        let permits = Arc::clone(QueueTest::state(&queue).concurrency_limit)
            .acquire_many_owned(4)
            .await
            .unwrap();
        let retry = context
            .worker_service
            .create_worker(WorkerSpec::new(url))
            .await
            .expect("same-ID retry POST admitted");
        assert_eq!(retry.worker_id, old_id);
        context
            .worker_service
            .delete_worker(retry.worker_id.as_str())
            .await
            .expect("DELETE cancels same-ID retry");
        drop(permits);
        for _ in 0..20 {
            if context
                .worker_registry
                .get_id_by_url_or_reservation(url)
                .is_none()
                && !add_worker_in_flight(&queue, url)
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            matches!(
                context.worker_service.get_worker(old_id.as_str()),
                Err(WorkerServiceError::NotFound { .. })
            ),
            "deleted retry ID must return 404 before older create fails: {:?}",
            context
                .worker_service
                .get_worker(old_id.as_str())
                .map(|r| r.0.job_status)
        );

        let third_id = if rebound_third_post {
            let third = context
                .worker_service
                .create_worker(WorkerSpec::new(url))
                .await
                .expect("third POST admitted with fresh UUID");
            assert_ne!(third.worker_id, old_id);
            third_started.notified().await;
            Some(third.worker_id)
        } else {
            None
        };

        // Wake attempt 0 so its late failed_with_reservation runs (Rebound or NotReserved).
        assert!(
            !first_task.is_finished(),
            "attempt 0 must still be suspended after retry DELETE and third POST"
        );
        tokio::time::advance(Duration::from_millis(250)).await;
        let outcome = first_task.await.unwrap();
        assert!(matches!(outcome, Err(JobOutcomeError::Failed(_))));

        assert!(
            matches!(
                context.worker_service.get_worker(old_id.as_str()),
                Err(WorkerServiceError::NotFound { .. })
            ),
            "late failure from older create must not make deleted ID reappear (rebound={rebound_third_post}): {:?}",
            context
                .worker_service
                .get_worker(old_id.as_str())
                .map(|r| r.0.job_status)
        );

        if let Some(third_id) = third_id {
            assert_eq!(
                context.worker_registry.get_id_by_url_or_reservation(url),
                Some(third_id)
            );
            release_third.notify_one();
            for _ in 0..20 {
                if queue.get_status(url).is_none() {
                    break;
                }
                tokio::time::advance(Duration::from_millis(25)).await;
            }
        }
    }
}

#[tokio::test]
async fn a_dropped_create_worker_retires_delete_mark_and_releases_unused_reservation() {
    use crate::admin::worker_service::WorkerServiceError;

    let context = create_test_app_context();
    context
        .workflow_engines
        .set(WorkflowEngines::new(&context.router_config))
        .unwrap();
    let queue = a_full_one_slot_queue(&context).await;
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();
    let url = "http://dropped-create-releases-res:8000";

    use std::{
        future::Future,
        task::{Context, Waker},
    };

    let mut create = Box::pin(context.worker_service.create_worker(WorkerSpec::new(url)));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        create.as_mut().poll(&mut cx).is_pending(),
        "create_worker waits on full queue"
    );
    let reserved_id = context
        .worker_registry
        .get_id_by_url_or_reservation(url)
        .expect("blocked create reserved an id");
    context
        .worker_service
        .delete_worker(reserved_id.as_str())
        .await
        .expect("DELETE marks the blocked create");
    drop(create);

    assert_eq!(
        context.worker_registry.get_reservation_by_url(url),
        None,
        "dropped create_worker must release its unused reservation"
    );
    assert!(queue.get_status(url).is_none());
    assert!(matches!(
        context.worker_service.get_worker(reserved_id.as_str()),
        Err(WorkerServiceError::NotFound { .. })
    ));
}

#[tokio::test(start_paused = true)]
async fn a_delete_after_dp_workflow_completes_before_job_completion_removes_its_ranks() {
    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::WorkerServiceError,
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerWorkflowData,
    };

    let context = create_test_app_context();
    let url = "http://dp-delete-after-completed:8000";
    let registered = Arc::new(Notify::new());
    let allow_complete = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let mut ranks: Vec<Arc<dyn Worker>> = Vec::with_capacity(2);
        for rank in 0..2 {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .dp_config(rank, 2)
                    .health_config(zero_drain.clone())
                    .status(WorkerStatus::Ready)
                    .build(),
            );
            ranks.push(worker);
        }
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_allow_complete = Arc::clone(&allow_complete);
    let gate_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        let registered = Arc::clone(&step_registered);
        let allow_complete = Arc::clone(&step_allow_complete);
        Box::pin(async move {
            registered.notify_one();
            allow_complete.notified().await;
            Ok(StepResult::Success)
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test completed DP delete")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(crate::workflow::RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("gate_complete", "Gate completion", Arc::new(gate_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let created = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("DP create admitted");
    let base_id = created.worker_id;

    registered.notified().await;
    tokio::time::advance(Duration::from_millis(1)).await;
    allow_complete.notify_one();

    // Wait for the registration workflow to reach Completed while AddWorker is still waiting in
    // wait_for_terminal_state before record_job_completion.
    let reg_engine = &context.workflow_engines.get().unwrap().worker_registration;
    loop {
        let states = reg_engine.state_store().list_all().await.unwrap();
        if states
            .iter()
            .any(|s| s.context.data.config.url == url && s.status == WorkflowStatus::Completed)
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        add_worker_in_flight(&queue, url),
        "AddWorker must still be in flight before record_job_completion"
    );
    assert!(
        context.worker_registry.get(&base_id).is_none(),
        "DP base id has no worker directly under workers"
    );
    assert_eq!(find_workers_by_url(&context.worker_registry, url).len(), 2);

    context
        .worker_service
        .delete_worker(base_id.as_str())
        .await
        .expect("DELETE in the post-Completed window is admitted");

    tokio::time::resume();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (!find_workers_by_url(&context.worker_registry, url).is_empty()
        || queue.get_status(url).is_some())
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    assert!(
        find_workers_by_url(&context.worker_registry, url).is_empty(),
        "DELETE arriving after DP workflow Completed and before AddWorker completion must remove all DP ranks"
    );
    assert!(
        queue.get_status(url).is_none(),
        "queue status must clear after deferred RemoveWorker finishes: {:?}",
        queue.get_status(url)
    );
    assert!(
        matches!(
            context.worker_service.get_worker(base_id.as_str()),
            Err(WorkerServiceError::NotFound { .. })
        ),
        "GET /workers/<dp_id> must return 404 after post-Completed DELETE removes its ranks"
    );
}

#[tokio::test]
async fn cancelling_a_pending_duplicate_post_leaves_preexisting_dp_ranks_live() {
    use std::time::Instant;

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, WorkflowContext, WorkflowDefinition,
        WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder, workflow::data::WorkerWorkflowData,
    };

    let context = create_test_app_context();
    let url = "http://startup-dp-preexisting:8000";
    let step_entered = Arc::new(Notify::new());
    let release_step = Arc::new(Notify::new());

    let entered = Arc::clone(&step_entered);
    let release = Arc::clone(&release_step);
    let reg_step = FunctionStep::new(move |_: &mut WorkflowContext<WorkerWorkflowData>| {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        Box::pin(async move {
            entered.notify_one();
            release.notified().await;
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("register_workers"),
                message: "Worker already exists".to_string(),
            })
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test duplicate post cancel").add_step(
                StepDefinition::new("register_workers", "Check existing", Arc::new(reg_step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    // Register startup/discovery DP ranks directly without a base-URL reservation.
    let zero_drain = HealthCheckConfig {
        drain_settle_secs: 0,
        ..HealthCheckConfig::default()
    };
    let mut preexisting_ids = Vec::new();
    for rank in 0..2 {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .dp_config(rank, 2)
                .health_config(zero_drain.clone())
                .status(WorkerStatus::Ready)
                .build(),
        );
        let id = context
            .worker_registry
            .register(worker)
            .expect("preexisting DP rank registers");
        preexisting_ids.push(id);
    }
    assert!(
        context
            .worker_registry
            .get_id_by_url_or_reservation(url)
            .is_none(),
        "startup upsert registers ranks without a base reservation"
    );

    // Case 1: unstarted pending duplicate POST claim cancelled before dispatch.
    let pending_job = Job::AddWorker {
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let claim_token = queue
        .claim_token_if_idle(&pending_job)
        .expect("duplicate POST claims idle base URL");
    let reservation = context.worker_registry.reserve_for_url(url);
    let post_id = reservation.id().clone();

    context
        .worker_service
        .delete_worker(post_id.as_str())
        .await
        .expect("DELETE cancels pending duplicate POST");

    queue
        .submit_claimed_with_reservation(pending_job, claim_token, reservation)
        .await
        .expect("cancelled pending POST submits");

    let deadline = Instant::now() + Duration::from_secs(30);
    while queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert_eq!(
        find_workers_by_url(&context.worker_registry, url).len(),
        2,
        "cancelling a pending duplicate POST must leave pre-existing DP ranks live"
    );
    for id in &preexisting_ids {
        assert!(
            context.worker_registry.get(id).is_some(),
            "pre-existing rank {id:?} must stay registered"
        );
    }

    // Case 2: duplicate POST admitted through create_worker and cancelled while running.
    let created = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("duplicate POST admitted when no base reservation exists");
    step_entered.notified().await;
    context
        .worker_service
        .delete_worker(created.worker_id.as_str())
        .await
        .expect("DELETE cancels running duplicate POST");
    release_step.notify_one();

    let deadline = Instant::now() + Duration::from_secs(30);
    while queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        find_workers_by_url(&context.worker_registry, url).len(),
        2,
        "cancelling a running duplicate POST must leave pre-existing DP ranks live"
    );
}

#[tokio::test]
async fn a_delete_captured_before_reservation_bump_still_removes_the_posts_completed_worker() {
    use std::time::Instant;

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::data::WorkerWorkflowData,
    };

    let context = create_test_app_context();
    let step_context = Arc::clone(&context);
    let reg_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let context = Arc::clone(&step_context);
        let url = run.data.config.url.clone();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        context
            .worker_registry
            .register(Arc::clone(&worker))
            .expect("plain worker registers");
        run.data.actual_workers = Some(vec![worker]);
        Box::pin(async move { Ok(StepResult::Success) })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test delete before bump completes")
                .add_step(
                    StepDefinition::new("register_plain", "Register plain", Arc::new(reg_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    // Leftover base reservation with no worker behind it.
    let url = "http://delete-before-bump-plain:8000";
    let leftover = context.worker_registry.reserve_for_url(url);
    let worker_id = leftover.id().clone();

    let post_job = Job::AddWorker {
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    // Pending POST claims the URL before bumping the reservation generation.
    let claim_token = queue
        .claim_token_if_idle(&post_job)
        .expect("POST claims idle URL");

    let hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::AfterInitialCapture);
    let delete_ctx = Arc::clone(&context);
    let delete_id = worker_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    hold.reached.notified().await;

    // The same POST bumps its generation, registers a plain worker, and finishes (retiring its claim).
    let bumped = context.worker_registry.reserve_for_url(url);
    assert_eq!(bumped.id(), &worker_id);
    assert!(bumped.generation() > leftover.generation());
    queue
        .submit_claimed_with_reservation(post_job, claim_token, bumped)
        .await
        .expect("POST submits");

    let deadline = Instant::now() + Duration::from_secs(30);
    while (context.worker_registry.get(&worker_id).is_none() || queue.get_status(url).is_some())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        context.worker_registry.get(&worker_id).is_some(),
        "plain worker must be live after POST completes"
    );
    assert!(
        queue.active_registration_claim(url).is_none(),
        "completed POST must have retired its active claim token"
    );

    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("DELETE succeeds after same POST completes");

    let deadline = Instant::now() + Duration::from_secs(30);
    while (context.worker_registry.get(&worker_id).is_some() || queue.get_status(url).is_some())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        context.worker_registry.get(&worker_id).is_none(),
        "DELETE that captured a pending POST's claim before its generation bump must still remove the worker after that POST completes"
    );

    // Converse: if a *later* POST supersedes the captured claim with a newer generation, DELETE
    // must still treat it as superseded and leave the later POST's worker live.
    let url2 = "http://delete-before-bump-superseded:8000";
    let leftover2 = context.worker_registry.reserve_for_url(url2);
    let worker_id2 = leftover2.id().clone();
    let post2_job = Job::AddWorker {
        config: Box::new(WorkerSpec::new(url2)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let claim2 = queue
        .claim_token_if_idle(&post2_job)
        .expect("POST2 claims idle URL");

    let hold2 = arm_delete_worker_hold(url2, DeleteWorkerHoldPoint::AfterInitialCapture);
    let delete_ctx2 = Arc::clone(&context);
    let delete_id2 = worker_id2.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task2 =
        tokio::spawn(async move { delete_ctx2.worker_service.delete_worker(&delete_id2).await });
    hold2.reached.notified().await;

    // POST2 bumps to g2, finishes, and then another generation g3 from POST3 supersedes it.
    let bumped2 = context.worker_registry.reserve_for_url(url2);
    queue
        .submit_claimed_with_reservation(post2_job, claim2, bumped2)
        .await
        .expect("POST2 submits");
    let deadline = Instant::now() + Duration::from_secs(30);
    while (context.worker_registry.get(&worker_id2).is_none() || queue.get_status(url2).is_some())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Simulate a newer same-ID reservation bump (g3) for a replacement attempt.
    let bumped3 = context.worker_registry.reserve_for_url(url2);
    assert_eq!(bumped3.id(), &worker_id2);

    hold2.release.notify_one();
    delete_task2
        .await
        .unwrap()
        .expect("stale DELETE exits cleanly on supersession");
    assert!(
        queue
            .get_status(url2)
            .is_none_or(|status| status.job_type != "RemoveWorker"),
        "a superseded DELETE must queue no RemoveWorker: {:?}",
        queue.get_status(url2)
    );
    assert!(
        context.worker_registry.get(&worker_id2).is_some(),
        "DELETE must not remove a worker whose reservation generation advanced past the captured claim's own bump"
    );
}

#[tokio::test]
async fn a_delete_racing_zmq_rank_expansion_keeps_parent_pin_and_removes_all_children() {
    use std::time::Instant;

    use smg_worker::{
        model_card::ModelCard,
        test_support::connected_zmq_group,
        worker::HealthCheckConfig,
        workflow::{
            find_workers_by_url, single_attempt, FindWorkersToRemoveStep,
            RemoveFromWorkerRegistryStep, FIND_WORKERS_TO_REMOVE_STEP,
        },
    };
    use wfaas::{FailureAction, StepDefinition, WorkflowDefinition};

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
    };

    let context = create_test_app_context();
    let engines = WorkflowEngines::new(&context.router_config);
    // Run the real FindWorkersToRemoveStep and RemoveFromWorkerRegistryStep without the 5s drain.
    engines
        .worker_removal
        .register_workflow(
            WorkflowDefinition::new("worker_removal", "test zmq expand race removal")
                .add_step(
                    StepDefinition::new(
                        FIND_WORKERS_TO_REMOVE_STEP,
                        "Find Workers to Remove",
                        Arc::new(FindWorkersToRemoveStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "remove_from_worker_registry",
                        "Remove From Worker Registry",
                        Arc::new(RemoveFromWorkerRegistryStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&[FIND_WORKERS_TO_REMOVE_STEP]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let url = "ipc:///tmp/zmq-expand-race-delete";
    let parent = connected_zmq_group(url, 2);
    let parent_id = context
        .worker_registry
        .register(Arc::clone(&parent))
        .expect("ZMQ parent registers");
    // Seed a rank worker under the same base path so find_workers_by_url snapshots the parent
    // alongside one child while leaving @0 and @1 free for expand_connected_zmq_ranks.
    let sibling_rank: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .dp_config(2, 3)
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            })
            .build(),
    );
    context
        .worker_registry
        .register(sibling_rank)
        .expect("seed rank registers");

    let hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::AfterFindWorkers);
    let delete_ctx = Arc::clone(&context);
    let delete_id = parent_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    hold.reached.notified().await;

    // Expand ZMQ ranks after find_workers_by_url snapshotted [parent, rank2] and before ID lookup:
    // @0 and @1 publish and the parent retires while keeping its base reservation.
    let expanded = context
        .worker_registry
        .expand_connected_zmq_ranks(&parent_id, parent.revision(), &parent)
        .expect("ZMQ rank expansion succeeds");
    assert_eq!(expanded.len(), 2);
    assert!(
        context.worker_registry.get(&parent_id).is_none(),
        "parent retired on expansion"
    );

    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("DELETE succeeds while racing ZMQ rank expansion");

    let deadline = Instant::now() + Duration::from_secs(30);
    while queue.get_status(url).is_some() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        find_workers_by_url(&context.worker_registry, url).is_empty(),
        "DELETE racing ZMQ rank expansion must preserve the parent pin and remove all expanded children (remaining: {})",
        find_workers_by_url(&context.worker_registry, url).len()
    );
    assert!(
        context.worker_registry.get_url_by_id(&parent_id).is_none(),
        "parent reservation must be released after all expanded ZMQ ranks are removed"
    );
}

#[tokio::test]
async fn cancelling_a_running_dp_post_removes_a_rank_rebuilt_by_a_concurrent_patch() {
    use std::time::Instant;

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://dp-cancel-rebuilt-rank:8000";
    let registered = Arc::new(Notify::new());
    let release_step = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_release = Arc::clone(&release_step);
    let hold_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        let registered = Arc::clone(&step_registered);
        let release = Arc::clone(&step_release);
        Box::pin(async move {
            registered.notify_one();
            release.notified().await;
            Ok(StepResult::Success)
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test cancel rebuilt DP rank")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("hold_after_register", "Hold", Arc::new(hold_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let created = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("DP create admitted");
    registered.notified().await;

    let rank0_id = context
        .worker_registry
        .get_id_by_url(&format!("{url}@0"))
        .expect("rank 0 registered");
    let rank1_id = context
        .worker_registry
        .get_id_by_url(&format!("{url}@1"))
        .expect("rank 1 registered");
    let rank0_rev = context
        .worker_registry
        .get(&rank0_id)
        .expect("rank 0 live")
        .revision();
    let rebuilt_rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .dp_config(0, 2)
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            })
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert!(
        context
            .worker_registry
            .replace_claiming_local(&rank0_id, rebuilt_rank0, rank0_rev),
        "concurrent PATCH rebuilds rank 0 under the same ID"
    );

    context
        .worker_service
        .delete_worker(created.worker_id.as_str())
        .await
        .expect("DELETE cancels running DP POST");
    release_step.notify_one();

    let deadline = Instant::now() + Duration::from_secs(30);
    while (context.worker_registry.get(&rank1_id).is_some()
        || queue
            .get_status(url)
            .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        context.worker_registry.get(&rank0_id).is_none(),
        "cancelling a running DP POST must remove a rank rebuilt under the same ID by a concurrent PATCH"
    );
    assert!(
        find_workers_by_url(&context.worker_registry, url).is_empty(),
        "all DP ranks published by the cancelled POST must be removed"
    );
}

#[tokio::test(start_paused = true)]
async fn deleting_a_failed_dp_post_in_flight_removes_a_rank_rebuilt_by_a_concurrent_patch() {
    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://dp-failed-rebuilt-rank:8000";
    let registered = Arc::new(Notify::new());
    let allow_fail = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_allow_fail = Arc::clone(&allow_fail);
    let fail_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        let registered = Arc::clone(&step_registered);
        let allow_fail = Arc::clone(&step_allow_fail);
        Box::pin(async move {
            registered.notify_one();
            allow_fail.notified().await;
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("fail_after_register"),
                message: "post-register failure".to_string(),
            })
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test failed DP rebuilt rank")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("fail_after_register", "Fail", Arc::new(fail_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let created = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("DP create admitted");
    registered.notified().await;
    tokio::time::advance(Duration::from_millis(1)).await;

    let rank0_id = context
        .worker_registry
        .get_id_by_url(&format!("{url}@0"))
        .expect("rank 0 registered");
    let rank1_id = context
        .worker_registry
        .get_id_by_url(&format!("{url}@1"))
        .expect("rank 1 registered");
    let rank0_rev = context
        .worker_registry
        .get(&rank0_id)
        .expect("rank 0 live")
        .revision();
    let rebuilt_rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .dp_config(0, 2)
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            })
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert!(
        context
            .worker_registry
            .replace_claiming_local(&rank0_id, rebuilt_rank0, rank0_rev),
        "concurrent PATCH rebuilds rank 0 under the same ID"
    );

    allow_fail.notify_one();
    let reg_engine = &context.workflow_engines.get().unwrap().worker_registration;
    loop {
        let states = reg_engine.state_store().list_all().await.unwrap();
        if states
            .iter()
            .any(|s| s.context.data.config.url == url && s.status == WorkflowStatus::Failed)
        {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        add_worker_in_flight(&queue, url),
        "AddWorker must still be in flight while workflow is Failed"
    );

    context
        .worker_service
        .delete_worker(created.worker_id.as_str())
        .await
        .expect("DELETE during Failed in-flight window succeeds");

    tokio::time::resume();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (context.worker_registry.get(&rank1_id).is_some()
        || queue
            .get_status(url)
            .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url))
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        context.worker_registry.get(&rank0_id).is_none(),
        "DELETE during a failed DP POST's in-flight window must remove a rank rebuilt by a concurrent PATCH"
    );
    assert!(
        find_workers_by_url(&context.worker_registry, url).is_empty(),
        "all DP ranks published by the failed POST must be removed"
    );
}

#[tokio::test]
async fn a_stale_delete_does_not_cancel_a_newer_post_holding_the_url_before_its_generation_bump() {
    use std::time::Instant;

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://stale-delete-vs-post-b:8000";

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test stale delete vs post B")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let leftover = context.worker_registry.reserve_for_url(url);
    let worker_id = leftover.id().clone();

    let make_post = || Job::AddWorker {
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let post_a = make_post();
    let claim_a = queue
        .claim_token_if_idle(&post_a)
        .expect("POST A claims idle URL");

    let hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::AfterInitialCapture);
    let delete_ctx = Arc::clone(&context);
    let delete_id = worker_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    hold.reached.notified().await;

    let res_a = context.worker_registry.reserve_for_url(url);
    assert_eq!(res_a.id(), &worker_id);
    queue
        .submit_claimed_with_reservation(post_a, claim_a, res_a.clone())
        .await
        .expect("POST A submits");
    let deadline = Instant::now() + Duration::from_secs(30);
    while (find_workers_by_url(&context.worker_registry, url).len() < 2
        || queue.get_status(url).is_some())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(find_workers_by_url(&context.worker_registry, url).len(), 2);

    // Remove POST A's DP ranks while retaining its base reservation (X, g2).
    for rank in 0..2 {
        let rank_id = context
            .worker_registry
            .get_id_by_url(&format!("{url}@{rank}"))
            .expect("POST A rank exists");
        context.worker_registry.remove(&rank_id);
    }
    assert_eq!(
        context.worker_registry.get_reservation_by_url(url),
        Some(res_a)
    );

    // POST B claims the URL before bumping generation 2.
    let post_b = make_post();
    let claim_b = queue
        .claim_token_if_idle(&post_b)
        .expect("POST B claims idle URL");
    assert_ne!(claim_b, claim_a);

    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("stale DELETE exits cleanly on supersession");

    // POST B now bumps generation and submits; it must not have been marked for cancellation.
    let res_b = context.worker_registry.reserve_for_url(url);
    queue
        .submit_claimed_with_reservation(post_b, claim_b, res_b)
        .await
        .expect("POST B submits");
    let deadline = Instant::now() + Duration::from_secs(30);
    while queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        queue.get_status(url).is_none(),
        "stale DELETE must not mark POST B for cancellation: {:?}",
        queue.get_status(url)
    );
    assert_eq!(
        find_workers_by_url(&context.worker_registry, url).len(),
        2,
        "POST B must register its DP ranks uncancelled"
    );
}

#[tokio::test(start_paused = true)]
async fn a_delete_on_a_live_dp_group_with_a_queued_or_completed_upsert_still_removes_its_ranks() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url_completed = "http://dp-live-completed-upsert:8000";
    let url_queued = "http://dp-live-queued-upsert:8000";

    let upsert_ready = Arc::new(Notify::new());
    let allow_upsert = Arc::new(Notify::new());
    let gate_completed_url = Arc::new(AtomicBool::new(true));
    let queued_upsert_runs = Arc::new(AtomicUsize::new(0));

    let queued_runs_step = Arc::clone(&queued_upsert_runs);
    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        if run.data.config.url == url_queued
            && matches!(run.data.registration_mode, WorkerRegistrationMode::Upsert)
        {
            queued_runs_step.fetch_add(1, Ordering::SeqCst);
        }
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let ready_step = Arc::clone(&upsert_ready);
    let allow_step = Arc::clone(&allow_upsert);
    let gate_flag = Arc::clone(&gate_completed_url);
    let gate_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let should_gate = run.data.config.url == url_completed && gate_flag.load(Ordering::SeqCst);
        let ready = Arc::clone(&ready_step);
        let allow = Arc::clone(&allow_step);
        Box::pin(async move {
            if should_gate {
                ready.notify_one();
                allow.notified().await;
            }
            Ok(StepResult::Success)
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test live DP delete with upsert")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("gate_upsert", "Gate upsert", Arc::new(gate_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let seed_live_dp = |url: &str| {
        let base_id = context.worker_registry.reserve_for_url(url).id().clone();
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        for rank in 0..2 {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new("m"))
                    .dp_config(rank, 2)
                    .health_config(zero_drain.clone())
                    .status(WorkerStatus::Ready)
                    .build(),
            );
            context
                .worker_registry
                .register(worker)
                .expect("seed DP rank registers");
        }
        base_id
    };

    // Case 1: just-completed Upsert whose AddWorker job is still processing.
    let base_id_completed = seed_live_dp(url_completed);
    queue
        .submit(Job::AddWorker {
            config: Box::new(WorkerSpec::new(url_completed)),
            registration_mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Startup,
            expected_pool_tls_digest: None,
        })
        .await
        .expect("Upsert submits");
    upsert_ready.notified().await;
    tokio::time::advance(Duration::from_millis(1)).await;
    allow_upsert.notify_one();

    let reg_engine = &context.workflow_engines.get().unwrap().worker_registration;
    loop {
        let states = reg_engine.state_store().list_all().await.unwrap();
        if states.iter().any(|s| {
            s.context.data.config.url == url_completed && s.status == WorkflowStatus::Completed
        }) {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(
        add_worker_in_flight(&queue, url_completed),
        "Upsert job must still be in flight after workflow completion"
    );

    context
        .worker_service
        .delete_worker(base_id_completed.as_str())
        .await
        .expect("DELETE during just-completed Upsert succeeds");

    tokio::time::resume();
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (queue
        .get_status(url_completed)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url_completed))
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        find_workers_by_url(&context.worker_registry, url_completed).is_empty(),
        "DELETE on a live DP group with a just-completed Upsert must remove its ranks"
    );

    // Case 2: queued Upsert waiting for a dispatcher permit when DELETE arrives.
    gate_completed_url.store(false, Ordering::SeqCst);
    let base_id_queued = seed_live_dp(url_queued);
    let held_permits = QueueTest::state(&queue)
        .concurrency_limit
        .acquire_many(4)
        .await
        .expect("acquire all permits to keep Upsert queued");
    assert_eq!(
        queue
            .submit_unless_registering(Job::AddWorker {
                config: Box::new(WorkerSpec::new(url_queued)),
                registration_mode: WorkerRegistrationMode::Upsert,
                asker: WorkerJobAsker::Startup,
                expected_pool_tls_digest: None,
            })
            .await,
        Ok(true)
    );
    assert_eq!(
        queue.get_status(url_queued).map(|s| s.status),
        Some("pending".to_string())
    );

    context
        .worker_service
        .delete_worker(base_id_queued.as_str())
        .await
        .expect("DELETE with queued Upsert succeeds");
    drop(held_permits);

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (queue
        .get_status(url_queued)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url_queued))
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        queued_upsert_runs.load(Ordering::SeqCst),
        1,
        "DELETE must not cancel a queued Upsert"
    );
    assert!(
        find_workers_by_url(&context.worker_registry, url_queued).is_empty(),
        "DELETE on a live DP group with a queued Upsert must remove its ranks"
    );
}

#[tokio::test]
async fn a_displaced_blocked_post_is_rejected_and_cannot_register_after_delete() {
    use std::time::Instant;

    use openai_protocol::worker::WorkerUpdateRequest;
    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::{WorkerUpdateWorkflowData, WorkerWorkflowData},
            RegisterWorkersStep,
        },
    };

    let context = create_test_app_context();
    let url = "http://displaced-post-active-patch:8000";
    let url_vacant = "http://displaced-post-vacant-after-patch:8000";
    let patch_started = Arc::new(Notify::new());
    let release_patch = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&run.data.config.url)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        run.data.actual_workers = Some(vec![worker]);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let started_step = Arc::clone(&patch_started);
    let release_step = Arc::clone(&release_patch);
    let update_step =
        FunctionStep::new(move |run: &mut WorkflowContext<WorkerUpdateWorkflowData>| {
            let should_pause = run.data.worker_url == url;
            let started = Arc::clone(&started_step);
            let release = Arc::clone(&release_step);
            Box::pin(async move {
                if should_pause {
                    started.notify_one();
                    release.notified().await;
                }
                Ok(StepResult::Success)
            })
        });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test displaced post")
                .add_step(
                    StepDefinition::new("build", "Build", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build"]),
                ),
        )
        .unwrap();
    engines
        .worker_update
        .register_workflow(
            WorkflowDefinition::new("worker_update", "test paused patch").add_step(
                StepDefinition::new("hold_patch", "Hold patch", Arc::new(update_step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 4,
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let empty_update = || WorkerUpdateRequest {
        priority: None,
        cost: None,
        labels: None,
        api_key: None,
        health: None,
    };

    // Case 1: previously blocked PATCH wins capacity ahead of blocked POST and holds the URL.
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("hold sole channel slot");
    let mut patch_fut = Box::pin(queue.submit(Job::UpdateWorker {
        url: url.to_string(),
        update: Box::new(empty_update()),
        asker: WorkerJobAsker::Api,
    }));
    let mut cx = Context::from_waker(Waker::noop());
    assert!(
        patch_fut.as_mut().poll(&mut cx).is_pending(),
        "PATCH blocks first on sole channel slot"
    );
    let mut post_fut = Box::pin(context.worker_service.create_worker(WorkerSpec::new(url)));
    assert!(
        post_fut.as_mut().poll(&mut cx).is_pending(),
        "POST blocks behind PATCH on sole channel slot"
    );
    assert!(context
        .worker_registry
        .get_reservation_by_url(url)
        .is_some());

    drop(held);
    patch_fut.await.expect("PATCH submits first");
    patch_started.notified().await;

    let post_result = post_fut.await;
    if let Ok(created) = &post_result {
        context
            .worker_service
            .delete_worker(created.worker_id.as_str())
            .await
            .expect("DELETE of acknowledged id succeeds");
    }
    release_patch.notify_one();

    let deadline = Instant::now() + Duration::from_secs(30);
    while (queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        post_result.is_err(),
        "displaced reservation-bearing POST must be rejected before returning 202 (worker live after DELETE: {})",
        context.worker_registry.get_by_url(url).is_some()
    );
    assert!(
        context.worker_registry.get_by_url(url).is_none(),
        "displaced POST must not register a worker after DELETE"
    );
    assert!(
        context
            .worker_registry
            .get_reservation_by_url(url)
            .is_none(),
        "rejected displaced POST must release its unused reservation"
    );

    // Case 2: displacing PATCH and DELETE's empty removal both finish leaving the URL vacant
    // before the displaced POST reaches dispatch; it must still reject instead of reclaiming.
    let post2 = Job::AddWorker {
        config: Box::new(WorkerSpec::new(url_vacant)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let claim2 = queue
        .claim_token_if_idle(&post2)
        .expect("POST2 claims idle URL");
    let res2 = context.worker_registry.reserve_for_url(url_vacant);
    queue
        .submit(Job::UpdateWorker {
            url: url_vacant.to_string(),
            update: Box::new(empty_update()),
            asker: WorkerJobAsker::Api,
        })
        .await
        .expect("PATCH2 submits");
    let deadline = Instant::now() + Duration::from_secs(10);
    while queue.get_status(url_vacant).is_some() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    context
        .worker_service
        .delete_worker(res2.id().as_str())
        .await
        .expect("DELETE2 runs empty removal");
    let deadline = Instant::now() + Duration::from_secs(10);
    while (queue.get_status(url_vacant).is_some() || QueueTest::kept_for(&queue, url_vacant))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let post2_result = queue
        .submit_claimed_with_reservation(post2, claim2, res2)
        .await;
    assert!(
        post2_result.is_err(),
        "displaced POST must not reclaim a vacant key after PATCH and DELETE finished"
    );
    assert!(context.worker_registry.get_by_url(url_vacant).is_none());
    assert!(context
        .worker_registry
        .get_reservation_by_url(url_vacant)
        .is_none());
}

#[tokio::test]
async fn deleting_a_failed_dp_post_after_its_hook_releases_base_reservation_removes_rebuilt_rank() {
    use std::time::Instant;

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://dp-failed-released-res-rebuilt-rank:8000";
    let registered = Arc::new(Notify::new());
    let allow_fail = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_allow_fail = Arc::clone(&allow_fail);
    let fail_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        let registered = Arc::clone(&step_registered);
        let allow_fail = Arc::clone(&step_allow_fail);
        Box::pin(async move {
            registered.notify_one();
            allow_fail.notified().await;
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("fail_after_register"),
                message: "post-register failure".to_string(),
            })
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test released reservation delete")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("fail_after_register", "Fail", Arc::new(fail_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let created = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("DP create admitted");
    registered.notified().await;

    let rank0_id = context
        .worker_registry
        .get_id_by_url(&format!("{url}@0"))
        .expect("rank 0 registered");
    let rank1_id = context
        .worker_registry
        .get_id_by_url(&format!("{url}@1"))
        .expect("rank 1 registered");
    let rank0_rev = context
        .worker_registry
        .get(&rank0_id)
        .expect("rank 0 live")
        .revision();
    let rebuilt_rank0: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .dp_config(0, 2)
            .health_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            })
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert!(context
        .worker_registry
        .replace_claiming_local(&rank0_id, rebuilt_rank0, rank0_rev));

    let hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::AfterInitialCapture);
    let delete_ctx = Arc::clone(&context);
    let delete_id = created.worker_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    hold.reached.notified().await;

    // Let the failed POST run cleanup (skipping rebuilt rank 0) and release its base reservation.
    allow_fail.notify_one();
    let deadline = Instant::now() + Duration::from_secs(30);
    while (context
        .worker_registry
        .get_reservation_by_url(url)
        .is_some()
        || context.worker_registry.get(&rank1_id).is_some()
        || queue
            .get_status(url)
            .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(context
        .worker_registry
        .get_reservation_by_url(url)
        .is_none());
    assert!(context.worker_registry.get(&rank0_id).is_some());

    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("DELETE succeeds after base reservation release");

    let deadline = Instant::now() + Duration::from_secs(30);
    while (queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        context.worker_registry.get(&rank0_id).is_none(),
        "DELETE must remove a PATCH-rebuilt rank even when its failed POST released the base reservation after initial capture"
    );
    assert!(find_workers_by_url(&context.worker_registry, url).is_empty());
}

#[tokio::test]
async fn dropping_an_unsubmitted_same_id_retry_preserves_the_original_posts_failure() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{find_workers_by_url, single_attempt},
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::WorkerServiceError,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://unsubmitted-retry-keeps-failure:8000";
    let url_admitted = "http://admitted-retry-clears-provisional:8000";
    let registered = Arc::new(Notify::new());
    let allow_fail = Arc::new(Notify::new());
    let admitted_attempts = Arc::new(AtomicUsize::new(0));

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_allow_fail = Arc::clone(&allow_fail);
    let step_admitted_attempts = Arc::clone(&admitted_attempts);
    let fail_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let is_admitted_url = run.data.config.url == url_admitted;
        let attempt = if is_admitted_url {
            step_admitted_attempts.fetch_add(1, Ordering::SeqCst)
        } else {
            0
        };
        let registered = Arc::clone(&step_registered);
        let allow_fail = Arc::clone(&step_allow_fail);
        Box::pin(async move {
            if is_admitted_url && attempt > 0 {
                return Ok(StepResult::Success);
            }
            registered.notify_one();
            allow_fail.notified().await;
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("fail_after_register"),
                message: "original dp failure".to_string(),
            })
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test unsubmitted retry failure")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("fail_after_register", "Fail", Arc::new(fail_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 4,
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    use std::{
        future::Future,
        task::{Context, Waker},
    };

    let spawn_first = |url: &'static str| {
        let res = context.worker_registry.reserve_for_url(url);
        let q = Arc::clone(&queue);
        #[expect(
            clippy::disallowed_methods,
            reason = "test awaits the spawned job handle before returning"
        )]
        let task = tokio::spawn(async move {
            q.submit_and_wait(
                Job::AddWorker {
                    config: Box::new(WorkerSpec::new(url)),
                    registration_mode: WorkerRegistrationMode::CreateOnly,
                    asker: WorkerJobAsker::Api,
                    expected_pool_tls_digest: None,
                },
                Duration::from_secs(60),
            )
            .await
        });
        (res, task)
    };
    let mut cx = Context::from_waker(Waker::noop());

    let (first_res, first_task) = spawn_first(url);
    let first_id = first_res.id().clone();
    registered.notified().await;
    for rank in 0..2 {
        let id = context
            .worker_registry
            .get_id_by_url(&format!("{url}@{rank}"))
            .expect("rank exists");
        context.worker_registry.remove(&id);
    }
    QueueTest::state(&queue).status_map.remove(url);

    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("hold sole channel slot");
    let mut retry_fut = Box::pin(context.worker_service.create_worker(WorkerSpec::new(url)));
    assert!(
        retry_fut.as_mut().poll(&mut cx).is_pending(),
        "retry POST blocks waiting for queue capacity"
    );
    let retry_res = context
        .worker_registry
        .get_reservation_by_url(url)
        .expect("retry bumped reservation");
    assert_eq!(retry_res.id(), first_res.id());
    assert!(retry_res.generation() > first_res.generation());

    // Finish original AddWorker and await its join handle so Superseded runs deterministically.
    allow_fail.notify_one();
    assert!(matches!(
        first_task.await.unwrap(),
        Err(JobOutcomeError::Failed(_))
    ));

    // Drop the unmarked retry before it enters the queue.
    drop(retry_fut);
    drop(held);

    let polled = context
        .worker_service
        .get_worker(first_id.as_str())
        .expect("dropping an unmarked blocked retry must preserve the original POST's failure instead of 404");
    let status = polled
        .0
        .job_status
        .as_ref()
        .expect("failed job status retained under original ID");
    assert_eq!(status.status, "failed");
    assert!(
        status
            .message
            .as_deref()
            .is_some_and(|m| m.contains("original dp failure")),
        "unexpected failure message: {:?}",
        status.message
    );

    // Converse: once a blocked retry IS admitted and succeeds, the provisional failure clears.
    let (first2_res, first2_task) = spawn_first(url_admitted);
    let first2_id = first2_res.id().clone();
    registered.notified().await;
    for rank in 0..2 {
        let id = context
            .worker_registry
            .get_id_by_url(&format!("{url_admitted}@{rank}"))
            .expect("rank exists");
        context.worker_registry.remove(&id);
    }
    QueueTest::state(&queue).status_map.remove(url_admitted);

    let held2 = QueueTest::reserve_slot(&queue)
        .await
        .expect("hold sole channel slot");
    let mut retry_fut2 = Box::pin(
        context
            .worker_service
            .create_worker(WorkerSpec::new(url_admitted)),
    );
    assert!(retry_fut2.as_mut().poll(&mut cx).is_pending());
    allow_fail.notify_one();
    assert!(matches!(
        first2_task.await.unwrap(),
        Err(JobOutcomeError::Failed(_))
    ));
    drop(held2);
    let retried = retry_fut2.await.expect("admitted retry succeeds");
    assert_eq!(retried.worker_id, first2_id);

    let url_cancelled = "http://cancelled-retry-suppresses-provisional:8000";
    let (first3_res, first3_task) = spawn_first(url_cancelled);
    let first3_id = first3_res.id().clone();
    registered.notified().await;
    for rank in 0..2 {
        let id = context
            .worker_registry
            .get_id_by_url(&format!("{url_cancelled}@{rank}"))
            .expect("rank exists");
        context.worker_registry.remove(&id);
    }
    QueueTest::state(&queue).status_map.remove(url_cancelled);
    let held3 = QueueTest::reserve_slot(&queue)
        .await
        .expect("hold sole channel slot");
    let mut retry_fut3 = Box::pin(
        context
            .worker_service
            .create_worker(WorkerSpec::new(url_cancelled)),
    );
    assert!(retry_fut3.as_mut().poll(&mut cx).is_pending());
    allow_fail.notify_one();
    assert!(matches!(
        first3_task.await.unwrap(),
        Err(JobOutcomeError::Failed(_))
    ));
    context
        .worker_service
        .delete_worker(first3_id.as_str())
        .await
        .expect("DELETE cancels blocked retry");
    drop(retry_fut3);
    drop(held3);
    assert!(matches!(
        context.worker_service.get_worker(first3_id.as_str()),
        Err(WorkerServiceError::NotFound { .. })
    ));

    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while (find_workers_by_url(&context.worker_registry, url_admitted).len() < 2
        || queue.get_status(url_admitted).is_some())
        && std::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(queue.get_status(first2_id.as_str()).is_none());
    let live = context
        .worker_service
        .get_worker(first2_id.as_str())
        .expect("admitted retry reports live DP group");
    assert!(live.0.job_status.is_none());
}

#[tokio::test]
async fn a_delete_cancels_a_deferred_post_reclaimed_under_a_fresh_claim_token() {
    use std::time::Instant;

    use openai_protocol::worker::WorkerUpdateRequest;
    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::{WorkerUpdateWorkflowData, WorkerWorkflowData},
            RegisterWorkersStep,
        },
    };

    let context = create_test_app_context();
    let url = "http://deferred-reclaim-delete:8000";
    let hold_started = Arc::new(Notify::new());
    let release_hold = Arc::new(Notify::new());
    let reg_started = Arc::new(Notify::new());
    let allow_reg = Arc::new(Notify::new());

    let step_reg_started = Arc::clone(&reg_started);
    let step_allow_reg = Arc::clone(&allow_reg);
    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let reg_started = Arc::clone(&step_reg_started);
        let allow_reg = Arc::clone(&step_allow_reg);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&run.data.config.url)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        run.data.actual_workers = Some(vec![worker]);
        Box::pin(async move {
            reg_started.notify_one();
            allow_reg.notified().await;
            Ok(StepResult::Success)
        })
    });
    let step_hold_started = Arc::clone(&hold_started);
    let step_release_hold = Arc::clone(&release_hold);
    let update_step = FunctionStep::new(
        move |_run: &mut WorkflowContext<WorkerUpdateWorkflowData>| {
            let started = Arc::clone(&step_hold_started);
            let release = Arc::clone(&step_release_hold);
            Box::pin(async move {
                started.notify_one();
                release.notified().await;
                Ok(StepResult::Success)
            })
        },
    );

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test deferred reclaim delete")
                .add_step(
                    StepDefinition::new("build", "Build", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build"]),
                ),
        )
        .unwrap();
    engines
        .worker_update
        .register_workflow(
            WorkflowDefinition::new("worker_update", "test url holder").add_step(
                StepDefinition::new("hold", "Hold", Arc::new(update_step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    // Hold the URL with an UpdateWorker, then defer a CreateOnly registration behind it.
    queue
        .submit(Job::UpdateWorker {
            url: url.to_string(),
            update: Box::new(WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: None,
                api_key: None,
                health: None,
            }),
            asker: WorkerJobAsker::Api,
        })
        .await
        .expect("holder update submits");
    hold_started.notified().await;

    let res = context.worker_registry.reserve_for_url(url);
    assert_eq!(
        queue
            .submit_or_defer(Job::AddWorker {
                config: Box::new(WorkerSpec::new(url)),
                registration_mode: WorkerRegistrationMode::CreateOnly,
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            })
            .await,
        Ok(false),
        "CreateOnly job is deferred behind the active holder"
    );

    // DELETE captures initial_claim=None and initial_reservation=Some(res) while UpdateWorker holds URL.
    let del_hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::AfterInitialCapture);
    let delete_ctx = Arc::clone(&context);
    let delete_id = res.id().as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    del_hold.reached.notified().await;

    // Release UpdateWorker so run_kept re-claims the deferred POST under a fresh token TA'.
    release_hold.notify_one();
    reg_started.notified().await;
    assert!(
        queue.active_registration_claim(url).is_some(),
        "run_kept must have re-claimed the deferred POST under a fresh token"
    );

    del_hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("DELETE cancels re-claimed deferred POST");
    allow_reg.notify_one();

    let deadline = Instant::now() + Duration::from_secs(30);
    while (queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        || QueueTest::kept_for(&queue, url))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        context.worker_registry.get(res.id()).is_none()
            && context.worker_registry.get_by_url(url).is_none(),
        "DELETE must cancel a deferred POST re-claimed under a fresh claim token rather than returning Superseded"
    );
}

#[tokio::test]
async fn cancelled_dp_delete_passes_shared_pin_snapshot_handle_without_rebuilding() {
    use smg_worker::{
        jobs::queue::QueueJob,
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://dp-shared-snapshot-delete:8000";
    let registered = Arc::new(Notify::new());
    let release_step = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_release = Arc::clone(&release_step);
    let hold_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        let registered = Arc::clone(&step_registered);
        let release = Arc::clone(&step_release);
        Box::pin(async move {
            registered.notify_one();
            release.notified().await;
            Ok(StepResult::Success)
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test shared pin snapshot")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("hold_after_register", "Hold", Arc::new(hold_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let created = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("DP create admitted");
    registered.notified().await;

    let claim_token = queue
        .active_registration_claim(url)
        .expect("active CreateOnly claim");
    let expected_snapshot = queue.published_pins_for_claim(claim_token);
    assert_eq!(expected_snapshot.len(), 2);

    // While AddWorker holds the URL, DELETE defers its removal into kept.
    context
        .worker_service
        .delete_worker(created.worker_id.as_str())
        .await
        .expect("DELETE cancels DP POST and keeps snapshot removal");

    let kept_job = QueueTest::state(&queue)
        .kept
        .get(url)
        .and_then(|slots| slots.removals.front().cloned())
        .expect("snapshot removal kept behind in-flight AddWorker");
    let Job::RemoveWorkerWithPins {
        pins,
        extra_revisions,
        ..
    } = &kept_job
    else {
        panic!("expected Job::RemoveWorkerWithPins, got {kept_job:?}");
    };
    assert_eq!(pins.len(), 1);
    assert!(extra_revisions.is_none());
    assert!(
        pins[0].ptr_eq(&expected_snapshot),
        "DELETE must pass the shared RemovalPinSnapshot handle without rebuilding a per-rank map"
    );

    // Merging two identical snapshot removals stays O(1) and keeps pointer identity.
    let merged_same = Job::merge_removals(kept_job.clone(), kept_job.clone())
        .expect("same-asker identical snapshots merge");
    let Job::RemoveWorkerWithPins {
        pins: merged_pins,
        extra_revisions: merged_extra,
        ..
    } = merged_same
    else {
        panic!("identical snapshot merge must stay RemoveWorkerWithPins");
    };
    assert_eq!(merged_pins.len(), 1);
    assert!(merged_extra.is_none());
    assert!(merged_pins[0].ptr_eq(&expected_snapshot));

    // Merging a snapshot removal with an owned-pin removal keeps the snapshot untouched and stores
    // only the owned extra revisions.
    let extra = Job::RemoveWorker {
        url: url.to_string(),
        expected_revisions: Some(HashMap::from([("extra-id".to_string(), Some(7))])),
        asker: WorkerJobAsker::Api,
    };
    let merged_mixed = Job::merge_removals(kept_job, extra).expect("mixed removals merge");
    let Job::RemoveWorkerWithPins {
        pins: mixed_pins,
        extra_revisions: Some(mixed_extra),
        ..
    } = merged_mixed
    else {
        panic!("mixed merge must defer snapshot materialization in RemoveWorkerWithPins");
    };
    assert_eq!(mixed_pins.len(), 1);
    assert!(mixed_pins[0].ptr_eq(&expected_snapshot));
    assert_eq!(mixed_extra.len(), 1);
    assert_eq!(mixed_extra.get("extra-id"), Some(&Some(7)));

    release_step.notify_one();
}

#[tokio::test]
async fn a_displaced_post_cannot_advance_or_release_a_winners_accepted_reservation() {
    use std::time::Instant;

    use openai_protocol::worker::WorkerUpdateRequest;
    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::tests::{arm_create_worker_hold, CreateWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::{WorkerUpdateWorkflowData, WorkerWorkflowData},
            RegisterWorkersStep,
        },
    };

    let context = create_test_app_context();
    let url = "http://displaced-post-preserves-winner:8000";
    let b_started = Arc::new(Notify::new());
    let allow_b_finish = Arc::new(Notify::new());

    let step_b_started = Arc::clone(&b_started);
    let step_allow_b = Arc::clone(&allow_b_finish);
    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let started = Arc::clone(&step_b_started);
        let allow = Arc::clone(&step_allow_b);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&run.data.config.url)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        run.data.actual_workers = Some(vec![worker]);
        Box::pin(async move {
            started.notify_one();
            allow.notified().await;
            Ok(StepResult::Success)
        })
    });
    let update_step = FunctionStep::new(|_run: &mut WorkflowContext<WorkerUpdateWorkflowData>| {
        Box::pin(async move { Ok(StepResult::Success) })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test winner reservation")
                .add_step(
                    StepDefinition::new("build", "Build", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build"]),
                ),
        )
        .unwrap();
    engines
        .worker_update
        .register_workflow(
            WorkflowDefinition::new("worker_update", "test delayed patch").add_step(
                StepDefinition::new("noop_patch", "Noop patch", Arc::new(update_step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let hold = arm_create_worker_hold(url, CreateWorkerHoldPoint::AfterClaimBeforeReserve);
    let post_a_ctx = Arc::clone(&context);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned create_worker task before returning"
    )]
    let post_a = tokio::spawn(async move {
        post_a_ctx
            .worker_service
            .create_worker(WorkerSpec::new(url))
            .await
    });
    hold.reached.notified().await;

    // A delayed PATCH displaces A's claim and clears the key, allowing POST B to claim, reserve X,
    // and receive 202 before B publishes its worker.
    queue
        .submit(Job::UpdateWorker {
            url: url.to_string(),
            update: Box::new(WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: None,
                api_key: None,
                health: None,
            }),
            asker: WorkerJobAsker::Api,
        })
        .await
        .expect("delayed PATCH submits");
    let deadline = Instant::now() + Duration::from_secs(10);
    while queue.get_status(url).is_some() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let post_b = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("POST B claims idle URL and receives 202");
    let b_reservation = context
        .worker_registry
        .get_reservation_by_url(url)
        .expect("POST B holds reservation X");
    assert_eq!(b_reservation.id(), &post_b.worker_id);
    b_started.notified().await;

    // Resume displaced POST A: it must not advance or release B's reservation X.
    hold.release.notify_one();
    assert!(
        post_a.await.unwrap().is_err(),
        "displaced POST A must be rejected before returning 202"
    );
    assert_eq!(
        context.worker_registry.get_reservation_by_url(url),
        Some(b_reservation),
        "displaced POST A must not advance or unbind winner B's reservation"
    );

    allow_b_finish.notify_one();
    let deadline = Instant::now() + Duration::from_secs(10);
    while (context.worker_registry.get_by_url(url).is_none() || queue.get_status(url).is_some())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        context.worker_registry.get(&post_b.worker_id).is_some(),
        "winner B must register under its accepted Location ID instead of a fresh UUID"
    );
    assert!(
        context
            .worker_service
            .get_worker(post_b.worker_id.as_str())
            .is_ok(),
        "winner B's accepted 202 Location must remain readable"
    );
}

#[tokio::test]
async fn cancelling_a_registration_without_published_pins_does_not_remove_a_newer_same_id_worker() {
    use std::{
        sync::atomic::{AtomicUsize, Ordering},
        time::Instant,
    };

    use openai_protocol::worker::WorkerUpdateRequest;
    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::{WorkerUpdateWorkflowData, WorkerWorkflowData},
            RegisterWorkersStep,
        },
    };

    let context = create_test_app_context();
    let url = "http://cancel-empty-pins-vs-newer-b:8000";
    let a_started = Arc::new(Notify::new());
    let allow_a_exit = Arc::new(Notify::new());
    let attempts = Arc::new(AtomicUsize::new(0));

    let step_a_started = Arc::clone(&a_started);
    let step_allow_a = Arc::clone(&allow_a_exit);
    let step_attempts = Arc::clone(&attempts);
    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let attempt = step_attempts.fetch_add(1, Ordering::SeqCst);
        let started = Arc::clone(&step_a_started);
        let allow = Arc::clone(&step_allow_a);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&run.data.config.url)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        run.data.actual_workers = Some(vec![worker]);
        Box::pin(async move {
            if attempt == 0 {
                started.notify_one();
                allow.notified().await;
            }
            Ok(StepResult::Success)
        })
    });
    let update_step = FunctionStep::new(|_run: &mut WorkflowContext<WorkerUpdateWorkflowData>| {
        Box::pin(async move { Ok(StepResult::Success) })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test cancel empty pins vs B")
                .add_step(
                    StepDefinition::new("build", "Build", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build"]),
                ),
        )
        .unwrap();
    engines
        .worker_update
        .register_workflow(
            WorkflowDefinition::new("worker_update", "test displacing patch").add_step(
                StepDefinition::new("noop_patch", "Noop patch", Arc::new(update_step))
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
            ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let post_a = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("POST A admitted");
    let shared_id = post_a.worker_id;
    a_started.notified().await;

    let hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::BeforeCancelledRemoval);
    let delete_ctx = Arc::clone(&context);
    let delete_id = shared_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    hold.reached.notified().await;

    // A delayed PATCH displaces A before A releases its reservation, allowing B to adopt shared_id
    // at a newer generation and publish a live worker under shared_id.
    queue
        .submit(Job::UpdateWorker {
            url: url.to_string(),
            update: Box::new(WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: None,
                api_key: None,
                health: None,
            }),
            asker: WorkerJobAsker::Api,
        })
        .await
        .expect("delayed PATCH submits");
    let deadline = Instant::now() + Duration::from_secs(10);
    while queue.get_status(url).is_some() && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let post_b = context
        .worker_service
        .create_worker(WorkerSpec::new(url))
        .await
        .expect("POST B adopts shared_id at a newer generation");
    assert_eq!(post_b.worker_id, shared_id);
    let deadline = Instant::now() + Duration::from_secs(10);
    while (context.worker_registry.get(&shared_id).is_none() || queue.get_status(url).is_some())
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    allow_a_exit.notify_one();

    // Resume DELETE: it cancelled A (which published zero pins) and must not remove B's worker.
    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("DELETE exits cleanly after supersession");
    assert!(
        queue
            .get_status(url)
            .is_none_or(|status| status.job_type != "RemoveWorker"),
        "DELETE after cancelling A with empty pins must not queue RemoveWorker against newer same-ID worker B: {:?}",
        queue.get_status(url)
    );
    assert!(
        context.worker_registry.get(&shared_id).is_some(),
        "newer same-ID worker B must survive a DELETE that cancelled A with empty pins"
    );
}

#[tokio::test]
async fn a_stale_delete_does_not_cancel_an_independent_discovery_create_only_binding_surviving_reservation(
) {
    use std::time::Instant;

    use smg_worker::{
        jobs::WorkerJobs,
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepResult, WorkflowContext,
        WorkflowDefinition,
    };

    use crate::{
        admin::worker_service::tests::{arm_delete_worker_hold, DeleteWorkerHoldPoint},
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://discovery-create-only-vs-stale-delete:8000";
    let disc_started = Arc::new(Notify::new());
    let allow_disc = Arc::new(Notify::new());

    let step_started = Arc::clone(&disc_started);
    let step_allow = Arc::clone(&allow_disc);
    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let started = Arc::clone(&step_started);
        let allow = Arc::clone(&step_allow);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&run.data.config.url)
                .model(ModelCard::new("m"))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        );
        run.data.actual_workers = Some(vec![worker]);
        Box::pin(async move {
            started.notify_one();
            allow.notified().await;
            Ok(StepResult::Success)
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test discovery CreateOnly")
                .add_step(
                    StepDefinition::new("build", "Build", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            max_concurrent_jobs: 4,
            ..JobQueueConfig::default()
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    // Surviving base reservation left after a DP group's ranks disappeared.
    let surviving = context.worker_registry.reserve_for_url(url);

    let hold = arm_delete_worker_hold(url, DeleteWorkerHoldPoint::AfterInitialCapture);
    let delete_ctx = Arc::clone(&context);
    let delete_id = surviving.id().as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    hold.reached.notified().await;

    // Independent InferencePool discovery submits CreateOnly without advancing the reservation.
    assert_eq!(
        queue
            .add_worker_with_pool_tls_digest(
                WorkerSpec::new(url),
                WorkerRegistrationMode::CreateOnly,
                WorkerJobAsker::Discovery,
                None,
            )
            .await,
        Ok(true)
    );
    disc_started.notified().await;

    hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("stale DELETE exits cleanly");
    allow_disc.notify_one();

    let deadline = Instant::now() + Duration::from_secs(10);
    while queue
        .get_status(url)
        .is_some_and(|s| matches!(s.status.as_str(), "pending" | "processing"))
        && Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    assert!(
        queue.get_status(url).is_none(),
        "stale DELETE must not cancel an independent discovery CreateOnly registration: {:?}",
        queue.get_status(url)
    );
    assert!(
        context.worker_registry.get_by_url(url).is_some(),
        "independent discovery CreateOnly worker must register uncancelled"
    );
}

#[tokio::test]
async fn clearing_cancel_mark_on_released_rollback_does_not_resurrect_deleted_failure() {
    use std::{
        future::Future,
        task::{Context, Waker},
    };

    use smg_worker::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::single_attempt,
    };
    use tokio::sync::Notify;
    use wfaas::{
        FailureAction, FunctionStep, StepDefinition, StepId, StepResult, WorkflowContext,
        WorkflowDefinition, WorkflowError,
    };

    use crate::{
        admin::worker_service::WorkerServiceError,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{data::WorkerWorkflowData, RegisterWorkersStep},
    };

    let context = create_test_app_context();
    let url = "http://clear-mark-on-released-rollback:8000";
    let registered = Arc::new(Notify::new());
    let allow_fail = Arc::new(Notify::new());

    let build_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let zero_drain = HealthCheckConfig {
            drain_settle_secs: 0,
            ..HealthCheckConfig::default()
        };
        let ranks: Vec<Arc<dyn Worker>> = (0..2)
            .map(|rank| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&run.data.config.url)
                        .model(ModelCard::new("m"))
                        .dp_config(rank, 2)
                        .health_config(zero_drain.clone())
                        .status(WorkerStatus::Ready)
                        .build(),
                )
            })
            .collect();
        run.data.actual_workers = Some(ranks);
        Box::pin(async move { Ok(StepResult::Success) })
    });
    let step_registered = Arc::clone(&registered);
    let step_allow_fail = Arc::clone(&allow_fail);
    let fail_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        let registered = Arc::clone(&step_registered);
        let allow_fail = Arc::clone(&step_allow_fail);
        Box::pin(async move {
            registered.notify_one();
            allow_fail.notified().await;
            Err(WorkflowError::StepFailed {
                step_id: StepId::new("fail_after_register"),
                message: "original dp failure".to_string(),
            })
        })
    });

    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "test rollback cancel mark race")
                .add_step(
                    StepDefinition::new("build_ranks", "Build DP ranks", Arc::new(build_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register DP ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&["build_ranks"]),
                )
                .add_step(
                    StepDefinition::new("fail_after_register", "Fail", Arc::new(fail_step))
                        .with_retry(single_attempt())
                        .with_failure_action(FailureAction::FailWorkflow)
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();

    let queue = JobQueue::new(
        JobQueueConfig {
            queue_capacity: 1,
            max_concurrent_jobs: 4,
        },
        Arc::downgrade(&context),
    );
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let first_res = context.worker_registry.reserve_for_url(url);
    let first_id = first_res.id().clone();
    let first_queue = Arc::clone(&queue);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned job handle before returning"
    )]
    let first_task = tokio::spawn(async move {
        first_queue
            .submit_and_wait(
                Job::AddWorker {
                    config: Box::new(WorkerSpec::new(url)),
                    registration_mode: WorkerRegistrationMode::CreateOnly,
                    asker: WorkerJobAsker::Api,
                    expected_pool_tls_digest: None,
                },
                Duration::from_secs(60),
            )
            .await
    });
    registered.notified().await;

    // Remove DP ranks and clear status_map[url], then park a same-ID retry waiting for capacity.
    for rank in 0..2 {
        let id = context
            .worker_registry
            .get_id_by_url(&format!("{url}@{rank}"))
            .expect("rank exists");
        context.worker_registry.remove(&id);
    }
    QueueTest::state(&queue).status_map.remove(url);

    let held = QueueTest::reserve_slot(&queue)
        .await
        .expect("hold sole channel slot");
    let retry_ctx = Arc::clone(&context);
    let mut retry_fut = Box::pin(async move {
        retry_ctx
            .worker_service
            .create_worker(WorkerSpec::new(url))
            .await
    });
    let mut cx = Context::from_waker(Waker::noop());
    assert!(retry_fut.as_mut().poll(&mut cx).is_pending());

    // Finish original POST: it hits Superseded and stores its failure provisionally.
    allow_fail.notify_one();
    assert!(matches!(
        first_task.await.unwrap(),
        Err(JobOutcomeError::Failed(_))
    ));

    // Interleave rollback (sampling pre_marked=false) with DELETE marking and hitting Released
    // while claim_token is still active in status_map[url].
    let (before_hold, before_release) = arm_sync_hold(&RELEASE_UNSUBMITTED_BEFORE_HOLDS, url);
    let (after_hold, after_release) = arm_sync_hold(&RELEASE_UNSUBMITTED_AFTER_HOLDS, url);
    let cancel_hold = place_cancel_scan_hold(url);

    let drop_task = tokio::task::spawn_blocking(move || drop(retry_fut));
    before_hold.reached.notified().await;

    let delete_ctx = Arc::clone(&context);
    let delete_id = first_id.as_str().to_string();
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned delete task before returning"
    )]
    let delete_task =
        tokio::spawn(async move { delete_ctx.worker_service.delete_worker(&delete_id).await });
    cancel_hold.reached.notified().await;

    // Let rollback restore provisional failure and unbind reservation, stopping before retire_mark.
    before_release.send(()).unwrap();
    after_hold.reached.notified().await;

    // Let DELETE observe current_claim=Some(claim_token), current_reservation=None (Released).
    cancel_hold.release.notify_one();
    delete_task
        .await
        .unwrap()
        .expect("DELETE acknowledges cancellation on Released");

    // Let rollback finish record_claimed_status and retire_mark.
    after_release.send(()).unwrap();
    drop_task.await.unwrap();
    drop(held);

    assert!(
        matches!(
            context.worker_service.get_worker(first_id.as_str()),
            Err(WorkerServiceError::NotFound { .. })
        ),
        "DELETE returning Cancelled on Released must not resurrect the deleted registration's failure: {:?}",
        context
            .worker_service
            .get_worker(first_id.as_str())
            .map(|r| r.0.job_status)
    );
}

#[tokio::test]
async fn overlapping_deletes_with_different_snapshots_merge_in_o1_without_copying() {
    use smg_worker::{
        jobs::queue::QueueJob,
        model_card::ModelCard,
        worker::{HealthCheckConfig, WorkerStatus},
        workflow::{
            find_workers_by_url, single_attempt, FindWorkersToRemoveStep,
            RemoveFromWorkerRegistryStep, FIND_WORKERS_TO_REMOVE_STEP,
        },
    };
    use wfaas::{FailureAction, StepDefinition, WorkflowDefinition};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let context = create_test_app_context();
    let engines = WorkflowEngines::new(&context.router_config);
    engines
        .worker_removal
        .register_workflow(
            WorkflowDefinition::new("worker_removal", "test deferred snapshot merge")
                .add_step(
                    StepDefinition::new(
                        FIND_WORKERS_TO_REMOVE_STEP,
                        "Find Workers to Remove",
                        Arc::new(FindWorkersToRemoveStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow),
                )
                .add_step(
                    StepDefinition::new(
                        "remove_from_worker_registry",
                        "Remove From Worker Registry",
                        Arc::new(RemoveFromWorkerRegistryStep),
                    )
                    .with_retry(single_attempt())
                    .with_failure_action(FailureAction::FailWorkflow)
                    .depends_on(&[FIND_WORKERS_TO_REMOVE_STEP]),
                ),
        )
        .unwrap();
    context.workflow_engines.set(engines).unwrap();
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    context.worker_job_queue.set(Arc::clone(&queue)).unwrap();

    let url = "http://dp-merge-snapshots-o1:8000";
    let make_rank = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new("m"))
                .dp_config(rank, 3)
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..HealthCheckConfig::default()
                })
                .status(WorkerStatus::Ready)
                .build(),
        )
    };
    let r0 = context.worker_registry.register(make_rank(0)).unwrap();
    let r1 = context.worker_registry.register(make_rank(1)).unwrap();
    let r2 = context.worker_registry.register(make_rank(2)).unwrap();

    let make_add = || Job::AddWorker {
        config: Box::new(WorkerSpec::new(url)),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    };
    let c1 = queue.claim_token_if_idle(&make_add()).unwrap();
    queue.record_published_workers(c1, [r0.clone(), r1.clone()]);
    let snap1 = queue.published_pins_for_claim(c1);

    QueueTest::state(&queue).status_map.remove(url);
    let c2 = queue.claim_token_if_idle(&make_add()).unwrap();
    queue.record_published_workers(c2, [r2.clone()]);
    let snap2 = queue.published_pins_for_claim(c2);
    assert!(!snap1.ptr_eq(&snap2));

    let j1 = Job::RemoveWorkerWithPins {
        url: url.to_string(),
        pins: vec![snap1.clone()],
        extra_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let j2 = Job::RemoveWorkerWithPins {
        url: url.to_string(),
        pins: vec![snap2.clone()],
        extra_revisions: None,
        asker: WorkerJobAsker::Api,
    };
    let merged = Job::merge_removals(j1, j2).expect("different snapshots merge");
    let Job::RemoveWorkerWithPins {
        pins: merged_pins,
        extra_revisions,
        ..
    } = &merged
    else {
        panic!(
            "merging two different RemovalPinSnapshot removals must defer materialization instead of copying rank maps: {merged:?}"
        );
    };
    assert_eq!(merged_pins.len(), 2);
    assert!(merged_pins[0].ptr_eq(&snap1) && merged_pins[1].ptr_eq(&snap2));
    assert!(extra_revisions.is_none());

    // Executing the merged job materializes pins off the request path and removes all three ranks.
    let marks = DashSet::new();
    execute_job(&merged, &context, &marks, None)
        .await
        .expect("merged snapshot removal executes");
    assert!(find_workers_by_url(&context.worker_registry, url).is_empty());
}
