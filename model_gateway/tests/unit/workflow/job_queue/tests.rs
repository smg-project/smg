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
use tokio::sync::{mpsc, oneshot, watch, Notify};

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

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Cancel {
        Delete,
        Workflow,
        None,
    }
    for (url, cancel, expected) in [
        ("http://cancelled:8000", Cancel::Delete, WorkerJobAsker::Api),
        (
            "http://failed:8000",
            Cancel::None,
            WorkerJobAsker::Discovery,
        ),
        (
            "http://timed-out:8000",
            Cancel::Workflow,
            WorkerJobAsker::Discovery,
        ),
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
            asker: expected.clone(),
            expected_pool_tls_digest: None,
        };
        let marks = DashSet::new();
        let finish_write = async {
            tokio::time::timeout(Duration::from_secs(5), reached.notified())
                .await
                .unwrap();
            match cancel {
                Cancel::Delete => {
                    context
                        .worker_service
                        .delete_worker(id.as_str())
                        .await
                        .unwrap();
                }
                Cancel::Workflow => {
                    let states = engine.state_store().list_all().await.unwrap();
                    let active = states
                        .into_iter()
                        .find(|s| s.context.data.config.url == url)
                        .expect("workflow state");
                    engine.cancel_workflow(active.instance_id).await.unwrap();
                }
                Cancel::None => {}
            }
            release.notify_one();
        };
        let (result, ()) =
            tokio::join!(execute_job(&job, &context, &marks, Some(&id)), finish_write,);
        let failure = result.unwrap_err();
        assert!(failure.contains("leave through a"), "{failure}");
        let mut cleanup = next_job();
        if cancel == Cancel::Delete {
            // The DELETE's own removal is the first; the job's cleanup waits behind it.
            let queue = context.worker_job_queue.get().unwrap();
            let kept = QueueTest::state(queue).kept.get(url).unwrap();
            cleanup = kept.removals.front().unwrap().clone();
        }
        assert!(
            matches!(
                &cleanup,
                Job::RemoveWorker { asker, expected_revisions: Some(_), .. } if *asker == expected
            ),
            "{url}: {cleanup:?}"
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
    let mut urls: Vec<String> = find_workers_by_url(&context.worker_registry, base)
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
async fn a_delete_of_a_released_id_ends_no_registration_at_its_address() {
    use smg_worker::test_support::RefusedAddress;

    use crate::app_context::testing::live_app_context;
    let refused = RefusedAddress::reserve();
    let url = format!("http://127.0.0.1:{}", refused.port());
    let context = live_app_context();
    let registry = &context.worker_registry;
    // The id of a `POST` that is gone, and the fresh id of the `POST` whose registration runs.
    let released = registry.reserve_id_for_url(&url);
    registry.release_reservation_if_id(&url, &released);
    let standing = registry.reserve_id_for_url(&url);
    assert_ne!(standing, released);

    let job = add_worker(&url, WorkerRegistrationMode::CreateOnly);
    let marks = DashSet::new();
    let released_then_standing = async {
        tokio::time::timeout(Duration::from_secs(30), async {
            while registrations_running(&context).await < 1 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the registration runs within the bound");
        let ended = cancel_registration_states(&context, &url, &released).await;
        assert_eq!(ended, Ok(None), "the released id names no address");
        assert_eq!(
            registrations_running(&context).await,
            1,
            "the registration of the standing id still runs"
        );
        let ended = cancel_registration_states(&context, &url, &standing).await;
        assert_eq!(ended, Ok(Some(1)), "the standing id ends its own");
    };
    let (result, ()) = tokio::join!(
        execute_job(&job, &context, &marks, None),
        released_then_standing,
    );
    assert!(result.is_err(), "the cancelled registration fails");
}

/// Registers a posted two-rank group at `base` and queues an InferencePool `CreateOnly` pass over
/// it.
async fn pool_registration_over_a_group(context: &AppContext, base: &str) -> WorkerId {
    let id = context.worker_registry.reserve_id_for_url(base);
    register_two_ranks(context, base);
    let queue = context.worker_job_queue.get().expect("the queue");
    let (spec, mode) = (WorkerSpec::new(base), WorkerRegistrationMode::CreateOnly);
    let pool = queue.add_worker(spec, mode, WorkerJobAsker::Discovery);
    assert_eq!(pool.await, Ok(true), "the pool's registration is queued");
    id
}

#[tokio::test]
async fn a_pool_registration_that_fails_over_a_group_leaves_the_group_its_id() {
    use http::StatusCode;
    use serde_json::json;

    use crate::app_context::testing::live_app_context;
    let info = || (StatusCode::OK, json!({ "dp_size": 2 }));
    let (base, _) = engine_whose_server_info_turns(info(), info()).await;
    let context = live_app_context();
    let id = pool_registration_over_a_group(&context, &base).await;
    wait_for_the_jobs_at(&context, &base).await;
    let queue = context.worker_job_queue.get().expect("the queue");
    let status = queue.get_status(&base).expect("the pool's failed status");
    assert_eq!(status.status, "failed");
    assert!(
        status
            .message
            .as_deref()
            .is_some_and(|msg| msg.contains("already exists")),
        "{status:?}"
    );
    assert_eq!(
        context.worker_registry.get_url_by_id(&id).as_deref(),
        Some(base.as_str()),
        "the group keeps its id"
    );
    assert!(
        queue.get_status(id.as_str()).is_none(),
        "no failure is kept under the group's id"
    );
    let deleted = context.worker_service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");
    wait_for_the_jobs_at(&context, &base).await;
    assert_eq!(standing_at(&context, &base), Vec::<String>::new());
}

async fn held_engine(server_info: serde_json::Value) -> (String, Arc<Notify>, watch::Sender<bool>) {
    use axum::{routing::get, Json};
    use http::StatusCode;
    use serde_json::json;

    use crate::workflow::steps::local::test_support::{json_router, serve_router};
    let reached = Arc::new(Notify::new());
    let (release_tx, release_rx) = watch::channel(false);
    let hold_server_info = {
        let reached = Arc::clone(&reached);
        move || {
            let reached = Arc::clone(&reached);
            let mut rx = release_rx.clone();
            let server_info = server_info.clone();
            async move {
                reached.notify_one();
                let _ = rx.wait_for(|&go| go).await;
                (StatusCode::OK, Json(server_info))
            }
        }
    };
    let router = json_router(vec![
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
    ])
    .route("/server_info", get(hold_server_info));
    (serve_router(router).await, reached, release_tx)
}

#[tokio::test]
async fn a_delete_of_a_group_during_a_pool_registration_removes_the_group_and_not_that_run() {
    use serde_json::json;

    use crate::app_context::testing::live_app_context;
    let (base, reached, release_tx) = held_engine(json!({ "dp_size": 2 })).await;
    let context = live_app_context();
    let id = pool_registration_over_a_group(&context, &base).await;
    tokio::time::timeout(Duration::from_secs(30), reached.notified())
        .await
        .expect("the pool's registration reaches metadata discovery");
    let deleted = context.worker_service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");
    let still = registrations_running(&context).await;
    assert_eq!(still, 1, "the pool's registration is not cancelled");
    let _ = release_tx.send(true);
    wait_for_the_jobs_at(&context, &base).await;
    assert_eq!(standing_at(&context, &base), Vec::<String>::new());
    assert_eq!(context.worker_registry.get_url_by_id(&id), None);
    let queue = context.worker_job_queue.get().expect("the queue");
    assert!(!QueueTest::state(queue).cancelled_before_start.contains(&id));
}

#[tokio::test]
async fn a_delete_during_discovery_registering_a_plain_worker_under_a_leftover_id_clears_its_mark()
{
    use serde_json::json;
    use smg_worker::registry::event::WorkerEvent;

    use crate::app_context::testing::live_app_context;
    let (base, reached, release_tx) = held_engine(json!({})).await;
    let context = live_app_context();
    let id = context.worker_registry.reserve_id_for_url(&base);
    let queue = context.worker_job_queue.get().expect("the queue");
    let pool = queue.add_worker(
        WorkerSpec::new(&base),
        WorkerRegistrationMode::CreateOnly,
        WorkerJobAsker::Discovery,
    );
    assert_eq!(pool.await, Ok(true), "discovery registration is queued");
    tokio::time::timeout(Duration::from_secs(30), reached.notified())
        .await
        .expect("discovery reaches metadata discovery");
    let deleted = context.worker_service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");
    assert!(
        QueueTest::state(queue).cancelled_before_start.contains(&id),
        "the mark was set while discovery ran"
    );
    let mut events = context.worker_registry.subscribe_events();
    let _ = release_tx.send(true);
    wait_for_the_jobs_at(&context, &base).await;
    let mut seen = Vec::new();
    while let Ok(event) = events.try_recv() {
        match event {
            WorkerEvent::Registered { worker_id, .. } if worker_id == id => {
                seen.push("registered");
            }
            WorkerEvent::Removed { worker_id, .. } if worker_id == id => {
                seen.push("removed");
            }
            _ => {}
        }
    }
    assert_eq!(
        seen,
        ["registered", "removed"],
        "discovery registered the plain worker under the reserved id before removal deleted it"
    );
    assert_eq!(standing_at(&context, &base), Vec::<String>::new());
    assert_eq!(context.worker_registry.get_url_by_id(&id), None);
    assert!(
        !QueueTest::state(queue).cancelled_before_start.contains(&id),
        "removing the plain worker clears the pinned mark"
    );
}

#[tokio::test]
async fn a_delete_whose_mark_the_job_took_ended_the_registration_of_the_released_id() {
    use crate::app_context::testing::live_app_context;
    let url = "http://127.0.0.1:9";
    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue");
    let registry = &context.worker_registry;
    let job = add_worker(url, WorkerRegistrationMode::CreateOnly);

    // The job starts after the `DELETE` set its mark: it takes the mark, ends, releases its id.
    let taken = registry.reserve_id_for_url(url);
    queue.set_cancel_mark(&taken);
    let marks = QueueTest::state(queue).cancelled_before_start;
    let result = execute_job(&job, &context, marks, Some(&taken)).await;
    assert_eq!(
        result.unwrap_err(),
        "Registration cancelled before it started"
    );
    context.failed_with_id(&job, Some(&taken));
    assert_eq!(registry.get_id_by_url_or_reservation(url), None);
    assert_eq!(
        cancel_registration_marked(queue, &context, url, &taken).await,
        Ok(Some(1)),
        "the DELETE whose mark the job took ended that registration"
    );

    let left = registry.reserve_id_for_url(url);
    queue.set_cancel_mark(&left);
    registry.release_reservation_if_id(url, &left);
    assert_eq!(
        cancel_registration_marked(queue, &context, url, &left).await,
        Ok(None),
        "an id released with the mark still set was not ended by this DELETE"
    );
    assert!(!marks.contains(&left), "the mark is taken back");

    // A job that ends in success keeps its id, and its end takes a mark that was set late.
    let kept = registry.reserve_id_for_url(url);
    queue.set_cancel_mark(&kept);
    marks.remove(&kept);
    assert_eq!(
        cancel_registration_marked(queue, &context, url, &kept).await,
        Ok(Some(0)),
        "a mark that a successful job's end took ended nothing: the removal goes on"
    );
}

/// The job keeps its failure, gives its id back and ends between the `DELETE`'s first listing and
/// its mark.
#[tokio::test]
async fn a_delete_that_finds_the_id_given_back_leaves_the_failure_kept_under_it() {
    use crate::app_context::testing::live_app_context;
    let url = "http://127.0.0.1:9";
    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue");
    let id = context.worker_registry.reserve_id_for_url(url);
    let failure = JobStatus::failed(Job::REGISTRATION_TYPE, url, "refused".to_string());
    QueueTest::state(queue)
        .status_map
        .insert(id.as_str().to_string(), failure);
    context.worker_registry.release_reservation_if_id(url, &id);
    queue.set_cancel_mark(&id);
    let ended = cancel_registration_marked(queue, &context, url, &id).await;
    assert_eq!(ended, Ok(None), "the `DELETE` is answered `404`");

    let shown = context.worker_service.get_worker(id.as_str()).ok();
    let shown = shown.and_then(|read| read.0.job_status);
    assert_eq!(shown.map(|status| status.status).as_deref(), Some("failed"));
}

#[tokio::test]
async fn a_delete_whose_listing_fails_leaves_the_failure_and_takes_its_mark_back() {
    let no_engines = create_test_app_context();
    let (queue, _) = QueueTest::recording(&no_engines);
    let url = "http://127.0.0.1:9";
    let id = WorkerId::new();
    let failure = JobStatus::failed(Job::REGISTRATION_TYPE, url, "refused".to_string());
    let state = QueueTest::state(&queue);
    state.status_map.insert(id.as_str().to_string(), failure);
    queue.set_cancel_mark(&id);
    let ended = cancel_registration_marked(&queue, &no_engines, url, &id).await;
    assert!(ended.is_err(), "{ended:?}");
    assert!(queue.get_status(id.as_str()).is_some(), "the failure stays");
    assert!(
        state.cancelled_before_start.is_empty(),
        "the mark is taken back"
    );
}

#[tokio::test]
async fn a_delete_ends_nothing_for_a_released_id_and_marks_the_job_of_its_own() {
    use crate::app_context::testing::live_app_context;
    let url = "http://127.0.0.1:9";
    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue");
    let registry = &context.worker_registry;
    let released = registry.reserve_id_for_url(url);
    registry.release_reservation_if_id(url, &released);
    let standing = registry.reserve_id_for_url(url);
    assert_eq!(
        cancel_registration(queue, url, &released).await,
        Ok(None),
        "with nothing in flight, the first listing answers on its own"
    );
    assert_eq!(
        cancel_registration(queue, url, &standing).await,
        Ok(Some(0)),
        "the standing id with nothing in flight ends nothing: the removal goes on"
    );
    QueueTest::hold_url_for_tests(queue, url, Job::REGISTRATION_TYPE);

    let marks = QueueTest::state(queue).cancelled_before_start;
    assert_eq!(cancel_registration(queue, url, &released).await, Ok(None));
    assert!(marks.is_empty(), "no mark is left");

    assert_eq!(
        cancel_registration(queue, url, &standing).await,
        Ok(Some(1)),
        "the mark left for a job that is still to start counts as one ended"
    );
    assert!(marks.contains(&standing));
    let job = add_worker(url, WorkerRegistrationMode::CreateOnly);
    let result = execute_job(&job, &context, marks, Some(&standing)).await;
    assert_eq!(
        result.unwrap_err(),
        "Registration cancelled before it started"
    );
    assert!(marks.is_empty(), "the job took the mark");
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
    let first_id = context.worker_registry.reserve_id_for_url(&first);
    let second_id = context.worker_registry.reserve_id_for_url(&second);
    let marks = DashSet::new();
    let cancel_one_then_the_other = async {
        tokio::time::timeout(Duration::from_secs(30), async {
            while registrations_running(&context).await < 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("two registrations running within the bound");
        let ended = cancel_registration_states(&context, &first, &first_id).await;
        assert_eq!(ended, Ok(Some(1)), "the first address ends its own");
        assert_eq!(
            registrations_running(&context).await,
            1,
            "the second, apart by its userinfo alone, still runs"
        );
        let ended = cancel_registration_states(&context, &second, &second_id).await;
        assert_eq!(ended, Ok(Some(1)), "the second address ends its own");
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
    let entries = || HashMap::from([("worker-id".to_string(), Some(1u64))]);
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
    let one = |id: &str, revision: u64| HashMap::from([(id.to_string(), Some(revision))]);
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
async fn a_rebuilt_rank_leaves_with_its_cancelled_or_failed_group_registration() {
    use smg_worker::workflow::{
        single_attempt, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep,
    };
    use tokio::sync::Notify;
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{
        app_context::testing::live_app_context,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{RegisterWorkersStep, WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    for (case, cancel, rebuild_before_entries) in [
        ("cancelled, rank 0 rebuilt before removal", true, false),
        ("failed, rank 0 rebuilt before removal", false, false),
        ("cancelled, both ranks rebuilt before entries", true, true),
        ("failed, both ranks rebuilt before entries", false, true),
    ] {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = "http://10.0.0.23:8000";
        let make_rank = |rank| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("http://10.0.0.23:8000")
                    .dp_config(rank, 2)
                    .build(),
            )
        };

        let registered = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let prepare_step =
            FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
                run.data.actual_workers = Some(vec![make_rank(0), make_rank(1)]);
                Box::pin(async { Ok(StepResult::Success) })
            });
        let wait_step = {
            let registered = Arc::clone(&registered);
            let release = Arc::clone(&release);
            FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
                let registered = Arc::clone(&registered);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    registered.notify_one();
                    release.notified().await;
                    Ok(StepResult::Failure)
                })
            })
        };
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Register ranks then pause")
                    .add_step(
                        StepDefinition::new(
                            "prepare_workers",
                            "Prepare ranks",
                            Arc::new(prepare_step),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register ranks",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "after_register",
                            "Pause after register",
                            Arc::new(wait_step),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["register_workers"]),
                    ),
            )
            .unwrap();

        let attempted = Arc::new(AtomicBool::new(false));
        let replaced_ok = Arc::new(AtomicBool::new(false));
        if !rebuild_before_entries {
            let rebuild_step = {
                let registry = Arc::clone(registry);
                let attempted = Arc::clone(&attempted);
                let replaced_ok = Arc::clone(&replaced_ok);
                FunctionStep::new(
                    move |_run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                        if !attempted.swap(true, Ordering::Relaxed) {
                            let rank0 = format!("{base}@0");
                            if let Some(r0) = registry.get_id_by_url(&rank0) {
                                if registry.replace_claiming_local(&r0, make_rank(0), 0) {
                                    replaced_ok.store(true, Ordering::Relaxed);
                                }
                            }
                        }
                        Box::pin(async { Ok(StepResult::Success) })
                    },
                )
            };
            engines
                .worker_removal
                .register_workflow(
                    WorkflowDefinition::new("worker_removal", "Rebuild rank 0 before removal")
                        .add_step(
                            StepDefinition::new(
                                "rebuild_rank",
                                "Rebuild rank 0",
                                Arc::new(rebuild_step),
                            )
                            .with_retry(single_attempt()),
                        )
                        .add_step(
                            StepDefinition::new(
                                "find_workers_to_remove",
                                "Find workers to remove",
                                Arc::new(FindWorkersToRemoveStep),
                            )
                            .with_retry(single_attempt())
                            .depends_on(&["rebuild_rank"]),
                        )
                        .add_step(
                            StepDefinition::new(
                                "remove_from_worker_registry",
                                "Remove workers from registry",
                                Arc::new(RemoveFromWorkerRegistryStep),
                            )
                            .with_retry(single_attempt())
                            .depends_on(&["find_workers_to_remove"]),
                        ),
                )
                .unwrap();
        }

        let post = add_worker(base, WorkerRegistrationMode::CreateOnly);
        assert!(queue.claim_if_idle(&post), "{case}");
        let id = registry.reserve_id_for_url(base);
        queue.submit_claimed(post).await.expect("POST submitted");
        tokio::time::timeout(Duration::from_secs(30), registered.notified())
            .await
            .expect("ranks are registered");
        if rebuild_before_entries {
            for rank in 0..2 {
                let rank_url = format!("{base}@{rank}");
                let rank_id = registry.get_id_by_url(&rank_url).expect("rank stands");
                assert!(
                    registry.replace_claiming_local(&rank_id, make_rank(rank), 0),
                    "{case}: rank {rank} rebuilds to revision 1"
                );
            }
        }
        if cancel {
            let deleted = context.worker_service.delete_worker(id.as_str()).await;
            assert!(deleted.is_ok(), "{case}: {deleted:?}");
        }
        release.notify_one();
        wait_for_the_jobs_at(&context, base).await;
        if !rebuild_before_entries {
            assert!(
                replaced_ok.load(Ordering::Relaxed),
                "{case}: rank 0 rebuilt to revision 1"
            );
        }
        assert_eq!(
            standing_at(&context, base),
            Vec::<String>::new(),
            "{case}: rebuilt rank stays behind"
        );
        assert_eq!(
            registry.get_url_by_id(&id),
            None,
            "{case}: group id is given back"
        );
        let kept_status = queue.get_status(id.as_str()).map(|s| s.status);
        assert_eq!(
            kept_status.as_deref(),
            (!cancel).then_some("failed"),
            "{case}: status under group id"
        );
    }
}

#[tokio::test]
async fn a_partial_group_registration_removes_only_its_acquired_rank_and_keeps_failure_visible() {
    use smg_worker::workflow::{
        single_attempt, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep,
    };
    use tokio::sync::Notify;
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{
        admin::worker_service::WorkerServiceError,
        app_context::testing::live_app_context,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            steps::shared::registration_hold, RegisterWorkersStep, WorkerRemovalWorkflowData,
            WorkerWorkflowData,
        },
    };

    for cancel in [true, false] {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = "http://10.0.0.24:8000";
        let make_rank = |rank| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("http://10.0.0.24:8000")
                    .dp_config(rank, 2)
                    .build(),
            )
        };

        // Two-rank batch: another owner (e.g. mesh import) claims rank 1 right after rank 0 lands
        // inside write_batch, so RegisterWorkersStep fails mid-batch on rank 1.
        let prepare_step =
            FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
                run.data.actual_workers = Some(vec![make_rank(0), make_rank(1)]);
                Box::pin(async { Ok(StepResult::Success) })
            });
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Two-rank partial batch failure")
                    .add_step(
                        StepDefinition::new(
                            "prepare_workers",
                            "Prepare two ranks",
                            Arc::new(prepare_step),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register two ranks",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    ),
            )
            .unwrap();

        let removal_started = Arc::new(Notify::new());
        let removal_release = Arc::new(Notify::new());
        let paused_once = Arc::new(AtomicBool::new(false));
        let pause_removal = {
            let removal_started = Arc::clone(&removal_started);
            let removal_release = Arc::clone(&removal_release);
            let paused_once = Arc::clone(&paused_once);
            FunctionStep::new(
                move |_run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                    let removal_started = Arc::clone(&removal_started);
                    let removal_release = Arc::clone(&removal_release);
                    let paused_once = Arc::clone(&paused_once);
                    Box::pin(async move {
                        if !paused_once.swap(true, Ordering::Relaxed) {
                            removal_started.notify_one();
                            removal_release.notified().await;
                        }
                        Ok(StepResult::Success)
                    })
                },
            )
        };
        engines
            .worker_removal
            .register_workflow(
                WorkflowDefinition::new("worker_removal", "Pause during cleanup removal")
                    .add_step(
                        StepDefinition::new(
                            "pause_removal",
                            "Pause removal",
                            Arc::new(pause_removal),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "find_workers_to_remove",
                            "Find workers to remove",
                            Arc::new(FindWorkersToRemoveStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["pause_removal"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "remove_from_worker_registry",
                            "Remove workers from registry",
                            Arc::new(RemoveFromWorkerRegistryStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["find_workers_to_remove"]),
                    ),
            )
            .unwrap();

        let hold = cancel.then(|| registration_hold::place(&format!("{base}@0")));
        let foreign_claimed = Arc::new(AtomicBool::new(false));
        {
            let registry = Arc::clone(registry);
            let foreign_claimed = Arc::clone(&foreign_claimed);
            registration_hold::on_after_register(&format!("{base}@0"), move || {
                registry
                    .register(make_rank(1))
                    .expect("foreign owner claims rank 1 after precheck");
                foreign_claimed.store(true, Ordering::Relaxed);
            });
        }

        let post = add_worker(base, WorkerRegistrationMode::CreateOnly);
        assert!(queue.claim_if_idle(&post), "cancel={cancel}");
        let id = registry.reserve_id_for_url(base);
        queue.submit_claimed(post).await.expect("POST submitted");
        if let Some(hold) = hold {
            tokio::time::timeout(Duration::from_secs(30), hold.reached.notified())
                .await
                .expect("registration reaches hold before write_batch");
            let deleted = context.worker_service.delete_worker(id.as_str()).await;
            assert!(deleted.is_ok(), "{deleted:?}");
            hold.release.notify_one();
        }
        tokio::time::timeout(Duration::from_secs(30), removal_started.notified())
            .await
            .expect("cleanup removal starts after partial batch failure");
        assert!(
            foreign_claimed.load(Ordering::Relaxed),
            "cancel={cancel}: foreign owner claimed rank 1 during write_batch"
        );

        // While cleanup removal is in flight, GET /workers/{id} still reports the failed POST
        // (and 404 when cancelled by DELETE), never RemoveWorker processing.
        let shown = context.worker_service.get_worker(id.as_str());
        if cancel {
            let err = shown.err();
            assert!(
                matches!(err, Some(WorkerServiceError::NotFound { .. })),
                "cancelled registration answers 404 during cleanup: {err:?}"
            );
        } else {
            let status = shown
                .expect("GET reports failed registration during cleanup")
                .0
                .job_status
                .expect("failed status under id");
            assert_eq!(status.job_type, Job::REGISTRATION_TYPE);
            assert_eq!(status.status, "failed");
        }

        // Rebuild acquired rank 0 before FindWorkersToRemoveStep: it still leaves, rank 1 stays.
        let r0 = registry.get_id_by_url(&format!("{base}@0")).unwrap();
        let r1_foreign = registry.get_id_by_url(&format!("{base}@1")).unwrap();
        assert!(registry.replace_claiming_local(&r0, make_rank(0), 0));

        removal_release.notify_one();
        wait_for_the_jobs_at(&context, base).await;
        assert_eq!(
            standing_at(&context, base),
            vec![format!("{base}@1")],
            "cancel={cancel}: unowned rank 1 stays while rebuilt acquired rank 0 leaves"
        );
        assert!(registry.get(&r1_foreign).is_some());
        assert_eq!(registry.get_url_by_id(&id), None);
    }
}

#[tokio::test]
async fn a_discovery_create_only_cleanup_keeps_revision_guards_across_a_reclaim_retry() {
    use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};
    use smg_worker::workflow::{
        single_attempt, DrainWorkersStep, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep,
    };
    use tokio::sync::Notify;
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{
        app_context::testing::live_app_context,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{RegisterWorkersStep, WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue");
    let registry = &context.worker_registry;
    let engines = workflow_engines(&context).expect("the engines");
    let base = "http://10.0.0.25:8000";
    let make_rank = |rank| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("http://10.0.0.25:8000")
                .dp_config(rank, 2)
                .status(WorkerStatus::Ready)
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..Default::default()
                })
                .build(),
        )
    };

    let prepare_step = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        run.data.actual_workers = Some(vec![make_rank(0), make_rank(1)]);
        Box::pin(async { Ok(StepResult::Success) })
    });
    let fail_step = FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
        Box::pin(async { Ok(StepResult::Failure) })
    });
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "Discovery registers then fails")
                .add_step(
                    StepDefinition::new(
                        "prepare_workers",
                        "Prepare two ranks",
                        Arc::new(prepare_step),
                    )
                    .with_retry(single_attempt()),
                )
                .add_step(
                    StepDefinition::new(
                        "register_workers",
                        "Register two ranks",
                        Arc::new(RegisterWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .depends_on(&["prepare_workers"]),
                )
                .add_step(
                    StepDefinition::new("fail_after", "Fail after register", Arc::new(fail_step))
                        .with_retry(single_attempt())
                        .depends_on(&["register_workers"]),
                ),
        )
        .unwrap();

    let drained = Arc::new(Notify::new());
    let release_remove = Arc::new(Notify::new());
    let pause_after_drain = {
        let drained = Arc::clone(&drained);
        let release_remove = Arc::clone(&release_remove);
        FunctionStep::new(
            move |_run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                let drained = Arc::clone(&drained);
                let release_remove = Arc::clone(&release_remove);
                Box::pin(async move {
                    drained.notify_one();
                    release_remove.notified().await;
                    Ok(StepResult::Success)
                })
            },
        )
    };
    engines
        .worker_removal
        .register_workflow(
            WorkflowDefinition::new("worker_removal", "Pause between drain and remove")
                .add_step(
                    StepDefinition::new(
                        "find_workers_to_remove",
                        "Find workers to remove",
                        Arc::new(FindWorkersToRemoveStep),
                    )
                    .with_retry(single_attempt()),
                )
                .add_step(
                    StepDefinition::new(
                        "drain_workers",
                        "Drain workers",
                        Arc::new(DrainWorkersStep),
                    )
                    .with_retry(single_attempt())
                    .depends_on(&["find_workers_to_remove"]),
                )
                .add_step(
                    StepDefinition::new(
                        "pause_after_drain",
                        "Pause before removal",
                        Arc::new(pause_after_drain),
                    )
                    .with_retry(single_attempt())
                    .depends_on(&["drain_workers"]),
                )
                .add_step(
                    StepDefinition::new(
                        "remove_from_worker_registry",
                        "Remove workers from registry",
                        Arc::new(RemoveFromWorkerRegistryStep),
                    )
                    .with_retry(single_attempt())
                    .depends_on(&["pause_after_drain"]),
                ),
        )
        .unwrap();

    let discovery = queue.add_worker(
        WorkerSpec::new(base),
        WorkerRegistrationMode::CreateOnly,
        WorkerJobAsker::Discovery,
    );
    assert_eq!(discovery.await, Ok(true));
    tokio::time::timeout(Duration::from_secs(30), drained.notified())
        .await
        .expect("cleanup removal drained both discovery ranks");

    // Simulate a discovery reclaim retry upserting rank 0 under the same id and lifting the drain.
    let r0 = registry.get_id_by_url(&format!("{base}@0")).unwrap();
    assert_eq!(registry.get(&r0).unwrap().status(), WorkerStatus::Draining);
    let retried_id = registry.register_or_replace_clearing_drain(make_rank(0));
    assert_eq!(retried_id, r0);
    assert_eq!(registry.get(&r0).unwrap().status(), WorkerStatus::Pending);
    registry.transition_status(&r0, WorkerStatus::Ready);
    assert_eq!(registry.get(&r0).unwrap().status(), WorkerStatus::Ready);

    release_remove.notify_one();
    wait_for_the_jobs_at(&context, base).await;
    assert_eq!(
        standing_at(&context, base),
        vec![format!("{base}@0")],
        "discovery cleanup preserves revision guards so the Ready retry stays"
    );
    let kept = registry.get(&r0).expect("retried rank 0 still stands");
    assert_eq!(kept.status(), WorkerStatus::Ready);
    assert_eq!(kept.revision(), 1);
}

#[tokio::test]
async fn a_discovery_create_only_rollback_removes_priority_patched_dp_ranks() {
    use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};
    use smg_service_discovery::{
        DISCOVERY_ID_LABEL, DISCOVERY_PROVIDER_LABEL, DISCOVERY_SPEC_HASH_LABEL,
    };
    use smg_worker::workflow::{
        single_attempt, DrainWorkersStep, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep,
    };
    use tokio::sync::Notify;
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{
        app_context::testing::live_app_context,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{RegisterWorkersStep, WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PatchAt {
        BeforeFailureRank0,
        BeforeFailureBoth,
        BeforeFind,
        BetweenDrainAndRemovePending,
    }

    let cases = [
        (
            "priority PATCH on rank 0 before failure",
            PatchAt::BeforeFailureRank0,
            WorkerStatus::Ready,
        ),
        (
            "priority PATCH on both ranks before failure",
            PatchAt::BeforeFailureBoth,
            WorkerStatus::Ready,
        ),
        (
            "priority PATCH on rank 0 before find",
            PatchAt::BeforeFind,
            WorkerStatus::Ready,
        ),
        (
            "priority PATCH on pending rank 0 between drain and remove",
            PatchAt::BetweenDrainAndRemovePending,
            WorkerStatus::Pending,
        ),
    ];

    for (case, patch_at, initial_status) in cases {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = "http://10.0.0.26:8000";
        let make_rank = move |rank| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(base)
                    .dp_config(rank, 2)
                    .status(initial_status)
                    .labels(HashMap::from([
                        (
                            DISCOVERY_PROVIDER_LABEL.to_string(),
                            "inference_pool".to_string(),
                        ),
                        (DISCOVERY_ID_LABEL.to_string(), "pool/ep-1".to_string()),
                        (DISCOVERY_SPEC_HASH_LABEL.to_string(), "hash-1".to_string()),
                    ]))
                    .health_config(HealthCheckConfig {
                        drain_settle_secs: 0,
                        ..Default::default()
                    })
                    .build(),
            )
        };
        let priority_patch = || WorkerUpdateRequest {
            priority: Some(10),
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        };

        let paused = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let prepare_step =
            FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
                run.data.actual_workers = Some(vec![make_rank(0), make_rank(1)]);
                Box::pin(async { Ok(StepResult::Success) })
            });
        let pause_in_register = matches!(
            patch_at,
            PatchAt::BeforeFailureRank0 | PatchAt::BeforeFailureBoth
        );
        let fail_step = {
            let paused = Arc::clone(&paused);
            let release = Arc::clone(&release);
            FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
                let paused = Arc::clone(&paused);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    if pause_in_register {
                        paused.notify_one();
                        release.notified().await;
                    }
                    Ok(StepResult::Failure)
                })
            })
        };
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Discovery registers then fails")
                    .add_step(
                        StepDefinition::new(
                            "prepare_workers",
                            "Prepare two ranks",
                            Arc::new(prepare_step),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register two ranks",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "fail_after",
                            "Fail after register",
                            Arc::new(fail_step),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["register_workers"]),
                    ),
            )
            .unwrap();

        if !pause_in_register {
            let pause_step = {
                let paused = Arc::clone(&paused);
                let release = Arc::clone(&release);
                FunctionStep::new(
                    move |_run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                        let paused = Arc::clone(&paused);
                        let release = Arc::clone(&release);
                        Box::pin(async move {
                            paused.notify_one();
                            release.notified().await;
                            Ok(StepResult::Success)
                        })
                    },
                )
            };
            let def = if patch_at == PatchAt::BeforeFind {
                WorkflowDefinition::new("worker_removal", "Pause before find")
                    .add_step(
                        StepDefinition::new("pause_before_find", "Pause", Arc::new(pause_step))
                            .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "find_workers_to_remove",
                            "Find workers",
                            Arc::new(FindWorkersToRemoveStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["pause_before_find"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "drain_workers",
                            "Drain workers",
                            Arc::new(DrainWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["find_workers_to_remove"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "remove_from_worker_registry",
                            "Remove workers",
                            Arc::new(RemoveFromWorkerRegistryStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["drain_workers"]),
                    )
            } else {
                WorkflowDefinition::new("worker_removal", "Pause between drain and remove")
                    .add_step(
                        StepDefinition::new(
                            "find_workers_to_remove",
                            "Find workers",
                            Arc::new(FindWorkersToRemoveStep),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "drain_workers",
                            "Drain workers",
                            Arc::new(DrainWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["find_workers_to_remove"]),
                    )
                    .add_step(
                        StepDefinition::new("pause_after_drain", "Pause", Arc::new(pause_step))
                            .with_retry(single_attempt())
                            .depends_on(&["drain_workers"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "remove_from_worker_registry",
                            "Remove workers",
                            Arc::new(RemoveFromWorkerRegistryStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["pause_after_drain"]),
                    )
            };
            engines.worker_removal.register_workflow(def).unwrap();
        }

        let discovery = queue.add_worker(
            WorkerSpec::new(base),
            WorkerRegistrationMode::CreateOnly,
            WorkerJobAsker::Discovery,
        );
        assert_eq!(discovery.await, Ok(true), "{case}");
        tokio::time::timeout(Duration::from_secs(30), paused.notified())
            .await
            .expect("workflow reaches patch window");

        let ranks_to_patch: &[usize] = if patch_at == PatchAt::BeforeFailureBoth {
            &[0, 1]
        } else {
            &[0]
        };
        for &rank in ranks_to_patch {
            let rank_url = format!("{base}@{rank}");
            let rank_id = registry.get_id_by_url(&rank_url).expect("rank stands");
            context
                .worker_service
                .update_worker(rank_id.as_str(), priority_patch())
                .await
                .unwrap_or_else(|e| panic!("{case}: priority PATCH rank {rank}: {e:?}"));
            wait_for_the_jobs_at(&context, &rank_url).await;
            let patched = registry.get(&rank_id).expect("patched rank stands");
            assert_eq!(patched.revision(), 1, "{case}: rank {rank} revision bumped");
            assert_eq!(
                patched.priority(),
                10,
                "{case}: rank {rank} priority updated"
            );
        }

        release.notify_one();
        wait_for_the_jobs_at(&context, base).await;
        assert_eq!(
            standing_at(&context, base),
            Vec::<String>::new(),
            "{case}: rollback must leave no orphan rank behind"
        );
    }
}

#[tokio::test]
async fn a_discovery_create_only_rollback_keeps_replacements_and_completed_registrations() {
    use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};
    use smg_service_discovery::{
        DISCOVERY_ID_LABEL, DISCOVERY_PROVIDER_LABEL, DISCOVERY_SPEC_HASH_LABEL,
    };
    use smg_worker::workflow::{
        single_attempt, DrainWorkersStep, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep,
    };
    use tokio::sync::Notify;
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{
        app_context::testing::live_app_context,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{RegisterWorkersStep, WorkerRemovalWorkflowData, WorkerWorkflowData},
    };

    let make_rank = |base: &str, rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base)
                .dp_config(rank, 2)
                .status(WorkerStatus::Ready)
                .labels(HashMap::from([
                    (
                        DISCOVERY_PROVIDER_LABEL.to_string(),
                        "inference_pool".to_string(),
                    ),
                    (DISCOVERY_ID_LABEL.to_string(), "pool/ep-2".to_string()),
                    (DISCOVERY_SPEC_HASH_LABEL.to_string(), "hash-2".to_string()),
                ]))
                .health_config(HealthCheckConfig {
                    drain_settle_secs: 0,
                    ..Default::default()
                })
                .build(),
        )
    };
    let priority_patch = || WorkerUpdateRequest {
        priority: Some(10),
        cost: None,
        labels: None,
        api_key: None,
        health: None,
    };

    // 1. Fresh unrelated worker at rank 0 stays while priority-patched sibling rank 1 leaves.
    {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = "http://10.0.0.27:8000";
        let prepare = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            run.data.actual_workers = Some(vec![make_rank(base, 0), make_rank(base, 1)]);
            Box::pin(async { Ok(StepResult::Success) })
        });
        let fail = FunctionStep::new(|_run: &mut WorkflowContext<WorkerWorkflowData>| {
            Box::pin(async { Ok(StepResult::Failure) })
        });
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Discovery registers then fails")
                    .add_step(
                        StepDefinition::new("prepare_workers", "Prepare", Arc::new(prepare))
                            .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    )
                    .add_step(
                        StepDefinition::new("fail_after", "Fail", Arc::new(fail))
                            .with_retry(single_attempt())
                            .depends_on(&["register_workers"]),
                    ),
            )
            .unwrap();
        let paused = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let pause = {
            let paused = Arc::clone(&paused);
            let release = Arc::clone(&release);
            FunctionStep::new(
                move |_run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                    let paused = Arc::clone(&paused);
                    let release = Arc::clone(&release);
                    Box::pin(async move {
                        paused.notify_one();
                        release.notified().await;
                        Ok(StepResult::Success)
                    })
                },
            )
        };
        engines
            .worker_removal
            .register_workflow(
                WorkflowDefinition::new("worker_removal", "Pause before find")
                    .add_step(
                        StepDefinition::new("pause_before_find", "Pause", Arc::new(pause))
                            .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "find_workers_to_remove",
                            "Find",
                            Arc::new(FindWorkersToRemoveStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["pause_before_find"]),
                    )
                    .add_step(
                        StepDefinition::new("drain_workers", "Drain", Arc::new(DrainWorkersStep))
                            .with_retry(single_attempt())
                            .depends_on(&["find_workers_to_remove"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "remove_from_worker_registry",
                            "Remove",
                            Arc::new(RemoveFromWorkerRegistryStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["drain_workers"]),
                    ),
            )
            .unwrap();

        assert_eq!(
            queue
                .add_worker(
                    WorkerSpec::new(base),
                    WorkerRegistrationMode::CreateOnly,
                    WorkerJobAsker::Discovery,
                )
                .await,
            Ok(true)
        );
        tokio::time::timeout(Duration::from_secs(30), paused.notified())
            .await
            .expect("cleanup removal starts");

        let r0_old = registry.get_id_by_url(&format!("{base}@0")).unwrap();
        let r1_own = registry.get_id_by_url(&format!("{base}@1")).unwrap();
        assert!(registry.remove(&r0_old).is_some());
        let r0_fresh = registry.register(make_rank(base, 0)).unwrap();
        assert_ne!(r0_fresh, r0_old);
        context
            .worker_service
            .update_worker(r1_own.as_str(), priority_patch())
            .await
            .unwrap();
        wait_for_the_jobs_at(&context, &format!("{base}@1")).await;
        assert_eq!(
            registry.get(&r1_own).expect("own rank 1 stands").revision(),
            1,
            "the PATCH must land, or the old revision pin alone would remove rank 1"
        );

        release.notify_one();
        wait_for_the_jobs_at(&context, base).await;
        assert_eq!(
            standing_at(&context, base),
            vec![format!("{base}@0")],
            "unrelated replacement rank 0 stays while patched own rank 1 leaves"
        );
        assert_eq!(registry.get_id_by_url(&format!("{base}@0")), Some(r0_fresh));
    }

    // 2. Reclaimed rank 0 followed by priority PATCH stays while rank 1 leaves.
    {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = "http://10.0.0.28:8000";
        let prepare = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            run.data.actual_workers = Some(vec![make_rank(base, 0), make_rank(base, 1)]);
            Box::pin(async { Ok(StepResult::Success) })
        });
        let fail = FunctionStep::new(|_run: &mut WorkflowContext<WorkerWorkflowData>| {
            Box::pin(async { Ok(StepResult::Failure) })
        });
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Discovery registers then fails")
                    .add_step(
                        StepDefinition::new("prepare_workers", "Prepare", Arc::new(prepare))
                            .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    )
                    .add_step(
                        StepDefinition::new("fail_after", "Fail", Arc::new(fail))
                            .with_retry(single_attempt())
                            .depends_on(&["register_workers"]),
                    ),
            )
            .unwrap();
        let drained = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let pause = {
            let drained = Arc::clone(&drained);
            let release = Arc::clone(&release);
            FunctionStep::new(
                move |_run: &mut WorkflowContext<WorkerRemovalWorkflowData>| {
                    let drained = Arc::clone(&drained);
                    let release = Arc::clone(&release);
                    Box::pin(async move {
                        drained.notify_one();
                        release.notified().await;
                        Ok(StepResult::Success)
                    })
                },
            )
        };
        engines
            .worker_removal
            .register_workflow(
                WorkflowDefinition::new("worker_removal", "Pause between drain and remove")
                    .add_step(
                        StepDefinition::new(
                            "find_workers_to_remove",
                            "Find",
                            Arc::new(FindWorkersToRemoveStep),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new("drain_workers", "Drain", Arc::new(DrainWorkersStep))
                            .with_retry(single_attempt())
                            .depends_on(&["find_workers_to_remove"]),
                    )
                    .add_step(
                        StepDefinition::new("pause_after_drain", "Pause", Arc::new(pause))
                            .with_retry(single_attempt())
                            .depends_on(&["drain_workers"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "remove_from_worker_registry",
                            "Remove",
                            Arc::new(RemoveFromWorkerRegistryStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["pause_after_drain"]),
                    ),
            )
            .unwrap();

        assert_eq!(
            queue
                .add_worker(
                    WorkerSpec::new(base),
                    WorkerRegistrationMode::CreateOnly,
                    WorkerJobAsker::Discovery,
                )
                .await,
            Ok(true)
        );
        tokio::time::timeout(Duration::from_secs(30), drained.notified())
            .await
            .expect("cleanup drained ranks");

        let r0 = registry.get_id_by_url(&format!("{base}@0")).unwrap();
        assert_eq!(
            registry.register_or_replace_clearing_drain(make_rank(base, 0)),
            r0
        );
        registry.transition_status(&r0, WorkerStatus::Ready);
        context
            .worker_service
            .update_worker(r0.as_str(), priority_patch())
            .await
            .unwrap();
        wait_for_the_jobs_at(&context, &format!("{base}@0")).await;

        release.notify_one();
        wait_for_the_jobs_at(&context, base).await;
        assert_eq!(standing_at(&context, base), vec![format!("{base}@0")]);
        let kept = registry
            .get(&r0)
            .expect("reclaimed and patched rank 0 stays");
        assert_eq!(kept.status(), WorkerStatus::Ready);
        assert_eq!(kept.priority(), 10);
        assert_eq!(kept.revision(), 2);
    }

    // 3. Completed healthy registration is not rolled back even after a priority PATCH.
    {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = "http://10.0.0.29:8000";
        let paused = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let prepare = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            run.data.actual_workers = Some(vec![make_rank(base, 0), make_rank(base, 1)]);
            Box::pin(async { Ok(StepResult::Success) })
        });
        let finish = {
            let paused = Arc::clone(&paused);
            let release = Arc::clone(&release);
            FunctionStep::new(move |_run: &mut WorkflowContext<WorkerWorkflowData>| {
                let paused = Arc::clone(&paused);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    paused.notify_one();
                    release.notified().await;
                    Ok(StepResult::Success)
                })
            })
        };
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Discovery registers and completes")
                    .add_step(
                        StepDefinition::new("prepare_workers", "Prepare", Arc::new(prepare))
                            .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    )
                    .add_step(
                        StepDefinition::new("complete_after", "Complete", Arc::new(finish))
                            .with_retry(single_attempt())
                            .depends_on(&["register_workers"]),
                    ),
            )
            .unwrap();

        assert_eq!(
            queue
                .add_worker(
                    WorkerSpec::new(base),
                    WorkerRegistrationMode::CreateOnly,
                    WorkerJobAsker::Discovery,
                )
                .await,
            Ok(true)
        );
        tokio::time::timeout(Duration::from_secs(30), paused.notified())
            .await
            .expect("registration registered ranks");

        let r0 = registry.get_id_by_url(&format!("{base}@0")).unwrap();
        context
            .worker_service
            .update_worker(r0.as_str(), priority_patch())
            .await
            .unwrap();
        wait_for_the_jobs_at(&context, &format!("{base}@0")).await;

        release.notify_one();
        wait_for_the_jobs_at(&context, base).await;
        assert_eq!(
            standing_at(&context, base),
            vec![format!("{base}@0"), format!("{base}@1")],
            "completed registration stays standing"
        );
        assert_eq!(registry.get(&r0).unwrap().priority(), 10);
    }
}

#[tokio::test(start_paused = true)]
async fn a_discovery_rollback_with_nonzero_settle_prevents_patch_promotion_of_pending_rank() {
    use openai_protocol::worker::{HealthCheckConfig, HealthCheckUpdate, WorkerStatus};
    use smg_service_discovery::{
        DISCOVERY_ID_LABEL, DISCOVERY_PROVIDER_LABEL, DISCOVERY_SPEC_HASH_LABEL,
    };
    use smg_worker::{
        registry::event::WorkerEvent,
        workflow::{
            single_attempt, DrainWorkersStep, FindWorkersToRemoveStep, RemoveFromWorkerRegistryStep,
        },
    };
    use wfaas::{FunctionStep, StepDefinition, StepResult, WorkflowContext, WorkflowDefinition};

    use crate::{
        app_context::testing::live_app_context,
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{RegisterWorkersStep, WorkerWorkflowData},
    };

    for (octet, initial_status) in [
        (30u8, WorkerStatus::Pending),
        (31u8, WorkerStatus::NotReady),
        (32u8, WorkerStatus::Failed),
    ] {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue");
        let registry = &context.worker_registry;
        let engines = workflow_engines(&context).expect("the engines");
        let base = format!("http://10.0.0.{octet}:8000");
        let make_rank = {
            let base = base.clone();
            move |rank, status| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(&base)
                        .dp_config(rank, 2)
                        .status(status)
                        .labels(HashMap::from([
                            (
                                DISCOVERY_PROVIDER_LABEL.to_string(),
                                "inference_pool".to_string(),
                            ),
                            (DISCOVERY_ID_LABEL.to_string(), "pool/ep-settle".to_string()),
                            (DISCOVERY_SPEC_HASH_LABEL.to_string(), "hash-1".to_string()),
                        ]))
                        .health_config(HealthCheckConfig {
                            drain_settle_secs: 30,
                            ..Default::default()
                        })
                        .build(),
                )
            }
        };

        let prepare = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
            run.data.actual_workers = Some(vec![
                make_rank(0, WorkerStatus::Ready),
                make_rank(1, initial_status),
            ]);
            Box::pin(async { Ok(StepResult::Success) })
        });
        let fail = FunctionStep::new(|_run: &mut WorkflowContext<WorkerWorkflowData>| {
            Box::pin(async { Ok(StepResult::Failure) })
        });
        engines
            .worker_registration
            .register_workflow(
                WorkflowDefinition::new("worker_registration", "Discovery registers then fails")
                    .add_step(
                        StepDefinition::new("prepare_workers", "Prepare", Arc::new(prepare))
                            .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new(
                            "register_workers",
                            "Register",
                            Arc::new(RegisterWorkersStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["prepare_workers"]),
                    )
                    .add_step(
                        StepDefinition::new("fail_after", "Fail", Arc::new(fail))
                            .with_retry(single_attempt())
                            .depends_on(&["register_workers"]),
                    ),
            )
            .unwrap();
        engines
            .worker_removal
            .register_workflow(
                WorkflowDefinition::new("worker_removal", "Drain with settle then remove")
                    .add_step(
                        StepDefinition::new(
                            "find_workers_to_remove",
                            "Find",
                            Arc::new(FindWorkersToRemoveStep),
                        )
                        .with_retry(single_attempt()),
                    )
                    .add_step(
                        StepDefinition::new("drain_workers", "Drain", Arc::new(DrainWorkersStep))
                            .with_retry(single_attempt())
                            .depends_on(&["find_workers_to_remove"]),
                    )
                    .add_step(
                        StepDefinition::new(
                            "remove_from_worker_registry",
                            "Remove",
                            Arc::new(RemoveFromWorkerRegistryStep),
                        )
                        .with_retry(single_attempt())
                        .depends_on(&["drain_workers"]),
                    ),
            )
            .unwrap();

        let mut events = registry.subscribe_events();
        assert_eq!(
            queue
                .add_worker(
                    WorkerSpec::new(base.as_str()),
                    WorkerRegistrationMode::CreateOnly,
                    WorkerJobAsker::Discovery,
                )
                .await,
            Ok(true)
        );

        let r0_url = format!("{base}@0");
        let r1_url = format!("{base}@1");
        let r1_id = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match events.recv().await {
                    Ok(WorkerEvent::StatusChanged {
                        worker,
                        new_status: WorkerStatus::Draining,
                        ..
                    }) if worker.url() == r0_url => {
                        if let Some(id) = registry.get_id_by_url(&r1_url) {
                            break id;
                        }
                    }
                    Ok(_) => {}
                    Err(e) => panic!("event stream closed before rank 0 drained: {e}"),
                }
            }
        })
        .await
        .expect("rank 0 entered Draining during rollback");

        context
            .worker_service
            .update_worker(
                r1_id.as_str(),
                WorkerUpdateRequest {
                    priority: None,
                    cost: None,
                    labels: None,
                    api_key: None,
                    health: Some(HealthCheckUpdate {
                        disable_health_check: Some(true),
                        ..Default::default()
                    }),
                },
            )
            .await
            .expect("PATCH disable_health_check=true submits while sibling settles");
        wait_for_the_jobs_at(&context, &r1_url).await;

        let patched_r1 = registry
            .get(&r1_id)
            .expect("rank 1 still stands while sibling settles");
        assert_eq!(
            patched_r1.revision(),
            1,
            "{initial_status:?}: PATCH landed on rank 1"
        );
        assert_eq!(
            patched_r1.status(),
            WorkerStatus::Draining,
            "{initial_status:?}: PATCH during settle must not promote rollback target to Ready"
        );
        assert!(
            queue.get_status(&base).is_some(),
            "{initial_status:?}: rollback is still parked in sibling settle window"
        );

        tokio::time::advance(Duration::from_secs(30)).await;
        wait_for_the_jobs_at(&context, &base).await;
        assert_eq!(
            standing_at(&context, &base),
            Vec::<String>::new(),
            "{initial_status:?}: both ranks removed after settle"
        );
    }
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

/// Sends a `POST` for an engine of two ranks and stops when its run has ended and its job has not
/// read that yet. The run is refused when a startup registers the ranks first. The paused clock
/// moves a millisecond at a time, and only when nothing else runs; `None` when the job read the end
/// within the same millisecond.
async fn a_post_whose_run_has_ended(
    context: &Arc<AppContext>,
    base: &str,
    startup_first: bool,
) -> Option<(WorkerId, WorkflowStatus)> {
    use crate::workflow::steps::shared::registration_hold;

    let hold = registration_hold::place(&format!("{base}@0"));
    let posted = context
        .worker_service
        .create_worker(WorkerSpec::new(base))
        .await;
    let id = posted.expect("the POST is accepted").worker_id;
    tokio::time::timeout(Duration::from_secs(30), hold.reached.notified())
        .await
        .expect("the run reaches its registry step");
    if startup_first {
        let startup = add_worker(base, WorkerRegistrationMode::Upsert);
        let registered = execute_job(&startup, context, &DashSet::new(), None).await;
        registered.expect("the startup registers its ranks");
    }
    tokio::time::pause();
    hold.release.notify_one();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let engine = &workflow_engines(context)
        .expect("the engines")
        .worker_registration;
    while queue.has_registration_in_flight(base) {
        let states = engine.state_store().list_all().await.expect("the states");
        let ended = states.iter().find(|state| {
            matches!(
                state.status,
                WorkflowStatus::Completed | WorkflowStatus::Failed
            )
        });
        if let Some(state) = ended {
            return Some((id, state.status));
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    None
}

/// The base URL of [`a_post_whose_run_has_ended`], from as many tries as it takes to stop in time.
async fn a_group_whose_job_has_not_read_its_runs_end(
    context: &Arc<AppContext>,
    startup_first: bool,
) -> (String, WorkerId, WorkflowStatus) {
    use http::StatusCode;
    use serde_json::json;

    for _ in 0..5 {
        let info = || (StatusCode::OK, json!({ "dp_size": 2 }));
        let (base, _) = engine_whose_server_info_turns(info(), info()).await;
        if let Some((id, status)) = a_post_whose_run_has_ended(context, &base, startup_first).await
        {
            return (base, id, status);
        }
        tokio::time::resume();
    }
    panic!("no try stopped before the job's read");
}

async fn wait_for_the_jobs_at(context: &AppContext, base: &str) {
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let in_flight = |status: JobStatus| matches!(status.status.as_str(), "pending" | "processing");
    let ended = async {
        while queue.has_registration_in_flight(base)
            || QueueTest::kept_for(queue, base)
            || queue.get_status(base).is_some_and(in_flight)
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(60), ended)
        .await
        .expect("the jobs end");
}

#[tokio::test]
async fn a_delete_of_a_queued_post_whose_entry_another_job_took_leaves_no_rank() {
    use http::StatusCode;
    use serde_json::json;

    use crate::app_context::testing::live_app_context;

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let info = || (StatusCode::OK, json!({ "dp_size": 2 }));
    let (base, _) = engine_whose_server_info_turns(info(), info()).await;

    // No permit: the POST has its queue slot and no run yet when the DELETE comes.
    let state = QueueTest::state(queue);
    let permits = u32::try_from(state.concurrency_limit.available_permits()).unwrap();
    let parked = state.concurrency_limit.acquire_many(permits).await.unwrap();
    let service = &context.worker_service;
    let posted = service.create_worker(WorkerSpec::new(base.as_str())).await;
    let id = posted.expect("the POST is accepted").worker_id;
    state.status_map.remove(&base);
    let deleted = service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");
    drop(parked);

    wait_for_the_jobs_at(&context, &base).await;
    assert_eq!(standing_at(&context, &base), Vec::<String>::new());
    assert_eq!(context.worker_registry.get_url_by_id(&id), None);
}

#[tokio::test]
async fn a_delete_of_a_queued_plain_worker_post_whose_entry_another_job_took_still_removes_it() {
    use http::StatusCode;
    use serde_json::json;
    use smg_worker::registry::event::WorkerEvent;

    use crate::app_context::testing::live_app_context;

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let info = || (StatusCode::OK, json!({}));
    let (base, _) = engine_whose_server_info_turns(info(), info()).await;

    let state = QueueTest::state(queue);
    let permits = u32::try_from(state.concurrency_limit.available_permits()).unwrap();
    let parked = state.concurrency_limit.acquire_many(permits).await.unwrap();
    let service = &context.worker_service;
    let posted = service.create_worker(WorkerSpec::new(base.as_str())).await;
    let id = posted.expect("the POST is accepted").worker_id;
    state.status_map.remove(&base);
    let deleted = service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");

    let mut events = context.worker_registry.subscribe_events();
    drop(parked);

    wait_for_the_jobs_at(&context, &base).await;
    let mut seen = Vec::new();
    while let Ok(event) = events.try_recv() {
        match event {
            WorkerEvent::Registered { worker_id, .. } if worker_id == id => {
                seen.push("registered");
            }
            WorkerEvent::Removed { worker_id, .. } if worker_id == id => {
                seen.push("removed");
            }
            _ => {}
        }
    }
    assert_eq!(
        seen,
        ["registered", "removed"],
        "the in-flight POST registered the plain worker and the kept DELETE removed it"
    );
    assert_eq!(standing_at(&context, &base), Vec::<String>::new());
    assert_eq!(context.worker_registry.get_url_by_id(&id), None);
}

#[tokio::test]
async fn a_delete_removes_a_worker_whose_post_completes_before_cancellation() {
    use std::sync::atomic::Ordering;

    use http::StatusCode;
    use serde_json::json;
    use smg_worker::registry::{RemoteWorkerState, WorkerOrigin};

    use crate::{
        app_context::testing::live_app_context, routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::steps::shared::registration_hold,
    };

    enum Starter {
        ApiPost,
        Discovery(WorkerRegistrationMode),
    }
    enum MidDeleteAction {
        None,
        AdoptMesh,
        AdoptLocalDirect,
        AdoptLocalViaDiscovery,
        RemoveAndReimportMesh,
    }

    for (case, starter, info_body, hold_suffix, action) in [
        (
            "single worker",
            Starter::ApiPost,
            json!({}),
            "",
            MidDeleteAction::None,
        ),
        (
            "discovery create-only single worker",
            Starter::Discovery(WorkerRegistrationMode::CreateOnly),
            json!({}),
            "",
            MidDeleteAction::None,
        ),
        (
            "discovery upsert single worker",
            Starter::Discovery(WorkerRegistrationMode::Upsert),
            json!({}),
            "",
            MidDeleteAction::None,
        ),
        (
            "dp group",
            Starter::ApiPost,
            json!({ "dp_size": 2 }),
            "@0",
            MidDeleteAction::None,
        ),
        (
            "dp group with mesh import adopting reserved id",
            Starter::ApiPost,
            json!({ "dp_size": 2 }),
            "@0",
            MidDeleteAction::AdoptMesh,
        ),
        (
            "dp group with local worker adopting reserved id",
            Starter::ApiPost,
            json!({ "dp_size": 2 }),
            "@0",
            MidDeleteAction::AdoptLocalDirect,
        ),
        (
            "dp group with later discovery adopting reserved id",
            Starter::ApiPost,
            json!({ "dp_size": 2 }),
            "@0",
            MidDeleteAction::AdoptLocalViaDiscovery,
        ),
        (
            "single worker removed and reimported from mesh under same id",
            Starter::ApiPost,
            json!({}),
            "",
            MidDeleteAction::RemoveAndReimportMesh,
        ),
    ] {
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue is set");
        let (base, turned) = engine_whose_server_info_turns(
            (StatusCode::OK, info_body),
            (StatusCode::OK, json!({})),
        )
        .await;

        let post_hold = registration_hold::place(&format!("{base}{hold_suffix}"));
        let service = &context.worker_service;
        let id = match starter {
            Starter::ApiPost => {
                let posted = service.create_worker(WorkerSpec::new(base.as_str())).await;
                posted.expect("the POST is accepted").worker_id
            }
            Starter::Discovery(mode) => {
                let id = context.worker_registry.reserve_id_for_url(&base);
                let queued = queue
                    .add_worker(
                        WorkerSpec::new(base.as_str()),
                        mode,
                        WorkerJobAsker::Discovery,
                    )
                    .await;
                assert_eq!(queued, Ok(true), "{case}: discovery registration is queued");
                id
            }
        };
        tokio::time::timeout(Duration::from_secs(30), post_hold.reached.notified())
            .await
            .expect("the registration reaches its registry step");
        assert!(
            queue.has_registration_in_flight(&base),
            "{case}: registration is in flight before DELETE starts"
        );
        assert!(
            context.worker_registry.get(&id).is_none(),
            "{case}: registration has not published its worker yet"
        );

        let delete_hold = registration_hold::place(&format!("cancel:{}", id.as_str()));
        let complete_registration_mid_delete = async {
            tokio::time::timeout(Duration::from_secs(30), delete_hold.reached.notified())
                .await
                .expect("the DELETE passes its initial worker read before cancellation");
            post_hold.release.notify_one();
            wait_for_the_jobs_at(&context, &base).await;
            assert!(
                !queue.has_registration_in_flight(&base),
                "{case}: registration completed before cancellation ran"
            );
            assert!(
                !standing_at(&context, &base).is_empty(),
                "{case}: registration published its worker(s) before cancellation ran"
            );
            match action {
                MidDeleteAction::None => {}
                MidDeleteAction::AdoptMesh => {
                    context
                        .worker_registry
                        .on_remote_worker_state(&RemoteWorkerState {
                            worker_id: "peer-plain".to_string(),
                            model_id: "m".to_string(),
                            url: base.clone(),
                            health: true,
                            version: 1,
                            spec: Vec::new(),
                        });
                    assert_eq!(
                        context.worker_registry.origin_of(&id),
                        Some(WorkerOrigin::Mesh),
                        "{case}: plain mesh import adopted the DP group's reserved id"
                    );
                }
                MidDeleteAction::AdoptLocalDirect => {
                    let adopted = context
                        .worker_registry
                        .register(Arc::new(BasicWorkerBuilder::new(base.as_str()).build()))
                        .expect("local worker adopts the DP group's reserved id");
                    assert_eq!(adopted, id, "{case}");
                    assert_eq!(
                        context.worker_registry.origin_of(&id),
                        Some(WorkerOrigin::Local),
                        "{case}: plain local worker adopted the DP group's reserved id"
                    );
                }
                MidDeleteAction::AdoptLocalViaDiscovery => {
                    for rank_url in standing_at(&context, &base) {
                        let rank_id = context
                            .worker_registry
                            .get_id_by_url(&rank_url)
                            .expect("rank has an id");
                        assert!(context.worker_registry.remove(&rank_id).is_some());
                    }
                    turned.store(true, Ordering::Relaxed);
                    let queued = queue
                        .add_worker(
                            WorkerSpec::new(base.as_str()),
                            WorkerRegistrationMode::CreateOnly,
                            WorkerJobAsker::Discovery,
                        )
                        .await;
                    assert_eq!(
                        queued,
                        Ok(true),
                        "{case}: later discovery registration is queued"
                    );
                    wait_for_the_jobs_at(&context, &base).await;
                    assert_eq!(
                        context.worker_registry.origin_of(&id),
                        Some(WorkerOrigin::Local),
                        "{case}: later discovery adopted the DP group's reserved id"
                    );
                }
                MidDeleteAction::RemoveAndReimportMesh => {
                    assert!(
                        context.worker_registry.remove(&id).is_some(),
                        "{case}: remove POST's local worker before mesh reimport"
                    );
                    context
                        .worker_registry
                        .on_remote_worker_state(&RemoteWorkerState {
                            worker_id: id.as_str().to_string(),
                            model_id: "m".to_string(),
                            url: base.clone(),
                            health: true,
                            version: 1,
                            spec: Vec::new(),
                        });
                    assert_eq!(
                        context.worker_registry.origin_of(&id),
                        Some(WorkerOrigin::Mesh),
                        "{case}: mesh import re-adopted the same worker id"
                    );
                }
            }
            delete_hold.release.notify_one();
        };
        let (deleted, ()) = tokio::join!(
            service.delete_worker(id.as_str()),
            complete_registration_mid_delete
        );
        assert!(deleted.is_ok(), "{case}: {deleted:?}");

        wait_for_the_jobs_at(&context, &base).await;
        let expected_survivor = match action {
            MidDeleteAction::None => None,
            MidDeleteAction::AdoptMesh | MidDeleteAction::RemoveAndReimportMesh => {
                Some(WorkerOrigin::Mesh)
            }
            MidDeleteAction::AdoptLocalDirect | MidDeleteAction::AdoptLocalViaDiscovery => {
                Some(WorkerOrigin::Local)
            }
        };
        if let Some(origin) = expected_survivor {
            assert_eq!(
                standing_at(&context, &base),
                vec![base.clone()],
                "{case}: DELETE must leave the surviving worker at the base URL"
            );
            assert!(
                context.worker_registry.get(&id).is_some(),
                "{case}: surviving worker under the id must stay alive"
            );
            assert_eq!(
                context.worker_registry.origin_of(&id),
                Some(origin),
                "{case}: surviving worker origin must be preserved"
            );
            assert_eq!(
                context.worker_registry.get_url_by_id(&id).as_deref(),
                Some(base.as_str()),
                "{case}: surviving worker id must stay bound"
            );
        } else {
            assert_eq!(
                standing_at(&context, &base),
                Vec::<String>::new(),
                "{case}: DELETE must remove the worker(s) published by its in-flight registration"
            );
            assert!(
                context.worker_registry.get(&id).is_none(),
                "{case}: worker under the deleted id must be removed"
            );
            assert_eq!(
                context.worker_registry.get_url_by_id(&id),
                None,
                "{case}: deleted id must be unbound"
            );
        }
    }
}

#[tokio::test]
async fn a_delete_keeps_a_later_startup_registration_that_overtakes_an_in_flight_post() {
    use http::StatusCode;
    use serde_json::json;
    use smg_worker::registry::WorkerOrigin;
    use tokio::{sync::Notify, time::timeout};

    use crate::{
        app_context::testing::live_app_context, workflow::steps::shared::registration_hold,
    };

    for startup_before_delete in [false, true] {
        let case = format!("startup_before_delete={startup_before_delete}");
        let context = live_app_context();
        let queue = context.worker_job_queue.get().expect("the queue is set");
        let (base, _turned) = engine_whose_server_info_turns(
            (StatusCode::OK, json!({})),
            (StatusCode::OK, json!({})),
        )
        .await;

        let post_hold = registration_hold::place(&base);
        let service = &context.worker_service;
        let id = service
            .create_worker(WorkerSpec::new(base.as_str()))
            .await
            .expect("the POST is accepted")
            .worker_id;
        timeout(Duration::from_secs(30), post_hold.reached.notified())
            .await
            .expect("the POST reaches its registry step");

        let startup_job = || Job::AddWorker {
            config: Box::new(WorkerSpec::new(base.as_str())),
            registration_mode: WorkerRegistrationMode::Upsert,
            asker: WorkerJobAsker::Startup,
            expected_pool_tls_digest: None,
        };
        let startup_hold = if startup_before_delete {
            let hold = registration_hold::place(&base);
            queue
                .submit(startup_job())
                .await
                .expect("startup upsert is submitted before DELETE");
            timeout(Duration::from_secs(30), hold.reached.notified())
                .await
                .expect("startup upsert reaches its registry step");
            Some(hold)
        } else {
            None
        };
        assert!(
            context.worker_registry.get(&id).is_none(),
            "{case}: neither registration has published a worker yet"
        );

        let delete_hold = registration_hold::place(&format!("cancel:{}", id.as_str()));
        let overtake_mid_delete = async {
            timeout(Duration::from_secs(30), delete_hold.reached.notified())
                .await
                .expect("the DELETE passes its initial worker read before cancellation");
            let startup_registered = Arc::new(Notify::new());
            let notify = Arc::clone(&startup_registered);
            registration_hold::on_after_register(&base, move || notify.notify_one());
            if let Some(hold) = startup_hold {
                hold.release.notify_one();
            } else {
                queue
                    .submit(startup_job())
                    .await
                    .expect("startup upsert is submitted after DELETE began");
            }
            timeout(Duration::from_secs(30), startup_registered.notified())
                .await
                .expect("startup upsert registers under the reserved id");
            post_hold.release.notify_one();
            wait_for_the_jobs_at(&context, &base).await;
            assert!(
                !queue.has_registration_in_flight(&base),
                "{case}: both registrations ended before cancellation ran"
            );
            assert_eq!(
                context.worker_registry.origin_of(&id),
                Some(WorkerOrigin::Local),
                "{case}: startup worker stands under the reserved id"
            );
            delete_hold.release.notify_one();
        };
        let (deleted, ()) = tokio::join!(service.delete_worker(id.as_str()), overtake_mid_delete);
        assert!(deleted.is_ok(), "{case}: {deleted:?}");

        wait_for_the_jobs_at(&context, &base).await;
        if startup_before_delete {
            assert_eq!(
                standing_at(&context, &base),
                Vec::<String>::new(),
                "{case}: DELETE must remove the startup worker that was already active"
            );
            assert!(
                context.worker_registry.get(&id).is_none(),
                "{case}: worker under the deleted id must be removed"
            );
            assert_eq!(
                context.worker_registry.get_url_by_id(&id),
                None,
                "{case}: deleted id must be unbound"
            );
        } else {
            assert_eq!(
                standing_at(&context, &base),
                vec![base.clone()],
                "{case}: DELETE must keep the later startup worker"
            );
            assert!(
                context.worker_registry.get(&id).is_some(),
                "{case}: later startup worker under the id must stay alive"
            );
            assert_eq!(
                context.worker_registry.origin_of(&id),
                Some(WorkerOrigin::Local),
                "{case}: later startup worker origin must stay Local"
            );
            assert_eq!(
                context.worker_registry.get_url_by_id(&id).as_deref(),
                Some(base.as_str()),
                "{case}: later startup worker id must stay bound"
            );
        }
    }
}

#[tokio::test]
async fn a_delete_before_the_job_reads_its_runs_end_removes_the_ranks_of_that_run_alone() {
    use crate::app_context::testing::live_app_context;

    // A startup registered the ranks and the POST's run is refused, or they are the POST's own.
    for (startup_first, end) in [
        (true, WorkflowStatus::Failed),
        (false, WorkflowStatus::Completed),
    ] {
        let context = live_app_context();
        let service = &context.worker_service;
        let (base, id, status) =
            a_group_whose_job_has_not_read_its_runs_end(&context, startup_first).await;
        assert_eq!(status, end);
        let ranks = standing_at(&context, &base);
        assert_eq!(ranks.len(), 2);

        let deleted = service.delete_worker(id.as_str()).await;
        assert!(deleted.is_ok(), "{deleted:?}");
        tokio::time::resume();
        wait_for_the_jobs_at(&context, &base).await;

        let left = if startup_first { ranks } else { Vec::new() };
        assert_eq!(standing_at(&context, &base), left, "the run {end:?}");
        assert_eq!(
            context.worker_registry.get_url_by_id(&id),
            None,
            "the run {end:?}: the id is given back"
        );
        let queue = context.worker_job_queue.get().expect("the queue is set");
        assert!(QueueTest::state(queue).cancelled_before_start.is_empty());
        assert!(
            queue.get_status(id.as_str()).is_none(),
            "no failure is kept"
        );
        assert!(service.get_worker(id.as_str()).is_err(), "the run {end:?}");
        assert!(
            service.delete_worker(id.as_str()).await.is_err(),
            "the run {end:?}: a second DELETE finds no id"
        );
    }
}

/// A rank is rebuilt under its own id by a `PATCH` of that rank or a label refresh, which do not
/// wait behind the group's job.
#[tokio::test]
async fn a_delete_of_a_group_takes_the_ranks_rebuilt_since_its_registration() {
    use crate::{
        app_context::testing::live_app_context, routers::grpc::backend_client::BasicWorkerBuilder,
    };

    for rebuilt in [1, 2] {
        let context = live_app_context();
        let (service, registry) = (&context.worker_service, &context.worker_registry);
        let (base, id, _) = a_group_whose_job_has_not_read_its_runs_end(&context, false).await;
        for rank in 0..rebuilt {
            let worker = BasicWorkerBuilder::new(base.as_str())
                .dp_config(rank, 2)
                .build();
            let rank_id = registry.get_id_by_url(worker.url()).expect("the rank");
            assert!(registry.replace(&rank_id, Arc::new(worker)));
        }
        assert_eq!(standing_at(&context, &base).len(), 2);

        let deleted = service.delete_worker(id.as_str()).await;
        assert!(deleted.is_ok(), "{deleted:?}");
        tokio::time::resume();
        wait_for_the_jobs_at(&context, &base).await;
        assert_eq!(
            (standing_at(&context, &base), registry.get_url_by_id(&id)),
            (Vec::new(), None),
            "{rebuilt} rebuilt"
        );
    }
}

/// Registers two ranks at `base`, as a startup or a peer does, and returns their URLs.
fn register_two_ranks(context: &AppContext, base: &str) -> Vec<String> {
    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new(base).dp_config(rank, 2).build();
        let registered = context.worker_registry.register(Arc::new(worker));
        registered.expect("a rank registers");
    }
    standing_at(context, base)
}

/// The job has read its run's end and its mark for the last time. Its end drops the mark unread.
#[tokio::test]
async fn a_delete_after_the_jobs_last_read_of_its_mark_removes_the_group() {
    use crate::app_context::testing::live_app_context;

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let base = "http://10.0.0.21:8000";
    let id = context.worker_registry.reserve_id_for_url(base);
    register_two_ranks(&context, base);
    QueueTest::hold_url_for_tests(queue, base, Job::REGISTRATION_TYPE);
    let deleted = context.worker_service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");

    let state = QueueTest::state(queue);
    let done = Ok("done".to_string());
    QueueTest::record_job_completion("AddWorker", base, Duration::ZERO, &done, state.status_map);
    let marks = state.cancelled_before_start;
    marks.remove(&id);
    QueueTest::run_kept(base, &context, state.status_map, state.kept, marks).await;
    assert_eq!(standing_at(&context, base), Vec::<String>::new());
    assert_eq!(context.worker_registry.get_url_by_id(&id), None);
}

/// A startup or discovery registers a rank while the removal waits out its drain.
#[tokio::test]
async fn a_groups_id_stays_while_a_rank_stands_after_its_removal() {
    use openai_protocol::worker::{HealthCheckConfig, WorkerStatus};
    use smg_worker::workflow::WorkerRemovalRequest;

    use crate::{
        app_context::testing::live_app_context, routers::grpc::backend_client::BasicWorkerBuilder,
    };

    let context = live_app_context();
    let registry = &context.worker_registry;
    let base = "http://10.0.0.22:8000";
    let id = registry.reserve_id_for_url(base);
    let register = |rank| {
        let worker = BasicWorkerBuilder::new(base)
            .dp_config(rank, 3)
            .status(WorkerStatus::Ready)
            .health_config(HealthCheckConfig {
                drain_settle_secs: 1,
                ..Default::default()
            })
            .build();
        let registered = registry.register(Arc::new(worker));
        registered.expect("a rank registers")
    };
    let first = register(0);
    // What `delete_worker` pins while a registration is in flight.
    let pins = [id.as_str().to_owned(), WorkerRemovalRequest::group_pin(&id)];
    let removal = Job::RemoveWorker {
        url: base.to_string(),
        expected_revisions: Some(pins.into_iter().map(|pin| (pin, None)).collect()),
        asker: WorkerJobAsker::Api,
    };
    let no_marks = DashSet::new();
    let join_the_group = async {
        let draining = || {
            let worker = registry.get(&first);
            worker.is_some_and(|worker| worker.status() == WorkerStatus::Draining)
        };
        while !draining() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        register(1);
    };
    let run = execute_job(&removal, &context, &no_marks, None);
    let both = async { tokio::join!(run, join_the_group) };
    let (removed, ()) = tokio::time::timeout(Duration::from_secs(30), both)
        .await
        .expect("the removal ends");
    removed.expect("the removal succeeds");
    assert_eq!(standing_at(&context, base), [format!("{base}@1")]);
    assert_eq!(registry.get_url_by_id(&id).as_deref(), Some(base));
}

/// A `DELETE` that listed the run as active writes `Cancelled` over its end, which the job has read.
#[tokio::test]
async fn a_delete_that_cancels_a_run_over_its_end_removes_the_group() {
    use crate::app_context::testing::live_app_context;

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let base = "http://127.0.0.1:9";
    let id = context.worker_registry.reserve_id_for_url(base);
    let engine = &workflow_engines(&context)
        .expect("the engines")
        .worker_registration;
    let data = create_worker_workflow_data(
        WorkerSpec::new(base),
        WorkerRegistrationMode::CreateOnly,
        Arc::clone(&context),
        WorkerJobAsker::Api,
    );
    let run = engine.start_workflow(WorkflowId::new("worker_registration"), data);
    run.await.expect("the run starts, and no job waits for it");
    register_two_ranks(&context, base);

    let deleted = context.worker_service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");
    let states = engine.state_store().list_all().await.expect("the states");
    let ends: Vec<_> = states.iter().map(|state| state.status).collect();
    assert_eq!(ends, [WorkflowStatus::Cancelled]);
    wait_for_the_jobs_at(&context, base).await;
    assert_eq!(standing_at(&context, base), Vec::<String>::new());
    assert!(!QueueTest::kept_for(queue, base));
}

/// #14785: a startup registers the URL of a `POST` that is still to start.
#[tokio::test]
async fn a_delete_of_a_post_leaves_the_ranks_of_a_startup_that_still_registers_them() {
    use http::StatusCode;
    use serde_json::json;

    use crate::{
        app_context::testing::live_app_context, workflow::steps::shared::registration_hold,
    };

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let info = || (StatusCode::OK, json!({ "dp_size": 2 }));
    let (base, _) = engine_whose_server_info_turns(info(), info()).await;
    let ranks = register_two_ranks(&context, &base);
    let post = add_worker(&base, WorkerRegistrationMode::CreateOnly);
    assert!(queue.claim_if_idle(&post));
    let id = context.worker_registry.reserve_id_for_url(&base);

    let hold = registration_hold::place(&format!("{base}@0"));
    let startup = add_worker(&base, WorkerRegistrationMode::Upsert);
    let no_marks = DashSet::new();
    let delete = async {
        tokio::time::timeout(Duration::from_secs(30), hold.reached.notified())
            .await
            .expect("the startup reaches its registry step");
        let deleted = context.worker_service.delete_worker(id.as_str()).await;
        assert!(deleted.is_ok(), "{deleted:?}");
        let sent = queue.submit_claimed(post).await;
        sent.expect("the POST has its slot");
        wait_for_the_jobs_at(&context, &base).await;
        let left = standing_at(&context, &base);
        hold.release.notify_one();
        left
    };
    let (started, left) = tokio::join!(execute_job(&startup, &context, &no_marks, None), delete);
    started.expect("the startup registers");
    assert_eq!(left, ranks, "the ranks are the startup's");
    assert_eq!(context.worker_registry.get_url_by_id(&id), None);
    let status = queue.get_status(id.as_str());
    assert!(status.is_none(), "the POST is cancelled: {status:?}");
}

/// The id of an earlier `POST` names the group that a startup or discovery registers there.
#[tokio::test]
async fn a_delete_by_a_groups_id_waits_for_the_registration_that_renews_the_group() {
    use http::StatusCode;
    use serde_json::json;

    use crate::{
        app_context::testing::live_app_context, workflow::steps::shared::registration_hold,
    };

    let context = live_app_context();
    let queue = context.worker_job_queue.get().expect("the queue is set");
    let info = || (StatusCode::OK, json!({ "dp_size": 2 }));
    let (base, _) = engine_whose_server_info_turns(info(), info()).await;
    let id = context.worker_registry.reserve_id_for_url(&base);
    let hold = registration_hold::place(&format!("{base}@0"));
    let startup = add_worker(&base, WorkerRegistrationMode::Upsert);
    queue.submit(startup).await.expect("the startup is queued");
    tokio::time::timeout(Duration::from_secs(30), hold.reached.notified())
        .await
        .expect("the startup reaches its registry step");

    let deleted = context.worker_service.delete_worker(id.as_str()).await;
    assert!(deleted.is_ok(), "{deleted:?}");
    hold.release.notify_one();
    wait_for_the_jobs_at(&context, &base).await;
    assert_eq!(standing_at(&context, &base), Vec::<String>::new());
    let marks = QueueTest::state(queue).cancelled_before_start;
    assert!(marks.is_empty(), "an upsert reads no mark");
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
