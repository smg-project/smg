use std::{sync::Arc, time::Duration};

use http::StatusCode;
use openai_protocol::worker::{RuntimeType, WorkerSpec};
use smg_worker::jobs::WorkerJobAsker;
use tokio::time::{self, Instant};
use wfaas::{StepExecutor, WorkflowContext, WorkflowError};

use super::{
    assert_cleanup_available, classic_context, registration, replace_by_id, worker_at,
    RegisterWorkersStep, WRITES,
};
use crate::{
    app_context::{testing::app_context_placed_by, AppContext},
    config::RouterConfig,
    policies::PolicyRegistry,
    routers::common::snapshot::WorkerRegistry,
    workflow::{
        job_queue::JobOutcomeError,
        steps::{
            local::test_support::serve_json_routes, shared::registration_hold,
            REGISTRATION_COMMIT_TIMEOUT,
        },
        Job, JobQueue, JobQueueConfig, WorkerRegistrationMode, WorkflowEngines,
    },
};

#[tokio::test(start_paused = true)]
async fn registration_reserves_exactly_five_seconds_for_commit() {
    let url = "http://commit:8080";
    let cutoff = Duration::from_secs(5);
    for wait in [cutoff - Duration::from_nanos(1), cutoff] {
        let registry = Arc::new(WorkerRegistry::new());
        let worker = worker_at(url, "m");
        let mut context = registration(
            classic_context(&registry),
            url,
            WorkerRegistrationMode::CreateOnly,
            vec![worker.clone()],
        );
        context.data.host_notes.registration_deadline =
            Some(Instant::now() + Duration::from_secs(10));
        let cleanup = registry.claim_url_cleanup(url).unwrap();
        let mut commit = RegisterWorkersStep.execute(&mut context);
        assert!(futures::poll!(&mut commit).is_pending());

        // Make the claim ready before timeout_at polls again, even at the cutoff.
        time::advance(wait).await;
        drop(cleanup);
        let result = commit.await;
        if wait < cutoff {
            result.unwrap();
            assert!(Arc::ptr_eq(&registry.get_by_url(url).unwrap(), &worker));
        } else {
            assert!(
                matches!(result, Err(WorkflowError::StepFailed { message, .. })
                if message.contains("same-URL cache cleanup"))
            );
            assert!(registry.get_id_by_url_or_reservation(url).is_none());
        }
    }
}

#[tokio::test(start_paused = true)]
async fn uncontended_startup_and_replacement_can_outlive_the_waiter_but_a_post_cannot() {
    let registry = Arc::new(WorkerRegistry::new());
    let app = classic_context(&registry);
    let url = "http://late-replacement:8080";
    let original = worker_at(url, "original");
    let id = registry.register(original.clone()).unwrap();
    let replacement = worker_at(url, "new");
    let expired = Instant::now() - Duration::from_secs(1);
    let mut context = registration(
        app.clone(),
        url,
        replace_by_id(&id, original.revision()),
        vec![replacement.clone()],
    );
    context.data.host_notes.registration_deadline = Some(expired);
    RegisterWorkersStep.execute(&mut context).await.unwrap();
    assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &replacement));

    let startup = "http://late-startup:8080";
    let mut context = registration(
        app.clone(),
        startup,
        WorkerRegistrationMode::Upsert,
        vec![worker_at(startup, "m")],
    );
    context.data.host_notes.registration_deadline = Some(expired);
    RegisterWorkersStep.execute(&mut context).await.unwrap();
    assert!(registry.get_by_url(startup).is_some());

    let new_url = "http://late-post:8080";
    let mut context = registration(
        app,
        new_url,
        WorkerRegistrationMode::CreateOnly,
        vec![worker_at(new_url, "new")],
    );
    context.data.host_notes.registration_deadline = Some(expired);
    assert!(matches!(
        RegisterWorkersStep.execute(&mut context).await,
        Err(WorkflowError::StepFailed { message, .. })
            if message.contains("deadline elapsed before batch commit")
    ));
    assert!(registry.get_id_by_url_or_reservation(new_url).is_none());
}

#[test]
fn a_batch_cannot_publish_after_cleanup_and_write_contention_exhaust_its_deadline() {
    for mode in [
        WorkerRegistrationMode::CreateOnly,
        WorkerRegistrationMode::Upsert,
    ] {
        exhaust_batch_deadline(mode);
    }
}

fn exhaust_batch_deadline(mode: WorkerRegistrationMode) {
    use std::{sync::mpsc, thread};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .start_paused(true)
        .build()
        .unwrap();
    let _entered = runtime.enter();
    let registry = Arc::new(WorkerRegistry::new());
    let first = "http://batch-first:8080";
    let last = "http://batch-last:8080";
    let mut context = registration(
        classic_context(&registry),
        first,
        mode,
        vec![worker_at(first, "m"), worker_at(last, "m")],
    );
    context.data.host_notes.registration_deadline = Some(Instant::now() + Duration::from_secs(10));
    let cleanup = registry.claim_url_cleanup(last).unwrap();
    let (ready, waiting) = mpsc::channel();
    let mut commit = Box::pin(
        registration_hold::BEFORE_WRITE_LOCK
            .scope(ready, RegisterWorkersStep.execute(&mut context)),
    );
    runtime.block_on(async {
        assert!(futures::poll!(&mut commit).is_pending());
        time::advance(Duration::from_secs(4)).await;
    });

    // Only the writer thread blocks. Move the shared clock to the exact job
    // deadline after the URL claim succeeded but before WRITES can be taken.
    let result = thread::scope(|scope| {
        let writes = WRITES.lock();
        drop(cleanup);
        let handle = runtime.handle();
        let writer = scope.spawn(move || handle.block_on(commit));
        waiting.recv_timeout(Duration::from_secs(5)).unwrap();
        runtime.block_on(time::advance(Duration::from_secs(6)));
        drop(writes);
        writer.join().unwrap()
    });
    assert!(
        matches!(result, Err(WorkflowError::StepFailed { message, .. })
        if message.contains("deadline elapsed before batch commit"))
    );
    assert!(context.data.host_notes.registered_ids.lock().is_empty());
    for url in [first, last] {
        assert!(registry.get_id_by_url_or_reservation(url).is_none());
    }
    // The cleanup probe runs on an OS thread, so bound it on the real clock.
    time::resume();
    runtime.block_on(assert_cleanup_available(registry, [first, last]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_cancels_post_waiting_for_url_cleanup() {
    cancelled_post(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_cancels_post_waiting_for_writer_after_cleanup() {
    cancelled_post(true).await;
}

fn start_queue(context: &Arc<AppContext>, engines: WorkflowEngines) -> Arc<JobQueue> {
    assert!(context.workflow_engines.set(engines).is_ok());
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(context));
    context.worker_job_queue.set(queue.clone()).unwrap();
    queue
}

fn post_job(spec: WorkerSpec) -> Job {
    Job::AddWorker {
        config: Box::new(spec),
        registration_mode: WorkerRegistrationMode::CreateOnly,
        asker: WorkerJobAsker::Api,
        expected_pool_tls_digest: None,
    }
}

async fn cancelled_post(block_writer: bool) {
    use std::sync::mpsc;

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{
        jobs::queue::testing::QueueTest, registry::event::WorkerEvent, workflow::single_attempt,
    };
    use tokio::sync::{mpsc as async_mpsc, oneshot};
    use wfaas::{FunctionStep, StateStore, StepDefinition, WorkflowDefinition};

    use crate::workflow::WorkerWorkflowData;

    let url = "http://cancel-post:8080";
    let rank = "http://cancel-rank:8080";
    let limit = Duration::from_secs(10);
    let registry = Arc::new(WorkerRegistry::new());
    let context = classic_context(&registry);
    let engines = WorkflowEngines::new(&context.router_config);
    let (pending, mut reached) = async_mpsc::channel(1);
    let (at_writer, waiting) = mpsc::channel();
    let register = FunctionStep::new(move |run: &mut WorkflowContext<WorkerWorkflowData>| {
        let at_writer = at_writer.clone();
        let pending = pending.clone();
        Box::pin(async move {
            let workers = vec![worker_at(rank, "m"), worker_at(url, "m")];
            for worker in &workers {
                worker.set_status(WorkerStatus::Ready);
            }
            run.data.actual_workers = Some(workers);
            let ids = run.data.host_notes.registered_ids.clone();
            let instance = run.instance_id;
            let mut step = Box::pin(
                registration_hold::BEFORE_WRITE_LOCK
                    .scope(at_writer, RegisterWorkersStep.execute(run)),
            );
            if let std::task::Poll::Ready(result) = futures::poll!(&mut step) {
                return result; // Fresh POST, after cleanup.
            }
            pending.send((instance, ids)).await.unwrap();
            step.await
        })
    });
    engines
        .worker_registration
        .register_workflow(
            WorkflowDefinition::new("worker_registration", "Registration behind cleanup").add_step(
                StepDefinition::new("register_workers", "Register", Arc::new(register))
                    .with_timeout(limit)
                    .with_retry(single_attempt()),
            ),
        )
        .unwrap();
    let queue = start_queue(&context, engines);
    let post = || queue.submit_and_wait(post_job(WorkerSpec::new(url)), limit);

    let mut cleanup = Some(registry.claim_url_cleanup(url).unwrap());
    let id = registry.reserve_id_for_url(url);
    let mut events = registry.subscribe_events();
    let cancel = async {
        let (instance, ids) = time::timeout(limit, reached.recv()).await.unwrap().unwrap();
        let (release, unlock) = mpsc::sync_channel(1);
        let holder = if block_writer {
            let (ready, locked) = oneshot::channel();
            let thread = tokio::task::spawn_blocking(move || {
                let _writes = WRITES.lock();
                ready.send(()).unwrap();
                unlock.recv_timeout(limit).unwrap();
            });
            time::timeout(limit, locked).await.unwrap().unwrap();
            drop(cleanup.take());
            waiting.recv_timeout(limit).unwrap();
            Some(thread)
        } else {
            None
        };
        time::timeout(limit, context.worker_service.delete_worker(id.as_str()))
            .await
            .unwrap()
            .unwrap();
        let engine = &context.workflow_engines.get().unwrap().worker_registration;
        assert!(engine.state_store().is_cancelled(instance).await.unwrap());
        if let Some(holder) = holder {
            release.send(()).unwrap();
            holder.await.unwrap();
        }
        drop(cleanup.take());
        ids
    };
    let (outcome, ids) = tokio::join!(post(), cancel);
    assert!(
        matches!(outcome, Err(JobOutcomeError::Failed(_))),
        "{outcome:?}"
    );
    time::timeout(limit, async {
        while queue.has_registration_in_flight(url)
            || QueueTest::kept_for(&queue, url)
            || queue
                .get_status(url)
                .is_some_and(|job| matches!(job.status.as_str(), "pending" | "processing"))
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    while let Ok(event) = events.try_recv() {
        assert!(
            !matches!(event, WorkerEvent::Registered { .. }),
            "cancelled POST published a rank"
        );
    }
    assert!(ids.lock().is_empty());
    for key in [rank, url] {
        assert!(registry.get_id_by_url_or_reservation(key).is_none());
        assert!(registry.get_by_url(key).is_none());
    }
    let fresh = registry.reserve_id_for_url(url);
    assert_ne!(fresh, id);
    post().await.unwrap();
    assert_eq!(registry.get_id_by_url(url), Some(fresh));
}

async fn register_during_cleanup(startup_secs: u64, release_after: Option<Duration>) {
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
    let config = RouterConfig {
        grand_central: false,
        worker_startup_timeout_secs: startup_secs,
        worker_startup_delay_secs: 0,
        ..RouterConfig::default()
    };
    let registry = Arc::new(WorkerRegistry::new());
    let context =
        app_context_placed_by(PolicyRegistry::of_config(&config), config, registry.clone());
    let queue = start_queue(&context, WorkflowEngines::new(&context.router_config));

    let mut cleanup = Some(registry.claim_url_cleanup(&url).unwrap());
    let id = registry.reserve_id_for_url(&url);
    let post = || {
        let mut spec = WorkerSpec::new(url.as_str());
        spec.runtime_type = RuntimeType::Sglang;
        queue.submit_and_wait(post_job(spec), Duration::from_secs(360))
    };
    let hold = registration_hold::place(&url);
    let (outcome, started) = tokio::join!(post(), async {
        // Keep loopback probes on wall time. Pause at the real workflow's registry step,
        // then let Tokio run every intervening timer (including any retry backoffs).
        time::timeout(Duration::from_secs(10), hold.reached.notified())
            .await
            .unwrap();
        time::pause();
        let started = Instant::now();
        hold.release.notify_one();
        if let Some(delay) = release_after {
            time::sleep(delay).await;
            assert!(registry.get_by_url(&url).is_none());
            assert_eq!(
                registry.get_id_by_url_or_reservation(&url).as_ref(),
                Some(&id)
            );
            drop(cleanup.take());
        }
        started
    });
    let elapsed = started.elapsed();
    time::resume();

    if release_after.is_some() {
        outcome.expect("the same registration survives cleanup");
        assert_eq!(registry.get_id_by_url(&url), Some(id));
        return;
    }

    let Err(JobOutcomeError::Failed(reason)) = outcome else {
        panic!("expected the cleanup wait to fail: {outcome:?}");
    };
    assert!(
        reason.contains("same-URL cache cleanup") && reason.contains("retry registration"),
        "{reason}"
    );
    let job_timeout = Duration::from_secs(startup_secs + 30);
    let cleanup_wait = registry.url_cleanup_wait().unwrap();
    assert!(elapsed < job_timeout, "{elapsed:?}");
    assert!(
        elapsed < cleanup_wait + REGISTRATION_COMMIT_TIMEOUT,
        "{elapsed:?}"
    );
    if job_timeout > cleanup_wait {
        assert!(elapsed >= cleanup_wait, "{elapsed:?}");
    }
    assert!(registry.get_id_by_url_or_reservation(&url).is_none());
    assert!(registry.get_url_by_id(&id).is_none());
    assert_eq!(queue.get_status(&url).unwrap().status, "failed");

    drop(cleanup);
    let fresh = registry.reserve_id_for_url(&url);
    assert_ne!(id, fresh);
    post().await.expect("a new registration can reuse the URL");
    assert_eq!(registry.get_id_by_url(&url), Some(fresh));
    assert!(registry.get(&id).is_none());
}

#[tokio::test]
async fn registration_survives_cleanup_beyond_the_old_retry_window() {
    register_during_cleanup(90, Some(Duration::from_secs(45))).await;
}

#[tokio::test]
async fn cleanup_exhaustion_releases_the_registration_before_the_job_deadline() {
    // One run is bounded by the job, the other by the policy cleanup budget.
    for startup_secs in [20, 1800] {
        register_during_cleanup(startup_secs, None).await;
    }
}
