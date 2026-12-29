use std::{sync::Arc, time::Duration};

use http::StatusCode;
use openai_protocol::worker::{RuntimeType, WorkerSpec};
use smg_worker::jobs::WorkerJobAsker;
use tokio::time::{self, Instant};

use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::common::snapshot::WorkerRegistry,
    workflow::{
        job_queue::JobOutcomeError,
        steps::{
            local::test_support::serve_json_routes, shared::registration_hold,
            REGISTRATION_CLEANUP_WAIT, REGISTRATION_COMMIT_TIMEOUT,
        },
        Job, JobQueue, JobQueueConfig, WorkerRegistrationMode, WorkflowEngines,
    },
};

#[tokio::test(start_paused = true)]
async fn issue_9777_registration_reserves_exactly_five_seconds_for_commit() {
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use super::{worker_at, RegisterWorkersStep};
    use crate::workflow::create_worker_workflow_data;

    let url = "http://commit:8080";
    let cutoff = Duration::from_secs(5);
    for wait in [cutoff - Duration::from_nanos(1), cutoff] {
        let registry = Arc::new(WorkerRegistry::new());
        let mut data = create_worker_workflow_data(
            WorkerSpec::new(url),
            WorkerRegistrationMode::CreateOnly,
            app_context_for_tests(RouterConfig::default(), registry.clone()),
            WorkerJobAsker::Api,
        );
        let worker = worker_at(url, "m");
        data.actual_workers = Some(vec![worker.clone()]);
        data.host_notes.registration_deadline = Some(Instant::now() + Duration::from_secs(10));
        let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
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
                matches!(result, Err(wfaas::WorkflowError::StepFailed { message, .. })
                if message.contains("same-URL cache cleanup"))
            );
            assert!(registry.get_id_by_url_or_reservation(url).is_none());
        }
    }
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
        worker_startup_timeout_secs: startup_secs,
        worker_startup_delay_secs: 0,
        ..RouterConfig::default()
    };
    let registry = Arc::new(WorkerRegistry::new());
    let context = app_context_for_tests(config.clone(), registry.clone());
    assert!(context
        .workflow_engines
        .set(WorkflowEngines::new(&config))
        .is_ok());
    let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
    context.worker_job_queue.set(queue.clone()).unwrap();

    let mut cleanup = Some(registry.claim_url_cleanup(&url).unwrap());
    let id = registry.reserve_id_for_url(&url);
    let post = || {
        let mut spec = WorkerSpec::new(url.as_str());
        spec.runtime_type = RuntimeType::Sglang;
        queue.submit_and_wait(
            Job::AddWorker {
                config: Box::new(spec),
                registration_mode: WorkerRegistrationMode::CreateOnly,
                asker: WorkerJobAsker::Api,
                expected_pool_tls_digest: None,
            },
            Duration::from_secs(360),
        )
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
    assert!(elapsed < job_timeout, "{elapsed:?}");
    assert!(
        elapsed < REGISTRATION_CLEANUP_WAIT + REGISTRATION_COMMIT_TIMEOUT,
        "{elapsed:?}"
    );
    if job_timeout > REGISTRATION_CLEANUP_WAIT {
        assert!(elapsed >= REGISTRATION_CLEANUP_WAIT, "{elapsed:?}");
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
async fn issue_9777_registration_survives_cleanup_beyond_the_old_retry_window() {
    register_during_cleanup(90, Some(Duration::from_secs(45))).await;
}

#[tokio::test]
async fn issue_9777_cleanup_exhaustion_releases_the_registration_before_the_job_deadline() {
    // One run is bounded by the job, the other by the policy cleanup budget.
    for startup_secs in [20, 1800] {
        register_during_cleanup(startup_secs, None).await;
    }
}
