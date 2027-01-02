use smg_worker::{
    connection::engine::EngineConnector, identity::basic::worker_to_info,
    test_support::ScriptedConnector,
};

use super::*;
use crate::workflow::steps::FindWorkerToUpdateStep;

fn stub_connector() -> Arc<dyn EngineConnector> {
    Arc::new(ScriptedConnector::default())
}

fn health_patch_context(
    app_context: Arc<AppContext>,
    worker: Arc<dyn Worker>,
    health: Option<HealthCheckUpdate>,
) -> WorkflowContext<WorkerUpdateWorkflowData> {
    let snapshot = snapshot_of(&app_context, std::slice::from_ref(&worker));
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health,
        },
        worker_url: worker.url().to_string(),
        app_context: Some(app_context),
        workers_to_update: Some(vec![worker]),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot),
    };
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test]
async fn zmq_worker_patch_keeps_mandatory_health_checks_enabled_and_preserves_status() {
    for (idx, initial_status) in [
        WorkerStatus::Pending,
        WorkerStatus::NotReady,
        WorkerStatus::Failed,
        WorkerStatus::Draining,
        WorkerStatus::Ready,
    ]
    .into_iter()
    .enumerate()
    {
        let url = format!("ipc:///tmp/zmq-health-patch-{idx}.ipc");
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(&url)
                .connection_mode(ConnectionMode::Zmq)
                .engine_connector(stub_connector())
                .health_config(HealthCheckConfig {
                    timeout_secs: 3,
                    check_interval_secs: 10,
                    success_threshold: 2,
                    failure_threshold: 3,
                    disable_health_check: false,
                    drain_settle_secs: 5,
                })
                .status(initial_status)
                .build(),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = health_patch_context(
            Arc::clone(&app_ctx),
            Arc::clone(&worker),
            Some(HealthCheckUpdate {
                disable_health_check: Some(true),
                timeout_secs: Some(7),
                ..Default::default()
            }),
        );

        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

        let updated = app_ctx
            .worker_registry
            .get_by_url(&url)
            .expect("updated ZMQ worker remains registered");
        assert!(
            !updated.metadata().health_config.disable_health_check,
            "ZMQ worker PATCH must keep mandatory health checks enabled (status {initial_status:?})"
        );
        assert_eq!(updated.metadata().health_config.timeout_secs, 7);
        assert_eq!(updated.metadata().health_config.check_interval_secs, 10);
        assert_eq!(
            updated.status(),
            initial_status,
            "ZMQ worker PATCH with disable_health_check=true must not force Ready from {initial_status:?}"
        );
        assert!(
            updated.check_health_async().await.is_err(),
            "mandatory ZMQ health probe must not short-circuit as disabled"
        );
        updated.abort_background_tasks();
    }
}

#[tokio::test]
async fn zmq_dp_group_patch_keeps_mandatory_health_checks_enabled_on_every_rank() {
    let base_url = "ipc:///tmp/zmq-dp-health-patch.ipc";
    let make_rank = |rank: usize, status: WorkerStatus| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(base_url)
                .connection_mode(ConnectionMode::Zmq)
                .engine_connector(stub_connector())
                .dp_config(rank, 2)
                .health_config(HealthCheckConfig {
                    timeout_secs: 3,
                    check_interval_secs: 10,
                    disable_health_check: false,
                    ..Default::default()
                })
                .status(status)
                .build(),
        )
    };
    let rank0 = make_rank(0, WorkerStatus::Ready);
    let rank1 = make_rank(1, WorkerStatus::NotReady);
    let app_ctx = make_app_context(&[Arc::clone(&rank0), Arc::clone(&rank1)]);
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: Some(HealthCheckUpdate {
                disable_health_check: Some(true),
                timeout_secs: Some(9),
                ..Default::default()
            }),
        },
        worker_url: base_url.to_string(),
        app_context: Some(Arc::clone(&app_ctx)),
        workers_to_update: None,
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    step_succeeds(FindWorkerToUpdateStep.execute(&mut ctx).await);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    for (url, expected_status) in [
        (rank0.url(), WorkerStatus::Ready),
        (rank1.url(), WorkerStatus::NotReady),
    ] {
        let updated = app_ctx
            .worker_registry
            .get_by_url(url)
            .expect("updated ZMQ DP rank remains registered");
        assert!(
            !updated.metadata().health_config.disable_health_check,
            "ZMQ DP rank {url} must keep health checks enabled"
        );
        assert_eq!(updated.metadata().health_config.timeout_secs, 9);
        assert_eq!(worker_to_info(&updated).spec.health.timeout_secs, Some(9));
        assert_eq!(
            worker_to_info(&updated).spec.health.disable_health_check,
            None
        );
        assert_eq!(updated.status(), expected_status);
        assert!(updated.check_health_async().await.is_err());
        updated.abort_background_tasks();
    }
}

#[tokio::test]
async fn non_zmq_worker_patch_preserves_disable_health_check_behavior() {
    for (mode, base_url) in [
        (ConnectionMode::Http, "http://non-zmq-health:8000"),
        (ConnectionMode::Grpc, "grpc://non-zmq-health:8000"),
    ] {
        for (initial_status, expected_status) in [
            (WorkerStatus::Pending, WorkerStatus::Ready),
            (WorkerStatus::NotReady, WorkerStatus::Ready),
            (WorkerStatus::Failed, WorkerStatus::Ready),
            (WorkerStatus::Draining, WorkerStatus::Draining),
        ] {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(base_url)
                    .connection_mode(mode)
                    .health_config(HealthCheckConfig {
                        disable_health_check: false,
                        ..Default::default()
                    })
                    .status(initial_status)
                    .build(),
            );
            let app_ctx = make_app_context(std::slice::from_ref(&worker));
            let mut disable_ctx = health_patch_context(
                Arc::clone(&app_ctx),
                Arc::clone(&worker),
                Some(HealthCheckUpdate {
                    disable_health_check: Some(true),
                    ..Default::default()
                }),
            );

            step_succeeds(UpdateWorkerPropertiesStep.execute(&mut disable_ctx).await);

            let disabled = app_ctx
                .worker_registry
                .get_by_url(base_url)
                .expect("updated non-ZMQ worker remains registered");
            assert!(
                disabled.metadata().health_config.disable_health_check,
                "{mode:?} worker PATCH must honor disable_health_check=true"
            );
            assert_eq!(disabled.status(), expected_status);
            assert!(disabled.check_health_async().await.is_ok());

            let mut enable_ctx = health_patch_context(
                Arc::clone(&app_ctx),
                Arc::clone(&disabled),
                Some(HealthCheckUpdate {
                    disable_health_check: Some(false),
                    ..Default::default()
                }),
            );
            step_succeeds(UpdateWorkerPropertiesStep.execute(&mut enable_ctx).await);

            let re_enabled = app_ctx
                .worker_registry
                .get_by_url(base_url)
                .expect("re-enabled non-ZMQ worker remains registered");
            assert!(!re_enabled.metadata().health_config.disable_health_check);
            assert_eq!(re_enabled.status(), expected_status);
        }
    }
}

#[tokio::test]
async fn zmq_worker_patch_updates_health_intervals_and_thresholds_while_keeping_checks_enabled() {
    let url = "ipc:///tmp/zmq-health-params-patch.ipc";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Zmq)
            .engine_connector(stub_connector())
            .health_config(HealthCheckConfig {
                timeout_secs: 3,
                check_interval_secs: 10,
                success_threshold: 2,
                failure_threshold: 3,
                disable_health_check: false,
                drain_settle_secs: 5,
            })
            .status(WorkerStatus::NotReady)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&worker));

    let mut full_ctx = health_patch_context(
        Arc::clone(&app_ctx),
        Arc::clone(&worker),
        Some(HealthCheckUpdate {
            timeout_secs: Some(7),
            check_interval_secs: Some(15),
            success_threshold: Some(4),
            failure_threshold: Some(6),
            disable_health_check: None,
            drain_settle_secs: Some(12),
        }),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut full_ctx).await);

    let updated = app_ctx
        .worker_registry
        .get_by_url(url)
        .expect("updated ZMQ worker remains registered");
    assert_eq!(
        updated.metadata().health_config,
        HealthCheckConfig {
            timeout_secs: 7,
            check_interval_secs: 15,
            success_threshold: 4,
            failure_threshold: 6,
            disable_health_check: false,
            drain_settle_secs: 12,
        }
    );
    assert_eq!(updated.status(), WorkerStatus::NotReady);

    let mut partial_ctx = health_patch_context(
        Arc::clone(&app_ctx),
        Arc::clone(&updated),
        Some(HealthCheckUpdate {
            check_interval_secs: Some(20),
            ..Default::default()
        }),
    );
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut partial_ctx).await);

    let partial = app_ctx
        .worker_registry
        .get_by_url(url)
        .expect("partially updated ZMQ worker remains registered");
    assert_eq!(
        partial.metadata().health_config,
        HealthCheckConfig {
            timeout_secs: 7,
            check_interval_secs: 20,
            success_threshold: 4,
            failure_threshold: 6,
            disable_health_check: false,
            drain_settle_secs: 12,
        }
    );
    assert_eq!(partial.status(), WorkerStatus::NotReady);
}

#[tokio::test]
async fn health_patch_updates_spec_overrides_returned_by_get_and_excludes_ignored_zmq_disable() {
    for (mode, url) in [
        (ConnectionMode::Http, "http://health-spec-get:8000"),
        (ConnectionMode::Grpc, "grpc://health-spec-get:50051"),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = mode;
        spec.health = HealthCheckUpdate {
            timeout_secs: Some(3),
            check_interval_secs: Some(10),
            ..Default::default()
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = health_patch_context(
            Arc::clone(&app_ctx),
            Arc::clone(&worker),
            Some(HealthCheckUpdate {
                timeout_secs: Some(7),
                ..Default::default()
            }),
        );
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

        let updated = app_ctx
            .worker_registry
            .get_by_url(url)
            .expect("updated worker remains registered");
        let info = worker_to_info(&updated);
        assert_eq!(
            info.spec.health.timeout_secs,
            Some(7),
            "{mode:?} GET spec.health must reflect patched timeout_secs"
        );
        assert_eq!(
            info.spec.health.check_interval_secs,
            Some(10),
            "{mode:?} GET spec.health must preserve unspecified overrides"
        );
        assert_eq!(info.spec.health.disable_health_check, None);

        let mut disable_ctx = health_patch_context(
            Arc::clone(&app_ctx),
            Arc::clone(&updated),
            Some(HealthCheckUpdate {
                disable_health_check: Some(true),
                ..Default::default()
            }),
        );
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut disable_ctx).await);

        let disabled = app_ctx
            .worker_registry
            .get_by_url(url)
            .expect("disabled worker remains registered");
        let disabled_info = worker_to_info(&disabled);
        assert_eq!(disabled_info.spec.health.timeout_secs, Some(7));
        assert_eq!(disabled_info.spec.health.check_interval_secs, Some(10));
        assert_eq!(disabled_info.spec.health.disable_health_check, Some(true));
    }

    for (idx, initial_disable, patch_disable, expected_disable) in [
        (0, None, Some(true), None),
        (1, Some(false), Some(true), Some(false)),
        (2, Some(true), None, None),
    ] {
        let url = format!("ipc:///tmp/zmq-spec-health-{idx}.ipc");
        let mut spec = WorkerSpec::new(&url);
        spec.connection_mode = ConnectionMode::Zmq;
        spec.health = HealthCheckUpdate {
            timeout_secs: Some(3),
            check_interval_secs: Some(10),
            disable_health_check: initial_disable,
            ..Default::default()
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .engine_connector(stub_connector())
                .health_config(HealthCheckConfig {
                    timeout_secs: 3,
                    check_interval_secs: 10,
                    disable_health_check: false,
                    ..Default::default()
                })
                .status(WorkerStatus::NotReady)
                .build(),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = health_patch_context(
            Arc::clone(&app_ctx),
            Arc::clone(&worker),
            Some(HealthCheckUpdate {
                timeout_secs: Some(7),
                disable_health_check: patch_disable,
                ..Default::default()
            }),
        );
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

        let updated = app_ctx
            .worker_registry
            .get_by_url(&url)
            .expect("updated ZMQ worker remains registered");
        let info = worker_to_info(&updated);
        assert_eq!(info.spec.health.timeout_secs, Some(7));
        assert_eq!(info.spec.health.check_interval_secs, Some(10));
        assert_eq!(info.spec.health.disable_health_check, expected_disable);
        assert!(!updated.metadata().health_config.disable_health_check);
        assert_eq!(updated.metadata().health_config.timeout_secs, 7);
    }
}

#[tokio::test]
async fn zmq_worker_non_health_patch_scrubs_stored_disable_health_check_override() {
    let zmq_url = "ipc:///tmp/zmq-non-health-patch-scrub.ipc";
    let mut zmq_spec = WorkerSpec::new(zmq_url);
    zmq_spec.connection_mode = ConnectionMode::Zmq;
    zmq_spec.health = HealthCheckUpdate {
        timeout_secs: Some(3),
        check_interval_secs: Some(10),
        disable_health_check: Some(true),
        ..Default::default()
    };
    let zmq_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(zmq_spec)
            .engine_connector(stub_connector())
            .health_config(HealthCheckConfig {
                timeout_secs: 3,
                check_interval_secs: 10,
                disable_health_check: false,
                ..Default::default()
            })
            .status(WorkerStatus::NotReady)
            .build(),
    );
    let app_ctx = make_app_context(std::slice::from_ref(&zmq_worker));
    let mut ctx = health_patch_context(Arc::clone(&app_ctx), Arc::clone(&zmq_worker), None);
    ctx.data.config.priority = Some(25);
    step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

    let updated = app_ctx
        .worker_registry
        .get_by_url(zmq_url)
        .expect("updated ZMQ worker remains registered");
    let info = worker_to_info(&updated);
    assert_eq!(updated.priority(), 25);
    assert_eq!(
        info.spec.health.disable_health_check, None,
        "non-health PATCH on a ZMQ worker must scrub stored disable_health_check=true"
    );
    assert_eq!(info.spec.health.timeout_secs, Some(3));
    assert_eq!(info.spec.health.check_interval_secs, Some(10));
    assert!(!updated.metadata().health_config.disable_health_check);
    assert_eq!(updated.status(), WorkerStatus::NotReady);

    for (mode, url) in [
        (ConnectionMode::Http, "http://non-health-patch-keep:8000"),
        (ConnectionMode::Grpc, "grpc://non-health-patch-keep:50051"),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = mode;
        spec.health = HealthCheckUpdate {
            timeout_secs: Some(3),
            disable_health_check: Some(true),
            ..Default::default()
        };
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .status(WorkerStatus::Ready)
                .build(),
        );
        let app_ctx = make_app_context(std::slice::from_ref(&worker));
        let mut ctx = health_patch_context(Arc::clone(&app_ctx), Arc::clone(&worker), None);
        ctx.data.config.priority = Some(25);
        step_succeeds(UpdateWorkerPropertiesStep.execute(&mut ctx).await);

        let updated = app_ctx
            .worker_registry
            .get_by_url(url)
            .expect("updated non-ZMQ worker remains registered");
        let info = worker_to_info(&updated);
        assert_eq!(updated.priority(), 25);
        assert_eq!(
            info.spec.health.disable_health_check,
            Some(true),
            "{mode:?} non-health PATCH must keep disable_health_check=true"
        );
        assert!(updated.metadata().health_config.disable_health_check);
    }
}
