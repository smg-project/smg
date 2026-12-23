use std::sync::Arc;

use openai_protocol::worker::WorkerUpdateRequest;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::WorkerJobAsker,
};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
};

async fn find_with_key(mode: ConnectionMode) -> WorkflowResult<StepResult> {
    let url = "http://worker:8000";
    let worker: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::new(url).connection_mode(mode).build());
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(worker).expect("registered");
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: Some("worker-key".to_owned()),
            health: None,
        },
        worker_url: url.to_owned(),
        app_context: Some(app_context_for_tests(
            RouterConfig::builder().build_unchecked(),
            registry,
        )),
        workers_to_update: None,
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    FindWorkerToUpdateStep.execute(&mut context).await
}

#[tokio::test]
async fn a_queued_key_is_refused_for_a_worker_that_became_grpc() {
    let error = find_with_key(ConnectionMode::Grpc)
        .await
        .expect_err("refused");
    assert!(
        error.to_string().contains("explicit grpc:// URL"),
        "{error}"
    );
    assert!(!error.to_string().contains("worker-key"));
    find_with_key(ConnectionMode::Http)
        .await
        .expect("an HTTP worker takes the key");
}

#[tokio::test]
async fn a_key_patch_checks_the_same_addresses_as_the_rebuild() {
    use openai_protocol::worker::WorkerSpec;
    use smg_worker::jobs::queue::testing::QueueTest;

    use crate::{
        app_context::testing::create_test_app_context,
        workflow::steps::create_worker_update_workflow_data,
    };

    let grpc = "grpc://encoder:50051";
    let bare = "encoder:50051";
    for (original, dial, key, allowed) in [
        (grpc, grpc, "new-key", true),
        (bare, grpc, "new-key", false),
        (grpc, bare, "new-key", false),
        (bare, grpc, "", true),
        (grpc, bare, "", true),
    ] {
        let app = create_test_app_context();
        let (queue, mut next) = QueueTest::recording(&app);
        app.worker_job_queue.set(queue).expect("empty queue");
        let mut spec = WorkerSpec::new(format!("{grpc}@1"));
        spec.dp_rank = Some(1);
        spec.dp_size = Some(2);
        spec.dp_base_url = Some(dial.to_owned());
        let worker = BasicWorkerBuilder::from_spec(spec)
            .connection_mode(ConnectionMode::Grpc)
            .discovery_api_key(original, "")
            .build();
        let id = app
            .worker_registry
            .register(Arc::new(worker))
            .expect("rank");
        let patch: WorkerUpdateRequest =
            serde_json::from_value(serde_json::json!({"api_key": key})).expect("PATCH");
        let queued = app
            .worker_service
            .update_worker(id.as_str(), patch.clone())
            .await;
        assert_eq!(
            next().is_some(),
            allowed,
            "original={original}, dial={dial}"
        );
        let data = create_worker_update_workflow_data(
            grpc.to_owned(),
            patch,
            Arc::clone(&app),
            WorkerJobAsker::Api,
        );
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let found = FindWorkerToUpdateStep.execute(&mut ctx).await;
        if allowed {
            queued.expect("accepted for queuing");
            found.expect("accepted for rebuilding");
        } else {
            for error in [
                queued.expect_err("queue").to_string(),
                found.expect_err("apply").to_string(),
            ] {
                assert!(error.contains("explicit grpc:// URL"), "{error}");
                assert!(!error.contains("new-key"));
            }
            assert!(ctx.data.workers_to_update.is_none());
        }
    }
}

#[tokio::test]
async fn a_queued_key_must_fit_a_grpc_header_before_any_rank_is_rebuilt() {
    use smg_worker::worker::{RuntimeType, WorkerStatus, WorkerType};

    use crate::workflow::steps::{create_worker_update_workflow_data, UpdateWorkerPropertiesStep};

    let url = "grpc://encoder:50051";
    let registry = Arc::new(WorkerRegistry::new());
    let ids = [0, 1].map(|rank| {
        let encoder = BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .worker_type(WorkerType::Encode)
            .dp_config(rank, 2)
            .status(WorkerStatus::Ready)
            .api_key("working")
            .build();
        registry.register(Arc::new(encoder)).expect("rank")
    });
    let app = app_context_for_tests(
        RouterConfig::builder().build_unchecked(),
        Arc::clone(&registry),
    );
    for (key, valid, expected) in [
        ("replacement ", false, Some("working")),
        ("replacement\n", false, Some("working")),
        ("rotated", true, Some("rotated")),
        ("", true, None),
    ] {
        let update = serde_json::from_value(serde_json::json!({"api_key": key})).expect("PATCH");
        let data = create_worker_update_workflow_data(
            url.to_owned(),
            update,
            Arc::clone(&app),
            WorkerJobAsker::Api,
        );
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let result = async {
            FindWorkerToUpdateStep.execute(&mut ctx).await?;
            UpdateWorkerPropertiesStep.execute(&mut ctx).await
        }
        .await;
        for id in &ids {
            let worker = registry.get(id).expect("registered");
            assert_eq!(worker.api_key().map(String::as_str), expected);
            assert_eq!(worker.status(), WorkerStatus::Ready);
        }
        if valid {
            result.expect("the key can be sent or cleared");
        } else {
            let error = result.expect_err("a malformed key must stop the update");
            assert!(error.to_string().contains("gRPC header"), "{error}");
            assert!(!error.to_string().contains("replacement"));
        }
    }
}

#[test]
fn a_handle_replaced_since_it_was_found_guards_no_write() {
    let url = "http://worker:8000";
    let build = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Http)
                .build(),
        )
    };
    let registry = WorkerRegistry::new();
    let found = build();
    let id = registry.register(Arc::clone(&found)).expect("registered");
    let replacement = build();
    assert!(registry.replace(&id, Arc::clone(&replacement)));
    assert_eq!(found.revision(), replacement.revision());

    let [(stale_id, stale_revision)] =
        <[_; 1]>::try_from(write_guards(&registry, &[found], true).expect("a refresh skips"))
            .expect("one guard");
    assert!(!registry.replace_claiming_local(&stale_id, build(), stale_revision));
    assert!(registry
        .get(&id)
        .is_some_and(|held| std::ptr::addr_eq(Arc::as_ptr(&held), Arc::as_ptr(&replacement))));

    let [(current_id, current_revision)] =
        <[_; 1]>::try_from(write_guards(&registry, &[replacement], false).expect("current"))
            .expect("one guard");
    assert_eq!(current_id, id);
    assert!(registry.replace_claiming_local(&current_id, build(), current_revision));
}

#[test]
fn an_update_fails_whole_when_one_found_rank_was_replaced() {
    let build = |url: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Http)
                .build(),
        )
    };
    let registry = WorkerRegistry::new();
    let first = build("http://worker:8000@0");
    let second = build("http://worker:8000@1");
    registry.register(Arc::clone(&first)).expect("registered");
    let second_id = registry.register(Arc::clone(&second)).expect("registered");
    assert!(registry.replace(&second_id, build("http://worker:8000@1")));

    let error = write_guards(&registry, &[first, second], false).expect_err("refused");

    assert!(
        error.to_string().contains("no worker was updated"),
        "{error}"
    );
}

#[test]
fn write_guards_accepts_fresh_replacement_while_runtimeless_wrapper_is_installed() {
    use smg_worker::test_support::without_runtime_state;

    let url = "http://worker-runtimeless:8000";
    let build = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Http)
                .build(),
        )
    };
    let registry = WorkerRegistry::new();
    let a0 = build();
    let id = registry.register(Arc::clone(&a0)).expect("registers a0");
    let a1 = build();
    assert!(registry.replace(&id, Arc::clone(&a1)));
    assert_eq!(a1.revision(), 1);

    let runtimeless = without_runtime_state(build());
    assert_eq!(runtimeless.revision(), 0);
    assert!(registry.replace(&id, Arc::clone(&runtimeless)));

    let [(guard_id, guard_revision)] = <[_; 1]>::try_from(
        write_guards(&registry, &[Arc::clone(&runtimeless)], false)
            .expect("fresh update guard must succeed while runtimeless wrapper is installed"),
    )
    .expect("one guard");
    assert_eq!(guard_id, id);
    assert_eq!(guard_revision, 2);
    assert!(!registry.replace_claiming_local(&id, build(), 0));
    assert!(!registry.replace_claiming_local(&id, build(), 1));

    let next = build();
    assert!(
        registry.replace_claiming_local(&guard_id, Arc::clone(&next), guard_revision),
        "fresh guarded replacement must succeed at effective revision {guard_revision}"
    );
    assert_eq!(next.revision(), 3);
    assert!(registry
        .get(&id)
        .is_some_and(|held| std::ptr::addr_eq(Arc::as_ptr(&held), Arc::as_ptr(&next))));
}

#[tokio::test]
async fn metadata_patch_preserves_drain_on_runtimeless_worker_with_health_check_disabled() {
    use std::collections::HashMap;

    use smg_worker::{
        test_support::{no_health_check, without_runtime_state},
        worker::WorkerStatus,
        workflow::RemoveFromWorkerRegistryStep,
    };

    use crate::workflow::steps::{
        create_worker_removal_workflow_data, create_worker_update_workflow_data,
        UpdateWorkerPropertiesStep,
    };

    let url = "http://worker-runtimeless-draining:8000";
    let build = || -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Http)
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        )
    };
    let registry = Arc::new(WorkerRegistry::new());
    let a0 = build();
    let id = registry.register(Arc::clone(&a0)).expect("registers a0");
    assert!(registry.replace(&id, build()));

    let runtimeless = without_runtime_state(build());
    assert!(registry.replace(&id, Arc::clone(&runtimeless)));
    assert_eq!(
        registry.transition_status(&id, WorkerStatus::Draining),
        Some((WorkerStatus::Ready, WorkerStatus::Draining))
    );
    assert_eq!(runtimeless.status(), WorkerStatus::Draining);

    let app = app_context_for_tests(
        RouterConfig::builder().build_unchecked(),
        Arc::clone(&registry),
    );
    let patch: WorkerUpdateRequest =
        serde_json::from_value(serde_json::json!({"priority": 7})).expect("PATCH");
    let data = create_worker_update_workflow_data(
        url.to_owned(),
        patch,
        Arc::clone(&app),
        WorkerJobAsker::Api,
    );
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    FindWorkerToUpdateStep
        .execute(&mut ctx)
        .await
        .expect("find step");
    assert!(
        UpdateWorkerPropertiesStep.execute(&mut ctx).await.is_err(),
        "metadata PATCH that cannot inherit draining state from a runtime-less worker must be rejected"
    );

    let standing = registry.get(&id).expect("draining worker still standing");
    assert!(Arc::ptr_eq(&standing, &runtimeless));
    assert_eq!(
        standing.status(),
        WorkerStatus::Draining,
        "rejected metadata PATCH must leave the draining runtime-less worker out of service"
    );
    assert!(!standing.is_healthy());

    let mut rm_data = create_worker_removal_workflow_data(
        url.to_owned(),
        Some(HashMap::from([(id.as_str().to_owned(), Some(2))])),
        Arc::clone(&app),
        WorkerJobAsker::Api,
    );
    rm_data.worker_urls = vec![url.to_owned()];
    let mut rm_ctx = WorkflowContext::new(WorkflowInstanceId::new(), rm_data);
    RemoveFromWorkerRegistryStep
        .execute(&mut rm_ctx)
        .await
        .expect("in-flight removal pinned at revision 2 removes draining replacement");
    assert!(
        registry.get(&id).is_none(),
        "draining replacement must stay removable by the in-flight pinned removal"
    );
}
