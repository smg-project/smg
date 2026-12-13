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

/// A key queued for a worker that is gRPC by the time the job runs is refused before any rebuild.
#[tokio::test]
async fn a_queued_key_is_refused_for_a_worker_that_became_grpc() {
    let error = find_with_key(ConnectionMode::Grpc)
        .await
        .expect_err("refused");
    assert!(error.to_string().contains("authenticated TLS"), "{error}");
    assert!(!error.to_string().contains("worker-key"));
    find_with_key(ConnectionMode::Http)
        .await
        .expect("an HTTP worker takes the key");
}
