use std::{collections::HashMap, sync::Arc, time::Duration};

use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response},
    protocol::handshake::EngineCoreReadyResponse,
    EngineId,
};
use openai_protocol::worker::{RuntimeType, WorkerStatus, WorkerUpdateRequest};
use smg_worker::{
    identity::basic::Worker,
    jobs::WorkerJobAsker,
    labels::{
        CACHE_PARTITION_FIELDS_LABEL, PEER_PREFIX_ENDPOINTS_LABEL, PEER_PREFIX_IDENTITY_LABEL,
    },
};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::create_test_app_context,
    routers::grpc::{
        backend_client::BasicWorkerBuilder,
        zmq_client::{EosTokenIds, ZmqEngineClient},
    },
};

fn context(worker: Arc<dyn Worker>, refresh: bool) -> WorkflowContext<WorkerUpdateWorkflowData> {
    let data = WorkerUpdateWorkflowData {
        asker: if refresh {
            WorkerJobAsker::Health
        } else {
            WorkerJobAsker::Api
        },
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: worker.url().to_string(),
        target_worker_id: None,
        app_context: Some(create_test_app_context()),
        workers_to_update: Some(vec![worker]),
        updated_workers: None,
        refresh_discovered_labels: refresh,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test]
async fn a_zmq_worker_without_its_link_is_skipped() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/engine.sock")
            .connection_mode(ConnectionMode::Zmq)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(worker, true);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
    assert!(ctx.data.fresh_engine_labels.is_none());
}

/// The labels a refresh reads for a worker whose engine said `ready` at its handshake.
async fn read_from_the_link(
    runtime: RuntimeType,
    ready: EngineCoreReadyResponse,
    discovered: [(&str, &str); 2],
) -> HashMap<String, String> {
    let dir = tempfile::tempdir().unwrap();
    let ep = |socket: &str| format!("ipc://{}", dir.path().join(socket).display());
    let (handshake, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let (client, engine) = tokio::join!(
        ZmqEngineClient::connect(
            &handshake,
            &input,
            &output,
            1,
            "m".to_string(),
            EosTokenIds::default(),
            runtime,
            Duration::from_secs(10)
        ),
        connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready),
    );
    let _engine = engine.expect("mock engine");
    let labels = discovered.map(|(key, value)| (key.to_string(), value.to_string()));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(ep("worker.ipc"))
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(runtime)
            .engine_connection(BackendClient::Zmq(client.expect("adapter connect")))
            .discovered_labels(HashMap::from(labels))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(worker, true);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    ctx.data.fresh_engine_labels.expect("the link's labels")
}

#[tokio::test]
async fn a_zmq_worker_reads_its_handshake_window() {
    let ready = EngineCoreReadyResponse {
        max_model_len: 4096,
        ..default_ready_response()
    };
    let discovered = [
        ("constrained_decoding_start", "first_token"),
        (CACHE_PARTITION_FIELDS_LABEL, "cache_salt"),
    ];
    let fresh = read_from_the_link(RuntimeType::Vllm, ready, discovered).await;
    assert_eq!(
        fresh.get("max_context_length").map(String::as_str),
        Some("4096"),
        "the handshake's window"
    );
    assert_eq!(
        fresh.get("constrained_decoding_start").map(String::as_str),
        Some("first_token"),
        "what registration read stays"
    );
    assert_eq!(
        fresh.get(CACHE_PARTITION_FIELDS_LABEL).map(String::as_str),
        Some("cache_salt"),
        "the fields that registration wrote stay"
    );
    assert_eq!(
        fresh.len(),
        3,
        "nothing else of the handshake's report: {fresh:?}"
    );
}

#[tokio::test]
async fn a_tokenspeed_worker_reads_its_peer_endpoint_from_the_handshake() {
    let stated = [
        (PEER_PREFIX_ENDPOINTS_LABEL, r#"["10.0.0.5:7100"]"#),
        (PEER_PREFIX_IDENTITY_LABEL, "0a1b"),
    ];
    let before = [
        (PEER_PREFIX_ENDPOINTS_LABEL, r#"["10.0.0.4:7100"]"#),
        (PEER_PREFIX_IDENTITY_LABEL, "ffff"),
    ];
    let ready = EngineCoreReadyResponse {
        peer_prefix_endpoint: Some("10.0.0.5:7100".to_string()),
        peer_prefix_identity: Some("0a1b".to_string()),
        ..default_ready_response()
    };
    let fresh = read_from_the_link(RuntimeType::TokenSpeed, ready, before).await;
    for (key, value) in stated {
        assert_eq!(fresh.get(key).map(String::as_str), Some(value));
    }
    let silent =
        read_from_the_link(RuntimeType::TokenSpeed, default_ready_response(), before).await;
    for (key, _) in stated {
        assert_eq!(silent.get(key), None, "an engine that shares no prefix");
    }
}

#[tokio::test]
async fn without_a_refresh_request_the_step_is_skipped() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(worker, false);
    assert_eq!(
        RediscoverLabelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Skip
    );
    assert!(ctx.data.fresh_engine_labels.is_none());
}

#[tokio::test]
async fn a_failed_read_leaves_the_worker_unchanged() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
            .connection_mode(ConnectionMode::Grpc)
            .label("max_num_seqs", "256")
            .status(WorkerStatus::Ready)
            .build(),
    );
    let mut ctx = context(Arc::clone(&worker), true);
    let err = RediscoverLabelsStep
        .execute(&mut ctx)
        .await
        .expect_err("nothing listens on the port");
    assert!(RediscoverLabelsStep.is_retryable(&err));
    assert!(ctx.data.fresh_engine_labels.is_none());
    assert_eq!(
        worker
            .metadata()
            .spec
            .labels
            .get("max_num_seqs")
            .map(String::as_str),
        Some("256")
    );
}
