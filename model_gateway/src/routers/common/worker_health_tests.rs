//! These worker health tests need the gateway's gRPC client, retry rule or connector logic.

use axum::http::StatusCode;
use openai_protocol::worker::{ResilienceUpdate, RuntimeType, WorkerType};
use smg_grpc_client::{h2, is_transport_failure};
use smg_worker::{
    health::{
        bootstrap_probe::effective_bootstrap_port_for_test, circuit_breaker::CircuitBreakerConfig,
        liveness::is_connection_code, manager::read_kv_engine_id_for_test,
        resilience::resolve_resilience,
    },
    identity::basic::{ConnectionMode, Worker, DEFAULT_BOOTSTRAP_PORT, MOONCAKE_CONNECTOR},
    settings::RetryConfig,
};

use crate::routers::{
    common::{
        kv_transfer::{kv_connector_mode, KvConnectorMode},
        retry::is_retryable_status,
    },
    grpc::{backend_client::BasicWorkerBuilder, test_engine::mock_engine_on_wire},
};

/// The liveness check uses the status code. The client looks for HTTP/2 errors in the source chain.
#[test]
fn a_connection_code_and_a_transport_failure_are_different_questions() {
    // A worker can reply `Unavailable` when it cannot take work.
    let answered = tonic::Status::unavailable("shutting down");
    assert!(is_connection_code(answered.code()));
    assert!(!is_transport_failure(&answered));

    // A protocol fault can share `Internal` with a worker failure.
    let fault = tonic::Status::from_error(Box::new(h2::Error::from(h2::Reason::PROTOCOL_ERROR)));
    assert_eq!(fault.code(), tonic::Code::Internal);
    assert!(is_transport_failure(&fault));
    assert!(!is_connection_code(fault.code()));

    let refused = tonic::Status::from_error(Box::new(h2::Error::from(h2::Reason::REFUSED_STREAM)));
    assert_eq!(refused.code(), tonic::Code::Unavailable);
    assert!(is_transport_failure(&refused));
    assert!(is_connection_code(refused.code()));
}

#[test]
fn partial_retryable_override_leaves_capacity_pushback_retryable() {
    // A worker's retryable codes replace the defaults. Omitting 429 leaves it
    // retryable because the router checks retryability globally.
    let overrides = ResilienceUpdate {
        retryable_status_codes: Some(vec![500, 502]),
        ..Default::default()
    };
    let (resolved, _cb) = resolve_resilience(
        &RetryConfig::default(),
        &CircuitBreakerConfig::default(),
        true,
        true,
        &overrides,
    );

    assert!(!resolved.retryable_status_codes.contains(&429));
    assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
    // `record_outcome` skips capacity responses before consulting retryable codes,
    // so this 429 contributes no circuit-breaker sample.
    assert!(resolved.capacity_status_codes.contains(&429));
}

#[tokio::test]
async fn the_engine_id_read_answers_the_id_an_engine_reports() {
    let (url, engine) = mock_engine_on_wire("m", mock_worker::config::SchedulerWire::Vllm).await;
    let port: u16 = url
        .rsplit(':')
        .next()
        .and_then(|port| port.parse().ok())
        .expect("the mock engine's port");
    let report = |id: &str| {
        let mut patch = serde_json::Map::new();
        patch.insert("kv_engine_id".to_string(), id.into());
        mock_worker::overrides::for_port(port).patch_info(&patch);
    };
    let row = |address: &str, rank: Option<(usize, usize)>| {
        let mut builder = BasicWorkerBuilder::new(address)
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm);
        if let Some((rank, size)) = rank {
            builder = builder.dp_config(rank, size);
        }
        builder.build()
    };
    let grpc = url.replacen("http://", "grpc://", 1);
    let reported = || Ok::<_, String>(Some("eng".to_string()));

    report("eng");
    assert_eq!(
        read_kv_engine_id_for_test(&row(&grpc, None)).await,
        reported()
    );
    assert_eq!(
        read_kv_engine_id_for_test(&row(&grpc, Some((1, 2)))).await,
        reported()
    );
    assert_eq!(
        read_kv_engine_id_for_test(&row(&url, None)).await,
        reported()
    );

    report("");
    assert_eq!(
        read_kv_engine_id_for_test(&row(&grpc, None)).await,
        Ok(None)
    );
    engine.abort();
}

/// For vLLM prefill with no bootstrap port, probe the default exactly when decode gets it.
#[test]
fn the_default_port_decision_follows_the_connector_mode_the_request_path_mints() {
    for connector in [
        None,
        Some(MOONCAKE_CONNECTOR),
        Some("NixlConnector"),
        Some("MoRIIOConnector"),
        Some("LMCacheConnector"),
    ] {
        let mut builder = BasicWorkerBuilder::new("http://prefill-1:8000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm);
        if let Some(connector) = connector {
            builder = builder.kv_connector(connector);
        }
        let worker = builder.build();
        let minted = matches!(
            kv_connector_mode(connector, worker.bootstrap_host(), None, None),
            KvConnectorMode::Mooncake { port, .. } if port == u32::from(DEFAULT_BOOTSTRAP_PORT)
        );
        assert_eq!(
            effective_bootstrap_port_for_test(&worker).is_some(),
            minted,
            "{connector:?}"
        );
    }
}
