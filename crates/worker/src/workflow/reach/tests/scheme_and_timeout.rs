use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;

use super::*;
use crate::{connection::engine::ZmqLink, worker::EngineConnectError};

#[derive(Debug)]
struct RecordingConnector {
    inner: ScriptedConnector,
    dial_timeouts: Arc<Mutex<Vec<Duration>>>,
}

#[async_trait]
impl EngineConnector for RecordingConnector {
    async fn connect_grpc(
        &self,
        url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.inner.connect_grpc(url, runtime).await
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        self.inner.connect_zmq(link).await
    }

    async fn dial_grpc(&self, _: &str, timeout: Duration) -> Result<(), String> {
        self.dial_timeouts.lock().expect("lock").push(timeout);
        Ok(())
    }
}

#[test]
fn url_scheme_enforces_rfc3986_leading_ascii_letter() {
    for invalid in [
        "://host:8000",
        "123://host:8000",
        "+http://host:8000",
        "-grpc://host:8000",
        ".http://host:8000",
        "http$://host:8000",
        "host:8000/a://b",
        "localhost:8000",
    ] {
        assert!(
            url_scheme(invalid).is_none(),
            "malformed or non-leading scheme must return None: {invalid}"
        );
    }

    let raw = "HTTP://localhost:30000";
    let scheme = url_scheme(raw).expect("borrowed scheme");
    assert_eq!(scheme, "HTTP");
    assert_eq!(scheme.as_ptr(), raw.as_ptr());

    assert_eq!(
        http_health_url("HTTP://localhost:30000").unwrap(),
        "HTTP://localhost:30000/health"
    );
    assert_eq!(
        http_health_url("HTTPS://example.com/").unwrap(),
        "HTTPS://example.com/health"
    );
    assert_eq!(
        grpc_reachable_url("GRPC://localhost:30001/").unwrap(),
        "GRPC://localhost:30001"
    );
    assert_eq!(
        grpc_reachable_url("GRPCS://localhost:30001/").unwrap(),
        "GRPCS://localhost:30001"
    );
    for grpc_url in ["GRPC://localhost:30001", "GRPCS://localhost:30001"] {
        let err = http_health_url(grpc_url).unwrap_err();
        assert!(err.contains("does not accept gRPC URL scheme:"), "{err}");
    }
    for http_url in ["HTTP://localhost:30000", "HTTPS://localhost:30000"] {
        let err = grpc_reachable_url(http_url).unwrap_err();
        assert!(err.contains("does not accept HTTP URL scheme:"), "{err}");
    }

    let unknown = grpc_reachable_url("FTP://user:secret@worker:3000").unwrap_err();
    assert!(!unknown.contains("secret"), "{unknown}");
    assert!(unknown.contains("'ftp'"), "{unknown}");

    let err = parsed_health_url("://host:8000").unwrap_err();
    assert!(err.contains("invalid URL"), "{err}");
}

#[tokio::test]
async fn probe_timeouts_cap_extreme_values_without_instant_overflow() {
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let connector = RecordingConnector {
        inner: ScriptedConnector::default().with_engine(RuntimeType::Vllm, engine),
        dial_timeouts: Arc::new(Mutex::new(Vec::new())),
    };
    try_grpc_reachable(&connector, "grpc://worker:9000", u64::MAX)
        .await
        .expect("capped u64::MAX gRPC probe succeeds");
    try_grpc_reachable(&connector, "grpc://worker:9000", 5)
        .await
        .expect("normal 5s gRPC probe succeeds");
    let answer = grpc_health_answer(
        &connector,
        "grpc://worker:9000",
        u64::MAX,
        RuntimeType::Vllm,
    )
    .await
    .expect("capped u64::MAX health answer succeeds");
    assert!(answer.healthy);

    let recorded = connector.dial_timeouts.lock().expect("lock").clone();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0], Duration::from_secs(946_080_000));
    assert_eq!(recorded[1], Duration::from_secs(5));

    let healthy = serve(health_answering(StatusCode::OK)).await;
    let client = worker_client();
    try_http_reachable(&healthy, u64::MAX, &client)
        .await
        .expect("capped u64::MAX HTTP probe succeeds");
    http_reachable_where_answered(&healthy, u64::MAX, &client, "tok")
        .await
        .expect("capped u64::MAX keyed HTTP probe succeeds");

    let keyless_500 = serve(axum::Router::new().route(
        "/health",
        axum::routing::get(|headers: http::HeaderMap| async move {
            if headers.contains_key(http::header::AUTHORIZATION) {
                StatusCode::OK
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }),
    ))
    .await;
    let err = http_reachable_where_answered(&keyless_500, 5, &client, "tok")
        .await
        .expect_err("keyless 500 must fail before sending credential");
    assert!(err.contains("500"), "{err}");

    assert_eq!(probe_timeout(u64::MAX), Duration::from_secs(946_080_000));
    assert_eq!(probe_timeout(42), Duration::from_secs(42));
}
