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
fn malformed_leading_schemes_are_rejected_while_schemeless_urls_pass() {
    for malformed in [
        "://host:8000",
        "123://host:8000",
        "10.0.0.5://x",
        "127.0.0.1://evil:8000",
        "2130706433://host:8000",
        "+http://host:8000",
        "-grpc://host:8000",
        ".http://host:8000",
        "http$://host:8000",
        "127.0.0.1:8000://evil",
    ] {
        assert_eq!(url_scheme(malformed), UrlScheme::Invalid, "{malformed}");
        let http_err = http_health_url(malformed)
            .expect_err(&format!("http_health_url must reject {malformed}"));
        assert!(http_err.contains("malformed URL scheme"), "{http_err}");
        let parsed_err = parsed_health_url(malformed)
            .expect_err(&format!("parsed_health_url must reject {malformed}"));
        assert!(parsed_err.contains("malformed URL scheme"), "{parsed_err}");
        let grpc_err = grpc_reachable_url(malformed)
            .expect_err(&format!("grpc_reachable_url must reject {malformed}"));
        assert!(grpc_err.contains("malformed URL scheme"), "{grpc_err}");
    }

    for secret_malformed in [
        "://user:secret@host:8000",
        "123://user:secret@host:8000",
        "+http://user:secret@host:8000",
        "http$://user:secret@host:8000",
        "user:secret@://evil:8000",
    ] {
        for err in [
            http_health_url(secret_malformed).unwrap_err(),
            grpc_reachable_url(secret_malformed).unwrap_err(),
        ] {
            assert!(err.contains("malformed URL scheme"), "{err}");
            assert!(!err.contains("secret"), "{err}");
            assert!(!err.contains("user"), "{err}");
        }
    }

    for (schemeless, want_http, want_grpc) in [
        (
            "localhost:8000",
            "http://localhost:8000/health",
            "grpc://localhost:8000",
        ),
        (
            "10.0.0.11:8000/a://b",
            "http://10.0.0.11:8000/a://b/health",
            "grpc://10.0.0.11:8000/a://b",
        ),
        (
            "user:secret@10.0.0.11:8000/a://b",
            "http://user:secret@10.0.0.11:8000/a://b/health",
            "grpc://user:secret@10.0.0.11:8000/a://b",
        ),
        (
            "decode.internal:8000?next=http://x",
            "http://decode.internal:8000/health?next=http://x",
            "grpc://decode.internal:8000?next=http://x",
        ),
        (
            "decode.internal:8000#http://x",
            "http://decode.internal:8000/health",
            "grpc://decode.internal:8000#http://x",
        ),
    ] {
        assert_eq!(url_scheme(schemeless), UrlScheme::None, "{schemeless}");
        assert_eq!(http_health_url(schemeless).as_deref(), Ok(want_http));
        assert_eq!(grpc_reachable_url(schemeless).as_deref(), Ok(want_grpc));
    }

    let raw = "HTTP://localhost:30000";
    let UrlScheme::Valid(scheme) = url_scheme(raw) else {
        panic!("expected borrowed Valid scheme");
    };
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
}

#[tokio::test]
async fn grpc_probe_rejects_malformed_schemes_before_dialing() {
    let connector = RecordingConnector {
        inner: ScriptedConnector::default(),
        dial_timeouts: Arc::new(Mutex::new(Vec::new())),
    };
    for malformed in ["://host:8000", "123://host:8000", "+http://host:8000"] {
        let err = try_grpc_reachable(&connector, malformed, 5)
            .await
            .expect_err(&format!("try_grpc_reachable must reject {malformed}"));
        assert!(err.contains("malformed URL scheme"), "{err}");
    }
    assert!(connector.dial_timeouts.lock().expect("lock").is_empty());
}

#[tokio::test]
async fn probe_timeouts_are_capped_at_thirty_years() {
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

    assert_eq!(probe_timeout(u64::MAX), Duration::from_secs(946_080_000));
    assert_eq!(
        probe_timeout(MAX_PROBE_TIMEOUT_SECS + 1),
        Duration::from_secs(946_080_000)
    );
    assert_eq!(probe_timeout(42), Duration::from_secs(42));
}

#[tokio::test]
async fn http_reachable_where_answered_rejects_keyless_500_before_sending_key() {
    let client = worker_client();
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
}
