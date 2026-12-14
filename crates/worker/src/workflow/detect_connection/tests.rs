//! The connection detection's cases.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc,
};

use http::{header::AUTHORIZATION, HeaderMap, HeaderValue, StatusCode};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    connection::engine::HealthAnswer,
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    settings::RegistrationSettings,
    test_support::{RefusedAddress, ScriptedAnswers, ScriptedConnector},
    worker::{HttpPoolConfig, WorkerSpec},
    workflow::{
        host::testing::{registration_settings, ProbingHost},
        runtimes::GRPC_RUNTIMES,
    },
};

/// A host whose connector reaches no engine.
fn host(upstream_http2: bool) -> Arc<ProbingHost> {
    ProbingHost::new(upstream_http2, ScriptedConnector::default())
}

fn local_context(
    host: Arc<ProbingHost>,
    spec: WorkerSpec,
) -> WorkflowContext<WorkerRegistrationWorkflowData<ProbingHost>> {
    let mut data = WorkerRegistrationWorkflowData::new(
        spec,
        WorkerRegistrationMode::Upsert,
        host,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

fn is_retryable(error: &WorkflowError) -> bool {
    <DetectConnectionModeStep as StepExecutor<WorkerRegistrationWorkflowData<ProbingHost>>>::is_retryable(
        &DetectConnectionModeStep,
        error,
    )
}

/// axum::serve answers HTTP/1.1 and prior-knowledge h2c on one listener.
async fn spawn_dual_protocol_server() -> String {
    serve(axum::Router::new().route("/health", axum::routing::get(|| async { "ok" }))).await
}

/// [`spawn_dual_protocol_server`] for a worker whose health route asks for
/// `key`: it answers 401 to a request that does not carry the key as a
/// bearer token.
async fn spawn_keyed_server(key: &'static str) -> String {
    let health = move |headers: HeaderMap| async move {
        let sent = headers.get(AUTHORIZATION);
        let sent = sent.and_then(|value| value.to_str().ok());
        if sent == Some(format!("Bearer {key}").as_str()) {
            StatusCode::OK
        } else {
            StatusCode::UNAUTHORIZED
        }
    };
    serve(axum::Router::new().route("/health", axum::routing::get(health))).await
}

/// `app` served on a listener of its own, at the URL answered.
async fn serve(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    format!("http://{addr}")
}

/// HTTP/1.1-only server: drops a connection that opens with the HTTP/2
/// preface and answers every HTTP/1.1 request 200.
async fn spawn_http1_only_server() -> String {
    spawn_http1_only_server_asking(None).await
}

/// [`spawn_http1_only_server`] for a worker that asks for `key`, where it
/// is one: an HTTP/1.1 request that does not carry the key as a bearer
/// token is answered 401.
async fn spawn_http1_only_server_asking(key: Option<&'static str>) -> String {
    const OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    const REFUSED: &[u8] =
        b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    // A header's name is matched in any case, so the request's head is
    // read in lower case, and the key with it.
    let bearer = key.map(|key| format!("authorization: bearer {key}").to_ascii_lowercase());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let bearer = bearer.clone();
            #[expect(clippy::disallowed_methods, reason = "one task per test connection")]
            tokio::spawn(async move {
                let mut buf = [0u8; 1024];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                if buf[..n].starts_with(b"PRI * HTTP/2.0") {
                    return;
                }
                let head = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
                let keyed = bearer.is_none_or(|bearer| head.contains(&bearer));
                let _ = stream.write_all(if keyed { OK } else { REFUSED }).await;
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn negotiates_http2_with_a_dual_protocol_worker() {
    let url = spawn_dual_protocol_server().await;
    let host = host(true);
    let mut ctx = local_context(Arc::clone(&host), WorkerSpec::new(url));

    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Http));
    assert_eq!(ctx.data.http2, Some(true));
    let expected = host
        .worker_client_cache()
        .get(&HttpPoolConfig::default(), true)
        .unwrap();
    assert!(Arc::ptr_eq(
        ctx.data.http_client_handle.as_ref().unwrap(),
        &expected
    ));
}

#[tokio::test]
async fn falls_back_to_http1_when_the_worker_rejects_the_preface() {
    let url = spawn_http1_only_server().await;
    let host = host(true);
    let mut ctx = local_context(Arc::clone(&host), WorkerSpec::new(url));

    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.http2, Some(false));
    let expected = host
        .worker_client_cache()
        .get(&HttpPoolConfig::default(), false)
        .unwrap();
    assert!(Arc::ptr_eq(
        ctx.data.http_client_handle.as_ref().unwrap(),
        &expected
    ));
}

#[tokio::test]
async fn stays_on_http1_without_upstream_http2() {
    let url = spawn_dual_protocol_server().await;
    let mut ctx = local_context(host(false), WorkerSpec::new(url));

    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.http2, Some(false));
}

#[tokio::test]
async fn declared_http2_false_skips_negotiation() {
    let url = spawn_dual_protocol_server().await;
    let mut spec = WorkerSpec::new(url);
    spec.http_pool.http2 = Some(false);
    let mut ctx = local_context(host(true), spec);

    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.http2, Some(false));
}

#[tokio::test]
async fn declared_http2_true_fails_against_an_http1_worker() {
    let url = spawn_http1_only_server().await;
    let mut spec = WorkerSpec::new(url);
    spec.http_pool.http2 = Some(true);
    let mut ctx = local_context(host(false), spec);

    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .unwrap_err();

    assert!(matches!(err, WorkflowError::StepFailed { .. }), "{err:?}");
    assert_eq!(ctx.data.http2, None);
}

/// The step's lines and its failure message name the worker masked: a
/// worker registered with credentials at a port nobody listens on fails
/// its probe, and neither the failure message nor any line the step
/// wrote carries the credentials. The capture is the tracing subscriber
/// itself, so the rendering is read as a log reader would.
#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_probe_names_the_worker_masked_in_its_lines_and_its_message() {
    let refused = RefusedAddress::reserve();
    let port = refused.port();
    let url = format!("http://user:secret@127.0.0.1:{port}");
    let mut ctx = local_context(host(false), WorkerSpec::new(url));

    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .unwrap_err();

    let message = err.to_string();
    assert!(
        message.contains(&format!("http://***@127.0.0.1:{port}")),
        "{message}"
    );
    assert!(!message.contains("secret"), "{message}");
    assert!(!message.contains("user:"), "{message}");
    assert!(!logs_contain("secret"));
    assert!(!logs_contain("user:"));
    assert!(logs_contain(&format!("http://***@127.0.0.1:{port}")));
}

/// An engine whose health route asks for the worker's API key is reached:
/// each probe sends the key the registration states, as every later request
/// to the worker does. The three probes are the one of a fixed version and
/// the two a negotiation sends, and each row holds one of them. With no key
/// or with another the step fails as it did, by the status, and neither its
/// message nor a line it wrote holds a key. Both keys are made up.
#[tracing_test::traced_test]
#[tokio::test]
async fn an_engine_whose_health_asks_for_the_key_is_reached_with_it() {
    const KEY: &str = "made-up-key-of-this-case";
    const OTHER: &str = "another-made-up-key";
    let dual = spawn_keyed_server(KEY).await;
    let http1 = spawn_http1_only_server_asking(Some(KEY)).await;
    let keyed = |url: &str, key: Option<&str>| {
        let mut spec = WorkerSpec::new(url.to_owned());
        spec.api_key = key.map(str::to_owned);
        spec
    };

    for (row, url, upstream_http2, http2) in [
        ("the fixed probe", &dual, false, false),
        ("the negotiation's HTTP/2 probe", &dual, true, true),
        ("the negotiation's HTTP/1.1 probe", &http1, true, false),
    ] {
        let mut ctx = local_context(host(upstream_http2), keyed(url, Some(KEY)));
        let result = DetectConnectionModeStep.execute(&mut ctx).await;
        assert_eq!(result.expect(row), StepResult::Success, "{row}");
        assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Http));
        assert_eq!(ctx.data.http2, Some(http2), "{row}");
    }

    for key in [None, Some(OTHER)] {
        let mut ctx = local_context(host(true), keyed(&dual, key));
        let refused = DetectConnectionModeStep.execute(&mut ctx).await;
        let message = refused.expect_err("no worker is reached").to_string();
        assert!(message.contains("401"), "{message}");
        assert!(!message.contains(OTHER), "{message}");
    }
    assert!(!logs_contain(KEY));
    assert!(!logs_contain(OTHER));
}

#[tokio::test]
async fn bare_host_port_negotiates_too() {
    let url = spawn_dual_protocol_server().await;
    let bare = url.trim_start_matches("http://").to_string();
    let mut ctx = local_context(host(true), WorkerSpec::new(bare));

    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Http));
    assert_eq!(ctx.data.http2, Some(true));
}

/// A bare address that no HTTP server answers and a gRPC engine does is
/// detected as gRPC, through the host's connector, and settles no HTTP
/// version.
#[tokio::test]
async fn a_bare_address_only_a_grpc_engine_answers_is_detected_as_grpc() {
    let refused = RefusedAddress::reserve();
    let bare = format!("127.0.0.1:{}", refused.port());
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let connector = ScriptedConnector::default().with_engine(GRPC_RUNTIMES[0], engine);
    let mut ctx = local_context(ProbingHost::new(false, connector), WorkerSpec::new(bare));

    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();

    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Grpc));
    assert_eq!(ctx.data.http2, None);
    assert!(ctx.data.http_client_handle.is_none());
}

fn grpc_engine(healthy: bool) -> ScriptedConnector {
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy,
        message: String::new(),
    })));
    ScriptedConnector::default().with_engine(GRPC_RUNTIMES[0], engine)
}

/// The host's own key is withheld from a bare address that answers gRPC, which registers as
/// gRPC. A key given through the API is refused there, and the refusal is not retried.
#[tokio::test]
async fn a_bare_grpc_address_registers_without_the_hosts_key_and_refuses_an_api_key() {
    let refused = RefusedAddress::reserve();
    let mut spec = WorkerSpec::new(format!("127.0.0.1:{}", refused.port()));
    spec.api_key = Some("host-key".to_owned());
    for asker in [WorkerJobAsker::Startup, WorkerJobAsker::Discovery] {
        let host = ProbingHost::withholding_its_key(grpc_engine(true));
        let mut ctx = local_context(host, spec.clone());
        ctx.data.asker = asker;
        let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();
        assert_eq!(result, StepResult::Success);
        assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Grpc));
        assert_eq!(ctx.data.config.api_key, None);
    }
    for healthy in [true, false] {
        for (host, asker) in [
            (
                ProbingHost::withholding_its_key(grpc_engine(healthy)),
                WorkerJobAsker::Api,
            ),
            (
                ProbingHost::new(false, grpc_engine(healthy)),
                WorkerJobAsker::Discovery,
            ),
        ] {
            let mut ctx = local_context(host, spec.clone());
            ctx.data.asker = asker;
            let err = DetectConnectionModeStep
                .execute(&mut ctx)
                .await
                .expect_err("a required key cannot be sent over gRPC");
            assert!(
                err.to_string().contains(KEYED_GRPC_NEEDS_EXPLICIT_URL),
                "{err}"
            );
            assert!(!is_retryable(&err));
        }
    }
}

#[tokio::test]
async fn a_failed_bare_probe_explains_when_grpc_gets_a_key_and_still_retries() {
    let refused = RefusedAddress::reserve();
    for code in [tonic::Code::Unauthenticated, tonic::Code::Unavailable] {
        for key in [Some("worker-secret"), None] {
            let engine = Arc::new(ScriptedAnswers::answering_health(Err(code)));
            let connector = ScriptedConnector::default().with_engine(GRPC_RUNTIMES[0], engine);
            let mut spec = WorkerSpec::new(format!("127.0.0.1:{}", refused.port()));
            spec.api_key = key.map(str::to_owned);
            let mut ctx = local_context(ProbingHost::new(false, connector), spec);
            let err = DetectConnectionModeStep
                .execute(&mut ctx)
                .await
                .expect_err("both probes fail");
            let message = err.to_string();
            assert_eq!(message.contains("explicit grpc://"), key.is_some(), "{err}");
            assert!(!message.contains("worker-secret"), "{err}");
            assert!(is_retryable(&err));
        }
    }
}

#[tokio::test]
async fn neither_an_unhealthy_grpc_reply_nor_a_415_allows_sending_the_key() {
    let (sent, received) = mpsc::channel();
    let answer = move |headers: HeaderMap| {
        let _ = sent.send(headers.get(AUTHORIZATION).cloned());
        async { StatusCode::UNSUPPORTED_MEDIA_TYPE }
    };
    let base = serve(axum::Router::new().fallback(answer)).await;
    let mut spec = WorkerSpec::new(base.trim_start_matches("http://"));
    spec.api_key = Some("host-key".to_owned());
    let gateway = ProbingHost::withholding_its_key(grpc_engine(false));
    let mut ctx = local_context(gateway, spec.clone());
    ctx.data.asker = WorkerJobAsker::Discovery;

    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .expect_err("the engine is still loading");

    let requests: Vec<_> = received.try_iter().collect();
    assert_eq!(requests.len(), 0, "{requests:?}");
    assert!(err.to_string().contains("not healthy"), "{err}");
    assert_eq!(ctx.data.config.api_key.as_deref(), Some("host-key"));
    assert!(is_retryable(&err));

    let mut ctx = local_context(host(true), spec);
    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .expect_err("neither HTTP version identified a worker");
    assert!(err.to_string().contains("415"), "{err}");
    assert_eq!(received.try_iter().collect::<Vec<_>>(), [None, None]);
}

#[tokio::test]
async fn a_silent_port_gets_neither_the_key_nor_the_userinfo() {
    for userinfo in ["", "user:secret@"] {
        let heads = keyed_heads_of_a_silent_port(userinfo).await;
        assert!(!heads.is_empty());
        assert!(
            heads.iter().all(|head| !head.contains("authorization")),
            "{heads:?}"
        );
    }
}

/// The request heads a silent port receives during keyed registration, in lower case.
async fn keyed_heads_of_a_silent_port(userinfo: &str) -> Vec<String> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    let (heads, received) = mpsc::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "test server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).await.unwrap_or(0);
            let _ = heads.send(String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase());
        }
    });
    let mut spec = WorkerSpec::new(format!("{userinfo}{addr}"));
    spec.api_key = Some("host-key".to_owned());
    spec.health.timeout_secs = Some(1);
    let mut ctx = local_context(host(false), spec);

    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .unwrap_err();

    assert!(err.to_string().contains("gRPC not reachable"), "{err}");
    received.try_iter().collect()
}

/// When no health RPC answers, the HTTP response headers can still identify gRPC.
#[tokio::test]
async fn a_grpc_answer_at_a_bare_address_is_never_sent_a_credential() {
    for upstream_http2 in [false, true] {
        let (sent, received) = mpsc::channel();
        let answer = move |uri: http::Uri, headers: HeaderMap| {
            let _ = sent.send((uri.path_and_query().map(ToString::to_string), headers));
            async {
                (
                    StatusCode::OK,
                    [("content-type", "application/grpc"), ("grpc-status", "12")],
                )
            }
        };
        let base = serve(axum::Router::new().fallback(answer)).await;
        let addr = base.trim_start_matches("http://");
        let mut spec = WorkerSpec::new(format!("user:secret@{addr}"));
        spec.api_key = Some("host-key".to_owned());
        spec.health.timeout_secs = Some(1);
        let mut ctx = local_context(host(upstream_http2), spec);

        let err = DetectConnectionModeStep
            .execute(&mut ctx)
            .await
            .unwrap_err();

        assert!(err.to_string().contains("a gRPC server's"), "{err}");
        let requests: Vec<_> = received.try_iter().collect();
        assert!(!requests.is_empty(), "upstream_http2 {upstream_http2}");
        for (uri, headers) in &requests {
            assert_eq!(
                uri.as_deref(),
                Some("/health"),
                "upstream_http2 {upstream_http2}"
            );
            assert!(!headers.contains_key(AUTHORIZATION), "{headers:?}");
        }
    }
}

/// At a keyed bare address with a path, the keyed request goes to the route the keyless request
/// found an HTTP server at, `/health` joined to the path, as the worker's later health checks do.
/// A keyed bare address with a query or a fragment is refused before any request: the keyless
/// request may not carry either, so it could not show where the keyed one goes.
#[tokio::test]
async fn a_keyed_bare_address_sends_the_key_to_the_route_it_identified() {
    let (sent, received) = mpsc::channel();
    let answer = move |uri: http::Uri, headers: HeaderMap| {
        let _ = sent.send((
            uri.path_and_query().map(ToString::to_string),
            headers.get(AUTHORIZATION).cloned(),
        ));
        async { StatusCode::OK }
    };
    let base = serve(axum::Router::new().fallback(answer)).await;
    let addr = base.trim_start_matches("http://");
    let keyed_context = |url: String| {
        let mut spec = WorkerSpec::new(url);
        spec.api_key = Some("host-key".to_owned());
        spec.health.timeout_secs = Some(1);
        local_context(host(false), spec)
    };

    let mut ctx = keyed_context(format!("{addr}/prefix"));
    let result = DetectConnectionModeStep.execute(&mut ctx).await;
    assert_eq!(result.expect("registers"), StepResult::Success);
    let bearer = Some(HeaderValue::from_static("Bearer host-key"));
    let requests: Vec<_> = received.try_iter().collect();
    assert_eq!(
        requests,
        [
            (Some("/prefix/health".to_owned()), None),
            (Some("/prefix/health".to_owned()), bearer.clone()),
        ]
    );

    for url in [format!("{addr}/prefix?token=v"), format!("{addr}/prefix#v")] {
        let mut ctx = keyed_context(url.clone());
        let err = DetectConnectionModeStep
            .execute(&mut ctx)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("must name its transport"), "{err}");
        // Only plaintext gRPC supports a worker key.
        assert!(err.to_string().contains("grpc://"), "{err}");
        assert!(!err.to_string().contains("grpcs://"), "{err}");
        assert!(!is_retryable(&err));
        assert_eq!(received.try_iter().count(), 0, "{url}");
    }

    let mut ctx = keyed_context(format!("{base}/prefix?token=v"));
    let result = DetectConnectionModeStep.execute(&mut ctx).await;
    assert_eq!(
        result.expect("an explicit transport registers"),
        StepResult::Success
    );
    let requests: Vec<_> = received.try_iter().collect();
    assert_eq!(
        requests,
        [(Some("/prefix/health?token=v".to_owned()), bearer)]
    );
}

#[tokio::test]
async fn an_http_worker_keeps_its_prefix_and_query_after_registration() {
    use crate::workflow::{CreateLocalWorkerStep, DetectRuntimeStep, DiscoverMetadataStep};

    for (suffix, query) in [
        ("?token=v", "?token=v"),
        ("#local", ""),
        ("/?token=a%2Fb/", "?token=a%2Fb/"),
        ("?token=v#local", "?token=v"),
    ] {
        let answer = move |uri: http::Uri, headers: HeaderMap| async move {
            if uri.query() != query.strip_prefix('?')
                || headers.get(AUTHORIZATION) != Some(&HeaderValue::from_static("Bearer host-key"))
            {
                return (StatusCode::UNAUTHORIZED, "");
            }
            match uri.path() {
                "/prefix/health" | "/prefix/flush_cache" => (StatusCode::OK, ""),
                "/prefix/v1/models" => {
                    (StatusCode::OK, r#"{"data":[{"id":"m","owned_by":"vllm"}]}"#)
                }
                "/prefix/version" => (StatusCode::OK, r#"{"version":"1.2"}"#),
                _ => (StatusCode::NOT_FOUND, ""),
            }
        };
        let base = serve(axum::Router::new().fallback(answer)).await;
        let mut spec = WorkerSpec::new(format!("{base}/prefix{suffix}"));
        spec.api_key = Some("host-key".to_owned());
        let mut ctx = local_context(host(false), spec);

        DetectConnectionModeStep
            .execute(&mut ctx)
            .await
            .expect("health");
        DetectRuntimeStep.execute(&mut ctx).await.expect("models");
        DiscoverMetadataStep
            .execute(&mut ctx)
            .await
            .expect("metadata");
        let labels = &ctx.data.discovered_labels;
        assert_eq!(
            labels.get("served_model_name").map(String::as_str),
            Some("m")
        );
        assert_eq!(labels.get("version").map(String::as_str), Some("1.2"));
        CreateLocalWorkerStep
            .execute(&mut ctx)
            .await
            .expect("worker");
        let worker = &ctx.data.actual_workers.as_ref().expect("workers")[0];
        worker.check_health_async().await.expect("routine health");
        worker.flush_cache().await.expect("admin route");
        assert_eq!(
            worker.endpoint_url("/generate"),
            format!("{base}/prefix/generate{query}")
        );
        assert_eq!(
            worker.endpoint_url("get_model_info#local"),
            format!("{base}/prefix/get_model_info{query}")
        );
    }
}

/// A worker that speaks HTTP/2 prior knowledge alone and asks for the key registers from a
/// bare address under `upstream_http2`: the keyless request that finds an HTTP server there
/// goes over HTTP/2 too.
#[tokio::test]
async fn a_keyed_http2_only_worker_registers_from_a_bare_address() {
    const KEY: &str = "made-up-key-of-this-case";
    const PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
    let keyed = spawn_keyed_server(KEY).await;
    let upstream = keyed.trim_start_matches("http://").to_owned();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.expect("accept");
            let upstream = upstream.clone();
            #[expect(clippy::disallowed_methods, reason = "one task per test connection")]
            tokio::spawn(async move {
                let mut head = [0u8; PREFACE.len()];
                if stream.read_exact(&mut head).await.is_err() || head != *PREFACE {
                    return;
                }
                let mut server = tokio::net::TcpStream::connect(upstream)
                    .await
                    .expect("connect");
                server.write_all(&head).await.expect("forward");
                let _ = tokio::io::copy_bidirectional(&mut stream, &mut server).await;
            });
        }
    });
    let mut spec = WorkerSpec::new(addr.to_string());
    spec.api_key = Some(KEY.to_owned());
    let mut ctx = local_context(host(true), spec);

    let result = DetectConnectionModeStep.execute(&mut ctx).await;

    assert_eq!(result.expect("registers"), StepResult::Success);
    assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Http));
    assert_eq!(ctx.data.http2, Some(true));
}

/// An explicit gRPC address is asked over gRPC alone. With no engine that
/// answers there the step fails, and its message names the address masked.
#[tokio::test]
async fn an_explicit_grpc_address_no_engine_answers_at_fails_the_step() {
    let spec = WorkerSpec::new("grpc://user:secret@worker-a:9000");
    let mut ctx = local_context(host(false), spec);

    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .unwrap_err();

    let message = err.to_string();
    assert!(
        message.contains(
            "health check failed for explicitly configured worker URL grpc://***@worker-a:9000"
        ),
        "{message}"
    );
    assert!(message.contains("gRPC not reachable"), "{message}");
    assert!(!message.contains("secret"), "{message}");
    assert_eq!(ctx.data.connection_mode, None);
}

/// A host that requires TLS to its workers registers `grpcs://` workers
/// and no other. Every other address fails the step in the same words,
/// with its credential masked, before any dial: the health route of the
/// address and the host's connector both count none. A worker that is not
/// local is refused as well, though the step has nothing to detect for it.
#[tokio::test]
async fn a_host_that_requires_tls_registers_no_plaintext_worker_and_dials_none() {
    let asked = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&asked);
    let health = move || {
        counted.fetch_add(1, Ordering::SeqCst);
        async { "ok" }
    };
    let served = serve(axum::Router::new().route("/health", axum::routing::get(health))).await;
    let address = served.trim_start_matches("http://").to_string();
    let tls_only = || {
        ProbingHost::with_settings(
            RegistrationSettings {
                tls_only: true,
                ..registration_settings()
            },
            ScriptedConnector::default(),
        )
    };
    let is_retryable = |error: &WorkflowError| {
        <DetectConnectionModeStep as StepExecutor<WorkerRegistrationWorkflowData<ProbingHost>>>::is_retryable(
            &DetectConnectionModeStep,
            error,
        )
    };

    for (url, named) in [
        (format!("http://{address}"), format!("http://{address}")),
        (
            format!("grpc://user:secret@{address}"),
            format!("grpc://***@{address}"),
        ),
        (address.clone(), address.clone()),
        (format!("https://{address}"), format!("https://{address}")),
        (format!("tcp://{address}"), format!("tcp://{address}")),
        (
            "ipc:///run/engine.sock".to_string(),
            "ipc:///run/engine.sock".to_string(),
        ),
    ] {
        for (kind, key) in [
            (WorkerKind::Local, None),
            (WorkerKind::External, None),
            // The requirement refuses ahead of a key's own check, and of
            // the probes a keyed bare address is given.
            (WorkerKind::Local, Some("worker-key")),
        ] {
            let host = tls_only();
            let mut spec = WorkerSpec::new(url.clone());
            spec.api_key = key.map(str::to_owned);
            let mut ctx = local_context(Arc::clone(&host), spec);
            ctx.data.worker_kind = Some(kind);

            let refusal = DetectConnectionModeStep
                .execute(&mut ctx)
                .await
                .expect_err(&url);
            // The refusal stands at every attempt, so the step is not run
            // again: a start-up's worth of attempts would refuse the same
            // address each time.
            assert!(!is_retryable(&refusal), "{url}");
            let message = refusal.to_string();

            assert!(
                message.contains(&format!("worker {named}: {ONLY_GRPCS_WORKERS}")),
                "{message}"
            );
            assert!(!message.contains("secret"), "{message}");
            assert_eq!(host.connects(), 0, "{url}");
            assert_eq!(ctx.data.connection_mode, None, "{url}");
        }
    }
    assert_eq!(asked.load(Ordering::SeqCst), 0);

    // A grpcs:// worker passes the rule and is dialled: with no engine that
    // answers, the step fails for its health check.
    let host = tls_only();
    let mut ctx = local_context(
        Arc::clone(&host),
        WorkerSpec::new(format!("grpcs://{address}")),
    );
    let unanswered = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .expect_err("no engine answers");
    // An engine that is still starting answers a later attempt.
    assert!(is_retryable(&unanswered));
    let message = unanswered.to_string();
    assert!(!message.contains(ONLY_GRPCS_WORKERS), "{message}");
    assert!(message.contains("health check failed"), "{message}");
    assert!(host.connects() > 0);
}

#[tokio::test]
async fn an_invalid_grpc_key_stops_registration_before_any_probe() {
    for (key, valid) in [
        (None, true),
        (Some(""), true),
        (Some("made-up-key"), true),
        (Some("made-up-key\n"), false),
        (Some("made-up-key "), false),
        (Some("made-up-key\t"), false),
        (Some("made-up\u{7f}key"), false),
    ] {
        let mut spec = WorkerSpec::new("grpc://worker-a:9000");
        spec.api_key = key.map(str::to_owned);
        let host = ProbingHost::new(false, grpc_engine(true));
        let mut ctx = local_context(Arc::clone(&host), spec);
        let result = DetectConnectionModeStep.execute(&mut ctx).await;
        if valid {
            assert_eq!(result.expect("the engine answers"), StepResult::Success);
            assert!(host.connects() > 0);
        } else {
            assert_eq!(host.connects(), 0, "an invalid key reached the engine");
            let err = result.expect_err("the key cannot be sent");
            assert!(
                err.to_string().contains("cannot travel in a gRPC header"),
                "{err}"
            );
            assert!(!err.to_string().contains("made-up"), "{err}");
            assert!(!<DetectConnectionModeStep as StepExecutor<
                WorkerRegistrationWorkflowData<ProbingHost>,
            >>::is_retryable(
                &DetectConnectionModeStep, &err
            ));
        }
    }
}

#[tokio::test]
async fn https_inference_pool_probe_enforces_mtls_and_fails_closed_without_policy() {
    use std::collections::HashMap;

    use openssl::{
        asn1::Asn1Time,
        bn::BigNum,
        hash::MessageDigest,
        pkey::{PKey, Private},
        rsa::Rsa,
        x509::{
            extension::{BasicConstraints, ExtendedKeyUsage, KeyUsage, SubjectAlternativeName},
            X509Builder, X509NameBuilder, X509,
        },
    };
    use rustls::{
        crypto::ring,
        pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer},
        server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier},
        sign::CertifiedKey,
        RootCertStore, ServerConfig,
    };
    use tokio_rustls::TlsAcceptor;

    use crate::{
        connection::{
            backend_tls::BackendTlsPolicyConfig, client_factory::install_crypto_provider,
        },
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
    };

    fn make_ca(cn: &str) -> (X509, PKey<Private>, Vec<u8>) {
        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", cn).unwrap();
        let name = name.build();
        let mut builder = X509Builder::new().unwrap();
        builder.set_version(2).unwrap();
        let serial = BigNum::from_u32(1).unwrap().to_asn1_integer().unwrap();
        builder.set_serial_number(&serial).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(&name).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(7).unwrap())
            .unwrap();
        builder
            .append_extension(BasicConstraints::new().critical().ca().build().unwrap())
            .unwrap();
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .key_cert_sign()
                    .crl_sign()
                    .build()
                    .unwrap(),
            )
            .unwrap();
        builder.sign(&key, MessageDigest::sha256()).unwrap();
        let cert = builder.build();
        let pem = cert.to_pem().unwrap();
        (cert, key, pem)
    }

    fn issue_leaf(
        ca: &X509,
        ca_key: &PKey<Private>,
        cn: &str,
        server: bool,
        dns_san: Option<&str>,
    ) -> (X509, PKey<Private>) {
        let key = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let mut name = X509NameBuilder::new().unwrap();
        name.append_entry_by_text("CN", cn).unwrap();
        let name = name.build();
        let mut builder = X509Builder::new().unwrap();
        builder.set_version(2).unwrap();
        let serial = BigNum::from_u32(2).unwrap().to_asn1_integer().unwrap();
        builder.set_serial_number(&serial).unwrap();
        builder.set_subject_name(&name).unwrap();
        builder.set_issuer_name(ca.subject_name()).unwrap();
        builder.set_pubkey(&key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(7).unwrap())
            .unwrap();
        builder
            .append_extension(BasicConstraints::new().build().unwrap())
            .unwrap();
        builder
            .append_extension(
                KeyUsage::new()
                    .critical()
                    .digital_signature()
                    .key_encipherment()
                    .build()
                    .unwrap(),
            )
            .unwrap();
        let mut eku = ExtendedKeyUsage::new();
        if server {
            eku.server_auth();
        } else {
            eku.client_auth();
        }
        builder.append_extension(eku.build().unwrap()).unwrap();
        if let Some(dns) = dns_san {
            let mut san = SubjectAlternativeName::new();
            san.dns(dns);
            let ext = san.build(&builder.x509v3_context(Some(ca), None)).unwrap();
            builder.append_extension(ext).unwrap();
        }
        builder.sign(ca_key, MessageDigest::sha256()).unwrap();
        (builder.build(), key)
    }

    install_crypto_provider();
    let (server_ca, server_ca_key, server_ca_pem) = make_ca("pool-server-ca");
    let (client_ca, client_ca_key, client_ca_pem) = make_ca("pool-client-ca");
    let (wrong_ca, wrong_ca_key, _) = make_ca("untrusted-client-ca");

    // Server cert carries ONLY DNS SAN `pool-backend.internal` (no IP SAN),
    // proving BackendServerCertVerifier authenticates `sni_hostname` on Pod-IP URLs.
    let (server_cert, server_key) = issue_leaf(
        &server_ca,
        &server_ca_key,
        "pool-backend.internal",
        true,
        Some("pool-backend.internal"),
    );
    let server_cert_der = CertificateDer::from(server_cert.to_der().unwrap());
    let server_key_der =
        PrivateKeyDer::from_pem_slice(&server_key.private_key_to_pem_pkcs8().unwrap()).unwrap();

    #[derive(Debug)]
    struct RequireSniResolver {
        expected_sni: &'static str,
        key: Arc<CertifiedKey>,
    }

    impl ResolvesServerCert for RequireSniResolver {
        fn resolve(&self, client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
            (client_hello.server_name() == Some(self.expected_sni)).then(|| Arc::clone(&self.key))
        }
    }

    let provider = Arc::new(ring::default_provider());
    let signing_key = provider
        .key_provider
        .load_private_key(server_key_der)
        .unwrap();
    let certified = Arc::new(CertifiedKey::new(vec![server_cert_der], signing_key));

    let mut client_roots = RootCertStore::empty();
    for cert in CertificateDer::pem_slice_iter(&client_ca_pem) {
        client_roots.add(cert.unwrap()).unwrap();
    }
    let verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(client_roots), Arc::clone(&provider))
            .build()
            .unwrap();
    let server_cfg = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_client_cert_verifier(verifier)
        .with_cert_resolver(Arc::new(RequireSniResolver {
            expected_sni: "pool-backend.internal",
            key: certified,
        }));
    let acceptor = TlsAcceptor::from(Arc::new(server_cfg));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test mTLS server runs for the duration of the unit test"
    )]
    tokio::spawn(async move {
        const OK: &[u8] = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let acceptor = acceptor.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "one task per test TLS connection"
            )]
            tokio::spawn(async move {
                let Ok(mut tls) = acceptor.accept(stream).await else {
                    return;
                };
                let mut buf = [0u8; 1024];
                let _ = tls.read(&mut buf).await;
                let _ = tls.write_all(OK).await;
                let _ = tls.shutdown().await;
            });
        }
    });

    let pool_key = InferencePoolKey::new("ml", "mtls-pool").unwrap();
    let make_spec = || {
        let mut spec = WorkerSpec::new(format!("https://{addr}"));
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_string(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
        );
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_string(), pool_key.to_string());
        spec
    };

    // 1. Missing policy fails closed without contacting the server.
    let host = host(false);
    let mut ctx = local_context(Arc::clone(&host), make_spec());
    let err = DetectConnectionModeStep
        .execute(&mut ctx)
        .await
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("no BackendTLSPolicy for InferencePool ml/mtls-pool"),
        "{err}"
    );

    // 2. Wrong client cert fails the mTLS handshake.
    let (bad_client_cert, bad_client_key) =
        issue_leaf(&wrong_ca, &wrong_ca_key, "wrong-client", false, None);
    let mut bad_client_pem = bad_client_cert.to_pem().unwrap();
    bad_client_pem.extend(bad_client_key.private_key_to_pem_pkcs8().unwrap());
    host.pool_backend_tls().replace(HashMap::from([(
        pool_key.clone(),
        Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![server_ca_pem.clone()],
            sni_hostname: Some("pool-backend.internal".to_string()),
            client_identity: Some(bad_client_pem),
            ..BackendTlsPolicyConfig::default()
        }),
    )]));
    let mut ctx = local_context(Arc::clone(&host), make_spec());
    assert!(DetectConnectionModeStep.execute(&mut ctx).await.is_err());

    // 3. Valid CA + sni_hostname + trusted client identity succeeds over mTLS.
    let (good_client_cert, good_client_key) =
        issue_leaf(&client_ca, &client_ca_key, "smg-gateway", false, None);
    let mut good_client_pem = good_client_cert.to_pem().unwrap();
    good_client_pem.extend(good_client_key.private_key_to_pem_pkcs8().unwrap());
    host.pool_backend_tls().replace(HashMap::from([(
        pool_key.clone(),
        Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![server_ca_pem],
            sni_hostname: Some("pool-backend.internal".to_string()),
            client_identity: Some(good_client_pem),
            ..BackendTlsPolicyConfig::default()
        }),
    )]));
    let mut ctx = local_context(Arc::clone(&host), make_spec());
    let result = DetectConnectionModeStep.execute(&mut ctx).await.unwrap();
    assert_eq!(result, StepResult::Success);
    assert_eq!(ctx.data.connection_mode, Some(ConnectionMode::Http));
    assert!(ctx.data.http_client_handle.is_some());
    assert_eq!(
        ctx.data.http_request_base_url.as_deref(),
        Some(format!("https://pool-backend.internal:{}", addr.port()).as_str())
    );
}

#[tokio::test]
async fn superseded_pool_tls_and_plaintext_refusal_are_non_retryable() {
    use std::collections::HashMap;

    use crate::{
        connection::backend_tls::BackendTlsPolicyConfig,
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
        workflow::{
            detect_runtime::DetectRuntimeStep, discover_dp::DiscoverDpInfoStep,
            discover_metadata::DiscoverMetadataStep, host::testing::ProbingHost,
        },
    };

    let host = host(false);
    let pool_key = InferencePoolKey::new("ml", "llama").unwrap();
    let policy_b = Arc::new(BackendTlsPolicyConfig {
        ca_certificates: vec![b"ca-b".to_vec()],
        sni_hostname: Some("llama.ml.svc".to_string()),
        ..BackendTlsPolicyConfig::default()
    });
    host.pool_backend_tls()
        .replace(HashMap::from([(pool_key, Arc::clone(&policy_b))]));

    // 1. Queued https:// registration stamped for an old digest fails with a
    //    non-retryable error so discovery can immediately enqueue the new policy.
    let mut https_spec = WorkerSpec::new("https://127.0.0.1:9");
    https_spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    https_spec
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    let mut https_ctx = local_context(Arc::clone(&host), https_spec);
    https_ctx.data.expected_pool_tls_digest = Some([0x11; 32]);
    let err = DetectConnectionModeStep
        .execute(&mut https_ctx)
        .await
        .expect_err("superseded digest must fail closed");
    assert!(
        !is_retryable(&err),
        "superseded digest error must be non-retryable: {err:?}"
    );

    // 2. Queued plaintext http:// InferencePool registration is refused with a
    //    non-retryable error once the pool requires TLS (never dials plaintext).
    let mut http_spec = WorkerSpec::new("http://127.0.0.1:9");
    http_spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    http_spec
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    let mut http_ctx = local_context(Arc::clone(&host), http_spec);
    let plain_err = DetectConnectionModeStep
        .execute(&mut http_ctx)
        .await
        .expect_err("plaintext InferencePool probe must fail closed when pool requires TLS");
    assert!(
        !is_retryable(&plain_err),
        "plaintext-refused-under-TLS error must be non-retryable: {plain_err:?}"
    );

    // 3. Queued plaintext grpc:// InferencePool registration is also refused
    //    with a non-retryable error when the pool is not explicitly plaintext.
    let mut grpc_spec = WorkerSpec::new("grpc://127.0.0.1:9");
    grpc_spec.labels.insert(
        DISCOVERY_PROVIDER_LABEL.to_string(),
        INFERENCE_POOL_DISCOVERY_PROVIDER.to_string(),
    );
    grpc_spec
        .labels
        .insert(INFERENCE_POOL_LABEL.to_string(), "ml/llama".to_string());
    let mut grpc_ctx = local_context(Arc::clone(&host), grpc_spec);
    let grpc_err = DetectConnectionModeStep
        .execute(&mut grpc_ctx)
        .await
        .expect_err(
            "plaintext gRPC InferencePool probe must fail closed when pool is not plaintext",
        );
    assert!(
        !is_retryable(&grpc_err),
        "gRPC plaintext-refused error must be non-retryable: {grpc_err:?}"
    );

    // 4. Down-pipeline steps (DetectRuntimeStep, DiscoverMetadataStep,
    //    DiscoverDpInfoStep) also treat superseded guard errors as non-retryable.
    assert!(!<DetectRuntimeStep as StepExecutor<
        WorkerRegistrationWorkflowData<ProbingHost>,
    >>::is_retryable(&DetectRuntimeStep, &err));
    assert!(!<DiscoverMetadataStep as StepExecutor<
        WorkerRegistrationWorkflowData<ProbingHost>,
    >>::is_retryable(&DiscoverMetadataStep, &err));
    assert!(!<DiscoverDpInfoStep as StepExecutor<
        WorkerRegistrationWorkflowData<ProbingHost>,
    >>::is_retryable(&DiscoverDpInfoStep, &err));

    // 5. Transient probe failures remain retryable.
    let transient = WorkflowError::StepFailed {
        step_id: StepId::new(DETECT_CONNECTION_MODE_STEP),
        message: "HTTP health check failed: connection refused".to_string(),
    };
    assert!(is_retryable(&transient));
}
