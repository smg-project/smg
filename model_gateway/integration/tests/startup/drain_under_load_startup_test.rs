//! Drives the built `smg-test-gateway` binary through SIGTERM under active HTTP load
//! and checks the five drain promises plus over-grace stream truncation.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "startup integration test helpers panic to fail the test"
)]

use std::{
    convert::Infallible,
    fs::{self, File},
    net::SocketAddr,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    extract::State,
    http::StatusCode,
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use smg::middleware::shutdown_notice::SERVER_SHUTTING_DOWN_CODE;
use tokio::{
    net::TcpListener,
    sync::{oneshot, Notify, Semaphore},
};

use crate::{
    common::wait_until,
    gateway_launch::{base_args, free_ports, log_with_line, request, serial, EXIT_TIMEOUT, IP},
};

const MODEL: &str = "mock-model";
const DRAINABLE_CHAT_COUNT: usize = 4;
const DRAINABLE_MESSAGES_COUNT: usize = 2;
const SHORT_STREAM_COUNT: usize = 2;
const LONG_STREAM_COUNT: usize = 1;
const HELD_CHAT_COUNT: usize = 1;
const HELD_MESSAGES_COUNT: usize = 1;
const TOTAL_LOAD_REQUESTS: usize = DRAINABLE_CHAT_COUNT
    + DRAINABLE_MESSAGES_COUNT
    + SHORT_STREAM_COUNT
    + LONG_STREAM_COUNT
    + HELD_CHAT_COUNT
    + HELD_MESSAGES_COUNT;
const IO_TIMEOUT: Duration = Duration::from_secs(20);

struct Gate {
    open: AtomicBool,
    notify: Notify,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn open(&self) {
        self.open.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    async fn wait(&self) {
        while !self.open.load(Ordering::Acquire) {
            let notified = self.notify.notified();
            if self.open.load(Ordering::Acquire) {
                break;
            }
            notified.await;
        }
    }
}

struct MockState {
    drainable_arrived: Semaphore,
    held_arrived: Semaphore,
    release_drainable: Gate,
    release_held: Gate,
}

impl MockState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            drainable_arrived: Semaphore::new(0),
            held_arrived: Semaphore::new(0),
            release_drainable: Gate::new(),
            release_held: Gate::new(),
        })
    }
}

struct GatewayProcess {
    child: Child,
    log: PathBuf,
}

impl GatewayProcess {
    fn spawn(args: &[String], log: &Path) -> Self {
        let file = File::create(log).expect("create gateway log file");
        let child = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args(args)
            .env_remove("RUST_LOG")
            .stdin(Stdio::null())
            .stdout(Stdio::from(
                file.try_clone().expect("clone gateway log handle"),
            ))
            .stderr(Stdio::from(file))
            .spawn()
            .expect("spawn smg-test-gateway");
        Self {
            child,
            log: log.to_path_buf(),
        }
    }

    fn send_sigterm(&self) {
        let status = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .expect("invoke kill -TERM");
        assert!(status.success(), "kill -TERM failed with {status}");
    }

    fn log_text(&self) -> String {
        fs::read_to_string(&self.log).unwrap_or_default()
    }
}

impl Drop for GatewayProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct UnaryOutcome {
    status: u16,
    error_code_header: Option<String>,
    body: Value,
}

struct StreamOutcome {
    status: u16,
    body: String,
    transport_error: Option<String>,
}

struct LogCounts {
    started: usize,
    answered: usize,
    status_200: usize,
    status_503: usize,
}

async fn start_mock_worker(state: Arc<MockState>) -> (u16, oneshot::Sender<()>) {
    let listener = TcpListener::bind((IP, 0))
        .await
        .expect("bind mock HTTP worker");
    let port = listener
        .local_addr()
        .expect("mock worker local addr")
        .port();
    let app = Router::new()
        .route("/health", get(|| async { (StatusCode::OK, "OK") }))
        .route("/health_generate", get(|| async { (StatusCode::OK, "OK") }))
        .route(
            "/server_info",
            get(|| async { Json(json!({ "model_path": MODEL })) }),
        )
        .route(
            "/get_server_info",
            get(|| async { Json(json!({ "model_path": MODEL })) }),
        )
        .route(
            "/model_info",
            get(|| async { Json(json!({ "model_path": MODEL, "is_generation": true })) }),
        )
        .route(
            "/get_model_info",
            get(|| async { Json(json!({ "model_path": MODEL, "is_generation": true })) }),
        )
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "object": "list",
                    "data": [{ "id": MODEL, "object": "model" }]
                }))
            }),
        )
        .route("/v1/chat/completions", post(mock_chat))
        .route("/v1/messages", post(mock_messages))
        .with_state(state);
    let (stop_tx, stop_rx) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "mock worker server runs for the duration of this test and stops via stop_tx"
    )]
    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .await;
    });
    (port, stop_tx)
}

fn prompt_tag(body: &Value) -> &str {
    body.get("messages")
        .and_then(|m| m.get(0))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("")
}

fn chat_chunk(content: &str, finish_reason: Option<&str>) -> String {
    json!({
        "id": "chatcmpl-drain",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": content },
            "finish_reason": finish_reason
        }]
    })
    .to_string()
}

async fn mock_chat(State(state): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    match prompt_tag(&body) {
        "drain-ok" => {
            state.drainable_arrived.add_permits(1);
            state.release_drainable.wait().await;
            Json(json!({
                "id": "chatcmpl-drain",
                "object": "chat.completion",
                "created": 0,
                "model": MODEL,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "drained" },
                    "finish_reason": "stop"
                }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
            }))
            .into_response()
        }
        "short-stream" => {
            let stream = async_stream_events(state, "short-first", Some("short-final"), true);
            Sse::new(stream).into_response()
        }
        "long-stream" => {
            let stream = async_stream_events(state, "long-first", None, false);
            Sse::new(stream).into_response()
        }
        "hold-past-grace" => {
            state.held_arrived.add_permits(1);
            state.release_held.wait().await;
            StatusCode::OK.into_response()
        }
        other => (StatusCode::BAD_REQUEST, format!("unexpected tag: {other}")).into_response(),
    }
}

fn async_stream_events(
    state: Arc<MockState>,
    first: &'static str,
    final_piece: Option<&'static str>,
    release_with_drainable: bool,
) -> impl futures_util::Stream<Item = Result<Event, Infallible>> {
    futures_util::stream::unfold(0u8, move |step| {
        let state = Arc::clone(&state);
        async move {
            match step {
                0 => Some((Ok(Event::default().data(chat_chunk(first, None))), 1)),
                1 => {
                    if release_with_drainable {
                        state.release_drainable.wait().await;
                    } else {
                        state.release_held.wait().await;
                    }
                    let piece = final_piece?;
                    Some((
                        Ok(Event::default().data(chat_chunk(piece, Some("stop")))),
                        2,
                    ))
                }
                2 => Some((Ok(Event::default().data("[DONE]")), 3)),
                _ => None,
            }
        }
    })
}

async fn mock_messages(State(state): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
    match prompt_tag(&body) {
        "drain-ok" => {
            state.drainable_arrived.add_permits(1);
            state.release_drainable.wait().await;
            Json(json!({
                "id": "msg_drain",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [{ "type": "text", "text": "drained" }],
                "stop_reason": "end_turn",
                "usage": { "input_tokens": 1, "output_tokens": 1 }
            }))
            .into_response()
        }
        "hold-past-grace" => {
            state.held_arrived.add_permits(1);
            state.release_held.wait().await;
            StatusCode::OK.into_response()
        }
        other => (StatusCode::BAD_REQUEST, format!("unexpected tag: {other}")).into_response(),
    }
}

fn chat_payload(tag: &str, stream: bool) -> Value {
    json!({
        "model": MODEL,
        "messages": [{ "role": "user", "content": tag }],
        "stream": stream
    })
}

fn messages_payload(tag: &str) -> Value {
    json!({
        "model": MODEL,
        "max_tokens": 16,
        "messages": [{ "role": "user", "content": tag }]
    })
}

fn spawn_unary(
    client: Client,
    url: String,
    payload: Value,
    anthropic_version: bool,
) -> tokio::task::JoinHandle<Result<UnaryOutcome, String>> {
    #[expect(
        clippy::disallowed_methods,
        reason = "in-flight load task awaited before test exit"
    )]
    tokio::spawn(async move {
        let mut req = client.post(&url).json(&payload);
        if anthropic_version {
            req = req.header("anthropic-version", "2023-06-01");
        }
        let resp = req.send().await.map_err(|e| format!("send {url}: {e}"))?;
        let status = resp.status().as_u16();
        let error_code_header = resp
            .headers()
            .get("x-smg-error-code")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| format!("body {url} (status {status}): {e}"))?;
        let body = serde_json::from_slice(&bytes)
            .unwrap_or_else(|_| json!({ "raw": String::from_utf8_lossy(&bytes).into_owned() }));
        Ok(UnaryOutcome {
            status,
            error_code_header,
            body,
        })
    })
}

fn spawn_stream(
    client: Client,
    url: String,
    tag: &'static str,
    first_marker: &'static str,
) -> (
    oneshot::Receiver<()>,
    tokio::task::JoinHandle<Result<StreamOutcome, String>>,
) {
    let (seen_tx, seen_rx) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "in-flight streaming load task awaited before test exit"
    )]
    let handle = tokio::spawn(async move {
        let mut seen_tx = Some(seen_tx);
        let resp = client
            .post(&url)
            .json(&chat_payload(tag, true))
            .send()
            .await
            .map_err(|e| format!("send stream {tag}: {e}"))?;
        let status = resp.status().as_u16();
        let mut stream = resp.bytes_stream();
        let mut collected = Vec::new();
        let mut transport_error = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    collected.extend_from_slice(&chunk);
                    if seen_tx.is_some()
                        && String::from_utf8_lossy(&collected).contains(first_marker)
                    {
                        if let Some(tx) = seen_tx.take() {
                            let _ = tx.send(());
                        }
                    }
                }
                Err(e) => {
                    transport_error = Some(e.to_string());
                    break;
                }
            }
        }
        Ok(StreamOutcome {
            status,
            body: String::from_utf8_lossy(&collected).into_owned(),
            transport_error,
        })
    });
    (seen_rx, handle)
}

fn assert_draining_probes(addr: SocketAddr, label: &str) {
    let (readiness_status, readiness_body) = request(addr, "GET", "/readiness", None, None)
        .unwrap_or_else(|| panic!("{label}: /readiness did not answer after SIGTERM"));
    assert_eq!(
        readiness_status, 503,
        "{label}: /readiness must return 503 on first probe after SIGTERM, got {readiness_status} ({readiness_body})"
    );
    assert!(
        readiness_body.contains("draining"),
        "{label}: /readiness 503 body should report draining, got {readiness_body}"
    );
    let (health_status, _) = request(addr, "GET", "/health", None, None)
        .unwrap_or_else(|| panic!("{label}: /health did not answer after SIGTERM"));
    assert_eq!(
        health_status, 200,
        "{label}: /health must stay 200 during drain"
    );
    let (liveness_status, _) = request(addr, "GET", "/liveness", None, None)
        .unwrap_or_else(|| panic!("{label}: /liveness did not answer after SIGTERM"));
    assert_eq!(
        liveness_status, 200,
        "{label}: /liveness must stay 200 during drain"
    );
}

fn count_serving_logs(log: &str) -> LogCounts {
    let mut counts = LogCounts {
        started: 0,
        answered: 0,
        status_200: 0,
        status_503: 0,
    };
    for line in log.lines() {
        let Ok(entry) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let path = entry
            .pointer("/span/path")
            .and_then(Value::as_str)
            .unwrap_or("");
        if path != "/v1/chat/completions" && path != "/v1/messages" {
            continue;
        }
        match entry.get("target").and_then(Value::as_str) {
            Some("smg::request") => counts.started += 1,
            Some("smg::response") => {
                counts.answered += 1;
                match entry.pointer("/span/status_code").and_then(Value::as_u64) {
                    Some(200) => counts.status_200 += 1,
                    Some(503) => counts.status_503 += 1,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    counts
}

fn metric_sum(scrape: &str, name: &str, required_labels: &[&str]) -> u64 {
    scrape
        .lines()
        .filter(|line| line.starts_with(name) && required_labels.iter().all(|l| line.contains(l)))
        .filter_map(|line| line.split_whitespace().last()?.parse::<f64>().ok())
        .map(|v| v.round() as u64)
        .sum()
}

async fn wait_ready(gateway: &mut GatewayProcess, http_addr: SocketAddr, probe_addr: SocketAddr) {
    wait_until("gateway readiness before SIGTERM", EXIT_TIMEOUT, || {
        if let Some(status) = gateway.child.try_wait().expect("poll gateway startup") {
            panic!(
                "gateway exited ({status}) before becoming ready\n{}",
                gateway.log_text()
            );
        }
        let main_ready =
            request(http_addr, "GET", "/readiness", None, None).is_some_and(|(s, _)| s == 200);
        let probe_ready =
            request(probe_addr, "GET", "/readiness", None, None).is_some_and(|(s, _)| s == 200);
        main_ready && probe_ready
    })
    .await;
}

async fn run_drain_under_load() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let state = MockState::new();
    let (worker_port, worker_stop) = start_mock_worker(Arc::clone(&state)).await;

    let [http_port, metrics_port, probe_port] = free_ports::<3>();
    let http_addr = SocketAddr::from((IP, http_port));
    let metrics_addr = SocketAddr::from((IP, metrics_port));
    let probe_addr = SocketAddr::from((IP, probe_port));

    let mut args = base_args(http_port, metrics_port);
    args.extend([
        "--worker-urls".to_string(),
        format!("http://{IP}:{worker_port}"),
        "--health-check-port".to_string(),
        probe_port.to_string(),
        "--shutdown-grace-period-secs".to_string(),
        "6".to_string(),
        "--shutdown-settle-secs".to_string(),
        "2".to_string(),
        "--log-json".to_string(),
    ]);

    let mut gateway = GatewayProcess::spawn(&args, &dir.path().join("gateway.log"));
    wait_ready(&mut gateway, http_addr, probe_addr).await;

    let client = smg::server::http_client_builder()
        .no_proxy()
        .timeout(IO_TIMEOUT)
        .build()
        .expect("build HTTP client");
    let chat_url = format!("http://{http_addr}/v1/chat/completions");
    let messages_url = format!("http://{http_addr}/v1/messages");

    let mut drainable_chat = Vec::with_capacity(DRAINABLE_CHAT_COUNT);
    for _ in 0..DRAINABLE_CHAT_COUNT {
        drainable_chat.push(spawn_unary(
            client.clone(),
            chat_url.clone(),
            chat_payload("drain-ok", false),
            false,
        ));
    }
    let mut drainable_messages = Vec::with_capacity(DRAINABLE_MESSAGES_COUNT);
    for _ in 0..DRAINABLE_MESSAGES_COUNT {
        drainable_messages.push(spawn_unary(
            client.clone(),
            messages_url.clone(),
            messages_payload("drain-ok"),
            true,
        ));
    }
    let mut short_seen = Vec::with_capacity(SHORT_STREAM_COUNT);
    let mut short_streams = Vec::with_capacity(SHORT_STREAM_COUNT);
    for _ in 0..SHORT_STREAM_COUNT {
        let (seen, handle) = spawn_stream(
            client.clone(),
            chat_url.clone(),
            "short-stream",
            "short-first",
        );
        short_seen.push(seen);
        short_streams.push(handle);
    }
    let (long_seen, long_stream) = spawn_stream(
        client.clone(),
        chat_url.clone(),
        "long-stream",
        "long-first",
    );
    let held_chat = spawn_unary(
        client.clone(),
        chat_url,
        chat_payload("hold-past-grace", false),
        false,
    );
    let held_messages = spawn_unary(
        client.clone(),
        messages_url,
        messages_payload("hold-past-grace"),
        true,
    );

    let drainable_total = (DRAINABLE_CHAT_COUNT + DRAINABLE_MESSAGES_COUNT) as u32;
    let held_total = (HELD_CHAT_COUNT + HELD_MESSAGES_COUNT) as u32;
    tokio::time::timeout(IO_TIMEOUT, async {
        state
            .drainable_arrived
            .acquire_many(drainable_total)
            .await
            .expect("drainable semaphore open")
            .forget();
        state
            .held_arrived
            .acquire_many(held_total)
            .await
            .expect("held semaphore open")
            .forget();
        for rx in short_seen {
            rx.await
                .expect("short stream emitted first chunk before SIGTERM");
        }
        long_seen
            .await
            .expect("long stream emitted first chunk before SIGTERM");
    })
    .await
    .expect("all load requests reached in-flight state before SIGTERM");

    gateway.send_sigterm();

    // Wait for the log emitted immediately after begin_drain() so the first probe exercises the
    // draining state rather than OS signal-delivery latency.
    log_with_line(
        &gateway.log,
        "Keeping listener open during load-balancer propagation window",
        EXIT_TIMEOUT,
    )
    .unwrap_or_else(|log| panic!("gateway did not enter settle window after SIGTERM\n{log}"));

    assert_draining_probes(http_addr, "main listener");
    assert_draining_probes(probe_addr, "probe listener");

    state.release_drainable.open();

    for handle in drainable_chat {
        let out = tokio::time::timeout(IO_TIMEOUT, handle)
            .await
            .expect("drainable chat timed out")
            .expect("drainable chat task panicked")
            .expect("drainable chat request failed");
        assert_eq!(
            out.status, 200,
            "drainable chat must answer 200: {}",
            out.body
        );
        assert_eq!(out.body["choices"][0]["message"]["content"], "drained");
    }
    for handle in drainable_messages {
        let out = tokio::time::timeout(IO_TIMEOUT, handle)
            .await
            .expect("drainable messages timed out")
            .expect("drainable messages task panicked")
            .expect("drainable messages request failed");
        assert_eq!(
            out.status, 200,
            "drainable messages must answer 200: {}",
            out.body
        );
        assert_eq!(out.body["content"][0]["text"], "drained");
    }
    for handle in short_streams {
        let out = tokio::time::timeout(IO_TIMEOUT, handle)
            .await
            .expect("short stream timed out")
            .expect("short stream task panicked")
            .expect("short stream request failed");
        assert_eq!(out.status, 200, "short stream must return 200");
        assert!(
            out.transport_error.is_none(),
            "short stream must reach EOF cleanly, got {:?}",
            out.transport_error
        );
        assert!(
            out.body.contains("short-first")
                && out.body.contains("short-final")
                && out.body.contains("[DONE]"),
            "short stream body incomplete: {}",
            out.body
        );
    }

    let completed_200_expected =
        (DRAINABLE_CHAT_COUNT + DRAINABLE_MESSAGES_COUNT + SHORT_STREAM_COUNT) as u64;
    wait_until("Prometheus drained response counts", IO_TIMEOUT, || {
        let Some((_, metrics_body)) = request(metrics_addr, "GET", "/metrics", None, None) else {
            return false;
        };
        let metric_requests = metric_sum(
            &metrics_body,
            "smg_http_requests_total{",
            &["path=\"/v1/chat/completions\""],
        ) + metric_sum(
            &metrics_body,
            "smg_http_requests_total{",
            &["path=\"/v1/messages\""],
        );
        let metric_responses_200 = metric_sum(
            &metrics_body,
            "smg_http_responses_total{",
            &["path=\"/v1/chat/completions\"", "status_code=\"200\""],
        ) + metric_sum(
            &metrics_body,
            "smg_http_responses_total{",
            &["path=\"/v1/messages\"", "status_code=\"200\""],
        );
        metric_requests == TOTAL_LOAD_REQUESTS as u64
            && metric_responses_200 == completed_200_expected
    })
    .await;

    let held_chat_out = tokio::time::timeout(IO_TIMEOUT, held_chat)
        .await
        .expect("held chat timed out")
        .expect("held chat task panicked")
        .expect("held chat must receive a 503 response rather than a closed connection");
    assert_eq!(
        held_chat_out.status, 503,
        "held OpenAI request must answer 503: {}",
        held_chat_out.body
    );
    assert_eq!(
        held_chat_out.error_code_header.as_deref(),
        Some(SERVER_SHUTTING_DOWN_CODE),
        "held OpenAI response missing x-smg-error-code"
    );
    assert_eq!(
        held_chat_out.body["error"]["code"], SERVER_SHUTTING_DOWN_CODE,
        "held OpenAI body must carry server_shutting_down: {}",
        held_chat_out.body
    );

    let held_messages_out = tokio::time::timeout(IO_TIMEOUT, held_messages)
        .await
        .expect("held messages timed out")
        .expect("held messages task panicked")
        .expect("held messages must receive a 503 response rather than a closed connection");
    assert_eq!(
        held_messages_out.status, 503,
        "held Messages request must answer 503: {}",
        held_messages_out.body
    );
    assert_eq!(
        held_messages_out.error_code_header.as_deref(),
        Some(SERVER_SHUTTING_DOWN_CODE),
        "held Messages response missing x-smg-error-code"
    );
    assert_eq!(
        held_messages_out.body["type"], "error",
        "held Messages body must use Anthropic error envelope: {}",
        held_messages_out.body
    );
    assert_eq!(
        held_messages_out.body["error"]["type"], "overloaded_error",
        "held Messages 503 must map to overloaded_error: {}",
        held_messages_out.body
    );
    assert!(
        held_messages_out.body["error"].get("code").is_none(),
        "held Messages envelope must not expose OpenAI error.code: {}",
        held_messages_out.body
    );

    let long_out = tokio::time::timeout(IO_TIMEOUT, long_stream)
        .await
        .expect("long stream timed out")
        .expect("long stream task panicked")
        .expect("long stream failed before response headers");
    assert_eq!(long_out.status, 200, "long stream starts with HTTP 200");
    assert!(
        long_out.body.contains("long-first"),
        "long stream must deliver its pre-SIGTERM chunk: {}",
        long_out.body
    );
    assert!(
        !long_out.body.contains("long-final") && !long_out.body.contains("[DONE]"),
        "long stream exceeding grace must end truncated without a closing marker: {}",
        long_out.body
    );

    let mut exit_status = None;
    wait_until("gateway exit after SIGTERM", EXIT_TIMEOUT, || {
        if let Some(status) = gateway.child.try_wait().expect("poll gateway exit") {
            exit_status = Some(status);
            true
        } else {
            false
        }
    })
    .await;
    let status = exit_status.expect("gateway exited");
    assert_eq!(
        status.code(),
        Some(0),
        "gateway must exit with status 0 after SIGTERM drain, got {status}\n{}",
        gateway.log_text()
    );

    let log_counts = count_serving_logs(&gateway.log_text());
    assert_eq!(
        log_counts.started, TOTAL_LOAD_REQUESTS,
        "gateway started count must equal callers' count"
    );
    assert_eq!(
        log_counts.answered, TOTAL_LOAD_REQUESTS,
        "gateway answered count must equal callers' count"
    );
    assert_eq!(
        log_counts.status_200,
        DRAINABLE_CHAT_COUNT + DRAINABLE_MESSAGES_COUNT + SHORT_STREAM_COUNT + LONG_STREAM_COUNT,
        "gateway 200 count must match callers' 200 responses"
    );
    assert_eq!(
        log_counts.status_503,
        HELD_CHAT_COUNT + HELD_MESSAGES_COUNT,
        "gateway 503 count must match callers' 503 shutdown notices"
    );

    state.release_held.open();
    let _ = worker_stop.send(());
}

#[test]
fn sigterm_under_load_holds_all_five_drain_promises_and_truncates_over_grace_streams() {
    let _serial = serial();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("build test runtime")
        .block_on(run_drain_under_load());
}
