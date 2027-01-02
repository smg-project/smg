//! Drives the built `smg-test-gateway` binary through SIGTERM under active HTTP load
//! and verifies the five drain guarantees plus over-grace stream truncation:
//! 1. `/readiness` returns 503 draining while `/health` and `/liveness` stay 200 on both ports.
//! 2. In-flight unary and short SSE requests finish cleanly after the main listener closes.
//! 3. Requests still waiting at the end of grace get 503 `server_shutting_down` envelopes.
//! 4. Prometheus counters and `--log-json` response-head logs match callers' counts.
//! 5. The process exits with status 0 after truncating over-grace streams at grace expiry.

#![expect(
    clippy::expect_used,
    clippy::panic,
    reason = "startup integration test helpers panic to fail the test"
)]

use std::{
    convert::Infallible,
    fmt::Debug,
    fs::{self, File},
    future::Future,
    net::{SocketAddr, TcpStream},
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
use smg_external_router::sse::{SseDecoder, SseFrame};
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
const SHUTDOWN_GRACE_SECS: u64 = 6;
const SHUTDOWN_SETTLE_SECS: u64 = 2;
const IO_TIMEOUT: Duration = Duration::from_secs(20);
const LISTENER_CLOSE_TIMEOUT: Duration = Duration::from_secs(SHUTDOWN_SETTLE_SECS + 3);
const LONG_STREAM_MIN_SURVIVAL: Duration = Duration::from_secs(SHUTDOWN_GRACE_SECS - 2);
// The shutdown notice answers held requests 250 ms before grace ends; one second covers scheduling.
const HELD_NOTICE_EARLIEST: Duration = Duration::from_secs(SHUTDOWN_GRACE_SECS - 1);
const GRACE_EXPIRY_SLACK: Duration = Duration::from_secs(SHUTDOWN_GRACE_SECS);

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
    log_reported: AtomicBool,
}

impl GatewayProcess {
    fn spawn(args: &[String], log: &Path) -> Self {
        let file = File::create(log).expect("create gateway log file");
        let child = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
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
            log_reported: AtomicBool::new(false),
        }
    }

    fn send_sigterm(&self) {
        let status = Command::new("kill")
            .args(["-TERM", &self.child.id().to_string()])
            .status()
            .expect("invoke kill -TERM");
        assert!(
            status.success(),
            "kill -TERM failed with {status}\n{}",
            self.log_for_failure()
        );
    }

    fn log_text(&self) -> String {
        fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn log_for_failure(&self) -> String {
        self.log_reported.store(true, Ordering::Relaxed);
        self.log_text()
    }
}

impl Drop for GatewayProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if std::thread::panicking() && !self.log_reported.load(Ordering::Relaxed) {
            #[expect(
                clippy::print_stderr,
                reason = "preserve gateway.log on panic before TempDir drops"
            )]
            {
                eprintln!("=== gateway.log ===\n{}", self.log_text());
            }
        }
    }
}

#[derive(Debug)]
struct UnaryOutcome {
    status: u16,
    error_code_header: Option<String>,
    body: Value,
}

#[derive(Debug)]
struct StreamOutcome {
    status: u16,
    body: String,
    frames: Vec<SseFrame<'static>>,
    unterminated_bytes: usize,
    transport_error: Option<String>,
}

struct LogCounts {
    started: usize,
    answered: usize,
    status_200: usize,
    status_503: usize,
    stream_closed: usize,
    stream_failed: usize,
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
) -> (
    oneshot::Receiver<()>,
    tokio::task::JoinHandle<Result<UnaryOutcome, String>>,
) {
    let (head_tx, head_rx) = oneshot::channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "in-flight load task awaited before test exit"
    )]
    let handle = tokio::spawn(async move {
        let mut req = client.post(&url).json(&payload);
        if anthropic_version {
            req = req.header("anthropic-version", "2023-06-01");
        }
        let resp = req.send().await.map_err(|e| format!("send {url}: {e}"))?;
        let _ = head_tx.send(());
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
    });
    (head_rx, handle)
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
        let mut decoder = SseDecoder::new();
        let mut frames = Vec::new();
        let mut transport_error = None;
        while let Some(item) = stream.next().await {
            match item {
                Ok(chunk) => {
                    collected.extend_from_slice(&chunk);
                    decoder
                        .push(&chunk)
                        .map_err(|e| format!("stream {tag} SSE push: {e}"))?;
                    while let Some(frame) = decoder.next_frame() {
                        let frame = frame.map_err(|e| format!("stream {tag} SSE frame: {e}"))?;
                        if frame.data.contains(first_marker) {
                            if let Some(tx) = seen_tx.take() {
                                let _ = tx.send(());
                            }
                        }
                        frames.push(frame);
                    }
                    decoder.compact();
                }
                Err(e) => {
                    if e.is_timeout() {
                        return Err(format!("stream {tag} hit client timeout: {e}"));
                    }
                    transport_error = Some(e.to_string());
                    break;
                }
            }
        }
        Ok(StreamOutcome {
            status,
            body: String::from_utf8_lossy(&collected).into_owned(),
            frames,
            unterminated_bytes: decoder.buffered_len(),
            transport_error,
        })
    });
    (seen_rx, handle)
}

fn main_listener_refuses_connections(addr: SocketAddr) -> bool {
    matches!(
        TcpStream::connect_timeout(&addr, Duration::from_millis(100)),
        Err(err) if err.kind() == std::io::ErrorKind::ConnectionRefused
    )
}

fn assert_draining_probes(addr: SocketAddr, label: &str, gateway: &GatewayProcess) {
    let (readiness_status, readiness_body) = request(addr, "GET", "/readiness", None, None)
        .unwrap_or_else(|| {
            panic!(
                "{label}: /readiness did not answer after SIGTERM\n{}",
                gateway.log_for_failure()
            )
        });
    assert_eq!(
        readiness_status,
        503,
        "{label}: /readiness must return 503 on first probe after SIGTERM, got {readiness_status} ({readiness_body})\n{}",
        gateway.log_for_failure()
    );
    assert!(
        readiness_body.contains("draining"),
        "{label}: /readiness 503 body should report draining, got {readiness_body}\n{}",
        gateway.log_for_failure()
    );
    let (health_status, _) = request(addr, "GET", "/health", None, None).unwrap_or_else(|| {
        panic!(
            "{label}: /health did not answer after SIGTERM\n{}",
            gateway.log_for_failure()
        )
    });
    assert_eq!(
        health_status,
        200,
        "{label}: /health must stay 200 during drain\n{}",
        gateway.log_for_failure()
    );
    let (liveness_status, _) = request(addr, "GET", "/liveness", None, None).unwrap_or_else(|| {
        panic!(
            "{label}: /liveness did not answer after SIGTERM\n{}",
            gateway.log_for_failure()
        )
    });
    assert_eq!(
        liveness_status,
        200,
        "{label}: /liveness must stay 200 during drain\n{}",
        gateway.log_for_failure()
    );
}

fn assert_clean_short_stream(out: &StreamOutcome, gateway: &GatewayProcess) {
    assert_eq!(
        out.status,
        200,
        "short stream must return 200\n{}",
        gateway.log_for_failure()
    );
    assert!(
        out.transport_error.is_none(),
        "short stream must reach EOF cleanly, got {:?}\n{}",
        out.transport_error,
        gateway.log_for_failure()
    );
    assert_eq!(
        out.unterminated_bytes,
        0,
        "short stream must not end inside an unterminated SSE frame: {}\n{}",
        out.body,
        gateway.log_for_failure()
    );
    let events = &out.frames;
    assert_eq!(
        events.len(),
        3,
        "short stream must contain exactly two chunks and [DONE], got {} events: {}\n{}",
        events.len(),
        out.body,
        gateway.log_for_failure()
    );
    for event in events {
        assert_ne!(
            event.event_type.as_deref(),
            Some("error"),
            "short stream must not carry an SSE error event: {}\n{}",
            out.body,
            gateway.log_for_failure()
        );
    }
    assert!(
        events[2].is_done(),
        "short stream must end with [DONE]: {}\n{}",
        out.body,
        gateway.log_for_failure()
    );
    let mut contents = Vec::with_capacity(2);
    let mut finish_reasons = Vec::with_capacity(2);
    for event in &events[..2] {
        assert!(
            !event.is_done(),
            "unexpected early [DONE] in short stream: {}\n{}",
            out.body,
            gateway.log_for_failure()
        );
        let parsed: Value = event.decode_data().unwrap_or_else(|e| {
            panic!(
                "short stream event data is not valid JSON ({e}): {}\n{}",
                event.data,
                gateway.log_for_failure()
            )
        });
        assert!(
            parsed.get("error").is_none()
                && parsed.get("type").and_then(Value::as_str) != Some("error"),
            "short stream must not carry an in-band error payload: {parsed}\n{}",
            gateway.log_for_failure()
        );
        let choice = &parsed["choices"][0];
        contents.push(choice["delta"]["content"].as_str().unwrap_or("").to_owned());
        finish_reasons.push(choice["finish_reason"].as_str().map(str::to_owned));
    }
    assert_eq!(
        contents,
        vec!["short-first".to_string(), "short-final".to_string()],
        "short stream chunks mismatch: {}\n{}",
        out.body,
        gateway.log_for_failure()
    );
    assert_eq!(
        finish_reasons,
        vec![None, Some("stop".to_string())],
        "short stream finish reasons mismatch: {}\n{}",
        out.body,
        gateway.log_for_failure()
    );
}

fn count_serving_logs(log: &str) -> LogCounts {
    let mut counts = LogCounts {
        started: 0,
        answered: 0,
        status_200: 0,
        status_503: 0,
        stream_closed: 0,
        stream_failed: 0,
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
                // Exclude post-head stream diagnostics so dropping the truncated stream at
                // shutdown cannot double-count its 200 response head.
                match entry.get("message").and_then(Value::as_str) {
                    Some("client closed the connection before the response stream ended") => {
                        counts.stream_closed += 1;
                    }
                    Some("response stream failed after the head was sent") => {
                        counts.stream_failed += 1;
                    }
                    Some("finished streaming the response") => {}
                    _ => {
                        counts.answered += 1;
                        match entry.pointer("/span/status_code").and_then(Value::as_u64) {
                            Some(200) => counts.status_200 += 1,
                            Some(503) => counts.status_503 += 1,
                            _ => {}
                        }
                    }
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

/// Whether the scrape holds every drained response as a clean 200, and its counts and series.
fn drained_response_counts(scrape: &str) -> (bool, String) {
    let completed_200_expected =
        (DRAINABLE_CHAT_COUNT + DRAINABLE_MESSAGES_COUNT + SHORT_STREAM_COUNT) as u64;
    let metric_requests = metric_sum(
        scrape,
        "smg_http_requests_total{",
        &["path=\"/v1/chat/completions\""],
    ) + metric_sum(
        scrape,
        "smg_http_requests_total{",
        &["path=\"/v1/messages\""],
    );
    let clean_responses_200 = metric_sum(
        scrape,
        "smg_http_responses_total{",
        &[
            "path=\"/v1/chat/completions\"",
            "status_code=\"200\"",
            "error_code=\"\"",
        ],
    ) + metric_sum(
        scrape,
        "smg_http_responses_total{",
        &[
            "path=\"/v1/messages\"",
            "status_code=\"200\"",
            "error_code=\"\"",
        ],
    );
    let all_responses_200 = metric_sum(
        scrape,
        "smg_http_responses_total{",
        &["path=\"/v1/chat/completions\"", "status_code=\"200\""],
    ) + metric_sum(
        scrape,
        "smg_http_responses_total{",
        &["path=\"/v1/messages\"", "status_code=\"200\""],
    );
    let stream_error_responses = metric_sum(
        scrape,
        "smg_http_responses_total{",
        &[
            "path=\"/v1/chat/completions\"",
            "error_code=\"stream_error\"",
        ],
    ) + metric_sum(
        scrape,
        "smg_http_responses_total{",
        &["path=\"/v1/messages\"", "error_code=\"stream_error\""],
    );
    let series: Vec<&str> = scrape
        .lines()
        .filter(|line| {
            line.starts_with("smg_http_re")
                && (line.contains("/v1/chat/completions") || line.contains("/v1/messages"))
        })
        .collect();
    let summary = format!(
        "requests={metric_requests} (want {TOTAL_LOAD_REQUESTS}), clean 200={clean_responses_200} \
         (want {completed_200_expected}), all 200={all_responses_200} \
         (want {completed_200_expected}), stream_error={stream_error_responses} (want 0)\n{}",
        series.join("\n")
    );
    let drained = metric_requests == TOTAL_LOAD_REQUESTS as u64
        && clean_responses_200 == completed_200_expected
        && all_responses_200 == completed_200_expected
        && stream_error_responses == 0;
    (drained, summary)
}

async fn wait_ready(gateway: &mut GatewayProcess, http_addr: SocketAddr, probe_addr: SocketAddr) {
    wait_until("gateway readiness before SIGTERM", EXIT_TIMEOUT, || {
        if let Some(status) = gateway.child.try_wait().expect("poll gateway startup") {
            panic!(
                "gateway exited ({status}) before becoming ready\n{}",
                gateway.log_for_failure()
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

async fn await_unary(
    handle: tokio::task::JoinHandle<Result<UnaryOutcome, String>>,
    label: &str,
    gateway: &GatewayProcess,
) -> UnaryOutcome {
    tokio::time::timeout(IO_TIMEOUT, handle)
        .await
        .unwrap_or_else(|_| panic!("{label} timed out\n{}", gateway.log_for_failure()))
        .unwrap_or_else(|e| panic!("{label} task panicked: {e}\n{}", gateway.log_for_failure()))
        .unwrap_or_else(|e| panic!("{label} request failed: {e}\n{}", gateway.log_for_failure()))
}

async fn await_stream(
    handle: tokio::task::JoinHandle<Result<StreamOutcome, String>>,
    label: &str,
    gateway: &GatewayProcess,
) -> StreamOutcome {
    tokio::time::timeout(IO_TIMEOUT, handle)
        .await
        .unwrap_or_else(|_| panic!("{label} timed out\n{}", gateway.log_for_failure()))
        .unwrap_or_else(|e| panic!("{label} task panicked: {e}\n{}", gateway.log_for_failure()))
        .unwrap_or_else(|e| panic!("{label} request failed: {e}\n{}", gateway.log_for_failure()))
}

async fn await_near_grace_expiry<F>(
    mut pending: F,
    label: &str,
    earliest: Duration,
    gateway: &GatewayProcess,
) -> F::Output
where
    F: Future + Unpin,
    F::Output: Debug,
{
    // Anchored at SIGTERM: reject an end during settle or early drain, then require it within
    // the remaining grace budget, well before the client timeout.
    if let Ok(early) = tokio::time::timeout(earliest, &mut pending).await {
        panic!(
            "{label} ended before {earliest:?} of {SHUTDOWN_GRACE_SECS}s grace: {early:?}\n{}",
            gateway.log_for_failure()
        );
    }
    tokio::time::timeout(GRACE_EXPIRY_SLACK, pending)
        .await
        .unwrap_or_else(|_| {
            panic!(
                "{label} did not end within {:?} of SIGTERM (grace {SHUTDOWN_GRACE_SECS}s)\n{}",
                earliest + GRACE_EXPIRY_SLACK,
                gateway.log_for_failure()
            )
        })
}

async fn await_long_stream_at_grace_deadline(
    handle: tokio::task::JoinHandle<Result<StreamOutcome, String>>,
    gateway: &GatewayProcess,
) -> StreamOutcome {
    await_near_grace_expiry(handle, "long stream", LONG_STREAM_MIN_SURVIVAL, gateway)
        .await
        .unwrap_or_else(|e| {
            panic!(
                "long stream task panicked: {e}\n{}",
                gateway.log_for_failure()
            )
        })
        .unwrap_or_else(|e| {
            panic!(
                "long stream request failed: {e}\n{}",
                gateway.log_for_failure()
            )
        })
}

async fn await_held_head_at_grace_deadline(
    head_seen: oneshot::Receiver<()>,
    label: &str,
    gateway: &GatewayProcess,
) {
    await_near_grace_expiry(head_seen, label, HELD_NOTICE_EARLIEST, gateway)
        .await
        .unwrap_or_else(|e| {
            panic!(
                "{label}: request ended without a response head: {e}\n{}",
                gateway.log_for_failure()
            )
        });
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
        SHUTDOWN_GRACE_SECS.to_string(),
        "--shutdown-settle-secs".to_string(),
        SHUTDOWN_SETTLE_SECS.to_string(),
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
        let (_, handle) = spawn_unary(
            client.clone(),
            chat_url.clone(),
            chat_payload("drain-ok", false),
            false,
        );
        drainable_chat.push(handle);
    }
    let mut drainable_messages = Vec::with_capacity(DRAINABLE_MESSAGES_COUNT);
    for _ in 0..DRAINABLE_MESSAGES_COUNT {
        let (_, handle) = spawn_unary(
            client.clone(),
            messages_url.clone(),
            messages_payload("drain-ok"),
            true,
        );
        drainable_messages.push(handle);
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
    let (held_chat_head, held_chat) = spawn_unary(
        client.clone(),
        chat_url,
        chat_payload("hold-past-grace", false),
        false,
    );
    let (held_messages_head, held_messages) = spawn_unary(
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
            rx.await.unwrap_or_else(|e| {
                panic!(
                    "short stream did not emit first chunk before SIGTERM: {e}\n{}",
                    gateway.log_for_failure()
                )
            });
        }
        long_seen.await.unwrap_or_else(|e| {
            panic!(
                "long stream did not emit first chunk before SIGTERM: {e}\n{}",
                gateway.log_for_failure()
            )
        });
    })
    .await
    .unwrap_or_else(|_| {
        panic!(
            "load requests did not reach in-flight state before SIGTERM\n{}",
            gateway.log_for_failure()
        )
    });

    gateway.send_sigterm();

    let drain_phase = async {
        // Wait for the log emitted immediately after begin_drain() so the first probe exercises
        // the draining state rather than OS signal-delivery latency.
        log_with_line(
            &gateway.log,
            "Keeping listener open during load-balancer propagation window",
            EXIT_TIMEOUT,
        )
        .unwrap_or_else(|log| panic!("gateway did not enter settle window after SIGTERM\n{log}"));

        assert_draining_probes(http_addr, "main listener during settle", &gateway);
        assert_draining_probes(probe_addr, "probe listener during settle", &gateway);

        // Keep drainable unary and short-stream requests held until the settle window ends and the
        // main HTTP listener drops its socket and refuses new connections.
        wait_until(
            "main listener to refuse new connections",
            LISTENER_CLOSE_TIMEOUT,
            || main_listener_refuses_connections(http_addr),
        )
        .await;
        assert_draining_probes(probe_addr, "probe listener after listener close", &gateway);

        state.release_drainable.open();

        for handle in drainable_chat {
            let out = await_unary(handle, "drainable chat", &gateway).await;
            assert_eq!(
                out.status,
                200,
                "drainable chat must answer 200: {}\n{}",
                out.body,
                gateway.log_for_failure()
            );
            assert_eq!(
                out.body["choices"][0]["message"]["content"],
                "drained",
                "drainable chat body mismatch: {}\n{}",
                out.body,
                gateway.log_for_failure()
            );
        }
        for handle in drainable_messages {
            let out = await_unary(handle, "drainable messages", &gateway).await;
            assert_eq!(
                out.status,
                200,
                "drainable messages must answer 200: {}\n{}",
                out.body,
                gateway.log_for_failure()
            );
            assert_eq!(
                out.body["content"][0]["text"],
                "drained",
                "drainable messages body mismatch: {}\n{}",
                out.body,
                gateway.log_for_failure()
            );
        }
        for handle in short_streams {
            let out = await_stream(handle, "short stream", &gateway).await;
            assert_clean_short_stream(&out, &gateway);
        }

        let mut last_scrape = String::from("no /metrics answer");
        // The outer timeout ends first, so the last scrape's counts reach the failure message.
        let counted = tokio::time::timeout(
            IO_TIMEOUT,
            wait_until(
                "clean Prometheus drained response counts",
                IO_TIMEOUT * 2,
                || {
                    let Some((_, scrape)) = request(metrics_addr, "GET", "/metrics", None, None)
                    else {
                        return false;
                    };
                    let (drained, summary) = drained_response_counts(&scrape);
                    last_scrape = summary;
                    drained
                },
            ),
        )
        .await;
        assert!(
            counted.is_ok(),
            "clean Prometheus drained response counts not within {IO_TIMEOUT:?}; last scrape: \
             {last_scrape}\n{}",
            gateway.log_for_failure()
        );
    };

    let (long_out, (), (), ()) = tokio::join!(
        await_long_stream_at_grace_deadline(long_stream, &gateway),
        await_held_head_at_grace_deadline(held_chat_head, "held chat response head", &gateway),
        await_held_head_at_grace_deadline(
            held_messages_head,
            "held messages response head",
            &gateway
        ),
        drain_phase
    );
    let held_chat_out = await_unary(held_chat, "held chat 503", &gateway).await;
    assert_eq!(
        held_chat_out.status,
        503,
        "held OpenAI request must answer 503: {}\n{}",
        held_chat_out.body,
        gateway.log_for_failure()
    );
    assert_eq!(
        held_chat_out.error_code_header.as_deref(),
        Some(SERVER_SHUTTING_DOWN_CODE),
        "held OpenAI response missing x-smg-error-code\n{}",
        gateway.log_for_failure()
    );
    assert_eq!(
        held_chat_out.body["error"]["code"],
        SERVER_SHUTTING_DOWN_CODE,
        "held OpenAI body must carry server_shutting_down: {}\n{}",
        held_chat_out.body,
        gateway.log_for_failure()
    );

    let held_messages_out = await_unary(held_messages, "held messages 503", &gateway).await;
    assert_eq!(
        held_messages_out.status,
        503,
        "held Messages request must answer 503: {}\n{}",
        held_messages_out.body,
        gateway.log_for_failure()
    );
    assert_eq!(
        held_messages_out.error_code_header.as_deref(),
        Some(SERVER_SHUTTING_DOWN_CODE),
        "held Messages response missing x-smg-error-code\n{}",
        gateway.log_for_failure()
    );
    assert_eq!(
        held_messages_out.body["type"],
        "error",
        "held Messages body must use Anthropic error envelope: {}\n{}",
        held_messages_out.body,
        gateway.log_for_failure()
    );
    assert_eq!(
        held_messages_out.body["error"]["type"],
        "overloaded_error",
        "held Messages 503 must map to overloaded_error: {}\n{}",
        held_messages_out.body,
        gateway.log_for_failure()
    );
    assert!(
        held_messages_out.body["error"].get("code").is_none(),
        "held Messages envelope must not expose OpenAI error.code: {}\n{}",
        held_messages_out.body,
        gateway.log_for_failure()
    );
    assert_eq!(
        long_out.status,
        200,
        "long stream starts with HTTP 200\n{}",
        gateway.log_for_failure()
    );
    assert!(
        long_out.body.contains("long-first"),
        "long stream must deliver its pre-SIGTERM chunk: {}\n{}",
        long_out.body,
        gateway.log_for_failure()
    );
    assert!(
        long_out.transport_error.is_some(),
        "long stream exceeding grace must end with a forced transport close, not clean EOF: {}\n{}",
        long_out.body,
        gateway.log_for_failure()
    );
    assert!(
        !long_out.body.contains("[DONE]"),
        "long stream exceeding grace must not emit a closing [DONE] marker: {}\n{}",
        long_out.body,
        gateway.log_for_failure()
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
        gateway.log_for_failure()
    );

    let log_text = gateway.log_text();
    let log_counts = count_serving_logs(&log_text);
    assert_eq!(
        log_counts.started,
        TOTAL_LOAD_REQUESTS,
        "gateway started count must equal callers' count\n{}",
        gateway.log_for_failure()
    );
    assert_eq!(
        log_counts.answered,
        TOTAL_LOAD_REQUESTS,
        "gateway answered count must equal callers' count\n{}",
        gateway.log_for_failure()
    );
    assert_eq!(
        log_counts.status_200,
        DRAINABLE_CHAT_COUNT + DRAINABLE_MESSAGES_COUNT + SHORT_STREAM_COUNT + LONG_STREAM_COUNT,
        "gateway 200 count must match callers' 200 responses\n{}",
        gateway.log_for_failure()
    );
    assert_eq!(
        log_counts.status_503,
        HELD_CHAT_COUNT + HELD_MESSAGES_COUNT,
        "gateway 503 count must match callers' 503 shutdown notices\n{}",
        gateway.log_for_failure()
    );
    assert_eq!(
        log_counts.stream_failed,
        0,
        "no response stream should fail after its head was sent\n{}",
        gateway.log_for_failure()
    );
    assert!(
        log_counts.stream_closed <= LONG_STREAM_COUNT,
        "at most the over-grace stream may log a forced stream close, got {}\n{}",
        log_counts.stream_closed,
        gateway.log_for_failure()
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
