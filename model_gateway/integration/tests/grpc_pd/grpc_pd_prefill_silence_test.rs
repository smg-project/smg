//! A silent prefill could hold the reserved decode slot until the request times out.
//! On prefill timeout, sequential vLLM dispatch skips decode. In parallel TokenSpeed dispatch,
//! drop the open decode stream with the attempt. Charge one timeout per attempt. Counting
//! dispatch or stream acceptance as success would reset the breaker's failure streak.
//!
//! In sequential dispatch, prefill can stall after answering and leave the KV handoff pending,
//! or decode may never schedule the request. Bound the wait for the first streaming token
//! from decode dispatch. Non-streaming requests have no such signal before completion.
//!
//! A prefill call can wait past its bound while the worker keeps answering other calls.
//! In parallel dispatch, prefill also waits for decode admission, so a stalled decode partner
//! can make prefill look silent. TokenSpeed prefill may answer a step after handoff because
//! it checks for transfer success after its next forward pass. After the warm-up answer,
//! the first decode output proves handoff and can stand in for a prefill answer for up to
//! one bound.
//!
//! Headers sent with the first message (Python servicers) can block dispatch. Eager headers
//! (Rust servicers) move the wait to the first response.
//!
//! A parallel prefill that has answered nothing yet waits on its first rendezvous with a
//! decode partner, which no warm-up runs, so its sides get the cold-shape grace. The parallel
//! cases that judge a silence warm the prefill worker first.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use common::{
    decode_stream::produce_after,
    engine_answers::{
        TokenSpeedAnswers, TokenSpeedGenerateStream, VllmAnswers, VllmGenerateStream,
    },
    grpc_harness::{
        build_grpc_router, grpc_router_config, grpc_worker, serve_canned_worker, serve_engine,
        Canned,
    },
    metrics_capture::render_after,
};
use futures::future::join_all;
use openai_protocol::model_card::ModelCard;
use smg::{middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey};
use smg_grpc_client::{tokenspeed_scheduler::tokenspeed_proto as ts, vllm_proto as proto};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{RuntimeType, Worker, WorkerType},
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::common;

const MODEL: &str = "pd-prefill-silence-test-model";
/// The mock tokenizer knows token IDs 1 through 3.
const OUTPUT_TOKENS: u32 = 3;
/// Default wedge threshold for a short prompt on an idle prefill worker.
const BOUND: Duration = Duration::from_secs(3);
/// Scheduling slack for a loaded machine, on top of the bound.
const SLACK: Duration = Duration::from_secs(3);
/// Catch an unbounded wait well before the request timeout.
const CASE_CAP: Duration = Duration::from_secs(30);
/// The delay of a mock that must never answer within a case.
const FOREVER: Duration = Duration::from_secs(3_600);
/// Allow more than a full rotation over two workers. Round robin chooses its starting point.
const CHATS: usize = 4;
/// With five simultaneous calls, one admission per turn puts the last past `BOUND`.
const TURN: Duration = Duration::from_millis(1_200);
const QUEUED_CALLS: usize = 5;
/// How long after the bound a held call fails, in the late-failure case.
const LATE: Duration = Duration::from_secs(2);
/// Delay from the first call to its answer, within the burst's backlog allowance.
const COLD_START: Duration = Duration::from_secs(5);
/// One mock token per `Hello`. Five prompts take ten seconds at the cold prior of 10k tokens/s.
const LONG_PROMPT_TOKENS: usize = 20_000;
/// Time from decode dispatch to handoff, within `BOUND`.
const HANDOFF: Duration = Duration::from_millis(2_500);
/// First prefill answer after the burst starts, past `BOUND` and one step after handoff.
const LATE_ANSWER: Duration = Duration::from_secs(4);
/// A fresh parallel prefill's first answer, past `BOUND` and past a short prompt's backlog
/// allowance: its first rendezvous with the decode side.
const FIRST_RENDEZVOUS: Duration = Duration::from_secs(6);

#[derive(Clone, Copy)]
enum Behaviour {
    HoldHeaders,
    /// Return the stream immediately and leave it empty for the case.
    EmptyStream,
    /// Tokens and a completion after the delay, the stream returned at once.
    Answer(Duration),
    /// Hold headers until the gate admits the call, then send tokens immediately.
    Queued,
    HoldHeadersThenFail(Duration),
    /// Delay headers, then return the stream and send tokens immediately.
    HoldHeadersThenAnswer(Duration),
}

/// Model a decode side that preallocates for one call at a time, in arrival order.
#[derive(Clone, Default)]
struct Gate {
    next: Arc<tokio::sync::Mutex<Option<tokio::time::Instant>>>,
    /// Delay from the first call to its turn. The default admits it immediately.
    first_turn_after: Duration,
}

impl Gate {
    async fn turn(&self) {
        let at = {
            let mut next = self.next.lock().await;
            let now = tokio::time::Instant::now();
            let at = next.map_or(now + self.first_turn_after, |next| next.max(now));
            *next = Some(at + TURN);
            at
        };
        tokio::time::sleep_until(at).await;
    }
}

#[derive(Clone)]
struct Engine {
    behaviour: Behaviour,
    gate: Gate,
    calls: Arc<AtomicUsize>,
}

impl Engine {
    fn new(behaviour: Behaviour) -> Self {
        Self {
            behaviour,
            gate: Gate::default(),
            calls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[tonic::async_trait]
impl VllmAnswers for Engine {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(8);
        match self.behaviour {
            Behaviour::HoldHeaders => {
                tokio::time::sleep(FOREVER).await;
            }
            Behaviour::EmptyStream => produce_after(tx, FOREVER, OUTPUT_TOKENS),
            Behaviour::Answer(delay) => produce_after(tx, delay, OUTPUT_TOKENS),
            Behaviour::Queued => {
                self.gate.turn().await;
                produce_after(tx, Duration::ZERO, OUTPUT_TOKENS);
            }
            Behaviour::HoldHeadersThenFail(delay) => {
                tokio::time::sleep(delay).await;
                return Err(Status::internal("the engine gave up on the request"));
            }
            Behaviour::HoldHeadersThenAnswer(delay) => {
                tokio::time::sleep(delay).await;
                produce_after(tx, Duration::ZERO, OUTPUT_TOKENS);
            }
        }
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

fn ts_chunk(request_id: &str, id: u32) -> ts::GenerateResponse {
    ts::GenerateResponse {
        request_id: request_id.to_string(),
        response: Some(ts::generate_response::Response::Chunk(
            ts::GenerateStreamChunk {
                token_ids: vec![id],
                prompt_tokens: 1,
                completion_tokens: 1,
                index: 0,
                ..Default::default()
            },
        )),
    }
}

fn ts_complete(request_id: &str) -> ts::GenerateResponse {
    ts::GenerateResponse {
        request_id: request_id.to_string(),
        response: Some(ts::generate_response::Response::Complete(
            ts::GenerateComplete {
                output_ids: (1..=OUTPUT_TOKENS).collect(),
                finish_reason: "stop".to_string(),
                prompt_tokens: 1,
                completion_tokens: OUTPUT_TOKENS,
                index: 0,
                ..Default::default()
            },
        )),
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "test mock; the producer task ends with its stream"
)]
fn produce_at_turn(
    tx: mpsc::Sender<Result<ts::GenerateResponse, Status>>,
    gate: Gate,
    request_id: String,
) {
    tokio::spawn(async move {
        gate.turn().await;
        for id in 1..=OUTPUT_TOKENS {
            if tx.send(Ok(ts_chunk(&request_id, id))).await.is_err() {
                return;
            }
        }
        let _ = tx.send(Ok(ts_complete(&request_id))).await;
    });
}

#[expect(
    clippy::disallowed_methods,
    reason = "test mock; the producer task ends with its stream"
)]
fn hold_open(tx: mpsc::Sender<Result<ts::GenerateResponse, Status>>) {
    tokio::spawn(async move {
        tokio::time::sleep(FOREVER).await;
        drop(tx);
    });
}

#[expect(
    clippy::disallowed_methods,
    reason = "test mock; the producer task ends with its stream"
)]
fn produce_then_stall(tx: mpsc::Sender<Result<ts::GenerateResponse, Status>>, request_id: String) {
    tokio::spawn(async move {
        for id in 1..=OUTPUT_TOKENS {
            if tx.send(Ok(ts_chunk(&request_id, id))).await.is_err() {
                return;
            }
        }
        tokio::time::sleep(FOREVER).await;
        drop(tx);
    });
}

#[derive(Clone, Copy)]
enum ParallelShape {
    /// Return headers immediately and queue the first chunk at the gate.
    Queued,
    /// Answer the first call at once, then leave streams empty to model a stalled decode partner.
    AnswerFirstThenHold,
    /// Like `AnswerFirstThenHold`, but later calls withhold headers until the case ends.
    AnswerFirstThenHoldHeaders,
    /// Send tokens immediately and keep the stream open without a completion.
    StreamThenStall,
    /// After an immediate first answer, calls share a gate if `queued`, else each waits its
    /// own `first_turn_after`. With `headers_held`, headers wait for the first chunk's turn.
    AnswerFirstThenLate { queued: bool, headers_held: bool },
}

#[derive(Clone)]
struct QueuedEngine {
    gate: Gate,
    shape: ParallelShape,
    calls: Arc<AtomicUsize>,
}

impl QueuedEngine {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[tonic::async_trait]
impl TokenSpeedAnswers for QueuedEngine {
    async fn generate(
        &self,
        request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        let (tx, rx) = mpsc::channel(8);
        let request_id = request.into_inner().request_id;
        match self.shape {
            ParallelShape::Queued => produce_at_turn(tx, self.gate.clone(), request_id),
            ParallelShape::AnswerFirstThenHold if call == 1 => {
                produce_at_turn(tx, self.gate.clone(), request_id);
            }
            ParallelShape::AnswerFirstThenHold => hold_open(tx),
            ParallelShape::AnswerFirstThenHoldHeaders if call == 1 => {
                produce_at_turn(tx, self.gate.clone(), request_id);
            }
            ParallelShape::AnswerFirstThenHoldHeaders => {
                tokio::time::sleep(FOREVER).await;
                drop(tx);
            }
            ParallelShape::StreamThenStall => produce_then_stall(tx, request_id),
            ParallelShape::AnswerFirstThenLate { .. } if call == 1 => {
                produce_at_turn(tx, Gate::default(), request_id);
            }
            ParallelShape::AnswerFirstThenLate {
                queued,
                headers_held,
            } => {
                let gate = if queued {
                    self.gate.clone()
                } else {
                    Gate {
                        first_turn_after: self.gate.first_turn_after,
                        ..Gate::default()
                    }
                };
                if headers_held {
                    gate.turn().await;
                    produce_at_turn(tx, Gate::default(), request_id);
                } else {
                    produce_at_turn(tx, gate, request_id);
                }
            }
        }
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn start_queued_grpc_worker(shape: ParallelShape) -> (u16, QueuedEngine) {
    let engine = QueuedEngine {
        gate: Gate::default(),
        shape,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let port = serve_engine(engine.clone().into_server()).await;
    (port, engine)
}

async fn start_cold_queued_grpc_worker(cold: Duration) -> (u16, QueuedEngine) {
    let engine = QueuedEngine {
        gate: Gate {
            first_turn_after: cold,
            ..Gate::default()
        },
        shape: ParallelShape::Queued,
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let port = serve_engine(engine.clone().into_server()).await;
    (port, engine)
}

async fn start_late_grpc_worker(
    queued: bool,
    headers_held: bool,
    first_turn_after: Duration,
) -> (u16, QueuedEngine) {
    let engine = QueuedEngine {
        gate: Gate {
            first_turn_after,
            ..Gate::default()
        },
        shape: ParallelShape::AnswerFirstThenLate {
            queued,
            headers_held,
        },
        calls: Arc::new(AtomicUsize::new(0)),
    };
    let port = serve_engine(engine.clone().into_server()).await;
    (port, engine)
}

async fn start_mock_engine(engine: Engine) -> u16 {
    serve_engine(engine.into_server()).await
}

/// The canned worker delays returning the stream itself.
async fn start_mock_grpc_worker(delay: Duration) -> u16 {
    serve_canned_worker(Canned {
        model: MODEL,
        gen_delay: delay,
        output_tokens: OUTPUT_TOKENS,
    })
    .await
}

/// Model an accepted decode whose first stream item is `UNAVAILABLE`, before any token.
#[derive(Clone, Default)]
struct CutEngine;

#[tonic::async_trait]
impl TokenSpeedAnswers for CutEngine {
    #[expect(
        clippy::disallowed_methods,
        reason = "test mock; the producer task ends with its one item"
    )]
    async fn generate(
        &self,
        _request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        let (tx, rx) = mpsc::channel(1);
        tokio::spawn(async move {
            let _ = tx
                .send(Err(Status::unavailable("the engine dropped the request")))
                .await;
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn start_cut_grpc_worker() -> u16 {
    serve_engine(CutEngine.into_server()).await
}

async fn build_pd_router(
    workers: &[(u16, WorkerType)],
    runtime: RuntimeType,
) -> Box<dyn RouterTrait> {
    build_pd_router_with(workers, runtime, CircuitBreakerConfig::default())
        .await
        .0
}

async fn build_pd_router_with(
    endpoints: &[(u16, WorkerType)],
    runtime: RuntimeType,
    breaker: CircuitBreakerConfig,
) -> (Box<dyn RouterTrait>, Vec<Arc<dyn Worker>>) {
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .build_unchecked();
    let workers: Vec<Arc<dyn Worker>> = endpoints
        .iter()
        .map(|&(port, worker_type)| {
            Arc::new(
                grpc_worker(port, worker_type, runtime, ModelCard::new(MODEL))
                    .circuit_breaker_config(breaker.clone())
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    let router = build_grpc_router(config, MODEL, workers.clone()).await;
    (router, workers)
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("pd-prefill-silence-test-tenant"))
}

async fn one_streaming_chat(router: &dyn RouterTrait) -> (http::StatusCode, String, Duration) {
    one_chat(router, true).await
}

#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn one_chat(
    router: &dyn RouterTrait,
    streaming: bool,
) -> (http::StatusCode, String, Duration) {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": streaming,
    }))
    .unwrap();
    let started = Instant::now();
    let response = tokio::time::timeout(
        CASE_CAP,
        router.route_chat(None, &tenant(), Arc::new(request), MODEL),
    )
    .await
    .expect("the request must be answered within the case cap, not held to the request timeout");
    let status = response.status();
    let bytes = tokio::time::timeout(
        CASE_CAP,
        axum::body::to_bytes(response.into_body(), 1 << 20),
    )
    .await
    .expect("the response body must end within the case cap")
    .expect("response body");
    let body = String::from_utf8(bytes.to_vec()).expect("utf-8 body");
    (status, body, started.elapsed())
}

#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn one_long_streaming_chat(router: &dyn RouterTrait) -> (http::StatusCode, String, Duration) {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello ".repeat(LONG_PROMPT_TOKENS)}],
        "max_tokens": 8,
        "stream": true,
    }))
    .unwrap();
    let started = Instant::now();
    let response = tokio::time::timeout(
        CASE_CAP,
        router.route_chat(None, &tenant(), Arc::new(request), MODEL),
    )
    .await
    .expect("the request must be answered within the case cap, not held to the request timeout");
    let status = response.status();
    let bytes = tokio::time::timeout(
        CASE_CAP,
        axum::body::to_bytes(response.into_body(), 1 << 20),
    )
    .await
    .expect("the response body must end within the case cap")
    .expect("response body");
    let body = String::from_utf8(bytes.to_vec()).expect("utf-8 body");
    (status, body, started.elapsed())
}

async fn concurrent_streaming_chats(
    router: &dyn RouterTrait,
    n: usize,
) -> Vec<(http::StatusCode, String, Duration)> {
    join_all((0..n).map(|_| one_streaming_chat(router))).await
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn streamed_text(body: &str) -> String {
    let events = body.lines().filter_map(|line| line.strip_prefix("data: "));
    events
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str::<serde_json::Value>(data).unwrap())
        .inspect(|event| assert!(event.get("error").is_none(), "{event}"))
        .filter_map(|event| {
            event["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

/// At least one queued call must reach the bound to test how the router treats slow progress.
fn assert_all_answered_past_the_bound(answers: &[(http::StatusCode, String, Duration)]) {
    for (status, body, elapsed) in answers {
        assert_eq!(*status, http::StatusCode::OK, "{body} ({elapsed:?})");
        assert!(body.contains("data: [DONE]"), "{body}");
    }
    let slowest = answers
        .iter()
        .map(|(_, _, elapsed)| *elapsed)
        .max()
        .unwrap_or_default();
    assert!(
        slowest >= BOUND,
        "the last call's turn comes past the bound: {slowest:?}"
    );
    assert!(
        slowest < TURN * u32::try_from(QUEUED_CALLS).unwrap_or(u32::MAX) + SLACK,
        "answered once its turn came: {slowest:?}"
    );
}

/// Sum across connections. No samples matching both labels means zero.
fn worker_errors(rendered: &str, worker_type: &str, error_type: &str) -> f64 {
    let labels = [
        format!("worker_type=\"{worker_type}\""),
        format!("error_type=\"{error_type}\""),
    ];
    rendered
        .lines()
        .filter(|line| line.starts_with("smg_worker_errors_total{"))
        .filter(|line| labels.iter().all(|label| line.contains(label.as_str())))
        .filter_map(|line| line.rsplit(' ').next())
        .filter_map(|value| value.parse::<f64>().ok())
        .sum()
}

fn assert_given_up_on(status: http::StatusCode, body: &str, elapsed: Duration) {
    assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
    assert!(body.contains("prefill_worker_silent"), "{body}");
    assert!(
        elapsed >= BOUND && elapsed < BOUND + SLACK,
        "given up on at the bound ({BOUND:?}), not before and not much after: {elapsed:?}"
    );
}

fn assert_decode_given_up_on(status: http::StatusCode, body: &str, elapsed: Duration) {
    assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
    assert!(body.contains("decode_worker_silent"), "{body}");
    assert!(
        elapsed >= BOUND && elapsed < BOUND + SLACK,
        "given up on at the bound ({BOUND:?}), not before and not much after: {elapsed:?}"
    );
}

#[test]
fn a_sequential_decode_that_returns_no_stream_after_the_prefill_answered_is_given_up_on_within_the_bound(
) {
    let prefill = Engine::new(Behaviour::Answer(Duration::ZERO));
    let decode = Engine::new(Behaviour::HoldHeaders);
    let (prefill_calls, decode_calls) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let router = build_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
        )
        .await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_decode_given_up_on(status, &body, elapsed);
    });
    assert_eq!(prefill_calls.calls(), 1, "the prefill answered once");
    assert_eq!(decode_calls.calls(), 1, "not replayed on the silent decode");
    assert_eq!(
        worker_errors(&rendered, "decode", "timeout"),
        1.0,
        "one timeout on the decode worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "decode", "backend_error"),
        0.0,
        "counted once, under one class:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "the prefill, which answered, is not charged:\n{rendered}"
    );
}

#[test]
fn a_sequential_decode_whose_stream_stays_empty_after_the_prefill_answered_is_given_up_on_within_the_bound(
) {
    let prefill = Engine::new(Behaviour::Answer(Duration::ZERO));
    let decode = Engine::new(Behaviour::EmptyStream);
    let (prefill_calls, decode_calls) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let router = build_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
        )
        .await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_decode_given_up_on(status, &body, elapsed);
    });
    assert_eq!(prefill_calls.calls(), 1, "the prefill answered once");
    assert_eq!(decode_calls.calls(), 1, "not replayed on the silent decode");
    assert_eq!(
        worker_errors(&rendered, "decode", "timeout"),
        1.0,
        "one timeout on the decode worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "the prefill, which answered, is not charged:\n{rendered}"
    );
}

#[test]
fn a_non_streaming_request_is_not_bound_by_the_decode_sides_first_token() {
    let prefill = Engine::new(Behaviour::Answer(Duration::ZERO));
    let decode = Engine::new(Behaviour::Answer(BOUND + Duration::from_secs(1)));
    let (prefill_calls, decode_calls) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let router = build_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
        )
        .await;
        let (status, body, elapsed) = one_chat(router.as_ref(), false).await;
        assert_eq!(status, http::StatusCode::OK, "{body}");
        let json: serde_json::Value = serde_json::from_str(&body).expect("a JSON answer");
        assert_eq!(
            json["usage"]["completion_tokens"].as_u64(),
            Some(u64::from(OUTPUT_TOKENS)),
            "the usage carries the decode's completion count: {body}"
        );
        assert!(
            elapsed >= BOUND + Duration::from_secs(1) && elapsed < CASE_CAP,
            "answered when the decode answered, past the bound: {elapsed:?}"
        );
    });
    assert_eq!(prefill_calls.calls(), 1);
    assert_eq!(decode_calls.calls(), 1, "not replayed");
    assert_eq!(
        worker_errors(&rendered, "decode", "timeout"),
        0.0,
        "no verdict on a non-streaming side:\n{rendered}"
    );
    assert_eq!(worker_errors(&rendered, "prefill", "timeout"), 0.0);
}

#[test]
fn a_sequential_prefill_that_returns_no_stream_is_given_up_on_within_the_bound() {
    let prefill = Engine::new(Behaviour::HoldHeaders);
    let decode = Engine::new(Behaviour::Answer(Duration::ZERO));
    let (prefill_calls, decode_calls) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let router = build_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
        )
        .await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_given_up_on(status, &body, elapsed);
    });
    assert_eq!(
        prefill_calls.calls(),
        1,
        "not replayed on the silent prefill"
    );
    assert_eq!(
        decode_calls.calls(),
        0,
        "the decode side was never dispatched"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        1.0,
        "one timeout on the prefill worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "backend_error"),
        0.0,
        "counted once, under one class:\n{rendered}"
    );
}

#[test]
fn a_sequential_prefill_whose_stream_stays_empty_is_given_up_on_within_the_bound() {
    let prefill = Engine::new(Behaviour::EmptyStream);
    let decode = Engine::new(Behaviour::Answer(Duration::ZERO));
    let (prefill_calls, decode_calls) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let router = build_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
        )
        .await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_given_up_on(status, &body, elapsed);
    });
    assert_eq!(
        prefill_calls.calls(),
        1,
        "not replayed on the silent prefill"
    );
    assert_eq!(
        decode_calls.calls(),
        0,
        "the decode side was never dispatched"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        1.0,
        "one timeout on the prefill worker:\n{rendered}"
    );
}

/// The prefill answers its first call, which takes it past its first rendezvous, then returns
/// no stream.
#[test]
fn a_parallel_prefill_that_returns_no_stream_is_given_up_on_within_the_bound() {
    let rendered = render_after(|| async {
        let (prefill_port, _) =
            start_queued_grpc_worker(ParallelShape::AnswerFirstThenHoldHeaders).await;
        let decode_port = start_mock_grpc_worker(Duration::ZERO).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        let (status, body, _) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::OK, "the warm-up answers: {body}");
        for _ in 0..2 {
            let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
            assert_given_up_on(status, &body, elapsed);
        }
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Open,
            "two silences are two consecutive failures of the prefill worker"
        );
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Closed,
            "the decode worker did nothing wrong"
        );
    });
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        2.0,
        "one timeout per request on the prefill worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "decode", "backend_error"),
        0.0,
        "the decode side did nothing wrong:\n{rendered}"
    );
}

#[test]
fn a_parallel_prefill_whose_calls_queue_behind_the_decode_side_is_not_given_up_on() {
    let rendered = render_after(|| async {
        let (prefill_port, prefill) = start_queued_grpc_worker(ParallelShape::Queued).await;
        let decode_port = start_mock_grpc_worker(Duration::ZERO).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        let answers = concurrent_streaming_chats(router.as_ref(), QUEUED_CALLS).await;
        assert_all_answered_past_the_bound(&answers);
        assert_eq!(prefill.calls(), QUEUED_CALLS, "each call dispatched once");
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "a backed-up prefill is not a failing one"
        );
    });
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "no call was given up on:\n{rendered}"
    );
}

/// A fresh parallel prefill whose first rendezvous with the decode side outlasts the bound and
/// a short prompt's backlog allowance: the sides of a worker that has answered nothing get the
/// cold-shape grace, so the request is answered, not given up on.
#[test]
fn a_fresh_parallel_prefill_whose_first_rendezvous_outlasts_the_bound_is_not_given_up_on() {
    let rendered = render_after(|| async {
        let (prefill_port, prefill) = start_cold_queued_grpc_worker(FIRST_RENDEZVOUS).await;
        let decode_port = start_mock_grpc_worker(Duration::ZERO).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            },
        )
        .await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::OK, "{body} ({elapsed:?})");
        assert!(body.contains("data: [DONE]"), "{body}");
        assert!(
            elapsed >= FIRST_RENDEZVOUS && elapsed < FIRST_RENDEZVOUS + SLACK,
            "answered at the end of its first rendezvous: {elapsed:?}"
        );
        assert_eq!(prefill.calls(), 1, "dispatched once");
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "a prefill at its first rendezvous is not a failing one"
        );
    });
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "no call was given up on:\n{rendered}"
    );
}

/// With no prior answer, measure silence from the burst's arrival and allow its backlog time.
/// A cold engine or late decode admission can delay the first answer past the first call's bound.
#[test]
fn a_cold_burst_of_long_prompts_answered_past_the_bound_is_not_given_up_on() {
    let rendered = render_after(|| async {
        let (prefill_port, prefill) = start_cold_queued_grpc_worker(COLD_START).await;
        let decode_port = start_mock_grpc_worker(Duration::ZERO).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        let answers =
            join_all((0..QUEUED_CALLS).map(|_| one_long_streaming_chat(router.as_ref()))).await;
        for (status, body, elapsed) in &answers {
            assert_eq!(*status, http::StatusCode::OK, "{body} ({elapsed:?})");
            assert!(body.contains("data: [DONE]"), "{body}");
        }
        let first = answers
            .iter()
            .map(|(_, _, elapsed)| *elapsed)
            .min()
            .unwrap_or_default();
        assert!(
            first >= COLD_START,
            "the first answer comes past the bound: {first:?}"
        );
        assert_eq!(prefill.calls(), QUEUED_CALLS, "each call dispatched once");
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "a cold, backed-up prefill is not a failing one"
        );
    });
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "no call was given up on:\n{rendered}"
    );
}

async fn build_handoff_router(
    prefill: u16,
    decode: u16,
) -> (Box<dyn RouterTrait>, Vec<Arc<dyn Worker>>) {
    let breaker = CircuitBreakerConfig {
        failure_threshold: 1,
        ..Default::default()
    };
    let endpoints = [(prefill, WorkerType::Prefill), (decode, WorkerType::Decode)];
    let (router, workers) =
        build_pd_router_with(&endpoints, RuntimeType::TokenSpeed, breaker).await;
    let (status, body, _) = one_streaming_chat(router.as_ref()).await;
    assert_eq!(status, http::StatusCode::OK, "the warm-up answers: {body}");
    (router, workers)
}

/// The short prompts' backlog cannot cover `LATE_ANSWER`. Each decode should show handoff
/// within the bound. Deliver the first chunk read ahead as proof exactly once, in order.
fn handoff_burst_case(headers_held: bool) {
    let rendered = render_after(|| async {
        let (prefill_port, prefill) = start_late_grpc_worker(true, headers_held, LATE_ANSWER).await;
        let (decode_port, _) = start_late_grpc_worker(false, headers_held, HANDOFF).await;
        let (router, workers) = build_handoff_router(prefill_port, decode_port).await;
        let answers = concurrent_streaming_chats(router.as_ref(), QUEUED_CALLS).await;
        for (status, body, elapsed) in &answers {
            assert_eq!(*status, http::StatusCode::OK, "{body} ({elapsed:?})");
            assert!(body.contains("data: [DONE]"), "{body}");
            assert_eq!(streamed_text(body), "Hello world test", "{body}");
        }
        let slowest = answers
            .iter()
            .map(|(_, _, elapsed)| *elapsed)
            .max()
            .unwrap_or_default();
        let turns = TURN * u32::try_from(QUEUED_CALLS - 1).unwrap_or(u32::MAX);
        assert!(
            slowest >= LATE_ANSWER && slowest < LATE_ANSWER + turns + SLACK,
            "answered at its turn: {slowest:?}"
        );
        assert_eq!(
            prefill.calls(),
            1 + QUEUED_CALLS,
            "each call dispatched once"
        );
        assert_eq!(workers[0].circuit_breaker_state(), CircuitState::Closed);
    });
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "no side was given up on:\n{rendered}"
    );
}

#[test]
fn a_burst_on_a_parallel_prefill_that_answers_an_engine_step_after_its_handoff_is_not_given_up_on()
{
    handoff_burst_case(true);
}

#[test]
fn a_burst_on_a_parallel_prefill_whose_streams_return_at_once_is_not_given_up_on_either() {
    handoff_burst_case(false);
}

/// Measure `answer_after` from prefill dispatch. Even a finite step must leave a full bound
/// after handoff plus scheduling slack so the timeout can fire before prefill answers.
fn silent_after_its_handoff_case(answer_after: Duration) {
    let rendered = render_after(|| async {
        let (prefill_port, _) = start_late_grpc_worker(true, true, answer_after).await;
        let (decode_port, _) = start_late_grpc_worker(false, false, HANDOFF).await;
        let (router, workers) = build_handoff_router(prefill_port, decode_port).await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert!(body.contains("prefill_worker_silent"), "{body}");
        assert!(
            elapsed >= HANDOFF + BOUND && elapsed < HANDOFF + BOUND + SLACK,
            "given up on a bound after the handoff: {elapsed:?}"
        );
        assert_eq!(workers[1].circuit_breaker_state(), CircuitState::Closed);
    });
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        1.0,
        "{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "decode", "backend_error"),
        0.0,
        "{rendered}"
    );
}

#[test]
fn a_parallel_prefill_frozen_after_its_handoff_is_given_up_on_a_bound_after_it() {
    silent_after_its_handoff_case(FOREVER);
}

#[test]
fn a_parallel_prefill_whose_step_after_its_handoff_outlasts_the_bound_is_given_up_on_too() {
    silent_after_its_handoff_case(HANDOFF + BOUND + SLACK);
}

/// If the parallel prefill worker stays silent for its bound, charge decode when it still
/// holds a previously productive stream and has produced nothing for the decode bound.
#[test]
fn a_parallel_prefill_waiting_on_a_decode_that_stalled_mid_stream_is_charged_to_the_decode() {
    let rendered = render_after(|| async {
        let (prefill_port, prefill) =
            start_queued_grpc_worker(ParallelShape::AnswerFirstThenHold).await;
        let (decode_port, _decode) = start_queued_grpc_worker(ParallelShape::StreamThenStall).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            },
        )
        .await;
        let (done_tx, done_rx) = oneshot::channel::<()>();
        // Keep the stalled stream open until the second request gets its answer.
        let first = async {
            tokio::select! {
                answer = one_streaming_chat(router.as_ref()) => {
                    panic!("the stalled stream must not end on its own: {answer:?}")
                }
                _ = done_rx => {}
            }
        };
        let second = async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let answer = one_streaming_chat(router.as_ref()).await;
            let _ = done_tx.send(());
            answer
        };
        let ((), (status, body, elapsed)) = tokio::join!(first, second);
        assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert!(body.contains("decode_worker_silent"), "{body}");
        assert!(!body.contains("prefill_worker_silent"), "{body}");
        assert!(
            elapsed >= BOUND && elapsed < BOUND + SLACK,
            "given up on at the bound ({BOUND:?}), not before and not much after: {elapsed:?}"
        );
        assert_eq!(prefill.calls(), 2, "both prefill calls were dispatched");
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "the prefill worker was waiting on its partner, not failing"
        );
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Open,
            "the stalled decode worker is the one charged"
        );
    });
    assert_eq!(
        worker_errors(&rendered, "decode", "timeout"),
        1.0,
        "one timeout on the stalled decode worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "nothing on the prefill worker:\n{rendered}"
    );
}

/// With prefill headers held and decode already open, judge both calls at the prefill deadline.
#[test]
fn a_parallel_prefill_held_in_its_dispatch_by_a_stalled_decode_is_charged_to_the_decode() {
    let rendered = render_after(|| async {
        let (prefill_port, prefill) =
            start_queued_grpc_worker(ParallelShape::AnswerFirstThenHoldHeaders).await;
        let (decode_port, _decode) = start_queued_grpc_worker(ParallelShape::StreamThenStall).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            },
        )
        .await;
        let (done_tx, done_rx) = oneshot::channel::<()>();
        let first = async {
            tokio::select! {
                answer = one_streaming_chat(router.as_ref()) => {
                    panic!("the stalled stream must not end on its own: {answer:?}")
                }
                _ = done_rx => {}
            }
        };
        let second = async {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let answer = one_streaming_chat(router.as_ref()).await;
            let _ = done_tx.send(());
            answer
        };
        let ((), (status, body, elapsed)) = tokio::join!(first, second);
        assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert!(body.contains("decode_worker_silent"), "{body}");
        assert!(
            elapsed >= BOUND && elapsed < BOUND + SLACK,
            "given up on at the bound: {elapsed:?}"
        );
        assert_eq!(prefill.calls(), 2, "both prefill calls were dispatched");
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Open,
            "the stalled decode worker is the one charged, in the dispatch phase too"
        );
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "the prefill worker was waiting on its partner"
        );
    });
    assert_eq!(
        worker_errors(&rendered, "decode", "timeout"),
        1.0,
        "one timeout on the stalled decode worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "nothing on the prefill worker:\n{rendered}"
    );
}

#[test]
fn a_sequential_prefill_whose_calls_queue_is_not_given_up_on() {
    let prefill = Engine::new(Behaviour::Queued);
    let decode = Engine::new(Behaviour::Answer(Duration::ZERO));
    let (prefill_calls, decode_calls) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        // Book at dispatch so the backlog includes calls waiting at the gate. On return,
        // the first message is already due, leaving too little time to sample or learn a rate.
        let done = Arc::new(AtomicBool::new(false));
        let sampler = {
            let done = Arc::clone(&done);
            let prefill = Arc::clone(&workers[0]);
            async move {
                let mut largest = Duration::ZERO;
                while !done.load(Ordering::Acquire) {
                    largest = largest.max(prefill.runtime_state().unwrap().prefill_backlog());
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                largest
            }
        };
        let chats = async {
            let answers = concurrent_streaming_chats(router.as_ref(), QUEUED_CALLS).await;
            done.store(true, Ordering::Release);
            answers
        };
        let (answers, largest_backlog) = tokio::join!(chats, sampler);
        assert!(
            largest_backlog > Duration::ZERO,
            "the held requests are pending prefill on their worker from the dispatch"
        );
        assert_all_answered_past_the_bound(&answers);
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "a backed-up prefill is not a failing one"
        );
    });
    assert_eq!(
        prefill_calls.calls(),
        QUEUED_CALLS,
        "each call dispatched once"
    );
    assert_eq!(
        decode_calls.calls(),
        QUEUED_CALLS,
        "every request reached its decode"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        0.0,
        "no call was given up on:\n{rendered}"
    );
}

#[test]
fn the_late_failure_of_a_call_given_up_on_is_not_charged_again() {
    let prefill = Engine::new(Behaviour::HoldHeadersThenFail(BOUND + LATE));
    let decode = Engine::new(Behaviour::Answer(Duration::ZERO));
    let prefill_calls = prefill.clone();
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(decode).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_given_up_on(status, &body, elapsed);
        tokio::time::sleep(LATE + SLACK).await;
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "one failure, the verdict's; the late one is not a second"
        );
    });
    assert_eq!(
        prefill_calls.calls(),
        1,
        "not replayed on the silent prefill"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        1.0,
        "one timeout on the prefill worker:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "backend_error"),
        0.0,
        "the late failure is not counted again:\n{rendered}"
    );
}

/// With only one decode worker, the retry must keep the silent prefill's decode partner.
#[test]
fn the_request_is_retried_on_another_prefill_worker_and_never_on_the_silent_one_again() {
    let silent = Engine::new(Behaviour::HoldHeaders);
    let healthy = Engine::new(Behaviour::Answer(Duration::from_millis(50)));
    let decode = Engine::new(Behaviour::Answer(Duration::from_millis(50)));
    let (silent_calls, healthy_calls, decode_calls) =
        (silent.clone(), healthy.clone(), decode.clone());
    let reached = silent.clone();
    let mut chats = 0;
    let sent = &mut chats;
    let rendered = render_after(|| async move {
        let silent_port = start_mock_engine(silent).await;
        let healthy_port = start_mock_engine(healthy).await;
        let decode_port = start_mock_engine(decode).await;
        let router = build_pd_router(
            &[
                (silent_port, WorkerType::Prefill),
                (healthy_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::Vllm,
        )
        .await;
        while reached.calls() == 0 {
            assert!(
                *sent < CHATS,
                "none of {CHATS} chats started on the silent prefill"
            );
            let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
            assert_eq!(status, http::StatusCode::OK, "{body}");
            assert!(body.contains("data: [DONE]"), "{body}");
            assert!(
                elapsed < BOUND + SLACK,
                "one bound on the silent prefill, then the answer: {elapsed:?}"
            );
            *sent += 1;
        }
    });
    assert_eq!(
        silent_calls.calls(),
        1,
        "given up on once, never asked again"
    );
    assert_eq!(
        healthy_calls.calls(),
        chats,
        "the retry went to the other prefill, as each chat before it"
    );
    assert_eq!(
        decode_calls.calls(),
        chats,
        "the decode partner served the retry, as each chat before it"
    );
    assert_eq!(
        worker_errors(&rendered, "prefill", "timeout"),
        1.0,
        "one timeout on the silent prefill worker:\n{rendered}"
    );
}

#[test]
fn a_decode_worker_that_fails_every_stream_it_accepted_opens_its_breaker() {
    let rendered = render_after(|| async {
        let prefill_port = start_mock_grpc_worker(Duration::ZERO).await;
        let decode_port = start_cut_grpc_worker().await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        for _ in 0..2 {
            let (status, body, _) = one_streaming_chat(router.as_ref()).await;
            assert!(
                status.is_server_error() || body.contains("error"),
                "the request fails on its decode side: {status} {body}"
            );
        }
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Open,
            "two failed requests are two consecutive failures of the decode worker"
        );
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Closed,
            "the prefill worker answered every call"
        );
    });
    assert!(
        worker_errors(&rendered, "decode", "backend_error") >= 2.0,
        "each failed request counts on the decode worker:\n{rendered}"
    );
}

#[test]
fn a_decode_side_that_answers_earns_its_workers_breaker_success_at_its_first_response() {
    render_after(|| async {
        let prefill_port = start_mock_grpc_worker(Duration::ZERO).await;
        let decode_port = start_mock_grpc_worker(Duration::ZERO).await;
        let (router, workers) = build_pd_router_with(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            RuntimeType::TokenSpeed,
            CircuitBreakerConfig {
                failure_threshold: 2,
                ..Default::default()
            },
        )
        .await;
        workers[1].record_outcome(504);
        let (status, body, _) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::OK, "{body}");
        assert!(body.contains("data: [DONE]"), "{body}");
        workers[1].record_outcome(504);
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Closed,
            "the served request's first response reset the streak"
        );
    });
}

/// Time the runtime worker stays blocked past the side's deadline.
const HELD_PAST: Duration = Duration::from_secs(2);

/// The test thread drives `case`. Blocking the sole runtime worker stalls channels and timers
/// together, so an answer may sit unread. If a timer poll exceeds the lateness tolerance,
/// skip that round and extend the wait by the delay, up to one extra bound per wait.
/// Once that allowance runs out, even a late poll counts.
#[expect(clippy::expect_used, reason = "test helper")]
fn on_one_runtime_worker<F: std::future::Future<Output = ()>>(case: F) {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(case);
}

/// The receiver signals the start of the blocking sleep once `after` elapses.
#[expect(
    clippy::disallowed_methods,
    reason = "test helper; the holder task ends with its hold"
)]
fn hold_the_runtime_worker(after: Duration, hold: Duration) -> oneshot::Receiver<()> {
    let (began, begins) = oneshot::channel();
    tokio::spawn(async move {
        tokio::time::sleep(after).await;
        let _ = began.send(());
        std::thread::sleep(hold);
    });
    begins
}

/// Open each breaker on one failure to expose a single charge.
async fn pair_charged_at_one_failure(
    prefill_port: u16,
    decode_port: u16,
    runtime: RuntimeType,
) -> (Box<dyn RouterTrait>, Vec<Arc<dyn Worker>>) {
    build_pd_router_with(
        &[
            (prefill_port, WorkerType::Prefill),
            (decode_port, WorkerType::Decode),
        ],
        runtime,
        CircuitBreakerConfig {
            failure_threshold: 1,
            ..Default::default()
        },
    )
    .await
}

#[test]
fn a_prefill_side_whose_timer_was_polled_late_is_not_given_up_on() {
    on_one_runtime_worker(async {
        let prefill_port = start_mock_grpc_worker(Duration::ZERO).await;
        let decode_port = start_mock_grpc_worker(Duration::ZERO).await;
        let (router, workers) =
            pair_charged_at_one_failure(prefill_port, decode_port, RuntimeType::TokenSpeed).await;
        let (status, body, _) = one_chat(router.as_ref(), false).await;
        assert_eq!(status, http::StatusCode::OK, "a healthy pair: {body}");
        hold_the_runtime_worker(Duration::ZERO, BOUND + HELD_PAST)
            .await
            .expect("the hold began");
        let (status, body, elapsed) = one_chat(router.as_ref(), false).await;
        assert_eq!(
            status,
            http::StatusCode::OK,
            "answered behind the stall: {body}"
        );
        assert!(
            elapsed >= BOUND,
            "the hold outlasted the side's bound: {elapsed:?}"
        );
        for worker in &workers {
            assert_eq!(
                worker.circuit_breaker_state(),
                CircuitState::Closed,
                "nothing is charged for the router's own stall"
            );
        }
        let (status, body, _) = one_chat(router.as_ref(), false).await;
        assert_eq!(status, http::StatusCode::OK, "still served: {body}");
    });
}

/// The next on-time round charges the prefill if it stays silent through the extra wait.
#[test]
fn a_silent_prefill_behind_a_late_timer_is_given_up_on_a_round_later() {
    let prefill = Engine::new(Behaviour::HoldHeaders);
    let prefill_calls = prefill.clone();
    on_one_runtime_worker(async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(Engine::new(Behaviour::Answer(Duration::ZERO))).await;
        let (router, workers) =
            pair_charged_at_one_failure(prefill_port, decode_port, RuntimeType::Vllm).await;
        hold_the_runtime_worker(Duration::ZERO, BOUND + HELD_PAST)
            .await
            .expect("the hold began");
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert!(body.contains("prefill_worker_silent"), "{body}");
        assert!(
            elapsed >= BOUND + HELD_PAST + HELD_PAST / 2,
            "given up on a round behind the late poll, not at it: {elapsed:?}"
        );
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Open,
            "the silent prefill is charged"
        );
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Closed,
            "its decode partner is not"
        );
    });
    assert_eq!(
        prefill_calls.calls(),
        1,
        "not replayed on the silent prefill"
    );
}

/// Sequential decode checks its own deadline. Accept a first token left unread during the stall.
#[test]
fn a_decode_side_whose_timer_was_polled_late_is_not_given_up_on() {
    let decode = Engine::new(Behaviour::Answer(Duration::from_millis(500)));
    let decode_calls = decode.clone();
    on_one_runtime_worker(async move {
        let prefill_port = start_mock_engine(Engine::new(Behaviour::Answer(Duration::ZERO))).await;
        let decode_port = start_mock_engine(decode).await;
        let (router, workers) =
            pair_charged_at_one_failure(prefill_port, decode_port, RuntimeType::Vllm).await;
        let (status, body, _) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::OK, "a healthy pair: {body}");
        hold_the_runtime_worker_at_call(decode_calls, 2, BOUND + HELD_PAST);
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(
            status,
            http::StatusCode::OK,
            "answered behind the stall: {body}"
        );
        assert!(
            elapsed >= BOUND,
            "the hold outlasted the side's bound: {elapsed:?}"
        );
        for worker in &workers {
            assert_eq!(
                worker.circuit_breaker_state(),
                CircuitState::Closed,
                "nothing is charged for the router's own stall"
            );
        }
    });
}

/// Wait for the engine's call count so the stall starts while the target call is pending.
#[expect(
    clippy::disallowed_methods,
    reason = "test helper; the holder task ends with its hold"
)]
fn hold_the_runtime_worker_at_call(engine: Engine, calls: usize, hold: Duration) {
    tokio::spawn(async move {
        while engine.calls() < calls {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        std::thread::sleep(hold);
    });
}

/// Delay decode headers past the stall but keep them within the extra wait.
#[test]
fn a_decode_dispatch_whose_timer_was_polled_late_is_not_given_up_on() {
    let held = BOUND + HELD_PAST;
    let decode = Engine::new(Behaviour::HoldHeadersThenAnswer(
        held + Duration::from_millis(500),
    ));
    let decode_calls = decode.clone();
    on_one_runtime_worker(async move {
        let prefill_port = start_mock_engine(Engine::new(Behaviour::Answer(Duration::ZERO))).await;
        let decode_port = start_mock_engine(decode).await;
        let (router, workers) =
            pair_charged_at_one_failure(prefill_port, decode_port, RuntimeType::Vllm).await;
        hold_the_runtime_worker_at_call(decode_calls, 1, held);
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(
            status,
            http::StatusCode::OK,
            "answered behind the stall: {body}"
        );
        assert!(
            elapsed >= held,
            "the hold outlasted the side's bound: {elapsed:?}"
        );
        for worker in &workers {
            assert_eq!(
                worker.circuit_breaker_state(),
                CircuitState::Closed,
                "nothing is charged for the router's own stall"
            );
        }
    });
}

/// Delay the open stream's first prefill item until the extra wait after the stall.
#[test]
fn a_prefill_first_response_whose_timer_was_polled_late_is_not_given_up_on() {
    let held = BOUND + HELD_PAST;
    let prefill = Engine::new(Behaviour::Answer(held + Duration::from_millis(500)));
    let prefill_calls = prefill.clone();
    on_one_runtime_worker(async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(Engine::new(Behaviour::Answer(Duration::ZERO))).await;
        let (router, workers) =
            pair_charged_at_one_failure(prefill_port, decode_port, RuntimeType::Vllm).await;
        hold_the_runtime_worker_at_call(prefill_calls, 1, held);
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(
            status,
            http::StatusCode::OK,
            "answered behind the stall: {body}"
        );
        assert!(
            elapsed >= held,
            "the hold outlasted the side's bound: {elapsed:?}"
        );
        for worker in &workers {
            assert_eq!(
                worker.circuit_breaker_state(),
                CircuitState::Closed,
                "nothing is charged for the router's own stall"
            );
        }
    });
}

/// Allow about twice as many holds as the silent side needs for a verdict.
const LATE_HOLDS: usize = 12;

/// Yield between holds so timers that expire during a hold can be polled on the next turn.
/// Check `stop` before each hold. The returned flag signals that the loop ended.
#[expect(
    clippy::disallowed_methods,
    reason = "test helper; the holder task ends with its holds"
)]
fn keep_the_runtime_worker_late(
    engine: Engine,
    calls: usize,
    hold: Duration,
    stop: Arc<AtomicBool>,
) -> Arc<AtomicBool> {
    let ended = Arc::new(AtomicBool::new(false));
    let last_hold_ended = Arc::clone(&ended);
    tokio::spawn(async move {
        while engine.calls() < calls {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        for _ in 0..LATE_HOLDS {
            if stop.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(hold);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        last_hold_ended.store(true, Ordering::SeqCst);
    });
    ended
}

#[test]
fn a_silent_prefill_is_given_up_on_while_the_timers_stay_late() {
    let prefill = Engine::new(Behaviour::HoldHeaders);
    let prefill_calls = prefill.clone();
    on_one_runtime_worker(async move {
        let prefill_port = start_mock_engine(prefill).await;
        let decode_port = start_mock_engine(Engine::new(Behaviour::Answer(Duration::ZERO))).await;
        let (router, workers) =
            pair_charged_at_one_failure(prefill_port, decode_port, RuntimeType::Vllm).await;
        let stop = Arc::new(AtomicBool::new(false));
        let ended = keep_the_runtime_worker_late(prefill_calls, 1, HELD_PAST, Arc::clone(&stop));
        let (status, body, elapsed) = one_streaming_chat(router.as_ref()).await;
        let still_late = !ended.load(Ordering::SeqCst);
        stop.store(true, Ordering::SeqCst);
        assert_eq!(status, http::StatusCode::GATEWAY_TIMEOUT, "{body}");
        assert!(body.contains("prefill_worker_silent"), "{body}");
        assert!(
            still_late,
            "given up on while the router's timers were still late: {elapsed:?}"
        );
        assert_eq!(
            workers[0].circuit_breaker_state(),
            CircuitState::Open,
            "the silent prefill is charged"
        );
        assert_eq!(
            workers[1].circuit_breaker_state(),
            CircuitState::Closed,
            "its decode partner is not"
        );
    });
}
