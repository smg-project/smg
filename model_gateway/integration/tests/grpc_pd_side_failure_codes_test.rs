//! gRPC and HTTP PD failures must agree on side, phase and status class in
//! `routers::common::pd_failure`. Compare the HTTP router test
//! `a_side_failure_is_named_by_the_shared_vocabulary_on_both_dispatch_shapes`.
//!
//! A refused RPC fails at start. The first-response wait checks for silence only, so even an
//! error on the first stream item belongs to the stream reader. A collected answer reports
//! stream failures with the side's stream code. Once a chat stream starts, a decode failure
//! cannot change its status. As on HTTP, the client gets a typed `stream_error` event.
//! Here it carries the gRPC engine's message.
//!
//! With default retries on either shape, a worker's own `INTERNAL` before its first byte is
//! final for that worker and payload. A free worker of the same role can take over. A decode
//! retry can keep the same prefill. If every worker of that role answers this way, preserve the
//! last 500, start code and message. `no_available_workers` would misreport a healthy pair.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use common::{
    decode_stream::{chunk, complete, GenerateTx},
    engine_answers::{
        TokenSpeedAnswers, TokenSpeedGenerateStream, VllmAnswers, VllmGenerateStream,
    },
    grpc_harness::{
        build_grpc_router, grpc_router_config, grpc_workers, serve_canned_worker, serve_engine,
        Canned,
    },
};
use smg::{middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey};
use smg_grpc_client::{tokenspeed_scheduler::tokenspeed_proto as ts, vllm_proto as proto};
use smg_test_harness as common;
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Request, Response, Status};

const MODEL: &str = "pd-side-failure-codes-test-model";
/// IDs 1 through 3 are in the mock tokenizer's vocabulary.
const OUTPUT_TOKENS: u32 = 3;
/// Fail a stalled call or body read before the request timeout.
const CASE_CAP: Duration = Duration::from_secs(30);
const REASON: &str = "the engine says no";
/// Allow more than one rotation over two workers because the policy picks the starting point.
const CHATS: usize = 4;

#[derive(Clone, Copy, Debug)]
enum Behaviour {
    Completes,
    /// A refusal before any stream, including `Cancelled` for a connection lost during the call.
    RefusesStart(Code),
    FailsFirst(Code),
    FailsAfterTokens(Code),
}

#[derive(Clone)]
struct Engine {
    behaviour: Behaviour,
    calls: Arc<AtomicUsize>,
}

#[expect(
    clippy::disallowed_methods,
    reason = "test mock; the producer task ends with its stream"
)]
fn produce(tx: GenerateTx, behaviour: Behaviour) {
    tokio::spawn(async move {
        match behaviour {
            Behaviour::FailsFirst(code) => {
                let _ = tx.send(Err(Status::new(code, REASON))).await;
            }
            Behaviour::Completes | Behaviour::FailsAfterTokens(_) => {
                for id in 1..=OUTPUT_TOKENS {
                    if tx.send(Ok(chunk(id))).await.is_err() {
                        return;
                    }
                }
                let last = match behaviour {
                    Behaviour::FailsAfterTokens(code) => Err(Status::new(code, REASON)),
                    _ => Ok(complete("stop", OUTPUT_TOKENS)),
                };
                let _ = tx.send(last).await;
            }
            Behaviour::RefusesStart(_) => {}
        }
    });
}

#[tonic::async_trait]
impl VllmAnswers for Engine {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Behaviour::RefusesStart(code) = self.behaviour {
            return Err(Status::new(code, REASON));
        }
        let (tx, rx) = mpsc::channel(8);
        produce(tx, self.behaviour);
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

/// For a TokenSpeed prefill stream that fails after one chunk, use `CutPrefill`.
#[derive(Clone)]
struct TokenSpeedEngine {
    behaviour: Behaviour,
    calls: Arc<AtomicUsize>,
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

#[tonic::async_trait]
impl TokenSpeedAnswers for TokenSpeedEngine {
    #[expect(
        clippy::disallowed_methods,
        reason = "test mock; the producer task ends with its stream"
    )]
    async fn generate(
        &self,
        request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match self.behaviour {
            Behaviour::Completes => {}
            Behaviour::RefusesStart(code) => return Err(Status::new(code, REASON)),
            Behaviour::FailsFirst(_) | Behaviour::FailsAfterTokens(_) => {
                return Err(Status::unimplemented(
                    "a stream failure is not scripted on the TokenSpeed proto here",
                ))
            }
        }
        let request_id = request.into_inner().request_id;
        let (tx, rx) = mpsc::channel(8);
        tokio::spawn(async move {
            for id in 1..=OUTPUT_TOKENS {
                if tx.send(Ok(ts_chunk(&request_id, id))).await.is_err() {
                    return;
                }
            }
            let _ = tx.send(Ok(ts_complete(&request_id))).await;
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

#[derive(Clone)]
struct CutPrefill {
    code: Code,
}

#[tonic::async_trait]
impl TokenSpeedAnswers for CutPrefill {
    #[expect(
        clippy::disallowed_methods,
        reason = "test mock; the producer task ends with its two items"
    )]
    async fn generate(
        &self,
        request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        let request_id = request.into_inner().request_id;
        let code = self.code;
        let (tx, rx) = mpsc::channel(2);
        tokio::spawn(async move {
            let chunk = ts::GenerateResponse {
                request_id,
                response: Some(ts::generate_response::Response::Chunk(
                    ts::GenerateStreamChunk {
                        token_ids: vec![1],
                        prompt_tokens: 1,
                        completion_tokens: 1,
                        index: 0,
                        ..Default::default()
                    },
                )),
            };
            if tx.send(Ok(chunk)).await.is_err() {
                return;
            }
            let _ = tx.send(Err(Status::new(code, REASON))).await;
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn start_engine(behaviour: Behaviour) -> u16 {
    start_engine_of(RuntimeType::Vllm, behaviour).await.0
}

/// The runtime selects sequential dispatch for vLLM and parallel dispatch for TokenSpeed.
/// Returns the port and generate call counter.
async fn start_engine_of(runtime: RuntimeType, behaviour: Behaviour) -> (u16, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let port = match runtime {
        RuntimeType::TokenSpeed => {
            serve_engine(
                TokenSpeedEngine {
                    behaviour,
                    calls: Arc::clone(&calls),
                }
                .into_server(),
            )
            .await
        }
        _ => {
            serve_engine(
                Engine {
                    behaviour,
                    calls: Arc::clone(&calls),
                }
                .into_server(),
            )
            .await
        }
    };
    (port, calls)
}

/// Use the default retry settings with round robin for each role.
async fn build_retrying_pd_router(
    workers: &[(u16, WorkerType)],
    runtime: RuntimeType,
) -> Box<dyn RouterTrait> {
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .build_unchecked();
    build_grpc_router(config, MODEL, grpc_workers(workers, runtime, MODEL)).await
}

/// Disable retries to expose the first attempt's result to the client.
async fn build_pd_router(
    prefill_port: u16,
    decode_port: u16,
    runtime: RuntimeType,
) -> Box<dyn RouterTrait> {
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .disable_retries()
        .build_unchecked();
    build_grpc_router(
        config,
        MODEL,
        grpc_workers(
            &[
                (prefill_port, WorkerType::Prefill),
                (decode_port, WorkerType::Decode),
            ],
            runtime,
            MODEL,
        ),
    )
    .await
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("pd-side-failure-codes-test-tenant"))
}

#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn one_chat(router: &dyn RouterTrait, streamed: bool) -> (http::StatusCode, String) {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": streamed,
    }))
    .unwrap();
    let response = tokio::time::timeout(
        CASE_CAP,
        router.route_chat(None, &tenant(), Arc::new(request), MODEL),
    )
    .await
    .expect("the request must be answered within the case cap");
    let status = response.status();
    let bytes = tokio::time::timeout(
        CASE_CAP,
        axum::body::to_bytes(response.into_body(), 1 << 20),
    )
    .await
    .expect("the response body must end within the case cap")
    .expect("response body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("utf-8 body"),
    )
}

/// Missing or non-string error fields default to `none` for code and an empty message.
fn envelope(body: &str) -> (String, String) {
    let json = serde_json::from_str::<serde_json::Value>(body).unwrap_or_default();
    (
        json["error"]["code"].as_str().unwrap_or("none").to_string(),
        json["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Prefill,
    Decode,
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_side_failure_is_named_by_the_shared_vocabulary_on_the_sequential_shape() {
    use Behaviour::{FailsAfterTokens, FailsFirst, RefusesStart};
    use Side::{Decode, Prefill};

    let rows = [
        (
            Prefill,
            RefusesStart(Code::Unavailable),
            false,
            503,
            "prefill_worker_failed_to_start",
        ),
        (
            Prefill,
            RefusesStart(Code::Cancelled),
            false,
            502,
            "prefill_worker_failed_to_start",
        ),
        (
            Prefill,
            RefusesStart(Code::Unavailable),
            true,
            503,
            "prefill_worker_failed_to_start",
        ),
        (
            Prefill,
            FailsFirst(Code::Internal),
            false,
            500,
            "prefill_stream_error",
        ),
        (
            Prefill,
            FailsFirst(Code::Internal),
            true,
            500,
            "prefill_stream_error",
        ),
        (
            Prefill,
            FailsAfterTokens(Code::Internal),
            false,
            500,
            "prefill_stream_error",
        ),
        (
            Decode,
            RefusesStart(Code::Unavailable),
            false,
            503,
            "decode_worker_failed_to_start",
        ),
        (
            Decode,
            RefusesStart(Code::Cancelled),
            true,
            502,
            "decode_worker_failed_to_start",
        ),
        (
            Decode,
            FailsFirst(Code::Unavailable),
            false,
            503,
            "decode_stream_error",
        ),
        (
            Decode,
            FailsAfterTokens(Code::Unavailable),
            false,
            503,
            "decode_stream_error",
        ),
    ];
    let total = rows.len();
    let mut mismatches = Vec::new();
    for (side, behaviour, streamed, status, code) in rows {
        let case = format!("{side:?} {behaviour:?} streamed={streamed}");
        let (prefill, decode) = match side {
            Prefill => (behaviour, Behaviour::Completes),
            Decode => (Behaviour::Completes, behaviour),
        };
        let prefill_port = start_engine(prefill).await;
        let decode_port = start_engine(decode).await;
        let router = build_pd_router(prefill_port, decode_port, RuntimeType::Vllm).await;

        let (answered, body) = one_chat(router.as_ref(), streamed).await;

        // Report all mismatches in one run.
        let (answered_code, message) = envelope(&body);
        let words = match code {
            "prefill_worker_failed_to_start" => "Prefill worker failed to start: ",
            "decode_worker_failed_to_start" => "Decode worker failed to start: ",
            "prefill_stream_error" => "Prefill stream error: ",
            _ => "Decode stream error: ",
        };
        let right = answered.as_u16() == status
            && answered_code == code
            && message.starts_with(words)
            && message.ends_with(REASON);
        if !right {
            mismatches.push(format!(
                "{case}: expected {status} {code} {words:?}..., got {} {answered_code} {message:?}",
                answered.as_u16()
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} of {total} rows do not answer the shared vocabulary:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_completing_pair_answers_with_the_scripted_completion_count() {
    let prefill_port = start_engine(Behaviour::Completes).await;
    let decode_port = start_engine(Behaviour::Completes).await;
    let router = build_pd_router(prefill_port, decode_port, RuntimeType::Vllm).await;

    let (status, body) = one_chat(router.as_ref(), false).await;

    assert_eq!(status, http::StatusCode::OK, "{body}");
    let json: serde_json::Value = serde_json::from_str(&body).expect("a JSON answer");
    assert_eq!(
        json["usage"]["completion_tokens"].as_u64(),
        Some(u64::from(OUTPUT_TOKENS)),
        "the usage carries the decode's completion count: {body}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decode_stream_that_fails_after_the_response_began_ends_with_the_typed_event() {
    for behaviour in [
        Behaviour::FailsFirst(Code::Unavailable),
        Behaviour::FailsAfterTokens(Code::Unavailable),
    ] {
        let prefill_port = start_engine(Behaviour::Completes).await;
        let decode_port = start_engine(behaviour).await;
        let router = build_pd_router(prefill_port, decode_port, RuntimeType::Vllm).await;

        let (status, body) = one_chat(router.as_ref(), true).await;

        assert_eq!(status, http::StatusCode::OK, "{behaviour:?}: {body}");
        assert!(
            body.contains(r#""type":"stream_error""#),
            "{behaviour:?}: {body}"
        );
        assert!(
            body.contains(&format!("Stream error: {REASON}")),
            "{behaviour:?}: {body}"
        );
        assert!(body.ends_with("data: [DONE]\n\n"), "{behaviour:?}: {body}");
    }
}

/// Draining a cut prefill must give the same stream code as sequential dispatch.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_parallel_prefill_cut_after_it_began_is_its_stream_failure_on_a_collected_answer() {
    let prefill_port = serve_engine(
        CutPrefill {
            code: Code::Internal,
        }
        .into_server(),
    )
    .await;
    let decode_port = serve_canned_worker(Canned {
        model: MODEL,
        gen_delay: Duration::ZERO,
        output_tokens: OUTPUT_TOKENS,
    })
    .await;
    let router = build_pd_router(prefill_port, decode_port, RuntimeType::TokenSpeed).await;

    let (status, body) = one_chat(router.as_ref(), false).await;

    assert_eq!(status, http::StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    let (code, message) = envelope(&body);
    assert_eq!(code, "prefill_stream_error", "{body}");
    assert_eq!(message, format!("Prefill stream error: {REASON}"), "{body}");
}

const SHAPES: [RuntimeType; 2] = [RuntimeType::Vllm, RuntimeType::TokenSpeed];

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sole_workers_own_500_before_its_first_byte_is_the_clients_answer_on_both_shapes() {
    use Behaviour::{Completes, RefusesStart};
    use Side::{Decode, Prefill};

    let mut mismatches = Vec::new();
    for runtime in SHAPES {
        for (side, code) in [
            (Prefill, "prefill_worker_failed_to_start"),
            (Decode, "decode_worker_failed_to_start"),
        ] {
            let (prefill, decode) = match side {
                Prefill => (RefusesStart(Code::Internal), Completes),
                Decode => (Completes, RefusesStart(Code::Internal)),
            };
            let (prefill_port, prefill_calls) = start_engine_of(runtime, prefill).await;
            let (decode_port, decode_calls) = start_engine_of(runtime, decode).await;
            let router = build_retrying_pd_router(
                &[
                    (prefill_port, WorkerType::Prefill),
                    (decode_port, WorkerType::Decode),
                ],
                runtime,
            )
            .await;

            let (answered, body) = one_chat(router.as_ref(), false).await;

            let (answered_code, message) = envelope(&body);
            let right = answered == http::StatusCode::INTERNAL_SERVER_ERROR
                && answered_code == code
                && message.ends_with(REASON);
            if !right {
                mismatches.push(format!(
                    "{runtime:?} {side:?}: expected 500 {code} ...{REASON:?}, got {} {answered_code} {message:?}",
                    answered.as_u16()
                ));
            }
            // One call rules out retry exhaustion. Sequential prefill refusal skips decode.
            let answering_calls = match side {
                Prefill => &prefill_calls,
                Decode => &decode_calls,
            };
            if answering_calls.load(Ordering::SeqCst) != 1 {
                mismatches.push(format!(
                    "{runtime:?} {side:?}: the worker that answered was asked {} times, not once",
                    answering_calls.load(Ordering::SeqCst)
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "the worker's own answer is not the client's:\n{}",
        mismatches.join("\n")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_decode_workers_own_500_fails_over_to_the_free_decode_worker_on_both_shapes() {
    use Behaviour::{Completes, RefusesStart};

    for runtime in SHAPES {
        let (prefill_port, _) = start_engine_of(runtime, Completes).await;
        let (answering_port, answering_calls) =
            start_engine_of(runtime, RefusesStart(Code::Internal)).await;
        let (free_port, free_calls) = start_engine_of(runtime, Completes).await;
        let router = build_retrying_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (answering_port, WorkerType::Decode),
                (free_port, WorkerType::Decode),
            ],
            runtime,
        )
        .await;

        let mut chats = 0;
        while answering_calls.load(Ordering::SeqCst) == 0 {
            assert!(
                chats < CHATS,
                "{runtime:?}: none of {CHATS} chats started on the decode worker that answers 500"
            );
            let (status, body) = one_chat(router.as_ref(), false).await;
            assert_eq!(status, http::StatusCode::OK, "{runtime:?}: {body}");
            chats += 1;
        }

        assert_eq!(
            answering_calls.load(Ordering::SeqCst),
            1,
            "{runtime:?}: the decode worker that answered is asked once, never again for the request"
        );
        assert_eq!(
            free_calls.load(Ordering::SeqCst),
            chats,
            "{runtime:?}: the free decode worker takes the request, as it took each chat before it"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn once_every_decode_worker_answered_its_own_500_the_last_answer_stands_on_both_shapes() {
    use Behaviour::{Completes, RefusesStart};

    for runtime in SHAPES {
        let (prefill_port, _) = start_engine_of(runtime, Completes).await;
        let (first_port, first_calls) =
            start_engine_of(runtime, RefusesStart(Code::Internal)).await;
        let (second_port, second_calls) =
            start_engine_of(runtime, RefusesStart(Code::Internal)).await;
        let router = build_retrying_pd_router(
            &[
                (prefill_port, WorkerType::Prefill),
                (first_port, WorkerType::Decode),
                (second_port, WorkerType::Decode),
            ],
            runtime,
        )
        .await;

        let (status, body) = one_chat(router.as_ref(), false).await;

        assert_eq!(
            status,
            http::StatusCode::INTERNAL_SERVER_ERROR,
            "{runtime:?}: {body}"
        );
        let (code, message) = envelope(&body);
        assert_eq!(code, "decode_worker_failed_to_start", "{runtime:?}: {body}");
        assert!(message.ends_with(REASON), "{runtime:?}: {body}");
        assert_eq!(
            (
                first_calls.load(Ordering::SeqCst),
                second_calls.load(Ordering::SeqCst)
            ),
            (1, 1),
            "{runtime:?}: each decode worker is asked once"
        );
    }
}
