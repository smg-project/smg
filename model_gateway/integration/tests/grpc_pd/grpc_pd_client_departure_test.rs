//! If the client leaves before the first decode response, KV transfer may still be underway.
//! Defer abort until that response confirms handoff or the wait expires. Streaming keeps
//! the usual cap. Here a non-streaming decode sends only the whole answer, so its abort
//! waits at most the decode bound from departure.
//!
//! Both mocks finish prefill immediately. The registered runtime selects parallel dispatch
//! for TokenSpeed and sequential dispatch for vLLM.

use std::{
    future::Future,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use common::{
    decode_stream::{chunk, complete, complete_with},
    engine_answers::{
        TokenSpeedAnswers, TokenSpeedGenerateStream, VllmAnswers, VllmGenerateStream,
    },
    grpc_harness::{
        build_grpc_router, grpc_router_config, grpc_worker, serve_canned_worker, serve_engine,
        Canned,
    },
};
use openai_protocol::model_card::ModelCard;
use smg::{middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey};
use smg_grpc_client::{tokenspeed_scheduler::tokenspeed_proto as ts, vllm_proto as proto};
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};
use tokio::sync::{mpsc, Notify};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::common;

const MODEL: &str = "pd-client-departure-test-model";
const OUTPUT_TOKENS: u32 = 3;
/// Default decode wedge threshold for these short prompts.
const BOUND: Duration = Duration::from_secs(3);
/// Allowed delay beyond `BOUND` before the test treats the abort as waiting for the answer.
const SLACK: Duration = Duration::from_secs(1);
const LEAVE_AFTER: Duration = Duration::from_millis(500);
/// Delay from departure past `BOUND + SLACK` but within the case, so a late abort is detectable.
const ANSWER_AFTER: Duration = Duration::from_secs(6);
/// Delay from departure short enough to test handoff before the bound expires.
const FIRST_TOKEN_AFTER: Duration = Duration::from_secs(1);
const CASE_CAP: Duration = Duration::from_secs(20);

#[derive(Clone, Copy)]
enum Answer {
    /// One `Complete` after [`ANSWER_AFTER`] (a non-streaming generation).
    WholeAnswerLate,
    /// The first token after [`FIRST_TOKEN_AFTER`], the rest at once.
    FirstTokenLate,
}

#[derive(Clone, Default)]
struct Instants(Arc<Mutex<Vec<Instant>>>);

impl Instants {
    #[expect(clippy::expect_used, reason = "test helper")]
    fn note(&self) {
        self.0.lock().expect("instants lock").push(Instant::now());
    }

    #[expect(clippy::expect_used, reason = "test helper")]
    async fn first_within(&self, within: Duration) -> Option<Instant> {
        let started = Instant::now();
        while started.elapsed() < within {
            if let Some(at) = self.0.lock().expect("instants lock").first().copied() {
                return Some(at);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        None
    }

    #[expect(clippy::expect_used, reason = "test helper")]
    fn count(&self) -> usize {
        self.0.lock().expect("instants lock").len()
    }
}

/// `at` records abort times. Start the answer delay at `client_left` to keep departure first.
#[derive(Clone, Default)]
struct Aborts {
    calls: Instants,
    at: Instants,
    client_left: Arc<Notify>,
}

impl Aborts {
    /// Anchor departure to the engine taking the request so a slow host cannot reverse the order.
    #[expect(clippy::expect_used, reason = "test helper")]
    async fn leave(&self, after: Duration) {
        let called_at = self
            .calls
            .first_within(CASE_CAP)
            .await
            .expect("the decode engine must take the request");
        tokio::time::sleep_until((called_at + after).into()).await;
    }
}

async fn until_the_leave<T>(
    aborts: &Aborts,
    after: Duration,
    routed: impl Future<Output = T>,
) -> Option<T> {
    tokio::select! {
        output = routed => Some(output),
        () = aborts.leave(after) => None,
    }
}

#[derive(Clone)]
struct TokenSpeedDecode {
    answer: Answer,
    aborts: Aborts,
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
fn produce_ts(
    tx: mpsc::Sender<Result<ts::GenerateResponse, Status>>,
    request_id: String,
    answer: Answer,
    client_left: Arc<Notify>,
) {
    tokio::spawn(async move {
        client_left.notified().await;
        match answer {
            Answer::WholeAnswerLate => {
                tokio::time::sleep(ANSWER_AFTER).await;
                let _ = tx.send(Ok(ts_complete(&request_id))).await;
            }
            Answer::FirstTokenLate => {
                tokio::time::sleep(FIRST_TOKEN_AFTER).await;
                for id in 1..=OUTPUT_TOKENS {
                    if tx.send(Ok(ts_chunk(&request_id, id))).await.is_err() {
                        return;
                    }
                }
                let _ = tx.send(Ok(ts_complete(&request_id))).await;
            }
        }
    });
}

#[tonic::async_trait]
impl TokenSpeedAnswers for TokenSpeedDecode {
    async fn generate(
        &self,
        request: Request<ts::GenerateRequest>,
    ) -> Result<Response<TokenSpeedGenerateStream>, Status> {
        self.aborts.calls.note();
        let (tx, rx) = mpsc::channel(8);
        produce_ts(
            tx,
            request.into_inner().request_id,
            self.answer,
            self.aborts.client_left.clone(),
        );
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn abort(
        &self,
        _request: Request<ts::AbortRequest>,
    ) -> Result<Response<ts::AbortResponse>, Status> {
        self.aborts.at.note();
        Ok(Response::new(ts::AbortResponse::default()))
    }
}

#[derive(Clone)]
struct VllmPrefill;

#[tonic::async_trait]
impl VllmAnswers for VllmPrefill {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        let (tx, rx) = mpsc::channel(2);
        let _ = tx.try_send(Ok(complete_with("stop", Vec::new())));
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn abort(
        &self,
        _request: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        Ok(Response::new(proto::AbortResponse::default()))
    }
}

#[derive(Clone)]
struct VllmDecode {
    answer: Answer,
    aborts: Aborts,
}

#[expect(
    clippy::disallowed_methods,
    reason = "test mock; the producer task ends with its stream"
)]
fn produce_vllm(
    tx: mpsc::Sender<Result<proto::GenerateResponse, Status>>,
    answer: Answer,
    client_left: Arc<Notify>,
) {
    tokio::spawn(async move {
        client_left.notified().await;
        match answer {
            Answer::WholeAnswerLate => {
                tokio::time::sleep(ANSWER_AFTER).await;
                let _ = tx.send(Ok(complete("stop", OUTPUT_TOKENS))).await;
            }
            Answer::FirstTokenLate => {
                tokio::time::sleep(FIRST_TOKEN_AFTER).await;
                for id in 1..=OUTPUT_TOKENS {
                    if tx.send(Ok(chunk(id))).await.is_err() {
                        return;
                    }
                }
                let _ = tx.send(Ok(complete("stop", OUTPUT_TOKENS))).await;
            }
        }
    });
}

#[tonic::async_trait]
impl VllmAnswers for VllmDecode {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        self.aborts.calls.note();
        let (tx, rx) = mpsc::channel(8);
        produce_vllm(tx, self.answer, self.aborts.client_left.clone());
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn abort(
        &self,
        _request: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        self.aborts.at.note();
        Ok(Response::new(proto::AbortResponse::default()))
    }
}

async fn build_pd_router(
    endpoints: &[(u16, WorkerType)],
    runtime: RuntimeType,
) -> Box<dyn RouterTrait> {
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .build_unchecked();
    let workers: Vec<Arc<dyn Worker>> = endpoints
        .iter()
        .map(|&(port, worker_type)| {
            Arc::new(grpc_worker(port, worker_type, runtime, ModelCard::new(MODEL)).build())
                as Arc<dyn Worker>
        })
        .collect();
    build_grpc_router(config, MODEL, workers).await
}

async fn parallel_pair(answer: Answer) -> (Box<dyn RouterTrait>, Aborts) {
    let prefill_port = serve_canned_worker(Canned {
        model: MODEL,
        gen_delay: Duration::ZERO,
        output_tokens: OUTPUT_TOKENS,
    })
    .await;
    let decode = TokenSpeedDecode {
        answer,
        aborts: Aborts::default(),
    };
    let aborts = decode.aborts.clone();
    let decode_port = serve_engine(decode.into_server()).await;
    let router = build_pd_router(
        &[
            (prefill_port, WorkerType::Prefill),
            (decode_port, WorkerType::Decode),
        ],
        RuntimeType::TokenSpeed,
    )
    .await;
    (router, aborts)
}

async fn sequential_pair(answer: Answer) -> (Box<dyn RouterTrait>, Aborts) {
    let prefill_port = serve_engine(VllmPrefill.into_server()).await;
    let decode = VllmDecode {
        answer,
        aborts: Aborts::default(),
    };
    let aborts = decode.aborts.clone();
    let decode_port = serve_engine(decode.into_server()).await;
    let router = build_pd_router(
        &[
            (prefill_port, WorkerType::Prefill),
            (decode_port, WorkerType::Decode),
        ],
        RuntimeType::Vllm,
    )
    .await;
    (router, aborts)
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("pd-client-departure-test-tenant"))
}

/// A disconnect drops the request future, or the unread body if streaming headers arrived
/// first. Sequential streaming opens with the first token. Signal departure after the drop.
#[expect(clippy::unwrap_used, reason = "test helper")]
async fn chat_whose_client_leaves(
    router: &dyn RouterTrait,
    aborts: &Aborts,
    streaming: bool,
) -> Instant {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": streaming,
    }))
    .unwrap();
    let routed = until_the_leave(
        aborts,
        LEAVE_AFTER,
        router.route_chat(None, &tenant(), Arc::new(request), MODEL),
    )
    .await;
    if let Some(response) = routed {
        assert!(
            streaming,
            "a non-streaming answer must not be in before its decode side's one response: \
             one came with {}",
            response.status()
        );
        assert_eq!(response.status(), http::StatusCode::OK);
        aborts.leave(LEAVE_AFTER).await;
        drop(response);
    }
    let left_at = Instant::now();
    aborts.client_left.notify_one();
    left_at
}

#[expect(clippy::expect_used, reason = "test assertion")]
async fn assert_aborted_within_the_bound(aborts: &Aborts, left_at: Instant) {
    let aborted_at = aborts
        .at
        .first_within(CASE_CAP)
        .await
        .expect("the decode engine must be asked to abort once the client left");
    let after_leave = aborted_at.saturating_duration_since(left_at);
    assert!(
        after_leave >= BOUND.saturating_sub(Duration::from_millis(200)),
        "the abort must still wait out the decode bound for the handoff: it came {after_leave:?} after the leave"
    );
    assert!(
        after_leave <= BOUND + SLACK,
        "the abort must reach the decode engine within the decode bound of the client's leave \
         ({BOUND:?} and {SLACK:?} of slack), not with the answer: it came {after_leave:?} after"
    );
    assert_eq!(aborts.calls.count(), 1, "one decode call");
}

#[expect(clippy::expect_used, reason = "test assertion")]
async fn assert_aborted_after_the_first_token(aborts: &Aborts, left_at: Instant) {
    let aborted_at = aborts
        .at
        .first_within(CASE_CAP)
        .await
        .expect("the decode engine must be asked to abort once the client left");
    let after_leave = aborted_at.saturating_duration_since(left_at);
    assert!(
        after_leave >= FIRST_TOKEN_AFTER,
        "the abort must wait for the first token (due {FIRST_TOKEN_AFTER:?} after the leave): \
         it came {after_leave:?} after the leave"
    );
    assert!(
        after_leave <= BOUND + SLACK,
        "the abort must follow the first token closely: it came {after_leave:?} after the leave"
    );
}

#[tokio::test]
async fn a_parallel_plain_decode_is_aborted_within_the_bound_of_the_clients_leave() {
    let (router, aborts) = parallel_pair(Answer::WholeAnswerLate).await;
    let left_at = chat_whose_client_leaves(router.as_ref(), &aborts, false).await;
    assert_aborted_within_the_bound(&aborts, left_at).await;
}

#[tokio::test]
async fn a_sequential_plain_decode_is_aborted_within_the_bound_of_the_clients_leave() {
    let (router, aborts) = sequential_pair(Answer::WholeAnswerLate).await;
    let left_at = chat_whose_client_leaves(router.as_ref(), &aborts, false).await;
    assert_aborted_within_the_bound(&aborts, left_at).await;
}

#[tokio::test]
async fn a_parallel_streamed_decode_left_before_its_first_token_is_aborted_after_that_token() {
    let (router, aborts) = parallel_pair(Answer::FirstTokenLate).await;
    let left_at = chat_whose_client_leaves(router.as_ref(), &aborts, true).await;
    assert_aborted_after_the_first_token(&aborts, left_at).await;
}

#[tokio::test]
async fn a_sequential_streamed_decode_left_before_its_first_token_is_aborted_after_that_token() {
    let (router, aborts) = sequential_pair(Answer::FirstTokenLate).await;
    let left_at = chat_whose_client_leaves(router.as_ref(), &aborts, true).await;
    assert_aborted_after_the_first_token(&aborts, left_at).await;
}
