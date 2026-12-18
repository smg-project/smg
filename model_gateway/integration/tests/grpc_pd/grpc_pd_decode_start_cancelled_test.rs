//! In sequential vLLM dispatch, a decode worker can die as the call arrives. If its connection
//! closes under the call, the gateway can see `CANCELLED` before the stream opens. Charge the
//! worker a backend error and retry on another decode worker if available. With no alternative,
//! return 502 with the decode error code. A 400 would blame the request and discourage retry.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use common::{
    decode_stream::produce_after,
    engine_answers::{VllmAnswers, VllmGenerateStream},
    grpc_harness::{build_grpc_router, grpc_router_config, grpc_workers, serve_engine},
    metrics_capture::render_after,
};
use smg::{middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey};
use smg_grpc_client::vllm_proto as proto;
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::common;

const MODEL: &str = "pd-decode-start-cancelled-test-model";
/// The mock tokenizer knows token IDs 1 through 3.
const OUTPUT_TOKENS: u32 = 3;
/// Bound each wait for headers or body separately to catch hangs before the request timeout.
const CASE_CAP: Duration = Duration::from_secs(30);
/// The words tonic puts on a call whose connection closed under it.
const CANCEL_MESSAGE: &str = "operation was canceled";
/// Allow more than a full rotation over two workers. Round robin chooses its starting point.
const CHATS: usize = 4;

#[derive(Clone, Copy)]
enum Behaviour {
    /// `OUTPUT_TOKENS` tokens, then a `stop` completion.
    Completes,
    CancelsStart,
}

#[derive(Clone)]
struct Engine {
    behaviour: Behaviour,
    calls: Arc<AtomicUsize>,
}

impl Engine {
    fn new(behaviour: Behaviour) -> Self {
        Self {
            behaviour,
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
        if matches!(self.behaviour, Behaviour::CancelsStart) {
            return Err(Status::cancelled(CANCEL_MESSAGE));
        }
        let (tx, rx) = mpsc::channel(8);
        produce_after(tx, Duration::ZERO, OUTPUT_TOKENS);
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn start_mock_engine(engine: Engine) -> u16 {
    serve_engine(engine.into_server()).await
}

async fn build_pd_router(workers: &[(u16, WorkerType)]) -> Box<dyn RouterTrait> {
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .build_unchecked();
    build_grpc_router(
        config,
        MODEL,
        grpc_workers(workers, RuntimeType::Vllm, MODEL),
    )
    .await
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("pd-decode-start-cancelled-test-tenant"))
}

#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn one_streaming_chat(router: &dyn RouterTrait) -> (http::StatusCode, String) {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": true,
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

/// An absent counter and a counter with no matching samples both contribute zero.
fn counter(rendered: &str, name: &str, labels: &[String]) -> f64 {
    let prefix = format!("{name}{{");
    rendered
        .lines()
        .filter(|line| line.starts_with(&prefix))
        .filter(|line| labels.iter().all(|label| line.contains(label.as_str())))
        .filter_map(|line| line.rsplit(' ').next())
        .filter_map(|value| value.parse::<f64>().ok())
        .sum()
}

fn worker_errors(rendered: &str, worker_type: &str, error_type: &str) -> f64 {
    counter(
        rendered,
        "smg_worker_errors_total",
        &[
            format!("worker_type=\"{worker_type}\""),
            format!("error_type=\"{error_type}\""),
        ],
    )
}

fn router_errors(rendered: &str, error_type: &str) -> f64 {
    counter(
        rendered,
        "smg_router_request_errors_total",
        &[
            "backend_type=\"pd\"".to_string(),
            format!("error_type=\"{error_type}\""),
        ],
    )
}

#[test]
fn a_decode_start_the_worker_cancelled_is_retried_on_another_decode_worker() {
    let prefill = Engine::new(Behaviour::Completes);
    let cancelling = Engine::new(Behaviour::CancelsStart);
    let healthy = Engine::new(Behaviour::Completes);
    let (cancelling_calls, healthy_calls) = (cancelling.clone(), healthy.clone());
    let reached = cancelling.clone();
    let mut chats = 0;
    let sent = &mut chats;
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let cancelling_port = start_mock_engine(cancelling).await;
        let healthy_port = start_mock_engine(healthy).await;
        let router = build_pd_router(&[
            (prefill_port, WorkerType::Prefill),
            (cancelling_port, WorkerType::Decode),
            (healthy_port, WorkerType::Decode),
        ])
        .await;
        while reached.calls() == 0 {
            assert!(
                *sent < CHATS,
                "none of {CHATS} chats started on the worker that cancels"
            );
            let (status, body) = one_streaming_chat(router.as_ref()).await;
            assert_eq!(status, http::StatusCode::OK, "{body}");
            assert!(body.contains(r#""finish_reason":"stop""#), "{body}");
            assert!(body.contains("data: [DONE]"), "{body}");
            assert!(!body.contains(r#""error""#), "{body}");
            *sent += 1;
        }
    });
    assert_eq!(
        cancelling_calls.calls(),
        1,
        "cancelled once, never asked again"
    );
    assert_eq!(
        healthy_calls.calls(),
        chats,
        "the retry went to the other decode worker, as each chat before it"
    );
    assert_eq!(
        worker_errors(&rendered, "decode", "backend_error"),
        1.0,
        "the cancelled worker is charged one backend error:\n{rendered}"
    );
    assert_eq!(
        worker_errors(&rendered, "decode", "validation_error"),
        0.0,
        "{rendered}"
    );
    assert_eq!(
        router_errors(&rendered, "validation_error"),
        0.0,
        "nothing about the request was wrong:\n{rendered}"
    );
}

#[test]
fn a_decode_start_the_worker_cancelled_with_no_other_worker_is_a_502_not_a_400() {
    let prefill = Engine::new(Behaviour::Completes);
    let cancelling = Engine::new(Behaviour::CancelsStart);
    let cancelling_calls = cancelling.clone();
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill).await;
        let cancelling_port = start_mock_engine(cancelling).await;
        let router = build_pd_router(&[
            (prefill_port, WorkerType::Prefill),
            (cancelling_port, WorkerType::Decode),
        ])
        .await;
        let (status, body) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::BAD_GATEWAY, "{body}");
        assert!(body.contains("decode_worker_failed_to_start"), "{body}");
        assert!(body.contains(CANCEL_MESSAGE), "{body}");
        assert!(
            !body.contains("invalid_request_error"),
            "not the request's fault:\n{body}"
        );
    });
    assert!(
        cancelling_calls.calls() >= 1,
        "the only decode worker was asked at least once"
    );
    assert!(
        worker_errors(&rendered, "decode", "backend_error") >= 1.0,
        "the cancelled worker is charged:\n{rendered}"
    );
    assert_eq!(
        router_errors(&rendered, "validation_error"),
        0.0,
        "{rendered}"
    );
    assert!(
        router_errors(&rendered, "backend_error") >= 1.0,
        "the request counts as a backend error on the PD backend:\n{rendered}"
    );
}
