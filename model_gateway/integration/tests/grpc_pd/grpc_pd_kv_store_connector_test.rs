//! With store connectors on both sides, decode reads blocks by prefix hash. The gateway
//! must run decode after prefill writes to the shared store. It creates no handoff and
//! sends neither side KV transfer parameters.
//!
//! Run on the current thread so the thread-local Prometheus recorder captures the mode.

use std::sync::{Arc, Mutex};

use common::{
    decode_stream::{chunk, complete},
    engine_answers::{VllmAnswers, VllmGenerateStream},
    grpc_harness::{build_grpc_router, grpc_router_config, grpc_worker, serve_engine},
    metrics_capture::render_after,
};
use openai_protocol::model_card::ModelCard;
use smg::{middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey};
use smg_grpc_client::vllm_proto as proto;
use smg_worker::{
    identity::basic::{RuntimeType, Worker, WorkerType},
    test_support::RefusedAddress,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::common;

const MODEL: &str = "pd-kv-store-connector-test-model";
/// The mock tokenizer knows token IDs 1 through 3.
const OUTPUT_TOKENS: u32 = 3;
const STORE_CONNECTOR: &str = "MooncakeStoreConnector";
const RENDEZVOUS_CONNECTOR: &str = "MooncakeConnector";

/// Check both KV transfer formats. `typed` tracks the legacy field.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SeenParams {
    json: Option<String>,
    typed: bool,
}

impl SeenParams {
    fn none() -> Self {
        Self {
            json: None,
            typed: false,
        }
    }
}

#[derive(Clone, Default)]
struct RecordingEngine {
    seen: Arc<Mutex<Vec<SeenParams>>>,
}

impl RecordingEngine {
    #[expect(
        clippy::expect_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    fn seen(&self) -> Vec<SeenParams> {
        self.seen.lock().expect("recording lock").clone()
    }
}

#[tonic::async_trait]
impl VllmAnswers for RecordingEngine {
    #[expect(
        clippy::expect_used,
        reason = "test mock - panicking on failure is intentional"
    )]
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        let request = request.into_inner();
        self.seen.lock().expect("recording lock").push(SeenParams {
            json: request.kv_transfer_params_json.clone(),
            typed: request.kv_transfer_params.is_some(),
        });
        // All tokens and the completion must fit before the receiver can drain the channel.
        let (tx, rx) = mpsc::channel(usize::try_from(OUTPUT_TOKENS).unwrap_or(8) + 1);
        for id in 1..=OUTPUT_TOKENS {
            let _ = tx.send(Ok(chunk(id))).await;
        }
        let _ = tx.send(Ok(complete("stop", OUTPUT_TOKENS))).await;
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

async fn start_mock_engine(engine: RecordingEngine) -> u16 {
    serve_engine(engine.into_server()).await
}

struct PairWorker {
    port: u16,
    worker_type: WorkerType,
    connector: &'static str,
    bootstrap_port: Option<u16>,
}

/// vLLM dispatches sequentially with the default pairing mode here.
async fn build_pd_router(workers: &[PairWorker]) -> Box<dyn RouterTrait> {
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .random_policy()
        .build_unchecked();
    let workers = workers
        .iter()
        .map(|worker| {
            let mut builder = grpc_worker(
                worker.port,
                worker.worker_type,
                RuntimeType::Vllm,
                ModelCard::new(MODEL),
            )
            .kv_connector(worker.connector)
            .bootstrap_port(worker.bootstrap_port);
            if worker.worker_type == WorkerType::Prefill {
                builder = builder.kv_engine_id("prefill-0");
            }
            Arc::new(builder.build()) as Arc<dyn Worker>
        })
        .collect();
    build_grpc_router(config, MODEL, workers).await
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("pd-kv-store-connector-test-tenant"))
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
    let response = router
        .route_chat(None, &tenant(), Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("response body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("utf-8 body"),
    )
}

fn mode_count(rendered: &str, mode: &str) -> Option<u64> {
    let label = format!("mode=\"{mode}\"");
    rendered
        .lines()
        .find(|line| line.starts_with("smg_pd_kv_connector_mode_total{") && line.contains(&label))
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

/// A prefill engine ID and bootstrap port alone must not trigger a rendezvous in store mode.
#[test]
fn a_store_pair_runs_prefill_then_decode_with_no_handoff_params() {
    let prefill = RecordingEngine::default();
    let decode = RecordingEngine::default();
    let (prefill_engine, decode_engine) = (prefill.clone(), decode.clone());
    let rendered = render_after(|| async move {
        let prefill_port = start_mock_engine(prefill_engine).await;
        let decode_port = start_mock_engine(decode_engine).await;
        let refused = RefusedAddress::reserve();
        let router = build_pd_router(&[
            PairWorker {
                port: prefill_port,
                worker_type: WorkerType::Prefill,
                connector: STORE_CONNECTOR,
                bootstrap_port: Some(refused.port()),
            },
            PairWorker {
                port: decode_port,
                worker_type: WorkerType::Decode,
                connector: STORE_CONNECTOR,
                bootstrap_port: None,
            },
        ])
        .await;
        let (status, body) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::OK, "{body}");
        assert!(body.contains("data: [DONE]"), "{body}");
    });
    assert_eq!(prefill.seen(), [SeenParams::none()], "the prefill side");
    assert_eq!(decode.seen(), [SeenParams::none()], "the decode side");
    assert_eq!(mode_count(&rendered, "store"), Some(1), "{rendered}");
    assert_eq!(mode_count(&rendered, "passthrough"), None, "{rendered}");
}

/// Reject this pair at placement. The store decode never dials the bootstrap address,
/// so the rendezvous prefill would pin its blocks for a pull that never comes.
#[test]
fn a_store_worker_never_pairs_with_a_rendezvous_worker_of_the_same_family() {
    let prefill = RecordingEngine::default();
    let decode = RecordingEngine::default();
    let (prefill_engine, decode_engine) = (prefill.clone(), decode.clone());
    render_after(|| async move {
        let prefill_port = start_mock_engine(prefill_engine).await;
        let decode_port = start_mock_engine(decode_engine).await;
        let refused = RefusedAddress::reserve();
        let router = build_pd_router(&[
            PairWorker {
                port: prefill_port,
                worker_type: WorkerType::Prefill,
                connector: RENDEZVOUS_CONNECTOR,
                bootstrap_port: Some(refused.port()),
            },
            PairWorker {
                port: decode_port,
                worker_type: WorkerType::Decode,
                connector: STORE_CONNECTOR,
                bootstrap_port: None,
            },
        ])
        .await;
        let (status, body) = one_streaming_chat(router.as_ref()).await;
        assert_eq!(status, http::StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert!(body.contains("no_compatible_pd_pair"), "{body}");
    });
    assert!(prefill.seen().is_empty(), "{:?}", prefill.seen());
    assert!(decode.seen().is_empty(), "{:?}", decode.seen());
}
