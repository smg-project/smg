use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::http::StatusCode;
use futures::Stream;
use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{
    completion::CompletionRequest,
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use serde_json::json;
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType, NIXL_CONNECTOR},
    pd::pairing::{PdPairingMode, PAIRING_PROTOCOL_LABEL},
};
use tokio::sync::Notify;
use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

use crate::{
    config::types::{PolicyConfig, RetryConfig},
    policies::PolicyRegistry,
    routers::{
        common::snapshot::WorkerRegistry,
        error::extract_error_code_from_response,
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::SharedComponents,
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps, RequestPipeline},
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    },
};

const MODEL: &str = "seq-pd-deregister-model";

type GenerateStream = Pin<Box<dyn Stream<Item = Result<vllm::GenerateResponse, Status>> + Send>>;
type TokenizerStream =
    Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;
type KvEventStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;

#[derive(Clone)]
struct HeldVllmStub {
    hits: Arc<AtomicUsize>,
    reached: Arc<Notify>,
    release: Arc<Notify>,
    hold: bool,
    kv_params_json: Option<String>,
}

impl HeldVllmStub {
    fn held(kv_params_json: Option<&str>) -> Self {
        Self {
            hits: Arc::new(AtomicUsize::new(0)),
            reached: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            hold: true,
            kv_params_json: kv_params_json.map(str::to_owned),
        }
    }

    fn immediate() -> Self {
        Self {
            hits: Arc::new(AtomicUsize::new(0)),
            reached: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            hold: false,
            kv_params_json: None,
        }
    }
}

fn unimplemented<T>() -> Result<TonicResponse<T>, Status> {
    Err(Status::unimplemented("unused in sequential PD test stub"))
}

#[tonic::async_trait]
impl VllmEngine for HeldVllmStub {
    type GenerateStream = GenerateStream;
    type GetTokenizerStream = TokenizerStream;
    type SubscribeKvEventsStream = KvEventStream;

    async fn generate(
        &self,
        _request: TonicRequest<vllm::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
        self.hits.fetch_add(1, Ordering::SeqCst);
        self.reached.notify_one();
        if self.hold {
            self.release.notified().await;
        }
        let complete = vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete {
                    output_ids: vec![42],
                    finish_reason: "stop".to_owned(),
                    prompt_tokens: 2,
                    completion_tokens: 1,
                    kv_transfer_params_json: self.kv_params_json.clone(),
                    ..Default::default()
                },
            )),
        };
        Ok(TonicResponse::new(Box::pin(futures::stream::iter([Ok(
            complete,
        )]))))
    }

    async fn abort(
        &self,
        _request: TonicRequest<vllm::AbortRequest>,
    ) -> Result<TonicResponse<vllm::AbortResponse>, Status> {
        Ok(TonicResponse::new(vllm::AbortResponse::default()))
    }

    async fn embed(
        &self,
        _request: TonicRequest<vllm::EmbedRequest>,
    ) -> Result<TonicResponse<vllm::EmbedResponse>, Status> {
        unimplemented()
    }

    async fn health_check(
        &self,
        _request: TonicRequest<vllm::HealthCheckRequest>,
    ) -> Result<TonicResponse<vllm::HealthCheckResponse>, Status> {
        unimplemented()
    }

    async fn flush_cache(
        &self,
        _request: TonicRequest<common::FlushCacheRequest>,
    ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
        unimplemented()
    }

    async fn start_profile(
        &self,
        _request: TonicRequest<common::StartProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        unimplemented()
    }

    async fn stop_profile(
        &self,
        _request: TonicRequest<common::StopProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        unimplemented()
    }

    async fn get_model_info(
        &self,
        _request: TonicRequest<vllm::GetModelInfoRequest>,
    ) -> Result<TonicResponse<vllm::GetModelInfoResponse>, Status> {
        unimplemented()
    }

    async fn get_server_info(
        &self,
        _request: TonicRequest<vllm::GetServerInfoRequest>,
    ) -> Result<TonicResponse<vllm::GetServerInfoResponse>, Status> {
        unimplemented()
    }

    async fn get_loads(
        &self,
        _request: TonicRequest<vllm::GetLoadsRequest>,
    ) -> Result<TonicResponse<vllm::GetLoadsResponse>, Status> {
        unimplemented()
    }

    async fn get_tokenizer(
        &self,
        _request: TonicRequest<common::GetTokenizerRequest>,
    ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
        unimplemented()
    }

    async fn subscribe_kv_events(
        &self,
        _request: TonicRequest<common::SubscribeKvEventsRequest>,
    ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
        unimplemented()
    }
}

async fn serve_vllm(stub: HeldVllmStub) -> u16 {
    let router = Server::builder().add_service(VllmEngineServer::new(stub));
    serve_on_loopback(router).await.0.port()
}

fn grpc_vllm_worker(port: u16, worker_type: WorkerType, protocol: &str) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .kv_connector(NIXL_CONNECTOR)
        .label(PAIRING_PROTOCOL_LABEL, protocol)
        .model(ModelCard::new(MODEL))
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            success_threshold: 1,
            timeout_duration: Duration::from_secs(60),
            window_duration: Duration::from_secs(60),
        })
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

async fn build_components(worker_registry: Arc<WorkerRegistry>) -> Arc<SharedComponents> {
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    tokenizer_registry
        .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
        .await
        .expect("load mock tokenizer");
    Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    })
}

fn build_pipeline(registry: Arc<WorkerRegistry>) -> RequestPipeline {
    let policies = Arc::new(
        PolicyRegistry::new(PolicyConfig::RoundRobin).with_pd_pairing_mode(PdPairingMode::Strict),
    );
    let deps = PipelineDeps::new(registry, policies, None, None, Duration::from_secs(60));
    RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("sequential PD completion pipeline")
}

fn single_attempt_retry() -> RetryConfig {
    RetryConfig {
        max_retries: 1,
        initial_backoff_ms: 1,
        max_backoff_ms: 1,
        ..Default::default()
    }
}

fn completion_request() -> Arc<CompletionRequest> {
    Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "prompt": "hello world",
            "max_tokens": 1,
            "stream": false,
        }))
        .expect("valid completion request"),
    )
}

async fn send_completion(
    pipeline: &RequestPipeline,
    components: &Arc<SharedComponents>,
    retry: &RetryConfig,
) -> axum::response::Response {
    pipeline
        .execute_completion(
            completion_request(),
            None,
            MODEL.to_owned(),
            Arc::clone(components),
            None,
            None,
            Some(retry),
        )
        .await
}

#[tokio::test]
async fn grpc_sequential_pd_rejects_deregistered_and_replaced_decode_at_same_url() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let decode_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let decode_port = serve_vllm(decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(decode_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let pipeline = build_pipeline(Arc::clone(&registry));
    let components = build_components(Arc::clone(&registry)).await;
    let retry = single_attempt_retry();

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        assert_eq!((prefill.load(), d1.load()), (1, 1));

        let removed = registry.remove_by_url(d1.url());
        assert!(removed.is_some());

        let d2 = grpc_vllm_worker(decode_port, WorkerType::Decode, "v2");
        registry.register(Arc::clone(&d2));

        let req_b = send_completion(&pipeline, &components, &retry).await;
        assert_eq!(req_b.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            extract_error_code_from_response(&req_b),
            "no_compatible_pd_pair"
        );

        prefill_stub.release.notify_one();
        d2
    };

    let (response, d2) = tokio::join!(served, meanwhile);
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 0);
    assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
    assert_eq!(prefill.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn grpc_sequential_pd_succeeds_when_decode_stays_registered() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let decode_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let decode_port = serve_vllm(decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(decode_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let pipeline = build_pipeline(Arc::clone(&registry));
    let components = build_components(Arc::clone(&registry)).await;
    let retry = single_attempt_retry();

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        prefill_stub.release.notify_one();
    };

    let (response, ()) = tokio::join!(served, meanwhile);
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 1);
    assert_eq!((prefill.load(), d1.load()), (0, 0));
}
