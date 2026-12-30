use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::http::StatusCode;
use futures::Stream;
use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use mock_worker::{
    config::{Config as MockConfig, SchedulerWire},
    grpc::serve_with_listener,
    overrides::fresh_for_port,
};
use openai_protocol::{
    completion::CompletionRequest,
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use serde_json::json;
use smg_grand_central::document::{AppliedSpec, PolicySpec};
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
use tokio::{net::TcpListener, sync::Notify};
use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

use crate::{
    config::types::RetryConfig,
    middleware::TenantRequestMeta,
    observability::metrics::metrics_labels,
    policies::PolicyRegistry,
    routers::{
        common::{
            pd_admission::{try_admit_decode, Tried},
            placement::{
                hold::limited_spec,
                tests::{engine_on, engine_registry, hearing_pairs_on, placing, stock_engine_on},
            },
            rate_limit_cell::RateLimitCell,
            snapshot::WorkerRegistry,
        },
        error::{extract_error_code_from_response, POLICY_RATE_LIMIT_CODE},
        grpc::{
            backend_client::{get_backend_client, BasicWorkerBuilder},
            context::SharedComponents,
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps, RequestPipeline},
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils::{self, error_reason_for_response},
        },
    },
    tenant::TenantKey,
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
    hold: Arc<AtomicBool>,
    kv_params_json: Option<String>,
}

impl HeldVllmStub {
    fn held(kv_params_json: Option<&str>) -> Self {
        Self {
            hits: Arc::new(AtomicUsize::new(0)),
            reached: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            hold: Arc::new(AtomicBool::new(true)),
            kv_params_json: kv_params_json.map(str::to_owned),
        }
    }

    fn immediate() -> Self {
        Self {
            hits: Arc::new(AtomicUsize::new(0)),
            reached: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            hold: Arc::new(AtomicBool::new(false)),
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
        if self.hold.load(Ordering::SeqCst) {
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
        published_tokenizers: Arc::new(crate::workflow::PublishedTokenizers::new(Arc::clone(
            &tokenizer_registry,
        ))),
        tokenizer_registry,
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    })
}

fn strict_policies() -> Arc<PolicyRegistry> {
    Arc::new(engine_registry().with_pd_pairing_mode(PdPairingMode::Strict))
}

fn build_pipeline_in_mode(
    registry: Arc<WorkerRegistry>,
    policies: Arc<PolicyRegistry>,
    mode: Mode,
) -> RequestPipeline {
    let deps = PipelineDeps::new(registry, policies, None, None, Duration::from_secs(60));
    RequestPipeline::build(Endpoint::Completion, mode, &deps)
        .expect("sequential PD completion pipeline")
}

fn build_pipeline_with(
    registry: Arc<WorkerRegistry>,
    policies: Arc<PolicyRegistry>,
) -> RequestPipeline {
    build_pipeline_in_mode(registry, policies, Mode::PrefillDecode)
}

fn build_pipeline(registry: Arc<WorkerRegistry>) -> RequestPipeline {
    let policies = strict_policies();
    stock_engine_on(&policies, "round_robin");
    build_pipeline_with(registry, policies)
}

fn retry_config(max_retries: u32) -> RetryConfig {
    RetryConfig {
        max_retries,
        initial_backoff_ms: 1,
        max_backoff_ms: 1,
        ..Default::default()
    }
}

async fn served_beside<T>(
    served: impl Future<Output = axum::response::Response>,
    meanwhile: impl Future<Output = T>,
) -> (axum::response::Response, T) {
    const LIMIT: Duration = Duration::from_secs(10);
    tokio::pin!(served, meanwhile);
    let stepped = tokio::time::timeout(LIMIT, async {
        tokio::select! {
            biased;
            stepped = &mut meanwhile => stepped,
            response = &mut served => {
                panic!(
                    "answered {} before the coordination steps ended",
                    response.status()
                )
            }
        }
    })
    .await
    .expect("coordination steps timed out");
    let response = tokio::time::timeout(LIMIT, served)
        .await
        .expect("request timed out after coordination steps");
    (response, stepped)
}

fn completion_request(max_tokens: Option<u32>) -> Arc<CompletionRequest> {
    Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "prompt": "hello world",
            "max_tokens": max_tokens,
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
    send_completion_of(Some(1), pipeline, components, retry).await
}

async fn send_completion_of(
    max_tokens: Option<u32>,
    pipeline: &RequestPipeline,
    components: &Arc<SharedComponents>,
    retry: &RetryConfig,
) -> axum::response::Response {
    pipeline
        .execute_completion(
            completion_request(max_tokens),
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
    // With no limit stated the engine is owed nothing of the decode, and nothing is asked behind
    // the prefill.
    for max_tokens in [Some(1), None] {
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
        let retry = retry_config(1);

        let served = send_completion_of(max_tokens, &pipeline, &components, &retry);
        let meanwhile = async {
            prefill_stub.reached.notified().await;
            assert_eq!((prefill.load(), d1.load()), (1, 1));

            let removed = registry.remove_by_url(d1.url());
            assert!(removed.is_some());

            let d2 = grpc_vllm_worker(decode_port, WorkerType::Decode, "v2");
            registry.register(Arc::clone(&d2));

            let req_b = send_completion_of(max_tokens, &pipeline, &components, &retry).await;
            assert_eq!(req_b.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                extract_error_code_from_response(&req_b),
                "no_compatible_pd_pair"
            );

            prefill_stub.release.notify_one();
            d2
        };

        let (response, d2) = served_beside(served, meanwhile).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{max_tokens:?}"
        );
        assert_eq!(
            extract_error_code_from_response(&response),
            "decode_worker_failed_to_start"
        );
        assert_eq!(
            error_reason_for_response(&response),
            metrics_labels::REASON_NO_AVAILABLE_WORKERS
        );
        assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 0);
        assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
        assert_eq!(prefill.circuit_breaker_state(), CircuitState::Closed);
        assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
    }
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
    let retry = retry_config(1);

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        prefill_stub.release.notify_one();
    };

    let (response, ()) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 1);
    assert_eq!((prefill.load(), d1.load()), (0, 0));
}

#[tokio::test]
async fn grpc_deregistered_decode_releases_grand_central_booking_without_dispatching() {
    for later in [false, true] {
        let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
        let decode_stub = HeldVllmStub::immediate();
        let prefill_port = serve_vllm(prefill_stub.clone()).await;
        let decode_port = serve_vllm(decode_stub.clone()).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
        let d1 = grpc_vllm_worker(decode_port, WorkerType::Decode, "v1");
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&d1));

        let policies = strict_policies();
        let heard = hearing_pairs_on(&policies, later);
        let pipeline = build_pipeline_with(Arc::clone(&registry), policies);
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);

        let served = send_completion(&pipeline, &components, &retry);
        let meanwhile = async {
            prefill_stub.reached.notified().await;
            assert_eq!((prefill.load(), d1.load()), (1, 1));

            let removed = registry.remove_by_url(d1.url());
            assert!(removed.is_some());
            let d2 = grpc_vllm_worker(decode_port, WorkerType::Decode, "v2");
            registry.register(Arc::clone(&d2));

            prefill_stub.release.notify_one();
            d2
        };

        let (response, d2) = served_beside(served, meanwhile).await;
        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "later={later}"
        );
        assert_eq!(
            extract_error_code_from_response(&response),
            "decode_worker_failed_to_start"
        );
        assert_eq!(
            error_reason_for_response(&response),
            metrics_labels::REASON_NO_AVAILABLE_WORKERS
        );
        assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 0);
        assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));

        let mut events = heard.lock().expect("stage heard").clone();
        events.sort();
        let expected: &[&str] = if later {
            &[
                "completed Ok 200",
                "dispatched Prefill",
                "issued",
                "limit 1",
            ]
        } else {
            &[
                "completed Ok 200",
                "dispatched Prefill",
                "issued",
                "issued",
                "limit 1",
                "released Abandoned",
            ]
        };
        assert_eq!(events, expected, "later={later}");
    }
}

#[tokio::test]
async fn grpc_moved_decode_after_original_deregistration_still_succeeds() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let old_decode_stub = HeldVllmStub::immediate();
    let live_decode_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let old_decode_port = serve_vllm(old_decode_stub.clone()).await;
    let live_decode_port = serve_vllm(live_decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(old_decode_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let policies = strict_policies();
    let _heard = hearing_pairs_on(&policies, true);
    let pipeline = build_pipeline_with(Arc::clone(&registry), policies);
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(1);

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        assert_eq!((prefill.load(), d1.load()), (1, 1));

        let removed = registry.remove_by_url(d1.url());
        assert!(removed.is_some());
        let d_live = grpc_vllm_worker(live_decode_port, WorkerType::Decode, "v1");
        let connected = get_backend_client(d_live.as_ref())
            .await
            .expect("connect live decode client");
        assert!(connected.is_some());
        registry.register(Arc::clone(&d_live));

        prefill_stub.release.notify_one();
        d_live
    };

    let (response, d_live) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(old_decode_stub.hits.load(Ordering::SeqCst), 0);
    assert_eq!(live_decode_stub.hits.load(Ordering::SeqCst), 1);
    assert_eq!((prefill.load(), d1.load(), d_live.load()), (0, 0, 0));
}

#[tokio::test]
async fn grpc_retried_sequential_pd_reselects_live_compatible_decode_after_replacement() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let replaced_stub = HeldVllmStub::immediate();
    let survivor_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let replaced_port = serve_vllm(replaced_stub.clone()).await;
    let survivor_port = serve_vllm(survivor_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let pipeline = build_pipeline(Arc::clone(&registry));
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(2);

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        let removed = registry.remove_by_url(d1.url());
        assert!(removed.is_some());
        let d2 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v2");
        let d3 = grpc_vllm_worker(survivor_port, WorkerType::Decode, "v1");
        registry.register(Arc::clone(&d2));
        registry.register(Arc::clone(&d3));
        prefill_stub.release.notify_one();

        prefill_stub.reached.notified().await;
        prefill_stub.release.notify_one();
        (d2, d3)
    };

    let (response, (d2, d3)) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 2);
    assert_eq!(replaced_stub.hits.load(Ordering::SeqCst), 0);
    assert_eq!(survivor_stub.hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        (prefill.load(), d1.load(), d2.load(), d3.load()),
        (0, 0, 0, 0)
    );
    assert_eq!(prefill.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn grpc_sequential_pd_retry_releases_grand_central_booking_before_reselection() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let replaced_stub = HeldVllmStub::immediate();
    let survivor_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let replaced_port = serve_vllm(replaced_stub.clone()).await;
    let survivor_port = serve_vllm(survivor_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let policies = strict_policies();
    let heard = hearing_pairs_on(&policies, false);
    let pipeline = build_pipeline_with(Arc::clone(&registry), policies);
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(2);

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        let removed = registry.remove_by_url(d1.url());
        assert!(removed.is_some());
        let d2 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v2");
        let d3 = grpc_vllm_worker(survivor_port, WorkerType::Decode, "v1");
        registry.register(Arc::clone(&d2));
        registry.register(Arc::clone(&d3));
        prefill_stub.release.notify_one();

        prefill_stub.reached.notified().await;
        prefill_stub.release.notify_one();
        (d2, d3)
    };

    let (response, (d2, d3)) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 2);
    assert_eq!(replaced_stub.hits.load(Ordering::SeqCst), 0);
    assert_eq!(survivor_stub.hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        (prefill.load(), d1.load(), d2.load(), d3.load()),
        (0, 0, 0, 0)
    );

    let events = heard.lock().expect("stage heard").clone();
    let released = events
        .iter()
        .position(|e| e == "released Abandoned")
        .expect("unsent decode booking released");
    let retry_issued = events
        .iter()
        .enumerate()
        .filter(|(_, e)| *e == "issued")
        .nth(2)
        .map(|(i, _)| i)
        .expect("retry pair issued");
    assert!(
        released < retry_issued,
        "Grand Central must hear decode release before retry admission: {events:?}"
    );
}

#[tokio::test]
async fn grpc_epd_text_retry_preserves_stated_output_limit() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let replaced_stub = HeldVllmStub::immediate();
    let survivor_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let replaced_port = serve_vllm(replaced_stub.clone()).await;
    let survivor_port = serve_vllm(survivor_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let policies = strict_policies();
    let heard = hearing_pairs_on(&policies, false);
    let pipeline =
        build_pipeline_in_mode(Arc::clone(&registry), policies, Mode::EncodePrefillDecode);
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(2);

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        let removed = registry.remove_by_url(d1.url());
        assert!(removed.is_some());
        let d2 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v2");
        let d3 = grpc_vllm_worker(survivor_port, WorkerType::Decode, "v1");
        registry.register(Arc::clone(&d2));
        registry.register(Arc::clone(&d3));
        prefill_stub.release.notify_one();

        prefill_stub.reached.notified().await;
        prefill_stub.release.notify_one();
        (d2, d3)
    };

    let (response, (d2, d3)) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 2);
    assert_eq!(replaced_stub.hits.load(Ordering::SeqCst), 0);
    assert_eq!(survivor_stub.hits.load(Ordering::SeqCst), 1);
    assert_eq!(
        (prefill.load(), d1.load(), d2.load(), d3.load()),
        (0, 0, 0, 0)
    );

    let events = heard.lock().expect("stage heard").clone();
    let released = events
        .iter()
        .position(|e| e == "released Abandoned")
        .expect("unsent decode booking released");
    let retry_issued = events
        .iter()
        .enumerate()
        .filter(|(_, e)| *e == "issued")
        .nth(2)
        .map(|(i, _)| i)
        .expect("retry pair issued");
    assert!(
        released < retry_issued,
        "Grand Central must hear decode release before retry admission: {events:?}"
    );
    assert_eq!(
        events.iter().filter(|e| *e == "limit 1").count(),
        2,
        "EPD retry must restore stated output limit from pd_stated: {events:?}"
    );
}

#[tokio::test]
async fn grpc_sequential_pd_retry_preserves_stated_body_tokens() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    let replaced_stub = HeldVllmStub::immediate();
    let survivor_stub = HeldVllmStub::immediate();
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let replaced_port = serve_vllm(replaced_stub.clone()).await;
    let survivor_port = serve_vllm(survivor_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = grpc_vllm_worker(prefill_port, WorkerType::Prefill, "v1");
    let d1 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v1");
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));

    let policies = strict_policies();
    let mut document = limited_spec(
        PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets"),
        json!([{ "by": "admission", "tokens_per_minute": 3, "mode": "enforce" }]),
    );
    document.generation = 1;
    engine_on(
        &policies,
        AppliedSpec::validate(&document).expect("valid token-limited pair spec"),
    );

    let pipeline = build_pipeline_with(Arc::clone(&registry), policies);
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(2);
    let request: Arc<CompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            // Stub prompt_tokens (2) > mock count for "world" (1) so kept vs lost true-up differs.
            "prompt": "world",
            "max_tokens": 1,
            "stream": false,
        }))
        .expect("valid completion request"),
    );

    let served = pipeline.execute_completion(
        Arc::clone(&request),
        None,
        MODEL.to_owned(),
        Arc::clone(&components),
        Some(TenantRequestMeta::new(TenantKey::new("test-tenant"))),
        Some(Arc::new(RateLimitCell::new())),
        Some(&retry),
    );
    let meanwhile = async {
        prefill_stub.reached.notified().await;
        let removed = registry.remove_by_url(d1.url());
        assert!(removed.is_some());
        let d2 = grpc_vllm_worker(replaced_port, WorkerType::Decode, "v2");
        let d3 = grpc_vllm_worker(survivor_port, WorkerType::Decode, "v1");
        registry.register(Arc::clone(&d2));
        registry.register(Arc::clone(&d3));
        prefill_stub.release.notify_one();

        prefill_stub.reached.notified().await;
        prefill_stub.release.notify_one();
        (d2, d3)
    };

    let (response, (d2, d3)) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 2);
    assert_eq!(replaced_stub.hits.load(Ordering::SeqCst), 0);
    assert_eq!(survivor_stub.hits.load(Ordering::SeqCst), 1);

    prefill_stub.hold.store(false, Ordering::SeqCst);
    let follow_up = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_owned(),
            Arc::clone(&components),
            Some(TenantRequestMeta::new(TenantKey::new("test-tenant"))),
            Some(Arc::new(RateLimitCell::new())),
            Some(&retry_config(1)),
        )
        .await;
    assert_eq!(follow_up.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&follow_up),
        POLICY_RATE_LIMIT_CODE
    );
    assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 2);
    assert_eq!(
        (prefill.load(), d1.load(), d2.load(), d3.load()),
        (0, 0, 0, 0)
    );
}

#[expect(
    clippy::disallowed_methods,
    reason = "test helper: the mock engine serves for the test's runtime"
)]
async fn serve_sglang() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the mock engine");
    let port = listener.local_addr().expect("its address").port();
    let config = Arc::new(MockConfig {
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Sglang,
        model_id: MODEL.to_owned(),
        tokenizer_path: MODEL.to_owned(),
        gen_delay: Duration::ZERO,
        output_tokens: 1,
        realistic: false,
        ..MockConfig::default()
    });
    fresh_for_port(port);
    tokio::spawn(serve_with_listener(config, listener));
    port
}

/// A worker whose decode side runs one request at once.
fn one_room_worker(port: u16, worker_type: WorkerType, runtime: RuntimeType) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(runtime)
        .kv_connector(NIXL_CONNECTOR)
        .label("max_running_requests", "1")
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

async fn queued_on(decode: &Arc<dyn Worker>) {
    while decode.pd_waiting_rooms() == 0 {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
}

fn lenient_policies() -> Arc<PolicyRegistry> {
    Arc::new(placing("round_robin"))
}

#[tokio::test]
async fn a_parallel_pd_request_is_sent_after_its_wait_only_to_workers_still_registered() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Leaves {
        Neither,
        Prefill,
        Decode,
        ReplacedDecode,
    }
    let decode_left = "decode_worker_failed_to_start";
    for (leaves, refused) in [
        (Leaves::Neither, None),
        (Leaves::Prefill, Some("prefill_worker_failed_to_start")),
        (Leaves::Decode, Some(decode_left)),
        (Leaves::ReplacedDecode, Some(decode_left)),
    ] {
        let (prefill_port, decode_port) = (serve_sglang().await, serve_sglang().await);
        let worker = |port, side| one_room_worker(port, side, RuntimeType::Sglang);
        let registry = Arc::new(WorkerRegistry::new());
        let prefill = worker(prefill_port, WorkerType::Prefill);
        let decode = worker(decode_port, WorkerType::Decode);
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));
        let pipeline = build_pipeline_with(Arc::clone(&registry), lenient_policies());
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);
        let Tried::Claimed(room) = try_admit_decode(&decode, 1) else {
            panic!("the decode has one room");
        };

        let served = send_completion(&pipeline, &components, &retry);
        let meanwhile = async {
            queued_on(&decode).await;
            match leaves {
                Leaves::Neither => {}
                Leaves::Prefill => assert!(registry.remove_by_url(prefill.url()).is_some()),
                Leaves::Decode => assert!(registry.remove_by_url(decode.url()).is_some()),
                Leaves::ReplacedDecode => {
                    assert!(registry.remove_by_url(decode.url()).is_some());
                    registry.register(worker(decode_port, WorkerType::Decode));
                }
            }
            drop(room);
        };
        let (response, ()) = served_beside(served, meanwhile).await;
        match refused {
            None => assert_eq!(response.status(), StatusCode::OK, "{leaves:?}"),
            Some(code) => {
                assert_eq!(
                    response.status(),
                    StatusCode::SERVICE_UNAVAILABLE,
                    "{leaves:?}"
                );
                assert_eq!(
                    extract_error_code_from_response(&response),
                    code,
                    "{leaves:?}"
                );
                assert_eq!(
                    error_reason_for_response(&response),
                    metrics_labels::REASON_NO_AVAILABLE_WORKERS
                );
            }
        }
        drop(response);
        assert_eq!(
            decode.pd_admitted(),
            0,
            "{leaves:?}: the claim is given back"
        );
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{leaves:?}");
    }
}

#[tokio::test]
async fn a_request_whose_decode_left_during_its_wait_is_placed_again_before_any_send() {
    let prefill_stub = HeldVllmStub::held(Some(r#"{"remote_engine_id":"eng0"}"#));
    prefill_stub.hold.store(false, Ordering::SeqCst);
    let (left_stub, next_stub) = (HeldVllmStub::immediate(), HeldVllmStub::immediate());
    let vllm = |port, side| one_room_worker(port, side, RuntimeType::Vllm);
    let prefill = vllm(serve_vllm(prefill_stub.clone()).await, WorkerType::Prefill);
    let left = vllm(serve_vllm(left_stub.clone()).await, WorkerType::Decode);
    let next = vllm(serve_vllm(next_stub.clone()).await, WorkerType::Decode);
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&left));
    let pipeline = build_pipeline_with(Arc::clone(&registry), lenient_policies());
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(2);
    let Tried::Claimed(room) = try_admit_decode(&left, 1) else {
        panic!("the decode has one room");
    };

    let served = send_completion(&pipeline, &components, &retry);
    let meanwhile = async {
        queued_on(&left).await;
        assert!(registry.remove_by_url(left.url()).is_some());
        registry.register(Arc::clone(&next));
        drop(room);
    };
    let (response, ()) = served_beside(served, meanwhile).await;
    assert_eq!(response.status(), StatusCode::OK);
    let hits = [&prefill_stub, &left_stub, &next_stub].map(|stub| stub.hits.load(Ordering::SeqCst));
    assert_eq!(
        hits,
        [1, 0, 1],
        "the prefill, the decode that left, the next"
    );
    assert_eq!(left.pd_admitted(), 0);
}
