use std::{
    pin::Pin,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{body::to_bytes, http::StatusCode};
use futures::Stream;
use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{
    completion::CompletionRequest,
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use serde_json::{json, Value};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
    store::MemoryStore,
    worker_host::Objects,
};
use smg_grpc_client::{
    common_proto as common,
    vllm_proto::{
        self as vllm,
        vllm_engine_server::{VllmEngine, VllmEngineServer},
    },
};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{
        ConnectionMode, RuntimeType, Worker, WorkerLoadGuard, WorkerType, MOONCAKE_CONNECTOR,
        NIXL_CONNECTOR,
    },
    test_support::RefusedAddress,
};
use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

use super::{execute_sequential_pd, relay_to_decode, SequentialPlan};
use crate::{
    config::types::RetryConfig,
    policies::PolicyRegistry,
    routers::{
        common::{
            attempt_ledger::AttemptLedger,
            kv_transfer::NIXL_PREFILL_KV_PARAMS,
            placement::tests::{
                engine_on, engine_registry, hearing_later_pair_sides_on, hearing_pair_sides_on,
                stock_engine_on,
            },
            prefill_load::{PrefillAhead, PrefillLoadGuard},
            snapshot::WorkerRegistry,
        },
        error::extract_error_code_from_response,
        grpc::{
            backend_client::{get_backend_client, BasicWorkerBuilder},
            context::{ClientSelection, SharedComponents, WorkerSelection},
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps, RequestPipeline},
            proto_wrapper::{ProtoGenerateRequest, ShmCleanupGuard, ENGINE_ERROR_MESSAGE},
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    },
};

const MODEL: &str = "seq-pd-fanout-model";
const NO_SESSION_ROW: &str = "smg_policy_placed_without_controller_total{reason=\"no-session\"} ";

type GenerateStream = Pin<Box<dyn Stream<Item = Result<vllm::GenerateResponse, Status>> + Send>>;
type TokenizerStream =
    Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;
type KvEventStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;

#[derive(Clone)]
struct RecordingVllmStub {
    seen: Arc<Mutex<Vec<vllm::GenerateRequest>>>,
    kv_params_json: Option<String>,
    cached_tokens: u32,
    fail: Option<tonic::Code>,
    stream_fail: Option<(bool, Status)>,
}

impl RecordingVllmStub {
    fn ok(kv_params_json: Option<&str>) -> Self {
        Self {
            seen: Arc::new(Mutex::new(Vec::new())),
            kv_params_json: kv_params_json.map(str::to_owned),
            cached_tokens: 0,
            fail: None,
            stream_fail: None,
        }
    }

    fn with_cached_tokens(mut self, cached_tokens: u32) -> Self {
        self.cached_tokens = cached_tokens;
        self
    }

    fn failing(code: tonic::Code) -> Self {
        Self {
            seen: Arc::new(Mutex::new(Vec::new())),
            kv_params_json: None,
            cached_tokens: 0,
            fail: Some(code),
            stream_fail: None,
        }
    }

    fn stream_failing(after_first_complete: bool, status: Status) -> Self {
        Self {
            seen: Arc::new(Mutex::new(Vec::new())),
            kv_params_json: None,
            cached_tokens: 0,
            fail: None,
            stream_fail: Some((after_first_complete, status)),
        }
    }

    fn take_seen(&self) -> Vec<vllm::GenerateRequest> {
        let mut guard = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }
}

fn unimplemented<T>() -> Result<TonicResponse<T>, Status> {
    Err(Status::unimplemented("unused in sequential PD fanout test"))
}

#[tonic::async_trait]
impl VllmEngine for RecordingVllmStub {
    type GenerateStream = GenerateStream;
    type GetTokenizerStream = TokenizerStream;
    type SubscribeKvEventsStream = KvEventStream;

    async fn generate(
        &self,
        request: TonicRequest<vllm::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
        let inner = request.into_inner();
        let stream = inner.stream;
        let n = inner.sampling_params.as_ref().map_or(1, |p| p.n.max(1));
        self.seen
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(inner);
        if let Some(code) = self.fail {
            return Err(Status::new(code, "stubbed decode failure"));
        }
        if let Some((after_first_complete, status)) = &self.stream_fail {
            let mut items = Vec::new();
            if *after_first_complete {
                items.push(Ok(vllm::GenerateResponse {
                    response: Some(vllm::generate_response::Response::Complete(
                        vllm::GenerateComplete {
                            output_ids: vec![42],
                            finish_reason: "stop".to_owned(),
                            prompt_tokens: 2,
                            completion_tokens: 1,
                            cached_tokens: self.cached_tokens,
                            index: 0,
                            kv_transfer_params_json: self.kv_params_json.clone(),
                            ..Default::default()
                        },
                    )),
                }));
            }
            items.push(Err(status.clone()));
            return Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))));
        }
        let mut items = Vec::new();
        for index in 0..n {
            if stream {
                items.push(Ok(vllm::GenerateResponse {
                    response: Some(vllm::generate_response::Response::Chunk(
                        vllm::GenerateStreamChunk {
                            token_ids: vec![42 + index],
                            prompt_tokens: 2,
                            completion_tokens: 1,
                            index,
                            ..Default::default()
                        },
                    )),
                }));
            }
            items.push(Ok(vllm::GenerateResponse {
                response: Some(vllm::generate_response::Response::Complete(
                    vllm::GenerateComplete {
                        output_ids: vec![42 + index],
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: 2,
                        completion_tokens: 1,
                        cached_tokens: self.cached_tokens,
                        index,
                        kv_transfer_params_json: self.kv_params_json.clone(),
                        ..Default::default()
                    },
                )),
            }));
        }
        Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))))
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

async fn serve_vllm(stub: RecordingVllmStub) -> u16 {
    let router = Server::builder().add_service(VllmEngineServer::new(stub));
    serve_on_loopback(router).await.0.port()
}

fn vllm_worker(
    port: u16,
    worker_type: WorkerType,
    connector: Option<&str>,
    engine_id: Option<&str>,
    dp: Option<(usize, usize)>,
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Vllm)
        .bootstrap_port(Some(8998))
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
        });
    if let Some(connector) = connector {
        builder = builder.kv_connector(connector);
    }
    if let Some(engine_id) = engine_id {
        builder = builder.kv_engine_id(engine_id);
    }
    if let Some((rank, size)) = dp {
        builder = builder.dp_config(rank, size);
    }
    let worker = builder.build();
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

fn build_pipeline(registry: Arc<WorkerRegistry>, policies: Arc<PolicyRegistry>) -> RequestPipeline {
    let deps = PipelineDeps::new(registry, policies, None, None, Duration::from_secs(60));
    RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("sequential PD completion pipeline")
}

fn retry_config(max_retries: u32) -> RetryConfig {
    RetryConfig {
        max_retries,
        initial_backoff_ms: 1,
        max_backoff_ms: 1,
        ..Default::default()
    }
}

fn completion_request(prompt: Value, n: u32, stream: bool) -> Arc<CompletionRequest> {
    Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": 8,
            "n": n,
            "stream": stream,
        }))
        .expect("valid completion request"),
    )
}

async fn send_completion(
    pipeline: &RequestPipeline,
    components: &Arc<SharedComponents>,
    request: Arc<CompletionRequest>,
    retry: &RetryConfig,
) -> axum::response::Response {
    pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_owned(),
            Arc::clone(components),
            None,
            None,
            Some(retry),
        )
        .await
}

fn no_session_count(policies: &PolicyRegistry) -> u64 {
    let mut page = String::new();
    policies
        .engine()
        .expect("grand central engine")
        .render_series(&mut page);
    page.lines()
        .find_map(|line| line.strip_prefix(NO_SESSION_ROW))
        .map_or(0, |v| v.parse().expect("counter value"))
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_skips_prefill_side_and_keeps_n_eq_1_prefill() {
    let nixl_reply = r#"{"do_remote_prefill":true,"remote_engine_id":"eng0"}"#;
    let cases = [
        ("nixl", Some(NIXL_CONNECTOR), None, Some(nixl_reply)),
        (
            "mooncake-minted",
            Some(MOONCAKE_CONNECTOR),
            Some("eng0"),
            None,
        ),
        ("mooncake-legacy", Some(MOONCAKE_CONNECTOR), None, None),
        ("passthrough", None, None, None),
    ];

    for (name, connector, engine_id, reply) in cases {
        let prefill_stub = RecordingVllmStub::ok(reply);
        let decode_stub = RecordingVllmStub::ok(None);
        let prefill_port = serve_vllm(prefill_stub.clone()).await;
        let decode_port = serve_vllm(decode_stub.clone()).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = vllm_worker(
            prefill_port,
            WorkerType::Prefill,
            connector,
            engine_id,
            None,
        );
        let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, Some((1, 2)));
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let pipeline = build_pipeline(Arc::clone(&registry), policies);
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);

        for stream in [false, true] {
            let response = send_completion(
                &pipeline,
                &components,
                completion_request(json!("hello world"), 2, stream),
                &retry,
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK, "{name} stream={stream}");
            let body = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("read body");
            if stream {
                let text = String::from_utf8(body.to_vec()).expect("utf8 sse");
                assert!(text.contains("data: [DONE]"), "{name}: missing DONE");
                assert!(text.contains("\"index\":0"), "{name}: missing choice 0");
                assert!(text.contains("\"index\":1"), "{name}: missing choice 1");
            } else {
                let parsed: Value = serde_json::from_slice(&body).expect("json body");
                assert_eq!(
                    parsed["choices"].as_array().map(Vec::len),
                    Some(2),
                    "{name}: expected 2 choices"
                );
            }

            let prefill_seen = prefill_stub.take_seen();
            assert!(
                prefill_seen.is_empty(),
                "{name} stream={stream}: prefill must not be contacted for n>1, got {}",
                prefill_seen.len()
            );

            let decode_seen = decode_stub.take_seen();
            assert_eq!(
                decode_seen.len(),
                1,
                "{name} stream={stream}: one decode call"
            );
            let decode_req = &decode_seen[0];
            assert_eq!(
                decode_req.sampling_params.as_ref().map(|p| p.n),
                Some(2),
                "{name}: decode n"
            );
            assert_eq!(decode_req.stream, stream, "{name}: decode stream flag");
            assert_eq!(
                decode_req.kv_transfer_params, None,
                "{name}: no legacy kv_transfer_params on n>1"
            );
            assert_eq!(
                decode_req.kv_transfer_params_json, None,
                "{name}: no kv_transfer_params_json on n>1"
            );
            assert_eq!(
                decode_req.ec_transfer_params_json, None,
                "{name}: no ec_transfer_params_json"
            );
            assert_eq!(
                decode_req.data_parallel_rank,
                Some(1),
                "{name}: decode dp_rank preserved"
            );
            assert_eq!((prefill.load(), decode.load()), (0, 0), "{name}");
        }

        let response = send_completion(
            &pipeline,
            &components,
            completion_request(json!("hello world"), 1, false),
            &retry,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "{name} n=1");
        let prefill_seen = prefill_stub.take_seen();
        let decode_seen = decode_stub.take_seen();
        assert_eq!(prefill_seen.len(), 1, "{name}: n=1 must still run prefill");
        assert_eq!(decode_seen.len(), 1, "{name}: n=1 decode call");
        assert_eq!(
            prefill_seen[0]
                .sampling_params
                .as_ref()
                .and_then(|p| p.max_tokens),
            Some(1),
            "{name}: n=1 prefill max_tokens=1"
        );
        assert!(!prefill_seen[0].stream, "{name}: n=1 prefill unstreamed");
        match name {
            "nixl" => {
                assert_eq!(
                    prefill_seen[0].kv_transfer_params_json.as_deref(),
                    Some(NIXL_PREFILL_KV_PARAMS)
                );
                assert_eq!(
                    decode_seen[0].kv_transfer_params_json.as_deref(),
                    Some(nixl_reply)
                );
            }
            "mooncake-minted" => {
                assert!(prefill_seen[0]
                    .kv_transfer_params_json
                    .as_deref()
                    .is_some_and(|s| s.contains("transfer_id")));
                assert!(decode_seen[0]
                    .kv_transfer_params_json
                    .as_deref()
                    .is_some_and(|s| s.contains("remote_engine_id")));
            }
            "mooncake-legacy" => {
                assert_eq!(prefill_seen[0].kv_transfer_params_json, None);
                assert!(decode_seen[0].kv_transfer_params.is_some());
            }
            _ => {
                assert_eq!(prefill_seen[0].kv_transfer_params_json, None);
                assert_eq!(decode_seen[0].kv_transfer_params, None);
            }
        }
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{name} n=1");
    }
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_grand_central_lifecycle_both_decode_picks() {
    for later in [false, true] {
        let prefill_stub = RecordingVllmStub::ok(None);
        let decode_stub = RecordingVllmStub::ok(None).with_cached_tokens(1);
        let prefill_port = serve_vllm(prefill_stub.clone()).await;
        let decode_port = serve_vllm(decode_stub.clone()).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = vllm_worker(
            prefill_port,
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
            None,
            None,
        );
        let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));

        let policies = Arc::new(engine_registry());
        let heard = if later {
            hearing_later_pair_sides_on(&policies)
        } else {
            hearing_pair_sides_on(&policies)
        };
        let pipeline = build_pipeline(Arc::clone(&registry), policies);
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);

        let response = send_completion(
            &pipeline,
            &components,
            completion_request(json!("hello world"), 2, false),
            &retry,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "later={later}");
        assert!(
            prefill_stub.take_seen().is_empty(),
            "later={later}: prefill skipped"
        );
        assert_eq!(decode_stub.take_seen().len(), 1, "later={later}");
        assert_eq!((prefill.load(), decode.load()), (0, 0), "later={later}");

        let events = heard.lock().expect("stage heard").clone();
        let expected: &[&str] = if later {
            &[
                "limit 8",
                "issued",
                "issued",
                "dispatched Decode",
                "released Prefill Abandoned",
                "completed Decode Ok 200 in 2 out 2 cached 1",
            ]
        } else {
            &[
                "limit 8",
                "issued",
                "issued",
                "released Prefill Abandoned",
                "dispatched Decode",
                "completed Decode Ok 200 in 2 out 2 cached 1",
            ]
        };
        assert_eq!(events, expected, "later={later}");
    }
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_retry_on_decode_failure_never_contacts_prefill() {
    let prefill_stub = RecordingVllmStub::ok(None);
    let dead_decode_stub = RecordingVllmStub::failing(tonic::Code::Unavailable);
    let live_decode_stub = RecordingVllmStub::ok(None);
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let dead_port = serve_vllm(dead_decode_stub.clone()).await;
    let live_port = serve_vllm(live_decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = vllm_worker(
        prefill_port,
        WorkerType::Prefill,
        Some(NIXL_CONNECTOR),
        None,
        None,
    );
    let d1 = vllm_worker(dead_port, WorkerType::Decode, None, None, None);
    let d2 = vllm_worker(live_port, WorkerType::Decode, None, None, None);
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&d1));
    registry.register(Arc::clone(&d2));

    let policies = Arc::new(engine_registry());
    stock_engine_on(&policies, "round_robin");
    let pipeline = build_pipeline(Arc::clone(&registry), policies);
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(2);

    for attempt in 0..2 {
        let response = send_completion(
            &pipeline,
            &components,
            completion_request(json!("hello world"), 2, false),
            &retry,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "request {attempt}");
    }
    assert!(
        prefill_stub.take_seen().is_empty(),
        "prefill must not be contacted on any retry attempt"
    );
    assert_eq!(prefill.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(dead_decode_stub.take_seen().len(), 1);
    assert_eq!(live_decode_stub.take_seen().len(), 2);
    assert_eq!(d1.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(d2.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0));
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_non_streaming_decode_stream_error_preserves_decode_classification() {
    let refused_bootstrap = RefusedAddress::reserve();
    let cases = [
        (
            "mid-stream unavailable",
            true,
            Status::unavailable("stubbed decode mid-stream error"),
            StatusCode::SERVICE_UNAVAILABLE,
            CircuitState::Open,
        ),
        (
            "first-frame unavailable",
            false,
            Status::unavailable("stubbed decode first-frame error"),
            StatusCode::SERVICE_UNAVAILABLE,
            CircuitState::Open,
        ),
        (
            "first-frame engine error skips prefill bootstrap probe",
            false,
            Status::internal(ENGINE_ERROR_MESSAGE),
            StatusCode::INTERNAL_SERVER_ERROR,
            CircuitState::Closed,
        ),
    ];

    for (name, after_first_complete, status, expected_http, expected_decode_breaker) in cases {
        let prefill_stub = RecordingVllmStub::ok(None);
        let decode_stub = RecordingVllmStub::stream_failing(after_first_complete, status);
        let prefill_port = serve_vllm(prefill_stub.clone()).await;
        let decode_port = serve_vllm(decode_stub.clone()).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = Arc::new({
            let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{prefill_port}"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .bootstrap_port(Some(refused_bootstrap.addr().port()))
                .kv_connector(MOONCAKE_CONNECTOR)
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
            w.set_status(WorkerStatus::Ready);
            w
        }) as Arc<dyn Worker>;
        let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let pipeline = build_pipeline(Arc::clone(&registry), policies);
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);

        let response = send_completion(
            &pipeline,
            &components,
            completion_request(json!("hello world"), 2, false),
            &retry,
        )
        .await;
        assert_eq!(response.status(), expected_http, "{name}");
        assert_eq!(
            extract_error_code_from_response(&response),
            "decode_stream_error",
            "{name}"
        );
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read error body");
        let text = String::from_utf8(body.to_vec()).expect("utf8 error body");
        assert!(
            text.contains("Decode stream error:"),
            "{name}: unexpected body: {text}"
        );
        assert!(prefill_stub.take_seen().is_empty(), "{name}");
        assert_eq!(decode_stub.take_seen().len(), 1, "{name}");
        assert_eq!(
            prefill.circuit_breaker_state(),
            CircuitState::Closed,
            "{name}"
        );
        assert_eq!(
            decode.circuit_breaker_state(),
            expected_decode_breaker,
            "{name}"
        );
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{name}");
    }
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_counts_at_decode_send_under_absent_controller() {
    let prefill_stub = RecordingVllmStub::ok(None);
    let decode_stub = RecordingVllmStub::ok(None);
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let decode_port = serve_vllm(decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = vllm_worker(
        prefill_port,
        WorkerType::Prefill,
        Some(NIXL_CONNECTOR),
        None,
        None,
    );
    let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&decode));

    let policies = Arc::new(engine_registry());
    let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    engine_on(&policies, AppliedSpec::validate(&document).expect("valid"));

    let unserved = RefusedAddress::reserve();
    let settings = WorkerFollowerSettings::of(unserved.addr().to_string(), None, "gw".to_owned());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    policies.set_controller(keeper.under_controller(objects));

    let pipeline = build_pipeline(Arc::clone(&registry), Arc::clone(&policies));
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(1);

    let response = send_completion(
        &pipeline,
        &components,
        completion_request(json!("hello world"), 2, false),
        &retry,
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(prefill_stub.take_seen().is_empty());
    assert_eq!(decode_stub.take_seen().len(), 1);
    assert_eq!(no_session_count(&policies), 1);

    keeper.stop().await;
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_batch_skips_prefill_and_releases_prefill_unsent() {
    for later in [false, true] {
        let prefill_stub = RecordingVllmStub::ok(None);
        let decode_stub = RecordingVllmStub::ok(None);
        let prefill_port = serve_vllm(prefill_stub.clone()).await;
        let decode_port = serve_vllm(decode_stub.clone()).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = vllm_worker(
            prefill_port,
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
            None,
            None,
        );
        let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));

        let policies = Arc::new(engine_registry());
        let heard = if later {
            hearing_later_pair_sides_on(&policies)
        } else {
            hearing_pair_sides_on(&policies)
        };
        let pipeline = build_pipeline(Arc::clone(&registry), policies);
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);

        let response = send_completion(
            &pipeline,
            &components,
            completion_request(json!(["hello", "world"]), 2, false),
            &retry,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "later={later}");
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read body");
        let parsed: Value = serde_json::from_slice(&body).expect("json body");
        assert_eq!(
            parsed["choices"].as_array().map(Vec::len),
            Some(4),
            "later={later}"
        );
        assert!(prefill_stub.take_seen().is_empty(), "later={later}");
        let decode_seen = decode_stub.take_seen();
        assert_eq!(decode_seen.len(), 2, "later={later}");
        for req in &decode_seen {
            assert_eq!(req.sampling_params.as_ref().map(|p| p.n), Some(2));
            assert_eq!(req.kv_transfer_params, None);
            assert_eq!(req.kv_transfer_params_json, None);
        }
        assert_eq!((prefill.load(), decode.load()), (0, 0), "later={later}");

        let events = heard.lock().expect("stage heard").clone();
        assert_eq!(
            events,
            [
                "limit 8",
                "issued",
                "issued",
                "dispatched Decode",
                "released Prefill Abandoned",
                "completed Decode Ok 200 in 4 out 4",
            ],
            "later={later}"
        );
    }
}

#[test]
fn relay_to_decode_never_injects_legacy_mooncake_params_when_relay_is_off() {
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:30000")
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .kv_connector(MOONCAKE_CONNECTOR)
            .bootstrap_port(Some(8998))
            .build(),
    );
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:30000")
            .worker_type(WorkerType::Decode)
            .runtime_type(RuntimeType::Vllm)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill,
        decode: decode.into(),
        runtime_type: RuntimeType::Vllm,
    };
    let request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        request_id: "chatcmpl-legacy-mooncake-n2".to_owned(),
        sampling_params: Some(vllm::SamplingParams {
            n: 2,
            ..Default::default()
        }),
        ..Default::default()
    }));
    let plan = SequentialPlan::decide(&request, &workers, true).expect("mooncake plan");
    let (_, mut decode_request) = plan.requests(request, &workers);
    let handed_off = relay_to_decode(&plan, &workers, &mut decode_request, None, None)
        .expect("relay_to_decode succeeds");
    assert!(!handed_off);
    assert!(!decode_request.has_kv_transfer_params());
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_rejects_deregistered_decode_without_contacting_either_side() {
    let prefill_stub = RecordingVllmStub::ok(None);
    let decode_stub = RecordingVllmStub::ok(None);
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let decode_port = serve_vllm(decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = vllm_worker(
        prefill_port,
        WorkerType::Prefill,
        Some(NIXL_CONNECTOR),
        None,
        None,
    );
    let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&decode));

    let prefill_client = get_backend_client(prefill.as_ref())
        .await
        .expect("prefill client")
        .expect("connected prefill");
    let decode_client = get_backend_client(decode.as_ref())
        .await
        .expect("decode client")
        .expect("connected decode");
    assert!(registry.remove_by_url(decode.url()).is_some());

    let workers = WorkerSelection::Disaggregated {
        encode_assignments: None,
        prefill: Arc::clone(&prefill),
        decode: Arc::clone(&decode).into(),
        runtime_type: RuntimeType::Vllm,
    };
    let mut clients = ClientSelection::Disaggregated {
        prefill: (*prefill_client).clone(),
        decode: (*decode_client).clone(),
    };
    let request = ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        request_id: "chatcmpl-deregistered-n2".to_owned(),
        sampling_params: Some(vllm::SamplingParams {
            n: 2,
            ..Default::default()
        }),
        ..Default::default()
    }));
    let plan = SequentialPlan::decide(&request, &workers, true).expect("plan");
    let prefill_guard = PrefillAhead::classic(PrefillLoadGuard::Unbounded {
        _guard: WorkerLoadGuard::with_key(Arc::clone(&prefill), None),
    });
    let Err(response) = execute_sequential_pd(
        plan,
        request,
        &mut clients,
        &workers,
        MODEL,
        prefill_guard,
        &AttemptLedger::default(),
        None,
        None,
        &registry,
        &ShmCleanupGuard::default(),
    )
    .await
    else {
        panic!("deregistered decode must be refused");
    };
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "decode_worker_failed_to_start"
    );
    assert!(prefill_stub.take_seen().is_empty());
    assert!(decode_stub.take_seen().is_empty());
    assert_eq!((prefill.load(), decode.load()), (0, 0));
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_store_connector_keeps_untagged_prefill_single_and_batch() {
    let prefill_stub = RecordingVllmStub::ok(None);
    let decode_stub = RecordingVllmStub::ok(None);
    let prefill_port = serve_vllm(prefill_stub.clone()).await;
    let decode_port = serve_vllm(decode_stub.clone()).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill = vllm_worker(
        prefill_port,
        WorkerType::Prefill,
        Some("SharedStorageConnector"),
        None,
        None,
    );
    let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&decode));

    let policies = Arc::new(engine_registry());
    stock_engine_on(&policies, "round_robin");
    let pipeline = build_pipeline(Arc::clone(&registry), policies);
    let components = build_components(Arc::clone(&registry)).await;
    let retry = retry_config(1);

    for (label, prompt, stream, expected_sub_requests, expected_choices) in [
        ("single non-streaming", json!("hello world"), false, 1, 2),
        ("single streaming", json!("hello world"), true, 1, 2),
        (
            "batch non-streaming",
            json!(["hello", "world"]),
            false,
            2,
            4,
        ),
    ] {
        let response = send_completion(
            &pipeline,
            &components,
            completion_request(prompt, 2, stream),
            &retry,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "{label}");
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read body");
        if stream {
            let text = String::from_utf8(body.to_vec()).expect("utf8 sse");
            assert!(text.contains("data: [DONE]"), "{label}");
        } else {
            let parsed: Value = serde_json::from_slice(&body).expect("json body");
            assert_eq!(
                parsed["choices"].as_array().map(Vec::len),
                Some(expected_choices),
                "{label}"
            );
        }

        let prefill_seen = prefill_stub.take_seen();
        let decode_seen = decode_stub.take_seen();
        assert_eq!(
            prefill_seen.len(),
            expected_sub_requests,
            "{label}: store connector must keep untagged prefill for n>1"
        );
        assert_eq!(decode_seen.len(), expected_sub_requests, "{label}");
        for req in &prefill_seen {
            assert_eq!(
                req.sampling_params.as_ref().and_then(|p| p.max_tokens),
                Some(1),
                "{label}: prefill max_tokens=1"
            );
            assert!(!req.stream, "{label}: prefill unstreamed");
            assert_eq!(req.kv_transfer_params, None, "{label}");
            assert_eq!(req.kv_transfer_params_json, None, "{label}");
        }
        for req in &decode_seen {
            assert_eq!(
                req.sampling_params.as_ref().map(|p| p.n),
                Some(2),
                "{label}"
            );
            assert_eq!(req.kv_transfer_params, None, "{label}");
            assert_eq!(req.kv_transfer_params_json, None, "{label}");
        }
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{label}");
    }
}

#[tokio::test]
async fn vllm_grpc_pd_fanout_streaming_mooncake_decode_error_skips_prefill_probe() {
    let refused_bootstrap = RefusedAddress::reserve();
    for (label, prompt) in [
        ("single streaming", json!("hello world")),
        ("batch streaming", json!(["hello", "world"])),
    ] {
        let prefill_stub = RecordingVllmStub::ok(None);
        let decode_stub =
            RecordingVllmStub::stream_failing(false, Status::internal(ENGINE_ERROR_MESSAGE));
        let prefill_port = serve_vllm(prefill_stub.clone()).await;
        let decode_port = serve_vllm(decode_stub.clone()).await;

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = Arc::new({
            let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{prefill_port}"))
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .bootstrap_port(Some(refused_bootstrap.addr().port()))
                .kv_connector(MOONCAKE_CONNECTOR)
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
            w.set_status(WorkerStatus::Ready);
            w
        }) as Arc<dyn Worker>;
        let decode = vllm_worker(decode_port, WorkerType::Decode, None, None, None);
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let pipeline = build_pipeline(Arc::clone(&registry), policies);
        let components = build_components(Arc::clone(&registry)).await;
        let retry = retry_config(1);

        let response = send_completion(
            &pipeline,
            &components,
            completion_request(prompt, 2, true),
            &retry,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK, "{label}");
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read sse body");
        let text = String::from_utf8(body.to_vec()).expect("utf8 sse");
        assert!(text.contains("data: [DONE]"), "{label}: {text}");
        assert!(text.contains("\"error\""), "{label}: {text}");
        assert!(
            !text.contains("rendezvous"),
            "{label}: skipped Mooncake prefill must not be probed for rendezvous: {text}"
        );
        assert!(prefill_stub.take_seen().is_empty(), "{label}");
        assert!(!decode_stub.take_seen().is_empty(), "{label}");
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{label}");
    }
}
