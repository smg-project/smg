mod alias_pipeline;
mod build_parity;
mod chat_logit_bias;
mod copies;
mod embeddings;
mod generate_body;
mod glm53;
mod model_label;
mod outcome;
mod pair_outcome;
mod partition;
mod prefill_connect_tried;
mod pretokenized;
mod rate_limit_reserve;
mod refusal_lines;

use std::{
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex, PoisonError, Weak,
    },
    time::{Duration, Instant},
};

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use futures::{Stream, StreamExt};
use llm_tokenizer::{
    traits::{Decoder, Tokenizer},
    HuggingFaceTokenizer, MockTokenizer, TokenizerRegistry,
};
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::{
    completion::CompletionRequest, model_card::ModelCard, responses::ResponsesRequest,
    worker::HealthCheckConfig,
};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, ResponseId,
};
use smg_grpc_client::{
    common_proto as common, constraint_failed_status, engine_labels::ModelInfo,
    tokenspeed_proto as ts, vllm_proto,
};
use smg_mcp::{McpConfig, McpOrchestrator};
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{
        BasicWorker, ConnectionMode, RequestCompletionSink, RuntimeType, Worker, WorkerType,
    },
    labels::SUPPORTS_VISION_LABEL,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};
use tracing_subscriber::prelude::*;
use ts::token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer};

use super::*;
use crate::{
    observability::logging::test_support::test_subscriber,
    routers::{
        common::{
            openai_bridge::FormatRegistry, prefill_admission::test_support::select_worker,
            test_support::fast_retry_config,
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            common::responses::{
                background::{queued_response, store_record},
                BackgroundResponses, BackgroundStream, ResponsesContext,
            },
            multimodal::{MultimodalComponents, MultimodalConfigRegistry, MultimodalSettings},
            proto_wrapper::ENGINE_ERROR_MESSAGE,
            regular::{
                responses::{route_responses, route_responses_background_stream, ResponsesProfile},
                symphony::template::Templates,
            },
            test_engine::serve_on_loopback,
            testing::unreadable_model_dir,
            tokenizer_cache, utils,
            utils::tonic_ext::TonicStatusExt,
        },
    },
    tenant::TenantKey,
};

const MODEL: &str = "request-release-test-model";
const ONE_PIXEL_PNG_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
const LANGUAGE_MODEL_ONLY: &[(&str, &str)] = &[(SUPPORTS_VISION_LABEL, "false")];

fn labels_of(info: &ModelInfo) -> Vec<(String, String)> {
    let mut labels: Vec<(String, String)> = info.to_labels().into_iter().collect();
    labels.sort();
    labels
}

fn label_pairs(labels: &[(String, String)]) -> Vec<(&str, &str)> {
    labels
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect()
}

type PlaceholderRanges = Vec<(u32, u32)>;
type ReceivedBias = Vec<(String, f32)>;
type GenStream = Pin<Box<dyn Stream<Item = Result<ts::GenerateResponse, Status>> + Send>>;
type KvEventStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
type TokenizerStream =
    Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

#[derive(Clone, Default)]
struct GatedScheduler {
    probe: Option<Weak<CompletionRequest>>,
    gate_rpc: bool,
    released: Arc<AtomicBool>,
    fail_first: bool,
    fail_always: bool,
    fail_internal: bool,
    fail_deadline: bool,
    fail_mid_stream: bool,
    /// The call of this place, counted from zero, ends its stream with the
    /// engine's own error a pace behind its first frame: the calls beside
    /// it have ended by then.
    fail_late: Option<usize>,
    fail_call: Option<usize>,
    fail_sample: Option<u32>,
    fail_behind_last: Option<u32>,
    fail_after: Option<Duration>,
    call_gate: Option<Arc<AtomicBool>>,
    call_barrier: Option<(Arc<tokio::sync::Barrier>, Arc<tokio::sync::Barrier>)>,
    started: Arc<AtomicUsize>,
    first_sent: Arc<AtomicBool>,
    first_sent_count: Arc<AtomicUsize>,
    fail_constraint: bool,
    fail_engine_report: bool,
    error_complete: bool,
    /// Every call is refused as a gRPC server refuses a request above its receive limit
    /// (`grpc.max_receive_message_length`): `RESOURCE_EXHAUSTED` before the handler runs.
    fail_receive_limit: bool,
    empty_stream: bool,
    hold_after_first: bool,
    abort_closes_stream: bool,
    abort_notify: Arc<tokio::sync::Notify>,
    gate_after_first: Option<Arc<AtomicBool>>,
    call_gates: Vec<(
        usize,
        Arc<tokio::sync::Notify>,
        Arc<tokio::sync::Notify>,
        bool,
    )>,
    chunk_token_id: Option<u32>,
    pause_after: Option<(usize, Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    scripted_frames: Option<Vec<ts::GenerateResponse>>,
    abort_gate: Option<Arc<AtomicBool>>,
    answer_after: Option<Duration>,
    frame_gap: Option<Duration>,
    /// Each call's frames state that this many of its prompt's tokens came
    /// from the engine's cache.
    cached: u32,
    calls: Arc<AtomicUsize>,
    seen_input_ids: Arc<Mutex<Vec<Vec<u32>>>>,
    seen_original_texts: Arc<Mutex<Vec<String>>>,
    seen_mm_placeholders: Arc<Mutex<Vec<PlaceholderRanges>>>,
    seen_request_ids: Arc<Mutex<Vec<String>>>,
    seen_dp_ranks: Arc<Mutex<Vec<Option<i32>>>>,
    seen_stops: Arc<Mutex<Vec<Vec<String>>>>,
    seen_logit_bias: Arc<Mutex<Vec<ReceivedBias>>>,
    aborted_request_ids: Arc<Mutex<Vec<String>>>,
}

impl GatedScheduler {
    async fn await_probe(probe: &Weak<CompletionRequest>, released: &AtomicBool) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while probe.strong_count() > 0 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        released.store(probe.strong_count() == 0, Ordering::SeqCst);
    }
}

fn generate_frames(
    request_id: &str,
    prompt_tokens: u32,
    cached_tokens: u32,
) -> Vec<Result<ts::GenerateResponse, Status>> {
    use ts::generate_response::Response as GenResp;
    vec![
        Ok(ts::GenerateResponse {
            request_id: request_id.to_string(),
            response: Some(GenResp::Chunk(ts::GenerateStreamChunk {
                token_ids: vec![100],
                prompt_tokens,
                completion_tokens: 1,
                cached_tokens,
                output_logprobs: None,
                index: 0,
                weight_version: None,
            })),
        }),
        Ok(ts::GenerateResponse {
            request_id: request_id.to_string(),
            response: Some(GenResp::Complete(ts::GenerateComplete {
                output_ids: vec![100],
                finish_reason: "stop".to_string(),
                prompt_tokens,
                completion_tokens: 1,
                cached_tokens,
                output_logprobs: None,
                matched_stop: None,
                index: 0,
                ..Default::default()
            })),
        }),
    ]
}

#[tonic::async_trait]
impl TokenSpeedScheduler for GatedScheduler {
    type GenerateStream = GenStream;
    type SubscribeKvEventsStream = KvEventStream;
    type GetTokenizerStream = TokenizerStream;

    #[expect(
        clippy::disallowed_methods,
        reason = "test stub; the gate task ends at its deadline"
    )]
    async fn generate(
        &self,
        request: TonicRequest<ts::GenerateRequest>,
    ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
        let request = request.into_inner();
        self.seen_mm_placeholders
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(
                request
                    .mm_inputs
                    .as_ref()
                    .map(|mm| {
                        mm.items
                            .iter()
                            .flat_map(|item| item.placeholders.iter().map(|p| (p.offset, p.length)))
                            .collect()
                    })
                    .unwrap_or_default(),
            );
        self.seen_original_texts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(
                request
                    .tokenized
                    .as_ref()
                    .map(|t| t.original_text.clone())
                    .unwrap_or_default(),
            );
        let input_ids = request.tokenized.map(|t| t.input_ids).unwrap_or_default();
        let prompt_tokens = u32::try_from(input_ids.len()).unwrap_or(u32::MAX);
        self.seen_input_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(input_ids);
        self.seen_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.request_id.clone());
        self.seen_dp_ranks
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.data_parallel_rank);
        self.seen_stops
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(
                request
                    .sampling_params
                    .as_ref()
                    .map(|params| params.stop.clone())
                    .unwrap_or_default(),
            );
        self.seen_logit_bias
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(
                request
                    .sampling_params
                    .as_ref()
                    .map(|params| {
                        let mut bias: ReceivedBias = params
                            .logit_bias
                            .iter()
                            .map(|(token, bias)| (token.clone(), *bias))
                            .collect();
                        bias.sort_by(|a, b| a.0.cmp(&b.0));
                        bias
                    })
                    .unwrap_or_default(),
            );
        let place = self.started.fetch_add(1, Ordering::SeqCst);
        // A fan-out names each sample's request by the sample's index.
        let of_sample = |index: Option<u32>| {
            index.is_some_and(|index| request.request_id.ends_with(&format!("-{index}")))
        };
        let fail_sample = of_sample(self.fail_sample);
        let fail_behind_last = of_sample(self.fail_behind_last);
        if let Some(wait) = self.fail_after {
            tokio::time::sleep(wait).await;
            return Err(Status::unavailable("release-test induced late failure"));
        }
        if let Some((arrived, release)) = &self.call_barrier {
            arrived.wait().await;
            release.wait().await;
        }
        if let Some(gate) = &self.call_gate {
            while !gate.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        if self.fail_always
            || self.fail_call == Some(place)
            || fail_sample
            || (self.fail_first && self.calls.fetch_add(1, Ordering::SeqCst) == 0)
        {
            return Err(Status::unavailable("release-test induced failure"));
        }
        if self.fail_internal {
            return Err(Status::internal("release-test induced engine failure"));
        }
        if self.fail_deadline {
            return Err(Status::deadline_exceeded(
                "engine scheduling deadline exceeded",
            ));
        }
        if self.fail_receive_limit {
            return Err(Status::resource_exhausted(
                "SERVER: Received message larger than max (268435516 vs. 268435456)",
            ));
        }
        if self.empty_stream {
            return Ok(TonicResponse::new(Box::pin(futures::stream::empty())));
        }
        if self.fail_constraint {
            let items: Vec<Result<ts::GenerateResponse, Status>> = vec![Err(
                constraint_failed_status("release-test induced grammar failure"),
            )];
            return Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))));
        }
        if self.fail_engine_report {
            let items: Vec<Result<ts::GenerateResponse, Status>> =
                vec![Err(Status::internal(ENGINE_ERROR_MESSAGE))];
            return Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))));
        }
        if self.error_complete {
            use ts::generate_response::Response as GenResp;
            let items = vec![Ok(ts::GenerateResponse {
                request_id: request.request_id,
                response: Some(GenResp::Complete(ts::GenerateComplete {
                    output_ids: vec![100, 101],
                    finish_reason: "error".to_string(),
                    prompt_tokens,
                    completion_tokens: 2,
                    cached_tokens: self.cached,
                    output_logprobs: None,
                    matched_stop: None,
                    index: 0,
                    ..Default::default()
                })),
            })];
            return Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))));
        }
        if let Some(delay) = self.answer_after {
            tokio::time::sleep(delay).await;
        }
        if self.gate_rpc {
            if let Some(probe) = &self.probe {
                Self::await_probe(probe, &self.released).await;
            }
        }
        let request_id = request.request_id;
        let (tx, rx) = mpsc::channel(8);
        let probe = (!self.gate_rpc).then(|| self.probe.clone()).flatten();
        let released = Arc::clone(&self.released);
        let frame_gap = self.frame_gap;
        let fail_late = self.fail_late == Some(place);
        let fail_mid_stream = self.fail_mid_stream || fail_late;
        let hold_after_first = self.hold_after_first;
        let abort_closes_stream = self.abort_closes_stream;
        let abort_notify = Arc::clone(&self.abort_notify);
        let gate_after_first = self.gate_after_first.clone();
        let call_gate = self
            .call_gates
            .iter()
            .find(|(target, ..)| *target == place)
            .map(|(_, arrived, release, after_first)| {
                (Arc::clone(arrived), Arc::clone(release), *after_first)
            });
        let pause_after = self.pause_after.clone();
        let scripted_frames = self.scripted_frames.clone();
        let first_sent = Arc::clone(&self.first_sent);
        let first_sent_count = Arc::clone(&self.first_sent_count);
        let cached = self.cached;
        let chunk_token_id = self.chunk_token_id;
        tokio::spawn(async move {
            if let Some((arrived, release, false)) = &call_gate {
                arrived.notify_one();
                release.notified().await;
            }
            if let Some(probe) = probe {
                Self::await_probe(&probe, &released).await;
            }
            use ts::generate_response::Response as GenResp;
            let mut frames: Vec<Result<ts::GenerateResponse, Status>> = match scripted_frames {
                Some(frames) => frames.into_iter().map(Ok).collect(),
                None => generate_frames(&request_id, prompt_tokens, cached),
            };
            if let (
                Some(tok),
                Some(Ok(ts::GenerateResponse {
                    response: Some(GenResp::Chunk(chunk)),
                    ..
                })),
            ) = (chunk_token_id, frames.first_mut())
            {
                chunk.token_ids = vec![tok];
            }
            for (index, frame) in frames.into_iter().enumerate() {
                if let Some(gap) = frame_gap {
                    tokio::time::sleep(gap).await;
                }
                if fail_late && index == 1 {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                let frame = if fail_mid_stream && index == 1 {
                    Err(Status::internal(ENGINE_ERROR_MESSAGE))
                } else {
                    frame
                };
                if tx.send(frame).await.is_err() {
                    return;
                }
                if index == 0 {
                    first_sent.store(true, Ordering::SeqCst);
                    first_sent_count.fetch_add(1, Ordering::SeqCst);
                    if let Some((arrived, release, true)) = &call_gate {
                        arrived.notify_one();
                        release.notified().await;
                    }
                }
                if let Some((_, arrived, release)) =
                    pause_after.as_ref().filter(|(i, _, _)| *i == index)
                {
                    arrived.notify_one();
                    let _ = tokio::time::timeout(Duration::from_secs(5), async {
                        if abort_closes_stream {
                            tokio::select! {
                                () = release.notified() => {}
                                () = abort_notify.notified() => {}
                            }
                        } else {
                            release.notified().await;
                        }
                    })
                    .await;
                }
                if hold_after_first && index == 0 {
                    // Longer than any wait of a test: the stream's end brings no abort in time.
                    if abort_closes_stream {
                        tokio::select! {
                            () = tokio::time::sleep(Duration::from_secs(30)) => {}
                            () = abort_notify.notified() => {}
                        }
                    } else {
                        tokio::time::sleep(Duration::from_secs(30)).await;
                    }
                    return;
                }
                if let Some(gate) = gate_after_first.as_ref().filter(|_| index == 0) {
                    while !gate.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                }
            }
            if fail_behind_last {
                tokio::time::sleep(Duration::from_millis(150)).await;
                let failure = Status::unavailable("release-test induced failure behind the end");
                let _ = tx.send(Err(failure)).await;
            }
        });
        Ok(TonicResponse::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn health_check(
        &self,
        _request: TonicRequest<ts::HealthCheckRequest>,
    ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
        Ok(TonicResponse::new(ts::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        request: TonicRequest<ts::AbortRequest>,
    ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
        self.aborted_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request.into_inner().request_id);
        if let Some(gate) = &self.abort_gate {
            while !gate.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        if self.abort_closes_stream {
            self.abort_notify.notify_waiters();
        }
        Ok(TonicResponse::new(ts::AbortResponse {
            success: true,
            message: String::new(),
        }))
    }

    async fn get_model_info(
        &self,
        _request: TonicRequest<ts::GetModelInfoRequest>,
    ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
        Ok(TonicResponse::new(ts::GetModelInfoResponse {
            model_path: MODEL.to_string(),
            tokenizer_path: MODEL.to_string(),
            served_model_name: MODEL.to_string(),
            model_type: "mock".to_string(),
            architectures: vec!["MockForCausalLM".to_string()],
            max_context_length: 32768,
            max_req_input_len: 32768,
            vocab_size: 32000,
            eos_token_ids: vec![2],
            pad_token_id: 0,
            bos_token_id: 1,
            weight_version: "mock".to_string(),
            default_sampling_params_json: String::new(),
            supports_vision: false,
            ..Default::default()
        }))
    }

    async fn get_server_info(
        &self,
        _request: TonicRequest<ts::GetServerInfoRequest>,
    ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
        Ok(TonicResponse::new(ts::GetServerInfoResponse {
            max_total_num_tokens: 1_000_000,
            tokenspeed_version: "mock".to_string(),
            ..Default::default()
        }))
    }

    async fn get_loads(
        &self,
        _request: TonicRequest<ts::GetLoadsRequest>,
    ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("release-test stub"))
    }

    async fn subscribe_kv_events(
        &self,
        _request: TonicRequest<common::SubscribeKvEventsRequest>,
    ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("release-test stub"))
    }

    async fn flush_cache(
        &self,
        _request: TonicRequest<common::FlushCacheRequest>,
    ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("release-test stub"))
    }

    async fn start_profile(
        &self,
        _request: TonicRequest<common::StartProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("release-test stub"))
    }

    async fn stop_profile(
        &self,
        _request: TonicRequest<common::StopProfileRequest>,
    ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("release-test stub"))
    }

    async fn get_tokenizer(
        &self,
        _request: TonicRequest<common::GetTokenizerRequest>,
    ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
        Err(Status::unimplemented("release-test stub"))
    }
}

/// The metrics recorder is thread-local, so what the pipeline records is read on the thread that
/// ran it.
fn current_thread_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a current-thread runtime")
}

async fn spawn_stub(scheduler: GatedScheduler) -> u16 {
    let router = Server::builder().add_service(TokenSpeedSchedulerServer::new(scheduler));
    serve_on_loopback(router).await.0.port()
}

fn register_worker(
    registry: &WorkerRegistry,
    port: u16,
    worker_type: WorkerType,
) -> Arc<dyn Worker> {
    register_worker_with_labels(registry, port, worker_type, &[])
}

fn register_worker_with_labels(
    registry: &WorkerRegistry,
    port: u16,
    worker_type: WorkerType,
    labels: &[(&str, &str)],
) -> Arc<dyn Worker> {
    register_worker_of_runtime(registry, port, worker_type, RuntimeType::TokenSpeed, labels)
}

fn register_worker_of_runtime(
    registry: &WorkerRegistry,
    port: u16,
    worker_type: WorkerType,
    runtime: RuntimeType,
    labels: &[(&str, &str)],
) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(runtime)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    for (key, value) in labels {
        builder = builder.label(*key, *value);
    }
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    registry
        .register(Arc::clone(&worker))
        .expect("register release-test worker");
    worker
}

fn register_worker_with_breaker(
    registry: &WorkerRegistry,
    port: u16,
    failure_threshold: u32,
) -> Arc<dyn Worker> {
    register_side_with_breaker(registry, port, WorkerType::Regular, failure_threshold)
}

fn register_side_with_breaker(
    registry: &WorkerRegistry,
    port: u16,
    worker_type: WorkerType,
    failure_threshold: u32,
) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            })
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    registry
        .register(Arc::clone(&worker))
        .expect("register release-test worker");
    worker
}

async fn components(worker_registry: Arc<WorkerRegistry>) -> Arc<SharedComponents> {
    components_with_multimodal(worker_registry, None).await
}

fn shared_components(
    tokenizer_registry: Arc<TokenizerRegistry>,
    worker_registry: Arc<WorkerRegistry>,
    with_multimodal: bool,
) -> Arc<SharedComponents> {
    let multimodal = with_multimodal.then(|| {
        Arc::new(
            MultimodalComponents::new(
                Arc::new(MultimodalConfigRegistry::new()),
                None,
                None,
                &MultimodalSettings::default(),
            )
            .expect("multimodal components"),
        )
    });
    Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(tokenizer_registry.clone())),
        tokenizer_registry,
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    })
}

async fn components_with_multimodal(
    worker_registry: Arc<WorkerRegistry>,
    model_dir: Option<&Path>,
) -> Arc<SharedComponents> {
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    let source = model_dir.map_or("test", |dir| dir.to_str().expect("utf-8 path"));
    tokenizer_registry
        .load(
            "tokenizer-id",
            MODEL,
            source,
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load mock tokenizer");
    shared_components(tokenizer_registry, worker_registry, model_dir.is_some())
}

#[tokio::test]
async fn image_to_a_worker_without_a_vision_verdict_is_not_refused() {
    let labels = labels_of(&ModelInfo::Sglang(Box::default()));
    assert!(
        labels.iter().all(|(key, _)| key != SUPPORTS_VISION_LABEL),
        "{labels:?}"
    );
    let model_dir = unreadable_model_dir();
    let (pipeline, components, _) = chat_pipeline_over(
        RuntimeType::TokenSpeed,
        &label_pairs(&labels),
        model_dir.path(),
    )
    .await;
    let (status, body) = chat_error_body(&pipeline, components, one_pixel_image_chat()).await;
    assert_eq!(status, http::StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_ne!(body["error"]["code"], "multimodal_not_supported", "{body}");
    assert_eq!(
        body["error"]["code"], "multimodal_processing_failed",
        "{body}"
    );
}

#[tokio::test]
async fn image_to_an_sglang_worker_that_carries_no_media_is_refused_before_dispatch() {
    use std::collections::BTreeMap;

    use smg_grpc_client::{engine_labels::ServerInfo, sglang_proto};

    let mut merged = ModelInfo::Sglang(Box::default()).to_labels();
    merged.extend(
        ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
            server_args: Some(prost_types::Struct {
                fields: BTreeMap::from([(
                    "supports_vision".to_string(),
                    prost_types::Value {
                        kind: Some(prost_types::value::Kind::BoolValue(false)),
                    },
                )]),
            }),
            ..Default::default()
        }))
        .to_labels(),
    );
    let mut labels: Vec<(String, String)> = merged.into_iter().collect();
    labels.sort();
    assert!(
        labels
            .iter()
            .any(|(key, value)| key == SUPPORTS_VISION_LABEL && value == "false"),
        "{labels:?}"
    );
    let model_dir = unreadable_model_dir();
    let (pipeline, components, seen_ids) = chat_pipeline_over(
        RuntimeType::TokenSpeed,
        &label_pairs(&labels),
        model_dir.path(),
    )
    .await;
    let (status, body) = chat_error_body(&pipeline, components, one_pixel_image_chat()).await;
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "multimodal_not_supported", "{body}");
    assert!(
        seen_ids.lock().expect("seen ids").is_empty(),
        "nothing must reach the worker"
    );
}

#[tokio::test]
async fn image_to_a_language_model_only_pool_is_refused_before_dispatch() {
    let model_dir = unreadable_model_dir();
    let (pipeline, components, seen_ids) = chat_pipeline_over(
        RuntimeType::TokenSpeed,
        LANGUAGE_MODEL_ONLY,
        model_dir.path(),
    )
    .await;
    let started = Instant::now();
    let (status, body) = chat_error_body(&pipeline, components, one_pixel_image_chat()).await;
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["code"], "multimodal_not_supported", "{body}");
    let message = body["error"]["message"].as_str().expect("message");
    assert!(
        message.starts_with("image input is not supported by model"),
        "{message}"
    );
    assert!(message.contains("language model only"), "{message}");
    assert!(
        seen_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "nothing must reach the worker"
    );
}

fn one_pixel_image_chat() -> serde_json::Value {
    serde_json::json!({
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What colour is this pixel?"},
                {"type": "image_url", "image_url": {"url": ONE_PIXEL_PNG_DATA_URL}}
            ]
        }],
        "max_completion_tokens": 32,
    })
}

async fn chat_pipeline_over(
    runtime: RuntimeType,
    labels: &[(&str, &str)],
    model_dir: &Path,
) -> (
    RequestPipeline,
    Arc<SharedComponents>,
    Arc<Mutex<Vec<Vec<u32>>>>,
) {
    let seen_ids = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        seen_input_ids: Arc::clone(&seen_ids),
        ..Default::default()
    })
    .await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker_of_runtime(&worker_registry, port, WorkerType::Regular, runtime, labels);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline");
    let components = components_with_multimodal(worker_registry, Some(model_dir)).await;
    (pipeline, components, seen_ids)
}

async fn chat_response(
    pipeline: &RequestPipeline,
    components: Arc<SharedComponents>,
    request: serde_json::Value,
) -> Response {
    let request: Arc<ChatCompletionRequest> =
        Arc::new(serde_json::from_value(request).expect("chat request"));
    let provider = ProviderProfile::for_model(&request.model);
    tokio::time::timeout(
        Duration::from_secs(10),
        pipeline.execute_chat(
            request,
            None,
            None,
            MODEL.to_string(),
            provider,
            components,
            None,
            None,
            None,
        ),
    )
    .await
    .expect("the pipeline answers within its budget")
}

async fn chat_error_body(
    pipeline: &RequestPipeline,
    components: Arc<SharedComponents>,
    request: serde_json::Value,
) -> (http::StatusCode, serde_json::Value) {
    let response = chat_response(pipeline, components, request).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    (
        status,
        serde_json::from_slice(&body).expect("json error body"),
    )
}

#[tokio::test]
async fn video_to_a_pool_whose_engine_takes_no_video_is_refused_before_any_media_is_touched() {
    for video_url in [
        serde_json::json!({"url": "data:video/mp4;base64,invalid", "fps": 0.5}),
        serde_json::json!({"url": "data:video/mp4;base64,invalid"}),
    ] {
        let model_dir = unreadable_model_dir();
        let (pipeline, components, seen_ids) =
            chat_pipeline_over(RuntimeType::Trtllm, &[], model_dir.path()).await;
        let started = Instant::now();
        let (status, body) = chat_error_body(
            &pipeline,
            components,
            serde_json::json!({
                "model": MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this video briefly."},
                        {"type": "video_url", "video_url": video_url}
                    ]
                }],
                "max_completion_tokens": 32,
            }),
        )
        .await;
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "multimodal_not_supported", "{body}");
        assert_eq!(
            body["error"]["message"], "backend trtllm does not support video inputs",
            "{body}"
        );
        assert!(
            seen_ids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty(),
            "nothing must reach the worker"
        );
    }
}

#[tokio::test]
async fn image_to_a_pool_whose_engine_takes_images_goes_on_into_media_processing() {
    let model_dir = unreadable_model_dir();
    let (pipeline, components, _) =
        chat_pipeline_over(RuntimeType::Sglang, &[], model_dir.path()).await;
    let (status, body) = chat_error_body(&pipeline, components, one_pixel_image_chat()).await;
    assert_eq!(status, http::StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_ne!(body["error"]["code"], "multimodal_not_supported", "{body}");
    assert_eq!(
        body["error"]["code"], "multimodal_processing_failed",
        "{body}"
    );
}

#[tokio::test]
async fn messages_image_to_a_pool_whose_engine_takes_no_image_is_refused_before_any_media_is_touched(
) {
    let (_, png) = ONE_PIXEL_PNG_DATA_URL
        .split_once("base64,")
        .expect("data url");
    let request = serde_json::json!({
        "model": MODEL,
        "max_tokens": 32,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What colour is this pixel?"},
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": png
                }}
            ]
        }],
    });
    let model_dir = unreadable_model_dir();
    for (runtime, refused, prepared) in [
        (RuntimeType::Mlx, true, false),
        (RuntimeType::Sglang, false, false),
        (RuntimeType::Sglang, false, true),
    ] {
        let seen_ids = Arc::new(Mutex::new(Vec::new()));
        let port = spawn_stub(GatedScheduler {
            seen_input_ids: Arc::clone(&seen_ids),
            ..Default::default()
        })
        .await;
        let worker_registry = Arc::new(WorkerRegistry::new());
        register_worker_of_runtime(&worker_registry, port, WorkerType::Regular, runtime, &[]);
        let deps = PipelineDeps::new(
            worker_registry.clone(),
            placing_by("random"),
            None,
            None,
            Duration::from_secs(60),
        );
        let mut pipeline = RequestPipeline::build(Endpoint::Messages, Mode::Regular, &deps)
            .expect("messages pipeline");
        if prepared {
            pipeline.prepared_input = true;
        }
        let components = components_with_multimodal(worker_registry, Some(model_dir.path())).await;
        let request: Arc<CreateMessageRequest> =
            Arc::new(serde_json::from_value(request.clone()).expect("messages request"));
        let tools = MessagesTools::from(&*request);
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            pipeline.execute_messages(
                request,
                tools,
                None,
                MODEL.to_string(),
                components,
                None,
                None,
                None,
            ),
        )
        .await
        .expect("the refusal must not wait on anything");
        let status = response.status();
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("drain body");
        let body: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
        if refused {
            assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(body["error"]["code"], "multimodal_not_supported", "{body}");
            assert_eq!(
                body["error"]["message"], "backend mlx does not support image inputs",
                "{body}"
            );
        } else {
            assert_eq!(status, http::StatusCode::INTERNAL_SERVER_ERROR, "{body}");
            let _ = prepared;
            assert_eq!(
                body["error"]["code"], "multimodal_processing_failed",
                "{body}"
            );
        }
        assert!(
            seen_ids
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty(),
            "nothing must reach the worker"
        );
    }
}

fn completion_request(stream: bool) -> Arc<CompletionRequest> {
    Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "prompt": "Hello world",
            "stream": stream,
        }))
        .expect("completion request"),
    )
}

fn placing_by(preset: &str) -> Arc<PolicyRegistry> {
    Arc::new(placement::tests::placing(preset))
}

fn completion_pipeline(worker_registry: &Arc<WorkerRegistry>, mode: Mode) -> RequestPipeline {
    completion_pipeline_with_admission(worker_registry, mode, None)
}

fn completion_pipeline_with_admission(
    worker_registry: &Arc<WorkerRegistry>,
    mode: Mode,
    prefill_admission: Option<Arc<PrefillAdmission>>,
) -> RequestPipeline {
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        prefill_admission,
        None,
        Duration::from_secs(60),
    );
    RequestPipeline::build(Endpoint::Completion, mode, &deps).expect("completion pipeline")
}

fn completion_pipeline_with_policy(
    worker_registry: &Arc<WorkerRegistry>,
    preset: &str,
) -> RequestPipeline {
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by(preset),
        None,
        None,
        Duration::from_secs(60),
    );
    RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("completion pipeline")
}

#[tokio::test]
async fn a_pinned_retry_moves_to_another_engine_after_an_unavailable_start() {
    for prepared in [false, true] {
        text_retry_with_optional_prepared_adapter(prepared).await;
    }
}

async fn text_retry_with_optional_prepared_adapter(prepared: bool) {
    let seen_refusing = Arc::new(Mutex::new(Vec::new()));
    let seen_serving = Arc::new(Mutex::new(Vec::new()));
    let refusing_port = spawn_stub(GatedScheduler {
        fail_always: true,
        seen_request_ids: Arc::clone(&seen_refusing),
        ..Default::default()
    })
    .await;
    let serving_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&seen_serving),
        ..Default::default()
    })
    .await;
    let calls =
        |seen: &Mutex<Vec<String>>| seen.lock().unwrap_or_else(PoisonError::into_inner).len();

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, refusing_port, WorkerType::Regular);
    register_worker(&worker_registry, serving_port, WorkerType::Regular);
    let mut pipeline = completion_pipeline_with_policy(&worker_registry, "consistent_hashing");
    if prepared {
        pipeline.prepared_input = true;
    }
    let components = components(worker_registry).await;
    let retry = fast_retry_config(3);

    for key in (0..64).map(|i| format!("session-{i}")) {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-routing-key", key.parse().unwrap());
        let refused_before = calls(&seen_refusing);
        let served_before = calls(&seen_serving);
        let response = pipeline
            .execute_completion(
                completion_request(false),
                Some(headers),
                MODEL.to_string(),
                Arc::clone(&components),
                None,
                None,
                Some(&retry),
            )
            .await;
        assert_eq!(response.status(), http::StatusCode::OK, "key {key}");
        let refused_now = calls(&seen_refusing) - refused_before;
        let served_now = calls(&seen_serving) - served_before;
        if refused_now == 0 {
            assert_eq!(served_now, 1, "a key owned by the serving engine: one call");
            continue;
        }
        assert_eq!(
            refused_now, 1,
            "the refusing engine sees the request once, not once per retry"
        );
        assert_eq!(served_now, 1, "the retry landed on the other engine");
        return;
    }
    panic!("no key hashed to the refusing engine");
}

#[tokio::test]
async fn a_pinned_pd_retry_moves_to_another_prefill_after_an_unavailable_start() {
    let seen_refusing = Arc::new(Mutex::new(Vec::new()));
    let seen_serving = Arc::new(Mutex::new(Vec::new()));
    let refusing_port = spawn_stub(GatedScheduler {
        fail_always: true,
        seen_request_ids: Arc::clone(&seen_refusing),
        ..Default::default()
    })
    .await;
    let serving_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&seen_serving),
        ..Default::default()
    })
    .await;
    let decode_port = spawn_stub(GatedScheduler::default()).await;
    let calls =
        |seen: &Mutex<Vec<String>>| seen.lock().unwrap_or_else(PoisonError::into_inner).len();

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, refusing_port, WorkerType::Prefill);
    register_worker(&worker_registry, serving_port, WorkerType::Prefill);
    register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("consistent_hashing"),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("completion pipeline");
    let components = components(worker_registry).await;
    let retry = fast_retry_config(3);

    for key in (0..64).map(|i| format!("session-{i}")) {
        let mut headers = http::HeaderMap::new();
        headers.insert("x-smg-routing-key", key.parse().unwrap());
        let refused_before = calls(&seen_refusing);
        let served_before = calls(&seen_serving);
        let response = pipeline
            .execute_completion(
                completion_request(false),
                Some(headers),
                MODEL.to_string(),
                Arc::clone(&components),
                None,
                None,
                Some(&retry),
            )
            .await;
        assert_eq!(response.status(), http::StatusCode::OK, "key {key}");
        let refused_now = calls(&seen_refusing) - refused_before;
        let served_now = calls(&seen_serving) - served_before;
        if refused_now == 0 {
            assert_eq!(served_now, 1, "a key owned by the serving engine: one call");
            continue;
        }
        assert_eq!(
            refused_now, 1,
            "the refusing engine sees the request once, not once per retry"
        );
        assert_eq!(served_now, 1, "the retry landed on the other engine");
        return;
    }
    panic!("no key hashed to the refusing engine");
}

async fn run_and_drain(
    pipeline: RequestPipeline,
    components: Arc<SharedComponents>,
    request: Arc<CompletionRequest>,
    worker_url: &str,
) -> bytes::Bytes {
    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(response.headers()["x-smg-routed-worker-id"], worker_url);
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain SSE body")
}

#[derive(Clone, Debug, Default)]
struct ExportedSpans(Arc<Mutex<Vec<opentelemetry_sdk::trace::SpanData>>>);

impl opentelemetry_sdk::trace::SpanExporter for ExportedSpans {
    fn export(
        &self,
        batch: Vec<opentelemetry_sdk::trace::SpanData>,
    ) -> impl Future<Output = opentelemetry_sdk::error::OTelSdkResult> + Send {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(batch);
        std::future::ready(Ok(()))
    }
}

#[tokio::test]
async fn upstream_span_closes_with_the_response_stream() {
    use opentelemetry::trace::TracerProvider as _;
    const FRAME_GAP: Duration = Duration::from_millis(100);
    let request = completion_request(true);
    let port = spawn_stub(GatedScheduler {
        frame_gap: Some(FRAME_GAP),
        ..Default::default()
    })
    .await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;
    let exported = ExportedSpans::default();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_simple_exporter(exported.clone())
        .build();
    let _subscriber = test_subscriber(
        tracing_opentelemetry::layer()
            .with_tracer(provider.tracer("test"))
            .and_then(tracing_subscriber::filter::Targets::new().with_target(
                "smg::otel-trace",
                tracing::level_filters::LevelFilter::TRACE,
            )),
    );

    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let dispatched = Instant::now();
    axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain SSE body");
    let drained = Instant::now();

    let upstream_spans = || -> Vec<Duration> {
        exported
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|span| span.name == "grpc_execute")
            .map(|span| {
                span.end_time
                    .duration_since(span.start_time)
                    .unwrap_or_default()
            })
            .collect()
    };
    // The body's drop ends the span; give a slow thread a moment.
    for _ in 0..50 {
        if !upstream_spans().is_empty() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let lasted = upstream_spans();
    assert_eq!(lasted.len(), 1, "one upstream span per dispatch");
    assert!(
        drained >= dispatched + FRAME_GAP,
        "the stub paced the stream over {:?}",
        drained - dispatched
    );
    assert!(
        lasted[0] >= FRAME_GAP,
        "the exported upstream span lasted {:?}: it ended at dispatch, not with the stream ({:?} later)",
        lasted[0],
        drained - dispatched
    );
}

#[tokio::test]
async fn streaming_releases_parsed_request_before_first_token() {
    let request = completion_request(true);
    let released = Arc::new(AtomicBool::new(false));
    let port = spawn_stub(GatedScheduler {
        probe: Some(Arc::downgrade(&request)),
        released: Arc::clone(&released),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let body = run_and_drain(
        pipeline,
        components,
        request,
        &format!("grpc://127.0.0.1:{port}"),
    )
    .await;

    assert!(
        released.load(Ordering::SeqCst),
        "the parsed request must be freed before the first token"
    );
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("data: [DONE]"), "stream must finish: {body}");
}

#[tokio::test]
async fn text_only_request_sends_its_ids_without_the_prompt_text() {
    let request = completion_request(false);
    let seen_ids = Arc::new(Mutex::new(Vec::new()));
    let seen_texts = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        seen_input_ids: Arc::clone(&seen_ids),
        seen_original_texts: Arc::clone(&seen_texts),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    run_and_drain(
        pipeline,
        components,
        request,
        &format!("grpc://127.0.0.1:{port}"),
    )
    .await;

    let ids = seen_ids.lock().unwrap_or_else(PoisonError::into_inner);
    assert_eq!(ids.len(), 1, "one Generate: {ids:?}");
    assert!(!ids[0].is_empty(), "the prompt's ids are on the wire");
    let texts = seen_texts.lock().unwrap_or_else(PoisonError::into_inner);
    assert_eq!(
        texts.as_slice(),
        [String::new()],
        "a text-only request sends no prompt text next to its ids"
    );
}

#[tokio::test]
async fn pd_streaming_releases_parsed_request_before_first_token() {
    let request = completion_request(true);
    let released = Arc::new(AtomicBool::new(false));
    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let decode_port = spawn_stub(GatedScheduler {
        probe: Some(Arc::downgrade(&request)),
        released: Arc::clone(&released),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
    register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
    let components = components(worker_registry).await;

    let body = run_and_drain(
        pipeline,
        components,
        request,
        &format!("grpc://127.0.0.1:{decode_port}"),
    )
    .await;

    assert!(
        released.load(Ordering::SeqCst),
        "the parsed request must be freed before the first decode token"
    );
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("data: [DONE]"), "stream must finish: {body}");
}

#[tokio::test]
async fn buffered_dispatch_releases_parsed_request_even_with_retries_enabled() {
    let request = completion_request(false);
    let released = Arc::new(AtomicBool::new(false));
    let port = spawn_stub(GatedScheduler {
        probe: Some(Arc::downgrade(&request)),
        gate_rpc: true,
        released: Arc::clone(&released),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let retry = fast_retry_config(3);
    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            Some(&retry),
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        response.headers()["x-smg-routed-worker-id"],
        format!("grpc://127.0.0.1:{port}")
    );
    assert!(
        released.load(Ordering::SeqCst),
        "the parsed request must be freed before the upstream answers"
    );
}

#[tokio::test]
async fn pd_buffered_dispatch_releases_parsed_request_before_upstream_responds() {
    let request = completion_request(false);
    let released = Arc::new(AtomicBool::new(false));
    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let decode_port = spawn_stub(GatedScheduler {
        probe: Some(Arc::downgrade(&request)),
        gate_rpc: true,
        released: Arc::clone(&released),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
    register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
    let components = components(worker_registry).await;

    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        response.headers()["x-smg-routed-worker-id"],
        format!("grpc://127.0.0.1:{decode_port}")
    );
    assert!(
        released.load(Ordering::SeqCst),
        "the parsed request must be freed before the decode side answers"
    );
}

fn side_worker_error_line<'a>(rendered: &'a str, worker_type: &str) -> Option<&'a str> {
    let worker_label = format!("worker_type=\"{worker_type}\"");
    rendered.lines().find(|line| {
        line.starts_with("smg_worker_errors_total{")
            && line.contains(&worker_label)
            && line.contains("connection_mode=\"grpc\"")
    })
}

#[test]
fn a_decode_side_that_fails_mid_way_counts_against_its_worker_for_a_non_streamed_answer() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let attempts = metrics::with_local_recorder(&recorder, || {
        let rt = current_thread_runtime();
        rt.block_on(async {
            let decode_calls = Arc::new(Mutex::new(Vec::new()));
            let prefill_port = spawn_stub(GatedScheduler::default()).await;
            let decode_port = spawn_stub(GatedScheduler {
                fail_mid_stream: true,
                seen_request_ids: Arc::clone(&decode_calls),
                ..Default::default()
            })
            .await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
            register_worker(&worker_registry, decode_port, WorkerType::Decode);
            let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
            let components = components(worker_registry).await;

            let response = run_completion(pipeline, components, &fast_retry_config(3)).await;

            assert_eq!(
                response.status(),
                http::StatusCode::INTERNAL_SERVER_ERROR,
                "the engine's error ends a non-streamed answer with a 500"
            );
            let attempts = calls_seen(&decode_calls);
            assert!(attempts >= 1, "the decode side was dispatched");
            attempts
        })
    });
    let rendered = handle.render();
    let line = side_worker_error_line(&rendered, "decode")
        .unwrap_or_else(|| panic!("the decode worker's failure is counted:\n{rendered}"));
    assert!(line.contains("error_type=\"engine_error\""), "{line}");
    assert!(
        line.ends_with(&format!(" {attempts}")),
        "one sample per attempt ({attempts}): {line}"
    );
    assert!(
        side_worker_error_line(&rendered, "prefill").is_none(),
        "the prefill side completed:\n{rendered}"
    );
}

#[test]
fn a_prefill_side_that_fails_mid_way_counts_against_its_worker_for_a_non_streamed_answer() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let rt = current_thread_runtime();
        rt.block_on(async {
            let prefill_port = spawn_stub(GatedScheduler {
                fail_mid_stream: true,
                ..Default::default()
            })
            .await;
            let decode_port = spawn_stub(GatedScheduler::default()).await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
            register_worker(&worker_registry, decode_port, WorkerType::Decode);
            let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
            let components = components(worker_registry).await;

            let response = run_completion(pipeline, components, &fast_retry_config(1)).await;

            assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
        });
    });
    let rendered = handle.render();
    let line = side_worker_error_line(&rendered, "prefill")
        .unwrap_or_else(|| panic!("the prefill worker's failure is counted:\n{rendered}"));
    assert!(line.contains("error_type=\"engine_error\""), "{line}");
    assert!(line.ends_with(" 1"), "{line}");
    assert!(
        side_worker_error_line(&rendered, "decode").is_none(),
        "the decode side did not fail:\n{rendered}"
    );
}

#[test]
fn a_decode_side_that_fails_mid_way_is_counted_once_for_a_streamed_answer() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let rt = current_thread_runtime();
        rt.block_on(async {
            let prefill_port = spawn_stub(GatedScheduler::default()).await;
            let decode_port = spawn_stub(GatedScheduler {
                fail_mid_stream: true,
                ..Default::default()
            })
            .await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
            register_worker(&worker_registry, decode_port, WorkerType::Decode);
            let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
            let components = components(worker_registry).await;

            let body = run_and_drain(
                pipeline,
                components,
                completion_request(true),
                &format!("grpc://127.0.0.1:{decode_port}"),
            )
            .await;

            let body = String::from_utf8_lossy(&body);
            assert!(
                body.contains("\"error\""),
                "the stream ends with the error event: {body}"
            );
            assert!(body.contains("data: [DONE]"), "{body}");
        });
    });
    let rendered = handle.render();
    let line = side_worker_error_line(&rendered, "decode")
        .unwrap_or_else(|| panic!("the decode worker's failure is counted:\n{rendered}"));
    assert!(line.contains("error_type=\"engine_error\""), "{line}");
    assert!(line.ends_with(" 1"), "counted once: {line}");
}

#[tokio::test]
async fn retry_replays_identical_token_ids_from_the_retained_plan() {
    let request = completion_request(false);
    let probe = Arc::downgrade(&request);
    let seen_ids = Arc::new(Mutex::new(Vec::new()));
    let seen_request_ids = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        fail_first: true,
        seen_input_ids: Arc::clone(&seen_ids),
        seen_request_ids: Arc::clone(&seen_request_ids),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let retry = fast_retry_config(2);
    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            Some(&retry),
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(
        probe.strong_count(),
        0,
        "request freed at the build boundary"
    );

    {
        let seen = seen_ids.lock().unwrap_or_else(PoisonError::into_inner);
        assert_eq!(seen.len(), 2, "503 then 200 must mean two attempts");
        assert_eq!(
            seen[0], seen[1],
            "the retry must replay identical input ids"
        );
        assert!(
            !seen[0].is_empty(),
            "attempts must carry the tokenized prompt"
        );
    }
    {
        let ids = seen_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        assert_eq!(ids.len(), 2);
        assert!(ids[0].starts_with("cmpl_") && ids[1].starts_with("cmpl_"));
        assert_ne!(ids[0], ids[1], "each attempt gets a fresh engine id");
        // The header switch alone must yield the header: the capture
        // does not depend on the log switch.
        let trace_header = response.headers().get("x-smg-cache-trace");
        if std::env::var("SMG_CACHE_TRACE_HEADER").is_ok_and(|v| v == "1") {
            let trace: serde_json::Value =
                serde_json::from_str(trace_header.unwrap().to_str().unwrap()).unwrap();
            assert_eq!(trace["attempt"], 1);
            assert_eq!(trace["engine_ids"], serde_json::json!([ids[1]]));
            assert!(trace["selections"][0].get("candidates").is_none());
        } else {
            assert!(trace_header.is_none());
        }
    }
}

#[test]
fn a_retried_request_counts_once_with_its_whole_duration_and_no_error() {
    let rt = current_thread_runtime();
    let backoff = Duration::from_millis(50);
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        rt.block_on(async {
            let port = spawn_stub(GatedScheduler {
                fail_first: true,
                ..Default::default()
            })
            .await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            register_worker(&worker_registry, port, WorkerType::Regular);
            let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
            let components = components(worker_registry).await;
            let retry = RetryConfig {
                max_retries: 2,
                initial_backoff_ms: backoff.as_millis() as u64,
                max_backoff_ms: backoff.as_millis() as u64,
                backoff_multiplier: 1.0,
                jitter_factor: 0.0,
            };
            let response = pipeline
                .execute_completion(
                    completion_request(false),
                    None,
                    MODEL.to_string(),
                    components,
                    None,
                    None,
                    Some(&retry),
                )
                .await;
            assert_eq!(response.status(), http::StatusCode::OK);
        });
    });
    let rendered = handle.render();
    let value = |family: &str| -> Option<f64> {
        rendered
            .lines()
            .find(|line| {
                line.starts_with(&format!("{family}{{"))
                    && line.contains(&format!("model=\"{MODEL}\""))
                    && line.contains(&format!(
                        "endpoint=\"{}\"",
                        metrics_labels::ENDPOINT_COMPLETIONS
                    ))
            })
            .map(|line| line.rsplit(' ').next().unwrap().parse().unwrap())
    };
    assert_eq!(
        value("smg_router_requests_total"),
        Some(1.0),
        "one request, not one per attempt:\n{rendered}"
    );
    assert_eq!(
        value("smg_router_request_errors_total"),
        None,
        "the retried attempt's failure is not the request's answer:\n{rendered}"
    );
    assert_eq!(
        value("smg_router_request_duration_seconds_count"),
        Some(1.0),
        "one duration sample:\n{rendered}"
    );
    assert!(
        value("smg_router_request_duration_seconds_sum")
            .is_some_and(|sum| sum >= backoff.as_secs_f64()),
        "the duration runs from the request's start, the backoff included:\n{rendered}"
    );
}

#[tokio::test]
async fn a_request_header_opts_into_the_decision_record_with_its_worker() {
    let port = spawn_stub(GatedScheduler::default()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let mut headers = http::HeaderMap::new();
    headers.insert("x-smg-cache-trace", http::HeaderValue::from_static("1"));
    let response = pipeline
        .execute_completion(
            completion_request(false),
            Some(headers),
            MODEL.to_string(),
            Arc::clone(&components),
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let trace: serde_json::Value =
        serde_json::from_str(response.headers()["x-smg-cache-trace"].to_str().unwrap()).unwrap();
    assert_eq!(trace["attempt"], 0);
    assert_eq!(trace["selections"][0]["worker"], worker.url());
    assert_eq!(trace["selections"][0]["origin"], "engine");
    assert!(trace["selections"][0].get("candidates").is_none());
    assert_eq!(response.headers()["x-smg-routed-worker-id"], worker.url());

    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    if !std::env::var("SMG_CACHE_TRACE_HEADER").is_ok_and(|v| v == "1") {
        assert!(response.headers().get("x-smg-cache-trace").is_none());
    }
}

async fn run_completion(
    pipeline: RequestPipeline,
    components: Arc<SharedComponents>,
    retry: &RetryConfig,
) -> Response {
    run_completion_of(pipeline, components, retry, completion_request(false)).await
}

async fn run_completion_of(
    pipeline: RequestPipeline,
    components: Arc<SharedComponents>,
    retry: &RetryConfig,
    request: Arc<CompletionRequest>,
) -> Response {
    pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            Some(retry),
        )
        .await
}

fn constrained_completion_request() -> Arc<CompletionRequest> {
    Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "prompt": "Hello world",
            "stream": false,
            "json_schema": "{\"type\":\"object\"}",
        }))
        .expect("constrained completion request"),
    )
}

fn calls_seen(ids: &Mutex<Vec<String>>) -> usize {
    ids.lock().unwrap_or_else(PoisonError::into_inner).len()
}

#[tokio::test]
async fn transient_start_failures_charge_the_breaker_once_per_request() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        fail_always: true,
        seen_request_ids: Arc::clone(&seen),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_breaker(&worker_registry, port, 2);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let response = run_completion(pipeline, components, &fast_retry_config(3)).await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        calls_seen(&seen),
        3,
        "an UNAVAILABLE start is replayed up to the retry limit"
    );
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "one failed request is one failure, under the threshold of two"
    );
}

#[tokio::test]
async fn an_internal_engine_error_is_not_replayed_on_its_worker() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        fail_internal: true,
        seen_request_ids: Arc::clone(&seen),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_breaker(&worker_registry, port, 2);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let response = run_completion(pipeline, components, &fast_retry_config(5)).await;

    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        calls_seen(&seen),
        1,
        "the answer is definitive for this payload"
    );
    assert!(!is_retryable_response(&response));
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn a_request_above_the_workers_receive_limit_is_answered_once_and_never_replayed() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        fail_receive_limit: true,
        seen_request_ids: Arc::clone(&seen),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_breaker(&worker_registry, port, 1);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let response = run_completion(pipeline, components, &fast_retry_config(5)).await;

    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "media_too_large"
    );
    assert_eq!(calls_seen(&seen), 1, "the answer is final for this request");
    assert!(!is_retryable_response(&response));
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "a healthy worker takes no sample"
    );
}

#[tokio::test]
async fn a_constraint_failure_is_answered_once_and_never_replayed() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        fail_constraint: true,
        seen_request_ids: Arc::clone(&seen),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_breaker(&worker_registry, port, 1);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let response = run_completion(pipeline, components, &fast_retry_config(5)).await;

    assert_eq!(response.status(), http::StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "constraint_failed"
    );
    assert_eq!(calls_seen(&seen), 1, "the answer is final for this request");
    assert!(!is_retryable_response(&response));
    assert_eq!(
        worker.circuit_breaker_state(),
        CircuitState::Closed,
        "a healthy worker takes no sample"
    );
}

#[tokio::test]
async fn an_engines_unattributed_report_on_a_constrained_request_keeps_its_shape() {
    let mut outcomes = Vec::new();
    for request in [completion_request(false), constrained_completion_request()] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let port = spawn_stub(GatedScheduler {
            fail_engine_report: true,
            seen_request_ids: Arc::clone(&seen),
            ..Default::default()
        })
        .await;

        let worker_registry = Arc::new(WorkerRegistry::new());
        let worker = register_worker_with_breaker(&worker_registry, port, 1);
        let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
        let components = components(worker_registry).await;

        let response =
            run_completion_of(pipeline, components, &fast_retry_config(2), request).await;
        outcomes.push((
            response.status(),
            error::extract_error_code_from_response(&response).to_string(),
            calls_seen(&seen),
            worker.circuit_breaker_state(),
        ));
    }

    let (plain, constrained) = (&outcomes[0], &outcomes[1]);
    assert_eq!(plain.0, http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_ne!(
        constrained.1, "constraint_failed",
        "no attribution, no constraint failure"
    );
    assert!(
        plain.2 >= 2,
        "the engine's error is replayed as before ({} calls)",
        plain.2
    );
    assert_eq!(
        constrained, plain,
        "a constraint changes nothing about the engine's own report"
    );
}

#[tokio::test]
async fn context_ineligible_worker_does_not_extend_the_retry_window() {
    let seen_small = Arc::new(Mutex::new(Vec::new()));
    let seen_large = Arc::new(Mutex::new(Vec::new()));
    let small_port = spawn_stub(GatedScheduler {
        seen_request_ids: Arc::clone(&seen_small),
        ..Default::default()
    })
    .await;
    let large_port = spawn_stub(GatedScheduler {
        fail_internal: true,
        seen_request_ids: Arc::clone(&seen_large),
        ..Default::default()
    })
    .await;
    let registry = Arc::new(WorkerRegistry::new());
    for (port, window) in [(small_port, 1), (large_port, 64)] {
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new(MODEL).with_context_length(window))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ))
            .expect("register context-bound worker");
    }
    let pipeline = completion_pipeline(&registry, Mode::Regular);
    let response =
        run_completion(pipeline, components(registry).await, &fast_retry_config(5)).await;
    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!is_retryable_response(&response));
    assert_eq!(calls_seen(&seen_small), 0);
    assert_eq!(calls_seen(&seen_large), 1);
}

#[tokio::test]
async fn an_internal_engine_error_moves_the_request_to_another_worker_once() {
    let seen_a = Arc::new(Mutex::new(Vec::new()));
    let seen_b = Arc::new(Mutex::new(Vec::new()));
    let port_a = spawn_stub(GatedScheduler {
        fail_internal: true,
        seen_request_ids: Arc::clone(&seen_a),
        ..Default::default()
    })
    .await;
    let port_b = spawn_stub(GatedScheduler {
        fail_internal: true,
        seen_request_ids: Arc::clone(&seen_b),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker_a = register_worker_with_breaker(&worker_registry, port_a, 5);
    let worker_b = register_worker_with_breaker(&worker_registry, port_b, 5);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let response = run_completion(pipeline, components, &fast_retry_config(5)).await;

    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(calls_seen(&seen_a), 1);
    assert_eq!(calls_seen(&seen_b), 1);
    assert!(!is_retryable_response(&response));
    assert_eq!(worker_a.circuit_breaker_state(), CircuitState::Closed);
    assert_eq!(worker_b.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn a_pool_of_open_breakers_ends_the_retry_window_at_once() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        fail_always: true,
        seen_request_ids: Arc::clone(&seen),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker_with_breaker(&worker_registry, port, 1);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(worker_registry).await;

    let response = run_completion(pipeline, components, &fast_retry_config(5)).await;

    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(calls_seen(&seen), 1, "the open breaker takes no attempt");
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "no_available_workers"
    );
    assert!(!is_retryable_response(&response));
}

#[test]
fn a_failed_first_connect_is_a_503_that_charges_the_worker_and_its_error_metric() {
    use smg_worker::{
        connection::engine::{EngineConnectError, EngineConnection, EngineConnector, ZmqLink},
        health::resilience::ResolvedResilience,
        test_support::{without_runtime_state, NoEngine, RefusedAddress},
    };
    use WorkerType::{Decode, Prefill, Regular};

    use crate::routers::grpc::backend_client::{BackendConnector, Fronting};

    #[derive(Debug)]
    struct StubFront;

    #[async_trait::async_trait]
    impl EngineConnector for StubFront {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::new(NoEngine))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct TimingOutConnector;

    #[async_trait::async_trait]
    impl EngineConnector for TimingOutConnector {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Err(EngineConnectError::failed("connect timed out"))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    enum Override {
        Default,
        Cap503,
        Retryable503,
        Retryable502,
        RetryableEmpty,
    }

    #[derive(Clone, Copy)]
    enum ConnectKind {
        Stock,
        Unobservable,
        FrontedDead,
        DialTimeout,
    }

    let rt = current_thread_runtime();
    for (mode, dead_type, role_label, live_side, kind, override_kind) in [
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::Stock,
            Override::Default,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::Unobservable,
            Override::Default,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::Stock,
            Override::Cap503,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::Stock,
            Override::Retryable503,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::Stock,
            Override::Retryable502,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::Stock,
            Override::RetryableEmpty,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::FrontedDead,
            Override::Retryable503,
        ),
        (
            Mode::Regular,
            Regular,
            "regular",
            None,
            ConnectKind::DialTimeout,
            Override::Retryable503,
        ),
        (
            Mode::PrefillDecode,
            Prefill,
            "prefill",
            Some(Decode),
            ConnectKind::Stock,
            Override::Default,
        ),
        (
            Mode::PrefillDecode,
            Prefill,
            "prefill",
            Some(Decode),
            ConnectKind::Stock,
            Override::Retryable503,
        ),
        (
            Mode::PrefillDecode,
            Decode,
            "decode",
            Some(Prefill),
            ConnectKind::Stock,
            Override::Default,
        ),
        (
            Mode::PrefillDecode,
            Decode,
            "decode",
            Some(Prefill),
            ConnectKind::Stock,
            Override::Retryable503,
        ),
    ] {
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            rt.block_on(async {
                let address = RefusedAddress::reserve();
                let registry = Arc::new(WorkerRegistry::new());
                let mut resilience = ResolvedResilience::default();
                match override_kind {
                    Override::Default => {}
                    Override::Cap503 => {
                        resilience.capacity_status_codes = [503].into_iter().collect();
                    }
                    Override::Retryable503 => {
                        resilience.retryable_status_codes = [503].into_iter().collect();
                    }
                    Override::Retryable502 => {
                        resilience.retryable_status_codes = [502].into_iter().collect();
                    }
                    Override::RetryableEmpty => {
                        resilience.retryable_status_codes.clear();
                    }
                }
                let mut builder =
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", address.port()))
                        .worker_type(dead_type)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .model(ModelCard::new(MODEL))
                        .resilience(resilience)
                        .circuit_breaker_config(CircuitBreakerConfig {
                            failure_threshold: 2,
                            success_threshold: 1,
                            timeout_duration: Duration::from_secs(60),
                            window_duration: Duration::from_secs(60),
                        })
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        });
                match kind {
                    ConnectKind::FrontedDead => {
                        builder = builder.engine_connector(Fronting::around(Arc::new(StubFront)));
                    }
                    ConnectKind::DialTimeout => {
                        builder = builder.engine_connector(Arc::new(TimingOutConnector));
                    }
                    ConnectKind::Stock | ConnectKind::Unobservable => {}
                }
                let inner: Arc<dyn Worker> = Arc::new(builder.build());
                let dead = if matches!(kind, ConnectKind::Unobservable) {
                    without_runtime_state(inner)
                } else {
                    inner
                };
                registry.register(Arc::clone(&dead)).expect("register");
                let live = match live_side {
                    Some(side) => {
                        let port = spawn_stub(GatedScheduler::default()).await;
                        Some(register_side_with_breaker(&registry, port, side, 2))
                    }
                    None => None,
                };
                let pipeline = completion_pipeline(&registry, mode);
                let components = components(registry).await;
                let retry = fast_retry_config(3);

                let response =
                    run_completion(pipeline.clone(), Arc::clone(&components), &retry).await;
                assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
                assert_eq!(
                    error::extract_error_code_from_response(&response),
                    "get_backend_client_failed"
                );
                assert_eq!(
                    error_reason_for_response(&response),
                    metrics_labels::REASON_ENGINE_UNAVAILABLE
                );
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("drain body");
                let body = String::from_utf8_lossy(&body);
                assert!(
                    !body.contains("127.0.0.1") && !body.contains(&address.port().to_string()),
                    "the answer names the worker's address: {body}"
                );
                assert_eq!(dead.circuit_breaker_state(), CircuitState::Closed);
                let expects_cooldown =
                    matches!(mode, Mode::Regular) && !matches!(kind, ConnectKind::Unobservable);
                assert_eq!(dead.is_available(), !expects_cooldown);

                let second =
                    run_completion(pipeline.clone(), Arc::clone(&components), &retry).await;
                assert_eq!(second.status(), http::StatusCode::SERVICE_UNAVAILABLE);
                assert_eq!(dead.circuit_breaker_state(), CircuitState::Open);
                if let Some(live) = live {
                    assert_eq!(live.circuit_breaker_state(), CircuitState::Closed);
                }

                let third = run_completion(pipeline, components, &retry).await;
                assert_eq!(
                    error::extract_error_code_from_response(&third),
                    "no_available_workers"
                );
            });
        });
        let rendered = recorder.handle().render();
        let errors: Vec<&str> = rendered
            .lines()
            .filter(|line| line.starts_with("smg_worker_errors_total{"))
            .collect();
        let [error] = errors[..] else {
            panic!("{dead_type:?}: expected one error series: {errors:?}");
        };
        for part in [
            format!(r#"worker_type="{role_label}""#),
            r#"connection_mode="grpc""#.to_string(),
            r#"error_type="backend_error""#.to_string(),
        ] {
            assert!(error.contains(&part), "{error}");
        }
        assert!(error.ends_with(" 2"), "{dead_type:?}: {error}");
    }
}

#[tokio::test]
async fn a_failed_connect_behind_the_build_is_a_503_charged_once_per_request() {
    use smg_worker::{
        connection::engine::{EngineConnectError, EngineConnection, EngineConnector, ZmqLink},
        test_support::RefusedAddress,
        worker::EngineDial,
    };
    use tokio::sync::Barrier;

    use crate::routers::grpc::backend_client::BackendConnector;

    #[derive(Debug)]
    struct CountingBackend(Arc<AtomicUsize>);

    #[async_trait::async_trait]
    impl EngineConnector for CountingBackend {
        async fn connect_grpc(
            &self,
            url: &str,
            rt: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            BackendConnector::shared().connect_grpc(url, rt).await
        }

        async fn connect_grpc_with(
            &self,
            url: &str,
            rt: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            BackendConnector::shared()
                .connect_grpc_with(url, rt, dial)
                .await
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, url: &str, timeout: Duration) -> Result<(), String> {
            BackendConnector::shared().dial_grpc(url, timeout).await
        }
    }

    let arrived = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let failing_port = spawn_stub(GatedScheduler {
        fail_always: true,
        call_barrier: Some((Arc::clone(&arrived), Arc::clone(&release))),
        ..Default::default()
    })
    .await;
    let address = RefusedAddress::reserve();
    let registry = Arc::new(WorkerRegistry::new());
    let failing = register_worker_with_breaker(&registry, failing_port, 1);
    let pipeline = completion_pipeline(&registry, Mode::Regular);
    let components = components(Arc::clone(&registry)).await;
    let retry = fast_retry_config(4);
    let dead_attempts = Arc::new(AtomicUsize::new(0));

    let (response, dead) = tokio::join!(
        run_completion(pipeline.clone(), Arc::clone(&components), &retry),
        async {
            tokio::time::timeout(CASE_CAP, arrived.wait())
                .await
                .expect("attempt 0 reaches the scheduler");
            let dead: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", address.port()))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new(MODEL))
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 2,
                        success_threshold: 1,
                        timeout_duration: Duration::from_secs(60),
                        window_duration: Duration::from_secs(60),
                    })
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .engine_connector(Arc::new(CountingBackend(Arc::clone(&dead_attempts))))
                    .build(),
            );
            registry.register(Arc::clone(&dead)).expect("register dead");
            tokio::time::timeout(CASE_CAP, release.wait())
                .await
                .expect("scheduler releases attempt 0");
            dead
        }
    );

    assert_eq!(failing.circuit_breaker_state(), CircuitState::Open);
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "get_backend_client_failed"
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let body = String::from_utf8_lossy(&body);
    assert!(
        !body.contains("127.0.0.1") && !body.contains(&address.port().to_string()),
        "the answer names the worker's address: {body}"
    );
    assert_eq!(
        dead_attempts.load(Ordering::SeqCst),
        3,
        "the dead worker must be attempted on all three retries behind the build"
    );
    assert_eq!(
        dead.circuit_breaker_state(),
        CircuitState::Closed,
        "multiple retry attempts of one request charge the dead worker once"
    );

    let second = run_completion(pipeline, components, &retry).await;
    assert_eq!(second.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(dead.circuit_breaker_state(), CircuitState::Open);
}

#[test]
fn a_connect_the_gateway_refuses_itself_is_no_failure_of_the_worker() {
    use smg_worker::{
        connection::engine::{EngineConnectError, EngineConnection, EngineConnector, ZmqLink},
        identity::error::WorkerError,
        test_support::NoEngine,
    };

    use crate::routers::grpc::backend_client::{
        tests::{connectorless_grpc_worker, FixedConnectErrorWorker},
        BackendConnector, Fronting,
    };

    #[derive(Debug)]
    struct TlsFront;

    #[async_trait::async_trait]
    impl EngineConnector for TlsFront {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::new(NoEngine))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }

        fn supports_tls(&self) -> bool {
            true
        }
    }

    let rt = current_thread_runtime();
    let port = rt.block_on(spawn_stub(GatedScheduler::default()));
    let cb = CircuitBreakerConfig {
        failure_threshold: 1,
        ..Default::default()
    };
    let no_hc = HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    };
    let base = |url: String, runtime| {
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(cb.clone())
            .health_config(no_hc.clone())
    };

    let cases: [(&str, Arc<dyn Worker>); 8] = [
        (
            "a key that no header takes",
            Arc::new(
                base(format!("grpc://127.0.0.1:{port}"), RuntimeType::TokenSpeed)
                    .api_key("made-up\nkey")
                    .build(),
            ),
        ),
        (
            "a TLS address and no TLS settings",
            Arc::new(base(format!("grpcs://127.0.0.1:{port}"), RuntimeType::TokenSpeed).build()),
        ),
        (
            "a TLS address behind a TLS-capable host front whose stock back has no TLS",
            Arc::new(
                base(format!("grpcs://127.0.0.1:{port}"), RuntimeType::TokenSpeed)
                    .engine_connector(Fronting::around(Arc::new(TlsFront)))
                    .build(),
            ),
        ),
        (
            "a schemeless gRPC origin",
            Arc::new(base("worker:8080".to_string(), RuntimeType::TokenSpeed).build()),
        ),
        (
            "an unsupported runtime",
            Arc::new(base(format!("grpc://127.0.0.1:{port}"), RuntimeType::Generic).build()),
        ),
        (
            "no engine connector",
            connectorless_grpc_worker(
                &format!("grpc://127.0.0.1:{port}"),
                MODEL,
                cb.clone(),
                no_hc.clone(),
            ),
        ),
        (
            "a custom worker returning InvalidConfiguration",
            Arc::new(FixedConnectErrorWorker {
                inner: Arc::new(
                    base(format!("grpc://127.0.0.1:{port}"), RuntimeType::TokenSpeed).build(),
                ),
                make_err: |_| WorkerError::InvalidConfiguration {
                    message: "bad worker setup".to_string(),
                },
            }),
        ),
        (
            "a custom worker returning OperationFailed",
            Arc::new(FixedConnectErrorWorker {
                inner: Arc::new(
                    base(format!("grpc://127.0.0.1:{port}"), RuntimeType::TokenSpeed).build(),
                ),
                make_err: |url| WorkerError::OperationFailed {
                    url: url.to_string(),
                    operation: "Connection".to_string(),
                    reason: "not a dial failure".to_string(),
                },
            }),
        ),
    ];
    for (refusal, worker) in cases {
        let recorder = PrometheusBuilder::new().build_recorder();
        metrics::with_local_recorder(&recorder, || {
            rt.block_on(async {
                let registry = Arc::new(WorkerRegistry::new());
                registry.register(Arc::clone(&worker)).expect("register");
                let pipeline = completion_pipeline(&registry, Mode::Regular);
                let components = components(registry).await;

                let response = run_completion(pipeline, components, &fast_retry_config(3)).await;

                assert_eq!(
                    (
                        response.status(),
                        error::extract_error_code_from_response(&response)
                    ),
                    (
                        http::StatusCode::INTERNAL_SERVER_ERROR,
                        "get_backend_client_failed"
                    ),
                    "{refusal}"
                );
                assert_eq!(
                    worker.circuit_breaker_state(),
                    CircuitState::Closed,
                    "{refusal}"
                );
                assert!(worker.is_available(), "{refusal}");
                assert_eq!(worker.stall_reason(), None, "{refusal}");
            });
        });
        let rendered = recorder.handle().render();
        assert!(
            !rendered.contains("smg_worker_errors_total{"),
            "{refusal}: refused connect must not count as a worker error:\n{rendered}"
        );
    }
}

#[tokio::test]
async fn a_failed_first_connect_takes_a_regular_grpc_worker_out_of_rotation() {
    use smg_worker::{
        connection::engine::{EngineConnectError, EngineConnection, EngineConnector, ZmqLink},
        runtime::StallReason,
        test_support::{NoEngine, RefusedAddress},
    };

    use crate::routers::grpc::{
        backend_client::{BackendConnector, Fronting},
        testing::{peer_ending, PeerEnd},
    };

    #[derive(Debug)]
    struct StubFront;

    #[async_trait::async_trait]
    impl EngineConnector for StubFront {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::new(NoEngine))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct TimingOutConnector;

    #[async_trait::async_trait]
    impl EngineConnector for TimingOutConnector {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Err(EngineConnectError::failed("connect timed out"))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    enum Case {
        StockRefusedAfterGoodPoll,
        DialTimeout,
        FrontedDies,
        FrontedResetsWithFailedPoll,
        FrontedGoawayWithFailedPoll,
    }

    for (label, case, cools_down) in [
        ("stock refused", Case::StockRefusedAfterGoodPoll, true),
        ("dial timeout", Case::DialTimeout, true),
        ("fronted dies", Case::FrontedDies, true),
        ("fronted resets", Case::FrontedResetsWithFailedPoll, false),
        ("fronted goaway", Case::FrontedGoawayWithFailedPoll, false),
    ] {
        let closed = RefusedAddress::reserve();
        let url = match case {
            Case::StockRefusedAfterGoodPoll | Case::DialTimeout => {
                format!("grpc://127.0.0.1:{}", closed.port())
            }
            Case::FrontedDies => peer_ending(PeerEnd::Dies).await,
            Case::FrontedResetsWithFailedPoll => peer_ending(PeerEnd::ResetsTheStream).await,
            Case::FrontedGoawayWithFailedPoll => peer_ending(PeerEnd::RefusesByGoaway).await,
        };
        let mut builder = BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 5,
                success_threshold: 1,
                timeout_duration: Duration::from_secs(60),
                window_duration: Duration::from_secs(60),
            })
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        match case {
            Case::DialTimeout => {
                builder = builder.engine_connector(Arc::new(TimingOutConnector));
            }
            Case::FrontedDies
            | Case::FrontedResetsWithFailedPoll
            | Case::FrontedGoawayWithFailedPoll => {
                builder = builder.engine_connector(Fronting::around(Arc::new(StubFront)));
            }
            Case::StockRefusedAfterGoodPoll => {}
        }
        let worker: Arc<dyn Worker> = Arc::new(builder.build());
        let state = worker.runtime_state().expect("basic worker runtime");
        match case {
            Case::StockRefusedAfterGoodPoll => state.note_load_record(),
            Case::FrontedResetsWithFailedPoll | Case::FrontedGoawayWithFailedPoll => {
                state.note_transport_failure();
            }
            Case::DialTimeout | Case::FrontedDies => {}
        }

        let registry = Arc::new(WorkerRegistry::new());
        registry.register(Arc::clone(&worker)).expect("register");
        let pipeline = completion_pipeline(&registry, Mode::Regular);
        let components = components(Arc::clone(&registry)).await;
        let retry = fast_retry_config(1);

        let first = run_completion(pipeline.clone(), Arc::clone(&components), &retry).await;
        assert_eq!(
            first.status(),
            http::StatusCode::SERVICE_UNAVAILABLE,
            "{label}"
        );
        assert_eq!(
            error::extract_error_code_from_response(&first),
            "get_backend_client_failed",
            "{label}"
        );
        assert_eq!(worker.is_available(), !cools_down, "{label}");
        assert_eq!(
            worker.stall_reason(),
            cools_down.then_some(StallReason::Unreachable),
            "{label}"
        );

        if matches!(case, Case::StockRefusedAfterGoodPoll) {
            let live_port = spawn_stub(GatedScheduler::default()).await;
            register_worker(&registry, live_port, WorkerType::Regular);
            let next = run_completion(pipeline, components, &retry).await;
            assert_eq!(next.status(), http::StatusCode::OK, "survivor serves next");
        }
    }
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; aborted before exit"
)]
async fn queued_requests_behind_a_failed_first_connect_cool_down_the_worker() {
    use smg_grpc_client::h2;
    use smg_worker::{
        connection::engine::{EngineConnectError, EngineConnection, EngineConnector, ZmqLink},
        identity::error::WorkerError,
        runtime::StallReason,
        test_support::NoEngine,
    };
    use tokio::sync::Notify;

    use crate::routers::grpc::{
        backend_client::{get_backend_client, BackendConnector, Fronting},
        common::stages::acquire_clients,
        context::WorkerSelection,
    };

    #[derive(Debug)]
    struct GatedFail {
        connects: AtomicUsize,
        entered: Arc<Notify>,
        release: Arc<Notify>,
    }

    #[async_trait::async_trait]
    impl EngineConnector for GatedFail {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            let n = self.connects.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                self.entered.notify_one();
                let _ = tokio::time::timeout(CASE_CAP, self.release.notified()).await;
            }
            Err(EngineConnectError::failed("connection refused"))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct StubFront;

    #[async_trait::async_trait]
    impl EngineConnector for StubFront {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::new(NoEngine))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let make_worker = |url: &str, connector: Arc<dyn EngineConnector>| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 5,
                    success_threshold: 1,
                    timeout_duration: Duration::from_secs(60),
                    window_duration: Duration::from_secs(60),
                })
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .engine_connector(connector)
                .build(),
        )
    };

    // Stock dial failure: leader dials directly (never starts cooldown) while the queued waiter
    // runs through `acquire_clients`; the waiter replays the failure without redialing and starts
    // cooldown.
    let stock_entered = Arc::new(Notify::new());
    let stock_release = Arc::new(Notify::new());
    let slow = Arc::new(GatedFail {
        connects: AtomicUsize::new(0),
        entered: Arc::clone(&stock_entered),
        release: Arc::clone(&stock_release),
    });
    let stock = make_worker(
        "grpc://127.0.0.1:1",
        Arc::clone(&slow) as Arc<dyn EngineConnector>,
    );
    let stock_sel = WorkerSelection::Single {
        worker: Arc::clone(&stock).into(),
    };
    let stock_leader = tokio::spawn({
        let w = Arc::clone(&stock);
        async move { w.engine_connection().await }
    });
    tokio::time::timeout(CASE_CAP, stock_entered.notified())
        .await
        .expect("stock leader enters dial");
    let mut stock_waiter = std::pin::pin!(acquire_clients(&stock_sel, MODEL, false));
    assert!(
        futures::poll!(stock_waiter.as_mut()).is_pending(),
        "stock waiter must queue on the worker's cell before release"
    );
    stock_release.notify_one();
    let leader_err = tokio::time::timeout(CASE_CAP, stock_leader)
        .await
        .expect("stock leader finishes")
        .expect("stock leader join")
        .err()
        .expect("stock dial must fail");
    assert!(
        matches!(leader_err, WorkerError::NetworkError { .. }),
        "{leader_err:?}"
    );
    let resp = tokio::time::timeout(CASE_CAP, stock_waiter)
        .await
        .expect("stock waiter finishes")
        .err()
        .expect("stock waiter must fail with 503");
    assert_eq!(resp.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&resp),
        "get_backend_client_failed"
    );
    assert_eq!(slow.connects.load(Ordering::SeqCst), 1);
    assert!(!stock.is_available());
    assert_eq!(stock.stall_reason(), Some(StallReason::Unreachable));

    // Fronted back health call drops connection while a second caller is queued on `Fronted::make`:
    // the listener keeps accepting to catch any redial, the leader calls `get_backend_client`
    // (no cooldown), and the queued waiter runs through `acquire_clients` and starts cooldown.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let url = format!("grpc://{}", listener.local_addr().expect("addr"));
    let accepts = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let accepts_task = Arc::clone(&accepts);
    let entered_task = Arc::clone(&entered);
    let release_task = Arc::clone(&release);
    let server = tokio::spawn(async move {
        loop {
            let Ok((socket, _)) = listener.accept().await else {
                break;
            };
            let n = accepts_task.fetch_add(1, Ordering::SeqCst) + 1;
            if n == 1 {
                let mut peer = h2::server::handshake(socket).await.expect("handshake");
                let call = peer.accept().await.expect("call").expect("stream");
                entered_task.notify_one();
                let _ = tokio::time::timeout(CASE_CAP, release_task.notified()).await;
                drop((call, peer));
            } else {
                drop(socket);
            }
        }
    });
    let fronted = make_worker(&url, Fronting::around(Arc::new(StubFront)));
    let fronted_sel = WorkerSelection::Single {
        worker: Arc::clone(&fronted).into(),
    };
    let leader = tokio::spawn({
        let w = Arc::clone(&fronted);
        async move { get_backend_client(w.as_ref()).await }
    });
    tokio::time::timeout(CASE_CAP, entered.notified())
        .await
        .expect("fronted leader reaches back health ask");
    let mut waiter = std::pin::pin!(acquire_clients(&fronted_sel, MODEL, false));
    assert!(
        futures::poll!(waiter.as_mut()).is_pending(),
        "fronted waiter must queue on Fronted::make before release"
    );
    release.notify_one();
    let e1 = tokio::time::timeout(CASE_CAP, leader)
        .await
        .expect("fronted leader finishes")
        .expect("fronted leader join")
        .err()
        .expect("peer dropped connection");
    assert!(
        matches!(e1, WorkerError::NetworkError { .. }),
        "leader behind fronted connection loss must get NetworkError: {e1:?}"
    );
    let w_resp = tokio::time::timeout(CASE_CAP, waiter)
        .await
        .expect("fronted waiter finishes")
        .err()
        .expect("queued waiter must fail with 503");
    assert_eq!(w_resp.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&w_resp),
        "get_backend_client_failed"
    );
    assert_eq!(accepts.load(Ordering::SeqCst), 1);
    assert!(!fronted.is_available());
    assert_eq!(fronted.stall_reason(), Some(StallReason::Unreachable));
    server.abort();
}

#[tokio::test]
async fn a_failed_prefill_answers_now_and_aborts_the_decode_room() {
    const DECODE_DELAY: Duration = Duration::from_secs(2);

    let prefill_port = spawn_stub(GatedScheduler {
        fail_always: true,
        ..Default::default()
    })
    .await;
    let aborted = Arc::new(Mutex::new(Vec::new()));
    let decode_request_ids = Arc::new(Mutex::new(Vec::new()));
    let decode_port = spawn_stub(GatedScheduler {
        answer_after: Some(DECODE_DELAY),
        aborted_request_ids: Arc::clone(&aborted),
        seen_request_ids: Arc::clone(&decode_request_ids),
        ..Default::default()
    })
    .await;

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
    register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
    let components = components(worker_registry).await;

    let started = Instant::now();
    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    let answered_in = started.elapsed();

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "prefill_worker_failed_to_start"
    );
    assert!(
        answered_in < DECODE_DELAY,
        "the prefill failure must not wait for the decode side, took {answered_in:?}"
    );

    let deadline = Instant::now() + DECODE_DELAY + Duration::from_secs(8);
    loop {
        if !aborted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the stranded decode room was never aborted"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let aborted = aborted.lock().unwrap_or_else(PoisonError::into_inner);
    let dispatched = decode_request_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    assert_eq!(
        aborted.as_slice(),
        dispatched.as_slice(),
        "the abort must name the decode side's own request id"
    );
}

#[derive(Debug, Default)]
struct CompletionSpy(Mutex<Vec<String>>);

impl RequestCompletionSink for CompletionSpy {
    fn request_completed(&self, worker: &dyn Worker) {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(worker.url().to_string());
    }
}

impl CompletionSpy {
    fn urls(&self) -> Vec<String> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    async fn wait_for(&self, expected: usize) -> Vec<String> {
        // Under the stub's 5 s gate: a completion that comes with the engine's tokens fails.
        let deadline = Instant::now() + Duration::from_secs(2);
        while self.urls().len() < expected {
            assert!(
                Instant::now() < deadline,
                "only {:?} completed in time, expected {expected}",
                self.urls()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        self.urls()
    }
}

fn install_spy(registry: &WorkerRegistry) -> Arc<CompletionSpy> {
    let spy = Arc::new(CompletionSpy::default());
    for worker in registry.get_all() {
        worker.set_completion_sink(Some(Arc::clone(&spy) as Arc<dyn RequestCompletionSink>));
    }
    spy
}

fn stalled_while(hold: &Arc<CompletionRequest>) -> GatedScheduler {
    GatedScheduler {
        probe: Some(Arc::downgrade(hold)),
        ..Default::default()
    }
}

async fn start_stream(pipeline: &RequestPipeline, components: Arc<SharedComponents>) -> Response {
    let started = Instant::now();
    let response = pipeline
        .execute_completion(
            completion_request(true),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "the streaming response must open before the engine's first token"
    );
    response
}

#[tokio::test]
async fn cancelled_grpc_stream_reports_the_completion_during_prefill() {
    let hold = completion_request(true);
    let port = spawn_stub(stalled_while(&hold)).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let spy = install_spy(&worker_registry);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(Arc::clone(&worker_registry)).await;

    let response = start_stream(&pipeline, components).await;
    assert_eq!(worker.load(), 1, "the dispatch holds the worker's load");
    assert!(
        spy.urls().is_empty(),
        "nothing completes while the client is connected"
    );

    drop(response);

    assert_eq!(spy.wait_for(1).await, [worker.url().to_string()]);
    assert_eq!(worker.load(), 0);
    drop(hold);
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test client reading the body; aborting it is the client's leaving"
)]
fn read_body(response: Response) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut body = response.into_body().into_data_stream();
        while body.next().await.is_some() {}
    })
}

async fn first_response_read(worker: &Arc<dyn Worker>) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while worker.output_silence().is_none() {
        assert!(
            Instant::now() < deadline,
            "the first response never reached the processor"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn wait_for_abort(scheduler: &GatedScheduler, deadline: Instant) -> Duration {
    let started = Instant::now();
    let request_id = scheduler
        .seen_request_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .first()
        .cloned()
        .expect("the stub saw the request");
    while !scheduler
        .aborted_request_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .contains(&request_id)
    {
        assert!(
            Instant::now() < deadline,
            "the stub never received the abort for {request_id} after the client left"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    started.elapsed()
}

#[tokio::test]
async fn a_client_that_leaves_a_stalled_stream_aborts_it_on_the_engine_at_once() {
    let scheduler = GatedScheduler {
        hold_after_first: true,
        ..Default::default()
    };
    let port = spawn_stub(scheduler.clone()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = components(Arc::clone(&worker_registry)).await;

    let response = start_stream(&pipeline, components).await;
    let client = read_body(response);
    first_response_read(&worker).await;
    assert!(
        scheduler
            .aborted_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "nothing is aborted while the client reads"
    );
    assert_eq!(worker.load(), 1);

    client.abort();

    let deadline = Instant::now() + Duration::from_secs(2);
    wait_for_abort(&scheduler, deadline).await;
    while worker.load() != 0 {
        assert!(
            Instant::now() < deadline,
            "the worker's load stayed at {} after the body was dropped",
            worker.load()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn a_client_that_leaves_a_stalled_pd_stream_aborts_the_decode_side_at_once() {
    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let decode_scheduler = GatedScheduler {
        hold_after_first: true,
        ..Default::default()
    };
    let decode_port = spawn_stub(decode_scheduler.clone()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let prefill = register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
    let decode = register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
    let components = components(Arc::clone(&worker_registry)).await;

    let response = start_stream(&pipeline, components).await;
    let client = read_body(response);
    first_response_read(&decode).await;
    assert!(
        decode_scheduler
            .aborted_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "nothing is aborted while the client reads"
    );

    client.abort();

    let deadline = Instant::now() + Duration::from_secs(2);
    wait_for_abort(&decode_scheduler, deadline).await;
    while prefill.load() != 0 || decode.load() != 0 {
        assert!(
            Instant::now() < deadline,
            "the sides' load stayed at {} and {} after the body was dropped",
            prefill.load(),
            decode.load()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn responses_context(
    worker_registry: &Arc<WorkerRegistry>,
    background_slots: usize,
) -> ResponsesContext {
    responses_context_over(
        Endpoint::Chat,
        Mode::Regular,
        worker_registry,
        background_slots,
    )
    .await
}

async fn responses_context_over(
    endpoint: Endpoint,
    mode: Mode,
    worker_registry: &Arc<WorkerRegistry>,
    background_slots: usize,
) -> ResponsesContext {
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    );
    responses_context_with_deps(endpoint, mode, &deps, background_slots).await
}

async fn responses_context_with_deps(
    endpoint: Endpoint,
    mode: Mode,
    deps: &PipelineDeps,
    background_slots: usize,
) -> ResponsesContext {
    let pipeline = RequestPipeline::build(endpoint, mode, deps)
        .unwrap_or_else(|| panic!("a {endpoint:?} pipeline in {mode:?} mode"));
    ResponsesContext::new(
        Arc::new(pipeline),
        components(Arc::clone(&deps.worker_registry)).await,
        Arc::new(MemoryResponseStorage::new()),
        Arc::new(MemoryConversationStorage::new()),
        Arc::new(MemoryConversationItemStorage::new()),
        Arc::new(
            McpOrchestrator::new(McpConfig::default())
                .await
                .expect("mcp orchestrator"),
        ),
        FormatRegistry::new(),
        None,
        Arc::new(BackgroundResponses::new(background_slots)),
    )
}

fn responses_request(background: bool) -> Arc<ResponsesRequest> {
    Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "input": "hi",
            "stream": true,
            "background": background,
        }))
        .expect("responses request"),
    )
}

fn anonymous() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("anonymous"))
}

async fn stored_status(ctx: &ResponsesContext, id: &str) -> serde_json::Value {
    ctx.response_storage
        .get_response(&ResponseId::from(id))
        .await
        .expect("the store answers")
        .map_or(serde_json::Value::Null, |stored| {
            stored.raw_response["status"].clone()
        })
}

async fn wait_for_load_released(worker: &Arc<dyn Worker>, deadline: Instant) {
    while worker.load() != 0 {
        assert!(
            Instant::now() < deadline,
            "the worker's load stayed at {} after the body was dropped",
            worker.load()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

async fn background_generation_completes_unaborted(
    ctx: &ResponsesContext,
    id: &str,
    scheduler: &GatedScheduler,
    worker: &Arc<dyn Worker>,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while stored_status(ctx, id).await != "completed" {
        assert!(
            Instant::now() < deadline,
            "the background response did not complete after its client left: {}",
            stored_status(ctx, id).await
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        scheduler
            .aborted_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "a background generation is not aborted when its client leaves"
    );
    wait_for_load_released(worker, deadline).await;
}

fn responses_profile(model: &str) -> ResponsesProfile {
    ResponsesProfile {
        provider: ProviderProfile::for_model(model),
        prompt_effort: None,
    }
}

#[tokio::test]
async fn a_client_that_leaves_a_stalled_responses_stream_aborts_it_on_the_engine_at_once() {
    let scheduler = GatedScheduler {
        hold_after_first: true,
        ..Default::default()
    };
    let port = spawn_stub(scheduler.clone()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let ctx = responses_context(&worker_registry, 0).await;

    let response = route_responses(
        &ctx,
        responses_request(false),
        None,
        anonymous(),
        MODEL.to_string(),
        responses_profile(MODEL),
    )
    .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    first_response_read(&worker).await;
    assert!(
        scheduler
            .aborted_request_ids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "nothing is aborted while the client reads"
    );
    assert_eq!(worker.load(), 1);

    drop(response);

    let deadline = Instant::now() + Duration::from_secs(2);
    wait_for_abort(&scheduler, deadline).await;
    wait_for_load_released(&worker, deadline).await;
}

#[tokio::test]
async fn a_client_that_leaves_a_background_responses_stream_leaves_its_generation_to_complete() {
    let generation_end = Arc::new(AtomicBool::new(false));
    let scheduler = GatedScheduler {
        frame_gap: Some(Duration::from_secs(1)),
        gate_after_first: Some(Arc::clone(&generation_end)),
        ..Default::default()
    };
    let port = spawn_stub(scheduler.clone()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let ctx = responses_context(&worker_registry, 1).await;
    let request = responses_request(true);
    let id = "resp_background_client_leaves";
    let slot = ctx.background.admit(id).expect("a background slot");
    store_record(
        &ctx.response_storage,
        &queued_response(id, &request),
        &request,
        None,
        None,
    )
    .await
    .expect("the queued record is stored");

    let response = route_responses_background_stream(
        &ctx,
        request,
        None,
        anonymous(),
        MODEL.to_string(),
        responses_profile(MODEL),
        BackgroundStream::new(slot),
    )
    .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    first_response_read(&worker).await;
    assert_ne!(
        stored_status(&ctx, id).await,
        "completed",
        "the client leaves before the generation ends"
    );

    drop(response);
    generation_end.store(true, Ordering::SeqCst);

    background_generation_completes_unaborted(&ctx, id, &scheduler, &worker).await;
}

#[tokio::test]
async fn cancelled_pd_stream_reports_the_prefill_and_decode_completions() {
    let hold = completion_request(true);
    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let decode_port = spawn_stub(stalled_while(&hold)).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let prefill = register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
    let decode = register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let spy = install_spy(&worker_registry);
    let pipeline = completion_pipeline(&worker_registry, Mode::PrefillDecode);
    let components = components(Arc::clone(&worker_registry)).await;

    let response = start_stream(&pipeline, components).await;
    assert_eq!(
        decode.load(),
        1,
        "the decode side holds its load until the stream ends"
    );

    drop(response);

    let mut urls = spy.wait_for(2).await;
    urls.sort();
    let mut expected = vec![prefill.url().to_string(), decode.url().to_string()];
    expected.sort();
    assert_eq!(urls, expected, "each side reports exactly once");
    assert_eq!(prefill.load(), 0);
    assert_eq!(decode.load(), 0);
    drop(hold);
}

#[tokio::test]
async fn cancelled_pd_stream_with_admitted_prefill_reports_and_frees_the_slot() {
    let hold = completion_request(true);
    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let decode_port = spawn_stub(stalled_while(&hold)).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let prefill = register_worker(&worker_registry, prefill_port, WorkerType::Prefill);
    let decode = register_worker(&worker_registry, decode_port, WorkerType::Decode);
    let spy = install_spy(&worker_registry);
    let admission = Arc::new(PrefillAdmission::new(1, 0, Duration::from_secs(1)));
    let pipeline = completion_pipeline_with_admission(
        &worker_registry,
        Mode::PrefillDecode,
        Some(Arc::clone(&admission)),
    );
    let components = components(Arc::clone(&worker_registry)).await;

    let response = start_stream(&pipeline, components).await;
    drop(response);

    let mut urls = spy.wait_for(2).await;
    urls.sort();
    let mut expected = vec![prefill.url().to_string(), decode.url().to_string()];
    expected.sort();
    assert_eq!(urls, expected, "each side reports exactly once");
    assert_eq!(
        prefill.load(),
        0,
        "the admitted prefill's reservation is released"
    );
    assert_eq!(decode.load(), 0);
    let admitted = tokio::time::timeout(
        Duration::from_millis(500),
        admission.admit(None, select_worker(&prefill)),
    )
    .await
    .expect("the freed slot must admit at once")
    .expect("admitted");
    drop(admitted);
    drop(hold);
}

const V41_RENDER_FIXTURES: &str = include_str!(
    "../../../../../../crates/tokenizer/tests/fixtures/deepseek_v41/render_fixtures.json"
);
const V41_ID_FIXTURES: &str = include_str!(
    "../../../../../../crates/tokenizer/tests/fixtures/deepseek_v41/render_ids_fixtures.json"
);
const V41_CORN_PNG: &[u8] = include_bytes!(
    "../../../../../../crates/multimodal/tests/fixtures/images/deepseek_v41_corn.png"
);
/// `<｜deepseek_image｜>` in the checkpoint's `config.json`.
const V41_IMAGE_TOKEN_ID: u32 = 129264;
/// The reference span for `deepseek_v41_corn.png` (450x308), recorded in
/// the multimodal crate's goldens.
const V41_CORN_TOKENS: usize = 189;

async fn deepseek_v41_model_dir() -> Option<PathBuf> {
    tokio::task::spawn_blocking(tokenizer_cache::ensure_deepseek_v41_cached)
        .await
        .expect("the download thread")
}

#[expect(
    clippy::print_stderr,
    reason = "test diagnostic: says why the parity test did not run"
)]
fn skip_no_tokenizer() {
    eprintln!(
        "skipping: no DeepSeek-V4.1 tokenizer (the hub is unreachable; set {})",
        tokenizer_cache::DEEPSEEK_V41_MODEL_DIR_ENV
    );
}

fn v41_fixture(name: &str) -> (serde_json::Value, Vec<u32>) {
    let render: serde_json::Value =
        serde_json::from_str(V41_RENDER_FIXTURES).expect("render fixtures");
    let ids: serde_json::Value = serde_json::from_str(V41_ID_FIXTURES).expect("id fixtures");
    let find = |doc: &serde_json::Value| {
        doc["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("fixture case {name}"))
            .clone()
    };
    let case = find(&render);
    let ids = find(&ids)["ids"]
        .as_array()
        .expect("ids")
        .iter()
        .map(|id| id.as_u64().expect("token id") as u32)
        .collect();
    (case, ids)
}

async fn v41_components(
    dir: &Path,
    worker_registry: Arc<WorkerRegistry>,
    with_multimodal: bool,
) -> Arc<SharedComponents> {
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tokenizer_path = dir.join("tokenizer.json");
    let tokenizer = Arc::new(
        HuggingFaceTokenizer::from_file(tokenizer_path.to_str().expect("utf-8 tokenizer path"))
            .expect("load the DeepSeek-V4.1 tokenizer"),
    ) as Arc<dyn Tokenizer>;
    let source = dir.to_string_lossy().into_owned();
    tokenizer_registry
        .load(
            "deepseek-v41",
            MODEL,
            &source,
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("register the DeepSeek-V4.1 tokenizer");
    shared_components(tokenizer_registry, worker_registry, with_multimodal)
}

type ChatRun = (
    http::StatusCode,
    bytes::Bytes,
    Vec<Vec<u32>>,
    Vec<PlaceholderRanges>,
);

async fn v41_run_chat(dir: &Path, request: serde_json::Value, with_multimodal: bool) -> ChatRun {
    v41_run_chat_on(dir, request, with_multimodal, &[]).await
}

async fn v41_run_chat_on(
    dir: &Path,
    request: serde_json::Value,
    with_multimodal: bool,
    worker_labels: &[(&str, &str)],
) -> ChatRun {
    let seen_ids = Arc::new(Mutex::new(Vec::new()));
    let seen_mm = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        seen_input_ids: Arc::clone(&seen_ids),
        seen_mm_placeholders: Arc::clone(&seen_mm),
        ..Default::default()
    })
    .await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker_with_labels(&worker_registry, port, WorkerType::Regular, worker_labels);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline");
    let components = v41_components(dir, worker_registry, with_multimodal).await;
    let request: Arc<ChatCompletionRequest> =
        Arc::new(serde_json::from_value(request).expect("chat request"));
    let provider = ProviderProfile::for_model(&request.model);
    let response = pipeline
        .execute_chat(
            request,
            None,
            None,
            MODEL.to_string(),
            provider,
            components,
            None,
            None,
            None,
        )
        .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let ids = seen_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    let mm = seen_mm
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone();
    (status, body, ids, mm)
}

/// The prompt ids the worker receives equal the reference encoder's ids
/// for a recorded multi-turn chat-mode case, and a `continue_final_message`
/// request keeps its trailing assistant message and renders it the
/// reference way (no EOS, no generation header) instead of as a prefix.
/// The thinking-mode case is the one recorded at the checkpoint's current
/// revision: the tokenizer directory here carries no encoder, so the
/// renderer writes that revision's effort budget.
#[tokio::test]
async fn deepseek_v41_prompt_ids_match_the_reference_through_the_pipeline() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };

    let (case, expected) = v41_fixture("hf_2");
    let (status, body, ids, _) = v41_run_chat(
        &dir,
        serde_json::json!({
            "model": MODEL,
            "messages": case["messages"],
            "chat_template_kwargs": {"thinking": false, "drop_thinking": true},
            "max_tokens": 1,
        }),
        false,
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(
        ids,
        vec![expected],
        "hf_2: prompt ids differ from the reference"
    );

    let (case, expected) = v41_fixture("continue_final_message_current");
    let (status, body, ids, _) = v41_run_chat(
        &dir,
        serde_json::json!({
            "model": MODEL,
            "messages": case["messages"],
            "continue_final_message": true,
            "chat_template_kwargs": {"thinking": true, "drop_thinking": true},
            "max_tokens": 1,
        }),
        false,
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(
        ids,
        vec![expected],
        "continue_final_message: prompt ids differ from the reference's no-EOS rendering"
    );
}

#[tokio::test]
async fn deepseek_v41_invalid_effort_is_a_bad_request() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };
    for effort in [
        serde_json::json!("turbo"),
        serde_json::json!(42),
        serde_json::json!("42"),
    ] {
        let (status, body, ids, _) = v41_run_chat(
            &dir,
            serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": effort,
                "max_tokens": 1,
            }),
            false,
        )
        .await;
        let body = String::from_utf8_lossy(&body);
        assert_eq!(status, http::StatusCode::BAD_REQUEST, "{effort}: {body}");
        assert!(
            body.contains("DeepSeek V4.1 reasoning_effort invalid"),
            "{effort}: {body}"
        );
        assert!(ids.is_empty(), "{effort}: nothing must reach the worker");
    }
}

#[tokio::test]
async fn deepseek_v41_compatibility_efforts_render_the_level_the_api_maps_them_to() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };
    let tokenizer = HuggingFaceTokenizer::from_file(
        dir.join("tokenizer.json")
            .to_str()
            .expect("utf-8 tokenizer path"),
    )
    .expect("load the DeepSeek-V4.1 tokenizer");
    let request = |effort: &str, in_kwargs: bool| {
        let mut body = serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
        });
        if in_kwargs {
            body["chat_template_kwargs"] = serde_json::json!({"reasoning_effort": effort});
        } else {
            body["reasoning_effort"] = serde_json::json!(effort);
        }
        body
    };
    for (effort, level) in [("medium", "high"), ("xhigh", "high"), ("minimal", "low")] {
        for in_kwargs in [false, true] {
            let (status, body, ids, _) =
                v41_run_chat(&dir, request(effort, in_kwargs), false).await;
            assert_eq!(
                status,
                http::StatusCode::OK,
                "{effort}: {}",
                String::from_utf8_lossy(&body)
            );
            let (_, _, level_ids, _) = v41_run_chat(&dir, request(level, in_kwargs), false).await;
            assert_eq!(ids, level_ids, "{effort} renders {level}'s prompt");
            let prompt = tokenizer.decode(&ids[0], false).expect("decode the prompt");
            assert!(
                prompt.contains("Reasoning Effort: ") && prompt.ends_with("<think>"),
                "{effort}: {prompt}"
            );
        }
    }
}

#[tokio::test]
async fn deepseek_v41_image_expands_to_the_reference_span() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };
    let data_url = format!("data:image/png;base64,{}", BASE64.encode(V41_CORN_PNG));
    let (status, body, ids, mm) = v41_run_chat(
        &dir,
        serde_json::json!({
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }],
            "chat_template_kwargs": {"thinking": false},
            "max_tokens": 1,
        }),
        true,
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&body)
    );
    assert_eq!(ids.len(), 1);
    let prompt = &ids[0];
    let count = prompt
        .iter()
        .filter(|&&id| id == V41_IMAGE_TOKEN_ID)
        .count();
    assert_eq!(count, V41_CORN_TOKENS, "image span length");
    let first = prompt
        .iter()
        .position(|&id| id == V41_IMAGE_TOKEN_ID)
        .expect("the image span is present");
    assert!(
        prompt[first..first + V41_CORN_TOKENS]
            .iter()
            .all(|&id| id == V41_IMAGE_TOKEN_ID),
        "the image span is contiguous"
    );
    assert_eq!(mm, vec![vec![(first as u32, V41_CORN_TOKENS as u32)]]);
}

#[test]
fn a_dispatch_the_engine_throttled_is_counted_as_a_rate_limit_error() {
    let worker_registry = Arc::new(WorkerRegistry::new());
    // The model is served: its errors are counted under its own id (an
    // unserved name is counted under `other`).
    register_worker(&worker_registry, 1, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let failure = Status::resource_exhausted("kv cache full")
        .to_http_error("engine_busy", "kv cache full".to_string());
    assert_eq!(failure.status(), http::StatusCode::TOO_MANY_REQUESTS);

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        pipeline.record_error(Some(metrics_labels::ENDPOINT_COMPLETIONS), MODEL, &failure);
    });
    let rendered = handle.render();
    let line = rendered
        .lines()
        .find(|line| {
            line.starts_with("smg_router_request_errors_total{")
                && line.contains(&format!("model=\"{MODEL}\""))
                && line.contains(&format!(
                    "endpoint=\"{}\"",
                    metrics_labels::ENDPOINT_COMPLETIONS
                ))
        })
        .unwrap_or_else(|| panic!("a router error is counted:\n{rendered}"));
    assert!(line.contains("error_type=\"rate_limit_error\""), "{line}");
    assert!(line.contains("reason=\"overloaded\""), "{line}");
    assert!(line.ends_with(" 1"), "{line}");
}

#[test]
fn a_router_error_carries_the_reason_behind_its_class() {
    use crate::{observability::metrics::test_support::render_with_recorder, routers::error};

    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, 1, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let failed =
        |status: Status| status.to_http_error("start_generation_failed", "failed".to_string());
    let rendered = render_with_recorder(|| {
        for failure in [
            failed(Status::unavailable("draining")),
            failed(Status::cancelled("stream reset")),
            failed(Status::cancelled("connection closed")),
            error::service_unavailable(
                placement::NO_AVAILABLE_WORKERS_CODE,
                "every worker is down",
            ),
        ] {
            pipeline.record_error(Some(metrics_labels::ENDPOINT_COMPLETIONS), MODEL, &failure);
        }
    });
    let samples: Vec<&str> = rendered
        .lines()
        .filter(|line| {
            line.starts_with("smg_router_request_errors_total{")
                && line.contains(&format!("model=\"{MODEL}\""))
        })
        .collect();
    let value = |error_type: &str, reason: &str| -> u64 {
        let line = samples
            .iter()
            .find(|line| {
                line.contains(&format!("error_type=\"{error_type}\""))
                    && line.contains(&format!("reason=\"{reason}\""))
            })
            .unwrap_or_else(|| panic!("a {error_type}/{reason} series:\n{rendered}"));
        line.rsplit(' ').next().unwrap().parse().unwrap()
    };
    assert_eq!(samples.len(), 3, "{rendered}");
    assert_eq!(value("backend_error", "engine_unavailable"), 1);
    assert_eq!(value("backend_error", "transport_disconnect"), 2);
    assert_eq!(value("unavailable", "no_available_workers"), 1);
}

#[tokio::test]
async fn deepseek_v41_image_to_a_language_model_only_worker_is_refused() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };
    let data_url = format!("data:image/png;base64,{}", BASE64.encode(V41_CORN_PNG));
    let (status, body, ids, mm) = v41_run_chat_on(
        &dir,
        serde_json::json!({
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]
            }],
            "chat_template_kwargs": {"thinking": false},
            "max_tokens": 1,
        }),
        true,
        LANGUAGE_MODEL_ONLY,
    )
    .await;
    let body = String::from_utf8_lossy(&body);
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("multimodal_not_supported"), "{body}");
    assert!(body.contains("language model only"), "{body}");
    assert!(ids.is_empty(), "nothing must reach the worker");
    assert!(mm.is_empty(), "nothing must be preprocessed");
}

#[tokio::test]
async fn deepseek_v41_image_follows_the_servicer_vision_verdict() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };
    let request = || {
        serde_json::json!({
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image_url", "image_url": {"url": format!(
                        "data:image/png;base64,{}", BASE64.encode(V41_CORN_PNG))}}
                ]
            }],
            "chat_template_kwargs": {"thinking": false},
            "max_tokens": 1,
        })
    };
    for (name, info) in [
        ("sglang", ModelInfo::Sglang(Box::default())),
        ("tokenspeed", ModelInfo::TokenSpeed(Box::default())),
    ] {
        let labels = labels_of(&info);
        let (status, body, ids, mm) =
            v41_run_chat_on(&dir, request(), true, &label_pairs(&labels)).await;
        assert_eq!(
            status,
            http::StatusCode::OK,
            "{name}: {}",
            String::from_utf8_lossy(&body)
        );
        assert_eq!(ids.len(), 1, "{name}: dispatched once");
        assert_eq!(
            mm.iter().map(Vec::len).sum::<usize>(),
            1,
            "{name}: the image span reached the worker"
        );
    }

    let labels = labels_of(&ModelInfo::Vllm(vllm_proto::GetModelInfoResponse {
        supports_vision: false,
        ..Default::default()
    }));
    let (status, body, ids, _) =
        v41_run_chat_on(&dir, request(), true, &label_pairs(&labels)).await;
    let body = String::from_utf8_lossy(&body);
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert!(body.contains("multimodal_not_supported"), "{body}");
    assert!(ids.is_empty(), "nothing must reach the worker");
}

fn regular_worker_error_line(rendered: &str) -> &str {
    rendered
        .lines()
        .find(|line| {
            line.starts_with("smg_worker_errors_total{")
                && line.contains("worker_type=\"regular\"")
                && line.contains("connection_mode=\"grpc\"")
        })
        .unwrap_or_else(|| panic!("a worker error is counted:\n{rendered}"))
}

#[test]
fn a_refusal_before_the_first_token_counts_against_the_worker_once_per_attempt() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let rt = current_thread_runtime();
        rt.block_on(async {
            let seen = Arc::new(Mutex::new(Vec::new()));
            let port = spawn_stub(GatedScheduler {
                fail_always: true,
                seen_request_ids: Arc::clone(&seen),
                ..Default::default()
            })
            .await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            let worker = register_worker_with_breaker(&worker_registry, port, 5);
            let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
            let components = components(worker_registry).await;

            let response = run_completion(pipeline, components, &fast_retry_config(3)).await;

            assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(calls_seen(&seen), 3, "three attempts on the one worker");
            assert_eq!(
                worker.circuit_breaker_state(),
                CircuitState::Closed,
                "one failed request is one breaker failure"
            );
        });
    });
    let rendered = handle.render();
    let line = regular_worker_error_line(&rendered);
    assert!(line.contains("error_type=\"backend_error\""), "{line}");
    assert!(line.ends_with(" 3"), "one sample per attempt: {line}");
}

#[test]
fn a_worker_stream_that_fails_mid_way_counts_against_the_worker_for_a_non_streamed_answer() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        let rt = current_thread_runtime();
        rt.block_on(async {
            let port = spawn_stub(GatedScheduler {
                fail_mid_stream: true,
                ..Default::default()
            })
            .await;
            let worker_registry = Arc::new(WorkerRegistry::new());
            register_worker(&worker_registry, port, WorkerType::Regular);
            let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
            let components = components(worker_registry).await;

            let response = run_completion(pipeline, components, &fast_retry_config(1)).await;

            assert_eq!(
                response.status(),
                http::StatusCode::INTERNAL_SERVER_ERROR,
                "the engine's error ends a non-streamed answer with a 500"
            );
        });
    });
    let rendered = handle.render();
    let line = regular_worker_error_line(&rendered);
    assert!(line.contains("error_type=\"engine_error\""), "{line}");
    assert!(line.ends_with(" 1"), "{line}");
}

#[tokio::test]
async fn a_404_from_the_preparation_stage_is_reported_once_and_marked() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ErrorCounter(Arc<AtomicUsize>);
    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for ErrorCounter {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if *event.metadata().level() == tracing::Level::ERROR {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    let errors = Arc::new(AtomicUsize::new(0));
    let _subscriber = test_subscriber(ErrorCounter(Arc::clone(&errors)));
    let worker_registry = Arc::new(WorkerRegistry::new());
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::new(TokenizerRegistry::new()))),
        tokenizer_registry: Arc::new(TokenizerRegistry::new()),
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    });

    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            "nobody-serves-this".to_string(),
            components,
            None,
            None,
            Some(&fast_retry_config(1)),
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::NOT_FOUND);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        placement::MODEL_NOT_FOUND_CODE
    );
    assert!(
        response.extensions().get::<ReportedRefusal>().is_some(),
        "the pipeline reported the 404, so the stage line and the access log keep quiet"
    );
    assert_eq!(
        errors.load(Ordering::Relaxed),
        0,
        "a model nobody serves is the client's mistake, not an error of the gateway"
    );
}

#[test]
fn a_refusal_for_a_drained_pool_is_counted_as_unavailable_not_as_a_backend_error() {
    let worker_registry = Arc::new(WorkerRegistry::new());
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let refusal = placement::no_available_workers("every worker is down");
    assert_eq!(refusal.status(), http::StatusCode::SERVICE_UNAVAILABLE);

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    metrics::with_local_recorder(&recorder, || {
        pipeline.record_error(Some(metrics_labels::ENDPOINT_COMPLETIONS), MODEL, &refusal);
    });
    let rendered = handle.render();
    let line = rendered
        .lines()
        .find(|line| {
            // The model label is bounded to the served models (an unregistered one reads "other"),
            // so the line is found by its router.
            line.starts_with("smg_router_request_errors_total{")
                && line.contains(&format!("router_type=\"{}\"", metrics_labels::ROUTER_GRPC))
        })
        .unwrap_or_else(|| panic!("a router error is counted:\n{rendered}"));
    assert!(line.contains("error_type=\"unavailable\""), "{line}");
    assert!(line.ends_with(" 1"), "{line}");
}

#[test]
fn a_preempted_request_is_counted_as_unavailable_overload_shed_on_regular_and_pd_pipelines() {
    use std::num::NonZeroU16;

    let refusal = placement::preempted(Some(NonZeroU16::MIN));
    assert_eq!(refusal.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert!(RequestPipeline::stage_refusal(&refusal));

    for (mode, backend_type) in [
        (Mode::Regular, metrics_labels::BACKEND_REGULAR),
        (Mode::PrefillDecode, metrics_labels::BACKEND_PD),
    ] {
        let worker_registry = Arc::new(WorkerRegistry::new());
        let pipeline = completion_pipeline(&worker_registry, mode);
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        metrics::with_local_recorder(&recorder, || {
            pipeline.record_error(Some(metrics_labels::ENDPOINT_COMPLETIONS), MODEL, &refusal);
        });
        let rendered = handle.render();
        let line = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_router_request_errors_total{")
                    && line.contains(&format!("router_type=\"{}\"", metrics_labels::ROUTER_GRPC))
            })
            .unwrap_or_else(|| panic!("a router error is counted:\n{rendered}"));
        assert!(
            line.contains(&format!("backend_type=\"{backend_type}\"")),
            "{line}"
        );
        assert!(line.contains("error_type=\"unavailable\""), "{line}");
        assert!(line.contains("reason=\"overload_shed\""), "{line}");
        assert!(line.ends_with(" 1"), "{line}");
    }
}

#[tokio::test]
async fn a_streamed_request_to_a_silent_worker_ends_at_the_request_timeout_and_is_aborted() {
    let (pipeline, worker, scheduler, components) =
        silent_worker_pipeline(SilentShape::Stream, REQUEST_TIMEOUT).await;
    let started = Instant::now();
    let response = pipeline
        .execute_completion(
            completion(true),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let body = tokio::time::timeout(
        CASE_CAP,
        axum::body::to_bytes(response.into_body(), usize::MAX),
    )
    .await
    .expect("the request timeout ends the body: without it the gateway waits on the silent worker as long as the client does")
    .expect("drain body");
    let elapsed = started.elapsed();
    let body = String::from_utf8_lossy(&body);
    assert!(
        elapsed >= REQUEST_TIMEOUT && elapsed < CASE_CAP,
        "ended after {elapsed:?}: {body}"
    );
    assert!(body.contains("\"type\":\"stream_error\""), "{body}");
    assert!(
        body.contains("\"code\":\"call_upstream_timeout\""),
        "the event names the timeout as the 504 does: {body}"
    );
    assert!(body.contains("request timed out after 300ms"), "{body}");
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    assert_aborted_and_released(&scheduler, &worker).await;
}

#[tokio::test]
async fn a_non_streamed_request_to_a_silent_worker_is_the_504_at_the_request_timeout() {
    let (pipeline, worker, scheduler, components) =
        silent_worker_pipeline(SilentShape::Stream, REQUEST_TIMEOUT).await;
    let started = Instant::now();
    let response = tokio::time::timeout(
        CASE_CAP,
        pipeline.execute_completion(
            completion(false),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        ),
    )
    .await
    .expect("the request timeout answers: without it the gateway waits on the silent worker as long as the client does");
    let elapsed = started.elapsed();
    assert_timeout_response(response, elapsed).await;
    assert_aborted_and_released(&scheduler, &worker).await;
}

#[tokio::test]
async fn a_non_streamed_request_cut_at_the_request_timeout_counts_against_the_workers_breaker() {
    let (single, worker, _scheduler, single_components) =
        silent_worker_pipeline(SilentShape::Stream, REQUEST_TIMEOUT).await;

    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let decode_port = spawn_stub(GatedScheduler {
        frame_gap: Some(Duration::from_secs(3600)),
        ..Default::default()
    })
    .await;
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, prefill_port, WorkerType::Prefill);
    let decode = register_worker(&registry, decode_port, WorkerType::Decode);
    let deps = PipelineDeps::new(
        registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(REQUEST_TIMEOUT);
    let pair = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("completion pipeline");
    let pair_components = components(Arc::clone(&registry)).await;

    let mut failures = Vec::new();
    for (pipeline, components, cut) in [
        (single, single_components, worker),
        (pair, pair_components, decode),
    ] {
        let response = tokio::time::timeout(
            CASE_CAP,
            pipeline.execute_completion(
                completion(false),
                None,
                MODEL.to_string(),
                components,
                None,
                None,
                None,
            ),
        )
        .await
        .expect("the request timeout answers");
        assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
        let cut = cut
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("a basic worker");
        failures.push(cut.circuit_breaker.load().total_failures());
    }
    assert_eq!(
        failures,
        [1, 1],
        "the single worker, then the pair's decode worker"
    );
}

#[tokio::test]
async fn a_call_the_worker_never_answers_is_the_504_at_the_request_timeout() {
    let (pipeline, worker, _scheduler, components) =
        silent_worker_pipeline(SilentShape::Call, REQUEST_TIMEOUT).await;
    let started = Instant::now();
    let response = tokio::time::timeout(
        CASE_CAP,
        pipeline.execute_completion(
            completion(false),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        ),
    )
    .await
    .expect("the request timeout answers: without it the gateway waits on the call as long as the client does");
    let elapsed = started.elapsed();
    assert_timeout_response(response, elapsed).await;
    assert_eq!(worker.load(), 0, "the slot goes with the answer");
}

#[tokio::test]
async fn streamed_requests_one_after_another_to_a_silent_worker_open_its_breaker() {
    let (pipeline, worker, _scheduler, components) =
        silent_worker_pipeline(SilentShape::Stream, REQUEST_TIMEOUT).await;
    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
        let response = pipeline
            .execute_completion(
                completion(true),
                None,
                MODEL.to_string(),
                Arc::clone(&components),
                None,
                None,
                None,
            )
            .await;
        tokio::time::timeout(
            CASE_CAP,
            axum::body::to_bytes(response.into_body(), usize::MAX),
        )
        .await
        .expect("the request timeout ends the body")
        .expect("drain body");
    }
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn a_request_that_completes_before_the_request_timeout_is_unchanged() {
    let scheduler = GatedScheduler::default();
    let aborted = Arc::clone(&scheduler.aborted_request_ids);
    let port = spawn_stub(scheduler).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(Duration::from_secs(30));
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
        .expect("completion pipeline");
    let components = components(Arc::clone(&worker_registry)).await;
    for stream in [true, false] {
        let response = pipeline
            .execute_completion(
                completion(stream),
                None,
                MODEL.to_string(),
                Arc::clone(&components),
                None,
                None,
                None,
            )
            .await;
        assert_eq!(response.status(), http::StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("drain body");
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
        assert!(!body.contains("timed out"), "{body}");
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        aborted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty(),
        "a completed request sends no abort"
    );
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn a_responses_stream_to_a_silent_worker_names_the_request_timeout() {
    let port = spawn_stub(GatedScheduler {
        frame_gap: Some(Duration::from_secs(3600)),
        ..Default::default()
    })
    .await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(REQUEST_TIMEOUT);
    let ctx = responses_context_with_deps(Endpoint::Chat, Mode::Regular, &deps, 0).await;
    let recorder = PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let response = route_responses(
        &ctx,
        responses_request(false),
        None,
        anonymous(),
        MODEL.to_string(),
        responses_profile(MODEL),
    )
    .await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let body = tokio::time::timeout(
        CASE_CAP,
        axum::body::to_bytes(response.into_body(), usize::MAX),
    )
    .await
    .expect("the request timeout ends the body")
    .expect("drain body");
    let body = String::from_utf8_lossy(&body);
    assert!(
        body.contains("\"code\":\"call_upstream_timeout\""),
        "the event names the timeout as the 504 does: {body}"
    );
    let rendered = recorder.handle().render();
    let errors: Vec<_> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(errors.len(), 1, "{rendered}");
    assert!(
        errors[0].contains(r#"endpoint="responses""#) && errors[0].ends_with(" 1"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_refused_dial_is_answered_without_the_workers_address() {
    use smg_worker::test_support::RefusedAddress;
    use tokio::sync::oneshot;

    use crate::routers::grpc::test_engine::serve_until;

    // The worker comes up on a port that stays taken after it: the port
    // refuses again once the worker's listener is gone.
    let address = RefusedAddress::reserve();
    let router =
        Server::builder().add_service(TokenSpeedSchedulerServer::new(GatedScheduler::default()));
    let (stop, stopped) = oneshot::channel();
    let server = serve_until(router, address.listen(), stopped);
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, address.port(), WorkerType::Regular);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
        .expect("completion pipeline");
    let components = components(Arc::clone(&worker_registry)).await;
    let request = || {
        pipeline.execute_completion(
            completion(false),
            None,
            MODEL.to_string(),
            Arc::clone(&components),
            None,
            None,
            None,
        )
    };

    assert_eq!(request().await.status(), http::StatusCode::OK);
    // The worker's task ends only after the gateway has answered the ping behind the GOAWAY, so the
    // gateway has read the GOAWAY when the next request starts and that request dials.
    stop.send(())
        .expect("the worker serves until it is stopped");
    tokio::time::timeout(CASE_CAP, server)
        .await
        .expect("the worker closes its connection")
        .expect("the worker's task ends");

    let response = request().await;
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("a JSON body");
    assert_eq!(error["error"]["code"], "start_generation_failed", "{error}");
    let message = error["error"]["message"].as_str().expect("a message");
    assert!(
        message.starts_with("Failed to start generation: "),
        "{message}"
    );
    assert!(
        message.contains("refused"),
        "the answer says how the dial failed: {message}"
    );
    assert!(
        !message.contains("127.0.0.1") && !message.contains(&address.port().to_string()),
        "the answer names the worker's address: {message}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_stopped_test_worker_ends_once_its_port_refuses() {
    use std::os::fd::AsFd;

    use smg_worker::test_support::RefusedAddress;
    use tokio::sync::oneshot;

    use crate::routers::grpc::test_engine::serve_until;

    let address = RefusedAddress::reserve();
    let listener = address.listen();
    let copy = listener
        .as_fd()
        .try_clone_to_owned()
        .expect("a copy of the listening socket");
    let router =
        Server::builder().add_service(TokenSpeedSchedulerServer::new(GatedScheduler::default()));
    let (stop, stopped) = oneshot::channel();
    let server = serve_until(router, listener, stopped);
    stop.send(())
        .expect("the worker serves until it is stopped");

    // The copy closes a moment behind the stop; the dial is made the instant
    // the worker's task has ended.
    let closes = async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(copy);
    };
    let dials = async move {
        tokio::time::timeout(CASE_CAP, server)
            .await
            .expect("the worker's task ends")
            .expect("the worker's task");
        tokio::net::TcpStream::connect(("127.0.0.1", address.port())).await
    };
    let (dial, ()) = tokio::join!(dials, closes);
    let refused = dial.expect_err("the port took a dial behind the end of the worker's task");
    assert_eq!(
        refused.kind(),
        std::io::ErrorKind::ConnectionRefused,
        "the port refuses the dial: {refused}"
    );
}

const REQUEST_TIMEOUT: Duration = Duration::from_millis(300);
const CASE_CAP: Duration = Duration::from_secs(10);

#[derive(Clone, Copy)]
enum SilentShape {
    Stream,
    Call,
}

async fn silent_worker_pipeline(
    shape: SilentShape,
    request_timeout: Duration,
) -> (
    RequestPipeline,
    Arc<dyn Worker>,
    GatedScheduler,
    Arc<SharedComponents>,
) {
    let silence = Duration::from_secs(3600);
    let scheduler = match shape {
        SilentShape::Stream => GatedScheduler {
            frame_gap: Some(silence),
            ..Default::default()
        },
        SilentShape::Call => GatedScheduler {
            answer_after: Some(silence),
            ..Default::default()
        },
    };
    let port = spawn_stub(scheduler.clone()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&worker_registry, port, WorkerType::Regular);
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("random"),
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(request_timeout);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
        .expect("completion pipeline");
    let components = components(Arc::clone(&worker_registry)).await;
    (pipeline, worker, scheduler, components)
}

fn completion(stream: bool) -> Arc<CompletionRequest> {
    Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "prompt": "Hello world",
            "max_tokens": 8,
            "stream": stream,
        }))
        .expect("completion request"),
    )
}

async fn assert_timeout_response(response: Response, elapsed: Duration) {
    assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
    assert!(
        elapsed >= REQUEST_TIMEOUT && elapsed < CASE_CAP,
        "answered after {elapsed:?}"
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let error: serde_json::Value = serde_json::from_slice(&body).expect("a JSON body");
    assert_eq!(error["error"]["code"], "call_upstream_timeout", "{error}");
    assert_eq!(error["error"]["type"], "server_error", "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("request timed out after 300ms")),
        "{error}"
    );
}

async fn assert_aborted_and_released(scheduler: &GatedScheduler, worker: &Arc<dyn Worker>) {
    let request_id = scheduler
        .seen_request_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .first()
        .cloned()
        .expect("the stub saw the request");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !scheduler
        .aborted_request_ids
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .contains(&request_id)
    {
        assert!(
            Instant::now() < deadline,
            "the stub never received the abort for {request_id}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    while worker.load() != 0 {
        assert!(
            Instant::now() < deadline,
            "the worker's load never returned to zero"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn deepseek_v41_media_refused_as_sent_answers_the_media_stages_code() {
    let Some(dir) = deepseek_v41_model_dir().await else {
        skip_no_tokenizer();
        return;
    };
    let corn = format!("data:image/png;base64,{}", BASE64.encode(V41_CORN_PNG));
    let cases = [
        (
            "not base64",
            serde_json::json!({"url": "data:image/png;base64,!!!"}),
            "base64 decode error",
        ),
        (
            "no comma",
            serde_json::json!({"url": "data:image/png;base64"}),
            "missing comma in data url",
        ),
        (
            "not the base64 form",
            serde_json::json!({"url": "data:image/svg+xml,<svg/>"}),
            "only base64 encoded data URLs are supported",
        ),
        (
            "not an image",
            serde_json::json!({"url": "data:application/pdf;base64,JVBERi0xLjQK"}),
            "image decode error",
        ),
        (
            "not a URL",
            serde_json::json!({"url": "not a url"}),
            "invalid media URL",
        ),
        (
            "a loopback host",
            serde_json::json!({"url": "http://127.0.0.1:9/x.png"}),
            "loopback",
        ),
        (
            "a cap out of range",
            serde_json::json!({"url": corn, "max_long_side_pixel": 0}),
            "max_long_side_pixel",
        ),
    ];
    for (name, image_url, words) in cases {
        let (status, body, ids, _) = v41_run_chat(
            &dir,
            serde_json::json!({
                "model": MODEL,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this picture?"},
                        {"type": "image_url", "image_url": image_url}
                    ]
                }],
                "chat_template_kwargs": {"thinking": false},
                "max_tokens": 1,
            }),
            true,
        )
        .await;
        let body: serde_json::Value = serde_json::from_slice(&body).expect("a JSON envelope");
        assert_eq!(status, http::StatusCode::BAD_REQUEST, "{name}: {body}");
        assert_eq!(
            body["error"]["code"], "invalid_multimodal_request",
            "{name}: {body}"
        );
        assert_eq!(
            body["error"]["type"], "invalid_request_error",
            "{name}: {body}"
        );
        let message = body["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains(words), "{name}: {body}");
        assert!(ids.is_empty(), "{name}: nothing reaches the worker");
    }
}

#[tokio::test]
async fn a_request_of_another_runtime_is_refused_by_the_dispatch_by_name() {
    use smg_grpc_client::{mlx_proto, sglang_proto, trtllm_proto};

    use crate::routers::grpc::{client::GrpcClient, proto_wrapper::ProtoGenerateRequest};

    type Make = fn() -> ProtoGenerateRequest;

    let scheduler = GatedScheduler::default();
    let calls = Arc::clone(&scheduler.calls);
    let port = spawn_stub(scheduler).await;
    let url = format!("http://127.0.0.1:{port}");
    let requests: [(&str, Make); 5] = [
        ("sglang", || {
            ProtoGenerateRequest::Sglang(Box::<sglang_proto::GenerateRequest>::default())
        }),
        ("vllm", || {
            ProtoGenerateRequest::Vllm(Box::<vllm_proto::GenerateRequest>::default())
        }),
        ("trtllm", || {
            ProtoGenerateRequest::Trtllm(Box::<trtllm_proto::GenerateRequest>::default())
        }),
        ("mlx", || {
            ProtoGenerateRequest::Mlx(Box::<mlx_proto::GenerateRequest>::default())
        }),
        ("tokenspeed", || {
            ProtoGenerateRequest::TokenSpeed(Box::<ts::GenerateRequest>::default())
        }),
    ];
    for (of, request) in requests {
        for (to, _) in requests.iter().filter(|(to, _)| *to != of) {
            let mut client = GrpcClient::connect(&url, to)
                .await
                .expect("the stub's listener connects");
            let Err(status) = client.generate(request()).await else {
                panic!("a {of} request was dispatched to a {to} worker");
            };
            assert_eq!(status.code(), tonic::Code::Unimplemented, "{of} to {to}");
            assert_eq!(
                status.message(),
                format!("a {of} request cannot be sent to a {to} worker")
            );
            assert_eq!(
                status.http_status(),
                http::StatusCode::NOT_IMPLEMENTED,
                "{of} to {to}"
            );
        }
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "nothing reaches the worker"
    );
}

#[tokio::test]
#[cfg(target_os = "linux")]
async fn a_refused_request_leaves_no_shared_memory_segment_behind() {
    use crate::routers::grpc::{
        client::GrpcClient,
        proto_wrapper::{write_tokenspeed_shm_with, ProtoGenerateRequest},
    };

    let port = spawn_stub(GatedScheduler::default()).await;
    let url = format!("http://127.0.0.1:{port}");
    let segment = || {
        write_tokenspeed_shm_with(4, |bytes| {
            bytes.copy_from_slice(&[1, 2, 3, 4]);
            Ok(())
        })
        .expect("a segment is written")
    };
    let (in_vllm, in_tokenspeed) = (segment(), segment());
    let names = [in_vllm.name.clone(), in_tokenspeed.name.clone()];
    let on_file = |name: &String| Path::new("/dev/shm").join(name).exists();
    assert!(
        names.iter().all(on_file),
        "the segments are on file before the dispatch"
    );
    let refused = [
        (
            "tokenspeed",
            ProtoGenerateRequest::Vllm(Box::new(vllm_proto::GenerateRequest {
                mm_inputs: Some(vllm_proto::MultimodalInputs {
                    pixel_values: Some(vllm_proto::TensorData {
                        payload: Some(vllm_proto::tensor_data::Payload::Shm(in_vllm)),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        ),
        (
            "sglang",
            ProtoGenerateRequest::TokenSpeed(Box::new(ts::GenerateRequest {
                mm_inputs: Some(ts::MultimodalInputs {
                    items: vec![ts::MultimodalItem {
                        encoder_input: Some(ts::TensorData {
                            payload: Some(ts::tensor_data::Payload::Shm(in_tokenspeed)),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }],
                }),
                ..Default::default()
            })),
        ),
    ];
    for (runtime, request) in refused {
        let mut client = GrpcClient::connect(&url, runtime)
            .await
            .expect("the stub's listener connects");
        assert!(client.generate(request).await.is_err(), "{runtime}");
    }
    assert!(
        !names.iter().any(on_file),
        "the refused requests' segments are unlinked"
    );
}

#[tokio::test]
#[cfg(target_os = "linux")]
async fn vllm_grpc_pd_fanout_deregistered_decode_retains_shm_for_retry_and_unlinks_on_abandon() {
    use axum::http::StatusCode;
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_grpc_client::vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer};
    use smg_worker::identity::basic::NIXL_CONNECTOR;

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{
                collect_vllm_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with, ProtoGenerateRequest,
            },
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    };

    const MODEL: &str = "seq-pd-shm-deregister-model";
    type GenStream =
        Pin<Box<dyn Stream<Item = Result<vllm_proto::GenerateResponse, Status>> + Send>>;
    type TokStream = Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;
    type KvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;

    #[derive(Clone)]
    struct ShmVllmStub {
        hits: Arc<AtomicUsize>,
        consume_shm: bool,
        shm_bytes_read: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    impl ShmVllmStub {
        fn new(consume_shm: bool) -> Self {
            Self {
                hits: Arc::new(AtomicUsize::new(0)),
                consume_shm,
                shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    #[tonic::async_trait]
    impl VllmEngine for ShmVllmStub {
        type GenerateStream = GenStream;
        type GetTokenizerStream = TokStream;
        type SubscribeKvEventsStream = KvStream;

        async fn generate(
            &self,
            request: TonicRequest<vllm_proto::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            let inner = request.into_inner();
            let n = inner.sampling_params.as_ref().map_or(1, |p| p.n.max(1));
            if self.consume_shm {
                for handle in collect_vllm_generate_request_shm_handles(&inner) {
                    let path = Path::new("/dev/shm").join(&handle.name);
                    let bytes = std::fs::read(&path).expect("retry must preserve /dev/shm segment");
                    std::fs::remove_file(&path).expect("worker unlinks consumed /dev/shm segment");
                    self.shm_bytes_read
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(bytes);
                }
            }
            let items: Vec<_> = (0..n)
                .map(|index| {
                    Ok(vllm_proto::GenerateResponse {
                        response: Some(vllm_proto::generate_response::Response::Complete(
                            vllm_proto::GenerateComplete {
                                output_ids: vec![42 + index],
                                finish_reason: "stop".to_owned(),
                                prompt_tokens: 2,
                                completion_tokens: 1,
                                index,
                                ..Default::default()
                            },
                        )),
                    })
                })
                .collect();
            Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))))
        }

        async fn abort(
            &self,
            _: TonicRequest<vllm_proto::AbortRequest>,
        ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::AbortResponse::default()))
        }

        async fn embed(
            &self,
            _: TonicRequest<vllm_proto::EmbedRequest>,
        ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn health_check(
            &self,
            _: TonicRequest<vllm_proto::HealthCheckRequest>,
        ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<vllm_proto::GetModelInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<vllm_proto::GetServerInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<vllm_proto::GetLoadsRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    struct ShmAndDeregisterBuildStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
        registry: Arc<WorkerRegistry>,
        deregister_url: String,
        replacement: Mutex<Option<Arc<dyn Worker>>>,
    }

    #[async_trait::async_trait]
    impl BuildStage for ShmAndDeregisterBuildStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                if let ProtoGenerateRequest::Vllm(vllm_req) = req {
                    vllm_req.mm_inputs = Some(vllm_proto::MultimodalInputs {
                        pixel_values: Some(vllm_proto::TensorData {
                            payload: Some(vllm_proto::tensor_data::Payload::Shm(
                                self.handle.clone(),
                            )),
                            ..Default::default()
                        }),
                        ..Default::default()
                    });
                }
            }
            assert!(self.registry.remove_by_url(&self.deregister_url).is_some());
            if let Some(live) = self
                .replacement
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            {
                self.registry.register(live);
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    if !mm_shm_dev_writable() {
        return;
    }

    let make_worker = |port: u16, role: WorkerType, connector: Option<&str>| -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(role)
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
        if let Some(c) = connector {
            b = b.kv_connector(c);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    for (label, max_retries, add_live_decode) in [
        ("single attempt abandon unlinks shm", 1_u32, false),
        ("exhausted retry abandon unlinks shm", 2_u32, false),
        ("retry onto live decode preserves shm", 2_u32, true),
    ] {
        let prefill_stub = ShmVllmStub::new(false);
        let d1_stub = ShmVllmStub::new(false);
        let d2_stub = ShmVllmStub::new(true);
        let prefill_port = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(prefill_stub.clone())),
        )
        .await
        .0
        .port();
        let d1_port = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(d1_stub.clone())),
        )
        .await
        .0
        .port();
        let d2_port = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(d2_stub.clone())),
        )
        .await
        .0
        .port();

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = make_worker(prefill_port, WorkerType::Prefill, Some(NIXL_CONNECTOR));
        let d1 = make_worker(d1_port, WorkerType::Decode, None);
        let d2 = add_live_decode.then(|| make_worker(d2_port, WorkerType::Decode, None));
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&d1));

        let handle = write_tokenspeed_shm_with(4, |bytes| {
            bytes.copy_from_slice(&[1, 2, 3, 4]);
            Ok(())
        })
        .expect("stage /dev/shm segment");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));
        assert!(shm_path.exists(), "{label}: segment staged");

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
            Box::new(ShmAndDeregisterBuildStage {
                inner,
                handle,
                registry: Arc::clone(&registry),
                deregister_url: d1.url().to_owned(),
                replacement: Mutex::new(d2.clone()),
            })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "prompt": "hello world",
                "max_tokens": 8,
                "n": 2,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(prefill_stub.hits.load(Ordering::SeqCst), 0, "{label}");
        assert_eq!(d1_stub.hits.load(Ordering::SeqCst), 0, "{label}");
        if add_live_decode {
            assert_eq!(response.status(), StatusCode::OK, "{label}");
            assert_eq!(d2_stub.hits.load(Ordering::SeqCst), 1, "{label}");
            assert_eq!(
                *d2_stub
                    .shm_bytes_read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
                vec![vec![1, 2, 3, 4]],
                "{label}: live decode must read intact /dev/shm payload"
            );
            assert!(!shm_path.exists(), "{label}: worker unlinked segment");
            if let Some(d2) = d2 {
                assert_eq!((prefill.load(), d1.load(), d2.load()), (0, 0, 0), "{label}");
            }
        } else {
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{label}"
            );
            assert!(
                !shm_path.exists(),
                "{label}: abandoned request must unlink /dev/shm segment"
            );
            assert_eq!((prefill.load(), d1.load()), (0, 0), "{label}");
        }
        panic_guard.0 = None;
    }
}

#[tokio::test]
#[cfg(target_os = "linux")]
async fn tokenspeed_parallel_pd_immediate_decode_refusal_keeps_shm_until_retired_prefill_finishes()
{
    use std::fs;

    use axum::http::StatusCode;
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use tokio::sync::Notify;

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{
                collect_tokenspeed_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with, ProtoGenerateRequest,
            },
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    };

    const TS_MODEL: &str = "tokenspeed-parallel-pd-shm-retire-model";

    #[derive(Clone, Copy)]
    enum PrefillBehavior {
        DelayedRead,
        DelayedFailWithoutReading,
        QueuedUnreadOkStream,
    }

    #[derive(Clone)]
    struct ShmTokenSpeedStub {
        behavior: PrefillBehavior,
        reject_immediately: bool,
        release: Arc<Notify>,
        done: Arc<Notify>,
        aborted: Arc<Notify>,
        hits: Arc<AtomicUsize>,
        shm_bytes_read: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    #[tonic::async_trait]
    impl TokenSpeedScheduler for ShmTokenSpeedStub {
        type GenerateStream = GenStream;
        type SubscribeKvEventsStream = KvEventStream;
        type GetTokenizerStream = TokenizerStream;

        async fn generate(
            &self,
            request: TonicRequest<ts::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            self.hits.fetch_add(1, Ordering::SeqCst);
            if self.reject_immediately {
                return Err(Status::unavailable("decode refused immediately"));
            }
            let inner = request.into_inner();
            match self.behavior {
                PrefillBehavior::DelayedRead => {
                    self.release.notified().await;
                    for handle in collect_tokenspeed_generate_request_shm_handles(&inner) {
                        let path = Path::new("/dev/shm").join(&handle.name);
                        let bytes = fs::read(&path).map_err(|err| {
                            self.done.notify_one();
                            Status::internal(format!("missing shm {}: {err}", handle.name))
                        })?;
                        let _ = fs::remove_file(&path);
                        self.shm_bytes_read
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push(bytes);
                    }
                    self.done.notify_one();
                }
                PrefillBehavior::DelayedFailWithoutReading => {
                    self.release.notified().await;
                    self.done.notify_one();
                    return Err(Status::unavailable("prefill failed after retirement"));
                }
                PrefillBehavior::QueuedUnreadOkStream => {
                    self.release.notified().await;
                    self.done.notify_one();
                }
            }
            let items = generate_frames(&inner.request_id, 2, 0);
            Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))))
        }

        async fn health_check(
            &self,
            _: TonicRequest<ts::HealthCheckRequest>,
        ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(ts::HealthCheckResponse {
                healthy: true,
                message: "ok".to_owned(),
            }))
        }

        async fn abort(
            &self,
            _: TonicRequest<ts::AbortRequest>,
        ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
            self.aborted.notify_one();
            Ok(TonicResponse::new(ts::AbortResponse {
                success: true,
                message: String::new(),
            }))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<ts::GetModelInfoRequest>,
        ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<ts::GetServerInfoRequest>,
        ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<ts::GetLoadsRequest>,
        ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    struct AttachTokenSpeedShmStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
    }

    #[async_trait::async_trait]
    impl BuildStage for AttachTokenSpeedShmStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            use ts::tensor_data::Payload;

            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                if let ProtoGenerateRequest::TokenSpeed(ts_req) = req {
                    ts_req.mm_inputs = Some(ts::MultimodalInputs {
                        items: vec![ts::MultimodalItem {
                            encoder_input: Some(ts::TensorData {
                                payload: Some(Payload::Shm(self.handle.clone())),
                                ..Default::default()
                            }),
                            ..Default::default()
                        }],
                    });
                }
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    if !mm_shm_dev_writable() {
        return;
    }

    let make_worker = |port: u16, role: WorkerType| -> Arc<dyn Worker> {
        let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(role)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .bootstrap_port(Some(8998))
            .model(ModelCard::new(TS_MODEL))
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
        Arc::new(w)
    };

    for (label, behavior) in [
        (
            "delayed prefill read succeeds after decode refusal",
            PrefillBehavior::DelayedRead,
        ),
        (
            "delayed prefill failure unlinks shm after retirement",
            PrefillBehavior::DelayedFailWithoutReading,
        ),
        (
            "queued unread ok prefill keeps shm after decode refusal",
            PrefillBehavior::QueuedUnreadOkStream,
        ),
    ] {
        let release = Arc::new(Notify::new());
        let done = Arc::new(Notify::new());
        let aborted = Arc::new(Notify::new());
        let prefill_stub = ShmTokenSpeedStub {
            behavior,
            reject_immediately: false,
            release: Arc::clone(&release),
            done: Arc::clone(&done),
            aborted: Arc::clone(&aborted),
            hits: Arc::new(AtomicUsize::new(0)),
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let decode_stub = ShmTokenSpeedStub {
            behavior,
            reject_immediately: true,
            release: Arc::new(Notify::new()),
            done: Arc::new(Notify::new()),
            aborted: Arc::new(Notify::new()),
            hits: Arc::new(AtomicUsize::new(0)),
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let prefill_port = serve_on_loopback(
            Server::builder().add_service(TokenSpeedSchedulerServer::new(prefill_stub.clone())),
        )
        .await
        .0
        .port();
        let decode_port = serve_on_loopback(
            Server::builder().add_service(TokenSpeedSchedulerServer::new(decode_stub.clone())),
        )
        .await
        .0
        .port();

        let registry = Arc::new(WorkerRegistry::new());
        let prefill = make_worker(prefill_port, WorkerType::Prefill);
        let decode = make_worker(decode_port, WorkerType::Decode);
        registry.register(Arc::clone(&prefill));
        registry.register(Arc::clone(&decode));

        let handle = write_tokenspeed_shm_with(4, |bytes| {
            bytes.copy_from_slice(&[9, 8, 7, 6]);
            Ok(())
        })
        .expect("stage /dev/shm segment");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));
        assert!(shm_path.exists(), "{label}: segment staged");

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
            Box::new(AttachTokenSpeedShmStage { inner, handle })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", TS_MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": TS_MODEL,
                "prompt": "hello world",
                "max_tokens": 4,
                "n": 1,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries: 1,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                TS_MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{label}"
        );
        assert_eq!(decode_stub.hits.load(Ordering::SeqCst), 1, "{label}");
        assert!(
            shm_path.exists(),
            "{label}: /dev/shm segment must survive abandonment while retired prefill is pending"
        );

        match behavior {
            PrefillBehavior::DelayedRead => {
                release.notify_one();
                tokio::time::timeout(Duration::from_secs(5), done.notified())
                    .await
                    .expect("retired prefill completed");
                tokio::time::timeout(Duration::from_secs(5), aborted.notified())
                    .await
                    .expect("retire_pd_side aborted retired prefill stream");
                assert_eq!(
                    *prefill_stub
                        .shm_bytes_read
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner),
                    vec![vec![9, 8, 7, 6]],
                    "{label}: retired prefill read intact /dev/shm payload"
                );
                assert_eq!(
                    prefill.circuit_breaker_state(),
                    CircuitState::Closed,
                    "{label}: healthy retired prefill must not be charged"
                );
                assert!(!shm_path.exists(), "{label}: prefill unlinked after read");
            }
            PrefillBehavior::DelayedFailWithoutReading => {
                release.notify_one();
                tokio::time::timeout(Duration::from_secs(5), done.notified())
                    .await
                    .expect("retired prefill returned failure");
                let deadline = Instant::now() + Duration::from_secs(2);
                while shm_path.exists() && Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                assert!(
                    !shm_path.exists(),
                    "{label}: failed retired prefill must unlink /dev/shm"
                );
            }
            PrefillBehavior::QueuedUnreadOkStream => {
                release.notify_one();
                tokio::time::timeout(Duration::from_secs(5), done.notified())
                    .await
                    .expect("retired prefill returned ok stream");
                tokio::time::timeout(Duration::from_secs(5), aborted.notified())
                    .await
                    .expect("retire_pd_side aborted late unread prefill stream");
                assert!(
                    shm_path.exists(),
                    "{label}: gateway must not unlink /dev/shm after prefill accepted RPC"
                );
                assert_eq!(
                    prefill.circuit_breaker_state(),
                    CircuitState::Closed,
                    "{label}"
                );
                fs::remove_file(&shm_path).expect("test removes unread segment");
            }
        }
        panic_guard.0 = None;
    }
}

#[tokio::test]
async fn vllm_sequential_pd_bare_http_503_prefill_reclaims_shm() {
    use std::{
        convert::Infallible,
        path::{Path, PathBuf},
    };

    use axum::http::StatusCode;
    use bytes::Bytes;
    use http_body_util::Full;
    use hyper::{server::conn::http2, service::service_fn};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_grpc_client::common_proto as common;
    use smg_worker::identity::basic::NIXL_CONNECTOR;
    use tokio::net::TcpListener;
    use vllm_proto::tensor_data::Payload;

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{mm_shm_dev_writable, write_tokenspeed_shm_with, ProtoGenerateRequest},
            regular::symphony::template::Templates,
            utils,
        },
    };

    const MODEL: &str = "vllm-pd-bare-http-503-shm-model";

    struct AttachVllmShmStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
    }

    #[async_trait::async_trait]
    impl BuildStage for AttachVllmShmStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                if let ProtoGenerateRequest::Vllm(vllm_req) = req {
                    vllm_req.mm_inputs = Some(vllm_proto::MultimodalInputs {
                        pixel_values: Some(vllm_proto::TensorData {
                            payload: Some(Payload::Shm(self.handle.clone())),
                            ..Default::default()
                        }),
                        ..Default::default()
                    });
                }
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    if !mm_shm_dev_writable() {
        return;
    }

    for (label, body_bytes) in [
        ("bare HTTP 503 empty body", Bytes::new()),
        (
            "bare HTTP 503 plain text body",
            Bytes::from_static(b"503 Service Unavailable"),
        ),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind proxy listener");
        let prefill_port = listener.local_addr().expect("proxy addr").port();
        #[expect(clippy::disallowed_methods, reason = "test-only bare HTTP 503 proxy")]
        let proxy = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                let body_bytes = body_bytes.clone();
                #[expect(clippy::disallowed_methods, reason = "test-only HTTP/2 connection")]
                tokio::spawn(async move {
                    let svc = service_fn(move |_req: http::Request<hyper::body::Incoming>| {
                        let body = Full::new(body_bytes.clone());
                        async move {
                            Ok::<_, Infallible>(
                                http::Response::builder()
                                    .status(503)
                                    .header("content-type", "text/plain")
                                    .body(body)
                                    .expect("503 response"),
                            )
                        }
                    });
                    let _ = http2::Builder::new(TokioExecutor::new())
                        .serve_connection(TokioIo::new(io), svc)
                        .await;
                });
            }
        });

        let decode_listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind unused decode port");
        let decode_port = decode_listener.local_addr().expect("decode addr").port();

        let make_worker =
            |port: u16, role: WorkerType, connector: Option<&str>| -> Arc<dyn Worker> {
                let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .bootstrap_port(Some(8998))
                    .model(ModelCard::new(MODEL))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    });
                if let Some(c) = connector {
                    b = b.kv_connector(c);
                }
                let w = b.build();
                w.set_status(WorkerStatus::Ready);
                Arc::new(w)
            };

        let registry = Arc::new(WorkerRegistry::new());
        registry.register(make_worker(
            prefill_port,
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
        ));
        registry.register(make_worker(decode_port, WorkerType::Decode, None));

        let handle = write_tokenspeed_shm_with(4, |bytes| {
            bytes.copy_from_slice(&[4, 3, 2, 1]);
            Ok(())
        })
        .expect("stage /dev/shm segment");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));
        assert!(shm_path.exists(), "{label}: segment staged");

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
            Box::new(AttachVllmShmStage { inner, handle })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "prompt": "hello world",
                "max_tokens": 4,
                "n": 1,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries: 1,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(
            response.status(),
            StatusCode::SERVICE_UNAVAILABLE,
            "{label}"
        );
        assert!(
            !shm_path.exists(),
            "{label}: unread /dev/shm segment must be reclaimed on bare HTTP 503 prefill rejection"
        );
        panic_guard.0 = None;
        proxy.abort();
        drop(decode_listener);
    }
}

#[tokio::test]
async fn bare_http_503_retry_preserves_shm_for_healthy_worker() {
    use std::{
        convert::Infallible,
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex, PoisonError,
        },
    };

    use axum::http::StatusCode;
    use bytes::Bytes;
    use http_body_util::Full;
    use hyper::{server::conn::http2, service::service_fn};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_grpc_client::{
        common_proto as common,
        vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer},
    };
    use smg_worker::identity::basic::NIXL_CONNECTOR;
    use tokio::net::TcpListener;
    use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{
                collect_tokenspeed_generate_request_shm_handles,
                collect_vllm_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with, ProtoGenerateRequest,
            },
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    };

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    struct AttachShmStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
    }

    #[async_trait::async_trait]
    impl BuildStage for AttachShmStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                match req {
                    ProtoGenerateRequest::Vllm(vllm_req) => {
                        vllm_req.mm_inputs = Some(vllm_proto::MultimodalInputs {
                            pixel_values: Some(vllm_proto::TensorData {
                                payload: Some(vllm_proto::tensor_data::Payload::Shm(
                                    self.handle.clone(),
                                )),
                                ..Default::default()
                            }),
                            ..Default::default()
                        });
                    }
                    ProtoGenerateRequest::TokenSpeed(ts_req) => {
                        ts_req.mm_inputs = Some(ts::MultimodalInputs {
                            items: vec![ts::MultimodalItem {
                                encoder_input: Some(ts::TensorData {
                                    payload: Some(ts::tensor_data::Payload::Shm(
                                        self.handle.clone(),
                                    )),
                                    ..Default::default()
                                }),
                                ..Default::default()
                            }],
                        });
                    }
                    _ => {}
                }
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    type VllmGenStream =
        Pin<Box<dyn Stream<Item = Result<vllm_proto::GenerateResponse, Status>> + Send>>;
    type TsGenStream = Pin<Box<dyn Stream<Item = Result<ts::GenerateResponse, Status>> + Send>>;
    type KvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
    type TokStream = Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

    #[derive(Clone)]
    struct HealthyVllmStub {
        consume_shm: bool,
        shm_bytes_read: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    #[tonic::async_trait]
    impl VllmEngine for HealthyVllmStub {
        type GenerateStream = VllmGenStream;
        type SubscribeKvEventsStream = KvStream;
        type GetTokenizerStream = TokStream;

        async fn generate(
            &self,
            request: TonicRequest<vllm_proto::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            let inner = request.into_inner();
            if self.consume_shm {
                for handle in collect_vllm_generate_request_shm_handles(&inner) {
                    let path = Path::new("/dev/shm").join(&handle.name);
                    let bytes = fs::read(&path).map_err(|err| {
                        Status::internal(format!("missing vllm shm {}: {err}", handle.name))
                    })?;
                    let _ = fs::remove_file(&path);
                    self.shm_bytes_read
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(bytes);
                }
            }
            let done = vllm_proto::GenerateResponse {
                response: Some(vllm_proto::generate_response::Response::Complete(
                    vllm_proto::GenerateComplete {
                        output_ids: vec![42],
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: 2,
                        completion_tokens: 1,
                        ..Default::default()
                    },
                )),
            };
            Ok(TonicResponse::new(Box::pin(futures::stream::iter([Ok(
                done,
            )]))))
        }

        async fn embed(
            &self,
            _: TonicRequest<vllm_proto::EmbedRequest>,
        ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn health_check(
            &self,
            _: TonicRequest<vllm_proto::HealthCheckRequest>,
        ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::HealthCheckResponse {
                healthy: true,
                message: "ok".to_owned(),
            }))
        }

        async fn abort(
            &self,
            _: TonicRequest<vllm_proto::AbortRequest>,
        ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::AbortResponse {}))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<vllm_proto::GetModelInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<vllm_proto::GetServerInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<vllm_proto::GetLoadsRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    #[derive(Clone)]
    struct HealthyTokenSpeedStub {
        shm_bytes_read: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    #[tonic::async_trait]
    impl TokenSpeedScheduler for HealthyTokenSpeedStub {
        type GenerateStream = TsGenStream;
        type SubscribeKvEventsStream = KvStream;
        type GetTokenizerStream = TokStream;

        async fn generate(
            &self,
            request: TonicRequest<ts::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            let inner = request.into_inner();
            for handle in collect_tokenspeed_generate_request_shm_handles(&inner) {
                let path = Path::new("/dev/shm").join(&handle.name);
                let bytes = fs::read(&path).map_err(|err| {
                    Status::internal(format!("missing tokenspeed shm {}: {err}", handle.name))
                })?;
                let _ = fs::remove_file(&path);
                self.shm_bytes_read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(bytes);
            }
            let items = generate_frames(&inner.request_id, 2, 0);
            Ok(TonicResponse::new(Box::pin(futures::stream::iter(items))))
        }

        async fn health_check(
            &self,
            _: TonicRequest<ts::HealthCheckRequest>,
        ) -> Result<TonicResponse<ts::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(ts::HealthCheckResponse {
                healthy: true,
                message: "ok".to_owned(),
            }))
        }

        async fn abort(
            &self,
            _: TonicRequest<ts::AbortRequest>,
        ) -> Result<TonicResponse<ts::AbortResponse>, Status> {
            Ok(TonicResponse::new(ts::AbortResponse {
                success: true,
                message: String::new(),
            }))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<ts::GetModelInfoRequest>,
        ) -> Result<TonicResponse<ts::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<ts::GetServerInfoRequest>,
        ) -> Result<TonicResponse<ts::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<ts::GetLoadsRequest>,
        ) -> Result<TonicResponse<ts::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    struct SwapWorker {
        registry: Arc<WorkerRegistry>,
        add: Arc<dyn Worker>,
    }

    async fn spawn_bare_503_proxy(
        swap: Option<SwapWorker>,
    ) -> (u16, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind 503 proxy");
        let port = listener.local_addr().expect("proxy addr").port();
        let remove_url = format!("grpc://127.0.0.1:{port}");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let swap = Arc::new(Mutex::new(swap));
        #[expect(clippy::disallowed_methods, reason = "test-only bare HTTP 503 proxy")]
        let task = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                let hits_conn = Arc::clone(&hits_srv);
                let swap_conn = Arc::clone(&swap);
                let remove_url = remove_url.clone();
                #[expect(clippy::disallowed_methods, reason = "test-only HTTP/2 connection")]
                tokio::spawn(async move {
                    let svc = service_fn(move |_req: http::Request<hyper::body::Incoming>| {
                        hits_conn.fetch_add(1, Ordering::SeqCst);
                        if let Some(s) = swap_conn
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take()
                        {
                            s.registry.register(s.add);
                            let _ = s.registry.remove_by_url(&remove_url);
                        }
                        async move {
                            Ok::<_, Infallible>(
                                http::Response::builder()
                                    .status(503)
                                    .header("content-type", "text/plain")
                                    .body(Full::new(Bytes::from_static(b"503 Service Unavailable")))
                                    .expect("503 response"),
                            )
                        }
                    });
                    let _ = http2::Builder::new(TokioExecutor::new())
                        .serve_connection(TokioIo::new(io), svc)
                        .await;
                });
            }
        });
        (port, hits, task)
    }

    if !mm_shm_dev_writable() {
        return;
    }

    // Case 1: vLLM sequential PD bare HTTP 503 on prefill retries onto healthy prefill (max_retries: 2).
    {
        const MODEL: &str = "vllm-bare-503-retry-shm";
        let good_prefill_stub = HealthyVllmStub {
            consume_shm: true,
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let good_decode_stub = HealthyVllmStub {
            consume_shm: false,
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let (good_prefill_addr, good_prefill_srv) = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(good_prefill_stub.clone())),
        )
        .await;
        let (decode_addr, decode_srv) = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(good_decode_stub)),
        )
        .await;

        let make_worker =
            |port: u16, role: WorkerType, connector: Option<&str>| -> Arc<dyn Worker> {
                let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                    .worker_type(role)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .bootstrap_port(Some(8998))
                    .model(ModelCard::new(MODEL))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    });
                if let Some(c) = connector {
                    b = b.kv_connector(c);
                }
                let w = b.build();
                w.set_status(WorkerStatus::Ready);
                Arc::new(w)
            };

        let registry = Arc::new(WorkerRegistry::new());
        let good_prefill = make_worker(
            good_prefill_addr.port(),
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
        );
        let (bad_port, bad_hits, proxy) = spawn_bare_503_proxy(Some(SwapWorker {
            registry: Arc::clone(&registry),
            add: good_prefill,
        }))
        .await;
        registry.register(make_worker(
            bad_port,
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
        ));
        registry.register(make_worker(decode_addr.port(), WorkerType::Decode, None));

        let payload = [4_u8, 3, 2, 1];
        let handle = write_tokenspeed_shm_with(payload.len(), |b| {
            b.copy_from_slice(&payload);
            Ok(())
        })
        .expect("stage vllm /dev/shm");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
            Box::new(AttachShmStage { inner, handle })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "prompt": "hello world",
                "max_tokens": 4,
                "n": 1,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries: 2,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(
            response.status(),
            StatusCode::OK,
            "vLLM bare 503 retry must preserve /dev/shm so the healthy prefill reads original bytes"
        );
        assert_eq!(bad_hits.load(Ordering::SeqCst), 1);
        assert_eq!(
            *good_prefill_stub
                .shm_bytes_read
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
            vec![payload.to_vec()]
        );
        assert!(
            !shm_path.exists(),
            "healthy worker unlinked consumed segment"
        );
        panic_guard.0 = None;
        proxy.abort();
        good_prefill_srv.abort();
        decode_srv.abort();
    }

    // Case 2: TokenSpeed regular bare HTTP 503 retries onto healthy worker (max_retries: 2)
    // and reclaims on final abandonment (max_retries: 1).
    for (label, max_retries, expect_ok) in [
        ("tokenspeed bare 503 retry preserves shm", 2_u32, true),
        (
            "tokenspeed bare 503 final abandon reclaims shm",
            1_u32,
            false,
        ),
    ] {
        const MODEL: &str = "ts-bare-503-retry-shm";
        let good_stub = HealthyTokenSpeedStub {
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let (good_addr, good_srv) = serve_on_loopback(
            Server::builder().add_service(TokenSpeedSchedulerServer::new(good_stub.clone())),
        )
        .await;

        let make_worker = |port: u16| -> Arc<dyn Worker> {
            let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build();
            w.set_status(WorkerStatus::Ready);
            Arc::new(w)
        };

        let registry = Arc::new(WorkerRegistry::new());
        let (bad_port, bad_hits, proxy) = spawn_bare_503_proxy(expect_ok.then(|| SwapWorker {
            registry: Arc::clone(&registry),
            add: make_worker(good_addr.port()),
        }))
        .await;
        registry.register(make_worker(bad_port));

        let payload = [9_u8, 8, 7, 6];
        let handle = write_tokenspeed_shm_with(payload.len(), |b| {
            b.copy_from_slice(&payload);
            Ok(())
        })
        .expect("stage tokenspeed /dev/shm");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::Regular, &deps, |inner| {
            Box::new(AttachShmStage { inner, handle })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "prompt": "hello world",
                "max_tokens": 4,
                "n": 1,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(bad_hits.load(Ordering::SeqCst), 1, "{label}");
        if expect_ok {
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{label}: TokenSpeed bare 503 retry must preserve /dev/shm for healthy worker"
            );
            assert_eq!(
                *good_stub
                    .shm_bytes_read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
                vec![payload.to_vec()],
                "{label}"
            );
        } else {
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{label}"
            );
        }
        assert!(
            !shm_path.exists(),
            "{label}: /dev/shm must be cleaned up after completion or abandonment"
        );
        panic_guard.0 = None;
        proxy.abort();
        good_srv.abort();
    }
}

#[tokio::test]
async fn http_200_error_trailers_then_bare_503_reclaims_shm() {
    use std::{
        convert::Infallible,
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex, PoisonError,
        },
    };

    use axum::http::StatusCode;
    use bytes::Bytes;
    use http_body_util::{Full, StreamBody};
    use hyper::{server::conn::http2, service::service_fn};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_grpc_client::{
        common_proto as common,
        vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer},
    };
    use smg_worker::identity::basic::NIXL_CONNECTOR;
    use tokio::net::TcpListener;
    use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{
                collect_vllm_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with, ProtoGenerateRequest,
            },
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    };

    if !mm_shm_dev_writable() {
        return;
    }

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    struct AttachVllmShmStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
    }

    #[async_trait::async_trait]
    impl BuildStage for AttachVllmShmStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                if let ProtoGenerateRequest::Vllm(vllm_req) = req {
                    vllm_req.mm_inputs = Some(vllm_proto::MultimodalInputs {
                        pixel_values: Some(vllm_proto::TensorData {
                            payload: Some(vllm_proto::tensor_data::Payload::Shm(
                                self.handle.clone(),
                            )),
                            ..Default::default()
                        }),
                        ..Default::default()
                    });
                }
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    type VllmGenStream =
        Pin<Box<dyn Stream<Item = Result<vllm_proto::GenerateResponse, Status>> + Send>>;
    type KvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
    type TokStream = Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

    #[derive(Clone)]
    struct HealthyVllmStub {
        consume_shm: bool,
        shm_bytes_read: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    #[tonic::async_trait]
    impl VllmEngine for HealthyVllmStub {
        type GenerateStream = VllmGenStream;
        type SubscribeKvEventsStream = KvStream;
        type GetTokenizerStream = TokStream;

        async fn generate(
            &self,
            request: TonicRequest<vllm_proto::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            let inner = request.into_inner();
            if self.consume_shm {
                for handle in collect_vllm_generate_request_shm_handles(&inner) {
                    let path = Path::new("/dev/shm").join(&handle.name);
                    let bytes = fs::read(&path).map_err(|err| {
                        Status::internal(format!("missing vllm shm {}: {err}", handle.name))
                    })?;
                    let _ = fs::remove_file(&path);
                    self.shm_bytes_read
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .push(bytes);
                }
            }
            let done = vllm_proto::GenerateResponse {
                response: Some(vllm_proto::generate_response::Response::Complete(
                    vllm_proto::GenerateComplete {
                        output_ids: vec![42],
                        finish_reason: "stop".to_owned(),
                        prompt_tokens: 2,
                        completion_tokens: 1,
                        ..Default::default()
                    },
                )),
            };
            Ok(TonicResponse::new(Box::pin(futures::stream::iter([Ok(
                done,
            )]))))
        }

        async fn embed(
            &self,
            _: TonicRequest<vllm_proto::EmbedRequest>,
        ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn health_check(
            &self,
            _: TonicRequest<vllm_proto::HealthCheckRequest>,
        ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::HealthCheckResponse {
                healthy: true,
                message: "ok".to_owned(),
            }))
        }

        async fn abort(
            &self,
            _: TonicRequest<vllm_proto::AbortRequest>,
        ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::AbortResponse {}))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<vllm_proto::GetModelInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<vllm_proto::GetServerInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<vllm_proto::GetLoadsRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    #[derive(Clone, Copy)]
    enum ProxyReply {
        Http200UnavailableTrailers,
        BareHttp503,
    }

    async fn spawn_proxy(
        reply: ProxyReply,
        swap: Option<(Arc<WorkerRegistry>, Arc<dyn Worker>)>,
    ) -> (u16, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
        let port = listener.local_addr().expect("proxy addr").port();
        let remove_url = format!("grpc://127.0.0.1:{port}");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let swap = Arc::new(Mutex::new(swap));
        #[expect(clippy::disallowed_methods, reason = "test-only proxy")]
        let task = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                let hits_conn = Arc::clone(&hits_srv);
                let swap_conn = Arc::clone(&swap);
                let remove_url = remove_url.clone();
                #[expect(clippy::disallowed_methods, reason = "test-only h2 connection")]
                tokio::spawn(async move {
                    let svc = service_fn(move |req: http::Request<hyper::body::Incoming>| {
                        let is_generate = req.uri().path().ends_with("/Generate");
                        if is_generate {
                            hits_conn.fetch_add(1, Ordering::SeqCst);
                            if let Some((registry, add)) = swap_conn
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .take()
                            {
                                registry.register(add);
                                let _ = registry.remove_by_url(&remove_url);
                            }
                        }
                        async move {
                            if !is_generate {
                                let body = http_body_util::BodyExt::boxed(Full::new(Bytes::new()));
                                return Ok::<_, Infallible>(
                                    http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .header("grpc-status", "0")
                                        .body(body)
                                        .expect("ok rpc response"),
                                );
                            }
                            match reply {
                                ProxyReply::Http200UnavailableTrailers => {
                                    let mut trailers = http::HeaderMap::new();
                                    trailers.insert(
                                        "grpc-status",
                                        http::HeaderValue::from_static("14"),
                                    );
                                    trailers.insert(
                                        "grpc-message",
                                        http::HeaderValue::from_static("proxy rejected"),
                                    );
                                    let frames = vec![Ok::<_, Infallible>(
                                        http_body::Frame::trailers(trailers),
                                    )];
                                    let body = http_body_util::BodyExt::boxed(StreamBody::new(
                                        futures::stream::iter(frames),
                                    ));
                                    Ok::<_, Infallible>(
                                        http::Response::builder()
                                            .status(200)
                                            .header("content-type", "application/grpc")
                                            .body(body)
                                            .expect("200 trailers response"),
                                    )
                                }
                                ProxyReply::BareHttp503 => {
                                    let body = http_body_util::BodyExt::boxed(Full::new(
                                        Bytes::from_static(b"503 Service Unavailable"),
                                    ));
                                    Ok::<_, Infallible>(
                                        http::Response::builder()
                                            .status(503)
                                            .header("content-type", "text/plain")
                                            .body(body)
                                            .expect("503 response"),
                                    )
                                }
                            }
                        }
                    });
                    let _ = http2::Builder::new(TokioExecutor::new())
                        .serve_connection(TokioIo::new(io), svc)
                        .await;
                });
            }
        });
        (port, hits, task)
    }

    const MODEL: &str = "vllm-200-trailers-503-shm";
    let make_worker = |port: u16, role: WorkerType, connector: Option<&str>| -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(role)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .bootstrap_port(Some(8998))
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        if let Some(c) = connector {
            b = b.kv_connector(c);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    for (label, max_retries, include_healthy_third) in [
        (
            "single attempt HTTP 200 + grpc-status 14 trailers",
            1,
            false,
        ),
        (
            "two-attempt HTTP 200 + grpc-status 14 trailers then bare HTTP 503",
            2,
            false,
        ),
        (
            "three-attempt HTTP 200 + grpc-status 14 -> bare 503 -> healthy prefill",
            3,
            true,
        ),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let good_prefill_stub = HealthyVllmStub {
            consume_shm: true,
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let good_decode_stub = HealthyVllmStub {
            consume_shm: false,
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let (good_prefill_addr, good_prefill_srv) = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(good_prefill_stub.clone())),
        )
        .await;
        let (decode_addr, decode_srv) = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(good_decode_stub)),
        )
        .await;

        let mut tasks = Vec::new();
        let (p1_port, p1_hits, p2_hits) = if max_retries >= 2 {
            let swap2 = include_healthy_third.then(|| {
                (
                    Arc::clone(&registry),
                    make_worker(
                        good_prefill_addr.port(),
                        WorkerType::Prefill,
                        Some(NIXL_CONNECTOR),
                    ),
                )
            });
            let (p2_port, p2_hits, p2_task) = spawn_proxy(ProxyReply::BareHttp503, swap2).await;
            tasks.push(p2_task);
            let p2_worker = make_worker(p2_port, WorkerType::Prefill, Some(NIXL_CONNECTOR));
            let (p1_port, p1_hits, p1_task) = spawn_proxy(
                ProxyReply::Http200UnavailableTrailers,
                Some((Arc::clone(&registry), p2_worker)),
            )
            .await;
            tasks.push(p1_task);
            (p1_port, p1_hits, Some(p2_hits))
        } else {
            let (p1_port, p1_hits, p1_task) =
                spawn_proxy(ProxyReply::Http200UnavailableTrailers, None).await;
            tasks.push(p1_task);
            (p1_port, p1_hits, None)
        };

        registry.register(make_worker(
            p1_port,
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
        ));
        registry.register(make_worker(decode_addr.port(), WorkerType::Decode, None));

        let payload = [9_u8, 8, 7, 6];
        let handle = write_tokenspeed_shm_with(payload.len(), |b| {
            b.copy_from_slice(&payload);
            Ok(())
        })
        .expect("stage /dev/shm");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
            Box::new(AttachVllmShmStage { inner, handle })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "prompt": "hello world",
                "max_tokens": 4,
                "n": 1,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(p1_hits.load(Ordering::SeqCst), 1, "{label}: proxy 1 hit");
        if let Some(p2_hits) = p2_hits {
            assert_eq!(p2_hits.load(Ordering::SeqCst), 1, "{label}: proxy 2 hit");
        }
        if include_healthy_third {
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{label}: healthy third attempt must succeed reading intact /dev/shm"
            );
            assert_eq!(
                *good_prefill_stub
                    .shm_bytes_read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
                vec![payload.to_vec()],
                "{label}: healthy worker must read original /dev/shm bytes"
            );
        } else {
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{label}: abandoned request must return 503"
            );
        }
        assert!(
            !shm_path.exists(),
            "{label}: unread /dev/shm segment must be reclaimed without leaking"
        );
        panic_guard.0 = None;
        for t in tasks {
            t.abort();
        }
        good_prefill_srv.abort();
        decode_srv.abort();
    }
}

#[tokio::test]
async fn vllm_sequential_pd_stalled_plain_text_503_prefill_does_not_charge_decode_504() {
    use std::{
        convert::Infallible,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use axum::http::StatusCode;
    use bytes::Bytes;
    use http_body_util::StreamBody;
    use hyper::{server::conn::http2, service::service_fn};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_worker::identity::basic::NIXL_CONNECTOR;
    use tokio::net::TcpListener;

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{backend_client::BasicWorkerBuilder, regular::symphony::template::Templates, utils},
    };

    const MODEL: &str = "vllm-stalled-plain-503-prefill";

    let prefill_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind prefill proxy");
    let prefill_port = prefill_listener.local_addr().expect("addr").port();
    #[expect(clippy::disallowed_methods, reason = "test-only stalled 503 proxy")]
    let proxy = tokio::spawn(async move {
        while let Ok((io, _)) = prefill_listener.accept().await {
            #[expect(clippy::disallowed_methods, reason = "test-only h2 connection")]
            tokio::spawn(async move {
                let svc = service_fn(
                    move |_req: http::Request<hyper::body::Incoming>| async move {
                        let body = StreamBody::new(futures::stream::pending::<
                            Result<http_body::Frame<Bytes>, Infallible>,
                        >());
                        Ok::<_, Infallible>(
                            http::Response::builder()
                                .status(503)
                                .header("content-type", "text/plain")
                                .body(body)
                                .expect("stalled 503 response"),
                        )
                    },
                );
                let _ = http2::Builder::new(TokioExecutor::new())
                    .serve_connection(TokioIo::new(io), svc)
                    .await;
            });
        }
    });

    let decode_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind unused decode");
    let decode_port = decode_listener.local_addr().expect("decode addr").port();
    let decode_rpcs = Arc::new(AtomicUsize::new(0));
    let decode_rpcs_srv = Arc::clone(&decode_rpcs);
    #[expect(clippy::disallowed_methods, reason = "test-only decode watcher")]
    let decode_watcher = tokio::spawn(async move {
        while let Ok((io, _)) = decode_listener.accept().await {
            let rpcs = Arc::clone(&decode_rpcs_srv);
            #[expect(clippy::disallowed_methods, reason = "test-only h2 connection")]
            tokio::spawn(async move {
                let svc = service_fn(move |req: http::Request<hyper::body::Incoming>| {
                    if req.uri().path().ends_with("/Generate") {
                        rpcs.fetch_add(1, Ordering::SeqCst);
                    }
                    async move {
                        Ok::<_, Infallible>(
                            http::Response::builder()
                                .status(200)
                                .header("content-type", "application/grpc")
                                .header("grpc-status", "12")
                                .body(http_body_util::Full::new(Bytes::new()))
                                .expect("unused decode response"),
                        )
                    }
                });
                let _ = http2::Builder::new(TokioExecutor::new())
                    .serve_connection(TokioIo::new(io), svc)
                    .await;
            });
        }
    });

    let cb = CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::from_secs(60),
        window_duration: Duration::from_secs(60),
    };
    let prefill: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{prefill_port}"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .bootstrap_port(Some(8998))
            .kv_connector(NIXL_CONNECTOR)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(cb.clone())
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let decode: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{decode_port}"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .circuit_breaker_config(cb)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&prefill));
    registry.register(Arc::clone(&decode));

    let policies = Arc::new(engine_registry());
    stock_engine_on(&policies, "round_robin");
    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        policies,
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(Duration::from_secs(1));
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::PrefillDecode, &deps)
        .expect("vllm PD pipeline");

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    tokenizer_registry
        .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
        .await
        .expect("load mock tokenizer");
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&registry),
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    });

    let request: Arc<CompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "prompt": "hello world",
            "max_tokens": 4,
            "n": 1,
            "stream": false,
        }))
        .expect("valid completion request"),
    );
    let retry = RetryConfig {
        max_retries: 1,
        initial_backoff_ms: 1,
        max_backoff_ms: 1,
        ..Default::default()
    };
    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_owned(),
            components,
            None,
            None,
            Some(&retry),
        )
        .await;

    assert_eq!(
        response.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "stalled plain-text 503 from prefill must return 503, not 504 request timeout"
    );
    assert_eq!(
        decode.circuit_breaker_state(),
        CircuitState::Closed,
        "uncontacted decode worker must never be charged a 504 failure"
    );
    assert_eq!(
        decode_rpcs.load(Ordering::SeqCst),
        0,
        "decode worker must never receive an RPC"
    );
    assert_eq!(
        prefill.circuit_breaker_state(),
        CircuitState::Open,
        "prefill worker must be charged for its 503"
    );
    proxy.abort();
    decode_watcher.abort();
}

fn build_completion_with_build_stage(
    mode: Mode,
    deps: &PipelineDeps,
    wrap: impl FnOnce(Box<dyn BuildStage>) -> Box<dyn BuildStage>,
) -> RequestPipeline {
    let mut pipeline =
        RequestPipeline::build(Endpoint::Completion, mode, deps).expect("completion pipeline");
    let backend = pipeline.backend_type;
    let worker_selection = WorkerSelectionStage::new(
        deps.worker_registry.clone(),
        deps.policy_registry.clone(),
        mode.worker_selection(),
        deps.prefill_admission.clone(),
    )
    .with_queue_timeout(deps.queue_timeout);
    let mut plan_settings = mode.plan_settings();
    plan_settings.inject_pd_metadata |= deps.prepared_input;
    let encode =
        (matches!(mode, Mode::EncodePrefillDecode) && !deps.prepared_input).then(EncodeStage::new);
    let rate_limit = RateLimitReserveStage::new(deps.rate_limit_manager.clone());
    let (processor, streaming_processor) = PipelineDeps::processors(backend);
    pipeline.stages = crate::sync_barrier::SyncArc::new(PipelineStages {
        preparation: Box::new(CompletionPreparationStage),
        rate_limit,
        worker_selection,
        encode,
        request_building: wrap(Box::new(CompletionRequestBuildingStage::new(plan_settings))),
        response_processing: Box::new(CompletionResponseProcessingStage::new(
            processor,
            streaming_processor,
        )),
    });
    pipeline
}

#[tokio::test]
async fn empty_ok_stream_then_bare_503_preserves_shm_for_healthy_decode() {
    use std::{
        convert::Infallible,
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex, PoisonError,
        },
    };

    use axum::http::StatusCode;
    use bytes::Bytes;
    use http_body_util::{Full, StreamBody};
    use hyper::{server::conn::http2, service::service_fn};
    use hyper_util::rt::{TokioExecutor, TokioIo};
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_grpc_client::{
        common_proto as common,
        vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer},
    };
    use smg_worker::identity::basic::NIXL_CONNECTOR;
    use tokio::net::TcpListener;
    use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{
                collect_vllm_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with, ProtoGenerateRequest,
            },
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    };

    if !mm_shm_dev_writable() {
        return;
    }

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    struct AttachVllmShmStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
    }

    #[async_trait::async_trait]
    impl BuildStage for AttachVllmShmStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                if let ProtoGenerateRequest::Vllm(vllm_req) = req {
                    vllm_req.mm_inputs = Some(vllm_proto::MultimodalInputs {
                        pixel_values: Some(vllm_proto::TensorData {
                            payload: Some(vllm_proto::tensor_data::Payload::Shm(
                                self.handle.clone(),
                            )),
                            ..Default::default()
                        }),
                        ..Default::default()
                    });
                }
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    type VllmGenStream =
        Pin<Box<dyn Stream<Item = Result<vllm_proto::GenerateResponse, Status>> + Send>>;
    type KvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
    type TokStream = Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;

    #[derive(Clone)]
    struct HealthyDecodeStub {
        shm_bytes_read: Arc<Mutex<Vec<Vec<u8>>>>,
    }

    #[tonic::async_trait]
    impl VllmEngine for HealthyDecodeStub {
        type GenerateStream = VllmGenStream;
        type SubscribeKvEventsStream = KvStream;
        type GetTokenizerStream = TokStream;

        async fn generate(
            &self,
            request: TonicRequest<vllm_proto::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            let inner = request.into_inner();
            for handle in collect_vllm_generate_request_shm_handles(&inner) {
                let path = Path::new("/dev/shm").join(&handle.name);
                let bytes = fs::read(&path).map_err(|err| {
                    Status::internal(format!("missing vllm shm {}: {err}", handle.name))
                })?;
                let _ = fs::remove_file(&path);
                self.shm_bytes_read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push(bytes);
            }
            let responses = (0..2).map(|index| {
                Ok(vllm_proto::GenerateResponse {
                    response: Some(vllm_proto::generate_response::Response::Complete(
                        vllm_proto::GenerateComplete {
                            output_ids: vec![42 + index],
                            finish_reason: "stop".to_owned(),
                            prompt_tokens: 2,
                            completion_tokens: 1,
                            index,
                            ..Default::default()
                        },
                    )),
                })
            });
            Ok(TonicResponse::new(Box::pin(futures::stream::iter(
                responses,
            ))))
        }

        async fn embed(
            &self,
            _: TonicRequest<vllm_proto::EmbedRequest>,
        ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn health_check(
            &self,
            _: TonicRequest<vllm_proto::HealthCheckRequest>,
        ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::HealthCheckResponse {
                healthy: true,
                message: "ok".to_owned(),
            }))
        }

        async fn abort(
            &self,
            _: TonicRequest<vllm_proto::AbortRequest>,
        ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::AbortResponse {}))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<vllm_proto::GetModelInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<vllm_proto::GetServerInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<vllm_proto::GetLoadsRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    #[derive(Clone, Copy)]
    enum ReplyKind {
        EmptyOkTrailers,
        EmptyOkHeadersOnly,
        BareHttp503,
    }

    async fn spawn_proxy(
        reply: ReplyKind,
        swap: Option<(Arc<WorkerRegistry>, Arc<dyn Worker>)>,
    ) -> (u16, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind proxy");
        let port = listener.local_addr().expect("proxy addr").port();
        let remove_url = format!("grpc://127.0.0.1:{port}");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let swap = Arc::new(Mutex::new(swap));
        #[expect(clippy::disallowed_methods, reason = "test-only proxy")]
        let task = tokio::spawn(async move {
            while let Ok((io, _)) = listener.accept().await {
                let hits_conn = Arc::clone(&hits_srv);
                let swap_conn = Arc::clone(&swap);
                let remove_url = remove_url.clone();
                #[expect(clippy::disallowed_methods, reason = "test-only h2 connection")]
                tokio::spawn(async move {
                    let svc = service_fn(move |req: http::Request<hyper::body::Incoming>| {
                        let is_generate = req.uri().path().ends_with("/Generate");
                        if is_generate {
                            hits_conn.fetch_add(1, Ordering::SeqCst);
                            if let Some((registry, add)) = swap_conn
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .take()
                            {
                                registry.register(add);
                                let _ = registry.remove_by_url(&remove_url);
                            }
                        }
                        async move {
                            if !is_generate {
                                let body = http_body_util::BodyExt::boxed(Full::new(Bytes::new()));
                                return Ok::<_, Infallible>(
                                    http::Response::builder()
                                        .status(200)
                                        .header("content-type", "application/grpc")
                                        .header("grpc-status", "0")
                                        .body(body)
                                        .expect("ok rpc response"),
                                );
                            }
                            match reply {
                                ReplyKind::EmptyOkTrailers => {
                                    let mut trailers = http::HeaderMap::new();
                                    trailers
                                        .insert("grpc-status", http::HeaderValue::from_static("0"));
                                    let frames = vec![Ok::<_, Infallible>(
                                        http_body::Frame::trailers(trailers),
                                    )];
                                    let body = http_body_util::BodyExt::boxed(StreamBody::new(
                                        futures::stream::iter(frames),
                                    ));
                                    Ok::<_, Infallible>(
                                        http::Response::builder()
                                            .status(200)
                                            .header("content-type", "application/grpc")
                                            .body(body)
                                            .expect("200 empty ok trailers"),
                                    )
                                }
                                ReplyKind::EmptyOkHeadersOnly => {
                                    let body =
                                        http_body_util::BodyExt::boxed(Full::new(Bytes::new()));
                                    Ok::<_, Infallible>(
                                        http::Response::builder()
                                            .status(200)
                                            .header("content-type", "application/grpc")
                                            .header("grpc-status", "0")
                                            .body(body)
                                            .expect("200 empty ok headers-only"),
                                    )
                                }
                                ReplyKind::BareHttp503 => {
                                    let body = http_body_util::BodyExt::boxed(Full::new(
                                        Bytes::from_static(b"503 Service Unavailable"),
                                    ));
                                    Ok::<_, Infallible>(
                                        http::Response::builder()
                                            .status(503)
                                            .header("content-type", "text/plain")
                                            .body(body)
                                            .expect("503 response"),
                                    )
                                }
                            }
                        }
                    });
                    let _ = http2::Builder::new(TokioExecutor::new())
                        .serve_connection(TokioIo::new(io), svc)
                        .await;
                });
            }
        });
        (port, hits, task)
    }

    const MODEL: &str = "vllm-empty-ok-503-shm";
    let make_worker = |port: u16, role: WorkerType, connector: Option<&str>| -> Arc<dyn Worker> {
        let mut b = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(role)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .bootstrap_port(Some(8998))
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            });
        if let Some(c) = connector {
            b = b.kv_connector(c);
        }
        let w = b.build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    for (label, first_reply, max_retries) in [
        (
            "empty OK trailers -> bare 503 -> healthy decode",
            ReplyKind::EmptyOkTrailers,
            3,
        ),
        (
            "empty OK headers-only -> bare 503 -> healthy decode",
            ReplyKind::EmptyOkHeadersOnly,
            3,
        ),
        (
            "single attempt empty OK trailers reclaims SHM on abandonment",
            ReplyKind::EmptyOkTrailers,
            1,
        ),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let (prefill_port, prefill_hits, prefill_task) =
            spawn_proxy(ReplyKind::BareHttp503, None).await;
        let good_decode_stub = HealthyDecodeStub {
            shm_bytes_read: Arc::new(Mutex::new(Vec::new())),
        };
        let (good_decode_addr, good_decode_srv) = serve_on_loopback(
            Server::builder().add_service(VllmEngineServer::new(good_decode_stub.clone())),
        )
        .await;

        let mut tasks = vec![prefill_task];
        let (d1_port, d1_hits, d2_hits) = if max_retries == 3 {
            let d3 = make_worker(good_decode_addr.port(), WorkerType::Decode, None);
            let (d2_port, d2_hits, d2_task) =
                spawn_proxy(ReplyKind::BareHttp503, Some((Arc::clone(&registry), d3))).await;
            tasks.push(d2_task);
            let d2 = make_worker(d2_port, WorkerType::Decode, None);
            let (d1_port, d1_hits, d1_task) =
                spawn_proxy(first_reply, Some((Arc::clone(&registry), d2))).await;
            tasks.push(d1_task);
            (d1_port, d1_hits, Some(d2_hits))
        } else {
            let (d1_port, d1_hits, d1_task) = spawn_proxy(first_reply, None).await;
            tasks.push(d1_task);
            (d1_port, d1_hits, None)
        };

        registry.register(make_worker(
            prefill_port,
            WorkerType::Prefill,
            Some(NIXL_CONNECTOR),
        ));
        registry.register(make_worker(d1_port, WorkerType::Decode, None));

        let payload = [1_u8, 3, 5, 7];
        let handle = write_tokenspeed_shm_with(payload.len(), |b| {
            b.copy_from_slice(&payload);
            Ok(())
        })
        .expect("stage /dev/shm");
        let shm_path = Path::new("/dev/shm").join(&handle.name);
        let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));

        let policies = Arc::new(engine_registry());
        stock_engine_on(&policies, "round_robin");
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            policies,
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
            Box::new(AttachVllmShmStage { inner, handle })
        });

        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .expect("load mock tokenizer");
        let components = Arc::new(SharedComponents {
            templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
            tokenizer_registry,
            worker_registry: Arc::clone(&registry),
            parser_resolver: utils::ParserResolver::disabled(),
            multimodal: None,
            tokenizer_autoload: true,
            tokenizer_load_failures: Arc::default(),
        });

        let request: Arc<CompletionRequest> = Arc::new(
            serde_json::from_value(json!({
                "model": MODEL,
                "prompt": "hello world",
                "max_tokens": 4,
                "n": 2,
                "stream": false,
            }))
            .expect("valid completion request"),
        );
        let retry = RetryConfig {
            max_retries,
            initial_backoff_ms: 1,
            max_backoff_ms: 1,
            ..Default::default()
        };
        let response = pipeline
            .execute_completion(
                request,
                None,
                MODEL.to_owned(),
                components,
                None,
                None,
                Some(&retry),
            )
            .await;

        assert_eq!(
            prefill_hits.load(Ordering::SeqCst),
            0,
            "{label}: n=2 must skip prefill"
        );
        assert_eq!(d1_hits.load(Ordering::SeqCst), 1, "{label}: decode 1 hit");
        if let Some(d2_hits) = d2_hits {
            assert_eq!(d2_hits.load(Ordering::SeqCst), 1, "{label}: decode 2 hit");
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{label}: healthy third attempt must succeed reading intact /dev/shm"
            );
            assert_eq!(
                *good_decode_stub
                    .shm_bytes_read
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
                vec![payload.to_vec()],
                "{label}: healthy decode must read original /dev/shm bytes"
            );
        } else {
            assert_eq!(
                response.status(),
                StatusCode::INTERNAL_SERVER_ERROR,
                "{label}: single empty OK stream must return 500"
            );
        }
        assert!(
            !shm_path.exists(),
            "{label}: /dev/shm segment must be reclaimed without leaking"
        );
        panic_guard.0 = None;
        for t in tasks {
            t.abort();
        }
        good_decode_srv.abort();
    }
}

#[tokio::test]
async fn local_request_timeout_retains_shm_through_deferred_decode_cleanup() {
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::{
            atomic::{AtomicUsize, Ordering},
            Mutex, PoisonError,
        },
    };

    use axum::http::StatusCode;
    use openai_protocol::worker::WorkerStatus;
    use serde_json::json;
    use smg_grpc_client::{
        common_proto as common,
        vllm_proto::vllm_engine_server::{VllmEngine, VllmEngineServer},
    };
    use smg_worker::identity::basic::NIXL_CONNECTOR;
    use tokio::sync::{mpsc, Notify};
    use tonic::{transport::Server, Request as TonicRequest, Response as TonicResponse, Status};

    use crate::routers::{
        common::placement::tests::{engine_registry, stock_engine_on},
        grpc::{
            backend_client::BasicWorkerBuilder,
            proto_wrapper::{
                collect_vllm_generate_request_shm_handles, mm_shm_dev_writable,
                write_tokenspeed_shm_with, ProtoGenerateRequest,
            },
            regular::symphony::template::Templates,
            test_engine::serve_on_loopback,
            utils,
        },
    };

    if !mm_shm_dev_writable() {
        return;
    }

    struct CleanupOnPanic(Option<PathBuf>);
    impl Drop for CleanupOnPanic {
        fn drop(&mut self) {
            if let Some(path) = self.0.take() {
                let _ = fs::remove_file(path);
            }
        }
    }

    struct AttachVllmShmStage {
        inner: Box<dyn BuildStage>,
        handle: common::ShmHandle,
    }

    #[async_trait::async_trait]
    impl BuildStage for AttachVllmShmStage {
        async fn build(&self, ctx: &mut RequestContext) -> Result<BuildOutput, Response> {
            let mut build = self.inner.build(ctx).await?;
            for req in build.plan.generate_requests_mut() {
                if let ProtoGenerateRequest::Vllm(vllm_req) = req {
                    vllm_req.mm_inputs = Some(vllm_proto::MultimodalInputs {
                        pixel_values: Some(vllm_proto::TensorData {
                            payload: Some(vllm_proto::tensor_data::Payload::Shm(
                                self.handle.clone(),
                            )),
                            ..Default::default()
                        }),
                        ..Default::default()
                    });
                }
            }
            Ok(build)
        }

        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn signature(&self) -> String {
            self.inner.signature()
        }
    }

    type VllmGenStream =
        Pin<Box<dyn Stream<Item = Result<vllm_proto::GenerateResponse, Status>> + Send>>;
    type KvStream = Pin<Box<dyn Stream<Item = Result<common::KvEventBatch, Status>> + Send>>;
    type TokStream = Pin<Box<dyn Stream<Item = Result<common::GetTokenizerChunk, Status>> + Send>>;
    type ShmReadResult = Arc<Mutex<Option<Result<Vec<u8>, String>>>>;

    #[derive(Clone)]
    struct DelayedShmDecodeStub {
        generate_hits: Arc<AtomicUsize>,
        release_read: Arc<Notify>,
        read_done: Arc<Notify>,
        release_close: Arc<Notify>,
        aborted: Arc<Notify>,
        release_abort: Arc<Notify>,
        abort_hits: Arc<AtomicUsize>,
        read_result: ShmReadResult,
    }

    #[tonic::async_trait]
    impl VllmEngine for DelayedShmDecodeStub {
        type GenerateStream = VllmGenStream;
        type SubscribeKvEventsStream = KvStream;
        type GetTokenizerStream = TokStream;

        async fn generate(
            &self,
            request: TonicRequest<vllm_proto::GenerateRequest>,
        ) -> Result<TonicResponse<Self::GenerateStream>, Status> {
            self.generate_hits.fetch_add(1, Ordering::SeqCst);
            let handles = collect_vllm_generate_request_shm_handles(&request.into_inner());
            let (tx, rx) = mpsc::channel(2);
            let release_read = Arc::clone(&self.release_read);
            let read_done = Arc::clone(&self.read_done);
            let release_close = Arc::clone(&self.release_close);
            let read_result = Arc::clone(&self.read_result);
            #[expect(clippy::disallowed_methods, reason = "test-only delayed decode worker")]
            tokio::spawn(async move {
                release_read.notified().await;
                let res = handles
                    .first()
                    .ok_or_else(|| "missing handle".to_owned())
                    .and_then(|h| {
                        fs::read(Path::new("/dev/shm").join(&h.name))
                            .map_err(|e| format!("read {}: {e}", h.name))
                    });
                *read_result.lock().unwrap_or_else(PoisonError::into_inner) = Some(res);
                read_done.notify_one();
                let first = vllm_proto::GenerateResponse {
                    response: Some(vllm_proto::generate_response::Response::Complete(
                        vllm_proto::GenerateComplete {
                            output_ids: vec![7],
                            finish_reason: "stop".to_owned(),
                            prompt_tokens: 2,
                            completion_tokens: 1,
                            ..Default::default()
                        },
                    )),
                };
                let _ = tx.send(Ok(first)).await;
                release_close.notified().await;
            });
            let stream = futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            });
            Ok(TonicResponse::new(Box::pin(stream)))
        }

        async fn embed(
            &self,
            _: TonicRequest<vllm_proto::EmbedRequest>,
        ) -> Result<TonicResponse<vllm_proto::EmbedResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn health_check(
            &self,
            _: TonicRequest<vllm_proto::HealthCheckRequest>,
        ) -> Result<TonicResponse<vllm_proto::HealthCheckResponse>, Status> {
            Ok(TonicResponse::new(vllm_proto::HealthCheckResponse {
                healthy: true,
                message: "ok".to_owned(),
            }))
        }

        async fn abort(
            &self,
            _: TonicRequest<vllm_proto::AbortRequest>,
        ) -> Result<TonicResponse<vllm_proto::AbortResponse>, Status> {
            self.abort_hits.fetch_add(1, Ordering::SeqCst);
            self.aborted.notify_one();
            self.release_abort.notified().await;
            Ok(TonicResponse::new(vllm_proto::AbortResponse {}))
        }

        async fn flush_cache(
            &self,
            _: TonicRequest<common::FlushCacheRequest>,
        ) -> Result<TonicResponse<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn start_profile(
            &self,
            _: TonicRequest<common::StartProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn stop_profile(
            &self,
            _: TonicRequest<common::StopProfileRequest>,
        ) -> Result<TonicResponse<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_model_info(
            &self,
            _: TonicRequest<vllm_proto::GetModelInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_server_info(
            &self,
            _: TonicRequest<vllm_proto::GetServerInfoRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_loads(
            &self,
            _: TonicRequest<vllm_proto::GetLoadsRequest>,
        ) -> Result<TonicResponse<vllm_proto::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn get_tokenizer(
            &self,
            _: TonicRequest<common::GetTokenizerRequest>,
        ) -> Result<TonicResponse<Self::GetTokenizerStream>, Status> {
            Err(Status::unimplemented("unused"))
        }

        async fn subscribe_kv_events(
            &self,
            _: TonicRequest<common::SubscribeKvEventsRequest>,
        ) -> Result<TonicResponse<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("unused"))
        }
    }

    const MODEL: &str = "vllm-local-timeout-deferred-shm";
    let prefill_stub = DelayedShmDecodeStub {
        generate_hits: Arc::new(AtomicUsize::new(0)),
        release_read: Arc::new(Notify::new()),
        read_done: Arc::new(Notify::new()),
        release_close: Arc::new(Notify::new()),
        aborted: Arc::new(Notify::new()),
        release_abort: Arc::new(Notify::new()),
        abort_hits: Arc::new(AtomicUsize::new(0)),
        read_result: Arc::new(Mutex::new(None)),
    };
    let (prefill_addr, prefill_srv) = serve_on_loopback(
        Server::builder().add_service(VllmEngineServer::new(prefill_stub.clone())),
    )
    .await;
    let stub = DelayedShmDecodeStub {
        generate_hits: Arc::new(AtomicUsize::new(0)),
        release_read: Arc::new(Notify::new()),
        read_done: Arc::new(Notify::new()),
        release_close: Arc::new(Notify::new()),
        aborted: Arc::new(Notify::new()),
        release_abort: Arc::new(Notify::new()),
        abort_hits: Arc::new(AtomicUsize::new(0)),
        read_result: Arc::new(Mutex::new(None)),
    };
    let (decode_addr, decode_srv) =
        serve_on_loopback(Server::builder().add_service(VllmEngineServer::new(stub.clone()))).await;

    let registry = Arc::new(WorkerRegistry::new());
    let prefill: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", prefill_addr.port()))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .bootstrap_port(Some(8998))
            .kv_connector(NIXL_CONNECTOR)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    let decode: Arc<dyn Worker> = {
        let w = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", decode_addr.port()))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry.register(prefill);
    registry.register(decode);

    let payload = [4_u8, 5, 6, 7];
    let handle = write_tokenspeed_shm_with(payload.len(), |b| {
        b.copy_from_slice(&payload);
        Ok(())
    })
    .expect("stage /dev/shm");
    let shm_path = Path::new("/dev/shm").join(&handle.name);
    let mut panic_guard = CleanupOnPanic(Some(shm_path.clone()));

    let policies = Arc::new(engine_registry());
    stock_engine_on(&policies, "round_robin");
    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        policies,
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(Duration::from_millis(150));
    let pipeline = build_completion_with_build_stage(Mode::PrefillDecode, &deps, |inner| {
        Box::new(AttachVllmShmStage { inner, handle })
    });

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    tokenizer_registry
        .load("tok", MODEL, "test", || async move { Ok(tokenizer) })
        .await
        .expect("load mock tokenizer");
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&registry),
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    });

    let request: Arc<CompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "prompt": "hello world",
            "max_tokens": 4,
            "n": 2,
            "stream": false,
        }))
        .expect("valid completion request"),
    );
    let retry = RetryConfig {
        max_retries: 1,
        initial_backoff_ms: 1,
        max_backoff_ms: 1,
        ..Default::default()
    };
    let response = tokio::time::timeout(
        CASE_CAP,
        pipeline.execute_completion(
            request,
            None,
            MODEL.to_owned(),
            components,
            None,
            None,
            Some(&retry),
        ),
    )
    .await
    .expect("local request timeout must bound execute_completion");

    assert_eq!(
        prefill_stub.generate_hits.load(Ordering::SeqCst),
        0,
        "n=2 must skip prefill"
    );
    assert_eq!(
        stub.generate_hits.load(Ordering::SeqCst),
        1,
        "decode worker must have accepted the RPC"
    );
    assert_eq!(
        response.status(),
        StatusCode::GATEWAY_TIMEOUT,
        "local request timeout must return 504"
    );
    assert!(
        shm_path.exists(),
        "local request timeout must retain /dev/shm while deferred decode cleanup is pending"
    );
    assert_eq!(
        stub.abort_hits.load(Ordering::SeqCst),
        0,
        "abort must stay deferred until the first decode item arrives"
    );

    stub.release_read.notify_one();
    tokio::time::timeout(Duration::from_secs(5), stub.read_done.notified())
        .await
        .expect("decode worker read /dev/shm");
    assert_eq!(
        stub.read_result
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone(),
        Some(Ok(payload.to_vec())),
        "accepted decode must read intact /dev/shm bytes after gateway timeout"
    );

    tokio::time::timeout(Duration::from_secs(5), stub.aborted.notified())
        .await
        .expect("deferred cleanup sent abort after first item");
    assert!(
        shm_path.exists(),
        "/dev/shm must remain held until deferred abort and drain finish"
    );

    stub.release_abort.notify_one();
    stub.release_close.notify_one();
    let reclaimed = tokio::time::timeout(Duration::from_secs(5), async {
        while shm_path.exists() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    assert!(
        reclaimed.is_ok(),
        "/dev/shm must be reclaimed once deferred abort and drain finish"
    );
    panic_guard.0 = None;
    prefill_srv.abort();
    decode_srv.abort();
}

#[tokio::test]
async fn an_embedding_request_of_another_runtime_is_refused_by_the_dispatch_by_name() {
    use smg_grpc_client::sglang_proto;

    use crate::routers::grpc::{client::GrpcClient, proto_wrapper::ProtoEmbedRequest};

    type Make = fn() -> ProtoEmbedRequest;

    let scheduler = GatedScheduler::default();
    let calls = Arc::clone(&scheduler.calls);
    let port = spawn_stub(scheduler).await;
    let url = format!("http://127.0.0.1:{port}");
    let requests: [(&str, Make); 2] = [
        ("sglang", || {
            ProtoEmbedRequest::Sglang(Box::<sglang_proto::EmbedRequest>::default())
        }),
        ("vllm", || {
            ProtoEmbedRequest::Vllm(Box::<vllm_proto::EmbedRequest>::default())
        }),
    ];
    for (of, request) in requests {
        for to in ["sglang", "vllm", "trtllm", "mlx", "tokenspeed"]
            .into_iter()
            .filter(|to| *to != of)
        {
            let client = GrpcClient::connect(&url, to)
                .await
                .expect("the stub's listener connects");
            let Err(status) = client.embed(request()).await else {
                panic!("a {of} embedding request was dispatched to a {to} worker");
            };
            let words = match to {
                "mlx" => "MLX backend does not support embedding".to_string(),
                "tokenspeed" => "TokenSpeed backend does not support embedding".to_string(),
                _ => format!("a {of} embedding request cannot be sent to a {to} worker"),
            };
            assert_eq!(status.code(), tonic::Code::Unimplemented, "{of} to {to}");
            assert_eq!(status.message(), words);
            assert_eq!(
                status.http_status(),
                http::StatusCode::NOT_IMPLEMENTED,
                "{of} to {to}"
            );
        }
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "nothing reaches the worker"
    );
}

fn grpc_preempt_spec(timeout_ms: u32) -> smg_grand_central::document::PolicySpec {
    serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        {
                            "priority": 0,
                            "size": 4,
                            "timeout_ms": timeout_ms,
                            "preemptible": "before_first_byte"
                        },
                        { "size": 4, "timeout_ms": timeout_ms, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("preemption spec")
}

fn interactive_headers() -> http::HeaderMap {
    use http::header::HeaderName;
    let mut headers = http::HeaderMap::new();
    headers.insert(
        HeaderName::from_static("x-smg-priority"),
        http::HeaderValue::from_static("interactive"),
    );
    headers
}

fn engine_metric_total(policies: &PolicyRegistry, prefix: &str) -> u64 {
    let Some(engine) = policies.engine() else {
        return 0;
    };
    let mut text = String::new();
    engine.render_series(&mut text);
    text.lines()
        .filter(|line| line.starts_with(prefix))
        .filter_map(|line| {
            line.split_whitespace()
                .last()?
                .split('.')
                .next()?
                .parse::<u64>()
                .ok()
        })
        .sum()
}

#[derive(Default)]
struct CountingRateLimitBackend {
    settle_calls: AtomicUsize,
    close_calls: AtomicUsize,
    abandon_calls: AtomicUsize,
}

#[async_trait::async_trait]
impl crate::rate_limit::RateLimitBackend for CountingRateLimitBackend {
    async fn reserve(
        &self,
        _request: crate::rate_limit::ReserveRequest<'_>,
    ) -> crate::rate_limit::ReserveOutcome {
        crate::rate_limit::ReserveOutcome::Admitted
    }

    async fn settle_success(&self, _request_charge_id: uuid::Uuid, _usage: UsageSettlement) {
        self.settle_calls.fetch_add(1, Ordering::SeqCst);
    }

    async fn close_reserved_only(&self, _request_charge_id: uuid::Uuid) {
        self.close_calls.fetch_add(1, Ordering::SeqCst);
    }

    async fn abandon(&self, _request_charge_id: uuid::Uuid) {
        self.abandon_calls.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn before_first_byte_preempted_grpc_victim_requeues_and_completes_200_without_charging_breaker(
) {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        rate_limit::{RateLimitBackend, RateLimitManager},
        routers::common::{
            placement::{
                self,
                hold::{engine_under, until},
                tests::engine_registry,
            },
            rate_limit_cell::RateLimitCell,
        },
        tenant::TenantKey,
    };

    let spec = grpc_preempt_spec(30_000);
    for streaming in [false, true] {
        let arrived = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let port = spawn_stub(GatedScheduler {
            call_gates: vec![(0, Arc::clone(&arrived), Arc::clone(&release), true)],
            seen_request_ids: Arc::clone(&seen),
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        })
        .await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker = register_worker_with_breaker(&registry, port, 1);
        let policies = Arc::new(engine_registry());
        let engine = engine_under(&registry, &spec);
        policies.set_engine(engine);
        tokio::task::yield_now().await;

        let rl_backend = Arc::new(CountingRateLimitBackend::default());
        let rate_limit_manager = Arc::new(RateLimitManager::new(
            Arc::clone(&rl_backend) as Arc<dyn RateLimitBackend>
        ));

        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            None,
            Some(rate_limit_manager),
            Duration::from_secs(60),
        );
        let pipeline = Arc::new(
            RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
                .expect("completion pipeline"),
        );
        let comps = components(Arc::clone(&registry)).await;

        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let low_pipeline = Arc::clone(&pipeline);
        let low_policies = Arc::clone(&policies);
        let low_comps = Arc::clone(&comps);
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim request driven by this test"
        )]
        let low = tokio::spawn(async move {
            let tenant = TenantRequestMeta::new(TenantKey::new("low"));
            let low_cell = Arc::new(RateLimitCell::new());
            let retry = fast_retry_config(1);
            let work = placement::watched(
                &low_policies,
                low_pipeline.execute_completion(
                    completion_request(streaming),
                    None,
                    MODEL.to_string(),
                    low_comps,
                    Some(tenant),
                    Some(low_cell),
                    Some(&retry),
                ),
            );
            let mut work = std::pin::pin!(work);
            std::future::poll_fn(|cx| {
                metrics::with_local_recorder(&recorder, || work.as_mut().poll(cx))
            })
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("victim reaches gRPC worker");
        first_response_read(&worker).await;

        let high_tenant = TenantRequestMeta::new(TenantKey::new("high"));
        let high_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &policies,
                pipeline.execute_completion(
                    completion_request(false),
                    Some(interactive_headers()),
                    MODEL.to_string(),
                    Arc::clone(&comps),
                    Some(high_tenant),
                    None,
                    Some(&fast_retry_config(1)),
                ),
            ),
        )
        .await
        .expect("high completes after preempting gRPC victim");
        assert_eq!(
            high_answer.status(),
            http::StatusCode::OK,
            "streaming={streaming}"
        );

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("requeued gRPC victim completes")
            .expect("low task");
        assert_eq!(
            low_answer.status(),
            http::StatusCode::OK,
            "gRPC victim must requeue and complete 200 (streaming={streaming})"
        );
        let body = axum::body::to_bytes(low_answer.into_body(), usize::MAX)
            .await
            .expect("drain gRPC victim body");
        let text = String::from_utf8_lossy(&body);
        if streaming {
            assert!(text.contains("data: [DONE]"), "{text}");
        } else {
            assert!(text.contains("\"choices\""), "{text}");
        }

        tokio::task::yield_now().await;
        assert_eq!(
            rl_backend.settle_calls.load(Ordering::SeqCst),
            1,
            "requeued victim must settle its reservation once (streaming={streaming})"
        );
        assert_eq!(
            rl_backend.close_calls.load(Ordering::SeqCst),
            0,
            "evicted attempt must not close the reclaimed reservation (streaming={streaming})"
        );
        assert_eq!(
            rl_backend.abandon_calls.load(Ordering::SeqCst),
            0,
            "evicted attempt must not abandon the reclaimed reservation (streaming={streaming})"
        );

        let first_id = seen.lock().unwrap_or_else(PoisonError::into_inner)[0].clone();
        until("evicted gRPC call aborted on worker", || {
            aborted
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&first_id)
        })
        .await;
        assert_eq!(
            seen.lock().unwrap_or_else(PoisonError::into_inner).len(),
            3,
            "victim1 + high + victim2 (streaming={streaming})"
        );
        assert_eq!(
            engine_metric_total(&policies, "smg_policy_admission_preempted_total{"),
            1
        );
        assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
        let rendered = handle.render();
        assert!(
            !rendered
                .lines()
                .any(|line| line.starts_with("smg_worker_errors_total{")),
            "preemption must not charge gRPC worker errors:\n{rendered}"
        );
        release.notify_waiters();
    }
}

#[tokio::test]
async fn post_first_byte_grpc_stream_is_never_preempted_or_requeued() {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        routers::common::placement::{
            self,
            hold::{engine_under, until},
            tests::engine_registry,
        },
        tenant::TenantKey,
    };

    let sent_first = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        call_gates: vec![(0, Arc::clone(&sent_first), Arc::clone(&release), true)],
        chunk_token_id: Some(1),
        seen_request_ids: Arc::clone(&seen),
        ..Default::default()
    })
    .await;
    let registry = Arc::new(WorkerRegistry::new());
    register_worker_with_breaker(&registry, port, 5);
    let policies = Arc::new(engine_registry());
    policies.set_engine(engine_under(&registry, &grpc_preempt_spec(30_000)));
    tokio::task::yield_now().await;

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
            .expect("completion pipeline"),
    );
    let comps = components(Arc::clone(&registry)).await;

    let low_answer = tokio::time::timeout(
        Duration::from_secs(5),
        placement::watched(
            &policies,
            pipeline.execute_completion(
                completion_request(true),
                None,
                MODEL.to_string(),
                Arc::clone(&comps),
                Some(TenantRequestMeta::new(TenantKey::new("low"))),
                None,
                Some(&fast_retry_config(1)),
            ),
        ),
    )
    .await
    .expect("first SSE frame commits response");
    assert_eq!(low_answer.status(), http::StatusCode::OK);
    tokio::time::timeout(Duration::from_secs(5), sent_first.notified())
        .await
        .expect("worker emitted frame 0");

    let high_pipeline = Arc::clone(&pipeline);
    let high_policies = Arc::clone(&policies);
    let high_comps = Arc::clone(&comps);
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent arrival driven by this test"
    )]
    let high = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &high_policies,
            high_pipeline.execute_completion(
                completion_request(false),
                Some(interactive_headers()),
                MODEL.to_string(),
                high_comps,
                Some(TenantRequestMeta::new(TenantKey::new("high"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    until("high waits in queue behind committed stream", || {
        engine_metric_total(&policies, "smg_policy_admission_held{") == 1
    })
    .await;
    assert_eq!(
        engine_metric_total(&policies, "smg_policy_admission_preempted_total{"),
        0
    );

    release.notify_one();
    let body = axum::body::to_bytes(low_answer.into_body(), usize::MAX)
        .await
        .expect("low stream completes");
    assert!(String::from_utf8_lossy(&body).contains("data: [DONE]"));

    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high finishes after low stream")
        .expect("high task");
    assert_eq!(high_answer.status(), http::StatusCode::OK);
    assert_eq!(seen.lock().unwrap_or_else(PoisonError::into_inner).len(), 2);
}

#[tokio::test]
async fn requeued_grpc_victim_client_disconnect_releases_ticket() {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        rate_limit::{RateLimitBackend, RateLimitManager},
        routers::common::{
            placement::{
                self,
                hold::{engine_under, until},
                tests::engine_registry,
            },
            rate_limit_cell::RateLimitCell,
        },
        tenant::TenantKey,
    };

    for streaming in [false, true] {
        let (a0, r0) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let (a1, r1) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let port = spawn_stub(GatedScheduler {
            call_gates: vec![
                (0, Arc::clone(&a0), Arc::clone(&r0), true),
                (1, Arc::clone(&a1), Arc::clone(&r1), false),
            ],
            seen_request_ids: Arc::clone(&seen),
            ..Default::default()
        })
        .await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker = register_worker_with_breaker(&registry, port, 5);
        let policies = Arc::new(engine_registry());
        policies.set_engine(engine_under(&registry, &grpc_preempt_spec(30_000)));
        tokio::task::yield_now().await;

        let rl_backend = Arc::new(CountingRateLimitBackend::default());
        let rate_limit_manager = Arc::new(RateLimitManager::new(
            Arc::clone(&rl_backend) as Arc<dyn RateLimitBackend>
        ));
        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            None,
            Some(rate_limit_manager),
            Duration::from_secs(60),
        );
        let pipeline = Arc::new(
            RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
                .expect("completion pipeline"),
        );
        let comps = components(Arc::clone(&registry)).await;

        let (lp, lpol, lc) = (
            Arc::clone(&pipeline),
            Arc::clone(&policies),
            Arc::clone(&comps),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim aborted to simulate client disconnect"
        )]
        let low = tokio::spawn(async move {
            let retry = fast_retry_config(1);
            let low_cell = Arc::new(RateLimitCell::new());
            placement::watched(
                &lpol,
                lp.execute_completion(
                    completion_request(streaming),
                    None,
                    MODEL.to_string(),
                    lc,
                    Some(TenantRequestMeta::new(TenantKey::new("low"))),
                    Some(low_cell),
                    Some(&retry),
                ),
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), a0.notified())
            .await
            .expect("victim reaches worker");
        first_response_read(&worker).await;

        let (hp, hpol, hc) = (
            Arc::clone(&pipeline),
            Arc::clone(&policies),
            Arc::clone(&comps),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent preemptor held while victim waits in requeue"
        )]
        let high = tokio::spawn(async move {
            let retry = fast_retry_config(1);
            placement::watched(
                &hpol,
                hp.execute_completion(
                    completion_request(false),
                    Some(interactive_headers()),
                    MODEL.to_string(),
                    hc,
                    Some(TenantRequestMeta::new(TenantKey::new("high"))),
                    None,
                    Some(&retry),
                ),
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), a1.notified())
            .await
            .expect("high takes worker slot");
        until("requeued victim is held in queue", || {
            engine_metric_total(&policies, "smg_policy_admission_held{") == 1
        })
        .await;

        low.abort();
        assert!(
            matches!(low.await, Err(err) if err.is_cancelled()),
            "streaming={streaming}"
        );
        until("disconnected victim gives up its put-back ticket", || {
            engine_metric_total(&policies, "smg_policy_admission_held{") == 0
        })
        .await;
        until(
            "disconnected victim abandons its rate-limit reservation",
            || rl_backend.abandon_calls.load(Ordering::SeqCst) == 1,
        )
        .await;
        assert_eq!(
            rl_backend.settle_calls.load(Ordering::SeqCst),
            0,
            "streaming={streaming}"
        );
        assert_eq!(
            rl_backend.close_calls.load(Ordering::SeqCst),
            0,
            "streaming={streaming}"
        );

        r1.notify_one();
        let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
            .await
            .expect("high finishes")
            .expect("high task");
        assert_eq!(high_answer.status(), http::StatusCode::OK);
        assert_eq!(seen.lock().unwrap_or_else(PoisonError::into_inner).len(), 2);
        r0.notify_waiters();
    }
}

#[tokio::test]
async fn requeued_grpc_victim_expires_with_429_when_queue_timeout_elapses() {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        routers::{
            common::placement::{self, hold::engine_under, tests::engine_registry},
            error::extract_error_code_from_response,
        },
        tenant::TenantKey,
    };

    let (a0, r0) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (a1, r1) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let port = spawn_stub(GatedScheduler {
        call_gates: vec![
            (0, Arc::clone(&a0), Arc::clone(&r0), false),
            (1, Arc::clone(&a1), Arc::clone(&r1), false),
        ],
        ..Default::default()
    })
    .await;
    let registry = Arc::new(WorkerRegistry::new());
    register_worker_with_breaker(&registry, port, 5);
    let policies = Arc::new(engine_registry());
    policies.set_engine(engine_under(&registry, &grpc_preempt_spec(150)));
    tokio::task::yield_now().await;

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
            .expect("completion pipeline"),
    );
    let comps = components(Arc::clone(&registry)).await;

    let (lp, lpol, lc) = (
        Arc::clone(&pipeline),
        Arc::clone(&policies),
        Arc::clone(&comps),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent victim driven by this test"
    )]
    let low = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &lpol,
            lp.execute_completion(
                completion_request(false),
                None,
                MODEL.to_string(),
                lc,
                Some(TenantRequestMeta::new(TenantKey::new("low"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), a0.notified())
        .await
        .expect("victim reaches worker");

    let (hp, hpol, hc) = (
        Arc::clone(&pipeline),
        Arc::clone(&policies),
        Arc::clone(&comps),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent preemptor holds slot past victim queue timeout"
    )]
    let high = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &hpol,
            hp.execute_completion(
                completion_request(false),
                Some(interactive_headers()),
                MODEL.to_string(),
                hc,
                Some(TenantRequestMeta::new(TenantKey::new("high"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), a1.notified())
        .await
        .expect("high takes worker slot");

    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("requeued victim expires at timeout_ms")
        .expect("low task");
    assert_eq!(low_answer.status(), http::StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&low_answer),
        placement::HOLD_TIMEOUT_CODE
    );
    assert_eq!(
        low_answer
            .headers()
            .get(http::header::RETRY_AFTER)
            .map(http::HeaderValue::as_bytes),
        Some(b"1".as_slice())
    );

    r1.notify_one();
    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high finishes")
        .expect("high task");
    assert_eq!(high_answer.status(), http::StatusCode::OK);
    r0.notify_waiters();
}

#[tokio::test]
async fn requeued_grpc_victim_is_not_evicted_a_second_time() {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        routers::common::placement::{
            self,
            hold::{engine_under, until},
            tests::engine_registry,
        },
        tenant::TenantKey,
    };

    let (a0, r0) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (a2, r2) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let port = spawn_stub(GatedScheduler {
        call_gates: vec![
            (0, Arc::clone(&a0), Arc::clone(&r0), false),
            (2, Arc::clone(&a2), Arc::clone(&r2), false),
        ],
        ..Default::default()
    })
    .await;
    let registry = Arc::new(WorkerRegistry::new());
    register_worker_with_breaker(&registry, port, 5);
    let policies = Arc::new(engine_registry());
    policies.set_engine(engine_under(&registry, &grpc_preempt_spec(30_000)));
    tokio::task::yield_now().await;

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
            .expect("completion pipeline"),
    );
    let comps = components(Arc::clone(&registry)).await;

    let (lp, lpol, lc) = (
        Arc::clone(&pipeline),
        Arc::clone(&policies),
        Arc::clone(&comps),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent victim driven by this test"
    )]
    let low = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &lpol,
            lp.execute_completion(
                completion_request(false),
                None,
                MODEL.to_string(),
                lc,
                Some(TenantRequestMeta::new(TenantKey::new("low"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), a0.notified())
        .await
        .expect("victim attempt 1 reaches worker");

    let high1 = placement::watched(
        &policies,
        pipeline.execute_completion(
            completion_request(false),
            Some(interactive_headers()),
            MODEL.to_string(),
            Arc::clone(&comps),
            Some(TenantRequestMeta::new(TenantKey::new("high1"))),
            None,
            Some(&fast_retry_config(1)),
        ),
    )
    .await;
    assert_eq!(high1.status(), http::StatusCode::OK);

    tokio::time::timeout(Duration::from_secs(5), a2.notified())
        .await
        .expect("requeued victim attempt 2 reaches worker");

    let (hp, hpol, hc) = (
        Arc::clone(&pipeline),
        Arc::clone(&policies),
        Arc::clone(&comps),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent second interactive arrival driven by this test"
    )]
    let high2 = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &hpol,
            hp.execute_completion(
                completion_request(false),
                Some(interactive_headers()),
                MODEL.to_string(),
                hc,
                Some(TenantRequestMeta::new(TenantKey::new("high2"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    until(
        "second arrival waits behind protected requeued victim",
        || engine_metric_total(&policies, "smg_policy_admission_held{") == 1,
    )
    .await;
    assert_eq!(
        engine_metric_total(&policies, "smg_policy_admission_preempted_total{"),
        1,
        "requeued victim must never be evicted a second time"
    );

    r2.notify_one();
    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("victim finishes 200")
        .expect("low task");
    assert_eq!(low_answer.status(), http::StatusCode::OK);
    let high2_answer = tokio::time::timeout(Duration::from_secs(5), high2)
        .await
        .expect("high2 finishes 200")
        .expect("high2 task");
    assert_eq!(high2_answer.status(), http::StatusCode::OK);
    r0.notify_waiters();
}

#[tokio::test]
async fn run_ingress_takes_preemptible_so_ingress_eviction_requeues_instead_of_503() {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        routers::common::placement::{self, hold::engine_under, tests::engine_registry},
        tenant::TenantKey,
    };

    let port = spawn_stub(GatedScheduler::default()).await;
    let registry = Arc::new(WorkerRegistry::new());
    register_worker_with_breaker(&registry, port, 5);
    let policies = Arc::new(engine_registry());
    policies.set_engine(engine_under(&registry, &grpc_preempt_spec(30_000)));
    tokio::task::yield_now().await;

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
            .expect("completion pipeline"),
    );
    let comps = components(Arc::clone(&registry)).await;

    let low_pipeline = Arc::clone(&pipeline);
    let low_policies = Arc::clone(&policies);
    let low_comps = Arc::clone(&comps);
    let entered = Arc::new(Notify::new());
    let evicted = Arc::new(Notify::new());
    let (e_tx, e_rx) = (Arc::clone(&entered), Arc::clone(&evicted));
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent victim task verifying ingress preemption requeue"
    )]
    let low = tokio::spawn(async move {
        placement::watched(&low_policies, async {
            let mut ctx = RequestContext::for_completion(
                completion_request(false),
                None,
                MODEL.to_string(),
                low_comps,
            );
            ctx.input.tenant_request_meta = Some(TenantRequestMeta::new(TenantKey::new("low")));
            let (_build, wait) = low_pipeline
                .run_ingress(&mut ctx)
                .await
                .expect("ingress succeeds");
            assert!(wait.is_some(), "run_ingress took Preemptible");
            assert!(
                placement::take_preemptible().is_none(),
                "PUT_OUT drained before client acquisition and request building"
            );
            e_tx.notify_one();
            e_rx.notified().await;
            let never = std::pin::pin!(async {
                panic!("watch_attempt must not poll work when already evicted during ingress")
            });
            let turning = placement::watch_attempt(
                &low_policies,
                MODEL,
                RoutingPool::GrpcPipelineRegular,
                wait,
                never,
            )
            .await
            .expect_err("eviction during ingress yields a put-back Turning");
            drop(ctx);
            let hold = turning
                .await
                .expect("requeued victim receives hold once high completes");
            assert!(hold.stated().is_some());
            Response::default()
        })
        .await
    });

    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("victim completed run_ingress");
    let high_pipeline = Arc::clone(&pipeline);
    let high_policies = Arc::clone(&policies);
    let high_comps = Arc::clone(&comps);
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent preemptor evicting victim during ingress window"
    )]
    let high = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &high_policies,
            high_pipeline.execute_completion(
                completion_request(false),
                Some(interactive_headers()),
                MODEL.to_string(),
                high_comps,
                Some(TenantRequestMeta::new(TenantKey::new("high"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    placement::hold::until("high evicts victim before run_attempt starts", || {
        engine_metric_total(&policies, "smg_policy_admission_preempted_total{") == 1
    })
    .await;
    evicted.notify_one();

    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high completes")
        .expect("high task");
    assert_eq!(high_answer.status(), http::StatusCode::OK);
    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("victim requeues cleanly")
        .expect("low task");
    assert_eq!(low_answer.status(), http::StatusCode::OK);
}

#[test]
fn watch_attempt_holds_work_by_pin_ref_not_by_value() {
    use crate::routers::common::placement::{self, tests::engine_registry};

    let policies = engine_registry();
    let big = [0u8; 4096];
    let work = std::pin::pin!(async move {
        let _keep = big;
        Ok(None)
    });
    let watched = placement::watch_attempt(
        &policies,
        MODEL,
        RoutingPool::GrpcPipelineRegular,
        None,
        work,
    );
    let size = size_of_val(&watched);
    assert!(
        size < 2048,
        "watch_attempt must borrow pinned work instead of capturing it by value ({size} bytes)"
    );
}

#[tokio::test]
async fn client_rid_grpc_victim_returns_503_instead_of_requeueing_while_minted_rid_requeues() {
    use tokio::sync::Notify;

    use crate::{
        middleware::TenantRequestMeta,
        routers::{
            common::placement::{self, hold::engine_under, tests::engine_registry},
            error::extract_error_code_from_response,
        },
        tenant::TenantKey,
    };

    for explicit_rid in [Some("client-fixed-rid"), None] {
        let arrived = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let port = spawn_stub(GatedScheduler {
            call_gates: vec![(0, Arc::clone(&arrived), Arc::clone(&release), true)],
            seen_request_ids: Arc::clone(&seen),
            ..Default::default()
        })
        .await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker = register_worker_with_breaker(&registry, port, 5);
        let policies = Arc::new(engine_registry());
        policies.set_engine(engine_under(&registry, &grpc_preempt_spec(30_000)));
        tokio::task::yield_now().await;

        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = Arc::new(
            RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
                .expect("completion pipeline"),
        );
        let comps = components(Arc::clone(&registry)).await;

        let mut req_json = serde_json::json!({
            "model": MODEL,
            "prompt": "Hello world",
            "stream": false,
        });
        if let Some(rid) = explicit_rid {
            req_json["rid"] = serde_json::json!(rid);
        }
        let low_req: Arc<CompletionRequest> =
            Arc::new(serde_json::from_value(req_json).expect("completion request"));

        let (lp, lpol, lc) = (
            Arc::clone(&pipeline),
            Arc::clone(&policies),
            Arc::clone(&comps),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim request driven by this test"
        )]
        let low = tokio::spawn(async move {
            let retry = fast_retry_config(1);
            placement::watched(
                &lpol,
                lp.execute_completion(
                    low_req,
                    None,
                    MODEL.to_string(),
                    lc,
                    Some(TenantRequestMeta::new(TenantKey::new("low"))),
                    None,
                    Some(&retry),
                ),
            )
            .await
        });

        tokio::time::timeout(Duration::from_secs(5), arrived.notified())
            .await
            .expect("victim reaches gRPC worker");
        first_response_read(&worker).await;

        let high_answer = tokio::time::timeout(
            Duration::from_secs(5),
            placement::watched(
                &policies,
                pipeline.execute_completion(
                    completion_request(false),
                    Some(interactive_headers()),
                    MODEL.to_string(),
                    Arc::clone(&comps),
                    Some(TenantRequestMeta::new(TenantKey::new("high"))),
                    None,
                    Some(&fast_retry_config(1)),
                ),
            ),
        )
        .await
        .expect("high completes after preempting victim");
        assert_eq!(high_answer.status(), http::StatusCode::OK);

        let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
            .await
            .expect("victim completes")
            .expect("low task");
        let ids = seen.lock().unwrap_or_else(PoisonError::into_inner).clone();
        if let Some(rid) = explicit_rid {
            assert_eq!(
                low_answer.status(),
                http::StatusCode::SERVICE_UNAVAILABLE,
                "explicit client rid must return 503 instead of re-queueing under the same rid"
            );
            assert_eq!(
                extract_error_code_from_response(&low_answer),
                placement::PREEMPTED_CODE
            );
            assert_eq!(
                low_answer
                    .headers()
                    .get("x-smg-preempted")
                    .map(http::HeaderValue::as_bytes),
                Some(b"true".as_slice())
            );
            assert_eq!(
                low_answer
                    .headers()
                    .get(http::header::RETRY_AFTER)
                    .map(http::HeaderValue::as_bytes),
                Some(b"1".as_slice())
            );
            assert_eq!(ids.len(), 2, "victim1 + high only: {ids:?}");
            assert_eq!(ids[0], rid);
        } else {
            assert_eq!(
                low_answer.status(),
                http::StatusCode::OK,
                "minted-id request without client rid must re-queue and complete 200"
            );
            assert_eq!(ids.len(), 3, "victim1 + high + victim2: {ids:?}");
            assert_ne!(
                ids[0], ids[2],
                "re-queued attempt must send a fresh engine id: {ids:?}"
            );
        }
        release.notify_waiters();
    }
}

#[test]
fn id_stamp_is_stable_classifies_all_variants() {
    use helpers::{BatchIdStamp, IdStamp};

    assert!(IdStamp::Exact.is_stable());
    assert!(IdStamp::Batch(BatchIdStamp {
        stable_shared: Some("rid-1".to_string()),
        prefix: "cmpl-",
        unique_subs: false,
    })
    .is_stable());
    assert!(!IdStamp::Batch(BatchIdStamp {
        stable_shared: Some("rid-1".to_string()),
        prefix: "cmpl-",
        unique_subs: true,
    })
    .is_stable());
    assert!(!IdStamp::Batch(BatchIdStamp {
        stable_shared: None,
        prefix: "cmpl-",
        unique_subs: false,
    })
    .is_stable());
    assert!(!IdStamp::Suffixed { base_len: 5 }.is_stable());
    assert!(!IdStamp::Minted { prefix: "cmpl-" }.is_stable());
}

#[derive(Debug)]
struct NoopGatewayRouter(&'static str);

#[async_trait::async_trait]
impl crate::routers::RouterTrait for NoopGatewayRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        self.0
    }
}

#[tokio::test]
async fn requeued_grpc_victim_arms_single_pool_hold_and_exits_when_last_grpc_worker_leaves_with_full_http_pool(
) {
    use openai_protocol::worker::WorkerStatus;
    use smg_grand_central::engine::{DecisionEngine, Phase};
    use smg_worker::test_support::no_health_check;
    use tokio::sync::Notify;

    use crate::{
        routers::{
            common::placement::{
                hold::{engine_under, until},
                tests::engine_registry,
            },
            error::extract_error_code_from_response,
            factory::router_ids,
            gateway::Gateway,
        },
        tenant::TenantKey,
    };

    let (a0, r0) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let (a1, r1) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let aborted = Arc::new(Mutex::new(Vec::new()));
    let port = spawn_stub(GatedScheduler {
        call_gates: vec![
            (0, Arc::clone(&a0), Arc::clone(&r0), true),
            (1, Arc::clone(&a1), Arc::clone(&r1), false),
        ],
        seen_request_ids: Arc::clone(&seen),
        aborted_request_ids: Arc::clone(&aborted),
        ..Default::default()
    })
    .await;

    let registry = Arc::new(WorkerRegistry::new());
    let grpc_worker = register_worker_with_breaker(&registry, port, 5);
    let http_worker = BasicWorkerBuilder::new("http://127.0.0.1:19721")
        .connection_mode(ConnectionMode::Http)
        .worker_type(WorkerType::Regular)
        .runtime_type(RuntimeType::Sglang)
        .models(vec![ModelCard::new(MODEL)])
        .status(WorkerStatus::Ready)
        .health_config(no_health_check())
        .build();
    registry
        .register(Arc::new(http_worker))
        .expect("register HTTP regular worker");

    let policies = Arc::new(engine_registry());
    let engine = engine_under(&registry, &grpc_preempt_spec(60_000));
    policies.set_engine(engine);
    let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
    gateway.register_router(
        router_ids::HTTP_REGULAR,
        Arc::new(NoopGatewayRouter("http")),
    );
    gateway.register_router(
        router_ids::GRPC_REGULAR,
        Arc::new(NoopGatewayRouter("grpc")),
    );
    gateway.hand_lists();
    tokio::task::yield_now().await;

    let http_full = placement::select_single(
        &registry,
        &policies,
        MODEL,
        RoutingPool::HttpRegular,
        None,
        placement::PlacementInputs::default(),
        placement::Stated::nothing,
    )
    .expect("fill surviving HTTP regular worker")
    .into_guard(None);
    assert_eq!(policies.single_pool_holds().tracked(), (0, 0));

    let deps = PipelineDeps::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
            .expect("completion pipeline"),
    );
    let comps = components(Arc::clone(&registry)).await;

    let (lp, lpol, lc) = (
        Arc::clone(&pipeline),
        Arc::clone(&policies),
        Arc::clone(&comps),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent victim task verifying SinglePoolHold across requeue wait"
    )]
    let low = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &lpol,
            lp.execute_completion(
                completion_request(false),
                None,
                MODEL.to_string(),
                lc,
                Some(TenantRequestMeta::new(TenantKey::new("low"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), a0.notified())
        .await
        .expect("victim reaches gRPC worker");
    first_response_read(&grpc_worker).await;

    let (hp, hpol, hc) = (
        Arc::clone(&pipeline),
        Arc::clone(&policies),
        Arc::clone(&comps),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "concurrent preemptor holding gRPC slot while victim waits"
    )]
    let high = tokio::spawn(async move {
        let retry = fast_retry_config(1);
        placement::watched(
            &hpol,
            hp.execute_completion(
                completion_request(false),
                Some(interactive_headers()),
                MODEL.to_string(),
                hc,
                Some(TenantRequestMeta::new(TenantKey::new("high"))),
                None,
                Some(&retry),
            ),
        )
        .await
    });
    tokio::time::timeout(Duration::from_secs(5), a1.notified())
        .await
        .expect("high takes gRPC worker slot");
    until("requeued victim is held in queue", || {
        engine_metric_total(&policies, "smg_policy_admission_held{") == 1
    })
    .await;
    let first_id = seen.lock().unwrap_or_else(PoisonError::into_inner)[0].clone();
    until("evicted victim aborted its gRPC stream after evict", || {
        aborted
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .contains(&first_id)
    })
    .await;

    assert_eq!(
        policies.single_pool_holds().tracked(),
        (1, 1),
        "evict must arm SinglePoolHold while requeued gRPC victim waits"
    );
    assert!(policies
        .single_pool_holds()
        .has_other(MODEL, RoutingPool::HttpRegular));
    assert!(!policies
        .single_pool_holds()
        .has_other(MODEL, RoutingPool::GrpcPipelineRegular));

    registry
        .remove_by_url(grpc_worker.url())
        .expect("remove sole gRPC worker");
    gateway.single_lists().pools_of(MODEL, &mut |phase, _| {
        panic!("requeued gRPC hold must withhold HttpRegular, got {phase:?}");
    });
    engine.sweep(Instant::now());

    let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
        .await
        .expect("requeued victim must wake promptly for unlisted retry despite full HTTP pool")
        .expect("low task");
    assert_eq!(
        low_answer.status(),
        http::StatusCode::NOT_FOUND,
        "unlisted retry must report missing gRPC workers rather than 429 policy_hold_timeout"
    );
    assert_eq!(
        extract_error_code_from_response(&low_answer),
        "model_not_found"
    );
    assert_eq!(
        policies.single_pool_holds().tracked(),
        (0, 0),
        "SinglePoolHold must release when reselect finishes"
    );

    let mut resumed = Vec::new();
    gateway.single_lists().pools_of(MODEL, &mut |phase, lists| {
        resumed.push((phase, lists.len()));
    });
    assert_eq!(
        resumed,
        [(Phase::Single, 1)],
        "HttpRegular relisting must resume once requeued gRPC hold ends"
    );

    r0.notify_waiters();
    r1.notify_waiters();
    let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
        .await
        .expect("high completes")
        .expect("high task");
    assert_eq!(high_answer.status(), http::StatusCode::OK);
    drop(http_full);
}

#[tokio::test]
async fn requeued_grpc_victim_releases_single_pool_hold_on_requeue_completion_and_disconnect() {
    use openai_protocol::worker::WorkerStatus;
    use smg_worker::test_support::no_health_check;
    use tokio::sync::Notify;

    use crate::{
        routers::{
            common::placement::{
                hold::{engine_under, until},
                tests::engine_registry,
            },
            factory::router_ids,
            gateway::Gateway,
        },
        tenant::TenantKey,
    };

    for disconnect in [false, true] {
        let (a0, r0) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let (a1, r1) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let aborted = Arc::new(Mutex::new(Vec::new()));
        let port = spawn_stub(GatedScheduler {
            call_gates: vec![
                (0, Arc::clone(&a0), Arc::clone(&r0), true),
                (1, Arc::clone(&a1), Arc::clone(&r1), false),
            ],
            seen_request_ids: Arc::clone(&seen),
            aborted_request_ids: Arc::clone(&aborted),
            ..Default::default()
        })
        .await;

        let registry = Arc::new(WorkerRegistry::new());
        let grpc_worker = register_worker_with_breaker(&registry, port, 5);
        let http_worker = BasicWorkerBuilder::new("http://127.0.0.1:19722")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .models(vec![ModelCard::new(MODEL)])
            .status(WorkerStatus::Ready)
            .health_config(no_health_check())
            .build();
        registry
            .register(Arc::new(http_worker))
            .expect("register HTTP regular worker");

        let policies = Arc::new(engine_registry());
        policies.set_engine(engine_under(&registry, &grpc_preempt_spec(60_000)));
        let gateway = Gateway::new(Arc::clone(&registry)).with_policies(Arc::clone(&policies));
        gateway.register_router(
            router_ids::HTTP_REGULAR,
            Arc::new(NoopGatewayRouter("http")),
        );
        gateway.register_router(
            router_ids::GRPC_REGULAR,
            Arc::new(NoopGatewayRouter("grpc")),
        );
        gateway.hand_lists();
        tokio::task::yield_now().await;

        let deps = PipelineDeps::new(
            Arc::clone(&registry),
            Arc::clone(&policies),
            None,
            None,
            Duration::from_secs(60),
        );
        let pipeline = Arc::new(
            RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
                .expect("completion pipeline"),
        );
        let comps = components(Arc::clone(&registry)).await;

        let (lp, lpol, lc) = (
            Arc::clone(&pipeline),
            Arc::clone(&policies),
            Arc::clone(&comps),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent victim task verifying SinglePoolHold cleanup"
        )]
        let low = tokio::spawn(async move {
            let retry = fast_retry_config(1);
            placement::watched(
                &lpol,
                lp.execute_completion(
                    completion_request(false),
                    None,
                    MODEL.to_string(),
                    lc,
                    Some(TenantRequestMeta::new(TenantKey::new("low"))),
                    None,
                    Some(&retry),
                ),
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), a0.notified())
            .await
            .expect("victim reaches gRPC worker");
        first_response_read(&grpc_worker).await;

        let (hp, hpol, hc) = (
            Arc::clone(&pipeline),
            Arc::clone(&policies),
            Arc::clone(&comps),
        );
        #[expect(
            clippy::disallowed_methods,
            reason = "concurrent preemptor holding gRPC slot while victim waits"
        )]
        let high = tokio::spawn(async move {
            let retry = fast_retry_config(1);
            placement::watched(
                &hpol,
                hp.execute_completion(
                    completion_request(false),
                    Some(interactive_headers()),
                    MODEL.to_string(),
                    hc,
                    Some(TenantRequestMeta::new(TenantKey::new("high"))),
                    None,
                    Some(&retry),
                ),
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), a1.notified())
            .await
            .expect("high takes gRPC worker slot");
        until("requeued victim is held in queue", || {
            engine_metric_total(&policies, "smg_policy_admission_held{") == 1
        })
        .await;
        let first_id = seen.lock().unwrap_or_else(PoisonError::into_inner)[0].clone();
        until("evicted victim aborted its gRPC stream after evict", || {
            aborted
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&first_id)
        })
        .await;

        assert_eq!(
            policies.single_pool_holds().tracked(),
            (1, 1),
            "disconnect={disconnect}"
        );

        if disconnect {
            low.abort();
            assert!(matches!(low.await, Err(err) if err.is_cancelled()));
            until("disconnected victim releases its ticket", || {
                engine_metric_total(&policies, "smg_policy_admission_held{") == 0
            })
            .await;
            assert_eq!(
                policies.single_pool_holds().tracked(),
                (0, 0),
                "aborted Turning must release SinglePoolHold"
            );
            r0.notify_waiters();
            r1.notify_waiters();
            let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
                .await
                .expect("high completes")
                .expect("high task");
            assert_eq!(high_answer.status(), http::StatusCode::OK);
        } else {
            r0.notify_waiters();
            r1.notify_waiters();
            let high_answer = tokio::time::timeout(Duration::from_secs(5), high)
                .await
                .expect("high completes")
                .expect("high task");
            assert_eq!(high_answer.status(), http::StatusCode::OK);
            let low_answer = tokio::time::timeout(Duration::from_secs(5), low)
                .await
                .expect("requeued victim completes")
                .expect("low task");
            assert_eq!(low_answer.status(), http::StatusCode::OK);
            assert_eq!(
                policies.single_pool_holds().tracked(),
                (0, 0),
                "placed requeued victim must release SinglePoolHold"
            );
        }
    }
}
