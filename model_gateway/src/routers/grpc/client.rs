use std::sync::Arc;

use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    messages::CreateMessageRequest, worker::WorkerLoadResponse,
};
use smg_grpc_client::{
    common_proto,
    engine_labels::{ModelInfo, ServerInfo},
    mlx_proto, sglang_proto, tokenizer_bundle,
    tokenizer_bundle::StreamBundle,
    tokenspeed_proto, trtllm_proto, trtllm_service, vllm_proto, BoxedTraceInjector, FormatSetAside,
    MlxEngineClient, OutputConstraint, SglangGenerateRequestOptions, SglangSchedulerClient,
    TokenSpeedSchedulerClient, TrtllmServiceClient, VllmEngineClient,
};
use smg_worker::{
    identity::basic::RuntimeType,
    worker::{EngineDial, KvChannelPrep},
};

use crate::{
    observability::otel_trace::OtelTraceInjector,
    routers::grpc::{
        proto_wrapper::{
            cleanup_generate_request_shm, cleanup_mm_shm_handles,
            collect_tokenspeed_generate_request_shm_handles,
            collect_vllm_generate_request_shm_handles, finish_tokenspeed_request,
            finish_vllm_request, ProtoEmbedComplete, ProtoEmbedRequest, ProtoGenerateRequest,
            ProtoStream,
        },
        MultimodalData,
    },
};

/// Whether a backend reports itself healthy, with its message.
#[derive(Debug, Clone)]
pub struct HealthCheckResponse {
    pub healthy: bool,
    pub message: String,
}

/// Wraps the per-backend gRPC clients. RPCs absent on a backend's wire
/// return `Status::unimplemented`.
#[derive(Clone)]
pub enum GrpcClient {
    Sglang(SglangSchedulerClient),
    Vllm(VllmEngineClient),
    Trtllm(TrtllmServiceClient),
    Mlx(MlxEngineClient),
    TokenSpeed(TokenSpeedSchedulerClient),
}

#[derive(Default)]
pub struct GenerateRequestBuildOptions {
    pub multimodal_inputs: Option<MultimodalData>,
    pub tool_constraints: Option<(String, String)>,
    /// Which of a chat body's own format fields `tool_constraints` answers (a
    /// table's tag for a JSON `response_format`; the whole turn's grammar for
    /// the `regex` and the `ebnf` too): the builders read them as absent, so
    /// the engine's request carries the constraint alone.
    pub format_set_aside: FormatSetAside,
    pub require_reasoning: bool,
    /// `tool_constraints` was led with the model's thought and its close for
    /// a worker whose engine starts the grammar at the first generated token:
    /// the request says so where its dialect has a switch for the gate behind
    /// the engine's reasoning parser
    /// (`ProtoGenerateRequest::set_grammar_from_first_token`).
    pub first_token_grammar: bool,
}

impl GrpcClient {
    #[expect(
        clippy::panic,
        reason = "typed accessor: the caller guarantees the variant"
    )]
    pub fn as_tokenspeed(&self) -> &TokenSpeedSchedulerClient {
        match self {
            Self::TokenSpeed(client) => client,
            _ => panic!("Expected TokenSpeed client"),
        }
    }

    /// Runtime type backing this client. Lets shared logic (e.g. the multimodal
    /// capability matrix) key on the backend without matching every variant.
    pub fn runtime_type(&self) -> RuntimeType {
        match self {
            Self::Sglang(_) => RuntimeType::Sglang,
            Self::Vllm(_) => RuntimeType::Vllm,
            Self::Trtllm(_) => RuntimeType::Trtllm,
            Self::Mlx(_) => RuntimeType::Mlx,
            Self::TokenSpeed(_) => RuntimeType::TokenSpeed,
        }
    }

    /// Whether the client has a wire for `runtime`: [`Self::connect`] takes its name.
    pub fn has_wire(runtime: RuntimeType) -> bool {
        match runtime {
            RuntimeType::Sglang
            | RuntimeType::Vllm
            | RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::TokenSpeed => true,
            RuntimeType::Unspecified | RuntimeType::Generic | RuntimeType::External => false,
        }
    }

    pub async fn connect(
        url: &str,
        runtime_type: &str,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        Self::connect_with(url, runtime_type, &EngineDial::default()).await
    }

    /// [`Self::connect`] over a channel that sends the worker's API key of `dial` on every call.
    pub async fn connect_with(
        url: &str,
        runtime_type: &str,
        dial: &EngineDial,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let traces: BoxedTraceInjector = Arc::new(OtelTraceInjector);
        match runtime_type {
            "sglang" => Ok(Self::Sglang(
                SglangSchedulerClient::connect_with(url, traces, dial).await?,
            )),
            "vllm" => Ok(Self::Vllm(
                VllmEngineClient::connect_with(url, traces, dial).await?,
            )),
            "trtllm" | "tensorrt-llm" => Ok(Self::Trtllm(
                TrtllmServiceClient::connect_with(url, traces, dial).await?,
            )),
            "mlx" => Ok(Self::Mlx(
                MlxEngineClient::connect_with(url, traces, dial).await?,
            )),
            "tokenspeed" => Ok(Self::TokenSpeed(
                TokenSpeedSchedulerClient::connect_with(url, traces, dial).await?,
            )),
            _ => Err(format!("Unknown runtime type: {runtime_type}").into()),
        }
    }

    pub async fn health_check(&self) -> Result<HealthCheckResponse, tonic::Status> {
        match self {
            Self::Sglang(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
            Self::Vllm(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
            Self::Trtllm(client) => {
                let resp = client.health_check().await?;
                let healthy = trtllm_service::status_healthy(&resp.status);
                Ok(HealthCheckResponse {
                    healthy,
                    message: resp.status,
                })
            }
            Self::Mlx(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
            Self::TokenSpeed(client) => {
                let resp = client.health_check().await?;
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
        }
    }

    pub async fn get_model_info(&self) -> Result<ModelInfo, tonic::Status> {
        match self {
            Self::Sglang(client) => Ok(ModelInfo::Sglang(Box::new(client.get_model_info().await?))),
            Self::Vllm(client) => Ok(ModelInfo::Vllm(client.get_model_info().await?)),
            Self::Trtllm(client) => Ok(ModelInfo::Trtllm(client.get_model_info().await?)),
            Self::Mlx(client) => Ok(ModelInfo::Mlx(client.get_model_info().await?)),
            Self::TokenSpeed(client) => Ok(ModelInfo::TokenSpeed(Box::new(
                client.get_model_info().await?,
            ))),
        }
    }

    /// Asks the backend for its load in every section; MLX answers unimplemented.
    pub async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        let include = || {
            smg_grpc_client::engine_load::LOAD_SECTIONS
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        };
        match self {
            Self::Sglang(client) => {
                let resp = client.get_loads(include()).await?;
                Ok(WorkerLoadResponse::from(resp))
            }
            Self::TokenSpeed(client) => {
                let resp = client.get_loads(include()).await?;
                Ok(WorkerLoadResponse::from(resp))
            }
            Self::Vllm(client) => {
                let resp = client.get_loads(include()).await?;
                Ok(WorkerLoadResponse::from(resp))
            }
            Self::Trtllm(client) => {
                let resp = client.get_loads(include()).await?;
                Ok(WorkerLoadResponse::from(resp))
            }
            Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "GetLoads RPC not supported for this backend",
            )),
        }
    }

    /// Asks the backend to flush its KV cache within `timeout_s` seconds; TensorRT-LLM and MLX
    /// answer unimplemented.
    pub async fn flush_cache(
        &self,
        timeout_s: f32,
    ) -> Result<common_proto::FlushCacheResponse, tonic::Status> {
        match self {
            Self::Sglang(client) => client.flush_cache(timeout_s).await,
            Self::TokenSpeed(client) => client.flush_cache(timeout_s).await,
            Self::Vllm(client) => client.flush_cache(timeout_s).await,
            Self::Trtllm(_) | Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "FlushCache RPC not supported for this backend",
            )),
        }
    }

    /// Starts the backend's profiler; TensorRT-LLM and MLX answer unimplemented.
    pub async fn start_profile(
        &self,
        req: common_proto::StartProfileRequest,
    ) -> Result<common_proto::ProfileResponse, tonic::Status> {
        match self {
            Self::Sglang(client) => client.start_profile(req).await,
            Self::TokenSpeed(client) => client.start_profile(req).await,
            Self::Vllm(client) => client.start_profile(req).await,
            Self::Trtllm(_) | Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "StartProfile RPC not supported for this backend",
            )),
        }
    }

    /// Stops the backend's profiler; TensorRT-LLM and MLX answer unimplemented.
    pub async fn stop_profile(&self) -> Result<common_proto::ProfileResponse, tonic::Status> {
        match self {
            Self::Sglang(client) => client.stop_profile().await,
            Self::TokenSpeed(client) => client.stop_profile().await,
            Self::Vllm(client) => client.stop_profile().await,
            Self::Trtllm(_) | Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "StopProfile RPC not supported for this backend",
            )),
        }
    }

    pub async fn prepare_kv_events_channel(&self) -> Result<KvChannelPrep, tonic::Status> {
        match self {
            Self::Sglang(client) => client.prepare_kv_events_channel().await,
            Self::Vllm(client) => client.prepare_kv_events_channel().await,
            Self::Trtllm(client) => client.prepare_kv_events_channel().await,
            Self::TokenSpeed(client) => client.prepare_kv_events_channel().await,
            Self::Mlx(_) => Ok(KvChannelPrep::shared()),
        }
    }

    pub async fn probe_primary_loads(&self) -> Option<Result<WorkerLoadResponse, tonic::Status>> {
        match self {
            Self::Sglang(c) => c.probe_primary_transport(|| self.get_loads()).await,
            Self::Vllm(c) => c.probe_primary_transport(|| self.get_loads()).await,
            Self::Trtllm(c) => c.probe_primary_transport(|| self.get_loads()).await,
            Self::TokenSpeed(c) => c.probe_primary_transport(|| self.get_loads()).await,
            Self::Mlx(_) => Some(self.get_loads().await),
        }
    }
    /// Asks the servicer for load records before the first batch: the stream reader skips a
    /// `load_only` batch before any sequence check, so a worker's first request is judged like any
    /// later one.
    pub async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        self.subscribe_kv_events_at(start_seq, 0).await
    }

    pub async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        match self {
            Self::Sglang(client) => {
                client
                    .subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
                    .await
            }
            Self::Vllm(client) => {
                client
                    .subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
                    .await
            }
            Self::Trtllm(client) => {
                client
                    .subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
                    .await
            }
            Self::TokenSpeed(client) => {
                client
                    .subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
                    .await
            }
            Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "SubscribeKvEvents RPC not supported for MLX backend",
            )),
        }
    }

    pub async fn subscribe_kv_events_prepared(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
        prep: KvChannelPrep,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        let inc = publisher_incarnation;
        match self {
            Self::Sglang(client) => {
                client
                    .subscribe_kv_events_with_load_records_prepared(start_seq, inc, prep)
                    .await
            }
            Self::Vllm(client) => {
                client
                    .subscribe_kv_events_with_load_records_prepared(start_seq, inc, prep)
                    .await
            }
            Self::Trtllm(client) => {
                client
                    .subscribe_kv_events_with_load_records_prepared(start_seq, inc, prep)
                    .await
            }
            Self::TokenSpeed(client) => {
                client
                    .subscribe_kv_events_with_load_records_prepared(start_seq, inc, prep)
                    .await
            }
            Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "SubscribeKvEvents RPC not supported for MLX backend",
            )),
        }
    }

    /// A servicer that predates `loads_only` streams its events too; the subscriber drops them.
    pub async fn subscribe_load_records(
        &self,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        match self {
            Self::Sglang(client) => client.subscribe_load_records().await,
            Self::Vllm(client) => client.subscribe_load_records().await,
            Self::Trtllm(client) => client.subscribe_load_records().await,
            Self::TokenSpeed(client) => client.subscribe_load_records().await,
            Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "SubscribeKvEvents RPC not supported for MLX backend",
            )),
        }
    }

    pub async fn subscribe_load_records_prepared(
        &self,
        prep: KvChannelPrep,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        match self {
            Self::Sglang(client) => client.subscribe_load_records_prepared(prep).await,
            Self::Vllm(client) => client.subscribe_load_records_prepared(prep).await,
            Self::Trtllm(client) => client.subscribe_load_records_prepared(prep).await,
            Self::TokenSpeed(client) => client.subscribe_load_records_prepared(prep).await,
            Self::Mlx(_) => Err(tonic::Status::unimplemented(
                "SubscribeKvEvents RPC not supported for MLX backend",
            )),
        }
    }

    pub async fn get_server_info(&self) -> Result<ServerInfo, tonic::Status> {
        match self {
            Self::Sglang(client) => Ok(ServerInfo::Sglang(Box::new(
                client.get_server_info().await?,
            ))),
            Self::Vllm(client) => Ok(ServerInfo::Vllm(Box::new(client.get_server_info().await?))),
            Self::Trtllm(client) => Ok(ServerInfo::Trtllm(client.get_server_info().await?)),
            Self::Mlx(client) => Ok(ServerInfo::Mlx(client.get_server_info().await?)),
            Self::TokenSpeed(client) => Ok(ServerInfo::TokenSpeed(Box::new(
                client.get_server_info().await?,
            ))),
        }
    }

    /// Fetches the backend's tokenizer bundle and checks its SHA-256; a mismatch is an error.
    pub async fn get_tokenizer(
        &self,
    ) -> Result<StreamBundle, Box<dyn std::error::Error + Send + Sync>> {
        let bundle = match self {
            Self::Sglang(client) => client.get_tokenizer().await,
            Self::Vllm(client) => client.get_tokenizer().await,
            Self::Trtllm(client) => client.get_tokenizer().await,
            Self::Mlx(client) => client.get_tokenizer().await,
            Self::TokenSpeed(client) => client.get_tokenizer().await,
        }?;

        tokenizer_bundle::validate_bundle_sha256(&bundle).map_err(|e| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Tokenizer bundle SHA256 validation failed: {e}"),
            )
        })?;

        Ok(bundle)
    }

    /// Sends `req`, built for this client's backend, and gives the engine's response stream.
    pub async fn generate(
        &mut self,
        req: ProtoGenerateRequest,
    ) -> Result<ProtoStream, tonic::Status> {
        match (self, req) {
            (Self::Sglang(client), ProtoGenerateRequest::Sglang(boxed_req)) => {
                let stream = client.generate_framed(*boxed_req).await?;
                Ok(ProtoStream::Sglang(stream))
            }
            (Self::Vllm(client), ProtoGenerateRequest::Vllm(boxed_req)) => {
                let shm_handles = collect_vllm_generate_request_shm_handles(&boxed_req);
                match client.generate_framed(*boxed_req).await {
                    Ok(stream) => Ok(ProtoStream::Vllm(stream)),
                    Err(error) => {
                        cleanup_mm_shm_handles(&shm_handles);
                        Err(error)
                    }
                }
            }
            (Self::Trtllm(client), ProtoGenerateRequest::Trtllm(boxed_req)) => {
                let stream = client.generate(*boxed_req).await?;
                Ok(ProtoStream::Trtllm(stream))
            }
            (Self::Mlx(client), ProtoGenerateRequest::Mlx(boxed_req)) => {
                let stream = client.generate(*boxed_req).await?;
                Ok(ProtoStream::Mlx(stream))
            }
            (Self::TokenSpeed(client), ProtoGenerateRequest::TokenSpeed(boxed_req)) => {
                let shm_handles = collect_tokenspeed_generate_request_shm_handles(&boxed_req);
                match client.generate_framed(*boxed_req).await {
                    Ok(stream) => Ok(ProtoStream::TokenSpeed(stream)),
                    Err(error) => {
                        cleanup_mm_shm_handles(&shm_handles);
                        Err(error)
                    }
                }
            }
            // No worker receives this request, so its shared-memory segments are unlinked here; the
            // status is the caller's to answer, where a panic would end the task with no answer.
            (client, req) => {
                cleanup_generate_request_shm(&req);
                Err(tonic::Status::unimplemented(format!(
                    "a {} request cannot be sent to a {} worker",
                    req.runtime_type(),
                    client.runtime_type()
                )))
            }
        }
    }

    pub async fn embed(&self, req: ProtoEmbedRequest) -> Result<ProtoEmbedComplete, tonic::Status> {
        match (self, req) {
            (Self::Sglang(client), ProtoEmbedRequest::Sglang(boxed_req)) => {
                let resp = client.embed(*boxed_req).await?;
                Ok(ProtoEmbedComplete::Sglang(resp))
            }
            (Self::Vllm(client), ProtoEmbedRequest::Vllm(boxed_req)) => {
                let resp = client.embed(*boxed_req).await?;
                Ok(ProtoEmbedComplete::Vllm(resp))
            }
            (Self::TokenSpeed(_), _) => Err(tonic::Status::unimplemented(
                "TokenSpeed backend does not support embedding",
            )),
            (Self::Mlx(_), _) => Err(tonic::Status::unimplemented(
                "MLX backend does not support embedding",
            )),
            (client, req) => Err(tonic::Status::unimplemented(format!(
                "a {} embedding request cannot be sent to a {} worker",
                req.runtime_type(),
                client.runtime_type()
            ))),
        }
    }

    /// Build the engine's generate request for a chat completion body.
    pub fn build_chat_request(
        &self,
        request_id: String,
        body: &ChatCompletionRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: GenerateRequestBuildOptions,
    ) -> Result<ProtoGenerateRequest, String> {
        self.build_engine_request(
            request_id,
            body,
            processed_text,
            token_ids,
            options,
            EngineBuilders {
                sglang: SglangSchedulerClient::build_generate_request_from_chat,
                vllm: VllmEngineClient::build_generate_request_from_chat,
                trtllm: TrtllmServiceClient::build_generate_request_from_chat,
                mlx: MlxEngineClient::build_generate_request_from_chat,
                tokenspeed: TokenSpeedSchedulerClient::build_generate_request_from_chat,
            },
        )
    }

    /// Build the engine's generate request for a Messages body.
    pub fn build_messages_request(
        &self,
        request_id: String,
        body: &CreateMessageRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: GenerateRequestBuildOptions,
    ) -> Result<ProtoGenerateRequest, String> {
        self.build_engine_request(
            request_id,
            body,
            processed_text,
            token_ids,
            options,
            EngineBuilders {
                sglang: SglangSchedulerClient::build_generate_request_from_messages,
                vllm: VllmEngineClient::build_generate_request_from_messages,
                trtllm: TrtllmServiceClient::build_generate_request_from_messages,
                mlx: MlxEngineClient::build_generate_request_from_messages,
                tokenspeed: TokenSpeedSchedulerClient::build_generate_request_from_messages,
            },
        )
    }

    /// Build the engine's generate request for a completion body.
    pub fn build_completion_request(
        &self,
        request_id: String,
        body: &CompletionRequest,
        original_text: String,
        token_ids: Vec<u32>,
    ) -> Result<ProtoGenerateRequest, String> {
        self.build_engine_plain_request(
            request_id,
            body,
            original_text,
            token_ids,
            EnginePlainBuilders {
                sglang: SglangSchedulerClient::build_generate_request_from_completion,
                vllm: VllmEngineClient::build_generate_request_from_completion,
                trtllm: TrtllmServiceClient::build_generate_request_from_completion,
                mlx: MlxEngineClient::build_generate_request_from_completion,
                tokenspeed: TokenSpeedSchedulerClient::build_generate_request_from_completion,
            },
        )
    }

    /// Build the engine's generate request for a plain generate body.
    pub fn build_generate_request(
        &self,
        request_id: String,
        body: &GenerateRequest,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> Result<ProtoGenerateRequest, String> {
        self.build_engine_plain_request(
            request_id,
            body,
            original_text,
            token_ids,
            EnginePlainBuilders {
                sglang: SglangSchedulerClient::build_plain_generate_request,
                vllm: VllmEngineClient::build_plain_generate_request,
                trtllm: TrtllmServiceClient::build_plain_generate_request,
                mlx: MlxEngineClient::build_plain_generate_request,
                tokenspeed: TokenSpeedSchedulerClient::build_plain_generate_request,
            },
        )
    }

    /// vLLM and TokenSpeed build through wrappers that unlink the `/dev/shm` segments of a request
    /// that fails to build.
    fn build_engine_request<B>(
        &self,
        request_id: String,
        body: &B,
        processed_text: String,
        token_ids: Vec<u32>,
        options: GenerateRequestBuildOptions,
        builders: EngineBuilders<B>,
    ) -> Result<ProtoGenerateRequest, String> {
        let GenerateRequestBuildOptions {
            multimodal_inputs,
            tool_constraints,
            format_set_aside,
            require_reasoning,
            first_token_grammar,
        } = options;
        let constraint = OutputConstraint {
            tool: tool_constraints,
            set_aside: format_set_aside,
        };
        let EngineBuilders {
            sglang,
            vllm,
            trtllm,
            mlx,
            tokenspeed,
        } = builders;
        let mut request = match self {
            Self::Sglang(client) => {
                let sglang_mm = engine_multimodal(multimodal_inputs, |mm| match mm {
                    MultimodalData::Sglang(data) => Some(data.into_protos()),
                    _ => None,
                });
                let (sglang_mm, extras) =
                    sglang_mm.map_or((None, Vec::new()), |(first, extras)| (Some(first), extras));
                let mut req = sglang(
                    client,
                    request_id,
                    body,
                    processed_text,
                    token_ids,
                    SglangGenerateRequestOptions {
                        multimodal_inputs: sglang_mm,
                        tool_call_constraint: constraint.tool,
                        format_set_aside: constraint.set_aside,
                        // Mirror the ZMQ SGLang lane (`backend_client.rs`): a grammar led with
                        // the thought for the first token needs no reasoning gate in front of it,
                        // otherwise SGLang's `ReasonerGrammarBackend` defers grammar enforcement
                        // behind its reasoning parser.
                        require_reasoning: require_reasoning && !first_token_grammar,
                    },
                )?;
                req.extra_mm_inputs = extras;
                Ok(ProtoGenerateRequest::Sglang(Box::new(req)))
            }
            Self::Vllm(_) => {
                let vllm_mm = engine_multimodal(multimodal_inputs, |mm| match mm {
                    MultimodalData::Vllm(data) => Some(data.into_protos()),
                    _ => None,
                });
                finish_vllm_request(vllm_mm, |mm| {
                    vllm(request_id, body, processed_text, token_ids, mm, constraint)
                })
            }
            Self::Trtllm(client) => {
                let trtllm_mm = engine_multimodal(multimodal_inputs, |mm| match mm {
                    MultimodalData::Trtllm(data) => Some(data.into_proto()),
                    _ => None,
                });
                let req = trtllm(
                    client,
                    request_id,
                    body,
                    processed_text,
                    token_ids,
                    trtllm_mm,
                    constraint,
                )?;
                Ok(ProtoGenerateRequest::Trtllm(Box::new(req)))
            }
            Self::Mlx(client) => {
                let req = mlx(
                    client,
                    request_id,
                    body,
                    processed_text,
                    token_ids,
                    constraint,
                )?;
                Ok(ProtoGenerateRequest::Mlx(Box::new(req)))
            }
            Self::TokenSpeed(_) => {
                let tokenspeed_mm = engine_multimodal(multimodal_inputs, |mm| match mm {
                    MultimodalData::TokenSpeed(data) => Some(data.into_proto(true)),
                    _ => None,
                });
                finish_tokenspeed_request(tokenspeed_mm, |mm| {
                    tokenspeed(request_id, body, processed_text, token_ids, mm, constraint)
                })
            }
        }?;
        request.set_grammar_from_first_token(first_token_grammar, require_reasoning);
        Ok(request)
    }

    fn build_engine_plain_request<B, T>(
        &self,
        request_id: String,
        body: &B,
        text: T,
        token_ids: Vec<u32>,
        builders: EnginePlainBuilders<B, T>,
    ) -> Result<ProtoGenerateRequest, String> {
        let EnginePlainBuilders {
            sglang,
            vllm,
            trtllm,
            mlx,
            tokenspeed,
        } = builders;
        Ok(match self {
            Self::Sglang(client) => ProtoGenerateRequest::Sglang(Box::new(sglang(
                client, request_id, body, text, token_ids,
            )?)),
            Self::Vllm(_) => {
                ProtoGenerateRequest::Vllm(Box::new(vllm(request_id, body, text, token_ids)?))
            }
            Self::Trtllm(client) => ProtoGenerateRequest::Trtllm(Box::new(trtllm(
                client, request_id, body, text, token_ids,
            )?)),
            Self::Mlx(client) => {
                ProtoGenerateRequest::Mlx(Box::new(mlx(client, request_id, body, text, token_ids)?))
            }
            Self::TokenSpeed(_) => ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed(
                request_id, body, text, token_ids,
            )?)),
        })
    }
}

pub(crate) type VllmMmBuilder<B> = fn(
    String,
    &B,
    String,
    Vec<u32>,
    Option<vllm_proto::MultimodalInputs>,
    OutputConstraint,
) -> Result<vllm_proto::GenerateRequest, String>;

pub(crate) type TokenSpeedMmBuilder<B> = fn(
    String,
    &B,
    String,
    Vec<u32>,
    Option<tokenspeed_proto::MultimodalInputs>,
    OutputConstraint,
) -> Result<tokenspeed_proto::GenerateRequest, String>;

type SglangClientMmBuilder<B> = fn(
    &SglangSchedulerClient,
    String,
    &B,
    String,
    Vec<u32>,
    SglangGenerateRequestOptions,
) -> Result<sglang_proto::GenerateRequest, String>;

type TrtllmClientMmBuilder<B> = fn(
    &TrtllmServiceClient,
    String,
    &B,
    String,
    Vec<u32>,
    Option<trtllm_proto::MultimodalInput>,
    OutputConstraint,
) -> Result<trtllm_proto::GenerateRequest, String>;

type MlxClientMmBuilder<B> = fn(
    &MlxEngineClient,
    String,
    &B,
    String,
    Vec<u32>,
    OutputConstraint,
) -> Result<mlx_proto::GenerateRequest, String>;

pub(crate) type VllmPlainBuilder<B, T> =
    fn(String, &B, T, Vec<u32>) -> Result<vllm_proto::GenerateRequest, String>;

pub(crate) type TokenSpeedPlainBuilder<B, T> =
    fn(String, &B, T, Vec<u32>) -> Result<tokenspeed_proto::GenerateRequest, String>;

type SglangClientPlainBuilder<B, T> = fn(
    &SglangSchedulerClient,
    String,
    &B,
    T,
    Vec<u32>,
) -> Result<sglang_proto::GenerateRequest, String>;

type TrtllmClientPlainBuilder<B, T> = fn(
    &TrtllmServiceClient,
    String,
    &B,
    T,
    Vec<u32>,
) -> Result<trtllm_proto::GenerateRequest, String>;

type MlxClientPlainBuilder<B, T> =
    fn(&MlxEngineClient, String, &B, T, Vec<u32>) -> Result<mlx_proto::GenerateRequest, String>;

struct EngineBuilders<B> {
    sglang: SglangClientMmBuilder<B>,
    vllm: VllmMmBuilder<B>,
    trtllm: TrtllmClientMmBuilder<B>,
    mlx: MlxClientMmBuilder<B>,
    tokenspeed: TokenSpeedMmBuilder<B>,
}

struct EnginePlainBuilders<B, T> {
    sglang: SglangClientPlainBuilder<B, T>,
    vllm: VllmPlainBuilder<B, T>,
    trtllm: TrtllmClientPlainBuilder<B, T>,
    mlx: MlxClientPlainBuilder<B, T>,
    tokenspeed: TokenSpeedPlainBuilder<B, T>,
}

#[expect(
    clippy::unreachable,
    reason = "assembly stage guarantees matching MultimodalData variant for each backend"
)]
fn engine_multimodal<T>(
    inputs: Option<MultimodalData>,
    own: impl FnOnce(MultimodalData) -> Option<T>,
) -> Option<T> {
    inputs.map(|mm| {
        let Some(proto) = own(mm) else {
            unreachable!("caller guarantees matching variant")
        };
        proto
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/grpc/client/tests.rs"]
mod tests;
