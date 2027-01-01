//! Backend client: the polymorphism point over a worker's transport, gRPC or a direct ZMQ
//! connection.

use std::{
    any::Any,
    cell::Cell,
    collections::HashMap,
    future::Future,
    sync::{Arc, LazyLock},
    time::Duration,
};

use async_trait::async_trait;
use engine_zmq_adapter::admin::{flush_reply_wait, PROFILE_WAIT};
use http::StatusCode;
use openai_protocol::{
    chat::ChatCompletionRequest,
    completion::CompletionRequest,
    generate::GenerateRequest,
    messages::CreateMessageRequest,
    worker::{ProfileOptions, WorkerLoadResponse},
};
use smg_grpc_client::{
    common_proto, connect_channel_with_timeout,
    engine_labels::{ModelInfo, ServerInfo},
    is_transport_failure, sglang_encoder_proto as sglang_encoder, sglang_proto,
    tokenizer_bundle::StreamBundle,
    tokenspeed_encoder::{tokenspeed_encoder_proto as tokenspeed_encoder, TokenSpeedEncoderClient},
    tokenspeed_proto, vllm_proto, OutputConstraint, SglangGenerateRequestOptions,
    SglangSchedulerClient, TokenSpeedSchedulerClient, VllmEngineClient,
};
use smg_worker::{
    connection::engine::{
        AdminAnswer, ConnectorDefault, EngineConnectError, EngineConnection, EngineConnector,
        HealthAnswer, LoadRecordStream, LoadSource, ZmqLink,
    },
    health::liveness,
    identity::{
        basic::{ConnectionMode, ConnectionModeExt, RuntimeType, Worker, WorkerTypeExt},
        builder,
        endpoint::Endpoint,
        error::{WorkerError, WorkerResult},
    },
    metrics::writers::Metrics as WorkerMetrics,
    worker::EngineDial,
};
use tokio::sync::OnceCell;

use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::{attempt_ledger::Charges, placement::CountAtSend},
        grpc::{
            client::{
                GenerateRequestBuildOptions, GrpcClient, HealthCheckResponse, TokenSpeedMmBuilder,
                TokenSpeedPlainBuilder, VllmMmBuilder, VllmPlainBuilder,
            },
            common::stages::helpers,
            proto_wrapper::{
                finish_tokenspeed_request, finish_vllm_request, ProtoEmbedComplete,
                ProtoEmbedRequest, ProtoGenerateRequest, ProtoStream,
            },
            utils::{
                stream_failure::UpstreamClass,
                tonic_ext::{LogStatus, TonicStatusExt},
            },
            zmq_client::{
                self, fold_tokenizer_eos_backstop, CacheSessionHeaders, EncodeRendezvous,
                SglangProfileStart, ZmqDialect, ZmqEngineClient,
            },
            MultimodalData,
        },
    },
    workflow::steps::classify::CLASSIFY_PROBE_TIMEOUT_SECS,
};

/// A backend connection: gRPC (any engine) or direct ZMQ (vLLM EngineCore, TokenSpeed or SGLang).
#[derive(Clone)]
pub enum BackendClient {
    Grpc(GrpcClient),
    Zmq(ZmqEngineClient),
}

struct ZmqBuilders<V, T, S> {
    vllm: V,
    tokenspeed: T,
    sglang: S,
}

type SglangMmBuilder<B> = fn(
    String,
    &B,
    String,
    Vec<u32>,
    SglangGenerateRequestOptions,
) -> Result<sglang_proto::GenerateRequest, String>;

type SglangPlainBuilder<B, T> =
    fn(String, &B, T, Vec<u32>) -> Result<sglang_proto::GenerateRequest, String>;

impl BackendClient {
    pub fn runtime_type(&self) -> RuntimeType {
        match self {
            Self::Grpc(client) => client.runtime_type(),
            Self::Zmq(client) => client.runtime(),
        }
    }

    /// The engine receives token ids only and cannot match string stops itself.
    pub fn is_zmq(&self) -> bool {
        matches!(self, Self::Zmq(_))
    }

    /// Ranks from 0 a pin reaches: vLLM and SGLang count up to the first ZMQ index no engine has.
    /// `None` on a gRPC backend, whose servicer checks a pin against its own engines.
    pub fn pinnable_ranks(&self) -> Option<usize> {
        let Self::Zmq(client) = self else {
            return None;
        };
        Some(match client.dialect() {
            ZmqDialect::Vllm | ZmqDialect::Sglang => (0..)
                .take_while(|&rank| {
                    client
                        .engines()
                        .iter()
                        .any(|engine| engine.engine_id.engine_index() == Some(rank))
                })
                .count(),
            ZmqDialect::TokenSpeed | ZmqDialect::Trtllm => client.engine_count(),
        })
    }

    /// How many engines a direct-ZMQ connection connected, one per data-parallel rank; `None` on a
    /// gRPC backend.
    pub fn connected_engines(&self) -> Option<usize> {
        match self {
            Self::Grpc(_) => None,
            Self::Zmq(client) => Some(client.engine_count()),
        }
    }

    /// The bootstrap rendezvous the engine behind a direct-ZMQ connection declared at its handshake
    /// (`host`, `port`): where a prefill or encode engine's bootstrap server listens.
    pub fn declared_bootstrap(&self) -> Option<(&str, u16)> {
        match self {
            Self::Grpc(_) => None,
            Self::Zmq(client) => client.ready_response()?.bootstrap_address(),
        }
    }

    /// Returns the stop strings the engine will never see, which response processing must trim from
    /// output text; empty when the engine matches stops server-side.
    pub fn finalize_generate_request(
        &self,
        request: &mut ProtoGenerateRequest,
        tokenizer: Option<&Arc<dyn llm_tokenizer::traits::Tokenizer>>,
    ) -> Vec<String> {
        let token_only_wire = self.is_zmq();
        let router_stops = helpers::resolve_string_stops(request, tokenizer, token_only_wire);
        if let Self::Zmq(client) = self {
            // The primary EOS id must also ride the request's `_eos_token_id`, not just the stop
            // set, or an EOS finish surfaces as a matched_stop token id.
            client.adopt_tokenizer_eos(tokenizer);
            fold_tokenizer_eos_backstop(request, tokenizer);
        }
        router_stops
    }

    pub async fn health_check(&self) -> Result<HealthCheckResponse, tonic::Status> {
        match self {
            Self::Grpc(client) => client.health_check().await,
            Self::Zmq(client) => {
                let resp = client.health_check();
                Ok(HealthCheckResponse {
                    healthy: resp.healthy,
                    message: resp.message,
                })
            }
        }
    }

    pub async fn get_model_info(&self) -> Result<ModelInfo, tonic::Status> {
        match self {
            Self::Grpc(client) => client.get_model_info().await,
            Self::Zmq(client) => Ok(zmq_client::model_info(client)),
        }
    }

    pub async fn get_server_info(&self) -> Result<ServerInfo, tonic::Status> {
        match self {
            Self::Grpc(client) => client.get_server_info().await,
            Self::Zmq(client) => Ok(zmq_client::server_info(client)),
        }
    }

    pub async fn get_tokenizer(
        &self,
    ) -> Result<StreamBundle, Box<dyn std::error::Error + Send + Sync>> {
        match self {
            Self::Grpc(client) => client.get_tokenizer().await,
            Self::Zmq(_) => Err("ZMQ backend does not serve a tokenizer bundle".into()),
        }
    }

    pub async fn generate(
        &mut self,
        req: ProtoGenerateRequest,
    ) -> Result<ProtoStream, tonic::Status> {
        self.generate_with_cache_session(req, None, CountAtSend::default())
            .await
    }

    /// `count` is made on the line that hands the request to its transport: a leg's caller hands
    /// its count here and makes none itself.
    pub(crate) async fn generate_with_cache_session(
        &mut self,
        req: ProtoGenerateRequest,
        session_headers: Option<&CacheSessionHeaders<'_>>,
        count: CountAtSend,
    ) -> Result<ProtoStream, tonic::Status> {
        match self {
            Self::Grpc(client) => {
                count.count();
                client.generate(req).await
            }
            // The ZMQ submit future is boxed so that its state does not size this future, and with
            // it every request's, gRPC included.
            Self::Zmq(client) => Ok(ProtoStream::Zmq(
                Box::pin(zmq_client::generate(client, req, session_headers, count)).await?,
            )),
        }
    }

    /// Sends an embed request, making `count` at the send; a ZMQ backend answers unimplemented.
    pub async fn embed(
        &self,
        req: ProtoEmbedRequest,
        count: CountAtSend,
    ) -> Result<ProtoEmbedComplete, tonic::Status> {
        match self {
            Self::Grpc(client) => {
                count.count();
                client.embed(req).await
            }
            Self::Zmq(_) => Err(tonic::Status::unimplemented(
                "ZMQ backend does not support embedding yet",
            )),
        }
    }

    pub fn build_chat_request(
        &self,
        request_id: String,
        body: &ChatCompletionRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: GenerateRequestBuildOptions,
    ) -> Result<ProtoGenerateRequest, String> {
        match self {
            Self::Grpc(client) => {
                client.build_chat_request(request_id, body, processed_text, token_ids, options)
            }
            Self::Zmq(client) => build_zmq_request(
                client.dialect(),
                request_id,
                body,
                processed_text,
                token_ids,
                options,
                ZmqBuilders {
                    vllm: VllmEngineClient::build_generate_request_from_chat,
                    tokenspeed: TokenSpeedSchedulerClient::build_generate_request_from_chat,
                    sglang: SglangSchedulerClient::build_generate_request_from_chat_parts,
                },
            ),
        }
    }

    pub fn build_messages_request(
        &self,
        request_id: String,
        body: &CreateMessageRequest,
        processed_text: String,
        token_ids: Vec<u32>,
        options: GenerateRequestBuildOptions,
    ) -> Result<ProtoGenerateRequest, String> {
        match self {
            Self::Grpc(client) => {
                client.build_messages_request(request_id, body, processed_text, token_ids, options)
            }
            Self::Zmq(client) => build_zmq_request(
                client.dialect(),
                request_id,
                body,
                processed_text,
                token_ids,
                options,
                ZmqBuilders {
                    vllm: VllmEngineClient::build_generate_request_from_messages,
                    tokenspeed: TokenSpeedSchedulerClient::build_generate_request_from_messages,
                    sglang: SglangSchedulerClient::build_generate_request_from_messages_parts,
                },
            ),
        }
    }

    pub fn build_completion_request(
        &self,
        request_id: String,
        body: &CompletionRequest,
        original_text: String,
        token_ids: Vec<u32>,
    ) -> Result<ProtoGenerateRequest, String> {
        match self {
            Self::Grpc(client) => {
                client.build_completion_request(request_id, body, original_text, token_ids)
            }
            Self::Zmq(client) => build_zmq_plain_request(
                client.dialect(),
                request_id,
                body,
                original_text,
                token_ids,
                ZmqBuilders {
                    vllm: VllmEngineClient::build_generate_request_from_completion,
                    tokenspeed: TokenSpeedSchedulerClient::build_generate_request_from_completion,
                    sglang: SglangSchedulerClient::build_generate_request_from_completion_parts,
                },
            ),
        }
    }

    pub fn build_generate_request(
        &self,
        request_id: String,
        body: &GenerateRequest,
        original_text: Option<String>,
        token_ids: Vec<u32>,
    ) -> Result<ProtoGenerateRequest, String> {
        match self {
            Self::Grpc(client) => {
                client.build_generate_request(request_id, body, original_text, token_ids)
            }
            Self::Zmq(client) => build_zmq_plain_request(
                client.dialect(),
                request_id,
                body,
                original_text,
                token_ids,
                ZmqBuilders {
                    vllm: VllmEngineClient::build_plain_generate_request,
                    tokenspeed: TokenSpeedSchedulerClient::build_plain_generate_request,
                    sglang: SglangSchedulerClient::build_plain_generate_request_parts,
                },
            ),
        }
    }
}

tokio::task_local! {
    static REJECTED_DP_WIDTH: Cell<bool>;
}

const SGLANG_DP_WIDTH_KEYS: [&str; 2] = ["dp_size", "attn_dp_size"];
const TOKENSPEED_DP_WIDTH_KEYS: [&str; 2] = ["dp_size", "data_parallel_size"];

fn has_non_finite_dp_width(info: &ServerInfo) -> bool {
    let (args, keys) = match info {
        ServerInfo::Sglang(info) => (info.server_args.as_ref(), SGLANG_DP_WIDTH_KEYS.as_slice()),
        ServerInfo::TokenSpeed(info) => (
            info.server_args.as_ref(),
            TOKENSPEED_DP_WIDTH_KEYS.as_slice(),
        ),
        ServerInfo::Vllm(_) | ServerInfo::Trtllm(_) | ServerInfo::Mlx(_) => return false,
    };
    args.is_some_and(|args| {
        keys.iter().any(|key| {
            matches!(
                args.fields.get(*key).and_then(|v| v.kind.as_ref()),
                Some(prost_types::value::Kind::NumberValue(n)) if !n.is_finite()
            )
        })
    })
}

pub(crate) fn server_info_to_labels(info: &ServerInfo) -> HashMap<String, String> {
    if has_non_finite_dp_width(info) {
        let _ = REJECTED_DP_WIDTH.try_with(|flag| flag.set(true));
    }
    info.to_labels()
}

pub(crate) async fn track_rejected_dp_width<T>(fut: impl Future<Output = T>) -> (T, bool) {
    REJECTED_DP_WIDTH
        .scope(Cell::new(false), async move {
            let output = fut.await;
            let rejected = REJECTED_DP_WIDTH.with(Cell::get);
            (output, rejected)
        })
        .await
}

#[async_trait]
impl EngineConnection for BackendClient {
    fn routable_zmq_ranks(&self) -> Option<usize> {
        self.connected_engines()
            .filter(|n| *n > 1 && self.pinnable_ranks() == Some(*n))
    }

    fn carries_admin_calls(&self) -> bool {
        match self {
            Self::Grpc(_) => true,
            Self::Zmq(client) => client.carries_control_calls(),
        }
    }

    /// gRPC has no cheap local flag (it uses a health RPC), so this reports `true` for gRPC.
    fn is_alive(&self) -> bool {
        match self {
            Self::Grpc(_) => true,
            Self::Zmq(client) => client.is_alive(),
        }
    }

    /// The client's own health read, whole, in the worker's words. The
    /// inherent method answers the client's reply, so this path cannot come
    /// back here: without that method the reply has no fields to take.
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        let HealthCheckResponse { healthy, message } = BackendClient::health_check(self).await?;
        Ok(HealthAnswer { healthy, message })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        match self {
            Self::Grpc(client) => client.get_loads().await,
            Self::Zmq(client) => {
                super::zmq_loads::ensure_alive(client)?;
                Ok(client.get_loads_by_rank())
            }
        }
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        let (success, message) = match self {
            Self::Grpc(client) => {
                let answer = client.flush_cache(timeout_s).await?;
                (answer.success, answer.message)
            }
            Self::Zmq(client) => {
                client
                    .flush_cache_control(timeout_s, flush_reply_wait(timeout_s))
                    .await?
            }
        };
        Ok(AdminAnswer { success, message })
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        let req = common_proto::StartProfileRequest {
            output_dir: options.output_dir.clone(),
            start_step: options.start_step,
            num_steps: options.num_steps,
            activities: options.activities.clone().unwrap_or_default(),
            with_stack: options.with_stack,
            record_shapes: options.record_shapes,
            profile_by_stage: options.profile_by_stage,
        };
        let (success, message) = match self {
            Self::Grpc(client) => {
                let answer = client.start_profile(req).await?;
                (answer.success, answer.message)
            }
            Self::Zmq(client) => {
                client
                    .profile_control(Some(SglangProfileStart::from_request(req)), PROFILE_WAIT)
                    .await?
            }
        };
        Ok(AdminAnswer { success, message })
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        let (success, message) = match self {
            Self::Grpc(client) => {
                let answer = client.stop_profile().await?;
                (answer.success, answer.message)
            }
            Self::Zmq(client) => client.profile_control(None, PROFILE_WAIT).await?,
        };
        Ok(AdminAnswer { success, message })
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Ok(BackendClient::get_model_info(self).await?.to_labels())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Ok(server_info_to_labels(
            &BackendClient::get_server_info(self).await?,
        ))
    }

    async fn realtime_capabilities(
        &self,
    ) -> Result<Option<smg_worker::realtime::NativeRealtimeCapabilities>, tonic::Status> {
        match self {
            Self::Grpc(client) => {
                smg_grpc_client::RealtimeClient::from_channel(
                    client.channel().clone(),
                    Arc::new(smg_grpc_client::NoopTraceInjector),
                )
                .probe_capabilities()
                .await
            }
            Self::Zmq(_) => Ok(None),
        }
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        self.subscribe_kv_events_at(start_seq, 0).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        match self {
            Self::Grpc(client) => {
                client
                    .subscribe_kv_events_at(start_seq, publisher_incarnation)
                    .await
            }
            Self::Zmq(_) => Err(tonic::Status::unimplemented(
                "SubscribeKvEvents not supported over ZMQ",
            )),
        }
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        self.subscribe_load_records_for(None).await
    }

    async fn subscribe_load_records_for(
        &self,
        dp_rank: Option<usize>,
    ) -> Result<LoadRecordStream, tonic::Status> {
        match self {
            Self::Grpc(client) => client
                .subscribe_load_records()
                .await
                .map(|stream| Box::pin(stream) as LoadRecordStream),
            Self::Zmq(client) => super::zmq_loads::records(client, dp_rank),
        }
    }
}

/// Makes the gateway's client for a worker.
#[derive(Debug, Clone, Copy, Default)]
pub struct BackendConnector;

impl BackendConnector {
    /// The stock connector, shared in one allocation for the process.
    pub fn shared() -> Arc<dyn EngineConnector> {
        static SHARED: LazyLock<Arc<dyn EngineConnector>> =
            LazyLock::new(|| Arc::new(BackendConnector));
        Arc::clone(&SHARED)
    }
}

impl ConnectorDefault for BackendConnector {
    fn default_connector() -> Option<Arc<dyn EngineConnector>> {
        Some(Self::shared())
    }
}

/// The worker builder as the gateway names it: a worker it builds connects through the gateway's
/// client unless the builder is handed another connector.
pub type BasicWorkerBuilder = builder::BasicWorkerBuilder<BackendConnector>;

#[async_trait]
impl EngineConnector for BackendConnector {
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.connect_grpc_with(base_url, runtime, &EngineDial::default())
            .await
    }

    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        let client = connect_stock_grpc(base_url, runtime, dial).await?;
        Ok(Arc::new(client))
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        if link.runtime == RuntimeType::TokenSpeed {
            zmq_client::validate_cache_session_config()?;
        }
        let client = zmq_client::connect_for_worker(
            &link.base_url,
            link.model_id,
            link.runtime,
            link.handshake_address.as_deref(),
            link.engine_count.map_or(
                zmq_client::EngineCount::Declared,
                zmq_client::EngineCount::Exactly,
            ),
            link.startup,
            link.request_timeout,
        )
        .await?;
        client.check_declared_role(link.worker_type)?;
        let client = BackendClient::Zmq(client);
        if link.pinned_by_rank {
            check_every_rank_is_pinnable(&client)?;
        }
        Ok(Arc::new(client))
    }

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
        connect_channel_with_timeout(base_url, timeout)
            .await
            .map(drop)
            .map_err(|e| e.to_string())
    }

    fn is_key_independent_connect_failure(&self, reason: &str) -> bool {
        smg_grpc_client::channel::is_key_independent_connect_failure(reason)
    }
}

fn check_every_rank_is_pinnable(client: &BackendClient) -> Result<(), String> {
    let (Some(pinnable), Some(connected)) = (client.pinnable_ranks(), client.connected_engines())
    else {
        return Ok(());
    };
    if pinnable < connected {
        return Err(format!(
            "a rank worker pins a request to its rank, which reaches only {pinnable} of the \
             {connected} engines connected: their ZMQ indices do not run from 0. Launch the \
             group at data-parallel start rank 0, or register it with no engine count, as one \
             grouped worker"
        ));
    }
    Ok(())
}

async fn connect_stock_grpc(
    base_url: &str,
    runtime: RuntimeType,
    dial: &EngineDial,
) -> Result<BackendClient, EngineConnectError> {
    match GrpcClient::connect_with(base_url, &runtime.to_string(), dial).await {
        Ok(client) => Ok(BackendClient::Grpc(client)),
        Err(e) => Err(EngineConnectError::from_boxed(e)),
    }
}

/// A host's connection in front of the gateway's client.
///
/// A host's connector can answer the worker runtime on the host's own
/// service. The request path sends through the gateway's client. A front
/// holds both for one engine: the worker runtime's calls (health, loads,
/// labels, events and the admin calls) go to the host's connection, and
/// the gateway's requests go through its own client behind it, the back.
///
/// The gateway puts a front around each gRPC connection a host's connector
/// makes (`Fronting`), and makes the back itself at the first request.
/// A host that holds the gateway's client already may hand it over and
/// keep one channel ([`Fronted::over`]). The front is the worker's
/// connection, so the back ends with the host's connection.
pub struct Fronted {
    front: Arc<dyn EngineConnection>,
    back: Back,
}

/// The back's failed connects: a count that moved by a caller's turn hands it the failure ahead
/// of it (reason and whether the transport was lost), with no dial of its own.
#[derive(Default)]
struct BackFailed(parking_lot::Mutex<(u64, bool, String)>);

impl BackFailed {
    fn count(&self) -> u64 {
        self.0.lock().0
    }

    fn since(&self, count: u64) -> Option<BackError> {
        let failed = self.0.lock();
        (failed.0 != count).then(|| BackError::Failed(failed.1, failed.2.clone()))
    }

    fn record(&self, transport: bool, reason: String) -> BackError {
        let mut failed = self.0.lock();
        *failed = (failed.0 + 1, transport, reason.clone());
        BackError::Failed(transport, reason)
    }
}

enum BackError {
    NotDialed(String),
    /// `(transport, reason)`: `true` when the dial or transport was lost, `false` for non-transport no-answer.
    Failed(bool, String),
}

/// The gateway's client behind a front.
enum Back {
    Handed(Arc<BackendClient>),
    Made {
        base_url: String,
        runtime: RuntimeType,
        dial: EngineDial,
        client: OnceCell<Option<Arc<BackendClient>>>,
        failed: BackFailed,
    },
}

impl Fronted {
    /// A front holding `front`, the host's connection, over `back`, the gateway's client for the
    /// same engine; an error when `back` is not the gateway's client.
    pub fn over(
        front: Arc<dyn EngineConnection>,
        back: Arc<dyn EngineConnection>,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        let Some(back) = back.downcast_arc::<BackendClient>() else {
            return Err(NOT_A_BACK.to_string());
        };
        let back = Back::Handed(back);
        Ok(Arc::new(Self { front, back }))
    }

    fn around(
        front: Arc<dyn EngineConnection>,
        base_url: &str,
        runtime: RuntimeType,
        dial: &EngineDial,
    ) -> Self {
        let back = Back::Made {
            base_url: base_url.to_string(),
            runtime,
            dial: dial.clone(),
            client: OnceCell::new(),
            failed: BackFailed::default(),
        };
        Self { front, back }
    }

    /// The host's connection, for a host that reads its own type back.
    pub fn front(&self) -> &Arc<dyn EngineConnection> {
        &self.front
    }

    /// The back as it stands: `None` until it is made, and `Some(None)`
    /// for an engine that does not speak the gateway's wire.
    fn standing(&self) -> Option<Option<Arc<BackendClient>>> {
        match &self.back {
            Back::Handed(client) => Some(Some(Arc::clone(client))),
            Back::Made { client, .. } => client.get().cloned(),
        }
    }

    /// The back, made where it is not: the gateway's client connected to
    /// the engine's address and asked its health once ([`asked`]). An
    /// engine that speaks the wire keeps the client. One that does not is
    /// kept too, as `None`, and is not dialed again: so is a runtime the
    /// client has no wire for, which is known ahead of any dial. A connect
    /// that fails, or an ask the channel itself ends, is the error, also of
    /// the calls queued behind it: nothing is kept, and the next call tries again.
    async fn make(&self) -> Result<Option<Arc<BackendClient>>, BackError> {
        let Back::Made {
            base_url,
            runtime,
            dial,
            client,
            failed,
        } = &self.back
        else {
            return Ok(self.standing().flatten());
        };
        let failed_before = failed.count();
        let made = client.get_or_try_init(|| async {
            if let Some(Err(reason)) = dial.policy_guard().map(|guard| guard.check()) {
                return Err(BackError::NotDialed(reason.to_string()));
            }
            if let Some(err) = failed.since(failed_before) {
                return Err(err);
            }
            let url = Endpoint::redacted_str(base_url);
            if !GrpcClient::has_wire(*runtime) {
                tracing::warn!(worker_url = %url, %runtime, "The gateway's client has no wire for the runtime behind a host's connection");
                return Ok(None);
            }
            let stock = match connect_stock_grpc(base_url, *runtime, dial).await {
                Ok(stock) => stock,
                Err(EngineConnectError::NotDialed(reason)) => {
                    return Err(BackError::NotDialed(reason));
                }
                Err(EngineConnectError::Failed(reason)) => {
                    return Err(failed.record(true, reason));
                }
            };
            match asked(stock.health_check()).await {
                Asked::Speaks => {
                    tracing::info!(worker_url = %url, %runtime, "Connected the gateway's client behind a host's connection");
                    Ok(Some(Arc::new(stock)))
                }
                Asked::NoWire => {
                    tracing::warn!(worker_url = %url, %runtime, "The engine behind a host's connection does not speak the gateway's wire");
                    Ok(None)
                }
                Asked::PolicyRefused(reason) => Err(BackError::NotDialed(reason.to_string())),
                Asked::Lost { reason, transport } => Err(failed.record(transport, reason)),
            }
        });
        made.await.cloned()
    }
}

const NOT_A_BACK: &str = "the back of a fronted connection is not the gateway's backend client";

/// The bound of the back's one health ask: the gateway's bound for asking
/// an engine whether it speaks a wire. A request may carry no deadline, and
/// each first request of a worker waits on the one making.
const ASK_BOUND: Duration = Duration::from_secs(CLASSIFY_PROBE_TIMEOUT_SECS);

/// What the back's one health ask says of an engine.
#[derive(Debug, PartialEq, Eq)]
enum Asked {
    Speaks,
    NoWire,
    PolicyRefused(&'static str),
    Lost { reason: String, transport: bool },
}

/// A server answers `Unimplemented` at once, from its router; a health call can be a deep probe, so
/// an ask still pending at the bound reads as an engine that speaks the wire.
async fn asked<T>(ask: impl Future<Output = Result<T, tonic::Status>>) -> Asked {
    match tokio::time::timeout(ASK_BOUND, ask).await {
        Ok(Err(status)) if let Some(r) = smg_grpc_client::channel::policy_refusal(&status) => {
            Asked::PolicyRefused(r)
        }
        Ok(Err(status)) if status.is_no_answer() => {
            let reason = status.client_message();
            Asked::Lost {
                reason: format!("the engine's health call got no answer: {reason}"),
                transport: status.connection_failure().is_some(),
            }
        }
        Ok(Err(status)) if status.code() == tonic::Code::Unimplemented => Asked::NoWire,
        Ok(_) | Err(_) => Asked::Speaks,
    }
}

// Forward the worker runtime's calls to the host, including provided methods.
#[async_trait]
impl EngineConnection for Fronted {
    fn carries_admin_calls(&self) -> bool {
        self.front.carries_admin_calls()
    }

    fn is_alive(&self) -> bool {
        self.front.is_alive()
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        self.front.health_answer().await
    }

    async fn health_check(&self) -> Result<bool, tonic::Status> {
        self.front.health_check().await
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        self.front.get_loads().await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        self.front.flush_cache(timeout_s).await
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        self.front.start_profile(options).await
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        self.front.stop_profile().await
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        self.front.model_labels().await
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        let any: &dyn Any = self.front.as_ref();
        if let Some(client) = any.downcast_ref::<SglangSchedulerClient>() {
            let info = ServerInfo::Sglang(Box::new(client.get_server_info().await?));
            return Ok(server_info_to_labels(&info));
        }
        if let Some(client) = any.downcast_ref::<TokenSpeedSchedulerClient>() {
            let info = ServerInfo::TokenSpeed(Box::new(client.get_server_info().await?));
            return Ok(server_info_to_labels(&info));
        }
        self.front.server_labels().await
    }

    async fn realtime_capabilities(
        &self,
    ) -> Result<Option<smg_worker::realtime::NativeRealtimeCapabilities>, tonic::Status> {
        self.front.realtime_capabilities().await
    }

    async fn kv_engine_id(&self) -> Result<Option<String>, tonic::Status> {
        self.front.kv_engine_id().await
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        self.front.subscribe_kv_events(start_seq).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
        self.front
            .subscribe_kv_events_at(start_seq, publisher_incarnation)
            .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        self.front.subscribe_load_records().await
    }

    async fn subscribe_load_records_for(
        &self,
        dp_rank: Option<usize>,
    ) -> Result<LoadRecordStream, tonic::Status> {
        self.front.subscribe_load_records_for(dp_rank).await
    }
}

/// Each call of the connector is forwarded by hand: a call the trait gains with a default body
/// reads that default here until it is forwarded.
#[derive(Debug)]
pub(crate) struct Fronting(Arc<dyn EngineConnector>);

fn fronted(
    made: Arc<dyn EngineConnection>,
    base_url: &str,
    runtime: RuntimeType,
    dial: &EngineDial,
) -> Arc<dyn EngineConnection> {
    let any: &dyn Any = made.as_ref();
    if any.is::<BackendClient>() || any.is::<Fronted>() {
        return made;
    }
    Arc::new(Fronted::around(made, base_url, runtime, dial))
}

impl Fronting {
    pub(crate) fn around(host: Arc<dyn EngineConnector>) -> Arc<dyn EngineConnector> {
        Arc::new(Self(host))
    }
}

#[async_trait]
impl EngineConnector for Fronting {
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        let made = self.0.connect_grpc(base_url, runtime).await?;
        Ok(fronted(made, base_url, runtime, &EngineDial::default()))
    }

    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        let made = self.0.connect_grpc_with(base_url, runtime, dial).await?;
        Ok(fronted(made, base_url, runtime, dial))
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        self.0.connect_zmq(link).await
    }

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
        self.0.dial_grpc(base_url, timeout).await
    }

    fn supports_tls(&self) -> bool {
        self.0.supports_tls()
    }

    fn is_key_independent_connect_failure(&self, reason: &str) -> bool {
        self.0.is_key_independent_connect_failure(reason)
    }

    async fn http_load_source(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Option<Arc<dyn LoadSource>> {
        self.0.http_load_source(base_url, runtime).await
    }
}

enum Behind {
    Client(Arc<BackendClient>),
    Unmade(Arc<Fronted>),
    NotTheGateways,
}

/// The type is read ahead of the downcast, which consumes its handle.
fn behind(connection: Arc<dyn EngineConnection>) -> Behind {
    let any: &dyn Any = connection.as_ref();
    if any.is::<BackendClient>() {
        let client = connection.downcast_arc();
        return client.map_or(Behind::NotTheGateways, Behind::Client);
    }
    let Some(fronted) = connection.downcast_arc::<Fronted>() else {
        return Behind::NotTheGateways;
    };
    match fronted.standing() {
        Some(Some(client)) => Behind::Client(client),
        Some(None) => Behind::NotTheGateways,
        None => Behind::Unmade(fronted),
    }
}

const NOT_THE_GATEWAYS_REASON: &str = "its engine connection is not the gateway's backend client";

#[cold]
fn not_the_gateways(worker: &dyn Worker) -> WorkerError {
    WorkerError::refused_connect(worker.url(), NOT_THE_GATEWAYS_REASON)
}

async fn made(worker: &dyn Worker, fronted: &Fronted) -> WorkerResult<Arc<BackendClient>> {
    match Box::pin(fronted.make()).await {
        Ok(Some(client)) => Ok(client),
        Ok(None) => Err(not_the_gateways(worker)),
        Err(BackError::NotDialed(reason)) => Err(WorkerError::refused_connect(
            worker.url(),
            format!("the gateway's client behind the host's connection: {reason}"),
        )),
        Err(BackError::Failed(true, reason)) => Err(WorkerError::NetworkError {
            url: worker.url().to_string(),
            error: format!("the gateway's client behind the host's connection: {reason}"),
        }),
        Err(BackError::Failed(false, reason)) => Err(WorkerError::ConnectionFailed {
            url: worker.url().to_string(),
            reason: format!("the gateway's client behind the host's connection: {reason}"),
        }),
    }
}

/// The gateway's client for `worker`, connecting it if needed; `None` for an HTTP worker, an error
/// when the connect fails or the connection is not the gateway's.
pub async fn get_backend_client(worker: &dyn Worker) -> WorkerResult<Option<Arc<BackendClient>>> {
    let connection = match worker.engine_connection_if_initialized() {
        Some(connection) => connection,
        None => match worker.engine_connection().await? {
            Some(connection) => connection,
            None => return Ok(None),
        },
    };
    match behind(connection) {
        Behind::Client(client) => Ok(Some(client)),
        Behind::Unmade(fronted) => made(worker, &fronted).await.map(Some),
        Behind::NotTheGateways => Err(not_the_gateways(worker)),
    }
}

/// [`get_backend_client`] without connecting: `None` for a worker not yet connected, an HTTP
/// worker, or a front whose back is not made yet.
pub fn backend_client_if_initialized(
    worker: &dyn Worker,
) -> WorkerResult<Option<Arc<BackendClient>>> {
    match worker.engine_connection_if_initialized().map(behind) {
        Some(Behind::Client(client)) => Ok(Some(client)),
        Some(Behind::Unmade(_)) | None => Ok(None),
        Some(Behind::NotTheGateways) => Err(not_the_gateways(worker)),
    }
}

pub(crate) fn connected_backend_client(worker: &dyn Worker) -> Option<Arc<BackendClient>> {
    match behind(worker.engine_connection_if_initialized()?) {
        Behind::Client(client) => Some(client),
        Behind::Unmade(_) => None,
        Behind::NotTheGateways => {
            let error = not_the_gateways(worker);
            tracing::error!(%error, "Reading the worker as not connected");
            None
        }
    }
}

/// Nothing answers it: the server ships the embedding to the prefill side over the transfer engine.
pub(crate) async fn send_tokenspeed_encode_frame(
    worker: &dyn Worker,
    rendezvous: &EncodeRendezvous,
    request: tokenspeed_encoder::EncodeRequest,
    mut count: CountAtSend,
) -> Result<(), EncodeDispatchFailure> {
    let shown = worker.redacted_url();
    let client = get_backend_client(worker)
        .await
        .map_err(|e| format!("encode worker {shown} is not connected: {e}"))?
        .ok_or_else(|| format!("encode worker {shown} has no ZMQ connection"))?;
    let BackendClient::Zmq(client) = client.as_ref() else {
        return Err(format!("encode worker {shown} is not a direct-ZMQ worker").into());
    };
    let at_send = &mut || {
        WorkerMetrics::record_worker_request(worker);
        std::mem::take(&mut count).count();
    };
    client
        .encode_tokenspeed_at_send(request, rendezvous, at_send)
        .await
        .map_err(|status| {
            let failed = format!("encode request to {shown} failed");
            EncodeDispatchFailure::call(&failed, status.message(), &status)
        })
}

/// Hand an encode request to a gRPC encode worker over its cached encoder
/// channel, which sends the worker's API key of `dial` on every call. The
/// worker acknowledges after shipping the embedding to the prefill side; a
/// request it did not accept is an error.
pub(crate) async fn send_tokenspeed_encode_rpc(
    endpoint: &str,
    dial: EngineDial,
    request: tokenspeed_encoder::EncodeRequest,
    count: CountAtSend,
) -> Result<(), EncodeDispatchFailure> {
    let shown = || Endpoint::redacted_url(endpoint);
    count.count();
    let client = TokenSpeedEncoderClient::connect_cached_with(endpoint, &dial)
        .await
        .map_err(|e| format!("connect to encode worker {} failed: {e}", shown()))?;
    let response = client.encode(request).await.map_err(|e| {
        let failed = format!("encode RPC to {} failed", shown());
        EncodeDispatchFailure::call(&failed, e.client_message(), &e)
    })?;
    if !response.accepted {
        return Err(format!("encode worker {} did not accept the request", shown()).into());
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub(crate) enum EncodeDispatchFailure {
    Status(Box<tonic::Status>),
    /// The gateway's own words.
    Transport(String),
    LocalRefusal(String),
    Refused {
        encoder: String,
        reason: String,
    },
    /// A transport failure whose `message` may quote the encoder; `logged` does not.
    Quoting {
        message: String,
        logged: String,
        lost: Option<&'static str>,
    },
}

impl From<String> for EncodeDispatchFailure {
    fn from(message: String) -> Self {
        Self::Transport(message)
    }
}

impl EncodeDispatchFailure {
    /// Only a prepared part can identify the encoder to exclude on a fresh attempt.
    pub(crate) fn on_encoder(self, worker: &dyn Worker) -> Self {
        let refused = match &self {
            Self::Transport(_) => true,
            Self::Status(status) => {
                status.breaker_status().is_some()
                    && (is_transport_failure(status)
                        || matches!(
                            status.code(),
                            tonic::Code::Unavailable
                                | tonic::Code::ResourceExhausted
                                | tonic::Code::Cancelled
                        ))
            }
            Self::Quoting { .. } | Self::LocalRefusal(_) | Self::Refused { .. } => false,
        };
        if refused {
            Self::Refused {
                encoder: worker.base_url().to_owned(),
                reason: self.logged(),
            }
        } else {
            self
        }
    }

    fn call(failed: &str, words: &str, status: &tonic::Status) -> Self {
        Self::Quoting {
            message: format!("{failed}: {words}"),
            logged: format!("{failed}: {}", LogStatus(status)),
            lost: status.connection_failure(),
        }
    }

    pub(crate) fn cool_down_if_disconnected(&self, worker: &Arc<dyn Worker>) {
        if let Some(cause) = match self {
            Self::Status(status) => status.connection_failure(),
            Self::Quoting { lost, .. } => *lost,
            Self::Transport(_) | Self::LocalRefusal(_) | Self::Refused { .. } => None,
        } {
            liveness::on_request_transport_failure(worker, cause);
        }
    }

    /// For a log line above DEBUG.
    pub(crate) fn logged(&self) -> String {
        match self {
            Self::Status(status) => LogStatus(status).to_string(),
            Self::Transport(message) | Self::LocalRefusal(message) => message.clone(),
            Self::Refused { reason, .. } => reason.clone(),
            Self::Quoting { logged, .. } => logged.clone(),
        }
    }
}

impl std::fmt::Display for EncodeDispatchFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status(status) => std::fmt::Display::fmt(status, f),
            Self::Transport(message)
            | Self::LocalRefusal(message)
            | Self::Quoting { message, .. } => f.write_str(message),
            Self::Refused { reason, .. } => f.write_str(reason),
        }
    }
}

/// Record a settled SGLang encode RPC: its breaker outcome through `charges` (at most one failure
/// per encoder per request) and its worker-error metric once per RPC. A cancelled encode future
/// never settles, so it leaves the encoder uncharged.
pub(crate) fn record_sglang_encode_outcome(
    worker: &dyn Worker,
    outcome: &Result<(), EncodeDispatchFailure>,
    charges: &Charges,
) {
    match outcome {
        Ok(()) => charges.record_outcome(worker, StatusCode::OK.as_u16()),
        Err(EncodeDispatchFailure::Status(status)) => {
            if let Some(code) = status.breaker_status() {
                charges.record_outcome(worker, code);
            }
            UpstreamClass::account_dispatch_failure(
                worker.worker_type().as_metric_label(),
                worker.connection_mode().as_metric_label(),
                status,
            );
        }
        Err(EncodeDispatchFailure::Transport(_) | EncodeDispatchFailure::Quoting { .. }) => {
            charges.record_failure(worker);
            Metrics::record_worker_error(
                worker.worker_type().as_metric_label(),
                worker.connection_mode().as_metric_label(),
                metrics_labels::ERROR_BACKEND,
            );
        }
        Err(EncodeDispatchFailure::LocalRefusal(_) | EncodeDispatchFailure::Refused { .. }) => {}
    }
}

/// Dispatch one SGLang `Encode` RPC to `worker` and record its circuit-breaker outcome (through
/// `charges`) and worker error metric once the call resolves.
///
/// Only failed gRPC connects ([`WorkerError::NetworkError`] / [`WorkerError::ConnectionFailed`])
/// charge the breaker or error counter; refusals, non-gRPC workers, wrong backends, and drops do not.
pub(crate) async fn send_sglang_encode_rpc(
    worker: &dyn Worker,
    request: sglang_encoder::EncodeRequest,
    timeout: Duration,
    count: CountAtSend,
    charges: &Charges,
) -> Result<(), EncodeDispatchFailure> {
    let backend = match get_backend_client(worker).await {
        Ok(Some(backend)) => backend,
        Ok(None) => {
            return Err(EncodeDispatchFailure::LocalRefusal(
                "encoder connection unavailable".to_string(),
            ));
        }
        Err(err) => {
            if *worker.connection_mode() != ConnectionMode::Grpc
                || !matches!(
                    err,
                    WorkerError::ConnectionFailed { .. } | WorkerError::NetworkError { .. }
                )
            {
                return Err(EncodeDispatchFailure::LocalRefusal(err.to_string()));
            }
            let outcome = Err(EncodeDispatchFailure::Transport(err.to_string()));
            record_sglang_encode_outcome(worker, &outcome, charges);
            return outcome;
        }
    };
    let BackendClient::Grpc(GrpcClient::Sglang(client)) = backend.as_ref() else {
        return Err(EncodeDispatchFailure::LocalRefusal(
            "encoder requires SGLang gRPC".into(),
        ));
    };
    WorkerMetrics::record_worker_request(worker);
    count.count();
    let outcome = client
        .encode_native(request, timeout)
        .await
        .map_err(|status| EncodeDispatchFailure::Status(Box::new(status)));
    record_sglang_encode_outcome(worker, &outcome, charges);
    outcome
}

fn build_zmq_request<B>(
    dialect: ZmqDialect,
    request_id: String,
    body: &B,
    processed_text: String,
    token_ids: Vec<u32>,
    options: GenerateRequestBuildOptions,
    builders: ZmqBuilders<VllmMmBuilder<B>, TokenSpeedMmBuilder<B>, SglangMmBuilder<B>>,
) -> Result<ProtoGenerateRequest, String> {
    let ZmqBuilders {
        vllm,
        tokenspeed,
        sglang,
    } = builders;
    match dialect {
        ZmqDialect::Vllm => {
            let vllm_mm = zmq_vllm_mm(options.multimodal_inputs)?;
            let mut request = finish_vllm_request(vllm_mm.map(|mm| (mm, Vec::new())), |mm| {
                vllm(
                    request_id,
                    body,
                    processed_text,
                    token_ids,
                    mm,
                    OutputConstraint {
                        tool: options.tool_constraints,
                        set_aside: options.format_set_aside,
                    },
                )
            })?;
            request.set_grammar_from_first_token(
                options.first_token_grammar,
                options.require_reasoning,
            );
            Ok(request)
        }
        ZmqDialect::TokenSpeed => {
            let tokenspeed_mm = zmq_tokenspeed_mm(options.multimodal_inputs)?;
            finish_tokenspeed_request(tokenspeed_mm, |mm| {
                tokenspeed(
                    request_id,
                    body,
                    processed_text,
                    token_ids,
                    mm,
                    OutputConstraint {
                        tool: options.tool_constraints,
                        set_aside: options.format_set_aside,
                    },
                )
            })
        }
        // The engine wraps its reasoner around a request's grammar only when the request asks for
        // reasoning, so the request does not ask where the tag has the thought already.
        ZmqDialect::Sglang => {
            let sglang_mm = zmq_sglang_mm(options.multimodal_inputs)?;
            let (sglang_mm, extras) =
                sglang_mm.map_or((None, Vec::new()), |(first, extras)| (Some(first), extras));
            let mut req = sglang(
                request_id,
                body,
                processed_text,
                token_ids,
                SglangGenerateRequestOptions {
                    multimodal_inputs: sglang_mm,
                    tool_call_constraint: options.tool_constraints,
                    format_set_aside: options.format_set_aside,
                    require_reasoning: options.require_reasoning && !options.first_token_grammar,
                },
            )?;
            req.extra_mm_inputs = extras;
            Ok(ProtoGenerateRequest::Sglang(Box::new(req)))
        }
        ZmqDialect::Trtllm => Err(DIRECT_LANE_NOT_FOR_TRTLLM.to_string()),
    }
}

pub(crate) const DIRECT_LANE_NOT_FOR_TRTLLM: &str =
    "a TensorRT-LLM engine is served through its gRPC \
                                          servicer, not the gateway's direct ZMQ lane";

fn build_zmq_plain_request<B, T>(
    dialect: ZmqDialect,
    request_id: String,
    body: &B,
    text: T,
    token_ids: Vec<u32>,
    builders: ZmqBuilders<
        VllmPlainBuilder<B, T>,
        TokenSpeedPlainBuilder<B, T>,
        SglangPlainBuilder<B, T>,
    >,
) -> Result<ProtoGenerateRequest, String> {
    let ZmqBuilders {
        vllm,
        tokenspeed,
        sglang,
    } = builders;
    match dialect {
        ZmqDialect::Vllm => Ok(ProtoGenerateRequest::Vllm(Box::new(vllm(
            request_id, body, text, token_ids,
        )?))),
        ZmqDialect::TokenSpeed => Ok(ProtoGenerateRequest::TokenSpeed(Box::new(tokenspeed(
            request_id, body, text, token_ids,
        )?))),
        ZmqDialect::Sglang => Ok(ProtoGenerateRequest::Sglang(Box::new(sglang(
            request_id, body, text, token_ids,
        )?))),
        ZmqDialect::Trtllm => Err(DIRECT_LANE_NOT_FOR_TRTLLM.to_string()),
    }
}

fn zmq_vllm_mm(
    inputs: Option<MultimodalData>,
) -> Result<Option<vllm_proto::MultimodalInputs>, String> {
    inputs
        .map(|mm| match mm {
            MultimodalData::Vllm(data) => {
                let (primary, extra) = data.into_protos();
                if !extra.is_empty() {
                    return Err(
                        "the vLLM ZMQ backend takes one modality per request; mixed image and \
                         video requests need the gRPC backend"
                            .to_string(),
                    );
                }
                Ok(primary)
            }
            other => Err(mm_variant_mismatch("vLLM", &other)),
        })
        .transpose()
}

fn zmq_tokenspeed_mm(
    inputs: Option<MultimodalData>,
) -> Result<Option<tokenspeed_proto::MultimodalInputs>, String> {
    inputs
        .map(|mm| match mm {
            // No RDMA staging: the ZMQ engine reads tensors inline off the wire
            // and has no puller for `remote` payloads.
            MultimodalData::TokenSpeed(data) => Ok(data.into_proto(false)),
            other => Err(mm_variant_mismatch("TokenSpeed", &other)),
        })
        .transpose()
}

fn zmq_sglang_mm(
    inputs: Option<MultimodalData>,
) -> Result<
    Option<(
        sglang_proto::MultimodalInputs,
        Vec<sglang_proto::MultimodalInputs>,
    )>,
    String,
> {
    inputs
        .map(|mm| match mm {
            MultimodalData::Sglang(data) => Ok(data.into_protos()),
            other => Err(mm_variant_mismatch("SGLang", &other)),
        })
        .transpose()
}

fn mm_variant_mismatch(expected: &str, got: &MultimodalData) -> String {
    let got = match got {
        MultimodalData::Sglang(_) => "SGLang",
        MultimodalData::Vllm(_) => "vLLM",
        MultimodalData::Trtllm(_) => "TRT-LLM",
        MultimodalData::TokenSpeed(_) => "TokenSpeed",
    };
    format!("multimodal data variant mismatch: {expected} ZMQ backend got {got} data")
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{
        collections::VecDeque,
        fs,
        path::{Path, PathBuf},
    };

    use metrics_exporter_prometheus::PrometheusBuilder;
    use parking_lot::Mutex;
    use smg_grpc_client::{
        sglang_encoder_proto::sglang_encoder_server::{SglangEncoder, SglangEncoderServer},
        stamp_media_code, WorkerMediaFault,
    };
    use smg_worker::{
        health::{
            circuit_breaker::{CircuitBreakerConfig, CircuitState},
            resilience::ResolvedResilience,
        },
        identity::{
            basic::{WorkerMetadata, WorkerType},
            error::WorkerResult,
        },
        test_support::{no_health_check, NoEngine, RefusedAddress},
        worker::WorkerStatus,
    };
    use tokio::sync::oneshot;

    use super::*;
    use crate::routers::grpc::test_engine::{mock_engine, mock_engine_asking, serve_on_loopback};

    pub(crate) enum ScriptedEncodeReply {
        Immediate(Result<(), tonic::Status>),
        Delayed {
            arrived: oneshot::Sender<()>,
            release: oneshot::Receiver<Result<(), tonic::Status>>,
            dropped: Option<oneshot::Sender<()>>,
        },
    }

    struct NotifyOnDrop(Option<oneshot::Sender<()>>);

    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    struct ScriptedSglangEncoder {
        replies: Mutex<VecDeque<ScriptedEncodeReply>>,
    }

    #[tonic::async_trait]
    impl SglangEncoder for ScriptedSglangEncoder {
        async fn encode(
            &self,
            _request: tonic::Request<sglang_encoder::EncodeRequest>,
        ) -> Result<tonic::Response<sglang_encoder::EncodeResponse>, tonic::Status> {
            let reply = self
                .replies
                .lock()
                .pop_front()
                .unwrap_or_else(|| ScriptedEncodeReply::Immediate(Ok(())));
            match reply {
                ScriptedEncodeReply::Immediate(result) => {
                    result.map(|()| tonic::Response::new(sglang_encoder::EncodeResponse::default()))
                }
                ScriptedEncodeReply::Delayed {
                    arrived,
                    release,
                    dropped,
                } => {
                    let _drop_guard = NotifyOnDrop(dropped);
                    let _ = arrived.send(());
                    match release.await {
                        Ok(result) => result.map(|()| {
                            tonic::Response::new(sglang_encoder::EncodeResponse::default())
                        }),
                        Err(_) => Err(tonic::Status::cancelled("test channel closed")),
                    }
                }
            }
        }

        async fn send(
            &self,
            _request: tonic::Request<sglang_encoder::SendRequest>,
        ) -> Result<tonic::Response<sglang_encoder::SendResponse>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused in unit test"))
        }

        async fn scheduler_receive_url(
            &self,
            _request: tonic::Request<sglang_encoder::SchedulerReceiveUrlRequest>,
        ) -> Result<tonic::Response<sglang_encoder::SchedulerReceiveUrlResponse>, tonic::Status>
        {
            Err(tonic::Status::unimplemented("unused in unit test"))
        }
    }

    pub(crate) async fn spawn_scripted_sglang_encoder(
        replies: Vec<ScriptedEncodeReply>,
        cb_config: CircuitBreakerConfig,
    ) -> (Arc<dyn Worker>, tokio::task::JoinHandle<()>) {
        spawn_scripted_sglang_encoder_with_labels(replies, cb_config, &[]).await
    }

    pub(crate) async fn spawn_scripted_sglang_encoder_with_labels(
        replies: Vec<ScriptedEncodeReply>,
        cb_config: CircuitBreakerConfig,
        labels: &[(&str, &str)],
    ) -> (Arc<dyn Worker>, tokio::task::JoinHandle<()>) {
        let router = tonic::transport::Server::builder().add_service(SglangEncoderServer::new(
            ScriptedSglangEncoder {
                replies: Mutex::new(VecDeque::from(replies)),
            },
        ));
        let (addr, server) = serve_on_loopback(router).await;
        let mut builder = BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Grpc)
            .circuit_breaker_config(cb_config)
            .health_config(no_health_check());
        for &(key, value) in labels {
            builder = builder.label(key, value);
        }
        (Arc::new(builder.build()), server)
    }

    pub(crate) fn encode_cb(
        failure_threshold: u32,
        timeout_duration: Duration,
    ) -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            failure_threshold,
            success_threshold: 1,
            timeout_duration,
            window_duration: Duration::from_secs(60),
        }
    }

    pub(crate) fn with_encode_metrics_rt<F, Fut>(f: F) -> String
    where
        F: FnOnce(metrics_exporter_prometheus::PrometheusHandle) -> Fut,
        Fut: Future<Output = ()>,
    {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let inner = handle.clone();
        metrics::with_local_recorder(&recorder, || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(f(inner));
        });
        handle.render()
    }

    pub(crate) async fn send_encode(
        worker: &dyn Worker,
        req_id: &str,
    ) -> Result<(), EncodeDispatchFailure> {
        send_sglang_encode_rpc(
            worker,
            sglang_encoder::EncodeRequest {
                req_id: req_id.to_string(),
                mm_items: vec!["https://example.test/image.png".to_string()],
                num_parts: 1,
                part_idx: 0,
                modality: "image".to_string(),
                prefill_host: "127.0.0.1".to_string(),
                ..Default::default()
            },
            Duration::from_secs(5),
            CountAtSend::default(),
            &Charges::default(),
        )
        .await
    }

    pub(crate) fn encode_error_count(rendered: &str, error_type: &str) -> Option<u64> {
        rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_worker_errors_total{")
                    && line.contains(r#"worker_type="encode""#)
                    && line.contains(r#"connection_mode="grpc""#)
                    && line.contains(&format!(r#"error_type="{error_type}""#))
            })
            .and_then(|line| line.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    #[tokio::test]
    async fn a_connected_workers_client_is_the_slots_own_allocation() {
        let (url, engine) = mock_engine("m").await;
        let worker = BasicWorkerBuilder::new(url.replacen("http://", "grpc://", 1))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .build();
        assert!(backend_client_if_initialized(&worker).unwrap().is_none());

        let connected = get_backend_client(&worker).await.unwrap().unwrap();
        let again = get_backend_client(&worker).await.unwrap().unwrap();
        let peeked = backend_client_if_initialized(&worker).unwrap().unwrap();
        assert!(Arc::ptr_eq(&connected, &again));
        assert!(Arc::ptr_eq(&connected, &peeked));
        let read = connected_backend_client(&worker).expect("connected");
        assert!(Arc::ptr_eq(&connected, &read));
        let slot = worker.engine_connection_if_initialized();
        assert!(slot.is_some_and(|slot| slot.downcast_arc::<Fronted>().is_none()));
        engine.abort();
    }

    #[tokio::test]
    async fn an_engine_that_answers_unhealthy_reads_unhealthy_through_the_handle() {
        let (url, engine) = mock_engine("m").await;
        let port: u16 = url
            .rsplit(':')
            .next()
            .and_then(|port| port.parse().ok())
            .expect("the mock engine's port");
        let connection = BackendConnector
            .connect_grpc(
                &url.replacen("http://", "grpc://", 1),
                RuntimeType::TokenSpeed,
            )
            .await
            .expect("the mock engine connects");
        assert!(connection.health_check().await.expect("the engine answers"));

        mock_worker::overrides::for_port(port).set_serving(false);
        assert!(!connection.health_check().await.expect("the engine answers"));
        let (labels, rejected) = track_rejected_dp_width(connection.server_labels()).await;
        let labels = labels.expect("server_labels succeeds on mock engine");
        assert_eq!(
            labels.get("enable_dp_attention").map(String::as_str),
            Some("true")
        );
        assert!(!rejected);
        engine.abort();
    }

    #[tokio::test]
    async fn a_worker_the_gateway_builds_carries_the_gateways_connector() {
        let worker = BasicWorkerBuilder::new("grpc://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build();

        let connector = worker.engine_connector.as_ref().expect("the default");
        assert_eq!(format!("{connector:?}"), "BackendConnector");
    }

    #[tokio::test]
    async fn a_connection_the_gateway_did_not_make_is_an_error_that_says_so() {
        let worker = BasicWorkerBuilder::new("grpc://engine:50051")
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .engine_connection(NoEngine)
            .build();

        for refusal in [
            get_backend_client(&worker).await.err(),
            backend_client_if_initialized(&worker).err(),
        ] {
            let refusal = refusal.expect("an error, never None").to_string();
            assert!(
                refusal.contains("not the gateway's backend client"),
                "{refusal}"
            );
        }
        assert!(connected_backend_client(&worker).is_none());
    }

    #[tokio::test]
    async fn a_worker_the_gateway_builds_sends_its_api_key_on_every_call() {
        const KEY: &str = "made-up-key";
        let (url, engine) = mock_engine_asking("m", KEY).await;
        let url = url.replacen("http://", "grpc://", 1);
        for key in [Some(KEY), None] {
            let mut builder = BasicWorkerBuilder::new(&url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .health_config(no_health_check());
            if let Some(key) = key {
                builder = builder.api_key(key);
            }
            let worker = builder.build();
            let client = get_backend_client(&worker).await.unwrap().unwrap();
            let answer = client.health_check().await.map_err(|status| status.code());
            match key {
                Some(_) => assert!(answer.expect("the keyed call is served").healthy),
                None => assert_eq!(answer.err(), Some(tonic::Code::Unauthenticated)),
            }
        }
        engine.abort();
    }

    /// A host's connector that keeps the API key each keyed gRPC connect
    /// brought, and makes a connection of its own.
    #[derive(Debug, Default)]
    struct TakesKeys(std::sync::Mutex<Vec<Option<String>>>);

    #[async_trait]
    impl EngineConnector for TakesKeys {
        async fn connect_grpc(
            &self,
            base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Hosts.connect_grpc(base_url, runtime).await
        }

        async fn connect_grpc_with(
            &self,
            base_url: &str,
            runtime: RuntimeType,
            dial: &EngineDial,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            let key = dial.api_key().map(str::to_owned);
            self.0.lock().expect("the keys").push(key);
            Hosts.connect_grpc(base_url, runtime).await
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Hosts.connect_zmq(link).await
        }

        async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
            Hosts.dial_grpc(base_url, timeout).await
        }
    }

    #[tokio::test]
    async fn the_wrap_hands_the_workers_key_to_the_host_and_to_its_own_client() {
        const KEY: &str = "made-up-key";
        let (url, engine) = mock_engine_asking("m", KEY).await;
        let url = url.replacen("http://", "grpc://", 1);
        let host = Arc::new(TakesKeys::default());
        let worker = BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .health_config(no_health_check())
            .api_key(KEY)
            .engine_connector(Fronting::around(host.clone()))
            .build();

        let client = get_backend_client(&worker).await.unwrap().unwrap();
        assert_eq!(*host.0.lock().expect("the keys"), [Some(KEY.to_owned())]);
        let answer = client.health_check().await;
        assert!(answer.expect("the back's keyed call is served").healthy);
        engine.abort();
    }

    #[derive(Debug)]
    struct Hosts;

    #[async_trait]
    impl EngineConnector for Hosts {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::new(NoEngine))
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector.connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    fn hosted(url: &str, runtime: RuntimeType) -> impl Worker {
        hosted_by(Arc::new(Hosts), url, runtime)
    }

    fn hosted_by(host: Arc<dyn EngineConnector>, url: &str, runtime: RuntimeType) -> impl Worker {
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .health_config(no_health_check())
            .engine_connector(Fronting::around(host))
            .build()
    }

    #[tokio::test]
    async fn a_worker_on_a_hosts_connection_is_reached_through_the_gateways_client() {
        let (url, engine) = mock_engine("m").await;
        let url = url.replacen("http://", "grpc://", 1);
        let worker = hosted(&url, RuntimeType::TokenSpeed);
        let slot = worker.engine_connection().await.unwrap();
        assert!(backend_client_if_initialized(&worker).unwrap().is_none());
        assert!(connected_backend_client(&worker).is_none());

        let client = get_backend_client(&worker).await.unwrap().unwrap();
        let again = get_backend_client(&worker).await.unwrap().unwrap();
        let peeked = backend_client_if_initialized(&worker).unwrap().unwrap();
        let read = connected_backend_client(&worker).expect("made");
        for other in [&again, &peeked, &read] {
            assert!(Arc::ptr_eq(&client, other));
        }
        let health = client.health_check().await.expect("the engine answers");
        assert!(health.healthy);

        let fronted = slot.and_then(|connection| connection.downcast_arc::<Fronted>());
        let front = Arc::clone(fronted.expect("the gateway's front").front());
        assert!(front.downcast_arc::<NoEngine>().is_some());
        engine.abort();
    }

    /// An engine that does not speak the gateway's wire answers the back's
    /// one health ask `Unimplemented`. Its worker is refused by name on
    /// each reader, and the engine is not dialed again: the refusal stands
    /// with the engine gone.
    #[tokio::test]
    async fn an_engine_that_speaks_no_wire_of_the_gateways_is_refused_by_name_and_dialed_once() {
        let (url, engine) = mock_engine("m").await;
        let url = url.replacen("http://", "grpc://", 1);
        let worker = hosted(&url, RuntimeType::Vllm);
        let refused = |refusal: Option<WorkerError>| {
            let refusal = refusal.expect("an error").to_string();
            assert!(
                refusal.contains("not the gateway's backend client"),
                "{refusal}"
            );
        };
        refused(get_backend_client(&worker).await.err());

        engine.abort();
        engine.await.expect_err("the engine is gone");
        refused(get_backend_client(&worker).await.err());
        refused(backend_client_if_initialized(&worker).err());
        assert!(connected_backend_client(&worker).is_none());
    }

    #[tokio::test]
    async fn an_unreachable_engine_behind_a_front_fails_the_request_and_is_tried_again() {
        let worker = hosted("grpc://127.0.0.1:1", RuntimeType::TokenSpeed);
        for _ in 0..2 {
            let refusal = get_backend_client(&worker).await.err();
            let refusal = refusal.expect("nothing listens").to_string();
            assert!(
                refusal.contains("the gateway's client behind the host's connection"),
                "{refusal}"
            );
            assert!(backend_client_if_initialized(&worker).unwrap().is_none());
        }
    }

    #[tokio::test]
    async fn the_requests_queued_behind_a_failed_connect_take_its_failure() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("grpc://{}", listener.local_addr().unwrap());
        let accepts = AtomicUsize::new(0);
        let server = async {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                accepts.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(300)).await;
                drop(socket);
            }
        };
        let worker = hosted(&url, RuntimeType::TokenSpeed);
        let refused = |refusal: Option<WorkerError>| {
            let refusal = refusal.expect("no engine answers").to_string();
            assert!(
                refusal.contains("the gateway's client behind the host's connection"),
                "{refusal}"
            );
        };
        let requests = async {
            let (first, second, third) = tokio::join!(
                get_backend_client(&worker),
                get_backend_client(&worker),
                get_backend_client(&worker),
            );
            for refusal in [first, second, third] {
                refused(refusal.err());
            }
            assert_eq!(accepts.load(Ordering::SeqCst), 1);

            refused(get_backend_client(&worker).await.err());
            assert_eq!(accepts.load(Ordering::SeqCst), 2);
        };

        tokio::select! {
            () = server => panic!("the listener serves until the requests end"),
            () = requests => {}
        }
    }

    pub(crate) fn connectorless_grpc_worker(
        url: &str,
        model: &str,
        cb: CircuitBreakerConfig,
        hc: openai_protocol::worker::HealthCheckConfig,
    ) -> Arc<dyn Worker> {
        use openai_protocol::model_card::ModelCard;
        Arc::new(
            <builder::BasicWorkerBuilder>::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(model))
                .circuit_breaker_config(cb)
                .health_config(hc)
                .build(),
        )
    }

    #[tokio::test]
    async fn only_a_connect_that_was_never_dialed_is_a_refused_one() {
        use smg_worker::test_support::without_runtime_state;

        let closed = RefusedAddress::reserve();
        let plain = format!("grpc://127.0.0.1:{}", closed.port());
        let tls = plain.replacen("grpc://", "grpcs://", 1);
        let stock = |url: &str, runtime| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(runtime)
                    .health_config(no_health_check())
                    .build(),
            )
        };
        let speed = RuntimeType::TokenSpeed;
        let bare: Arc<dyn Worker> = Arc::new(
            <builder::BasicWorkerBuilder>::new(&plain)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(speed)
                .build(),
        );
        let tls_front: Arc<dyn Worker> =
            Arc::new(hosted_by(Arc::new(Sourced(Arc::new(NoLoads))), &tls, speed));
        let cases: [(&str, Arc<dyn Worker>, bool); 9] = [
            ("a dead engine", stock(&plain, speed), false),
            (
                "dead engine behind a front",
                Arc::new(hosted(&plain, speed)),
                false,
            ),
            (
                "dead engine through UnobservableWorker",
                without_runtime_state(stock(&plain, speed)),
                false,
            ),
            ("no TLS settings", stock(&tls, speed), true),
            ("no TLS behind a front", Arc::new(hosted(&tls, speed)), true),
            (
                "no TLS on back behind TLS-capable front",
                Arc::clone(&tls_front),
                true,
            ),
            ("schemeless origin", stock("worker:8080", speed), true),
            ("no wire", stock(&plain, RuntimeType::Generic), true),
            ("no connector", bare, true),
        ];
        for (case, worker, refused) in cases {
            for ask in 1..=2 {
                let error = get_backend_client(worker.as_ref())
                    .await
                    .err()
                    .expect("nothing listens");
                let (expected, prefix) = if refused {
                    (
                        matches!(error, WorkerError::ConnectRefused { .. }),
                        "Connection failed for worker",
                    )
                } else {
                    (
                        matches!(error, WorkerError::NetworkError { .. }),
                        "Network error for worker",
                    )
                };
                assert!(expected, "{case}, ask {ask}: {error:?}");
                let text = error.to_string();
                let shown = format!("{prefix} {}: ", worker.url());
                assert!(text.starts_with(&shown), "{case}: {text}");
            }
        }
        // A pre-dial refusal on a fronted back must preserve its real cause and not poison the
        // cached cell as `NotTheGateways`.
        let again = get_backend_client(tls_front.as_ref())
            .await
            .err()
            .expect("missing TLS");
        assert!(
            matches!(&again, WorkerError::ConnectRefused { reason, .. } if reason.contains("TLS config required")),
            "{again:?}"
        );
        assert!(
            matches!(backend_client_if_initialized(tls_front.as_ref()), Ok(None)),
            "a local refusal must leave the back uninitialized, not NotTheGateways"
        );
    }

    #[derive(Debug)]
    pub(crate) struct FixedConnectErrorWorker {
        pub(crate) inner: Arc<dyn Worker>,
        pub(crate) make_err: fn(&str) -> WorkerError,
    }

    #[async_trait]
    impl Worker for FixedConnectErrorWorker {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.inner.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.inner.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.inner.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.inner.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            Err((self.make_err)(self.inner.url()))
        }
    }

    #[test]
    fn an_encoder_is_charged_for_a_failed_connect_and_not_for_a_refused_one() {
        use smg_worker::test_support::without_runtime_state;

        #[derive(Clone, Copy)]
        enum Kind {
            Plain,
            Wrapped,
            NoTls,
            Retryable(&'static [u16]),
            Cap503,
            Http,
            ZmqNoConnector,
            ZmqPending,
            Custom(fn(&str) -> WorkerError),
        }

        let cases: [(&str, Kind, Option<u64>, CircuitState); 12] = [
            ("plain", Kind::Plain, Some(2), CircuitState::Open),
            ("wrapped", Kind::Wrapped, Some(2), CircuitState::Open),
            ("no-tls", Kind::NoTls, None, CircuitState::Closed),
            (
                "retryable-503",
                Kind::Retryable(&[503]),
                Some(2),
                CircuitState::Open,
            ),
            (
                "retryable-502",
                Kind::Retryable(&[502]),
                Some(2),
                CircuitState::Open,
            ),
            (
                "retryable-empty",
                Kind::Retryable(&[]),
                Some(2),
                CircuitState::Open,
            ),
            ("cap-503", Kind::Cap503, Some(2), CircuitState::Open),
            ("http", Kind::Http, None, CircuitState::Closed),
            (
                "zmq-no-connector",
                Kind::ZmqNoConnector,
                None,
                CircuitState::Closed,
            ),
            ("zmq-pending", Kind::ZmqPending, None, CircuitState::Closed),
            (
                "operation-failed",
                Kind::Custom(|url| WorkerError::OperationFailed {
                    url: url.to_string(),
                    operation: "Connection".to_string(),
                    reason: "not a dial failure".to_string(),
                }),
                None,
                CircuitState::Closed,
            ),
            (
                "invalid-config",
                Kind::Custom(|_| WorkerError::InvalidConfiguration {
                    message: "bad encoder setup".to_string(),
                }),
                None,
                CircuitState::Closed,
            ),
        ];

        for (label, kind, errors, breaker) in cases {
            let rendered = with_encode_metrics_rt(|_| async move {
                let closed = RefusedAddress::reserve();
                let mut resilience = ResolvedResilience::default();
                match kind {
                    Kind::Retryable(codes) => {
                        resilience.retryable_status_codes = codes.iter().copied().collect();
                    }
                    Kind::Cap503 => {
                        resilience.capacity_status_codes = [503].into_iter().collect();
                    }
                    Kind::Plain
                    | Kind::Wrapped
                    | Kind::NoTls
                    | Kind::Http
                    | Kind::ZmqNoConnector
                    | Kind::ZmqPending
                    | Kind::Custom(_) => {}
                }
                let inner: Arc<dyn Worker> = if matches!(kind, Kind::ZmqNoConnector) {
                    Arc::new(
                        <builder::BasicWorkerBuilder>::new(format!(
                            "tcp://127.0.0.1:{}",
                            closed.port()
                        ))
                        .worker_type(WorkerType::Encode)
                        .connection_mode(ConnectionMode::Zmq)
                        .runtime_type(RuntimeType::Sglang)
                        .resilience(resilience)
                        .circuit_breaker_config(encode_cb(2, Duration::from_secs(60)))
                        .health_config(no_health_check())
                        .build(),
                    )
                } else {
                    let (mode, scheme) = match kind {
                        Kind::Http => (ConnectionMode::Http, "http"),
                        Kind::ZmqPending => (ConnectionMode::Zmq, "tcp"),
                        Kind::NoTls => (ConnectionMode::Grpc, "grpcs"),
                        _ => (ConnectionMode::Grpc, "grpc"),
                    };
                    let url = format!("{scheme}://127.0.0.1:{}", closed.port());
                    Arc::new(
                        BasicWorkerBuilder::new(url)
                            .worker_type(WorkerType::Encode)
                            .connection_mode(mode)
                            .runtime_type(RuntimeType::Sglang)
                            .resilience(resilience)
                            .circuit_breaker_config(encode_cb(2, Duration::from_secs(60)))
                            .health_config(no_health_check())
                            .build(),
                    )
                };
                let worker: Arc<dyn Worker> = match kind {
                    Kind::Wrapped => without_runtime_state(Arc::clone(&inner)),
                    Kind::Custom(make_err) => Arc::new(FixedConnectErrorWorker {
                        inner: Arc::clone(&inner),
                        make_err,
                    }),
                    Kind::Plain
                    | Kind::NoTls
                    | Kind::Retryable(_)
                    | Kind::Cap503
                    | Kind::Http
                    | Kind::ZmqNoConnector
                    | Kind::ZmqPending => Arc::clone(&inner),
                };
                let first = send_encode(worker.as_ref(), "first").await;
                assert!(first.is_err(), "{label} #1");
                if errors.is_none() {
                    assert!(
                        matches!(first, Err(EncodeDispatchFailure::LocalRefusal(_))),
                        "{label} #1: {first:?}"
                    );
                }
                assert_eq!(
                    inner.circuit_breaker_state(),
                    CircuitState::Closed,
                    "{label} #1"
                );
                assert!(send_encode(worker.as_ref(), "second").await.is_err());
                assert_eq!(inner.circuit_breaker_state(), breaker, "{label} #2");
                assert_eq!(inner.stall_reason(), None, "{label}: no encode cooldown");
                inner.abort_background_tasks();
            });
            if errors.is_none() {
                assert!(
                    !rendered.contains("smg_worker_errors_total{"),
                    "{label}:\n{rendered}"
                );
            } else {
                let counted = encode_error_count(&rendered, metrics_labels::ERROR_BACKEND);
                assert_eq!(counted, errors, "{label}:\n{rendered}");
            }
        }
    }

    #[tokio::test]
    async fn a_runtime_with_no_wire_behind_a_front_is_refused_by_name_with_no_dial() {
        let worker = hosted("grpc://127.0.0.1:1", RuntimeType::Generic);
        let refusal = get_backend_client(&worker).await.err();
        let refusal = refusal.expect("an error").to_string();
        assert!(
            refusal.contains("not the gateway's backend client"),
            "{refusal}"
        );
        assert!(backend_client_if_initialized(&worker).is_err());
        assert!(connected_backend_client(&worker).is_none());
    }

    #[tokio::test]
    async fn the_backs_health_ask_tells_the_engines_answer_from_the_channels_own() {
        use smg_grpc_client::h2;

        let answer = |status| asked(std::future::ready(Err::<bool, _>(status)));
        assert_eq!(asked(std::future::ready(Ok(true))).await, Asked::Speaks);
        assert_eq!(asked(std::future::ready(Ok(false))).await, Asked::Speaks);
        let own = tonic::Status::unavailable("loading");
        assert_eq!(answer(own).await, Asked::Speaks);
        let no_wire = tonic::Status::unimplemented("no such service");
        assert_eq!(answer(no_wire).await, Asked::NoWire);
        use smg_worker::{
            connection::http_client::STALE_POOL_TLS_POLICY, worker::GrpcPolicyRefusal,
        };
        let mut policy = tonic::Status::unavailable(STALE_POOL_TLS_POLICY);
        policy.set_source(Arc::new(GrpcPolicyRefusal(STALE_POOL_TLS_POLICY)));
        assert_eq!(
            answer(policy).await,
            Asked::PolicyRefused(STALE_POOL_TLS_POLICY)
        );

        use crate::routers::grpc::testing::{call_ended, PeerEnd};

        let Err(refused) = smg_grpc_client::connect_channel("grpc://127.0.0.1:1").await else {
            panic!("nothing listens on port 1");
        };
        let reset = h2::Error::from(h2::Reason::PROTOCOL_ERROR);
        for (no_answer, expected_transport) in [
            (tonic::Status::from_error(Box::new(reset)), false),
            (call_ended(PeerEnd::Dies).await, true),
            (call_ended(PeerEnd::ResetsTheStream).await, false),
            (call_ended(PeerEnd::RefusesByGoaway).await, false),
            (tonic::Status::from_error(refused), true),
            (smg_grpc_client::keep_alive_timeout_status(), true),
            (tonic::Status::cancelled("operation was canceled"), false),
        ] {
            let lost = answer(no_answer).await;
            assert!(
                matches!(
                    &lost,
                    Asked::Lost { reason, transport }
                        if reason.contains("no answer") && *transport == expected_transport
                ),
                "{lost:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_fronted_back_that_meets_a_stale_tls_policy_returns_a_refusal_without_charging() {
        use std::collections::HashSet;

        use smg_worker::{
            connection::{
                backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
                http_client::STALE_POOL_TLS_POLICY,
            },
            inference_pool::InferencePoolKey,
        };

        let closed = RefusedAddress::reserve();
        let url = format!("grpc://127.0.0.1:{}", closed.port());
        let pool_key = InferencePoolKey::new("ml", "fronted-pool").unwrap();
        let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
        tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool_key.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&tls_registry), pool_key);
        let worker = BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .health_config(no_health_check())
            .engine_connector(Fronting::around(Arc::new(Hosts)))
            .http_client_policy_guard(guard)
            .build();
        let connection = worker.engine_connection().await.unwrap().unwrap();
        let fronted = connection.downcast_arc::<Fronted>().expect("fronted");

        // Revoke plaintext permission after the front is handed out, before `Fronted::make` runs:
        // `made` must return `ConnectRefused` without dialing the closed address or caching `None`.
        tls_registry.replace_snapshot(HashMap::new(), HashSet::new());
        let err = made(&worker, &fronted)
            .await
            .err()
            .expect("revoked plaintext policy must refuse the back");
        assert!(
            matches!(&err, WorkerError::ConnectRefused { reason, .. } if reason.contains(STALE_POOL_TLS_POLICY)),
            "{err:?}"
        );
        assert!(fronted.standing().is_none());
        let Back::Made { failed, .. } = &fronted.back else {
            panic!("expected lazy back");
        };
        assert_eq!(failed.count(), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn an_ask_still_pending_at_its_bound_reads_as_an_engine_that_speaks_the_wire() {
        let started = tokio::time::Instant::now();
        let pending = asked(std::future::pending::<Result<bool, tonic::Status>>()).await;
        let waited = started.elapsed();
        assert!(
            waited >= ASK_BOUND && waited < ASK_BOUND + Duration::from_millis(2),
            "{waited:?}"
        );
        assert_eq!(pending, Asked::Speaks);
    }

    /// The back ends with the host's connection: when the worker's
    /// connection goes, the gateway's client behind it goes too.
    #[tokio::test]
    async fn a_fronts_back_ends_with_the_hosts_connection() {
        let (url, engine) = mock_engine("m").await;
        let url = url.replacen("http://", "grpc://", 1);
        let worker = hosted(&url, RuntimeType::TokenSpeed);
        let client = get_backend_client(&worker).await.unwrap().unwrap();
        let back = Arc::downgrade(&client);
        drop(client);
        assert!(back.upgrade().is_some());
        drop(worker);
        assert!(back.upgrade().is_none());
        engine.abort();
    }

    #[tokio::test]
    async fn a_host_hands_the_gateways_client_it_holds_over_as_the_back() {
        let (url, engine) = mock_engine("m").await;
        let url = url.replacen("http://", "grpc://", 1);
        let stock = BackendConnector.connect_grpc(&url, RuntimeType::TokenSpeed);
        let stock = stock.await.expect("the mock engine connects");
        let fronted = Fronted::over(Arc::new(NoEngine), Arc::clone(&stock)).expect("a front");
        let Behind::Client(back) = behind(Arc::clone(&fronted)) else {
            panic!("the handed back stands");
        };
        let stock = stock.downcast_arc::<BackendClient>();
        assert!(stock.is_some_and(|stock| Arc::ptr_eq(&stock, &back)));

        let refused = Fronted::over(Arc::new(NoEngine), Arc::new(NoEngine)).err();
        assert_eq!(refused.as_deref(), Some(NOT_A_BACK));
        let refused = Fronted::over(Arc::new(NoEngine), fronted).err();
        assert_eq!(refused.as_deref(), Some(NOT_A_BACK));
        engine.abort();
    }

    #[derive(Debug)]
    struct HandsOver;

    #[async_trait]
    impl EngineConnector for HandsOver {
        async fn connect_grpc(
            &self,
            base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            let stock = BackendConnector.connect_grpc(base_url, runtime).await?;
            Fronted::over(Arc::new(NoEngine), stock).map_err(EngineConnectError::not_dialed)
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector.connect_zmq(link).await
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_hosts_own_front_is_not_fronted_again() {
        let (url, engine) = mock_engine("m").await;
        let url = url.replacen("http://", "grpc://", 1);
        let worker = hosted_by(Arc::new(HandsOver), &url, RuntimeType::TokenSpeed);
        let slot = worker.engine_connection().await.unwrap();
        let fronted = slot.and_then(|connection| connection.downcast_arc::<Fronted>());
        let fronted = fronted.expect("the host's front");
        let front = Arc::clone(fronted.front());
        assert!(front.downcast_arc::<NoEngine>().is_some());
        let handed = fronted.standing().flatten().expect("the handed back");

        let peeked = backend_client_if_initialized(&worker).unwrap();
        assert!(peeked.is_some_and(|peeked| Arc::ptr_eq(&handed, &peeked)));
        let client = get_backend_client(&worker).await.unwrap();
        assert!(client.is_some_and(|client| Arc::ptr_eq(&handed, &client)));
        engine.abort();
    }

    struct Sourced(Arc<dyn LoadSource>);

    impl std::fmt::Debug for Sourced {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Sourced")
        }
    }

    struct NoLoads;

    #[async_trait]
    impl LoadSource for NoLoads {
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            Err(tonic::Status::unavailable("no engine"))
        }
    }

    #[async_trait]
    impl EngineConnector for Sourced {
        async fn connect_grpc(
            &self,
            base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Hosts.connect_grpc(base_url, runtime).await
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Hosts.connect_zmq(link).await
        }

        async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
            Hosts.dial_grpc(base_url, timeout).await
        }

        async fn http_load_source(&self, _: &str, _: RuntimeType) -> Option<Arc<dyn LoadSource>> {
            Some(Arc::clone(&self.0))
        }

        fn supports_tls(&self) -> bool {
            true
        }

        fn is_key_independent_connect_failure(&self, reason: &str) -> bool {
            reason == "dial timed out"
        }
    }

    #[tokio::test]
    async fn the_wrap_asks_the_hosts_connector_for_a_load_source() {
        let source: Arc<dyn LoadSource> = Arc::new(NoLoads);
        let wrap = Fronting::around(Arc::new(Sourced(Arc::clone(&source))));
        let url = "http://127.0.0.1:1";
        let asked = wrap.http_load_source(url, RuntimeType::Generic).await;
        assert!(asked.is_some_and(|asked| Arc::ptr_eq(&asked, &source)));

        let wrap = Fronting::around(Arc::new(Hosts));
        let none = wrap.http_load_source(url, RuntimeType::Generic).await;
        assert!(none.is_none());
    }

    #[test]
    fn the_wrap_forwards_supports_tls_from_the_hosts_connector() {
        let source: Arc<dyn LoadSource> = Arc::new(NoLoads);
        let tls_wrap = Fronting::around(Arc::new(Sourced(source)));
        assert!(tls_wrap.supports_tls());
        assert!(tls_wrap.is_key_independent_connect_failure("dial timed out"));
        assert!(!tls_wrap.is_key_independent_connect_failure("auth rejected"));

        let plain_wrap = Fronting::around(Arc::new(Hosts));
        assert!(!plain_wrap.supports_tls());
        assert!(!plain_wrap.is_key_independent_connect_failure("dial timed out"));

        assert!(
            BackendConnector.is_key_independent_connect_failure("no connection to peer within 10s")
        );
        assert!(!BackendConnector.is_key_independent_connect_failure(
            "the worker's API key is not a valid header value"
        ));
    }

    /// A host's connection that tells each call it takes, and answers as a
    /// connection with no engine does.
    #[derive(Default)]
    struct Told(std::sync::Mutex<Vec<&'static str>>);

    impl Told {
        fn tell(&self, call: &'static str) {
            self.0.lock().expect("the record").push(call);
        }
    }

    #[async_trait]
    impl EngineConnection for Told {
        fn carries_admin_calls(&self) -> bool {
            self.tell("carries_admin_calls");
            false
        }

        fn is_alive(&self) -> bool {
            self.tell("is_alive");
            true
        }

        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            self.tell("health_answer");
            NoEngine.health_answer().await
        }

        async fn health_check(&self) -> Result<bool, tonic::Status> {
            self.tell("health_check");
            Ok(true)
        }

        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.tell("get_loads");
            NoEngine.get_loads().await
        }

        async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
            self.tell("flush_cache");
            NoEngine.flush_cache(timeout_s).await
        }

        async fn start_profile(
            &self,
            options: &ProfileOptions,
        ) -> Result<AdminAnswer, tonic::Status> {
            self.tell("start_profile");
            NoEngine.start_profile(options).await
        }

        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            self.tell("stop_profile");
            NoEngine.stop_profile().await
        }

        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.tell("model_labels");
            NoEngine.model_labels().await
        }

        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.tell("server_labels");
            NoEngine.server_labels().await
        }

        async fn kv_engine_id(&self) -> Result<Option<String>, tonic::Status> {
            self.tell("kv_engine_id");
            Ok(None)
        }

        async fn subscribe_kv_events(
            &self,
            start_seq: u64,
        ) -> Result<tonic::Streaming<common_proto::KvEventBatch>, tonic::Status> {
            self.tell("subscribe_kv_events");
            NoEngine.subscribe_kv_events(start_seq).await
        }

        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            self.tell("subscribe_load_records");
            NoEngine.subscribe_load_records().await
        }

        async fn subscribe_load_records_for(
            &self,
            dp_rank: Option<usize>,
        ) -> Result<LoadRecordStream, tonic::Status> {
            assert_eq!(dp_rank, Some(1));
            self.tell("subscribe_load_records_for");
            NoEngine.subscribe_load_records().await
        }
    }

    #[tokio::test]
    async fn each_call_on_a_front_reaches_the_hosts_connection() {
        let told = Arc::new(Told::default());
        let host: Arc<dyn EngineConnection> = told.clone();
        let dial = EngineDial::default();
        let url = "grpc://engine:50051";
        let fronted = Fronted::around(host, url, RuntimeType::TokenSpeed, &dial);

        fronted.carries_admin_calls();
        fronted.is_alive();
        fronted.health_answer().await.ok();
        fronted.health_check().await.ok();
        fronted.get_loads().await.ok();
        fronted.flush_cache(1.0).await.ok();
        fronted.start_profile(&ProfileOptions::default()).await.ok();
        fronted.stop_profile().await.ok();
        fronted.model_labels().await.ok();
        fronted.server_labels().await.ok();
        fronted.kv_engine_id().await.ok();
        fronted.subscribe_kv_events(0).await.ok();
        fronted.subscribe_load_records().await.ok();
        fronted.subscribe_load_records_for(Some(1)).await.ok();
        assert_eq!(
            *told.0.lock().expect("the record"),
            [
                "carries_admin_calls",
                "is_alive",
                "health_answer",
                "health_check",
                "get_loads",
                "flush_cache",
                "start_profile",
                "stop_profile",
                "model_labels",
                "server_labels",
                "kv_engine_id",
                "subscribe_kv_events",
                "subscribe_load_records",
                "subscribe_load_records_for",
            ]
        );
    }

    #[tokio::test]
    async fn an_http_worker_has_no_backend_client() {
        let worker = BasicWorkerBuilder::new("http://worker:8000")
            .health_config(no_health_check())
            .build();

        assert!(get_backend_client(&worker).await.unwrap().is_none());
        assert!(backend_client_if_initialized(&worker).unwrap().is_none());
    }

    fn names_the_crates_builder(source: &str) -> bool {
        let text: String = source.split_whitespace().collect();
        text.contains("identity::builder")
            || text.contains("builder::BasicWorkerBuilder")
            || text.contains("test_support::BasicWorkerBuilder")
            || text.contains("smg_worker::test_support::*")
            || a_group_holds(&text, "identity::{", is_the_builder)
            || a_group_holds(&text, "test_support::{", is_the_test_builder)
            || a_group_holds(&text, "smg_worker::{", is_the_test_glob)
    }

    fn a_group_holds(text: &str, opens: &str, wanted: fn(&str) -> bool) -> bool {
        text.split(opens).skip(1).any(|group| {
            let mut depth = 1_usize;
            let mut item = String::new();
            for c in group.chars() {
                match c {
                    '{' => depth += 1,
                    '}' => depth -= 1,
                    ',' if depth == 1 => {
                        if wanted(&item) {
                            return true;
                        }
                        item.clear();
                    }
                    _ if depth == 1 => item.push(c),
                    _ => {}
                }
                if depth == 0 {
                    break;
                }
            }
            wanted(&item)
        })
    }

    fn is_the_builder(item: &str) -> bool {
        item == "builder" || item.starts_with("builder::") || item.starts_with("builderas")
    }

    fn is_the_test_builder(item: &str) -> bool {
        item.starts_with("BasicWorkerBuilder")
    }

    fn is_the_test_glob(item: &str) -> bool {
        item == "test_support::*"
    }

    fn sources_under(dir: &Path, found: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                sources_under(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                found.push(path);
            }
        }
    }

    #[test]
    fn this_file_alone_names_the_worker_crates_builder() {
        let package = Path::new(env!("CARGO_MANIFEST_DIR"));
        let this_file = package.join("src/routers/grpc/backend_client.rs");
        let mut sources = Vec::new();
        sources_under(package, &mut sources);
        for folder in ["src", "tests"] {
            sources_under(
                &package.join("../bindings/python").join(folder),
                &mut sources,
            );
        }
        assert!(
            sources.contains(&this_file),
            "the walk read {} files and not this one",
            sources.len()
        );
        for known in [
            "integration/tests/api_tests.rs",
            "benches/access_log.rs",
            "test_harness/src/lib.rs",
            "../bindings/python/src/lib.rs",
        ] {
            assert!(
                sources.contains(&package.join(known)),
                "the walk left out {known}"
            );
        }

        let named_by: Vec<&PathBuf> = sources
            .iter()
            .filter(|path| **path != this_file)
            .filter(|path| {
                fs::read_to_string(path).is_ok_and(|source| names_the_crates_builder(&source))
            })
            .collect();
        assert!(
            named_by.is_empty(),
            "the worker crate's builder defaults to no connector: name the builder by the \
             gateway's `BasicWorkerBuilder` in {named_by:?}"
        );
    }

    #[test]
    fn the_crates_builder_is_found_in_each_form_its_path_takes() {
        for named in [
            "use smg_worker::identity::builder;",
            "use smg_worker::identity::builder::BasicWorkerBuilder;",
            "use smg_worker::identity::{basic::Worker, builder};",
            "use smg_worker::identity::{basic::Worker, builder::BasicWorkerBuilder};",
            "use smg_worker::identity::{builder as b, endpoint::Endpoint};",
            "use smg_worker::{\n    identity::{\n        basic::Worker,\n        builder,\n    },\n    registry,\n};",
            "use smg_worker::identity::{builder::*, endpoint::Endpoint};",
            "let worker = identity::builder::BasicWorkerBuilder::new(url).build();",
            "use smg_worker::identity as id;\nlet worker = id::builder::BasicWorkerBuilder::new(url);",
            "use smg_worker::test_support::BasicWorkerBuilder;",
            "use smg_worker::test_support::*;",
            "use smg_worker::{registry::WorkerId, test_support::*};",
            "use smg_worker::test_support::{\n    BasicWorkerBuilder as Bare, RefusedAddress,\n};",
        ] {
            assert!(names_the_crates_builder(named), "{named}");
        }
        for other in [
            "use crate::routers::grpc::backend_client::BasicWorkerBuilder;",
            "use smg_worker::identity::{basic::Worker, endpoint::Endpoint};",
            "use smg_worker::identity::{basic as b, endpoint::Endpoint};",
            "pub use builder::*;",
            "use smg_worker::test_support::{RefusedAddress, WorkerRegistry};",
            "use crate::middleware::test_support::*;",
        ] {
            assert!(!names_the_crates_builder(other), "{other}");
        }
    }

    #[test]
    fn repeated_unavailable_deadline_internal_and_transport_encode_errors_open_the_breaker_and_count_worker_errors(
    ) {
        use smg_worker::{
            connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            inference_pool::InferencePoolKey,
        };

        let rendered = with_encode_metrics_rt(|_| async {
            let (worker, server) = spawn_scripted_sglang_encoder(
                vec![
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
                ],
                encode_cb(2, Duration::from_secs(60)),
            )
            .await;

            assert!(send_encode(worker.as_ref(), "unavail-1").await.is_err());
            assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
            assert!(worker.is_available());

            assert!(send_encode(worker.as_ref(), "unavail-2").await.is_err());
            assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
            assert!(!worker.is_available());
            server.abort();

            let one_fault = encode_cb(1, Duration::from_secs(60));
            for (req_id, status) in [
                ("deadline-1", tonic::Status::deadline_exceeded("expired")),
                ("internal-1", tonic::Status::internal("cuda oom")),
            ] {
                let (w, srv) = spawn_scripted_sglang_encoder(
                    vec![ScriptedEncodeReply::Immediate(Err(status))],
                    one_fault.clone(),
                )
                .await;
                assert!(send_encode(w.as_ref(), req_id).await.is_err());
                assert_eq!(w.circuit_breaker_state(), CircuitState::Open, "{req_id}");
                srv.abort();
            }

            let refused = RefusedAddress::reserve();
            let unreachable = BasicWorkerBuilder::new(format!("grpc://{}", refused.addr()))
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .circuit_breaker_config(one_fault.clone())
                .health_config(no_health_check())
                .build();
            let transport = send_encode(&unreachable, "transport-1").await;
            assert!(matches!(
                transport,
                Err(EncodeDispatchFailure::Transport(_))
            ));
            assert_eq!(unreachable.circuit_breaker_state(), CircuitState::Open);

            let registry = Arc::new(PoolBackendTlsRegistry::new());
            let pool = InferencePoolKey::new("ml", "encoders").expect("pool key");
            let policy_worker = BasicWorkerBuilder::new("grpc://policy-encode:50051")
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(registry, pool))
                .circuit_breaker_config(one_fault.clone())
                .health_config(no_health_check())
                .build();
            let refused_by_policy = send_encode(&policy_worker, "policy-1").await;
            assert!(matches!(
                refused_by_policy,
                Err(EncodeDispatchFailure::LocalRefusal(_))
            ));
            assert_eq!(policy_worker.circuit_breaker_state(), CircuitState::Closed);

            let non_gateway = BasicWorkerBuilder::new("grpc://non-gateway-encode:50051")
                .worker_type(WorkerType::Encode)
                .runtime_type(RuntimeType::Sglang)
                .connection_mode(ConnectionMode::Grpc)
                .engine_connection(NoEngine)
                .circuit_breaker_config(one_fault)
                .health_config(no_health_check())
                .build();
            assert!(matches!(
                send_encode(&non_gateway, "non-gateway-1").await,
                Err(EncodeDispatchFailure::LocalRefusal(_))
            ));
            assert_eq!(non_gateway.circuit_breaker_state(), CircuitState::Closed);
        });
        assert_eq!(
            encode_error_count(&rendered, metrics_labels::ERROR_BACKEND),
            Some(4),
            "2x UNAVAILABLE + 1x INTERNAL + 1x connect refusal (excluding local refusals):\n{rendered}"
        );
        assert_eq!(
            encode_error_count(&rendered, metrics_labels::ERROR_TIMEOUT),
            Some(1),
            "expected 1 encode timeout error:\n{rendered}"
        );
    }

    #[test]
    fn client_media_invalid_argument_and_capacity_encode_errors_do_not_open_the_breaker() {
        let rendered = with_encode_metrics_rt(|handle| async move {
            let client_media = || {
                stamp_media_code(
                    WorkerMediaFault::Client
                        .stamp(tonic::Status::invalid_argument("corrupt image")),
                    "invalid_multimodal_request",
                )
            };
            let transient_media = || {
                stamp_media_code(
                    WorkerMediaFault::Transient
                        .stamp(tonic::Status::unavailable("remote host timed out")),
                    "media_fetch_failed",
                )
            };
            let mut replies = Vec::new();
            for _ in 0..3 {
                replies.push(ScriptedEncodeReply::Immediate(Err(client_media())));
                replies.push(ScriptedEncodeReply::Immediate(Err(transient_media())));
                replies.push(ScriptedEncodeReply::Immediate(Err(
                    tonic::Status::invalid_argument("too many images"),
                )));
                replies.push(ScriptedEncodeReply::Immediate(Err(
                    tonic::Status::resource_exhausted("encoder admission full"),
                )));
            }
            replies.extend([
                ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
                ScriptedEncodeReply::Immediate(Err(client_media())),
                ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("not ready"))),
            ]);

            let (worker, server) =
                spawn_scripted_sglang_encoder(replies, encode_cb(2, Duration::from_secs(60))).await;
            for idx in 0..12 {
                assert!(send_encode(worker.as_ref(), &format!("client-{idx}"))
                    .await
                    .is_err());
                assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
                assert!(worker.is_available());
            }
            let before = handle.render();
            assert!(
                !before.lines().any(|line| {
                    line.starts_with("smg_worker_errors_total{")
                        && line.contains(r#"worker_type="encode""#)
                }),
                "client/capacity errors must not increment smg_worker_errors_total:\n{before}"
            );

            // Media fault between two UNAVAILABLE calls must not reset the failure streak.
            for req_id in ["streak-1", "streak-media", "streak-2"] {
                assert!(send_encode(worker.as_ref(), req_id).await.is_err());
            }
            assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
            server.abort();
        });
        assert_eq!(
            encode_error_count(&rendered, metrics_labels::ERROR_BACKEND),
            Some(2),
            "only the two UNAVAILABLE errors should be counted:\n{rendered}"
        );
    }

    #[test]
    fn a_successful_encode_rpc_recovers_a_half_open_encoder() {
        let rendered = with_encode_metrics_rt(|_| async {
            let (worker, server) = spawn_scripted_sglang_encoder(
                vec![
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("restarting"))),
                    ScriptedEncodeReply::Immediate(Err(tonic::Status::unavailable("restarting"))),
                    ScriptedEncodeReply::Immediate(Ok(())),
                ],
                encode_cb(2, Duration::from_millis(20)),
            )
            .await;

            assert!(send_encode(worker.as_ref(), "open-0").await.is_err());
            assert!(send_encode(worker.as_ref(), "open-1").await.is_err());
            assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);

            tokio::time::sleep(Duration::from_millis(30)).await;
            assert!(worker.circuit_breaker_can_execute());
            assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);

            assert!(send_encode(worker.as_ref(), "recover-1").await.is_ok());
            assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
            assert!(worker.is_available());
            server.abort();
        });
        assert_eq!(
            encode_error_count(&rendered, metrics_labels::ERROR_BACKEND),
            Some(2),
            "successful recovery must not add worker errors:\n{rendered}"
        );
    }

    #[test]
    fn sibling_cancellation_of_in_flight_encode_rpc_leaves_the_encoder_uncharged() {
        let rendered = with_encode_metrics_rt(|_| async {
            let one_fault = encode_cb(1, Duration::from_secs(60));
            let (e1_arrived_tx, e1_arrived_rx) = oneshot::channel();
            let (e1_release_tx, e1_release_rx) = oneshot::channel();
            let (e2_arrived_tx, e2_arrived_rx) = oneshot::channel();
            let (_e2_release_tx, e2_release_rx) = oneshot::channel();
            let (e2_dropped_tx, e2_dropped_rx) = oneshot::channel();

            let (e1, srv1) = spawn_scripted_sglang_encoder(
                vec![ScriptedEncodeReply::Delayed {
                    arrived: e1_arrived_tx,
                    release: e1_release_rx,
                    dropped: None,
                }],
                one_fault.clone(),
            )
            .await;
            let (e2, srv2) = spawn_scripted_sglang_encoder(
                vec![ScriptedEncodeReply::Delayed {
                    arrived: e2_arrived_tx,
                    release: e2_release_rx,
                    dropped: Some(e2_dropped_tx),
                }],
                one_fault,
            )
            .await;

            let fanout = futures::future::try_join_all([
                Box::pin(send_encode(e1.as_ref(), "fanout-part-0"))
                    as std::pin::Pin<Box<dyn Future<Output = Result<(), EncodeDispatchFailure>>>>,
                Box::pin(send_encode(e2.as_ref(), "fanout-part-1")),
            ]);
            let (result, ()) = tokio::join!(fanout, async {
                tokio::time::timeout(Duration::from_secs(2), e1_arrived_rx)
                    .await
                    .expect("part 0 timed out reaching e1")
                    .expect("part 0 arrived on e1");
                tokio::time::timeout(Duration::from_secs(2), e2_arrived_rx)
                    .await
                    .expect("part 1 timed out reaching e2")
                    .expect("part 1 arrived on e2");
                let _ = e1_release_tx.send(Err(tonic::Status::unavailable("e1 crashed")));
            });
            assert!(result.is_err());
            tokio::time::timeout(Duration::from_secs(2), e2_dropped_rx)
                .await
                .expect("e2 RPC must cancel when sibling fails")
                .expect("drop signal");

            assert_eq!(e1.circuit_breaker_state(), CircuitState::Open);
            assert_eq!(e2.circuit_breaker_state(), CircuitState::Closed);
            assert!(e2.is_available());
            srv1.abort();
            srv2.abort();
        });
        assert_eq!(
            encode_error_count(&rendered, metrics_labels::ERROR_BACKEND),
            Some(1),
            "only e1's failure may increment smg_worker_errors_total:\n{rendered}"
        );
    }
}
