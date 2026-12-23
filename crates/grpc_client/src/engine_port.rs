//! Where a client has a method of a port call's own name, that is the wire call; the compiler
//! prefers a type's own method to a trait's, so no port call comes back to itself.

use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use smg_worker::{
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    worker::{EngineDial, KvChannelPrep, ProfileOptions, RuntimeType, WorkerLoadResponse},
};
use tonic::{Status, Streaming};

use crate::{
    channel::{
        connect_channel_with_timeout, connect_channel_with_tls, Channel, GrpcTlsConfig,
        DEFAULT_CONNECT_TIMEOUT,
    },
    common_proto::{FlushCacheResponse, KvEventBatch, ProfileResponse, StartProfileRequest},
    engine_labels::{ModelInfo, ServerInfo},
    engine_load::LOAD_SECTIONS,
    trtllm_service, MlxEngineClient, NoopTraceInjector, SglangSchedulerClient,
    TokenSpeedSchedulerClient, TrtllmServiceClient, VllmEngineClient,
};

fn load_sections() -> Vec<String> {
    LOAD_SECTIONS.into_iter().map(String::from).collect()
}

fn profile_request(options: &ProfileOptions) -> StartProfileRequest {
    StartProfileRequest {
        output_dir: options.output_dir.clone(),
        start_step: options.start_step,
        num_steps: options.num_steps,
        activities: options.activities.clone().unwrap_or_default(),
        with_stack: options.with_stack,
        record_shapes: options.record_shapes,
        profile_by_stage: options.profile_by_stage,
    }
}

fn flushed(answer: FlushCacheResponse) -> AdminAnswer {
    AdminAnswer {
        success: answer.success,
        message: answer.message,
    }
}

fn profiled(answer: ProfileResponse) -> AdminAnswer {
    AdminAnswer {
        success: answer.success,
        message: answer.message,
    }
}

/// The answer of a call the family's wire lacks.
fn lacks(call: &str) -> Status {
    Status::unimplemented(format!("{call} RPC not supported for this backend"))
}

/// The words the gateway's dispatch answers on MLX's wire, which streams neither events nor load
/// records.
const NO_STREAM: &str = "SubscribeKvEvents RPC not supported for MLX backend";

/// Connect to the gRPC server of a `runtime` engine at `base_url`; an error for a runtime without a
/// gRPC client.
pub async fn connect(
    base_url: &str,
    runtime: RuntimeType,
) -> Result<Arc<dyn EngineConnection>, String> {
    connect_with(base_url, runtime, &EngineDial::default()).await
}

/// [`connect`] over a channel that sends the worker's API key of `dial` on every call.
pub async fn connect_with(
    base_url: &str,
    runtime: RuntimeType,
    dial: &EngineDial,
) -> Result<Arc<dyn EngineConnection>, String> {
    fn port<C: EngineConnection>(
        connected: Result<C, Box<dyn std::error::Error + Send + Sync>>,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        match connected {
            Ok(client) => Ok(Arc::new(client)),
            Err(e) => Err(e.to_string()),
        }
    }
    let traces = || -> crate::BoxedTraceInjector { Arc::new(NoopTraceInjector) };
    match runtime {
        RuntimeType::Sglang => {
            port(SglangSchedulerClient::connect_with(base_url, traces(), dial).await)
        }
        RuntimeType::Vllm => port(VllmEngineClient::connect_with(base_url, traces(), dial).await),
        RuntimeType::Trtllm => {
            port(TrtllmServiceClient::connect_with(base_url, traces(), dial).await)
        }
        RuntimeType::Mlx => port(MlxEngineClient::connect_with(base_url, traces(), dial).await),
        RuntimeType::TokenSpeed => {
            port(TokenSpeedSchedulerClient::connect_with(base_url, traces(), dial).await)
        }
        RuntimeType::Unspecified | RuntimeType::Generic | RuntimeType::External => {
            Err(format!("Unknown runtime type: {runtime}"))
        }
    }
}

type Conn = Result<Arc<dyn EngineConnection>, String>;
type Build = fn(Channel, crate::BoxedTraceInjector) -> Arc<dyn EngineConnection>;

fn client_for(runtime: RuntimeType) -> Result<Build, String> {
    match runtime {
        RuntimeType::Sglang => Ok(|c, t| Arc::new(SglangSchedulerClient::from_channel(c, t))),
        RuntimeType::Vllm => Ok(|c, t| Arc::new(VllmEngineClient::from_channel(c, t))),
        RuntimeType::Trtllm => Ok(|c, t| Arc::new(TrtllmServiceClient::from_channel(c, t))),
        RuntimeType::Mlx => Ok(|c, t| Arc::new(MlxEngineClient::from_channel(c, t))),
        RuntimeType::TokenSpeed => {
            Ok(|c, t| Arc::new(TokenSpeedSchedulerClient::from_channel(c, t)))
        }
        RuntimeType::Unspecified | RuntimeType::Generic | RuntimeType::External => {
            Err(format!("Unknown runtime type: {runtime}"))
        }
    }
}

/// [`connect_with`] using optional TLS/mTLS settings for `grpcs://` endpoints.
pub async fn connect_with_tls(
    url: &str,
    runtime: RuntimeType,
    dial: &EngineDial,
    tls: Option<GrpcTlsConfig>,
) -> Conn {
    let build = client_for(runtime)?;
    let ch = connect_channel_with_tls(url, DEFAULT_CONNECT_TIMEOUT, dial, tls)
        .await
        .map_err(|e| e.to_string())?;
    tracing::debug!("Connected to {runtime} gRPC server at {}", ch.peer());
    Ok(build(ch, Arc::new(NoopTraceInjector)))
}

/// Wrap an existing channel in the engine client for `runtime`.
#[cfg(feature = "test-util")]
pub fn from_channel(ch: Channel, runtime: RuntimeType) -> Conn {
    client_for(runtime).map(|build| build(ch, Arc::new(NoopTraceInjector)))
}

/// What [`GrpcConnector`] answers a worker of the host-local wire.
pub const NO_HOST_LOCAL_WIRE: &str = "this host reaches an engine over gRPC alone: \
    a worker of the host-local wire connects through its gateway";

/// Refuses a worker of the host-local wire: that wire runs between an engine and the gateway on its
/// host.
#[derive(Debug, Clone, Copy, Default)]
pub struct GrpcConnector;

impl GrpcConnector {
    /// A connector that dials `grpcs://` endpoints with `tls` and `grpc://` endpoints in clear.
    pub fn with_tls(tls: GrpcTlsConfig) -> TlsGrpcConnector {
        TlsGrpcConnector(tls)
    }
}

/// A gRPC [`EngineConnector`] that dials `grpcs://` endpoints with [`GrpcTlsConfig`].
#[derive(Debug, Clone)]
pub struct TlsGrpcConnector(GrpcTlsConfig);

#[async_trait]
impl EngineConnector for TlsGrpcConnector {
    async fn connect_grpc(&self, url: &str, rt: RuntimeType) -> Conn {
        connect_with_tls(url, rt, &EngineDial::default(), Some(self.0.clone())).await
    }

    async fn connect_grpc_with(&self, url: &str, rt: RuntimeType, dial: &EngineDial) -> Conn {
        connect_with_tls(url, rt, dial, Some(self.0.clone())).await
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Conn {
        Err(NO_HOST_LOCAL_WIRE.to_string())
    }

    async fn dial_grpc(&self, url: &str, timeout: Duration) -> Result<(), String> {
        connect_channel_with_tls(url, timeout, &EngineDial::default(), Some(self.0.clone()))
            .await
            .map(drop)
            .map_err(|e| e.to_string())
    }

    fn supports_tls(&self) -> bool {
        true
    }

    fn is_key_independent_connect_failure(&self, reason: &str) -> bool {
        crate::channel::is_key_independent_connect_failure(reason)
    }
}

#[async_trait]
impl EngineConnector for GrpcConnector {
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        connect(base_url, runtime).await
    }

    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        connect_with(base_url, runtime, dial).await
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err(NO_HOST_LOCAL_WIRE.to_string())
    }

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
        connect_channel_with_timeout(base_url, timeout)
            .await
            .map(drop)
            .map_err(|e| e.to_string())
    }

    fn is_key_independent_connect_failure(&self, reason: &str) -> bool {
        crate::channel::is_key_independent_connect_failure(reason)
    }
}

#[async_trait]
impl EngineConnection for SglangSchedulerClient {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        let answer = self.health_check().await?;
        Ok(HealthAnswer {
            healthy: answer.healthy,
            message: answer.message,
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Ok(self.get_loads(load_sections()).await?.into())
    }

    async fn probe_primary_loads(&self) -> Option<Result<WorkerLoadResponse, Status>> {
        self.probe_primary_transport(|| async { Ok(self.get_loads(load_sections()).await?.into()) })
            .await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, Status> {
        Ok(flushed(self.flush_cache(timeout_s).await?))
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Ok(profiled(
            self.start_profile(profile_request(options)).await?,
        ))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Ok(profiled(self.stop_profile().await?))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ModelInfo::Sglang(Box::new(self.get_model_info().await?)).to_labels())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ServerInfo::Sglang(Box::new(self.get_server_info().await?)).to_labels())
    }
    async fn prepare_kv_events_channel(&self) -> Result<KvChannelPrep, Status> {
        self.prepare_kv_events_channel().await
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records(start_seq).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
            .await
    }

    async fn subscribe_kv_events_prepared(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
        prep: KvChannelPrep,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_prepared(start_seq, publisher_incarnation, prep)
            .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records()
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }

    async fn subscribe_load_records_prepared(
        &self,
        _dp_rank: Option<usize>,
        prep: KvChannelPrep,
    ) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records_prepared(prep)
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }
}

#[async_trait]
impl EngineConnection for VllmEngineClient {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        let answer = self.health_check().await?;
        Ok(HealthAnswer {
            healthy: answer.healthy,
            message: answer.message,
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Ok(self.get_loads(load_sections()).await?.into())
    }

    async fn probe_primary_loads(&self) -> Option<Result<WorkerLoadResponse, Status>> {
        self.probe_primary_transport(|| async { Ok(self.get_loads(load_sections()).await?.into()) })
            .await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, Status> {
        Ok(flushed(self.flush_cache(timeout_s).await?))
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Ok(profiled(
            self.start_profile(profile_request(options)).await?,
        ))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Ok(profiled(self.stop_profile().await?))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ModelInfo::Vllm(self.get_model_info().await?).to_labels())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ServerInfo::Vllm(Box::new(self.get_server_info().await?)).to_labels())
    }
    async fn prepare_kv_events_channel(&self) -> Result<KvChannelPrep, Status> {
        self.prepare_kv_events_channel().await
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records(start_seq).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
            .await
    }

    async fn subscribe_kv_events_prepared(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
        prep: KvChannelPrep,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_prepared(start_seq, publisher_incarnation, prep)
            .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records()
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }

    async fn subscribe_load_records_prepared(
        &self,
        _dp_rank: Option<usize>,
        prep: KvChannelPrep,
    ) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records_prepared(prep)
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }
}

#[async_trait]
impl EngineConnection for TrtllmServiceClient {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        let answer = self.health_check().await?;
        Ok(HealthAnswer {
            healthy: trtllm_service::status_healthy(&answer.status),
            message: answer.status,
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Ok(self.get_loads(load_sections()).await?.into())
    }

    async fn probe_primary_loads(&self) -> Option<Result<WorkerLoadResponse, Status>> {
        self.probe_primary_transport(|| async { Ok(self.get_loads(load_sections()).await?.into()) })
            .await
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, Status> {
        Err(lacks("FlushCache"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Err(lacks("StartProfile"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Err(lacks("StopProfile"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ModelInfo::Trtllm(self.get_model_info().await?).to_labels())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ServerInfo::Trtllm(self.get_server_info().await?).to_labels())
    }
    async fn prepare_kv_events_channel(&self) -> Result<KvChannelPrep, Status> {
        self.prepare_kv_events_channel().await
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records(start_seq).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
            .await
    }

    async fn subscribe_kv_events_prepared(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
        prep: KvChannelPrep,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_prepared(start_seq, publisher_incarnation, prep)
            .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records()
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }

    async fn subscribe_load_records_prepared(
        &self,
        _dp_rank: Option<usize>,
        prep: KvChannelPrep,
    ) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records_prepared(prep)
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }
}

#[async_trait]
impl EngineConnection for MlxEngineClient {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        let answer = self.health_check().await?;
        Ok(HealthAnswer {
            healthy: answer.healthy,
            message: answer.message,
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Err(lacks("GetLoads"))
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, Status> {
        Err(lacks("FlushCache"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Err(lacks("StartProfile"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Err(lacks("StopProfile"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ModelInfo::Mlx(self.get_model_info().await?).to_labels())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ServerInfo::Mlx(self.get_server_info().await?).to_labels())
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        Err(Status::unimplemented(NO_STREAM))
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        Err(Status::unimplemented(NO_STREAM))
    }
}

#[async_trait]
impl EngineConnection for TokenSpeedSchedulerClient {
    fn carries_admin_calls(&self) -> bool {
        true
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        let answer = self.health_check().await?;
        Ok(HealthAnswer {
            healthy: answer.healthy,
            message: answer.message,
        })
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        Ok(self.get_loads(load_sections()).await?.into())
    }

    async fn probe_primary_loads(&self) -> Option<Result<WorkerLoadResponse, Status>> {
        self.probe_primary_transport(|| async { Ok(self.get_loads(load_sections()).await?.into()) })
            .await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, Status> {
        Ok(flushed(self.flush_cache(timeout_s).await?))
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        Ok(profiled(
            self.start_profile(profile_request(options)).await?,
        ))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        Ok(profiled(self.stop_profile().await?))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ModelInfo::TokenSpeed(Box::new(self.get_model_info().await?)).to_labels())
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        Ok(ServerInfo::TokenSpeed(Box::new(self.get_server_info().await?)).to_labels())
    }
    async fn prepare_kv_events_channel(&self) -> Result<KvChannelPrep, Status> {
        self.prepare_kv_events_channel().await
    }

    async fn subscribe_kv_events(&self, start_seq: u64) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records(start_seq).await
    }

    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_at(start_seq, publisher_incarnation)
            .await
    }

    async fn subscribe_kv_events_prepared(
        &self,
        start_seq: u64,
        publisher_incarnation: u64,
        prep: KvChannelPrep,
    ) -> Result<Streaming<KvEventBatch>, Status> {
        self.subscribe_kv_events_with_load_records_prepared(start_seq, publisher_incarnation, prep)
            .await
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records()
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }

    async fn subscribe_load_records_prepared(
        &self,
        _dp_rank: Option<usize>,
        prep: KvChannelPrep,
    ) -> Result<LoadRecordStream, Status> {
        self.subscribe_load_records_prepared(prep)
            .await
            .map(|stream| Box::pin(stream) as LoadRecordStream)
    }
}
