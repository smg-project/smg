use std::{
    any::Any,
    collections::HashMap,
    fmt,
    pin::Pin,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use arc_swap::ArcSwap;
use async_trait::async_trait;
use tokio::sync::OnceCell;

use crate::{
    common_proto::KvEventBatch,
    connection::{backend_tls::PoolTlsPolicyGuard, http_client::STALE_POOL_TLS_POLICY},
    worker::{
        EngineDial, GrpcSendPolicy, ProfileOptions, RuntimeType, WorkerLoadResponse, WorkerType,
    },
};

impl GrpcSendPolicy for PoolTlsPolicyGuard {
    fn check(&self) -> Result<(), &'static str> {
        (self.expected_digest().is_none() && self.is_current())
            .then_some(())
            .ok_or(STALE_POOL_TLS_POLICY)
    }
}

type ConnectionCell = OnceCell<Arc<dyn EngineConnection>>;

pub type LoadRecordStream =
    Pin<Box<dyn futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Send>>;

/// Compatible replacements adopt the slot so a probe from either worker can retire its observed
/// generation; the rank workers of one ZMQ engine group share one cache.
pub struct EngineConnectionCache {
    slot: ArcSwap<ArcSwap<ConnectionCell>>,
    pub(crate) failed: FailedConnects,
}

impl EngineConnectionCache {
    pub(crate) fn new(cell: ConnectionCell) -> Self {
        Self {
            slot: ArcSwap::from_pointee(ArcSwap::from_pointee(cell)),
            failed: FailedConnects::default(),
        }
    }

    pub fn load_full(&self) -> Arc<ConnectionCell> {
        self.slot.load().load_full()
    }

    pub(crate) fn adopt(&self, previous: &Self) {
        self.slot.store(previous.slot.load_full());
    }

    /// Retire only the cell the probe found dead. A later generation may
    /// already be serving requests by the time this probe resumes.
    pub fn evict(&self, observed: &Arc<ConnectionCell>) {
        self.slot
            .load()
            .compare_and_swap(observed, Arc::new(OnceCell::new()));
    }
}

/// A count that moved by a caller's turn means the connect ahead of it failed; its reason is the
/// caller's answer too, with no connect of its own.
#[derive(Debug, Default)]
pub struct FailedConnects(Mutex<(u64, String)>);

impl FailedConnects {
    /// The count, read before queueing on the cell.
    pub fn count(&self) -> u64 {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).0
    }

    pub fn since(&self, count: u64) -> Option<String> {
        let failed = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (failed.0 != count).then(|| failed.1.clone())
    }

    /// Count a connect that failed for `reason`, ahead of the end of its
    /// turn on the cell, and hand the reason back.
    pub fn record(&self, reason: String) -> String {
        let mut failed = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        failed.0 += 1;
        failed.1.clone_from(&reason);
        reason
    }
}

pub const NO_ENGINE_CONNECTOR: &str = "the worker was built without an engine connector: \
    hand one to its builder, or build it through the host's name for the builder";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminAnswer {
    pub success: bool,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthAnswer {
    pub healthy: bool,
    pub message: String,
}

const KV_ENGINE_ID_LABEL: &str = "kv_engine_id";

#[async_trait]
pub trait EngineConnection: Any + Send + Sync {
    fn carries_admin_calls(&self) -> bool;

    fn is_alive(&self) -> bool;

    fn routable_zmq_ranks(&self) -> Option<usize> {
        None
    }

    /// Ask the engine whether it is healthy: its whole answer. An answer of
    /// either verdict says the engine speaks this connection's wire.
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status>;

    async fn health_check(&self) -> Result<bool, tonic::Status> {
        self.health_answer().await.map(|answer| answer.healthy)
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status>;

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status>;

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status>;

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status>;

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status>;

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status>;

    async fn kv_engine_id(&self) -> Result<Option<String>, tonic::Status> {
        let mut labels = self.server_labels().await?;
        Ok(labels
            .remove(KV_ENGINE_ID_LABEL)
            .filter(|id| !id.is_empty()))
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status>;

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status>;

    async fn subscribe_load_records_for(
        &self,
        _dp_rank: Option<usize>,
    ) -> Result<LoadRecordStream, tonic::Status> {
        self.subscribe_load_records().await
    }
}

impl dyn EngineConnection {
    pub fn downcast_arc<T: EngineConnection>(self: Arc<Self>) -> Option<Arc<T>> {
        let any: Arc<dyn Any + Send + Sync> = self;
        any.downcast().ok()
    }
}

#[derive(Debug)]
pub struct ZmqLink {
    pub base_url: String,
    pub model_id: String,
    pub runtime: RuntimeType,
    pub worker_type: WorkerType,
    pub handshake_address: Option<String>,
    pub engine_count: Option<usize>,
    pub pinned_by_rank: bool,
    pub startup: Duration,
    pub request_timeout: Option<Duration>,
}

/// A call that fails or is late is a missing report and says nothing of the worker's health; a late
/// call is dropped where it waits, so it must be safe to cancel.
#[async_trait]
pub trait LoadSource: Send + Sync {
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status>;
}

/// Makes a worker's engine connection. The host implements it over its own
/// client. A worker gets it from its builder, handed in or as the builder's
/// default ([`ConnectorDefault`]); a worker with neither refuses a gRPC or
/// ZMQ connect.
///
/// The KV event collector subscribes through the connection's two stream
/// calls: a connector whose connections refuse them leaves its workers
/// without KV events, and their load polled.
#[async_trait]
pub trait EngineConnector: fmt::Debug + Send + Sync {
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String>;

    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        _dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.connect_grpc(base_url, runtime).await
    }

    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String>;

    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String>;

    async fn http_load_source(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Option<Arc<dyn LoadSource>> {
        None
    }
}

pub trait ConnectorDefault {
    fn default_connector() -> Option<Arc<dyn EngineConnector>>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct NoConnector;

impl ConnectorDefault for NoConnector {
    fn default_connector() -> Option<Arc<dyn EngineConnector>> {
        None
    }
}

#[cfg(test)]
mod tests;
