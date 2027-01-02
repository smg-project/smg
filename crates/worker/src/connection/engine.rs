use std::{
    any::Any,
    collections::HashMap,
    fmt,
    pin::Pin,
    sync::{Arc, Mutex, PoisonError, Weak},
    time::Duration,
};

use arc_swap::ArcSwap;
use async_trait::async_trait;
use tokio::sync::OnceCell;

pub use crate::worker::EngineConnectError;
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
pub(crate) type ConnectionSlot = Weak<ArcSwap<ConnectionCell>>;

/// A stream of batches carrying an engine's load records, from a remote RPC or a native engine's
/// cached reports.
pub type LoadRecordStream =
    Pin<Box<dyn futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Send>>;
/// Confirmed DP ranks from an admin call: `None` when no per-rank report exists (use aggregate);
/// `Some` lists the confirmed ranks observed (possibly partial, even on error), with each `None`
/// entry naming one unattributed confirmation.
pub type RankSet = Option<Vec<Option<usize>>>;
/// The outcome of one admin RPC.
pub type AdminResult = Result<AdminAnswer, tonic::Status>;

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

    /// The current connection cell, pinned for one acquisition, probe or handshake.
    pub fn load_full(&self) -> Arc<ConnectionCell> {
        self.slot.load().load_full()
    }

    pub(crate) fn adopt(&self, previous: &Self) {
        self.slot.store(previous.slot.load_full());
    }

    pub(crate) fn slot_weak(&self) -> ConnectionSlot {
        Arc::downgrade(&self.slot.load_full())
    }

    pub(crate) fn slot_ptr_eq(&self, other: &ConnectionSlot) -> bool {
        std::ptr::eq(Arc::as_ptr(&*self.slot.load()), other.as_ptr())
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

    /// The reason of the last connect that failed, where one failed since `count` was read.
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

/// The error a gRPC or ZMQ worker built without an [`EngineConnector`] gives when asked to connect;
/// it names the two ways to give the worker one.
pub const NO_ENGINE_CONNECTOR: &str = "the worker was built without an engine connector: \
    hand one to its builder, or build it through the host's name for the builder";

/// An engine's answer to an admin call: whether it succeeded, and the engine's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminAnswer {
    pub success: bool,
    pub message: String,
}

/// An engine's answer to a health call: whether it is healthy, and the engine's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthAnswer {
    pub healthy: bool,
    pub message: String,
}

const KV_ENGINE_ID_LABEL: &str = "kv_engine_id";

/// The calls the worker runtime makes on a worker's connection to its engine, over gRPC or ZMQ.
#[async_trait]
pub trait EngineConnection: Any + Send + Sync {
    /// Whether the engine's wire carries the admin calls: the cache flush and the profile start and
    /// stop.
    fn carries_admin_calls(&self) -> bool;

    /// Whether the connection still serves.
    fn is_alive(&self) -> bool;

    /// The size of a connected ZMQ group when a request can address every rank, else `None`.
    fn routable_zmq_ranks(&self) -> Option<usize> {
        None
    }

    /// Per-rank READY running window (`max_num_seqs`) when the wire states windows per rank.
    fn zmq_rank_window(&self, _rank: usize) -> Option<i32> {
        None
    }

    /// Ask the engine whether it is healthy: its whole answer. An answer of
    /// either verdict says the engine speaks this connection's wire.
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status>;

    /// Ask the engine whether it is healthy: the verdict of [`Self::health_answer`].
    async fn health_check(&self) -> Result<bool, tonic::Status> {
        self.health_answer().await.map(|answer| answer.healthy)
    }

    /// Read the engine's load report.
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status>;

    /// Flush the engine's KV cache; `timeout_s` is the wait the engine is asked to honor.
    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status>;

    /// Like [`Self::flush_cache`], recording confirmed DP ranks into `ok` when supported.
    async fn flush_cache_ranks(&self, timeout_s: f32, _ok: &mut RankSet) -> AdminResult {
        self.flush_cache(timeout_s).await
    }

    /// Start a profiling run on the engine with the worker's `options`.
    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status>;

    /// Stop the profiling run in flight on the engine.
    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status>;

    /// The labels the engine reports of the model it serves.
    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status>;

    /// The labels the engine reports of itself, its server info.
    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status>;

    /// Native gRPC Realtime capabilities probed once during metadata discovery.
    /// `Ok(None)` means the worker does not support or advertise native realtime.
    async fn realtime_capabilities(
        &self,
    ) -> Result<Option<crate::realtime::NativeRealtimeCapabilities>, tonic::Status> {
        Ok(None)
    }

    /// The KV transfer engine id among [`Self::server_labels`]; `None` when the engine reports
    /// none.
    async fn kv_engine_id(&self) -> Result<Option<String>, tonic::Status> {
        let mut labels = self.server_labels().await?;
        Ok(labels
            .remove(KV_ENGINE_ID_LABEL)
            .filter(|id| !id.is_empty()))
    }

    /// Subscribe to the engine's KV cache events from `start_seq` on.
    /// Here and on each stream below, a status without a source reads as the engine's own answer,
    /// for all of its ranks: a failure of the connection keeps its error as the source.
    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status>;

    /// Subscribe to the engine's KV cache events from `(start_seq, publisher_incarnation)` on.
    /// The default drops the incarnation and resumes on sequence alone: a connection that speaks
    /// or forwards `SubscribeKvEvents` overrides it, so a restarted relay refuses a stale cursor.
    async fn subscribe_kv_events_at(
        &self,
        start_seq: u64,
        _publisher_incarnation: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
        self.subscribe_kv_events(start_seq).await
    }

    /// Subscribe to the engine's load records alone, no events.
    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status>;

    /// Subscribe to the engine's load records for the worker of DP rank `_dp_rank`; a rank-aware
    /// source can limit its work to that rank.
    async fn subscribe_load_records_for(
        &self,
        _dp_rank: Option<usize>,
    ) -> Result<LoadRecordStream, tonic::Status> {
        self.subscribe_load_records().await
    }
}

impl dyn EngineConnection {
    /// This connection as the host's concrete client type `T`, sharing its allocation, or `None`
    /// when the connection is of another type.
    pub fn downcast_arc<T: EngineConnection>(self: Arc<Self>) -> Option<Arc<T>> {
        let any: Arc<dyn Any + Send + Sync> = self;
        any.downcast().ok()
    }
}

/// What the ZMQ handshake needs to know of a worker: where it listens, what it serves, the role it
/// was registered with and the handshake's bounds.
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
    /// Read the load report of the worker's engine for every rank it has, in the shape
    /// [`EngineConnection::get_loads`] gives.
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
    /// Connect to the gRPC server of an engine of `runtime` at `base_url`.
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError>;

    /// [`Self::connect_grpc`] with what the dial brings beside the address: the worker's API key,
    /// which the connection sends on every call.
    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        _dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
        self.connect_grpc(base_url, runtime).await
    }

    /// Run the ZMQ handshake for `link` and check the role each engine declared against the
    /// worker's.
    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String>;

    /// Dial the gRPC address `base_url` once and ask the server there nothing, with `timeout` as
    /// the bound of the connect.
    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String>;

    /// Whether this connector is configured to dial `grpcs://` endpoints over TLS.
    fn supports_tls(&self) -> bool {
        false
    }

    /// Whether `reason` from [`Self::connect_grpc_with`] is independent of the worker's API key.
    /// On `true`, a cache flush or profile call gives the failure to the engine's other unconnected
    /// ranks, whatever their key, with no dial of their own. The default `false` is the safe answer
    /// for a connector that may check the key while connecting.
    fn is_key_independent_connect_failure(&self, _reason: &str) -> bool {
        false
    }

    /// Asked at an HTTP worker's first load poll and kept for its life, `None` included; a late ask
    /// is dropped at the poll's deadline, so it must be safe to cancel.
    async fn http_load_source(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Option<Arc<dyn LoadSource>> {
        None
    }
}

/// The connector a builder gives a worker it was handed none for.
pub trait ConnectorDefault {
    /// The connector, or `None` for a builder without a default.
    fn default_connector() -> Option<Arc<dyn EngineConnector>>;
}

/// No default: a gRPC or ZMQ worker built without a connector refuses its connect with
/// [`NO_ENGINE_CONNECTOR`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NoConnector;

impl ConnectorDefault for NoConnector {
    fn default_connector() -> Option<Arc<dyn EngineConnector>> {
        None
    }
}

#[cfg(test)]
mod tests;
