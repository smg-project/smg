//! A worker's engine connection as the worker runtime sees it.
//!
//! [`EngineConnection`] holds the calls the runtime makes on a connected
//! engine: liveness, the health and load reads, the labels the engine
//! reports of its model and of itself, the admin calls and the engine's two
//! pushed streams, each in the crate's own types. [`EngineConnector`] makes
//! a connection, dials a gRPC address once, and may keep the [`LoadSource`]
//! of an HTTP worker. The host
//! implements both over its own client type and hands the connector to the
//! worker builder; the request path reads its own client type back from the
//! handle with `downcast_arc`.

use std::{
    any::Any,
    collections::HashMap,
    error::Error as _,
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

/// Load records from a remote RPC or a native engine's cached reports.
pub type LoadRecordStream =
    Pin<Box<dyn futures::Stream<Item = Result<KvEventBatch, tonic::Status>> + Send>>;

/// A worker's connection generation. Compatible replacements adopt the slot
/// itself so a probe from either worker can retire its observed generation.
/// The rank workers of one ZMQ engine group hold one cache between them.
pub struct EngineConnectionCache {
    slot: ArcSwap<ArcSwap<ConnectionCell>>,
    /// The gRPC connects that failed, for the callers queued behind one.
    pub(crate) failed: FailedConnects,
}

impl EngineConnectionCache {
    /// Start with the cell the builder prepared, possibly already connected.
    pub(crate) fn new(cell: ConnectionCell) -> Self {
        Self {
            slot: ArcSwap::from_pointee(ArcSwap::from_pointee(cell)),
            failed: FailedConnects::default(),
        }
    }

    /// Pin the generation for one acquisition, probe or handshake.
    pub fn load_full(&self) -> Arc<ConnectionCell> {
        self.slot.load().load_full()
    }

    /// Follow future reconnects as well as the connection established now.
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

/// The connects of one connection cell that failed, and the reason of the
/// last. A caller reads the count before it queues on the cell; a count that
/// moved by its turn means the connect ahead of it failed, and that reason is
/// its answer too, with no connect of its own. The callers behind a connect
/// that runs to its bound pay that bound once between them, not once each;
/// the next caller connects anew.
#[derive(Debug, Default)]
pub struct FailedConnects(Mutex<(u64, String)>);

impl FailedConnects {
    /// The count, read before queueing on the cell.
    pub fn count(&self) -> u64 {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).0
    }

    /// The reason of the last connect that failed, where one failed since
    /// `count` was read.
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

/// The reason a gRPC or ZMQ worker built without an [`EngineConnector`]
/// reports when it is asked to connect, with the two ways out.
pub const NO_ENGINE_CONNECTOR: &str = "the worker was built without an engine connector: \
    hand one to its builder, or build it through the host's name for the builder";

/// An engine's answer to an admin call, in the worker's own words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminAnswer {
    /// Whether the engine did what it was asked.
    pub success: bool,
    /// What the engine said about it; an engine may say nothing.
    pub message: String,
}

/// An engine's answer to a health call, in the worker's own words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthAnswer {
    /// Whether the engine says it can serve.
    pub healthy: bool,
    /// What the engine said about it; an engine may say nothing.
    pub message: String,
}

/// Transport-layer provenance handed to [`PrimaryStatusKind::from_status`] so
/// every engine adapter maps primary `get_loads` errors through one rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimaryErrorOrigin {
    /// Wire-level status with no local error source attached (server or L7
    /// proxy reply).
    WireStatus,
    /// Connection-level transport failure (`GOAWAY`, socket I/O, keep-alive
    /// timeout, or TCP/DNS dial failure).
    TransportFailure,
    /// Non-connection fault (single-stream `RST_STREAM` pushback or local
    /// client error such as send-policy refusal or protobuf decode failure).
    Inconclusive,
}

/// gRPC trailer metadata key stamped by `engine_servicer` on `UNAVAILABLE`
/// errors returned while its engine link is connecting, failed to connect, or
/// has closed since it connected (`ZmqEngineClient::is_alive`), allowing
/// [`PrimaryStatusKind::from_status`] to report disconnected engines to
/// liveness while keeping unmarked load-only `UNAVAILABLE` statuses (such as
/// missing load-page geometry) inconclusive.
pub const ENGINE_UNAVAILABLE_METADATA_KEY: &str = "smg-engine-unavailable";

/// Classification of an error status returned by [`EngineConnection::get_loads`]
/// when confirming primary-channel reachability after an isolated KV-event
/// transport failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimaryStatusKind {
    /// The remote server answered cleanly over the primary connection even
    /// though it does not implement `GetLoads` (`Unimplemented` with no
    /// client-side transport error source).
    ServerReply,
    /// The primary path or underlying engine link itself is unavailable
    /// (connect/dial failure, keep-alive timeout, connection-level HTTP/2
    /// fault such as GOAWAY or I/O close, or a servicer `Unavailable` carrying
    /// [`ENGINE_UNAVAILABLE_METADATA_KEY`]).
    TransportFailure,
    /// Neither a proven `Unimplemented` server reply nor a primary/engine
    /// outage (for example a single-stream `RST_STREAM` pushback, an unmarked
    /// load-specific application status such as TokenSpeed's `Unavailable` for
    /// missing load-page geometry or `Internal`, a local send-policy refusal,
    /// or a protobuf decode failure); leave worker liveness unchanged.
    Inconclusive,
}

impl PrimaryStatusKind {
    /// Map a failed primary `get_loads` status and its transport-layer
    /// provenance into a single liveness verdict.
    ///
    /// Unlike [`crate::health::liveness::is_connection_code`], isolated-KV
    /// primary confirmation treats unmarked sourceless wire statuses other
    /// than `Unimplemented` as `Inconclusive` so a load-only engine error
    /// (such as TokenSpeed's missing load-page geometry) cannot veto a working
    /// inference connection; connection-level transport faults and servicer
    /// engine-link `Unavailable` statuses tagged with
    /// [`ENGINE_UNAVAILABLE_METADATA_KEY`] still classify as
    /// `TransportFailure`.
    pub fn from_status(status: &tonic::Status, origin: PrimaryErrorOrigin) -> Self {
        match origin {
            PrimaryErrorOrigin::TransportFailure => Self::TransportFailure,
            PrimaryErrorOrigin::Inconclusive => Self::Inconclusive,
            PrimaryErrorOrigin::WireStatus if status.code() == tonic::Code::Unimplemented => {
                Self::ServerReply
            }
            PrimaryErrorOrigin::WireStatus
                if status.code() == tonic::Code::Unavailable
                    && status
                        .metadata()
                        .get(ENGINE_UNAVAILABLE_METADATA_KEY)
                        .is_some() =>
            {
                Self::TransportFailure
            }
            PrimaryErrorOrigin::WireStatus => Self::Inconclusive,
        }
    }
}

/// The label of [`EngineConnection::server_labels`] that carries the KV
/// transfer engine id.
const KV_ENGINE_ID_LABEL: &str = "kv_engine_id";

/// The calls the worker runtime makes on a worker's connection to its
/// engine, over gRPC or ZMQ. The worker holds the host's client behind this
/// trait and shares it with the request path.
///
/// The engine's two pushed streams, its KV cache events and its load
/// records, are calls of this trait: they answer the crate's own messages.
/// A connection whose wire carries neither refuses both as unimplemented,
/// and feeds no KV events and no load records.
#[async_trait]
pub trait EngineConnection: Any + Send + Sync {
    /// Whether the engine's wire carries the admin calls: the cache flush
    /// and the profile start and stop.
    fn carries_admin_calls(&self) -> bool;

    /// Whether the connection still serves. A connection that cannot
    /// reconnect in place answers `false` once its engine is gone.
    fn is_alive(&self) -> bool;

    /// Size of a connected ZMQ group when a request can address every rank.
    fn routable_zmq_ranks(&self) -> Option<usize> {
        None
    }

    /// Ask the engine whether it is healthy: its whole answer. An answer of
    /// either verdict says the engine speaks this connection's wire.
    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status>;

    /// Ask the engine whether it is healthy: the verdict of
    /// [`Self::health_answer`].
    async fn health_check(&self) -> Result<bool, tonic::Status> {
        self.health_answer().await.map(|answer| answer.healthy)
    }

    /// Read the engine's load report.
    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status>;

    /// Flush the engine's KV cache; `timeout_s` is the wait the engine is
    /// asked to honor.
    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, tonic::Status>;

    /// Start a profiling run on the engine with the worker's `options`.
    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status>;

    /// Stop the profiling run in flight on the engine.
    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status>;

    /// The labels the engine reports of the model it serves.
    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status>;

    /// The labels the engine reports of itself, its server info. An engine
    /// whose wire has no such read answers `Unimplemented`.
    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status>;

    /// The KV transfer engine id among [`Self::server_labels`]; `None` when
    /// the engine reports none.
    async fn kv_engine_id(&self) -> Result<Option<String>, tonic::Status> {
        let mut labels = self.server_labels().await?;
        Ok(labels
            .remove(KV_ENGINE_ID_LABEL)
            .filter(|id| !id.is_empty()))
    }

    /// Whether KV-event and load-record subscriptions run on a dedicated
    /// transport connection isolated from the primary inference connection.
    fn isolates_kv_events(&self) -> bool {
        false
    }

    /// Pre-establish the dedicated KV-event transport connection under its own
    /// connect timeout before entering a tighter subscription RPC deadline.
    async fn prepare_kv_events_channel(&self) -> Result<(), tonic::Status> {
        Ok(())
    }

    /// Classify an error status returned by [`Self::get_loads`] when
    /// confirming primary-channel reachability after an isolated KV-event
    /// transport failure.
    ///
    /// gRPC adapters override this using the channel's error source chain so
    /// connection-level faults (such as GOAWAY `Internal`, keep-alive timeouts,
    /// and dial failures) are never mistaken for server replies, while
    /// single-stream resets (such as `RST_STREAM(ENHANCE_YOUR_CALM)`) and local
    /// errors stay inconclusive.
    fn classify_primary_error(&self, status: &tonic::Status) -> PrimaryStatusKind {
        let origin = if status.source().is_some() {
            PrimaryErrorOrigin::Inconclusive
        } else {
            PrimaryErrorOrigin::WireStatus
        };
        PrimaryStatusKind::from_status(status, origin)
    }

    /// Subscribe to the engine's KV cache events from `start_seq` on.
    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status>;

    /// Subscribe to the engine's load records alone, no events.
    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status>;

    /// A rank-aware source can limit work to the subscribing worker's rank.
    /// The collector also filters records from sources that stream all ranks.
    async fn subscribe_load_records_for(
        &self,
        _dp_rank: Option<usize>,
    ) -> Result<LoadRecordStream, tonic::Status> {
        self.subscribe_load_records().await
    }
}

impl dyn EngineConnection {
    /// The connection as the host's own client type `T`: the same
    /// allocation, or `None` when another type stands behind the handle.
    pub fn downcast_arc<T: EngineConnection>(self: Arc<Self>) -> Option<Arc<T>> {
        let any: Arc<dyn Any + Send + Sync> = self;
        any.downcast().ok()
    }
}

/// What the ZMQ handshake needs to know of a worker: where it listens, what
/// it serves, the role it was registered with and the handshake's bounds.
#[derive(Debug)]
pub struct ZmqLink {
    /// The address requests dial, without a rank suffix.
    pub base_url: String,
    /// The model the worker serves.
    pub model_id: String,
    /// The engine's runtime, which selects the wire dialect.
    pub runtime: RuntimeType,
    /// The role the worker was registered with. A connector refuses an
    /// engine that declared another at the handshake.
    pub worker_type: WorkerType,
    /// The handshake address, when the worker's spec overrides the derived
    /// one.
    pub handshake_address: Option<String>,
    /// How many engines the link must find; `None` takes the count declared
    /// at the handshake.
    pub engine_count: Option<usize>,
    /// Whether the link serves rank workers, each of which pins its requests
    /// to its own rank. A connector refuses engines such a pin would not
    /// reach.
    pub pinned_by_rank: bool,
    /// The per-stage silence bound of the startup handshake.
    pub startup: Duration,
    /// The bound on a request over the link, from its dispatch to its last
    /// message; unbounded when `None`.
    pub request_timeout: Option<Duration>,
}

/// What the load monitor asks a host for an HTTP worker's load: the one
/// call. A host that keeps its workers' loads on a service of its own hands
/// a source from its connector ([`EngineConnector::http_load_source`]).
///
/// Loads alone: a source carries no health, no label and no KV event. A
/// call that fails is a missing report. It says nothing of the worker's
/// health, which stays its health check's.
///
/// A call stands under the poll's deadline. A call that is late is dropped
/// where it waits and is a missing report, so it must be safe to cancel.
#[async_trait]
pub trait LoadSource: Send + Sync {
    /// Read the load report of the worker's engine, every rank it has, as a
    /// connection's load read answers it.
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
    /// An error is the reason as the worker reports it.
    async fn connect_grpc(
        &self,
        base_url: &str,
        runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String>;

    /// [`Self::connect_grpc`] with what the dial brings beside the address:
    /// the worker's API key, which the connection sends on every call.
    ///
    /// The default connects as [`Self::connect_grpc`] does and sends no
    /// key, so a host's own connector that does not answer this call dials
    /// as before: an engine it reaches today, which asks for no key, is not
    /// refused for a key the connector cannot send. A connector that wraps
    /// another forwards this call by hand.
    async fn connect_grpc_with(
        &self,
        base_url: &str,
        runtime: RuntimeType,
        _dial: &EngineDial,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        self.connect_grpc(base_url, runtime).await
    }

    /// Run the ZMQ handshake for `link` and check the role each engine
    /// declared against the worker's. An error is the reason as the worker
    /// reports it.
    async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String>;

    /// Dial the gRPC address `base_url` once and ask the server there
    /// nothing, with `timeout` as the bound of the connect. It says whether
    /// anything answers at the address, before a detection asks each
    /// runtime in turn. An error is the reason as the detection reports it.
    async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String>;

    /// The load source of the HTTP worker of `runtime` at `base_url`, where
    /// the host keeps one. `None`, the default, leaves the worker's load to
    /// the poll over HTTP.
    ///
    /// An HTTP worker asks at its first load poll and keeps the answer for
    /// its life, `None` included. A host whose service is down at the ask
    /// hands its source all the same: the source's calls fail until the
    /// service is back, each a missing report.
    ///
    /// The ask stands under the poll's deadline. An ask that is late is
    /// dropped where it waits, so it must be safe to cancel: that poll is a
    /// missing report, nothing is kept, and the next poll asks again. The
    /// load monitor polls a worker with a source through it alone, under
    /// the same deadline: no load request goes to the worker.
    async fn http_load_source(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Option<Arc<dyn LoadSource>> {
        None
    }
}

/// The connector a builder gives a worker it was handed none for. It is a
/// type parameter of the builder, as a hasher is of a map: this module knows
/// no client, so its own default is [`NoConnector`], and a host names the
/// builder with the type that answers its own.
pub trait ConnectorDefault {
    /// The connector, or `None` for a builder without a default.
    fn default_connector() -> Option<Arc<dyn EngineConnector>>;
}

/// No default: a gRPC or ZMQ worker built without a connector refuses its
/// connect with [`NO_ENGINE_CONNECTOR`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NoConnector;

impl ConnectorDefault for NoConnector {
    fn default_connector() -> Option<Arc<dyn EngineConnector>> {
        None
    }
}

#[cfg(test)]
mod tests;
