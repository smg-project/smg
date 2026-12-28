//! What every servicer shares whatever its wire: the state handlers and the lifecycle owner read,
//! and the running server.

use std::{
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, PoisonError, RwLock,
    },
    time::{Duration, Instant, SystemTime},
};

use engine_zmq_adapter::{is_leftover_handshake_socket, ZmqEngineClient};
use engine_zmq_client::protocol::handshake::EngineCoreReadyResponse;
use futures::FutureExt;
use tokio::net::{TcpListener, TcpStream};
use tokio_stream::{wrappers::TcpListenerStream, Stream, StreamExt};
use tonic::{service::Routes, transport, Status};
use tonic_health::pb::health_server::HealthServer;
use tracing::{info, warn};

use crate::{
    engine_link::{ConnectInputs, EngineLink},
    health::HealthReporter,
    kv_events::{KvEventRelay, LoadFromState, LoadSource, RankLoads},
    load_tracker::LoadTracker,
    metrics::{MetricsListener, ServicerMetrics, ServicerState, Snapshot},
    requests::RequestRegistry,
    ServerThread, ServicerConfig, ServicerError, Shutdown, STOP_MARGIN,
};

#[cfg(test)]
thread_local! {
    pub(crate) static AFTER_LOADS_ENGINE_FOR_TEST: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

/// HTTP/2 server builder sized for multi-megabyte inline media payloads (16 MiB stream window,
/// 64 MiB connection window, 1 MiB max frame) instead of hyper's 1 MiB / 16 KiB defaults.
pub(crate) fn grpc_server_builder() -> transport::Server {
    transport::Server::builder()
        .initial_stream_window_size(Some(16 * 1024 * 1024))
        .initial_connection_window_size(Some(64 * 1024 * 1024))
        .max_frame_size(Some(1024 * 1024))
}

/// Incoming TCP stream setting `TCP_NODELAY` on every accepted connection; tonic only sets it on
/// listeners it owns, so an external listener would otherwise coalesce lightly loaded frames.
pub(crate) fn nodelay_incoming(
    listener: TcpListener,
) -> impl Stream<Item = std::io::Result<TcpStream>> + Send {
    TcpListenerStream::new(listener).map(|conn| {
        if let Ok(stream) = &conn {
            if let Err(error) = stream.set_nodelay(true) {
                warn!(%error, "could not set TCP_NODELAY on an accepted connection");
            }
        }
        conn
    })
}

pub(crate) async fn serve_with_grace<E: std::fmt::Display>(
    serving: impl Future<Output = Result<(), E>>,
    shutdown: Shutdown,
) -> Result<(), String> {
    let forced = async { tokio::time::sleep(shutdown.await).await };
    tokio::select! {
        result = serving => result.map_err(|error| error.to_string()),
        () = forced => {
            warn!("gRPC servicer closed its remaining connections after the drain grace");
            Ok(())
        }
    }
}

/// The proto integers a handshake figure is read into, each with the value
/// it saturates at.
pub(crate) trait ProtoInt: Copy + Default + PartialEq + TryFrom<u64> {
    const MAX: Self;
}

impl ProtoInt for i32 {
    const MAX: Self = i32::MAX;
}

impl ProtoInt for u32 {
    const MAX: Self = u32::MAX;
}

pub(crate) fn proto_token_ids(ids: &[u32]) -> Vec<i32> {
    ids.iter()
        .map(|&id| i32::try_from(id).unwrap_or(i32::MAX))
        .collect()
}

pub(crate) trait WireState: Send + Sync + 'static {
    fn shared(&self) -> &Shared;
}

/// The servicer's own health probe goes into neither the request metrics nor the load tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestOrigin {
    Client,
    HealthProbe,
}

#[derive(Clone)]
pub(crate) enum KvRelayState {
    /// Early `SubscribeKvEvents` calls get `UNAVAILABLE` so the gateway retries instead of giving
    /// up permanently on `UNIMPLEMENTED`.
    Pending,
    Ready(Arc<KvEventRelay>),
    Disabled,
}

impl From<Option<Arc<KvEventRelay>>> for KvRelayState {
    fn from(relay: Option<Arc<KvEventRelay>>) -> Self {
        match relay {
            Some(relay) => Self::Ready(relay),
            None => Self::Disabled,
        }
    }
}

pub(crate) struct Shared {
    kv_relay: RwLock<KvRelayState>,
    kv_load_source: OnceLock<Arc<dyn LoadSource>>,
    relay_ranks: OnceLock<Vec<i32>>,
    pub(crate) tokenizer_dir: Option<String>,
    pub(crate) engine: EngineLink,
    pub(crate) metrics: Arc<ServicerMetrics>,
    pub(crate) registry: Arc<RequestRegistry>,
    /// Cleared to drain (admission closed) or to hold readiness (admission open to warm-up requests
    /// only); health answers NOT_SERVING either way.
    serving: AtomicBool,
    pub(crate) started: Instant,
    pub(crate) started_at: SystemTime,
    pub(crate) loads: LoadTracker,
}

impl Shared {
    pub(crate) fn new(
        kv_relay: impl Into<KvRelayState>,
        metrics: Arc<ServicerMetrics>,
        tokenizer_dir: Option<String>,
        warmup_nonce: Option<String>,
    ) -> Self {
        let kv_relay = kv_relay.into();
        if let KvRelayState::Ready(relay) = &kv_relay {
            let _ = relay.claim();
        }
        let engine = EngineLink::default();
        let loads = LoadTracker::new(engine.load_signal.clone());
        Self {
            kv_relay: RwLock::new(kv_relay),
            kv_load_source: OnceLock::new(),
            relay_ranks: OnceLock::new(),
            tokenizer_dir,
            engine,
            metrics,
            registry: Arc::new(RequestRegistry::with_warmup_nonce(warmup_nonce)),
            serving: AtomicBool::new(true),
            started: Instant::now(),
            started_at: SystemTime::now(),
            loads,
        }
    }

    pub(crate) fn engine(&self) -> Result<&ZmqEngineClient, Status> {
        if let Some(client) = self.engine.client.get() {
            return Ok(client);
        }
        Err(match self.engine.error() {
            Some(error) => Status::unavailable(format!("engine connection failed: {error}")),
            None => Status::unavailable("engine is still connecting"),
        })
    }

    pub(crate) fn live_engine(&self) -> Result<&ZmqEngineClient, Status> {
        let client = self.engine()?;
        if !client.is_alive() {
            return Err(Status::unavailable("engine is not alive"));
        }
        Ok(client)
    }

    /// The live engine link for load reads; stays readable while draining.
    pub(crate) fn loads_engine(&self) -> Result<&ZmqEngineClient, Status> {
        let client = self.live_engine()?;
        if self.registry.is_warming() {
            return Err(Status::unavailable("servicer is warming up"));
        }
        #[cfg(test)]
        if let Some(hook) = AFTER_LOADS_ENGINE_FOR_TEST.with(std::cell::RefCell::take) {
            hook();
        }
        Ok(client)
    }

    pub(crate) fn serving_engine(&self) -> Result<&ZmqEngineClient, Status> {
        let client = self.live_engine()?;
        if !self.registry.is_accepting() {
            return Err(Status::unavailable("servicer is draining"));
        }
        if self.registry.is_warming() || !self.serving.load(Ordering::Acquire) {
            return Err(Status::unavailable("servicer is warming up"));
        }
        Ok(client)
    }

    pub(crate) fn ready(&self) -> Option<&EngineCoreReadyResponse> {
        self.engine
            .client
            .get()
            .and_then(ZmqEngineClient::ready_response)
    }

    /// 0 before the engine is up.
    pub(crate) fn kv_capacity_tokens(&self) -> i32 {
        self.ready()
            .and_then(|ready| ready.kv_cache_size_tokens)
            .map(|tokens| i32::try_from(tokens).unwrap_or(i32::MAX))
            .unwrap_or(0)
    }

    /// 0 before the engine is up or when `dp_rank` has no connected engine declaring a capacity.
    pub(crate) fn kv_capacity_tokens_for_rank(&self, dp_rank: i32) -> i32 {
        let Ok(rank) = u32::try_from(dp_rank) else {
            return 0;
        };
        self.engine
            .client
            .get()
            .and_then(|client| client.ready_response_for_rank(rank))
            .and_then(|ready| ready.kv_cache_size_tokens)
            .map(|tokens| i32::try_from(tokens).unwrap_or(i32::MAX))
            .unwrap_or(0)
    }

    pub(crate) fn running_window(&self, launcher: i32) -> i32 {
        if launcher > 0 {
            return launcher;
        }
        self.ready()
            .map(|ready| i32::try_from(ready.max_num_seqs).unwrap_or(i32::MAX))
            .unwrap_or(0)
    }

    /// A launcher figure of zero means none.
    pub(crate) fn context_window<T: ProtoInt>(&self, launcher: T) -> T {
        if launcher != T::default() {
            return launcher;
        }
        self.ready()
            .map(|ready| T::try_from(ready.max_model_len).unwrap_or(T::MAX))
            .unwrap_or(launcher)
    }

    pub(crate) fn engine_version(&self, launcher: &str, prefix: &str) -> String {
        Some(launcher.to_string())
            .filter(|version| !version.is_empty())
            .or_else(|| {
                self.ready().map(|ready| {
                    ready
                        .vllm_version
                        .strip_prefix(prefix)
                        .unwrap_or(&ready.vllm_version)
                        .to_string()
                })
            })
            .filter(|version| !version.is_empty())
            .unwrap_or_else(|| "unknown".to_string())
    }

    /// Not the handshake's `data_parallel_size`: ranks launched independently each report a size of
    /// one.
    pub(crate) fn rank_count(&self, launcher: i32) -> usize {
        self.engine
            .client
            .get()
            .map(ZmqEngineClient::engine_count)
            .filter(|&ranks| ranks > 0)
            .or_else(|| usize::try_from(launcher).ok())
            .unwrap_or(1)
            .max(1)
    }

    pub(crate) fn engine_ready(&self) -> bool {
        self.engine.client.get().is_some()
    }

    /// Each report resets the handshake's silence bound; the ceiling still holds.
    pub(crate) fn note_engine_alive(&self) {
        if !self.engine_ready() {
            self.engine.liveness.touch();
        }
    }

    pub(crate) fn kv_relay_state(&self) -> KvRelayState {
        self.kv_relay
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn kv_relay(&self) -> Option<Arc<KvEventRelay>> {
        match self.kv_relay_state() {
            KvRelayState::Ready(relay) => Some(relay),
            KvRelayState::Pending | KvRelayState::Disabled => None,
        }
    }

    pub(crate) fn is_kv_relay_pending(&self) -> bool {
        matches!(self.kv_relay_state(), KvRelayState::Pending)
    }

    pub(crate) fn set_kv_load_source(&self, source: Arc<dyn LoadSource>) -> bool {
        let _ = self.kv_load_source.set(Arc::clone(&source));
        let Some(relay) = self.kv_relay() else {
            return true;
        };
        if !relay.bind_load_source(source) {
            warn!("KV-event relay already has a bound or revoked load source");
            return false;
        }
        true
    }

    #[cfg(any(test, feature = "test-util"))]
    fn replace_kv_relay(&self, next: KvRelayState) -> Option<Arc<KvEventRelay>> {
        // Drop any replaced relay outside the write guard so its Drop impl
        // never runs while holding the `kv_relay` lock.
        let replaced = std::mem::replace(
            &mut *self
                .kv_relay
                .write()
                .unwrap_or_else(PoisonError::into_inner),
            next,
        );
        Self::retire_kv_relay(replaced)
    }

    #[cfg(any(test, feature = "test-util"))]
    fn retire_kv_relay(replaced: KvRelayState) -> Option<Arc<KvEventRelay>> {
        match replaced {
            KvRelayState::Ready(prev) => Some(prev).inspect(|p| p.revoke_load_source()),
            KvRelayState::Pending | KvRelayState::Disabled => None,
        }
    }

    /// Called before the handshake inspects the relay slot, so no later store can omit a rank.
    pub(crate) fn require_relay_ranks(&self, ranks: Vec<i32>) -> &[i32] {
        self.relay_ranks.get_or_init(|| ranks)
    }

    fn prepare_kv_relay(&self, relay: &KvEventRelay) -> bool {
        if !relay.claim() {
            return false;
        }
        match self.kv_load_source.get() {
            Some(source) => relay.bind_load_source(Arc::clone(source)),
            None => true,
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn store_kv_relay(
        &self,
        relay: Arc<KvEventRelay>,
    ) -> Result<Option<Arc<KvEventRelay>>, ServicerError> {
        let refuse = |msg: &str| Err(ServicerError::InvalidConfig(msg.to_string()));
        let replaced = {
            let mut slot = self
                .kv_relay
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            let connected = self.relay_ranks.get();
            if connected.is_some_and(|ranks| !relay.covers(ranks)) {
                return refuse("KV event relay omits the rank of a connected engine");
            }
            if !self.prepare_kv_relay(&relay) {
                return refuse("KV event relay already installed, bound, or revoked");
            }
            std::mem::replace(&mut *slot, KvRelayState::Ready(relay))
        };
        Ok(Self::retire_kv_relay(replaced))
    }

    #[cfg(test)]
    pub(crate) fn install_kv_relay(&self, relay: Arc<KvEventRelay>) {
        if self.prepare_kv_relay(&relay) {
            let _replaced = self.replace_kv_relay(KvRelayState::Ready(Arc::clone(&relay)));
            relay.start_at_boot();
        }
    }

    fn slot_matches(slot: &KvRelayState, expected: Option<&Arc<KvEventRelay>>) -> bool {
        match (slot, expected) {
            (KvRelayState::Pending, None) => true,
            (KvRelayState::Ready(cur), Some(exp)) => Arc::ptr_eq(cur, exp),
            _ => false,
        }
    }

    pub(crate) fn install_kv_relay_if_matches(
        &self,
        expected: Option<&Arc<KvEventRelay>>,
        relay: Arc<KvEventRelay>,
    ) -> bool {
        let replaced = {
            let mut slot = self
                .kv_relay
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if !Self::slot_matches(&slot, expected) || !self.prepare_kv_relay(&relay) {
                return false;
            }
            std::mem::replace(&mut *slot, KvRelayState::Ready(relay))
        };
        if let KvRelayState::Ready(prev) = replaced {
            prev.revoke_load_source();
        }
        true
    }

    #[cfg(any(test, feature = "test-util"))]
    pub(crate) fn disable_kv_relay(&self) {
        let _replaced = self.replace_kv_relay(KvRelayState::Disabled);
    }

    pub(crate) fn disable_kv_relay_if_matches(&self, expected: Option<&Arc<KvEventRelay>>) {
        let replaced = {
            let mut slot = self
                .kv_relay
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if !Self::slot_matches(&slot, expected) {
                return;
            }
            std::mem::replace(&mut *slot, KvRelayState::Disabled)
        };
        if let KvRelayState::Ready(prev) = replaced {
            prev.revoke_load_source();
        }
    }

    /// Returns `false` while `Pending`; the lifecycle owner holds its planned warm-up until this is
    /// `true`.
    pub(crate) fn kv_relay_subscribed(&self) -> bool {
        match self.kv_relay_state() {
            KvRelayState::Pending => false,
            KvRelayState::Ready(relay) => relay.subscribed(),
            KvRelayState::Disabled => true,
        }
    }

    pub(crate) fn is_serving(&self) -> bool {
        self.serving.load(Ordering::Acquire)
            && self
                .engine
                .client
                .get()
                .is_some_and(ZmqEngineClient::is_alive)
    }

    pub(crate) fn set_serving(&self, serving: bool) {
        self.registry.set_accepting(serving);
        self.serving.store(serving, Ordering::Release);
    }

    /// Held (`false`), admission stays open to the lifecycle owner's warm-up requests alone;
    /// `set_serving(false)` is the drain switch and also closes admission.
    pub(crate) fn set_ready(&self, ready: bool) {
        self.registry.set_warming(!ready);
        self.serving.store(ready, Ordering::Release);
    }

    pub(crate) fn health_message(&self, healthy: &'static str) -> &'static str {
        if !self.serving.load(Ordering::Acquire) {
            return if self.registry.is_accepting() {
                "Warming up"
            } else {
                "Draining"
            };
        }
        match (self.engine.client.get(), self.engine.error()) {
            (Some(client), _) if client.is_alive() => healthy,
            (Some(_), _) => "Engine is not alive",
            (None, Some(_)) => "Engine connection failed",
            (None, None) => "Engine is starting",
        }
    }

    fn lifecycle_state(&self) -> ServicerState {
        if !self.registry.is_accepting() {
            return ServicerState::Draining;
        }
        match (self.engine.client.get(), self.engine.error()) {
            (Some(client), _) if client.is_alive() => {
                if self.serving.load(Ordering::Acquire) {
                    ServicerState::Serving
                } else {
                    ServicerState::WarmingUp
                }
            }
            (Some(_), _) | (None, Some(_)) => ServicerState::EngineDown,
            (None, None) => ServicerState::Starting,
        }
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            active: self.registry.active(),
            state: Some(self.lifecycle_state()),
        }
    }

    /// Moves the cached prompt tokens by source into their counters; a scrape calls it first.
    pub(crate) fn take_cache_hits(&self) {
        if let Some(client) = self.engine.client.get() {
            for (engine_index, hits) in client.take_cache_hits() {
                self.metrics.cache_hits(engine_index, &hits);
            }
        }
    }
}

/// A running servicer's server: the gRPC listener on its runtime thread and
/// the `/metrics` listener beside it, with the lifecycle every wire's server
/// type delegates to.
pub(crate) struct Server {
    thread: ServerThread,
    metrics_listener: Option<MetricsListener>,
}

/// Half the stop margin at most, so a file that stays cannot turn a stop that drained in time into
/// a timeout.
pub(crate) const HANDSHAKE_RELEASE_BOUND: Duration = Duration::from_millis(500);
const _: () = assert!(HANDSHAKE_RELEASE_BOUND.as_millis() * 2 <= STOP_MARGIN.as_millis());

/// `None` when the address names no file, or when another process's file already sits at the path.
async fn own_handshake_endpoint(handshake_address: &str) -> Option<String> {
    let path = handshake_address.strip_prefix("ipc://")?;
    (std::fs::metadata(path).is_err() || is_leftover_handshake_socket(handshake_address).await)
        .then(|| path.to_owned())
}

pub(crate) async fn await_release_while(
    path: &str,
    bound: Duration,
    mut still_present: impl FnMut() -> bool,
) -> bool {
    let (started, grace) = (Instant::now(), Duration::from_millis(20));
    let deadline = tokio::time::Instant::now() + bound;
    while still_present() {
        if tokio::time::Instant::now() >= deadline {
            warn!(path, "the IPC endpoint file outlived the servicer's stop");
            return false;
        }
        if grace.checked_sub(started.elapsed()).is_some() {
            tokio::task::yield_now().await;
        } else {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    true
}

pub(crate) async fn await_handshake_release(path: &str, bound: Duration) -> bool {
    await_release_while(path, bound, || std::fs::metadata(path).is_ok()).await
}

impl Server {
    pub(crate) fn start<S, C, Fut>(
        thread_name: &str,
        config: ServicerConfig,
        service_name: &str,
        engine: &'static str,
        state: &Arc<S>,
        routes: Routes,
        connect: C,
    ) -> Result<Self, ServicerError>
    where
        S: WireState + RankLoads,
        C: FnOnce(ConnectInputs) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let shared = state.shared();
        shared.set_kv_load_source(Arc::new(LoadFromState(Arc::downgrade(state))));
        let metrics_listener = config
            .metrics_bind_address
            .as_deref()
            .map(|address| {
                let probe = Arc::downgrade(state);
                MetricsListener::start(
                    address,
                    Arc::clone(&shared.metrics),
                    Arc::new(move || {
                        probe
                            .upgrade()
                            .map(|state| {
                                let shared = state.shared();
                                shared.take_cache_hits();
                                shared.snapshot()
                            })
                            .unwrap_or_default()
                    }),
                )
            })
            .transpose()?;
        let health_state = Arc::clone(state);
        let health = HealthReporter::new(
            &["", service_name],
            Arc::new(move || health_state.shared().is_serving()),
        );
        let kv_relay = shared.kv_relay();
        let silence = config.silence_bounds();
        let ServicerConfig {
            bind_address,
            ipc_base_url,
            handshake_address,
            engine_count,
            engine_startup_timeout,
            engine_startup_ceiling,
            ..
        } = config;
        let thread = ServerThread::start(
            thread_name,
            &bind_address,
            move |listener: TcpListener, shutdown: Shutdown, last_error| async move {
                // Move `kv_relay` here so this closure does not pin an extra `Arc` if a wire later
                // replaces the boot relay.
                if let Some(relay) = kv_relay {
                    relay.start_at_boot();
                }
                let address = listener
                    .local_addr()
                    .map(|address| address.to_string())
                    .unwrap_or_default();
                let handshake_endpoint = own_handshake_endpoint(&handshake_address).await;
                #[expect(
                    clippy::disallowed_methods,
                    reason = "engine connect runs in the background; the shutdown aborts it below"
                )]
                let connect_task = tokio::spawn(connect(ConnectInputs {
                    ipc_base_url,
                    handshake_address,
                    engine_count,
                    parallel_config: Default::default(),
                    startup_timeout: engine_startup_timeout,
                    startup_ceiling: engine_startup_ceiling,
                    silence,
                    last_error,
                }));
                info!(%address, "{engine} gRPC servicer listening");
                // Graceful first: stop accepting, let open streams finish. A
                // connected client's idle keepalive connection would hold a
                // purely graceful shutdown forever, so the drain grace bounds
                // it and the server future is dropped (connections closed)
                // after.
                let graceful = grpc_server_builder()
                    .add_routes(routes)
                    .add_service(HealthServer::new(health))
                    .serve_with_incoming_shutdown(
                        nodelay_incoming(listener),
                        shutdown.clone().map(|_| ()),
                    );
                let result = serve_with_grace(graceful, shutdown).await;
                // The handshake endpoint goes with the server, not with the
                // runtime: a connect still waiting for its engine is ended
                // here, so its socket drops while the runtime can still run
                // the release of an `ipc://` endpoint file, and that release
                // is awaited before the thread ends and `stop` returns.
                connect_task.abort();
                let _ = connect_task.await;
                if let Some(path) = handshake_endpoint {
                    await_handshake_release(&path, HANDSHAKE_RELEASE_BOUND).await;
                }
                result
            },
        )?;
        Ok(Self {
            thread,
            metrics_listener,
        })
    }

    pub(crate) fn address(&self) -> String {
        self.thread.address().to_string()
    }

    pub(crate) fn metrics_address(&self) -> Option<String> {
        self.metrics_listener
            .as_ref()
            .map(|listener| listener.address().to_string())
    }

    pub(crate) fn running(&self) -> bool {
        self.thread.running()
    }

    pub(crate) fn last_error(&self) -> Result<Option<String>, ServicerError> {
        self.thread.last_error()
    }

    /// The metrics listener stops last, within the remaining budget, so a scrape during the drain
    /// still reads the servicer draining.
    pub(crate) fn stop(&self, shared: &Shared, timeout: Duration) -> Result<(), ServicerError> {
        shared.set_serving(false);
        shared.registry.cancel_all()?;
        let started = Instant::now();
        let stopped = self.thread.stop(timeout);
        if let Some(listener) = &self.metrics_listener {
            listener.stop(timeout.saturating_sub(started.elapsed()))?;
        }
        stopped
    }
}

#[cfg(test)]
#[path = "../tests/unit/servicer/tests.rs"]
mod tests;
