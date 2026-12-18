//! What every servicer shares whatever its wire: the half of its state the
//! handlers and the lifecycle owner read (the engine link, the admitted
//! requests, the KV-event relay, the metrics, the serving switch) and the
//! running server (the gRPC listener on its runtime thread, the `/metrics`
//! listener beside it, the engine connect it launches once the listener is
//! bound, the drain-and-stop path). A wire's module adds its model facts and
//! its proto on top; the drain semantics, the connect's launch, the listener
//! budget and the stop path are written here once.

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
use tokio::net::TcpListener;
use tokio_stream::{wrappers::TcpListenerStream, StreamExt};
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
    tls::{CallerLayer, TlsListener},
    ServerThread, ServicerConfig, ServicerError, Shutdown, STOP_MARGIN,
};

/// Close remaining listener connections once the lifecycle owner's drain grace expires.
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

/// Sets TCP_NODELAY on a connection the gRPC listener accepted. tonic sets
/// it only on listeners it owns; on ours Nagle would coalesce per-token
/// frames into bursts whenever a connection is lightly loaded.
pub(crate) fn set_nodelay(stream: &tokio::net::TcpStream) {
    if let Err(error) = stream.set_nodelay(true) {
        warn!(%error, "could not set TCP_NODELAY on an accepted connection");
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

/// The proto's `int32` token ids of the launcher's ids, saturating: the
/// `eos_token_ids` every wire's `GetModelInfo` reports.
pub(crate) fn proto_token_ids(ids: &[u32]) -> Vec<i32> {
    ids.iter()
        .map(|&id| i32::try_from(id).unwrap_or(i32::MAX))
        .collect()
}

/// A wire's state as the shared code sees it: where its shared half is.
pub(crate) trait WireState: Send + Sync + 'static {
    fn shared(&self) -> &Shared;
}

/// Whose request a wire's generate path serves, which decides what is
/// counted: a client's goes into the request metrics and the load tracker;
/// the servicer's own health probe of the scheduler goes into neither, so a
/// one-token probe on an idle rank every probe interval never reads as a
/// client's request in the counters and latencies, nor as a sample of the
/// rank's prefill capacity, hit rate or generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestOrigin {
    Client,
    HealthProbe,
}

/// Lifecycle state of a servicer's KV-event relay.
#[derive(Clone)]
pub(crate) enum KvRelayState {
    /// Multi-node `tcp://` transport is awaiting the engine handshake before
    /// per-rank publisher endpoints are known; early `SubscribeKvEvents` calls
    /// receive `UNAVAILABLE` so the gateway retries instead of giving up
    /// permanently on `UNIMPLEMENTED`.
    Pending,
    /// Relay is active and ready to serve `SubscribeKvEvents`.
    Ready(Arc<KvEventRelay>),
    /// KV events are disabled (or handshake discovery declined to install a
    /// relay); `SubscribeKvEvents` returns `UNIMPLEMENTED`.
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

/// The half of a servicer's state every wire shares.
pub(crate) struct Shared {
    /// The KV-event relay state for the engine's ZMQ publishers: `Disabled`
    /// when events are off, `Pending` while a `tcp://` servicer awaits the
    /// engine handshake, or `Ready` once installed.
    kv_relay: RwLock<KvRelayState>,
    /// Load source installed by `Server::start`, re-attached if a wire installs
    /// a handshake-discovered `KvEventRelay` after boot.
    kv_load_source: OnceLock<Arc<dyn LoadSource>>,
    /// The local tokenizer directory `GetTokenizer` bundles; `None` when none
    /// resolved.
    pub(crate) tokenizer_dir: Option<String>,
    pub(crate) engine: EngineLink,
    /// The request, token and latency metrics; the token totals feed a wire's
    /// periodic stats line whether or not a listener renders them.
    pub(crate) metrics: Arc<ServicerMetrics>,
    pub(crate) registry: Arc<RequestRegistry>,
    /// Cleared by the lifecycle owner to drain (`set_serving`, admission
    /// closed with it) or to hold readiness (`set_ready`, admission open to
    /// the warm-up's own requests alone): health answers NOT_SERVING either
    /// way.
    serving: AtomicBool,
    pub(crate) started: Instant,
    pub(crate) started_at: SystemTime,
    /// Queued token-work, prefill and generation throughput and the hit rate
    /// from the requests this servicer forwards, per rank, for `GetLoads`
    /// and the pushed load record of every wire.
    pub(crate) loads: LoadTracker,
}

impl Shared {
    /// A servicer about to start: serving, the engine link unset, no request
    /// admitted yet.
    pub(crate) fn new(
        kv_relay: impl Into<KvRelayState>,
        metrics: Arc<ServicerMetrics>,
        tokenizer_dir: Option<String>,
        warmup_nonce: Option<String>,
    ) -> Self {
        let engine = EngineLink::default();
        let loads = LoadTracker::new(engine.load_signal.clone());
        Self {
            kv_relay: RwLock::new(kv_relay.into()),
            kv_load_source: OnceLock::new(),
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

    fn live_engine(&self) -> Result<&ZmqEngineClient, Status> {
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
        Ok(client)
    }

    /// The live engine link when the servicer can serve client traffic.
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

    /// The engine's handshake answer, once the link is up.
    pub(crate) fn ready(&self) -> Option<&EngineCoreReadyResponse> {
        self.engine
            .client
            .get()
            .and_then(ZmqEngineClient::ready_response)
    }

    /// The KV capacity in tokens, from the handshake; 0 before the engine is
    /// up.
    pub(crate) fn kv_capacity_tokens(&self) -> i32 {
        self.ready()
            .and_then(|ready| ready.kv_cache_size_tokens)
            .map(|tokens| i32::try_from(tokens).unwrap_or(i32::MAX))
            .unwrap_or(0)
    }

    /// The scheduler's running window: the launcher's figure when it reported
    /// one, else the handshake's; 0 before the engine is up on a launcher that
    /// reported none.
    pub(crate) fn running_window(&self, launcher: i32) -> i32 {
        if launcher > 0 {
            return launcher;
        }
        self.ready()
            .map(|ready| i32::try_from(ready.max_num_seqs).unwrap_or(i32::MAX))
            .unwrap_or(0)
    }

    /// The model's context length: the launcher's figure when it reported
    /// one (zero means none), else the handshake's `max_model_len` in the
    /// proto's integer, saturating; the launcher's zero before the engine is
    /// up.
    pub(crate) fn context_window<T: ProtoInt>(&self, launcher: T) -> T {
        if launcher != T::default() {
            return launcher;
        }
        self.ready()
            .map(|ready| T::try_from(ready.max_model_len).unwrap_or(T::MAX))
            .unwrap_or(launcher)
    }

    /// The engine version to report: the launcher's, else the handshake's
    /// with the wire's `prefix` stripped, else `unknown`.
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

    /// The data-parallel rank count this servicer serves, the figure
    /// `GetServerInfo` advertises and a zero-filled load report covers: the
    /// connected engines (one per rank: a pin is placed on the engine of its
    /// index and refused past them, the per-rank load names one entry each),
    /// else the launcher's figure before the engines are up, else one. Not
    /// the handshake's `data_parallel_size`: ranks launched independently
    /// each report a size of one, so a four-rank engine read as one rank and
    /// the gateway registered one worker for it.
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

    /// Whether the engine handshake completed.
    pub(crate) fn engine_ready(&self) -> bool {
        self.engine.client.get().is_some()
    }

    /// A sign of life from the engine process while the handshake runs: the
    /// lifecycle owner that launched it reports one each time it polls the
    /// process and finds it alive. Each report resets the handshake's
    /// silence bound; the ceiling still holds. A no-op once the engine is
    /// connected.
    pub(crate) fn note_engine_alive(&self) {
        if !self.engine_ready() {
            self.engine.liveness.touch();
        }
    }

    /// Current lifecycle state of the KV-event relay (`Pending`, `Ready`, or
    /// `Disabled`).
    pub(crate) fn kv_relay_state(&self) -> KvRelayState {
        self.kv_relay
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The active KV-event relay, or `None` when disabled or still pending
    /// handshake discovery.
    pub(crate) fn kv_relay(&self) -> Option<Arc<KvEventRelay>> {
        match self.kv_relay_state() {
            KvRelayState::Ready(relay) => Some(relay),
            KvRelayState::Pending | KvRelayState::Disabled => None,
        }
    }

    /// Record the servicer's load source for the current relay and any relay
    /// installed later after handshake.
    pub(crate) fn set_kv_load_source(&self, source: Arc<dyn LoadSource>) {
        let _ = self.kv_load_source.set(Arc::clone(&source));
        if let Some(relay) = self.kv_relay() {
            relay.set_load_source(source);
        }
    }

    /// Install a handshake-discovered KV-event relay, attach the servicer's
    /// load source, and start subscribing on the current Tokio runtime.
    pub(crate) fn install_kv_relay(&self, relay: Arc<KvEventRelay>) {
        if let Some(source) = self.kv_load_source.get() {
            relay.set_load_source(Arc::clone(source));
        }
        relay.start_at_boot();
        // Drop any replaced relay outside the write guard so its Drop impl
        // never runs while holding the `kv_relay` lock.
        let _replaced = std::mem::replace(
            &mut *self
                .kv_relay
                .write()
                .unwrap_or_else(PoisonError::into_inner),
            KvRelayState::Ready(relay),
        );
    }

    /// Mark KV-event relay discovery complete with no relay installed (events
    /// disabled or declined), transitioning `Pending` to `Disabled` so
    /// subsequent `SubscribeKvEvents` calls return `UNIMPLEMENTED`.
    pub(crate) fn disable_kv_relay(&self) {
        let _replaced = std::mem::replace(
            &mut *self
                .kv_relay
                .write()
                .unwrap_or_else(PoisonError::into_inner),
            KvRelayState::Disabled,
        );
    }

    /// Whether the KV-event relay's subscriptions have reached the engine's
    /// publishers, or there is none to wait for (events off, a relay told to
    /// start lazily, one that gave up). Returns `false` while a `tcp://`
    /// servicer is still `Pending` handshake discovery. The lifecycle owner
    /// holds its planned warm-up until then, so the warm-up's batches start
    /// the relay's history and a gateway that subscribes later gets the
    /// engine's whole life.
    pub(crate) fn kv_relay_subscribed(&self) -> bool {
        match self.kv_relay_state() {
            KvRelayState::Pending => false,
            KvRelayState::Ready(relay) => relay.subscribed(),
            KvRelayState::Disabled => true,
        }
    }

    /// SERVING only once the engine link is up and alive and the lifecycle
    /// owner has not started draining.
    pub(crate) fn is_serving(&self) -> bool {
        self.serving.load(Ordering::Acquire)
            && self
                .engine
                .client
                .get()
                .is_some_and(ZmqEngineClient::is_alive)
    }

    /// Announce SERVING (`true`) or drain (`false`): health flips at once,
    /// new admission closes while in-flight streams keep running until the
    /// stop.
    pub(crate) fn set_serving(&self, serving: bool) {
        self.registry.set_accepting(serving);
        self.serving.store(serving, Ordering::Release);
    }

    /// Hold (`false`) or release (`true`) readiness alone: health flips as
    /// with `set_serving`, admission stays open to the lifecycle owner's own
    /// requests (its planned warm-up before SERVING, `smg-warmup-<nonce>-<n>`
    /// with the configured `warmup_nonce`, else `smg-warmup-<n>`) and to
    /// nothing else, so the warm-up's steps share the engine with no client
    /// request. `set_serving(false)` is the drain switch and closes admission
    /// as well.
    pub(crate) fn set_ready(&self, ready: bool) {
        self.registry.set_warming(!ready);
        self.serving.store(ready, Ordering::Release);
    }

    /// What `HealthCheck` says of the servicer: `healthy` is the wire's own
    /// word for a serving engine (the Python servicers differ on it), the
    /// rest reads the same on every wire.
    pub(crate) fn health_message(&self, healthy: &'static str) -> &'static str {
        if !self.serving.load(Ordering::Acquire) {
            // Admission still open: the lifecycle owner holds readiness for
            // its own requests (the planned warm-up); closed: it drains.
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

    /// The lifecycle state a scrape reports: the drain is read off the
    /// registry (admission closed); a cleared serving flag without a drain
    /// is readiness held back (admitting the warm-up's own requests only),
    /// not a drain.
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

    /// What a metrics scrape reads off the servicer at that moment.
    pub(crate) fn snapshot(&self) -> Snapshot {
        Snapshot {
            active: self.registry.active(),
            state: Some(self.lifecycle_state()),
        }
    }
}

/// A running servicer's server: the gRPC listener on its runtime thread and
/// the `/metrics` listener beside it, with the lifecycle every wire's server
/// type delegates to.
pub(crate) struct Server {
    thread: ServerThread,
    /// The `/metrics` listener, when the configuration asked for one.
    metrics_listener: Option<MetricsListener>,
}

/// How long the shutdown waits for an `ipc://` handshake endpoint file to
/// disappear after the connect task is gone: the socket library unlinks it
/// from a task of this runtime, a few polls away even on a starved host.
/// Half the stop margin at most, so a file that stays leaves the thread the
/// other half to wind down and cannot turn a stop that drained in time into
/// a timeout.
const HANDSHAKE_RELEASE_BOUND: Duration = Duration::from_millis(500);
const _: () = assert!(HANDSHAKE_RELEASE_BOUND.as_millis() * 2 <= STOP_MARGIN.as_millis());

/// The `ipc://` handshake endpoint file this servicer is about to bind, read
/// before the connect is spawned: `None` when the address names no file, and
/// when something is already at the path that the bind sequence leaves there.
/// That file is another process's (the bind fails as in use), and nothing
/// here would release it. A leftover socket the bind sequence sweeps first
/// counts as a free path: the file there at stop is this servicer's.
async fn own_handshake_endpoint(handshake_address: &str) -> Option<String> {
    let path = handshake_address.strip_prefix("ipc://")?;
    (std::fs::metadata(path).is_err() || is_leftover_handshake_socket(handshake_address).await)
        .then(|| path.to_owned())
}

/// Wait until the handshake endpoint file at `path` is gone, or `bound` has
/// passed; a file still there is reported, never an error (the server stops
/// either way).
async fn await_handshake_release(path: &str, bound: Duration) {
    let deadline = tokio::time::Instant::now() + bound;
    while std::fs::metadata(path).is_ok() {
        if tokio::time::Instant::now() >= deadline {
            warn!(
                path,
                "the handshake endpoint file outlived the servicer's stop"
            );
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

impl Server {
    /// Bind `config.bind_address` and serve `routes` (the wire's service) with
    /// the health service beside it, on a dedicated runtime thread named
    /// `thread_name`; returns once the listener is bound. The `/metrics`
    /// listener binds first, when `config.metrics_bind_address` asks for one,
    /// so a scrape during the engine's start answers; the KV-event relay reads
    /// its load records off `state` and follows the publisher from the start.
    /// Once the listener is bound, `connect` gets the inputs of the engine
    /// connect (the endpoints and the engine count off `config`, its two
    /// start-up bounds, its silence bounds and the server's last-error slot)
    /// and the future it returns runs on the server runtime in the background:
    /// the wire's engine connect, which gates health; the shutdown aborts it
    /// after the drain and waits for an `ipc://` handshake endpoint file of
    /// its own to go before the thread ends. The listening line names `engine`
    /// with the bound address as the engines log it (the listener's
    /// `local_addr`, empty when the read fails).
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
                            .map(|state| state.shared().snapshot())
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
        // The files are read before the listener binds: a servicer whose
        // TLS files do not read does not start.
        let tls = config.tls.as_ref().map(TlsListener::load).transpose()?;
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
                // The KV-event relay follows the publisher from the start,
                // before any gateway asks, so its history and live-block
                // record cover the engine's whole life. Move `kv_relay` here so
                // this closure does not pin an extra `Arc` if a wire later
                // replaces the boot relay with handshake-discovered sources.
                if let Some(relay) = kv_relay {
                    relay.start_at_boot();
                }
                // The address as the engines logged it before the start
                // moved here: a failed read leaves it empty rather than ending
                // the server thread (`ServerThread::start` read it once already).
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
                info!(%address, tls = tls.is_some(), "{engine} gRPC servicer listening");
                // Graceful first: stop accepting, let open streams finish. A
                // connected client's idle keepalive connection would hold a
                // purely graceful shutdown forever, so the drain grace bounds
                // it and the server future is dropped (connections closed)
                // after.
                let mut builder = transport::Server::builder()
                    // Router-preprocessed media arrives as multi-megabyte
                    // inline tensors; hyper's server defaults (1 MiB stream
                    // and connection windows, 16 KiB frames) would stall each
                    // such message on window updates. Size the windows and
                    // frames for them (grpc-core's BDP probing gets the
                    // Python servicer there on its own).
                    .initial_stream_window_size(Some(16 * 1024 * 1024))
                    .initial_connection_window_size(Some(64 * 1024 * 1024))
                    .max_frame_size(Some(1024 * 1024));
                let stop_accepting = shutdown.clone().map(|_| ());
                let result = match tls {
                    None => {
                        let graceful = builder
                            .add_routes(routes)
                            .add_service(HealthServer::new(health))
                            .serve_with_incoming_shutdown(
                                TcpListenerStream::new(listener).map(|conn| {
                                    if let Ok(stream) = &conn {
                                        set_nodelay(stream);
                                    }
                                    conn
                                }),
                                stop_accepting,
                            );
                        serve_with_grace(graceful, shutdown).await
                    }
                    // Under TLS every connection passes the peer rules at its
                    // handshake, and every call the method list of its client.
                    // The files are watched until the server ends.
                    Some(tls) => {
                        let _watch = tls.watch();
                        let graceful = builder
                            .layer(CallerLayer)
                            .add_routes(routes)
                            .add_service(HealthServer::new(health))
                            .serve_with_incoming_shutdown(tls.incoming(listener), stop_accepting);
                        // Boxed: the server's future holds the accepted
                        // connections' type inline, and under TLS it is a
                        // large one. It is made once, at the start.
                        Box::pin(serve_with_grace(graceful, shutdown)).await
                    }
                };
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

    /// The bound `ip:port`.
    pub(crate) fn address(&self) -> String {
        self.thread.address().to_string()
    }

    /// The metrics listener's bound `ip:port`; `None` when none was asked for.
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

    /// Drain `shared` and stop: admission closes, every registered
    /// cancellation fires so the streams end (which aborts their engine
    /// requests) before the listener closes, then the server thread gets up
    /// to `timeout` to wind down. The metrics listener goes last, inside what
    /// is left of the budget, so a scrape during the drain still reads the
    /// servicer draining.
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
