//! What every servicer shares whatever its wire: the state handlers and the lifecycle owner read,
//! and the running server.

use std::{
    future::{poll_fn, ready, Future, Ready},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock, PoisonError, RwLock,
    },
    time::{Duration, Instant, SystemTime},
};

use axum::{body::Body as AxumBody, extract::Request as HttpRequest, response::IntoResponse};
use bytes::BufMut;
use engine_zmq_adapter::{is_leftover_handshake_socket, ZmqEngineClient};
use engine_zmq_client::protocol::handshake::EngineCoreReadyResponse;
use futures::FutureExt;
use prost::{encoding, Message};
use smg_grpc_client::{codec::FrameDecoder, common_proto as common};
use tokio::net::{TcpListener, TcpStream};
use tokio_stream::{wrappers::TcpListenerStream, Stream, StreamExt};
use tonic::{
    body::Body,
    codec::{Codec, EncodeBuf, Encoder},
    codegen::Service,
    server::{Grpc, ServerStreamingService},
    service::Routes,
    transport, Request, Status,
};
use tonic_health::pb::health_server::HealthServer;
use tracing::{info, warn};

use crate::{
    engine_link::{ConnectInputs, EngineLink},
    health::HealthReporter,
    kv_events::{KvEventRelay, LoadFromState, LoadSource, RankLoads, WireKvEventBatch},
    kv_history::tail_len,
    load_tracker::LoadTracker,
    metrics::{MetricsListener, ServicerMetrics, ServicerState, Snapshot},
    realtime::{RealtimeAccounting, RealtimeAccountingSnapshot},
    requests::RequestRegistry,
    BoxStream, ServerThread, ServicerConfig, ServicerError, Shutdown, STOP_MARGIN,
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

    /// Optional `(service_name, disabled_message)` override for `SubscribeKvEvents`.
    fn kv_events_override(&self) -> (Option<&'static str>, Option<&str>) {
        (None, None)
    }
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
    realtime: OnceLock<RealtimeAccounting>,
}

impl Shared {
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
            realtime: OnceLock::new(),
        }
    }

    pub(crate) fn set_realtime(&self, accounting: RealtimeAccounting) {
        let _ = self.realtime.set(accounting);
    }

    pub(crate) fn realtime_load(&self) -> Option<RealtimeAccountingSnapshot> {
        self.realtime.get().map(RealtimeAccounting::snapshot)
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

    pub(crate) fn set_kv_load_source(&self, source: Arc<dyn LoadSource>) {
        let _ = self.kv_load_source.set(Arc::clone(&source));
        if let Some(relay) = self.kv_relay() {
            relay.bind_load_source(source);
        }
    }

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
        match replaced {
            KvRelayState::Ready(prev) => Some(prev).inspect(|p| p.revoke_load_source()),
            KvRelayState::Pending | KvRelayState::Disabled => None,
        }
    }

    pub(crate) fn store_kv_relay(
        &self,
        relay: Arc<KvEventRelay>,
    ) -> Result<Option<Arc<KvEventRelay>>, ServicerError> {
        if let Some(source) = self.kv_load_source.get() {
            if !relay.bind_load_source(Arc::clone(source)) {
                let msg = "KV event relay already has a load source".to_string();
                return Err(ServicerError::InvalidConfig(msg));
            }
        }
        Ok(self.replace_kv_relay(KvRelayState::Ready(relay)))
    }

    pub(crate) fn install_kv_relay(&self, relay: Arc<KvEventRelay>) {
        if self.store_kv_relay(Arc::clone(&relay)).is_ok() {
            relay.start_at_boot();
        }
    }

    pub(crate) fn disable_kv_relay(&self) {
        let _replaced = self.replace_kv_relay(KvRelayState::Disabled);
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
            realtime: self.realtime_load(),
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

    pub(crate) fn take_step_metrics(&self) {
        if let Some(client) = self.engine.client.get() {
            for (engine_index, delta, durations) in client.take_step_metrics() {
                self.metrics.step_metrics(engine_index, &delta, &durations);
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
const HANDSHAKE_RELEASE_BOUND: Duration = Duration::from_millis(500);
const _: () = assert!(HANDSHAKE_RELEASE_BOUND.as_millis() * 2 <= STOP_MARGIN.as_millis());

/// `None` when the address names no file, or when another process's file already sits at the path.
async fn own_handshake_endpoint(handshake_address: &str) -> Option<String> {
    let path = handshake_address.strip_prefix("ipc://")?;
    (std::fs::metadata(path).is_err() || is_leftover_handshake_socket(handshake_address).await)
        .then(|| path.to_owned())
}

async fn await_handshake_release(path: &str, bound: Duration) -> bool {
    await_release_while(path, bound, || std::fs::metadata(path).is_ok()).await
}

pub(crate) async fn await_release_while(
    path: &str,
    bound: Duration,
    held: impl Fn() -> bool,
) -> bool {
    let (started, grace) = (Instant::now(), Duration::from_millis(20));
    let deadline = tokio::time::Instant::now() + bound;
    while held() {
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
                                shared.take_step_metrics();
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
        let routes = mount_subscribe_kv_events(routes, service_name, Arc::clone(state), engine);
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

struct KvEventCodec;

impl Codec for KvEventCodec {
    type Encode = WireKvEventBatch;
    type Decode = common::SubscribeKvEventsRequest;
    type Encoder = KvEventEncoder;
    type Decoder = FrameDecoder<common::SubscribeKvEventsRequest>;

    fn encoder(&mut self) -> Self::Encoder {
        KvEventEncoder
    }

    fn decoder(&mut self) -> Self::Decoder {
        Default::default()
    }
}

/// Encode `item` into `buf` after a single exact `reserve`.
pub(crate) fn write_wire_batch<B: BufMut>(
    item: WireKvEventBatch,
    buf: &mut B,
    reserve: impl FnOnce(&mut B, usize),
) {
    match item {
        WireKvEventBatch::PreEncoded {
            prefix,
            load,
            publisher_incarnation: inc,
            replayed,
        } => {
            let (load_len, tail) = tail_len(load.as_ref(), inc, replayed);
            reserve(buf, prefix.len() + tail);
            buf.put_slice(&prefix);
            if let (Some(record), Some(len)) = (load, load_len) {
                encoding::encode_key(8, encoding::WireType::LengthDelimited, buf);
                encoding::encode_varint(len as u64, buf);
                record.encode_raw(buf);
            }
            if inc != 0 {
                encoding::encode_key(9, encoding::WireType::Varint, buf);
                encoding::encode_varint(inc, buf);
            }
            if replayed {
                encoding::encode_key(10, encoding::WireType::Varint, buf);
                encoding::encode_varint(1, buf);
            }
        }
        WireKvEventBatch::Batch(batch) => {
            reserve(buf, batch.encoded_len());
            batch.encode_raw(buf);
        }
    }
}

pub(crate) struct KvEventEncoder;

impl Encoder for KvEventEncoder {
    type Item = WireKvEventBatch;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, buf: &mut EncodeBuf<'_>) -> Result<(), Status> {
        write_wire_batch(item, buf, EncodeBuf::reserve);
        Ok(())
    }
}

struct SubscribeKvEventsMethod<S>(Arc<S>, &'static str);

impl<S: WireState + RankLoads> ServerStreamingService<common::SubscribeKvEventsRequest>
    for SubscribeKvEventsMethod<S>
{
    type Response = WireKvEventBatch;
    type ResponseStream = BoxStream<WireKvEventBatch>;
    type Future = Ready<Result<tonic::Response<Self::ResponseStream>, Status>>;

    fn call(&mut self, req: Request<common::SubscribeKvEventsRequest>) -> Self::Future {
        let sh = self.0.shared();
        ready(sh.serving_engine().and_then(|_| match sh.kv_relay_state() {
            KvRelayState::Ready(r) => r.subscribe_wire(req.into_inner()).map(tonic::Response::new),
            KvRelayState::Pending => Err(Status::unavailable(
                "engine is still connecting; KV-event publishers are not yet known",
            )),
            KvRelayState::Disabled => Err(Status::unimplemented(
                self.0.kv_events_override().1.unwrap_or(match self.1 {
                    "vLLM" => crate::kv_events::VLLM_DISABLED_MESSAGE,
                    "SGLang" => crate::kv_events::SGLANG_DISABLED_MESSAGE,
                    "TensorRT-LLM" => crate::kv_events::TRTLLM_DISABLED_MESSAGE,
                    _ => crate::kv_events::TOKENSPEED_DISABLED_MESSAGE,
                }),
            )),
        }))
    }
}

fn has_compressed_encoding(headers: &axum::http::HeaderMap) -> bool {
    headers
        .get_all("grpc-encoding")
        .iter()
        .any(|value| value.as_bytes() != b"identity")
}

fn extend_subscribe_buf(buf: &mut Vec<u8>, chunk: &[u8], frame_len: Option<usize>) {
    let needed = buf.len().saturating_add(chunk.len());
    if needed > buf.capacity() {
        let cap = frame_len.map_or(needed, |n| n.min(needed.saturating_mul(8)).max(needed));
        buf.reserve_exact(cap - buf.len());
    }
    buf.extend_from_slice(chunk);
}

async fn handle_subscribe_kv_events<S: WireState + RankLoads>(
    state: Arc<S>,
    mut fallback: axum::Router,
    engine: &'static str,
    req: HttpRequest,
) -> axum::response::Response {
    let (parts, body) = req.into_parts();
    let (mut buf, mut stream) = (Vec::new(), body.into_data_stream());
    let (mut decoded, mut small) = (None, None);
    let err = loop {
        if has_compressed_encoding(&parts.headers) || buf.first().is_some_and(|&c| c != 0) {
            break None;
        }
        let frame_len = if let Some((b, _)) = buf.get(1..).and_then(|r| r.split_first_chunk::<4>())
        {
            let Some(n) = 5usize.checked_add(u32::from_be_bytes(*b) as usize) else {
                break None;
            };
            if buf.len() >= n {
                if let Ok(req) = common::SubscribeKvEventsRequest::decode(&buf[5..n]) {
                    buf.drain(..n);
                    let mut s = bytes::BytesMut::from(&[0u8; 5][..]);
                    req.encode_raw(&mut s);
                    s[1..5].copy_from_slice(&(req.encoded_len() as u32).to_be_bytes());
                    (decoded, small) = (Some(req), Some(Ok(s.freeze())));
                }
                break None;
            }
            Some(n)
        } else {
            None
        };
        match stream.next().await {
            Some(Ok(c)) => extend_subscribe_buf(&mut buf, &c, frame_len),
            other => break other.and_then(Result::err),
        }
    };
    let tail = (!buf.is_empty()).then(|| Ok(bytes::Bytes::from(buf)));
    let replay =
        futures::stream::iter([small, tail, err.map(Err)].into_iter().flatten()).chain(stream);
    let req = HttpRequest::from_parts(parts, AxumBody::from_stream(replay));
    if decoded.is_some_and(|r| !r.loads_only) {
        return Grpc::new(KvEventCodec)
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX)
            .server_streaming(SubscribeKvEventsMethod(state, engine), req.map(Body::new))
            .await
            .into_response();
    }
    let Ok(()) = poll_fn(|cx| Service::<HttpRequest>::poll_ready(&mut fallback, cx)).await;
    fallback.call(req).await.unwrap_or_else(|e| match e {})
}

/// Mount `/{service_name}/SubscribeKvEvents` with [`KvEventCodec`] to share pre-encoded batches,
/// forwarding `loads_only`, compressed, and malformed requests straight to `routes`.
pub(crate) fn mount_subscribe_kv_events<S: WireState + RankLoads>(
    routes: Routes,
    service_name: &str,
    state: Arc<S>,
    engine: &'static str,
) -> Routes {
    let fallback = routes.clone().into_axum_router();
    let svc = state.kv_events_override().0.unwrap_or(service_name);
    Routes::from(routes.into_axum_router().route(
        &format!("/{svc}/SubscribeKvEvents"),
        axum::routing::any(move |req| {
            handle_subscribe_kv_events(Arc::clone(&state), fallback.clone(), engine, req)
        }),
    ))
}

#[cfg(test)]
#[path = "../tests/unit/servicer/tests.rs"]
mod tests;
