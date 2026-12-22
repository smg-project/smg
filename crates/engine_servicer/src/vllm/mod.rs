//! The vLLM gRPC servicer in Rust: serves `vllm.grpc.engine.VllmEngine` and `grpc.health.v1` over a
//! same-host vLLM EngineCore reached through the ZMQ engine client.

mod admin;
mod embed;
mod encoder_cache;
mod engine;
mod generate;
mod info;
mod media;
mod service;
#[cfg(test)]
#[path = "../../tests/unit/vllm/tests.rs"]
mod tests;

use std::{sync::Arc, time::Duration};

use engine::connect_engine;
use engine_zmq_adapter::{
    structured_outputs_backend_from_config, ConstraintKinds, StructuredOutputBackend,
    StructuredOutputsBackendConfig, StructuredOutputsSupport,
};
#[cfg(feature = "test-util")]
pub use in_process::{VllmInProcessHandle, VllmInProcessServicer};
use llm_tokenizer::traits::Tokenizer;
use media::MediaGate;
pub use media::{
    BoxFuture, MediaError, MediaFeatures, MediaProcessor, MediaRefItem, MediaRequest,
    ProcessedMedia, ALL_MODALITIES, PIXEL_MODALITIES,
};
use service::VllmEngineService;
use smg_grpc_client::vllm_proto::vllm_engine_server::VllmEngineServer;
use tonic::service::Routes;

use crate::{
    engine_link::{EngineLink, TokenizerSlot},
    kv_events::{record_with_queue, EndpointLocality, RankLoads, Sample},
    metrics::{Identity, ServicerMetrics},
    servicer::{self, Shared, WireState},
    ServicerConfig, ServicerError,
};

pub(crate) const SERVICE_NAME: &str = "vllm.grpc.engine.VllmEngine";
pub(crate) const SERVER_TYPE: &str = "vllm-grpc";
const WIRE: &str = "vllm";
const HEALTHY: &str = "Health";

/// What `GetModelInfo` reports.
#[derive(Debug, Clone, Default)]
pub struct VllmModelInfo {
    pub model_path: String,
    pub served_model_name: String,
    pub tokenizer_path: String,
    pub is_generation: bool,
    pub max_context_length: u32,
    pub vocab_size: u32,
    pub supports_vision: bool,
    pub model_type: String,
    pub architectures: Vec<String>,
    /// EOS ids in config order (`config.json` first): the first is the
    /// primary id EngineCore stops on, the rest join the stop set.
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: i32,
    pub bos_token_id: i32,
    pub default_sampling_params_json: String,
    pub data_parallel_size: i32,
    pub data_parallel_size_local: Option<u32>,
    pub pairing_protocol: String,
    pub kv_connector: String,
    pub kv_role: String,
    pub kv_engine_id: String,
    /// Trailing prompt tokens a PD decode side still computes after its KV pull; 0 when unknown,
    /// and then a handoff claim loosens no prompt bound.
    pub pd_local_tail: u32,
    pub runs_mooncake: bool,
    pub supports_ec_transfer: bool,
    pub ec_connector: String,
    pub ec_role: String,
    pub ec_zmq_addrs: Vec<String>,
    pub kv_cache_dtype: String,
    pub attention_backend: String,
    pub model_dtype: String,
    pub block_size: i32,
    pub structured_outputs_backend: String,
    /// An empty endpoint means KV events are not enabled and `SubscribeKvEvents` is UNIMPLEMENTED.
    pub kv_events_endpoint: String,
    pub kv_events_replay_endpoint: String,
    pub kv_events_topic: String,
    pub shm_namespace_id: String,
    pub pooler_use_activation: Option<bool>,
    pub pooler_dimensions: Option<u32>,
    pub mm_device_do_normalize: bool,
    pub mm_item_limits: String,
    pub mm_encoder_budget: i32,
    pub max_num_seqs: i32,
    /// The engine's reasoning parser (`--reasoning-parser`, "glm45", ...),
    /// advertised as the `engine_reasoning_parser` label; empty when it runs
    /// none.
    pub engine_reasoning_parser: String,
    /// Where the engine starts a request's grammar on a thinking prompt, as
    /// the launcher read it off the structured-outputs config and the Router
    /// shapes a forced tool call's grammar by (`constrained_decoding_start`
    /// label): `after_reasoning` when the engine waits for its reasoning
    /// parser to see the thought's end, `first_token` when the grammar runs
    /// from the first generated token; empty when the config does not say.
    pub constrained_decoding_start: String,
    pub structural_tag_vocabulary: String,
    pub log_stats: Option<bool>,
}

pub(super) fn structured_outputs_support(model: &VllmModelInfo) -> StructuredOutputsSupport {
    use StructuredOutputBackend::{LmFormatEnforcer, Outlines};

    let backend = structured_outputs_backend_from_config(&model.structured_outputs_backend);
    match backend {
        StructuredOutputsBackendConfig::Pinned(pinned @ (Outlines | LmFormatEnforcer)) => {
            StructuredOutputsSupport::new(
                backend,
                ConstraintKinds {
                    json_schema: true,
                    json_object: pinned == LmFormatEnforcer,
                    regex: true,
                    ebnf: false,
                    choice: true,
                    structural_tag: false,
                },
            )
        }
        _ => backend.into(),
    }
}

/// A value that is not a count fails the connection: a negative one starts a 0.35 engine but makes
/// it refuse every request.
pub(super) fn max_stop_token_ids(
    capped: bool,
    value: Option<&str>,
) -> Result<Option<usize>, String> {
    let (true, Some(value)) = (capped, value) else {
        return Ok(None);
    };
    match value.trim().replace('_', "").parse() {
        Ok(max) => Ok(Some(max)),
        Err(_) => Err(format!(
            "VLLM_MAX_STOP_TOKEN_IDS={value:?} is not a count of stop token ids"
        )),
    }
}

/// `None` means every rank; where the launcher counted none, a rank across hosts is not presumed to
/// be one of them.
pub(super) fn ranks_launched_here(
    locality: EndpointLocality,
    data_parallel_size_local: Option<u32>,
) -> Option<u32> {
    data_parallel_size_local.or_else(|| (locality == EndpointLocality::CrossHostTcp).then_some(0))
}

/// How to bind, where the engine dials in, and what to advertise.
#[derive(Clone)]
pub struct VllmServicerConfig {
    pub servicer: ServicerConfig,
    pub model: VllmModelInfo,
    pub parallel_config: std::collections::BTreeMap<String, engine_zmq_client::codec::OpaqueValue>,
    pub media_processor: Option<Arc<dyn MediaProcessor>>,
}

impl std::fmt::Debug for VllmServicerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VllmServicerConfig")
            .field("servicer", &self.servicer)
            .field("model", &self.model)
            .field("parallel_config", &self.parallel_config)
            .field(
                "media_processor",
                &self
                    .media_processor
                    .as_ref()
                    .map(|processor| processor.name()),
            )
            .finish()
    }
}

impl RankLoads for State {
    fn rank_load_with_status(
        &self,
        dp_rank: Option<i32>,
    ) -> Option<(smg_grpc_client::common_proto::EngineLoad, Sample)> {
        let (load, reported) = info::rank_load_with_status(self, dp_rank)?;
        Some((
            record_with_queue(&load, load.num_waiting_uncached_tokens, reported),
            reported,
        ))
    }

    fn engine_link(&self) -> &EngineLink {
        &self.shared.engine
    }

    fn rank_count(&self) -> usize {
        self.shared.rank_count(self.model.data_parallel_size)
    }
}

pub(super) struct State {
    pub(super) model: VllmModelInfo,
    pub(super) shared: Shared,
    pub(super) tokenizer: TokenizerSlot,
    pub(super) media: Option<MediaGate>,
}

impl WireState for State {
    fn shared(&self) -> &Shared {
        &self.shared
    }
}

impl State {
    pub(super) fn tokenizer(&self) -> Option<&Arc<dyn Tokenizer>> {
        self.tokenizer.get().and_then(Option::as_ref)
    }

    pub(super) fn active_requests(&self) -> u32 {
        self.shared.registry.len()
    }
}

/// A running Rust vLLM servicer.
pub struct VllmServicerServer {
    server: servicer::Server,
    state: Arc<State>,
}

impl VllmServicerServer {
    /// Validate, bind, and serve on a dedicated runtime thread.
    pub fn start(config: VllmServicerConfig) -> Result<Self, ServicerError> {
        Self::start_inner(config, None)
    }

    /// [`Self::start`] with a tokenizer the caller already loaded, used instead of loading one from
    /// `tokenizer_dir`.
    pub fn start_with_tokenizer(
        config: VllmServicerConfig,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Result<Self, ServicerError> {
        Self::start_inner(config, Some(tokenizer))
    }

    fn build_parts(
        config: VllmServicerConfig,
        tokenizer: Option<Arc<dyn Tokenizer>>,
    ) -> Result<(Arc<State>, Routes, ServicerConfig), ServicerError> {
        config.servicer.validate()?;
        if config.model.model_path.trim().is_empty() {
            return Err(ServicerError::InvalidConfig(
                "model_path must not be empty".to_string(),
            ));
        }
        // Over `tcp://` (multi-node DP), remote ranks' publisher addresses are unknown until
        // handshake, so the relay is installed in `engine::connect_engine` instead.
        let kv_relay = crate::kv_events::boot_relay_state(
            &config.servicer.ipc_base_url,
            &config.model.kv_events_endpoint,
            Some(&config.model.kv_events_replay_endpoint),
            &config.model.kv_events_topic,
            u32::try_from(config.model.data_parallel_size).unwrap_or(1),
        );
        let metrics = ServicerMetrics::new(
            &Identity {
                model: config.model.served_model_name.clone(),
                wire: WIRE,
                ranks: config.servicer.engine_count,
                max_model_len: config.model.max_context_length,
                matches_string_stops: true,
                processes_media: true,
                // `--disable-log-stats` sends no scheduler stats: no family that would read zero.
                reports_cache_hits: config.model.log_stats != Some(false),
            },
            config.servicer.metrics_bind_address.is_some(),
        )?;
        let state = Arc::new(State {
            model: config.model,
            shared: Shared::new(
                kv_relay,
                metrics,
                config.servicer.tokenizer_dir.clone(),
                config.servicer.warmup_nonce.clone(),
            ),
            tokenizer: TokenizerSlot::new(),
            media: config.media_processor.map(MediaGate::new),
        });
        if let Some(tokenizer) = tokenizer {
            let _ = state.tokenizer.set(Some(tokenizer));
        }
        let routes = Routes::new(
            VllmEngineServer::new(VllmEngineService {
                state: Arc::clone(&state),
            })
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX),
        );
        Ok((state, routes, config.servicer))
    }

    fn start_inner(
        mut config: VllmServicerConfig,
        tokenizer: Option<Arc<dyn Tokenizer>>,
    ) -> Result<Self, ServicerError> {
        let parallel_config = std::mem::take(&mut config.parallel_config);
        let (state, routes, servicer) = Self::build_parts(config, tokenizer)?;
        let connect_state = Arc::clone(&state);
        let stats_state = Arc::clone(&state);
        let server = servicer::Server::start(
            "smg-vllm-servicer",
            servicer,
            SERVICE_NAME,
            "vLLM",
            &state,
            routes,
            move |mut inputs| {
                inputs.parallel_config = parallel_config;
                #[expect(
                    clippy::disallowed_methods,
                    reason = "the stats log is fire-and-forget; the runtime drop ends it"
                )]
                let _stats = tokio::spawn(info::log_engine_stats(stats_state));
                connect_engine(connect_state, inputs)
            },
        )?;
        Ok(Self { server, state })
    }

    /// The bound `ip:port`.
    pub fn address(&self) -> String {
        self.server.address()
    }

    /// The metrics listener's bound `ip:port`; `None` when none was asked for.
    pub fn metrics_address(&self) -> Option<String> {
        self.server.metrics_address()
    }

    pub fn running(&self) -> bool {
        self.server.running()
    }

    /// Whether the engine handshake completed.
    pub fn engine_ready(&self) -> bool {
        self.state.shared.engine_ready()
    }

    /// Report a sign of life from the engine process while the handshake runs: the lifecycle owner
    /// that launched it calls this each time it polls the process and finds it alive.
    pub fn note_engine_alive(&self) {
        self.state.shared.note_engine_alive();
    }

    pub fn last_error(&self) -> Result<Option<String>, ServicerError> {
        self.server.last_error()
    }

    /// Announce SERVING (`true`) or drain (`false`): health flips at once, new admission closes
    /// while in-flight streams keep running until `stop`.
    pub fn set_serving(&self, serving: bool) {
        self.state.shared.set_serving(serving);
    }

    /// Admission stays open to the lifecycle owner's own warm-up requests
    /// (`smg-warmup-<nonce>-<n>`, else `smg-warmup-<n>`) and nothing else; `set_serving(false)`
    /// closes admission.
    pub fn set_ready(&self, ready: bool) {
        self.state.shared.set_ready(ready);
    }

    /// Also true when there is none to wait for (events off, a relay told to start lazily, one that
    /// gave up).
    pub fn kv_relay_subscribed(&self) -> bool {
        self.state.shared.kv_relay_subscribed()
    }

    /// Admitted requests still preprocessing, streaming, or unwinding an abort.
    pub fn active_requests(&self) -> usize {
        self.state.shared.registry.active()
    }

    /// Signal shutdown and wait up to `timeout` for the server thread; in-flight streams are
    /// cancelled with it (which aborts their engine requests).
    pub fn stop(&self, timeout: Duration) -> Result<(), ServicerError> {
        self.server.stop(&self.state.shared, timeout)
    }
}

#[cfg(feature = "test-util")]
mod in_process {
    use std::{
        io,
        pin::Pin,
        sync::{Mutex, PoisonError, Weak},
        task::{Context, Poll},
    };

    use futures::{Future, FutureExt, Stream, StreamExt};
    use tokio::{
        io::{AsyncRead, AsyncWrite, ReadBuf},
        runtime::Handle,
        sync::{mpsc, watch},
        time::{timeout, Instant},
    };
    use tonic::transport::server::Connected;
    use tonic_health::pb::health_server::HealthServer;

    use super::*;
    use crate::kv_events::KvEventRelay;

    type RuntimeSlot = Arc<Mutex<Option<Handle>>>;
    type CancelFut = Pin<Box<dyn Future<Output = ()> + Send>>;
    type IoRes<T> = Poll<io::Result<T>>;

    #[expect(dead_code, reason = "tuple field 2 is a connection drop guard")]
    struct CancelIo<IO>(IO, Option<CancelFut>, mpsc::UnboundedSender<()>);

    impl<IO: Unpin> CancelIo<IO> {
        fn poll_or_cancel<T>(
            &mut self,
            cx: &mut Context<'_>,
            f: impl FnOnce(Pin<&mut IO>, &mut Context<'_>) -> IoRes<T>,
        ) -> IoRes<T> {
            if let Some(c) = &mut self.1 {
                if c.as_mut().poll(cx).is_pending() {
                    return f(Pin::new(&mut self.0), cx);
                }
                self.1 = None;
            }
            Poll::Ready(Err(io::ErrorKind::BrokenPipe.into()))
        }
    }

    impl<IO: Connected> Connected for CancelIo<IO> {
        type ConnectInfo = IO::ConnectInfo;
        fn connect_info(&self) -> Self::ConnectInfo {
            self.0.connect_info()
        }
    }

    impl<IO: AsyncRead + Unpin> AsyncRead for CancelIo<IO> {
        fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, b: &mut ReadBuf<'_>) -> IoRes<()> {
            self.get_mut()
                .poll_or_cancel(cx, |io, cx| io.poll_read(cx, b))
        }
    }

    impl<IO: AsyncWrite + Unpin> AsyncWrite for CancelIo<IO> {
        fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, b: &[u8]) -> IoRes<usize> {
            self.poll_or_cancel(cx, |inner, cx| inner.poll_write(cx, b))
        }

        fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> IoRes<()> {
            self.poll_or_cancel(cx, |inner, cx| inner.poll_flush(cx))
        }

        fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> IoRes<()> {
            self.poll_or_cancel(cx, |inner, cx| inner.poll_shutdown(cx))
        }
    }

    /// Cloneable weak handle to a `VllmInProcessServicer`'s state; calls become no-ops after shutdown.
    #[derive(Clone)]
    pub struct VllmInProcessHandle(Weak<State>, RuntimeSlot);

    impl VllmInProcessHandle {
        /// Return whether the engine ZMQ handshake has completed.
        pub fn engine_ready(&self) -> bool {
            self.0.upgrade().is_some_and(|s| s.shared.engine_ready())
        }

        /// Return the engine connection error if handshake or configuration failed, or `None` otherwise.
        pub fn last_error(&self) -> Option<String> {
            self.0.upgrade().and_then(|s| s.shared.engine.error())
        }

        /// Toggle serving status and request admission, draining when `false`.
        pub fn set_serving(&self, serving: bool) {
            if let Some(s) = self.0.upgrade() {
                s.shared.set_serving(serving);
            }
        }

        /// Hold readiness for warm-up-only admission (`false`) or admit all requests (`true`).
        pub fn set_ready(&self, ready: bool) {
            if let Some(s) = self.0.upgrade() {
                s.shared.set_ready(ready);
            }
        }

        /// Return the currently installed KV-event relay, or `None` if pending, disabled, or stopped.
        pub fn kv_relay(&self) -> Option<Arc<KvEventRelay>> {
            self.0.upgrade().and_then(|s| s.shared.kv_relay())
        }

        /// Install an unbound KV-event relay, returning any replaced relay; defers `start_at_boot`
        /// until serving begins and rejects a relay whose load source is already set.
        pub fn install_kv_relay(
            &self,
            relay: Arc<KvEventRelay>,
        ) -> Result<Option<Arc<KvEventRelay>>, ServicerError> {
            self.0.upgrade().map_or(Ok(None), |s| {
                let (rt, prev) = {
                    let g = self.1.lock().unwrap_or_else(PoisonError::into_inner);
                    let _enter = g.as_ref().map(Handle::enter);
                    (g.clone(), s.shared.store_kv_relay(Arc::clone(&relay))?)
                };
                if let Some(rt) = rt {
                    let _enter = rt.enter();
                    relay.start_at_boot();
                }
                Ok(prev)
            })
        }
    }

    /// Single-use in-process vLLM gRPC servicer driven on the caller's Tokio runtime.
    pub struct VllmInProcessServicer {
        state: Arc<State>,
        runtime: RuntimeSlot,
        routes: Routes,
        inputs: crate::engine_link::ConnectInputs,
    }

    impl VllmInProcessServicer {
        /// Build an in-process servicer from `config` and an optional tokenizer; `metrics_bind_address`
        /// is ignored.
        pub fn new(
            mut config: VllmServicerConfig,
            tokenizer: Option<Arc<dyn Tokenizer>>,
        ) -> Result<Self, ServicerError> {
            config.servicer.metrics_bind_address = None;
            let parallel_config = std::mem::take(&mut config.parallel_config);
            let (state, routes, cfg) = VllmServicerServer::build_parts(config, tokenizer)?;
            let weak = Arc::downgrade(&state);
            let source = Arc::new(crate::kv_events::LoadFromState(weak.clone()));
            state.shared.set_kv_load_source(source);
            let probe = Arc::new(move || weak.upgrade().is_some_and(|s| s.shared.is_serving()));
            let health = crate::health::HealthReporter::new(&["", SERVICE_NAME], probe);
            Ok(Self {
                state,
                runtime: Default::default(),
                routes: routes.add_service(HealthServer::new(health)),
                inputs: crate::engine_link::ConnectInputs {
                    silence: cfg.silence_bounds(),
                    ipc_base_url: cfg.ipc_base_url,
                    handshake_address: cfg.handshake_address,
                    engine_count: cfg.engine_count,
                    parallel_config,
                    startup_timeout: cfg.engine_startup_timeout,
                    startup_ceiling: cfg.engine_startup_ceiling,
                    last_error: Default::default(),
                },
            })
        }

        /// Return a cloneable weak handle for inspecting or toggling servicer state.
        pub fn handle(&self) -> VllmInProcessHandle {
            VllmInProcessHandle(Arc::downgrade(&self.state), Arc::clone(&self.runtime))
        }

        /// Consume the servicer and return its gRPC routes alone, without starting engine connect,
        /// relay boot, or stats logging.
        pub fn into_routes(self) -> Routes {
            self.routes
        }

        /// Wrap a `TcpListener` as a tonic incoming stream with `TCP_NODELAY` enabled on accepted
        /// connections.
        pub fn tcp_incoming(
            listener: tokio::net::TcpListener,
        ) -> impl Stream<Item = io::Result<tokio::net::TcpStream>> + Send + 'static {
            servicer::tcp_incoming(listener)
        }

        /// Serve gRPC routes, engine connect, and stats logging on `incoming` until `shutdown`
        /// resolves to the drain grace, force-closing open streams, media tasks, and IPC sockets.
        pub async fn serve_with_incoming_shutdown<I, IO, IE, F>(
            self,
            incoming: I,
            shutdown: F,
        ) -> Result<(), ServicerError>
        where
            I: Stream<Item = Result<IO, IE>> + Send + 'static,
            IO: AsyncRead + AsyncWrite + Connected + Unpin + Send + 'static,
            IE: Into<Box<dyn std::error::Error + Send + Sync>>,
            F: Future<Output = Duration> + Send + 'static,
        {
            let weak = Arc::downgrade(&self.state);
            let media_tasks = self.state.media.as_ref().map(MediaGate::tasks_watch);
            let (cancel_tx, cancel_rx) = watch::channel(());
            let (conn_tx, mut conn_rx) = mpsc::unbounded_channel();
            let boot_relay = {
                let mut rt = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
                *rt = Some(Handle::current());
                self.state.shared.kv_relay()
            };
            if let Some(relay) = boot_relay {
                relay.start_at_boot();
            }
            let mut ipc = Vec::new();
            ipc.extend(servicer::own_handshake_endpoint(&self.inputs.handshake_address).await);
            if let Some(b) = self.inputs.ipc_base_url.strip_prefix("ipc://") {
                for s in ["-in.sock", "-out.sock"] {
                    ipc.extend(servicer::own_handshake_endpoint(&format!("ipc://{b}{s}")).await);
                }
            }
            let drain = Arc::clone(&self.state);
            let shutdown: crate::Shutdown = shutdown
                .map(move |grace| {
                    drain.shared.set_serving(false);
                    if let Err(error) = drain.shared.registry.cancel_all() {
                        tracing::warn!(%error, "could not cancel active in-process requests");
                    }
                    grace
                })
                .boxed()
                .shared();
            let incoming = incoming.map(move |conn| {
                let (mut rx, live) = (cancel_rx.clone(), conn_tx.clone());
                let cancel = Some(Box::pin(async move { _ = rx.changed().await }) as CancelFut);
                conn.map(move |io| CancelIo(io, cancel, live))
            });
            let graceful = servicer::grpc_server_builder()
                .add_routes(self.routes)
                .serve_with_incoming_shutdown(incoming, shutdown.clone().map(|_| ()));
            let result = tokio::select! {
                r = servicer::serve_with_grace(graceful, shutdown) => r,
                () = async {
                    connect_engine(Arc::clone(&self.state), self.inputs).await;
                    std::future::pending::<()>().await;
                } => Ok(()),
                () = info::log_engine_stats(Arc::clone(&self.state)) => Ok(()),
            };
            drop(cancel_tx);
            *self.runtime.lock().unwrap_or_else(PoisonError::into_inner) = None;
            if let Some(m) = &self.state.media {
                m.cancel();
            }
            let signal = self.state.shared.engine.load_signal.clone();
            self.state.shared.disable_kv_relay();
            drop(self.state);
            // Drain force-closed connection tasks so `State` (and `EngineLink`'s ZMQ client) drops.
            while conn_rx.recv().await.is_some() {}
            let (mut media_timed_out, bound) = (false, servicer::HANDSHAKE_RELEASE_BOUND);
            let _ = timeout(bound, async {
                while let (v, true) = (signal.version(), weak.upgrade().is_some()) {
                    signal.changed(v).await;
                }
            })
            .await;
            if let Some(mut watch) = media_tasks {
                media_timed_out = timeout(bound, watch.wait_idle()).await.is_err();
            }
            if weak.upgrade().is_some() {
                tracing::warn!("in-process servicer state outlived shutdown");
            }
            let deadline = Instant::now() + bound;
            for path in &ipc {
                let rem = deadline.saturating_duration_since(Instant::now());
                servicer::await_handshake_release(path, rem).await;
            }
            result.map_err(ServicerError::Startup)?;
            (!media_timed_out)
                .then_some(())
                .ok_or(ServicerError::StopTimeout)
        }
    }
}
