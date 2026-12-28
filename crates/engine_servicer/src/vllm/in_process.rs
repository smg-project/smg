use std::{
    future::Future,
    io,
    pin::Pin,
    sync::{Arc, Mutex, PoisonError, Weak},
    task::{Context, Poll},
    time::Duration,
};

use futures::{FutureExt, Stream, StreamExt};
use llm_tokenizer::traits::Tokenizer;
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    runtime::Handle,
    sync::{mpsc, oneshot, watch},
    task::JoinHandle,
    time::{timeout, Instant},
};
use tonic::{service::Routes, transport::server::Connected};
use tonic_health::pb::health_server::HealthServer;

use super::{
    engine::connect_engine, info, State, VllmServicerConfig, VllmServicerServer, SERVICE_NAME,
};
use crate::{
    engine_link::ConnectInputs,
    kv_events::{KvEventRelay, LoadFromState},
    record_error, servicer, ServicerError, SharedError,
};

#[derive(Default)]
enum RuntimeState {
    #[default]
    Idle,
    Serving(Handle),
    Stopped,
}

type RuntimeSlot = Arc<Mutex<RuntimeState>>;
type CancelFut = Pin<Box<dyn Future<Output = ()> + Send>>;
type IoRes<T> = Poll<io::Result<T>>;

struct CancelIo<IO>(
    IO,
    Option<CancelFut>,
    #[expect(dead_code, reason = "drop guard")] mpsc::UnboundedSender<()>,
);

impl<IO: Unpin> CancelIo<IO> {
    fn poll_or_cancel<T>(
        &mut self,
        cx: &mut Context<'_>,
        f: impl FnOnce(Pin<&mut IO>, &mut Context<'_>) -> IoRes<T>,
    ) -> IoRes<T> {
        if let Some(cancel) = &mut self.1 {
            if cancel.as_mut().poll(cx).is_pending() {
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
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> IoRes<()> {
        self.poll_or_cancel(cx, |inner, cx| inner.poll_read(cx, buf))
    }
}

impl<IO: AsyncWrite + Unpin> AsyncWrite for CancelIo<IO> {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> IoRes<usize> {
        self.poll_or_cancel(cx, |inner, cx| inner.poll_write(cx, buf))
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> IoRes<()> {
        self.poll_or_cancel(cx, |inner, cx| inner.poll_flush(cx))
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> IoRes<()> {
        self.poll_or_cancel(cx, |inner, cx| inner.poll_shutdown(cx))
    }
}

struct EofNotifyIncoming<I> {
    inner: Pin<Box<I>>,
    eof: Option<oneshot::Sender<()>>,
}

impl<I: Stream> Stream for EofNotifyIncoming<I> {
    type Item = I::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let poll = self.inner.as_mut().poll_next(cx);
        if matches!(poll, Poll::Ready(None)) {
            if let Some(tx) = self.eof.take() {
                let _ = tx.send(());
            }
        }
        poll
    }
}

async fn wait_state_drop(
    weak: &Weak<State>,
    signal: &engine_zmq_client::LoadSignal,
    budget: Duration,
) -> bool {
    timeout(budget, async {
        while let (v, true) = (signal.version(), weak.strong_count() > 0) {
            signal.changed(v).await;
        }
    })
    .await
    .is_ok()
}

struct AbortFlush {
    weak: Weak<State>,
    signal: engine_zmq_client::LoadSignal,
    client: engine_zmq_adapter::ZmqEngineClient,
}

struct TeardownGuard {
    connect_task: Option<JoinHandle<()>>,
    stats_task: Option<JoinHandle<()>>,
    cancel_tx: Option<watch::Sender<()>>,
    runtime: RuntimeSlot,
    serve_rt: Handle,
    state: Option<Arc<State>>,
    pending_flush: Option<AbortFlush>,
}

impl TeardownGuard {
    fn stop_state(state: &State) {
        state.shared.set_serving(false);
        if let Err(error) = state.shared.registry.cancel_all() {
            tracing::warn!(%error, "could not cancel active in-process requests");
        }
        state.shared.disable_kv_relay();
    }
}

impl Drop for TeardownGuard {
    fn drop(&mut self) {
        if let Some(task) = self.connect_task.take() {
            task.abort();
        }
        if let Some(task) = self.stats_task.take() {
            task.abort();
        }
        drop(self.cancel_tx.take());
        *self.runtime.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeState::Stopped;
        let flush = self.pending_flush.take().or_else(|| {
            let state = self.state.take()?;
            Self::stop_state(&state);
            let client = state.shared.engine.client.get().cloned();
            let weak = Arc::downgrade(&state);
            let signal = state.shared.engine.load_signal.clone();
            drop(state);
            client.map(|client| AbortFlush {
                weak,
                signal,
                client,
            })
        });
        if let Some(flush) = flush {
            // Detached so Drop keeps the client alive past state release to flush late stream aborts.
            drop(self.serve_rt.spawn(async move {
                let deadline = Instant::now() + servicer::HANDSHAKE_RELEASE_BOUND;
                let rem = || deadline.saturating_duration_since(Instant::now());
                if !wait_state_drop(&flush.weak, &flush.signal, rem()).await {
                    tracing::warn!("in-process servicer state outlived cancelled shutdown");
                }
                if timeout(rem(), flush.client.flush_aborts()).await.is_err() {
                    tracing::warn!(
                        "in-process servicer cancelled shutdown timed out flushing pending engine aborts"
                    );
                }
                drop(flush.client);
            }));
        }
    }
}

struct PanicRecorder(Option<(Arc<State>, SharedError)>);

impl Drop for PanicRecorder {
    fn drop(&mut self) {
        if std::thread::panicking() {
            if let Some((state, last_error)) = self.0.take() {
                let msg = "in-process engine connector panicked".to_string();
                state.shared.engine.fail(msg.clone());
                record_error(&last_error, msg);
            }
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "sparc", target_arch = "sparc64")
))]
const O_PATH_NOFOLLOW: i32 = 0x1020000;
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    )
))]
const O_PATH_NOFOLLOW: i32 = 0o10100000;
#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "sparc",
        target_arch = "sparc64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    ))
))]
const O_PATH_NOFOLLOW: i32 = 0o10400000;

#[cfg(target_os = "linux")]
type FileId = (u64, u64);
#[cfg(all(unix, not(target_os = "linux")))]
type FileId = (u64, u64, i64, i64);
#[cfg(not(unix))]
type FileId = ();

#[derive(Debug)]
struct BoundFile {
    id: FileId,
    #[cfg(target_os = "linux")]
    #[expect(dead_code, reason = "pins unlinked socket inode against reuse")]
    pin: std::fs::File,
}

#[derive(Debug)]
enum BoundRecord {
    Exact(BoundFile),
    /// Bound, but its identity could not be read: any file at the path counts as still held.
    Fallback,
}

fn file_id(meta: &std::fs::Metadata) -> FileId {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    #[cfg(target_os = "linux")]
    {
        (meta.dev(), meta.ino())
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec())
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
    }
}

fn found<T>(result: io::Result<T>) -> io::Result<Option<T>> {
    match result {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        other => other.map(Some),
    }
}

fn path_file_id(path: &str) -> io::Result<Option<FileId>> {
    Ok(found(std::fs::symlink_metadata(path))?.map(|meta| file_id(&meta)))
}

fn open_bound_file(path: &str) -> io::Result<BoundFile> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let pin = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_PATH_NOFOLLOW)
            .open(path)?;
        let meta = pin.metadata()?;
        Ok(BoundFile {
            id: file_id(&meta),
            pin,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let meta = std::fs::symlink_metadata(path)?;
        Ok(BoundFile { id: file_id(&meta) })
    }
}

fn record_bound(path: &str) -> Option<BoundRecord> {
    match found(open_bound_file(path)) {
        Ok(file) => file.map(BoundRecord::Exact),
        Err(error) => {
            tracing::warn!(path, %error, "could not identify a bound IPC socket");
            Some(BoundRecord::Fallback)
        }
    }
}

/// An uninspectable path counts as held: only a missing file or another identity shows release.
fn is_same_bound(path: &str, bound: &BoundRecord) -> bool {
    match (path_file_id(path), bound) {
        (Ok(None), _) => false,
        (Ok(Some(id)), BoundRecord::Exact(file)) => id == file.id,
        (Ok(Some(_)), BoundRecord::Fallback) | (Err(_), _) => true,
    }
}

/// Cloneable weak handle to a `VllmInProcessServicer`'s state; mutating calls become no-ops after
/// shutdown while `last_error()` remains readable.
#[derive(Clone)]
pub struct VllmInProcessHandle {
    state: Weak<State>,
    runtime: RuntimeSlot,
    last_error: SharedError,
}

impl VllmInProcessHandle {
    fn live_state(&self, guard: &RuntimeState) -> Option<Arc<State>> {
        (!matches!(guard, RuntimeState::Stopped)).then(|| self.state.upgrade())?
    }

    /// Return whether the engine ZMQ handshake has completed.
    pub fn engine_ready(&self) -> bool {
        self.state
            .upgrade()
            .is_some_and(|s| s.shared.engine_ready())
    }

    /// Return the engine connection error if handshake or configuration failed, or `None` otherwise.
    pub fn last_error(&self) -> Option<String> {
        self.state
            .upgrade()
            .and_then(|s| s.shared.engine.error())
            .or_else(|| {
                self.last_error
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone()
            })
    }

    /// Toggle serving status and request admission, draining when `false`.
    pub fn set_serving(&self, serving: bool) {
        let guard = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = self.live_state(&guard) {
            s.shared.set_serving(serving);
        }
    }

    /// Hold readiness (`false`) so admission stays open to warm-up requests only, or clear warming
    /// (`true`); `set_serving(false)` closes admission and `set_ready(true)` does not reopen it.
    pub fn set_ready(&self, ready: bool) {
        let guard = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = self.live_state(&guard) {
            s.shared.set_ready(ready);
        }
    }

    /// Return the currently installed KV-event relay, or `None` if pending, disabled, or stopped.
    pub fn kv_relay(&self) -> Option<Arc<KvEventRelay>> {
        let guard = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        self.live_state(&guard).and_then(|s| s.shared.kv_relay())
    }

    /// Install a KV-event relay, deferring `start_at_boot` until serving starts and entering the
    /// serving Tokio runtime when called mid-serve from any thread; `InvalidConfig` if the relay is
    /// already claimed or omits a connected engine's rank.
    pub fn install_kv_relay(
        &self,
        relay: Arc<KvEventRelay>,
    ) -> Result<Option<Arc<KvEventRelay>>, ServicerError> {
        let guard = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(s) = self.live_state(&guard) else {
            return Ok(None);
        };
        let entered = match &*guard {
            RuntimeState::Serving(rt) => Some(rt.enter()),
            RuntimeState::Idle | RuntimeState::Stopped => None,
        };
        let prev = s.shared.store_kv_relay(Arc::clone(&relay))?;
        if entered.is_some() {
            relay.start_at_boot();
        }
        Ok(prev)
    }
}

/// Single-use in-process vLLM gRPC servicer driven on the caller's Tokio runtime.
pub struct VllmInProcessServicer {
    state: Arc<State>,
    runtime: RuntimeSlot,
    routes: Routes,
    inputs: ConnectInputs,
    #[cfg(test)]
    connect_hook: Option<Box<dyn FnOnce() + Send>>,
}

impl VllmInProcessServicer {
    /// Build an in-process servicer from `config` and an optional tokenizer; `metrics_bind_address`
    /// is ignored and `media_processor` is rejected.
    pub fn new(
        mut config: VllmServicerConfig,
        tokenizer: Option<Arc<dyn Tokenizer>>,
    ) -> Result<Self, ServicerError> {
        if config.media_processor.is_some() {
            return Err(ServicerError::InvalidConfig(
                "in-process servicer does not support media_processor".to_string(),
            ));
        }
        config.servicer.metrics_bind_address = None;
        let parallel_config = std::mem::take(&mut config.parallel_config);
        let (state, routes, cfg) = VllmServicerServer::build_parts(config, tokenizer)?;
        let weak = Arc::downgrade(&state);
        let probe = Arc::new(move || weak.upgrade().is_some_and(|s| s.shared.is_serving()));
        let health = crate::health::HealthReporter::new(&["", SERVICE_NAME], probe);
        Ok(Self {
            state,
            runtime: Default::default(),
            routes: routes.add_service(HealthServer::new(health)),
            inputs: ConnectInputs {
                silence: cfg.silence_bounds(),
                ipc_base_url: cfg.ipc_base_url,
                handshake_address: cfg.handshake_address,
                engine_count: cfg.engine_count,
                parallel_config,
                startup_timeout: cfg.engine_startup_timeout,
                startup_ceiling: cfg.engine_startup_ceiling,
                last_error: SharedError::default(),
            },
            #[cfg(test)]
            connect_hook: None,
        })
    }

    #[cfg(test)]
    fn with_connect_hook_for_test(mut self, hook: impl FnOnce() + Send + 'static) -> Self {
        self.connect_hook = Some(Box::new(hook));
        self
    }

    /// Return a cloneable weak handle for inspecting or toggling servicer state.
    pub fn handle(&self) -> VllmInProcessHandle {
        VllmInProcessHandle {
            state: Arc::downgrade(&self.state),
            runtime: Arc::clone(&self.runtime),
            last_error: Arc::clone(&self.inputs.last_error),
        }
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
        servicer::nodelay_incoming(listener)
    }

    /// Serve gRPC routes, engine connect, and stats logging on `incoming` until `shutdown`
    /// resolves to the drain grace, force-closing open streams and awaiting state and IPC release.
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
        let signal = self.state.shared.engine.load_signal.clone();
        let (cancel_tx, cancel_rx) = watch::channel(());
        let (conn_tx, mut conn_rx) = mpsc::unbounded_channel();
        let serve_rt = Handle::current();
        {
            let mut rt = self.runtime.lock().unwrap_or_else(PoisonError::into_inner);
            *rt = RuntimeState::Serving(serve_rt.clone());
            let _ = self
                .state
                .shared
                .set_kv_load_source(Arc::new(LoadFromState(weak.clone())));
            if let Some(relay) = self.state.shared.kv_relay() {
                relay.start_at_boot();
            }
        }
        let bound_ipc: Arc<Mutex<Vec<(String, BoundRecord)>>> = Arc::new(Mutex::new(Vec::new()));
        let bound_ipc_cb = Arc::clone(&bound_ipc);
        let connect_state = Arc::clone(&self.state);
        let connect_last_error = Arc::clone(&self.inputs.last_error);
        let inputs = self.inputs;
        #[cfg(test)]
        let connect_hook = self.connect_hook;
        #[expect(
            clippy::disallowed_methods,
            reason = "aborted and awaited on shutdown or aborted by TeardownGuard on drop"
        )]
        let connect_task = tokio::spawn(async move {
            let mut on_panic =
                PanicRecorder(Some((Arc::clone(&connect_state), connect_last_error)));
            engine_zmq_adapter::with_bind_observer(
                Arc::new(move |endpoint: &str| {
                    if let Some(path) = endpoint.strip_prefix("ipc://").filter(|p| !p.is_empty()) {
                        if let Some(bound) = record_bound(path) {
                            bound_ipc_cb
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .push((path.to_owned(), bound));
                        }
                    }
                }),
                connect_engine(Arc::clone(&connect_state), inputs),
            )
            .await;
            #[cfg(test)]
            if let Some(hook) = connect_hook {
                hook();
            }
            on_panic.0 = None;
        });
        #[expect(
            clippy::disallowed_methods,
            reason = "aborted and awaited on shutdown or aborted by TeardownGuard on drop"
        )]
        let stats_task = tokio::spawn(info::log_engine_stats(Arc::clone(&self.state)));
        let drain = Arc::clone(&self.state);
        let drain_runtime = Arc::clone(&self.runtime);
        let mut guard = TeardownGuard {
            connect_task: Some(connect_task),
            stats_task: Some(stats_task),
            cancel_tx: Some(cancel_tx),
            runtime: self.runtime,
            serve_rt,
            state: Some(self.state),
            pending_flush: None,
        };
        let (eof_tx, eof_rx) = oneshot::channel::<()>();
        let shutdown: crate::Shutdown = async move {
            tokio::select! {
                grace = shutdown => grace,
                Ok(()) = eof_rx => Duration::ZERO,
            }
        }
        .map(move |grace| {
            *drain_runtime.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeState::Stopped;
            drain.shared.set_serving(false);
            if let Err(error) = drain.shared.registry.cancel_all() {
                tracing::warn!(%error, "could not cancel active in-process requests");
            }
            grace
        })
        .boxed()
        .shared();
        let incoming = EofNotifyIncoming {
            inner: Box::pin(incoming.map(move |conn| {
                let (mut rx, live) = (cancel_rx.clone(), conn_tx.clone());
                let cancel = Some(Box::pin(async move { _ = rx.changed().await }) as CancelFut);
                conn.map(move |io| CancelIo(io, cancel, live))
            })),
            eof: Some(eof_tx),
        };
        let graceful = servicer::grpc_server_builder()
            .add_routes(self.routes)
            .serve_with_incoming_shutdown(incoming, shutdown.clone().map(|_| ()));
        let result = servicer::serve_with_grace(graceful, shutdown).await;
        let deadline = Instant::now() + servicer::HANDSHAKE_RELEASE_BOUND;
        let rem = || deadline.saturating_duration_since(Instant::now());
        let tasks = [
            ("connect", guard.connect_task.take()),
            ("stats", guard.stats_task.take()),
        ];
        for (_, task) in &tasks {
            if let Some(task) = task {
                task.abort();
            }
        }
        drop(guard.cancel_tx.take());
        *guard.runtime.lock().unwrap_or_else(PoisonError::into_inner) = RuntimeState::Stopped;
        if let Some(state) = &guard.state {
            TeardownGuard::stop_state(state);
        }
        let mut timed_out = false;
        let mut task_panic = None;
        for (name, task) in tasks {
            let Some(task) = task else { continue };
            match timeout(rem(), task).await {
                Ok(Ok(())) => {}
                Ok(Err(err)) if err.is_panic() => {
                    task_panic.get_or_insert_with(|| err.into_panic());
                }
                Ok(Err(_)) => {}
                Err(_) => {
                    tracing::warn!(task = name, "in-process servicer task outlived shutdown");
                    timed_out = true;
                }
            }
        }
        if let Some(state) = guard.state.take() {
            let client = state.shared.engine.client.get().cloned();
            drop(state);
            if let Some(client) = client {
                guard.pending_flush = Some(AbortFlush {
                    weak: weak.clone(),
                    signal: signal.clone(),
                    client,
                });
            }
        }
        if timeout(rem(), async { while conn_rx.recv().await.is_some() {} })
            .await
            .is_err()
        {
            tracing::warn!("in-process servicer connections outlived shutdown");
            timed_out = true;
        }
        if !wait_state_drop(&weak, &signal, rem()).await {
            tracing::warn!("in-process servicer state outlived shutdown");
            timed_out = true;
        }
        if let Some(flush) = guard.pending_flush.as_ref() {
            if timeout(rem(), flush.client.flush_aborts()).await.is_err() {
                timed_out = true;
                tracing::warn!("in-process servicer stop timed out flushing pending engine aborts");
            }
        }
        drop(guard.pending_flush.take());
        drop(guard);
        let bound_ipc =
            std::mem::take(&mut *bound_ipc.lock().unwrap_or_else(PoisonError::into_inner));
        for (path, bound) in bound_ipc {
            if !servicer::await_release_while(&path, rem(), || is_same_bound(&path, &bound)).await {
                timed_out = true;
            }
        }
        if let Some(payload) = task_panic {
            std::panic::resume_unwind(payload);
        }
        result.map_err(ServicerError::Startup)?;
        if timed_out {
            return Err(ServicerError::StopTimeout);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/vllm/in_process/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/vllm/in_process/teardown_tests.rs"]
mod teardown_tests;
