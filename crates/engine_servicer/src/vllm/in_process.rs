use std::{
    collections::HashSet,
    future::Future,
    io,
    pin::Pin,
    sync::{Arc, Mutex, PoisonError, Weak},
    task::{Context, Poll},
    time::Duration,
};

use futures::{stream, FutureExt, Stream, StreamExt};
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
    kv_events::{KvEventRelay, LoadFromState, LoadSource},
    record_error, servicer, ServicerError, SharedError,
};

/// Far above what a clean stop takes, as a starved host can hold one up for a second.
const RELEASE_BOUND: Duration = Duration::from_secs(5);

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

fn stop_requests(state: &State) {
    state.shared.set_serving(false);
    if let Err(error) = state.shared.registry.cancel_all() {
        tracing::warn!(%error, "could not cancel active in-process requests");
    }
}

struct TeardownGuard {
    connect_task: Option<JoinHandle<()>>,
    stats_task: Option<JoinHandle<()>>,
    cancel_tx: Option<watch::Sender<()>>,
    serve_rt: Handle,
    state: Option<Arc<State>>,
    pending_flush: Option<AbortFlush>,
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
        let flush = self.pending_flush.take().or_else(|| {
            let state = self.state.take()?;
            stop_requests(&state);
            state.shared.disable_kv_relay();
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
                let deadline = Instant::now() + RELEASE_BOUND;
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

#[cfg(unix)]
type FileId = (u64, u64);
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

/// Device and inode alone: `chmod` or a new hard link moves `ctime` while the socket stays linked.
/// Where nothing pins the inode, a reused number counts as still held.
fn file_id(meta: &std::fs::Metadata) -> FileId {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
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

type PendingRemoval = (String, oneshot::Receiver<io::Result<()>>);

async fn await_ipc_release(
    pending_removals: &Mutex<Vec<PendingRemoval>>,
    bound_ipc: &Mutex<Vec<(String, BoundRecord)>>,
    deadline: Instant,
) -> bool {
    let rem = || deadline.saturating_duration_since(Instant::now());
    let mut timed_out = false;
    let removals = std::mem::take(
        &mut *pending_removals
            .lock()
            .unwrap_or_else(PoisonError::into_inner),
    );
    for (path, removal) in removals {
        match timeout(rem(), removal).await {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(error))) => {
                tracing::warn!(%path, %error, "in-process servicer stale IPC unlink failed");
            }
            Ok(Err(_)) => {
                tracing::warn!(
                    %path,
                    "in-process servicer stale IPC unlink dropped before completion"
                );
            }
            Err(_) => {
                tracing::warn!(%path, "in-process servicer stale IPC unlink outlived shutdown");
                timed_out = true;
            }
        }
    }
    let bound_ipc = std::mem::take(&mut *bound_ipc.lock().unwrap_or_else(PoisonError::into_inner));
    for (path, bound) in bound_ipc {
        if !servicer::await_release_while(&path, rem(), || is_same_bound(&path, &bound)).await {
            timed_out = true;
        }
    }
    timed_out
}

/// Cloneable, read-only and weak view of a `VllmInProcessServicer`.
#[derive(Clone)]
pub struct VllmInProcessHandle {
    state: Weak<State>,
    last_error: SharedError,
}

impl VllmInProcessHandle {
    /// Whether the engine handshake completed; `false` once a stop has released the servicer.
    pub fn engine_ready(&self) -> bool {
        self.state
            .upgrade()
            .is_some_and(|state| state.shared.engine_ready())
    }

    /// Why the engine connection failed, if it did; still readable after the servicer has stopped.
    pub fn last_error(&self) -> Option<String> {
        self.last_error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// Single-use in-process vLLM gRPC servicer driven on the caller's Tokio runtime.
pub struct VllmInProcessServicer {
    state: Arc<State>,
    routes: Routes,
    inputs: ConnectInputs,
    #[cfg(test)]
    connect_hook: Option<Box<dyn FnOnce() + Send>>,
    #[cfg(test)]
    removal_hook: Option<Box<dyn FnOnce() + Send>>,
}

impl VllmInProcessServicer {
    /// Build a servicer from `config`, ignoring `metrics_bind_address` and refusing
    /// `media_processor` and `otlp_traces_endpoint`. `kv_relay` replaces `config`'s relay and
    /// stays at handshake when it matches the connected ranks. It is refused if already started,
    /// over `tcp://`, with a rank outside `0..=65535`, with duplicate ranks, or with more sources
    /// than `engine_count`.
    pub fn new(
        mut config: VllmServicerConfig,
        kv_relay: Option<Arc<KvEventRelay>>,
    ) -> Result<Self, ServicerError> {
        let refuse = |message: &str| Err(ServicerError::InvalidConfig(message.to_string()));
        if config.media_processor.is_some() {
            return refuse("in-process servicer does not support media_processor");
        }
        if config.model.otlp_traces_endpoint.is_some() {
            return refuse("in-process servicer does not support otlp_traces_endpoint");
        }
        if let Some(relay) = &kv_relay {
            if relay.is_started() {
                return refuse("a supplied KV event relay is already started");
            }
            if config.servicer.ipc_base_url.starts_with("tcp://") {
                return refuse("a supplied KV event relay needs an ipc:// ipc_base_url");
            }
            let mut ranks = HashSet::new();
            for source in relay.sources() {
                let Ok(rank) = u16::try_from(source.rank) else {
                    return refuse("a supplied KV event relay has a rank outside 0..=65535");
                };
                if !ranks.insert(rank) {
                    return refuse("a supplied KV event relay has two sources for one rank");
                }
            }
            if ranks.len() > config.servicer.engine_count {
                return refuse("a supplied KV event relay has more sources than engine_count");
            }
        }
        config.servicer.metrics_bind_address = None;
        let parallel_config = std::mem::take(&mut config.parallel_config);
        let (state, routes, cfg) = VllmServicerServer::build_parts(config, None, None)?;
        if let Some(relay) = kv_relay {
            let _configured = state.shared.store_kv_relay(relay)?;
        }
        let weak = Arc::downgrade(&state);
        let probe = Arc::new(move || weak.upgrade().is_some_and(|s| s.shared.is_serving()));
        let health = crate::health::HealthReporter::new(&["", SERVICE_NAME], probe);
        Ok(Self {
            state,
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
            #[cfg(test)]
            removal_hook: None,
        })
    }

    #[cfg(test)]
    fn with_connect_hook_for_test(mut self, hook: impl FnOnce() + Send + 'static) -> Self {
        self.connect_hook = Some(Box::new(hook));
        self
    }

    #[cfg(test)]
    fn with_removal_hook_for_test(mut self, hook: impl FnOnce() + Send + 'static) -> Self {
        self.removal_hook = Some(Box::new(hook));
        self
    }

    /// A handle to observe the servicer with once serving has consumed it.
    pub fn handle(&self) -> VllmInProcessHandle {
        VllmInProcessHandle {
            state: Arc::downgrade(&self.state),
            last_error: Arc::clone(&self.inputs.last_error),
        }
    }

    /// Wrap a `TcpListener` as a tonic incoming stream with `TCP_NODELAY` enabled on accepted
    /// connections.
    pub fn tcp_incoming(
        listener: tokio::net::TcpListener,
    ) -> impl Stream<Item = io::Result<tokio::net::TcpStream>> + Send + 'static {
        servicer::nodelay_incoming(listener)
    }

    /// Serve gRPC routes, engine connect, and stats logging on `incoming` until `shutdown` resolves
    /// to the drain grace, or until `incoming` ends (stopping at once with no grace). Stop drops
    /// `incoming` first, cuts open connections after grace, awaits state and IPC release (5 s cap
    /// before `StopTimeout`), and re-raises a connect-task panic. Refuses a supplied relay that is
    /// already started or already has a load source (such as one served before).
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
        let source: Arc<dyn LoadSource> = Arc::new(LoadFromState(weak.clone()));
        if let Some(relay) = self.state.shared.kv_relay() {
            if relay.is_started() {
                let message = "KV event relay is already started".to_string();
                return Err(ServicerError::InvalidConfig(message));
            }
            if !relay.bind_load_source(Arc::clone(&source)) {
                let message = "KV event relay already has a load source".to_string();
                return Err(ServicerError::InvalidConfig(message));
            }
            relay.start_at_boot();
        }
        // For a relay that the handshake builds.
        self.state.shared.set_kv_load_source(source);
        let bound_ipc: Arc<Mutex<Vec<(String, BoundRecord)>>> = Arc::new(Mutex::new(Vec::new()));
        let bound_ipc_cb = Arc::clone(&bound_ipc);
        let pending_removals: Arc<Mutex<Vec<PendingRemoval>>> = Arc::new(Mutex::new(Vec::new()));
        let pending_removals_cb = Arc::clone(&pending_removals);
        let connect_state = Arc::clone(&self.state);
        let connect_last_error = Arc::clone(&self.inputs.last_error);
        let inputs = self.inputs;
        #[cfg(test)]
        let connect_hook = self.connect_hook;
        #[cfg(test)]
        let removal_hook = Arc::new(Mutex::new(self.removal_hook));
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
                engine_zmq_adapter::with_removal_observer(
                    Arc::new(move |path, done| {
                        pending_removals_cb
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push((path.to_owned(), done));
                        #[cfg(test)]
                        if let Some(hook) = removal_hook
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .take()
                        {
                            hook();
                        }
                    }),
                    connect_engine(Arc::clone(&connect_state), inputs),
                ),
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
        let mut guard = TeardownGuard {
            connect_task: Some(connect_task),
            stats_task: Some(stats_task),
            cancel_tx: Some(cancel_tx),
            serve_rt,
            state: Some(self.state),
            pending_flush: None,
        };
        let (eof_tx, eof_rx) = oneshot::channel::<()>();
        let shutdown: crate::Shutdown = async move {
            tokio::select! {
                biased;
                Ok(()) = eof_rx => Duration::ZERO,
                grace = shutdown => grace,
            }
        }
        .map(move |grace| {
            stop_requests(&drain);
            grace
        })
        .boxed()
        .shared();
        let connections = incoming.map(move |conn| {
            let (mut rx, live) = (cancel_rx.clone(), conn_tx.clone());
            let cancel = Some(Box::pin(async move { _ = rx.changed().await }) as CancelFut);
            conn.map(move |io| CancelIo(io, cancel, live))
        });
        // tonic keeps its incoming stream until the last connection closes. This one ends on the
        // stop and drops the caller's with it, so that a listener does not take connections to hang.
        let incoming = stream::unfold(
            (Box::pin(connections.take_until(shutdown.clone())), eof_tx),
            |(mut connections, eof_tx)| async move {
                let Some(connection) = connections.next().await else {
                    // Nobody receives it where `shutdown` came first.
                    if eof_tx.send(()).is_ok() {
                        tracing::info!("in-process servicer stops: its incoming stream ended");
                    }
                    return None;
                };
                Some((connection, (connections, eof_tx)))
            },
        );
        let graceful = servicer::grpc_server_builder()
            .add_routes(self.routes)
            // Not the shutdown: tonic could break on it without polling incoming and keep the listener.
            .serve_with_incoming_shutdown(incoming, std::future::pending());
        let result = servicer::serve_with_grace(graceful, shutdown).await;
        let deadline = Instant::now() + RELEASE_BOUND;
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
        if let Some(state) = &guard.state {
            stop_requests(state);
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
            // After the connect task, whose handshake may install a relay.
            state.shared.disable_kv_relay();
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
        timed_out |= await_ipc_release(&pending_removals, &bound_ipc, deadline).await;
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
