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
    sync::{mpsc, watch},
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
    servicer, ServicerError,
};

type RuntimeSlot = Arc<Mutex<Option<Handle>>>;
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

struct TeardownGuard {
    connect_task: Option<JoinHandle<()>>,
    stats_task: Option<JoinHandle<()>>,
    cancel_tx: Option<watch::Sender<()>>,
    runtime: RuntimeSlot,
    state: Option<Arc<State>>,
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
        *self.runtime.lock().unwrap_or_else(PoisonError::into_inner) = None;
        if let Some(state) = self.state.take() {
            state.shared.set_serving(false);
            if let Err(error) = state.shared.registry.cancel_all() {
                tracing::warn!(%error, "could not cancel active in-process requests");
            }
            state.shared.disable_kv_relay();
            drop(state);
        }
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

    /// Install a KV-event relay, deferring `start_at_boot` until serving starts and entering the
    /// serving Tokio runtime when called mid-serve from any thread.
    pub fn install_kv_relay(
        &self,
        relay: Arc<KvEventRelay>,
    ) -> Result<Option<Arc<KvEventRelay>>, ServicerError> {
        let Some(s) = self.0.upgrade() else {
            return Ok(None);
        };
        let (rt, prev) = {
            let guard = self.1.lock().unwrap_or_else(PoisonError::into_inner);
            let _entered = guard.as_ref().map(Handle::enter);
            (guard.clone(), s.shared.store_kv_relay(Arc::clone(&relay))?)
        };
        if let Some(rt) = rt {
            let _entered = rt.enter();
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
        let source = Arc::new(LoadFromState(weak.clone()));
        state.shared.set_kv_load_source(source);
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
        let mut ipc = Vec::new();
        ipc.extend(servicer::own_handshake_endpoint(&self.inputs.handshake_address).await);
        if let Some(base) = self.inputs.ipc_base_url.strip_prefix("ipc://") {
            for suffix in ["-in.sock", "-out.sock"] {
                ipc.extend(
                    servicer::own_handshake_endpoint(&format!("ipc://{base}{suffix}")).await,
                );
            }
        }
        let weak = Arc::downgrade(&self.state);
        let signal = self.state.shared.engine.load_signal.clone();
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
        #[expect(
            clippy::disallowed_methods,
            reason = "aborted and awaited on shutdown or aborted by TeardownGuard on drop"
        )]
        let connect_task = tokio::spawn(connect_engine(Arc::clone(&self.state), self.inputs));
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
            runtime: self.runtime,
            state: Some(self.state),
        };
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
        let result = servicer::serve_with_grace(graceful, shutdown).await;
        let deadline = Instant::now() + servicer::HANDSHAKE_RELEASE_BOUND;
        if let Some(task) = guard.connect_task.take() {
            task.abort();
            let _ = task.await;
        }
        if let Some(task) = guard.stats_task.take() {
            task.abort();
            let _ = task.await;
        }
        drop(guard);
        let rem = || deadline.saturating_duration_since(Instant::now());
        let conn_timed_out = timeout(rem(), async { while conn_rx.recv().await.is_some() {} })
            .await
            .is_err();
        let state_timed_out = timeout(rem(), async {
            while let (v, true) = (signal.version(), weak.strong_count() > 0) {
                signal.changed(v).await;
            }
        })
        .await
        .is_err();
        if state_timed_out {
            tracing::warn!("in-process servicer state outlived shutdown");
        }
        let mut ipc_timed_out = false;
        for path in &ipc {
            if !servicer::await_handshake_release(path, rem()).await {
                ipc_timed_out = true;
            }
        }
        result.map_err(ServicerError::Startup)?;
        if conn_timed_out || state_timed_out || ipc_timed_out {
            return Err(ServicerError::StopTimeout);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/vllm/in_process/tests.rs"]
mod tests;
