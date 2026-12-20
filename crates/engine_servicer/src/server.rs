//! A gRPC server on a dedicated runtime thread with a lifecycle its (Python) owner can drive.

use std::{
    future::Future,
    net::SocketAddr,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError},
        Arc, Mutex, OnceLock,
    },
    thread,
    time::Duration,
};

use futures::{future::Shared, FutureExt};
use tokio::{net::TcpListener, sync::oneshot};
use tracing::error;
use tracing_subscriber::EnvFilter;

use crate::ServicerError;

const BIND_TIMEOUT: Duration = Duration::from_secs(5);
/// Part of a `stop` timeout kept back for the thread to wind down after the server future
/// resolves.
pub(crate) const STOP_MARGIN: Duration = Duration::from_secs(1);
const MIN_GRACE: Duration = Duration::from_millis(100);

/// Resolves to the drain grace: how long the server may keep serving open connections before it
/// closes them.
pub(crate) type Shutdown = Shared<Pin<Box<dyn Future<Output = Duration> + Send>>>;

pub(crate) type SharedError = Arc<Mutex<Option<String>>>;

pub(crate) fn record_error(slot: &SharedError, message: String) {
    if let Ok(mut slot) = slot.lock() {
        *slot = Some(message);
    }
}

/// One worker by default: all per-token sends share the gateway's one HTTP/2 connection, whose
/// stream-store mutex bounces between cores when there are several workers.
const DEFAULT_WORKER_THREADS: usize = 1;
const WORKER_THREADS_ENV: &str = "SMG_SERVICER_WORKER_THREADS";

fn parse_worker_threads(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or(DEFAULT_WORKER_THREADS)
}

#[derive(Clone, Copy)]
enum RuntimeShape {
    Servicer,
    CurrentThread,
}

/// `start` returns once the listener is bound, so from then on probes get a refusal, not a hang.
pub(crate) struct ServerThread {
    address: SocketAddr,
    shutdown: Mutex<Option<oneshot::Sender<Duration>>>,
    thread: Mutex<Option<thread::JoinHandle<()>>>,
    done: Mutex<Option<Receiver<()>>>,
    running: Arc<AtomicBool>,
    last_error: SharedError,
}

impl ServerThread {
    pub(crate) fn start<F, Fut>(
        name: &str,
        bind_address: &str,
        serve: F,
    ) -> Result<Self, ServicerError>
    where
        F: FnOnce(TcpListener, Shutdown, SharedError) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>>,
    {
        Self::start_inner(name, bind_address, RuntimeShape::Servicer, serve)
    }

    pub(crate) fn start_current_thread<F, Fut>(
        name: &str,
        bind_address: &str,
        serve: F,
    ) -> Result<Self, ServicerError>
    where
        F: FnOnce(TcpListener, Shutdown, SharedError) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>>,
    {
        Self::start_inner(name, bind_address, RuntimeShape::CurrentThread, serve)
    }

    fn start_inner<F, Fut>(
        name: &str,
        bind_address: &str,
        shape: RuntimeShape,
        serve: F,
    ) -> Result<Self, ServicerError>
    where
        F: FnOnce(TcpListener, Shutdown, SharedError) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), String>>,
    {
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<Duration>();
        // A dropped sender (the owner went away without `stop`) is an immediate shutdown with no
        // grace.
        let shutdown: Shutdown = shutdown_rx
            .map(|grace| grace.unwrap_or(Duration::ZERO))
            .boxed()
            .shared();
        let running = Arc::new(AtomicBool::new(false));
        let last_error: SharedError = Arc::new(Mutex::new(None));
        let thread_running = Arc::clone(&running);
        let thread_last_error = Arc::clone(&last_error);
        let thread_bind_address = bind_address.to_string();
        let thread = thread::Builder::new()
            .name(name.to_string())
            .spawn(move || {
                let mut builder = match shape {
                    RuntimeShape::Servicer => {
                        let mut builder = tokio::runtime::Builder::new_multi_thread();
                        builder
                            .worker_threads(parse_worker_threads(
                                std::env::var(WORKER_THREADS_ENV).ok().as_deref(),
                            ))
                            .thread_name("smg-servicer-rt");
                        builder
                    }
                    RuntimeShape::CurrentThread => tokio::runtime::Builder::new_current_thread(),
                };
                let runtime = match builder.enable_all().build() {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = started_tx.send(Err(format!("failed to create runtime: {error}")));
                        return;
                    }
                };
                let runtime_running = Arc::clone(&thread_running);
                let runtime_last_error = Arc::clone(&thread_last_error);
                runtime.block_on(async move {
                    let listener = match TcpListener::bind(thread_bind_address.as_str()).await {
                        Ok(listener) => listener,
                        Err(error) => {
                            let _ = started_tx.send(Err(format!(
                                "failed to bind {thread_bind_address}: {error}"
                            )));
                            return;
                        }
                    };
                    let address = match listener.local_addr() {
                        Ok(address) => address,
                        Err(error) => {
                            let _ = started_tx
                                .send(Err(format!("failed to read listener address: {error}")));
                            return;
                        }
                    };
                    runtime_running.store(true, Ordering::Release);
                    if started_tx.send(Ok(address)).is_err() {
                        return;
                    }
                    if let Err(message) =
                        serve(listener, shutdown, Arc::clone(&runtime_last_error)).await
                    {
                        error!(%message, "servicer exited with an error");
                        record_error(&runtime_last_error, message);
                    }
                });
                thread_running.store(false, Ordering::Release);
                let _ = done_tx.send(());
            })
            .map_err(|error| {
                ServicerError::Startup(format!("failed to start server thread: {error}"))
            })?;

        let address = started_rx
            .recv_timeout(BIND_TIMEOUT)
            .map_err(|error| match error {
                RecvTimeoutError::Timeout => ServicerError::Startup(format!(
                    "servicer did not bind {bind_address} within {BIND_TIMEOUT:?}"
                )),
                RecvTimeoutError::Disconnected => {
                    ServicerError::Startup("servicer exited during startup".to_string())
                }
            })?
            .map_err(ServicerError::Startup)?;
        Ok(Self {
            address,
            shutdown: Mutex::new(Some(shutdown_tx)),
            thread: Mutex::new(Some(thread)),
            done: Mutex::new(Some(done_rx)),
            running,
            last_error,
        })
    }

    pub(crate) fn address(&self) -> SocketAddr {
        self.address
    }

    pub(crate) fn running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    pub(crate) fn last_error(&self) -> Result<Option<String>, ServicerError> {
        Ok(lock(&self.last_error)?.clone())
    }

    /// The server gets most of `timeout` as drain grace, then closes connections; on timeout it
    /// keeps stopping and a later call waits again.
    pub(crate) fn stop(&self, timeout: Duration) -> Result<(), ServicerError> {
        if let Some(shutdown) = lock(&self.shutdown)?.take() {
            let grace = timeout.saturating_sub(STOP_MARGIN).max(MIN_GRACE);
            let _ = shutdown.send(grace);
        }
        let receiver = lock(&self.done)?.take();
        if let Some(receiver) = receiver {
            match receiver.recv_timeout(timeout) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => {}
                Err(RecvTimeoutError::Timeout) => {
                    *lock(&self.done)? = Some(receiver);
                    return Err(ServicerError::StopTimeout);
                }
            }
        }
        if let Some(thread) = lock(&self.thread)?.take() {
            thread.join().map_err(|_| ServicerError::ThreadPanicked)?;
        }
        Ok(())
    }
}

impl Drop for ServerThread {
    fn drop(&mut self) {
        if let Ok(shutdown) = self.shutdown.get_mut() {
            if let Some(shutdown) = shutdown.take() {
                let _ = shutdown.send(Duration::ZERO);
            }
        }
    }
}

pub(crate) fn lock<T>(mutex: &Mutex<T>) -> Result<std::sync::MutexGuard<'_, T>, ServicerError> {
    mutex.lock().map_err(|_| ServicerError::Poisoned)
}

static TRACING: OnceLock<()> = OnceLock::new();

/// `level` overrides `RUST_LOG`; a second call is a no-op.
pub fn init_tracing(level: Option<&str>) -> Result<(), ServicerError> {
    let filter = match level {
        Some(level) => EnvFilter::try_new(level)
            .map_err(|error| ServicerError::InvalidConfig(format!("invalid log level: {error}")))?,
        None => EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    };
    TRACING.get_or_init(|| {
        let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
    });
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/server/worker_threads_tests.rs"]
mod worker_threads_tests;
