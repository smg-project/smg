//! A bound on the client connections an HTTP listener holds open at once, counted from accept to
//! close; a connection beyond it is closed in the acceptor before any TLS handshake.

use std::{
    fmt,
    future::Future,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::Duration,
};

use axum_server::accept::Accept;
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    sync::{OwnedSemaphorePermit, Semaphore},
};
use tracing::{debug, warn};

use crate::observability::{log_throttle::LogThrottle, metrics::Metrics};

/// The listener a bound belongs to: the log and the closed connection's error name it, since
/// `smg_http_connections_rejected_total` is one counter shared by the listeners.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundedListener {
    Data,
    Admin,
    #[cfg(feature = "gateway-api")]
    GatewayApi,
}

impl BoundedListener {
    pub(crate) fn limit_reached(self) -> &'static str {
        match self {
            Self::Data => "the data listener's connection limit (--max-connections) is reached",
            Self::Admin => {
                "the admin listener's connection limit (--admin-max-connections) is reached"
            }
            #[cfg(feature = "gateway-api")]
            Self::GatewayApi => "the gateway-api listener's connection limit is reached",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Data => "data",
            Self::Admin => "admin",
            #[cfg(feature = "gateway-api")]
            Self::GatewayApi => "gateway_api",
        }
    }
}

#[derive(Debug)]
struct Bound {
    listener: BoundedListener,
    max_connections: usize,
    permits: Arc<Semaphore>,
}

const WARN_INTERVAL: Duration = Duration::from_secs(60);

/// The connection limit and its counts: connections open under it and connections refused.
pub struct ConnectionLimitStats {
    bound: Option<Bound>,
    rejected: AtomicU64,
    warn_log: LogThrottle,
}

impl fmt::Debug for ConnectionLimitStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConnectionLimitStats")
            .field("bound", &self.bound)
            .field("rejected", &self.rejected())
            .finish_non_exhaustive()
    }
}

impl Default for ConnectionLimitStats {
    fn default() -> Self {
        Self::new(BoundedListener::Data, 0)
    }
}

impl ConnectionLimitStats {
    fn new(listener: BoundedListener, max_connections: usize) -> Self {
        Self {
            bound: (max_connections > 0).then(|| Bound {
                listener,
                max_connections,
                // The runtime refuses more permits than this at construction; a library caller's
                // larger value is clamped rather than panicked on.
                permits: Arc::new(Semaphore::new(max_connections.min(Semaphore::MAX_PERMITS))),
            }),
            rejected: AtomicU64::new(0),
            warn_log: LogThrottle::new(1, WARN_INTERVAL),
        }
    }

    pub fn max_connections(&self) -> Option<usize> {
        self.bound.as_ref().map(|bound| bound.max_connections)
    }

    /// Connections open under the bound now; `None` without a bound (nothing is counted).
    pub fn open(&self) -> Option<usize> {
        self.bound.as_ref().map(|bound| {
            bound
                .max_connections
                .saturating_sub(bound.permits.available_permits())
        })
    }

    pub fn rejected(&self) -> u64 {
        self.rejected.load(Ordering::Relaxed)
    }

    fn admit(&self) -> Result<Option<OwnedSemaphorePermit>, BoundedListener> {
        let Some(bound) = &self.bound else {
            return Ok(None);
        };
        match Arc::clone(&bound.permits).try_acquire_owned() {
            Ok(permit) => Ok(Some(permit)),
            Err(_) => {
                let listener = bound.listener;
                let max_connections = bound.max_connections;
                let rejected = self.rejected.fetch_add(1, Ordering::Relaxed) + 1;
                if let Some(admitted) = self.warn_log.admit() {
                    warn!(
                        listener = listener.name(),
                        max_connections,
                        rejected,
                        suppressed = admitted.suppressed,
                        "{}: a connection beyond it is closed at once without a response; \
                         refusals are counted in smg_http_connections_rejected_total and \
                         logged here at most once a minute (suppressed: the refusals since \
                         the last line)",
                        listener.limit_reached()
                    );
                } else {
                    debug!(
                        listener = listener.name(),
                        max_connections,
                        rejected,
                        "Connection closed at accept: {}",
                        listener.limit_reached()
                    );
                }
                Metrics::record_http_connection_rejected();
                Err(listener)
            }
        }
    }
}

/// An acceptor that bounds the connections open through the inner acceptor; one beyond the bound is
/// closed before the inner acceptor sees it.
#[derive(Clone, Debug)]
pub struct ConnectionLimitAcceptor<A> {
    inner: A,
    stats: Arc<ConnectionLimitStats>,
}

impl<A> ConnectionLimitAcceptor<A> {
    /// `0` is no bound (every connection passes straight through, uncounted).
    pub fn new(inner: A, listener: BoundedListener, max_connections: usize) -> Self {
        Self {
            inner,
            stats: Arc::new(ConnectionLimitStats::new(listener, max_connections)),
        }
    }

    pub fn stats(&self) -> Arc<ConnectionLimitStats> {
        Arc::clone(&self.stats)
    }
}

impl<A, I, S> Accept<I, S> for ConnectionLimitAcceptor<A>
where
    A: Accept<I, S>,
    A::Future: Send + 'static,
    A::Stream: Send + 'static,
    A::Service: Send + 'static,
{
    type Stream = LimitedConnection<A::Stream>;
    type Service = A::Service;
    type Future = Pin<Box<dyn Future<Output = io::Result<(Self::Stream, Self::Service)>> + Send>>;

    fn accept(&self, stream: I, service: S) -> Self::Future {
        let permit = match self.stats.admit() {
            Ok(permit) => permit,
            // `stream` drops here, unread and unwritten: that is the close.
            Err(listener) => {
                return Box::pin(std::future::ready(Err(io::Error::new(
                    io::ErrorKind::ConnectionRefused,
                    listener.limit_reached(),
                ))));
            }
        };
        let inner = self.inner.accept(stream, service);
        Box::pin(async move {
            let (stream, service) = inner.await?;
            Ok((
                LimitedConnection {
                    inner: stream,
                    _permit: permit,
                },
                service,
            ))
        })
    }
}

#[derive(Debug)]
pub struct LimitedConnection<I> {
    inner: I,
    _permit: Option<OwnedSemaphorePermit>,
}

impl<I> LimitedConnection<I> {
    pub fn get_ref(&self) -> &I {
        &self.inner
    }
}

impl<I: AsyncRead + Unpin> AsyncRead for LimitedConnection<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<I: AsyncWrite + Unpin> AsyncWrite for LimitedConnection<I> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/server/connection_limit/tests.rs"]
mod tests;
