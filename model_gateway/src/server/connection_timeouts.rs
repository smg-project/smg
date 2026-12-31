//! Header-read and idle keep-alive timeouts for connections with no request in flight; expiry is
//! signalled to hyper as end of stream on the read side.

use std::{
    future::Future,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    task::{ready, Context, Poll},
    time::Duration,
};

use axum_server::accept::Accept;
use futures::task::AtomicWaker;
use http::{Response, StatusCode};
use http_body::{Body, Frame, SizeHint};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    time::{Instant, Sleep},
};
use tower::Service;
use tracing::debug;

use crate::observability::metrics::Metrics;

/// The connection-level header-read and idle timeouts, each `None` when disabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConnectionTimeouts {
    pub header_read: Option<Duration>,
    pub idle: Option<Duration>,
}

impl ConnectionTimeouts {
    /// Builds the bounds from the configured seconds; `0` disables a bound.
    pub fn from_secs(header_read_secs: u64, idle_secs: u64) -> Self {
        let bound = |secs: u64| (secs > 0).then(|| Duration::from_secs(secs));
        Self {
            header_read: bound(header_read_secs),
            idle: bound(idle_secs),
        }
    }

    /// No bound at all: connections live until the client closes them.
    pub fn disabled() -> Self {
        Self {
            header_read: None,
            idle: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timeout {
    HeaderRead,
    Idle,
}

impl Timeout {
    /// The `timeout` label of `smg_http_connection_timeouts_total`.
    fn label(self) -> &'static str {
        match self {
            Self::HeaderRead => "header_read",
            Self::Idle => "idle",
        }
    }
}

/// Connections closed by each timeout: the figures of
/// `smg_http_connection_timeouts_total{timeout}`.
#[derive(Debug, Default)]
pub struct ConnectionTimeoutStats {
    header_read: AtomicU64,
    idle: AtomicU64,
}

impl ConnectionTimeoutStats {
    #[cfg(test)]
    pub(crate) fn closed_by_header_read_timeout(&self) -> u64 {
        self.header_read.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn closed_by_idle_timeout(&self) -> u64 {
        self.idle.load(Ordering::Relaxed)
    }

    fn record(&self, timeout: Timeout) {
        let counter = match timeout {
            Timeout::HeaderRead => &self.header_read,
            Timeout::Idle => &self.idle,
        };
        counter.fetch_add(1, Ordering::Relaxed);
        Metrics::record_http_connection_timeout(timeout.label());
    }
}

#[derive(Debug, Default)]
struct RequestCount {
    in_flight: AtomicUsize,
    started: AtomicU64,
    upgraded: AtomicBool,
    /// The read side of an idle connection is polled again only when bytes arrive, so without this
    /// wake the idle bound would never be armed.
    idle_waker: AtomicWaker,
}

impl RequestCount {
    fn exempt(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) > 0 || self.upgraded.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct InFlightGuard {
    count: Arc<RequestCount>,
    wake: bool,
}

impl InFlightGuard {
    fn start(count: Arc<RequestCount>) -> Self {
        count.in_flight.fetch_add(1, Ordering::AcqRel);
        count.started.fetch_add(1, Ordering::AcqRel);
        Self { count, wake: true }
    }

    fn mark_upgraded(&self) {
        self.count.upgraded.store(true, Ordering::Release);
    }

    /// Only for a request that ends under a poll of its response: the connection flushes it
    /// afterwards and arms the idle bound there, so the release need not wake the task (on HTTP/1
    /// a wake costs a context switch per request).
    fn end(mut self) {
        self.wake = false;
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if self.count.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 && self.wake {
            // No flush of the connection follows (the response future or body dropped, on HTTP/2
            // from the stream's own task): wake the task so its read side arms the idle bound.
            self.count.idle_waker.wake();
        }
    }
}

/// An acceptor that applies [`ConnectionTimeouts`] to every plain-HTTP or TLS connection the inner
/// acceptor produces.
#[derive(Clone, Debug)]
pub struct ConnectionTimeoutAcceptor<A> {
    inner: A,
    timeouts: ConnectionTimeouts,
    stats: Arc<ConnectionTimeoutStats>,
}

impl<A> ConnectionTimeoutAcceptor<A> {
    pub fn new(inner: A, timeouts: ConnectionTimeouts) -> Self {
        Self {
            inner,
            timeouts,
            stats: Arc::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> Arc<ConnectionTimeoutStats> {
        Arc::clone(&self.stats)
    }
}

impl<A, I, S> Accept<I, S> for ConnectionTimeoutAcceptor<A>
where
    A: Accept<I, S>,
    A::Future: Send + 'static,
    A::Stream: Send + 'static,
    A::Service: Send + 'static,
{
    type Stream = TimedConnection<A::Stream>;
    type Service = TrackedService<A::Service>;
    type Future = Pin<Box<dyn Future<Output = io::Result<(Self::Stream, Self::Service)>> + Send>>;

    fn accept(&self, stream: I, service: S) -> Self::Future {
        let inner = self.inner.accept(stream, service);
        let timeouts = self.timeouts;
        let stats = Arc::clone(&self.stats);
        Box::pin(async move {
            let (stream, service) = inner.await?;
            let count = Arc::new(RequestCount::default());
            Ok((
                TimedConnection::new(stream, Arc::clone(&count), timeouts, stats),
                TrackedService {
                    inner: service,
                    count,
                },
            ))
        })
    }
}

/// Only HTTP/1 has a request head that can stall half-way; an idle HTTP/2 connection's frames start
/// no request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Protocol {
    Undecided { preface_matched: usize },
    Http1,
    Http2,
}

impl Protocol {
    fn label(self) -> &'static str {
        match self {
            Self::Undecided { .. } => "undecided",
            Self::Http1 => "http/1",
            Self::Http2 => "http/2",
        }
    }
}

const H2_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";

#[derive(Clone, Copy, Debug)]
struct HeadWait {
    since: Instant,
    keep_alive: bool,
    started: u64,
    first_byte: Option<Instant>,
}

/// A connection's stream with the header-read and idle timeouts applied on its read side.
#[derive(Debug)]
pub struct TimedConnection<I> {
    inner: I,
    count: Arc<RequestCount>,
    timeouts: ConnectionTimeouts,
    stats: Arc<ConnectionTimeoutStats>,
    opened_at: Instant,
    protocol: Protocol,
    wait: Option<HeadWait>,
    armed: Option<Instant>,
    sleep: Option<Pin<Box<Sleep>>>,
    closed_by: Option<Timeout>,
}

impl<I> TimedConnection<I> {
    fn new(
        inner: I,
        count: Arc<RequestCount>,
        timeouts: ConnectionTimeouts,
        stats: Arc<ConnectionTimeoutStats>,
    ) -> Self {
        Self {
            inner,
            count,
            timeouts,
            stats,
            opened_at: Instant::now(),
            protocol: Protocol::Undecided { preface_matched: 0 },
            wait: None,
            armed: None,
            sleep: None,
            closed_by: None,
        }
    }

    pub fn get_ref(&self) -> &I {
        &self.inner
    }

    fn on_bytes(&mut self, bytes: &[u8], now: Instant) {
        if let Protocol::Undecided { preface_matched } = self.protocol {
            let wanted = &H2_PREFACE[preface_matched..];
            let compared = bytes.len().min(wanted.len());
            self.protocol = if bytes[..compared] != wanted[..compared] {
                Protocol::Http1
            } else if preface_matched + compared == H2_PREFACE.len() {
                Protocol::Http2
            } else {
                Protocol::Undecided {
                    preface_matched: preface_matched + compared,
                }
            };
        }
        if !self.count.exempt() {
            self.head_wait(now).first_byte.get_or_insert(now);
        }
    }

    /// The current wait for a request head, started now if none is running or a request has
    /// started since it began (a short request can come and go between two polls).
    fn head_wait(&mut self, now: Instant) -> &mut HeadWait {
        let started = self.count.started.load(Ordering::Acquire);
        if self.wait.is_some_and(|wait| wait.started != started) {
            self.wait = None;
        }
        let keep_alive = started > 0;
        let opened_at = self.opened_at;
        self.wait.get_or_insert(HeadWait {
            since: if keep_alive { now } else { opened_at },
            keep_alive,
            started,
            first_byte: None,
        })
    }

    fn deadline_for(&self, wait: &HeadWait) -> Option<(Instant, Timeout)> {
        let ConnectionTimeouts { header_read, idle } = self.timeouts;
        if !wait.keep_alive {
            return header_read
                .and_then(|bound| wait.since.checked_add(bound))
                .map(|at| (at, Timeout::HeaderRead));
        }
        let idle_at = idle
            .and_then(|bound| wait.since.checked_add(bound))
            .map(|at| (at, Timeout::Idle));
        let head_at = match (self.protocol, header_read, wait.first_byte) {
            (Protocol::Http2, _, _) => None,
            (_, Some(bound), Some(first_byte)) => first_byte
                .checked_add(bound)
                .map(|at| (at, Timeout::HeaderRead)),
            _ => None,
        };
        match (idle_at, head_at) {
            (Some(idle_at), Some(head_at)) => Some(if head_at.0 < idle_at.0 {
                head_at
            } else {
                idle_at
            }),
            (idle_at, head_at) => idle_at.or(head_at),
        }
    }

    fn poll_head_wait(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        // Register for the wake that ends the last request, then look again so a request ending in
        // between is not missed.
        self.count.idle_waker.register(cx.waker());
        if self.count.exempt() {
            self.wait = None;
            self.armed = None;
            return Poll::Pending;
        }
        match self.poll_bound(cx) {
            Poll::Ready(timeout) => self.expire(timeout, Instant::now()),
            Poll::Pending => Poll::Pending,
        }
    }

    fn poll_bound(&mut self, cx: &mut Context<'_>) -> Poll<Timeout> {
        // The clock is read when a wait begins (once per idle period, not once per poll): the
        // deadline follows from the wait alone, and a poll while it is armed asks the sleep.
        let started = self.count.started.load(Ordering::Acquire);
        if self.wait.is_none_or(|wait| wait.started != started) {
            let now = Instant::now();
            self.head_wait(now);
        }
        let Some(wait) = self.wait else {
            return Poll::Pending;
        };
        let Some((deadline, timeout)) = self.deadline_for(&wait) else {
            return Poll::Pending;
        };
        if self.armed != Some(deadline) {
            self.armed = Some(deadline);
            match self.sleep.as_mut() {
                Some(sleep) => sleep.as_mut().reset(deadline),
                None => self.sleep = Some(Box::pin(tokio::time::sleep_until(deadline))),
            }
        }
        match self.sleep.as_mut() {
            Some(sleep) => sleep.as_mut().poll(cx).map(|()| timeout),
            None => Poll::Pending,
        }
    }

    fn expire(&mut self, timeout: Timeout, now: Instant) -> Poll<io::Result<()>> {
        self.closed_by = Some(timeout);
        self.stats.record(timeout);
        debug!(
            timeout = timeout.label(),
            protocol = self.protocol.label(),
            age_secs = now.duration_since(self.opened_at).as_secs_f64(),
            requests = self.count.started.load(Ordering::Acquire),
            "closing a connection with no request in progress"
        );
        Poll::Ready(Ok(()))
    }
}

impl<I: AsyncRead + Unpin> AsyncRead for TimedConnection<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        if self.closed_by.is_some() {
            return Poll::Ready(Ok(()));
        }
        let before = buf.filled().len();
        match Pin::new(&mut self.inner).poll_read(cx, buf) {
            Poll::Ready(Ok(())) => {
                if buf.filled().len() > before {
                    let now = Instant::now();
                    let (bytes, this) = (&buf.filled()[before..], self.as_mut().get_mut());
                    this.on_bytes(bytes, now);
                }
                Poll::Ready(Ok(()))
            }
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
            Poll::Pending => self.poll_head_wait(cx),
        }
    }
}

impl<I: AsyncWrite + Unpin> AsyncWrite for TimedConnection<I> {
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
        let flushed = Pin::new(&mut self.inner).poll_flush(cx);
        // Arm the idle bound here, with this task's waker, so the request's end needed no wake
        // ([`InFlightGuard::end`]).
        if flushed.is_ready() && !self.count.exempt() {
            let _ = self.as_mut().get_mut().poll_bound(cx);
        }
        flushed
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

/// The connection's service, counting each request from its call until its response body ends or is
/// dropped.
#[derive(Clone, Debug)]
pub struct TrackedService<S> {
    inner: S,
    count: Arc<RequestCount>,
}

impl<S> TrackedService<S> {
    pub fn into_inner(self) -> S {
        self.inner
    }
}

impl<S, R, B> Service<R> for TrackedService<S>
where
    S: Service<R, Response = Response<B>>,
    B: Body,
{
    type Response = Response<TrackedBody<B>>;
    type Error = S::Error;
    type Future = TrackedFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: R) -> Self::Future {
        let guard = InFlightGuard::start(Arc::clone(&self.count));
        TrackedFuture {
            inner: Box::pin(self.inner.call(request)),
            guard: Some(guard),
        }
    }
}

/// The service's response future; the request stays in flight across it and its body.
#[derive(Debug)]
pub struct TrackedFuture<F> {
    inner: Pin<Box<F>>,
    guard: Option<InFlightGuard>,
}

impl<F, B, E> Future for TrackedFuture<F>
where
    F: Future<Output = Result<Response<B>, E>>,
    B: Body,
{
    type Output = Result<Response<TrackedBody<B>>, E>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let result = ready!(self.inner.as_mut().poll(cx));
        let guard = self.guard.take();
        Poll::Ready(result.map(|response| {
            if response.status() == StatusCode::SWITCHING_PROTOCOLS {
                if let Some(guard) = &guard {
                    guard.mark_upgraded();
                }
            }
            response.map(|body| TrackedBody::new(body, guard))
        }))
    }
}

/// A response body that keeps its request in flight until the body ends or is dropped.
#[derive(Debug)]
pub struct TrackedBody<B> {
    inner: B,
    guard: Option<InFlightGuard>,
}

impl<B: Body> TrackedBody<B> {
    fn new(inner: B, guard: Option<InFlightGuard>) -> Self {
        let mut body = Self { inner, guard };
        // An already-complete body may never be polled.
        if body.inner.is_end_stream() {
            body.end();
        }
        body
    }

    fn end(&mut self) {
        if let Some(guard) = self.guard.take() {
            guard.end();
        }
    }
}

impl<B: Body + Unpin> Body for TrackedBody<B> {
    type Data = B::Data;
    type Error = B::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let poll = Pin::new(&mut this.inner).poll_frame(cx);
        match &poll {
            Poll::Ready(None) | Poll::Ready(Some(Err(_))) => this.end(),
            Poll::Ready(Some(Ok(_))) if this.inner.is_end_stream() => this.end(),
            _ => {}
        }
        poll
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/server/connection_timeouts/tests.rs"]
mod tests;
