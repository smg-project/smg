//! Poll the handler first so a ready response wins; if it still waits and graceful shutdown has
//! given up draining, return a 503 with [`SERVER_SHUTTING_DOWN_CODE`]. From the start of the
//! drain, an HTTP/1 answer carries `Connection: close`: the caller's next request opens a
//! connection elsewhere, where a kept one would end unannounced once the listeners stop.

use std::{
    convert::Infallible,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
};

use axum::{
    extract::Request,
    http::{header::CONNECTION, HeaderValue, StatusCode, Version},
    response::Response,
};
use pin_project_lite::pin_project;
use tokio::sync::futures::OwnedNotified;
use tower::{Layer, Service};

use crate::{observability::inflight_tracker::InFlightRequestTracker, routers::error};

pub const SERVER_SHUTTING_DOWN_CODE: &str = "server_shutting_down";

#[derive(Clone)]
pub struct ShutdownNoticeLayer {
    tracker: Arc<InFlightRequestTracker>,
}

impl ShutdownNoticeLayer {
    pub fn new(tracker: Arc<InFlightRequestTracker>) -> Self {
        Self { tracker }
    }
}

impl<S> Layer<S> for ShutdownNoticeLayer {
    type Service = ShutdownNotice<S>;

    fn layer(&self, inner: S) -> Self::Service {
        ShutdownNotice {
            inner,
            tracker: Arc::clone(&self.tracker),
        }
    }
}

#[derive(Clone)]
pub struct ShutdownNotice<S> {
    inner: S,
    tracker: Arc<InFlightRequestTracker>,
}

impl<S> Service<Request> for ShutdownNotice<S>
where
    S: Service<Request, Response = Response, Error = Infallible>,
{
    type Response = Response;
    type Error = Infallible;
    type Future = NoticeFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request) -> Self::Future {
        NoticeFuture {
            http1: request.version() < Version::HTTP_2,
            inner: self.inner.call(request),
            tracker: Arc::clone(&self.tracker),
            given_up: None,
            registered: None,
        }
    }
}

pin_project! {
    /// Dropping this future drops the handler and ends its worker call.
    pub struct NoticeFuture<F> {
        // HTTP/2 has no `Connection` header: its connections get a GOAWAY when the listeners stop.
        http1: bool,
        #[pin]
        inner: F,
        tracker: Arc<InFlightRequestTracker>,
        #[pin]
        given_up: Option<OwnedNotified>,
        registered: Option<Waker>,
    }
}

impl<F> Future for NoticeFuture<F>
where
    F: Future<Output = Result<Response, Infallible>>,
{
    type Output = Result<Response, Infallible>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        if let Poll::Ready(Ok(mut answer)) = this.inner.poll(cx) {
            // A 101 needs the header it has. A streamed answer's `keep-alive` gives way.
            if *this.http1
                && answer.status() != StatusCode::SWITCHING_PROTOCOLS
                && this.tracker.is_draining()
            {
                answer
                    .headers_mut()
                    .insert(CONNECTION, HeaderValue::from_static("close"));
            }
            return Poll::Ready(Ok(answer));
        }
        // The handler may never wake. Register on its first pending poll and again if the waker
        // changes. Check the flag after registration to catch a drain that already gave up.
        let waker = cx.waker();
        if !this
            .registered
            .as_ref()
            .is_some_and(|held| held.will_wake(waker))
        {
            if this.given_up.is_none() {
                this.given_up.set(Some(this.tracker.drain_given_up()));
            }
            if let Some(given_up) = this.given_up.as_mut().as_pin_mut() {
                if given_up.poll(cx).is_ready() {
                    return Poll::Ready(Ok(shutting_down()));
                }
            }
            *this.registered = Some(waker.clone());
        }
        if this.tracker.gave_up_drain() {
            return Poll::Ready(Ok(shutting_down()));
        }
        Poll::Pending
    }
}

pub(crate) fn shutting_down() -> Response {
    error::service_unavailable(
        SERVER_SHUTTING_DOWN_CODE,
        "The server is shutting down and did not answer the request",
    )
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/shutdown_notice/tests.rs"]
mod tests;
