//! Two layers for graceful shutdown: [`ShutdownNoticeLayer`] sits inside the error envelope and
//! logging, answering a waiting request with 503 [`SERVER_SHUTTING_DOWN_CODE`] once the drain
//! gives up; [`CloseOnDrainLayer`] sits outside CORS and adds `Connection: close` to HTTP/1
//! answers from the start of the drain, so a caller's next request opens a new connection that
//! the load balancer can send to another gateway.

use std::{
    convert::Infallible,
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{ready, Context, Poll, Waker},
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
pub struct CloseOnDrainLayer {
    tracker: Arc<InFlightRequestTracker>,
}

impl CloseOnDrainLayer {
    pub fn new(tracker: Arc<InFlightRequestTracker>) -> Self {
        Self { tracker }
    }
}

impl<S> Layer<S> for CloseOnDrainLayer {
    type Service = CloseOnDrain<S>;

    fn layer(&self, inner: S) -> Self::Service {
        CloseOnDrain {
            inner,
            tracker: Arc::clone(&self.tracker),
        }
    }
}

#[derive(Clone)]
pub struct CloseOnDrain<S> {
    inner: S,
    tracker: Arc<InFlightRequestTracker>,
}

impl<S> Service<Request> for CloseOnDrain<S>
where
    S: Service<Request, Response = Response, Error = Infallible>,
{
    type Response = Response;
    type Error = Infallible;
    type Future = CloseOnDrainFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request) -> Self::Future {
        CloseOnDrainFuture {
            http1: request.version() < Version::HTTP_2,
            inner: self.inner.call(request),
            tracker: Arc::clone(&self.tracker),
        }
    }
}

pin_project! {
    pub struct CloseOnDrainFuture<F> {
        // HTTP/2 has no `Connection` header: its connections get a GOAWAY when the listeners stop.
        http1: bool,
        #[pin]
        inner: F,
        tracker: Arc<InFlightRequestTracker>,
    }
}

impl<F> Future for CloseOnDrainFuture<F>
where
    F: Future<Output = Result<Response, Infallible>>,
{
    type Output = Result<Response, Infallible>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let Ok(mut answer) = ready!(this.inner.poll(cx));
        // A 101 needs its `Connection: upgrade`; a streamed answer's `keep-alive` gives way.
        if *this.http1
            && answer.status() != StatusCode::SWITCHING_PROTOCOLS
            && (this.tracker.is_draining() || this.tracker.gave_up_drain())
        {
            answer
                .headers_mut()
                .insert(CONNECTION, HeaderValue::from_static("close"));
        }
        Poll::Ready(Ok(answer))
    }
}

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
        if let Poll::Ready(answer) = this.inner.poll(cx) {
            return Poll::Ready(answer);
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
