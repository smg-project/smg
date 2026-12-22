use std::{
    future::Future,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll, Wake, Waker},
    time::Duration,
};

use axum::{
    body::Body,
    extract::Request,
    http::header::{CONTENT_LENGTH, CONTENT_TYPE},
    response::Response,
};
use bytes::Bytes;
use http_body::Body as HttpBody;
use pin_project_lite::pin_project;
use tokio::time::{Instant, Sleep};
use tower::{Layer, Service};

use super::edge_body::BodyDuties;
use crate::{
    config::types::RouterConfig,
    routers::http::stream_failure::{note_sent, on_frame_boundary, SentTail},
};

const COMMENT: &[u8] = b": ping\n\n";
/// The keep-alive of a Messages stream: the API's `ping` event, accepted at any point.
const MESSAGES_PING: &[u8] = b"event: ping\ndata: {\"type\":\"ping\"}\n\n";
const MESSAGES_ROUTE: &str = "/v1/messages";

/// How long an SSE response may stay silent before it gets a keep-alive, or never.
#[derive(Clone, Copy, Debug)]
pub struct SseKeepAlive {
    interval: Option<Duration>,
}

impl SseKeepAlive {
    pub fn from_config(config: &RouterConfig) -> Self {
        Self::every_secs(config.sse_keepalive_secs)
    }

    /// A keep-alive after `secs` of silence; 0 sends none.
    pub fn every_secs(secs: u64) -> Self {
        Self {
            interval: (secs > 0).then(|| Duration::from_secs(secs)),
        }
    }

    fn eligible(self, response: &Response, messages: bool) -> Option<(Duration, Bytes)> {
        let interval = self.interval?;
        if !is_event_stream(response)
            || response.headers().contains_key(CONTENT_LENGTH)
            || response.body().size_hint().exact().is_some()
        {
            return None;
        }
        let frame = Bytes::from_static(if messages { MESSAGES_PING } else { COMMENT });
        Some((interval, frame))
    }

    /// A body under a `Content-Length` header must not grow past it, so such a response gets no
    /// keep-alive.
    pub(crate) fn apply(self, mut response: Response, messages: bool) -> Response {
        let Some((interval, frame)) = self.eligible(&response, messages) else {
            return response;
        };
        BodyDuties::hand(&mut response, |duties| {
            duties.keep_alive = Some(KeepAlive::new(interval, frame));
        });
        response
    }
}

tokio::task_local! {
    static ACTIVE_KEEP_ALIVE: (SseKeepAlive, bool);
}

pub(crate) fn pending_for(response: &Response) -> Option<(Duration, Bytes)> {
    ACTIVE_KEEP_ALIVE
        .try_with(|&(keep_alive, messages)| keep_alive.eligible(response, messages))
        .ok()
        .flatten()
}

fn is_event_stream(response: &Response) -> bool {
    response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(names_event_stream)
}

/// A media type's name is case-insensitive (RFC 9110, section 8.3.1).
pub(crate) fn names_event_stream(content_type: &str) -> bool {
    content_type
        .trim_start()
        .get(.."text/event-stream".len())
        .is_some_and(|head| head.eq_ignore_ascii_case("text/event-stream"))
}

impl SseKeepAlive {
    /// This keep-alive as a route layer: nothing is cloned or boxed per request.
    pub fn layer(self) -> SseKeepAliveLayer {
        SseKeepAliveLayer { keep_alive: self }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SseKeepAliveLayer {
    keep_alive: SseKeepAlive,
}

impl<S> Layer<S> for SseKeepAliveLayer {
    type Service = SseKeepAliveService<S>;

    fn layer(&self, inner: S) -> Self::Service {
        SseKeepAliveService {
            inner,
            keep_alive: self.keep_alive,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SseKeepAliveService<S> {
    inner: S,
    keep_alive: SseKeepAlive,
}

impl<S, E> Service<Request<Body>> for SseKeepAliveService<S>
where
    S: Service<Request<Body>, Response = Response, Error = E>,
{
    type Response = Response;
    type Error = E;
    type Future = KeepAliveFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request<Body>) -> Self::Future {
        let messages = request.uri().path() == MESSAGES_ROUTE;
        KeepAliveFuture {
            inner: self.inner.call(request),
            keep_alive: self.keep_alive,
            messages,
        }
    }
}

pin_project! {
    pub struct KeepAliveFuture<F> {
        #[pin]
        inner: F,
        keep_alive: SseKeepAlive,
        messages: bool,
    }
}

impl<F, E> Future for KeepAliveFuture<F>
where
    F: Future<Output = Result<Response, E>>,
{
    type Output = Result<Response, E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let response = std::task::ready!(ACTIVE_KEEP_ALIVE
            .sync_scope((*this.keep_alive, *this.messages), || this.inner.poll(cx),))?;
        Poll::Ready(Ok(this.keep_alive.apply(response, *this.messages)))
    }
}

pub(crate) struct KeepAlive {
    interval: Duration,
    frame: Bytes,
    last_sent: Instant,
    sent_since: bool,
    tail: SentTail,
    timer: Option<Pin<Box<Sleep>>>,
    armed: Option<Arc<TimerWaker>>,
    #[cfg(test)]
    timer_polls: usize,
}

impl KeepAlive {
    fn new(interval: Duration, frame: Bytes) -> Self {
        Self {
            interval,
            frame,
            last_sent: Instant::now(),
            sent_since: false,
            tail: SentTail::default(),
            timer: None,
            armed: None,
            #[cfg(test)]
            timer_polls: 0,
        }
    }

    pub(crate) fn frame_out(&mut self, data: &[u8]) {
        note_sent(&mut self.tail, data);
        self.sent_since = true;
    }

    pub(crate) fn poll_silence(&mut self, cx: &mut Context<'_>) -> Poll<Bytes> {
        if std::mem::take(&mut self.sent_since) {
            self.last_sent = Instant::now();
        }
        // A timer takes its waker again at every poll and a flowing stream is quiet behind every
        // frame, so the timer is asked under a waker of its own, and again only once that waker
        // was woken.
        let armed = match &self.armed {
            Some(armed) if armed.task.will_wake(cx.waker()) => armed,
            _ => &*self.armed.insert(Arc::new(TimerWaker {
                woke: AtomicBool::new(true),
                task: cx.waker().clone(),
            })),
        };
        if !armed.takes_wake() {
            return Poll::Pending;
        }
        let waker = Waker::from(Arc::clone(armed));
        let cx = &mut Context::from_waker(&waker);
        let first_due = self.last_sent + self.interval;
        let timer = self
            .timer
            .get_or_insert_with(|| Box::pin(tokio::time::sleep_until(first_due)));
        loop {
            #[cfg(test)]
            {
                self.timer_polls += 1;
            }
            if timer.as_mut().poll(cx).is_pending() {
                return Poll::Pending;
            }
            let now = Instant::now();
            let due = self.last_sent + self.interval;
            if now < due {
                timer.as_mut().reset(due);
            } else if on_frame_boundary(self.tail.as_slice()) {
                self.last_sent = now;
                timer.as_mut().reset(now + self.interval);
                // A fired timer owes its old waker nothing: the next quiet poll asks it.
                self.armed = None;
                return Poll::Ready(self.frame.clone());
            } else {
                timer.as_mut().reset(now + self.interval);
            }
        }
    }
}

struct TimerWaker {
    woke: AtomicBool,
    task: Waker,
}

impl TimerWaker {
    /// The load keeps a locked write off the polls that do not ask.
    fn takes_wake(&self) -> bool {
        self.woke.load(Ordering::Acquire) && self.woke.swap(false, Ordering::AcqRel)
    }
}

impl Wake for TimerWaker {
    fn wake(self: Arc<Self>) {
        self.woke.store(true, Ordering::Release);
        self.task.wake_by_ref();
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/sse_keepalive/tests.rs"]
mod tests;
