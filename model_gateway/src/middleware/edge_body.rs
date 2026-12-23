//! The one body wrapper of the HTTP edge; inner layers hand it their duties through the response's
//! extensions (`BodyDuties`). A layer that rebuilds a response without its extensions drops them:
//! the permit and keep-alive end with the head, and the span closes unpolled.

use std::{
    future::Future,
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{ready, Context, Poll},
    time::Instant,
};

use axum::{
    body::{Body, Bytes},
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        StatusCode,
    },
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use serde_json::json;

use super::{
    logging::SpanDuty,
    messages_errors::{is_messages_route, messages_error_type},
    metrics::{BodyProgress, ResponseOutcome},
    sse_keepalive::{names_event_stream, KeepAlive},
};
use crate::{
    observability::{
        inflight_tracker::{InFlightGuard, InFlightRequestTracker},
        metrics::Metrics,
    },
    routers::{
        common::placement::{PreemptDuty, PreemptRoute, PREEMPTED_CODE, PREEMPTED_MESSAGE},
        grpc::utils::stream_failure::STREAM_ERROR_TYPE,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreemptStreamKind {
    None,
    OpenAi,
    Messages,
}

impl PreemptStreamKind {
    pub(super) fn of(response: &Response, path: &str) -> Self {
        let is_sse = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(names_event_stream);
        if !response.status().is_success()
            || !is_sse
            || response.headers().contains_key(CONTENT_LENGTH)
            || response.body().size_hint().exact().is_some()
        {
            return Self::None;
        }
        if is_messages_route(path) {
            Self::Messages
        } else {
            Self::OpenAi
        }
    }

    fn error_event(self) -> Option<Bytes> {
        let frame = match self {
            Self::None => return None,
            Self::OpenAi => format!(
                "data: {}\n\n",
                json!({"error": {"message": PREEMPTED_MESSAGE, "type": STREAM_ERROR_TYPE, "code": PREEMPTED_CODE}})
            ),
            Self::Messages => format!(
                "event: error\ndata: {}\n\n",
                json!({"type": "error", "error": {"type": messages_error_type(StatusCode::SERVICE_UNAVAILABLE), "message": PREEMPTED_MESSAGE, "details": {"error_code": PREEMPTED_CODE}}})
            ),
        };
        Some(Bytes::from(frame))
    }
}

type FramePoll = Poll<Option<Result<Frame<Bytes>, axum::Error>>>;

pub(crate) trait Permit: Send {
    /// `false` ends the body here without the frame: the priority scheduler preempted the request
    /// before its first byte.
    fn first_data_frame(&mut self) -> bool {
        true
    }
}

#[derive(Default)]
pub(crate) struct BodyDuties {
    pub(crate) permit: Option<Box<dyn Permit>>,
    /// A placed request's wait, which an arrival of the policy spec in force may preempt until
    /// the first data frame: asked at each quiet poll before it, `commit`ted ahead of the permit.
    pub(crate) placed: Option<PreemptDuty>,
    pub(crate) keep_alive: Option<KeepAlive>,
    pub(crate) head_at: Option<Instant>,
    pub(crate) span: Option<SpanDuty>,
    /// Private: a failure handed through `hand` would be overwritten by `take`, and a carried cell
    /// handed too would sit inside its own mutex, a cycle only `take` breaks.
    failure: Option<BodyFailure>,
}

#[cfg(test)]
impl BodyDuties {
    pub(crate) fn take_failure(&mut self) -> Option<BodyFailure> {
        self.failure.take()
    }
}

/// `http::Extensions` holds `Clone` values only, so the duties travel behind a lock; the metrics
/// layer takes them out before the response reaches the server.
#[derive(Default)]
struct DutyCell {
    duties: Mutex<BodyDuties>,
    failed: AtomicBool,
}

#[derive(Clone, Default)]
struct DutySlot(Arc<DutyCell>);

impl BodyDuties {
    pub(crate) fn hand(response: &mut Response, fill: impl FnOnce(&mut Self)) {
        let slot = response
            .extensions_mut()
            .get_or_insert_default::<DutySlot>();
        fill(&mut slot.0.duties.lock().unwrap_or_else(PoisonError::into_inner));
    }

    pub(crate) fn take(response: &mut Response) -> Self {
        let Some(DutySlot(cell)) = response.extensions_mut().remove::<DutySlot>() else {
            return Self::default();
        };
        match Arc::try_unwrap(cell) {
            Ok(cell) => cell
                .duties
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner),
            Err(shared) => {
                let mut duties = std::mem::take(
                    &mut *shared.duties.lock().unwrap_or_else(PoisonError::into_inner),
                );
                duties.failure = Some(BodyFailure(shared));
                duties
            }
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct BodyFailure(Arc<DutyCell>);

impl BodyFailure {
    pub(crate) fn carry(&self, response: &mut Response) {
        let inside = response
            .extensions_mut()
            .insert(DutySlot(Arc::clone(&self.0)));
        if let Some(DutySlot(inside)) = inside {
            let handed =
                std::mem::take(&mut *inside.duties.lock().unwrap_or_else(PoisonError::into_inner));
            *self.0.duties.lock().unwrap_or_else(PoisonError::into_inner) = handed;
        }
    }

    pub(crate) fn tell(&self) {
        self.0.failed.store(true, Ordering::Release);
    }

    pub(crate) fn told(&self) -> bool {
        self.0.failed.load(Ordering::Acquire)
    }
}

impl Drop for BodyDuties {
    fn drop(&mut self) {
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
    }
}

pub(crate) struct EdgeBody {
    inner: Body,
    guard: Option<InFlightGuard>,
    tracker: Arc<InFlightRequestTracker>,
    outcome: ResponseOutcome,
    progress: BodyProgress,
    span: Option<SpanDuty>,
    permit: Option<Box<dyn Permit>>,
    placed: Option<PreemptDuty>,
    keep_alive: Option<KeepAlive>,
    failure: Option<BodyFailure>,
    preempt_stream: PreemptStreamKind,
    /// Whether a frame was ever asked for. A body dropped before any poll was never meant to
    /// be sent (the answer to a HEAD request), not cut short by the client.
    polled: bool,
    first_data_out: bool,
    ended: bool,
}

impl EdgeBody {
    pub(super) fn new(
        inner: Body,
        guard: InFlightGuard,
        tracker: Arc<InFlightRequestTracker>,
        outcome: ResponseOutcome,
        progress: BodyProgress,
        mut duties: BodyDuties,
        preempt_stream: PreemptStreamKind,
    ) -> Self {
        let mut body = Self {
            inner,
            guard: Some(guard),
            tracker,
            outcome,
            progress,
            span: duties.span.take(),
            permit: duties.permit.take(),
            placed: duties.placed.take(),
            keep_alive: duties.keep_alive.take(),
            failure: duties.failure.take(),
            preempt_stream,
            polled: false,
            first_data_out: false,
            ended: false,
        };
        // An already-complete body (an empty unary response) may never be polled: finish it now.
        if body.inner.is_end_stream() {
            body.finished_unpolled();
        }
        body
    }

    fn release(&mut self) {
        if let Some(guard) = self.guard.take() {
            // Drop before reading len() so the gauge reflects the decrement.
            drop(guard);
            Metrics::set_http_connections_active(self.tracker.len());
        }
    }

    fn finished(&mut self) {
        self.release();
        if self.failure.as_ref().is_some_and(BodyFailure::told) {
            self.outcome.body_failed();
        } else {
            self.outcome.completed();
        }
        if let Some(span) = &mut self.span {
            span.ended(self.progress.sent());
        }
        self.placed = None;
        self.permit = None;
        self.keep_alive = None;
    }

    fn finished_unpolled(&mut self) {
        self.release();
        self.outcome.completed();
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
        self.placed = None;
        self.permit = None;
        self.keep_alive = None;
    }

    fn failed(&mut self, error: &axum::Error) {
        self.release();
        self.outcome.body_failed();
        if let Some(span) = &mut self.span {
            span.failed(error, self.progress.sent());
        }
        self.placed = None;
        self.permit = None;
        self.keep_alive = None;
    }

    fn check_first_frame(&mut self) -> Option<FramePoll> {
        if self.first_data_out {
            return None;
        }
        self.first_data_out = true;
        if let Some(placed) = self.placed.take() {
            if !placed.wait.commit() {
                return Some(self.end_policy_preempted(placed.route));
            }
        }
        let allowed = self
            .permit
            .as_mut()
            .is_none_or(|permit| permit.first_data_frame());
        (!allowed).then(|| self.end_before_first_byte())
    }

    fn poll_put_out(&mut self, cx: &mut Context<'_>) -> Option<FramePoll> {
        let put_out = |placed: &PreemptDuty| pin!(placed.wait.preempted()).poll(cx).is_ready();
        if !self.placed.as_ref().is_some_and(put_out) {
            return None;
        }
        let route = self.placed.take().and_then(|placed| placed.route);
        Some(self.end_policy_preempted(route))
    }

    fn end_policy_preempted(&mut self, route: Option<PreemptRoute>) -> FramePoll {
        self.inner = Body::empty();
        self.placed = None;
        self.ended = true;
        if let Some(route) = route {
            route.record_preempted();
        }
        if let Some(event) = self.preempt_stream.error_event() {
            let frame = Frame::data(event);
            self.progress.frame_out(&frame, true);
            self.release();
            self.outcome.body_failed();
            if let Some(span) = &mut self.span {
                span.ended(self.progress.sent());
            }
            self.permit = None;
            self.keep_alive = None;
            return Poll::Ready(Some(Ok(frame)));
        }
        let error = axum::Error::new(std::io::Error::new(
            std::io::ErrorKind::ConnectionAborted,
            PREEMPTED_MESSAGE,
        ));
        self.failed(&error);
        Poll::Ready(Some(Err(error)))
    }

    fn end_before_first_byte(&mut self) -> FramePoll {
        self.ended = true;
        self.finished();
        Poll::Ready(None)
    }
}

impl HttpBody for EdgeBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        // `Body` is `Unpin` (it is `UnsyncBoxBody`), and so is everything else held here, so
        // `get_mut` is sound.
        let this = self.get_mut();
        this.polled = true;
        if this.ended {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    if data.is_empty() {
                        if let Some(ended) = this.poll_put_out(cx) {
                            return ended;
                        }
                    } else {
                        if let Some(ended) = this.check_first_frame() {
                            return ended;
                        }
                        if let Some(keep_alive) = &mut this.keep_alive {
                            keep_alive.frame_out(data);
                        }
                    }
                }
                // At its end a consumer may stop polling and never ask for the None, under the
                // http_body contract (an HTTP/1.1 server stops at the declared length).
                if this.progress.frame_out(&frame, this.inner.is_end_stream()) {
                    this.finished();
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(None) => {
                this.finished();
                Poll::Ready(None)
            }
            Poll::Ready(Some(Err(error))) => {
                this.failed(&error);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Pending => {
                if let Some(ended) = this.poll_put_out(cx) {
                    return ended;
                }
                let Some(keep_alive) = &mut this.keep_alive else {
                    return Poll::Pending;
                };
                let frame = ready!(keep_alive.poll_silence(cx));
                if let Some(ended) = this.check_first_frame() {
                    return ended;
                }
                let frame = Frame::data(frame);
                if this.progress.frame_out(&frame, false) {
                    this.finished();
                }
                Poll::Ready(Some(Ok(frame)))
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.ended || self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for EdgeBody {
    fn drop(&mut self) {
        self.release();
        if self.polled {
            self.outcome.client_closed();
            if let Some(span) = &mut self.span {
                span.client_closed(self.progress.sent());
            }
        } else {
            self.outcome.completed();
            if let Some(span) = &mut self.span {
                span.unpolled();
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn at_the_edge(mut response: Response) -> Response {
    let tracker = InFlightRequestTracker::new();
    let guard = tracker.track();
    let mut outcome = ResponseOutcome::pending(super::metrics::PathLabel::Static("/test"));
    outcome.head(&mut response);
    let progress = BodyProgress::new(&response);
    let preempt_stream = PreemptStreamKind::of(&response, outcome.path());
    let duties = BodyDuties::take(&mut response);
    response.map(|body| {
        Body::new(EdgeBody::new(
            body,
            guard,
            tracker,
            outcome,
            progress,
            duties,
            preempt_stream,
        ))
    })
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/edge_body/tests.rs"]
mod tests;
