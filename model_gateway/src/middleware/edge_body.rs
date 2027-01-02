//! The one body wrapper of the HTTP edge; inner layers hand it their duties through the response's
//! extensions (`BodyDuties`). Keep the parts when rebuilding the same answer. For a different
//! answer use `BodyDuties::replace`: only the delivery lifetime follows the replacement.

use std::{
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, PoisonError,
    },
    task::{ready, Context, Poll},
    time::Instant,
};

use axum::{
    body::{Body, Bytes},
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use smg_worker::dispatch::Delivery;

use super::{
    logging::SpanDuty,
    metrics::{BodyProgress, ResponseOutcome},
    sse_keepalive::KeepAlive,
};
use crate::observability::{
    inflight_tracker::{InFlightGuard, InFlightRequestTracker},
    metrics::Metrics,
};

pub(crate) trait Permit: Send {
    /// `false` ends the body here without the frame: the priority scheduler preempted the request
    /// before its first byte.
    fn first_data_frame(&mut self) -> bool {
        true
    }
}

#[derive(Default)]
pub(crate) struct BodyDuties {
    delivery: Option<Delivery>,
    pub(crate) permit: Option<Box<dyn Permit>>,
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

    pub(crate) fn hold_for_delivery(response: &mut Response, delivery: Delivery) {
        Self::hand(response, |duties| duties.delivery = Some(delivery));
    }

    /// Discard the old head and its body-specific duties. Never carry the old producer's
    /// failure cell, admission decision, timers or span into the new response.
    pub(crate) fn replace(parts: http::response::Parts, mut replacement: Response) -> Response {
        if let Some(slot) = parts.extensions.get::<DutySlot>() {
            let delivery = slot
                .0
                .duties
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .delivery
                .take();
            if let Some(delivery) = delivery {
                Self::hold_for_delivery(&mut replacement, delivery);
            }
        }
        replacement
    }

    pub(crate) fn take(response: &mut Response) -> Self {
        let Some(DutySlot(cell)) = response.extensions_mut().remove::<DutySlot>() else {
            return Self::default();
        };
        match Arc::try_unwrap(cell) {
            Ok(cell) => {
                let failed = cell.failed.load(Ordering::Acquire);
                let mut duties = cell
                    .duties
                    .into_inner()
                    .unwrap_or_else(PoisonError::into_inner);
                if failed {
                    let word = BodyFailure::default();
                    word.tell();
                    duties.failure = Some(word);
                }
                duties
            }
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
    inner: Option<Body>,
    delivery: Option<Delivery>,
    guard: Option<InFlightGuard>,
    tracker: Arc<InFlightRequestTracker>,
    outcome: ResponseOutcome,
    progress: BodyProgress,
    span: Option<SpanDuty>,
    permit: Option<Box<dyn Permit>>,
    keep_alive: Option<KeepAlive>,
    failure: Option<BodyFailure>,
    /// Whether a frame was ever asked for. A body dropped before any poll was never meant to
    /// be sent (the answer to a HEAD request), not cut short by the client.
    polled: bool,
    first_data_out: bool,
}

impl EdgeBody {
    pub(super) fn new(
        inner: Body,
        guard: InFlightGuard,
        tracker: Arc<InFlightRequestTracker>,
        outcome: ResponseOutcome,
        progress: BodyProgress,
        mut duties: BodyDuties,
    ) -> Self {
        let mut body = Self {
            inner: Some(inner),
            delivery: duties.delivery.take(),
            guard: Some(guard),
            tracker,
            outcome,
            progress,
            span: duties.span.take(),
            permit: duties.permit.take(),
            keep_alive: duties.keep_alive.take(),
            failure: duties.failure.take(),
            polled: false,
            first_data_out: false,
        };
        // An already-complete body (an empty unary response) may never be polled: finish it now.
        if body.is_end_stream() {
            body.finished_unpolled();
        }
        body
    }

    fn release(&mut self) {
        self.delivery = None;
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
        self.permit = None;
        self.keep_alive = None;
    }

    fn finished_unpolled(&mut self) {
        self.release();
        if self.failure.as_ref().is_some_and(BodyFailure::told) {
            self.outcome.body_failed();
        } else {
            self.outcome.completed();
        }
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
        self.permit = None;
        self.keep_alive = None;
    }

    fn failed(&mut self, error: &axum::Error) {
        self.release();
        self.outcome.body_failed();
        if let Some(span) = &mut self.span {
            span.failed(error, self.progress.sent());
        }
        self.permit = None;
        self.keep_alive = None;
    }

    fn data_frame_allowed(&mut self) -> bool {
        if self.first_data_out {
            return true;
        }
        self.first_data_out = true;
        self.permit
            .as_mut()
            .is_none_or(|permit| permit.first_data_frame())
    }

    fn end_before_first_byte(&mut self) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        // Close the relay receiver now, even if the consumer retains this ended wrapper.
        self.inner = None;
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
        let Some(inner) = &mut this.inner else {
            return Poll::Ready(None);
        };
        match Pin::new(inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    if !this.data_frame_allowed() {
                        return this.end_before_first_byte();
                    }
                    if let Some(keep_alive) = &mut this.keep_alive {
                        keep_alive.frame_out(data);
                    }
                }
                // At its end a consumer may stop polling and never ask for the None, under the
                // http_body contract (an HTTP/1.1 server stops at the declared length).
                if this.progress.frame_out(&frame, this.is_end_stream()) {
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
                let Some(keep_alive) = &mut this.keep_alive else {
                    return Poll::Pending;
                };
                let frame = ready!(keep_alive.poll_silence(cx));
                if !this.data_frame_allowed() {
                    return this.end_before_first_byte();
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
        self.inner.as_ref().is_none_or(HttpBody::is_end_stream)
    }

    fn size_hint(&self) -> SizeHint {
        self.inner
            .as_ref()
            .map_or_else(|| SizeHint::with_exact(0), HttpBody::size_hint)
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
    let duties = BodyDuties::take(&mut response);
    response.map(|body| {
        Body::new(EdgeBody::new(
            body, guard, tracker, outcome, progress, duties,
        ))
    })
}

#[cfg(test)]
pub(crate) use tests::{attach_worker_drain, fenced_response_permit, read_buffered_at_edge};

#[cfg(test)]
#[path = "../../tests/unit/middleware/edge_body/tests.rs"]
mod tests;
