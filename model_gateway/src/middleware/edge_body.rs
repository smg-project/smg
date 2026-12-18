//! The one body wrapper of the HTTP edge.
//!
//! Four layers have a duty that ends with the response body: metrics (in-flight guard, response
//! count), request span (open until the body ends, plus the access log's client-close line),
//! admission (permit held until the body ends) and SSE keep-alive. `EdgeBody`, built by the
//! metrics layer (the outermost of the four; it wraps every response), is the one wrapper: the
//! inner layers hand it their duties through the response's extensions (`BodyDuties`).
//!
//! The hand-over holds across layers that keep the extensions:
//! - A layer between a producer and the edge that rebuilds the response from scratch (for example
//!   with `Response::builder()`) drops the duties handed so far with the old response: the permit
//!   and keep-alive end there and the span closes with the head (`BodyDuties`' drop).
//! - A layer that replaces the body but keeps the parts (the Messages error envelope, the WASM
//!   hooks) keeps the duties.
//! - A layer that drops the parts but keeps a body whose producer carried the cell
//!   (`BodyFailure::carry`) leaves the duties in that cell until the body goes.
//!
//! At the body's end (last frame, declared length, or body error) the response is counted, the
//! guard and permit are released and the span closes. A body dropped before that is a client that
//! closed the connection, counted and logged as such. A body already complete at the edge is
//! finished at once, as it may never be polled.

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
    response::Response,
};
use http_body::{Body as HttpBody, Frame, SizeHint};
use smg_grand_central::engine::Preemptible;

use super::{
    logging::SpanDuty,
    metrics::{BodyProgress, ResponseOutcome},
    sse_keepalive::KeepAlive,
};
use crate::observability::{
    inflight_tracker::{InFlightGuard, InFlightRequestTracker},
    metrics::Metrics,
};

/// An admission permit the body carries: released by its drop when the body ends or is dropped,
/// and told of the body's first data frame.
pub(crate) trait Permit: Send {
    /// The body's first data frame (a keep-alive frame counts) is about to go out. `false` ends
    /// the body here instead, without the frame: the priority scheduler preempted the request
    /// before its first byte. The default lets the frame pass.
    fn first_data_frame(&mut self) -> bool {
        true
    }
}

/// What the layers inside the edge hand the edge's one body wrapper.
#[derive(Default)]
pub(crate) struct BodyDuties {
    /// The admission permit: the token bucket's or the priority scheduler's.
    pub(crate) permit: Option<Box<dyn Permit>>,
    /// A placed request's wait, which an arrival of the policy spec in force may preempt until
    /// the first data frame: asked at each quiet poll before it, `commit`ted ahead of the permit.
    pub(crate) placed: Option<Preemptible>,
    pub(crate) keep_alive: Option<KeepAlive>,
    /// When the response head left the handler: the access-log layer's stamp, which the metrics
    /// layer's duration reads instead of the clock.
    pub(crate) head_at: Option<Instant>,
    /// The request span, open until the body ends, with the client-close line the access log
    /// owes if the body is dropped first.
    pub(crate) span: Option<SpanDuty>,
    /// The response's cell, when the producer holds it for its word ([`BodyFailure`]); set by
    /// [`take`](Self::take) alone, read at the body's end. Private: a word handed through
    /// [`hand`](Self::hand) would be overwritten by `take`'s shared-cell arm, and a carried cell
    /// handed too would sit inside its own mutex, a cycle only `take` breaks.
    /// [`carry`](BodyFailure::carry) is the one way in.
    failure: Option<BodyFailure>,
}

#[cfg(test)]
impl BodyDuties {
    /// The cell taken out, for the tests that read the word through it.
    pub(crate) fn take_failure(&mut self) -> Option<BodyFailure> {
        self.failure.take()
    }
}

/// The one shared cell of a response: the [`BodyDuties`] on their way to the metrics layer and
/// the producer's word on the body ([`BodyFailure`]). `http::Extensions` holds `Clone` values
/// only, so the duties (none clonable) travel behind a lock; the metrics layer takes them out
/// before the response reaches the server.
#[derive(Default)]
struct DutyCell {
    duties: Mutex<BodyDuties>,
    failed: AtomicBool,
}

/// The response extension that carries the [`DutyCell`].
#[derive(Clone, Default)]
struct DutySlot(Arc<DutyCell>);

impl BodyDuties {
    /// Hands the edge's body wrapper a duty through `response`'s extensions: `fill` sets it on
    /// the duties handed over so far.
    pub(crate) fn hand(response: &mut Response, fill: impl FnOnce(&mut Self)) {
        let slot = response
            .extensions_mut()
            .get_or_insert_default::<DutySlot>();
        fill(&mut slot.0.duties.lock().unwrap_or_else(PoisonError::into_inner));
    }

    /// Takes the duties handed over for `response`; none when no layer inside had one. A cell
    /// the body's producer still holds stays shared and comes along as the duties' `failure`.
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

/// The word of a streamed body's producer that the body told the client of a failure: the
/// error event a stream the worker failed ends with, before its `[DONE]`. Such a body ends with
/// its own last frame, so its frames alone say it went out in full. The word lives in the
/// response's one cell: the producer puts the cell on the response ([`carry`](Self::carry)) and
/// tells the word from the body; the edge reads it once the body has ended and counts the
/// response as its head's status with [`BODY_FAILED_CODE`]. A body with no word is counted by
/// its frames alone.
///
/// [`BODY_FAILED_CODE`]: super::metrics::BODY_FAILED_CODE
#[derive(Clone, Default)]
pub(crate) struct BodyFailure(Arc<DutyCell>);

impl BodyFailure {
    /// Makes the cell this word lives in `response`'s one: the layers outside hand their duties
    /// into it, the edge reads the word from it. A duty handed inside before this moves over.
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

    /// The producer's word: the body ended with the client told of a failure.
    pub(crate) fn tell(&self) {
        self.0.failed.store(true, Ordering::Release);
    }

    /// Whether the producer told of a failure.
    pub(crate) fn told(&self) -> bool {
        self.0.failed.load(Ordering::Acquire)
    }
}

impl Drop for BodyDuties {
    fn drop(&mut self) {
        // Duties still here were taken by no edge body: no metrics layer outside, or a layer
        // rebuilt the response without its extensions (see the module doc). The span closes with
        // the head, its close line unwritten rather than claiming a client that closed.
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
    }
}

/// The edge's response body: the handler's body and every duty that ends with it, under one
/// `poll_frame`.
pub(crate) struct EdgeBody {
    inner: Body,
    guard: Option<InFlightGuard>,
    tracker: Arc<InFlightRequestTracker>,
    /// The response's count in `smg_http_responses_total`, recorded once.
    outcome: ResponseOutcome,
    /// The declared length and the bytes out: the end-of-body rule.
    progress: BodyProgress,
    span: Option<SpanDuty>,
    permit: Option<Box<dyn Permit>>,
    placed: Option<Preemptible>,
    keep_alive: Option<KeepAlive>,
    failure: Option<BodyFailure>,
    /// Whether a frame was ever asked for. A body dropped before any poll was never meant to
    /// be sent (the answer to a HEAD request), not cut short by the client.
    polled: bool,
    /// The first data frame went out: the permit's one-time hook is done.
    first_data_out: bool,
    /// Ended by the wrapper itself (the permit refused the first frame, or the placed request
    /// was preempted ahead of it): the inner body is not polled again.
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

    /// The body reached its end: the response counts as its head's status, or as a body that
    /// failed when its producer told the client of a failure; everything held for the body goes.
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

    /// A body complete before anyone polled it: counted as the response it was, the span closed
    /// with the head, no end line (nothing streamed).
    fn finished_unpolled(&mut self) {
        self.release();
        self.outcome.completed();
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
        self.permit = None;
        self.keep_alive = None;
    }

    /// The body failed after its head: the response ends here, truncated, counted as its
    /// head's status with the failure named, and logged.
    fn failed(&mut self, error: &axum::Error) {
        self.release();
        self.outcome.body_failed();
        if let Some(span) = &mut self.span {
            span.failed(error, self.progress.sent());
        }
        self.permit = None;
        self.keep_alive = None;
    }

    /// A data frame is about to go out: whether the placed request's wait and the permit let
    /// it. Only the first one is asked about.
    fn data_frame_allowed(&mut self) -> bool {
        if self.first_data_out {
            return true;
        }
        self.first_data_out = true;
        // Preempted ahead of this frame: the body ends here, and the end of the placement
        // hands the request's room on.
        if let Some(placed) = self.placed.take() {
            if !placed.commit() {
                self.inner = Body::empty();
                return false;
            }
        }
        self.permit
            .as_mut()
            .is_none_or(|permit| permit.first_data_frame())
    }

    /// Preempted before its first byte: the body ends here, without the frame, and stays ended.
    fn end_before_first_byte(&mut self) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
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
                    if !this.data_frame_allowed() {
                        return this.end_before_first_byte();
                    }
                    if let Some(keep_alive) = &mut this.keep_alive {
                        keep_alive.frame_out(data);
                    }
                }
                // At its end (the last frame, or the declared length out) a consumer may stop
                // polling and never ask for the None, under the http_body contract (an HTTP/1.1
                // server stops at the declared length).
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
                // Preempted while its first frame is awaited: the body ends here, and the end
                // of its placement hands the room on.
                let put_out = |placed: &Preemptible| pin!(placed.preempted()).poll(cx).is_ready();
                if this.placed.as_ref().is_some_and(put_out) {
                    this.inner = Body::empty();
                    this.placed = None;
                    return this.end_before_first_byte();
                }
                let Some(keep_alive) = &mut this.keep_alive else {
                    return Poll::Pending;
                };
                let frame = ready!(keep_alive.poll_silence(cx));
                if !this.data_frame_allowed() {
                    return this.end_before_first_byte();
                }
                // Keep-alive bytes reach the client like any frame, so the access log counts
                // them. A keep-alive rides only a body with no declared length, so this is never
                // its end.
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
            // Dropped before its end: the client closed the connection.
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
        // The permit, held this long, goes with the fields.
    }
}

/// What the metrics layer does to a response, for the tests of the layers that hand it a duty:
/// the duties taken out and the body wrapped once.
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
#[path = "../../tests/unit/middleware/edge_body/tests.rs"]
mod tests;
