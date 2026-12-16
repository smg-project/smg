//! The one body wrapper of the HTTP edge.
//!
//! Four layers of the server's stack have a duty that outlives the handler
//! and ends with the response body: the HTTP metrics layer (the in-flight
//! guard, the response counted once its outcome is known), the request-span
//! layer (the span kept open until the body ends, the client-close line of
//! the access log), the admission layer (the permit held until the body
//! ends) and the SSE keep-alive (a frame after an interval of silence). Each
//! used to wrap the body in a boxed `Body` type of its own, so a streamed
//! frame crossed four boxed `poll_frame`s, and two of them evaluated the
//! "has the body ended" rule. The body is wrapped once instead: `EdgeBody`,
//! built by the metrics layer, the outermost of the four, which wraps every
//! response. The layers inside hand it what they used to keep in their own
//! wrappers through the response's extensions (`BodyDuties`) and wrap
//! nothing themselves.
//!
//! The hand-over rides on the response's extensions, so it holds across the
//! layers that keep them. A layer between a producer and the edge that
//! built the response again from scratch (the WASM middleware's reject and
//! modify phases did, with `Response::builder()`) dropped the duties handed
//! so far with the old response: the permit and the keep-alive ended there,
//! as their in-body wrappers did when such a layer drained the old body, and
//! the span closed with the head (`BodyDuties`' drop). A layer that replaces
//! the body but keeps the parts (the Messages error envelope, the WASM hooks
//! now) keeps them. A layer that drops the parts but keeps a body whose
//! producer carried the cell (`BodyFailure::carry`) leaves the duties in
//! that cell until the body goes.
//!
//! The duties end as they did. At the body's end (its last frame, the length
//! the response declared, or an error of the body) the response is counted,
//! the in-flight guard and the permit are released and the span closes; a
//! body dropped before that is a client that closed the connection, counted
//! and logged as such; a body already complete when it reaches the edge is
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

/// An admission permit the body carries: released, by its drop, when the
/// body ends or is dropped, and told of the body's first data frame.
pub(crate) trait Permit: Send {
    /// The body's first data frame (a keep-alive frame counts) is about to go
    /// out. `false` ends the body here instead, without the frame: the
    /// priority scheduler preempted the request before its first byte. The
    /// default lets the frame pass.
    fn first_data_frame(&mut self) -> bool {
        true
    }
}

/// What the layers inside the edge hand the edge's one body wrapper.
#[derive(Default)]
pub(crate) struct BodyDuties {
    /// The admission permit: the token bucket's or the priority scheduler's.
    pub(crate) permit: Option<Box<dyn Permit>>,
    /// The wait of a placed request that an arrival of the policy spec in
    /// force may put out, until the body's first data frame. The body asks
    /// it at each quiet poll ahead of that frame, and tells it the frame
    /// ahead of the permit.
    pub(crate) placed: Option<Preemptible>,
    /// The SSE keep-alive: a frame after an interval of silence.
    pub(crate) keep_alive: Option<KeepAlive>,
    /// When the response head left the handler: the access-log layer's
    /// stamp, which the metrics layer's duration reads instead of the clock.
    pub(crate) head_at: Option<Instant>,
    /// The request span, open until the body ends, with the client-close
    /// line the access log owes if the body is dropped first.
    pub(crate) span: Option<SpanDuty>,
    /// The response's cell, when the body's producer holds it for its word
    /// on a streamed body that tells the client of a failure and then ends
    /// as planned (see [`BodyFailure`]): set by [`take`](Self::take) alone,
    /// read at the body's end, so the response counts as what the client
    /// read. Private: a word a layer handed through [`hand`](Self::hand)
    /// would be overwritten by `take`'s shared-cell arm, and a carried cell
    /// handed as well would sit inside its own mutex, a cycle only `take`
    /// breaks. [`carry`](BodyFailure::carry) is the one way in.
    failure: Option<BodyFailure>,
}

#[cfg(test)]
impl BodyDuties {
    /// The cell taken out, for the tests that read the word through it.
    pub(crate) fn take_failure(&mut self) -> Option<BodyFailure> {
        self.failure.take()
    }
}

/// The one shared cell of a response: the [`BodyDuties`] on their way out to
/// the metrics layer, and the producer's word on the body ([`BodyFailure`]).
/// `http::Extensions` holds `Clone` values only, so the duties, none of them
/// clonable, travel behind a lock, and the metrics layer takes them out
/// before the response reaches the server; the word is an atomic the
/// producer sets from the body and the edge reads at the body's end.
#[derive(Default)]
struct DutyCell {
    duties: Mutex<BodyDuties>,
    failed: AtomicBool,
}

/// The response extension that carries the [`DutyCell`].
#[derive(Clone, Default)]
struct DutySlot(Arc<DutyCell>);

impl BodyDuties {
    /// Hands the edge's body wrapper a duty through `response`'s extensions:
    /// `fill` sets it on the duties handed over so far.
    pub(crate) fn hand(response: &mut Response, fill: impl FnOnce(&mut Self)) {
        let slot = response
            .extensions_mut()
            .get_or_insert_default::<DutySlot>();
        fill(&mut slot.0.duties.lock().unwrap_or_else(PoisonError::into_inner));
    }

    /// Takes the duties handed over for `response`; none when no layer
    /// inside had one. A cell the body's producer still holds, for its word,
    /// stays shared and comes along as the duties' `failure`.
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

/// The word of a streamed body's producer that the body told the client of a
/// failure on its way out: the error event a stream the worker failed ends
/// with, before its `[DONE]`. Such a body ends with its own last frame, so
/// the frames alone say it went out in full; counted by them, a stream the
/// engine cut was a plain 200. The word lives in the response's one cell,
/// with no allocation of its own: the producer builds the cell with its
/// body, puts it on the response ([`carry`](Self::carry)) for the layers
/// outside to hand their duties into, and tells the word from the body; the
/// edge reads it once the body has ended, and the response then counts as
/// its head's status with [`BODY_FAILED_CODE`], what the client read. A body
/// with no producer's word is counted by its frames alone.
///
/// [`BODY_FAILED_CODE`]: super::metrics::BODY_FAILED_CODE
#[derive(Clone, Default)]
pub(crate) struct BodyFailure(Arc<DutyCell>);

impl BodyFailure {
    /// Makes the cell this word lives in `response`'s one: the layers
    /// outside hand their duties into it, the edge reads the word from it.
    /// A duty handed inside before this moves over.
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
        // Duties still here were taken by no edge body: the response left a
        // stack with no metrics layer outside, or a layer between the
        // producer and the edge built the response again without its
        // extensions (see the module doc). The span then closes with the
        // response head, and its close line stays unwritten rather than
        // claiming a client that closed.
        if let Some(span) = &mut self.span {
            span.unpolled();
        }
    }
}

/// The edge's response body: the handler's body and every duty that ends
/// with it, under one `poll_frame`.
pub(crate) struct EdgeBody {
    inner: Body,
    /// The in-flight guard, until the body ends.
    guard: Option<InFlightGuard>,
    tracker: Arc<InFlightRequestTracker>,
    /// The response's count in `smg_http_responses_total`, recorded once.
    outcome: ResponseOutcome,
    /// The declared length and the bytes out: the end-of-body rule.
    progress: BodyProgress,
    span: Option<SpanDuty>,
    permit: Option<Box<dyn Permit>>,
    /// The placed request's wait, until the first data frame.
    placed: Option<Preemptible>,
    keep_alive: Option<KeepAlive>,
    /// The response's cell, when the body's producer holds it for its word
    /// on how the body ended.
    failure: Option<BodyFailure>,
    /// Whether a frame was ever asked for. A body dropped before any poll is
    /// one the server never meant to send (the answer to a HEAD request), not
    /// one the client cut short.
    polled: bool,
    /// The first data frame went out: the permit's one-time hook is done.
    first_data_out: bool,
    /// Ended by the wrapper itself, on a permit that refused the first frame
    /// or on a placed request that was put out ahead of it: stays ended, the
    /// inner body is not polled again.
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
        // An already-complete body (an empty unary response) may never be
        // polled at all: it is finished now, and counted.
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

    /// The body reached its end: the response is out and counts as its
    /// head's status, or as a body that failed when its producer told the
    /// client of a failure on the way; everything held for the body goes.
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

    /// A body complete before anyone polled it: counted as the response it
    /// was, the span closed with the head, no end line (nothing streamed).
    fn finished_unpolled(&mut self) {
        self.release();
        self.outcome.completed();
        if let Some(span) = &mut self.span {
            span.ended(0);
        }
        self.permit = None;
        self.keep_alive = None;
    }

    /// The body failed after its head: the response ends here, truncated,
    /// counted as its head's status with the failure named, and logged.
    fn failed(&mut self, error: &axum::Error) {
        self.release();
        self.outcome.body_failed();
        if let Some(span) = &mut self.span {
            span.failed(error, self.progress.sent());
        }
        self.permit = None;
        self.keep_alive = None;
    }

    /// A data frame is about to go out: whether the placed request's wait
    /// and the permit let it. Only the first one is asked about.
    fn data_frame_allowed(&mut self) -> bool {
        if self.first_data_out {
            return true;
        }
        self.first_data_out = true;
        // Put out ahead of this frame, the request's body goes here: the
        // placement ends with it, and that end hands the request's room on.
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

    /// Preempted before its first byte: the body ends here, without the
    /// frame, and stays ended.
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
        // `Body` is `Unpin` (it is `UnsyncBoxBody`), and so is everything
        // else held here, so `get_mut` is sound.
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
                // At its end: the last frame, or the declared length out.
                // Under the http_body contract a consumer may stop polling
                // there and never ask for the None (an HTTP/1.1 server stops
                // at the declared length).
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
                // Put out while its first frame is awaited: the body goes
                // here, and the end of its placement hands the room on.
                let put_out = |placed: &Preemptible| pin!(placed.preempted()).poll(cx).is_ready();
                if this.placed.as_ref().is_some_and(put_out) {
                    this.inner = Body::empty();
                    this.placed = None;
                    return this.end_before_first_byte();
                }
                // The body is quiet: the keep-alive's turn, when there is one.
                let Some(keep_alive) = &mut this.keep_alive else {
                    return Poll::Pending;
                };
                let frame = ready!(keep_alive.poll_silence(cx));
                if !this.data_frame_allowed() {
                    return this.end_before_first_byte();
                }
                // The keep-alive's bytes reach the client like any frame's:
                // counted in the access log's bytes, as they were. A
                // keep-alive rides only a body with no declared length, so
                // this is never the body's end.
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
            // Dropped before its end: the server stopped writing the body
            // because the client closed the connection.
            self.outcome.client_closed();
            if let Some(span) = &mut self.span {
                span.client_closed(self.progress.sent());
            }
        } else {
            // A body that was never polled was not cut short; it counts as
            // the response it was.
            self.outcome.completed();
            if let Some(span) = &mut self.span {
                span.dropped_unpolled();
            }
        }
        // The permit, held this long, goes with the fields.
    }
}

/// What the metrics layer does to a response, for the tests of the layers
/// that hand it a duty: the duties taken out and the body wrapped once.
#[cfg(test)]
pub(crate) fn at_the_edge(mut response: Response) -> Response {
    let tracker = InFlightRequestTracker::new();
    let guard = tracker.track();
    let mut outcome = ResponseOutcome::pending(
        super::metrics::PathLabel::Static("/test"),
        "GET",
        super::request_start::clock_now(),
    );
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
