use std::{
    collections::VecDeque,
    future::Future,
    ops::ControlFlow,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use futures::{stream::SelectAll, Stream};
use tokio::sync::oneshot;
use tonic::Status;

use crate::{
    metrics::{ChoiceMetrics, RequestMetrics},
    requests::{CancelReason, Registration, SHUTDOWN_MESSAGE},
};

pub(crate) trait Choice:
    HeldTerminal + Stream<Item = Result<<Self as HeldTerminal>::Response, Status>> + Unpin
{
    /// `None` once the choice has already ended; dropping the engine stream aborts the engine side.
    fn abort(&mut self) -> Option<Result<Self::Response, Status>>;
}

/// A choice of a request's stream as a shutdown sees it: it may already hold its terminal
/// (the engine finished it on the tick before, or a stop string matched, and the `Complete`
/// waits for the next poll), still be open, or have ended.
pub(crate) trait HeldTerminal {
    type Response;
    /// Takes the terminal this choice already holds; `None` if still open (left as it is)
    /// or already ended.
    fn finished(&mut self) -> Option<Result<Self::Response, Status>>;
    /// Whether the choice is neither ended nor holding its terminal.
    fn is_open(&self) -> bool;
}

fn collect_terminals<C: Stream + Unpin, R>(
    choices: &mut Choices<C>,
    mut take: impl FnMut(&mut C) -> Option<Result<R, Status>>,
) -> (VecDeque<R>, Option<Status>) {
    let mut responses = VecDeque::new();
    let mut error = None;
    for choice in choices.iter_mut() {
        match take(choice) {
            Some(Ok(response)) => responses.push_back(response),
            Some(Err(status)) if error.is_none() => error = Some(status),
            Some(Err(_)) | None => {}
        }
    }
    (responses, error)
}

/// What a shutdown yields for a request's choices, in this order: every terminal a choice
/// already holds, the first error a held terminal returned, then whether a choice was still open
/// (only then, absent that error, does the stream end with a shutdown status), before dropping
/// the choices. Taking the terminals first keeps the completion of a request the engine finished
/// on the tick before.
pub(crate) fn settle_shutdown<C: HeldTerminal + Stream + Unpin>(
    choices: &mut Choices<C>,
) -> (VecDeque<C::Response>, Option<Status>, bool) {
    let (finished, error) = collect_terminals(choices, HeldTerminal::finished);
    let cut = choices.iter().any(HeldTerminal::is_open);
    choices.clear();
    (finished, error, cut)
}

/// Poll the engine stream behind a choice. `Continue` carries the engine's next item;
/// `Break` carries what the choice's `poll_next` returns instead: pending, the end of
/// the stream, or its error. The engine stream is dropped on the last two, so the choice
/// stays ended, and the error is recorded on `metrics`.
pub(crate) fn poll_engine_item<S, T, R>(
    inner: &mut Option<S>,
    metrics: &mut ChoiceMetrics,
    cx: &mut Context<'_>,
) -> ControlFlow<Poll<Option<Result<R, Status>>>, T>
where
    S: Stream<Item = Result<T, Status>> + Unpin,
{
    let Some(stream) = inner.as_mut() else {
        return ControlFlow::Break(Poll::Ready(None));
    };
    match Pin::new(stream).poll_next(cx) {
        Poll::Pending => ControlFlow::Break(Poll::Pending),
        Poll::Ready(None) => {
            *inner = None;
            ControlFlow::Break(Poll::Ready(None))
        }
        Poll::Ready(Some(Err(status))) => {
            *inner = None;
            metrics.failed(status.code());
            ControlFlow::Break(Poll::Ready(Some(Err(status))))
        }
        Poll::Ready(Some(Ok(item))) => ControlFlow::Continue(item),
    }
}

/// A single choice is polled in place because the `SelectAll` merge allocates and re-queues per
/// item.
pub(crate) enum Choices<C> {
    One(Option<C>),
    Many(SelectAll<C>),
}

impl<C: Stream + Unpin> Choices<C> {
    pub(crate) fn new() -> Self {
        Self::One(None)
    }

    pub(crate) fn push(&mut self, choice: C) {
        match self {
            Self::Many(many) => many.push(choice),
            Self::One(None) => *self = Self::One(Some(choice)),
            Self::One(first) => {
                let mut many = SelectAll::new();
                if let Some(first) = first.take() {
                    many.push(first);
                }
                many.push(choice);
                *self = Self::Many(many);
            }
        }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &C> {
        match self {
            Self::One(choice) => ChoicesIter::One(choice.iter()),
            Self::Many(many) => ChoicesIter::Many(many.iter()),
        }
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut C> {
        match self {
            Self::One(choice) => ChoicesIter::One(choice.iter_mut()),
            Self::Many(many) => ChoicesIter::Many(many.iter_mut()),
        }
    }

    /// Drop every choice, which aborts their engine side.
    pub(crate) fn clear(&mut self) {
        match self {
            Self::One(choice) => *choice = None,
            Self::Many(many) => many.clear(),
        }
    }
}

enum ChoicesIter<A, B> {
    One(A),
    Many(B),
}

impl<A: Iterator, B: Iterator<Item = A::Item>> Iterator for ChoicesIter<A, B> {
    type Item = A::Item;

    fn next(&mut self) -> Option<A::Item> {
        match self {
            Self::One(iter) => iter.next(),
            Self::Many(iter) => iter.next(),
        }
    }
}

impl<C: Stream + Unpin> Stream for Choices<C> {
    type Item = C::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<C::Item>> {
        match self.get_mut() {
            Self::One(choice) => {
                let Some(stream) = choice.as_mut() else {
                    return Poll::Ready(None);
                };
                let polled = Pin::new(stream).poll_next(cx);
                if matches!(polled, Poll::Ready(None)) {
                    *choice = None;
                }
                polled
            }
            Self::Many(many) => Pin::new(many).poll_next(cx),
        }
    }
}

pub(crate) struct RequestStream<C: Choice, H = ()> {
    choices: Choices<C>,
    cancel: oneshot::Receiver<CancelReason>,
    aborted: Option<VecDeque<C::Response>>,
    error: Option<Status>,
    metrics: Arc<RequestMetrics>,
    _registration: Registration,
    _held: H,
}

impl<C: Choice> RequestStream<C> {
    pub(crate) fn new(
        choices: Choices<C>,
        cancel: oneshot::Receiver<CancelReason>,
        registration: Registration,
        metrics: Arc<RequestMetrics>,
    ) -> Self {
        Self {
            choices,
            cancel,
            aborted: None,
            error: None,
            metrics,
            _registration: registration,
            _held: (),
        }
    }

    pub(crate) fn holding<H>(self, held: H) -> RequestStream<C, H> {
        RequestStream {
            choices: self.choices,
            cancel: self.cancel,
            aborted: self.aborted,
            error: self.error,
            metrics: self.metrics,
            _registration: self._registration,
            _held: held,
        }
    }
}

impl<C: Choice, H: Unpin> Stream for RequestStream<C, H>
where
    C::Response: Unpin,
{
    type Item = Result<C::Response, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(aborted) = this.aborted.as_mut() {
                if let Some(response) = aborted.pop_front() {
                    return Poll::Ready(Some(Ok(response)));
                }
                return Poll::Ready(this.error.take().map(|status| {
                    this.metrics.failed(status.code());
                    Err(status)
                }));
            }
            // An `Abort` RPC ends each open choice with `finish_reason = "abort"` as the Python
            // servicer does; a shutdown with the request open ends with UNAVAILABLE, so the Router
            // counts it as a worker failure.
            if let Poll::Ready(reason) = Pin::new(&mut this.cancel).poll(cx) {
                if reason == Ok(CancelReason::Shutdown) {
                    // A choice finished before this poll keeps its completion; only a choice still
                    // open is cut, and only then does the stream end with the status.
                    let (finished, error, cut) = settle_shutdown(&mut this.choices);
                    this.aborted = Some(finished);
                    if cut {
                        this.metrics.cut();
                    }
                    this.error =
                        error.or_else(|| cut.then(|| Status::unavailable(SHUTDOWN_MESSAGE)));
                    continue;
                }
                // A dropped sender (registry entry gone) is treated as an abort.
                let (aborted, error) = collect_terminals(&mut this.choices, C::abort);
                this.choices.clear();
                this.aborted = Some(aborted);
                this.error = error;
                continue;
            }
            return Pin::new(&mut this.choices).poll_next(cx);
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/stream/tests.rs"]
mod tests;
