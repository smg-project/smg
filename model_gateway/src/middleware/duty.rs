use std::{
    future::Future,
    pin::Pin,
    task::{ready, Context, Poll},
};

use axum::response::Response;
use pin_project_lite::pin_project;

/// What a layer holds for one request between its arrival and the route's answer.
pub trait Duty {
    /// Called with the route's answer: does the layer's bookkeeping and returns the answer, wrapped
    /// or as it is.
    fn answered<E>(self, answer: Result<Response, E>) -> Result<Response, E>;

    /// Called instead of `answered` when the request's future is dropped before the route answers,
    /// as when the client closes the connection.
    fn unanswered(self)
    where
        Self: Sized,
    {
    }
}

pin_project! {
    /// Dropped before the answer, the duty is told so before the route's future is dropped, so the
    /// layer's word about the close comes before the route's teardown.
    pub struct DutyFuture<F, D>
    where
        D: Duty,
    {
        #[pin]
        inner: F,
        duty: Option<D>,
    }

    impl<F, D> PinnedDrop for DutyFuture<F, D>
    where
        D: Duty,
    {
        fn drop(this: Pin<&mut Self>) {
            if let Some(duty) = this.project().duty.take() {
                duty.unanswered();
            }
        }
    }
}

impl<F, D: Duty> DutyFuture<F, D> {
    pub(super) fn new(inner: F, duty: D) -> Self {
        Self {
            inner,
            duty: Some(duty),
        }
    }
}

impl<F, D, E> Future for DutyFuture<F, D>
where
    F: Future<Output = Result<Response, E>>,
    D: Duty,
{
    type Output = Result<Response, E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let answer = ready!(this.inner.poll(cx));
        Poll::Ready(match this.duty.take() {
            Some(duty) => duty.answered(answer),
            // A poll after the answer breaks the caller's contract; the
            // route's word to it passes through.
            None => answer,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/duty/tests.rs"]
mod tests;
