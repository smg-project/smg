use std::{
    convert::Infallible,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use axum::{
    extract::FromRequestParts,
    http::{request::Parts, Extensions},
    response::{IntoResponse, Response},
};
use pin_project_lite::pin_project;
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};

use super::SchedulerError;

/// Infallible extractor for the per-request preemption token.
#[derive(Clone, Default)]
pub struct PreemptionGuard(Option<CancellationToken>);

impl<S> FromRequestParts<S> for PreemptionGuard
where
    S: Send + Sync,
{
    type Rejection = Infallible;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Infallible> {
        Ok(Self::from_extensions(&parts.extensions))
    }
}

impl PreemptionGuard {
    /// Takes the preemption token the admission layer put in `extensions`, if any.
    pub fn from_extensions(extensions: &Extensions) -> Self {
        Self(extensions.get::<CancellationToken>().cloned())
    }

    /// Not an `async fn`, whose future would hold `fut` twice: the argument and the copy it polls.
    pub fn guard<F>(self, fut: F) -> impl Future<Output = Response>
    where
        F: Future<Output = Response>,
    {
        Guarded {
            work: Some(fut),
            cancelled: self.0.map(CancellationToken::cancelled_owned),
        }
    }
}

pin_project! {
    struct Guarded<F> {
        #[pin]
        work: Option<F>,
        #[pin]
        cancelled: Option<WaitForCancellationFutureOwned>,
    }
}

impl<F> Future for Guarded<F>
where
    F: Future<Output = Response>,
{
    type Output = Response;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Response> {
        let mut this = self.project();
        // The token is asked first: a preempted request's body ends at the
        // edge ahead of its first byte, whatever answer its work has ready.
        let preempted = this
            .cancelled
            .as_pin_mut()
            .is_some_and(|cancelled| cancelled.poll(cx).is_ready());
        match this.work.as_mut().as_pin_mut() {
            Some(work) if !preempted => work.poll(cx),
            _ => {
                this.work.set(None);
                Poll::Ready(SchedulerError::Preempted.into_response())
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/extract/tests.rs"]
mod tests;
