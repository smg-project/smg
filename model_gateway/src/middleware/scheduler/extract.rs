//! Handler-side preemption integration.
//!
//! `priority_admission_middleware` inserts the admission cancel token into
//! request extensions. Long-running handlers opt into preemption by taking a
//! `PreemptionGuard` extractor and running their upstream work through
//! [`PreemptionGuard::guard`], which races the work against the token: if the
//! request is preempted before the response is produced, the work future is
//! dropped (cancelling the upstream call) and a `Preempted` response is
//! returned instead.
//!
//! Once a streaming response has been produced, preemption is handled by the
//! response body wrapper (see `middleware/edge_body.rs`), not here — so `guard`
//! only needs to cover the pre-response window, which is exactly the pre-TTFT
//! window a preemption victim sits in.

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

/// Infallible extractor for the per-request preemption token. In priority
/// mode the admission middleware inserts the token; in legacy mode it is
/// absent and the guard holds none, so wrapped handlers run their work as
/// they would unguarded. (A fresh token in its place was one allocation per
/// request that nothing could ever cancel.)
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
    /// The request's token where the admission layer put one; none otherwise
    /// (legacy admission). What the extractor reads, for a layer that holds
    /// the request itself.
    pub fn from_extensions(extensions: &Extensions) -> Self {
        Self(extensions.get::<CancellationToken>().cloned())
    }

    /// Run `fut`, returning its response — unless the request is preempted
    /// first, in which case `fut` is dropped (cancelling the upstream call)
    /// and a `Preempted` response is returned. Not an `async fn`, whose
    /// future would hold `fut` twice: the argument and the copy it polls.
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
    /// [`PreemptionGuard::guard`]'s future: the work, polled in place beside the token's wait.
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
            // Preempted, now or at an earlier poll: the work is dropped before the answer.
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
