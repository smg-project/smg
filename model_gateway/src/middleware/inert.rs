//! Keeps optional layers in the one `route_layer` stack, as each call adds a boxed level per
//! request. `option_layer` would widen the error to `BoxError`, past axum's `Into<Infallible>`.

use std::{
    convert::Infallible,
    task::{Context, Poll},
};

use axum::{extract::Request, response::Response};
use futures_util::future::Either;
use tower::{Layer, Service};

/// An optional layer: `Some` wraps the inner service in the layer's service, `None` leaves the
/// inner service untouched.
#[derive(Clone)]
pub struct InertLayer<L>(pub Option<L>);

impl<S, L> Layer<S> for InertLayer<L>
where
    L: Layer<S>,
{
    type Service = InertService<S, L::Service>;

    fn layer(&self, inner: S) -> Self::Service {
        match &self.0 {
            Some(layer) => InertService::Active(layer.layer(inner)),
            None => InertService::Through(inner),
        }
    }
}

/// The service of an [`InertLayer`]: the inner service as it is, or the configured layer's service
/// around it.
#[derive(Clone)]
pub enum InertService<S, A> {
    Through(S),
    Active(A),
}

impl<S, A> Service<Request> for InertService<S, A>
where
    S: Service<Request, Response = Response, Error = Infallible>,
    A: Service<Request, Response = Response, Error = Infallible>,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Either<S::Future, A::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        match self {
            Self::Through(inner) => inner.poll_ready(cx),
            Self::Active(active) => active.poll_ready(cx),
        }
    }

    fn call(&mut self, request: Request) -> Self::Future {
        match self {
            Self::Through(inner) => Either::Left(inner.call(request)),
            Self::Active(active) => Either::Right(active.call(request)),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/inert/tests.rs"]
mod tests;
