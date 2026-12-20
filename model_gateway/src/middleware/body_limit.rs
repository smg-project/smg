//! Caps request bodies only: a declared `Content-Length` over the limit is refused with 413 up
//! front, and other bodies are cut at the limit by `http_body_util::Limited`.

use std::task::{Context, Poll};

use axum::{body::Body, extract::Request, http::header::CONTENT_LENGTH, response::Response};
use futures_util::future::{ready, Either, Ready};
use http_body_util::Limited;
use tower::{Layer, Service};

use super::body_timeout::request_body_too_large_response;

/// Caps every request body at the byte limit given to `new`.
#[derive(Clone, Copy, Debug)]
pub struct RequestBodyLimitLayer {
    limit: usize,
}

impl RequestBodyLimitLayer {
    pub fn new(limit: usize) -> Self {
        Self { limit }
    }
}

impl<S> Layer<S> for RequestBodyLimitLayer {
    type Service = RequestBodyLimit<S>;

    fn layer(&self, inner: S) -> Self::Service {
        RequestBodyLimit {
            inner,
            limit: self.limit,
        }
    }
}

/// The service [`RequestBodyLimitLayer`] wraps `S` in.
#[derive(Clone, Debug)]
pub struct RequestBodyLimit<S> {
    inner: S,
    limit: usize,
}

impl<S> Service<Request> for RequestBodyLimit<S>
where
    S: Service<Request, Response = Response>,
{
    type Response = Response;
    type Error = S::Error;
    type Future = Either<Ready<Result<Response, S::Error>>, S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request) -> Self::Future {
        let declared = request
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok()?.parse::<usize>().ok());
        let cap = match declared {
            Some(length) if length > self.limit => {
                return Either::Left(ready(Ok(request_body_too_large_response())));
            }
            Some(length) => length.min(self.limit),
            None => self.limit,
        };
        let request = request.map(|body| Body::new(Limited::new(body, cap)));
        Either::Right(self.inner.call(request))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/body_limit/tests.rs"]
mod tests;
