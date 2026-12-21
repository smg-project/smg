//! Wraps 4xx and 5xx on `/v1/messages` and subpaths, even plain text and empty bodies, in the
//! Anthropic error envelope; OpenAI's `error.code` is dropped but `x-smg-error-code` is kept.

use std::{
    convert::Infallible,
    future::Future,
    pin::Pin,
    task::{ready, Context, Poll},
};

use axum::{
    body::{Body, Bytes},
    extract::Request,
    http::{
        header::{CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, TRANSFER_ENCODING},
        HeaderMap, HeaderName, HeaderValue, StatusCode,
    },
    response::Response,
};
use futures_util::future::{BoxFuture, Either};
use openai_protocol::messages::{ErrorEnvelope, ErrorResponse};
use pin_project_lite::pin_project;
use serde_json::Value;
use tower::{Layer, Service};

use super::request_id::{generate_request_id, RequestId};

/// If an error body exceeds 1 MiB, derive the error from the status alone.
const ERROR_BODY_LIMIT: usize = 1 << 20;

const ANTHROPIC_VERSION: HeaderName = HeaderName::from_static("anthropic-version");

pub fn is_messages_route(path: &str) -> bool {
    path == "/v1/messages" || path.starts_with("/v1/messages/")
}

/// Messages paths qualify even without `anthropic-version`. Anthropic SDKs send that header
/// on every call, including model lookups and unknown paths.
pub fn wants_messages_envelope(headers: &HeaderMap, path: &str) -> bool {
    is_messages_route(path) || headers.contains_key(ANTHROPIC_VERSION)
}

/// Returns the Anthropic Messages error type for `status`, such as `timeout_error` for `504`.
pub fn messages_error_type(status: StatusCode) -> &'static str {
    match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        status if status.as_u16() == 529 => "overloaded_error",
        StatusCode::GATEWAY_TIMEOUT => "timeout_error",
        status if status.is_server_error() => "api_error",
        _ => "invalid_request_error",
    }
}

/// Keep other routes on their own futures; `axum::middleware::from_fn` would clone and box the
/// inner service and box a future on every request.
#[derive(Clone, Copy, Debug, Default)]
pub struct MessagesErrorEnvelopeLayer;

impl<S> Layer<S> for MessagesErrorEnvelopeLayer {
    type Service = MessagesErrorEnvelope<S>;

    fn layer(&self, inner: S) -> Self::Service {
        MessagesErrorEnvelope { inner }
    }
}

#[derive(Clone, Debug)]
pub struct MessagesErrorEnvelope<S> {
    inner: S,
}

impl<S> Service<Request> for MessagesErrorEnvelope<S>
where
    S: Service<Request, Response = Response, Error = Infallible>,
{
    type Response = Response;
    type Error = Infallible;
    type Future = Either<S::Future, EnvelopeFuture<S::Future>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: Request) -> Self::Future {
        if !is_messages_route(request.uri().path()) {
            return Either::Left(self.inner.call(request));
        }
        let request_id = request_id_of(&request);
        Either::Right(EnvelopeFuture {
            inner: self.inner.call(request),
            request_id: Some(request_id),
            envelope: None,
        })
    }
}

pin_project! {
    /// Passes a success of the inner future through and rewrites a `4xx` or `5xx` answer into a
    /// Messages error envelope.
    pub struct EnvelopeFuture<F> {
        #[pin]
        inner: F,
        request_id: Option<String>,
        envelope: Option<BoxFuture<'static, Response>>,
    }
}

impl<F> Future for EnvelopeFuture<F>
where
    F: Future<Output = Result<Response, Infallible>>,
{
    type Output = Result<Response, Infallible>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        if let Some(envelope) = this.envelope.as_mut() {
            return envelope.as_mut().poll(cx).map(Ok);
        }
        let Ok(response) = ready!(this.inner.poll(cx));
        if !(response.status().is_client_error() || response.status().is_server_error()) {
            return Poll::Ready(Ok(response));
        }
        let request_id = this.request_id.take().unwrap_or_default();
        let envelope = this
            .envelope
            .insert(Box::pin(into_messages_envelope(response, request_id)));
        envelope.as_mut().poll(cx).map(Ok)
    }
}

/// Returns the request's `RequestId`, or a newly generated ID when it has none.
pub fn request_id_of(request: &Request) -> String {
    request.extensions().get::<RequestId>().map_or_else(
        || generate_request_id(request.uri().path()),
        |id| id.0.clone(),
    )
}

/// Rewrites the body of `response` as a Messages error envelope carrying `request_id`, keeping its
/// status, extensions and headers such as `WWW-Authenticate` and `Retry-After`.
pub async fn into_messages_envelope(response: Response, request_id: String) -> Response {
    let (mut parts, body) = response.into_parts();
    let status = parts.status;
    let bytes = axum::body::to_bytes(body, ERROR_BODY_LIMIT)
        .await
        .unwrap_or_default();
    let error = match serde_json::from_slice::<Value>(&bytes) {
        Ok(json) => match messages_error_of(&json) {
            Some(error) => error,
            None => ErrorResponse::new(
                messages_error_type(status),
                message_of(&json).unwrap_or_else(|| reason(status)),
            ),
        },
        Err(_) => ErrorResponse::new(
            messages_error_type(status),
            text_of(&bytes).unwrap_or_else(|| reason(status)),
        ),
    };
    let envelope = ErrorEnvelope::new(error, request_id);
    let json = serde_json::to_vec(&envelope).unwrap_or_default();
    parts
        .headers
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    parts
        .headers
        .insert(CONTENT_LENGTH, HeaderValue::from(json.len()));
    parts.headers.remove(CONTENT_ENCODING);
    parts.headers.remove(TRANSFER_ENCODING);
    Response::from_parts(parts, Body::from(json))
}

fn messages_error_of(json: &Value) -> Option<ErrorResponse> {
    if json.get("type").and_then(Value::as_str) != Some("error") {
        return None;
    }
    let error = json.get("error")?;
    Some(ErrorResponse {
        error_type: error.get("type")?.as_str()?.to_string(),
        message: error.get("message")?.as_str()?.to_string(),
        details: error
            .get("details")
            .and_then(|details| serde_json::from_value(details.clone()).ok()),
    })
}

fn message_of(json: &Value) -> Option<String> {
    match json.get("error") {
        Some(Value::Object(error)) => match error.get("message") {
            Some(Value::String(message)) => Some(message.clone()),
            Some(other) => Some(other.to_string()),
            None => Some(Value::Object(error.clone()).to_string()),
        },
        Some(Value::String(message)) => Some(message.clone()),
        _ => match json.get("message") {
            Some(Value::String(message)) => Some(message.clone()),
            _ => None,
        },
    }
}

fn text_of(bytes: &Bytes) -> Option<String> {
    let text = std::str::from_utf8(bytes).ok()?.trim();
    (!text.is_empty()).then(|| text.to_string())
}

fn reason(status: StatusCode) -> String {
    status
        .canonical_reason()
        .unwrap_or("Request failed")
        .to_string()
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/messages_errors/tests.rs"]
mod tests;
