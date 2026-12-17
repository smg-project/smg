//! Use the first value of the first configured header present. Generate an OpenAI-compatible ID
//! if absent, unreadable as text or rejected by `is_acceptable_inbound_id`. Never echo or log a
//! rejected ID. Replace all values of the selected header so workers receiving it see the gateway's
//! ID. Store it in the [`RequestId`] extension and echo it in `x-request-id`.
//!
//! Anthropic SDKs read the ID only from `request-id` (`_request_id` on success, `request_id`
//! on error). For requests matching [`wants_messages_envelope`], also echo the ID there unless
//! the response already has one. Keep a relayed upstream ID for support.
//!
//! The same selection rules apply if `x-smg-request-id` is configured as an ID header. When this
//! layer leaves it alone, the client's value stays unless `restate` runs.

use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{ready, Context, Poll},
};

use axum::{
    extract::Request,
    http::{HeaderName, HeaderValue},
    response::Response,
};
use pin_project_lite::pin_project;
use rand::{Rng, RngExt};
// Re-export RequestId from auth crate for backward compatibility
pub use smg_auth::RequestId;
use tower::{Layer, Service};

use super::messages_errors::wants_messages_envelope;

const REQUEST_ID_CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
const RANDOM_PART_LEN: usize = 24;
/// Skip slices outside `REQUEST_ID_CHARS` so each character is equally likely.
const CHAR_DRAW_BITS: u32 = 6;
const CHAR_DRAW_MASK: u64 = (1 << CHAR_DRAW_BITS) - 1;
const _: () = assert!(REQUEST_ID_CHARS.len() <= 1 << CHAR_DRAW_BITS);
/// Use a fixed number of 64-bit draws, then one range sample per unfilled position.
const SLICE_DRAWS: usize = 3;
const _: () = assert!(SLICE_DRAWS * (u64::BITS / CHAR_DRAW_BITS) as usize >= RANDOM_PART_LEN);
static X_REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
pub(crate) static REQUEST_ID: HeaderName = HeaderName::from_static("request-id");
/// Routers exclude this header from requests to workers. It matches neither a name on the
/// allow-list nor the `x-request-id-` prefix.
pub(crate) static OWN_REQUEST_ID: HeaderName = HeaderName::from_static("x-smg-request-id");

/// Run inside the edge after ID selection. Replace all client values of [`OWN_REQUEST_ID`]
/// with the chosen ID, or remove the header if no usable ID is present. Request plugins
/// can read and change it. Policies naming this header see its current value.
///
/// Grand Central reads the header as the gateway's ID only when keeping a decision or deriving
/// a session ID. Classic policies skip this layer. Without a controller, `own_request_id_layer`
/// in `server.rs` checks for decision sampling or session ID issuance once at app build.
/// A later spec from a worker label cannot change that choice. With a controller,
/// `pushed_request_id_layer` calls this only if the active spec enables either use as the
/// request crosses the layer.
pub(crate) fn restate(mut request: Request) -> Request {
    let id = request
        .extensions()
        .get::<RequestId>()
        .and_then(|id| HeaderValue::from_str(&id.0).ok());
    let headers = request.headers_mut();
    match id {
        Some(id) => {
            headers.insert(&OWN_REQUEST_ID, id);
        }
        None => {
            headers.remove(&OWN_REQUEST_ID);
        }
    }
    request
}

/// The 128-byte limit bounds echoes and logs while leaving room for common IDs (32 to 55 bytes)
/// and load balancer traces with lineage (under 100 bytes).
pub(super) const MAX_INBOUND_REQUEST_ID_LEN: usize = 128;

/// Before echoing a client ID, including a message thread's `rid`, require 1 to
/// `MAX_INBOUND_REQUEST_ID_LEN` visible ASCII bytes without spaces. HTTP parsing admits tabs.
pub(crate) fn is_acceptable_inbound_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_INBOUND_REQUEST_ID_LEN
        && value.bytes().all(|byte| (b'!'..=b'~').contains(&byte))
}

pub(super) fn generate_request_id(path: &str) -> String {
    // Match `/chat/completions` first because it also ends in `/completions`.
    let prefix = if path.ends_with("/chat/completions") {
        "chatcmpl-"
    } else if path.ends_with("/completions") {
        "cmpl-"
    } else if path.ends_with("/generate") {
        "gnt-"
    } else if path.ends_with("/responses") {
        "resp-"
    } else if path.ends_with("/messages") {
        "msg_"
    } else {
        "req-"
    };

    let mut id = String::with_capacity(prefix.len() + RANDOM_PART_LEN);
    id.push_str(prefix);
    push_random_part(&mut id, &mut rand::rng());
    id
}

fn push_random_part(id: &mut String, rng: &mut impl Rng) {
    let end = id.len() + RANDOM_PART_LEN;
    for _ in 0..SLICE_DRAWS {
        push_slices(id, end, rng.next_u64());
    }
    while id.len() < end {
        id.push(char::from(
            REQUEST_ID_CHARS[rng.random_range(0..REQUEST_ID_CHARS.len())],
        ));
    }
}

fn push_slices(id: &mut String, end: usize, mut draw: u64) {
    for _ in 0..u64::BITS / CHAR_DRAW_BITS {
        if id.len() == end {
            return;
        }
        if let Some(&c) = REQUEST_ID_CHARS.get((draw & CHAR_DRAW_MASK) as usize) {
            id.push(char::from(c));
        }
        draw >>= CHAR_DRAW_BITS;
    }
}

#[derive(Clone)]
pub struct RequestIdLayer {
    headers: Arc<Vec<HeaderName>>,
}

impl RequestIdLayer {
    /// Consult headers in order, skipping invalid names that could never match.
    pub fn new(headers: Vec<String>) -> Self {
        Self {
            headers: Arc::new(
                headers
                    .iter()
                    .filter_map(|name| HeaderName::try_from(name.as_str()).ok())
                    .collect(),
            ),
        }
    }
}

impl<S> Layer<S> for RequestIdLayer {
    type Service = RequestIdMiddleware<S>;

    fn layer(&self, inner: S) -> Self::Service {
        RequestIdMiddleware {
            inner,
            headers: self.headers.clone(),
        }
    }
}

#[derive(Clone)]
pub struct RequestIdMiddleware<S> {
    inner: S,
    headers: Arc<Vec<HeaderName>>,
}

/// Generated prefixes and alphanumeric suffixes are header-safe, so the fallback is unreachable.
fn fresh_id(path: &str) -> (String, HeaderValue) {
    let id = generate_request_id(path);
    let value = HeaderValue::from_str(&id)
        .unwrap_or_else(|_| HeaderValue::from_static("invalid-request-id"));
    (id, value)
}

impl<S> Service<Request> for RequestIdMiddleware<S>
where
    S: Service<Request, Response = Response>,
{
    type Response = S::Response;
    type Error = S::Error;
    type Future = RequestIdFuture<S::Future>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, mut req: Request) -> Self::Future {
        let headers = self.headers.clone();

        let inbound = headers.iter().find_map(|header_name| {
            req.headers()
                .get(header_name)
                .map(|header_value| (header_name, header_value))
        });
        let (request_id, header_value) = match inbound {
            Some((header_name, header_value)) => {
                let (id, value) = match header_value.to_str() {
                    Ok(id) if is_acceptable_inbound_id(id) => (id.to_owned(), header_value.clone()),
                    _ => {
                        tracing::debug!(
                            target: "smg::request",
                            header = %header_name,
                            length = header_value.len(),
                            max = MAX_INBOUND_REQUEST_ID_LEN,
                            "inbound request id dropped: not visible ASCII within the length bound; a fresh id is used"
                        );
                        fresh_id(req.uri().path())
                    }
                };
                req.headers_mut().insert(header_name, value.clone());
                (id, value)
            }
            None => fresh_id(req.uri().path()),
        };

        req.extensions_mut().insert(RequestId(request_id));

        let speaks_messages = wants_messages_envelope(req.headers(), req.uri().path());

        RequestIdFuture {
            inner: self.inner.call(req),
            header_value: Some(header_value),
            speaks_messages,
        }
    }
}

pin_project! {
    pub struct RequestIdFuture<F> {
        #[pin]
        inner: F,
        header_value: Option<HeaderValue>,
        speaks_messages: bool,
    }
}

impl<F, E> Future for RequestIdFuture<F>
where
    F: Future<Output = Result<Response, E>>,
{
    type Output = Result<Response, E>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let mut response = ready!(this.inner.poll(cx))?;
        if let Some(value) = this.header_value.take() {
            if *this.speaks_messages {
                response
                    .headers_mut()
                    .entry(&REQUEST_ID)
                    .or_insert_with(|| value.clone());
            }
            response.headers_mut().insert(&X_REQUEST_ID, value);
        }
        Poll::Ready(Ok(response))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/request_id/tests.rs"]
mod tests;
