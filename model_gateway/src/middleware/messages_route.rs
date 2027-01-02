//! Which requests speak the Anthropic Messages dialect, for the error envelope and the
//! request-id header alike.

use axum::http::{HeaderMap, HeaderName};

const ANTHROPIC_VERSION: HeaderName = HeaderName::from_static("anthropic-version");

pub fn is_messages_route(path: &str) -> bool {
    path == "/v1/messages" || path.starts_with("/v1/messages/")
}

/// Messages paths qualify even without `anthropic-version`. Anthropic SDKs send that header
/// on every call, including model lookups and unknown paths.
pub fn wants_messages_envelope(headers: &HeaderMap, path: &str) -> bool {
    is_messages_route(path) || headers.contains_key(ANTHROPIC_VERSION)
}
