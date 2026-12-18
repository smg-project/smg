use std::collections::HashMap;

use axum::{
    body::Body,
    extract::Request,
    http::{HeaderMap, HeaderValue},
};
use http::header::HeaderName;
use openai_protocol::{messages::MessagesBetas, worker::ProviderType};

use crate::error::HEADER_X_SMG_ERROR_CODE;

static HEADER_TARGET_WORKER: HeaderName = HeaderName::from_static("x-smg-target-worker");
static HEADER_ROUTING_KEY: HeaderName = HeaderName::from_static("x-smg-routing-key");
static HEADER_ROUTING_TOKENS: HeaderName = HeaderName::from_static("x-smg-routing-tokens");
static HEADER_MCP: HeaderName = HeaderName::from_static("x-smg-mcp");
pub static HEADER_ROUTED_WORKER_ID: HeaderName = HeaderName::from_static("x-smg-routed-worker-id");

pub const ROUTING_TOKENS_HINT_MAX_IDS: usize = 512;
pub const ROUTING_TOKENS_HINT_MAX_BYTES: usize = 4096;
pub const ROUTING_KEY_HINT_MAX_BYTES: usize = 128;

/// Routing hints affect placement only, never authorization. `x-smg-routing-tokens` takes
/// comma-separated decimal `u32` IDs. Malformed hints or those over the ID or byte limit
/// return `None` for body-derived routing without rejecting the request.
pub fn parse_routing_tokens_hint(headers: Option<&HeaderMap>) -> Option<Vec<u32>> {
    let value = headers?.get(&HEADER_ROUTING_TOKENS)?.as_bytes();
    if value.is_empty() || value.len() > ROUTING_TOKENS_HINT_MAX_BYTES {
        return None;
    }
    let text = std::str::from_utf8(value).ok()?;
    // Each ID except the last needs at least two bytes (digit and comma), so no growth is needed.
    let mut ids = Vec::with_capacity(ROUTING_TOKENS_HINT_MAX_IDS.min(value.len() / 2 + 1));
    for part in text.split(',') {
        if ids.len() == ROUTING_TOKENS_HINT_MAX_IDS {
            return None;
        }
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        ids.push(part.parse::<u32>().ok()?);
    }
    Some(ids)
}

/// Extract a routing-key hint from `name`: opaque non-empty UTF-8. Over-cap
/// or non-UTF-8 values are ignored (`None`), never an error.
pub fn extract_routing_key_hint_named<'a>(
    headers: Option<&'a HeaderMap>,
    name: &HeaderName,
) -> Option<&'a str> {
    let value = headers?.get(name)?.as_bytes();
    if value.is_empty() || value.len() > ROUTING_KEY_HINT_MAX_BYTES {
        return None;
    }
    std::str::from_utf8(value).ok()
}

/// Extract the `x-smg-routing-key` hint (the default routing-key header).
pub fn extract_routing_key_hint(headers: Option<&HeaderMap>) -> Option<&str> {
    extract_routing_key_hint_named(headers, &HEADER_ROUTING_KEY)
}

/// Look for an exact `name-YYYY-MM-DD` match across repeated, comma-separated `anthropic-beta`
/// values. [`MessagesBetas`] treats longer names with the same prefix as distinct.
pub fn anthropic_beta_named(headers: &HeaderMap, name: &str) -> bool {
    MessagesBetas::values_name(
        headers
            .get_all("anthropic-beta")
            .iter()
            .filter_map(|value| value.to_str().ok()),
        name,
    )
}

/// Declared size of the incoming raw body; pre-sizes reserialization buffers.
pub fn content_length(headers: Option<&HeaderMap>) -> Option<usize> {
    headers?
        .get(http::header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

fn extract_header_value<'a>(headers: Option<&'a HeaderMap>, name: &HeaderName) -> Option<&'a str> {
    headers
        .and_then(|h| h.get(name))
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
}

pub fn extract_target_worker(headers: Option<&HeaderMap>) -> Option<&str> {
    extract_header_value(headers, &HEADER_TARGET_WORKER)
}

pub fn extract_routing_key(headers: Option<&HeaderMap>) -> Option<&str> {
    extract_header_value(headers, &HEADER_ROUTING_KEY)
}

pub fn is_smg_mcp_enabled(headers: Option<&HeaderMap>) -> bool {
    headers
        .and_then(|h| h.get(&HEADER_MCP))
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("enabled"))
}

/// Copy request headers for worker forwarding, skipping values that fail `to_str`.
pub fn copy_request_headers(req: &Request<Body>) -> Vec<(String, String)> {
    req.headers()
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|v| (name.to_string(), v.to_string()))
        })
        .collect()
}

/// Keep all values of each header accepted by `should_forward_header_no_alloc` in order
/// (e.g. `set-cookie`). If `transfer-encoding` is present, drop `content-length` so the
/// gateway controls framing (RFC 9112 §6.3).
pub fn preserve_response_headers(reqwest_headers: &HeaderMap) -> HeaderMap {
    let mut headers = HeaderMap::new();
    let framed_by_transfer_coding = reqwest_headers.contains_key(http::header::TRANSFER_ENCODING);

    for (name, value) in reqwest_headers {
        if framed_by_transfer_coding && name == http::header::CONTENT_LENGTH {
            continue;
        }
        if should_forward_header_no_alloc(name.as_str()) {
            headers.append(name.clone(), value.clone());
        }
    }

    headers
}

/// Identify the serving replica so clients can locate pod logs and trace retries.
/// Callers must mask URL userinfo and retain a DP-aware worker's `@<rank>` suffix.
/// The URL reaches clients and the access log.
/// Call after [`preserve_response_headers`] to override any upstream value. A URL that cannot
/// be encoded as a header value leaves the headers unchanged.
pub fn insert_routed_worker_id(headers: &mut HeaderMap, worker_url: &str) {
    if let Ok(value) = HeaderValue::from_str(worker_url) {
        headers.insert(HEADER_ROUTED_WORKER_ID.clone(), value);
    }
}

/// Backends must not set SMG's error-code marker. Downstream gateways use it to distinguish
/// gateway decisions from upstream responses.
pub fn is_smg_owned_error_code_header(name: &str) -> bool {
    name.eq_ignore_ascii_case(HEADER_X_SMG_ERROR_CODE)
}

/// Use one case-insensitive filter for buffered responses and OpenAI-style streams via
/// [`preserve_response_headers`] and for Messages streams via `build_sse_response`.
/// Exclude hop-by-hop fields and SMG's error marker. Omit `server` to hide upstream software
/// and version, as on gateway responses. Only the gateway's CORS layer writes `access-control-*`.
pub(crate) fn should_forward_header_no_alloc(name: &str) -> bool {
    const ACCESS_CONTROL_PREFIX: &str = "access-control-";

    !(name.eq_ignore_ascii_case("connection")
        || name.eq_ignore_ascii_case("keep-alive")
        || name.eq_ignore_ascii_case("proxy-authenticate")
        || name.eq_ignore_ascii_case("proxy-authorization")
        || name.eq_ignore_ascii_case("te")
        || name.eq_ignore_ascii_case("trailers")
        || name.eq_ignore_ascii_case("transfer-encoding")
        || name.eq_ignore_ascii_case("upgrade")
        || name.eq_ignore_ascii_case("content-encoding")
        || name.eq_ignore_ascii_case("host")
        || name.eq_ignore_ascii_case("server")
        || name
            .get(..ACCESS_CONTROL_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(ACCESS_CONTROL_PREFIX))
        || is_smg_owned_error_code_header(name))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiProvider {
    Anthropic,
    Xai,
    OpenAi,
    Gemini,
    Generic,
}

fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
}

impl ApiProvider {
    pub fn from_url(url: &str) -> Self {
        if contains_ignore_ascii_case(url, "anthropic") {
            ApiProvider::Anthropic
        } else if contains_ignore_ascii_case(url, "x.ai") {
            ApiProvider::Xai
        } else if contains_ignore_ascii_case(url, "openai.com") {
            ApiProvider::OpenAi
        } else if contains_ignore_ascii_case(url, "googleapis.com") {
            ApiProvider::Gemini
        } else {
            ApiProvider::Generic
        }
    }

    /// Map a URL-derived provider to its [`ProviderType`], or `None` when generic.
    pub fn provider_type(self) -> Option<ProviderType> {
        match self {
            Self::Anthropic => Some(ProviderType::Anthropic),
            Self::Xai => Some(ProviderType::XAI),
            Self::OpenAi => Some(ProviderType::OpenAI),
            Self::Gemini => Some(ProviderType::Gemini),
            Self::Generic => None,
        }
    }

    /// Anthropic prefers `x-api-key` and Gemini prefers `x-goog-api-key` if `to_str` succeeds
    /// and the value is nonblank. Otherwise use [`crate::header_utils::extract_auth_header`],
    /// as all other providers do.
    pub fn extract_auth_header(
        self,
        headers: Option<&HeaderMap>,
        worker_api_key: Option<&String>,
    ) -> Option<HeaderValue> {
        if let Some(h) = headers {
            match self {
                ApiProvider::Anthropic => {
                    if let Some(v) = h.get("x-api-key").and_then(|v| {
                        v.to_str()
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .map(|_| v.clone())
                    }) {
                        return Some(v);
                    }
                }
                ApiProvider::Gemini => {
                    if let Some(v) = h.get("x-goog-api-key").and_then(|v| {
                        v.to_str()
                            .ok()
                            .filter(|s| !s.trim().is_empty())
                            .map(|_| v.clone())
                    }) {
                        return Some(v);
                    }
                }
                _ => {}
            }
        }

        extract_auth_header(headers, worker_api_key)
    }

    /// For Anthropic and Gemini, if `to_str` succeeds, strip a leading `Bearer ` regardless
    /// of case (RFC 7235) and trim the key. A nonempty key sets Anthropic's `x-api-key`
    /// and `anthropic-version` or Gemini's `x-goog-api-key`. Other providers pass the
    /// supplied `Authorization` through unchanged.
    pub fn apply_headers(
        self,
        mut req: reqwest::RequestBuilder,
        auth_header: Option<&HeaderValue>,
    ) -> reqwest::RequestBuilder {
        match self {
            ApiProvider::Anthropic => {
                if let Some(auth) = auth_header {
                    if let Ok(auth_str) = auth.to_str() {
                        let api_key = auth_str
                            .split_once(' ')
                            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
                            .map(|(_, token)| token)
                            .unwrap_or(auth_str)
                            .trim();
                        if !api_key.is_empty() {
                            req = req
                                .header("x-api-key", api_key)
                                .header("anthropic-version", "2023-06-01");
                        }
                    }
                }
            }
            ApiProvider::Gemini => {
                if let Some(auth) = auth_header {
                    if let Ok(auth_str) = auth.to_str() {
                        let api_key = auth_str
                            .split_once(' ')
                            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
                            .map(|(_, token)| token)
                            .unwrap_or(auth_str)
                            .trim();
                        if !api_key.is_empty() {
                            req = req.header("x-goog-api-key", api_key);
                        }
                    }
                }
            }
            ApiProvider::Xai | ApiProvider::OpenAi | ApiProvider::Generic => {
                if let Some(auth) = auth_header {
                    req = req.header("Authorization", auth);
                }
            }
        }

        req
    }
}

pub fn apply_provider_headers(
    req: reqwest::RequestBuilder,
    url: &str,
    auth_header: Option<&HeaderValue>,
) -> reqwest::RequestBuilder {
    ApiProvider::from_url(url).apply_headers(req, auth_header)
}

/// Pass the caller's `Authorization` through unchanged so tenants can use their own keys.
/// Only if absent, try the worker's key with the `Bearer` prefix.
pub fn extract_auth_header(
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&String>,
) -> Option<HeaderValue> {
    let user_auth = headers.and_then(|h| {
        h.get("authorization")
            .or_else(|| h.get("Authorization"))
            .cloned()
    });

    user_auth
        .or_else(|| worker_api_key.and_then(|k| HeaderValue::from_str(&format!("Bearer {k}")).ok()))
}

/// Use this on worker requests to apply [`extract_auth_header`] once and forward the other
/// allowed headers. Do not set `Authorization` separately. `RequestBuilder::header` appends,
/// so setting the worker key first would put it ahead of the caller's credentials.
pub fn apply_forwarded_request_headers(
    mut builder: reqwest::RequestBuilder,
    headers: Option<&HeaderMap>,
    worker_api_key: Option<&String>,
) -> reqwest::RequestBuilder {
    if let Some(auth) = extract_auth_header(headers, worker_api_key) {
        builder = builder.header(http::header::AUTHORIZATION, auth);
    }

    if let Some(headers) = headers {
        for (name, value) in headers {
            if name.as_str().eq_ignore_ascii_case("authorization") {
                continue;
            }
            if should_forward_request_header(name.as_str()) {
                builder = builder.header(name, value);
            }
        }
    }

    builder
}

/// Keep allowed headers for internal use, including MCP tool calls.
pub fn extract_forwardable_request_headers(headers: Option<&HeaderMap>) -> HashMap<String, String> {
    let Some(headers) = headers else {
        return HashMap::new();
    };

    let mut forwarded = HashMap::new();

    for (name, value) in headers {
        if !should_forward_request_header(name.as_str()) {
            continue;
        }

        let Ok(value) = value.to_str() else {
            continue;
        };

        forwarded
            .entry(name.as_str().to_string())
            .and_modify(|existing: &mut String| {
                existing.push_str(", ");
                existing.push_str(value);
            })
            .or_insert_with(|| value.to_string());
    }

    forwarded
}

/// Shared worker request allow-list. Reserve `x-smg-request-id` for the gateway's request ID
/// to Grand Central. Never forward it to workers.
#[inline]
pub fn should_forward_request_header(name: &str) -> bool {
    const REQUEST_ID_PREFIX: &str = "x-request-id-";

    name.eq_ignore_ascii_case("authorization")
        // Engines use these to select the /v1/messages API version and betas.
        || name.eq_ignore_ascii_case("anthropic-version")
        || name.eq_ignore_ascii_case("anthropic-beta")
        || name.eq_ignore_ascii_case("x-request-id")
        || name.eq_ignore_ascii_case("x-correlation-id")
        || name.eq_ignore_ascii_case("traceparent")
        || name.eq_ignore_ascii_case("tracestate")
        || name.eq_ignore_ascii_case("x-smg-routing-key")
        // With SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES, SGLang reads scheduling priority.
        // Block other x-override-* headers because the engine would override PD, DP-rank and rid.
        || name.eq_ignore_ascii_case("x-override-priority")
        || name
            .get(..REQUEST_ID_PREFIX.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(REQUEST_ID_PREFIX))
}

#[cfg(test)]
#[path = "../tests/unit/header_utils/tests.rs"]
mod tests;
