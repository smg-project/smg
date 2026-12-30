use std::fmt::Display;

use axum::{
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use smg_data_connector::StorageFailure;
use tracing::{debug, warn};

#[derive(Serialize)]
struct ErrorResponse<'a> {
    error: ErrorDetail<'a>,
}

#[derive(Serialize)]
struct ErrorDetail<'a> {
    #[serde(rename = "type")]
    error_type: &'static str,
    code: &'a str,
    message: &'a str,
    param: Option<String>,
}

pub const HEADER_X_SMG_ERROR_CODE: &str = "X-SMG-Error-Code";

pub const POLICY_RATE_LIMIT_CODE: &str = "policy_rate_limit_exceeded";
pub const HOLD_FULL_CODE: &str = "policy_hold_full";
pub const HOLD_TIMEOUT_CODE: &str = "policy_hold_timeout";
pub const WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE: &str = "worker_overload_protection_shed";

/// Policy admission codes stay the same when a refusal block changes the status.
pub fn is_admission_refusal(code: &str) -> bool {
    matches!(
        code,
        POLICY_RATE_LIMIT_CODE | HOLD_FULL_CODE | HOLD_TIMEOUT_CODE
    )
}

#[derive(Clone)]
struct GatewayErrorCode(String);

#[derive(Clone, Copy)]
struct ClientFault;

/// Marks a non-400 error response (such as 424 for an unknown MCP server label) as a client fault.
pub fn mark_client_fault<B>(response: &mut Response<B>) {
    response.extensions_mut().insert(ClientFault);
}

pub fn is_client_fault<B>(response: &Response<B>) -> bool {
    response.extensions().get::<ClientFault>().is_some()
}

/// Attach the gateway error code to `response` as a local extension and, when it is a valid header
/// value, as `X-SMG-Error-Code`.
pub fn attach_gateway_error_code<B>(response: &mut Response<B>, code: impl Into<String>) {
    let code_str = code.into();
    if let Ok(val) = HeaderValue::from_str(&code_str) {
        response.headers_mut().insert(HEADER_X_SMG_ERROR_CODE, val);
    }
    response.extensions_mut().insert(GatewayErrorCode(code_str));
}

pub fn internal_error(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::INTERNAL_SERVER_ERROR, code, message)
}

pub fn bad_request(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::BAD_REQUEST, code, message)
}

pub fn not_found(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::NOT_FOUND, code, message)
}

pub fn service_unavailable(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::SERVICE_UNAVAILABLE, code, message)
}

pub fn too_many_requests(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::TOO_MANY_REQUESTS, code, message)
}

pub fn failed_dependency(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::FAILED_DEPENDENCY, code, message)
}

pub fn not_implemented(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::NOT_IMPLEMENTED, code, message)
}

pub fn bad_gateway(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::BAD_GATEWAY, code, message)
}

pub fn gateway_timeout(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::GATEWAY_TIMEOUT, code, message)
}

pub fn method_not_allowed(code: impl Into<String>, message: impl Into<String>) -> Response {
    create_error(StatusCode::METHOD_NOT_ALLOWED, code, message)
}

/// Only history store outages or timeouts become a retryable 503 `storage_unavailable`; other
/// failures keep the endpoint's 500 `code`.
pub fn storage_failure(
    code: &str,
    context: impl Display,
    error: &(impl StorageFailure + Display),
) -> Response {
    if error.is_unavailable() {
        service_unavailable("storage_unavailable", format!("{context}: {error}"))
    } else {
        internal_error(code, format!("{context}: {error}"))
    }
}

pub fn create_error(
    status: StatusCode,
    code: impl Into<String>,
    message: impl Into<String>,
) -> Response {
    let code_str = code.into();
    let message_str = message.into();

    let mut response = (
        status,
        Json(ErrorResponse {
            error: ErrorDetail {
                error_type: error_type_for_status(status),
                code: &code_str,
                message: &message_str,
                param: None,
            },
        }),
    )
        .into_response();
    attach_gateway_error_code(&mut response, code_str);
    response
}

/// The OpenAI `error.type` for `status`: `permission_error` for 403, `rate_limit_error` for 429,
/// `server_error` for 5xx, else `invalid_request_error`.
pub fn error_type_for_status(status: StatusCode) -> &'static str {
    match status {
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        status if status.is_server_error() => "server_error",
        _ => "invalid_request_error",
    }
}

pub fn model_not_found(model: &str) -> Response {
    create_error(
        StatusCode::NOT_FOUND,
        "model_not_found",
        format!("No worker available for model '{model}'"),
    )
}

/// Never trust the client-visible `X-SMG-Error-Code` header for the metric label; only the
/// process-local extension counts, else `""`.
pub fn extract_error_code_from_response<B>(response: &Response<B>) -> &str {
    response
        .extensions()
        .get::<GatewayErrorCode>()
        .map_or("", |code| code.0.as_str())
}

#[expect(
    clippy::expect_used,
    reason = "static regex patterns are compile-time constants; invalid pattern is a developer bug"
)]
static ORG_ID_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)\s*\borganization org-\S+").expect("static regex pattern is valid")
});
#[expect(
    clippy::expect_used,
    reason = "static regex patterns are compile-time constants; invalid pattern is a developer bug"
)]
static PROJ_ID_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)\s*\bproject proj_\S+").expect("static regex pattern is valid"));

/// The error type and code an upstream's error names. Its message may quote the request, so a log
/// line above DEBUG takes these and never the body.
pub(crate) fn error_type_and_code(payload: &Value) -> (Option<String>, Option<String>) {
    const SHOWN: usize = 64;
    let error = payload.get("error").unwrap_or(payload);
    let field = |name| match error.get(name)? {
        Value::String(text) => Some(text.chars().take(SHOWN).collect()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    };
    (field("type"), field("code"))
}

/// The request field an upstream's error names, without the path below it, which may hold names the
/// caller chose.
fn error_param(payload: &Value) -> Option<&str> {
    let path = payload
        .get("error")
        .unwrap_or(payload)
        .get("param")?
        .as_str()?;
    let field = path.split(['.', '[']).next()?;
    let is_a_field = (1..=64).contains(&field.len())
        && field.bytes().all(|b| b.is_ascii_lowercase() || b == b'_');
    is_a_field.then_some(field)
}

/// The ID a provider gave the request, for its support: OpenAI's header, then Anthropic's.
pub(crate) fn upstream_request_id(headers: &HeaderMap) -> Option<&str> {
    ["x-request-id", "request-id"].iter().find_map(|name| {
        let id = headers.get(*name)?.to_str().ok()?;
        (1..=SHOWN_BYTES).contains(&id.len()).then_some(id)
    })
}

/// A name or an ID that a model or provider wrote, cut to a length a log line can hold.
#[cfg(any(feature = "anthropic", feature = "openai"))]
pub(crate) fn shown(text: &str) -> &str {
    &text[..text.floor_char_boundary(SHOWN_BYTES)]
}

const SHOWN_BYTES: usize = 128;

/// The most of an upstream's error body that one DEBUG line holds.
const DEBUG_BODY_BYTES: usize = 8 * 1024;

pub(crate) fn warn_upstream_error(
    model: &str,
    status: StatusCode,
    headers: &HeaderMap,
    body: &str,
) {
    let payload: Value = serde_json::from_str(body).unwrap_or_default();
    let (error_type, error_code) = error_type_and_code(&payload);
    warn!(
        model = %model,
        status = %status,
        error_type,
        error_code,
        error_param = error_param(&payload),
        upstream_request_id = upstream_request_id(headers),
        body_bytes = body.len(),
        "Upstream error"
    );
    let shown = &body[..body.floor_char_boundary(DEBUG_BODY_BYTES)];
    debug!(model = %model, body = shown, "Upstream error body");
}

/// Returns the original body if parsing or reserialization fails.
pub fn sanitize_error_body(body: &str) -> String {
    let mut json: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return body.to_string(),
    };

    let mut modified = false;

    if let Some(error) = json.get_mut("error").and_then(Value::as_object_mut) {
        if error.get("code").and_then(Value::as_str) == Some("invalid_image_url") {
            error.insert("message".into(), Value::String("Invalid Image URL".into()));
            modified = true;
        } else if let Some(Value::String(msg)) = error.get("message") {
            let sanitized = ORG_ID_RE.replace_all(msg, "");
            let sanitized = PROJ_ID_RE.replace_all(&sanitized, "");
            if sanitized.as_ref() != msg.as_str() {
                error.insert("message".into(), Value::String(sanitized.into_owned()));
                modified = true;
            }
        }
    }

    if modified {
        serde_json::to_string(&json).unwrap_or_else(|_| body.to_string())
    } else {
        body.to_string()
    }
}

#[cfg(test)]
#[path = "../tests/unit/error/tests.rs"]
mod tests;
