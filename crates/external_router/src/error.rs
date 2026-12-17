use std::fmt::Display;

use axum::{
    http::{HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use smg_data_connector::StorageFailure;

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

/// Policy admission codes stay the same when a refusal block changes the status.
pub fn is_admission_refusal(code: &str) -> bool {
    matches!(
        code,
        POLICY_RATE_LIMIT_CODE | HOLD_FULL_CODE | HOLD_TIMEOUT_CODE
    )
}

#[derive(Clone)]
struct GatewayErrorCode(String);

/// For gateway responses of any shape, attach the gateway code as a local extension
/// and, if it is a valid header value, as `X-SMG-Error-Code`.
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

pub fn bad_request_param(
    code: impl Into<String>,
    param: impl Into<String>,
    message: impl Into<String>,
) -> Response {
    create_error_with_param(StatusCode::BAD_REQUEST, code, Some(param.into()), message)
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

/// When [`StorageFailure::is_unavailable`] reports a history store outage or timeout,
/// clients may retry the 503. Its `storage_unavailable` code identifies the dependency in
/// metrics. Other failures, including store refusals, hook rejections, undecodable records
/// and invalid chains, keep the endpoint's 500 `code`. Both messages start with `context`.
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
    create_error_with_param(status, code, None, message)
}

fn create_error_with_param(
    status: StatusCode,
    code: impl Into<String>,
    param: Option<String>,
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
                param,
            },
        }),
    )
        .into_response();
    attach_gateway_error_code(&mut response, code_str);
    response
}

/// Clients use OpenAI's `error.type` to decide whether to fix the request, authenticate again,
/// back off or retry. All 4xx responses except 403 and 429 use `invalid_request_error`.
/// For 401 and 404, `code` carries details like `invalid_api_key` and `model_not_found`.
/// All 5xx responses use `server_error`.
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

/// The error-code metric label comes only from the process-local extension set by
/// [`create_error`] or [`attach_gateway_error_code`]. If absent, use `""`.
/// Never trust the client-visible `X-SMG-Error-Code` header for this label.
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

/// In upstream JSON errors, replace the message for `invalid_image_url`. Otherwise strip
/// `organization org-…` and `project proj_…` matches from `error.message` to hide internal IDs.
/// Return the original body if parsing or reserialization fails.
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
