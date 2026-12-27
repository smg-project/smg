use axum::{
    http::{header::RETRY_AFTER, HeaderValue},
    response::Response,
};

use crate::routers::error;

pub const RATE_LIMIT_ERROR_CODE: &str = "tenant_rate_limit_exceeded";

/// `0` and `ScopeBucket::dry_run`'s `u64::MAX` "can never be admitted" sentinel both omit the
/// `Retry-After` header.
pub fn rejection_response(retry_after_secs: u64) -> Response {
    let mut response = error::too_many_requests(
        RATE_LIMIT_ERROR_CODE,
        "Tenant rate limit exceeded for this request",
    );
    if retry_after_secs > 0 && retry_after_secs != u64::MAX {
        if let Ok(value) = HeaderValue::from_str(&retry_after_secs.to_string()) {
            response.headers_mut().insert(RETRY_AFTER, value);
        }
    }
    response
}

#[cfg(test)]
#[path = "../../tests/unit/rate_limit/rejection/tests.rs"]
mod tests;
