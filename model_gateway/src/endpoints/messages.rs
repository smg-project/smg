//! On the buffered Messages path, extract headers once and reject a malformed version before
//! reading the body. The handler checks `anthropic-beta` against the parsed body and forwards
//! the raw headers unchanged. Requests forwarded whole bypass the handler, so the stream layer
//! calls `MessagesHeaders::check_version` itself and skips body rules.

use std::borrow::Cow;

use axum::{
    extract::FromRequestParts,
    http::{request::Parts, HeaderMap},
    response::Response,
};
use chrono::{Datelike, NaiveDate};
use openai_protocol::{
    messages::{validate_with_betas, CreateMessageRequest, MessagesBetas},
    validated::header_echo,
};

use crate::routers::error as route_error;

/// The public API served no dated versions before this year.
const FIRST_VERSION_YEAR: i32 = 2023;

/// The gateway checks `anthropic-version` without selecting a version. Its SDK clients omit
/// it, which means the current version. The backend can read it from the raw headers.
#[derive(Debug, Clone)]
pub(crate) struct MessagesHeaders {
    betas: MessagesBetas,
}

impl MessagesHeaders {
    /// If present, the version must be a `YYYY-MM-DD` calendar date in 2023 or later.
    /// The API's 400 echoes even non-ASCII input as lossy UTF-8 up to the `header_echo` limit.
    pub(crate) fn check_version(headers: &HeaderMap) -> Result<(), Response> {
        if let Some(value) = headers.get("anthropic-version") {
            let version = String::from_utf8_lossy(value.as_bytes());
            if parse_version(&version).is_none() {
                let echo = header_echo(&version);
                return Err(route_error::bad_request(
                    "invalid_anthropic_version",
                    format!("anthropic-version: \"{echo}\" is not a valid version"),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn parse(headers: &HeaderMap) -> Result<Self, Response> {
        Self::check_version(headers)?;
        let betas = MessagesBetas::from_header_values(
            headers
                .get_all("anthropic-beta")
                .iter()
                .filter_map(|value| value.to_str().ok()),
        );
        Ok(Self { betas })
    }

    /// Return the beta rule's code and message in the public API's 400 response.
    pub(crate) fn validate(&self, body: &CreateMessageRequest) -> Result<(), Response> {
        validate_with_betas(body, self.betas).map_err(|refusal| {
            route_error::bad_request(
                refusal.code.into_owned(),
                refusal.message.map(Cow::into_owned).unwrap_or_default(),
            )
        })
    }
}

impl<S: Send + Sync> FromRequestParts<S> for MessagesHeaders {
    type Rejection = Response;

    async fn from_request_parts(parts: &mut Parts, _state: &S) -> Result<Self, Self::Rejection> {
        Self::parse(&parts.headers)
    }
}

/// Check `YYYY-MM-DD` before parsing the date. Chrono alone accepts unpadded or signed fields.
fn parse_version(version: &str) -> Option<NaiveDate> {
    let bytes = version.as_bytes();
    let shaped = bytes.len() == 10
        && bytes.iter().enumerate().all(|(i, b)| {
            if i == 4 || i == 7 {
                *b == b'-'
            } else {
                b.is_ascii_digit()
            }
        });
    if !shaped {
        return None;
    }
    NaiveDate::parse_from_str(version, "%Y-%m-%d")
        .ok()
        .filter(|date| date.year() >= FIRST_VERSION_YEAR)
}

#[cfg(test)]
#[path = "../../tests/unit/endpoints/messages/tests.rs"]
mod tests;
