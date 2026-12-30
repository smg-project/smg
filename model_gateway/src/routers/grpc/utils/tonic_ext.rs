use std::{error::Error, fmt};

use axum::response::Response;
use engine_zmq_adapter::is_own_report;
use http::StatusCode;
use llm_multimodal::MediaErrorCode;
use smg_grpc_client::{
    channel::{credential_refusal, policy_refusal},
    dial_failure_without_peer, is_constraint_failure, is_constraint_refusal, is_keep_alive_timeout,
    is_request_timeout, is_transport_failure, WorkerMediaFault,
};
use tonic::Code;

use super::metrics::mark_error_reason;
use crate::{
    observability::metrics::metrics_labels,
    routers::{
        common::retry::{mark_non_retryable, request_timeout_response},
        error,
        grpc::proto_wrapper::ENGINE_ERROR_MESSAGE,
    },
};

pub(crate) const CONSTRAINT_FAILED_CODE: &str = "constraint_failed";

pub(crate) const UNSUPPORTED_CONSTRAINT_CODE: &str = "unsupported_constraint";

const MEDIA_FETCH_FAILED_CLIENT: &str =
    "The media could not be fetched from the reference the request gives: check the reference and what it leads to";

const MEDIA_FETCH_FAILED_TRANSIENT: &str =
    "The media could not be fetched from its URL for now: its host did not answer in time or failed; a retry may succeed";

pub(crate) trait TonicStatusExt {
    fn http_status(&self) -> StatusCode;

    /// The gateway's `--grpc-request-timeout-secs` timeout overrides the caller's code with a
    /// terminal 504 (`call_upstream_timeout`).
    fn to_http_error(&self, code: &str, msg: String) -> Response;

    fn is_no_answer(&self) -> bool;

    fn client_message(&self) -> &str;

    /// Keep shared checks in the same order as [`Self::http_status`].
    fn error_reason(&self) -> &'static str;

    fn media_fault(&self) -> Option<WorkerMediaFault>;

    fn media_code(&self) -> MediaErrorCode;

    fn media_message(&self, fault: WorkerMediaFault) -> String;

    /// `None` for local policy refusals, failed or refused constraints, media faults and responses
    /// above the receive bound, which say nothing about worker health.
    fn breaker_status(&self) -> Option<u16>;

    fn end_status(&self) -> Option<(u16, bool)>;

    /// How the connection to the worker failed. `None` where the peer still spoke, a stream reset or
    /// a GOAWAY included, and for a call that never left the gateway.
    fn connection_failure(&self) -> Option<&'static str>;

    fn constraint_failure_response(&self) -> Option<Response>;

    fn constraint_refusal_response(&self) -> Option<Response>;
}

fn names_a_fetch_failure(message: &str) -> bool {
    message.contains("HTTP error while fetching media")
        || (message.contains("media fetch") && message.contains("timed out after"))
}

/// Recheck tonic 0.14's private `codec::encode::finish_encoding` wording on upgrades; tests build
/// the status by hand to avoid encoding over 4 GiB.
fn names_the_frame_cap(message: &str) -> bool {
    message.contains("Cannot return body with more than 4GB")
}

/// This gateway sets no lower `max_encoding_message_size`, but an operator's build may.
fn names_the_encoding_limit(message: &str) -> bool {
    message.contains("encoded message length too large")
}

/// grpcio 1.81.1+ uses this server prefix for size refusals before any handler runs; recheck the
/// wording on upgrades.
fn names_a_receive_limit(message: &str) -> bool {
    message.starts_with("SERVER: Received message larger than max")
}

fn is_message_size_refusal(status: &tonic::Status) -> bool {
    match status.code() {
        Code::ResourceExhausted => {
            names_the_frame_cap(status.message()) || names_a_receive_limit(status.message())
        }
        Code::OutOfRange => names_the_encoding_limit(status.message()),
        _ => false,
    }
}

/// Another worker's answer would be as large, so do not retry; recheck tonic 0.14's private
/// `codec::decode` wording on upgrades.
pub(crate) fn is_receive_bound_refusal(status: &tonic::Status) -> bool {
    status.code() == Code::OutOfRange
        && status
            .message()
            .contains("decoded message length too large")
}

impl TonicStatusExt for tonic::Status {
    fn http_status(&self) -> StatusCode {
        if credential_refusal(self.code()).is_some() {
            return StatusCode::BAD_GATEWAY;
        }
        if is_constraint_failure(self) {
            return StatusCode::UNPROCESSABLE_ENTITY;
        }
        if let Some(fault) = self.media_fault() {
            return match fault {
                WorkerMediaFault::Client => StatusCode::BAD_REQUEST,
                WorkerMediaFault::Transient => StatusCode::BAD_GATEWAY,
            };
        }
        // Check before the code match: tonic can map HTTP/2 faults to apparent rate limits or
        // worker errors and socket failures to UNKNOWN (see `is_transport_failure`).
        if is_transport_failure(self) {
            return StatusCode::BAD_GATEWAY;
        }
        if is_receive_bound_refusal(self) {
            return StatusCode::BAD_GATEWAY;
        }
        match self.code() {
            Code::Ok => StatusCode::OK,
            Code::InvalidArgument | Code::FailedPrecondition | Code::OutOfRange => {
                StatusCode::BAD_REQUEST
            }
            Code::Cancelled => StatusCode::BAD_GATEWAY,
            Code::NotFound => StatusCode::NOT_FOUND,
            Code::AlreadyExists | Code::Aborted => StatusCode::CONFLICT,
            Code::ResourceExhausted => StatusCode::TOO_MANY_REQUESTS,
            Code::Unavailable => StatusCode::SERVICE_UNAVAILABLE,
            Code::DeadlineExceeded => StatusCode::GATEWAY_TIMEOUT,
            Code::Unimplemented => StatusCode::NOT_IMPLEMENTED,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn to_http_error(&self, code: &str, msg: String) -> Response {
        let mut response = if is_request_timeout(self) {
            request_timeout_response(msg)
        } else {
            error::create_error(self.http_status(), code, msg)
        };
        if is_receive_bound_refusal(self) {
            mark_non_retryable(&mut response);
        }
        mark_error_reason(&mut response, self.error_reason());
        response
    }

    fn is_no_answer(&self) -> bool {
        is_transport_failure(self)
            || self.code() == Code::Cancelled
            || dial_failure_without_peer(self).is_some()
            || is_keep_alive_timeout(self)
    }

    fn client_message(&self) -> &str {
        match credential_refusal(self.code()) {
            Some(message) => message,
            None => dial_failure_without_peer(self).unwrap_or_else(|| self.message()),
        }
    }

    fn error_reason(&self) -> &'static str {
        use metrics_labels::*;
        if is_constraint_failure(self) {
            return REASON_CONSTRAINT_FAILED;
        }
        if self.media_fault().is_some() {
            return REASON_MEDIA_FAULT;
        }
        if is_transport_failure(self) {
            return REASON_TRANSPORT_DISCONNECT;
        }
        if is_receive_bound_refusal(self) {
            return REASON_BAD_RESPONSE;
        }
        match self.code() {
            Code::Cancelled => REASON_TRANSPORT_DISCONNECT,
            Code::DeadlineExceeded => REASON_DEADLINE,
            Code::ResourceExhausted => REASON_OVERLOADED,
            Code::Unavailable => REASON_ENGINE_UNAVAILABLE,
            Code::InvalidArgument | Code::FailedPrecondition | Code::OutOfRange => {
                REASON_INVALID_REQUEST
            }
            Code::Internal if is_the_engines_own_report(self) => REASON_ENGINE_ERROR,
            Code::Internal | Code::Unknown | Code::DataLoss => REASON_ENGINE_INTERNAL,
            _ => REASON_OTHER,
        }
    }

    fn media_fault(&self) -> Option<WorkerMediaFault> {
        WorkerMediaFault::from_status(self)
            .or_else(|| {
                (self.code() == Code::Unavailable && names_a_fetch_failure(self.message()))
                    .then_some(WorkerMediaFault::Transient)
            })
            .or_else(|| is_message_size_refusal(self).then_some(WorkerMediaFault::Client))
    }

    fn media_code(&self) -> MediaErrorCode {
        smg_grpc_client::media_code(self)
            .and_then(MediaErrorCode::parse)
            .unwrap_or_else(|| {
                if is_message_size_refusal(self) {
                    MediaErrorCode::TooLarge
                } else {
                    MediaErrorCode::FetchFailed
                }
            })
    }

    fn media_message(&self, fault: WorkerMediaFault) -> String {
        let names_a_fetch = match smg_grpc_client::media_code(self) {
            Some(code) => MediaErrorCode::parse(code) == Some(MediaErrorCode::FetchFailed),
            None => names_a_fetch_failure(self.message()),
        };
        if !names_a_fetch {
            return self.message().to_string();
        }
        match fault {
            WorkerMediaFault::Client => MEDIA_FETCH_FAILED_CLIENT,
            WorkerMediaFault::Transient => MEDIA_FETCH_FAILED_TRANSIENT,
        }
        .to_string()
    }

    fn breaker_status(&self) -> Option<u16> {
        if policy_refusal(self).is_some()
            || is_constraint_failure(self)
            || is_constraint_refusal(self)
            || self.media_fault().is_some()
            || is_receive_bound_refusal(self)
        {
            return None;
        }
        Some(self.http_status().as_u16())
    }

    fn end_status(&self) -> Option<(u16, bool)> {
        self.breaker_status()
            .map(|status| (status, !self.is_no_answer()))
    }

    fn connection_failure(&self) -> Option<&'static str> {
        if is_keep_alive_timeout(self) {
            return Some("keep-alive timeout");
        }
        let mut cause = self.source();
        while let Some(error) = cause {
            if error
                .downcast_ref::<engine_zmq_adapter::EngineLost>()
                .is_some()
            {
                return Some("engine lost");
            }
            let fault = error.downcast_ref::<smg_grpc_client::h2::Error>();
            if fault.is_some_and(|fault| fault.is_io()) {
                return Some("connection lost");
            }
            cause = error.source();
        }
        let dialed = policy_refusal(self).is_none() && dial_failure_without_peer(self).is_some();
        dialed.then_some("connect failed")
    }

    fn constraint_failure_response(&self) -> Option<Response> {
        if !is_constraint_failure(self) {
            return None;
        }
        let mut response = self.to_http_error(CONSTRAINT_FAILED_CODE, self.message().to_string());
        mark_non_retryable(&mut response);
        Some(response)
    }

    fn constraint_refusal_response(&self) -> Option<Response> {
        if !is_constraint_refusal(self) {
            return None;
        }
        let mut response =
            self.to_http_error(UNSUPPORTED_CONSTRAINT_CODE, self.message().to_string());
        mark_non_retryable(&mut response);
        Some(response)
    }
}

/// A status for a log line above DEBUG. An engine's message may quote the request, so only its length
/// shows; the words of a failure of the connection, which carries a source, or of this gateway stay.
/// A worker can send the request timeout's mark and tonic's size words, so both show as fixed words.
pub(crate) struct LogStatus<'a>(pub(crate) &'a tonic::Status);

impl fmt::Display for LogStatus<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self(status) = self;
        let is_local =
            status.source().is_some() || is_own_report(status) || is_the_engines_own_report(status);
        write!(f, "{:?} ({})", status.code(), status.error_reason())?;
        if is_request_timeout(status) {
            write!(f, ": the request timeout passed")
        } else if is_receive_bound_refusal(status) {
            write!(f, ": a message is over the receiver's size limit")
        } else if is_local {
            write!(f, ": {}", status.message())
        } else {
            write!(f, ", message of {} bytes", status.message().len())
        }
    }
}

pub(crate) fn is_the_engines_own_report(status: &tonic::Status) -> bool {
    status.code() == Code::Internal && status.message() == ENGINE_ERROR_MESSAGE
}

pub(crate) trait TonicResultExt {
    fn breaker_status(&self) -> Option<u16>;
}

impl<T> TonicResultExt for Result<T, tonic::Status> {
    fn breaker_status(&self) -> Option<u16> {
        match self {
            Ok(_) => Some(200),
            Err(status) => status.breaker_status(),
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/tonic_ext/tests.rs"]
mod tests;
