//! Extension traits for tonic gRPC types.

use std::sync::Arc;

use axum::response::Response;
use http::StatusCode;
use llm_multimodal::MediaErrorCode;
use smg_grpc_client::{
    channel::{credential_refusal, policy_refusal},
    dial_failure_without_peer, is_constraint_failure, is_constraint_refusal, is_keep_alive_timeout,
    is_request_timeout, is_transport_failure, WorkerMediaFault,
};
use smg_worker::{health::liveness, identity::basic::Worker};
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

/// Keep the message generic because the reference can fail for several reasons.
const MEDIA_FETCH_FAILED_CLIENT: &str =
    "The media could not be fetched from the reference the request gives: check the reference and what it leads to";

const MEDIA_FETCH_FAILED_TRANSIENT: &str =
    "The media could not be fetched from its URL for now: its host did not answer in time or failed; a retry may succeed";

pub(crate) trait TonicStatusExt {
    /// For [`Self::media_fault`], 400 signals a request fault such as a bad reference and 502
    /// signals origin trouble that may pass (fetch timeout, 5xx or broken transfer). The
    /// worker's own media failures carry no media fault and keep their 5xx. Transport failures
    /// and worker cancellations are gateway failures (502), as is a response over the receive
    /// bound, where ordinary `OUT_OF_RANGE` maps to 400.
    fn http_status(&self) -> StatusCode;

    /// Carries [`Self::error_reason`] for the router's `error_reason_for_response` metric lookup.
    /// The gateway's `--grpc-request-timeout-secs` timeout overrides the caller's code with a
    /// terminal 504 (`call_upstream_timeout`) to spare the client a second timeout.
    fn to_http_error(&self, code: &str, msg: String) -> Response;

    /// A failed dial, in-flight transport failure, worker cancellation or keep-alive timeout
    /// counts as no worker answer.
    fn is_no_answer(&self) -> bool;

    /// A client sees neither the worker address in a dial failure nor credentials a worker echoes.
    fn client_message(&self) -> &str;

    /// The router's `reason` label (`metrics_labels::REASON_*`) distinguishes causes within
    /// an HTTP class. Keep shared checks in the same order as [`Self::http_status`].
    fn error_reason(&self) -> &'static str;

    /// Prefer a recognized `smg-media-fault` trailer. For compatibility with older workers,
    /// fall back to a transient fault on `UNAVAILABLE` with the connector's fetch wording.
    /// Otherwise, a [message size refusal](is_message_size_refusal) counts as a client fault.
    fn media_fault(&self) -> Option<WorkerMediaFault>;

    /// Use the worker's recognized `smg-media-code`, including `invalid_multimodal_request`
    /// for media rejected as sent. For missing or unknown codes, use `media_too_large` for
    /// a [message size refusal](is_message_size_refusal) and `media_fetch_failed` otherwise.
    fn media_code(&self) -> MediaErrorCode;

    /// Use the gateway's message for the given fault only when `smg-media-code` says
    /// `media_fetch_failed` or, without a code, [`names_a_fetch_failure`] matches; the worker's
    /// fetch details stay in the log. Every other failure keeps the worker's message, unknown
    /// codes too, even when [`Self::media_code`] defaults to a fetch.
    fn media_message(&self, fault: WorkerMediaFault) -> String;

    /// Return `None` for local policy refusals, failed or refused constraints, media faults
    /// and responses above the [receive bound](is_receive_bound_refusal). These say nothing
    /// about worker health. The circuit breaker samples the HTTP status otherwise.
    fn breaker_status(&self) -> Option<u16>;

    /// The [sample](Self::breaker_status) and whether the worker answered. Without a sample there
    /// is no report.
    fn end_status(&self) -> Option<(u16, bool)>;

    /// For the `smg-constraint-failed: engine` trailer, return a terminal 422 under
    /// [`CONSTRAINT_FAILED_CODE`] with the worker's message. Other statuses return `None`.
    /// Terminal because a replay on this or another worker of the kind costs another prefill and
    /// fails the same way.
    fn constraint_failure_response(&self) -> Option<Response>;

    /// For the `smg-constraint-refused: worker` trailer, return a terminal 400 under
    /// [`UNSUPPORTED_CONSTRAINT_CODE`] with the worker's explanation of which constraint it
    /// cannot enforce and why. Omit side-specific codes and wording even on a disaggregated pair.
    /// Skipping retries assumes all workers of that kind refuse it alike. Mixing grammar
    /// backends for one model can break that assumption. Other statuses return `None`.
    fn constraint_refusal_response(&self) -> Option<Response>;
}

/// The connector's wording marks connection failures and fetch timeouts from older workers
/// that omit the fault or code trailer.
fn names_a_fetch_failure(message: &str) -> bool {
    message.contains("HTTP error while fetching media")
        || (message.contains("media fetch") && message.contains("timed out after"))
}

/// The four-byte gRPC length prefix limits both the gateway's encoder (e.g. pixel tensors
/// in `Generate`) and a worker encoding its own hop. Retrying cannot shrink the request.
/// Recheck tonic 0.14's private `codec::encode::finish_encoding` wording on upgrades.
/// Tests construct the status by hand to avoid encoding over 4 GiB.
fn names_the_frame_cap(message: &str) -> bool {
    message.contains("Cannot return body with more than 4GB")
}

/// The same encoder as [`names_the_frame_cap`] can enforce a lower `max_encoding_message_size`.
/// This gateway sets no lower limit, but an operator's build may.
fn names_the_encoding_limit(message: &str) -> bool {
    message.contains("encoded message length too large")
}

/// grpcio 1.81.1+ uses this server prefix for size refusals before any handler runs.
/// Recheck the wording on upgrades. `CLIENT:` can describe a response on a worker's own hop.
/// Skipping retries assumes workers of the same kind agree on `grpc.max_receive_message_length`.
/// Python servicers default to 256 MiB. TokenSpeed's Python servicer reads
/// `TOKENSPEED_GRPC_MAX_MESSAGE_BYTES`. Rust generation servers set tonic's limit to `usize::MAX`.
fn names_a_receive_limit(message: &str) -> bool {
    message.starts_with("SERVER: Received message larger than max")
}

/// Both encoding and server receive limits apply to the whole request. Even a large
/// constraint without media can trigger the same `media_too_large` fallback.
fn is_message_size_refusal(status: &tonic::Status) -> bool {
    match status.code() {
        Code::ResourceExhausted => {
            names_the_frame_cap(status.message()) || names_a_receive_limit(status.message())
        }
        Code::OutOfRange => names_the_encoding_limit(status.message()),
        _ => false,
    }
}

/// The gateway can't read an answer over `max_decoding_message_size` (tonic's default if unset).
/// The request was valid and the worker did nothing wrong. Another worker's answer would
/// be as large, so do not retry. Recheck tonic 0.14's private `codec::decode` wording on upgrades.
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
        // Before the code match, so the breaker samples a 502 and the retry layer can try another
        // worker: tonic can map HTTP/2 faults to apparent rate limits or worker errors and socket
        // failures to UNKNOWN (see `is_transport_failure`).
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
            // Liveness also treats CANCELLED as a connection failure (closed link or stream reset).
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

pub(crate) fn is_request_transport_failure(status: &tonic::Status) -> bool {
    is_transport_failure(status)
        || is_keep_alive_timeout(status)
        || (dial_failure_without_peer(status).is_some() && policy_refusal(status).is_none())
}

pub(crate) fn note_grpc_transport_failure(worker: &Arc<dyn Worker>, status: &tonic::Status) {
    if is_request_transport_failure(status) {
        liveness::on_transport_failure(worker, "grpc request");
    }
}

/// `Complete` with finish reason `error` reports engine failure without a specific cause.
/// ZMQ adapters use the same message to distinguish this from a failed call to the worker.
pub(crate) fn is_the_engines_own_report(status: &tonic::Status) -> bool {
    status.code() == Code::Internal && status.message() == ENGINE_ERROR_MESSAGE
}

pub(crate) trait TonicResultExt {
    /// Sample 200 for success. For errors, see [`TonicStatusExt::breaker_status`].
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
