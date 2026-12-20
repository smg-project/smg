//! Once a successful HTTP head goes out, a body error cannot change the status.
//! As in gRPC, a typed SSE error event lets the transfer close cleanly. Cut non-SSE
//! transfers short so clients can distinguish a partial document from a complete one.

use std::{error::Error as _, fmt::Write as _, sync::Arc};

use axum::{http::StatusCode, response::Response};
use bytes::Bytes;
use serde_json::json;
use smg_external_router::retry::{is_request_timeout, REQUEST_TIMEOUT_CODE};
use smg_worker::{health::liveness, identity::basic::Worker};
use tracing::warn;

use crate::{
    observability::metrics::{error_reason_from_status, metrics_labels, Metrics},
    routers::grpc::utils::{
        error_type_from_status, route_to_endpoint,
        stream_failure::{MESSAGES_API_ERROR_TYPE, STREAM_ERROR_TYPE},
    },
};

const MESSAGES_ROUTE: &str = "/v1/messages";

/// The relay owns breaker sampling for this successful head. A duplicate success could
/// close a half-open breaker early or reset a closed breaker's failure streak.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeadSuccessRecorded;

pub(crate) fn mark_head_success_recorded(response: &mut Response) {
    response.extensions_mut().insert(HeadSuccessRecorded);
}

/// If [`HeadSuccessRecorded`] is present, skip recording the head even if sampling is deferred.
pub(crate) fn head_success_recorded(response: &Response) -> bool {
    response.extensions().get::<HeadSuccessRecorded>().is_some()
}

/// Count upstream body errors against the worker as for a failed dispatch.
/// A timeout counts as 504 and other errors as 502.
pub(crate) struct UpstreamCut {
    status: StatusCode,
    cause: String,
    code: Option<&'static str>,
}

impl UpstreamCut {
    pub(crate) fn of(error: &reqwest::Error) -> Self {
        let status = if error.is_timeout() {
            StatusCode::GATEWAY_TIMEOUT
        } else {
            StatusCode::BAD_GATEWAY
        };
        Self {
            status,
            cause: cause(error),
            code: is_request_timeout(error).then_some(REQUEST_TIMEOUT_CODE),
        }
    }

    pub(crate) fn status(&self) -> StatusCode {
        self.status
    }
}

/// Client-facing transport errors in both HTTP routers include the sources, outermost
/// first, since the cause may be buried in the chain. Strip reqwest's URL suffix from
/// the outer error to keep the worker address out of the response.
pub(crate) fn cause(error: &reqwest::Error) -> String {
    let mut text = error.to_string();
    if let Some(url) = error.url() {
        let kept = text
            .strip_suffix(')')
            .and_then(|rest| rest.strip_suffix(url.as_str()))
            .and_then(|rest| rest.strip_suffix(" for url ("))
            .map(str::len);
        if let Some(len) = kept {
            text.truncate(len);
        }
    }
    let mut source = error.source();
    while let Some(inner) = source {
        let _ = write!(text, ": {inner}");
        source = inner.source();
    }
    text
}

/// The relay keeps the worker and its metric labels for failures after the head.
pub(crate) struct RelaySource {
    model: String,
    route: &'static str,
    worker: Arc<dyn Worker>,
    worker_type: &'static str,
    backend: &'static str,
}

impl RelaySource {
    /// Defaults to the regular worker and backend labels.
    pub(crate) fn new(model: &str, route: &'static str, worker: Arc<dyn Worker>) -> Self {
        Self::with_labels(
            model,
            route,
            worker,
            metrics_labels::WORKER_REGULAR,
            metrics_labels::BACKEND_REGULAR,
        )
    }

    /// Charge a decode stream's cut to its decode worker under the PD backend.
    pub(crate) fn decode_side(model: &str, route: &'static str, worker: Arc<dyn Worker>) -> Self {
        Self::with_labels(
            model,
            route,
            worker,
            metrics_labels::WORKER_DECODE,
            metrics_labels::BACKEND_PD,
        )
    }

    fn with_labels(
        model: &str,
        route: &'static str,
        worker: Arc<dyn Worker>,
        worker_type: &'static str,
        backend: &'static str,
    ) -> Self {
        Self {
            model: model.to_string(),
            route,
            worker,
            worker_type,
            backend,
        }
    }

    pub(crate) fn worker(&self) -> &dyn Worker {
        self.worker.as_ref()
    }

    pub(crate) fn worker_arc(&self) -> &Arc<dyn Worker> {
        &self.worker
    }

    /// The route the response answers: its API shapes the answer's usage.
    pub(crate) fn route(&self) -> &'static str {
        self.route
    }

    /// Count a cut after a successful head under the same `error_type` for worker and router.
    /// The relay can outlive the attempt, so record the breaker outcome outside its ledger.
    /// A retry on the same worker can therefore count both a failed head and a later cut.
    /// The request span supplies the request ID for the warning.
    pub(crate) fn account(&self, cut: &UpstreamCut, bytes_relayed: u64) {
        let error_type = error_type_from_status(cut.status);
        let reason = error_reason_from_status(cut.status);
        warn!(
            worker = self.worker.redacted_url(),
            worker_type = self.worker_type,
            route = self.route,
            bytes_relayed,
            http_status = cut.status.as_u16(),
            error_type,
            reason,
            "Stream ended by the worker before completion: {}",
            cut.cause
        );
        if cut.status != StatusCode::GATEWAY_TIMEOUT {
            liveness::on_transport_failure(&self.worker, "http stream");
        }
        self.worker.record_outcome(cut.status.as_u16());
        Metrics::record_worker_error(
            self.worker_type,
            metrics_labels::CONNECTION_HTTP,
            error_type,
        );
        Metrics::record_router_error(
            metrics_labels::ROUTER_HTTP,
            self.backend,
            metrics_labels::CONNECTION_HTTP,
            &self.model,
            route_to_endpoint(self.route),
            error_type,
            reason,
        );
    }

    /// Use the gRPC path's SSE error types for worker failures.
    /// - Messages uses `api_error` in an `error` event. Its protocol has no `[DONE]`.
    /// - OpenAI-style routes (Chat Completions, Completions, generate, Responses) use
    ///   `stream_error` then `[DONE]`. Only the request's own timeout gets the unary 504 code.
    pub(crate) fn error_event(&self, cut: &UpstreamCut) -> Bytes {
        let message = format!("Stream error: {}", cut.cause);
        if self.route == MESSAGES_ROUTE {
            let event = json!({
                "type": "error",
                "error": {"type": MESSAGES_API_ERROR_TYPE, "message": message},
            });
            Bytes::from(format!("event: error\ndata: {event}\n\n"))
        } else {
            let mut error = json!({"message": message, "type": STREAM_ERROR_TYPE});
            if let Some(code) = cut.code {
                error["code"] = json!(code);
            }
            let event = json!({"error": error});
            Bytes::from(format!("data: {event}\n\ndata: [DONE]\n\n"))
        }
    }

    /// Pass the tail kept by [`note_sent`]. Start [`Self::error_event`] on a fresh frame
    /// so a cut mid-line cannot merge the partial line with the error.
    pub(crate) fn error_event_on_its_own_frame(
        &self,
        cut: &UpstreamCut,
        sent_tail: &[u8],
    ) -> Bytes {
        let event = self.error_event(cut);
        if on_frame_boundary(sent_tail) {
            return event;
        }
        let mut framed = Vec::with_capacity(event.len() + 2);
        framed.extend_from_slice(b"\n\n");
        framed.extend_from_slice(&event);
        Bytes::from(framed)
    }
}

/// Treat an empty tail as the start of the stream, already on a frame boundary.
pub(crate) fn on_frame_boundary(tail: &[u8]) -> bool {
    tail.is_empty() || tail.ends_with(b"\n\n") || tail.ends_with(b"\r\n\r\n")
}

/// Four inline bytes suffice to detect a blank line even when `\r\n\r\n` spans chunks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SentTail {
    bytes: [u8; 4],
    len: usize,
}

impl SentTail {
    /// The bytes, oldest first, for [`on_frame_boundary`].
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

pub(crate) fn note_sent(tail: &mut SentTail, bytes: &[u8]) {
    let fresh = &bytes[bytes.len().saturating_sub(4)..];
    let keep = (4 - fresh.len()).min(tail.len);
    let kept_from = tail.len - keep;
    tail.bytes.copy_within(kept_from..tail.len, 0);
    tail.bytes[keep..keep + fresh.len()].copy_from_slice(fresh);
    tail.len = keep + fresh.len();
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/stream_failure/tests.rs"]
mod tests;
