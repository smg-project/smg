//! Once a successful HTTP head goes out, a body error cannot change the status, so SSE gets a typed
//! error event and non-SSE transfers are cut short.

use std::{error::Error as _, fmt::Write as _, sync::Arc};

use axum::{http::StatusCode, response::Response};
use bytes::Bytes;
use serde_json::json;
use smg_external_router::retry::{is_request_timeout, REQUEST_TIMEOUT_CODE};
use smg_grand_central::engine::TEXT_BYTES_PER_TOKEN;
use smg_worker::{identity::basic::Worker, runtime::UnreadTokensGuard};
use tracing::warn;

use super::{super::common::copies::LiveMirror, answer_times::AnswerTimes, usage::ReportedUsage};
use crate::{
    observability::metrics::{
        error_reason_from_status, metrics_labels, Metrics, StreamingMetricsParams,
    },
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

pub(crate) fn head_success_recorded(response: &Response) -> bool {
    response.extensions().get::<HeadSuccessRecorded>().is_some()
}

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

/// Strip reqwest's URL suffix from the outer error to keep the worker address out of the response.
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

/// How the HTTP worker's connection failed (`None` for request timeouts, HTTP/2 resets, bad data).
pub(crate) fn connection_failure(error: &reqwest::Error) -> Option<&'static str> {
    use std::io::{Error as Io, ErrorKind as K};
    // A connect timeout sets both `is_connect()` and `is_timeout()`, so this check comes first.
    if error.is_connect() {
        return Some("connect failed");
    }
    let lost_io = |e: &Io| {
        matches!(
            e.kind(),
            K::UnexpectedEof | K::ConnectionReset | K::ConnectionAborted | K::BrokenPipe
        )
    };
    let lost = !error.is_timeout()
        && std::iter::successors(error.source(), |&e| e.source()).any(|e| {
            e.downcast_ref::<hyper::Error>()
                .is_some_and(hyper::Error::is_incomplete_message)
                || e.downcast_ref::<smg_grpc_client::h2::Error>()
                    .is_some_and(smg_grpc_client::h2::Error::is_io)
                || e.downcast_ref::<Io>().is_some_and(lost_io)
        });
    lost.then_some("connection lost")
}

/// Takes a regular HTTP worker out of routing on connection failure, before its load guard drops.
pub(crate) fn cool_down_if_disconnected(worker: &Arc<dyn Worker>, error: &reqwest::Error) {
    use smg_worker::{health::liveness, identity::basic::WorkerType};
    let regular = (*worker.worker_type() == WorkerType::Regular).then_some(worker);
    if let (Some(worker), Some(cause)) = (regular, connection_failure(error)) {
        liveness::on_request_transport_failure(worker, cause);
    }
}

pub(crate) struct RelaySource {
    model: String,
    route: &'static str,
    worker: Arc<dyn Worker>,
    worker_type: &'static str,
    backend: &'static str,
    pub(crate) times: Option<AnswerTimes>,
    pub(crate) mirror: Option<LiveMirror>,
    /// The request's ID where its answer writes a log line, which then needs the answer's usage.
    pub(crate) logged_id: Option<String>,
    unread_credit: Option<UnreadTokensGuard>,
}

impl RelaySource {
    pub(crate) fn new(model: &str, route: &'static str, worker: Arc<dyn Worker>) -> Self {
        Self::with_labels(
            model,
            route,
            worker,
            metrics_labels::WORKER_REGULAR,
            metrics_labels::BACKEND_REGULAR,
        )
    }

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
            times: None,
            mirror: None,
            logged_id: None,
            unread_credit: None,
        }
    }

    pub(crate) fn hold_unread(&mut self, tokens: u32) {
        if tokens != 0 {
            if let Some(rt) = self.worker.runtime_state() {
                self.unread_credit = rt.hold_unread_tokens(tokens);
            }
        }
    }

    pub(crate) fn release_unread_credit(&self) {
        if let Some(credit) = &self.unread_credit {
            credit.release();
        }
    }

    pub(crate) fn end_mirror(&mut self, outcome: &'static str) {
        if let Some(mirror) = self.mirror.take() {
            mirror.finish((outcome, None));
        }
    }

    pub(crate) fn skip_mirror_oversized(&mut self) {
        if let Some(mirror) = self.mirror.take() {
            mirror.oversized();
        }
    }

    pub(crate) fn worker(&self) -> &dyn Worker {
        self.worker.as_ref()
    }

    pub(crate) fn cool_down_if_disconnected(&self, error: &reqwest::Error) {
        cool_down_if_disconnected(&self.worker, error);
    }

    pub(crate) fn route(&self) -> &'static str {
        self.route
    }

    /// The relay can outlive the attempt, so a retry on the same worker can count both a failed
    /// head and a later cut.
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

    /// Call at the end of an answer that ended well. `read_usage` runs after the clock stopped.
    pub(crate) fn record_times(&mut self, read_usage: impl FnOnce() -> Option<ReportedUsage>) {
        let Some((first_token, whole)) = self.times.take().and_then(AnswerTimes::ended) else {
            return self.end_mirror("error");
        };
        if let Some(mirror) = self.mirror.take() {
            mirror.finish(("ok", Some((first_token, whole))));
        }
        let usage = read_usage();
        Metrics::record_streaming_metrics(StreamingMetricsParams {
            request_id: self.logged_id.as_deref(),
            router_type: metrics_labels::ROUTER_HTTP,
            backend_type: self.backend,
            model_id: &self.model,
            endpoint: route_to_endpoint(self.route),
            ttft: first_token,
            generation_duration: whole,
            input_tokens: usage.and_then(|usage| usage.known_input(self.route)),
            cached_tokens: usage.and_then(|usage| usage.cached_tokens),
            output_tokens: usage.map_or(0, |usage| usage.output_tokens),
            ..Default::default()
        });
    }

    /// The Messages protocol has no `[DONE]`; only the request's own timeout gets the unary 504
    /// code.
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

pub(crate) fn prompt_unread_tokens(t: Option<&[u32]>, text: Option<&str>, bytes: usize) -> u32 {
    if let Some(tokens) = t.filter(|ids| !ids.is_empty()) {
        return u32::try_from(tokens.len()).unwrap_or(u32::MAX);
    }
    let len = text.filter(|s| !s.is_empty()).map_or(bytes, str::len);
    u32::try_from(len / TEXT_BYTES_PER_TOKEN as usize).unwrap_or(u32::MAX)
}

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
