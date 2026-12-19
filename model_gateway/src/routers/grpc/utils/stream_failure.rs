//! A streaming response that ends before its final chunk: what the client is told and what
//! the gateway counts.
//!
//! Once the response headers are out, a failure cannot change the status code: it reaches the
//! client as an SSE error event followed by `[DONE]`.
//!
//! - A status the engine answered after the response began (its connection broke, its server
//!   cancelled the stream, it finished the request with an error of its own, or it rejected
//!   the request after its first chunk) is classed as a failed dispatch of the same status is,
//!   by [`UpstreamClass`]. So is a dispatch the engine answered with a status (a refusal before
//!   the first token), so the worker is charged for it exactly when it would be for the same
//!   status after the first token ([`UpstreamClass::account_dispatch_failure`]).
//! - The worker whose stream it was (the one worker, a decode side, or the prefill side
//!   drained after the response began) is charged (its circuit breaker, the worker-error
//!   family) only for the classes a failed dispatch charges it for. The prefill side the
//!   sequential dispatch drains before the response begins is classed as a dispatch, the
//!   class its breaker sample comes from.
//! - The router-error family counts every one under the same `error_type`.
//! - A worker's report that the engine could not continue the request under its constraint is
//!   the request's outcome: counted under its own `error_type`, charged to no worker; the
//!   event names it by the `code` the HTTP answer carries.
//! - A reading that panicked in the gateway (`utils::isolation`) is the request's own failure:
//!   an `internal_error` event under `reader_panicked`, charged to no worker, counted under
//!   the table that read the output ([`Panicked::record`]).

use std::{fmt, sync::Arc};

use axum::http::StatusCode;
use smg_external_router::retry::REQUEST_TIMEOUT_CODE;
use smg_grpc_client::{is_constraint_failure, is_constraint_refusal, is_request_timeout};
use smg_worker::identity::{
    basic::{ConnectionModeExt, Worker, WorkerTypeExt},
    endpoint::Endpoint,
};
use tracing::{error, warn};

use super::{
    chat_utils::{send_error_sse_with_code, SseSender},
    isolation::{Panicked, READER_PANICKED_CODE},
    metrics::error_type_from_status,
    pd_bootstrap::{account_pd_side_failure, dead_rendezvous_of, DeadRendezvous},
    tonic_ext::{
        is_the_engines_own_report, TonicStatusExt, CONSTRAINT_FAILED_CODE,
        UNSUPPORTED_CONSTRAINT_CODE,
    },
};
use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        error::error_type_for_status,
        grpc::context::{DispatchMetadata, WorkerSelection},
    },
};

/// The SSE error `type` of a stream the worker failed; the Responses pipeline's too.
pub(crate) const STREAM_ERROR_TYPE: &str = "stream_error";
/// The SSE error `type` of a failure in the gateway's own processing.
pub(crate) const INTERNAL_ERROR_TYPE: &str = "internal_error";
/// The messages API's error `type` for a server-side failure, which its clients already read for
/// a stream that failed.
pub(crate) const MESSAGES_API_ERROR_TYPE: &str = "api_error";

/// Which of a request's worker streams ended with the error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UpstreamStream {
    /// The stream that answers the request: the one worker's, or a pair's decode side.
    Answer,
    /// A pair's prefill side, drained before the answer.
    Prefill,
}

/// How a status the engine answered after the response began is classed: as a failed
/// dispatch of the same status answers and counts, on either side of the first chunk. The one
/// report a failed dispatch never sees, the engine finishing the request with an error of its
/// own, is an `engine_error`: the worker's failure, told apart from a failed call to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UpstreamClass {
    pub(crate) http: StatusCode,
    pub(crate) error_type: &'static str,
    pub(crate) reason: &'static str,
    /// What the worker's circuit breaker samples; `None` for a failure that says nothing about
    /// the worker (the request's media).
    pub(crate) breaker_sample: Option<u16>,
}

impl UpstreamClass {
    /// The class of `status`, through the dispatch path's own mapping
    /// ([`TonicStatusExt::http_status`]): the same status is the same failure on either side
    /// of the first chunk.
    pub(crate) fn of(status: &tonic::Status) -> Self {
        let http = status.http_status();
        let error_type = if is_constraint_failure(status) {
            metrics_labels::ERROR_CONSTRAINT
        } else if is_the_engines_own_report(status) {
            metrics_labels::ERROR_ENGINE
        } else if status.media_fault().is_some() {
            // The request's media failed, on either side of the fetch: counted as the request's
            // error (the reference is its input), never the worker's, whatever the status says.
            metrics_labels::ERROR_VALIDATION
        } else {
            error_type_from_status(http)
        };
        Self {
            http,
            error_type,
            reason: status.error_reason(),
            breaker_sample: status.breaker_status(),
        }
    }

    /// Counts a dispatch the worker answered `status` to, when the status is the worker's
    /// failure. Once per attempt, next to the breaker sample the attempt takes through its
    /// ledger; the client's status and the router-error family are the pipeline's.
    pub(crate) fn account_dispatch_failure(
        worker_type: &'static str,
        connection_mode: &'static str,
        status: &tonic::Status,
    ) {
        Self::of(status).account_worker_failure(worker_type, connection_mode);
    }

    /// Counts a stream `status` ended with, when it is the worker's failure, next to the
    /// breaker sample as everywhere else.
    pub(crate) fn account_stream_failure(
        worker_type: &'static str,
        connection_mode: &'static str,
        status: &tonic::Status,
    ) {
        Self::of(status).account_worker_failure(worker_type, connection_mode);
    }

    /// One sample of the worker-error family, when the status is the worker's failure AND the
    /// breaker samples it (the request's own media failure is not the worker's).
    fn account_worker_failure(&self, worker_type: &'static str, connection_mode: &'static str) {
        if self.breaker_sample.is_some() && self.is_worker_failure() {
            Metrics::record_worker_error(worker_type, connection_mode, self.error_type);
        }
    }

    /// Counts a stream `status` ended with, read into a non-streamed answer, against `worker` in
    /// the worker-error family when it is the worker's failure: what [`StreamSource::account`]
    /// does for a streamed answer, without the event. The client's status and router-error family
    /// are the pipeline's.
    pub(crate) fn account_collected_failure(worker: &dyn Worker, status: &tonic::Status) {
        Self::account_stream_failure(
            worker.worker_type().as_metric_label(),
            worker.connection_mode().as_metric_label(),
            status,
        );
    }

    /// Whether the status is the worker's failure: a server error, a timeout or the engine's
    /// own report. A request's own fault and capacity pushback are not.
    pub(crate) fn is_worker_failure(&self) -> bool {
        matches!(
            self.error_type,
            metrics_labels::ERROR_BACKEND
                | metrics_labels::ERROR_TIMEOUT
                | metrics_labels::ERROR_ENGINE
        )
    }

    /// The error `type` the client reads: `worker_failure` for the worker's failure, else the
    /// type the HTTP error body carries for the status, as had it come before the first chunk.
    fn client_type(&self, worker_failure: &'static str) -> &'static str {
        if self.is_worker_failure() {
            worker_failure
        } else {
            error_type_for_status(self.http)
        }
    }
}

/// Why a streaming response ended before its final chunk.
#[derive(Debug)]
pub(crate) enum StreamFailure {
    /// The engine's stream ended with an error after the response began: a broken connection,
    /// a status after its first chunk, or an error of the engine's own
    /// (`finish_reason == "error"`).
    Upstream {
        status: tonic::Status,
        /// How far the response had come.
        completion_tokens: u32,
        stream: UpstreamStream,
        /// The pair's bootstrap port, if [`StreamSource::explain`] found it dead.
        rendezvous: Option<DeadRendezvous>,
    },
    Internal(String),
    /// The gateway's reading of the response panicked (`utils::isolation`).
    Panicked(Panicked),
}

impl StreamFailure {
    pub(crate) fn upstream(status: tonic::Status, completion_tokens: u32) -> Self {
        Self::Upstream {
            status,
            completion_tokens,
            stream: UpstreamStream::Answer,
            rendezvous: None,
        }
    }

    pub(crate) fn prefill(status: tonic::Status) -> Self {
        Self::Upstream {
            status,
            completion_tokens: 0,
            stream: UpstreamStream::Prefill,
            rendezvous: None,
        }
    }

    /// The class of an upstream failure's status; none for the gateway's own failures.
    pub(crate) fn class(&self) -> Option<UpstreamClass> {
        match self {
            Self::Upstream { status, .. } => Some(UpstreamClass::of(status)),
            Self::Internal(_) | Self::Panicked(_) => None,
        }
    }

    /// The `type` of the SSE error event: `stream_error` for a stream the worker failed, the
    /// HTTP error body's type for any other status the engine answered, `internal_error` for the
    /// gateway's own failure.
    pub(crate) fn error_type(&self) -> &'static str {
        self.class().map_or(INTERNAL_ERROR_TYPE, |class| {
            class.client_type(STREAM_ERROR_TYPE)
        })
    }

    /// The same for the messages API's error event (`api_error` for a server-side failure).
    pub(crate) fn messages_error_type(&self) -> &'static str {
        self.class().map_or(MESSAGES_API_ERROR_TYPE, |class| {
            class.client_type(MESSAGES_API_ERROR_TYPE)
        })
    }

    /// The `code` of the SSE error event, when the failure has one of its own: the code the
    /// HTTP answer to the same failure carries:
    /// - `constraint_failed`: a worker's report that the engine could not continue the
    ///   request under its constraint;
    /// - `unsupported_constraint`: a worker's refusal of a constraint its engine cannot
    ///   enforce (a grammar it failed to compile after the call returned);
    /// - `call_upstream_timeout`: a stream the gateway's request timeout cut;
    /// - `reader_panicked`: a reading that panicked.
    pub(crate) fn code(&self) -> Option<&'static str> {
        match self {
            Self::Upstream { status, .. } if is_constraint_failure(status) => {
                Some(CONSTRAINT_FAILED_CODE)
            }
            Self::Upstream { status, .. } if is_constraint_refusal(status) => {
                Some(UNSUPPORTED_CONSTRAINT_CODE)
            }
            Self::Upstream { status, .. } if is_request_timeout(status) => {
                Some(REQUEST_TIMEOUT_CODE)
            }
            Self::Panicked(_) => Some(READER_PANICKED_CODE),
            Self::Upstream { .. } | Self::Internal(_) => None,
        }
    }
}

impl From<Panicked> for StreamFailure {
    fn from(panicked: Panicked) -> Self {
        Self::Panicked(panicked)
    }
}

impl From<String> for StreamFailure {
    fn from(message: String) -> Self {
        Self::Internal(message)
    }
}

impl From<&str> for StreamFailure {
    fn from(message: &str) -> Self {
        Self::Internal(message.to_string())
    }
}

impl fmt::Display for StreamFailure {
    /// The `message` of the SSE error event; an upstream failure keeps the wording clients
    /// already read, then the dead rendezvous port if the gateway found one. A refused
    /// constraint is the worker's words alone, as its collected 400 is.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Upstream { status, .. } if is_constraint_refusal(status) => {
                f.write_str(status.message())
            }
            Self::Upstream {
                status,
                stream: UpstreamStream::Answer,
                rendezvous,
                ..
            } => {
                write!(f, "Stream error: {}", status.client_message())?;
                match rendezvous {
                    Some(rendezvous) => write!(f, "; {rendezvous}"),
                    None => Ok(()),
                }
            }
            Self::Upstream {
                status,
                stream: UpstreamStream::Prefill,
                ..
            } => write!(f, "Prefill stream error: {}", status.client_message()),
            Self::Internal(message) => f.write_str(message),
            Self::Panicked(panicked) => write!(f, "{panicked}"),
        }
    }
}

/// The per-choice state at the engine's `index` (the unit's own on the completion stream); an
/// index past the request's choices is a decoding failure.
pub(crate) fn choice_mut<T>(choices: &mut [T], index: u32) -> Result<&mut T, StreamFailure> {
    let expected = choices.len();
    choices.get_mut(index as usize).ok_or_else(|| {
        StreamFailure::from(format!(
            "engine sent choice index {index}; the request expects {expected} choice(s)"
        ))
    })
}

/// Where a streaming response is read from, kept for accounting a failure after it began.
#[derive(Clone)]
pub(crate) struct StreamSource {
    request_id: String,
    model: String,
    endpoint: &'static str,
    backend_type: &'static str,
    /// The worker whose stream ends the response: the one worker, or a pair's decode side.
    worker: Option<Arc<dyn Worker>>,
    worker_type: &'static str,
    prefill: Option<Arc<dyn Worker>>,
}

impl StreamSource {
    /// The response to `dispatch` on `endpoint`, read from the selection's one worker or its
    /// decode side.
    pub(crate) fn new(
        workers: Option<&WorkerSelection>,
        dispatch: &DispatchMetadata,
        endpoint: &'static str,
    ) -> Self {
        let (worker, worker_type) = match workers {
            Some(selection) => match selection.decode_worker() {
                Some(decode) => (Some(Arc::clone(decode)), metrics_labels::WORKER_DECODE),
                None => (selection.single().cloned(), metrics_labels::WORKER_REGULAR),
            },
            None => (None, metrics_labels::WORKER_REGULAR),
        };
        Self {
            request_id: dispatch.request_id.clone(),
            model: dispatch.model.clone(),
            endpoint,
            backend_type: metrics_labels::BACKEND_REGULAR,
            worker,
            worker_type,
            prefill: workers.and_then(WorkerSelection::prefill_worker).cloned(),
        }
    }

    pub(crate) fn with_backend(mut self, backend_type: &'static str) -> Self {
        self.backend_type = backend_type;
        self
    }

    /// The failure with the dead bootstrap port on it, when the decode side of a pair the
    /// engine failed before its first token, with no reason of its own, finds the pair's port
    /// dead when probed now ([`dead_rendezvous_of`]); `None` for any other failure.
    pub(crate) async fn explain(&self, failure: &StreamFailure) -> Option<StreamFailure> {
        let StreamFailure::Upstream {
            status,
            completion_tokens: 0,
            stream: UpstreamStream::Answer,
            rendezvous: None,
        } = failure
        else {
            return None;
        };
        let rendezvous = dead_rendezvous_of(self.prefill.as_ref(), status).await?;
        Some(StreamFailure::Upstream {
            status: status.clone(),
            completion_tokens: 0,
            stream: UpstreamStream::Answer,
            rendezvous: Some(rendezvous),
        })
    }

    /// Logs and counts `failure`: a status the engine answered after the response began, as
    /// the module doc says, on the side whose stream it was, with one WARN naming the worker,
    /// its side, the request, the class and how far the response had come (and the pair's dead
    /// bootstrap port, if one explained it). A failure of the gateway's own processing leaves
    /// the worker's record alone; a reading that panicked is recorded by [`Panicked::record`].
    pub(crate) fn account(&self, failure: &StreamFailure) {
        if let StreamFailure::Panicked(panicked) = failure {
            panicked.record(&self.request_id, &self.model);
            return;
        }
        let StreamFailure::Upstream {
            status,
            completion_tokens,
            stream,
            rendezvous,
        } = failure
        else {
            return;
        };
        let (worker, worker_type) = match stream {
            UpstreamStream::Answer => (self.worker.as_ref(), self.worker_type),
            UpstreamStream::Prefill => (self.prefill.as_ref(), metrics_labels::WORKER_PREFILL),
        };
        let class = UpstreamClass::of(status);
        let worker_url = worker.map_or("none", |worker| worker.url());
        match rendezvous {
            Some(DeadRendezvous(port)) => warn!(
                request_id = %self.request_id,
                worker = %Endpoint::redacted_str(worker_url),
                worker_type,
                completion_tokens,
                grpc_code = ?status.code(),
                http_status = class.http.as_u16(),
                error_type = class.error_type,
                reason = class.reason,
                prefill = self.prefill.as_ref().map_or("none", |prefill| prefill.redacted_url()),
                bootstrap_host = port.host.as_str(),
                bootstrap_port = port.port,
                bootstrap_port_source = port.source.label(),
                probe_error = %port.error,
                "Stream ended by the engine before completion, and the prefill side's bootstrap \
                 port did not accept a connection: the sides could not rendezvous: {}",
                status.message()
            ),
            None => warn!(
                request_id = %self.request_id,
                worker = %Endpoint::redacted_str(worker_url),
                worker_type,
                completion_tokens,
                grpc_code = ?status.code(),
                http_status = class.http.as_u16(),
                error_type = class.error_type,
                reason = class.reason,
                "Stream ended by the engine before completion: {}",
                status.message()
            ),
        }
        if let (Some(worker), Some(sample)) = (worker, class.breaker_sample) {
            worker.record_outcome(sample);
        }
        // A decode side the engine retired with its rendezvous verdict also counts under the
        // rendezvous family; the prefill side's failure is counted where its stream is drained.
        if matches!(stream, UpstreamStream::Answer) && worker_type == metrics_labels::WORKER_DECODE
        {
            account_pd_side_failure(worker_type, status);
        }
        // Under the worker's own transport label, as the dispatch sites count; the router family
        // below keeps its gRPC-router label.
        class.account_worker_failure(
            worker_type,
            worker.map_or(metrics_labels::CONNECTION_GRPC, |worker| {
                worker.connection_mode().as_metric_label()
            }),
        );
        Metrics::record_router_error(
            metrics_labels::ROUTER_GRPC,
            self.backend_type,
            metrics_labels::CONNECTION_GRPC,
            &self.model,
            self.endpoint,
            class.error_type,
            class.reason,
        );
    }
}

/// Ends a failed streaming response: the accounting, then the SSE error event typed for the
/// failure (the caller's `[DONE]` follows). A client that has already gone is told nothing,
/// and a failure of the gateway's own processing is logged only when there was a client to
/// fail. A decode side the engine failed without a reason is first explained
/// ([`StreamSource::explain`]), so the line, the counts and the event name the dead rendezvous
/// when there is one.
pub(crate) async fn send_stream_failure(
    tx: &SseSender,
    failure: &StreamFailure,
    source: &StreamSource,
) {
    let explained = source.explain(failure).await;
    let failure = explained.as_ref().unwrap_or(failure);
    source.account(failure);
    if tx.is_closed() {
        return;
    }
    if let StreamFailure::Internal(message) = failure {
        error!(
            request_id = %source.request_id,
            "Streaming response failed in the gateway: {message}"
        );
    }
    send_error_sse_with_code(tx, failure, failure.error_type(), failure.code()).await;
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/stream_failure/tests.rs"]
mod tests;
