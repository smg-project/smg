//! Once the response headers are out, a failure reaches the client as an SSE error event followed
//! by `[DONE]`.

use std::{fmt, sync::Arc};

use axum::http::StatusCode;
use smg_external_router::retry::REQUEST_TIMEOUT_CODE;
use smg_grpc_client::{is_constraint_failure, is_constraint_refusal, is_request_timeout};
use smg_worker::identity::{
    basic::{ConnectionModeExt, Worker, WorkerTypeExt},
    endpoint::Endpoint,
};
use tracing::{debug, error, warn};

use super::{
    chat_utils::{send_error_sse_with_code, SseSender},
    isolation::{Panicked, READER_PANICKED_CODE},
    metrics::error_type_from_status,
    pd_bootstrap::{account_pd_side_failure, dead_rendezvous_of, DeadRendezvous},
    tonic_ext::{
        is_the_engines_own_report, LogStatus, TonicStatusExt, CONSTRAINT_FAILED_CODE,
        UNSUPPORTED_CONSTRAINT_CODE,
    },
};
use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::snapshot::WorkerRegistry,
        error::error_type_for_status,
        grpc::{
            context::{DispatchMetadata, WorkerSelection},
            proto_wrapper::ProtoStream,
        },
    },
};

pub(crate) const STREAM_ERROR_TYPE: &str = "stream_error";
pub(crate) const INTERNAL_ERROR_TYPE: &str = "internal_error";
/// The messages API's error `type` for a failure on the server's side, which its clients
/// already read for a stream that failed.
pub(crate) const MESSAGES_API_ERROR_TYPE: &str = "api_error";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UpstreamStream {
    Answer,
    Prefill,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UpstreamClass {
    pub(crate) http: StatusCode,
    pub(crate) error_type: &'static str,
    pub(crate) reason: &'static str,
    pub(crate) breaker_sample: Option<u16>,
}

impl UpstreamClass {
    /// A cancelled RPC is what the engine's server produces when it resets its streams or its
    /// connection closes under a call: a bad gateway either side of the first token.
    pub(crate) fn of(status: &tonic::Status) -> Self {
        let http = status.http_status();
        let error_type = if is_constraint_failure(status) {
            metrics_labels::ERROR_CONSTRAINT
        } else if is_the_engines_own_report(status) {
            metrics_labels::ERROR_ENGINE
        } else if status.media_fault().is_some() {
            // Media failure counts as the request's error, never the worker's, whatever status the
            // client is told (400 or 502).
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

    pub(crate) fn account_dispatch_failure(
        worker_type: &'static str,
        connection_mode: &'static str,
        status: &tonic::Status,
    ) {
        Self::of(status).account_worker_failure(worker_type, connection_mode);
    }

    pub(crate) fn account_stream_failure(
        worker_type: &'static str,
        connection_mode: &'static str,
        status: &tonic::Status,
    ) {
        Self::of(status).account_worker_failure(worker_type, connection_mode);
    }

    /// A failure the breaker does not sample (the request's own media) is not the worker's either,
    /// whatever its HTTP class.
    fn account_worker_failure(&self, worker_type: &'static str, connection_mode: &'static str) {
        if self.breaker_sample.is_some() && self.is_worker_failure() {
            Metrics::record_worker_error(worker_type, connection_mode, self.error_type);
        }
    }

    pub(crate) fn account_collected_failure(worker: &dyn Worker, status: &tonic::Status) {
        Self::account_stream_failure(
            worker.worker_type().as_metric_label(),
            worker.connection_mode().as_metric_label(),
            status,
        );
    }

    pub(crate) fn is_worker_failure(&self) -> bool {
        matches!(
            self.error_type,
            metrics_labels::ERROR_BACKEND
                | metrics_labels::ERROR_TIMEOUT
                | metrics_labels::ERROR_ENGINE
        )
    }

    fn client_type(&self, worker_failure: &'static str) -> &'static str {
        if self.is_worker_failure() {
            worker_failure
        } else {
            error_type_for_status(self.http)
        }
    }
}

/// Takes a worker out of routing when its connection failed under a call. Call it before the
/// call's load guard drops.
pub(crate) fn cool_down_if_disconnected(
    worker: Option<&Arc<dyn Worker>>,
    registry: Option<&WorkerRegistry>,
    status: &tonic::Status,
) {
    use smg_worker::{health::liveness, registry::RoutingPool};

    if let (Some(w), Some(cause)) = (worker, status.connection_failure()) {
        match w
            .dp_rank()
            .filter(|_| cause != "keep-alive timeout")
            .and(registry)
        {
            Some(reg) => liveness::on_request_transport_failure_with_siblings(w, cause, |cool| {
                if let Some(p) = RoutingPool::of(&**w, w.metadata().spec.runtime_type) {
                    if let Some(s) = reg.canonical_model_generation(w.model_id()) {
                        cool(s.routing().ranks_at(p, w.base_url()));
                    }
                    cool(reg.global_generation().routing().ranks_at(p, w.base_url()));
                }
            }),
            None => liveness::on_request_transport_failure(w, cause),
        }
    }
}

/// Applies one-shot cooldown to a stream dispatch: cools on `Err`, or wraps `Ok` at the wire layer.
pub(crate) fn cool_down_stream(
    result: Result<ProtoStream, tonic::Status>,
    worker: Option<&Arc<dyn Worker>>,
) -> Result<ProtoStream, tonic::Status> {
    cool_down_stream_with_registry(result, worker, None)
}

pub(crate) fn cool_down_stream_with_registry(
    result: Result<ProtoStream, tonic::Status>,
    worker: Option<&Arc<dyn Worker>>,
    registry: Option<&Arc<WorkerRegistry>>,
) -> Result<ProtoStream, tonic::Status> {
    result
        .map(|s| match worker {
            Some(w) => s.cool_on_disconnect_with_registry(Arc::clone(w), registry),
            None => s,
        })
        .inspect_err(|status| cool_down_if_disconnected(worker, registry.map(Arc::as_ref), status))
}

#[derive(Debug)]
pub(crate) enum StreamFailure {
    Upstream {
        status: tonic::Status,
        completion_tokens: u32,
        stream: UpstreamStream,
        rendezvous: Option<DeadRendezvous>,
    },
    Internal(String),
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

    pub(crate) fn class(&self) -> Option<UpstreamClass> {
        match self {
            Self::Upstream { status, .. } => Some(UpstreamClass::of(status)),
            Self::Internal(_) | Self::Panicked(_) => None,
        }
    }

    pub(crate) fn error_type(&self) -> &'static str {
        self.class().map_or(INTERNAL_ERROR_TYPE, |class| {
            class.client_type(STREAM_ERROR_TYPE)
        })
    }

    pub(crate) fn messages_error_type(&self) -> &'static str {
        self.class().map_or(MESSAGES_API_ERROR_TYPE, |class| {
            class.client_type(MESSAGES_API_ERROR_TYPE)
        })
    }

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

pub(crate) fn choice_mut<T>(choices: &mut [T], index: u32) -> Result<&mut T, StreamFailure> {
    let expected = choices.len();
    choices.get_mut(index as usize).ok_or_else(|| {
        StreamFailure::from(format!(
            "engine sent choice index {index}; the request expects {expected} choice(s)"
        ))
    })
}

#[derive(Clone)]
pub(crate) struct StreamSource {
    request_id: String,
    model: String,
    endpoint: &'static str,
    backend_type: &'static str,
    worker: Option<Arc<dyn Worker>>,
    worker_type: &'static str,
    prefill: Option<Arc<dyn Worker>>,
}

impl StreamSource {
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
        debug!(request_id = %self.request_id, error = %status, "Worker failure text");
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
                LogStatus(status)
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
                LogStatus(status)
            ),
        }
        if let (Some(worker), Some(sample)) = (worker, class.breaker_sample) {
            worker.record_outcome(sample);
        }
        // The prefill side's rendezvous failure is counted where its stream is drained, not here.
        if matches!(stream, UpstreamStream::Answer) && worker_type == metrics_labels::WORKER_DECODE
        {
            account_pd_side_failure(worker_type, status);
        }
        // Under the worker's own transport label, as the dispatch sites count;
        // the router family below keeps its gRPC-router label.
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

/// The caller's `[DONE]` follows this SSE error event; a client that has already gone is told
/// nothing.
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
