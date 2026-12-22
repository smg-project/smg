use std::sync::Arc;

use axum::response::Response;
use smg_grand_central::tracking::Placed;
use smg_worker::{
    connection::{engine::NO_ENGINE_CONNECTOR, http_client::STALE_POOL_TLS_POLICY},
    identity::{
        basic::{Worker, GRPC_CONNECT_FAILED, ZMQ_HANDSHAKE_PENDING},
        error::WorkerError,
    },
};
use tracing::error;

use crate::routers::{
    common::{
        attempt_ledger::AttemptLedger, overload, placement, prefill_admission::PrefillAhead,
        retry::mark_non_retryable,
    },
    error,
    grpc::{
        backend_client::{get_backend_client, BackendClient, FRONTED_CONNECT_FAILED, NOT_A_BACK},
        client::UNKNOWN_RUNTIME_TYPE,
        context::{ClientSelection, WorkerSelection},
        utils::mark_error_reason,
    },
};

#[derive(Clone)]
struct FailedEngine(String);

pub(crate) fn mark_failed_engine(response: &mut Response, engine: &str) {
    response
        .extensions_mut()
        .insert(FailedEngine(engine.to_owned()));
}

pub(crate) fn note_failed_engines(
    tried: &mut Vec<String>,
    workers: Option<&WorkerSelection>,
    failure: &Response,
) {
    if let Some(failed) = failure.extensions().get::<FailedEngine>() {
        return placement::note_tried(tried, &failed.0);
    }
    for engine in workers.into_iter().flat_map(WorkerSelection::engines) {
        placement::note_tried(tried, engine);
    }
}

/// Re-checks overload at dispatch, closing the window between selection and dispatch in which a
/// load report can flip the veto.
pub(crate) async fn acquire_clients(
    workers: &WorkerSelection,
    model_id: &str,
    shed: bool,
    ledger: &AttemptLedger,
    pd_prefill_guard: &mut Option<PrefillAhead>,
) -> Result<ClientSelection, Response> {
    match workers {
        WorkerSelection::Single { worker } => {
            let placed = worker;
            let worker = worker.worker();
            if let Some(shed) = overload::shed_if_worker_overloaded(worker.as_ref(), model_id, shed)
            {
                return Err(shed);
            }
            let client = acquire_one(worker, ledger, |s| tell_placed_end(placed, s)).await?;
            Ok(ClientSelection::Single { client })
        }
        WorkerSelection::Disaggregated {
            encode_assignments,
            prefill,
            decode,
            ..
        } => {
            // Encode workers are included: they are vetoed at selection by the same filter.
            if let Some(shed) =
                overload::shed_if_worker_overloaded(prefill.as_ref(), model_id, shed)
                    .or_else(|| overload::shed_if_worker_overloaded(&**decode, model_id, shed))
                    .or_else(|| {
                        encode_assignments.iter().flatten().find_map(|assignment| {
                            overload::shed_if_worker_overloaded(
                                assignment.worker.as_ref(),
                                model_id,
                                shed,
                            )
                        })
                    })
            {
                return Err(shed);
            }
            let prefill_client = acquire_one(prefill, ledger, |s| {
                if let Some(ahead) = pd_prefill_guard.take() {
                    ahead.sent().0.end().report(s, || false);
                }
            })
            .await?;
            let decode_client =
                acquire_one(decode.worker(), ledger, |s| tell_placed_end(decode, s)).await?;

            Ok(ClientSelection::Disaggregated {
                prefill: prefill_client,
                decode: decode_client,
            })
        }
    }
}

fn tell_placed_end(placed: &Placed, status: u16) {
    if placed.tells_end() {
        let _guard = placed.guard_keeping_end(None);
        placed.ended(status, || false);
    }
}

fn internal_non_retryable(code: &str, message: impl Into<String>) -> Response {
    let mut response = error::internal_error(code, message);
    mark_non_retryable(&mut response);
    response
}

fn classify_worker_error(e: &WorkerError, engine: &str, on_breaker: impl FnOnce(u16)) -> Response {
    use crate::observability::metrics::metrics_labels as l;
    const CODE: &str = "get_backend_client_failed";
    const ERR: &str = "Failed to get backend client";
    const DIAL: &str = "Failed to get backend client: backend connection failed";
    let is_dial = |r: &str| {
        r.strip_prefix(GRPC_CONNECT_FAILED).is_some_and(|d| {
            d != NO_ENGINE_CONNECTOR && d != NOT_A_BACK && !d.starts_with(UNKNOWN_RUNTIME_TYPE)
        }) || r.starts_with(FRONTED_CONNECT_FAILED)
    };
    let (msg, label) = match e {
        WorkerError::ConnectionFailed { reason: r, .. }
            if r == STALE_POOL_TLS_POLICY || r == ZMQ_HANDSHAKE_PENDING =>
        {
            (format!("{ERR}: {r}"), l::REASON_ENGINE_UNAVAILABLE)
        }
        WorkerError::ConnectionFailed { reason: r, .. } if !is_dial(r) => {
            return internal_non_retryable(CODE, format!("{ERR}: {r}"));
        }
        WorkerError::ConnectionFailed { .. } | WorkerError::NetworkError { .. } => {
            on_breaker(503);
            (DIAL.into(), l::REASON_TRANSPORT_DISCONNECT)
        }
        _ => return internal_non_retryable(CODE, ERR),
    };
    let mut res = error::service_unavailable(CODE, msg);
    mark_error_reason(&mut res, label);
    mark_failed_engine(&mut res, engine);
    res
}

async fn acquire_one(
    worker: &Arc<dyn Worker>,
    ledger: &AttemptLedger,
    on_end: impl FnOnce(u16),
) -> Result<BackendClient, Response> {
    let client_arc = get_backend_client(worker.as_ref())
        .await
        .map_err(|e| {
            error!(
                function = "acquire_one",
                error = %e,
                "Failed to get backend client from worker"
            );
            classify_worker_error(&e, worker.base_url(), |status| {
                ledger.record_outcome(worker.as_ref(), status);
                on_end(status);
            })
        })?
        .ok_or_else(|| {
            error!(
                function = "acquire_one",
                "Selected worker has no gRPC/ZMQ backend client"
            );
            internal_non_retryable(
                "worker_not_configured_for_backend",
                "Selected worker is not configured for a gRPC/ZMQ backend",
            )
        })?;

    Ok((*client_arc).clone())
}
