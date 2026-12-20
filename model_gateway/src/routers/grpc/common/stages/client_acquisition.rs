use std::sync::Arc;

use axum::{http::StatusCode, response::Response};
use smg_grand_central::tracking::Placed;
use smg_worker::{
    connection::{engine::NO_ENGINE_CONNECTOR, http_client::STALE_POOL_TLS_POLICY},
    identity::{basic::Worker, error::WorkerError},
};
use tracing::error;

use crate::{
    observability::metrics::metrics_labels,
    routers::{
        common::{
            attempt_ledger::AttemptLedger, overload, prefill_admission::PrefillAhead,
            retry::mark_non_retryable,
        },
        error,
        grpc::{
            backend_client::{get_backend_client, BackendClient},
            context::{ClientSelection, WorkerSelection},
            utils::mark_error_reason,
        },
    },
};

pub(crate) struct ClientAcquisitionError(pub(crate) Response, pub(crate) Option<String>);

/// Re-checks overload at dispatch, closing the window between selection and dispatch in which a
/// load report can flip the veto.
pub(crate) async fn acquire_clients(
    workers: &WorkerSelection,
    model_id: &str,
    shed: bool,
    ledger: &AttemptLedger,
    pd_prefill_guard: &mut Option<PrefillAhead>,
) -> Result<ClientSelection, Box<ClientAcquisitionError>> {
    match workers {
        WorkerSelection::Single { worker } => {
            let selected = worker.worker();
            if let Some(shed) =
                overload::shed_if_worker_overloaded(selected.as_ref(), model_id, shed)
            {
                return Err(Box::new(ClientAcquisitionError(shed, None)));
            }
            let client = acquire_side(selected, |status| {
                workers.record_outcome(ledger, status);
                tell_placed_end(worker, status);
            })
            .await?;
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
                return Err(Box::new(ClientAcquisitionError(shed, None)));
            }
            let prefill_client = acquire_side(prefill, |status| {
                workers.record_outcome_prefill(ledger, status);
                tell_prefill_end(pd_prefill_guard, status);
            })
            .await?;
            let decode_client = acquire_side(decode.worker(), |status| {
                workers.record_outcome_decode(ledger, status);
                tell_placed_end(decode, status);
            })
            .await?;

            Ok(ClientSelection::Disaggregated {
                prefill: prefill_client,
                decode: decode_client,
            })
        }
    }
}

async fn acquire_side(
    worker: &Arc<dyn Worker>,
    on_breaker: impl FnOnce(u16),
) -> Result<BackendClient, Box<ClientAcquisitionError>> {
    get_backend_client_from_worker(worker)
        .await
        .map_err(|failed| {
            let (response, status) = *failed;
            if let Some(status) = status {
                on_breaker(status);
            }
            Box::new(ClientAcquisitionError(
                response,
                Some(worker.base_url().to_string()),
            ))
        })
}

fn tell_placed_end(placed: &Placed, status: u16) {
    if placed.tells_end() {
        let guard = placed.guard_keeping_end(None);
        placed.ended(status, || false);
        drop(guard);
    }
}

fn tell_prefill_end(pd_prefill_guard: &mut Option<PrefillAhead>, status: u16) {
    if let Some(ahead) = pd_prefill_guard.take() {
        let (guard, _count) = ahead.sent();
        guard.end().report(status, || false);
        drop(guard);
    }
}

fn internal_non_retryable(code: &str, message: impl Into<String>) -> Box<(Response, Option<u16>)> {
    let mut response = error::internal_error(code, message);
    mark_non_retryable(&mut response);
    Box::new((response, None))
}

fn classify_worker_error(e: &WorkerError) -> Box<(Response, Option<u16>)> {
    let message = format!("Failed to get backend client: {e}");
    let breaker = match e {
        WorkerError::ConnectionFailed { reason, .. } if reason == STALE_POOL_TLS_POLICY => None,
        WorkerError::ConnectionFailed { reason, .. }
            if reason.contains(NO_ENGINE_CONNECTOR)
                || reason.contains("not the gateway's backend client") =>
        {
            return internal_non_retryable("get_backend_client_failed", message);
        }
        WorkerError::ConnectionFailed { .. } | WorkerError::NetworkError { .. } => {
            Some(StatusCode::SERVICE_UNAVAILABLE.as_u16())
        }
        _ => return internal_non_retryable("get_backend_client_failed", message),
    };
    let mut response = error::service_unavailable("get_backend_client_failed", message);
    mark_error_reason(&mut response, metrics_labels::REASON_TRANSPORT_DISCONNECT);
    Box::new((response, breaker))
}

async fn get_backend_client_from_worker(
    worker: &Arc<dyn Worker>,
) -> Result<BackendClient, Box<(Response, Option<u16>)>> {
    let client_arc = get_backend_client(worker.as_ref())
        .await
        .map_err(|e| {
            error!(
                function = "get_backend_client_from_worker",
                error = %e,
                "Failed to get backend client from worker"
            );
            classify_worker_error(&e)
        })?
        .ok_or_else(|| {
            error!(
                function = "get_backend_client_from_worker",
                "Selected worker has no gRPC/ZMQ backend client"
            );
            internal_non_retryable(
                "worker_not_configured_for_backend",
                "Selected worker is not configured for a gRPC/ZMQ backend",
            )
        })?;

    Ok((*client_arc).clone())
}
