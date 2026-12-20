use std::sync::Arc;

use axum::{http::StatusCode, response::Response};
use smg_grand_central::tracking::Placed;
use smg_worker::{
    connection::{engine::NO_ENGINE_CONNECTOR, http_client::STALE_POOL_TLS_POLICY},
    identity::{
        basic::{Worker, GRPC_CONNECT_FAILED, ZMQ_HANDSHAKE_PENDING},
        error::WorkerError,
    },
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
            backend_client::{get_backend_client, BackendClient, FRONTED_CONNECT_FAILED},
            context::{ClientSelection, WorkerSelection},
            utils::mark_error_reason,
        },
    },
};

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
        WorkerSelection::Single { worker: placed } => {
            let worker = placed.worker();
            if let Some(shed) = overload::shed_if_worker_overloaded(worker.as_ref(), model_id, shed)
            {
                return Err(shed);
            }
            let client = get_backend_client_from_worker(worker, |status| {
                workers.record_outcome(ledger, status);
                tell_placed_end(placed, status);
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
                return Err(shed);
            }
            let prefill_client = get_backend_client_from_worker(prefill, |status| {
                workers.record_outcome_prefill(ledger, status);
                tell_prefill_end(pd_prefill_guard, status);
            })
            .await?;
            let decode_client = get_backend_client_from_worker(decode.worker(), |status| {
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

fn tell_placed_end(placed: &Placed, status: u16) {
    if placed.tells_end() {
        let _guard = placed.guard_keeping_end(None);
        placed.ended(status, || false);
    }
}

fn tell_prefill_end(pd_prefill_guard: &mut Option<PrefillAhead>, status: u16) {
    if let Some(ahead) = pd_prefill_guard.take() {
        let (guard, _) = ahead.sent();
        guard.end().report(status, || false);
    }
}

fn internal_non_retryable(code: &str, message: impl Into<String>) -> Response {
    let mut response = error::internal_error(code, message);
    mark_non_retryable(&mut response);
    response
}

fn classify_worker_error(e: &WorkerError, on_breaker: impl FnOnce(u16)) -> Response {
    let dial = matches!(e, WorkerError::NetworkError { .. })
        || matches!(
            e,
            WorkerError::ConnectionFailed { reason, .. }
                if (reason.starts_with(GRPC_CONNECT_FAILED)
                    && !reason.contains(NO_ENGINE_CONNECTOR))
                    || reason.starts_with(FRONTED_CONNECT_FAILED)
        );
    let (message, reason) = match e {
        WorkerError::ConnectionFailed { reason, .. }
            if reason == STALE_POOL_TLS_POLICY || reason == ZMQ_HANDSHAKE_PENDING =>
        {
            (
                format!("Failed to get backend client: {reason}"),
                metrics_labels::REASON_ENGINE_UNAVAILABLE,
            )
        }
        _ if dial => {
            on_breaker(StatusCode::SERVICE_UNAVAILABLE.as_u16());
            (
                "Failed to get backend client: backend connection failed".to_string(),
                metrics_labels::REASON_TRANSPORT_DISCONNECT,
            )
        }
        WorkerError::ConnectionFailed { reason, .. } => {
            return internal_non_retryable(
                "get_backend_client_failed",
                format!("Failed to get backend client: {reason}"),
            );
        }
        _ => {
            return internal_non_retryable(
                "get_backend_client_failed",
                "Failed to get backend client",
            );
        }
    };
    let mut response = error::service_unavailable("get_backend_client_failed", message);
    mark_error_reason(&mut response, reason);
    response
}

async fn get_backend_client_from_worker(
    worker: &Arc<dyn Worker>,
    on_breaker: impl FnOnce(u16),
) -> Result<BackendClient, Response> {
    let client_arc = get_backend_client(worker.as_ref())
        .await
        .map_err(|e| {
            error!(
                function = "get_backend_client_from_worker",
                error = %e,
                "Failed to get backend client from worker"
            );
            classify_worker_error(&e, on_breaker)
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
