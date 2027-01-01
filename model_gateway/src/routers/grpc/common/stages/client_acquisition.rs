use std::sync::Arc;

use axum::response::Response;
use smg_worker::{
    health::liveness,
    identity::{
        basic::{ConnectionMode, ConnectionModeExt, Worker, WorkerType, WorkerTypeExt},
        error::WorkerError,
    },
};
use tracing::error;

use crate::routers::{
    common::{
        attempt_ledger::{mark_pending_failure, mark_uncontacted_decode},
        overload,
    },
    error,
    grpc::{
        backend_client::{get_backend_client, BackendClient},
        context::{ClientSelection, WorkerSelection},
    },
};

/// Re-checks overload at dispatch, closing the window between selection and dispatch in which a
/// load report can flip the veto.
pub(crate) async fn acquire_clients(
    workers: &WorkerSelection,
    model_id: &str,
    shed: bool,
) -> Result<ClientSelection, Response> {
    match workers {
        WorkerSelection::Single { worker } => {
            let worker = worker.worker();
            if let Some(shed) = overload::shed_if_worker_overloaded(worker.as_ref(), model_id, shed)
            {
                return Err(shed);
            }
            let client = get_backend_client_from_worker(worker).await?;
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
            let prefill_client =
                get_backend_client_from_worker(prefill)
                    .await
                    .map_err(|mut failure| {
                        mark_uncontacted_decode(&mut failure);
                        failure
                    })?;
            let decode_client = get_backend_client_from_worker(decode.worker()).await?;

            Ok(ClientSelection::Disaggregated {
                prefill: prefill_client,
                decode: decode_client,
            })
        }
    }
}

/// Classifies a gRPC dial error for breaker charging and starts regular-worker transport cooldown
/// on `NetworkError`. Emits no fleet-wide request metrics so both live and copy paths can call it.
pub(crate) fn record_dial_failure(worker: &Arc<dyn Worker>, err: &WorkerError) -> bool {
    if *worker.connection_mode() != ConnectionMode::Grpc
        || !matches!(
            err,
            WorkerError::ConnectionFailed { .. } | WorkerError::NetworkError { .. }
        )
    {
        return false;
    }
    if matches!(err, WorkerError::NetworkError { .. })
        && *worker.worker_type() == WorkerType::Regular
    {
        liveness::on_request_transport_failure(worker, "connect failed");
    }
    true
}

async fn get_backend_client_from_worker(
    worker: &Arc<dyn Worker>,
) -> Result<BackendClient, Response> {
    use crate::observability::metrics::{metrics_labels, Metrics};

    let client_arc = get_backend_client(worker.as_ref())
        .await
        .map_err(|e| {
            error!(
                function = "get_backend_client_from_worker",
                error = %e,
                "Failed to get backend client from worker"
            );
            let code = "get_backend_client_failed";
            if !record_dial_failure(worker, &e) {
                return error::internal_error(code, format!("Failed to get backend client: {e}"));
            }
            Metrics::record_worker_error(
                worker.worker_type().as_metric_label(),
                worker.connection_mode().as_metric_label(),
                metrics_labels::ERROR_BACKEND,
            );
            let mut failure = error::service_unavailable(code, "Failed to connect to the worker");
            mark_pending_failure(&mut failure, worker);
            failure
        })?
        .ok_or_else(|| {
            error!(
                function = "get_backend_client_from_worker",
                "Selected worker has no gRPC/ZMQ backend client"
            );
            error::internal_error(
                "worker_not_configured_for_backend",
                "Selected worker is not configured for a gRPC/ZMQ backend",
            )
        })?;

    Ok((*client_arc).clone())
}
