use std::sync::Arc;

use axum::response::Response;
use smg_worker::identity::basic::{ConnectionMode, Worker};
use tracing::error;

use crate::routers::{
    common::{attempt_ledger::mark_pending_charge, overload},
    error,
    grpc::{
        backend_client::{get_backend_client, is_local_connect_refusal, BackendClient},
        context::{ClientSelection, WorkerSelection},
        utils::stream_failure::UpstreamClass,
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
            let prefill_client = get_backend_client_from_worker(prefill).await?;
            let decode_client = get_backend_client_from_worker(decode.worker()).await?;

            Ok(ClientSelection::Disaggregated {
                prefill: prefill_client,
                decode: decode_client,
            })
        }
    }
}

async fn get_backend_client_from_worker(
    worker: &Arc<dyn Worker>,
) -> Result<BackendClient, Response> {
    let client_arc = get_backend_client(worker.as_ref())
        .await
        .map_err(|e| {
            error!(
                function = "get_backend_client_from_worker",
                error = %e,
                "Failed to get backend client from worker"
            );
            let code = "get_backend_client_failed";
            if *worker.connection_mode() != ConnectionMode::Grpc
                || is_local_connect_refusal(worker.as_ref(), &e)
            {
                return error::internal_error(code, format!("Failed to get backend client: {e}"));
            }
            let failed_redial = tonic::Status::unavailable("");
            UpstreamClass::account_collected_failure(worker.as_ref(), &failed_redial);
            let mut failure = error::service_unavailable(code, "Failed to connect to the worker");
            mark_pending_charge(&mut failure, worker, 503);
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
