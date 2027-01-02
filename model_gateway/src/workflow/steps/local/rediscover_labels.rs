use async_trait::async_trait;
use smg_worker::{
    identity::basic::{tls_policy_guard, try_http_client, BasicWorker, ConnectionMode},
    workflow::{discover_engine_labels_guarded, WorkflowHost},
};
use tracing::debug;
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    routers::grpc::{
        backend_client::{backend_client_if_initialized, BackendClient},
        zmq_client,
    },
    workflow::data::{require_app_context, WorkerUpdateWorkflowData},
};

/// Re-reads a worker's labels from its engine when the update is a label refresh, else skips.
pub struct RediscoverLabelsStep;

#[async_trait]
impl StepExecutor<WorkerUpdateWorkflowData> for RediscoverLabelsStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerUpdateWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if !context.data.refresh_discovered_labels {
            return Ok(StepResult::Skip);
        }
        let workers =
            context.data.workers_to_update.as_ref().ok_or_else(|| {
                WorkflowError::ContextValueNotFound("workers_to_update".to_string())
            })?;
        // Every rank of a DP group answers for the same engine: one read.
        let Some(worker) = workers.first() else {
            return Ok(StepResult::Skip);
        };
        let connection_mode = *worker.connection_mode();
        if connection_mode == ConnectionMode::Zmq {
            // A ZMQ engine reports its geometry at the handshake, not at an endpoint; a link not up
            // yet leaves the labels as they are.
            let link = backend_client_if_initialized(worker.as_ref()).map_err(|e| {
                WorkflowError::StepFailed {
                    step_id: StepId::new("rediscover_labels"),
                    message: format!("could not read the link of {}: {e}", worker.redacted_url()),
                }
            })?;
            let Some(link) = link else {
                debug!(worker_url = %worker.redacted_url(), "The ZMQ link is not up; nothing to refresh");
                return Ok(StepResult::Skip);
            };
            let BackendClient::Zmq(client) = link.as_ref() else {
                return Ok(StepResult::Skip);
            };
            let rank = (workers.len() == 1).then(|| worker.dp_rank()).flatten();
            let mut fresh = zmq_client::refreshed_labels(
                &worker.metadata().discovered_labels,
                zmq_client::link_labels(client, rank),
            );
            let basic = worker.as_any().downcast_ref::<BasicWorker>();
            let awaiting = basic.is_some_and(|w| w.discovered_zmq_ranks().is_some());
            if awaiting && client.dialect() == zmq_client::ZmqDialect::Vllm {
                fresh.remove("max_num_seqs");
            }
            debug!(
                worker_url = %worker.redacted_url(),
                labels = fresh.len(),
                "Read the ZMQ link's handshake window for a refresh"
            );
            context.data.fresh_engine_labels = Some(fresh);
            return Ok(StepResult::Success);
        }
        let spec = &worker.metadata().spec;
        let app_context = require_app_context(context.data.app_context.as_ref())?;
        let http_client =
            try_http_client(worker.as_ref()).map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("rediscover_labels"),
                message: format!(
                    "could not obtain HTTP client for {}: {e}",
                    worker.redacted_url()
                ),
            })?;
        // A strict read: an endpoint that fails is an error, never a gap that would read as labels
        // the engine dropped.
        let policy_guard = tls_policy_guard(worker.as_ref());
        let (fresh, _) = discover_engine_labels_guarded(
            &http_client,
            app_context.engine_connector().as_ref(),
            worker.http_base_url(),
            connection_mode,
            spec.runtime_type.as_str(),
            spec.api_key.as_deref(),
            true,
            policy_guard.as_ref(),
        )
        .await
        .map_err(|e| WorkflowError::StepFailed {
            step_id: StepId::new("rediscover_labels"),
            message: format!(
                "could not re-read the labels of {}: {e}",
                worker.redacted_url()
            ),
        })?;
        if fresh.is_empty() {
            // A complete read that says nothing is not a reason to drop what registration found.
            debug!(worker_url = %worker.redacted_url(), "The engine reports no labels; nothing to refresh");
            return Ok(StepResult::Skip);
        }
        debug!(
            worker_url = %worker.redacted_url(),
            labels = fresh.len(),
            "Re-read the engine's labels for a refresh"
        );
        context.data.fresh_engine_labels = Some(fresh);
        Ok(StepResult::Success)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/rediscover_labels/tests.rs"]
mod tests;
