use std::collections::HashMap;

use async_trait::async_trait;
use tracing::{debug, warn};
use wfaas::{StepExecutor, StepId, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

#[cfg(test)]
use super::runtimes::DEFAULT_RUNTIME;
use super::{
    data::{WorkerKind, WorkerRegistrationWorkflowData},
    detect_connection::registration_transport,
    host::{is_pool_tls_superseded, WorkflowHost, POOL_TLS_SUPERSEDED},
    registration::DISCOVER_METADATA_STEP,
};
#[cfg(test)]
use crate::identity::basic::ConnectionMode;
use crate::identity::endpoint::Endpoint;

/// Reads what a local worker's engine reports about itself into `discovered_labels`, over HTTP or
/// gRPC.
pub struct DiscoverMetadataStep;

#[async_trait]
impl<H: WorkflowHost> StepExecutor<WorkerRegistrationWorkflowData<H>> for DiscoverMetadataStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRegistrationWorkflowData<H>>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        let config = &context.data.config;
        let connection_mode = context
            .data
            .connection_mode
            .ok_or_else(|| WorkflowError::ContextValueNotFound("connection_mode".to_string()))?;

        debug!(
            "Discovering metadata for {} ({:?})",
            Endpoint::redacted_str(&config.url),
            connection_mode
        );

        let Some(fetch_result) = registration_transport(connection_mode)
            .discover_metadata(&context.data, connection_mode)
            .await?
        else {
            return Ok(StepResult::Success);
        };
        let (discovered_labels, detected_runtime) = match fetch_result {
            Ok(result) => result,
            Err(e) if e.contains(POOL_TLS_SUPERSEDED) => {
                return Err(WorkflowError::StepFailed {
                    step_id: StepId::new(DISCOVER_METADATA_STEP),
                    message: e,
                });
            }
            Err(e) => {
                warn!(
                    "Failed to fetch metadata for {}: {}",
                    Endpoint::redacted_str(&config.url),
                    e
                );
                (HashMap::new(), None)
            }
        };

        debug!(
            "Discovered {} labels for {}",
            discovered_labels.len(),
            Endpoint::redacted_str(&config.url)
        );
        context.data.discovered_labels = discovered_labels;
        if let Some(runtime) = detected_runtime {
            context.data.detected_runtime_type = Some(runtime);
        }

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, error: &WorkflowError) -> bool {
        !is_pool_tls_superseded(error)
    }
}

#[cfg(test)]
mod tests;
