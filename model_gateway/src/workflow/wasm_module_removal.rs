use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use tracing::{debug, info};
use uuid::Uuid;
use wfaas::{
    FailureAction, StepDefinition, StepExecutor, StepId, StepResult, WorkflowContext,
    WorkflowDefinition, WorkflowError, WorkflowResult,
};

use super::{
    data::{require_app_context, WasmRemovalWorkflowData},
    wasm_module_registration::module_manager,
};
use crate::app_context::AppContext;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WasmModuleRemovalRequest {
    pub module_uuid: Uuid,
    pub(crate) uuid_string: String,
}

impl WasmModuleRemovalRequest {
    pub fn new(module_uuid: Uuid) -> Self {
        Self {
            module_uuid,
            uuid_string: module_uuid.to_string(),
        }
    }
}

pub struct FindModuleToRemoveStep;

#[async_trait]
impl StepExecutor<WasmRemovalWorkflowData> for FindModuleToRemoveStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let removal_request = &context.data.config;
        let app_context = require_app_context(context.data.app_context.as_ref())?;

        debug!("Finding module to remove: {}", removal_request.module_uuid);

        let wasm_manager = module_manager(app_context, "find_module_to_remove")?;

        let module = wasm_manager
            .get_module(removal_request.module_uuid)
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("find_module_to_remove"),
                message: format!("Failed to get module: {e}"),
            })?;

        if module.is_none() {
            return Err(WorkflowError::StepFailed {
                step_id: StepId::new("find_module_to_remove"),
                message: format!("Module with UUID {} not found", removal_request.module_uuid),
            });
        }

        let module_uuid = removal_request.module_uuid;

        context.data.module_id = Some(module_uuid.to_string());

        info!("Module found for removal: {}", module_uuid);
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false // Module not found is not retryable
    }
}

/// Removes the module with the request's UUID from the WASM module manager.
pub struct RemoveModuleStep;

#[async_trait]
impl StepExecutor<WasmRemovalWorkflowData> for RemoveModuleStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WasmRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let removal_request = &context.data.config;
        let app_context = require_app_context(context.data.app_context.as_ref())?;

        debug!("Removing WASM module: {}", removal_request.module_uuid);

        let wasm_manager = module_manager(app_context, "remove_module")?;

        wasm_manager
            .remove_module_internal(removal_request.module_uuid)
            .map_err(|e| WorkflowError::StepFailed {
                step_id: StepId::new("remove_module"),
                message: format!("Failed to remove module: {e}"),
            })?;

        info!(
            "WASM module removed successfully: {}",
            removal_request.module_uuid
        );
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false // Removal is not retryable
    }
}

pub fn create_wasm_module_removal_workflow() -> WorkflowDefinition<WasmRemovalWorkflowData> {
    WorkflowDefinition::new("wasm_module_removal", "WASM Module Removal")
        .add_step(
            StepDefinition::new(
                "find_module_to_remove",
                "Find Module to Remove",
                Arc::new(FindModuleToRemoveStep),
            )
            .with_timeout(Duration::from_secs(5))
            .with_failure_action(FailureAction::FailWorkflow),
        )
        .add_step(
            StepDefinition::new("remove_module", "Remove Module", Arc::new(RemoveModuleStep))
                .with_timeout(Duration::from_secs(5))
                .with_failure_action(FailureAction::FailWorkflow)
                .depends_on(&["find_module_to_remove"]),
        )
}

/// Returns the data a WASM module removal starts from, with no module found yet.
pub fn create_wasm_removal_workflow_data(
    config: WasmModuleRemovalRequest,
    app_context: Arc<AppContext>,
) -> WasmRemovalWorkflowData {
    WasmRemovalWorkflowData {
        config,
        module_id: None,
        app_context: Some(app_context),
    }
}
