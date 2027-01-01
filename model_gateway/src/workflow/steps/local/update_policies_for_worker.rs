use std::collections::HashSet;

use async_trait::async_trait;
use smg_worker::{labels::shadow_set, registry::event::WorkerConnected};
use tracing::debug;
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::remove_from_policy_registry::RemoveFromPolicyRegistryStep;
use crate::{
    policies::as_cache_aware,
    routers::common::{pd_admission, snapshot::WorkerRegistry},
    workflow::{
        data::{require_app_context, WorkerUpdateWorkflowData},
        steps::shared::{
            let_go_unserved, start_kv_stream, sync_pd_runtime, RetireUnstartedStalls,
            UpdatePoliciesStep,
        },
    },
};

pub struct UpdatePoliciesForWorkerStep;

#[async_trait]
impl StepExecutor<WorkerUpdateWorkflowData> for UpdatePoliciesForWorkerStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerUpdateWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.app_context.as_ref())?;
        let updated_workers =
            context.data.updated_workers.as_ref().ok_or_else(|| {
                WorkflowError::ContextValueNotFound("updated_workers".to_string())
            })?;

        if let Some(source) = &context.data.expanded_zmq_source {
            let mut unstarted = RetireUnstartedStalls(app_context, updated_workers);
            RemoveFromPolicyRegistryStep::forget(app_context, std::slice::from_ref(source), &[])
                .await;
            unstarted.1 = &[];
            let hint = source
                .metadata()
                .spec
                .labels
                .get("policy")
                .map(String::as_str);
            UpdatePoliciesStep::register(app_context, updated_workers, hint, true).await;
            let connected = app_context.worker_registry.connect_signal_sender();
            for rank in updated_workers {
                pd_admission::announce_decode_window(&app_context.worker_registry, rank);
                let _ = connected.send(
                    WorkerConnected {
                        url: rank.url().to_owned(),
                        revision: rank.revision(),
                    }
                    .into(),
                );
            }
            return Ok(StepResult::Success);
        }

        let affected_models: HashSet<String> = updated_workers
            .iter()
            .map(|w| w.model_id().to_string())
            .collect();

        debug!(
            "Updating policies for {} affected model(s) after worker update",
            affected_models.len()
        );

        for model_id in &affected_models {
            let workers = app_context.worker_registry.get_by_model(model_id);

            if let Some(policy) = app_context.policy_registry.get_policy(model_id) {
                if as_cache_aware(policy.as_ref()).is_some() && !workers.is_empty() {
                    app_context
                        .policy_registry
                        .init_cache_aware_policy(model_id, &workers);

                    debug!(
                        "Updated cache-aware policy for model {} ({} workers)",
                        model_id,
                        workers.len()
                    );
                }
            }

            // Only a registration builds a model's policy: an update that lands after the model's
            // last worker was removed must not leave one behind.
            for worker in workers.iter() {
                worker.set_completion_sink(app_context.policy_registry.worker_completion_sink());
            }
        }

        // The update may have made a model's last live worker a shadow worker.
        let shadows = updated_workers.iter();
        for shadow in shadows.filter(|w| shadow_set(w.as_ref()).is_some()) {
            UpdatePoliciesStep::warn_on_shadow_without_copies(app_context, shadow);
            let_go_unserved(app_context, WorkerRegistry::policy_model_ids(shadow));
        }

        let prefill_workers = app_context.worker_registry.get_prefill_workers();
        let decode_workers = app_context.worker_registry.get_decode_workers();
        app_context
            .policy_registry
            .init_pd_cache_aware_policies(&prefill_workers, &decode_workers);

        // An update that rebuilt a worker holds a new object under its URL, and the stream must
        // follow it; last in the step because a restart waits for the old task to end.
        app_context.policy_registry.refresh_pd_runtime();
        let mut unstarted = RetireUnstartedStalls(app_context, updated_workers);
        for worker in updated_workers {
            pd_admission::follow_rebuilt_decode_window(&app_context.worker_registry, worker);
            let needs_kv_events = app_context
                .policy_registry
                .worker_needs_kv_events(worker.as_ref());
            start_kv_stream(app_context, worker, needs_kv_events, true).await;
            unstarted.1 = unstarted.1.split_first().map_or(&[], |(_, r)| r);
        }
        sync_pd_runtime(app_context).await;

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/update_policies_for_worker/tests.rs"]
mod tests;
