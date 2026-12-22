use std::{collections::HashSet, sync::Arc};

use async_trait::async_trait;
use llm_tokenizer::{registry::TokenizerEntry, LoadOutcome};
use smg_worker::identity::basic::Worker;
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    app_context::AppContext,
    routers::common::snapshot::WorkerRegistry,
    workflow::data::{require_app_context, WorkerRemovalWorkflowData},
};

/// Registration autoloads tokenizers only for the gRPC pipeline, under primary model IDs.
/// After registry removal, check the primary ID even for HTTP workers. Either kind of worker
/// can be the last to serve a model. A worker that merely lists it can keep its entry alive
/// but removing that worker alone doesn't trigger a check for it.
/// Release unserved models' worker-loaded tokenizers and multimodal configs so they don't
/// accumulate. Startup and operator entries stay. A later registration can reload a tokenizer.
pub struct ReleaseTokenizerStep;

#[async_trait]
impl StepExecutor<WorkerRemovalWorkflowData> for ReleaseTokenizerStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.host.as_ref())?;
        // With autoload off, the gateway treats all entries as operator-managed.
        if app_context.router_config.disable_tokenizer_autoload {
            return Ok(StepResult::Skip);
        }
        // A same-URL replacement during drain may be the worker actually removed.
        let removed: Vec<&Arc<dyn Worker>> = context
            .data
            .actual_workers_to_remove
            .iter()
            .flatten()
            .chain(&context.data.removed_workers)
            .collect();
        for worker in &removed {
            Self::clear_unserved_failures(app_context, worker);
        }
        let mut released = 0usize;
        for (model_id, entry_id) in Self::candidates(app_context, &removed) {
            if Self::release(app_context, &model_id, &entry_id) {
                released += 1;
            }
        }
        debug!(
            "Released {} tokenizer(s) of the removed workers' models",
            released
        );

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

impl ReleaseTokenizerStep {
    fn candidates(app_context: &AppContext, removed: &[&Arc<dyn Worker>]) -> Vec<(String, String)> {
        let mut asked: HashSet<String> = HashSet::new();
        let mut candidates = Vec::new();
        for worker in removed {
            let model_id = worker.model_id().to_string();
            if !asked.insert(model_id.clone())
                || app_context.worker_registry.contains_model(&model_id)
            {
                continue;
            }
            let Some(entry) = app_context.tokenizer_registry.get_by_name(&model_id) else {
                continue;
            };
            if !app_context.worker_loaded_tokenizers.contains(&entry.id) {
                debug!(
                    model = %model_id,
                    tokenizer_id = %entry.id,
                    "Tokenizer of a model no worker serves kept: no worker's registration loaded it"
                );
                continue;
            }
            candidates.push((model_id, entry.id));
        }
        candidates
    }

    /// Return true only for a completed release. Matching the published name and ID spares
    /// replacements with another ID and unpublished restores of the same ID. A new worker's
    /// job may have seen the entry as loaded. If the model is served again, keep the config
    /// and run [`Self::put_back`] separately. A load can hold the per-name lock past the
    /// step's deadline, so waiting here risks losing the removed entry.
    fn release(app_context: &Arc<AppContext>, model_id: &str, entry_id: &str) -> bool {
        let Some(entry) = app_context
            .tokenizer_registry
            .remove_if_id(model_id, entry_id)
        else {
            return false;
        };
        if app_context.worker_registry.contains_model(model_id) {
            #[expect(
                clippy::disallowed_methods,
                reason = "a put-back of a tokenizer a racing registration still needs; nothing waits for it at shutdown, and one cut short is redone by the next start's registration"
            )]
            tokio::spawn(Self::put_back(Arc::clone(app_context), entry));
            return false;
        }
        app_context.multimodal_config_registry.remove(&entry.id);
        app_context.worker_loaded_tokenizers.remove(&entry.id);
        info!(
            model = %model_id,
            tokenizer_id = %entry.id,
            source = %entry.source,
            "Released the tokenizer of a model no worker serves"
        );
        true
    }

    /// Try to restore the original ID. A fresh load may have claimed the name after removal,
    /// in which case its entry wins and the old ID's config and ownership record can go.
    async fn put_back(app_context: Arc<AppContext>, entry: TokenizerEntry) {
        let tokenizer = Arc::clone(&entry.tokenizer);
        match app_context
            .tokenizer_registry
            .load(&entry.id, &entry.name, &entry.source, || async {
                Ok(tokenizer)
            })
            .await
        {
            Ok(LoadOutcome::Loaded { .. }) => {
                Self::release_if_unserved(&app_context, &entry.name);
            }
            Ok(LoadOutcome::AlreadyExists { id }) if id == entry.id => {
                Self::release_if_unserved(&app_context, &entry.name);
            }
            Ok(LoadOutcome::AlreadyExists { .. }) => {
                app_context.multimodal_config_registry.remove(&entry.id);
                app_context.worker_loaded_tokenizers.remove(&entry.id);
                Self::release_if_unserved(&app_context, &entry.name);
            }
            Err(error) => {
                warn!(
                    model = %entry.name,
                    "A model registered again under the release of its tokenizer could not take it back: {error}"
                );
            }
        }
    }

    pub(crate) fn clear_unserved_failures(app_context: &AppContext, worker: &Arc<dyn Worker>) {
        for model_id in WorkerRegistry::policy_model_ids(worker) {
            if !app_context.worker_registry.model_has_workers(&model_id) {
                app_context.tokenizer_load_failures.clear(&model_id);
            }
        }
    }

    /// Recheck after a worker load publishes or a put-back finds or restores an entry.
    /// The last worker may have left during the load or lock wait, before removal could
    /// see the entry. Under the per-name lock, the loader records each new worker-loaded ID
    /// in `worker_loaded_tokenizers` before publishing the name. This puts the ownership
    /// record in place before [`Self::release`] can remove the published entry.
    pub(crate) fn release_if_unserved(app_context: &Arc<AppContext>, model_id: &str) {
        if !app_context.worker_registry.model_has_workers(model_id) {
            app_context.tokenizer_load_failures.clear(model_id);
        }
        if app_context.worker_registry.contains_model(model_id) {
            return;
        }
        let Some(entry) = app_context.tokenizer_registry.get_by_name(model_id) else {
            return;
        };
        if !app_context.worker_loaded_tokenizers.contains(&entry.id) {
            return;
        }
        if Self::release(app_context, model_id, &entry.id) {
            debug!(
                model = %model_id,
                "Released the tokenizer of a model whose last worker left while it was put back or loaded"
            );
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/release_tokenizer/tests.rs"]
mod tests;
