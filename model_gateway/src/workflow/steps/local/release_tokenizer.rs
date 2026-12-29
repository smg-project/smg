use std::{collections::HashSet, sync::Arc};

use async_trait::async_trait;
use llm_tokenizer::{registry::TokenizerEntry, LoadOutcome};
use smg_worker::identity::basic::Worker;
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    app_context::AppContext,
    routers::common::snapshot::WorkerRegistry,
    workflow::{
        data::{require_app_context, WorkerRemovalWorkflowData},
        tokenizer_registration::PendingRestoreGuard,
    },
};

/// Registration autoloads tokenizers only for the gRPC pipeline, under each advertised canonical
/// model ID. After registry removal, check every registered, advertised, and primary model ID
/// even for HTTP workers: either kind of worker can be the last to serve a model.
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
        // Legacy removal can select one worker and remove its same-URL replacement.
        // Exact removal may leave the selected worker untouched.
        let selected = if context.data.config.exact_http_registration.is_some() {
            &[][..]
        } else {
            context
                .data
                .actual_workers_to_remove
                .as_deref()
                .unwrap_or_default()
        };
        let removed: Vec<_> = selected
            .iter()
            .chain(&context.data.removed_workers)
            .collect();
        let mut released = 0usize;
        for (model_id, entry_id) in Self::candidates(app_context, &removed) {
            if Self::release(app_context, &model_id, &entry_id) {
                released += 1;
            }
        }
        for model_id in removed
            .iter()
            .copied()
            .flat_map(WorkerRegistry::policy_model_ids)
        {
            app_context
                .tokenizer_load_failures
                .clear_if_idle(&model_id, || {
                    !app_context
                        .worker_registry
                        .contains_canonical_model(&model_id)
                });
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
        let workers = &app_context.worker_registry;
        let models = removed
            .iter()
            .copied()
            .flat_map(WorkerRegistry::policy_model_ids);
        for model_id in models {
            if !asked.insert(model_id.clone()) || workers.contains_canonical_model(&model_id) {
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
    /// and run [`Self::put_back_with_guard`] separately. A load can hold the per-name lock past
    /// the step's deadline, so waiting here risks losing the removed entry.
    fn release(app_context: &Arc<AppContext>, model_id: &str, entry_id: &str) -> bool {
        let Some((entry, restore)) = PendingRestoreGuard::take_for_release(
            Arc::clone(app_context),
            model_id,
            || {
                app_context
                    .tokenizer_registry
                    .remove_if_id(model_id, entry_id)
            },
            || {
                app_context
                    .worker_registry
                    .contains_canonical_model(model_id)
            },
        ) else {
            return false;
        };
        if let Some(restore) = restore {
            #[expect(
                clippy::disallowed_methods,
                reason = "a put-back of a tokenizer a racing registration still needs; nothing waits for it at shutdown, and one cut short is redone by the next start's registration"
            )]
            tokio::spawn(Self::put_back_with_guard(
                Arc::clone(app_context),
                entry,
                restore,
            ));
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

    #[cfg(test)]
    async fn put_back(app_context: Arc<AppContext>, entry: TokenizerEntry) {
        let restore = PendingRestoreGuard::begin(Arc::clone(&app_context), &entry.name);
        Self::put_back_with_guard(app_context, entry, restore).await;
    }

    /// Try to restore the original ID. A fresh load may have claimed the name after removal,
    /// in which case its entry wins and the old ID's config and ownership record can go.
    async fn put_back_with_guard(
        app_context: Arc<AppContext>,
        entry: TokenizerEntry,
        restore: PendingRestoreGuard,
    ) {
        let tokenizer = Arc::clone(&entry.tokenizer);
        match app_context
            .tokenizer_registry
            .load(&entry.id, &entry.name, &entry.source, || async {
                Ok(tokenizer)
            })
            .await
        {
            Ok(LoadOutcome::Loaded { .. }) => {
                restore.finish_success();
                Self::release_if_unserved(&app_context, &entry.name);
            }
            Ok(LoadOutcome::AlreadyExists { id }) if id == entry.id => {
                restore.finish_success();
                Self::release_if_unserved(&app_context, &entry.name);
            }
            Ok(LoadOutcome::AlreadyExists { .. }) => {
                app_context.multimodal_config_registry.remove(&entry.id);
                app_context.worker_loaded_tokenizers.remove(&entry.id);
                restore.finish_success();
                Self::release_if_unserved(&app_context, &entry.name);
            }
            Err(error) => {
                warn!(
                    model = %entry.name,
                    "A model registered again under the release of its tokenizer could not take it back: {error}"
                );
                restore.finish_failed(&error.to_string());
            }
        }
    }

    /// Recheck after a worker load publishes or a put-back finds or restores an entry.
    /// The last worker may have left during the load or lock wait, before removal could
    /// see the entry. Under the per-name lock, the loader records each new worker-loaded ID
    /// in `worker_loaded_tokenizers` before publishing the name. This puts the ownership
    /// record in place before [`Self::release`] can remove the published entry.
    pub(crate) fn release_if_unserved(app_context: &Arc<AppContext>, model_id: &str) {
        let workers = &app_context.worker_registry;
        if workers.contains_canonical_model(model_id) {
            return;
        }
        app_context
            .tokenizer_load_failures
            .clear_if_idle(model_id, || !workers.contains_canonical_model(model_id));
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
