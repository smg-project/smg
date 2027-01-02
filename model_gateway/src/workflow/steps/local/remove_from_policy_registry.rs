use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use async_trait::async_trait;
use futures::future::join_all;
use smg_grpc_client::tokenspeed_encoder::TokenSpeedEncoderClient;
use smg_worker::{identity::basic::Worker, workflow::RemovalSelection};
use tokio::sync::Semaphore;
use tracing::{debug, error};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::forget_cache_events::forget_cache_events;
use crate::{
    app_context::AppContext,
    policies::PolicyRegistry,
    routers::common::snapshot::WorkerRegistry,
    workflow::{
        data::{require_app_context, WorkerRemovalWorkflowData},
        steps::shared::let_go_unserved,
    },
};

/// The worker has already left the routing registry before any task waits here.
const MAX_CONCURRENT_CACHE_REMOVALS: usize = 4;
static CACHE_REMOVAL_PERMITS: Semaphore = Semaphore::const_new(MAX_CONCURRENT_CACHE_REMOVALS);

pub struct RemoveFromPolicyRegistryStep;

impl RemoveFromPolicyRegistryStep {
    async fn remove_cache_state(remove: impl FnOnce() + Send + 'static) {
        let Ok(permit) = CACHE_REMOVAL_PERMITS.acquire().await else {
            error!("Cache-removal semaphore closed");
            return;
        };
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            remove();
        })
        .await;

        if let Err(error) = result {
            error!(%error, "Cache-aware worker cleanup task failed");
        }
    }

    /// The exact lookup misses ranks registered under `url@rank`.
    pub(crate) fn forget_encode_pool_if_unserved(registry: &WorkerRegistry, url: &str) {
        if registry.get_by_url(url).is_none() {
            TokenSpeedEncoderClient::forget_cached(url);
        }
    }

    fn retire_labels(registry: &WorkerRegistry, policies: &PolicyRegistry, models: Vec<String>) {
        for model in models {
            policies.on_model_unserved_if(&model, || !registry.serves_model_locally(&model));
        }
    }

    async fn forget_registration(app: &AppContext, worker: &Arc<dyn Worker>) {
        // The monitor checks the current stream owner under its slot lock.
        // Retire a stale stream, but never a same-URL successor's subscription.
        forget_cache_events(app, worker.url()).await;
        let models = WorkerRegistry::policy_model_ids(worker);
        if !app.policy_registry.keeps_classic_policies() {
            Self::retire_labels(&app.worker_registry, &app.policy_registry, models);
            return;
        }

        // Recheck URL ownership separately when blocking policy eviction starts.
        let registry = Arc::clone(&app.worker_registry);
        let policies = Arc::clone(&app.policy_registry);
        let worker = Arc::clone(worker);
        Self::remove_cache_state(move || {
            let url = worker.url();
            if let Some(_claim) = registry.claim_url_cleanup(url) {
                policies.remove_worker_from_policies(url);
                let urls = HashSet::from([url.to_owned()]);
                for model in &models {
                    policies.remove_workers_from_cache_aware(model, &urls);
                }
            }
            Self::retire_labels(&registry, &policies, models);
        })
        .await;
    }
}

#[async_trait]
impl StepExecutor<WorkerRemovalWorkflowData> for RemoveFromPolicyRegistryStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.host.as_ref())?;
        if matches!(context.data.config.selection, RemovalSelection::Exact(_)) {
            for removed in &context.data.removed_workers {
                Self::forget_registration(app_context, removed).await;
            }
            return Ok(StepResult::Success);
        }
        let workers_to_remove = context
            .data
            .actual_workers_to_remove
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers_to_remove".to_string()))?;

        Self::forget(
            app_context,
            workers_to_remove,
            &context.data.removed_workers,
        )
        .await;

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

impl RemoveFromPolicyRegistryStep {
    /// Run after registry removal so departing workers no longer count as serving the model.
    pub(super) async fn forget(
        app_context: &AppContext,
        workers_to_remove: &[Arc<dyn Worker>],
        removed_workers: &[Arc<dyn Worker>],
    ) {
        debug!(
            "Removing {} worker(s) from policy registry",
            workers_to_remove.len()
        );

        join_all(
            workers_to_remove
                .iter()
                .map(|worker| forget_cache_events(app_context, worker.url())),
        )
        .await;

        for worker in workers_to_remove {
            app_context
                .policy_registry
                .remove_worker_from_policies(worker.url());
            // Ranks share the pool at the dial URL.
            Self::forget_encode_pool_if_unserved(&app_context.worker_registry, worker.base_url());
        }

        // A same-URL replacement during drain may serve different models, so clean up the models of
        // both the worker found and the one removed.
        let mut cache_removals: HashMap<String, HashSet<String>> = HashMap::new();
        for worker in workers_to_remove.iter().chain(removed_workers) {
            for model_id in WorkerRegistry::policy_model_ids(worker) {
                cache_removals
                    .entry(model_id)
                    .or_default()
                    .insert(worker.url().to_string());
            }
        }
        if !cache_removals.is_empty() {
            let policies = Arc::clone(&app_context.policy_registry);
            Self::remove_cache_state(move || {
                for (model, urls) in cache_removals {
                    policies.remove_workers_from_cache_aware(&model, &urls);
                }
            })
            .await;
        }

        let models: HashSet<String> = workers_to_remove
            .iter()
            .chain(removed_workers)
            .flat_map(WorkerRegistry::policy_model_ids)
            .collect();
        let_go_unserved(app_context, models);

        debug!(
            "Removed {} worker(s) from policy registry",
            workers_to_remove.len()
        );
    }
}
