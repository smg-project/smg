//! Step to remove workers from policy registry.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use async_trait::async_trait;
use futures::future::join_all;
use smg_grpc_client::tokenspeed_encoder::TokenSpeedEncoderClient;
use smg_worker::identity::basic::Worker;
use tokio::sync::Semaphore;
use tracing::{debug, error};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use super::forget_cache_events::forget_cache_events;
use crate::{
    app_context::AppContext,
    policies::PolicyRegistry,
    routers::common::snapshot::WorkerRegistry,
    workflow::data::{require_app_context, WorkerRemovalWorkflowData},
};

/// Bound CPU-heavy radix-tree purges during a fleet-wide scale-down. The
/// worker has already left the routing registry before any task waits here.
const MAX_CONCURRENT_CACHE_REMOVALS: usize = 4;
static CACHE_REMOVAL_PERMITS: Semaphore = Semaphore::const_new(MAX_CONCURRENT_CACHE_REMOVALS);

/// Step to remove workers from the policy registry.
///
/// Removes each worker from cache-aware policies and drops the policy of a
/// model that no worker of this node serves any more.
pub struct RemoveFromPolicyRegistryStep;

impl RemoveFromPolicyRegistryStep {
    async fn remove_cache_state(
        policy_registry: Arc<PolicyRegistry>,
        removals: HashMap<String, HashSet<String>>,
    ) {
        if removals.is_empty() {
            return;
        }
        let Ok(permit) = CACHE_REMOVAL_PERMITS.acquire().await else {
            error!("Cache-removal semaphore closed");
            return;
        };
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            for (model_id, worker_urls) in removals {
                policy_registry.remove_workers_from_cache_aware(&model_id, &worker_urls);
            }
        })
        .await;

        if let Err(error) = result {
            error!(%error, "Cache-aware worker cleanup task failed");
        }
    }

    /// Closes the encode connections pooled to `url` unless a worker stands
    /// under it. The pool is keyed by the URL alone: a URL a worker stands
    /// under again when a removal's close runs keeps its pool, the
    /// connections dialled before the removal included.
    pub(crate) fn forget_encode_pool_if_unserved(registry: &WorkerRegistry, url: &str) {
        if registry.get_by_url(url).is_none() {
            TokenSpeedEncoderClient::forget_cached(url);
        }
    }
}

#[async_trait]
impl StepExecutor<WorkerRemovalWorkflowData> for RemoveFromPolicyRegistryStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerRemovalWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.host.as_ref())?;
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
    /// Remove the per-URL policy state of workers that left the registry.
    pub(super) async fn forget(
        app_context: &AppContext,
        workers_to_remove: &[Arc<dyn Worker>],
        removed_workers: &[Arc<dyn Worker>],
    ) {
        debug!(
            "Removing {} worker(s) from policy registry",
            workers_to_remove.len()
        );

        // The batch's KV cleanups start together: the monitor's own bound on
        // index purges decides how many run at once.
        join_all(
            workers_to_remove
                .iter()
                .map(|worker| forget_cache_events(app_context, worker.url())),
        )
        .await;

        for worker in workers_to_remove {
            // Drop the state the policies keep on the worker (a load-aware
            // policy's dispatch tally) so it does not leak under churn.
            app_context
                .policy_registry
                .remove_worker_from_policies(worker.url());
            // Its pooled encode connections go too: the pool is keyed by
            // this URL and outlived the worker otherwise. A worker
            // registered under the URL while the cleanups above ran keeps
            // the pool.
            Self::forget_encode_pool_if_unserved(&app_context.worker_registry, worker.url());
        }

        // The removed workers' URLs leave their models' trees too, those of
        // the models they were registered with as well as the ones they list
        // now: a same-URL replacement during the drain is the one removed,
        // and its models can differ from the found worker's.
        let mut cache_removals: HashMap<String, HashSet<String>> = HashMap::new();
        for worker in workers_to_remove.iter().chain(removed_workers) {
            for model_id in WorkerRegistry::policy_model_ids(worker) {
                cache_removals
                    .entry(model_id)
                    .or_default()
                    .insert(worker.url().to_string());
            }
        }
        Self::remove_cache_state(Arc::clone(&app_context.policy_registry), cache_removals).await;

        // The workers have left the worker registry: a model none of this
        // node's workers serves any more loses its policy. Asked of the
        // registry rather than counted, so a worker registered again, or a
        // mesh import removed here, cannot keep a policy alive or end it
        // early. Every model a worker was registered with or lists now is
        // asked after, not its primary alone: a worker listing several
        // models can be the last to serve one whose own workers left first.
        // The workers the registry step removed count as well as the ones
        // found, since a same-URL replacement during the drain is the one
        // removed.
        let models: HashSet<String> = workers_to_remove
            .iter()
            .chain(removed_workers)
            .flat_map(WorkerRegistry::policy_model_ids)
            .collect();
        for model_id in &models {
            if !app_context.worker_registry.serves_model_locally(model_id) {
                app_context.policy_registry.on_model_unserved(model_id);
            }
        }

        debug!(
            "Removed {} worker(s) from policy registry",
            workers_to_remove.len()
        );
    }
}
