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

    /// A new registration at the dial URL keeps the existing pool during cleanup.
    /// The exact lookup misses ranks registered under `url@rank`.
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

        // The monitor limits concurrent KV index purges.
        join_all(
            workers_to_remove
                .iter()
                .map(|worker| forget_cache_events(app_context, worker.url())),
        )
        .await;

        for worker in workers_to_remove {
            // Per-URL state such as dispatch tallies would leak as workers come and go.
            app_context
                .policy_registry
                .remove_worker_from_policies(worker.url());
            // Ranks share the pool at the dial URL.
            Self::forget_encode_pool_if_unserved(&app_context.worker_registry, worker.base_url());
        }

        // A same-URL replacement during drain may serve different models. Cache trees and
        // policies need the registered and current models of both the worker found and the
        // one removed. Either may be the last local worker serving a secondary model.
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

        // Registration counts can drift on re-registration or mesh removal. Only workers
        // owned by this node keep a model's policy alive.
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
