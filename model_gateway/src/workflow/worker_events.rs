//! What a registration or removal workflow's steps do, done on the registry's
//! events for workers without a local workflow (mesh imports and controller-followed
//! workers) and for Ready promotions after a failed tokenizer load.

use std::{collections::HashSet, sync::Arc};

use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
    worker::WorkerStatus,
};
use tokio::sync::broadcast::error::RecvError;

use super::steps::local::{
    submit_tokenizer_job::{submit_tokenizer_job, tokenizer_source},
    ReleaseTokenizerStep, RemoveFromPolicyRegistryStep,
};
use crate::app_context::AppContext;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReconcileMode {
    Import,
    ReadyPromotion,
    PostFailureRecheck,
    Walk,
}

/// Spawns the task that follows the registry's events. With tokenizer
/// autoload on it also walks the registry at its start and after a lag, when
/// an event had no reader; with autoload off it walks nothing.
pub(crate) fn spawn_worker_event_reactions(app_context: &Arc<AppContext>) {
    // With autoload off the gateway manages no tokenizer: the task then
    // follows the removals alone.
    let manages_tokenizers = !app_context.router_config.disable_tokenizer_autoload;
    let mut events = app_context.worker_registry.subscribe_events();
    let app_context = Arc::downgrade(app_context);
    #[expect(
        clippy::disallowed_methods,
        reason = "the task ends with the registry; nothing waits at shutdown for a job it has not submitted"
    )]
    tokio::spawn(async move {
        let mut event = None;
        loop {
            let Some(context) = app_context.upgrade() else {
                break;
            };
            // A peer's tombstone skips the removal workflow. Use its cleanup
            // check here too, since the dial URL may have been registered again.
            // The walk after a lag cannot name removed URLs to close their pools.
            if let Some(WorkerEvent::Removed { worker, .. }) = &event {
                RemoveFromPolicyRegistryStep::forget_encode_pool_if_unserved(
                    &context.worker_registry,
                    worker.base_url(),
                );
            }
            match event {
                _ if !manages_tokenizers => {}
                None => {
                    let models: HashSet<String> = context
                        .worker_registry
                        .get_all()
                        .into_iter()
                        .map(|worker| worker.model_id().to_string())
                        .collect();
                    for model_id in models {
                        reconcile_model_tokenizer(&context, &model_id, ReconcileMode::Walk).await;
                    }
                    // A removal that had no reader left its model's tokenizer or failure state.
                    for entry in context.tokenizer_registry.list() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &entry.name);
                    }
                    context
                        .tokenizer_load_failures
                        .clear_unserved(&context.worker_registry);
                }
                Some(WorkerEvent::Registered { worker_id, worker }) => {
                    if worker.connection_mode().uses_grpc_pipeline()
                        && registered_by_no_workflow(&context, &worker_id)
                    {
                        reconcile_model_tokenizer(
                            &context,
                            worker.model_id(),
                            ReconcileMode::Import,
                        )
                        .await;
                    }
                }
                Some(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    if new.connection_mode().uses_grpc_pipeline()
                        && registered_by_no_workflow(&context, &worker_id)
                    {
                        reconcile_model_tokenizer(&context, new.model_id(), ReconcileMode::Import)
                            .await;
                    }
                    ReleaseTokenizerStep::release_if_unserved(&context, old.model_id());
                }
                // A peer's tombstone runs no removal workflow, and the origin
                // went with the worker: every removal asks as that workflow does.
                Some(WorkerEvent::Removed { worker, .. }) => {
                    ReleaseTokenizerStep::release_if_unserved(&context, worker.model_id());
                }
                Some(WorkerEvent::StatusChanged {
                    worker,
                    old_status,
                    new_status,
                    ..
                }) if worker.connection_mode().uses_grpc_pipeline()
                    && old_status != WorkerStatus::Ready
                    && new_status == WorkerStatus::Ready =>
                {
                    reconcile_model_tokenizer(
                        &context,
                        worker.model_id(),
                        ReconcileMode::ReadyPromotion,
                    )
                    .await;
                }
                Some(WorkerEvent::StatusChanged { .. }) => {}
            }
            drop(context);
            event = match events.recv().await {
                Ok(event) => Some(event),
                Err(RecvError::Lagged(_)) => None,
                Err(RecvError::Closed) => break,
            };
        }
    });
}

/// Whether no workflow here registered the worker: a mesh peer's import, and
/// every worker of a gateway under a controller, whose list alone writes the
/// registry.
fn registered_by_no_workflow(context: &AppContext, worker_id: &WorkerId) -> bool {
    context.follows_controller()
        || context.worker_registry.origin_of(worker_id) == Some(WorkerOrigin::Mesh)
}

/// Reconciles the autoloaded tokenizer of `model_id` from its live canonical
/// gRPC-pipeline workers, never from a stale event snapshot.
pub(crate) async fn reconcile_model_tokenizer(
    context: &AppContext,
    model_id: &str,
    mode: ReconcileMode,
) {
    if context.router_config.disable_tokenizer_autoload
        || context.tokenizer_registry.contains(model_id)
    {
        return;
    }
    if !context.worker_registry.model_has_workers(model_id) {
        context.tokenizer_load_failures.clear(model_id);
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let live_workers = live_grpc_workers(context, model_id);
    if live_workers.is_empty() {
        return;
    }
    let (allow_initial, arm_recheck, require_ready) = match mode {
        ReconcileMode::Import => (true, true, false),
        ReconcileMode::ReadyPromotion => (false, true, true),
        ReconcileMode::PostFailureRecheck => (false, false, false),
        ReconcileMode::Walk if live_workers.iter().any(|(_, imported)| *imported) => {
            (true, true, false)
        }
        ReconcileMode::Walk => (false, true, true),
    };
    if require_ready
        && !live_workers
            .iter()
            .any(|(w, _)| w.status() == WorkerStatus::Ready)
    {
        return;
    }
    let router_tok = context.router_config.tokenizer_path.as_deref();
    let router_model = context.router_config.model_path.as_deref();
    let picked = live_workers
        .iter()
        .filter(|(w, _)| {
            tokenizer_source(&w.metadata().spec.labels, router_tok, router_model).is_some()
        })
        .min_by_key(|(w, imported)| {
            let status_rank = match w.status() {
                WorkerStatus::Ready => 0u8,
                WorkerStatus::Pending => 1,
                _ => 2,
            };
            (status_rank, u8::from(*imported))
        });
    if !context.tokenizer_load_failures.begin_reconcile(
        model_id,
        allow_initial,
        arm_recheck,
        picked.is_some(),
    ) {
        return;
    }
    let (labels, chat_template) = match picked {
        Some((worker, imported)) => (
            &worker.metadata().spec.labels,
            resolve_chat_template(context, worker.as_ref(), model_id, *imported).await,
        ),
        None => (&live_workers[0].0.metadata().spec.labels, None),
    };
    submit_tokenizer_job(context, job_queue, model_id, labels, chat_template).await;
}

fn live_grpc_workers(context: &AppContext, model_id: &str) -> Vec<(Arc<dyn Worker>, bool)> {
    let follows_controller = context.follows_controller();
    let mut workers = Vec::new();
    for entry in context.worker_registry.get_by_model(model_id).iter() {
        let Some(id) = context.worker_registry.get_id_by_url(entry.url()) else {
            continue;
        };
        let Some(worker) = context.worker_registry.get(&id) else {
            continue;
        };
        let serves_canonical =
            worker.model_id() == model_id || worker.any_model(&mut |card| card.id == model_id);
        if !serves_canonical || !worker.connection_mode().uses_grpc_pipeline() {
            continue;
        }
        let Some(origin) = context.worker_registry.origin_of(&id) else {
            continue;
        };
        workers.push((worker, follows_controller || origin == WorkerOrigin::Mesh));
    }
    workers
}

async fn resolve_chat_template(
    context: &AppContext,
    worker: &dyn Worker,
    model_id: &str,
    imported: bool,
) -> Option<String> {
    let card = worker
        .metadata()
        .spec
        .models
        .iter()
        .find(|card| card.id == model_id)
        .and_then(|card| card.chat_template.clone());
    if !imported {
        return card.or_else(|| context.router_config.chat_template.clone());
    }
    // The card's template is a path on the owner's node: use it where the file
    // stands here too; where not, this node's configured template wins.
    match card {
        Some(path) if tokio::fs::try_exists(&path).await.unwrap_or(false) => Some(path),
        card => context.router_config.chat_template.clone().or(card),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/worker_events/tests.rs"]
mod tests;
