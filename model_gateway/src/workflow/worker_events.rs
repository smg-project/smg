//! What a registration or removal workflow's steps do, done on the registry's
//! events for workers without a local workflow (mesh imports and controller-followed
//! workers) and for Ready promotions after a failed tokenizer load.

use std::{collections::HashSet, sync::Arc};

use smg_worker::{
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
    worker::WorkerStatus,
};
use tokio::sync::broadcast::error::RecvError;

use super::{
    steps::local::{
        submit_tokenizer_job::submit_tokenizer_job, ReleaseTokenizerStep,
        RemoveFromPolicyRegistryStep,
    },
    tokenizer_registration::{live_grpc_workers, resolve_chat_template, worker_source},
};
use crate::app_context::AppContext;

#[derive(Clone, Copy)]
pub(crate) enum ReconcileMode {
    Import,
    ReadyPromotion,
    PostLoadRecheck,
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
                    let mut local_ready = HashSet::new();
                    for (worker_id, worker) in context.worker_registry.get_all_with_ids() {
                        if registered_by_no_workflow(&context, &worker_id) {
                            load_tokenizer_of_import(&context, &worker_id).await;
                        } else if worker.connection_mode().uses_grpc_pipeline()
                            && worker.status() == WorkerStatus::Ready
                        {
                            local_ready.insert(worker.model_id().to_string());
                        }
                    }
                    for model_id in local_ready {
                        reconcile_model_tokenizer(
                            &context,
                            &model_id,
                            ReconcileMode::ReadyPromotion,
                        )
                        .await;
                    }
                    // A removal that had no reader left its model's tokenizer or failure state.
                    for entry in context.tokenizer_registry.list() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &entry.name);
                    }
                    context
                        .tokenizer_load_failures
                        .clear_unserved(&context.worker_registry);
                }
                Some(WorkerEvent::Registered { worker_id, .. }) => {
                    load_tokenizer_of_import(&context, &worker_id).await;
                }
                Some(WorkerEvent::Replaced { worker_id, old, .. }) => {
                    load_tokenizer_of_import(&context, &worker_id).await;
                    ReleaseTokenizerStep::clear_unserved_failures(&context, &old);
                    ReleaseTokenizerStep::release_if_unserved(&context, old.model_id());
                }
                // A peer's tombstone runs no removal workflow, and the origin
                // went with the worker: every removal asks as that workflow does.
                Some(WorkerEvent::Removed { worker, .. }) => {
                    ReleaseTokenizerStep::clear_unserved_failures(&context, &worker);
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

/// Submits the tokenizer job a local registration's step would, for a worker
/// no workflow registered here. Any other worker is left to that step, which
/// runs right after its event.
async fn load_tokenizer_of_import(context: &AppContext, worker_id: &WorkerId) {
    let Some(worker) = context.worker_registry.get(worker_id) else {
        return;
    };
    if !worker.connection_mode().uses_grpc_pipeline()
        || !registered_by_no_workflow(context, worker_id)
    {
        return;
    }
    reconcile_model_tokenizer(context, worker.model_id(), ReconcileMode::Import).await;
}

/// Reconciles the autoloaded tokenizer of `model_id` from its live canonical
/// gRPC-pipeline workers, never from a stale event snapshot.
pub(crate) async fn reconcile_model_tokenizer(
    context: &AppContext,
    model_id: &str,
    mode: ReconcileMode,
) {
    let failures = &context.tokenizer_load_failures;
    if context.router_config.disable_tokenizer_autoload
        || context.tokenizer_registry.contains(model_id)
    {
        return;
    }
    if !context.worker_registry.model_has_workers(model_id) {
        failures.clear(model_id);
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let live = live_grpc_workers(context, model_id);
    let (allow_initial, arm_recheck, require_ready) = match mode {
        ReconcileMode::Import => (true, true, false),
        ReconcileMode::ReadyPromotion => (false, true, true),
        ReconcileMode::PostLoadRecheck => (true, false, false),
    };
    let has_ready = !require_ready || live.iter().any(|(w, _)| w.status() == WorkerStatus::Ready);
    let sourced = live
        .iter()
        .find(|(w, _)| worker_source(context, w.as_ref()).is_some());
    if live.is_empty()
        || !has_ready
        || !failures.begin_reconcile(model_id, allow_initial, arm_recheck, sourced.is_some())
    {
        return;
    }
    let (w, tpl) = match sourced {
        Some((w, imported)) => (
            w,
            resolve_chat_template(context, w.as_ref(), model_id, *imported).await,
        ),
        None => (&live[0].0, None),
    };
    if context.tokenizer_registry.contains(model_id) || failures.is_removed(model_id) {
        return;
    }
    submit_tokenizer_job(context, job_queue, model_id, &w.metadata().spec.labels, tpl).await;
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/worker_events/tests.rs"]
mod tests;
