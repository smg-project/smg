//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::{collections::HashSet, sync::Arc};

use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
};
use tokio::{
    sync::{broadcast::error::RecvError, watch::error::RecvError as WatchRecvError},
    task::{JoinError, JoinSet},
};

use super::steps::{
    local::{
        submit_tokenizer_job::submit_tokenizer_job, ReleaseTokenizerStep,
        RemoveFromPolicyRegistryStep,
    },
    shared::reconcile_kv_stream,
};
use crate::app_context::AppContext;

/// Spawns the tasks that follow the registry's events: tokenizer/pool cleanup and, on standalone
/// gateways, KV/load stream reconciliation across worker events and policy reloads.
pub(crate) fn spawn_worker_event_reactions(app_context: &Arc<AppContext>) {
    // With autoload off the gateway manages no tokenizer: the task then
    // follows the removals alone.
    let manages_tokenizers = !app_context.router_config.disable_tokenizer_autoload;
    let mut events = app_context.worker_registry.subscribe_events();
    let weak_context = Arc::downgrade(app_context);
    #[expect(
        clippy::disallowed_methods,
        reason = "the task ends with the registry; nothing waits at shutdown for a job it has not submitted"
    )]
    tokio::spawn(async move {
        let mut event = None;
        loop {
            let Some(context) = weak_context.upgrade() else {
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
                    for (worker_id, worker) in context.worker_registry.get_all_with_ids() {
                        load_tokenizer_of_import(&context, &worker_id, &worker).await;
                    }
                    // A removal that had no reader left its model's tokenizer.
                    for entry in context.tokenizer_registry.list() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &entry.name);
                    }
                }
                Some(WorkerEvent::Registered { worker_id, worker }) => {
                    load_tokenizer_of_import(&context, &worker_id, &worker).await;
                }
                Some(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    load_tokenizer_of_import(&context, &worker_id, &new).await;
                    ReleaseTokenizerStep::release_if_unserved(&context, old.model_id());
                }
                // A peer's tombstone runs no removal workflow, and the origin
                // went with the worker: every removal asks as that workflow does.
                Some(WorkerEvent::Removed { worker, .. }) => {
                    ReleaseTokenizerStep::release_if_unserved(&context, worker.model_id());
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

    if !app_context.follows_controller() && app_context.kv_event_monitor.is_some() {
        spawn_kv_stream_reconciler(app_context);
    }
}

enum KvReconcileTrigger {
    Event(Result<WorkerEvent, RecvError>),
    PolicyChanged(Result<(), WatchRecvError>),
}

fn spawn_kv_stream_reconciler(app_context: &Arc<AppContext>) {
    let mut events = app_context.worker_registry.subscribe_events();
    let mut policy_changes = app_context.policy_registry.subscribe_policy_changes();
    let weak_context = Arc::downgrade(app_context);
    #[expect(
        clippy::disallowed_methods,
        reason = "the task ends with the registries; nothing waits at shutdown for stream reconciliation"
    )]
    tokio::spawn(async move {
        let mut removals = JoinSet::new();
        if let Some(context) = weak_context.upgrade() {
            reconcile_all_kv_streams(&context, &mut removals).await;
        } else {
            return;
        }
        loop {
            let trigger = tokio::select! {
                event = events.recv() => KvReconcileTrigger::Event(event),
                changed = policy_changes.changed() => KvReconcileTrigger::PolicyChanged(changed),
                Some(ended) = removals.join_next(), if !removals.is_empty() => {
                    reap_removal(ended);
                    continue;
                }
            };
            let Some(context) = weak_context.upgrade() else {
                break;
            };
            match trigger {
                KvReconcileTrigger::Event(Ok(WorkerEvent::Registered { worker, .. })) => {
                    reconcile_kv_stream(&context, &worker).await;
                }
                KvReconcileTrigger::Event(Ok(WorkerEvent::Replaced { old, new, .. })) => {
                    if old.url() != new.url() {
                        leave_kv_stream(&context, old.url(), &mut removals);
                    }
                    reconcile_kv_stream(&context, &new).await;
                }
                KvReconcileTrigger::Event(Ok(WorkerEvent::Removed { worker, .. })) => {
                    leave_kv_stream(&context, worker.url(), &mut removals);
                }
                KvReconcileTrigger::Event(Ok(WorkerEvent::StatusChanged { .. })) => {}
                KvReconcileTrigger::Event(Err(RecvError::Lagged(_)))
                | KvReconcileTrigger::PolicyChanged(Ok(())) => {
                    reconcile_all_kv_streams(&context, &mut removals).await;
                }
                KvReconcileTrigger::Event(Err(RecvError::Closed))
                | KvReconcileTrigger::PolicyChanged(Err(_)) => break,
            }
            drop(context);
        }
        while let Some(ended) = removals.join_next().await {
            reap_removal(ended);
        }
    });
}

async fn reconcile_all_kv_streams(context: &AppContext, removals: &mut JoinSet<()>) {
    let Some(monitor) = context.kv_event_monitor.as_ref() else {
        return;
    };
    let mut workers = context.worker_registry.get_all_with_ids();
    workers.sort_by_key(|(_, worker)| worker.dp_rank());
    let mut present = HashSet::with_capacity(workers.len());
    for (_, worker) in workers {
        present.insert(worker.url().to_owned());
        reconcile_kv_stream(context, &worker).await;
    }
    for url in monitor.subscribed_urls().await {
        if !present.contains(&url) && context.worker_registry.get_by_url(&url).is_none() {
            leave_kv_stream(context, &url, removals);
        }
    }
}

fn leave_kv_stream(context: &AppContext, url: &str, removals: &mut JoinSet<()>) {
    let Some(monitor) = context.kv_event_monitor.as_ref() else {
        return;
    };
    let monitor = Arc::clone(monitor);
    let url = url.to_owned();
    removals.spawn(async move {
        monitor.on_worker_removed(&url).await;
    });
}

fn reap_removal(ended: Result<(), JoinError>) {
    if let Some(panic) = ended.err().and_then(|error| error.try_into_panic().ok()) {
        std::panic::resume_unwind(panic);
    }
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
async fn load_tokenizer_of_import(
    context: &AppContext,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
) {
    let model_id = worker.model_id();
    if !worker.connection_mode().uses_grpc_pipeline()
        || !registered_by_no_workflow(context, worker_id)
        || context.tokenizer_registry.contains(model_id)
    {
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let spec = &worker.metadata().spec;
    // The card's template is a path on the owner's node: it is the model's own
    // where the file stands here too; where not, this node's template is first.
    let card = spec
        .models
        .primary()
        .and_then(|card| card.chat_template.clone());
    let chat_template = match card {
        Some(path) if tokio::fs::try_exists(&path).await.unwrap_or(false) => Some(path),
        card => context.router_config.chat_template.clone().or(card),
    };
    submit_tokenizer_job(context, job_queue, model_id, &spec.labels, chat_template).await;
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/worker_events/tests.rs"]
mod tests;
