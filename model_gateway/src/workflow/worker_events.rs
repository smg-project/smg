//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::sync::Arc;

use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
};
use tokio::{
    sync::broadcast::error::RecvError,
    task::{JoinError, JoinSet},
};

use super::steps::{
    local::{
        submit_tokenizer_job::submit_tokenizer_job, ReleaseTokenizerStep,
        RemoveFromPolicyRegistryStep,
    },
    shared::reconcile_kv_stream,
};
use crate::{app_context::AppContext, policies::kv_index::event_monitor::KvEventMonitor};

/// Spawns the task that follows the registry's events. With tokenizer
/// autoload on it also walks the registry at its start and after a lag, when
/// an event had no reader; with autoload off it walks nothing.
/// On standalone gateways, also reconciles KV/load streams on worker events and policy reloads.
pub(crate) fn spawn_worker_event_reactions(app_context: &Arc<AppContext>) {
    if !app_context.follows_controller() {
        if let Some(monitor) = app_context.kv_event_monitor.clone() {
            spawn_kv_stream_reconciler(app_context, monitor);
        }
    }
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
}

fn spawn_kv_stream_reconciler(app_context: &Arc<AppContext>, monitor: Arc<KvEventMonitor>) {
    let mut events = app_context.worker_registry.subscribe_events();
    let mut policy_changes = app_context.policy_registry.subscribe_policy_changes();
    let weak_context = Arc::downgrade(app_context);
    #[expect(
        clippy::disallowed_methods,
        reason = "the task ends with the registries; nothing waits at shutdown for stream reconciliation"
    )]
    tokio::spawn(async move {
        let mut removals = JoinSet::new();
        let mut event = None;
        'reconcile: loop {
            let Some(context) = weak_context.upgrade() else {
                break;
            };
            match event {
                None => reconcile_all_kv_streams(&context, &monitor, &mut removals).await,
                Some(WorkerEvent::Registered { worker_id, worker })
                    if registered_by_no_workflow(&context, &worker_id) =>
                {
                    reconcile_kv_stream(&context, &worker).await;
                }
                Some(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    if old.url() != new.url() {
                        let url = old.url().to_owned();
                        leave_kv_stream(&monitor, url, Some(old), &mut removals);
                    }
                    if registered_by_no_workflow(&context, &worker_id) {
                        reconcile_kv_stream(&context, &new).await;
                    }
                }
                Some(WorkerEvent::Removed { worker, .. }) => {
                    let url = worker.url().to_owned();
                    leave_kv_stream(&monitor, url, Some(worker), &mut removals);
                }
                Some(_) => {}
            }
            drop(context);
            event = loop {
                tokio::select! {
                    next = events.recv() => match next {
                        Ok(ev) => break Some(ev),
                        Err(RecvError::Lagged(_)) => break None,
                        Err(RecvError::Closed) => break 'reconcile,
                    },
                    changed = policy_changes.changed() => match changed {
                        Ok(()) => break None,
                        Err(_) => break 'reconcile,
                    },
                    Some(ended) = removals.join_next(), if !removals.is_empty() => {
                        reap_removal(ended);
                    }
                }
            };
        }
        while let Some(ended) = removals.join_next().await {
            reap_removal(ended);
        }
    });
}

async fn reconcile_all_kv_streams(
    context: &AppContext,
    monitor: &Arc<KvEventMonitor>,
    removals: &mut JoinSet<()>,
) {
    let mut workers = context.worker_registry.get_all();
    workers.sort_by_key(|worker| worker.dp_rank());
    for worker in workers {
        reconcile_kv_stream(context, &worker).await;
    }
    for url in monitor.subscribed_urls().await {
        if context.worker_registry.get_by_url(&url).is_none() {
            leave_kv_stream(monitor, url, None, removals);
        }
    }
}

fn leave_kv_stream(
    monitor: &Arc<KvEventMonitor>,
    url: String,
    removed: Option<Arc<dyn Worker>>,
    removals: &mut JoinSet<()>,
) {
    let monitor = Arc::clone(monitor);
    removals.spawn(async move {
        monitor.on_worker_removed(&url).await;
        drop(removed);
    });
}

fn reap_removal(ended: Result<(), JoinError>) {
    if let Err(error) = ended {
        tracing::error!(%error, "KV stream removal task failed");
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
