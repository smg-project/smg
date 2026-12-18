//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::{collections::HashSet, sync::Arc};

use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
};
use tokio::sync::broadcast::error::RecvError;

use super::steps::{
    local::{
        submit_tokenizer_job::submit_tokenizer_job, ReleaseTokenizerStep,
        RemoveFromPolicyRegistryStep,
    },
    shared::{spawn_spec_stream_reconciler, start_kv_stream},
};
use crate::app_context::AppContext;

/// Spawns the task that follows the registry's events: KV/load streams for
/// mesh-imported workers (when not under a controller), encode-pool cleanup on
/// removal, and tokenizer autoload/release when enabled. Startup and broadcast
/// lag trigger full reconciliation walks.
pub(crate) fn spawn_worker_event_reactions(app_context: &Arc<AppContext>) {
    // With autoload off the gateway manages no tokenizer: the task then
    // follows streams and removals alone.
    let manages_tokenizers = !app_context.router_config.disable_tokenizer_autoload;
    let manages_streams =
        !app_context.follows_controller() && app_context.kv_event_monitor.is_some();
    if manages_streams {
        if let Some(monitor) = &app_context.kv_event_monitor {
            spawn_spec_stream_reconciler(
                &app_context.policy_registry,
                &app_context.worker_registry,
                monitor,
                app_context.worker_monitor.as_ref(),
            );
        }
    }
    let mut events = app_context.worker_registry.subscribe_events();
    let app_context = Arc::downgrade(app_context);
    #[expect(
        clippy::disallowed_methods,
        reason = "the task ends with the registry; nothing waits at shutdown for a job it has not submitted"
    )]
    tokio::spawn(async move {
        let mut event = None;
        let mut stream_urls = HashSet::new();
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
            if manages_streams {
                reconcile_worker_stream_event(&context, event.as_ref(), &mut stream_urls).await;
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

async fn start_stream_of_mesh_worker(context: &AppContext, worker: &Arc<dyn Worker>) {
    let needs_kv_events = context
        .policy_registry
        .worker_needs_kv_events(worker.as_ref());
    start_kv_stream(context, worker, needs_kv_events).await;
}

async fn reconcile_worker_stream_event(
    context: &AppContext,
    event: Option<&WorkerEvent>,
    stream_urls: &mut HashSet<String>,
) {
    match event {
        None => {
            let mut present = HashSet::new();
            for (worker_id, worker) in context.worker_registry.get_all_with_ids() {
                present.insert(worker.url().to_owned());
                if context.worker_registry.origin_of(&worker_id) == Some(WorkerOrigin::Mesh) {
                    start_stream_of_mesh_worker(context, &worker).await;
                }
            }
            if let Some(monitor) = &context.kv_event_monitor {
                for url in stream_urls.difference(&present) {
                    monitor.on_worker_removed(url).await;
                }
            }
            *stream_urls = present;
        }
        Some(WorkerEvent::Registered { worker_id, worker }) => {
            if context.worker_registry.origin_of(worker_id) == Some(WorkerOrigin::Mesh) {
                start_stream_of_mesh_worker(context, worker).await;
                stream_urls.insert(worker.url().to_owned());
            }
        }
        Some(WorkerEvent::Replaced {
            worker_id,
            old,
            new,
        }) => {
            if old.url() != new.url() {
                if let Some(monitor) = &context.kv_event_monitor {
                    monitor.on_worker_removed(old.url()).await;
                }
                if context.worker_registry.get_by_url(old.url()).is_none() {
                    stream_urls.remove(old.url());
                }
            }
            if context.worker_registry.origin_of(worker_id) == Some(WorkerOrigin::Mesh) {
                start_stream_of_mesh_worker(context, new).await;
                stream_urls.insert(new.url().to_owned());
            }
        }
        // Origin is already gone on removal; `on_worker_removed` spares any worker
        // currently registered under the URL.
        Some(WorkerEvent::Removed { worker, .. }) => {
            if let Some(monitor) = &context.kv_event_monitor {
                monitor.on_worker_removed(worker.url()).await;
            }
            if context.worker_registry.get_by_url(worker.url()).is_none() {
                stream_urls.remove(worker.url());
            }
        }
        Some(WorkerEvent::StatusChanged { .. }) => {}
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
