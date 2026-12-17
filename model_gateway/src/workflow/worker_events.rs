//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::{
    collections::{hash_map::Entry, HashMap, HashSet},
    sync::{Arc, Weak},
};

use smg_worker::{
    identity::basic::{Worker, WorkerType},
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
};
use tokio::sync::broadcast::error::RecvError;

use super::steps::local::{
    submit_tokenizer_job::submit_tokenizer_job, ReleaseTokenizerStep, RemoveFromPolicyRegistryStep,
};
use crate::{app_context::AppContext, routers::common::pd_admission};

/// Spawns the task that follows the registry's events: PD decode window
/// announcements, encode-pool cleanup on removal, and tokenizer autoload when
/// enabled. Walks the registry at start and after any channel lag.
pub(crate) fn spawn_worker_event_reactions(app_context: &Arc<AppContext>) {
    // With autoload off the gateway manages no tokenizer: the task still
    // announces followed decode windows and closes removed encode pools.
    let manages_tokenizers = !app_context.router_config.disable_tokenizer_autoload;
    let mut events = app_context.worker_registry.subscribe_events();
    let app_context = Arc::downgrade(app_context);
    #[expect(
        clippy::disallowed_methods,
        reason = "the task ends with the registry; nothing waits at shutdown for a job it has not submitted"
    )]
    tokio::spawn(async move {
        let mut event = None;
        let mut announced_decodes: HashMap<WorkerId, Weak<dyn Worker>> = HashMap::new();
        loop {
            let Some(context) = app_context.upgrade() else {
                break;
            };
            sync_decode_windows(&context, event.as_ref(), &mut announced_decodes);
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

fn sync_decode_windows(
    context: &AppContext,
    event: Option<&WorkerEvent>,
    announced: &mut HashMap<WorkerId, Weak<dyn Worker>>,
) {
    match event {
        None => {
            let mut seen = HashSet::new();
            for (worker_id, _) in context.worker_registry.get_all_with_ids() {
                if sync_decode_window(context, &worker_id, announced) {
                    seen.insert(worker_id);
                }
            }
            announced.retain(|id, _| seen.contains(id));
        }
        Some(
            WorkerEvent::Registered { worker_id, .. } | WorkerEvent::Replaced { worker_id, .. },
        ) => {
            sync_decode_window(context, worker_id, announced);
        }
        Some(WorkerEvent::Removed { worker_id, worker }) => {
            if announced
                .get(worker_id)
                .is_some_and(|prev| prev.upgrade().is_none_or(|held| Arc::ptr_eq(&held, worker)))
            {
                announced.remove(worker_id);
            }
        }
        Some(WorkerEvent::StatusChanged { .. }) => {}
    }
}

fn sync_decode_window(
    context: &AppContext,
    worker_id: &WorkerId,
    announced: &mut HashMap<WorkerId, Weak<dyn Worker>>,
) -> bool {
    let Some(worker) = context.worker_registry.get(worker_id) else {
        announced.remove(worker_id);
        return false;
    };
    let is_decode = matches!(worker.worker_type(), WorkerType::Decode);
    if !registered_by_no_workflow(context, worker_id) || !is_decode {
        if announced.remove(worker_id).is_some() && !is_decode {
            pd_admission::clear_decode_window(worker.as_ref());
        }
        return false;
    }
    match announced.entry(worker_id.clone()) {
        Entry::Vacant(slot) => {
            slot.insert(Arc::downgrade(&worker));
            if context.follows_controller() {
                pd_admission::announce_followed_decode_window(worker.as_ref());
            } else {
                pd_admission::announce_decode_window(worker.as_ref());
            }
        }
        Entry::Occupied(mut slot) => {
            let same = slot
                .get()
                .upgrade()
                .is_some_and(|prev| Arc::ptr_eq(&prev, &worker));
            if !same {
                slot.insert(Arc::downgrade(&worker));
                pd_admission::follow_rebuilt_decode_window(worker.as_ref());
            }
        }
    }
    true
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
