//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::sync::Arc;

use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    registry::{event::WorkerEvent, worker_model_ids, WorkerId, WorkerOrigin},
};
use tokio::sync::broadcast::error::RecvError;

use super::{
    steps::local::{
        submit_tokenizer_job::{submit_tokenizer_job, tokenizer_source},
        ReleaseTokenizerStep, RemoveFromPolicyRegistryStep,
    },
    tokenizer_registration::{serves_tokenizer_bundle, status_serves_tokenizer_bundle},
};
use crate::{app_context::AppContext, routers::common::snapshot::WorkerRegistry};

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
                    for (worker_id, worker) in context.worker_registry.get_all_with_ids() {
                        load_tokenizer_of_import(&context, &worker_id, &worker, false).await;
                    }
                    // A removal that had no reader left its model's tokenizer.
                    for entry in context.tokenizer_registry.list() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &entry.name);
                    }
                }
                Some(WorkerEvent::Registered { worker_id, worker }) => {
                    load_tokenizer_of_import(&context, &worker_id, &worker, false).await;
                }
                Some(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    load_tokenizer_of_import(&context, &worker_id, &new, false).await;
                    for model_id in WorkerRegistry::policy_model_ids(&old) {
                        ReleaseTokenizerStep::release_if_unserved(&context, &model_id);
                    }
                }
                // A peer's tombstone runs no removal workflow, and the origin
                // went with the worker: every removal asks as that workflow does.
                Some(WorkerEvent::Removed { worker, .. }) => {
                    for model_id in WorkerRegistry::policy_model_ids(&worker) {
                        ReleaseTokenizerStep::release_if_unserved(&context, &model_id);
                    }
                }
                Some(WorkerEvent::StatusChanged {
                    worker_id,
                    worker,
                    old_status,
                    new_status,
                }) if !status_serves_tokenizer_bundle(old_status)
                    && status_serves_tokenizer_bundle(new_status) =>
                {
                    load_tokenizer_of_import(&context, &worker_id, &worker, true).await;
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
/// no workflow registered here, or for any gRPC worker whose promotion can
/// retry a model that lacked an eligible worker. Other registrations are left
/// to that step, which runs right after its event.
async fn load_tokenizer_of_import(
    context: &AppContext,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
    only_missing_worker_failures: bool,
) {
    let eligible_mode = if only_missing_worker_failures {
        *worker.connection_mode() == ConnectionMode::Grpc
    } else {
        worker.connection_mode().uses_grpc_pipeline()
    };
    if !eligible_mode
        || (!only_missing_worker_failures && !registered_by_no_workflow(context, worker_id))
    {
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let router_tok = context.router_config.tokenizer_path.as_deref();
    let router_model = context.router_config.model_path.as_deref();
    let worker_has_source =
        tokenizer_source(&worker.metadata().spec.labels, router_tok, router_model).is_some();
    for model_id in worker_model_ids(worker) {
        if context.tokenizer_registry.contains(&model_id) {
            continue;
        }
        let awaiting_worker = context
            .tokenizer_load_failures
            .get(&model_id)
            .is_some_and(|failure| failure.lacked_eligible_worker());
        if only_missing_worker_failures && !awaiting_worker {
            continue;
        }
        let source_worker = if !worker_has_source && awaiting_worker {
            let Some(peer) =
                peer_tokenizer_source_worker(context, worker, &model_id, router_tok, router_model)
            else {
                continue;
            };
            peer
        } else {
            Arc::clone(worker)
        };
        let spec = &source_worker.metadata().spec;
        // The card's template is a path on the owner's node: it is the model's own
        // where the file stands here too; where not, this node's template is first.
        let card = spec
            .models
            .find(&model_id)
            .and_then(|card| card.chat_template.clone());
        let chat_template = match card {
            Some(path) if tokio::fs::try_exists(&path).await.unwrap_or(false) => Some(path),
            card => context.router_config.chat_template.clone().or(card),
        };
        submit_tokenizer_job(context, job_queue, &model_id, &spec.labels, chat_template).await;
    }
}

fn peer_tokenizer_source_worker(
    context: &AppContext,
    worker: &Arc<dyn Worker>,
    model_id: &str,
    router_tok: Option<&str>,
    router_model: Option<&str>,
) -> Option<Arc<dyn Worker>> {
    if !serves_tokenizer_bundle(worker.as_ref())
        || !context.worker_registry.model_has_workers(model_id)
    {
        return None;
    }
    context
        .worker_registry
        .get_by_model(model_id)
        .iter()
        .find(|peer| {
            peer.connection_mode().uses_grpc_pipeline()
                && tokenizer_source(&peer.metadata().spec.labels, router_tok, router_model)
                    .is_some()
        })
        .cloned()
}
