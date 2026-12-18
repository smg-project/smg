//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::sync::Arc;

use llm_tokenizer::TokenizerProvenance;
use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, WorkerId, WorkerOrigin},
};
use tokio::sync::broadcast::error::RecvError;

use super::steps::local::{
    submit_tokenizer_job::{submit_tokenizer_job, tokenizer_source},
    ReleaseTokenizerStep, RemoveFromPolicyRegistryStep,
};
use crate::app_context::AppContext;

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
                        load_tokenizer_of_import(&context, &worker_id, &worker, true).await;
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
                    load_tokenizer_of_import(&context, &worker_id, &new, true).await;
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

/// Whether no workflow here registered the worker: a mesh peer's import, and
/// every worker of a gateway under a controller, whose list alone writes the
/// registry.
fn registered_by_no_workflow(context: &AppContext, worker_id: &WorkerId) -> bool {
    context.follows_controller()
        || context.worker_registry.origin_of(worker_id) == Some(WorkerOrigin::Mesh)
}

/// Submits the tokenizer job a local registration's step would, for a worker no workflow
/// registered here, and on local replacements (`PATCH` / label refresh) when an explicit source
/// supersedes a `WorkerInferred` entry.
async fn load_tokenizer_of_import(
    context: &AppContext,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
    local_supersede: bool,
) {
    let model_id = worker.model_id();
    let imported = registered_by_no_workflow(context, worker_id);
    if !worker.connection_mode().uses_grpc_pipeline() || (!imported && !local_supersede) {
        return;
    }
    let spec = &worker.metadata().spec;
    match context.tokenizer_registry.provenance_of(model_id) {
        Some(TokenizerProvenance::Explicit) => return,
        Some(TokenizerProvenance::WorkerInferred)
            if !tokenizer_source(
                &spec.labels,
                context.router_config.tokenizer_path.as_deref(),
                context.router_config.model_path.as_deref(),
            )
            .is_some_and(|resolved| !resolved.inferred_from_model_id) =>
        {
            return;
        }
        None if !imported => return,
        Some(TokenizerProvenance::WorkerInferred) | None => {}
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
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
