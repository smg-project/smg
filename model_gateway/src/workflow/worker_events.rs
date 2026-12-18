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

pub(crate) enum ReconcileMode<'a> {
    ReadyPromotion(Option<&'a WorkerId>),
    PostLoadRecheck(Option<(&'a str, Option<&'a str>)>),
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
                        let mode = ReconcileMode::ReadyPromotion(None);
                        reconcile_model_tokenizer(&context, &model_id, mode).await;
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
                    worker_id,
                    worker,
                    old_status,
                    new_status,
                    ..
                }) if worker.connection_mode().uses_grpc_pipeline()
                    && old_status != WorkerStatus::Ready
                    && new_status == WorkerStatus::Ready =>
                {
                    let mode = ReconcileMode::ReadyPromotion(Some(&worker_id));
                    reconcile_model_tokenizer(&context, worker.model_id(), mode).await;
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
    let reg = &context.worker_registry;
    let Some(worker) = reg.get(worker_id) else {
        return;
    };
    let model_id = worker.model_id();
    let skip = || {
        !registered_by_no_workflow(context, worker_id)
            || context.tokenizer_registry.contains(model_id)
            || context.tokenizer_load_failures.is_removed(model_id)
    };
    if !worker.connection_mode().uses_grpc_pipeline() || skip() {
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let chat_template = match worker_source(context, worker.as_ref()) {
        Some(_) => resolve_chat_template(context, worker.as_ref(), model_id, true).await,
        None if any_source(context, &live_grpc_workers(context, model_id)) => return,
        None => None,
    };
    if !reg.get(worker_id).is_some_and(|c| Arc::ptr_eq(&worker, &c)) || skip() {
        return;
    }
    let spec = &worker.metadata().spec;
    submit_tokenizer_job(context, job_queue, model_id, &spec.labels, chat_template).await;
}

fn worker_source<'a>(context: &'a AppContext, worker: &'a dyn Worker) -> Option<&'a str> {
    let cfg = &context.router_config;
    let labels = &worker.metadata().spec.labels;
    tokenizer_source(
        labels,
        cfg.tokenizer_path.as_deref(),
        cfg.model_path.as_deref(),
    )
}

fn any_source(context: &AppContext, live: &[(WorkerId, Arc<dyn Worker>, bool)]) -> bool {
    live.iter()
        .any(|(_, w, _)| worker_source(context, w.as_ref()).is_some())
}

/// Reconciles the autoloaded tokenizer of `model_id` from its live canonical
/// gRPC-pipeline workers, never from a stale event snapshot.
pub(crate) async fn reconcile_model_tokenizer(
    context: &AppContext,
    model_id: &str,
    mode: ReconcileMode<'_>,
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
    let (is_recheck, preferred, failed) = match mode {
        ReconcileMode::ReadyPromotion(id) => (false, id, None),
        ReconcileMode::PostLoadRecheck(failed) => (true, None, failed),
    };
    let has_ready = live
        .iter()
        .any(|(_, w, _)| w.status() == WorkerStatus::Ready);
    let has_source = any_source(context, &live);
    if live.is_empty()
        || (!is_recheck && !has_ready)
        || !failures.begin_reconcile(model_id, is_recheck, !is_recheck, has_source)
    {
        return;
    }
    let mut best = None;
    for (id, w, imported) in &live {
        if let Some(src) = worker_source(context, w.as_ref()) {
            let tpl = resolve_chat_template(context, w.as_ref(), model_id, *imported).await;
            let rank = match w.status() {
                WorkerStatus::Ready => 0u8,
                WorkerStatus::Pending => 1,
                _ => 2,
            };
            let key = (
                rank,
                failed.is_some_and(|(fs, ft)| src == fs && tpl.as_deref() == ft),
                preferred.is_some_and(|p| p != id),
                *imported,
            );
            if best.as_ref().is_none_or(|(k, _, _)| key < *k) {
                best = Some((key, w, tpl));
            }
        }
    }
    if context.tokenizer_registry.contains(model_id) || failures.is_removed(model_id) {
        return;
    }
    let (w, tpl) = best.map_or((&live[0].1, None), |(_, w, tpl)| (w, tpl));
    submit_tokenizer_job(context, job_queue, model_id, &w.metadata().spec.labels, tpl).await;
}

fn live_grpc_workers(
    context: &AppContext,
    model_id: &str,
) -> Vec<(WorkerId, Arc<dyn Worker>, bool)> {
    let (reg, follows) = (&context.worker_registry, context.follows_controller());
    reg.get_by_model(model_id)
        .iter()
        .filter_map(|entry| {
            let id = reg.get_id_by_url(entry.url())?;
            let w = reg.get(&id)?;
            let canonical = w.model_id() == model_id || w.any_model(&mut |c| c.id == model_id);
            (canonical && w.connection_mode().uses_grpc_pipeline()).then(|| {
                reg.origin_of(&id)
                    .map(|o| (id, w, follows || o == WorkerOrigin::Mesh))
            })?
        })
        .collect()
}

async fn resolve_chat_template(
    context: &AppContext,
    worker: &dyn Worker,
    model_id: &str,
    imported: bool,
) -> Option<String> {
    let models = &worker.metadata().spec.models;
    let card = models
        .iter()
        .find(|c| c.id == model_id)
        .and_then(|c| c.chat_template.clone());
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
