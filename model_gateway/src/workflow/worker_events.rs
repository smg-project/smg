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
    Import(&'a WorkerId),
    ReadyPromotion(&'a WorkerId),
    PostLoadRecheck(Option<(&'a str, Option<&'a str>)>),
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
                    let reg = &context.worker_registry;
                    let models: HashSet<_> = reg
                        .get_all()
                        .into_iter()
                        .map(|w| w.model_id().to_string())
                        .collect();
                    for model_id in models {
                        reconcile_model_tokenizer(&context, &model_id, ReconcileMode::Walk).await;
                    }
                    // A removal that had no reader left its model's tokenizer or failure state.
                    for entry in context.tokenizer_registry.list() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &entry.name);
                    }
                    context.tokenizer_load_failures.clear_unserved(reg);
                }
                Some(WorkerEvent::Registered { worker_id, worker }) => {
                    reconcile_import(&context, &worker_id, &worker).await;
                }
                Some(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    reconcile_import(&context, &worker_id, &new).await;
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
                    let mode = ReconcileMode::ReadyPromotion(&worker_id);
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

async fn reconcile_import(context: &AppContext, worker_id: &WorkerId, worker: &Arc<dyn Worker>) {
    if worker.connection_mode().uses_grpc_pipeline()
        && registered_by_no_workflow(context, worker_id)
    {
        reconcile_model_tokenizer(context, worker.model_id(), ReconcileMode::Import(worker_id))
            .await;
    }
}

fn status_rank(worker: &dyn Worker) -> u8 {
    match worker.status() {
        WorkerStatus::Ready => 0,
        WorkerStatus::Pending => 1,
        _ => 2,
    }
}

fn worker_source<'a>(context: &'a AppContext, worker: &'a dyn Worker) -> Option<&'a str> {
    let cfg = &context.router_config;
    tokenizer_source(
        &worker.metadata().spec.labels,
        cfg.tokenizer_path.as_deref(),
        cfg.model_path.as_deref(),
    )
}

/// Reconciles the autoloaded tokenizer of `model_id` from its live canonical
/// gRPC-pipeline workers, never from a stale event snapshot.
pub(crate) async fn reconcile_model_tokenizer(
    context: &AppContext,
    model_id: &str,
    mode: ReconcileMode<'_>,
) {
    if context.router_config.disable_tokenizer_autoload
        || context.tokenizer_registry.contains(model_id)
    {
        return;
    }
    let failures = &context.tokenizer_load_failures;
    if !context.worker_registry.model_has_workers(model_id) {
        failures.clear(model_id);
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let live = live_grpc_workers(context, model_id);
    if live.is_empty() {
        return;
    }
    let (allow_initial, arm_recheck, require_ready, preferred, failed) = match mode {
        ReconcileMode::Import(id) => (true, true, false, Some(id), None),
        ReconcileMode::ReadyPromotion(id) => (false, true, true, Some(id), None),
        ReconcileMode::PostLoadRecheck(failed) => (true, false, false, None, failed),
        ReconcileMode::Walk => {
            let imported = live.iter().any(|(_, _, imported)| *imported);
            (imported, true, !imported, None, None)
        }
    };
    if require_ready
        && !live
            .iter()
            .any(|(_, w, _)| w.status() == WorkerStatus::Ready)
    {
        return;
    }
    let has_source = live
        .iter()
        .any(|(_, w, _)| worker_source(context, w.as_ref()).is_some());
    if !failures.begin_reconcile(model_id, allow_initial, arm_recheck, has_source) {
        return;
    }
    let mut best = None;
    for (id, w, imported) in &live {
        if let Some(src) = worker_source(context, w.as_ref()) {
            let tpl = resolve_chat_template(context, w.as_ref(), model_id, *imported).await;
            let key = (
                require_ready && w.status() != WorkerStatus::Ready,
                failed.is_some_and(|(fs, ft)| src == fs && tpl.as_deref() == ft),
                preferred.is_some_and(|p| p != id),
                status_rank(w.as_ref()),
                *imported,
            );
            if best.as_ref().is_none_or(|(k, _, _)| key < *k) {
                best = Some((key, w, tpl));
            }
        }
    }
    let (w, tpl) = best.map_or((&live[0].1, None), |(_, w, tpl)| (w, tpl));
    submit_tokenizer_job(context, job_queue, model_id, &w.metadata().spec.labels, tpl).await;
}

/// Distinct live `(source, chat_template)` pairs other than `tried`.
pub(crate) async fn alternate_live_sources(
    context: &AppContext,
    model_id: &str,
    tried: (&str, Option<&str>),
) -> Vec<(String, Option<String>)> {
    let mut workers = live_grpc_workers(context, model_id);
    workers.sort_by_key(|(_, w, imported)| (status_rank(w.as_ref()), *imported));
    let mut seen = HashSet::from([(tried.0.to_owned(), tried.1.map(str::to_owned))]);
    let mut out = Vec::new();
    for (_, w, imported) in workers {
        if let Some(src) = worker_source(context, w.as_ref()) {
            let pair = (
                src.to_owned(),
                resolve_chat_template(context, w.as_ref(), model_id, imported).await,
            );
            if seen.insert(pair.clone()) {
                out.push(pair);
            }
        }
    }
    out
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
    let card = worker
        .metadata()
        .spec
        .models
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
