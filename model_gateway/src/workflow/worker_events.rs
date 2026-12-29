//! What a registration or removal workflow's steps do, done on the registry's
//! events for a worker with no workflow here: one imported from a mesh peer,
//! or one a controller's worker list told (`--grand-central-address`).

use std::{
    collections::HashMap,
    sync::{Arc, Weak},
};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::Worker,
    registry::{event::WorkerEvent, worker_model_ids, WorkerId, WorkerOrigin},
    worker::WorkerStatus,
};
use tokio::sync::{
    broadcast::{self, error::RecvError},
    mpsc,
};
use tracing::{info, warn};

use super::{
    job_queue::Job,
    steps::local::{
        submit_tokenizer_job::{submit_tokenizer_job, tokenizer_source},
        ReleaseTokenizerStep, RemoveFromPolicyRegistryStep,
    },
    tokenizer_registration::{
        DeferredReadyRecovery, PendingReadyRecovery, TokenizerCandidate, TokenizerConfigRequest,
    },
};
use crate::{app_context::AppContext, routers::common::snapshot::WorkerRegistry};

#[derive(Clone, Copy)]
enum ImportLoadMode {
    Direct,
    Reconcile,
    ReadyRecovery,
}

async fn recv_deferred(
    deferred: &mut Option<mpsc::UnboundedReceiver<DeferredReadyRecovery>>,
) -> Option<DeferredReadyRecovery> {
    match deferred.as_mut() {
        Some(rx) => rx.recv().await,
        None => std::future::pending().await,
    }
}

async fn next_event(
    app_context: &Weak<AppContext>,
    events: &mut broadcast::Receiver<WorkerEvent>,
    deferred: &mut Option<mpsc::UnboundedReceiver<DeferredReadyRecovery>>,
) -> Option<Option<WorkerEvent>> {
    loop {
        tokio::select! {
            biased;
            res = recv_deferred(deferred) => match res {
                Some(pending) => {
                    let context = app_context.upgrade()?;
                    finish_deferred_recovery(&context, pending).await;
                }
                None => *deferred = None,
            },
            res = events.recv() => match res {
                Ok(event) => return Some(Some(event)),
                Err(RecvError::Lagged(_)) => return Some(None),
                Err(RecvError::Closed) => return None,
            },
        }
    }
}

/// Spawns the task that follows the registry's events. It also walks the
/// registry at its start and after a lag, when an event had no reader: for the
/// peer groups, and with tokenizer autoload on for the tokenizers.
pub(crate) fn spawn_worker_event_reactions(app_context: &Arc<AppContext>) {
    // With autoload off the gateway manages no tokenizer.
    let manages_tokenizers = !app_context.router_config.disable_tokenizer_autoload;
    let mut events = app_context.worker_registry.subscribe_events();
    let mut deferred = manages_tokenizers.then(|| {
        app_context
            .tokenizer_load_failures
            .attach_deferred_recoveries()
    });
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
            if let Some(monitor) = &context.kv_event_monitor {
                let registry = &context.worker_registry;
                let changed = match &event {
                    Some(
                        WorkerEvent::StatusChanged { worker, .. }
                        | WorkerEvent::Replaced { new: worker, .. },
                    ) => vec![Arc::clone(worker)],
                    None => registry.get_all(),
                    Some(_) => Vec::new(),
                };
                for worker in &changed {
                    monitor.regroup_peer(registry, worker);
                }
            }
            match event {
                _ if !manages_tokenizers => {}
                None => {
                    for (worker_id, worker) in context.worker_registry.get_all_with_ids() {
                        load_tokenizer_of_import(
                            &context,
                            &worker_id,
                            &worker,
                            ImportLoadMode::Reconcile,
                        )
                        .await;
                    }
                    // A removal that had no reader left its model's tokenizer or failure state.
                    for entry in context.tokenizer_registry.list() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &entry.name);
                    }
                    for model_id in context.tokenizer_load_failures.failed_models() {
                        ReleaseTokenizerStep::release_if_unserved(&context, &model_id);
                    }
                }
                Some(WorkerEvent::Registered { worker_id, worker }) => {
                    load_tokenizer_of_import(&context, &worker_id, &worker, ImportLoadMode::Direct)
                        .await;
                }
                Some(WorkerEvent::Replaced {
                    worker_id,
                    old,
                    new,
                }) => {
                    load_tokenizer_of_import(&context, &worker_id, &new, ImportLoadMode::Direct)
                        .await;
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
                    new_status: WorkerStatus::Ready,
                    ..
                }) => {
                    if is_standing_ready_import(&context, &worker_id, &worker) {
                        load_tokenizer_of_import(
                            &context,
                            &worker_id,
                            &worker,
                            ImportLoadMode::ReadyRecovery,
                        )
                        .await;
                    }
                }
                Some(WorkerEvent::StatusChanged { .. }) => {}
            }
            drop(context);
            let Some(next) = next_event(&app_context, &mut events, &mut deferred).await else {
                break;
            };
            event = next;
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

fn is_standing_ready_import(
    context: &AppContext,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
) -> bool {
    worker.connection_mode().uses_grpc_pipeline()
        && registered_by_no_workflow(context, worker_id)
        && context
            .worker_registry
            .get(worker_id)
            .is_some_and(|standing| {
                Arc::ptr_eq(&standing, worker) && standing.status() == WorkerStatus::Ready
            })
}

/// The source and chat template a tokenizer load for the worker takes under `model_id`.
pub(super) async fn tokenizer_candidate(
    context: &AppContext,
    worker_id: &WorkerId,
    labels: &HashMap<String, String>,
    cards: &[ModelCard],
    model_id: &str,
) -> (Option<String>, Option<String>) {
    let config = &context.router_config;
    let imported = registered_by_no_workflow(context, worker_id);
    let card = cards.iter().find(|c| c.id == model_id);
    // An imported card's template is a path on the owner's node: it is the model's own
    // where the file stands here too; where not, this node's template is first.
    let tpl = match card.and_then(|c| c.chat_template.clone()) {
        Some(path) if !imported || tokio::fs::try_exists(&path).await.unwrap_or(false) => {
            Some(path)
        }
        card => config.chat_template.clone().or(card),
    };
    let source = tokenizer_source(
        labels,
        config.tokenizer_path.as_deref(),
        config.model_path.as_deref(),
        card.filter(|_| imported).map(|_| model_id),
    );
    (source.map(str::to_owned), tpl)
}

/// Submits tokenizer jobs a local registration's step would, for a worker
/// no workflow registered here. Any other worker is left to that step, which
/// runs right after its event.
async fn load_tokenizer_of_import(
    context: &AppContext,
    worker_id: &WorkerId,
    worker: &Arc<dyn Worker>,
    mode: ImportLoadMode,
) {
    if !worker.connection_mode().uses_grpc_pipeline()
        || !registered_by_no_workflow(context, worker_id)
    {
        return;
    }
    let Some(job_queue) = context.worker_job_queue.get() else {
        return;
    };
    let spec = &worker.metadata().spec;
    let cards = worker.models();
    for model_id in worker_model_ids(worker) {
        if context.tokenizer_registry.contains(&model_id) {
            continue;
        }
        let (source, tpl) =
            tokenizer_candidate(context, worker_id, &spec.labels, &cards, &model_id).await;
        if matches!(mode, ImportLoadMode::ReadyRecovery)
            && !is_standing_ready_import(context, worker_id, worker)
        {
            continue;
        }
        let submit_now = match (mode, source.as_deref()) {
            (ImportLoadMode::Direct, _) => true,
            (ImportLoadMode::ReadyRecovery, None) => false,
            (ImportLoadMode::Reconcile, None) => !context
                .tokenizer_load_failures
                .blocks_no_source_reconcile(&model_id),
            (ImportLoadMode::Reconcile, Some(src)) => {
                let recovery = is_standing_ready_import(context, worker_id, worker).then(|| {
                    PendingReadyRecovery {
                        worker_id: worker_id.clone(),
                        worker: Arc::downgrade(worker),
                        candidate: (src.to_owned(), tpl.clone()),
                    }
                });
                context.tokenizer_load_failures.should_submit_reconcile(
                    &model_id,
                    src,
                    tpl.as_deref(),
                    recovery,
                )
            }
            (ImportLoadMode::ReadyRecovery, Some(src)) => context
                .tokenizer_load_failures
                .should_submit_ready_recovery(
                    &model_id,
                    PendingReadyRecovery {
                        worker_id: worker_id.clone(),
                        worker: Arc::downgrade(worker),
                        candidate: (src.to_owned(), tpl.clone()),
                    },
                ),
        };
        if submit_now {
            let source = source.as_deref();
            submit_tokenizer_job(context, job_queue, &model_id, &spec.labels, tpl, source).await;
        }
    }
}

fn is_standing_ready_recovery(context: &AppContext, r: &PendingReadyRecovery) -> bool {
    r.worker
        .upgrade()
        .is_some_and(|w| is_standing_ready_import(context, &r.worker_id, &w))
}

async fn finish_deferred_recovery(context: &AppContext, deferred: DeferredReadyRecovery) {
    let Some((handoff_id, candidate)) =
        context.tokenizer_load_failures.finish_deferred_failed_load(
            &context.tokenizer_registry,
            &context.worker_registry,
            &deferred,
            |r| is_standing_ready_recovery(context, r),
        )
    else {
        return;
    };
    submit_recovery_handoff(context, &deferred.model, handoff_id, candidate).await;
}

pub(crate) async fn finish_tokenizer_load(
    context: &AppContext,
    model: &str,
    job_id: &str,
    result: &Result<String, String>,
) {
    let Err(error) = result else {
        context.tokenizer_load_failures.finish_successful_load(
            &context.tokenizer_registry,
            &context.worker_registry,
            model,
            Some(job_id),
        );
        return;
    };
    let Some((handoff_id, candidate)) = context.tokenizer_load_failures.finish_failed_load(
        &context.tokenizer_registry,
        &context.worker_registry,
        model,
        Some(job_id),
        error,
        |r| is_standing_ready_recovery(context, r),
    ) else {
        return;
    };
    submit_recovery_handoff(context, model, handoff_id, candidate).await;
}

async fn submit_recovery_handoff(
    context: &AppContext,
    model: &str,
    handoff_id: String,
    (source, chat_template_path): TokenizerCandidate,
) {
    info!("Retrying tokenizer registration job for model {model} from {source}");
    let config = TokenizerConfigRequest {
        id: handoff_id.clone(),
        name: model.to_owned(),
        source,
        chat_template_path,
        cache_config: context.router_config.tokenizer_cache.to_option(),
        fail_on_duplicate: false,
        for_worker: true,
    };
    let submit = match context.worker_job_queue.get() {
        Some(q) => {
            q.submit(Job::AddTokenizer {
                config: Box::new(config),
            })
            .await
        }
        None => Err("job queue not available".to_owned()),
    };
    if let Err(e) = submit {
        warn!("Failed to submit tokenizer job for model {model}: {e}");
        context.tokenizer_load_failures.abort_handoff(
            &context.tokenizer_registry,
            &context.worker_registry,
            model,
            &handoff_id,
            &format!("the registration job was not accepted: {e}"),
        );
    }
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/worker_events/tests.rs"]
mod tests;
