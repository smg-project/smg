use std::collections::{HashMap, HashSet};

use async_trait::async_trait;
use llm_tokenizer::TokenizerRegistry;
use openai_protocol::UNKNOWN_MODEL_ID;
use smg_worker::{
    identity::basic::ConnectionMode, registry::worker_model_ids, workflow::WorkerKind,
};
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    app_context::AppContext,
    workflow::{
        data::{require_app_context, WorkerWorkflowData},
        Job, JobQueue, TokenizerConfigRequest, TokenizerLoadFailure,
    },
};

/// Queues one tokenizer load for each model and chat template of a registration's local gRPC or
/// ZMQ workers, unless tokenizer autoload is off.
pub struct SubmitTokenizerJobStep;

#[async_trait]
impl StepExecutor<WorkerWorkflowData> for SubmitTokenizerJobStep {
    async fn execute(
        &self,
        context: &mut WorkflowContext<WorkerWorkflowData>,
    ) -> WorkflowResult<StepResult> {
        if context.data.worker_kind != Some(WorkerKind::Local) {
            return Ok(StepResult::Skip);
        }

        // HTTP mode has no gRPC fallback and doesn't consult the tokenizer registry.
        if context.data.connection_mode == Some(ConnectionMode::Http) {
            return Ok(StepResult::Skip);
        }

        let labels = &context.data.final_labels;
        let app_context = require_app_context(context.data.host.as_ref())?;
        let workers = context
            .data
            .actual_workers
            .as_ref()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;

        if app_context.router_config.disable_tokenizer_autoload {
            debug!("Tokenizer loading is disabled, skipping tokenizer registration for worker");
            return Ok(StepResult::Success);
        }

        let job_queue = match app_context.worker_job_queue.get() {
            Some(queue) => queue,
            None => {
                warn!("Job queue not available, skipping tokenizer registration");
                return Ok(StepResult::Success);
            }
        };

        let default_tpl = app_context.router_config.chat_template.as_deref();
        let cfg_models = &context.data.config.models;
        let mut submitted = HashSet::new();
        for worker in workers {
            let cards = worker.models();
            for model_id in worker_model_ids(worker) {
                let tpl = cfg_models
                    .find(&model_id)
                    .and_then(|m| m.chat_template.as_deref())
                    .or_else(|| {
                        cards
                            .iter()
                            .find(|m| m.id == model_id)
                            .and_then(|m| m.chat_template.as_deref())
                    })
                    .or(default_tpl)
                    .map(str::to_owned);
                let card_path = cfg_models
                    .find(&model_id)
                    .into_iter()
                    .chain(cards.iter().find(|m| m.id == model_id))
                    .find_map(|m| m.tokenizer_path.as_deref().filter(nonblank));
                // A failed load is not kept: a job for each rank would repeat all its retries.
                if submitted.insert((model_id.clone(), card_path.map(str::to_owned), tpl.clone())) {
                    submit_tokenizer_job(
                        app_context,
                        job_queue,
                        &model_id,
                        card_path,
                        labels,
                        tpl,
                        None,
                    )
                    .await;
                }
            }
        }

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

pub(crate) async fn submit_tokenizer_job(
    app_context: &AppContext,
    job_queue: &JobQueue,
    model_id: &str,
    card_tokenizer_path: Option<&str>,
    labels: &HashMap<String, String>,
    chat_template: Option<String>,
    fallback_model_id: Option<&str>,
) {
    let tokenizer_path: String = if let Some(source) = tokenizer_source(
        card_tokenizer_path,
        labels,
        app_context.router_config.tokenizer_path.as_deref(),
        app_context.router_config.model_path.as_deref(),
        fallback_model_id,
    ) {
        source.to_string()
    } else {
        // The queue counts accepted loads per model. Only replace the retry hint with a
        // missing source error when the model has neither a tokenizer nor a load in flight.
        let recorded = !app_context.tokenizer_registry.contains(model_id)
            && app_context
                .tokenizer_load_failures
                .record(model_id, TokenizerLoadFailure::NoSource);
        warn!(
            "No tokenizer source for model {} (checked the model card's tokenizer_path, the worker's tokenizer_path, model_path and model_id labels, and the router config){}",
            model_id,
            if recorded {
                "; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
            } else {
                ""
            }
        );
        return;
    };

    info!(
        "Submitting tokenizer registration job for model {} from {}",
        model_id, tokenizer_path
    );

    let config = TokenizerConfigRequest {
        id: TokenizerRegistry::generate_id(),
        name: model_id.to_string(),
        source: tokenizer_path,
        chat_template_path: chat_template,
        cache_config: app_context.router_config.tokenizer_cache.to_option(),
        fail_on_duplicate: false,
        for_worker: true,
    };

    if let Err(e) = job_queue
        .submit(Job::AddTokenizer {
            config: Box::new(config),
        })
        .await
    {
        warn!(
            "Failed to submit tokenizer job for model {}: {}",
            model_id, e
        );
        app_context.tokenizer_load_failures.record(
            model_id,
            TokenizerLoadFailure::Failed(format!("the registration job was not accepted: {e}")),
        );
    }
}

/// Check `card_tokenizer_path` first (it names one model, whereas labels are shared across models
/// on the worker), then the path labels, router flags, `labels["model_id"]`, and finally
/// `fallback_model_id` unless it is blank or `UNKNOWN_MODEL_ID`. If loading that ID fails, the
/// gateway may fetch a gRPC worker's bundle; for ZMQ it must load the ID as a path or Hub ID.
fn nonblank(path: &&str) -> bool {
    !path.trim().is_empty()
}

pub(crate) fn tokenizer_source<'a>(
    card_tokenizer_path: Option<&'a str>,
    labels: &'a HashMap<String, String>,
    router_tokenizer_path: Option<&'a str>,
    router_model_path: Option<&'a str>,
    fallback_model_id: Option<&'a str>,
) -> Option<&'a str> {
    let usable = nonblank;
    let label = |key: &str| labels.get(key).map(String::as_str).filter(usable);
    card_tokenizer_path
        .filter(usable)
        .or_else(|| label("tokenizer_path"))
        .or_else(|| label("model_path"))
        .or_else(|| router_tokenizer_path.filter(usable))
        .or_else(|| router_model_path.filter(usable))
        .or_else(|| label("model_id"))
        .or_else(|| fallback_model_id.filter(|id| !id.trim().is_empty() && *id != UNKNOWN_MODEL_ID))
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/submit_tokenizer_job/tests.rs"]
mod tests;
