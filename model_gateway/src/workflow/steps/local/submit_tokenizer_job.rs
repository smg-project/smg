use std::collections::HashMap;

use async_trait::async_trait;
use llm_tokenizer::TokenizerRegistry;
use smg_worker::{identity::basic::ConnectionMode, workflow::WorkerKind, UNKNOWN_MODEL_ID};
use tracing::{debug, info, warn};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowError, WorkflowResult};

use crate::{
    app_context::AppContext,
    workflow::{
        data::{require_app_context, WorkerWorkflowData},
        Job, JobQueue, TokenizerConfigRequest, TokenizerLoadFailure,
    },
};

/// Use `tokenizer_registration` for validation and caching. `TokenizerRegistry::load` handles
/// duplicate names by returning `AlreadyExists`.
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

        let chat_template = context
            .data
            .config
            .models
            .primary()
            .and_then(|m| m.chat_template.clone())
            .or_else(|| app_context.router_config.chat_template.clone());

        for worker in workers {
            let model_id = worker.model_id();
            let card_tokenizer_path = context
                .data
                .config
                .models
                .find(model_id)
                .and_then(|m| m.tokenizer_path.as_deref())
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    worker
                        .metadata()
                        .spec
                        .models
                        .find(model_id)
                        .and_then(|m| m.tokenizer_path.as_deref())
                        .filter(|s| !s.is_empty())
                });
            submit_tokenizer_job(
                app_context,
                job_queue,
                model_id,
                card_tokenizer_path,
                labels,
                chat_template.clone(),
            )
            .await;
        }

        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

/// Local registration and mesh imports wait only for submission.
pub(crate) async fn submit_tokenizer_job(
    app_context: &AppContext,
    job_queue: &JobQueue,
    model_id: &str,
    card_tokenizer_path: Option<&str>,
    labels: &HashMap<String, String>,
    chat_template: Option<String>,
) {
    let resolved = if let Some(resolved) = tokenizer_source(
        model_id,
        card_tokenizer_path,
        labels,
        app_context.router_config.tokenizer_path.as_deref(),
        app_context.router_config.model_path.as_deref(),
    ) {
        resolved
    } else {
        // The queue counts accepted loads per model. Only replace the retry hint with a
        // missing source error when the model has neither a tokenizer nor a load in flight.
        let recorded = !app_context.tokenizer_registry.contains(model_id)
            && app_context
                .tokenizer_load_failures
                .record(model_id, TokenizerLoadFailure::NoSource);
        warn!(
            "No tokenizer source for model {} (checked the model card's tokenizer_path, the worker's tokenizer_path, model_path and model_id labels, the router config, and the worker's model id){}",
            model_id,
            if recorded {
                "; its requests answer 503 tokenizer_load_failed until a tokenizer is registered"
            } else {
                ""
            }
        );
        return;
    };

    let tokenizer_path = resolved.source.to_string();
    info!(
        "Submitting tokenizer registration job for model {} from {}{}",
        model_id,
        tokenizer_path,
        if resolved.inferred_from_model_id {
            " (inferred from the model id; set a tokenizer_path or model_path label to choose one)"
        } else {
            ""
        }
    );

    let config = TokenizerConfigRequest {
        id: TokenizerRegistry::generate_id(),
        name: model_id.to_string(),
        source: tokenizer_path,
        chat_template_path: chat_template,
        cache_config: app_context.router_config.tokenizer_cache.to_option(),
        fail_on_duplicate: false,
        for_worker: true,
        inferred_from_model_id: resolved.inferred_from_model_id,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResolvedTokenizerSource<'a> {
    source: &'a str,
    inferred_from_model_id: bool,
}

/// Resolve a worker model's tokenizer source: explicit paths first (`ModelCard.tokenizer_path`,
/// worker `tokenizer_path`/`model_path` labels, router `--tokenizer-path`/`--model-path`), then
/// inferred model IDs (`labels["model_id"]` and the worker's canonical `model_id`), ignoring
/// empty values and `UNKNOWN_MODEL_ID`. Inferred IDs try the gRPC worker's `GetTokenizer`
/// bundle first before falling back to a local path or Hub checkpoint without built-in name
/// shortcuts.
fn tokenizer_source<'a>(
    model_id: &'a str,
    card_tokenizer_path: Option<&'a str>,
    labels: &'a HashMap<String, String>,
    router_tokenizer_path: Option<&'a str>,
    router_model_path: Option<&'a str>,
) -> Option<ResolvedTokenizerSource<'a>> {
    let usable = |path: &&str| !path.is_empty();
    let known = |id: &&str| !id.is_empty() && *id != UNKNOWN_MODEL_ID;
    let label = |key: &str| labels.get(key).map(String::as_str).filter(usable);

    if let Some(source) = card_tokenizer_path
        .filter(usable)
        .or_else(|| label("tokenizer_path"))
        .or_else(|| label("model_path"))
        .or_else(|| router_tokenizer_path.filter(usable))
        .or_else(|| router_model_path.filter(usable))
    {
        return Some(ResolvedTokenizerSource {
            source,
            inferred_from_model_id: false,
        });
    }

    label("model_id")
        .filter(known)
        .or_else(|| Some(model_id).filter(known))
        .map(|source| ResolvedTokenizerSource {
            source,
            inferred_from_model_id: true,
        })
}

#[cfg(test)]
#[path = "../../../../tests/unit/workflow/steps/local/submit_tokenizer_job/tests.rs"]
mod tests;
