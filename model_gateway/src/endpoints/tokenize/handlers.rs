//! Tokenize and detokenize share the model routes' public error envelope. A failed tokenizer
//! lookup returns `404 model_not_found`. Management routes use the same control plane envelope
//! as worker routes (`{"error", "code"}`).

use std::sync::Arc;

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use llm_tokenizer::{
    registry::TokenizerEntry, traits::Tokenizer, TokenizerProvenance, TokenizerRegistry,
};
use openai_protocol::{
    tokenize::{
        AddTokenizerRequest, AddTokenizerResponse, CountResult, DetokenizeRequest,
        DetokenizeResponse, ListTokenizersResponse, RemoveTokenizerResponse, TextResult,
        TokenizeRequest, TokenizeResponse, TokenizerInfo, TokensInput, TokensResult,
    },
    UNKNOWN_MODEL_ID,
};
use smg_auth::AuditResource;
use tracing::{debug, error, warn};

use crate::{
    admin::json::refusal,
    app_context::AppContext,
    routers::{
        common::snapshot::WorkerRegistry,
        error,
        grpc::utils::{decode_blocking_in_batch, encode_blocking_in_batch, InPlaceBudget},
    },
    workflow::{note_tokenizer_removed, Job, TokenizerConfigRequest},
};

/// Try the supplied name or ID before resolving aliases as serving routes do. Only an empty
/// model or `UNKNOWN_MODEL_ID` can fall back to the first available tokenizer.
fn get_tokenizer(
    workers: &WorkerRegistry,
    registry: &TokenizerRegistry,
    model: &str,
) -> Result<Arc<dyn Tokenizer>, String> {
    if let Some(tokenizer) = registry.get(model) {
        debug!("Found tokenizer for model: {}", model);
        return Ok(tokenizer);
    }

    if let Some(canonical) = workers.resolve_model_alias(model) {
        if let Some(tokenizer) = registry.get(&canonical) {
            debug!(
                "Found tokenizer for model: {} (alias of {})",
                model, canonical
            );
            return Ok(tokenizer);
        }
    }

    if model == UNKNOWN_MODEL_ID || model.is_empty() {
        let entries = registry.list();
        if let Some(first) = entries.first() {
            debug!(
                "Using first available tokenizer '{}' as default",
                first.name
            );
            return Ok(first.tokenizer.clone());
        }
    }

    let entries = registry.list();
    if entries.is_empty() {
        Err("No tokenizers available. Use POST /v1/tokenizers to add one.".to_string())
    } else {
        let names: Vec<&str> = entries.iter().map(|e| e.name.as_str()).collect();
        Err(format!(
            "Tokenizer for model '{}' not found. Available: {}",
            model,
            names.join(", ")
        ))
    }
}

// Tokenize and detokenize share the same placement rule. Apply one `InPlaceBudget` per batch.

/// Handle POST /v1/tokenize
pub async fn tokenize(context: &Arc<AppContext>, request: TokenizeRequest) -> Response {
    debug!("Tokenize request for model: {}", request.model);

    let tokenizer = match get_tokenizer(
        &context.worker_registry,
        &context.tokenizer_registry,
        &request.model,
    ) {
        Ok(t) => t,
        Err(e) => {
            return error::not_found("model_not_found", e);
        }
    };

    let texts = request.prompt.as_strings();
    let is_batch = request.prompt.is_batch();

    let mut all_tokens: Vec<Vec<u32>> = Vec::with_capacity(texts.len());
    let mut all_counts: Vec<i32> = Vec::with_capacity(texts.len());
    let mut all_char_counts: Vec<i32> = Vec::with_capacity(texts.len());

    let mut budget = InPlaceBudget::default();
    for text in texts {
        // Don't add special tokens for tokenize API (matches Python behavior)
        let encoding =
            match encode_blocking_in_batch(tokenizer.clone(), text, false, &mut budget).await {
                Ok(enc) => enc,
                Err(e) => {
                    error!("Tokenization failed: {}", e);
                    return error::internal_error(
                        "tokenization_error",
                        format!("Tokenization failed: {e}"),
                    );
                }
            };

        let token_ids: Vec<u32> = encoding.into_token_ids();
        let count = token_ids.len() as i32;

        all_tokens.push(token_ids);
        all_counts.push(count);
        all_char_counts.push(text.chars().count() as i32);
    }

    let (tokens, count, char_count) = if is_batch {
        (
            TokensResult::Batch(all_tokens),
            CountResult::Batch(all_counts),
            CountResult::Batch(all_char_counts),
        )
    } else {
        (
            TokensResult::Single(all_tokens.into_iter().next().unwrap_or_default()),
            CountResult::Single(all_counts.into_iter().next().unwrap_or(0)),
            CountResult::Single(all_char_counts.into_iter().next().unwrap_or(0)),
        )
    };

    Json(TokenizeResponse {
        tokens,
        count,
        char_count,
    })
    .into_response()
}

/// Handle POST /v1/detokenize
pub async fn detokenize(context: &Arc<AppContext>, request: DetokenizeRequest) -> Response {
    debug!("Detokenize request for model: {}", request.model);

    let tokenizer = match get_tokenizer(
        &context.worker_registry,
        &context.tokenizer_registry,
        &request.model,
    ) {
        Ok(t) => t,
        Err(e) => {
            return error::not_found("model_not_found", e);
        }
    };

    let is_batch = request.tokens.is_batch();
    let sequences = match request.tokens {
        TokensInput::Single(ids) => vec![ids],
        TokensInput::Batch(lists) => lists,
    };

    let mut all_texts: Vec<String> = Vec::with_capacity(sequences.len());
    let mut budget = InPlaceBudget::default();
    for ids in sequences {
        let decoded = decode_blocking_in_batch(
            tokenizer.clone(),
            ids,
            request.skip_special_tokens,
            &mut budget,
        )
        .await;
        let text = match decoded {
            Ok(t) => t,
            Err(e) => {
                error!("Detokenization failed: {}", e);
                return error::internal_error(
                    "detokenization_error",
                    format!("Detokenization failed: {e}"),
                );
            }
        };
        all_texts.push(text);
    }

    let text = if is_batch {
        TextResult::Batch(all_texts)
    } else {
        TextResult::Single(all_texts.into_iter().next().unwrap_or_default())
    };

    Json(DetokenizeResponse { text }).into_response()
}

// Info, status and removal try loaded tokenizers by ID, then by name for compatibility.

/// Handle POST /v1/tokenizers - async version using job queue
pub async fn add_tokenizer(context: &Arc<AppContext>, request: AddTokenizerRequest) -> Response {
    // Reject blank names and sources before queuing. The load job rejects empty strings after
    // a 202, but accepts whitespace-only names. A whitespace-only source fails local loading
    // and falls back to fetching from a worker under the requested name.
    if request.name.trim().is_empty() {
        return refusal(
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            "A tokenizer name must not be empty".to_string(),
        );
    }

    if request.source.trim().is_empty() {
        return refusal(
            StatusCode::BAD_REQUEST,
            "BAD_REQUEST",
            "A tokenizer source must not be empty".to_string(),
        );
    }

    if let Some(entry) = context
        .tokenizer_registry
        .get_by_name(&request.name)
        .filter(|e| e.provenance == TokenizerProvenance::Explicit)
    {
        return refusal(
            StatusCode::CONFLICT,
            "TOKENIZER_ALREADY_EXISTS",
            format!(
                "Tokenizer '{}' already exists with id {}",
                request.name, entry.id
            ),
        );
    }

    let Some(job_queue) = context.worker_job_queue.get() else {
        error!("Job queue not available");
        return refusal(
            StatusCode::SERVICE_UNAVAILABLE,
            "SERVICE_UNAVAILABLE",
            "The job queue is not initialized".to_string(),
        );
    };

    let tokenizer_id = TokenizerRegistry::generate_id();

    // API loads default to no caching. Startup and worker loads follow the router config.
    let config = TokenizerConfigRequest {
        id: tokenizer_id.clone(),
        name: request.name.clone(),
        source: request.source.clone(),
        chat_template_path: request.chat_template_path.clone(),
        cache_config: None,
        fail_on_duplicate: true,
        for_worker: false,
        inferred_from_model_id: false,
    };

    let job = Job::AddTokenizer {
        config: Box::new(config),
    };

    match job_queue.submit(job).await {
        Ok(()) => AuditResource::name(
            (
                StatusCode::ACCEPTED,
                Json(AddTokenizerResponse {
                    id: tokenizer_id.clone(),
                    status: "pending".to_string(),
                    message: format!(
                        "Tokenizer '{}' registration job submitted. Loading from: {}",
                        request.name, request.source
                    ),
                    vocab_size: None,
                }),
            )
                .into_response(),
            tokenizer_id,
        ),
        Err(e) => {
            error!("Failed to submit tokenizer job: {}", e);
            refusal(StatusCode::SERVICE_UNAVAILABLE, "SERVICE_UNAVAILABLE", e)
        }
    }
}

/// Handle GET /v1/tokenizers
pub async fn list_tokenizers(registry: &Arc<TokenizerRegistry>) -> Response {
    debug!("List tokenizers request");

    let entries = registry.list();
    let tokenizers: Vec<TokenizerInfo> = entries
        .into_iter()
        .map(|e| TokenizerInfo {
            id: e.id,
            name: e.name,
            source: e.source,
            vocab_size: e.tokenizer.vocab_size(),
        })
        .collect();

    Json(ListTokenizersResponse { tokenizers }).into_response()
}

/// Handle DELETE /v1/tokenizers/{tokenizer_id}
pub async fn remove_tokenizer(context: &Arc<AppContext>, tokenizer_id: &str) -> Response {
    let removed = context
        .tokenizer_registry
        .remove_by_id(tokenizer_id)
        .or_else(|| context.tokenizer_registry.remove(tokenizer_id));

    if let Some(entry) = removed {
        context.multimodal_config_registry.remove(&entry.id);
        context.worker_loaded_tokenizers.remove(&entry.id);
        note_tokenizer_removed(
            &context.tokenizer_load_failures,
            &context.worker_registry,
            &entry.name,
        );
        debug!("Removed tokenizer '{}' (id: {})", entry.name, entry.id);
        AuditResource::name(
            (
                StatusCode::OK,
                Json(RemoveTokenizerResponse {
                    success: true,
                    message: format!("Tokenizer '{}' removed successfully", entry.name),
                }),
            )
                .into_response(),
            entry.id,
        )
    } else {
        warn!("Tokenizer '{}' not found", tokenizer_id);
        tokenizer_not_found(tokenizer_id)
    }
}

fn tokenizer_not_found(tokenizer_id: &str) -> Response {
    refusal(
        StatusCode::NOT_FOUND,
        "TOKENIZER_NOT_FOUND",
        format!("Tokenizer '{tokenizer_id}' not found"),
    )
}

/// Handle GET /v1/tokenizers/{tokenizer_id}
pub async fn get_tokenizer_info(context: &Arc<AppContext>, tokenizer_id: &str) -> Response {
    debug!("Get tokenizer info for '{}'", tokenizer_id);

    let entry: Option<TokenizerEntry> = context
        .tokenizer_registry
        .get_by_id(tokenizer_id)
        .or_else(|| context.tokenizer_registry.get_by_name(tokenizer_id));

    match entry {
        Some(e) => {
            let info = TokenizerInfo {
                id: e.id,
                name: e.name,
                source: e.source,
                vocab_size: e.tokenizer.vocab_size(),
            };
            Json(info).into_response()
        }
        None => tokenizer_not_found(tokenizer_id),
    }
}

/// Handle GET /v1/tokenizers/{tokenizer_id}/status
pub async fn get_tokenizer_status(context: &Arc<AppContext>, tokenizer_id: &str) -> Response {
    debug!("Get tokenizer status for '{}'", tokenizer_id);

    let entry = context
        .tokenizer_registry
        .get_by_id(tokenizer_id)
        .or_else(|| context.tokenizer_registry.get_by_name(tokenizer_id));

    if let Some(e) = entry {
        return Json(AddTokenizerResponse {
            id: e.id,
            status: "completed".to_string(),
            message: format!("Tokenizer '{}' is loaded and ready", e.name),
            vocab_size: Some(e.tokenizer.vocab_size()),
        })
        .into_response();
    }

    // The queue also holds other job types, so an ID match alone is insufficient.
    if let Some(job_queue) = context.worker_job_queue.get() {
        if let Some(job_status) = job_queue.get_status(tokenizer_id).filter(|status| {
            matches!(
                status.job_type.as_str(),
                Job::ADD_TOKENIZER_TYPE | Job::REMOVE_TOKENIZER_TYPE
            )
        }) {
            return Json(AddTokenizerResponse {
                id: tokenizer_id.to_string(),
                status: job_status.status.clone(),
                message: job_status
                    .message
                    .unwrap_or_else(|| format!("Tokenizer job is {}", job_status.status)),
                vocab_size: None,
            })
            .into_response();
        }
    }

    refusal(
        StatusCode::NOT_FOUND,
        "TOKENIZER_NOT_FOUND",
        format!("Tokenizer '{tokenizer_id}' not found and no pending job"),
    )
}

#[cfg(test)]
#[path = "../../../tests/unit/endpoints/tokenize/handlers/tests.rs"]
mod tests;
