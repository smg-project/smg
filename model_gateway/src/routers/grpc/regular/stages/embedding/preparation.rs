//! This stage accepts text or token IDs, singly or batched, for embedding and classify requests.

use async_trait::async_trait;
use axum::response::Response;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::completion::CompletionPrompt;
use serde::Deserialize;
use serde_json::Value;
use tracing::{error, warn};

use crate::routers::{
    error,
    grpc::{
        common::stages::PipelineStage,
        context::{EmbeddingInput, PreparationOutput, RequestContext, RequestType},
        regular::stages::token_ids::{reject_unknown_token_id, reported_embedding_rows},
        utils,
    },
};

pub(crate) struct EmbeddingPreparationStage;

impl EmbeddingPreparationStage {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl PipelineStage for EmbeddingPreparationStage {
    async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let input = match &ctx.input.request_type {
            RequestType::Embedding(req) => &req.input,
            RequestType::Classify(req) => &req.input,
            _ => {
                error!(
                    function = "EmbeddingPreparationStage::execute",
                    "Invalid request type: expected Embedding or Classify"
                );
                return Err(error::internal_error(
                    "invalid_request_type",
                    "Expected Embedding or Classify request",
                ));
            }
        };
        let input = embedding_inputs(input)?;

        // `resolve_tokenizer` also caches the tokenizer for possible reuse.
        let tokenizer =
            utils::resolve_tokenizer(ctx, "EmbeddingPreparationStage::execute").map_err(|e| *e)?;

        // Defer the table lookup to `first_unknown_token_id`, as for completion prompts.
        let worker_registry = &ctx.components.worker_registry;
        let model_id = ctx.input.model_id.as_str();
        let embedding_rows = || reported_embedding_rows(worker_registry, model_id);

        let inputs = match input {
            CompletionPrompt::Text(text) => encode_inputs(&tokenizer, vec![text]).await?,
            CompletionPrompt::Texts(texts) => encode_inputs(&tokenizer, texts).await?,
            CompletionPrompt::TokenIds(ids) => {
                vec![token_input(
                    tokenizer.as_ref(),
                    ids,
                    "input",
                    embedding_rows,
                )?]
            }
            CompletionPrompt::TokenIdBatches(batches) => batches
                .into_iter()
                .enumerate()
                .map(|(b, ids)| {
                    token_input(
                        tokenizer.as_ref(),
                        ids,
                        format_args!("input[{b}]"),
                        embedding_rows,
                    )
                })
                .collect::<Result<_, _>>()?,
        };

        ctx.state.preparation = Some(PreparationOutput::Embedding { inputs });

        Ok(())
    }

    fn name(&self) -> &'static str {
        "EmbeddingPreparation"
    }
}

/// Unsupported input shape, such as an array of objects. Without validation this can also
/// be an object, a mixed array or a negative ID.
pub(crate) const INVALID_INPUT_CODE: &str = "invalid_input";
/// Empty text, ID list, batch or batch member.
pub(crate) const EMPTY_INPUT_CODE: &str = "empty_input";
/// The token ID fails the model vocabulary check (see [`reject_unknown_token_id`]).
pub(crate) const INVALID_INPUT_TOKEN_CODE: &str = "invalid_input_token";

/// Reject unsupported shapes and empty inputs or batch members by name before resolving
/// the tokenizer or contacting a worker.
fn embedding_inputs(input: &Value) -> Result<CompletionPrompt, Response> {
    // The embeddings validator allows structured arrays for the engine's own server.
    // The tokenized gRPC format cannot represent them, so give a specific error.
    if matches!(input, Value::Array(members) if members.first().is_some_and(Value::is_object)) {
        return Err(error::bad_request(
            INVALID_INPUT_CODE,
            "input as an array of objects (structured members) is not served by the gRPC router; \
             send a string, an array of strings, an array of token ids or an array of token-id arrays",
        ));
    }
    let prompt = CompletionPrompt::deserialize(input).map_err(|e| {
        error::bad_request(
            INVALID_INPUT_CODE,
            format!(
                "input must be a string, an array of strings, an array of token ids or an \
                 array of token-id arrays: {e}"
            ),
        )
    })?;
    let empty = match &prompt {
        CompletionPrompt::Text(text) => text.is_empty().then(|| "input".to_owned()),
        CompletionPrompt::TokenIds(ids) => ids.is_empty().then(|| "input".to_owned()),
        CompletionPrompt::Texts(texts) => empty_member(texts.iter().map(String::is_empty)),
        CompletionPrompt::TokenIdBatches(batches) => {
            empty_member(batches.iter().map(Vec::is_empty))
        }
    };
    match empty {
        Some(field) => Err(error::bad_request(
            EMPTY_INPUT_CODE,
            format!("{field} cannot be empty"),
        )),
        None => Ok(prompt),
    }
}

/// Name the first empty member, or `input` for an empty batch.
fn empty_member(members: impl ExactSizeIterator<Item = bool>) -> Option<String> {
    if members.len() == 0 {
        return Some("input".to_owned());
    }
    members
        .enumerate()
        .find_map(|(i, empty)| empty.then(|| format!("input[{i}]")))
}

/// Include the model's special tokens to match transformers tokenizers for embeddings.
async fn encode_inputs(
    tokenizer: &std::sync::Arc<dyn Tokenizer>,
    mut texts: Vec<String>,
) -> Result<Vec<EmbeddingInput>, Response> {
    let encodings = match texts.as_mut_slice() {
        [text] => utils::encode_blocking(tokenizer.clone(), text, true)
            .await
            .map(|encoding| vec![encoding]),
        batch => utils::encode_texts_blocking(tokenizer.clone(), batch, true).await,
    };
    let encodings = encodings.map_err(|e| {
        error!(
            function = "EmbeddingPreparationStage::execute",
            error = %e,
            "Tokenization failed"
        );
        error::bad_request("tokenization_failed", format!("Tokenization failed: {e}"))
    })?;
    Ok(texts
        .into_iter()
        .zip(encodings)
        .map(|(text, encoding)| EmbeddingInput {
            text: Some(text),
            token_ids: encoding.into_token_ids(),
        })
        .collect())
}

/// Apply the same [`reject_unknown_token_id`] check as completions and `/generate`.
/// Forward valid IDs unchanged without text. Pass `field` as `input` or lazy `input[b]`
/// format arguments so only a rejection builds the name.
fn token_input(
    tokenizer: &dyn Tokenizer,
    ids: Vec<u32>,
    field: impl std::fmt::Display,
    embedding_rows: impl FnOnce() -> Option<usize>,
) -> Result<EmbeddingInput, Response> {
    reject_unknown_token_id(tokenizer, &ids, field, embedding_rows).map_err(|message| {
        warn!(
            function = "EmbeddingPreparationStage::execute",
            error = %message,
            "Input token id outside the model's vocabulary"
        );
        error::bad_request(INVALID_INPUT_TOKEN_CODE, message)
    })?;
    Ok(EmbeddingInput {
        text: None,
        token_ids: ids,
    })
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/embedding/preparation/tests.rs"]
mod tests;
