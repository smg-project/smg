//! `/v1/completions` keeps `CompletionRequest` in context without a `GenerateRequest` conversion.

use std::sync::Arc;

use async_trait::async_trait;
use axum::response::Response;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::completion::CompletionPrompt;
use tracing::{error, warn};

use crate::routers::{
    error,
    grpc::{
        common::stages::PipelineStage,
        context::{CompletionItem, PreparationOutput, RequestContext},
        regular::stages::token_ids::{
            decodable_ids, reject_unknown_token_id, reported_embedding_rows,
            validate_logit_bias_token_ids, validate_stop_token_ids,
        },
        utils,
    },
};

pub(crate) struct CompletionPreparationStage;

#[async_trait]
impl PipelineStage for CompletionPreparationStage {
    async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let request = ctx.completion_request_arc();

        let tokenizer =
            utils::resolve_tokenizer(ctx, "CompletionPreparationStage::execute").map_err(|e| *e)?;

        // For prompt IDs, `logit_bias` keys and `stop_token_ids`, defer the embedding bound
        // lookup to `first_unknown_token_id` (unknown ID or no tokenizer vocabulary).
        let worker_registry = &ctx.components.worker_registry;
        let model_id = ctx.input.model_id.as_str();
        let embedding_rows = || reported_embedding_rows(worker_registry, model_id);

        validate_logit_bias_token_ids(
            request.logit_bias.as_ref(),
            tokenizer.as_ref(),
            embedding_rows,
        )
        .map_err(|e| error::bad_request("logit_bias_invalid_key", e))?;
        validate_stop_token_ids(
            request.stop_token_ids.as_deref(),
            tokenizer.as_ref(),
            embedding_rows,
        )
        .map_err(|e| error::bad_request("stop_token_ids_invalid_id", e))?;

        // Empty arrays are rejected at the boundary (`validate_completion_prompt`).
        let items = match &request.prompt {
            CompletionPrompt::Text(text) => {
                encode_prompts(&tokenizer, std::slice::from_ref(text)).await?
            }
            CompletionPrompt::Texts(texts) => encode_prompts(&tokenizer, texts).await?,
            CompletionPrompt::TokenIds(ids) => {
                token_prompts(
                    &tokenizer,
                    std::slice::from_ref(ids),
                    |_| PromptField::Whole,
                    embedding_rows,
                )
                .await?
            }
            CompletionPrompt::TokenIdBatches(batches) => {
                token_prompts(&tokenizer, batches, PromptField::Member, embedding_rows).await?
            }
        };

        let joined_routing_text = (items.len() > 1).then(|| {
            items
                .iter()
                .map(|item| item.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        });

        let stop_decoder = utils::create_stop_decoder(
            &tokenizer,
            request.stop.as_ref(),
            request.stop_token_ids.as_ref(),
            request.skip_special_tokens,
            request.no_stop_trim,
            request.ignore_eos,
        );

        ctx.state.preparation = Some(PreparationOutput::Completion {
            items,
            joined_routing_text,
        });

        ctx.state.response.stop_decoder = Some(stop_decoder);

        Ok(())
    }

    fn name(&self) -> &'static str {
        "CompletionPreparation"
    }
}

/// Send completion text as written, without adding special tokens. The encoder borrows
/// the single copy made for each prompt.
async fn encode_prompts(
    tokenizer: &Arc<dyn Tokenizer>,
    prompts: &[String],
) -> Result<Vec<CompletionItem>, Response> {
    let mut texts = prompts.to_vec();
    let encodings = utils::encode_texts_blocking(tokenizer.clone(), &mut texts, false)
        .await
        .map_err(|e| {
            error!(
                function = "CompletionPreparationStage::execute",
                error = %e,
                "Tokenization failed"
            );
            error::bad_request("tokenization_failed", format!("Tokenization failed: {e}"))
        })?;

    Ok(texts
        .into_iter()
        .zip(encodings)
        .map(|(text, encoding)| CompletionItem {
            text,
            token_ids: encoding.into_token_ids(),
        })
        .collect())
}

/// Format `prompt` or `prompt[b]` only on rejection.
#[derive(Clone, Copy)]
enum PromptField {
    Whole,
    Member(usize),
}

impl std::fmt::Display for PromptField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Whole => f.write_str("prompt"),
            Self::Member(b) => write!(f, "prompt[{b}]"),
        }
    }
}

/// Check lists before decoding and stop at the first rejection. Use the same embedding bound
/// as `/generate` uses for `input_ids` to prevent out-of-range indexing on headless engines.
/// Send IDs unchanged. For `echo` and text routing, keep special tokens as the engines do,
/// but omit engine-only IDs from the text (see [`decodable_ids`]). [`utils::decode_ids_blocking`]
/// decodes the batch in one pass, using the pool above the same size limit as text prompts.
async fn token_prompts(
    tokenizer: &Arc<dyn Tokenizer>,
    batches: &[Vec<u32>],
    field: impl Fn(usize) -> PromptField,
    embedding_rows: impl FnOnce() -> Option<usize> + Copy,
) -> Result<Vec<CompletionItem>, Response> {
    let mut decodable = Vec::with_capacity(batches.len());
    for (b, ids) in batches.iter().enumerate() {
        reject_unknown_token_id(tokenizer.as_ref(), ids, field(b), embedding_rows).map_err(
            |message| {
                warn!(
                    function = "CompletionPreparationStage::execute",
                    error = %message,
                    "Prompt token id outside the model's vocabulary"
                );
                error::bad_request("invalid_prompt_token", message)
            },
        )?;
        decodable.push(decodable_ids(tokenizer.as_ref(), ids));
    }
    let texts = utils::decode_ids_blocking(tokenizer.clone(), decodable, false)
        .await
        .map_err(|e| {
            // An in-range tiktoken ID may have neither a rank nor a special token. Only
            // decoding detects these holes. Treat them as client errors.
            warn!(
                function = "CompletionPreparationStage::execute",
                error = %e,
                "Prompt token ids cannot be decoded"
            );
            error::bad_request(
                "invalid_prompt_token",
                format!("prompt token ids cannot be decoded: {e}"),
            )
        })?;
    Ok(batches
        .iter()
        .zip(texts)
        .map(|(ids, text)| CompletionItem {
            text,
            token_ids: ids.to_vec(),
        })
        .collect())
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/completion/preparation/tests.rs"]
mod tests;
