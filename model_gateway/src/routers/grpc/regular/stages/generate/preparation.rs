//! Generate preparation stage: Resolve input, tokenize, create stop decoder

use std::sync::Arc;

use axum::response::Response;
use llm_tokenizer::traits::Tokenizer;
use openai_protocol::{common::InputIds, generate::GenerateRequest};
use tracing::{error, warn};

use crate::routers::{
    common::snapshot::WorkerRegistry,
    error,
    grpc::{
        context::{PreparationOutput, RequestContext},
        regular::stages::token_ids::{
            reject_unknown_token_id, reported_embedding_rows, validate_stop_token_ids,
        },
        utils::{self, PromptError},
    },
};

/// Generate preparation stage
///
/// Extracts generate-specific preparation logic from the old unified PreparationStage.
/// This is a direct extraction without architectural changes.
pub(crate) struct GeneratePreparationStage;

const FUNCTION: &str = "GeneratePreparationStage::prepare_generate";
const MAX_INPUT_TOKEN_IDS_LOGPROBS: usize = 4_194_304;

fn validate_token_ids_logprob_rows(
    request: &GenerateRequest,
    rows: &[Vec<u32>],
) -> Result<(), String> {
    let length = match &request.input_ids {
        Some(InputIds::Single(ids)) => ids.len(),
        _ => 0,
    };
    let start = request.logprob_start_len.unwrap_or(-1);
    let sampling = request.sampling_params.as_ref();
    if request.return_logprob != Some(true)
        || start < 0
        || start as usize >= length
        || sampling.and_then(|params| params.max_new_tokens) != Some(0)
        || sampling.and_then(|params| params.n).unwrap_or(1) != 1
        || request.stream
        || request.token_ids_logprob.is_some()
        || request.top_logprobs_num.unwrap_or(0) != 0
        || request.return_text_in_logprobs
        || request
            .other
            .get("return_full_vocab_topk")
            .is_some_and(|v| v == true)
        || ["multi_item_delimiter_indices", "token_indices_to_pool"]
            .iter()
            .any(|key| request.other.get(*key).is_some_and(|v| !v.is_null()))
        || request.session_params.is_some()
    {
        return Err("token_ids_logprob_rows requires one input_ids sequence, return_logprob=true, \
            0 <= logprob_start_len < len(input_ids), sampling_params.max_new_tokens=0, stream=false and n=1, \
            and cannot be combined with token_ids_logprob, top_logprobs_num, return_text_in_logprobs, \
            return_full_vocab_topk, multi_item_delimiter_indices, token_indices_to_pool or session_params.".to_owned());
    }

    let scored = length - start as usize - 1;
    let invalid = || {
        format!("token_ids_logprob_rows must be {scored} lists (len(input_ids) - logprob_start_len - 1) of token ids in [0, 2147483647].")
    };
    if rows.len() != scored {
        return Err(invalid());
    }
    // Count repeats and check the total before scanning any list.
    let n = rows
        .iter()
        .try_fold(0usize, |n, row| n.checked_add(row.len()))
        .unwrap_or(usize::MAX);
    if n > MAX_INPUT_TOKEN_IDS_LOGPROBS {
        return Err(format!("token_ids_logprob_rows asks for {n} token ids; at most {MAX_INPUT_TOKEN_IDS_LOGPROBS} fit one request. Split the rows across requests."));
    }
    if rows.iter().flatten().any(|&id| id > i32::MAX as u32) {
        return Err(invalid());
    }
    Ok(())
}

impl GeneratePreparationStage {
    /// The stage's work. The chat+generate dispatcher calls this directly, so
    /// the stage's future lives inline in the dispatcher's: one box per stage
    /// call, not a second one for a boxed trait method.
    pub(crate) async fn prepare(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let request = ctx.generate_request_arc();
        self.prepare_generate(ctx, &request).await?;
        Ok(())
    }
}

impl GeneratePreparationStage {
    async fn prepare_generate(
        &self,
        ctx: &mut RequestContext,
        request: &GenerateRequest,
    ) -> Result<(), Response> {
        if let Some(rows) = &request.token_ids_logprob_rows {
            validate_token_ids_logprob_rows(request, rows)
                .map_err(|message| error::bad_request("token_ids_logprob_rows_invalid", message))?;
        }
        if request.return_prompt_token_ids && request.stream {
            return Err(error::bad_request(
                "return_prompt_token_ids_not_supported_with_stream",
                "return_prompt_token_ids requires stream=false.",
            ));
        }

        // The route declares media fields, and the paths that forward the
        // body as given carry them to the engine; this pipeline sends text
        // and token ids only. A request that names media is refused as the
        // chat route refuses media no worker takes, instead of being served
        // without it.
        let media = request.media_fields();
        if !media.is_empty() {
            return Err(error::bad_request(
                "multimodal_not_supported",
                format!(
                    "media input ({}) is not supported on the generate route over the gateway's \
                     gRPC path: the route carries text and token ids to the engine, no media; send \
                     media through the chat route",
                    media.join(", ")
                ),
            ));
        }

        // Resolve tokenizer from registry (cached for reuse in response processing)
        let tokenizer = utils::resolve_tokenizer(ctx, FUNCTION).map_err(|e| *e)?;
        validate_stop_token_ids(
            request
                .sampling_params
                .as_ref()
                .and_then(|params| params.stop_token_ids.as_deref()),
            tokenizer.as_ref(),
            || reported_embedding_rows(&ctx.components.worker_registry, &ctx.input.model_id),
        )
        .map_err(|e| error::bad_request("stop_token_ids_invalid_id", e))?;

        let (original_text, token_ids) = match self
            .resolve_generate_input(
                request,
                &tokenizer,
                &ctx.components.worker_registry,
                &ctx.input.model_id,
            )
            .await
        {
            Ok(res) => res,
            Err(e) => {
                // As in the chat preparation: one WARN and the mark only for
                // a refusal typed as the request's own; a text the tokenizer
                // could not encode keeps ERROR and stays unmarked.
                let refused = e.is_refusal();
                if refused {
                    warn!(function = FUNCTION, error = %e, "Failed to resolve generate input");
                } else {
                    error!(function = FUNCTION, error = %e, "Failed to resolve generate input");
                }
                let answer = error::bad_request("resolve_input_failed", String::from(e));
                return Err(if refused {
                    utils::reported(answer)
                } else {
                    answer
                });
            }
        };

        // Create stop sequence decoder for generate requests
        let params = request.sampling_params.as_ref();
        let stop_decoder = utils::create_stop_decoder(
            &tokenizer,
            params.and_then(|p| p.stop.as_ref()),
            params.and_then(|p| p.stop_token_ids.as_ref()),
            params.and_then(|p| p.skip_special_tokens).unwrap_or(true),
            params.and_then(|p| p.no_stop_trim).unwrap_or(false),
            params.and_then(|p| p.ignore_eos).unwrap_or(false),
        );

        ctx.state.preparation = Some(PreparationOutput::Generate {
            original_text,
            token_ids,
        });

        // Store stop decoder
        ctx.state.response.stop_decoder = Some(stop_decoder);

        Ok(())
    }

    async fn resolve_generate_input(
        &self,
        request: &GenerateRequest,
        tokenizer: &Arc<dyn Tokenizer>,
        worker_registry: &WorkerRegistry,
        model_id: &str,
    ) -> Result<(Option<String>, Vec<u32>), PromptError> {
        // The engine's order: the ids before the text, so a body that carries
        // both is served from the ids as the engine serves it (the text rode
        // along for the client's own reading); a text-first read dropped the
        // ids without a word.
        if let Some(input_ids) = &request.input_ids {
            return match input_ids {
                InputIds::Single(ids) => {
                    let converted = ids
                        .iter()
                        .map(|&id| u32::try_from(id))
                        .collect::<Result<Vec<u32>, _>>()
                        .map_err(|_| {
                            PromptError::Refused("input_ids must be non-negative".to_string())
                        })?;
                    reject_unknown_token_id(tokenizer.as_ref(), &converted, "input_ids", || {
                        reported_embedding_rows(worker_registry, model_id)
                    })
                    .map_err(PromptError::Refused)?;
                    Ok((None, converted))
                }
                InputIds::Batch(_) => Err(PromptError::Refused(
                    "Batch input_ids are not supported over gRPC generate yet".to_string(),
                )),
            };
        }

        if let Some(text) = &request.text {
            return self
                .tokenize_single_text(tokenizer, text)
                .await
                .map(|(original, ids)| (Some(original), ids))
                .map_err(PromptError::Failed);
        }

        Err(PromptError::Refused(
            "Either `text` or `input_ids` must be provided".to_string(),
        ))
    }

    async fn tokenize_single_text(
        &self,
        tokenizer: &Arc<dyn Tokenizer>,
        text: &str,
    ) -> Result<(String, Vec<u32>), String> {
        // The original this returns is the one copy made of the text: an
        // encode that goes to the blocking pool is lent it.
        let mut original = text.to_string();
        // Don't add special tokens - raw text generation uses text as-is
        let encoding = utils::encode_blocking(tokenizer.clone(), &mut original, false)
            .await
            .map_err(|e| format!("Tokenization failed: {e}"))?;
        Ok((original, encoding.into_token_ids()))
    }
}
