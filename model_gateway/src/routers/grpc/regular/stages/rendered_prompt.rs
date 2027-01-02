use std::sync::Arc;

use axum::response::Response;
use llm_multimodal::Modality;
use llm_tokenizer::traits::{PromptEncoding, Tokenizer};
use openai_protocol::worker::MmProcessingMode;
use tracing::{debug, error, warn};

use crate::routers::{
    common::snapshot::RoutingPool,
    error,
    grpc::{
        context::{EncodeOutputs, RequestContext},
        multimodal::{self, MediaContext, MediaPlan, MultimodalIntermediate},
        utils,
    },
};

pub(crate) struct RenderedPrompt {
    pub(crate) token_ids: Vec<u32>,
    pub(crate) multimodal_intermediate: Option<MultimodalIntermediate>,
    pub(crate) multimodal_refs: Option<MediaPlan>,
}

/// The encode may borrow `text`; it is the caller's again once this returns, empty only where the
/// encode's pool failed.
pub(crate) async fn prepare_rendered_prompt(
    ctx: &mut RequestContext,
    tokenizer: &Arc<dyn Tokenizer>,
    text: &mut String,
    mut prompt_encoding: PromptEncoding,
    media: Option<MediaContext>,
    wire_pools: &'static [RoutingPool],
    stage: &'static str,
) -> Result<RenderedPrompt, Response> {
    ctx.state.replay_turn = prompt_encoding.take_replay();
    let encoding =
        match utils::encode_prompt_blocking(tokenizer.clone(), text, prompt_encoding).await {
            Ok(encoding) => encoding,
            Err(e) => {
                error!(function = stage, error = %e, "Tokenization failed");
                return Err(error::internal_error(
                    "tokenization_failed",
                    format!("Tokenization failed: {e}"),
                ));
            }
        };

    let mut token_ids = encoding.into_token_ids();

    if let Some(media) = media.as_ref() {
        multimodal::validate_rendered_media_anchors(
            &media.plan,
            &media.placeholders,
            &**tokenizer,
            &token_ids,
        )
        .map_err(|error| {
            error!(
                function = stage,
                %error,
                "Rendered multimodal anchors do not match request media"
            );
            error::bad_request("multimodal_prompt_contract_mismatch", error.to_string())
        })?;
    }

    if matches!(
        ctx.state.encode_outputs,
        Some(EncodeOutputs::PreparedInput(_))
    ) {
        if let Some(media) = media.as_ref() {
            if media.placeholders.resizes_low_detail_images()
                && multimodal::plan_has_low_detail(&media.plan)
            {
                return Err(error::bad_request(
                    "multimodal_low_detail_unsupported_in_prepared_input",
                    "detail \"low\" is not supported for this model on this deployment; send \
                     the image with detail \"auto\", \"high\", or \"original\", or omit detail",
                ));
            }
        }
        return Ok(RenderedPrompt {
            token_ids,
            multimodal_intermediate: None,
            multimodal_refs: media.map(|media| media.plan),
        });
    }

    let mut multimodal_intermediate = None;
    let mut multimodal_refs = None;
    if let Some(MediaContext {
        plan: mut media_plan,
        placeholders,
        components: mm_components,
        tokenizer_id,
        tokenizer_source,
        model_config,
    }) = media
    {
        let model_id = ctx.input.model_id.as_str();
        let processing = multimodal::resolve_mm_processing_for(
            &mm_components,
            &ctx.components.worker_registry,
            model_id,
            &mut media_plan,
            &placeholders,
            ctx.input.request_type.pins_sglang(),
        )
        .map_err(multimodal::MmRefsError::into_response)?;
        if processing == multimodal::MmProcessing::Worker {
            debug!(
                function = stage,
                media_items = media_plan.parts().len(),
                "Forwarding media references for worker-side processing"
            );
            ctx.state.media_refs_pipeline =
                multimodal::media_refs_pipeline_pin(&media_plan, &placeholders);
            ctx.state.media_refs_hints = multimodal::plan_has_hints(&media_plan);
            ctx.state.media_refs_detail = multimodal::plan_has_detail(&media_plan);
            if media_plan.modalities() == [Modality::Image] {
                ctx.state.image_anchor = placeholders
                    .get(Modality::Image)
                    .and_then(|anchor| tokenizer.token_to_id(anchor));
            }
            media_plan.set_language_model_reads_grids(placeholders.language_model_reads_grids());
            multimodal_refs = Some(media_plan);
        } else {
            // Preparation counted a worker that processes references as taking every modality; here
            // none travels, so the matrix alone answers before any byte is fetched. Under `router`
            // preparation already asked it.
            if mm_components.processing != MmProcessingMode::Router {
                multimodal::ensure_model_accepts_media(
                    &ctx.components.worker_registry,
                    model_id,
                    &media_plan,
                    true,
                    mm_components.pixels_go_to,
                )?;
            }
            let wire = multimodal::mm_image_wire_facts_over(
                &ctx.components.worker_registry,
                model_id,
                wire_pools,
            );
            // The engine's per-item bound, the smallest its workers advertise: an item above
            // it would never be scheduled.
            let encoder_budget =
                multimodal::engine_encoder_budget(&ctx.components.worker_registry, model_id);
            match multimodal::process_multimodal_plan(
                media_plan,
                model_id,
                &**tokenizer,
                token_ids,
                &mm_components,
                &tokenizer_id,
                &tokenizer_source,
                model_config,
                wire.dtype,
                wire.cap,
                wire.transparency,
                wire.runtime,
                encoder_budget,
            )
            .await
            {
                Ok(mut output) => {
                    debug!(
                        function = stage,
                        expanded_tokens = output.expanded_token_ids.len(),
                        "Multimodal processing complete"
                    );
                    if mm_components.processing != MmProcessingMode::Router {
                        output.intermediate.set_mm_hash_salt("router-default");
                    }
                    token_ids = output.expanded_token_ids;
                    multimodal_intermediate = Some(output.intermediate);
                }
                Err(e) => {
                    let response = multimodal::processing_failed_response(&e);
                    // The text may name the media's URL, signature included.
                    debug!(function = stage, error = %format!("{e:#}"), "Multimodal failure text");
                    let code = error::extract_error_code_from_response(&response);
                    // The request's own media fault is the client's to fix: one WARN, the answer
                    // marked reported; every other failure keeps ERROR and stays unmarked.
                    if multimodal::is_request_media_fault(&e) {
                        warn!(function = stage, code, "Multimodal processing failed");
                        return Err(utils::reported(response));
                    }
                    let error = multimodal::loggable_failure(&e);
                    error!(
                        function = stage,
                        code, error, "Multimodal processing failed"
                    );
                    return Err(response);
                }
            }
        }
    }

    Ok(RenderedPrompt {
        token_ids,
        multimodal_intermediate,
        multimodal_refs,
    })
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/stages/rendered_prompt/tests.rs"]
mod tests;
