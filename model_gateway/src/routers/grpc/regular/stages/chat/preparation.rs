use std::sync::Arc;

use axum::response::Response;
use openai_protocol::{
    chat::ChatCompletionRequest,
    common::{ResponseFormat, Tool, ToolChoice, ToolChoiceValue},
    profile::ProviderProfile,
};

use crate::routers::{
    common::snapshot::RoutingPool,
    error,
    grpc::{
        context::{EncodeOutputs, PreparationOutput, RequestContext},
        multimodal,
        regular::{
            stages::{
                reading,
                rendered_prompt::{prepare_rendered_prompt, RenderedPrompt},
                token_ids,
            },
            symphony,
        },
        utils, ProcessedMessages,
    },
};

/// Only the resolved profile refused the content. The canonical profile accepted it.
#[derive(Clone, Copy)]
pub(crate) struct ProfileContentRefusal;

pub(crate) struct ChatPreparationStage {
    wire_pools: &'static [RoutingPool],
}

impl ChatPreparationStage {
    pub(crate) fn new(wire_pools: &'static [RoutingPool]) -> Self {
        Self { wire_pools }
    }
}

impl ChatPreparationStage {
    pub(crate) async fn prepare(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let request = ctx.chat_request_arc();
        self.prepare_chat(ctx, &request).await?;
        Ok(())
    }
}

impl ChatPreparationStage {
    async fn prepare_chat(
        &self,
        ctx: &mut RequestContext,
        request: &Arc<ChatCompletionRequest>,
    ) -> Result<(), Response> {
        let (token_ids, processed_messages, tool_constraints) =
            prepare_chat_like(ctx, request, self.wire_pools).await?;
        ctx.state.preparation = Some(PreparationOutput::Chat {
            token_ids,
            processed_messages,
            tool_constraints,
        });
        Ok(())
    }
}

/// On failure only, check the same content and, if planning failed, the same media order
/// with the canonical profile's visible tools and canonical tool-reference contract.
/// A profile mismatch alone proves nothing.
fn content_refusal(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    media_listing: utils::MediaListing,
    message: String,
    accepts_plan: impl FnOnce(&ChatCompletionRequest) -> bool,
) -> Response {
    let mut response = error::bad_request("unsupported_content_part", message);
    let canonical = ProviderProfile::for_model(&request.model);
    let tool_references_differ = provider.supports_chat_tool_references_for(request)
        != canonical.supports_chat_tool_references(&request.model);
    if canonical != provider || tool_references_differ {
        let original = utils::request_as_rendered_for(request, canonical);
        if utils::validate_canonical_chat_template_content_parts(
            &original,
            canonical,
            media_listing,
        )
        .is_ok()
            && accepts_plan(&original)
        {
            response.extensions_mut().insert(ProfileContentRefusal);
        }
    }
    response
}

/// Writes the intermediate, stop decoder and skip-special onto `ctx.state` but does not set
/// `ctx.state.preparation`; the caller stores the returned pieces.
pub(crate) async fn prepare_chat_like(
    ctx: &mut RequestContext,
    request: &Arc<ChatCompletionRequest>,
    wire_pools: &'static [RoutingPool],
) -> Result<(Vec<u32>, ProcessedMessages, symphony::PreparedConstraint), Response> {
    // The model's provider profile, the route's or else derived once here, before the
    // tools the prompt lists and the render that read it (the thinking the
    // prompt is rendered with); the stages after this one read it from the
    // state (the output budget, the constraint's tool-call reading, the
    // response spec).
    let provider = *ctx
        .state
        .provider
        .get_or_insert_with(|| ProviderProfile::for_model(&request.model));
    // Validate against the rendered tool set, which allowed_tools (or the
    // profile, `ProviderProfile::prompt_tools`) may narrow.
    let mut body_ref = utils::request_as_rendered_for(request, provider);
    // The prepared-input road built its media list in request order ahead of this stage and binds
    // the prompt's placeholders in that order.
    let media_listing = if matches!(
        ctx.state.encode_outputs,
        Some(EncodeOutputs::PreparedInput(_))
    ) {
        utils::MediaListing::RequestOrder
    } else {
        utils::MediaListing::AsRendered
    };
    utils::validate_chat_template_content_parts(&body_ref, provider, media_listing)
        .map_err(|message| content_refusal(request, provider, media_listing, message, |_| true))?;
    {
        // Step 0: Resolve tokenizer from registry (cached for reuse in response processing)
        let tokenizer =
            utils::resolve_tokenizer(ctx, "ChatPreparationStage::prepare_chat").map_err(|e| *e)?;
        token_ids::validate_logit_bias_token_ids(
            request.logit_bias.as_ref(),
            tokenizer.as_ref(),
            || {
                token_ids::reported_embedding_rows(
                    &ctx.components.worker_registry,
                    &ctx.input.model_id,
                )
            },
        )
        .map_err(|e| error::bad_request("logit_bias_invalid_key", e))?;
        token_ids::validate_stop_token_ids(
            request.stop_token_ids.as_deref(),
            tokenizer.as_ref(),
            || {
                token_ids::reported_embedding_rows(
                    &ctx.components.worker_registry,
                    &ctx.input.model_id,
                )
            },
        )
        .map_err(|e| error::bad_request("stop_token_ids_invalid_id", e))?;

        let plan = match media_listing {
            utils::MediaListing::AsRendered => {
                let plan_for = |rendered: &ChatCompletionRequest| {
                    multimodal::media_plan_chat_as_rendered(
                        &request.messages,
                        &request.other,
                        &*tokenizer,
                        rendered.tools.as_deref().map(<[_]>::len),
                    )
                };
                plan_for(&body_ref).map_err(|message| {
                    content_refusal(request, provider, media_listing, message, |original| {
                        plan_for(original).is_ok()
                    })
                })?
            }
            utils::MediaListing::RequestOrder => {
                multimodal::media_plan_chat(&request.messages, &request.other)
            }
        };

        let model_id = ctx.input.model_id.as_str();
        let media = multimodal::resolve_media(
            &ctx.components,
            model_id,
            &*tokenizer,
            "ChatPreparationStage::execute",
            || plan,
            true,
            body_ref.tools.is_some(),
        )
        .await?;
        let media_order = media.media_order;
        if (media.media.is_some() || media_order == llm_multimodal::MediaPartOrder::Authored)
            && request
                .resolved_thinking_token_budget()
                .is_ok_and(|budget| budget.is_some())
        {
            ctx.state.chat_budget_media =
                Some(Box::new((media_order, media.placeholders().cloned())));
        }

        // Step 1: Process messages and apply chat template (a render long
        // enough to hold this thread for milliseconds runs on the blocking
        // pool, see `utils::render_chat_blocking`)
        let (mut processed_messages, prompt_encoding, forced_calls) =
            match utils::render_chat_blocking(
                request,
                &mut body_ref,
                &tokenizer,
                media.placeholders(),
                media_order,
                provider,
                ctx.input.message_index_map.as_ref(),
                &|| reading::call_turns(&ctx.components, &ctx.input.model_id, &request.model),
                &|| {
                    reading::needs_tool_descriptions(
                        &ctx.components,
                        &ctx.input.model_id,
                        &request.model,
                    )
                },
                &|| reading::clamps_effort(&ctx.components, &ctx.input.model_id, &request.model),
                || {
                    let components = Arc::clone(&ctx.components);
                    let (model_id, asked) = (ctx.input.model_id.clone(), Arc::clone(request));
                    let call_turns = {
                        let (components, model_id, asked) = (
                            Arc::clone(&components),
                            model_id.clone(),
                            Arc::clone(&asked),
                        );
                        move || reading::call_turns(&components, &model_id, &asked.model)
                    };
                    let needs_tool_descriptions = {
                        let (components, model_id, asked) = (
                            Arc::clone(&components),
                            model_id.clone(),
                            Arc::clone(&asked),
                        );
                        move || {
                            reading::needs_tool_descriptions(&components, &model_id, &asked.model)
                        }
                    };
                    let clamps_effort =
                        move || reading::clamps_effort(&components, &model_id, &asked.model);
                    (call_turns, needs_tool_descriptions, clamps_effort)
                },
            )
            .await
            {
                Ok(msgs) => msgs,
                Err(e) => {
                    // Only a refusal typed as the request's own is the client's to fix: WARN and
                    // mark it reported; every other failure keeps ERROR and stays unmarked.
                    let refused = e.is_refusal();
                    e.log(
                        "ChatPreparationStage::execute",
                        "Failed to process chat messages",
                    );
                    let answer = e.answer();
                    return Err(if refused {
                        utils::reported(answer)
                    } else {
                        answer
                    });
                }
            };

        let RenderedPrompt {
            token_ids,
            multimodal_intermediate,
            multimodal_refs,
        } = prepare_rendered_prompt(
            ctx,
            &tokenizer,
            &mut processed_messages.text,
            prompt_encoding,
            media.media,
            wire_pools,
            "ChatPreparationStage::execute",
        )
        .await?;

        let constraint_tools = request.callable_tools_for(provider);
        let switch = utils::chat_reasoning_starts_in_rendered_prefill_for(
            request,
            provider,
            processed_messages.generation_prompt,
            processed_messages.continued_final_message,
            tokenizer.as_ref(),
        );
        let reading::Prepared {
            constraint: tool_call_constraint,
            json_schema: json_schema_constraint,
            keeps_special_tokens: preserve_reasoning_special_tokens,
            names: parser_names,
            prompt_thought,
            reading,
        } = reading::prepare(
            ctx,
            symphony::Asks::Chat(request),
            &constraint_tools,
            kept_for_callable(
                forced_calls.as_deref(),
                body_ref.tools.as_deref(),
                &constraint_tools,
            ),
            &processed_messages.text,
            switch,
            &tokenizer,
            "ChatPreparationStage::execute",
        )?;
        let skip_special_tokens = skips_special_tokens(
            request,
            provider,
            json_schema_constraint,
            preserve_reasoning_special_tokens,
        );

        let stop_decoder = utils::create_stop_decoder(
            &tokenizer,
            request.stop.as_ref(),
            request.stop_token_ids.as_ref(),
            skip_special_tokens,
            request.no_stop_trim,
            request.ignore_eos,
        );
        ctx.state.response.stop_rest = symphony::StopRest::prepare(
            reading.as_ref(),
            prompt_thought,
            || {
                utils::resolve_user_thinking(
                    request.chat_template_kwargs.as_ref(),
                    request.effective_reasoning_effort(),
                    request.thinking_toggle(),
                    tokenizer.as_ref(),
                    provider,
                ) == Some(false)
            },
            request.stream,
            ctx.state
                .replay_turn
                .as_deref()
                .unwrap_or(&processed_messages.text),
            !matches!(tool_call_constraint, Ok(symphony::Prepared::None))
                || own_format_constrains(request),
            &stop_decoder,
        );
        ctx.state.parser_names = Some(parser_names);
        ctx.state.prompt_thought = Some(prompt_thought);
        ctx.state.reading = reading;

        // Request building consumes PreparationOutput before response processing.
        // The non-streaming decoder and the stream's settings must survive it.
        ctx.state.multimodal_intermediate = multimodal_intermediate;
        ctx.state.multimodal_refs = multimodal_refs;
        ctx.state.response.stop_decoder = Some(stop_decoder);
        ctx.state.response.skip_special_tokens = Some(skip_special_tokens);

        Ok((token_ids, processed_messages, tool_call_constraint))
    }
}

/// A reasoning parser or a table whose markers are special tokens needs them kept, whatever the
/// request says.
fn skips_special_tokens(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    json_schema_constraint: bool,
    preserve_reasoning_special_tokens: bool,
) -> bool {
    if preserve_reasoning_special_tokens {
        return false;
    }
    if json_schema_constraint {
        return request.skip_special_tokens;
    }
    let calls_off = matches!(
        request.tool_choice,
        Some(ToolChoice::Value(ToolChoiceValue::None))
    );
    if request.declares_tools_for(provider) && !calls_off {
        false
    } else {
        request.skip_special_tokens
    }
}

/// A `text` format constrains nothing, as request building reads it (`response_format_constraint`).
fn own_format_constrains(request: &ChatCompletionRequest) -> bool {
    !matches!(request.response_format, None | Some(ResponseFormat::Text))
        || request.regex.is_some()
        || request.ebnf.is_some()
}

/// Handed only when the constraint reads the very list the template rendered (the same slice, by
/// address and length).
fn kept_for_callable<'a>(
    kept: Option<&'a utils::ForcedCalls>,
    rendered: Option<&[Tool]>,
    callable: &[Tool],
) -> Option<&'a utils::ForcedCalls> {
    kept.filter(|_| rendered.is_some_and(|rendered| std::ptr::eq(rendered, callable)))
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/chat/preparation/tests.rs"]
mod tests;
