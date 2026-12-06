//! Chat preparation stage: Filter tools, process messages, tokenize, build constraints

use std::sync::Arc;

use axum::response::Response;
use openai_protocol::{
    chat::ChatCompletionRequest,
    common::{Tool, ToolChoice, ToolChoiceValue},
    profile::ProviderProfile,
};
use tracing::{error, warn};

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

/// Chat preparation stage
///
/// Extracts chat-specific preparation logic from the old unified PreparationStage.
/// This is a direct extraction without architectural changes.
pub(crate) struct ChatPreparationStage {
    /// The pools whose workers this pipeline's requests can reach (the
    /// mode's pools): the multimodal wire dtype is resolved over them.
    wire_pools: &'static [RoutingPool],
}

impl ChatPreparationStage {
    pub(crate) fn new(wire_pools: &'static [RoutingPool]) -> Self {
        Self { wire_pools }
    }
}

impl ChatPreparationStage {
    /// The stage's work. The chat+generate dispatcher calls this directly, so
    /// the stage's future lives inline in the dispatcher's: one box per stage
    /// call, not a second one for a boxed trait method.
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
        // Which parser reads this response: the request's X-SMG-Parser header
        // when it carries one, else the gateway's --parser flag (see
        // `regular::symphony`). Decided once here; the constraint below and
        // request building read the same choice.
        let parser = symphony::choice(ctx.components.parser, ctx.input.headers.as_ref())
            .map_err(|why| error::bad_request("invalid_parser_header", why))?;
        ctx.state.parser = Some(parser);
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

/// The chat request → prepared inputs pipeline, shared by the chat endpoint
/// and the transcription endpoint (whose backend request is chat-shaped).
///
/// Applies the model's chat template + multimodal expansion, tokenizes,
/// derives `skip_special_tokens`, and builds the stop decoder — writing the
/// intermediate/decoder/skip-special onto `ctx.state`. Returns the pieces the
/// caller stores in its own `PreparationOutput` variant. Does NOT set
/// `ctx.state.preparation`.
pub(crate) async fn prepare_chat_like(
    ctx: &mut RequestContext,
    request: &Arc<ChatCompletionRequest>,
    wire_pools: &'static [RoutingPool],
) -> Result<(Vec<u32>, ProcessedMessages, symphony::PreparedConstraint), Response> {
    // Validate against the rendered tool set, which allowed_tools may narrow.
    let mut body_ref = utils::request_as_rendered(request);
    // How this request's road lists its media. The prepared-input road built
    // its list ahead of this stage, in request order, and binds the prompt's
    // placeholders in that order: until that list follows the rendered
    // prompt, the stage keeps such a request to the roles and to the plan
    // that order is right for. Every other road lists its media as the
    // prompt holds them.
    let media_listing = if matches!(
        ctx.state.encode_outputs,
        Some(EncodeOutputs::PreparedInput(_))
    ) {
        utils::MediaListing::RequestOrder
    } else {
        utils::MediaListing::AsRendered
    };
    utils::validate_chat_template_content_parts(&body_ref, media_listing)
        .map_err(|e| error::bad_request("unsupported_content_part", e))?;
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

        // The plan of the request's media. A road that lists them as the
        // prompt holds them refuses, here, a media part in a message the
        // rendered prompt leaves out (the template takes that message as
        // text alone): as at the door above, before anything of the request
        // is counted, fetched or sent. The count of the declared tools tells
        // an empty list, which renders no tools message, from one that does.
        let plan = match media_listing {
            utils::MediaListing::AsRendered => multimodal::media_plan_chat_as_rendered(
                &request.messages,
                &request.other,
                &*tokenizer,
                body_ref.tools.as_deref().map(<[_]>::len),
            )
            .map_err(|e| error::bad_request("unsupported_content_part", e))?,
            utils::MediaListing::RequestOrder => {
                multimodal::media_plan_chat(&request.messages, &request.other)
            }
        };

        // The media-part order and, for a request with media, the plan and
        // the placeholder tokens, resolved from the registries as the
        // Messages stage resolves them (`multimodal::resolve_media`).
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

        // The model's provider profile, derived once for the request, before
        // the render that reads it (the thinking the prompt is rendered with);
        // the stages after this one read it from the state (the output
        // budget, the constraint's tool-call reading, the response spec).
        let provider = ProviderProfile::for_model(&request.model);
        ctx.state.provider = Some(provider);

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
                // Asked once at most, and only for a history that holds a
                // thought beside calls or a turn of several calls: the table
                // that reads the model is decided for it as
                // `reading::prepare` decides it below.
                &|| {
                    reading::call_turns(
                        &ctx.components,
                        ctx.state.parser,
                        &ctx.input.model_id,
                        &request.model,
                    )
                },
                // Asked only for a request that declares a tool with no
                // description: the same table, by the same rule.
                &|| {
                    reading::needs_tool_descriptions(
                        &ctx.components,
                        ctx.state.parser,
                        &ctx.input.model_id,
                        &request.model,
                    )
                },
                // Asked only for a reasoning effort outside `low`, `medium`
                // and `high`: the same table, by the same rule.
                &|| {
                    reading::clamps_effort(
                        &ctx.components,
                        ctx.state.parser,
                        &ctx.input.model_id,
                        &request.model,
                    )
                },
                // The same three for a render that takes the blocking pool,
                // which borrows nothing of this task: made from the bound on
                // alone, over handles of their own.
                || {
                    let (components, parser) = (Arc::clone(&ctx.components), ctx.state.parser);
                    let (model_id, asked) = (ctx.input.model_id.clone(), Arc::clone(request));
                    let call_turns = {
                        let (components, model_id, asked) = (
                            Arc::clone(&components),
                            model_id.clone(),
                            Arc::clone(&asked),
                        );
                        move || reading::call_turns(&components, parser, &model_id, &asked.model)
                    };
                    let needs_tool_descriptions = {
                        let (components, model_id, asked) = (
                            Arc::clone(&components),
                            model_id.clone(),
                            Arc::clone(&asked),
                        );
                        move || {
                            reading::needs_tool_descriptions(
                                &components,
                                parser,
                                &model_id,
                                &asked.model,
                            )
                        }
                    };
                    let clamps_effort = move || {
                        reading::clamps_effort(&components, parser, &model_id, &asked.model)
                    };
                    (call_turns, needs_tool_descriptions, clamps_effort)
                },
            )
            .await
            {
                Ok(msgs) => msgs,
                Err(e) => {
                    // Only a refusal typed as the request's own is the
                    // client's to fix: one WARN with the cause, the answer
                    // marked reported. Every other failure (a tokenizer with
                    // no chat template, a render the template did not refuse
                    // itself) keeps ERROR and stays unmarked; among them the
                    // failure that is the template's own whatever the request
                    // holds is answered in the server's class
                    // (`PromptError::answer`).
                    let refused = e.is_refusal();
                    if refused {
                        warn!(function = "ChatPreparationStage::execute", error = %e, "Failed to process chat messages");
                    } else {
                        error!(function = "ChatPreparationStage::execute", error = %e, "Failed to process chat messages");
                    }
                    let answer = e.answer();
                    return Err(if refused {
                        utils::reported(answer)
                    } else {
                        answer
                    });
                }
            };

        // Steps 2 and 3: the prompt tokenized the way its renderer said to,
        // the media anchors checked, the media processed or kept as
        // references (shared with the Messages stage).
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

        // Step 4: Build tool constraints if needed
        // The tool parser registry handles both structural tag (for native format
        // parsers like Mistral, KimiK2) and generic JSON schema fallback. When
        // the prompt ends inside the model's thinking block, a parser with a
        // reasoning prefix gets its tag wrapped so a forced call follows the
        // reasoning instead of preempting it. The constraint covers every tool
        // the choice lets the model call, dynamic tools declared on messages
        // included (see `ChatCompletionRequest::callable_tools`).
        let constraint_tools = request.callable_tools_for(provider);
        // All of it, and whether the decoder keeps the special tokens the
        // reader needs, is decided as for a Messages request
        // (`reading::prepare`). Only the chat stage chooses a parser:
        // transcription, which shares this preparation, takes the legacy
        // choice (the legacy parsers, or the table a model's cards mark).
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
            utils::chat_reasoning_starts_in_rendered_prefill_for(
                request,
                provider,
                processed_messages.generation_prompt,
                processed_messages.continued_final_message,
                tokenizer.as_ref(),
            ),
            &tokenizer,
            "ChatPreparationStage::execute",
        )?;
        ctx.state.parser_names = Some(parser_names);
        ctx.state.prompt_thought = Some(prompt_thought);
        ctx.state.reading = reading;

        let skip_special_tokens = skips_special_tokens(
            request,
            provider,
            json_schema_constraint,
            preserve_reasoning_special_tokens,
        );

        // Step 5: Create stop sequence decoder (build once, reuse in non-stream)
        let stop_decoder = utils::create_stop_decoder(
            &tokenizer,
            request.stop.as_ref(),
            request.stop_token_ids.as_ref(),
            skip_special_tokens,
            request.no_stop_trim,
            request.ignore_eos,
        );

        // Store the intermediate + decoder + derived skip_special_tokens on
        // ctx (PreparationOutput is consumed by request_building before
        // response_processing runs); hand the rest to the caller.
        ctx.state.multimodal_intermediate = multimodal_intermediate;
        ctx.state.multimodal_refs = multimodal_refs;
        ctx.state.response.stop_decoder = Some(stop_decoder);
        ctx.state.response.skip_special_tokens = Some(skip_special_tokens);

        Ok((token_ids, processed_messages, tool_call_constraint))
    }
}

/// Whether the engine drops its special tokens from the response. A reasoning
/// parser or a table whose markers are special tokens needs them kept, whatever
/// the request says; a JSON-schema constraint forces the call's JSON, so there
/// are no markers to keep and the request's own setting stands; a request that
/// offers tools the model may call (declared at the request level or on a
/// message, see `ChatCompletionRequest::declares_tools`, the calls not switched
/// off by `tool_choice: none`) keeps them for the tool parser's markers; any
/// other request keeps its own setting. `provider` is the model's profile as
/// preparation derived it once.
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

/// What the prepared set of the tools the template rendered keeps for its
/// forced calls (`kept`, `utils::prepared_tools`), for a constraint over
/// `callable`: handed where the constraint reads the very list the template
/// rendered (the same slice of the request, by address and length), and
/// nothing where the choice narrows the tools or a message declares more: the
/// tag is then of another list and is built for its request alone.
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
