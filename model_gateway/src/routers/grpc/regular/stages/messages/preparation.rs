use async_trait::async_trait;
use axum::response::Response;
use openai_protocol::{
    common::{ToolChoice, ToolChoiceValue},
    messages::CreateMessageRequest,
    profile::ProviderProfile,
};

use crate::routers::{
    common::snapshot::RoutingPool,
    grpc::{
        common::stages::PipelineStage,
        context::{PreparationOutput, RequestContext},
        regular::{
            stages::{
                reading,
                rendered_prompt::{prepare_rendered_prompt, RenderedPrompt},
            },
            symphony,
        },
        spec::MessagesResponseSpec,
        utils::{self, message_utils},
    },
};

pub(crate) struct MessagePreparationStage {
    wire_pools: &'static [RoutingPool],
}

impl MessagePreparationStage {
    pub(crate) fn new(wire_pools: &'static [RoutingPool]) -> Self {
        Self { wire_pools }
    }
}

#[async_trait]
impl PipelineStage for MessagePreparationStage {
    async fn execute(&self, ctx: &mut RequestContext) -> Result<(), Response> {
        let request = ctx.messages_request_arc();
        self.prepare_messages(ctx, &request).await?;
        Ok(())
    }

    fn name(&self) -> &'static str {
        "MessagePreparation"
    }
}

impl MessagePreparationStage {
    async fn prepare_messages(
        &self,
        ctx: &mut RequestContext,
        request: &CreateMessageRequest,
    ) -> Result<(), Response> {
        let tokenizer = utils::resolve_tokenizer(ctx, "MessagePreparationStage::prepare_messages")
            .map_err(|e| *e)?;

        // Derived once, before the tool listing and the render (its thinking) read it.
        let provider = ProviderProfile::for_model(&request.model);
        ctx.state.provider = Some(provider);

        // count_tokens shares the narrowed chat tools so both render the same prompt; the parsers
        // read all tools from the spec.
        let mut spec = Box::new(MessagesResponseSpec::with_tools(
            request,
            ctx.state.messages_tools.clone(),
        ));
        let filtered_tools =
            message_utils::template_tools(&spec.chat_tools, request.tool_choice.as_ref());
        let chat_tool_choice = request.tool_choice.as_ref().map(ToolChoice::from);
        let listed_tools =
            message_utils::listed_tools(&filtered_tools, chat_tool_choice.as_ref(), provider);
        let tools_for_template = (!listed_tools.is_empty()).then_some(&*listed_tools);

        let model_id = ctx.input.model_id.as_str();
        let media = message_utils::resolve_messages_media(
            &ctx.components,
            model_id,
            &*tokenizer,
            &request.messages,
            true,
            tools_for_template.is_some(),
        )
        .await?;
        let media_order = media.media_order;

        let (mut processed_messages, prompt_encoding, forced_calls) =
            match message_utils::process_messages_with_kept_calls(
                request,
                &*tokenizer,
                tools_for_template,
                media.placeholders(),
                media_order,
                provider,
                &|| reading::call_turns(&ctx.components, &ctx.input.model_id, &request.model),
                &|| {
                    reading::needs_tool_descriptions(
                        &ctx.components,
                        &ctx.input.model_id,
                        &request.model,
                    )
                },
            ) {
                Ok(msgs) => msgs,
                Err(e) => {
                    // Only a refusal typed as the request's own gets WARN and the mark; other
                    // failures keep ERROR and stay unmarked.
                    let refused = e.is_refusal();
                    e.log(
                        "MessagePreparationStage::execute",
                        "Failed to process messages",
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
            self.wire_pools,
            "MessagePreparationStage::execute",
        )
        .await?;

        // The table's refusal waits for request building, which decides on the selected worker.
        let switch = utils::messages_reasoning_starts_in_prefill_for(
            request,
            provider,
            processed_messages.generation_prompt,
            processed_messages.continued_final_message,
            tokenizer.as_ref(),
        );
        // A continuation or a closed assistant turn can start outside reasoning
        // even when the renderer enables it. Keep the explicit zero-count detail
        // and use the fresh-generation mode for those turns too.
        spec.thinking_requested |= if processed_messages.generation_prompt
            && !processed_messages.continued_final_message
        {
            switch
        } else {
            utils::messages_reasoning_starts_in_prefill_for(
                request,
                provider,
                true,
                false,
                tokenizer.as_ref(),
            )
        };
        let reading::Prepared {
            constraint: tool_call_constraint,
            json_schema: json_schema_constraint,
            keeps_special_tokens: preserve_reasoning_special_tokens,
            names: parser_names,
            prompt_thought,
            reading,
        } = reading::prepare(
            ctx,
            symphony::Asks::Messages {
                request,
                continues: request.continues_final_assistant(),
                has_tools: spec.has_tools,
            },
            &filtered_tools,
            forced_calls.as_deref(),
            &processed_messages.text,
            switch,
            &tokenizer,
            "MessagePreparationStage::execute",
        )?;
        // Typed reasoning parsers need control tokens kept; json_schema has no trigger tokens;
        // structural_tag or auto needs trigger tokens.
        let skip_special_tokens = if preserve_reasoning_special_tokens {
            false
        } else if json_schema_constraint {
            true
        } else {
            filtered_tools.is_empty()
                || matches!(
                    chat_tool_choice,
                    Some(ToolChoice::Value(ToolChoiceValue::None))
                )
        };

        let stop_decoder = utils::create_stop_decoder(
            &tokenizer,
            spec.stop_sequences.as_ref(),
            None, // no stop_token_ids in Messages API
            skip_special_tokens,
            false, // no_stop_trim default
            false, // ignore_eos — not available in Messages API
        );
        ctx.state.response.stop_rest = symphony::StopRest::prepare(
            reading.as_ref(),
            prompt_thought,
            || {
                utils::messages_user_thinking_for(request, provider, tokenizer.as_ref())
                    == Some(false)
            },
            request.is_stream(),
            ctx.state
                .replay_turn
                .as_deref()
                .unwrap_or(&processed_messages.text),
            !matches!(tool_call_constraint, Ok(symphony::Prepared::None)),
            &stop_decoder,
        );
        ctx.state.parser_names = Some(parser_names);
        ctx.state.prompt_thought = Some(prompt_thought);
        ctx.state.reading = reading;

        ctx.state.multimodal_intermediate = multimodal_intermediate;
        ctx.state.multimodal_refs = multimodal_refs;
        ctx.state.preparation = Some(PreparationOutput::Messages {
            token_ids,
            processed_messages,
            tool_constraints: tool_call_constraint,
            spec,
        });

        ctx.state.response.stop_decoder = Some(stop_decoder);
        ctx.state.response.skip_special_tokens = Some(skip_special_tokens);

        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/messages/preparation/tests.rs"]
mod tests;
