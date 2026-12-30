use std::sync::Arc;

use axum::response::Response;
use openai_protocol::profile::ProviderProfile;
use smg_grpc_client::FormatSetAside;
use smg_worker::identity::basic::RuntimeType;

use crate::routers::{
    error,
    grpc::{
        common::stages::helpers::{self, TagForStart},
        context::{
            stage_output, AttemptStamp, BuildOutput, ExecutionPlan, PlanSettings,
            PreparationOutput, RequestContext,
        },
        regular::{
            stages::{backed_plan, reading},
            symphony,
        },
        spec::{ChatResponseSpec, ResponseSpec},
        utils,
    },
};

pub(crate) struct ChatRequestBuildingStage {
    settings: PlanSettings,
}

impl ChatRequestBuildingStage {
    pub fn new(settings: PlanSettings) -> Self {
        Self { settings }
    }
}

fn reasoning_decision(
    ctx: &RequestContext,
    chat_request: &openai_protocol::chat::ChatCompletionRequest,
    provider: ProviderProfile,
    processed_text: &str,
    generation_prompt: bool,
    continued_final_message: bool,
) -> (bool, bool) {
    reading::reasoning_decision(ctx, &chat_request.model, processed_text, |tokenizer| {
        utils::chat_reasoning_starts_in_rendered_prefill_for(
            chat_request,
            provider,
            generation_prompt,
            continued_final_message,
            tokenizer,
        )
    })
}

#[expect(clippy::too_many_arguments)]
pub(crate) async fn build_chat_backed_plan(
    ctx: &mut RequestContext,
    chat_request: &openai_protocol::chat::ChatCompletionRequest,
    provider: ProviderProfile,
    processed_text: String,
    generation_prompt: bool,
    continued_final_message: bool,
    token_ids: Vec<u32>,
    tool_constraints: Option<(String, String)>,
    format_set_aside: FormatSetAside,
    table_tag: Option<Arc<dyn TagForStart>>,
    first_token_tag: bool,
    engine_stop_ids: Vec<u32>,
    id_prefix: &'static str,
    settings: PlanSettings,
) -> Result<(ExecutionPlan, AttemptStamp), Response> {
    let multimodal_data = helpers::assemble_prompt_media(ctx, "build_chat_backed_plan").await?;

    let (require_reasoning, _) = reasoning_decision(
        ctx,
        chat_request,
        provider,
        &processed_text,
        generation_prompt,
        continued_final_message,
    );
    let thinking_disabled = !require_reasoning
        && generation_prompt
        && !continued_final_message
        && ctx
            .state
            .routing_snapshot
            .as_ref()
            .is_some_and(|snapshot| snapshot.needs_thinking_budget)
        && ctx
            .state
            .clients
            .as_ref()
            .is_some_and(|clients| clients.builder().runtime_type() == RuntimeType::Sglang)
        && ctx.state.tokenizer.as_deref().is_some_and(|tokenizer| {
            utils::chat_budget_has_disabled_thinking(
                chat_request,
                provider,
                tokenizer,
                &processed_text,
                || ctx.state.reading.as_ref().map(|read| Arc::clone(&read.0)),
                |without_header| {
                    let (placeholders, order) = ctx.state.chat_budget_media.as_deref().map_or(
                        (None, llm_multimodal::MediaPartOrder::MediaFirst),
                        |(order, placeholders)| (placeholders.as_ref(), *order),
                    );
                    utils::process_chat_messages_with_kept_calls(
                        &utils::request_as_rendered_for(without_header, provider),
                        tokenizer,
                        placeholders,
                        order,
                        provider,
                        &|| {
                            reading::call_turns(
                                &ctx.components,
                                &ctx.input.model_id,
                                &chat_request.model,
                            )
                        },
                        &|| {
                            reading::needs_tool_descriptions(
                                &ctx.components,
                                &ctx.input.model_id,
                                &chat_request.model,
                            )
                        },
                        &|| {
                            reading::clamps_effort(
                                &ctx.components,
                                &ctx.input.model_id,
                                &chat_request.model,
                            )
                        },
                    )
                    .ok()
                    .map(|(history, _, _)| history)
                },
            )
        });

    backed_plan::build(
        ctx,
        backed_plan::Inputs {
            function: "build_chat_backed_plan",
            id_prefix,
            model: &chat_request.model,
            processed_text,
            return_prompt_text: chat_request.return_prompt_text,
            token_ids,
            tool_constraints,
            format_set_aside,
            table_tag,
            first_token_tag,
            require_reasoning,
            multimodal_data,
            sampling_mask: Some(helpers::SamplingDefaultsMask::from_chat_request(
                chat_request,
            )),
            settings,
        },
        |client, request_id, processed_text, token_ids, mut options| {
            options.thinking_disabled = thinking_disabled;
            let mut request = client.build_chat_request(
                request_id,
                chat_request,
                processed_text,
                token_ids,
                options,
            )?;
            request.extend_stop_token_ids(&engine_stop_ids);
            Ok(request)
        },
    )
}

impl ChatRequestBuildingStage {
    pub(crate) async fn build_plan(
        &self,
        ctx: &mut RequestContext,
    ) -> Result<BuildOutput, Response> {
        // Take preparation state (last consumer — worker_selection already ran)
        let prep = stage_output(
            ctx.state.preparation.take(),
            "ChatRequestBuildingStage::build",
        )?;

        let chat_request = ctx.chat_request_arc();

        let PreparationOutput::Chat {
            token_ids,
            processed_messages,
            tool_constraints,
        } = prep
        else {
            debug_assert!(false, "pipeline guarantees Chat variant");
            return Err(error::internal_error(
                "wrong_preparation_type",
                "Expected Chat preparation output",
            ));
        };

        let unbilled_prompt_tokens = processed_messages.unbilled_prompt_tokens;
        // Read before the plan's assembly takes the intermediate.
        let image_tokens = ctx
            .state
            .multimodal_intermediate
            .as_ref()
            .and_then(|intermediate| intermediate.image_prompt_tokens());
        let provider = ctx
            .state
            .provider
            .unwrap_or_else(|| ProviderProfile::for_model(&chat_request.model));
        let reading::Decided {
            table_tag,
            tool_constraints,
            whole_turn,
            first_token,
            assignment,
            marked_by_the_model,
        } = reading::decide(
            ctx,
            symphony::Asks::Chat(&chat_request),
            &chat_request.effective_tool_list_for(provider),
            &processed_messages.text,
            tool_constraints,
            |ctx| {
                let (reasoning_open, thought_closed) = reasoning_decision(
                    ctx,
                    &chat_request,
                    provider,
                    &processed_messages.text,
                    processed_messages.generation_prompt,
                    processed_messages.continued_final_message,
                );
                reading::Auto {
                    request: symphony::AutoRequest::Chat(Arc::clone(&chat_request), provider),
                    reasoning_open,
                    thought_closed,
                }
            },
        )?;
        let format_set_aside = set_aside_for(
            chat_request.response_format.is_some(),
            tool_constraints.as_ref(),
            whole_turn,
        );
        let generation_prompt = processed_messages.generation_prompt;
        let continued_final_message = processed_messages.continued_final_message;
        let engine_stop_ids = helpers::table_stop_ids(
            ctx,
            assignment.format.engine_stops(),
            marked_by_the_model,
            chat_request.ignore_eos,
        );
        let (plan, stamp) = build_chat_backed_plan(
            ctx,
            &chat_request,
            provider,
            processed_messages.text,
            generation_prompt,
            continued_final_message,
            token_ids,
            tool_constraints,
            format_set_aside,
            table_tag,
            first_token,
            engine_stop_ids.clone(),
            "chatcmpl-",
            self.settings,
        )
        .await?;

        // Only client-facing usage drops the unbilled prompt tokens.
        let mut spec = ChatResponseSpec::for_dispatch(
            chat_request.as_ref(),
            provider,
            assignment,
            ctx.state.alias_wire,
        );
        spec.from_responses = ctx.input.message_index_map.is_some();
        spec.unbilled_prompt_tokens = unbilled_prompt_tokens;
        spec.image_tokens = image_tokens;
        spec.stop_rest.clone_from(&ctx.state.response.stop_rest);
        spec.engine_stop_ids = engine_stop_ids;

        Ok(BuildOutput {
            plan,
            spec: ResponseSpec::Chat(Box::new(spec)),
            stamp,
        })
    }

    #[cfg(test)]
    pub(crate) fn signature(&self) -> String {
        format!("ChatRequestBuildingStage({})", self.settings.signature())
    }
}

/// The fields set aside read as absent to the builders, so the engine's request carries no two
/// competing constraints.
fn set_aside_for(
    names_a_format: bool,
    tool_constraints: Option<&(String, String)>,
    whole_turn: bool,
) -> FormatSetAside {
    let answered =
        names_a_format && tool_constraints.is_some_and(|(kind, _)| kind == "structural_tag");
    FormatSetAside {
        response_format: answered || whole_turn,
        grammar: whole_turn,
    }
}

#[cfg(test)]
#[path = "../../../../../../tests/unit/routers/grpc/regular/stages/chat/request_building/tests.rs"]
mod tests;
