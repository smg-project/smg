//! Build the backend generate request and its retry stamp after the worker is selected.

use std::sync::Arc;

use axum::response::Response;
use llm_tokenizer::chat_template::ThinkingKeyName;
use openai_protocol::{common::ResponseFormat, profile::ProviderProfile};
use smg_grpc_client::FormatSetAside;
use tracing::error;

use crate::routers::{
    error,
    grpc::{
        backend_client::BackendClient,
        client::GenerateRequestBuildOptions,
        common::stages::helpers::{self, SamplingDefaultsMask, TagForStart},
        context::{
            stage_output, AttemptStamp, ClientSelection, EncodeOutputs, ExecutionPlan,
            PlanSettings, RequestContext, RequestType,
        },
        proto_wrapper::{MultimodalData, ProtoGenerateRequest},
    },
};

pub(crate) struct Inputs<'a> {
    pub function: &'static str,
    pub id_prefix: &'static str,
    pub model: &'a str,
    pub processed_text: String,
    pub return_prompt_text: bool,
    pub token_ids: Vec<u32>,
    pub tool_constraints: Option<(String, String)>,
    /// The client's builders read these format fields as absent, so the engine's request carries
    /// the constraint alone.
    pub format_set_aside: FormatSetAside,
    pub table_tag: Option<Arc<dyn TagForStart>>,
    pub first_token_tag: bool,
    pub require_reasoning: bool,
    pub multimodal_data: Option<MultimodalData>,
    pub sampling_mask: Option<SamplingDefaultsMask>,
    pub settings: PlanSettings,
}

pub(crate) fn build(
    ctx: &mut RequestContext,
    inputs: Inputs<'_>,
    build_request: impl FnOnce(
        &BackendClient,
        String,
        String,
        Vec<u32>,
        GenerateRequestBuildOptions,
    ) -> Result<ProtoGenerateRequest, String>,
) -> Result<(ExecutionPlan, AttemptStamp), Response> {
    let Inputs {
        function,
        id_prefix,
        model,
        mut processed_text,
        return_prompt_text,
        token_ids,
        tool_constraints,
        format_set_aside,
        table_tag,
        first_token_tag,
        require_reasoning,
        multimodal_data,
        sampling_mask,
        settings,
    } = inputs;
    let clients = stage_output(ctx.state.clients.as_ref(), function)?;

    let builder_client = clients.builder();
    let disaggregated = matches!(clients, ClientSelection::Disaggregated { .. });
    let (request_id, id_stamp) = helpers::resolve_request_id_stamp(
        &ctx.input.request_type,
        ctx.input.tenant_request_meta.as_ref(),
        id_prefix,
        disaggregated,
    );

    // Only a fixed structural tag needs a copy for retries. A table derives its
    // tag again for the selected worker, and a JSON schema needs no stamp.
    let unshaped_tool_constraints = tool_constraints
        .as_ref()
        .filter(|(kind, _)| table_tag.is_none() && kind == "structural_tag")
        .cloned();

    // Prepared input owns the references after ingress removes them from the legacy media builder.
    // P still needs the rendered text to expand anchors.
    let carries_media = multimodal_data.is_some()
        || ctx.state.multimodal_refs.is_some()
        || matches!(
            ctx.state.encode_outputs.as_ref(),
            Some(EncodeOutputs::PreparedInput(_))
        );
    if return_prompt_text && !carries_media {
        ctx.state.response.prompt_text = Some(std::mem::take(&mut processed_text));
    }
    let mut proto_request = build_request(
        builder_client,
        request_id,
        helpers::wire_prompt_text(processed_text, carries_media),
        token_ids,
        GenerateRequestBuildOptions {
            multimodal_inputs: multimodal_data,
            tool_constraints,
            format_set_aside,
            require_reasoning,
            first_token_grammar: first_token_tag,
        },
    )
    .map_err(|e| {
        error!(function = function, error = %e, "Failed to build generate request");
        error::bad_request(
            "invalid_request_parameters",
            format!("Invalid request parameters: {e}"),
        )
    })?;

    if let ProtoGenerateRequest::Vllm(request) = &mut proto_request {
        let provider = ctx
            .state
            .provider
            .unwrap_or_else(|| ProviderProfile::for_model(model));
        let tokenizer = ctx.state.tokenizer.as_ref();
        let key = tokenizer.and_then(|t| t.thinking_key_name());
        let off = tokenizer.and_then(|t| t.thinking_mode_off());
        request.chat_template_kwargs_json =
            thinking_mode_kwargs(&ctx.input.request_type, provider, key, off);
    }

    let sampling_baseline = helpers::apply_sampling_defaults(
        &mut proto_request,
        sampling_mask,
        ctx.state.workers.as_ref(),
    );

    helpers::finish_generate_request(
        ctx,
        &mut proto_request,
        settings.inject_pd_metadata,
        function,
    )?;

    let tool_constraint = match table_tag {
        Some(table_tag) => helpers::ToolConstraintStamp::capture_table(
            table_tag,
            require_reasoning,
            &proto_request,
        ),
        None => helpers::ToolConstraintStamp::capture(
            unshaped_tool_constraints,
            first_token_tag,
            require_reasoning,
            &proto_request,
            own_format(&ctx.input.request_type, format_set_aside),
        ),
    };
    Ok((
        ExecutionPlan::generate(settings.plan_kind, proto_request),
        AttemptStamp {
            id: id_stamp,
            sampling_mask,
            sampling_baseline,
            inject_pd_metadata: settings.inject_pd_metadata,
            tool_constraint,
        },
    ))
}

fn own_format(request: &RequestType, set_aside: FormatSetAside) -> Option<&ResponseFormat> {
    match request {
        RequestType::Chat(chat) if !set_aside.response_format => chat.response_format.as_ref(),
        _ => None,
    }
}

/// Match the template's tri-state switch, including explicit kwargs precedence.
/// A missing mode stays absent so the engine retains its adaptive default.
/// Thinking off is the template's own off word where it has one (`off`,
/// Kanana 2's `no_think`), the word its prompt was rendered with.
fn thinking_mode_kwargs(
    request: &RequestType,
    provider: ProviderProfile,
    key: Option<ThinkingKeyName>,
    off: Option<&str>,
) -> Option<String> {
    if key != Some(ThinkingKeyName::ThinkingMode) {
        return None;
    }
    let thinking = match request {
        RequestType::Chat(request) => {
            if let Some(mode) = request
                .chat_template_kwargs
                .as_ref()
                .and_then(|k| k.get("thinking_mode"))
            {
                return Some(serde_json::json!({"thinking_mode": mode}).to_string());
            }
            request.template_thinking_for(provider)
        }
        RequestType::Messages(request) => request.template_thinking_for(provider),
        _ => None,
    }?;
    Some(
        serde_json::json!({"thinking_mode": if thinking { "enabled" } else { off.unwrap_or("disabled") }})
            .to_string(),
    )
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/stages/backed_plan/tests.rs"]
mod tests;
