//! Build the backend generate request and its retry stamp after the worker
//! is selected. Chat and Messages share the request ID, sampling defaults,
//! stop tokens and PD handoff. Dynamic constraint stamps regenerate a table's
//! tag for the retry worker's grammar start and vocabulary.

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

/// What a stage hands [`build`] beside the request its client builds from.
pub(crate) struct Inputs<'a> {
    /// The stage's name on the log lines and the errors of the sequence.
    pub function: &'static str,
    /// The prefix of a request id minted for the attempt
    /// (`helpers::IdStamp::Minted`).
    pub id_prefix: &'static str,
    /// The model the tool parser that shapes the constraint is resolved for.
    pub model: &'a str,
    /// The rendered prompt; it rides on the wire only when the request
    /// carries media (`helpers::wire_prompt_text`).
    pub processed_text: String,
    /// A chat request's `return_prompt_text`: a request that sends no media
    /// keeps the rendered prompt for its answer
    /// (`ResponseState::prompt_text`).
    pub return_prompt_text: bool,
    pub token_ids: Vec<u32>,
    /// The constraint as the request carries it, before the worker's shaping.
    pub tool_constraints: Option<(String, String)>,
    /// Which of the body's own format fields the constraint answers (a
    /// table's tag for a JSON `response_format`; the whole turn's grammar for
    /// the `regex` and the `ebnf` too): the client's builders read them as
    /// absent, so the engine's request carries the constraint alone.
    pub format_set_aside: FormatSetAside,
    /// What derives the table's tag for a worker's start, where the table
    /// shapes it by the start (`regular::symphony::constraint::WorkerConstraint::table_tag`).
    pub table_tag: Option<Arc<dyn TagForStart>>,
    /// The constraint was shaped for an engine that starts the grammar at the
    /// first generated token.
    pub first_token_tag: bool,
    /// The rendered prompt leaves the model inside its thought.
    pub require_reasoning: bool,
    /// The request's media, assembled for the engine.
    pub multimodal_data: Option<MultimodalData>,
    /// Which sampling knobs the client left unset, for the worker's defaults.
    pub sampling_mask: Option<SamplingDefaultsMask>,
    /// The mode's plan settings: the plan the request becomes, the PD metadata.
    pub settings: PlanSettings,
}

/// Build the backend `GenerateRequest` from `inputs` through `build_request`,
/// the client's builder for the stage's request type (its arguments: the
/// builder client, the request id, the prompt text for the wire, the token
/// ids and the build options), and return the plan and the attempt stamp.
/// The errors are the stage's: a missing client selection, a constraint the
/// worker's shaping refuses, a request the builder refuses, and what
/// `helpers::finish_generate_request` refuses.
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

    // The ids are the prompt; the text rides along only when the request
    // carries media (see `helpers::wire_prompt_text`).
    // Prepared input owns the references after ingress removes them from the
    // legacy media builder. P still needs the rendered text to expand anchors.
    let carries_media = multimodal_data.is_some()
        || ctx.state.multimodal_refs.is_some()
        || matches!(
            ctx.state.encode_outputs.as_ref(),
            Some(EncodeOutputs::PreparedInput(_))
        );
    // A request that asked for its rendered prompt and sends no media keeps
    // the text the wire lets go: it moves to the response state, for the
    // answer.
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

/// The body's own `response_format` as the builder read it: a chat body's,
/// unless the constraint set it aside (`FormatSetAside::response_format`).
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
