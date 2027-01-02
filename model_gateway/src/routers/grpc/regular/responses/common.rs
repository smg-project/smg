use axum::{http, response::Response};
use openai_protocol::{
    chat::{ChatCompletionRequest, ChatCompletionResponse},
    common::{Tool, ToolChoice, ToolChoiceValue, ToolReference, Usage},
    profile::ProviderProfile,
    responses::{
        self, ResponseInput, ResponseInputOutputItem, ResponseOutputItem, ResponseReasoningContent,
        ResponseUsage, ResponsesRequest,
    },
};
use serde_json::{json, Value};
use smg_mcp::{McpServerBinding, McpToolSession, ToolExecutionOutput};
use tracing::{trace, warn};

use super::conversions;
pub(super) use crate::routers::grpc::common::responses::utils::McpToolCallLimit;
use crate::{
    middleware::TenantRequestMeta,
    observability::metrics::{metrics_labels, Metrics},
    routers::{
        common::{
            mcp_utils::{is_gateway_managed, prepare_hosted_dispatch_args},
            openai_bridge::{self, ResponseFormat},
        },
        error,
        grpc::{
            common::responses::{
                ensure_mcp_connection,
                history::current_input_items,
                load_history_mapped,
                streaming::OutputItemKind,
                tool_call_limit,
                utils::{
                    add_model_call_usage, is_valid_json, resolve_function_identity,
                    tool_call_overflow,
                },
                LoadedHistory, ResponsesContext,
            },
            context::SharedComponents,
            regular::stages::reading,
            utils,
        },
        inference_pool::scope_of_meta,
    },
};

#[derive(Default)]
pub(super) struct ToolLoopState {
    pub iteration: usize,
    pub total_calls: usize,
    pub usage: Option<ResponseUsage>,
    pub calls_to_carry: Vec<ResponseInputOutputItem>,
    pub mcp_call_items: Vec<ResponseOutputItem>,
    /// If a batch exceeds the remaining `max_tool_calls` budget and the loop continues,
    /// the next answer ends it. Hide any server calls on that turn and never run them.
    pub final_turn: bool,
    turn_thought: Option<String>,
    thought_key: Option<Option<&'static str>>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ResponsesProfile {
    pub provider: ProviderProfile,
    pub prompt_effort: Option<&'static str>,
    pub developer_as_user: bool,
}

pub(super) struct ResponsesCallContext {
    pub headers: Option<http::HeaderMap>,
    /// The admitted canonical model id, also the bounded label for late turn errors.
    pub model_id: String,
    /// The provider profile the route selected when it resolved `model_id`.
    pub profile: ResponsesProfile,
    pub response_id: Option<String>,
    pub tenant_request_meta: TenantRequestMeta,
}

impl ResponsesCallContext {
    fn check_pool(&self, ctx: &ResponsesContext) -> Result<(), Response> {
        ctx.pipeline
            .check_inference_pool_scope(Some(&self.tenant_request_meta), &self.model_id)
    }

    pub(super) async fn load_and_connect(
        &self,
        ctx: &ResponsesContext,
        request: &ResponsesRequest,
        tenant: Option<&str>,
    ) -> Result<(LoadedHistory, Option<Vec<McpServerBinding>>), Response> {
        let loaded = match load_history_mapped(ctx.history_stores(), request, tenant).await {
            Ok(loaded) => loaded,
            Err(response) => {
                if response.status() == http::StatusCode::BAD_REQUEST {
                    self.check_pool(ctx)?;
                }
                return Err(response);
            }
        };
        // History and inline tool declarations can both add MCP servers. Check the same
        // tools we are about to bind, before a connection or the first tool turn.
        let tools = loaded.request.tools.as_deref();
        if scope_of_meta(Some(&self.tenant_request_meta)).is_some()
            && tools
                .unwrap_or_default()
                .iter()
                .any(|tool| is_gateway_managed(&ctx.mcp_orchestrator, tool))
        {
            self.check_pool(ctx)?;
        }
        let (uses_mcp, servers) =
            ensure_mcp_connection(&ctx.mcp_orchestrator, &ctx.mcp_format_registry, tools).await?;
        Ok((loaded, uses_mcp.then_some(servers)))
    }

    pub(super) fn to_chat(
        &self,
        ctx: &ResponsesContext,
        loaded: &LoadedHistory,
    ) -> Result<(ChatCompletionRequest, Vec<Option<usize>>), Response> {
        match conversions::responses_to_chat_mapped(
            &loaded.request,
            &loaded.input_item_indices,
            self.profile,
        ) {
            Ok(converted) => Ok(converted),
            Err(e) => {
                // Only a failed conversion needs a substitute for worker selection.
                self.check_pool(ctx)?;
                warn!(
                    function = "to_chat",
                    error = %e,
                    "Failed to convert ResponsesRequest to ChatCompletionRequest"
                );
                Err(utils::reported(error::bad_request(e.code(), e.to_string())))
            }
        }
    }
}

impl ToolLoopState {
    /// Usage is per model request; missing reports must not erase prior totals.
    pub fn record_usage(&mut self, usage: Option<&Usage>) {
        add_model_call_usage(&mut self.usage, usage);
    }

    /// Keep a thought for the turn's first [`Self::record_call`] only if the model has a
    /// `Format::thought_key_beside_calls` key.
    pub fn keep_turn_thought(
        &mut self,
        thought: Option<impl AsRef<str> + Into<String>>,
        key: impl FnOnce() -> Option<&'static str>,
    ) {
        self.turn_thought = thought
            .filter(|thought| !thought.as_ref().is_empty())
            .filter(|_| self.thought_key.get_or_insert_with(key).is_some())
            .map(Into::into);
    }

    /// Records an executed call and its output item, after any kept thought; `tools` gives the
    /// call's namespace.
    pub fn record_call(
        &mut self,
        tools: Option<&[responses::ResponseTool]>,
        call_id: String,
        tool_name: String,
        args_json_str: String,
        output_str: String,
        output_item: ResponseOutputItem,
    ) {
        // A retained thought must precede the first call so chat conversion joins both in one
        // assistant turn.
        if let Some(thought) = self.turn_thought.take() {
            self.calls_to_carry
                .push(ResponseInputOutputItem::new_reasoning(
                    OutputItemKind::Reasoning.new_id(),
                    Vec::new(),
                    vec![ResponseReasoningContent::ReasoningText { text: thought }],
                    None,
                ));
        }

        let id = call_id.clone();
        let (name, namespace) = resolve_function_identity(tools, &tool_name);
        self.calls_to_carry
            .push(ResponseInputOutputItem::FunctionToolCall {
                id: Some(id),
                call_id,
                caller: None,
                name,
                namespace,
                arguments: args_json_str,
                output: Some(output_str),
                status: Some("completed".to_string()),
            });

        self.mcp_call_items.push(output_item);
    }
}

/// Exclude server tools from the prompt on the final turn but parse against the full list; later
/// turns use `auto` to avoid loops.
pub(super) fn prepare_tool_choice(
    chat_request: &mut ChatCompletionRequest,
    state: &ToolLoopState,
    is_server_tool: impl Fn(&str) -> bool,
) {
    chat_request.tool_choice = if state.final_turn {
        Some(ToolChoice::AllowedTools {
            tool_type: "allowed_tools".to_string(),
            mode: "auto".to_string(),
            tools: chat_request
                .tools
                .as_deref()
                .unwrap_or_default()
                .iter()
                .filter(|tool| !is_server_tool(&tool.function.name))
                .map(|tool| ToolReference::Function {
                    name: tool.function.name.clone(),
                })
                .collect(),
        })
    } else if state.iteration == 0 {
        chat_request
            .tool_choice
            .take()
            .or(Some(ToolChoice::Value(ToolChoiceValue::Auto)))
    } else {
        Some(ToolChoice::Value(ToolChoiceValue::Auto))
    };
}

#[derive(Debug, Clone)]
pub(super) struct ExtractedToolCall {
    pub call_id: String,
    pub name: String,
    pub arguments: String,
}

impl ExtractedToolCall {
    fn new(call_id: String, name: String, arguments: Option<String>) -> Self {
        Self {
            call_id,
            name,
            arguments: arguments.unwrap_or_else(|| "{}".to_string()),
        }
    }
}

pub(super) fn partition_tool_calls(
    tool_calls: Vec<ExtractedToolCall>,
    session: &McpToolSession,
    state: &ToolLoopState,
    max_tool_calls: Option<usize>,
    streaming: bool,
) -> (
    Vec<ExtractedToolCall>,
    Vec<ExtractedToolCall>,
    Option<McpToolCallLimit>,
) {
    trace!(
        streaming,
        "Tool loop iteration {}: found {} tool call(s)",
        state.iteration,
        tool_calls.len()
    );

    let (mut mcp_tool_calls, function_tool_calls): (Vec<ExtractedToolCall>, Vec<_>) = tool_calls
        .into_iter()
        .partition(|tc| session.has_exposed_tool(tc.name.as_str()));

    trace!(
        streaming,
        "Separated tool calls: {} MCP, {} function",
        mcp_tool_calls.len(),
        function_tool_calls.len()
    );

    let tool_call_limit =
        apply_mcp_tool_call_limit(&mut mcp_tool_calls, state.total_calls, max_tool_calls);
    (mcp_tool_calls, function_tool_calls, tool_call_limit)
}

/// The user cap allows normal completion and wins ties; overflow of the internal safety cap fails
/// the response.
fn apply_mcp_tool_call_limit(
    calls: &mut Vec<ExtractedToolCall>,
    total_calls: usize,
    max_tool_calls: Option<usize>,
) -> Option<McpToolCallLimit> {
    let (limit, remaining) = tool_call_overflow(max_tool_calls, total_calls, calls.len())?;
    if limit == McpToolCallLimit::Safety {
        warn!(
            total_calls,
            batch_size = calls.len(),
            effective_limit = tool_call_limit(max_tool_calls),
            "Internal MCP tool call safety limit reached"
        );
    }
    calls.truncate(remaining);
    Some(limit)
}

/// Invalid JSON can signal a truncated or malformed call; do not dispatch it.
pub(super) fn has_unfinished_mcp_call(
    calls: &[ExtractedToolCall],
    session: &McpToolSession<'_>,
) -> bool {
    calls
        .iter()
        .any(|call| session.has_exposed_tool(&call.name) && !is_valid_json(&call.arguments))
}

pub(super) fn extract_all_tool_calls_from_chat(
    response: &ChatCompletionResponse,
) -> Vec<ExtractedToolCall> {
    let Some(choice) = response.choices.first() else {
        return Vec::new();
    };
    let message = &choice.message;

    if let Some(tool_calls) = &message.tool_calls {
        tool_calls
            .iter()
            .map(|tool_call| {
                ExtractedToolCall::new(
                    tool_call.id.clone(),
                    tool_call.function.name.clone(),
                    tool_call.function.arguments.clone(),
                )
            })
            .collect()
    } else {
        Vec::new()
    }
}

pub(super) fn take_all_tool_calls_from_chat(
    response: ChatCompletionResponse,
) -> Vec<ExtractedToolCall> {
    response
        .choices
        .into_iter()
        .next()
        .and_then(|choice| choice.message.tool_calls)
        .unwrap_or_default()
        .into_iter()
        .map(|tool_call| {
            ExtractedToolCall::new(
                tool_call.id,
                tool_call.function.name,
                tool_call.function.arguments,
            )
        })
        .collect()
}

/// Hosted tool overrides need an object; start with `{}` for non-objects or invalid JSON.
pub(super) fn dispatch_arguments(
    response_format: ResponseFormat,
    request: &ResponsesRequest,
    arguments: &str,
) -> Value {
    let mut arguments = match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => Value::Object(map),
        _ => json!({}),
    };
    prepare_hosted_dispatch_args(
        &mut arguments,
        response_format,
        request.tools.as_deref().unwrap_or(&[]),
        request.user.as_deref(),
    );
    arguments
}

pub(super) fn record_mcp_call(
    state: &mut ToolLoopState,
    request: &ResponsesRequest,
    output: ToolExecutionOutput,
    output_str: String,
    output_item: ResponseOutputItem,
) {
    let success = !output.is_error;
    let model = request.model.as_str();
    Metrics::record_mcp_tool_duration(model, &output.tool_name, output.duration);
    Metrics::record_mcp_tool_call(
        model,
        &output.tool_name,
        if success {
            metrics_labels::RESULT_SUCCESS
        } else {
            metrics_labels::RESULT_ERROR
        },
    );
    state.record_call(
        request.tools.as_deref(),
        output.call_id,
        output.tool_name,
        output.arguments_str,
        output_str,
        output_item,
    );
}

pub(super) fn thought_key_beside_calls(
    components: &SharedComponents,
    params: &ResponsesCallContext,
    model: &str,
) -> Option<&'static str> {
    reading::thought_key_beside_calls(components, &params.model_id, model)
}

pub(super) fn convert_mcp_tools_to_chat_tools(session: &McpToolSession<'_>) -> Vec<Tool> {
    openai_bridge::chat_function_tools(session)
}

pub(super) fn build_next_request(
    state: &mut ToolLoopState,
    current_request: ResponsesRequest,
) -> ResponsesRequest {
    let mut input_items = current_input_items(current_request.input);
    input_items.append(&mut state.calls_to_carry);

    ResponsesRequest {
        input: ResponseInput::Items(input_items),
        model: current_request.model,
        instructions: current_request.instructions,
        tools: current_request.tools,
        max_output_tokens: current_request.max_output_tokens,
        temperature: current_request.temperature,
        top_p: current_request.top_p,
        stream: current_request.stream,
        store: Some(false), // Don't store intermediate responses
        max_tool_calls: current_request.max_tool_calls,
        tool_choice: current_request.tool_choice,
        parallel_tool_calls: current_request.parallel_tool_calls,
        previous_response_id: None,
        conversation: None,
        user: current_request.user,
        metadata: current_request.metadata,
        include: current_request.include,
        background: current_request.background,
        reasoning: current_request.reasoning,
        service_tier: current_request.service_tier,
        top_logprobs: current_request.top_logprobs,
        truncation: current_request.truncation,
        text: current_request.text,
        request_id: None,
        priority: current_request.priority,
        frequency_penalty: current_request.frequency_penalty,
        presence_penalty: current_request.presence_penalty,
        stop: current_request.stop,
        prompt: current_request.prompt,
        prompt_cache_key: current_request.prompt_cache_key,
        prompt_cache_retention: current_request.prompt_cache_retention,
        prompt_cache_options: current_request.prompt_cache_options,
        background_options: current_request.background_options,
        moderation: current_request.moderation,
        image: current_request.image,
        access_programs: current_request.access_programs,
        safety_identifier: current_request.safety_identifier,
        stream_options: current_request.stream_options,
        context_management: current_request.context_management,
        client_metadata: current_request.client_metadata,
        top_k: current_request.top_k,
        min_p: current_request.min_p,
        repetition_penalty: current_request.repetition_penalty,
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/common/namespace_tests.rs"]
mod namespace_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/common/final_turn_tests.rs"]
mod final_turn_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/common/usage_tests.rs"]
mod usage_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/common/history_tests.rs"]
mod history_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/common/json_validation_tests.rs"]
mod json_validation_tests;
