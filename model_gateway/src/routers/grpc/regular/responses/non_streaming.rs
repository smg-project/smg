use std::{borrow::Cow, collections::HashSet, sync::Arc};

use axum::response::Response;
use openai_protocol::responses::{
    ResponseOutputItem, ResponseStatus, ResponsesRequest, ResponsesResponse, ResponsesUsage,
};
use serde_json::json;
use smg_mcp::{McpServerBinding, McpToolSession, ToolExecutionInput};
use tracing::{debug, error, trace, warn};

use super::{
    common::{
        build_next_request, convert_mcp_tools_to_chat_tools, dispatch_arguments,
        extract_all_tool_calls_from_chat, has_unfinished_mcp_call, partition_tool_calls,
        prepare_tool_choice, record_mcp_call, thought_key_beside_calls, McpToolCallLimit,
        ResponsesCallContext, ToolLoopState,
    },
    conversions,
};
use crate::{
    middleware::RequestStarted,
    observability::metrics::Metrics,
    routers::{
        common::{
            mcp_utils::DEFAULT_MAX_ITERATIONS,
            openai_bridge::{self, ResponseFormat},
            placement::{self, IssuedHeader},
        },
        error,
        grpc::{
            common::responses::{
                collect_user_function_names, ensure_mcp_connection, load_history,
                persist_response_if_needed, NotStored, ResponsesContext,
            },
            pipeline::ModelBindingChanged,
            utils,
        },
    },
    tenant::storage_tenant,
};

/// Return the chat completion's session header, if issued, alongside the body.
/// A foreground response with `store` true or unset must be stored before success.
/// Chat pipeline errors already carry the HTTP status to return.
pub(super) async fn route_responses_internal(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    params: ResponsesCallContext,
) -> Result<(ResponsesResponse, Option<IssuedHeader>), Response> {
    let tenant = storage_tenant(&params.tenant_request_meta);
    let modified_request = load_history(ctx.history_stores(), &request, tenant.as_deref()).await?;

    let (has_mcp_tools, mcp_servers) = ensure_mcp_connection(
        &ctx.mcp_orchestrator,
        &ctx.mcp_format_registry,
        modified_request.tools.as_deref(),
    )
    .await?;

    let (responses_response, issued) = if has_mcp_tools {
        debug!("MCP tools detected, using tool loop");

        execute_tool_loop(ctx, modified_request, &request, &params, mcp_servers).await?
    } else {
        execute_without_mcp(ctx, &modified_request, &request, params).await?
    };

    persist_response_if_needed(
        ctx.conversation_storage.clone(),
        ctx.conversation_item_storage.clone(),
        ctx.response_storage.clone(),
        Cow::Borrowed(&responses_response),
        &request,
        tenant.as_deref(),
        ctx.request_context.clone(),
    )
    .await
    .map_err(NotStored::into_response)?;

    Ok((responses_response, issued))
}

/// A request without MCP may still use client functions.
async fn execute_without_mcp(
    ctx: &ResponsesContext,
    modified_request: &ResponsesRequest,
    original_request: &ResponsesRequest,
    params: ResponsesCallContext,
) -> Result<(ResponsesResponse, Option<IssuedHeader>), Response> {
    let chat_request = conversions::responses_to_chat_for(modified_request, ctx.resolved_provider)
        .map_err(|e| {
            warn!(
                function = "execute_without_mcp",
                error = %e,
                "Failed to convert ResponsesRequest to ChatCompletionRequest"
            );
            utils::reported(error::bad_request(e.code(), e.to_string()))
        })?;

    let (chat_response, issued) = ctx
        .pipeline
        .execute_chat_for_responses(
            Arc::new(chat_request),
            params.headers,
            params.model_id,
            ctx.components.clone(),
            Some(params.tenant_request_meta),
            ctx.resolved_provider,
        )
        .await?;

    conversions::chat_to_responses(
        &chat_response,
        original_request,
        modified_request.tools.as_deref(),
        params.response_id,
    )
    .map(|responses_response| (responses_response, issued))
    .map_err(|e| {
        error!(
            function = "execute_without_mcp",
            error = %e,
            "Failed to convert ChatCompletionResponse to ResponsesResponse"
        );
        error::internal_error(
            "convert_to_responses_format_failed",
            format!("Failed to convert to responses format: {e}"),
        )
    })
}

/// Return the session header, if any, from the turn that produced the answer.
/// Both MCP loops start with the request after `load_history`. Use that tool list for both
/// approval and server connections, including MCP tools declared in input items.
/// Keep stored calls and outputs ahead of new ones (`build_next_request`). On later turns
/// `FoldedInput` folds only appended items. See `ToolLoopState` for reasoning placement.
/// A truncated or failed generation or an unfinished server call blocks dispatch of the
/// whole batch, even complete calls. Hide and skip server calls proposed on `final_turn`.
pub(super) async fn execute_tool_loop(
    ctx: &ResponsesContext,
    mut current_request: ResponsesRequest,
    original_request: &ResponsesRequest,
    params: &ResponsesCallContext,
    mcp_servers: Vec<McpServerBinding>,
) -> Result<(ResponsesResponse, Option<IssuedHeader>), Response> {
    let mut state = ToolLoopState::default();

    let max_tool_calls = original_request.max_tool_calls.map(|n| n as usize);

    trace!(
        "Starting MCP tool loop: max_tool_calls={:?}, max_iterations={}",
        max_tool_calls,
        DEFAULT_MAX_ITERATIONS
    );

    let session_request_id = params
        .response_id
        .clone()
        .unwrap_or_else(|| format!("resp_{}", uuid::Uuid::now_v7()));

    let mut session = McpToolSession::new(
        &ctx.mcp_orchestrator,
        mcp_servers,
        session_request_id.clone(),
    );
    if let Some(tools) = current_request.tools.as_deref() {
        openai_bridge::configure_response_tools_approval(&mut session, tools);
    }
    let user_function_names = collect_user_function_names(&current_request);

    let mcp_chat_tools = convert_mcp_tools_to_chat_tools(&session);
    trace!(
        "Converted {} MCP tools to chat format",
        mcp_chat_tools.len()
    );

    let mut turn_entered: Option<RequestStarted> = None;
    let mut last_issued: Option<IssuedHeader> = None;
    let mut last_model: Option<String> = None;

    let mut folded = conversions::FoldedInput::default();

    loop {
        let mut chat_request = conversions::responses_to_chat_in_tool_loop_for(
            &current_request,
            &mcp_chat_tools,
            &mut folded,
            ctx.resolved_provider,
        )
        .map_err(|e| {
            warn!(
                function = "tool_loop",
                iteration = state.iteration,
                error = %e,
                "Failed to convert ResponsesRequest to ChatCompletionRequest in tool loop"
            );
            utils::reported(error::bad_request(e.code(), e.to_string()))
        })?;

        prepare_tool_choice(&mut chat_request, &state, |name| {
            session.has_exposed_tool(name)
        });

        let chat_request = Arc::new(chat_request);
        let generation = ctx.pipeline.execute_chat_for_responses(
            Arc::clone(&chat_request),
            params.headers.clone(),
            params.model_id.clone(),
            ctx.components.clone(),
            Some(params.tenant_request_meta.clone()),
            ctx.resolved_provider,
        );
        let generation_result = match turn_entered {
            Some(entered) => entered.scope(generation).await,
            None => generation.await,
        };
        let (chat_response, issued) = match generation_result {
            Ok(ok) => ok,
            Err(err)
                if state.iteration > 0
                    && err.extensions().get::<ModelBindingChanged>().is_some() =>
            {
                let response_id = params
                    .response_id
                    .clone()
                    .unwrap_or_else(|| session_request_id.clone());
                let model = last_model.unwrap_or_else(|| original_request.model.clone());
                let mut output = Vec::new();
                openai_bridge::inject_client_visible_mcp_output_items(
                    &session,
                    &mut output,
                    state.mcp_call_items,
                    &user_function_names,
                );
                let responses_response = ResponsesResponse::builder(&response_id, &model)
                    .copy_from_request(original_request)
                    .status(ResponseStatus::Failed)
                    .output(output)
                    .maybe_text(original_request.text.clone())
                    .maybe_usage(state.usage.map(ResponsesUsage::Modern))
                    .error(json!({
                        "code": "model_binding_changed",
                        "message": format!(
                            "Model '{}' binding changed during request execution",
                            params.model_id
                        ),
                    }))
                    .build();
                return Ok((responses_response, last_issued));
            }
            Err(err) => return Err(err),
        };
        last_issued = issued.clone();
        last_model = Some(chat_response.model.clone());
        folded.take_back(chat_request);

        state.record_usage(chat_response.usage.as_ref());

        let thought = chat_response
            .choices
            .first()
            .and_then(|choice| choice.message.reasoning_content.as_deref());
        state.keep_turn_thought(thought, || {
            thought_key_beside_calls(&ctx.components, params, &current_request.model)
        });

        let tool_calls = extract_all_tool_calls_from_chat(&chat_response);
        // Classify before conversion splits namespaced client tool identities.
        let mcp_call_ids: HashSet<_> = tool_calls
            .iter()
            .filter(|call| session.has_exposed_tool(&call.name))
            .map(|call| call.call_id.clone())
            .collect();

        let generation_interrupted = chat_response
            .choices
            .first()
            .and_then(|choice| choice.finish_reason.as_deref())
            .is_some_and(|reason| matches!(reason, "length" | "failed" | "error"))
            || has_unfinished_mcp_call(&tool_calls, &session);
        if tool_calls.is_empty() || generation_interrupted || state.final_turn {
            trace!(
                "Tool loop completed: {} iterations, {} total calls",
                state.iteration,
                state.total_calls
            );

            let mut responses_response = conversions::chat_to_responses(
                &chat_response,
                original_request,
                current_request.tools.as_deref(),
                params.response_id.clone(),
            )
            .map_err(|e| {
                error!(
                    function = "tool_loop",
                    iteration = state.iteration,
                    error = %e,
                    context = "final_response",
                    "Failed to convert ChatCompletionResponse to ResponsesResponse"
                );
                error::internal_error(
                    "convert_to_responses_format_failed",
                    format!("Failed to convert to responses format: {e}"),
                )
            })?;

            // Expose server calls only as executed MCP results, including earlier results
            // when this generation fails. Keep client functions on either return path.
            responses_response.output.retain(|item| {
                !matches!(item,
                    ResponseOutputItem::FunctionToolCall { call_id, .. }
                        if mcp_call_ids.contains(call_id)
                )
            });
            openai_bridge::inject_client_visible_mcp_output_items(
                &session,
                &mut responses_response.output,
                state.mcp_call_items,
                &user_function_names,
            );

            trace!(
                "Injected MCP metadata: {} mcp_list_tools + {} mcp_call items",
                session.mcp_servers().len(),
                state.total_calls
            );

            responses_response.usage = state.usage.map(ResponsesUsage::Modern);
            return Ok((responses_response, issued));
        } else {
            state.iteration += 1;

            Metrics::record_mcp_tool_iteration(&current_request.model);

            let (mcp_tool_calls, function_tool_calls, tool_call_limit) =
                partition_tool_calls(tool_calls, &session, &state, max_tool_calls, false);

            // Reuse each format for arguments and output to avoid two extra `Arc<str>` allocations.
            // `execute_tools` must preserve input order and length for the format zip.
            let prepared: Vec<(ToolExecutionInput, ResponseFormat)> = mcp_tool_calls
                .into_iter()
                .map(|tc| {
                    let response_format = openai_bridge::lookup_tool_format(
                        &session,
                        &ctx.mcp_format_registry,
                        &tc.name,
                    );
                    let arguments =
                        dispatch_arguments(response_format, &current_request, &tc.arguments);
                    let input = ToolExecutionInput {
                        call_id: tc.call_id,
                        tool_name: tc.name,
                        arguments,
                    };
                    (input, response_format)
                })
                .collect();
            let (inputs, formats): (Vec<_>, Vec<_>) = prepared.into_iter().unzip();

            // Commit before executing tools. If `can_preempt` already removed this request,
            // let the watch answer without running tools that a client retry would repeat.
            if !placement::committed() {
                return Err(placement::preempted(None));
            }
            let results = session.execute_tools(inputs).await;
            assert_eq!(
                results.len(),
                formats.len(),
                "session.execute_tools returned {} outputs for {} inputs; \
                 per-call format zip would silently drop entries",
                results.len(),
                formats.len(),
            );

            for (result, response_format) in results.into_iter().zip(formats) {
                trace!(
                    "Tool '{}' (call_id: {}) completed in {:?}, success={}",
                    result.tool_name,
                    result.call_id,
                    result.duration,
                    !result.is_error
                );

                let output_item = openai_bridge::transform_tool_output(&result, response_format);
                let output_str = result.output.to_string();
                record_mcp_call(
                    &mut state,
                    &current_request,
                    result,
                    output_str,
                    output_item,
                );

                state.total_calls += 1;
            }

            // The safety cap ends the response with an error. Otherwise a client call ends it
            // with the generation's status. The user cap alone allows one final turn on the
            // results with server tools withheld.
            if tool_call_limit == Some(McpToolCallLimit::Safety) || !function_tool_calls.is_empty()
            {
                let mut responses_response = conversions::chat_to_responses(
                    &chat_response,
                    original_request,
                    current_request.tools.as_deref(),
                    params.response_id.clone(),
                )
                .map_err(|e| {
                    error!(function = "tool_loop", iteration = state.iteration,
                        error = %e, context = "tool_handoff",
                        "Failed to convert ChatCompletionResponse to ResponsesResponse");
                    error::internal_error(
                        "convert_to_responses_format_failed",
                        format!("Failed to convert to responses format: {e}"),
                    )
                })?;

                responses_response.output.retain(|item| {
                    !matches!(item,
                        ResponseOutputItem::FunctionToolCall { call_id, .. }
                            if mcp_call_ids.contains(call_id)
                    )
                });
                openai_bridge::inject_client_visible_mcp_output_items(
                    &session,
                    &mut responses_response.output,
                    state.mcp_call_items,
                    &user_function_names,
                );

                if tool_call_limit == Some(McpToolCallLimit::Safety) {
                    responses_response.status = ResponseStatus::Failed;
                    responses_response.incomplete_details = None;
                    responses_response.error = Some(json!({
                        "code": "max_tool_calls_exceeded",
                        "message": format!("Internal tool call safety limit ({DEFAULT_MAX_ITERATIONS}) reached"),
                    }));
                }
                responses_response.usage = state.usage.map(ResponsesUsage::Modern);
                return Ok((responses_response, issued));
            }

            state.final_turn = tool_call_limit == Some(McpToolCallLimit::User);

            // Start timing before building the next request to exclude earlier generations and
            // tool calls from `context::dispatch_wait`. The first turn uses request entry. Without
            // an entry stamp (as in background sync work), no turn records a wait.
            turn_entered = RequestStarted::current().map(|_| RequestStarted::now());

            current_request = build_next_request(&mut state, current_request);
        }
    }
}
