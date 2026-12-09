//! Non-streaming execution for Regular Responses API
//!
//! This module handles non-streaming request execution:
//! - `route_responses_internal` - Core execution orchestration
//! - `execute_tool_loop` - MCP tool loop execution
//! - `execute_without_mcp` - Simple pipeline execution without MCP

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
            utils,
        },
    },
    tenant::storage_tenant,
};

/// Internal implementation for non-streaming responses
///
/// This is the core execution path that:
/// 1. Loads conversation history / response chain
/// 2. Checks for MCP tools
/// 3. Executes with or without MCP tool loop
/// 4. Persists to storage
///
/// The handler returns the issued session ID from the chat completion alongside
/// the Responses body.
pub(super) async fn route_responses_internal(
    ctx: &ResponsesContext,
    request: Arc<ResponsesRequest>,
    params: ResponsesCallContext,
) -> Result<(ResponsesResponse, Option<IssuedHeader>), Response> {
    // 1. Load conversation history (as the caller's tenant may see it) and
    //    build modified request
    let tenant = storage_tenant(&params.tenant_request_meta);
    let modified_request = load_history(ctx.history_stores(), &request, tenant.as_deref()).await?;

    // 2. Check MCP connection and get whether MCP tools are present
    let (has_mcp_tools, mcp_servers) = ensure_mcp_connection(
        &ctx.mcp_orchestrator,
        &ctx.mcp_format_registry,
        modified_request.tools.as_deref(),
    )
    .await?;

    let (responses_response, issued) = if has_mcp_tools {
        debug!("MCP tools detected, using tool loop");

        // Execute with MCP tool loop
        execute_tool_loop(ctx, modified_request, &request, &params, mcp_servers).await?
    } else {
        // No MCP tools - execute without MCP (may have function tools or no tools)
        execute_without_mcp(ctx, &modified_request, &request, params).await?
    };

    // 5. Persist response to storage if store=true; a foreground response the
    // client expects stored is answered as stored or not at all. A second
    // run would store it again: the answer stands whole here, so no queue's
    // `can_preempt` puts the request back from this store on.
    placement::answered();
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

/// Execute request without MCP tool loop (simple pipeline execution)
async fn execute_without_mcp(
    ctx: &ResponsesContext,
    modified_request: &ResponsesRequest,
    original_request: &ResponsesRequest,
    params: ResponsesCallContext,
) -> Result<(ResponsesResponse, Option<IssuedHeader>), Response> {
    // Convert ResponsesRequest → ChatCompletionRequest
    let chat_request = conversions::responses_to_chat(modified_request).map_err(|e| {
        warn!(
            function = "execute_without_mcp",
            error = %e,
            "Failed to convert ResponsesRequest to ChatCompletionRequest"
        );
        utils::reported(error::bad_request(e.code(), e.to_string()))
    })?;

    // Execute chat pipeline (errors already have proper HTTP status codes)
    let (chat_response, issued) = ctx
        .pipeline
        .execute_chat_for_responses(
            Arc::new(chat_request),
            params.headers,
            params.model_id,
            ctx.components.clone(),
            Some(params.tenant_request_meta),
        )
        .await?; // Preserve the Response error as-is

    // Convert ChatCompletionResponse → ResponsesResponse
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

/// Execute the MCP tool calling loop
///
/// This wraps pipeline.execute_chat_for_responses() in a loop that:
/// 1. Executes the chat pipeline
/// 2. Checks if response has tool calls
/// 3. If yes, executes MCP tools and builds resume request
/// 4. Repeats until no more tool calls or limit reached
///
/// The answer carries the session ID issued for the turn that produced it.
///
/// Every turn's generation records its dispatch wait (see
/// `context::dispatch_wait`): the first turn's under the request's entry
/// stamp, a later turn's under one taken where that turn starts, as the
/// streamed loop's.
pub(super) async fn execute_tool_loop(
    ctx: &ResponsesContext,
    mut current_request: ResponsesRequest,
    original_request: &ResponsesRequest,
    params: &ResponsesCallContext,
    mcp_servers: Vec<McpServerBinding>,
) -> Result<(ResponsesResponse, Option<IssuedHeader>), Response> {
    // The loop is rebuilt on the loaded request: a stored turn's tool calls
    // and outputs stay in front of the calls this loop executes.
    let mut state = ToolLoopState::default();

    // Configuration: max iterations as safety limit
    let max_tool_calls = original_request.max_tool_calls.map(|n| n as usize);

    trace!(
        "Starting MCP tool loop: max_tool_calls={:?}, max_iterations={}",
        max_tool_calls,
        DEFAULT_MAX_ITERATIONS
    );

    // Create session once — bundles orchestrator, request_ctx, server_keys, mcp_tools
    let session_request_id = params
        .response_id
        .clone()
        .unwrap_or_else(|| format!("resp_{}", uuid::Uuid::now_v7()));

    let mut session = McpToolSession::new(&ctx.mcp_orchestrator, mcp_servers, session_request_id);
    // The loaded request's tools, the list the servers were connected from: it
    // also holds an `mcp` entry that an input item declared.
    if let Some(tools) = current_request.tools.as_deref() {
        openai_bridge::configure_response_tools_approval(&mut session, tools);
    }
    let user_function_names = collect_user_function_names(&current_request);

    // Get MCP tools and convert to chat format (do this once before loop)
    let mcp_chat_tools = convert_mcp_tools_to_chat_tools(&session);
    trace!(
        "Converted {} MCP tools to chat format",
        mcp_chat_tools.len()
    );

    // The stamp a later turn's generation is dispatched under; the first
    // turn's runs under the request's own.
    let mut turn_entered: Option<RequestStarted> = None;

    // What the turns so far folded of the request: a turn folds the items the
    // last one appended, not the whole input again.
    let mut folded = conversions::FoldedInput::default();

    loop {
        // Convert to chat request, the MCP tools in its tool list
        let mut chat_request = conversions::responses_to_chat_in_tool_loop(
            &current_request,
            &mcp_chat_tools,
            &mut folded,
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

        // Prepare tool_choice for this iteration
        prepare_tool_choice(&mut chat_request, &state, |name| {
            session.has_exposed_tool(name)
        });

        // Execute chat pipeline (errors already have proper HTTP status codes)
        let chat_request = Arc::new(chat_request);
        let generation = ctx.pipeline.execute_chat_for_responses(
            Arc::clone(&chat_request),
            params.headers.clone(),
            params.model_id.clone(),
            ctx.components.clone(),
            Some(params.tenant_request_meta.clone()),
        );
        let (chat_response, issued) = match turn_entered {
            Some(entered) => entered.scope(generation).await,
            None => generation.await,
        }?;
        folded.take_back(chat_request);

        state.record_usage(chat_response.usage.as_ref());

        // The turn's thought rides ahead of the first call recorded below,
        // where the model's table names a key for it.
        let thought = chat_response
            .choices
            .first()
            .and_then(|choice| choice.message.reasoning_content.as_deref());
        state.keep_turn_thought(thought, || {
            thought_key_beside_calls(&ctx.components, params, &current_request.model)
        });

        // Check for function calls (extract all for parallel execution)
        let tool_calls = extract_all_tool_calls_from_chat(&chat_response);
        // Classify before conversion splits namespaced client tool identities.
        let mcp_call_ids: HashSet<_> = tool_calls
            .iter()
            .filter(|call| session.has_exposed_tool(&call.name))
            .map(|call| call.call_id.clone())
            .collect();

        // A truncated or failed generation must never dispatch tools, even if a complete
        // call was parsed before the engine stopped, and neither must a server call the
        // generation did not finish. Match the streaming loop.
        let generation_interrupted = chat_response
            .choices
            .first()
            .and_then(|choice| choice.finish_reason.as_deref())
            .is_some_and(|reason| matches!(reason, "length" | "failed" | "error"))
            || has_unfinished_mcp_call(&tool_calls, &session);
        // The final turn's answer ends the loop whatever it holds: a server
        // call made anyway is hidden below and does not run.
        if tool_calls.is_empty() || generation_interrupted || state.final_turn {
            // No more tool calls, we're done
            trace!(
                "Tool loop completed: {} iterations, {} total calls",
                state.iteration,
                state.total_calls
            );

            // Convert final chat response to responses format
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

            // Server-side calls belong only in executed MCP results. Do not
            // hand an unfinished server call to the client as a function.
            responses_response.output.retain(|item| {
                !matches!(item,
                    ResponseOutputItem::FunctionToolCall { call_id, .. }
                        if mcp_call_ids.contains(call_id)
                )
            });
            // Include results from earlier iterations even when this one fails.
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

            // Record tool loop iteration metric
            Metrics::record_mcp_tool_iteration(&current_request.model);

            let (mcp_tool_calls, function_tool_calls, tool_call_limit) =
                partition_tool_calls(tool_calls, &session, &state, max_tool_calls, false);

            // Resolve `response_format` once per call here and zip it through
            // to the output processing pass — looking it up twice (once for
            // arg prep, once for transform) allocates two extra `Arc<str>`s
            // per call. `session.execute_tools` preserves input ordering.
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

            // A second run would run the tools again. A request that a
            // queue's `can_preempt` put out ahead of them runs none: its
            // handler's watch ends the loop here and puts it back. Under
            // the tenant's limiter the model call ahead has settled, and a
            // call that settled is never run again: that loop goes on.
            if !placement::committed() {
                return std::future::pending().await;
            }
            let results = session.execute_tools(inputs).await;
            // `session.execute_tools` preserves input order and length; assert
            // it so a regression there can't silently truncate via `zip`.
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

                // Increment total calls counter
                state.total_calls += 1;
            }

            // A client call or the internal safety cap ends the response
            // here. The request's own cap does not: the loop gives the model
            // one final turn on the results, the server tools withheld.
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

                // Preserve client functions while replacing server calls with
                // their executed results. Calls beyond the cap stay hidden.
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

                // Only the internal safety cap introduces an error; a client
                // call keeps the generation's status intact.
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

            // The next turn starts here, and its stamp is taken here: its
            // dispatch wait is the gateway's time from this instant to its
            // dispatch. Counted from the request's entry it would hold every
            // generation and tool call before it. A loop that runs under no
            // entry stamp (a background response's) takes none.
            turn_entered = RequestStarted::current().map(|_| RequestStarted::now());

            // Build resume request with conversation history
            current_request = build_next_request(&mut state, current_request);

            // Continue to next iteration
        }
    }
}
