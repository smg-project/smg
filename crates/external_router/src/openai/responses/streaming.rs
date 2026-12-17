//! Relay OpenAI Responses SSE streams, with MCP tool interception when the request's `mcp` or
//! built-in tools bind an MCP server (see `ensure_request_mcp_routing`).
//! A `false` result of a send or forward function means the client disconnected.

use std::{
    borrow::Cow,
    collections::{HashSet, VecDeque},
    future::Future,
    io,
    pin::{pin, Pin},
    sync::Arc,
    task::{Context, Poll},
};

use axum::{
    body::Body,
    http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use openai_protocol::{
    event_types::{
        is_function_call_type, is_response_event, FunctionCallEvent, ItemType, McpEvent,
        OutputItemEvent, ResponseEvent,
    },
    responses::{ResponseTool, ResponsesRequest},
};
use serde::Serialize;
use serde_json::{json, Value};
use smg_mcp::{McpOrchestrator, McpServerBinding, McpToolSession};
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;

use super::{
    accumulator::StreamingResponseAccumulator,
    common::{extract_output_index, get_event_type, parse_sse_block, ChunkProcessor},
    utils::{
        patch_response_with_request_metadata, response_tool_to_value, restore_original_tools,
        rewrite_streaming_block,
    },
};
use crate::{
    openai_bridge,
    openai_bridge::{mcp_response_item_id, ResponseFormat},
};
const SSE_DONE: &str = "data: [DONE]\n\n";

use crate::{
    error,
    header_utils::{
        extract_forwardable_request_headers, insert_routed_worker_id, preserve_response_headers,
        ApiProvider,
    },
    mcp_utils::DEFAULT_MAX_ITERATIONS,
    metrics::Metrics,
    openai::{
        context::{RequestContext, StreamingEventContext, StreamingRequest},
        mcp::{
            client_call_output_items, client_function_names, close_streaming_open_items,
            execute_streaming_tool_calls, inject_mcp_metadata_last, prepare_mcp_tools_as_functions,
            resume_payload_in_place, retained_output_items, send_mcp_list_tools_events,
            skip_streaming_tool_calls, StreamAction, StreamingToolHandler, ToolLoopState,
            NOT_EXECUTED_AT_STREAM_BREAK, NOT_EXECUTED_AT_TOOL_CALL_LIMIT, TOOL_CALL_LIMIT_REASON,
        },
    },
    persistence_utils::persist_conversation_items_owned,
    sse::{sse_channel, SseEncoder, SseSender},
    upstream_body::{
        error_body_text, read_response_body_limited, ReadBodyResult, ERROR_BODY_TOO_LARGE,
        MAX_ERROR_RESPONSE_SIZE,
    },
    worker::ExternalWorker,
};

/// Rewrite a parsed event in place; true if it changed. Like [`rewrite_streaming_block`] it
/// sets `store` and `previous_response_id` and masks `tools` as MCP when the request has an
/// `mcp` tool. A `function_call` item the session exposes becomes its `mcp_call` or hosted
/// form; `function_call_arguments.done` becomes `mcp_call_arguments.done`.
pub(super) fn apply_event_transformations_inplace(
    parsed_data: &mut Value,
    ctx: &StreamingEventContext<'_>,
) -> bool {
    let mut changed = false;

    let event_type = parsed_data
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let should_patch = is_response_event(event_type);
    let event_type = event_type.to_string();

    if should_patch {
        if let Some(response_obj) = parsed_data
            .get_mut("response")
            .and_then(|v| v.as_object_mut())
        {
            let desired_store = Value::Bool(ctx.original_request.store.unwrap_or(true));
            if response_obj.get("store") != Some(&desired_store) {
                response_obj.insert("store".to_string(), desired_store);
                changed = true;
            }

            if let Some(prev_id) = ctx.previous_response_id {
                let needs_previous = response_obj
                    .get("previous_response_id")
                    .map(|v| v.is_null() || v.as_str().map(|s| s.is_empty()).unwrap_or(false))
                    .unwrap_or(true);

                if needs_previous {
                    response_obj.insert(
                        "previous_response_id".to_string(),
                        Value::String(prev_id.to_string()),
                    );
                    changed = true;
                }
            }

            if response_obj.get("tools").is_some() {
                let requested_mcp = ctx
                    .original_request
                    .tools
                    .as_ref()
                    .map(|tools| tools.iter().any(|t| matches!(t, ResponseTool::Mcp(_))))
                    .unwrap_or(false);

                if requested_mcp {
                    if let Some(mcp_tools) = build_mcp_tools_value(ctx.original_request) {
                        response_obj.insert("tools".to_string(), mcp_tools);
                        response_obj
                            .entry("tool_choice".to_string())
                            .or_insert(Value::String("auto".to_string()));
                        changed = true;
                    }
                }
            }
        }
    }

    match event_type.as_str() {
        OutputItemEvent::ADDED | OutputItemEvent::DONE => {
            if let Some(item) = parsed_data.get_mut("item") {
                if let Some(item_type) = item.get("type").and_then(|v| v.as_str()) {
                    if is_function_call_type(item_type) {
                        let tool_name = item
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();

                        if let Some(session) =
                            ctx.session.filter(|s| s.has_exposed_tool(&tool_name))
                        {
                            let response_format = ctx
                                .mcp_format_registry
                                .map(|reg| {
                                    openai_bridge::lookup_tool_format(session, reg, &tool_name)
                                })
                                .unwrap_or(ResponseFormat::Passthrough);

                            let d = openai_bridge::descriptor(response_format);
                            let (new_type, id_prefix) = (d.type_str, d.id_prefix);

                            item["type"] = json!(new_type);
                            if new_type == ItemType::MCP_CALL {
                                let label = session.resolve_tool_server_label(&tool_name);
                                item["server_label"] = json!(label);
                            }

                            if let Some(id) = item.get("id").and_then(|v| v.as_str()) {
                                if new_type == ItemType::MCP_CALL {
                                    item["id"] = json!(mcp_response_item_id(id));
                                } else if let Some(stripped) = id.strip_prefix("fc_") {
                                    let new_id = format!("{id_prefix}_{stripped}");
                                    item["id"] = json!(new_id);
                                }
                            }

                            changed = true;
                        }
                    }
                }
            }
        }
        FunctionCallEvent::ARGUMENTS_DONE => {
            parsed_data["type"] = json!(McpEvent::CALL_ARGUMENTS_DONE);

            if let Some(item_id) = parsed_data.get("item_id").and_then(|v| v.as_str()) {
                parsed_data["item_id"] = json!(mcp_response_item_id(item_id));
            }

            changed = true;
        }
        _ => {}
    }

    changed
}

fn build_mcp_tools_value(original_body: &ResponsesRequest) -> Option<Value> {
    let tools = original_body.tools.as_ref()?;
    let mcp_tools: Vec<Value> = tools
        .iter()
        .filter(|t| matches!(t, ResponseTool::Mcp(_)))
        .filter_map(response_tool_to_value)
        .collect();

    if mcp_tools.is_empty() {
        None
    } else {
        Some(Value::Array(mcp_tools))
    }
}

#[inline]
async fn send_sse_event(
    tx: &SseSender,
    enc: &mut SseEncoder,
    event_name: &str,
    data: &Value,
) -> bool {
    match enc.encode_event(event_name, data) {
        Ok(bytes) => tx.send(Ok(bytes)).await.is_ok(),
        Err(e) => {
            // An encode error is not a client disconnect: frame by hand. A static name and a
            // `Value` should always encode.
            warn!("failed to encode SSE event '{event_name}', falling back: {e}");
            let block = format!("event: {event_name}\ndata: {data}\n\n");
            tx.send(Ok(Bytes::from(block))).await.is_ok()
        }
    }
}

/// Failure to send upstream, including connection refusal, reset, DNS failure or timeout.
const UPSTREAM_REQUEST_FAILED: &str = "upstream_request_failed";
/// Match the gateway's error code for a failed read of the upstream stream.
const STREAM_ERROR: &str = "stream_error";
const INTERNAL_ERROR: &str = "internal_error";

/// End the stream with the `error` event every router writes for a failure of its own
/// ([`SseEncoder::encode_responses_error`]), at the next sequence number; nothing follows it.
/// Best-effort: a client that already left is not told.
async fn send_error_event(
    tx: &SseSender,
    enc: &mut SseEncoder,
    sequence_number: &mut u64,
    code: &str,
    message: &str,
) {
    let frame = enc.encode_responses_error(code, message, *sequence_number);
    *sequence_number += 1;
    let _ = tx.send(Ok(frame)).await;
}

/// The error event for an upstream status answered after the stream began; `body` is already
/// sanitized. Code: the envelope's string `code`, else `type`, else the status's error type.
/// Message: its string `message`, else the status and the body.
fn upstream_status_error(status: StatusCode, body: &str) -> (String, String) {
    let envelope: Option<Value> = serde_json::from_str(body).ok();
    let upstream = envelope.as_ref().and_then(|v| v.get("error"));
    let field = |name: &str| upstream.and_then(|e| e.get(name).and_then(Value::as_str));
    let code = field("code")
        .or_else(|| field("type"))
        .unwrap_or_else(|| error::error_type_for_status(status))
        .to_string();
    let message = field("message")
        .map(str::to_string)
        .unwrap_or_else(|| format!("Upstream error {status}: {body}"));
    (code, message)
}

#[inline]
fn map_event_name(event_name: &str) -> &str {
    match event_name {
        FunctionCallEvent::ARGUMENTS_DELTA => McpEvent::CALL_ARGUMENTS_DELTA,
        FunctionCallEvent::ARGUMENTS_DONE => McpEvent::CALL_ARGUMENTS_DONE,
        other => other,
    }
}

/// For the pending call at the event's output index, send its buffered arguments as a synthetic
/// delta and set them on the done event; an empty buffer is `{}` in both. False if the client left.
async fn send_buffered_arguments(
    parsed_data: &mut Value,
    handler: &StreamingToolHandler,
    tx: &SseSender,
    enc: &mut SseEncoder,
    sequence_number: &mut u64,
    mapped_output_index: &mut Option<usize>,
) -> bool {
    let Some(output_index) = extract_output_index(parsed_data) else {
        return true;
    };

    let assigned_index = handler
        .mapped_output_index(output_index)
        .unwrap_or(output_index);
    *mapped_output_index = Some(assigned_index);

    let Some(call) = handler
        .pending_calls
        .iter()
        .find(|c| c.output_index == output_index)
    else {
        return true;
    };

    let arguments_value = if call.arguments_buffer.is_empty() {
        "{}".to_string()
    } else {
        call.arguments_buffer.clone()
    };

    parsed_data["arguments"] = Value::String(arguments_value.clone());

    let item_id = parsed_data
        .get("item_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let mcp_item_id = mcp_response_item_id(item_id);

    let mut delta_event = json!({
        "type": McpEvent::CALL_ARGUMENTS_DELTA,
        "sequence_number": *sequence_number,
        "output_index": assigned_index,
        "item_id": mcp_item_id,
        "delta": arguments_value,
    });

    let obfuscation = call
        .last_obfuscation
        .as_ref()
        .map(|s| Value::String(s.clone()))
        .or_else(|| parsed_data.get("obfuscation").cloned());

    if let Some(obf) = obfuscation {
        if let Some(obj) = delta_event.as_object_mut() {
            obj.insert("obfuscation".to_string(), obf);
        }
    }

    if !send_sse_event(tx, enc, McpEvent::CALL_ARGUMENTS_DELTA, &delta_event).await {
        return false;
    }

    *sequence_number += 1;
    true
}

pub(super) struct SseEventData<'a> {
    pub raw_block: &'a str,
    pub event_name: Option<&'a str>,
    pub data: &'a str,
    pub pre_parsed: Option<Value>,
}

/// Events of a client call pass as the upstream wrote them (as `function_call` events). Any other
/// `function_call_arguments.delta` is not relayed: the loop's calls send their whole arguments at
/// `arguments.done`, after one synthetic delta.
pub(super) async fn forward_streaming_event(
    event: SseEventData<'_>,
    handler: &mut StreamingToolHandler,
    tx: &SseSender,
    enc: &mut SseEncoder,
    ctx: &StreamingEventContext<'_>,
    sequence_number: &mut u64,
) -> bool {
    let SseEventData {
        raw_block,
        event_name,
        data,
        pre_parsed,
    } = event;

    if event_name == Some(FunctionCallEvent::ARGUMENTS_DELTA) && !handler.holds_client_call() {
        return true;
    }

    let mut parsed_data: Value = match pre_parsed {
        Some(v) => v,
        None => match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => {
                let chunk = format!("{raw_block}\n\n");
                return tx.send(Ok(Bytes::from(chunk))).await.is_ok();
            }
        },
    };

    let event_type = get_event_type(event_name, &parsed_data);
    if event_type == ResponseEvent::COMPLETED {
        return true;
    }

    let client_call_event = handler.is_client_call_event(&parsed_data);
    if event_name == Some(FunctionCallEvent::ARGUMENTS_DELTA) && !client_call_event {
        return true;
    }

    let mut mapped_output_index: Option<usize> = None;
    if event_name == Some(FunctionCallEvent::ARGUMENTS_DONE)
        && !client_call_event
        && !send_buffered_arguments(
            &mut parsed_data,
            handler,
            tx,
            enc,
            sequence_number,
            &mut mapped_output_index,
        )
        .await
    {
        return false;
    }

    if mapped_output_index.is_none() {
        if let Some(idx) = extract_output_index(&parsed_data) {
            mapped_output_index = handler.mapped_output_index(idx);
        }
    }
    if let Some(mapped) = mapped_output_index {
        parsed_data["output_index"] = json!(mapped);
    }

    if !client_call_event {
        apply_event_transformations_inplace(&mut parsed_data, ctx);
    }

    if let Some(response_obj) = parsed_data
        .get_mut("response")
        .and_then(|v| v.as_object_mut())
    {
        if let Some(original_id) = handler.original_response_id() {
            response_obj.insert("id".to_string(), Value::String(original_id.to_string()));
        }
    }

    if parsed_data.get("sequence_number").is_some() {
        parsed_data["sequence_number"] = json!(*sequence_number);
        *sequence_number += 1;
    }

    // Encode directly into the reusable buffer. Fall back to the raw block on error.
    let final_bytes = match event_name {
        Some(evt) if client_call_event => enc.encode_event(evt, &parsed_data),
        Some(evt) => enc.encode_event(map_event_name(evt), &parsed_data),
        None => enc.encode_data(&parsed_data),
    };
    let final_bytes = match final_bytes {
        Ok(bytes) => bytes,
        Err(_) => Bytes::from(format!("{raw_block}\n\n")),
    };

    if tx.send(Ok(final_bytes)).await.is_err() {
        return false;
    }

    if event_name == Some(OutputItemEvent::ADDED)
        && !maybe_inject_tool_in_progress(&parsed_data, tx, enc, sequence_number).await
    {
        return false;
    }

    true
}

/// Send `in_progress` after `output_item.added` for recognized MCP or hosted calls
/// with an item ID and output index.
async fn maybe_inject_tool_in_progress(
    parsed_data: &Value,
    tx: &SseSender,
    enc: &mut SseEncoder,
    sequence_number: &mut u64,
) -> bool {
    let Some(item) = parsed_data.get("item") else {
        return true;
    };

    let item_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("");

    let Some(format) = openai_bridge::format_from_type_str(item_type) else {
        return true;
    };
    let event_type = openai_bridge::descriptor(format).in_progress_event;

    let Some(item_id) = item.get("id").and_then(|v| v.as_str()) else {
        return true;
    };
    let Some(output_index) = parsed_data.get("output_index").and_then(|v| v.as_u64()) else {
        return true;
    };

    let event = json!({
        "type": event_type,
        "sequence_number": *sequence_number,
        "output_index": output_index,
        "item_id": item_id
    });
    *sequence_number += 1;

    send_sse_event(tx, enc, event_type, &event).await
}

/// How the tool loop ended: with the model's answer, at a turn holding a client call, or at the
/// request's tool-call allowance. Each is a normal end: `response.completed`, a `completed`
/// response, the record stored. The allowance end also sets `incomplete_details.reason` to
/// `max_tool_calls`, as the non-streamed loop does. See [`send_final_response_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ToolLoopEnd {
    Answered,
    /// After session calls ran, a client call needs the client's answer. End with this
    /// turn's response instead of asking the upstream again.
    ClientCall,
    ToolCallLimit,
}

/// Drops the model's asks for server calls from a final response's items: the loop renders
/// each as its own item. A call to a function the request declares itself stays.
fn drop_server_call_asks(response: &mut Value, original_request: &ResponsesRequest) {
    if let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) {
        let retained = retained_output_items(output, original_request);
        output.clear();
        output.extend(retained);
    }
}

/// [`drop_server_call_asks`] for an end at a client call: the session ran every call for a name
/// it exposes, even one the request declares too, so only the client's own calls stay.
fn keep_client_calls(
    response: &mut Value,
    original_request: &ResponsesRequest,
    session: &McpToolSession<'_>,
) {
    if let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) {
        let retained = client_call_output_items(output, original_request, session);
        output.clear();
        output.extend(retained);
    }
}

/// As the non-streamed loop does at `max_tool_calls`: the model's asks for server calls leave
/// the items (each skipped call has its own item), `incomplete_details.reason` names the limit,
/// and the status stays `completed`: the calls that did not run are not a failure of the run.
fn end_at_tool_call_limit(response: &mut Value, original_request: &ResponsesRequest) {
    drop_server_call_asks(response, original_request);
    let Some(obj) = response.as_object_mut() else {
        return;
    };
    obj.insert(
        "incomplete_details".to_string(),
        json!({ "reason": TOOL_CALL_LIMIT_REASON }),
    );
}

/// Shape the loop's final response once, for the wire and the record alike: the preserved
/// response id, the loop's items (the kept `mcp_list_tools` items move in), the client's view
/// of the tools, the request's metadata and the tool-call-limit note. With a session, the
/// internal servers' items and calls to their tools are hidden from both.
pub(super) fn shape_final_response(
    final_response: &mut Value,
    preserved_response_id: Option<&str>,
    state: &mut ToolLoopState,
    ctx: &StreamingEventContext<'_>,
    end: ToolLoopEnd,
) {
    if let Some(original_id) = preserved_response_id {
        if let Some(obj) = final_response.as_object_mut() {
            obj.insert("id".to_string(), Value::String(original_id.to_string()));
        }
    }

    if let Some(session) = ctx.session {
        inject_mcp_metadata_last(final_response, state, session);
    }

    restore_original_tools(final_response, ctx.original_request, ctx.session);
    patch_response_with_request_metadata(
        final_response,
        ctx.original_request,
        ctx.previous_response_id,
    );

    match end {
        ToolLoopEnd::Answered => {}
        ToolLoopEnd::ClientCall => match ctx.session {
            Some(session) => keep_client_calls(final_response, ctx.original_request, session),
            None => drop_server_call_asks(final_response, ctx.original_request),
        },
        ToolLoopEnd::ToolCallLimit => end_at_tool_call_limit(final_response, ctx.original_request),
    }
}

/// Send `response.completed` with status `completed`, then restore the upstream status
/// or its absence for storage. False if the client disconnected.
pub(super) async fn send_final_response_event(
    final_response: &mut Value,
    tx: &SseSender,
    enc: &mut SseEncoder,
    sequence_number: &mut u64,
) -> bool {
    let upstream_status = final_response
        .as_object_mut()
        .map(|obj| obj.insert("status".to_string(), Value::String("completed".to_string())));

    let sequence = *sequence_number;
    *sequence_number += 1;
    let completed_payload = CompletedEventPayload {
        event_type: ResponseEvent::COMPLETED,
        sequence_number: sequence,
        response: final_response,
    };

    let sent = match enc.encode_event(ResponseEvent::COMPLETED, &completed_payload) {
        Ok(bytes) => tx.send(Ok(bytes)).await.is_ok(),
        Err(e) => {
            warn!("failed to encode response.completed via SseEncoder, falling back: {e}");
            let completed_event = format!(
                "event: {}\ndata: {}\n\n",
                ResponseEvent::COMPLETED,
                json!({
                    "type": ResponseEvent::COMPLETED,
                    "sequence_number": sequence,
                    "response": final_response
                })
            );
            tx.send(Ok(Bytes::from(completed_event))).await.is_ok()
        }
    };

    if let (Some(previous), Some(obj)) = (upstream_status, final_response.as_object_mut()) {
        match previous {
            Some(status) => {
                obj.insert("status".to_string(), status);
            }
            None => {
                obj.remove("status");
            }
        }
    }
    sent
}

/// Borrow the response because `json!` would copy it, including `mcp_list_tools` schemas.
#[derive(Serialize)]
struct CompletedEventPayload<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    response: &'a Value,
}

pub(super) async fn handle_simple_streaming_passthrough(
    client: &reqwest::Client,
    worker: &Arc<dyn ExternalWorker>,
    headers: Option<&HeaderMap>,
    req: StreamingRequest,
) -> Response {
    let mut request_builder = client.post(&req.url).json(&req.payload);
    let provider = ApiProvider::from_url(&req.url);
    let auth_header = provider.extract_auth_header(headers, worker.api_key());
    request_builder = provider.apply_headers(request_builder, auth_header.as_ref());

    request_builder = request_builder.header("Accept", "text/event-stream");

    let response = match request_builder.send().await {
        Ok(resp) => resp,
        Err(err) => {
            worker.record_outcome(502);
            return (
                StatusCode::BAD_GATEWAY,
                format!("Failed to forward request to OpenAI: {}", err.without_url()),
            )
                .into_response();
        }
    };

    let status = response.status();

    worker.record_outcome(status.as_u16());

    if !status.is_success() {
        let error_body = match read_response_body_limited(response, MAX_ERROR_RESPONSE_SIZE).await {
            ReadBodyResult::Ok(body) => body,
            ReadBodyResult::TooLarge => {
                return error::create_error(status, "upstream_error", ERROR_BODY_TOO_LARGE);
            }
            // The body stream's read error text carries no request URL.
            ReadBodyResult::Error(err) => format!("Failed to read upstream error body: {err}"),
        };
        let error_body = error::sanitize_error_body(&error_body);
        return (status, error_body).into_response();
    }

    let mut preserved_headers = preserve_response_headers(response.headers());
    insert_routed_worker_id(&mut preserved_headers, worker.redacted_url());
    let mut upstream_stream = response.bytes_stream();

    let (tx, rx) = sse_channel();

    let should_store = req.original_body.store.unwrap_or(true);
    let original_request = req.original_body;
    let previous_response_id = req.previous_response_id;
    let storage = req.storage;

    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget stream processing; gateway shutdown need not wait for individual response streams"
    )]
    tokio::spawn(async move {
        let mut accumulator = StreamingResponseAccumulator::new();
        let mut upstream_failed = false;
        let mut receiver_connected = true;
        let mut chunk_processor = ChunkProcessor::new();

        while let Some(chunk_result) = upstream_stream.next().await {
            match chunk_result {
                Ok(chunk) => {
                    chunk_processor.push_chunk(&chunk);

                    while let Some(raw_block) = chunk_processor.next_block() {
                        let block_cow = match rewrite_streaming_block(
                            raw_block,
                            &original_request,
                            previous_response_id.as_deref(),
                        ) {
                            Some(modified) => Cow::Owned(modified),
                            None => Cow::Borrowed(raw_block),
                        };

                        if should_store {
                            accumulator.ingest_block(&block_cow);
                        }

                        if receiver_connected {
                            let chunk_to_send = format!("{block_cow}\n\n");
                            if tx.send(Ok(Bytes::from(chunk_to_send))).await.is_err() {
                                receiver_connected = false;
                            }
                        }

                        if !receiver_connected && !should_store {
                            break;
                        }
                    }

                    if !receiver_connected && !should_store {
                        break;
                    }
                }
                Err(err) => {
                    upstream_failed = true;
                    let io_err = io::Error::other(err);
                    let _ = tx.send(Err(io_err)).await;
                    break;
                }
            }
        }

        if should_store && !upstream_failed {
            if chunk_processor.has_remaining() {
                accumulator.ingest_block(&chunk_processor.take_remaining());
            }
            let encountered_error = accumulator.encountered_error().cloned();
            if let Some(mut response_json) = accumulator.into_final_response() {
                patch_response_with_request_metadata(
                    &mut response_json,
                    &original_request,
                    previous_response_id.as_deref(),
                );

                // Persist the items and the response even without a conversation.
                if let Err(err) = persist_conversation_items_owned(
                    storage.conversation.clone(),
                    storage.conversation_item.clone(),
                    storage.response.clone(),
                    response_json,
                    &original_request,
                    storage.tenant.as_deref(),
                    storage.request_context.clone(),
                )
                .await
                {
                    warn!("Failed to persist conversation items (stream): {}", err);
                }
            } else if let Some(error_payload) = encountered_error {
                warn!("Upstream streaming error payload: {}", error_payload);
            } else {
                warn!("Streaming completed without a final response payload");
            }
        }
    });

    let body_stream = ReceiverStream::new(rx);
    let mut response = Response::new(Body::from_stream(body_stream));
    *response.status_mut() = status;

    let headers_mut = response.headers_mut();
    // One pair per value: a repeated upstream header keeps every value here too.
    for (name, value) in &preserved_headers {
        headers_mut.append(name, value.clone());
    }

    if !headers_mut.contains_key(CONTENT_TYPE) {
        headers_mut.insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    }

    response
}

/// Bytes of upstream read-ahead after which reads pause; the chunk that crosses it is kept.
const READ_AHEAD_BOUND: usize = 8 * 1024 * 1024;

/// While tools run, pause upstream reads once the queue reaches the byte threshold.
/// When the relay resumes, yield queued chunks in order before polling upstream.
struct TurnStream<S> {
    upstream: S,
    read_ahead: VecDeque<reqwest::Result<Bytes>>,
    read_ahead_bytes: usize,
    /// `READ_AHEAD_BOUND`, or a test's own.
    bound: usize,
    /// Never poll upstream after EOF or a stream error.
    ended: bool,
    /// After a tool handoff, a stream error cuts the turn instead of failing the request.
    handed_over: bool,
}

impl<S: Stream<Item = reqwest::Result<Bytes>> + Unpin> TurnStream<S> {
    fn new(upstream: S) -> Self {
        Self {
            upstream,
            read_ahead: VecDeque::new(),
            read_ahead_bytes: 0,
            bound: READ_AHEAD_BOUND,
            ended: false,
            handed_over: false,
        }
    }

    /// Run `work` to completion even if read-ahead stops.
    async fn read_during<T>(&mut self, work: impl Future<Output = T>) -> T {
        tokio::pin!(work);
        self.handed_over = true;
        loop {
            tokio::select! {
                output = &mut work => return output,
                read = futures_util::future::poll_fn(|cx| self.poll_upstream(cx)), if !self.ended && !self.read_ahead_is_full() => match read {
                    Some(chunk) => {
                        match &chunk {
                            Ok(bytes) => self.read_ahead_bytes += bytes.len(),
                            Err(_) => self.ended = true,
                        }
                        self.read_ahead.push_back(chunk);
                    }
                    None => self.ended = true,
                },
            }
        }
    }

    fn read_ahead_is_full(&self) -> bool {
        self.read_ahead_bytes >= self.bound
    }

    fn poll_upstream(&mut self, cx: &mut Context<'_>) -> Poll<Option<reqwest::Result<Bytes>>> {
        if self.ended {
            return Poll::Ready(None);
        }
        let read = self.upstream.poll_next_unpin(cx);
        if matches!(read, Poll::Ready(Some(Err(_)) | None)) {
            self.ended = true;
        }
        read
    }
}

impl<S: Stream<Item = reqwest::Result<Bytes>> + Unpin> Stream for TurnStream<S> {
    type Item = reqwest::Result<Bytes>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(chunk) = self.read_ahead.pop_front() {
            if let Ok(bytes) = &chunk {
                self.read_ahead_bytes -= bytes.len();
            }
            return Poll::Ready(Some(chunk));
        }
        if self.ended {
            return Poll::Ready(None);
        }
        self.poll_upstream(cx)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RelayEnd {
    /// In order: the answer, or a turn whose closed calls the loop ran. A call never closed may
    /// still wait in the handler (see `handle_streaming_with_tool_interception`).
    Answered,
    /// Cut behind a call the loop ran: a stream error, a terminal other than
    /// `response.completed`, or EOF without one. The loop asks the upstream again.
    Broke,
    /// The handler holds closed calls; the loop runs those that fit the tool-call allowance.
    ToolCalls,
    /// Client disconnect or terminal stream error. Nothing follows.
    Stopped,
}

struct RelayFlags {
    /// Skip `response.created` and `response.in_progress` on resumed turns.
    first_iteration: bool,
    /// The MCP list-tools items go out once, at the first `in_progress`.
    mcp_list_tools_sent: bool,
}

/// Limit the logged cause to a code or incomplete reason to exclude upstream messages.
fn unfinished_turn_cause(event: &Value) -> Option<&str> {
    [
        "/response/error/code",
        "/response/incomplete_details/reason",
        "/code",
    ]
    .iter()
    .find_map(|pointer| event.pointer(pointer).and_then(Value::as_str))
}

/// Relay one upstream stream through the handler except its end sentinel (the loop writes its
/// own). The session's list-tools items (none without one) go out at the first `in_progress`
/// of the first stream. A tool-call trigger ends the relay; the caller runs the calls and relays
/// the same stream again, `chunk_processor` keeping the unread blocks. At EOF, a stream error or
/// an unfinished terminal, waiting calls go first ([`StreamingToolHandler::end_waiting_calls`]).
#[expect(
    clippy::too_many_arguments,
    reason = "The relay reads the loop's client side as the loop's own text did (the sender, the encoder, the sequence number) beside the handler and its two flags; a struct for one call would be a type the loop's other phases do not share."
)]
async fn relay_upstream_stream(
    upstream_stream: &mut TurnStream<impl Stream<Item = reqwest::Result<Bytes>> + Unpin>,
    chunk_processor: &mut ChunkProcessor,
    handler: &mut StreamingToolHandler,
    flags: &mut RelayFlags,
    list_tools_items: &[Value],
    tx: &SseSender,
    sse_encoder: &mut SseEncoder,
    streaming_ctx: &StreamingEventContext<'_>,
    sequence_number: &mut u64,
) -> RelayEnd {
    let mut seen_in_progress = false;
    // Drain buffered blocks from the previous relay before awaiting more bytes.
    let mut chunk_result: reqwest::Result<Bytes> = Ok(Bytes::new());
    loop {
        match chunk_result {
            Ok(chunk) => {
                chunk_processor.push_chunk(&chunk);

                while let Some(raw_block) = chunk_processor.next_block() {
                    let (event_name, data) = parse_sse_block(raw_block);

                    if data.is_empty() || data == "[DONE]" {
                        continue;
                    }

                    let parsed = serde_json::from_str::<Value>(data.as_ref()).ok();
                    let action = match parsed.as_ref() {
                        Some(value) => handler.process_parsed(event_name, value),
                        None => handler.process_event(event_name, data.as_ref()),
                    };

                    match action {
                        StreamAction::Forward => {
                            // Suppress unfinished terminals after a handoff or when dispatching
                            // waiting calls. The loop supplies the request's terminal event.
                            if upstream_stream.handed_over || handler.has_waiting_calls() {
                                let terminal = parsed
                                    .as_ref()
                                    .and_then(|v| v.get("type"))
                                    .and_then(|t| t.as_str())
                                    .filter(|kind| {
                                        matches!(
                                            *kind,
                                            ResponseEvent::INCOMPLETE
                                                | ResponseEvent::FAILED
                                                | "error"
                                        )
                                    });
                                if let Some(terminal) = terminal {
                                    if let Some(event) = parsed.as_ref() {
                                        handler.accumulator.keep_unfinished_outcome(event);
                                    }
                                    if handler.end_waiting_calls() {
                                        return RelayEnd::ToolCalls;
                                    }
                                    if upstream_stream.handed_over {
                                        warn!(
                                            event = terminal,
                                            cause = parsed.as_ref().and_then(unfinished_turn_cause),
                                            "An upstream turn ended unfinished behind a tool call of that turn: the turn ends there and the upstream is asked again"
                                        );
                                        return RelayEnd::Broke;
                                    }
                                }
                            }

                            let should_skip = if flags.first_iteration {
                                false
                            } else {
                                parsed.as_ref().is_some_and(|v| {
                                    matches!(
                                        v.get("type").and_then(|t| t.as_str()),
                                        Some(ResponseEvent::CREATED)
                                            | Some(ResponseEvent::IN_PROGRESS)
                                    )
                                })
                            };

                            let is_in_progress = !seen_in_progress
                                && parsed.as_ref().is_some_and(|v| {
                                    v.get("type").and_then(|t| t.as_str())
                                        == Some(ResponseEvent::IN_PROGRESS)
                                });

                            if !should_skip {
                                if !forward_streaming_event(
                                    SseEventData {
                                        raw_block,
                                        event_name,
                                        data: data.as_ref(),
                                        pre_parsed: parsed,
                                    },
                                    handler,
                                    tx,
                                    sse_encoder,
                                    streaming_ctx,
                                    sequence_number,
                                )
                                .await
                                {
                                    return RelayEnd::Stopped;
                                }
                            }

                            if is_in_progress {
                                seen_in_progress = true;
                                if !flags.mcp_list_tools_sent {
                                    for item in list_tools_items {
                                        let list_tools_index =
                                            handler.allocate_synthetic_output_index();
                                        if !send_mcp_list_tools_events(
                                            tx,
                                            sse_encoder,
                                            item,
                                            list_tools_index,
                                            sequence_number,
                                        )
                                        .await
                                        {
                                            return RelayEnd::Stopped;
                                        }
                                    }
                                    flags.mcp_list_tools_sent = true;
                                }
                            }
                        }
                        StreamAction::Buffer => {
                            // The handler saved the delta for dispatch. Keep it off the wire.
                        }
                        StreamAction::Drop => {
                            // See `StreamingToolHandler::process_parsed` for suppressed events.
                        }
                        StreamAction::ExecuteTools {
                            forward_triggering_event,
                        } => {
                            if forward_triggering_event
                                && !forward_streaming_event(
                                    SseEventData {
                                        raw_block,
                                        event_name,
                                        data: data.as_ref(),
                                        pre_parsed: parsed,
                                    },
                                    handler,
                                    tx,
                                    sse_encoder,
                                    streaming_ctx,
                                    sequence_number,
                                )
                                .await
                            {
                                return RelayEnd::Stopped;
                            }
                            return RelayEnd::ToolCalls;
                        }
                    }
                }
            }
            Err(e) => {
                if handler.end_waiting_calls() {
                    warn!(
                        error = %e.without_url(),
                        "The stream of an upstream turn broke while a tool call waited for its closing item: the call runs and the turn ends there"
                    );
                    return RelayEnd::ToolCalls;
                }
                if upstream_stream.handed_over {
                    warn!(
                        error = %e.without_url(),
                        "The stream of an upstream turn broke behind a tool call of that turn: the turn ends there and the upstream is asked again"
                    );
                    return RelayEnd::Broke;
                }
                let message = format!("Stream error: {}", e.without_url());
                send_error_event(tx, sse_encoder, sequence_number, STREAM_ERROR, &message).await;
                return RelayEnd::Stopped;
            }
        }
        chunk_result = match upstream_stream.next().await {
            Some(next) => next,
            None => break,
        };
    }
    if handler.end_waiting_calls() {
        return RelayEnd::ToolCalls;
    }
    if upstream_stream.handed_over && !handler.accumulator.is_completed() {
        warn!(
            "The stream of an upstream turn ended without its terminal event behind a tool call of that turn: the turn ends there and the upstream is asked again"
        );
        return RelayEnd::Broke;
    }
    RelayEnd::Answered
}

/// Stream with MCP tool interception. One upstream turn is served call by call: the relay hands
/// over at each complete call, the call runs, and the relay reads the same stream on, so a turn
/// asking for several tools costs one round trip. How the loop ends: [`ToolLoopEnd`].
pub(super) fn handle_streaming_with_tool_interception(
    worker: Arc<dyn ExternalWorker>,
    headers: Option<&HeaderMap>,
    req: StreamingRequest,
    orchestrator: &Arc<McpOrchestrator>,
    format_registry: openai_bridge::FormatRegistry,
    mcp_servers: Vec<McpServerBinding>,
) -> Response {
    let payload = req.payload;

    let (tx, rx) = sse_channel();
    let should_store = req.original_body.store.unwrap_or(true);
    let original_request = req.original_body;
    let previous_response_id = req.previous_response_id;
    let existing_mcp_list_tools_labels = req.existing_mcp_list_tools_labels;
    let url = req.url;
    let storage = req.storage;

    let url_clone = url.clone();
    let headers_opt = headers.cloned();
    let orchestrator_clone = Arc::clone(orchestrator);
    let forwarded_headers = extract_forwardable_request_headers(headers);

    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget MCP tool loop; gateway shutdown need not wait for individual tool loops"
    )]
    tokio::spawn(async move {
        let mut state = ToolLoopState::new(existing_mcp_list_tools_labels);
        let max_tool_calls = original_request.max_tool_calls.map(|n| n as usize);

        // The session borrows the task's orchestrator, so create it inside the task.
        let session_request_id = format!("resp_{}", uuid::Uuid::now_v7());
        let mut session = McpToolSession::new_with_headers(
            &orchestrator_clone,
            mcp_servers.clone(),
            session_request_id,
            forwarded_headers.clone(),
        );
        if let Some(tools) = original_request.tools.as_deref() {
            openai_bridge::configure_response_tools_approval(&mut session, tools);
        }
        let mut current_payload = payload;
        prepare_mcp_tools_as_functions(&mut current_payload, &session);
        let mut flags = RelayFlags {
            first_iteration: true,
            mcp_list_tools_sent: false,
        };
        let mut sequence_number: u64 = 0;
        let mut sse_encoder = SseEncoder::new();
        let mut next_output_index: usize = 0;
        let mut preserved_response_id: Option<String> = None;

        let streaming_ctx = StreamingEventContext {
            original_request: &original_request,
            previous_response_id: previous_response_id.as_deref(),
            session: Some(&session),
            mcp_format_registry: Some(&format_registry),
        };
        let provider = ApiProvider::from_url(&url_clone);
        let auth_header = provider.extract_auth_header(headers_opt.as_ref(), worker.api_key());

        let mut read_ahead_full_logged = false;
        let client_functions = {
            let names = client_function_names(&original_request, &session);
            (!names.is_empty()).then(|| {
                Arc::new(
                    names
                        .into_iter()
                        .map(str::to_string)
                        .collect::<HashSet<String>>(),
                )
            })
        };
        let (handler, end) = 'turns: loop {
            // Pick up TLS rotations that happened while tools ran.
            let client = worker.http_client();
            let mut request_builder = client.post(&url_clone).json(&current_payload);
            request_builder = provider.apply_headers(request_builder, auth_header.as_ref());
            request_builder = request_builder.header("Accept", "text/event-stream");

            let response = match request_builder.send().await {
                Ok(r) => r,
                Err(e) => {
                    let message = format!("Upstream request failed: {}", e.without_url());
                    send_error_event(
                        &tx,
                        &mut sse_encoder,
                        &mut sequence_number,
                        UPSTREAM_REQUEST_FAILED,
                        &message,
                    )
                    .await;
                    return;
                }
            };

            if !response.status().is_success() {
                let status = response.status();
                let body = error_body_text(response).await;
                let (code, message) = upstream_status_error(status, &body);
                send_error_event(&tx, &mut sse_encoder, &mut sequence_number, &code, &message)
                    .await;
                return;
            }

            let mut upstream_stream = TurnStream::new(response.bytes_stream());
            let mut handler = StreamingToolHandler::with_starting_index(next_output_index)
                .with_client_functions(client_functions.clone());
            if let Some(ref id) = preserved_response_id {
                handler.original_response_id = Some(id.clone());
            }
            let mut chunk_processor = ChunkProcessor::new();
            let mut calls_ran = false;
            let mut turn_answered = false;
            loop {
                let end = relay_upstream_stream(
                    &mut upstream_stream,
                    &mut chunk_processor,
                    &mut handler,
                    &mut flags,
                    state.mcp_list_tools_items(&session),
                    &tx,
                    &mut sse_encoder,
                    &streaming_ctx,
                    &mut sequence_number,
                )
                .await;
                if end == RelayEnd::Stopped {
                    return;
                }

                next_output_index = handler.next_output_index();
                if let Some(id) = handler.original_response_id().map(|s| s.to_string()) {
                    preserved_response_id = Some(id);
                }

                // At an orderly end after tools ran, mark pending calls unexecuted.
                // Leave other open items alone.
                if end == RelayEnd::Answered {
                    turn_answered = true;
                    if calls_ran
                        && !skip_streaming_tool_calls(
                            handler.take_half_open_calls(),
                            NOT_EXECUTED_AT_STREAM_BREAK,
                            &session,
                            &format_registry,
                            &tx,
                            &mut state,
                            &mut sequence_number,
                        )
                        .await
                    {
                        return;
                    }
                    break;
                }
                // A cut turn closes a half-open call as not executed and another open item as
                // incomplete with what was streamed (see `take_open_items`); the upstream is
                // asked again with the calls that ran.
                if end == RelayEnd::Broke {
                    let half_open = handler.take_half_open_calls();
                    if !skip_streaming_tool_calls(
                        half_open,
                        NOT_EXECUTED_AT_STREAM_BREAK,
                        &session,
                        &format_registry,
                        &tx,
                        &mut state,
                        &mut sequence_number,
                    )
                    .await
                        || !close_streaming_open_items(
                            handler.take_open_items(),
                            &tx,
                            &mut state,
                            &mut sequence_number,
                        )
                        .await
                    {
                        return;
                    }
                    break;
                }
                calls_ran = true;

                let mut pending_calls = handler.take_pending_calls();

                state.iteration += 1;
                state.total_calls += pending_calls.len();

                // Count each handoff, independent of how many upstream requests supplied the calls.
                Metrics::record_mcp_tool_iteration(&original_request.model);

                let effective_limit = match max_tool_calls {
                    Some(user_max) => user_max.min(DEFAULT_MAX_ITERATIONS),
                    None => DEFAULT_MAX_ITERATIONS,
                };

                // As in the non-streamed loop, run the part of the batch that fits.
                // Stop if any calls exceed the remaining allowance.
                let over_limit = state.total_calls.saturating_sub(effective_limit);
                let mut skipped =
                    pending_calls.split_off(pending_calls.len().saturating_sub(over_limit));

                // Pass the original tools and user for `prepare_hosted_dispatch_args`.
                // Pin the calls here so `read_during` can borrow the future without boxing it.
                let executed = {
                    let calls = pin!(execute_streaming_tool_calls(
                        pending_calls,
                        &session,
                        &format_registry,
                        &tx,
                        &mut state,
                        &mut sequence_number,
                        &original_request.model,
                        original_request.tools.as_deref().unwrap_or(&[]),
                        original_request.user.as_deref(),
                    ));
                    upstream_stream.read_during(calls).await
                };
                if !executed {
                    return;
                }
                if upstream_stream.read_ahead_is_full() && !read_ahead_full_logged {
                    read_ahead_full_logged = true;
                    warn!(
                        bound_bytes = READ_AHEAD_BOUND,
                        "The read-ahead of an upstream turn reached its bound while a tool call ran: the rest of the turn waits unread"
                    );
                }

                if !skipped.is_empty() {
                    // A limit stop also skips calls whose arguments are still streaming.
                    skipped.extend(handler.take_half_open_calls());
                    warn!(
                        effective_limit,
                        skipped = skipped.len(),
                        "Reached the tool call limit during streaming: the remaining calls are not executed"
                    );
                    if !skip_streaming_tool_calls(
                        skipped,
                        NOT_EXECUTED_AT_TOOL_CALL_LIMIT,
                        &session,
                        &format_registry,
                        &tx,
                        &mut state,
                        &mut sequence_number,
                    )
                    .await
                        || !close_streaming_open_items(
                            handler.take_open_items(),
                            &tx,
                            &mut state,
                            &mut sequence_number,
                        )
                        .await
                    {
                        return;
                    }
                    // This handler also builds the final response. Move closed items
                    // out before inserting them at their client indices.
                    for (output_index, item) in handler.take_closed_items() {
                        state.retain_streamed_item(output_index, item);
                    }
                    break 'turns (handler, ToolLoopEnd::ToolCallLimit);
                }
            }

            if !calls_ran {
                break (handler, ToolLoopEnd::Answered);
            }

            // On a cut turn, stop for a closed client call because the resume payload
            // would omit it. On an orderly end, an announced client call suffices.
            if handler.holds_closed_client_call() || (turn_answered && handler.holds_client_call())
            {
                for (output_index, item) in handler.take_closed_items() {
                    state.retain_streamed_item(output_index, item);
                }
                break (handler, ToolLoopEnd::ClientCall);
            }

            // Keep closed items at their client indices before replacing the handler.
            for (output_index, item) in handler.take_closed_items() {
                state.retain_streamed_item(output_index, item);
            }

            match resume_payload_in_place(&mut current_payload, state.history_to_append(), true) {
                Ok(()) => {
                    flags.first_iteration = false;
                }
                Err(e) => {
                    let message = format!("Failed to build resume payload: {e}");
                    send_error_event(
                        &tx,
                        &mut sse_encoder,
                        &mut sequence_number,
                        INTERNAL_ERROR,
                        &message,
                    )
                    .await;
                    return;
                }
            }
        };

        // Only a client-call stop keeps the unfinished outcome in the fallback.
        // A limit stop uses `completed` and supplies its own reason.
        let accumulator = if end == ToolLoopEnd::ClientCall {
            handler.accumulator
        } else {
            handler.accumulator.without_unfinished_outcome()
        };
        let mut final_response = match accumulator.into_final_response() {
            Some(resp) => resp,
            None => {
                warn!("Final response unavailable; skipping synthetic completion event");
                let _ = tx.send(Ok(Bytes::from_static(SSE_DONE.as_bytes()))).await;
                return;
            }
        };
        shape_final_response(
            &mut final_response,
            preserved_response_id.as_deref(),
            &mut state,
            &streaming_ctx,
            end,
        );
        if !send_final_response_event(
            &mut final_response,
            &tx,
            &mut sse_encoder,
            &mut sequence_number,
        )
        .await
        {
            return;
        }

        if should_store {
            // Persist the items and the response even without a conversation.
            if let Err(err) = persist_conversation_items_owned(
                storage.conversation.clone(),
                storage.conversation_item.clone(),
                storage.response.clone(),
                final_response,
                &original_request,
                storage.tenant.as_deref(),
                storage.request_context.clone(),
            )
            .await
            {
                warn!(
                    "Failed to persist conversation items (stream + MCP): {}",
                    err
                );
            }
        }

        let _ = tx.send(Ok(Bytes::from_static(SSE_DONE.as_bytes()))).await;
    });

    let body_stream = ReceiverStream::new(rx);
    let mut response = Response::new(Body::from_stream(body_stream));
    *response.status_mut() = StatusCode::OK;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    response
}

pub async fn handle_streaming_response(ctx: RequestContext) -> Response {
    use crate::mcp_utils::{ensure_request_mcp_routing, request_uses_mcp_routing};

    let worker = match ctx.worker() {
        Some(w) => w.clone(),
        None => {
            return error::internal_error("internal_error", "Worker not selected");
        }
    };
    let headers = ctx.headers().cloned();
    let original_body = match ctx.responses_request() {
        Some(r) => r,
        None => {
            return error::internal_error("internal_error", "Expected responses request");
        }
    };
    // Plain streams must work without the MCP orchestrator or format registry.
    let mcp_routing = match original_body.tools.as_deref() {
        Some(tools) if request_uses_mcp_routing(tools) => {
            let Some(mcp_orchestrator) = ctx.components.mcp_orchestrator().cloned() else {
                return error::internal_error(
                    "internal_error",
                    "MCP orchestrator required for requests carrying MCP/builtin tools",
                );
            };
            let Some(registry) = ctx.components.mcp_format_registry() else {
                return error::internal_error(
                    "internal_error",
                    "MCP format registry required for requests carrying MCP/builtin tools",
                );
            };
            let registry = registry.clone();
            match ensure_request_mcp_routing(&mcp_orchestrator, &registry, tools).await {
                Ok(servers) => servers.map(|servers| (servers, mcp_orchestrator, registry)),
                Err(refusal) => return refusal,
            }
        }
        _ => None,
    };

    let req = match ctx.into_streaming_context() {
        Ok(r) => r,
        Err(msg) => {
            return error::internal_error("internal_error", msg);
        }
    };

    let Some((mcp_servers, mcp_orchestrator, mcp_format_registry)) = mcp_routing else {
        let client = worker.http_client();
        return handle_simple_streaming_passthrough(&client, &worker, headers.as_ref(), req).await;
    };

    handle_streaming_with_tool_interception(
        worker,
        headers.as_ref(),
        req,
        &mcp_orchestrator,
        mcp_format_registry,
        mcp_servers,
    )
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/responses/streaming/tests.rs"]
mod tests;
