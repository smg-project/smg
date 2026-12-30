use std::collections::HashSet;

use axum::http::{HeaderMap, HeaderValue};
use bytes::Bytes;
use openai_protocol::{
    event_types::{is_function_call_type, ItemType, McpEvent, OutputItemEvent},
    responses::{generate_id, McpToolCallError, ResponseTool, ResponsesRequest},
};
use serde::Serialize;
use serde_json::{json, to_value, Value};
use smg_mcp::{McpServerBinding, McpToolSession, ToolExecutionInput, ToolExecutionResult};
use tracing::{debug, info, warn};

use super::tool_handler::FunctionCallInProgress;
use crate::{
    header_utils::ApiProvider,
    mcp_utils::{prepare_hosted_dispatch_args, DEFAULT_MAX_ITERATIONS},
    metrics::{metrics_labels, Metrics},
    openai::responses::{state_usage, utils},
    openai_bridge,
    openai_bridge::{
        extract_embedded_openai_responses, mcp_response_item_id, FormatRegistry, ResponseFormat,
        ResponseTransformer,
    },
    sse::{SseEncoder, SseSender},
    upstream_body::error_body_text,
    usage::UsageSink,
    worker::ExternalWorker,
};

pub(crate) struct ToolLoopState {
    /// Starts at 0; increments once per batch of tool calls the loop runs, not per call.
    iteration: usize,
    total_calls: usize,
    conversation_history: Vec<Value>,
    existing_mcp_list_tools_labels: HashSet<String>,
    mcp_call_items: Vec<Value>,
    streamed_item_indices: Vec<usize>,
    mcp_list_tools_items: Option<Vec<Value>>,
    history_in_payload: usize,
}

impl ToolLoopState {
    pub fn new(prior_mcp_list_tools_labels: Vec<String>) -> Self {
        let known_labels = prior_mcp_list_tools_labels
            .into_iter()
            .collect::<HashSet<_>>();

        Self {
            iteration: 0,
            total_calls: 0,
            conversation_history: Vec::new(),
            existing_mcp_list_tools_labels: known_labels,
            mcp_call_items: Vec::new(),
            streamed_item_indices: Vec::new(),
            mcp_list_tools_items: None,
            history_in_payload: 0,
        }
    }

    pub fn begin_iteration(&mut self) {
        self.iteration += 1;
    }

    /// Counts `calls` more calls and returns how many of all counted are over `limit`.
    pub fn count_calls(&mut self, calls: usize, limit: usize) -> usize {
        self.total_calls += calls;
        self.total_calls.saturating_sub(limit)
    }

    /// The `mcp_list_tools` items this loop announces, built once: one per session server that has
    /// none in the history the request continues, internal servers left out.
    pub fn mcp_list_tools_items(&mut self, session: &McpToolSession<'_>) -> &[Value] {
        self.mcp_list_tools_items.get_or_insert_with(|| {
            mcp_list_tools_bindings_to_emit(
                &self.existing_mcp_list_tools_labels,
                session.mcp_servers(),
            )
            .iter()
            .filter(|(server_label, _)| !session.is_internal_non_builtin_server_label(server_label))
            .map(|(server_label, server_key)| {
                openai_bridge::mcp_list_tools_json(session, server_label, server_key)
            })
            .collect()
        })
    }

    /// Move out the `mcp_list_tools` items of [`Self::mcp_list_tools_items`] for the response's
    /// final render, building them first when they are not built yet.
    pub fn take_mcp_list_tools_items(&mut self, session: &McpToolSession<'_>) -> Vec<Value> {
        self.mcp_list_tools_items(session);
        self.mcp_list_tools_items.take().unwrap_or_default()
    }

    fn take_output_prefix(&mut self, session: &McpToolSession<'_>, extra: usize) -> Vec<Value> {
        let list_tools_items = self.take_mcp_list_tools_items(session);
        let mut prefix =
            Vec::with_capacity(list_tools_items.len() + self.mcp_call_items.len() + extra);
        prefix.extend(list_tools_items);
        prefix.extend(
            self.mcp_call_items
                .iter()
                .filter(|item| !is_internal_mcp_response_item(item, session))
                .cloned(),
        );
        prefix
    }

    /// The calls recorded since the loop's payload last took them, each with its output: the next
    /// resume payload appends them.
    pub fn history_to_append(&mut self) -> &[Value] {
        let from = self.history_in_payload.min(self.conversation_history.len());
        self.history_in_payload = self.conversation_history.len();
        &self.conversation_history[from..]
    }

    fn executed_call_ids(&self) -> HashSet<&str> {
        self.conversation_history
            .iter()
            .filter(|item| {
                item.get("type").and_then(Value::as_str) == Some(ItemType::FUNCTION_CALL_OUTPUT)
            })
            .filter_map(|item| item.get("call_id").and_then(Value::as_str))
            .collect()
    }

    /// Records a call: its entries for resume payloads and its transformed output item, so it is
    /// not transformed again.
    pub fn record_call(
        &mut self,
        is_builtin_tool: bool,
        call_id: String,
        tool_name: String,
        args_json_str: String,
        output_str: String,
        transformed_item: Value,
    ) {
        let func_item = json!({
            "type": ItemType::FUNCTION_CALL,
            "call_id": call_id,
            "name": tool_name,
            "arguments": args_json_str
        });
        self.conversation_history.push(func_item);

        let output_item = json!({
            "type": ItemType::FUNCTION_CALL_OUTPUT,
            "call_id": call_id,
            "output": output_str
        });
        self.conversation_history.push(output_item);

        self.mcp_call_items.push(transformed_item);

        if is_builtin_tool {
            let openai_output_items = extract_openai_response_output_items(&output_str);
            if !openai_output_items.is_empty() {
                debug!(
                    call_id = %call_id,
                    extracted_items = openai_output_items.len(),
                    "Extracted intermediary OpenAI response items from MCP tool output"
                );
                self.mcp_call_items.extend(openai_output_items);
            }
        }
    }

    /// An upstream may close calls in another order than it opened them; the response lists them in
    /// stream order by the output index the client read.
    fn streamed_call_recorded(&mut self, output_index: usize) {
        let placed = self
            .streamed_item_indices
            .len()
            .min(self.mcp_call_items.len());
        let recorded = self.mcp_call_items.len() - placed;
        self.streamed_item_indices
            .resize(self.mcp_call_items.len(), output_index);
        let at = self.streamed_item_indices[..placed]
            .iter()
            .rposition(|&index| index <= output_index)
            .map_or(0, |last| last + 1);
        if at < placed {
            self.streamed_item_indices[at..].rotate_right(recorded);
            self.mcp_call_items[at..].rotate_right(recorded);
        }
    }

    /// Keeps a streamed item that the last turn's output lacks for the final response, placed by
    /// `output_index`, the index the client saw for it.
    pub fn retain_streamed_item(&mut self, output_index: usize, item: Value) {
        let at = self
            .streamed_item_indices
            .iter()
            .position(|&index| index > output_index)
            .unwrap_or(self.streamed_item_indices.len());
        self.streamed_item_indices.insert(at, output_index);
        self.mcp_call_items.insert(at, item);
    }
}

fn extract_openai_response_output_items(output_str: &str) -> Vec<Value> {
    let result = match serde_json::from_str::<Value>(output_str) {
        Ok(value) => value,
        _ => return Vec::new(),
    };

    extract_embedded_openai_responses(&result)
        .into_iter()
        .filter_map(build_message_from_openai_response)
        .collect()
}

fn build_message_from_openai_response(openai_response: Value) -> Option<Value> {
    let obj = openai_response.as_object()?;

    let content_value = obj.get("content")?;

    let content = match content_value {
        Value::Array(items) => items.clone(),
        Value::Object(_) => vec![content_value.clone()],
        _ => return None,
    };

    if content.is_empty() {
        return None;
    }

    Some(json!({
        "id": generate_id("msg"),
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": content
    }))
}

/// Returns false if the client disconnected during execution.
#[expect(
    clippy::too_many_arguments,
    reason = "The entry point keeps its flat signature for the streaming handler; the \
              per-request inputs are bundled into a `StreamingDispatch` once per batch \
              for the per-call step."
)]
pub(crate) async fn execute_streaming_tool_calls(
    pending_calls: Vec<FunctionCallInProgress>,
    session: &McpToolSession<'_>,
    format_registry: &FormatRegistry,
    tx: &SseSender,
    state: &mut ToolLoopState,
    sequence_number: &mut u64,
    model_id: &str,
    request_tools: &[ResponseTool],
    request_user: Option<&str>,
) -> bool {
    let dispatch = StreamingDispatch {
        session,
        format_registry,
        tx,
        model_id,
        request_tools,
        request_user,
    };
    for call in pending_calls {
        if call.name.is_empty() {
            warn!(
                "Skipping incomplete tool call: name is empty, args_len={}",
                call.arguments_buffer.len()
            );
            continue;
        }
        if !dispatch_streaming_call(call, &dispatch, state, sequence_number).await {
            return false;
        }
    }
    true
}

struct StreamingDispatch<'a> {
    session: &'a McpToolSession<'a>,
    format_registry: &'a FormatRegistry,
    tx: &'a SseSender,
    model_id: &'a str,
    request_tools: &'a [ResponseTool],
    request_user: Option<&'a str>,
}

async fn dispatch_streaming_call(
    call: FunctionCallInProgress,
    dispatch: &StreamingDispatch<'_>,
    state: &mut ToolLoopState,
    sequence_number: &mut u64,
) -> bool {
    let StreamingDispatch {
        session,
        format_registry,
        tx,
        model_id,
        request_tools,
        request_user,
    } = *dispatch;

    info!(
        "Executing tool call during streaming: {} ({})",
        call.name, call.call_id
    );

    let args_str = if call.arguments_buffer.is_empty() {
        "{}"
    } else {
        &call.arguments_buffer
    };

    let response_format = openai_bridge::lookup_tool_format(session, format_registry, &call.name);
    let server_label = session.resolve_tool_server_label(&call.name);

    let arguments = match prepared_arguments(args_str, response_format, request_tools, request_user)
    {
        Ok(v) => v,
        Err(e) => {
            warn!(tool = %call.name, error = %e, "Failed to parse tool arguments as JSON");
            let err_str = invalid_tool_arguments(&e);
            record_parse_failure(model_id, &call.name);
            let error_output = json!({ "error": &err_str });
            let mcp_call_item = streaming_call_item(
                build_transformed_mcp_call_item(
                    &error_output,
                    response_format,
                    &call.call_id,
                    &server_label,
                    &call.name,
                    &call.arguments_buffer,
                ),
                &call,
                response_format,
            );
            return close_streaming_call(
                call,
                mcp_call_item,
                error_output.to_string(),
                response_format,
                dispatch,
                state,
                sequence_number,
            )
            .await;
        }
    };

    if !send_tool_call_intermediate_event(tx, &call, response_format, sequence_number).await {
        return false;
    }

    debug!("Calling MCP tool '{}' with args: {}", call.name, arguments);
    let tool_output = session
        .execute_tool(ToolExecutionInput {
            call_id: call.call_id.clone(),
            tool_name: call.name.clone(),
            arguments,
        })
        .await;

    record_tool_metrics(model_id, &tool_output);

    let output_str = tool_output.output.to_string();
    let mcp_call_item = streaming_call_item(
        to_value(openai_bridge::transform_tool_output(
            &tool_output,
            response_format,
        ))
        .unwrap_or_else(|e| {
            warn!(tool = %call.name, error = %e, "Failed to convert item to Value");
            json!({})
        }),
        &call,
        response_format,
    );
    close_streaming_call(
        call,
        mcp_call_item,
        output_str,
        response_format,
        dispatch,
        state,
        sequence_number,
    )
    .await
}

fn streaming_call_item(
    mut item: Value,
    call: &FunctionCallInProgress,
    response_format: ResponseFormat,
) -> Value {
    if let Some(obj) = item.as_object_mut() {
        obj.insert(
            "id".to_string(),
            Value::String(stable_streaming_tool_item_id(call, response_format)),
        );
    }
    item
}

async fn close_streaming_call(
    call: FunctionCallInProgress,
    mcp_call_item: Value,
    output_str: String,
    response_format: ResponseFormat,
    dispatch: &StreamingDispatch<'_>,
    state: &mut ToolLoopState,
    sequence_number: &mut u64,
) -> bool {
    if !send_tool_call_completion_events(
        dispatch.tx,
        &call,
        &mcp_call_item,
        response_format,
        sequence_number,
    )
    .await
    {
        return false;
    }
    let output_index = call.effective_output_index();
    state.record_call(
        dispatch.session.is_builtin_tool(&call.name),
        call.call_id,
        call.name,
        call.arguments_buffer,
        output_str,
        mcp_call_item,
    );
    state.streamed_call_recorded(output_index);
    true
}

pub(crate) async fn skip_streaming_tool_calls(
    skipped: Vec<FunctionCallInProgress>,
    error: &str,
    session: &McpToolSession<'_>,
    format_registry: &FormatRegistry,
    tx: &SseSender,
    state: &mut ToolLoopState,
    sequence_number: &mut u64,
) -> bool {
    for call in skipped {
        let response_format =
            openai_bridge::lookup_tool_format(session, format_registry, &call.name);
        let server_label = session.resolve_tool_server_label(&call.name);
        let arguments = if call.arguments_buffer.is_empty() {
            "{}"
        } else {
            &call.arguments_buffer
        };
        let item_id = stable_streaming_tool_item_id(&call, response_format);
        let mut item = not_executed_tool_call_item(
            response_format,
            call.item_id.as_deref().unwrap_or(call.call_id.as_str()),
            &server_label,
            &call.name,
            arguments,
            error,
        );
        if let Some(obj) = item.as_object_mut() {
            obj.insert("id".to_string(), Value::String(item_id.clone()));
        }
        let output_index = call.effective_output_index();

        if response_format == ResponseFormat::Passthrough {
            let failed_payload = json!({
                "type": McpEvent::CALL_FAILED,
                "sequence_number": *sequence_number,
                "output_index": output_index,
                "item_id": item_id
            });
            *sequence_number += 1;
            let failed_event = format!(
                "event: {}\ndata: {}\n\n",
                McpEvent::CALL_FAILED,
                failed_payload
            );
            if tx.send(Ok(Bytes::from(failed_event))).await.is_err() {
                return false;
            }
        }

        let done_payload = json!({
            "type": OutputItemEvent::DONE,
            "sequence_number": *sequence_number,
            "output_index": output_index,
            "item": item
        });
        *sequence_number += 1;
        let done_event = format!(
            "event: {}\ndata: {}\n\n",
            OutputItemEvent::DONE,
            done_payload
        );
        if tx.send(Ok(Bytes::from(done_event))).await.is_err() {
            return false;
        }

        state.retain_streamed_item(output_index, item);
    }
    true
}

pub(crate) async fn close_streaming_open_items(
    open_items: Vec<(usize, Value)>,
    tx: &SseSender,
    state: &mut ToolLoopState,
    sequence_number: &mut u64,
) -> bool {
    for (output_index, item) in open_items {
        let done_payload = json!({
            "type": OutputItemEvent::DONE,
            "sequence_number": *sequence_number,
            "output_index": output_index,
            "item": item
        });
        *sequence_number += 1;
        let done_event = format!(
            "event: {}\ndata: {}\n\n",
            OutputItemEvent::DONE,
            done_payload
        );
        if tx.send(Ok(Bytes::from(done_event))).await.is_err() {
            return false;
        }

        state.retain_streamed_item(output_index, item);
    }
    true
}

pub(crate) fn prepare_mcp_tools_as_functions(payload: &mut Value, session: &McpToolSession<'_>) {
    let Some(obj) = payload.as_object_mut() else {
        return;
    };

    let mut retained_tools: Vec<Value> = Vec::new();
    if let Some(v) = obj.get_mut("tools") {
        if let Some(arr) = v.as_array_mut() {
            retained_tools = arr
                .drain(..)
                .filter(|item| {
                    item.get("type")
                        .and_then(|v| v.as_str())
                        .map(|s| s == ItemType::FUNCTION)
                        .unwrap_or(false)
                })
                .collect();
        }
    }

    let session_tools = openai_bridge::function_tools_json(session);
    let mut tools_json = Vec::with_capacity(retained_tools.len() + session_tools.len());
    tools_json.append(&mut retained_tools);
    tools_json.extend(session_tools);

    if !tools_json.is_empty() {
        let tool_choice = remap_tool_choice_for_functions(obj.get("tool_choice"), &tools_json);
        obj.insert("tools".to_string(), Value::Array(tools_json));
        obj.insert("tool_choice".to_string(), tool_choice);
    }
}

fn remap_tool_choice_for_functions(tool_choice: Option<&Value>, tools: &[Value]) -> Value {
    let selected = match tool_choice {
        Some(Value::String(choice)) => return Value::String(choice.clone()),
        Some(choice) if choice.is_object() => {
            choice.get("name").and_then(Value::as_str).or_else(|| {
                choice
                    .get("type")
                    .and_then(Value::as_str)
                    .filter(|choice_type| *choice_type != ItemType::FUNCTION)
            })
        }
        _ => None,
    };

    match selected {
        Some(name)
            if tools
                .iter()
                .any(|tool| utils::function_tool_name(tool) == Some(name)) =>
        {
            json!({ "type": ItemType::FUNCTION, "name": name })
        }
        _ => Value::String("auto".to_string()),
    }
}

pub(crate) fn resume_payload_in_place(
    payload: &mut Value,
    new_history: &[Value],
    is_streaming: bool,
) -> Result<(), String> {
    let obj = payload
        .as_object_mut()
        .ok_or_else(|| "payload not an object".to_string())?;

    // The input is taken out in place, since a removal would move the last key into its slot under
    // the crate's ordered maps; the insert below fills the slot again.
    let mut input_array = match obj.get_mut("input").map(Value::take) {
        Some(Value::Array(items)) => items,
        Some(Value::String(text)) => vec![json!({
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": text }]
        })],
        _ => return Err("payload input is neither a string nor an item list".to_string()),
    };

    input_array.extend_from_slice(new_history);
    obj.insert("input".to_string(), Value::Array(input_array));

    if obj
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
    {
        // The tool call already happened; "auto" lets the model answer
        // instead of looping a preserved "required" until the call limit.
        obj.insert("tool_choice".to_string(), Value::String("auto".to_string()));
    }

    obj.insert("stream".to_string(), Value::Bool(is_streaming));
    obj.insert("store".to_string(), Value::Bool(false));

    Ok(())
}

pub(crate) async fn send_mcp_list_tools_events(
    tx: &SseSender,
    enc: &mut SseEncoder,
    item: &Value,
    output_index: usize,
    sequence_number: &mut u64,
) -> bool {
    let item_id = item.get("id").and_then(Value::as_str).unwrap_or("");
    let server_label = item
        .get("server_label")
        .and_then(Value::as_str)
        .unwrap_or("");

    let event1_payload = json!({
        "type": OutputItemEvent::ADDED,
        "sequence_number": *sequence_number,
        "output_index": output_index,
        "item": {
            "type": ItemType::MCP_LIST_TOOLS,
            "id": item_id,
            "server_label": server_label,
            "tools": []
        }
    });
    *sequence_number += 1;
    let event1 = format!(
        "event: {}\ndata: {}\n\n",
        OutputItemEvent::ADDED,
        event1_payload
    );
    if tx.send(Ok(Bytes::from(event1))).await.is_err() {
        return false; // Client disconnected
    }

    let event2_payload = json!({
        "type": McpEvent::LIST_TOOLS_IN_PROGRESS,
        "sequence_number": *sequence_number,
        "output_index": output_index,
        "item_id": item_id
    });
    *sequence_number += 1;
    let event2 = format!(
        "event: {}\ndata: {}\n\n",
        McpEvent::LIST_TOOLS_IN_PROGRESS,
        event2_payload
    );
    if tx.send(Ok(Bytes::from(event2))).await.is_err() {
        return false;
    }

    let event3_type = if item.get("error").is_some_and(|error| !error.is_null()) {
        McpEvent::LIST_TOOLS_FAILED
    } else {
        McpEvent::LIST_TOOLS_COMPLETED
    };
    let event3_payload = json!({
        "type": event3_type,
        "sequence_number": *sequence_number,
        "output_index": output_index,
        "item_id": item_id
    });
    *sequence_number += 1;
    let event3 = format!("event: {event3_type}\ndata: {event3_payload}\n\n");
    if tx.send(Ok(Bytes::from(event3))).await.is_err() {
        return false;
    }

    let event4_payload = OutputItemEventPayload {
        event_type: OutputItemEvent::DONE,
        sequence_number: *sequence_number,
        output_index,
        item,
    };
    *sequence_number += 1;
    let event4 = match enc.encode_event(OutputItemEvent::DONE, &event4_payload) {
        Ok(bytes) => bytes,
        Err(error) => {
            warn!(
                "failed to encode the list-tools done event via SseEncoder, falling back: {error}"
            );
            Bytes::from(format!(
                "event: {}\ndata: {}\n\n",
                OutputItemEvent::DONE,
                json!({
                    "type": OutputItemEvent::DONE,
                    "sequence_number": event4_payload.sequence_number,
                    "output_index": output_index,
                    "item": item
                })
            ))
        }
    };
    tx.send(Ok(event4)).await.is_ok()
}

#[derive(Serialize)]
struct OutputItemEventPayload<'a> {
    #[serde(rename = "type")]
    event_type: &'static str,
    sequence_number: u64,
    output_index: usize,
    item: &'a Value,
}

async fn send_tool_call_intermediate_event(
    tx: &SseSender,
    call: &FunctionCallInProgress,
    response_format: ResponseFormat,
    sequence_number: &mut u64,
) -> bool {
    let Some(event_type) = openai_bridge::descriptor(response_format).searching_event else {
        return true;
    };

    let effective_output_index = call.effective_output_index();

    let item_id = stable_streaming_tool_item_id(call, response_format);

    let event_payload = json!({
        "type": event_type,
        "sequence_number": *sequence_number,
        "output_index": effective_output_index,
        "item_id": item_id
    });
    *sequence_number += 1;

    let event = format!("event: {event_type}\ndata: {event_payload}\n\n");
    tx.send(Ok(Bytes::from(event))).await.is_ok()
}

async fn send_tool_call_completion_events(
    tx: &SseSender,
    call: &FunctionCallInProgress,
    tool_call_item: &Value,
    response_format: ResponseFormat,
    sequence_number: &mut u64,
) -> bool {
    let effective_output_index = call.effective_output_index();
    let item_id = stable_streaming_tool_item_id(call, response_format);

    // The closing event comes from the item's `type`, which may have been re-tagged after dispatch;
    // a failed `mcp_call` has a sub-event of its own.
    let item_type = tool_call_item
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let failed_mcp_call = item_type == ItemType::MCP_CALL
        && tool_call_item.get("status").and_then(|v| v.as_str()) == Some("failed");
    let close_event_type: &str = if failed_mcp_call {
        McpEvent::CALL_FAILED
    } else {
        openai_bridge::format_from_type_str(item_type)
            .map(|f| openai_bridge::descriptor(f).completed_event)
            .unwrap_or_else(|| openai_bridge::descriptor(response_format).completed_event)
    };

    let close_payload = json!({
        "type": close_event_type,
        "sequence_number": *sequence_number,
        "output_index": effective_output_index,
        "item_id": item_id
    });
    *sequence_number += 1;

    let close_event = format!("event: {close_event_type}\ndata: {close_payload}\n\n");
    if tx.send(Ok(Bytes::from(close_event))).await.is_err() {
        return false;
    }

    let done_payload = json!({
        "type": OutputItemEvent::DONE,
        "sequence_number": *sequence_number,
        "output_index": effective_output_index,
        "item": tool_call_item
    });
    *sequence_number += 1;

    let done_event = format!(
        "event: {}\ndata: {}\n\n",
        OutputItemEvent::DONE,
        done_payload
    );
    tx.send(Ok(Bytes::from(done_event))).await.is_ok()
}

fn stable_streaming_tool_item_id(
    call: &FunctionCallInProgress,
    response_format: ResponseFormat,
) -> String {
    let source_id = call.item_id.as_deref().unwrap_or(call.call_id.as_str());

    if response_format == ResponseFormat::Passthrough {
        mcp_response_item_id(source_id)
    } else {
        let prefix = openai_bridge::descriptor(response_format).id_prefix;
        normalize_tool_item_id_with_prefix(source_id, prefix)
    }
}

fn normalize_tool_item_id_with_prefix(source_id: &str, prefix: &str) -> String {
    let prefix_with_underscore = format!("{prefix}_");
    if source_id.starts_with(&prefix_with_underscore) {
        return source_id.to_string();
    }

    source_id
        .strip_prefix("fc_")
        .or_else(|| source_id.strip_prefix("call_"))
        .map(|stripped| format!("{prefix_with_underscore}{stripped}"))
        .unwrap_or_else(|| format!("{prefix_with_underscore}{source_id}"))
}

fn non_streaming_tool_item_id_source(item_id: &str, response_format: ResponseFormat) -> String {
    if response_format == ResponseFormat::Passthrough {
        item_id.to_string()
    } else {
        // Hosted-builtin formats strip the upstream function-call prefix; the
        // bridge's success builders re-add the format-specific prefix.
        item_id
            .strip_prefix("fc_")
            .or_else(|| item_id.strip_prefix("call_"))
            .unwrap_or(item_id)
            .to_string()
    }
}

fn approval_request_item_id_source(item_id: &str) -> String {
    normalize_tool_item_id_with_prefix(item_id, "mcpr")
}

pub(crate) fn mcp_list_tools_bindings_to_emit(
    existing_labels: &HashSet<String>,
    bindings: &[McpServerBinding],
) -> Vec<(String, String)> {
    bindings
        .iter()
        .filter(|binding| !existing_labels.contains(&binding.label))
        .map(|binding| (binding.label.clone(), binding.server_key.clone()))
        .collect()
}

pub(crate) fn inject_mcp_metadata_last(
    response: &mut Value,
    state: &mut ToolLoopState,
    session: &McpToolSession<'_>,
) {
    let prefix = state.take_output_prefix(session, 0);
    inject_mcp_output_prefix(response, prefix);
}

fn inject_mcp_output_prefix(response: &mut Value, prefix: Vec<Value>) {
    if let Some(output_array) = response.get_mut("output").and_then(|v| v.as_array_mut()) {
        output_array.retain(|item| {
            item.get("type").and_then(|t| t.as_str()) != Some(ItemType::MCP_LIST_TOOLS)
        });
        output_array.splice(0..0, prefix);
    } else if let Some(obj) = response.as_object_mut() {
        obj.insert("output".to_string(), Value::Array(prefix));
    }
}

fn build_approval_response(
    mut response: Value,
    mut state: ToolLoopState,
    session: &McpToolSession<'_>,
    original_body: &ResponsesRequest,
    approval_item: Value,
) -> Result<Value, String> {
    let obj = response
        .as_object_mut()
        .ok_or_else(|| "response not an object".to_string())?;
    obj.insert("status".to_string(), Value::String("completed".to_string()));

    match obj.get_mut("output").and_then(|v| v.as_array_mut()) {
        Some(output_array) => {
            let retained_items = retained_output_items(output_array, original_body);
            let prefix = approval_prefix_items(&mut state, session, approval_item);

            output_array.clear();
            output_array.extend(prefix);
            output_array.extend(retained_items);
        }
        None => {
            let output_items = approval_prefix_items(&mut state, session, approval_item);
            obj.insert("output".to_string(), Value::Array(output_items));
        }
    }

    Ok(response)
}

fn request_function_names(original_body: &ResponsesRequest) -> HashSet<&str> {
    original_body
        .tools
        .as_deref()
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| match tool {
                    ResponseTool::Function(function_tool) => {
                        Some(function_tool.function.name.as_str())
                    }
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A call for a client function is never the session's; the loop ends behind the upstream turn that
/// holds it, since that call waits for the client's answer.
pub(crate) fn client_function_names<'a>(
    original_body: &'a ResponsesRequest,
    session: &McpToolSession<'_>,
) -> HashSet<&'a str> {
    let mut names = request_function_names(original_body);
    names.retain(|name| !session.has_exposed_tool(name));
    names
}

fn client_call_response(
    mut response: Value,
    mut state: ToolLoopState,
    session: &McpToolSession<'_>,
    original_body: &ResponsesRequest,
) -> Value {
    if state.total_calls > 0 {
        if let Some(output_array) = response.get_mut("output").and_then(Value::as_array_mut) {
            let retained_items = client_call_output_items(output_array, original_body, session);
            *output_array = retained_items;
        }
        inject_mcp_metadata_last(&mut response, &mut state, session);
    }
    response
}

pub(crate) fn retained_output_items(
    output_array: &[Value],
    original_body: &ResponsesRequest,
) -> Vec<Value> {
    without_other_function_calls(output_array, &request_function_names(original_body))
}

pub(crate) fn client_call_output_items(
    output_array: &[Value],
    original_body: &ResponsesRequest,
    session: &McpToolSession<'_>,
) -> Vec<Value> {
    without_other_function_calls(output_array, &client_function_names(original_body, session))
}

fn without_other_function_calls(output_array: &[Value], kept_names: &HashSet<&str>) -> Vec<Value> {
    output_array
        .iter()
        .filter(|item| {
            let item_type = item.get("type").and_then(|value| value.as_str());
            if !item_type.is_some_and(is_function_call_type) {
                return true;
            }

            item.get("name")
                .and_then(|value| value.as_str())
                .is_some_and(|name| kept_names.contains(name))
        })
        .cloned()
        .collect()
}

fn approval_prefix_items(
    state: &mut ToolLoopState,
    session: &McpToolSession<'_>,
    approval_item: Value,
) -> Vec<Value> {
    let mut prefix = state.take_output_prefix(session, 1);
    if !is_internal_mcp_response_item(&approval_item, session) {
        prefix.push(approval_item);
    }
    prefix
}

pub(crate) struct ToolLoopExecutionContext<'a> {
    pub original_body: &'a ResponsesRequest,
    pub existing_mcp_list_tools_labels: &'a [String],
    pub session: &'a McpToolSession<'a>,
    pub format_registry: &'a FormatRegistry,
    pub usage: Option<&'a UsageSink>,
}

pub(crate) async fn execute_tool_loop(
    worker: &dyn ExternalWorker,
    url: &str,
    headers: Option<&HeaderMap>,
    initial_payload: Value,
    tool_loop_ctx: ToolLoopExecutionContext<'_>,
) -> Result<Value, String> {
    let ToolLoopExecutionContext {
        original_body,
        existing_mcp_list_tools_labels,
        session,
        format_registry,
        usage,
    } = tool_loop_ctx;

    let mut state = ToolLoopState::new(existing_mcp_list_tools_labels.to_vec());
    let max_tool_calls = original_body.max_tool_calls.map(|n| n as usize);
    let client_functions = client_function_names(original_body, session);
    let mut current_payload = initial_payload;

    info!(
        "Starting tool loop: max_tool_calls={:?}, max_iterations={}",
        max_tool_calls, DEFAULT_MAX_ITERATIONS
    );
    let provider = ApiProvider::for_model(worker, &original_body.model, url);
    let auth_header = provider.extract_auth_header(headers, worker.api_key());

    loop {
        // Re-fetch on each upstream round so TLS rotations that land while a
        // tool executes take effect on the next POST.
        let client = worker.http_client();
        let (response_json, function_calls) = match upstream_round(
            &client,
            url,
            &provider,
            auth_header.as_ref(),
            &current_payload,
            usage,
        )
        .await?
        {
            Round::Done(mut response_json) => {
                info!(
                    "Tool loop completed: {} iterations, {} total calls",
                    state.iteration, state.total_calls
                );
                if state.total_calls > 0 {
                    inject_mcp_metadata_last(&mut response_json, &mut state, session);
                }
                return Ok(response_json);
            }
            Round::Calls(response_json, function_calls) => (response_json, function_calls),
        };

        let round_calls = function_calls.len();
        let function_calls = if client_functions.is_empty() {
            function_calls
        } else {
            function_calls
                .into_iter()
                .filter(|call| !client_functions.contains(call.name.as_str()))
                .collect()
        };
        let waits_for_client = function_calls.len() != round_calls;
        if function_calls.is_empty() {
            return Ok(client_call_response(
                response_json,
                state,
                session,
                original_body,
            ));
        }

        state.begin_iteration();
        Metrics::record_mcp_tool_iteration(&original_body.model);

        info!(
            "Tool loop iteration {}: {} function call(s) detected",
            state.iteration,
            function_calls.len()
        );

        let effective_limit = match max_tool_calls {
            Some(user_max) => user_max.min(DEFAULT_MAX_ITERATIONS),
            None => DEFAULT_MAX_ITERATIONS,
        };

        for call in function_calls {
            if state.count_calls(1, effective_limit) > 0 {
                warn!(
                    "Reached tool call limit ({}) after {} calls",
                    effective_limit, state.total_calls
                );
                return build_incomplete_response(
                    response_json,
                    state,
                    TOOL_CALL_LIMIT_REASON,
                    session,
                    format_registry,
                    original_body,
                );
            }
            if let Some(approval_item) =
                dispatch_call(call, &mut state, session, format_registry, original_body).await
            {
                return build_approval_response(
                    response_json,
                    state,
                    session,
                    original_body,
                    approval_item,
                );
            }
        }

        if waits_for_client {
            return Ok(client_call_response(
                response_json,
                state,
                session,
                original_body,
            ));
        }

        resume_payload_in_place(&mut current_payload, state.history_to_append(), false)?;
    }
}

pub(crate) const TOOL_CALL_LIMIT_REASON: &str = "max_tool_calls";
pub(crate) const NOT_EXECUTED_AT_TOOL_CALL_LIMIT: &str =
    "Not executed - response stopped due to limit";
pub(crate) const NOT_EXECUTED_AT_STREAM_BREAK: &str =
    "Not executed - the upstream stream ended before this call was complete";

/// The item of a call the loop did not run, in the call's own format, in both modes: an `mcp_call`
/// that `failed` with `error` ([`NOT_EXECUTED_AT_TOOL_CALL_LIMIT`] or
/// [`NOT_EXECUTED_AT_STREAM_BREAK`]), or, for a tool answered in a hosted format, the item type the
/// stream announces for the call (`web_search_call`, ...) with the status `failed`. Its id is
/// derived from the call's, as an executed call's is.
fn not_executed_tool_call_item(
    response_format: ResponseFormat,
    item_id_source: &str,
    server_label: &str,
    tool_name: &str,
    arguments: &str,
    error: &str,
) -> Value {
    if response_format == ResponseFormat::Passthrough {
        let mut item =
            build_mcp_call_item(tool_name, arguments, "", server_label, false, Some(error));
        if let Some(obj) = item.as_object_mut() {
            obj.insert(
                "id".to_string(),
                Value::String(mcp_response_item_id(item_id_source)),
            );
        }
        return item;
    }
    let mut item = build_transformed_mcp_call_item(
        &json!({ "error": error }),
        response_format,
        item_id_source,
        server_label,
        tool_name,
        arguments,
    );
    if let Some(obj) = item.as_object_mut() {
        obj.insert("status".to_string(), Value::String("failed".to_string()));
    }
    item
}

enum Round {
    Done(Value),
    Calls(Value, Vec<ExtractedFunctionCall>),
}

async fn upstream_round(
    client: &reqwest::Client,
    url: &str,
    provider: &ApiProvider,
    auth_header: Option<&HeaderValue>,
    payload: &Value,
    usage: Option<&UsageSink>,
) -> Result<Round, String> {
    let request_builder = client.post(url).json(payload);
    let request_builder = provider.apply_headers(request_builder, auth_header);

    let response = request_builder
        .send()
        .await
        .map_err(|e| format!("upstream request failed: {}", e.without_url()))?;

    if !response.status().is_success() {
        let status = response.status();
        let body = error_body_text(response).await;
        return Err(format!("upstream error {status}: {body}"));
    }

    let response_json = response
        .json::<Value>()
        .await
        .map_err(|e| format!("parse response: {}", e.without_url()))?;

    state_usage(usage, &response_json);
    let function_calls = extract_function_calls(&response_json);
    if function_calls.is_empty() {
        return Ok(Round::Done(response_json));
    }
    Ok(Round::Calls(response_json, function_calls))
}

async fn dispatch_call(
    call: ExtractedFunctionCall,
    state: &mut ToolLoopState,
    session: &McpToolSession<'_>,
    format_registry: &FormatRegistry,
    original_body: &ResponsesRequest,
) -> Option<Value> {
    let response_format = openai_bridge::lookup_tool_format(session, format_registry, &call.name);
    let server_label = session.resolve_tool_server_label(&call.name);
    let tool_item_id = non_streaming_tool_item_id_source(&call.item_id, response_format);
    let arguments = match prepared_arguments(
        &call.arguments,
        response_format,
        original_body.tools.as_deref().unwrap_or(&[]),
        original_body.user.as_deref(),
    ) {
        Ok(v) => v,
        Err(e) => {
            warn!(tool = %call.name, error = %e, "Failed to parse tool arguments as JSON");
            let error_output = invalid_tool_arguments(&e);
            let error_json = json!({ "error": &error_output });
            let transformed_item = build_transformed_mcp_call_item(
                &error_json,
                response_format,
                &tool_item_id,
                &server_label,
                &call.name,
                &call.arguments,
            );

            record_parse_failure(&original_body.model, &call.name);

            state.record_call(
                session.is_builtin_tool(&call.name),
                call.call_id,
                call.name,
                call.arguments,
                error_json.to_string(),
                transformed_item,
            );
            return None;
        }
    };

    let effective_arguments =
        serde_json::to_string(&arguments).unwrap_or_else(|_| call.arguments.clone());

    debug!(
        "Calling MCP tool '{}' with args: {}",
        call.name, effective_arguments
    );
    let tool_result = session
        .execute_tool_result(ToolExecutionInput {
            call_id: call.call_id.clone(),
            tool_name: call.name.clone(),
            arguments,
        })
        .await;

    let approval_request_id = approval_request_item_id_source(&call.item_id);

    let tool_output = match tool_result {
        ToolExecutionResult::Executed(tool_output) => tool_output,
        ToolExecutionResult::PendingApproval(pending) => {
            return Some(build_mcp_approval_request_item(
                &approval_request_id,
                &pending.tool_name,
                &effective_arguments,
                &server_label,
            ));
        }
    };

    record_tool_metrics(&original_body.model, &tool_output);

    let output_str = tool_output.output.to_string();
    let transformed_item = build_transformed_mcp_call_item(
        &tool_output.output,
        response_format,
        &tool_item_id,
        &server_label,
        &call.name,
        // The post-merge string, so the client-visible item describes what was dispatched, not the
        // model's arguments.
        &effective_arguments,
    );

    state.record_call(
        session.is_builtin_tool(&call.name),
        call.call_id,
        call.name,
        call.arguments,
        output_str,
        transformed_item,
    );
    None
}

/// A non-object payload is coerced to `{}` before the merge, since the merge is a no-op on scalars
/// and arrays and caller-declared hosted-tool config must not be dropped.
fn prepared_arguments(
    raw: &str,
    response_format: ResponseFormat,
    request_tools: &[ResponseTool],
    request_user: Option<&str>,
) -> Result<Value, serde_json::Error> {
    let mut arguments: Value = serde_json::from_str(raw)?;
    if !matches!(arguments, Value::Object(_)) {
        arguments = json!({});
    }
    prepare_hosted_dispatch_args(&mut arguments, response_format, request_tools, request_user);
    Ok(arguments)
}

fn invalid_tool_arguments(e: &serde_json::Error) -> String {
    format!("Invalid tool arguments: {e}")
}

fn record_parse_failure(model_id: &str, tool_name: &str) {
    Metrics::record_mcp_tool_call(model_id, tool_name, metrics_labels::RESULT_ERROR);
}

fn record_tool_metrics(model_id: &str, tool_output: &smg_mcp::ToolExecutionOutput) {
    Metrics::record_mcp_tool_duration(model_id, &tool_output.tool_name, tool_output.duration);
    Metrics::record_mcp_tool_call(
        model_id,
        &tool_output.tool_name,
        if tool_output.is_error {
            metrics_labels::RESULT_ERROR
        } else {
            metrics_labels::RESULT_SUCCESS
        },
    );
}

fn build_incomplete_response(
    mut response: Value,
    mut state: ToolLoopState,
    reason: &str,
    session: &McpToolSession<'_>,
    format_registry: &FormatRegistry,
    original_body: &ResponsesRequest,
) -> Result<Value, String> {
    let obj = response
        .as_object_mut()
        .ok_or_else(|| "response not an object".to_string())?;

    // Set status to completed (not failed - partial success)
    obj.insert("status".to_string(), Value::String("completed".to_string()));

    obj.insert(
        "incomplete_details".to_string(),
        json!({ "reason": reason }),
    );

    let user_function_names = request_function_names(original_body);

    // A turn the allowance cut in two renders the calls this loop ran once.
    let executed_call_ids = state.executed_call_ids();

    if let Some(output_array) = obj.get_mut("output").and_then(|v| v.as_array_mut()) {
        let mut incomplete_items = Vec::new();
        for item in output_array.iter() {
            let item_type = item.get("type").and_then(|t| t.as_str());
            if item_type.is_some_and(is_function_call_type) {
                let tool_name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                if user_function_names.contains(tool_name) {
                    continue;
                }
                let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                if executed_call_ids.contains(call_id) {
                    continue;
                }
                let args = item
                    .get("arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");

                let response_format =
                    openai_bridge::lookup_tool_format(session, format_registry, tool_name);
                let item_id = item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .or_else(|| item.get("call_id").and_then(|v| v.as_str()))
                    .unwrap_or("");
                let resolved_label = session.resolve_tool_server_label(tool_name);
                incomplete_items.push(not_executed_tool_call_item(
                    response_format,
                    &non_streaming_tool_item_id_source(item_id, response_format),
                    &resolved_label,
                    tool_name,
                    args,
                    NOT_EXECUTED_AT_TOOL_CALL_LIMIT,
                ));
            }
        }

        let retained = retained_output_items(output_array, original_body);
        output_array.clear();
        output_array.extend(retained);

        if state.total_calls > 0 || !incomplete_items.is_empty() {
            let mut prefix = state.take_output_prefix(session, incomplete_items.len());
            prefix.extend(
                incomplete_items
                    .into_iter()
                    .filter(|item| !is_internal_mcp_response_item(item, session)),
            );
            output_array.splice(0..0, prefix);
        }
    }

    if let Some(metadata_val) = obj.get_mut("metadata") {
        if let Some(metadata_obj) = metadata_val.as_object_mut() {
            if let Some(mcp_val) = metadata_obj.get_mut("mcp") {
                if let Some(mcp_obj) = mcp_val.as_object_mut() {
                    mcp_obj.insert(
                        "truncation_warning".to_string(),
                        Value::String(format!(
                            "Loop terminated at {} iterations, {} total calls (reason: {})",
                            state.iteration, state.total_calls, reason
                        )),
                    );
                }
            }
        }
    }

    Ok(response)
}

fn is_internal_mcp_response_item(item: &Value, session: &McpToolSession<'_>) -> bool {
    let matches_internal_server = item
        .get("server_label")
        .and_then(|value| value.as_str())
        .is_some_and(|server_label| session.is_internal_non_builtin_server_label(server_label));

    match item.get("name").and_then(|value| value.as_str()) {
        Some(name) if session.has_exposed_tool(name) => session.is_internal_non_builtin_tool(name),
        _ => matches_internal_server,
    }
}

fn build_mcp_call_item(
    tool_name: &str,
    arguments: &str,
    output: &str,
    server_label: &str,
    success: bool,
    error: Option<&str>,
) -> Value {
    json!({
        "id": generate_id("mcp"),
        "type": ItemType::MCP_CALL,
        "status": if success { "completed" } else { "failed" },
        "approval_request_id": Value::Null,
        "arguments": arguments,
        "error": error.map(McpToolCallError::execution),
        "name": tool_name,
        "output": output,
        "server_label": server_label
    })
}

fn build_mcp_approval_request_item(
    approval_request_id: &str,
    tool_name: &str,
    arguments: &str,
    server_label: &str,
) -> Value {
    json!({
        "id": approval_request_id,
        "type": "mcp_approval_request",
        "arguments": arguments,
        "name": tool_name,
        "server_label": server_label,
    })
}

fn build_transformed_mcp_call_item(
    output: &Value,
    response_format: ResponseFormat,
    tool_item_id: &str,
    server_label: &str,
    tool_name: &str,
    arguments: &str,
) -> Value {
    let output_item = ResponseTransformer::transform(
        output,
        response_format,
        tool_item_id,
        server_label,
        tool_name,
        arguments,
    );
    to_value(&output_item).unwrap_or_else(|e| {
        warn!(tool = %tool_name, error = %e, "Failed to serialize transformed output item");
        json!({})
    })
}

struct ExtractedFunctionCall {
    pub call_id: String,
    pub item_id: String,
    pub name: String,
    pub arguments: String,
}

fn extract_function_calls(resp: &Value) -> Vec<ExtractedFunctionCall> {
    let Some(output) = resp.get("output").and_then(|v| v.as_array()) else {
        return Vec::new();
    };

    let mut calls = Vec::with_capacity(4);
    for item in output {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(t) = obj.get("type").and_then(|v| v.as_str()) else {
            continue;
        };
        if !is_function_call_type(t) {
            continue;
        }

        let call_id = obj.get("call_id").and_then(|v| v.as_str());
        let item_id = obj.get("id").and_then(|v| v.as_str()).or(call_id);
        let name = obj.get("name").and_then(|v| v.as_str());
        let arguments = obj.get("arguments").and_then(|v| v.as_str());

        if let (Some(call_id), Some(item_id), Some(name), Some(arguments)) =
            (call_id, item_id, name, arguments)
        {
            calls.push(ExtractedFunctionCall {
                call_id: call_id.to_string(),
                item_id: item_id.to_string(),
                name: name.to_string(),
                arguments: arguments.to_string(),
            });
        }
    }

    calls
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/mcp/tool_loop/tests.rs"]
mod tests;
