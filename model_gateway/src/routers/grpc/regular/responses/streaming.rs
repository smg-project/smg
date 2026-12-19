//! Both Responses streams use the emitter's items and IDs for the terminal event and any record.
//! Close open items before building the record. A failed generation leaves unfinished items in
//! progress. Build the record before the terminal event drains the items. Skip it for unstored
//! foreground streams. Stored foreground streams wait for the write before sending the terminal
//! event so a failed write can yield `response.failed` instead of promising retrieval or
//! continuation. A generation error takes precedence over a write error.
//! If `close_items` fails after the read loop, the non-MCP stream returns before the write.
//! The MCP loop defers the error so a disconnect cannot prevent the stored foreground write.
//!
//! Background clients poll the queued ID. Write after the terminal event so storage failures
//! cannot fail the stream. Stored background responses can retry the write. A detached relay
//! keeps the work alive after disconnect. Both tasks share the request by `Arc` and return
//! transform or loop errors after attempting an SSE error frame so the runner can record them.
//!
//! Each chat generation gets its own tenant charge ID. The chat body settles the reservation
//! with engine counts at stream end. A refused or failed start keeps the debit.

use std::{
    borrow::Cow,
    collections::HashMap,
    fmt,
    marker::PhantomData,
    ops::Deref,
    sync::{Arc, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    body::{Body, BodyDataStream},
    response::Response,
};
use bytes::Bytes;
use futures_util::{future::OptionFuture, StreamExt};
use memchr::memmem;
use openai_protocol::{
    chat::{
        ChatChoice, ChatCompletionMessage, ChatCompletionRequest, ChatCompletionResponse,
        ChatCompletionStreamResponse,
    },
    common::{FunctionCallResponse, ToolCall, ToolCallDelta, Usage},
    event_types::McpEvent,
    responses::{ResponseTool, ResponseUsage, ResponsesRequest},
};
use serde::{
    de::{Deserializer, IgnoredAny, SeqAccess, Visitor},
    Deserialize,
};
use serde_json::{json, Value};
use smg_data_connector::{
    ConversationItemStorage, ConversationStorage, RequestContext as StorageRequestContext,
    ResponseStorage,
};
use smg_mcp::{McpServerBinding, McpToolSession, ToolExecutionInput};
use tracing::{debug, trace, warn};
use uuid::Uuid;

use super::{
    common::{
        build_next_request, convert_mcp_tools_to_chat_tools, dispatch_arguments,
        has_unfinished_mcp_call, partition_tool_calls, prepare_tool_choice, record_mcp_call,
        take_all_tool_calls_from_chat, thought_key_beside_calls, ExtractedToolCall,
        McpToolCallLimit, ResponsesCallContext, ToolLoopState,
    },
    conversions,
};
use crate::{
    middleware::{ReportedRefusal, RequestStarted},
    observability::metrics::Metrics,
    routers::{
        common::{
            mcp_utils::DEFAULT_MAX_ITERATIONS,
            openai_bridge::{self, FormatRegistry, ResponseFormat},
            placement::IssuedHeader,
            sse::{sse_channel, SseSender},
        },
        error,
        grpc::{
            common::{
                responses::{
                    await_stream_startup, build_sse_response, persist_response_if_needed,
                    signal_stream_startup, stored_foreground, stream_startup_channel,
                    streaming::{
                        attach_mcp_server_label, with_issued_session, ChatChunkParts,
                        ResponseStreamEventEmitter, StreamStartupSender, ToolCallParts,
                    },
                    writes_record, BackgroundStream, ResponsesContext,
                },
                stages::{iteration_charge, RateLimitCell},
            },
            proto_wrapper::ClientGone,
            utils,
        },
    },
};

pub(super) async fn convert_chat_stream_to_responses_stream(
    ctx: &ResponsesContext,
    chat_request: Arc<ChatCompletionRequest>,
    effective_tools: Option<Vec<ResponseTool>>,
    params: ResponsesCallContext,
    original_request: &Arc<ResponsesRequest>,
    background: Option<BackgroundStream>,
) -> Response {
    debug!("Converting chat SSE stream to responses SSE format");
    let response_id = params.response_id;
    let tenant = crate::tenant::storage_tenant(&params.tenant_request_meta);

    let reservation = Arc::new(RateLimitCell::new());
    let chat_response = ctx
        .pipeline
        .execute_chat(
            chat_request,
            params.headers,
            params.model_id,
            ctx.components.clone(),
            Some(iteration_charge(&params.tenant_request_meta)),
            Some(reservation.clone()),
            None,
            // Check status before forwarding, so no startup barrier is needed.
            None,
        )
        .await;

    if !chat_response.status().is_success() {
        reservation.close_unsettled().await;
        return chat_response;
    }

    // Keep the placement policy's header before consuming the chat response.
    let issued = chat_response.extensions().get::<IssuedHeader>().cloned();
    let body = chat_response.into_body();

    let (tx, rx) = sse_channel();

    let original_request_clone = Arc::clone(original_request);
    let response_storage = ctx.response_storage.clone();
    let conversation_storage = ctx.conversation_storage.clone();
    let conversation_item_storage = ctx.conversation_item_storage.clone();
    let request_context = ctx.request_context.clone();
    let tx = match &background {
        Some(_) => BackgroundStream::detach(tx),
        None => tx,
    };

    let transform = async move {
        match process_and_transform_sse_stream(
            body,
            original_request_clone,
            effective_tools,
            response_id,
            response_storage,
            conversation_storage,
            conversation_item_storage,
            tenant,
            request_context,
            tx.clone(),
        )
        .await
        {
            Ok(()) => Ok(()),
            Err(e) => {
                warn!("Error transforming SSE stream: {}", e);
                utils::send_error_sse(&tx, &e, "stream_error").await;
                Err(json!({ "code": "stream_error", "message": e }))
            }
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "streaming task is fire-and-forget; client disconnect terminates it unless it runs a background response, whose slot bounds it"
    )]
    match background {
        Some(run) => {
            let storage = ctx.response_storage.clone();
            let request_context = ctx.request_context.clone();
            tokio::spawn(run.run(storage, request_context, transform));
        }
        None => {
            tokio::spawn(transform);
        }
    }

    with_issued_session(build_sse_response(rx), issued)
}

/// Gateway frames normally contain UTF-8. Validate first for the word-at-a-time ASCII fast path
/// and use lossy replacement only for invalid bytes.
fn frame_text(chunk: &[u8]) -> Cow<'_, str> {
    match std::str::from_utf8(chunk) {
        Ok(text) => Cow::Borrowed(text),
        Err(_) => String::from_utf8_lossy(chunk),
    }
}

/// The chat pipeline writes whole events. A frame can contain all ready chunks or every
/// slice of one chunk. Parsing it as one event can lose everything after the first.
fn sse_events(frame: &str) -> impl Iterator<Item = &str> {
    // Reuse the finder across frames and events. Both ends of the ASCII delimiter are
    // UTF-8 character boundaries.
    static BLANK_LINE: OnceLock<memmem::Finder<'static>> = OnceLock::new();
    let blank_line = BLANK_LINE.get_or_init(|| memmem::Finder::new(b"\n\n"));
    let mut rest = Some(frame);
    std::iter::from_fn(move || {
        let text = rest?;
        Some(match blank_line.find(text.as_bytes()) {
            Some(end) => {
                rest = Some(&text[end + 2..]);
                &text[..end]
            }
            None => {
                rest = None;
                text
            }
        })
    })
    .map(str::trim)
    .filter(|event| !event.is_empty())
}

/// A chat `data:` event. Use an owned chunk for accumulation and [`ChatChunkView`] for
/// immediate reads. `UpstreamError` holds the Responses terminal error object.
enum ChatSseEvent<'a, C> {
    Chunk(C),
    UpstreamError(Value),
    Done,
    Other(&'a str),
}

/// Yield data events in order. The caller stops at [`ChatSseEvent::Done`].
fn chat_sse_events<'a, C: Deserialize<'a>>(
    frame: &'a str,
) -> impl Iterator<Item = ChatSseEvent<'a, C>> {
    sse_events(frame).filter_map(|event| {
        if event == "data: [DONE]" {
            return Some(ChatSseEvent::Done);
        }
        let data = event.strip_prefix("data: ")?.trim();
        if let Ok(chunk) = serde_json::from_str::<C>(data) {
            return Some(ChatSseEvent::Chunk(chunk));
        }
        let error = serde_json::from_str::<Value>(data)
            .ok()
            .and_then(|value| value.get("error").map(upstream_error_object));
        Some(match error {
            Some(error) => ChatSseEvent::UpstreamError(error),
            None => ChatSseEvent::Other(event),
        })
    })
}

/// Borrow unescaped strings from the event and copy escaped ones.
#[derive(Deserialize)]
struct JsonText<'a>(#[serde(borrow)] Cow<'a, str>);

impl Deref for JsonText<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

/// Responses events use only the first choice, but the parser must consume the whole array.
struct FirstElement<T>(Option<T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for FirstElement<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FirstVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for FirstVisitor<T> {
            type Value = FirstElement<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an array")
            }

            fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<FirstElement<T>, S::Error> {
                let first = seq.next_element()?;
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(FirstElement(first))
            }
        }

        deserializer.deserialize_seq(FirstVisitor(PhantomData))
    }
}

/// Match the owned chunk's required keys and types, even for fields the transform doesn't read,
/// so upstream errors and other non-chunk events can take their own branches.
#[derive(Deserialize)]
struct ChatChunkView<'a> {
    #[serde(borrow, rename = "id")]
    _id: JsonText<'a>,
    #[serde(borrow, rename = "object")]
    _object: JsonText<'a>,
    #[serde(rename = "created")]
    _created: u64,
    #[serde(borrow, rename = "model")]
    _model: JsonText<'a>,
    #[serde(borrow)]
    choices: FirstElement<ChoiceView<'a>>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct ChoiceView<'a> {
    #[serde(rename = "index")]
    _index: u32,
    #[serde(borrow)]
    delta: DeltaView<'a>,
    #[serde(borrow)]
    finish_reason: Option<JsonText<'a>>,
}

#[derive(Deserialize)]
struct DeltaView<'a> {
    #[serde(borrow)]
    content: Option<JsonText<'a>>,
    #[serde(borrow)]
    reasoning_content: Option<JsonText<'a>>,
    #[serde(borrow)]
    tool_calls: Option<Vec<ToolCallView<'a>>>,
}

#[derive(Deserialize)]
struct ToolCallView<'a> {
    index: u32,
    #[serde(borrow)]
    id: Option<JsonText<'a>>,
    #[serde(borrow)]
    function: Option<FunctionView<'a>>,
}

#[derive(Deserialize)]
struct FunctionView<'a> {
    #[serde(borrow)]
    name: Option<JsonText<'a>>,
    #[serde(borrow)]
    arguments: Option<JsonText<'a>>,
}

impl ChatChunkParts for ChatChunkView<'_> {
    fn reasoning(&self) -> Option<&str> {
        self.choices.0.as_ref()?.delta.reasoning_content.as_deref()
    }

    fn content(&self) -> Option<&str> {
        self.choices.0.as_ref()?.delta.content.as_deref()
    }

    fn tool_call(&self, at: usize) -> Option<ToolCallParts<'_>> {
        let call = self
            .choices
            .0
            .as_ref()?
            .delta
            .tool_calls
            .as_ref()?
            .get(at)?;
        let function = call.function.as_ref();
        Some(ToolCallParts {
            index: call.index,
            id: call.id.as_deref(),
            name: function.and_then(|f| f.name.as_deref()),
            arguments: function.and_then(|f| f.arguments.as_deref()),
        })
    }

    fn finish_reason(&self) -> Option<&str> {
        self.choices.0.as_ref()?.finish_reason.as_deref()
    }
}

/// For the terminal error, prefer a string `code`, then `type`, then `server_error`.
/// A missing or non-string message gets the generic wording.
fn upstream_error_object(error: &Value) -> Value {
    json!({
        "code": error.get("code").and_then(Value::as_str)
            .or_else(|| error.get("type").and_then(Value::as_str)).unwrap_or("server_error"),
        "message": error.get("message").and_then(Value::as_str).unwrap_or("Upstream generation failed"),
    })
}

fn stream_read_error(error: &impl fmt::Display) -> Value {
    json!({"code": "stream_error", "message": format!("Stream read error: {error}")})
}

enum BodyRead {
    Frame(Result<Bytes, axum::Error>),
    End,
    ClientLeft,
}

/// Reuse one `ClientGone` per body. [`ClientGone::poll_read`] checks for disconnect first
/// so even a stalled body can release the engine request. On [`BodyRead::ClientLeft`],
/// stop reading and drop the body to end generation. For background work the wait tracks
/// the relay, which closes with the work.
async fn next_frame(stream: &mut BodyDataStream, client_gone: &mut ClientGone) -> BodyRead {
    std::future::poll_fn(|cx| client_gone.poll_read(cx, |cx| stream.poll_next_unpin(cx)))
        .await
        .map_or(BodyRead::ClientLeft, |frame| {
            frame.map_or(BodyRead::End, BodyRead::Frame)
        })
}

/// After dropping the body, try to save a stored foreground stream under its `response.created`
/// ID for GET and `previous_response_id`. Abandon sends before closing open items in progress.
/// Keep the finish the caller retained, including `incomplete_details` for `length`. With no
/// finish, use `cancelled` as for background cancellation. Report disconnect even on write failure.
#[expect(
    clippy::too_many_arguments,
    reason = "the record takes the storage handles of the transform it ends"
)]
async fn record_departure(
    mut event_emitter: ResponseStreamEventEmitter,
    usage: Option<ResponseUsage>,
    original_request: &ResponsesRequest,
    response_storage: Arc<dyn ResponseStorage>,
    conversation_storage: Arc<dyn ConversationStorage>,
    conversation_item_storage: Arc<dyn ConversationItemStorage>,
    tenant: Option<&str>,
    request_context: Option<StorageRequestContext>,
    tx: &SseSender,
) -> Result<(), String> {
    if stored_foreground(original_request) {
        event_emitter.abandon();
        if event_emitter.finish_reason().is_none() {
            event_emitter.set_finish_reason(Some("cancelled"));
        }
        event_emitter.close_items(tx).await?;
        let final_response = event_emitter.finalize(usage);
        if let Err(e) = persist_response_if_needed(
            conversation_storage,
            conversation_item_storage,
            response_storage,
            Cow::Owned(final_response),
            original_request,
            tenant,
            request_context,
        )
        .await
        {
            debug!(
                response_id = %event_emitter.response_id,
                error = %e.message,
                "The record of a stream its client left could not be written"
            );
        }
    }
    Err("Client disconnected".to_string())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the stream transform takes the storage handles and the pre-stored id of a background response"
)]
async fn process_and_transform_sse_stream(
    body: Body,
    original_request: Arc<ResponsesRequest>,
    effective_tools: Option<Vec<ResponseTool>>,
    response_id: Option<String>,
    response_storage: Arc<dyn ResponseStorage>,
    conversation_storage: Arc<dyn ConversationStorage>,
    conversation_item_storage: Arc<dyn ConversationItemStorage>,
    tenant: Option<String>,
    request_context: Option<StorageRequestContext>,
    tx: SseSender,
) -> Result<(), String> {
    // The usage of the last chunk that carried one, for the final object.
    let mut usage: Option<Usage> = None;

    let response_id = response_id.unwrap_or_else(|| format!("resp_{}", Uuid::now_v7()));
    let model = original_request.model.clone();
    let created_at = chrono::Utc::now().timestamp() as u64;
    let mut event_emitter = ResponseStreamEventEmitter::new(response_id, model, created_at);
    event_emitter.set_original_request(Arc::clone(&original_request));
    event_emitter.set_effective_tools(effective_tools);

    event_emitter
        .send_created(&tx)
        .await
        .map_err(|_| "Failed to send response.created event".to_string())?;

    if original_request.background.unwrap_or(false) {
        let event = event_emitter.emit_queued();
        event_emitter
            .send_event(&event, &tx)
            .await
            .map_err(|_| "Failed to send response.queued event".to_string())?;
    }

    event_emitter
        .send_in_progress(&tx)
        .await
        .map_err(|_| "Failed to send response.in_progress event".to_string())?;

    let mut stream = body.into_data_stream();
    let mut client_gone = ClientGone::of(&tx);

    let mut terminal_error = None;
    let mut client_left = false;
    'frames: loop {
        let chunk = match next_frame(&mut stream, &mut client_gone).await {
            BodyRead::Frame(Ok(chunk)) => chunk,
            BodyRead::Frame(Err(error)) => {
                terminal_error = Some(stream_read_error(&error));
                break;
            }
            BodyRead::End => break,
            BodyRead::ClientLeft => {
                client_left = true;
                break;
            }
        };

        let frame = frame_text(&chunk);
        for event in chat_sse_events::<ChatChunkView<'_>>(&frame) {
            match event {
                ChatSseEvent::Done => break 'frames,
                ChatSseEvent::Chunk(chat_chunk) => {
                    if let Some(chunk_usage) = &chat_chunk.usage {
                        usage = Some(chunk_usage.clone());
                    }
                    if let Err(error) = event_emitter.process_chunk(&chat_chunk, &tx).await {
                        if tx.is_closed() {
                            client_left = true;
                            break 'frames;
                        }
                        return Err(error);
                    }
                }
                ChatSseEvent::UpstreamError(error) => {
                    terminal_error = Some(error);
                    break 'frames;
                }
                ChatSseEvent::Other(event) => {
                    debug!("Non-chunk SSE event, passing through: {}", event);
                    if tx
                        .send(Ok(Bytes::from(format!("{event}\n\n"))))
                        .await
                        .is_err()
                    {
                        client_left = true;
                        break 'frames;
                    }
                }
            }
        }
    }

    // End generation before recording a disconnect (see `next_frame`).
    drop(stream);
    if client_left {
        // Box the departure so its state doesn't enlarge every stream task.
        return Box::pin(record_departure(
            event_emitter,
            usage.as_ref().map(ResponseUsage::from),
            &original_request,
            response_storage,
            conversation_storage,
            conversation_item_storage,
            tenant.as_deref(),
            request_context,
            &tx,
        ))
        .await;
    }

    if terminal_error.is_some() {
        event_emitter.set_finish_reason(Some("failed"));
    }
    event_emitter.close_items(&tx).await?;
    let usage = usage.as_ref().map(ResponseUsage::from);
    let usage_json = usage.as_ref().map(|usage| json!(usage));
    let persist = OptionFuture::from(writes_record(&original_request).then(|| {
        let final_response = match terminal_error.as_ref() {
            Some(error) => event_emitter.finalize_failed(usage, error.clone()),
            None => event_emitter.finalize(usage),
        };
        persist_response_if_needed(
            conversation_storage,
            conversation_item_storage,
            response_storage,
            Cow::Owned(final_response),
            &original_request,
            tenant.as_deref(),
            request_context,
        )
    }));
    if stored_foreground(&original_request) {
        let not_stored = persist
            .await
            .and_then(Result::err)
            .map(|e| e.error_object());
        let error = terminal_error.as_ref().or(not_stored.as_ref());
        event_emitter.emit_terminal(usage_json, error, &tx).await?;
    } else {
        event_emitter
            .emit_terminal(usage_json, terminal_error.as_ref(), &tx)
            .await?;
        if let Some(Err(e)) = persist.await {
            debug!(response_id = %event_emitter.response_id, error = %e.message, "Response not stored");
        }
    }

    Ok(())
}

/// Follow `non_streaming::execute_tool_loop` for loaded history, approvals and dispatch
/// restrictions. Stream each turn while collecting calls for the loop.
pub(super) async fn execute_tool_loop_streaming(
    ctx: &ResponsesContext,
    current_request: ResponsesRequest,
    original_request: &Arc<ResponsesRequest>,
    params: ResponsesCallContext,
    mcp_servers: Vec<McpServerBinding>,
    background: Option<BackgroundStream>,
) -> Response {
    // The spawned task loses the request scope. Carry entry time and upload wait for
    // the first turn's dispatch.
    let entered = RequestStarted::carried();

    let (tx, rx) = sse_channel();
    let (startup_tx, startup_rx) = stream_startup_channel();

    let ctx_clone = ctx.clone();
    let original_request_clone = Arc::clone(original_request);
    let tx = match &background {
        Some(_) => BackgroundStream::detach(tx),
        None => tx,
    };

    let tool_loop = async move {
        match execute_tool_loop_streaming_internal(
            &ctx_clone,
            current_request,
            &original_request_clone,
            params,
            mcp_servers,
            tx.clone(),
            Some(startup_tx),
            entered,
        )
        .await
        {
            Ok(()) => Ok(()),
            Err(e) => {
                if e.reported_refusal {
                    debug!("Streaming tool loop error: {}", e.message);
                } else {
                    warn!("Streaming tool loop error: {}", e.message);
                }
                utils::send_error_sse(&tx, &e.message, "tool_loop_error").await;
                Err(json!({ "code": "tool_loop_error", "message": e.message }))
            }
        }
    };
    #[expect(
        clippy::disallowed_methods,
        reason = "streaming task is fire-and-forget; client disconnect terminates it unless it runs a background response, whose slot bounds it"
    )]
    match background {
        Some(run) => {
            let storage = ctx.response_storage.clone();
            let request_context = ctx.request_context.clone();
            tokio::spawn(run.run(storage, request_context, tool_loop));
        }
        None => {
            tokio::spawn(tool_loop);
        }
    }

    await_stream_startup(startup_rx, rx).await
}

struct CallSite<'a> {
    session: &'a McpToolSession<'a>,
    format_registry: &'a FormatRegistry,
    /// The model labels metrics and the tools determine the call's namespace.
    request: &'a ResponsesRequest,
}

async fn stream_mcp_call(
    site: &CallSite<'_>,
    state: &mut ToolLoopState,
    emitter: &mut ResponseStreamEventEmitter,
    tx: &SseSender,
    tool_call: ExtractedToolCall,
) -> Result<(), String> {
    state.total_calls += 1;

    trace!(
        "Executing tool call {}/{}: {} (call_id: {})",
        state.total_calls,
        state.total_calls,
        tool_call.name,
        tool_call.call_id
    );

    let response_format =
        openai_bridge::lookup_tool_format(site.session, site.format_registry, &tool_call.name);

    let item_type = ResponseStreamEventEmitter::type_str_for_format(Some(&response_format));
    let resolved_label = site.session.resolve_tool_server_label(&tool_call.name);

    // Use the format's ID prefix, such as `ws_` for `web_search_call`.
    let (output_index, item_id) = emitter.allocate_output_index_for_format(Some(response_format));

    let mut item = json!({
        "id": item_id,
        "type": item_type,
        "name": tool_call.name,
        "status": "in_progress",
        "arguments": ""
    });
    attach_mcp_server_label(
        &mut item,
        Some(resolved_label.as_str()),
        Some(&response_format),
    );

    emitter
        .send_output_item_added(output_index, &item, tx)
        .await?;

    let event = emitter.emit_tool_call_in_progress(output_index, &item_id, response_format);
    emitter.send_event(&event, tx).await?;

    // Only `mcp_call` streams arguments, all in one delta. Builtins skip these events.
    if openai_bridge::descriptor(response_format).streams_arguments {
        emitter
            .send_arguments_delta(
                McpEvent::CALL_ARGUMENTS_DELTA,
                &tool_call.arguments,
                output_index,
                &item_id,
                tx,
            )
            .await?;

        let event =
            emitter.emit_mcp_call_arguments_done(output_index, &item_id, &tool_call.arguments);
        emitter.send_event(&event, tx).await?;
    }

    // Builtins may emit a search, interpretation or generation event before execution.
    if let Some(event) = emitter.emit_tool_call_searching(output_index, &item_id, response_format) {
        emitter.send_event(&event, tx).await?;
    }

    trace!(
        "Calling MCP tool '{}' with args: {}",
        tool_call.name,
        tool_call.arguments
    );
    let arguments = dispatch_arguments(response_format, site.request, &tool_call.arguments);

    // Normalized MCP output avoids custom serialization and a second manual transformation.
    let tool_output = site
        .session
        .execute_tool(ToolExecutionInput {
            call_id: tool_call.call_id,
            tool_name: tool_call.name,
            arguments,
        })
        .await;

    let success = !tool_output.is_error;
    let output_str = tool_output.output.to_string();

    let output_item = openai_bridge::transform_tool_output(&tool_output, response_format);
    let mut item_done = serde_json::to_value(&output_item).unwrap_or_else(|e| {
        warn!(
            tool = %tool_output.tool_name,
            error = %e,
            "Failed to serialize transformed output item; falling back to a minimal stub",
        );
        json!({
            "id": item_id,
            "type": item_type,
            "status": if success { "completed" } else { "failed" },
        })
    });
    // `output_item.done` must reuse the ID from `output_item.added`.
    if let Some(obj) = item_done.as_object_mut() {
        obj.insert("id".to_string(), json!(&item_id));
    }
    attach_mcp_server_label(
        &mut item_done,
        Some(tool_output.server_label.as_str()),
        Some(&response_format),
    );
    // Keep the completed item, metrics and history before sending so a disconnect during
    // execution cannot erase them. Send `output_item.done` after completion or failure.
    emitter.keep_output_item(output_index, item_done);
    emitter.complete_output_item(output_index);
    let failure = (!success).then(|| {
        tool_output
            .error_message
            .clone()
            .unwrap_or_else(|| output_str.clone())
    });
    record_mcp_call(state, site.request, tool_output, output_str, output_item);

    if let Some(err_text) = failure {
        warn!("Tool execution returned error: {}", err_text);

        // Only passthrough MCP calls emit `response.mcp_call.failed`. Hosted builtins use
        // `*.completed` even on failure to match OpenAI, with any failure details in the item.
        if matches!(response_format, ResponseFormat::Passthrough) {
            let event = emitter.emit_mcp_call_failed(output_index, &item_id, &err_text);
            emitter.send_event(&event, tx).await?;
        } else {
            let event = emitter.emit_tool_call_completed(output_index, &item_id, response_format);
            emitter.send_event(&event, tx).await?;
        }
    } else {
        let event = emitter.emit_tool_call_completed(output_index, &item_id, response_format);
        emitter.send_event(&event, tx).await?;
    }

    emitter.send_kept_output_item_done(output_index, tx).await?;
    Ok(())
}

/// On `ClientLeft`, handle departure instead of sending a terminal event.
enum Turns {
    Done,
    Failed(Value),
    /// `between` distinguishes loop sends (tool lists or call events) from generation.
    ClientLeft {
        between: bool,
    },
}

impl Turns {
    /// A failed loop send on an open channel returns an error without writing a record here.
    fn left_or(tx: &SseSender, message: String) -> Result<Self, String> {
        if tx.is_closed() {
            Ok(Self::ClientLeft { between: true })
        } else {
            Err(message)
        }
    }
}

struct ToolLoopError {
    message: String,
    reported_refusal: bool,
}

impl From<String> for ToolLoopError {
    fn from(message: String) -> Self {
        Self {
            message,
            reported_refusal: false,
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the streamed loop needs the request state, the channel, the startup barrier and the entry stamp"
)]
async fn execute_tool_loop_streaming_internal(
    ctx: &ResponsesContext,
    mut current_request: ResponsesRequest,
    original_request: &Arc<ResponsesRequest>,
    params: ResponsesCallContext,
    mcp_servers: Vec<McpServerBinding>,
    tx: SseSender,
    mut startup: Option<StreamStartupSender>,
    entered: Option<RequestStarted>,
) -> Result<(), ToolLoopError> {
    let mut state = ToolLoopState::default();
    let max_tool_calls = original_request.max_tool_calls.map(|n| n as usize);

    // The MCP session and emitter must share the response ID.
    let response_id = params
        .response_id
        .clone()
        .unwrap_or_else(|| format!("resp_{}", Uuid::now_v7()));

    let mut session = McpToolSession::new(&ctx.mcp_orchestrator, mcp_servers, &response_id);
    if let Some(tools) = current_request.tools.as_deref() {
        openai_bridge::configure_response_tools_approval(&mut session, tools);
    }

    let created_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut emitter =
        ResponseStreamEventEmitter::new(response_id, current_request.model.clone(), created_at);
    emitter.set_original_request(Arc::clone(original_request));
    emitter.set_effective_tools(current_request.tools.clone());

    emitter.send_created(&tx).await?;
    if original_request.background.unwrap_or(false) {
        let event = emitter.emit_queued();
        emitter.send_event(&event, &tx).await?;
    }
    emitter.send_in_progress(&tx).await?;

    let mcp_chat_tools = convert_mcp_tools_to_chat_tools(&session);
    trace!(
        "Streaming: Converted {} MCP tools to chat format",
        mcp_chat_tools.len()
    );

    let mut mcp_list_tools_emitted = false;

    let mut turn_entered = entered;

    let mut folded = conversions::FoldedInput::default();

    let turns = 'turns: loop {
        trace!("Streaming MCP tool loop iteration {}", state.iteration);

        // List tools once per binding, before other output items.
        if !mcp_list_tools_emitted {
            for binding in session.mcp_servers() {
                let tools_for_server = session.list_tools_for_binding(binding);
                let list_error = binding.list_error.as_deref();

                if let Err(message) = emitter
                    .emit_mcp_list_tools_sequence(
                        &binding.label,
                        &tools_for_server,
                        list_error,
                        &tx,
                    )
                    .await
                {
                    break 'turns Turns::left_or(&tx, message)?;
                }
            }
            mcp_list_tools_emitted = true;
        }

        let mut chat_request = match conversions::responses_to_chat_in_tool_loop(
            &current_request,
            &mcp_chat_tools,
            &mut folded,
        ) {
            Ok(request) => request,
            Err(e) => {
                let message = e.to_string();
                if startup.is_some() {
                    let response = error::bad_request(e.code(), message.clone());
                    let _ = signal_stream_startup(&mut startup, Err(response));
                    return Ok(());
                }
                return Err(message.into());
            }
        };

        prepare_tool_choice(&mut chat_request, &state, |name| {
            session.has_exposed_tool(name)
        });
        state.iteration += 1;
        Metrics::record_mcp_tool_iteration(&current_request.model);

        let startup_pending = startup.is_some();
        let reservation = Arc::new(RateLimitCell::new());
        let chat_request = Arc::new(chat_request);
        let generation = ctx.pipeline.execute_chat(
            Arc::clone(&chat_request),
            params.headers.clone(),
            params.model_id.clone(),
            ctx.components.clone(),
            Some(iteration_charge(&params.tenant_request_meta)),
            Some(reservation.clone()),
            // Tool-loop iterations are not retried.
            None,
            startup.take(),
        );
        let response = match turn_entered {
            Some(entered) => entered.scope(generation).await,
            None => generation.await,
        };

        if !response.status().is_success() {
            reservation.close_unsettled().await;
            if startup_pending {
                return Ok(());
            }
            return Err(ToolLoopError {
                message: format!(
                    "Pipeline execution failed with status {}",
                    response.status()
                ),
                reported_refusal: response.extensions().get::<ReportedRefusal>().is_some(),
            });
        }

        // Until this generation reports a finish, never reuse the previous turn's finish reason.
        // Stream text as it arrives. Tool turns are expected to have empty content.
        emitter.set_finish_reason(None);
        let mut accumulated_response =
            match convert_and_accumulate_stream(response.into_body(), &mut emitter, &tx, |name| {
                session.has_exposed_tool(name)
            })
            .await
            {
                Ok(response) => response,
                // Treat a read or send error on a closed channel as departure. Log the error
                // even when the record will show cancellation.
                Err(error) if tx.is_closed() => {
                    debug!(%error, "The chat stream's error met after the client left");
                    break Turns::ClientLeft { between: false };
                }
                Err(error) => break Turns::Failed(error),
            };
        folded.take_back(chat_request);
        state.record_usage(accumulated_response.usage.as_ref());
        if accumulated_response
            .choices
            .first()
            .and_then(|choice| choice.finish_reason.as_deref())
            .is_some_and(|reason| matches!(reason, "length" | "failed" | "error"))
        {
            break Turns::Done;
        }

        let thought = accumulated_response
            .choices
            .first_mut()
            .and_then(|choice| choice.message.reasoning_content.take());
        state.keep_turn_thought(thought, || {
            thought_key_beside_calls(&ctx.components, &params, &current_request.model)
        });

        let tool_calls = take_all_tool_calls_from_chat(accumulated_response);
        if has_unfinished_mcp_call(&tool_calls, &session) {
            break Turns::Done;
        }

        if !tool_calls.is_empty() && !state.final_turn {
            let (mcp_tool_calls, function_tool_calls, tool_call_limit) =
                partition_tool_calls(tool_calls, &session, &state, max_tool_calls, true);

            let site = CallSite {
                session: &session,
                format_registry: &ctx.mcp_format_registry,
                request: &current_request,
            };
            for tool_call in mcp_tool_calls {
                if let Err(message) =
                    stream_mcp_call(&site, &mut state, &mut emitter, &tx, tool_call).await
                {
                    break 'turns Turns::left_or(&tx, message)?;
                }
            }

            if tool_call_limit == Some(McpToolCallLimit::Safety) {
                break Turns::Failed(json!({
                    "code": "max_tool_calls_exceeded",
                    "message": format!("Internal tool call safety limit ({DEFAULT_MAX_ITERATIONS}) reached"),
                }));
            }

            // `process_chunk` already emitted the client calls. Don't repeat their events.
            if !function_tool_calls.is_empty() {
                break Turns::Done;
            }

            state.final_turn = tool_call_limit == Some(McpToolCallLimit::User);

            // Start timing before building the next request to exclude earlier turns.
            // Without an entry stamp, no turn records a wait (see `context::dispatch_wait`).
            turn_entered = turn_entered.map(|_| RequestStarted::now());

            current_request = build_next_request(&mut state, current_request);

            continue;
        }

        trace!("No tool calls found, ending streaming MCP loop");

        break Turns::Done;
    };

    let terminal_error = match turns {
        Turns::Done => None,
        Turns::Failed(error) => Some(error),
        Turns::ClientLeft { between } => {
            // A disconnect between turns or after a `tool_calls` finish cuts the response
            // short. Clear the finish so `record_departure` can record cancellation.
            if between || emitter.finish_reason() == Some("tool_calls") {
                emitter.set_finish_reason(None);
            }
            let tenant = crate::tenant::storage_tenant(&params.tenant_request_meta);
            return record_departure(
                emitter,
                state.usage.clone(),
                original_request,
                ctx.response_storage.clone(),
                ctx.conversation_storage.clone(),
                ctx.conversation_item_storage.clone(),
                tenant.as_deref(),
                ctx.request_context.clone(),
                &tx,
            )
            .await
            .map_err(ToolLoopError::from);
        }
    };
    let terminal_usage = state.usage.as_ref().map(|usage| json!(usage));
    if terminal_error.is_some() {
        emitter.set_finish_reason(Some("failed"));
    }
    let closed = emitter.close_items(&tx).await;
    let tenant = crate::tenant::storage_tenant(&params.tenant_request_meta);
    let persist = OptionFuture::from(writes_record(original_request).then(|| {
        let final_response = match terminal_error.as_ref() {
            Some(error) => emitter.finalize_failed(state.usage.clone(), error.clone()),
            None => emitter.finalize(state.usage.clone()),
        };
        persist_response_if_needed(
            ctx.conversation_storage.clone(),
            ctx.conversation_item_storage.clone(),
            ctx.response_storage.clone(),
            Cow::Owned(final_response),
            original_request,
            tenant.as_deref(),
            ctx.request_context.clone(),
        )
    }));
    if stored_foreground(original_request) {
        let not_stored = persist
            .await
            .and_then(Result::err)
            .map(|e| e.error_object());
        closed?;
        let error = terminal_error.as_ref().or(not_stored.as_ref());
        emitter.emit_terminal(terminal_usage, error, &tx).await?;
    } else {
        closed?;
        emitter
            .emit_terminal(terminal_usage, terminal_error.as_ref(), &tx)
            .await?;
        if let Some(Err(e)) = persist.await {
            debug!(response_id = %emitter.response_id, error = %e.message, "Response not stored");
        }
    }
    Ok(())
}

async fn convert_and_accumulate_stream(
    body: Body,
    emitter: &mut ResponseStreamEventEmitter,
    tx: &SseSender,
    is_mcp_tool: impl Fn(&str) -> bool,
) -> Result<ChatCompletionResponse, Value> {
    let mut accumulator = ChatResponseAccumulator::new();
    let mut stream = body.into_data_stream();
    let mut client_gone = ClientGone::of(tx);
    // The parser supplies a complete name before argument deltas. Retain any
    // preceding id-only deltas until that name tells us who executes the call.
    let mut mcp_indices: HashMap<u32, bool> = HashMap::new();
    let mut pending: HashMap<u32, Vec<ToolCallDelta>> = HashMap::new();

    'frames: loop {
        let chunk = match next_frame(&mut stream, &mut client_gone).await {
            BodyRead::Frame(frame) => frame.map_err(|error| stream_read_error(&error))?,
            BodyRead::End => break,
            BodyRead::ClientLeft => {
                return Err(json!({"code": "stream_error", "message": "Client disconnected"}))
            }
        };
        let frame = frame_text(&chunk);
        for event in chat_sse_events::<ChatCompletionStreamResponse>(&frame) {
            let mut chat_chunk = match event {
                ChatSseEvent::Done => break 'frames,
                ChatSseEvent::Chunk(chunk) => chunk,
                ChatSseEvent::UpstreamError(error) => return Err(error),
                ChatSseEvent::Other(_) => continue,
            };
            // Keep all calls. Only client calls may become `function_call` items or events.
            accumulator.process_chunk(&chat_chunk);
            if let Some(choice) = chat_chunk.choices.first_mut() {
                if let Some(calls) = choice.delta.tool_calls.take() {
                    let mut visible = Vec::new();
                    for call in calls {
                        let index = call.index;
                        if let Some(name) = call
                            .function
                            .as_ref()
                            .and_then(|f| f.name.as_deref())
                            .filter(|name| !name.is_empty())
                        {
                            mcp_indices
                                .entry(index)
                                .or_insert_with(|| is_mcp_tool(name));
                        }
                        pending.entry(index).or_default().push(call);
                        if let Some(is_mcp) = mcp_indices.get(&index) {
                            if let Some(deltas) = pending.remove(&index) {
                                if !is_mcp {
                                    visible.extend(deltas);
                                }
                            }
                        }
                    }
                    choice.delta.tool_calls = (!visible.is_empty()).then_some(visible);
                }
            }
            emitter
                .process_chunk(&chat_chunk, tx)
                .await
                .map_err(|message| {
                    json!({
                        "code": "stream_error", "message": message,
                    })
                })?;
        }
    }
    Ok(accumulator.finalize())
}

/// The loop needs usage, finish reason, reasoning and calls. Only the emitter keeps the
/// response text for the client and storage.
struct ChatResponseAccumulator {
    id: String,
    model: String,
    reasoning_content: Option<String>,
    tool_calls: HashMap<usize, ToolCall>,
    finish_reason: Option<String>,
    usage: Option<Usage>,
}

impl ChatResponseAccumulator {
    fn new() -> Self {
        Self {
            id: String::new(),
            model: String::new(),
            reasoning_content: None,
            tool_calls: HashMap::new(),
            finish_reason: None,
            usage: None,
        }
    }

    fn process_chunk(&mut self, chunk: &ChatCompletionStreamResponse) {
        if !chunk.id.is_empty() {
            self.id.clone_from(&chunk.id);
        }
        if !chunk.model.is_empty() {
            self.model.clone_from(&chunk.model);
        }

        if let Some(choice) = chunk.choices.first() {
            if let Some(reasoning) = &choice.delta.reasoning_content {
                self.reasoning_content
                    .get_or_insert_with(String::new)
                    .push_str(reasoning);
            }

            if let Some(tool_call_deltas) = &choice.delta.tool_calls {
                for delta in tool_call_deltas {
                    let index = delta.index as usize;
                    let entry = self.tool_calls.entry(index).or_insert_with(|| ToolCall {
                        id: String::new(),
                        tool_type: "function".to_string(),
                        function: FunctionCallResponse {
                            name: String::new(),
                            arguments: Some(String::new()),
                        },
                    });

                    if let Some(id) = &delta.id {
                        entry.id.clone_from(id);
                    }
                    if let Some(function) = &delta.function {
                        if let Some(name) = &function.name {
                            entry.function.name.clone_from(name);
                        }
                        if let Some(args) = &function.arguments {
                            if let Some(ref mut existing_args) = entry.function.arguments {
                                existing_args.push_str(args);
                            }
                        }
                    }
                }
            }

            if let Some(reason) = &choice.finish_reason {
                self.finish_reason = Some(reason.clone());
            }
        }

        if let Some(usage) = &chunk.usage {
            self.usage = Some(usage.clone());
        }
    }

    fn finalize(self) -> ChatCompletionResponse {
        let mut tool_calls_vec: Vec<_> = self.tool_calls.into_iter().collect();
        tool_calls_vec.sort_by_key(|(index, _)| *index);
        let tool_calls: Vec<_> = tool_calls_vec.into_iter().map(|(_, call)| call).collect();

        ChatCompletionResponse::builder(&self.id, &self.model)
            .choices(vec![ChatChoice {
                index: 0,
                message: ChatCompletionMessage {
                    role: "assistant".to_string(),
                    content: None,
                    refusal: None,
                    annotations: Vec::new(),
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls)
                    },
                    reasoning_content: self.reasoning_content,
                },
                finish_reason: self.finish_reason,
                logprobs: None,
                matched_stop: None,
                hidden_states: None,
            }])
            .maybe_usage(self.usage)
            .build()
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/streaming/tests.rs"]
mod tests;
