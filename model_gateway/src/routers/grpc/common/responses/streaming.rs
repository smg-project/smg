//! Streaming infrastructure for /v1/responses endpoint

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use axum::{body::Body, http::StatusCode, response::Response};
use bytes::{BufMut, Bytes, BytesMut};
use futures::Stream;
use http::header::{HeaderValue, CONTENT_TYPE};
use openai_protocol::{
    chat::ChatCompletionStreamResponse,
    event_types::{
        ContentPartEvent, FunctionCallEvent, McpEvent, OutputItemEvent, OutputTextEvent,
        ResponseEvent,
    },
    responses::{
        IncludeField, IncompleteDetails, ResponseOutputItem, ResponseReasoningParam,
        ResponseStatus, ResponseTool, ResponseUsage, ResponsesRequest, ResponsesResponse,
        ResponsesToolChoice, ResponsesUsage, Truncation,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use smg_external_router::retry::REQUEST_TIMEOUT_CODE;
use smg_mcp::{self as mcp};
use tokio::sync::oneshot;
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;
use uuid::Uuid;

use super::utils::generation_failure_error;
#[cfg(test)]
use crate::routers::common::sse::sse_channel;
use crate::{
    observability::metrics::Metrics,
    rate_limit::{ReservationAttachment, SharedReservationHandle},
    routers::{
        common::{
            openai_bridge::{self, descriptor, ResponseFormat},
            placement::IssuedHeader,
            sse::{SseEncodeError, SseEncoder, SseReceiver, SseSender},
        },
        error,
        grpc::context::LoadGuards,
    },
};

pub(crate) enum OutputItemKind {
    Message,
    McpListTools,
    FunctionCall,
    CustomToolCall,
    Reasoning,
}

impl OutputItemKind {
    fn id_prefix(&self) -> &'static str {
        match self {
            Self::Message => "msg",
            Self::McpListTools => "mcpl",
            Self::FunctionCall => "fc",
            Self::CustomToolCall => "ctc",
            Self::Reasoning => "rs",
        }
    }

    /// A function call's `call_id` is another string than its item id, the one the client echoes in
    /// its `function_call_output`.
    pub(crate) fn new_id(&self) -> String {
        ResponseStreamEventEmitter::generate_item_id(self.id_prefix())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum ItemStatus {
    InProgress,
    Completed,
}

#[derive(Debug, Clone)]
struct OutputItemState {
    output_index: usize,
    status: ItemStatus,
    item_data: Option<serde_json::Value>,
}

struct ToolCallStreamItem {
    chat_index: u32,
    output_index: usize,
    item_id: String,
    call_id: String,
    name: String,
    custom: bool,
    arguments: String,
    added_emitted: bool,
}

/// Any unrecognized code counts as `other`, so a client-visible code never widens the label set.
fn failure_reason(error: Option<&serde_json::Value>) -> &'static str {
    match error.and_then(|e| e.get("code")).and_then(|c| c.as_str()) {
        Some("stream_error" | REQUEST_TIMEOUT_CODE) => "stream_error",
        Some("server_error") | None => "server_error",
        Some("storage_unavailable") => "storage_unavailable",
        Some(_) => "other",
    }
}

struct TextDelta<'a> {
    head: &'static [u8],
    sequence_number: u64,
    output_index: usize,
    item_id: &'a str,
    content_index: usize,
    delta: &'a str,
}

const OUTPUT_TEXT_DELTA_HEAD: &[u8] = b"event: response.output_text.delta\n\
    data: {\"type\":\"response.output_text.delta\",\"sequence_number\":";
const REASONING_TEXT_DELTA_HEAD: &[u8] = b"event: response.reasoning_text.delta\n\
    data: {\"type\":\"response.reasoning_text.delta\",\"sequence_number\":";

const TEXT_DELTA_ROOM: usize = 224;
const TEXT_DELTA_BLOCK: usize = 4096;

impl TextDelta<'_> {
    /// The bytes equal those of [`SseEncoder::encode_event`], pinned by
    /// `tests::text_delta_frames_write_the_bytes_of_the_serialized_event`.
    fn write(&self, frame: &mut BytesMut) -> Result<(), serde_json::Error> {
        frame.reserve(TEXT_DELTA_ROOM + self.item_id.len() + self.delta.len());
        frame.extend_from_slice(self.head);
        serde_json::to_writer((&mut *frame).writer(), &self.sequence_number)?;
        frame.extend_from_slice(b",\"output_index\":");
        serde_json::to_writer((&mut *frame).writer(), &self.output_index)?;
        frame.extend_from_slice(b",\"item_id\":");
        serde_json::to_writer((&mut *frame).writer(), self.item_id)?;
        frame.extend_from_slice(b",\"content_index\":");
        serde_json::to_writer((&mut *frame).writer(), &self.content_index)?;
        frame.extend_from_slice(b",\"delta\":");
        serde_json::to_writer((&mut *frame).writer(), self.delta)?;
        frame.extend_from_slice(b"}\n\n");
        Ok(())
    }
}

#[derive(Serialize)]
struct ArgumentsDelta<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    output_index: usize,
    item_id: &'a str,
    delta: &'a str,
}

const RETAIN_OUTPUT_ITEM: bool = true;

#[derive(Serialize)]
struct OutputItemFrame<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    output_index: usize,
    item: &'a serde_json::Value,
}

#[derive(Serialize)]
struct ResponseCreated<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    response: CreatedResponse<'a>,
}

#[derive(Serialize)]
struct CreatedResponse<'a> {
    id: &'a str,
    object: &'static str,
    created_at: u64,
    status: &'static str,
    background: bool,
    model: &'a str,
    output: [(); 0],
}

#[derive(Serialize)]
struct ResponseInProgress<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    response: InProgressResponse<'a>,
}

#[derive(Serialize)]
struct InProgressResponse<'a> {
    id: &'a str,
    object: &'static str,
    status: &'static str,
}

#[derive(Serialize)]
struct ResponseTerminal<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    response: TerminalResponse<'a>,
}

#[derive(Serialize)]
struct TerminalResponse<'a> {
    id: &'a str,
    object: &'static str,
    created_at: u64,
    status: ResponseStatus,
    background: bool,
    model: &'a str,
    output: Vec<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<Cow<'a, serde_json::Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<serde_json::Value>,
    #[serde(flatten)]
    request: Option<RequestEcho<'a>>,
}

#[derive(Serialize)]
struct RequestEcho<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tool_calls: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    previous_response_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<&'a ResponseReasoningParam>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncation: Option<Truncation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    user: Option<&'a str>,
    parallel_tool_calls: bool,
    store: bool,
    tools: &'a [ResponseTool],
    metadata: Cow<'a, HashMap<String, serde_json::Value>>,
    tool_choice: Cow<'a, ResponsesToolChoice>,
}

#[derive(Serialize)]
struct ContentPartFrame<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    output_index: usize,
    item_id: &'a str,
    content_index: usize,
    part: OutputTextPart<'a>,
}

#[derive(Serialize)]
struct OutputTextPart<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

#[derive(Serialize)]
struct OutputTextDone<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u64,
    output_index: usize,
    item_id: &'a str,
    content_index: usize,
    text: &'a str,
}

/// OpenAI-compatible event emitter for /v1/responses streaming.
pub(crate) struct ResponseStreamEventEmitter {
    sequence_number: u64,
    pub response_id: String,
    model: String,
    created_at: u64,
    accumulated_text: String,
    has_emitted_output_item_added: bool,
    has_emitted_content_part_added: bool,
    output_items: Vec<OutputItemState>,
    next_output_index: usize,
    current_message_output_index: Option<usize>,
    current_item_id: Option<String>,
    original_request: Option<Arc<ResponsesRequest>>,
    effective_tools: Option<Vec<ResponseTool>>,
    tool_call_items: Vec<ToolCallStreamItem>,
    /// The highest chat index in `tool_call_items`, `None` while it is empty; set where an entry
    /// is pushed, cleared where the list is taken whole.
    tool_call_index_high: Option<u32>,
    reasoning_item: Option<ReasoningStreamItem>,
    finish_reason: Option<String>,
    cut_call: bool,
    background: bool,
    encoder: SseEncoder,
    delta_frames: BytesMut,
    /// The client is gone: nothing more is sent or counted as delivered, but the open items
    /// still close into the final object, without their events, so a stored response keeps them.
    abandoned: bool,
}

struct ReasoningStreamItem {
    output_index: usize,
    item_id: String,
    text: String,
}

/// Serde's invalid-type and unknown-variant texts quote the offending value, which may be model
/// output, so the text itself is never logged.
pub(super) fn serde_error_kind(error: &serde_json::Error) -> &'static str {
    let text = error.to_string();
    if text.starts_with("missing field") {
        "missing field"
    } else if text.starts_with("invalid type")
        || text.starts_with("invalid value")
        || text.starts_with("invalid length")
    {
        "type mismatch"
    } else if text.starts_with("unknown variant") || text.starts_with("unknown field") {
        "unknown name"
    } else if text.starts_with("duplicate field") {
        "duplicate field"
    } else {
        "other"
    }
}

/// One tool-call delta of a chat chunk, as the Responses events read it.
pub struct ToolCallParts<'a> {
    pub index: u32,
    pub id: Option<&'a str>,
    pub name: Option<&'a str>,
    pub arguments: Option<&'a str>,
}

/// What the Responses events read of one chat chunk: its first choice's delta texts, its tool-call
/// deltas in order and its finish reason.
pub trait ChatChunkParts {
    fn reasoning(&self) -> Option<&str>;
    fn content(&self) -> Option<&str>;
    /// The tool-call delta at position `at` of the delta's list.
    fn tool_call(&self, at: usize) -> Option<ToolCallParts<'_>>;
    fn finish_reason(&self) -> Option<&str>;
}

impl ChatChunkParts for ChatCompletionStreamResponse {
    fn reasoning(&self) -> Option<&str> {
        self.choices.first()?.delta.reasoning_content.as_deref()
    }

    fn content(&self) -> Option<&str> {
        self.choices.first()?.delta.content.as_deref()
    }

    fn tool_call(&self, at: usize) -> Option<ToolCallParts<'_>> {
        let call = self.choices.first()?.delta.tool_calls.as_ref()?.get(at)?;
        let function = call.function.as_ref();
        Some(ToolCallParts {
            index: call.index,
            id: call.id.as_deref(),
            name: function.and_then(|f| f.name.as_deref()),
            arguments: function.and_then(|f| f.arguments.as_deref()),
        })
    }

    fn finish_reason(&self) -> Option<&str> {
        self.choices.first()?.finish_reason.as_deref()
    }
}

impl ResponseStreamEventEmitter {
    pub fn new(response_id: String, model: String, created_at: u64) -> Self {
        Self {
            sequence_number: 0,
            response_id,
            model,
            created_at,
            accumulated_text: String::new(),
            has_emitted_output_item_added: false,
            has_emitted_content_part_added: false,
            output_items: Vec::new(),
            next_output_index: 0,
            current_message_output_index: None,
            current_item_id: None,
            original_request: None,
            effective_tools: None,
            tool_call_items: Vec::new(),
            tool_call_index_high: None,
            reasoning_item: None,
            finish_reason: None,
            cut_call: false,
            background: false,
            encoder: SseEncoder::new(),
            delta_frames: BytesMut::with_capacity(TEXT_DELTA_BLOCK),
            abandoned: false,
        }
    }

    /// Set the original request for including all fields in response.completed.
    pub fn set_original_request(&mut self, request: Arc<ResponsesRequest>) {
        self.background = request.background.unwrap_or(false);
        self.original_request = Some(request);
    }

    pub(crate) fn set_effective_tools(&mut self, tools: Option<Vec<ResponseTool>>) {
        self.effective_tools = tools;
    }

    pub(crate) fn effective_tools(&self) -> Option<&[ResponseTool]> {
        self.effective_tools
            .as_deref()
            .or_else(|| self.original_request.as_ref()?.tools.as_deref())
    }

    /// Cleared when each iteration starts and set when its terminal frame comes, so the finish of
    /// an earlier turn never reads for a later one.
    pub(crate) fn set_finish_reason(&mut self, finish_reason: Option<&str>) {
        self.finish_reason = finish_reason.map(str::to_string);
    }

    pub(crate) fn finish_reason(&self) -> Option<&str> {
        self.finish_reason.as_deref()
    }

    pub(crate) fn abandon(&mut self) {
        self.abandoned = true;
    }

    fn next_sequence(&mut self) -> u64 {
        let seq = self.sequence_number;
        self.sequence_number += 1;
        seq
    }

    /// `response.created`, the first frame of the stream, sent as [`ResponseCreated`].
    pub async fn send_created(&mut self, tx: &SseSender) -> Result<(), String> {
        let sequence_number = self.next_sequence();
        let event = ResponseCreated {
            kind: ResponseEvent::CREATED,
            sequence_number,
            response: CreatedResponse {
                id: &self.response_id,
                object: "response",
                created_at: self.created_at,
                status: if self.background {
                    "queued"
                } else {
                    "in_progress"
                },
                background: self.background,
                model: &self.model,
                output: [],
            },
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            ResponseEvent::CREATED,
            &event,
            tx,
        )
        .await
    }

    /// The `response.queued` event that follows `response.created` on a background stream.
    pub fn emit_queued(&mut self) -> serde_json::Value {
        json!({
            "type": ResponseEvent::QUEUED,
            "sequence_number": self.next_sequence(),
            "response": {
                "id": self.response_id,
                "object": "response",
                "status": "queued",
                "background": true
            }
        })
    }

    /// `response.in_progress`, sent as [`ResponseInProgress`].
    pub async fn send_in_progress(&mut self, tx: &SseSender) -> Result<(), String> {
        let sequence_number = self.next_sequence();
        let event = ResponseInProgress {
            kind: ResponseEvent::IN_PROGRESS,
            sequence_number,
            response: InProgressResponse {
                id: &self.response_id,
                object: "response",
                status: "in_progress",
            },
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            ResponseEvent::IN_PROGRESS,
            &event,
            tx,
        )
        .await
    }

    /// `content_part.added` for the text part, sent as [`ContentPartFrame`] with an empty text.
    pub async fn send_content_part_added(
        &mut self,
        output_index: usize,
        item_id: &str,
        content_index: usize,
        tx: &SseSender,
    ) -> Result<(), String> {
        self.has_emitted_content_part_added = true;
        let event = ContentPartFrame {
            kind: ContentPartEvent::ADDED,
            sequence_number: self.next_sequence(),
            output_index,
            item_id,
            content_index,
            part: OutputTextPart {
                kind: "output_text",
                text: "",
            },
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            ContentPartEvent::ADDED,
            &event,
            tx,
        )
        .await
    }

    /// `output_text.done` with the whole accumulated text, sent as [`OutputTextDone`]; the text is
    /// borrowed, not copied.
    pub async fn send_text_done(
        &mut self,
        output_index: usize,
        item_id: &str,
        content_index: usize,
        tx: &SseSender,
    ) -> Result<(), String> {
        let sequence_number = self.next_sequence();
        let event = OutputTextDone {
            kind: OutputTextEvent::DONE,
            sequence_number,
            output_index,
            item_id,
            content_index,
            text: &self.accumulated_text,
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            OutputTextEvent::DONE,
            &event,
            tx,
        )
        .await
    }

    /// `content_part.done` with the whole accumulated text, sent as [`ContentPartFrame`]; the text
    /// is borrowed, not copied.
    pub async fn send_content_part_done(
        &mut self,
        output_index: usize,
        item_id: &str,
        content_index: usize,
        tx: &SseSender,
    ) -> Result<(), String> {
        let sequence_number = self.next_sequence();
        let event = ContentPartFrame {
            kind: ContentPartEvent::DONE,
            sequence_number,
            output_index,
            item_id,
            content_index,
            part: OutputTextPart {
                kind: "output_text",
                text: &self.accumulated_text,
            },
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            ContentPartEvent::DONE,
            &event,
            tx,
        )
        .await
    }

    // INVARIANT: this method is terminal — it drains internal state via `take()`
    // and must only be called once per emitter lifetime.
    fn terminal<'a>(
        &'a mut self,
        usage: Option<serde_json::Value>,
        error: Option<&'a serde_json::Value>,
    ) -> (ResponseTerminal<'a>, &'a mut SseEncoder) {
        debug_assert!(
            error.is_none() || self.finish_reason.as_deref() == Some("failed"),
            "a terminal with an error must be read under the failed finish reason"
        );
        let output: Vec<serde_json::Value> = self
            .output_items
            .iter_mut()
            .filter_map(|item| {
                if item.status == ItemStatus::Completed {
                    item.item_data.take()
                } else {
                    None
                }
            })
            .collect();

        let (status, incomplete_details) =
            super::utils::response_status(self.finish_reason.as_deref(), self.cut_call);
        let sequence_number = self.next_sequence();
        let event = ResponseTerminal {
            kind: match status {
                ResponseStatus::Failed => ResponseEvent::FAILED,
                ResponseStatus::Incomplete => ResponseEvent::INCOMPLETE,
                _ => ResponseEvent::COMPLETED,
            },
            sequence_number,
            response: TerminalResponse {
                id: &self.response_id,
                object: "response",
                created_at: self.created_at,
                status,
                background: self.background,
                model: &self.model,
                output,
                error: error.map(Cow::Borrowed).or_else(|| {
                    generation_failure_error(self.finish_reason.as_deref()).map(Cow::Owned)
                }),
                incomplete_details,
                usage,
                request: self.original_request.as_ref().map(|req| RequestEcho {
                    instructions: req.instructions.as_deref(),
                    max_output_tokens: req.max_output_tokens,
                    max_tool_calls: req.max_tool_calls,
                    previous_response_id: req.previous_response_id.as_deref(),
                    reasoning: req.reasoning.as_ref(),
                    // The spelling of the stored record (`1e-6`): a 32-bit
                    // field would write `0.000001`.
                    temperature: req.temperature.map(super::utils::exact_f32),
                    top_p: req.top_p.map(super::utils::exact_f32),
                    truncation: req.truncation,
                    user: req.user.as_deref(),
                    parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
                    store: req.store.unwrap_or(true),
                    tools: req.tools.as_deref().unwrap_or_default(),
                    metadata: req
                        .metadata
                        .as_ref()
                        .map_or_else(Cow::default, Cow::Borrowed),
                    tool_choice: req
                        .tool_choice
                        .as_ref()
                        .map_or_else(Cow::default, Cow::Borrowed),
                }),
            },
        };
        (event, &mut self.encoder)
    }

    #[cfg(test)]
    pub fn emit_completed(&mut self, usage: Option<serde_json::Value>) -> serde_json::Value {
        serde_json::to_value(self.terminal(usage, None).0).unwrap()
    }

    pub(crate) async fn close_items(&mut self, tx: &SseSender) -> Result<(), String> {
        self.close_reasoning_item(tx).await?;
        self.close_message_item(tx).await?;
        self.close_tool_call_items(tx).await
    }

    /// Close remaining item event sequences, retaining unfinished wire statuses, and emit exactly
    /// one terminal event.
    pub async fn emit_terminal(
        &mut self,
        usage: Option<serde_json::Value>,
        error: Option<&serde_json::Value>,
        tx: &SseSender,
    ) -> Result<(), String> {
        if error.is_some() && self.finish_reason.as_deref() != Some("failed") {
            self.finish_reason = Some("failed".into());
        }
        self.close_items(tx).await?;
        let abandoned = self.abandoned;
        let (event, encoder) = self.terminal(usage, error);
        let failed = event.kind == ResponseEvent::FAILED;
        Self::send_frame(encoder, abandoned, event.kind, &event, tx).await?;
        if failed {
            // Counted only once the terminal reached the client: a stream that dies before its
            // terminal is not a delivered failure.
            Metrics::record_responses_stream_failure(&self.model, failure_reason(error));
        }
        Ok(())
    }

    fn tool_entries_to_json(
        tools: &[mcp::ToolEntry],
    ) -> Result<Vec<serde_json::Value>, serde_json::Error> {
        openai_bridge::build_mcp_tool_infos(tools)
            .into_iter()
            .map(serde_json::to_value)
            .collect()
    }

    /// The list-tools item's `in_progress` event, carrying `item_id` so a client joins it to the
    /// item's `output_item.added`.
    pub fn emit_mcp_list_tools_in_progress(
        &mut self,
        output_index: usize,
        item_id: &str,
    ) -> serde_json::Value {
        json!({
            "type": McpEvent::LIST_TOOLS_IN_PROGRESS,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id
        })
    }

    pub fn emit_mcp_list_tools_completed(
        &mut self,
        output_index: usize,
        item_id: &str,
        tool_items: &[serde_json::Value],
    ) -> serde_json::Value {
        json!({
            "type": McpEvent::LIST_TOOLS_COMPLETED,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id,
            "tools": tool_items
        })
    }

    /// The list-tools item's `failed` event; the error itself is on the done item, not on this
    /// event.
    pub fn emit_mcp_list_tools_failed(
        &mut self,
        output_index: usize,
        item_id: &str,
    ) -> serde_json::Value {
        json!({
            "type": McpEvent::LIST_TOOLS_FAILED,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id
        })
    }

    pub fn emit_mcp_call_arguments_done(
        &mut self,
        output_index: usize,
        item_id: &str,
        arguments: &str,
    ) -> serde_json::Value {
        json!({
            "type": McpEvent::CALL_ARGUMENTS_DONE,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id,
            "arguments": arguments
        })
    }

    pub fn emit_mcp_call_failed(
        &mut self,
        output_index: usize,
        item_id: &str,
        error: &str,
    ) -> serde_json::Value {
        json!({
            "type": McpEvent::CALL_FAILED,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id,
            "error": error
        })
    }

    fn emit_tool_event(
        &mut self,
        event_type: &'static str,
        output_index: usize,
        item_id: &str,
    ) -> serde_json::Value {
        json!({
            "type": event_type,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id
        })
    }

    pub fn emit_tool_call_in_progress(
        &mut self,
        output_index: usize,
        item_id: &str,
        response_format: ResponseFormat,
    ) -> serde_json::Value {
        let event_type = descriptor(response_format).in_progress_event;
        self.emit_tool_event(event_type, output_index, item_id)
    }

    /// Emit the searching/interpreting/generating event; `None` for formats with no intermediate
    /// phase.
    pub fn emit_tool_call_searching(
        &mut self,
        output_index: usize,
        item_id: &str,
        response_format: ResponseFormat,
    ) -> Option<serde_json::Value> {
        let event_type = descriptor(response_format).searching_event?;
        Some(self.emit_tool_event(event_type, output_index, item_id))
    }

    pub fn emit_tool_call_completed(
        &mut self,
        output_index: usize,
        item_id: &str,
        response_format: ResponseFormat,
    ) -> serde_json::Value {
        let event_type = descriptor(response_format).completed_event;
        self.emit_tool_event(event_type, output_index, item_id)
    }

    pub fn type_str_for_format(response_format: Option<&ResponseFormat>) -> &'static str {
        match response_format {
            Some(format) => descriptor(*format).type_str,
            None => "function_call",
        }
    }

    pub fn emit_function_call_arguments_done(
        &mut self,
        output_index: usize,
        item_id: &str,
        arguments: &str,
    ) -> serde_json::Value {
        json!({
            "type": FunctionCallEvent::ARGUMENTS_DONE,
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id,
            "arguments": arguments
        })
    }

    fn normalize_function_item<'a>(
        &self,
        item: &'a serde_json::Value,
    ) -> Cow<'a, serde_json::Value> {
        if matches!(
            item["type"].as_str(),
            Some("function_call" | "custom_tool_call")
        ) && item["namespace"].is_null()
        {
            if let Some(name) = item["name"].as_str() {
                let tools = self.effective_tools();
                let (name, namespace) = super::utils::resolve_function_identity(tools, name);
                if let Some(namespace) = namespace {
                    let mut item = item.clone();
                    item["name"] = json!(name);
                    item["namespace"] = json!(namespace);
                    return Cow::Owned(item);
                }
            }
        }
        Cow::Borrowed(item)
    }

    /// Sends the `response.output_item.added` event of `item` under `output_index`, the item
    /// borrowed into the frame rather than copied.
    pub async fn send_output_item_added(
        &mut self,
        output_index: usize,
        item: &serde_json::Value,
        tx: &SseSender,
    ) -> Result<(), String> {
        let item = self.normalize_function_item(item);
        let event = OutputItemFrame {
            kind: OutputItemEvent::ADDED,
            sequence_number: self.next_sequence(),
            output_index,
            item: &item,
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            OutputItemEvent::ADDED,
            &event,
            tx,
        )
        .await
    }

    /// Sends the `response.output_item.done` event of `item` at `output_index`, keeping the item
    /// in the record when `retain` is set.
    pub async fn send_output_item_done(
        &mut self,
        output_index: usize,
        item: serde_json::Value,
        retain: bool,
        tx: &SseSender,
    ) -> Result<(), String> {
        let item = match self.normalize_function_item(&item) {
            Cow::Owned(normalized) => normalized,
            Cow::Borrowed(_) => item,
        };
        let sequence_number = self.next_sequence();
        let kept: &serde_json::Value = if retain {
            match Self::output_slot_mut(&mut self.output_items, output_index) {
                Some(tracked) => tracked.item_data.insert(item),
                None => &item,
            }
        } else {
            &item
        };
        let event = OutputItemFrame {
            kind: OutputItemEvent::DONE,
            sequence_number,
            output_index,
            item: kept,
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            OutputItemEvent::DONE,
            &event,
            tx,
        )
        .await
    }

    /// A hosted tool call keeps its item before the sends that can fail on a closed channel, so a
    /// client who leaves during the call still has the call in the record.
    pub fn keep_output_item(&mut self, output_index: usize, item: serde_json::Value) {
        let item = match self.normalize_function_item(&item) {
            Cow::Owned(normalized) => normalized,
            Cow::Borrowed(_) => item,
        };
        if let Some(tracked) = Self::output_slot_mut(&mut self.output_items, output_index) {
            tracked.item_data = Some(item);
        }
    }

    /// Sends the `response.output_item.done` event of the item [`Self::keep_output_item`] kept at
    /// `output_index`; an error when nothing is kept there.
    pub async fn send_kept_output_item_done(
        &mut self,
        output_index: usize,
        tx: &SseSender,
    ) -> Result<(), String> {
        let sequence_number = self.next_sequence();
        let kept = Self::output_slot(&self.output_items, output_index)
            .and_then(|tracked| tracked.item_data.as_ref())
            .ok_or_else(|| format!("no kept item at output index {output_index}"))?;
        let event = OutputItemFrame {
            kind: OutputItemEvent::DONE,
            sequence_number,
            output_index,
            item: kept,
        };
        Self::send_frame(
            &mut self.encoder,
            self.abandoned,
            OutputItemEvent::DONE,
            &event,
            tx,
        )
        .await
    }

    fn generate_item_id(prefix: &str) -> String {
        format!("{}_{}", prefix, Uuid::now_v7().simple())
    }

    /// Allocate next output index and track item, deriving the item-id from `id_prefix` (e.g.
    /// `"msg"`, `"mcp"`, `"ws"` — without trailing `_`).
    pub fn allocate_output_index_with_prefix(&mut self, id_prefix: &str) -> (usize, String) {
        let index = self.next_output_index;
        self.next_output_index += 1;

        let id = Self::generate_item_id(id_prefix);

        self.output_items.push(OutputItemState {
            output_index: index,
            status: ItemStatus::InProgress,
            item_data: None,
        });

        (index, id)
    }

    pub fn allocate_output_index(&mut self, kind: OutputItemKind) -> (usize, String) {
        self.allocate_output_index_with_prefix(kind.id_prefix())
    }

    /// Allocates for a `ResponseFormat`-driven item, falling back to `function_call` (`"fc"`) when
    /// no format applies; the prefix is read off the format descriptor.
    pub fn allocate_output_index_for_format(
        &mut self,
        response_format: Option<ResponseFormat>,
    ) -> (usize, String) {
        let prefix = response_format
            .map(|f| descriptor(f).id_prefix)
            .unwrap_or("fc");
        self.allocate_output_index_with_prefix(prefix)
    }

    fn output_slot_at(slots: &[OutputItemState], output_index: usize) -> Option<usize> {
        match slots.get(output_index) {
            Some(slot) if slot.output_index == output_index => Some(output_index),
            _ => slots
                .iter()
                .position(|slot| slot.output_index == output_index),
        }
    }

    fn output_slot(slots: &[OutputItemState], output_index: usize) -> Option<&OutputItemState> {
        slots.get(Self::output_slot_at(slots, output_index)?)
    }

    fn output_slot_mut(
        slots: &mut [OutputItemState],
        output_index: usize,
    ) -> Option<&mut OutputItemState> {
        slots.get_mut(Self::output_slot_at(slots, output_index)?)
    }

    /// Marks the item completed; the terminal event's output holds completed items only.
    pub fn complete_output_item(&mut self, output_index: usize) {
        if let Some(item) = Self::output_slot_mut(&mut self.output_items, output_index) {
            item.status = ItemStatus::Completed;
        }
    }

    /// Reads non-destructively so the terminal event can still drain state afterwards.
    pub fn finalize(&self, usage: Option<ResponseUsage>) -> ResponsesResponse {
        let output: Vec<ResponseOutputItem> = self
            .output_items
            .iter()
            .filter_map(|item| {
                let data = item.item_data.as_ref()?;
                match ResponseOutputItem::deserialize(data) {
                    Ok(typed) => Some(typed),
                    Err(error) => {
                        warn!(
                            response_id = %self.response_id,
                            output_index = item.output_index,
                            item_type = data["type"].as_str().unwrap_or(""),
                            error_kind = serde_error_kind(&error),
                            "a streamed output item does not read as a typed output item; \
                             the stored object drops it"
                        );
                        None
                    }
                }
            })
            .collect();

        let responses_usage = usage.map(ResponsesUsage::Modern);

        let (status, incomplete_details) =
            super::utils::response_status(self.finish_reason.as_deref(), self.cut_call);

        let mut builder = ResponsesResponse::builder(&self.response_id, &self.model)
            .created_at(self.created_at as i64)
            .status(status)
            .output(output)
            .maybe_copy_from_request(self.original_request.as_deref())
            .maybe_usage(responses_usage);
        if let Some(details) = incomplete_details {
            builder = builder.incomplete_details(details);
        }
        if let Some(error) = generation_failure_error(self.finish_reason.as_deref()) {
            builder = builder.error(error);
        }
        builder.build()
    }

    /// Read this before the terminal event, which drains the items; the stored object keeps them.
    pub fn finalize_failed(
        &self,
        usage: Option<ResponseUsage>,
        error: serde_json::Value,
    ) -> ResponsesResponse {
        let mut response = self.finalize(usage);
        response.status = ResponseStatus::Failed;
        response.error = Some(error);
        response.incomplete_details = None;
        response
    }

    fn include_encrypted_reasoning(&self) -> bool {
        self.original_request
            .as_ref()
            .and_then(|r| r.include.as_deref())
            .is_some_and(|f| f.contains(&IncludeField::ReasoningEncryptedContent))
    }

    pub(crate) fn is_custom_tool(&self, name: &str) -> bool {
        super::utils::is_custom_tool_name(self.effective_tools(), name)
    }

    pub(crate) fn custom_input_events(
        &mut self,
        output_index: usize,
        item_id: &str,
        input: &str,
    ) -> [serde_json::Value; 2] {
        [
            ("response.custom_tool_call_input.delta", "delta"),
            ("response.custom_tool_call_input.done", "input"),
        ]
        .map(|(event_type, field)| {
            json!({
                "type": event_type,
                "sequence_number": self.next_sequence(),
                "output_index": output_index,
                "item_id": item_id,
                field: input,
            })
        })
    }

    fn emit_reasoning_text_done(
        &mut self,
        output_index: usize,
        item_id: &str,
        text: &str,
    ) -> serde_json::Value {
        json!({
            "type": "response.reasoning_text.done",
            "sequence_number": self.next_sequence(),
            "output_index": output_index,
            "item_id": item_id,
            "content_index": 0,
            "text": text
        })
    }

    async fn close_reasoning_item(&mut self, tx: &SseSender) -> Result<(), String> {
        let Some(reasoning) = self.reasoning_item.take() else {
            return Ok(());
        };
        let text_done = self.emit_reasoning_text_done(
            reasoning.output_index,
            &reasoning.item_id,
            &reasoning.text,
        );
        let part_done = json!({
            "type": "response.content_part.done",
            "sequence_number": self.next_sequence(),
            "output_index": reasoning.output_index,
            "item_id": reasoning.item_id,
            "content_index": 0,
            "part": { "type": "reasoning_text", "text": reasoning.text }
        });
        let mut item = json!({
            "id": reasoning.item_id,
            "type": "reasoning",
            "summary": [],
            "content": [{ "type": "reasoning_text", "text": "" }],
            "status": self.message_status()
        });
        if self.include_encrypted_reasoning() {
            item["encrypted_content"] =
                json!(super::utils::encode_reasoning_content(&reasoning.text));
        }
        item["content"][0]["text"] = serde_json::Value::String(reasoning.text);
        let mut sent = Ok(());
        for event in [&text_done, &part_done] {
            if sent.is_ok() {
                sent = self.send_event(event, tx).await;
            }
        }
        let item_sent = self
            .send_output_item_done(reasoning.output_index, item, RETAIN_OUTPUT_ITEM, tx)
            .await;
        self.complete_output_item(reasoning.output_index);
        sent.and(item_sent)
    }

    /// `in_progress` when the generation failed or was cancelled before its end; closing the event
    /// sequence does not imply it succeeded.
    pub(crate) fn message_status(&self) -> &'static str {
        if matches!(
            self.finish_reason.as_deref(),
            Some("failed" | "error" | "cancelled")
        ) {
            "in_progress"
        } else {
            "completed"
        }
    }

    pub(crate) fn function_call_status(&mut self, arguments: &str) -> &'static str {
        let status = super::utils::function_call_status(self.finish_reason.as_deref(), arguments);
        self.cut_call |= status == "incomplete";
        // A token limit, cancellation, steering or unknown finish is not evidence of a malformed
        // call; serde's message can quote private values.
        if status == "incomplete"
            && matches!(self.finish_reason.as_deref(), Some("stop" | "tool_calls"))
        {
            if let Err(error) = serde_json::from_str::<serde_json::Value>(arguments) {
                warn!(
                    response_id = %self.response_id,
                    finish_reason = self.finish_reason.as_deref().unwrap_or_default(),
                    argument_bytes = arguments.len(),
                    json_error_class = ?error.classify(),
                    json_error_line = error.line(),
                    json_error_column = error.column(),
                    "Tool-call arguments are not complete JSON at generation end"
                );
            }
        }
        status
    }

    async fn close_message_item(&mut self, tx: &SseSender) -> Result<(), String> {
        let (Some(output_index), Some(item_id)) = (
            self.current_message_output_index.take(),
            self.current_item_id.take(),
        ) else {
            return Ok(());
        };
        // The part's done events borrow the accumulated text, so they go out before the item takes
        // it; a failed send does not stop the close, and the first failure is reported last.
        let mut sent = Ok(());
        if std::mem::take(&mut self.has_emitted_content_part_added) {
            sent = match self.send_text_done(output_index, &item_id, 0, tx).await {
                Ok(()) => {
                    self.send_content_part_done(output_index, &item_id, 0, tx)
                        .await
                }
                Err(e) => Err(e),
            };
        }
        if std::mem::take(&mut self.has_emitted_output_item_added) {
            let mut item = json!({
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": ""}],
                "status": self.message_status(),
            });
            item["content"][0]["text"] =
                serde_json::Value::String(std::mem::take(&mut self.accumulated_text));
            let item_sent = self
                .send_output_item_done(output_index, item, RETAIN_OUTPUT_ITEM, tx)
                .await;
            sent = sent.and(item_sent);
        }
        self.complete_output_item(output_index);
        sent
    }

    async fn close_tool_call_items(&mut self, tx: &SseSender) -> Result<(), String> {
        let mut sent = Ok(());
        self.tool_call_index_high = None;
        for item in std::mem::take(&mut self.tool_call_items) {
            let status = self.function_call_status(&item.arguments);
            let full = if item.custom {
                let input = super::utils::custom_tool_input(&item.arguments);
                for event in self.custom_input_events(item.output_index, &item.item_id, &input) {
                    if sent.is_ok() {
                        sent = self.send_event(&event, tx).await;
                    }
                }
                json!({
                    "id": item.item_id,
                    "type": "custom_tool_call",
                    "call_id": item.call_id,
                    "name": item.name,
                    "input": input,
                })
            } else {
                let event = self.emit_function_call_arguments_done(
                    item.output_index,
                    &item.item_id,
                    &item.arguments,
                );
                if sent.is_ok() {
                    sent = self.send_event(&event, tx).await;
                }
                json!({
                    "id": item.item_id,
                    "type": "function_call",
                    "call_id": item.call_id,
                    "name": item.name,
                    "arguments": item.arguments,
                    "status": status,
                })
            };
            let item_sent = self
                .send_output_item_done(item.output_index, full, RETAIN_OUTPUT_ITEM, tx)
                .await;
            sent = sent.and(item_sent);
            self.complete_output_item(item.output_index);
        }
        sent
    }

    /// Process a chunk and emit appropriate events: the reasoning delta, the content delta, the
    /// tool-call deltas, then the finish, in that order.
    pub async fn process_chunk(
        &mut self,
        chunk: &impl ChatChunkParts,
        tx: &SseSender,
    ) -> Result<(), String> {
        if let Some(reasoning) = chunk.reasoning().filter(|r| !r.is_empty()) {
            self.process_reasoning_delta(reasoning, tx).await?;
        }
        if let Some(content) = chunk.content().filter(|c| !c.is_empty()) {
            self.process_content_delta(content, tx).await?;
        }
        let mut at = 0;
        while let Some(call) = chunk.tool_call(at) {
            self.process_tool_call_delta(call, tx).await?;
            at += 1;
        }
        if let Some(reason) = chunk.finish_reason() {
            self.finish_reason = Some(reason.to_owned());
            self.close_reasoning_item(tx).await?;
            self.close_message_item(tx).await?;
            self.close_tool_call_items(tx).await?;
        }
        Ok(())
    }

    /// Opened on the first delta so reasoning precedes the answer (OpenAI order).
    async fn process_reasoning_delta(
        &mut self,
        reasoning: &str,
        tx: &SseSender,
    ) -> Result<(), String> {
        if self.reasoning_item.is_none() {
            let (output_index, item_id) = self.allocate_output_index(OutputItemKind::Reasoning);
            let item = json!({
                "id": item_id,
                "type": "reasoning",
                "summary": [],
                "content": [],
                "status": "in_progress"
            });
            self.send_output_item_added(output_index, &item, tx).await?;
            let event = json!({
                "type": "response.content_part.added",
                "sequence_number": self.next_sequence(),
                "output_index": output_index,
                "item_id": item_id,
                "content_index": 0,
                "part": { "type": "reasoning_text", "text": "" }
            });
            self.send_event(&event, tx).await?;
            self.reasoning_item = Some(ReasoningStreamItem {
                output_index,
                item_id,
                text: String::new(),
            });
        }
        if let Some(item) = self.reasoning_item.as_mut() {
            item.text.push_str(reasoning);
            let sequence_number = self.sequence_number;
            self.sequence_number += 1;
            let event = TextDelta {
                head: REASONING_TEXT_DELTA_HEAD,
                sequence_number,
                output_index: item.output_index,
                item_id: &item.item_id,
                content_index: 0,
                delta: reasoning,
            };
            Self::send_text_delta_frame(&mut self.delta_frames, self.abandoned, &event, tx).await?;
        }
        Ok(())
    }

    async fn process_content_delta(&mut self, content: &str, tx: &SseSender) -> Result<(), String> {
        if self.current_item_id.is_none() {
            self.close_reasoning_item(tx).await?;
            let (output_index, item_id) = self.allocate_output_index(OutputItemKind::Message);

            let item = json!({
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "content": []
            });

            self.send_output_item_added(output_index, &item, tx).await?;
            self.has_emitted_output_item_added = true;

            self.current_item_id = Some(item_id);
            self.current_message_output_index = Some(output_index);
        }

        let Some(output_index) = self.current_message_output_index else {
            return Ok(());
        };
        let content_index = 0; // A single content part.

        if !self.has_emitted_content_part_added {
            let Some(item_id) = self.current_item_id.clone() else {
                return Ok(());
            };
            self.send_content_part_added(output_index, &item_id, content_index, tx)
                .await?;
        }

        // The counter is advanced on its field because the guard must not cost a sequence number
        // when it fires.
        let Some(item_id) = self.current_item_id.as_deref() else {
            return Ok(());
        };
        let sequence_number = self.sequence_number;
        self.sequence_number += 1;
        self.accumulated_text.push_str(content);
        let event = TextDelta {
            head: OUTPUT_TEXT_DELTA_HEAD,
            sequence_number,
            output_index,
            item_id,
            content_index,
            delta: content,
        };
        Self::send_text_delta_frame(&mut self.delta_frames, self.abandoned, &event, tx).await
    }

    fn tool_call_item_at(&self, index: u32) -> Option<usize> {
        let items = &self.tool_call_items;
        let own = usize::try_from(index)
            .ok()
            .filter(|&at| items.get(at).is_some_and(|item| item.chat_index == index));
        if own.is_some() {
            return own;
        }
        if self.tool_call_index_high.is_none_or(|high| index > high) {
            return None;
        }
        items.iter().rposition(|item| item.chat_index == index)
    }

    async fn process_tool_call_delta(
        &mut self,
        tc: ToolCallParts<'_>,
        tx: &SseSender,
    ) -> Result<(), String> {
        let pos = match self.tool_call_item_at(tc.index) {
            Some(pos) => pos,
            None => {
                self.close_reasoning_item(tx).await?;
                let (output_index, item_id) =
                    self.allocate_output_index(OutputItemKind::FunctionCall);
                self.tool_call_items.push(ToolCallStreamItem {
                    chat_index: tc.index,
                    output_index,
                    item_id,
                    call_id: tc
                        .id
                        .map_or_else(|| format!("call_{}", Uuid::now_v7()), str::to_owned),
                    name: String::new(),
                    custom: false,
                    arguments: String::new(),
                    added_emitted: false,
                });
                self.tool_call_index_high = self.tool_call_index_high.max(Some(tc.index));
                self.tool_call_items.len() - 1
            }
        };
        let name_delta = tc.name.filter(|n| !n.is_empty());
        let args_delta = tc.arguments.filter(|a| !a.is_empty());

        let arriving_name = name_delta.filter(|_| self.tool_call_items[pos].name.is_empty());
        let arriving_custom = arriving_name.is_some_and(|name| self.is_custom_tool(name));
        let item = &mut self.tool_call_items[pos];
        if let Some(name) = arriving_name {
            item.name = name.to_string();
            item.custom = arriving_custom;
            // The id was minted as a function call's before the name arrived; a custom tool's call
            // takes its own kind's id while nothing has announced the first one.
            if arriving_custom && !item.added_emitted {
                item.item_id = OutputItemKind::CustomToolCall.new_id();
            }
        }
        if let Some(args) = args_delta {
            item.arguments.push_str(args);
        }
        let emit_added =
            !item.added_emitted && (!item.name.is_empty() || !item.arguments.is_empty());
        item.added_emitted |= emit_added;
        let (output_index, custom) = (item.output_index, item.custom);

        if emit_added {
            let announced = &self.tool_call_items[pos];
            let item = if custom {
                json!({
                    "id": announced.item_id,
                    "type": "custom_tool_call",
                    "call_id": announced.call_id,
                    "name": announced.name,
                    "input": "",
                })
            } else {
                json!({
                    "id": announced.item_id,
                    "type": "function_call",
                    "call_id": announced.call_id,
                    "name": announced.name,
                    "arguments": "",
                    "status": "in_progress",
                })
            };
            self.send_output_item_added(output_index, &item, tx).await?;
        }
        // Custom tool calls carry their payload as the raw `input`
        // string of the final item, not as streamed JSON arguments.
        if let Some(delta) = args_delta.filter(|_| !custom) {
            let sequence_number = self.sequence_number;
            self.sequence_number += 1;
            let event = ArgumentsDelta {
                kind: FunctionCallEvent::ARGUMENTS_DELTA,
                sequence_number,
                output_index,
                item_id: &self.tool_call_items[pos].item_id,
                delta,
            };
            Self::send_frame(
                &mut self.encoder,
                self.abandoned,
                FunctionCallEvent::ARGUMENTS_DELTA,
                &event,
                tx,
            )
            .await?;
        }
        Ok(())
    }

    /// Send `event` as one frame: its `type` on the `event:` line (`message` when it has none), its
    /// JSON on the `data:` line, serialized straight into the encoder's buffer.
    pub async fn send_event(
        &mut self,
        event: &serde_json::Value,
        tx: &SseSender,
    ) -> Result<(), String> {
        let event_type = event
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("message");
        self.send_typed(event_type, event, tx).await
    }

    async fn send_typed<T: Serialize>(
        &mut self,
        event_type: &str,
        event: &T,
        tx: &SseSender,
    ) -> Result<(), String> {
        Self::send_frame(&mut self.encoder, self.abandoned, event_type, event, tx).await
    }

    async fn send_frame<T: Serialize>(
        encoder: &mut SseEncoder,
        abandoned: bool,
        event_type: &str,
        event: &T,
        tx: &SseSender,
    ) -> Result<(), String> {
        if abandoned {
            return Ok(());
        }
        let frame = encoder
            .encode_event(event_type, event)
            .map_err(|e| match e {
                SseEncodeError::Json(e) => format!("Failed to serialize event: {e}"),
                SseEncodeError::InvalidEventType => {
                    "Failed to serialize event: its type breaks the frame".to_string()
                }
            })?;
        if tx.send(Ok(frame)).await.is_err() {
            return Err("Client disconnected".to_string());
        }
        Ok(())
    }

    async fn send_text_delta_frame(
        frames: &mut BytesMut,
        abandoned: bool,
        event: &TextDelta<'_>,
        tx: &SseSender,
    ) -> Result<(), String> {
        if abandoned {
            return Ok(());
        }
        // What a frame that failed midway left is not sent ahead of the next.
        frames.clear();
        event
            .write(frames)
            .map_err(|e| format!("Failed to serialize event: {e}"))?;
        if tx.send(Ok(frames.split().freeze())).await.is_err() {
            return Err("Client disconnected".to_string());
        }
        Ok(())
    }

    /// One fragment of a call's arguments under `kind` (a function call's event name or an MCP
    /// call's), sent as [`ArgumentsDelta`].
    pub async fn send_arguments_delta(
        &mut self,
        kind: &'static str,
        delta: &str,
        output_index: usize,
        item_id: &str,
        tx: &SseSender,
    ) -> Result<(), String> {
        let event = ArgumentsDelta {
            kind,
            sequence_number: self.next_sequence(),
            output_index,
            item_id,
            delta,
        };
        self.send_typed(kind, &event, tx).await
    }

    /// Sends the list-tools item's events from `output_item.added` to `output_item.done`, with
    /// `completed` and the tools, or `failed` when the server's listing failed (`error`).
    pub async fn emit_mcp_list_tools_sequence(
        &mut self,
        server_label: &str,
        tools: &[mcp::ToolEntry],
        error: Option<&str>,
        tx: &SseSender,
    ) -> Result<(), String> {
        let (output_index, item_id) = self.allocate_output_index(OutputItemKind::McpListTools);

        let tool_items = Self::tool_entries_to_json(tools).unwrap_or_else(|e| {
            warn!("Failed to serialize McpToolInfo to JSON: {e}");
            Vec::new()
        });

        let item_in_progress = json!({
            "id": item_id,
            "type": "mcp_list_tools",
            "server_label": server_label,
            "tools": []
        });

        self.send_output_item_added(output_index, &item_in_progress, tx)
            .await?;

        let event = self.emit_mcp_list_tools_in_progress(output_index, &item_id);
        self.send_event(&event, tx).await?;

        let event = if error.is_some() {
            self.emit_mcp_list_tools_failed(output_index, &item_id)
        } else {
            self.emit_mcp_list_tools_completed(output_index, &item_id, &tool_items)
        };
        self.send_event(&event, tx).await?;

        let mut item_done = json!({
            "id": item_id,
            "type": "mcp_list_tools",
            "server_label": server_label,
            "tools": tool_items
        });
        if let Some(error) = error {
            item_done["error"] = json!(error);
        }

        self.send_output_item_done(output_index, item_done, RETAIN_OUTPUT_ITEM, tx)
            .await?;

        self.complete_output_item(output_index);

        Ok(())
    }
}

/// A Responses stream waits for its first backend request to start before returning HTTP 200.
pub(crate) type StreamStartupSender = oneshot::Sender<Result<Option<IssuedHeader>, Response>>;
pub(crate) type StreamStartupReceiver = oneshot::Receiver<Result<Option<IssuedHeader>, Response>>;

pub(crate) fn stream_startup_channel() -> (StreamStartupSender, StreamStartupReceiver) {
    oneshot::channel()
}

#[must_use]
pub(crate) fn signal_stream_startup(
    startup: &mut Option<StreamStartupSender>,
    result: Result<Option<IssuedHeader>, Response>,
) -> bool {
    let Some(startup) = startup.take() else {
        return true;
    };

    startup.send(result).is_ok()
}

pub(crate) async fn await_stream_startup(
    startup: StreamStartupReceiver,
    rx: SseReceiver,
) -> Response {
    match startup.await {
        Ok(Ok(issued)) => with_issued_session(build_sse_response(rx), issued),
        Ok(Err(response)) => response,
        Err(_) => error::internal_error(
            "responses_stream_startup_failed",
            "Streaming response failed before backend request startup",
        ),
    }
}

pub(crate) fn with_issued_session(
    mut response: Response,
    issued: Option<IssuedHeader>,
) -> Response {
    if let Some(IssuedHeader(name, value)) = issued {
        response.headers_mut().insert(name, value);
    }
    response
}

pub(crate) fn build_sse_response(rx: SseReceiver) -> Response {
    build_sse_response_from_stream(ReceiverStream::new(rx))
}

#[expect(
    clippy::expect_used,
    reason = "Response::builder with static headers and valid status code is infallible"
)]
pub(crate) fn build_sse_response_from_stream<S>(stream: S) -> Response
where
    S: Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(
            CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        )
        .header("Cache-Control", HeaderValue::from_static("no-cache"))
        .header("Connection", HeaderValue::from_static("keep-alive"))
        .body(Body::from_stream(stream))
        .expect("infallible: static headers and valid status code")
}

/// Both guards go when the body is dropped; the reservation attachment's `Drop` abandons a
/// reservation the stream did not settle.
pub(crate) type BodyGuards = (Option<LoadGuards>, Option<ReservationAttachment>);

pub(crate) fn body_guards(
    load_guards: Option<LoadGuards>,
    reservation: Option<&Arc<SharedReservationHandle>>,
) -> BodyGuards {
    (
        load_guards,
        reservation.map(|handle| ReservationAttachment::new(Arc::clone(handle))),
    )
}

pub(crate) fn attach_mcp_server_label(
    item: &mut serde_json::Value,
    server_label: Option<&str>,
    response_format: Option<&ResponseFormat>,
) {
    if let (Some(label), Some(ResponseFormat::Passthrough)) = (server_label, response_format) {
        item["server_label"] = json!(label);
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/streaming/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/streaming/namespace_tests.rs"]
mod namespace_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/streaming/process_chunk_tests.rs"]
mod process_chunk_tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/streaming/serde_error_kind_tests.rs"]
mod serde_error_kind_tests;
