//! Conversion utilities for translating between /v1/responses and /v1/chat/completions formats
//!
//! This module implements the conversion approach where:
//! 1. ResponsesRequest → ChatCompletionRequest (for backend processing)
//! 2. ChatCompletionResponse → ResponsesResponse (for client response)

use std::{borrow::Cow, cell::Cell, collections::HashSet, ops::Range, sync::Arc};

use llm_tokenizer::{
    traits::{AppendedStep, DecoderChain},
    CachedTokenizer, HuggingFaceTokenizer, TokenizerTrait,
};
use openai_protocol::{
    chat::{
        AssistantReasoning, ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
        MessageContent,
    },
    common::{
        ChatLogProbs, ChatLogProbsContent, ContentPart, FunctionCallResponse, ImageUrl,
        JsonSchemaFormat, ResponseFormat, Tool, ToolCall, ToolChoice, ToolChoiceValue, TopLogProb,
        Usage,
    },
    profile::ProviderProfile,
    responses::{
        CustomToolCallOutputContent, CustomToolInputContentPart, IncludeField, ResponseContentPart,
        ResponseInput, ResponseInputOutputItem, ResponseOutputItem,
        ResponseReasoningContent::ReasoningText, ResponseTool, ResponseUsage, ResponsesRequest,
        ResponsesResponse, ResponsesUsage, StringOrContentParts, TextConfig, TextFormat,
    },
    UNKNOWN_MODEL_ID,
};
use symphony::{DropReason, Event, Events};
use tracing::{debug, warn};

use crate::routers::{
    common::responses_compat::{format_agent_message_text, lower_call_id_less_tool_output_parts},
    grpc::{
        common::responses::{
            history::hosted_call_result,
            streaming::OutputItemKind,
            utils::{
                custom_tool_input, custom_tool_names, cut_call, decode_reasoning_content,
                encode_reasoning_content, extract_tools_from_response_tools, function_call_status,
                generation_failure_error, resolve_function_identity, response_status,
            },
        },
        proto_wrapper::ProtoOutputLogProbs,
        regular::processor::{RankLayout, ResponseProcessor, SCORE_LAYOUT},
        spec::ChatResponseSpec,
        utils::{in_chunks, requested_alternatives},
    },
};

/// Why a Responses request does not convert to a chat request, and the code
/// its refusal is answered under: a content part the chat pipeline has no
/// form for, in a message or in a function output, is the chat route's own
/// `unsupported_content_part`; every other refusal keeps
/// `convert_request_failed`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum ConversionError {
    /// An input item kind this path does not carry.
    #[error("Unsupported input item type")]
    UnsupportedItem,
    /// A content part of a message item the chat pipeline has no form for
    /// (see `response_parts_to_message_content`).
    #[error("Unsupported content part type {part:?} for gRPC backends: {why}")]
    UnsupportedContentPart {
        part: &'static str,
        why: &'static str,
    },
    /// A function output with a part the text-only chat path cannot carry
    /// (`StringOrContentParts::to_text_only`).
    #[error("{0}")]
    UnsupportedToolOutput(String),
    #[error("Request must contain at least one message")]
    NoMessages,
    /// A tool result no call before it issued, or for a call already answered
    /// (see `ProviderProfile::unanswerable_tool_result`).
    #[error("No tool call found for function call output with call_id '{0}'")]
    UnansweredToolResult(String),
}

impl ConversionError {
    /// The error envelope's code for this refusal.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::UnsupportedContentPart { .. } | Self::UnsupportedToolOutput(_) => {
                "unsupported_content_part"
            }
            Self::UnsupportedItem | Self::NoMessages | Self::UnansweredToolResult(_) => {
                "convert_request_failed"
            }
        }
    }
}

/// Convert a ResponsesRequest to ChatCompletionRequest for processing through the chat pipeline
///
/// # Conversion Logic
/// - `input` (text/items) → `messages` (chat messages)
/// - `instructions` → system message (prepended)
/// - `max_output_tokens` → `max_completion_tokens`
/// - `stop` → `stop` (the engine's stop list and the gateway's own trim of a
///   matched sequence both read it from the chat request)
/// - `tools` → function tools extracted from ResponseTools
/// - `tool_choice` → passed through from request
/// - the sampling knobs (`temperature`, `top_p`, `frequency_penalty`, `presence_penalty`,
///   `top_k`, `min_p`, `repetition_penalty`) → their chat twins; the three the Responses
///   request keeps as plain values cross only when set
/// - Response-specific fields (previous_response_id, conversation) are handled by router
pub(crate) fn responses_to_chat(
    req: &ResponsesRequest,
) -> Result<ChatCompletionRequest, ConversionError> {
    responses_to_chat_with_tools(req, None)
}

/// What a tool loop has folded of its request so far: the chat messages of
/// the instructions and of the first `items` input items. The loop grows its
/// request at the end alone (`build_next_request`), so a later turn folds the
/// items behind those and copies no earlier item again; incremental parity
/// requires each carry to start at a flush boundary (`!keeps_pending_results`)
/// and hold no `McpCall` before closing an open assistant turn (upheld by
/// `record_call`).
#[derive(Default)]
pub(super) struct FoldedInput {
    messages: Vec<ChatMessage>,
    items: usize,
    started: bool,
    /// The fold met no image: each turn hands its messages to the request
    /// and keeps nothing; a turn folds from the start unless the request
    /// came back (`take_back`).
    lent: bool,
}

impl FoldedInput {
    /// Takes back the request the last turn sent where nothing else holds it
    /// any more: its messages are the fold of the items that turn saw, which
    /// nothing changes behind the `Arc`, so the next turn folds the items
    /// behind them alone. A request still held elsewhere is left to its
    /// holder, and the next turn folds from the start.
    pub(super) fn take_back(&mut self, request: Arc<ChatCompletionRequest>) {
        if !self.lent {
            return;
        }
        if let Some(request) = Arc::into_inner(request) {
            self.messages = request.messages;
            self.started = true;
        }
    }
}

/// [`responses_to_chat`] for a turn of the MCP tool loop. The MCP tools the
/// loop offers join the request's function tools while that list is being
/// built, so the request holds one list, wrapped once, and no iteration copies
/// the schemas again; the list is present even when both are empty, as the
/// loop has always sent it. The input is folded over what the turns before
/// this one folded: each carry starts at a flush boundary (`FoldedInput`), so
/// the messages kept from the last turn are the fold of the items that turn saw,
/// and this turn folds the items behind them alone. The request holds a
/// copy of the kept messages; an image's text is shared between the two, so
/// it is copied once a request, not once a turn. A plain text input converts
/// as it always did: the loop turns it into items on its first build. A loop
/// whose first fold holds no image keeps no copy, since a copy shares no
/// other text: each turn hands the folded messages to its request and takes
/// them back behind the turn ([`FoldedInput::take_back`]); a turn whose
/// request did not come back folds from the start, as the whole conversion
/// does.
pub(super) fn responses_to_chat_in_tool_loop(
    req: &ResponsesRequest,
    mcp_chat_tools: &[Tool],
    folded: &mut FoldedInput,
) -> Result<ChatCompletionRequest, ConversionError> {
    let ResponseInput::Items(items) = &req.input else {
        return responses_to_chat_with_tools(req, Some(mcp_chat_tools));
    };
    if !folded.started || items.len() < folded.items {
        folded.messages.clear();
        folded.items = 0;
        folded.started = true;
        push_instructions(&mut folded.messages, req);
    }
    if let Err(err) = fold_items(&mut folded.messages, &items[folded.items..]) {
        folded.started = false;
        return Err(err);
    }
    folded.items = items.len();
    if folded.lent || !folded.messages.iter().any(holds_image) {
        folded.lent = true;
        folded.started = false;
        let messages = std::mem::take(&mut folded.messages);
        return chat_request_over(req, messages, Some(mcp_chat_tools));
    }
    chat_request_over(req, folded.messages.clone(), Some(mcp_chat_tools))
}

/// Whether a folded message holds an image, the part whose text a copy of
/// the message shares. An image part of a user message alone counts: a loop
/// whose first fold holds another media part, or an image in a message of
/// another role, lends its messages as a loop with no image does.
fn holds_image(message: &ChatMessage) -> bool {
    matches!(
        message,
        ChatMessage::User { content: MessageContent::Parts(parts), .. }
            if parts.iter().any(|part| matches!(part, ContentPart::ImageUrl { .. }))
    )
}

/// The system message of the request's instructions, where it has them.
fn push_instructions(messages: &mut Vec<ChatMessage>, req: &ResponsesRequest) {
    if let Some(instructions) = &req.instructions {
        messages.push(ChatMessage::System {
            content: MessageContent::Text(instructions.clone()),
            name: None,
            ext: Default::default(),
            extra: Default::default(),
        });
    }
}

fn responses_to_chat_with_tools(
    req: &ResponsesRequest,
    mcp_chat_tools: Option<&[Tool]>,
) -> Result<ChatCompletionRequest, ConversionError> {
    let mut messages = Vec::new();

    // 1. Add system message if instructions provided
    push_instructions(&mut messages, req);

    // 2. Convert input to chat messages
    match &req.input {
        ResponseInput::Text(text) => {
            // Simple text input → user message
            messages.push(ChatMessage::User {
                ext: Default::default(),
                content: MessageContent::Text(text.clone()),
                name: None,
                extra: Default::default(),
            });
        }
        ResponseInput::Items(items) => {
            // Structured items → convert each to appropriate chat message.
            // Assistant-side items are merged into one assistant turn by
            // `push_chat_message`; see its doc comment.
            fold_items(&mut messages, items)?;
        }
    }

    chat_request_over(req, messages, mcp_chat_tools)
}

/// The chat request over the folded messages of `req`: the tail both roads of
/// the conversion share.
fn chat_request_over(
    req: &ResponsesRequest,
    messages: Vec<ChatMessage>,
    mcp_chat_tools: Option<&[Tool]>,
) -> Result<ChatCompletionRequest, ConversionError> {
    // Ensure we have at least one message
    if messages.is_empty() {
        return Err(ConversionError::NoMessages);
    }

    // 3. Extract function tools from ResponseTools; the tool loop's MCP tools
    // join them here, while the list is still being built (see
    // `responses_to_chat_in_tool_loop` and `chat_tools`).
    let (tools, tool_choice) = chat_tools(req, mcp_chat_tools);

    // 4. Build ChatCompletionRequest
    let model = if req.model.is_empty() {
        UNKNOWN_MODEL_ID.to_string()
    } else {
        req.model.clone()
    };

    // A tool result no call of the assistant turn right before it issued
    // (unknown id, already answered, or no prior call) is a malformed
    // history under the contracts that say so (the public API's words for
    // it), answered as a bad request, not sent to the engine as a turn the
    // model never asked for. The history loader keeps a stored turn with its
    // calls and drops a stored result whose call did not survive the reload
    // (`history::load_history`), so a result with no call before it here is
    // the client's.
    if let Some(call_id) = ProviderProfile::for_model(&model).unanswerable_tool_result(&messages) {
        return Err(ConversionError::UnansweredToolResult(call_id.to_string()));
    }

    Ok(chat_request(req, model, messages, tools, tool_choice))
}

/// Defer `McpCall` results while an unanswered client call is open in the
/// current assistant turn; flush them before tool outputs or later turns.
fn fold_items(
    messages: &mut Vec<ChatMessage>,
    items: &[ResponseInputOutputItem],
) -> Result<(), ConversionError> {
    let mut pending_results = Vec::new();
    let mut client_call_open = false;
    for item in items {
        push_item(messages, &mut pending_results, &mut client_call_open, item)?;
    }
    messages.append(&mut pending_results);
    Ok(())
}

fn keeps_pending_results(item: &ResponseInputOutputItem) -> bool {
    matches!(
        item,
        ResponseInputOutputItem::AdditionalTools { .. }
            | ResponseInputOutputItem::ToolSearchCall { .. }
            | ResponseInputOutputItem::ToolSearchOutput { .. }
            | ResponseInputOutputItem::WebSearchCall { .. }
            | ResponseInputOutputItem::McpListTools { .. }
            | ResponseInputOutputItem::McpApprovalRequest { .. }
            | ResponseInputOutputItem::McpCall { .. }
            | ResponseInputOutputItem::FunctionToolCall { output: None, .. }
            | ResponseInputOutputItem::CustomToolCall { .. }
    )
}

fn continues_assistant_turn(item: &ResponseInputOutputItem) -> bool {
    match item {
        ResponseInputOutputItem::Reasoning { .. } => true,
        ResponseInputOutputItem::Message { role, .. }
        | ResponseInputOutputItem::SimpleInputMessage { role, .. } => role == "assistant",
        _ => false,
    }
}

/// Fold one Responses input item into the chat messages: a message for its
/// role, a tool call of the history (and its result, once it ran), a
/// reasoning item as the assistant's thought, a tool output as a tool
/// message; the gateway's own records of a hosted tool session add nothing,
/// and the item kinds this path does not carry are refused.
fn push_item(
    messages: &mut Vec<ChatMessage>,
    pending_results: &mut Vec<ChatMessage>,
    client_call_open: &mut bool,
    item: &ResponseInputOutputItem,
) -> Result<(), ConversionError> {
    if !keeps_pending_results(item) {
        let flushed = !pending_results.is_empty();
        messages.append(pending_results);
        if flushed || !continues_assistant_turn(item) {
            *client_call_open = false;
        }
    }
    match item {
        ResponseInputOutputItem::AdditionalTools { .. }
        | ResponseInputOutputItem::ToolSearchCall { .. }
        | ResponseInputOutputItem::ToolSearchOutput { .. }
        | ResponseInputOutputItem::WebSearchCall { .. } => {}
        ResponseInputOutputItem::AgentMessage {
            author,
            recipient,
            content,
            ..
        } => {
            let text = format_agent_message_text(author, recipient, content).map_err(|part| {
                ConversionError::UnsupportedContentPart {
                    part,
                    why: "only plaintext \"input_text\" parts are carried in an agent_message",
                }
            })?;
            push_role_message(messages, "user", MessageContent::Text(text))?;
        }
        ResponseInputOutputItem::SimpleInputMessage { content, role, .. } => {
            let content = match content {
                StringOrContentParts::String(s) => MessageContent::Text(s.clone()),
                StringOrContentParts::Array(parts) => response_parts_to_message_content(parts)?,
            };
            push_role_message(messages, role, content)?;
        }
        ResponseInputOutputItem::Message { role, content, .. } => {
            push_role_message(messages, role, response_parts_to_message_content(content)?)?;
        }
        ResponseInputOutputItem::FunctionToolCall {
            call_id,
            name,
            namespace,
            arguments,
            output,
            ..
        } => {
            // Tool call from history: the assistant's decision,
            // then the tool result if the output is present.
            push_chat_message(
                messages,
                assistant_tool_call(call_id, name, namespace.as_deref(), arguments.clone()),
            );
            if let Some(output_text) = output {
                messages.push(tool_result(call_id, output_text.clone()));
            } else {
                *client_call_open = true;
            }
        }
        ResponseInputOutputItem::Reasoning {
            content,
            encrypted_content,
            ..
        } => {
            let reasoning_text = reasoning_text(content, encrypted_content.as_deref());
            if !reasoning_text.is_empty() {
                let assistant = ChatMessage::Assistant {
                    content: None,
                    name: None,
                    refusal: None,
                    audio: None,
                    function_call: None,
                    tool_calls: None,
                    reasoning: AssistantReasoning {
                        text: Some(reasoning_text),
                    },
                    ext: Default::default(),
                    extra: Default::default(),
                };
                push_chat_message(messages, assistant);
            }
        }
        ResponseInputOutputItem::FunctionCallOutput {
            call_id,
            name,
            namespace,
            output,
            ..
        } => {
            if let Some(call_id) = call_id.as_deref().filter(|id| !id.is_empty()) {
                // Function call output - add as tool message
                // The Chat path uses the call_id alone
                messages.push(tool_result(
                    call_id,
                    output
                        .to_text_only()
                        .map_err(ConversionError::UnsupportedToolOutput)?,
                ));
            } else {
                let parts = lower_call_id_less_tool_output_parts(
                    name.as_deref(),
                    namespace.as_deref(),
                    output.clone(),
                );
                push_role_message(messages, "user", response_parts_to_message_content(&parts)?)?;
            }
        }
        // A hosted tool call of a stored turn replays as the
        // assistant's call and, once it ran, its result: the
        // model sees what it asked for and what it got, as it
        // does for a function call.
        ResponseInputOutputItem::McpCall {
            id,
            name,
            arguments,
            output,
            error,
            status,
            ..
        } => {
            push_chat_message(
                messages,
                assistant_tool_call(id, name, None, arguments.clone()),
            );
            if let Some(result) =
                hosted_call_result(output.as_deref(), error.as_ref(), status.as_deref())
            {
                let result = tool_result(id, result);
                if *client_call_open {
                    pending_results.push(result);
                } else {
                    messages.push(result);
                }
            }
        }
        // The gateway's own record of a hosted tool session (the
        // tools it listed, the approval it asked for): nothing
        // the model said or was told.
        ResponseInputOutputItem::McpListTools { .. }
        | ResponseInputOutputItem::McpApprovalRequest { .. } => {}
        ResponseInputOutputItem::McpApprovalResponse { .. }
        | ResponseInputOutputItem::ComputerCall { .. }
        | ResponseInputOutputItem::ComputerCallOutput { .. } => {
            return unsupported(Some("Approval item reached chat conversion"));
        }
        ResponseInputOutputItem::ImageGenerationCall { .. } => {
            return unsupported(Some(
                "image_generation_call input item reached chat conversion",
            ));
        }
        ResponseInputOutputItem::Compaction { .. }
        | ResponseInputOutputItem::ItemReference { .. } => {
            return unsupported(None);
        }
        // Custom tool history replays as the function tool_call the
        // request-side downgrade produces ({"input": "..."}) plus a
        // plain tool message for the client's output.
        ResponseInputOutputItem::CustomToolCall {
            call_id,
            input,
            name,
            namespace,
            ..
        } => {
            push_chat_message(
                messages,
                assistant_tool_call(
                    call_id,
                    name,
                    namespace.as_deref(),
                    serde_json::json!({ "input": input }).to_string(),
                ),
            );
            *client_call_open = true;
        }
        ResponseInputOutputItem::CustomToolCallOutput {
            call_id, output, ..
        } => {
            messages.push(tool_result(call_id, custom_tool_output_text(output)));
        }
        ResponseInputOutputItem::ShellCall { .. }
        | ResponseInputOutputItem::ShellCallOutput { .. } => {
            return unsupported(Some("Shell tool item reached chat conversion"));
        }
        ResponseInputOutputItem::ApplyPatchCall { .. }
        | ResponseInputOutputItem::ApplyPatchCallOutput { .. } => {
            return unsupported(Some("apply_patch item reached chat conversion"));
        }
        // T5 schema-only: forced-cascade arm, no behavior.
        ResponseInputOutputItem::LocalShellCall { .. }
        | ResponseInputOutputItem::LocalShellCallOutput { .. } => {
            return unsupported(None);
        }
        ResponseInputOutputItem::Program { .. } | ResponseInputOutputItem::ProgramOutput { .. } => {
            return unsupported(Some(
                "Programmatic tool calling item reached chat conversion",
            ));
        }
    }
    Ok(())
}

/// The refusal of an item kind this path does not carry, warned about where
/// the kind says why.
fn unsupported(warning: Option<&'static str>) -> Result<(), ConversionError> {
    if let Some(warning) = warning {
        warn!(function = "responses_to_chat", "{warning}");
    }
    Err(ConversionError::UnsupportedItem)
}

/// A tool's result for the call it answers, as the chat history carries it.
fn tool_result(call_id: &str, content: String) -> ChatMessage {
    ChatMessage::Tool {
        content: MessageContent::Text(content),
        tool_call_id: call_id.to_string(),
        extra: Default::default(),
    }
}

/// A reasoning item's text: the plain text, else what a `store=false`
/// client handed back as the opaque blob this gateway produced.
fn reasoning_text(
    content: &[openai_protocol::responses::ResponseReasoningContent],
    encrypted_content: Option<&str>,
) -> String {
    let reasoning_text = content
        .iter()
        .map(|c| match c {
            ReasoningText { text } => text.as_str(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    if reasoning_text.is_empty() {
        return encrypted_content
            .and_then(decode_reasoning_content)
            .unwrap_or_default();
    }
    reasoning_text
}

/// A custom tool's output as text: its string, or its text parts joined.
fn custom_tool_output_text(output: &CustomToolCallOutputContent) -> String {
    match output {
        CustomToolCallOutputContent::Text(s) => s.clone(),
        CustomToolCallOutputContent::Parts(parts) => parts
            .iter()
            .filter_map(|p| match p {
                CustomToolInputContentPart::InputText { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// The chat tools and tool choice of a Responses request: its function tools,
/// with the tool loop's MCP tools joined while the list is being built, so the
/// request holds one list and no iteration copies the schemas again.
/// `tool_choice: none` forbids calls; offering the schemas anyway makes the
/// model re-issue calls on replayed histories, and with parsing disabled the
/// raw call markup leaks into the message text, so the request's own tools are
/// withheld then while the MCP tools stay offered. The chat and Messages paths
/// render the tools under `none` as the engine's own server does for every
/// API (`utils::request_as_rendered`), so the same request renders a different
/// prompt here: a known divergence, kept until this API's rule is decided on
/// its own. A DeepSeek prompt lists no tool under `none` on every path, the
/// MCP tools included (`ProviderProfile::prompt_tools`). Under the loop the
/// list is present even when both are empty, as the loop has always sent one;
/// the plain conversion carries none when there are no tools.
fn chat_tools(
    req: &ResponsesRequest,
    mcp_chat_tools: Option<&[Tool]>,
) -> (Option<Arc<[Tool]>>, Option<ToolChoice>) {
    let tool_choice = req.tool_choice.as_ref().map(|tc| tc.to_chat_tool_choice());
    // Under `none` the request's own tools are withheld, so their schemas are
    // not copied out of the request at all.
    let function_tools = if matches!(tool_choice, Some(ToolChoice::Value(ToolChoiceValue::None))) {
        Vec::new()
    } else {
        extract_tools_from_response_tools(req.tools.as_deref())
    };
    let tools = match mcp_chat_tools {
        Some(mcp_chat_tools) => {
            let mut all_tools = function_tools;
            all_tools.extend(mcp_chat_tools.iter().cloned());
            Some(all_tools.into())
        }
        None if function_tools.is_empty() => None,
        None => Some(function_tools.into()),
    };
    (tools, tool_choice)
}

/// Only `include` asks for scores. `top_logprobs` sets the number of alternatives.
/// This gateway's streamed events do not carry logprobs yet.
fn wants_output_text_logprobs(req: &ResponsesRequest) -> bool {
    !req.stream.unwrap_or(false)
        && req
            .include
            .as_deref()
            .is_some_and(|fields| fields.contains(&IncludeField::MessageOutputTextLogprobs))
}

/// The chat request of the converted messages and tools, with the sampling,
/// streaming and reasoning fields the Responses request sets.
fn chat_request(
    req: &ResponsesRequest,
    model: String,
    messages: Vec<ChatMessage>,
    tools: Option<Arc<[Tool]>>,
    tool_choice: Option<ToolChoice>,
) -> ChatCompletionRequest {
    let is_streaming = req.stream.unwrap_or(false);
    let logprobs = wants_output_text_logprobs(req);
    ChatCompletionRequest {
        messages,
        model,
        temperature: req.temperature,
        // The chat twins of these five knobs are `Option`s whose `None` lets
        // the model's own defaults fill the knob; three of them are plain
        // values with serde defaults on the Responses request and cross only
        // when set, or every request would carry the sentinels.
        frequency_penalty: req.frequency_penalty,
        presence_penalty: req.presence_penalty,
        top_k: req.top_k_if_set(),
        min_p: req.min_p_if_set(),
        repetition_penalty: req.repetition_penalty_if_set(),
        max_completion_tokens: req.max_output_tokens,
        stream: is_streaming,
        // Preserve caller-provided stream_options (e.g. `include_obfuscation: false`
        // on the Responses API) and only default `include_usage` when the caller
        // did not set it. Non-streaming requests intentionally drop stream_options.
        stream_options: if is_streaming {
            let mut opts = req.stream_options.clone().unwrap_or_default();
            if opts.include_usage.is_none() {
                opts.include_usage = Some(true);
            }
            Some(opts)
        } else {
            None
        },
        parallel_tool_calls: req.parallel_tool_calls,
        logprobs,
        // MLX disables scoring at zero. An omitted count requests the sampled
        // score and leaves the answer's list of alternatives empty.
        top_logprobs: req.top_logprobs.filter(|&count| logprobs && count > 0),
        top_p: req.top_p,
        // The engine's stop list and the gateway's own trim of a matched
        // sequence both read the chat request's `stop`, on every turn.
        stop: req.stop.clone(),
        skip_special_tokens: true,
        tools,
        tool_choice,
        response_format: map_text_to_response_format(req.text.as_ref()),
        reasoning_effort: req
            .reasoning
            .as_ref()
            .and_then(|r| r.effort)
            .map(|effort| effort.as_str().to_string()),
        // `Default` leaves these false while the HTTP layer defaults them to
        // true; without them a reasoning model's <think> block comes back as
        // message text with any constrained tool-call JSON embedded in it.
        separate_reasoning: true,
        stream_reasoning: is_streaming,
        ..Default::default()
    }
}

/// Convert Responses content parts to chat message content. Text, output
/// text and refusals become text parts and an `input_image` with a URL
/// becomes an `image_url` part. The parts the chat pipeline has no form for
/// are refused, never dropped: an `input_file` (chat messages carry text,
/// image, audio and video parts and no file part, and the gateway keeps no
/// file store to resolve one from) and an `input_image` that names only a
/// `file_id`. A request answered as if such a part had not been sent is a
/// wrong answer the client cannot detect.
fn response_parts_to_message_content(
    content: &[ResponseContentPart],
) -> Result<MessageContent, ConversionError> {
    let mut parts = Vec::new();
    for part in content {
        match part {
            ResponseContentPart::InputText { text }
            | ResponseContentPart::OutputText { text, .. } => {
                parts.push(ContentPart::Text {
                    text: text.clone(),
                    extra: Default::default(),
                });
            }
            ResponseContentPart::Refusal { refusal } => {
                parts.push(ContentPart::Text {
                    text: refusal.clone(),
                    extra: Default::default(),
                });
            }
            ResponseContentPart::InputImage {
                image_url: Some(url),
                ..
            } => {
                parts.push(ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: url.clone().into(),
                        detail: None,
                        max_long_side_pixel: None,
                        extra: Default::default(),
                    },
                    extra: Default::default(),
                });
            }
            ResponseContentPart::InputImage {
                image_url: None, ..
            } => {
                return Err(ConversionError::UnsupportedContentPart {
                    part: "input_image",
                    why: "it names no image_url, and a file_id is not resolvable here",
                });
            }
            ResponseContentPart::InputFile { .. } => {
                return Err(ConversionError::UnsupportedContentPart {
                    part: "input_file",
                    why: "the chat pipeline carries no file part",
                });
            }
        }
    }
    // Plain text stays a string, as it did before parts were carried at all;
    // the one text part moves out of the list instead of being copied again.
    Ok(match parts.pop() {
        None => MessageContent::Text(String::new()),
        Some(ContentPart::Text { text, .. }) if parts.is_empty() => MessageContent::Text(text),
        Some(last) => {
            parts.push(last);
            MessageContent::Parts(parts)
        }
    })
}

/// Append a role-tagged input message. A `developer` turn folds into the
/// leading system message: OpenAI ranks it with `system`, above `user`, and
/// appended unlabelled it reads as one more conversational turn that the
/// latest user message is free to override. The fold carries text only, so a
/// media part in a developer item is refused here instead of being dropped on
/// the way: media parts are taken in user messages.
fn push_role_message(
    messages: &mut Vec<ChatMessage>,
    role: &str,
    content: MessageContent,
) -> Result<(), ConversionError> {
    if role != "developer" {
        push_chat_message(messages, role_to_chat_message(role, content));
        return Ok(());
    }
    if let MessageContent::Parts(parts) = &content {
        if let Some(part) = parts.iter().find_map(unfoldable_part_name) {
            return Err(ConversionError::UnsupportedContentPart {
                part,
                why: "a developer message folds into the system text, and media parts are taken in user messages",
            });
        }
    }
    let text = content.to_simple_string();
    match messages.first_mut() {
        Some(ChatMessage::System {
            content: MessageContent::Text(existing),
            ..
        }) => {
            existing.push_str("\n\nDeveloper instructions:\n");
            existing.push_str(&text);
        }
        _ => messages.insert(
            0,
            ChatMessage::System {
                content: MessageContent::Text(format!("Developer instructions:\n{text}")),
                name: None,
                ext: Default::default(),
                extra: Default::default(),
            },
        ),
    }
    Ok(())
}

/// The name of a part the developer fold would drop (`ContentPart::text` has
/// no text for it). The Responses conversion produces `image_url` parts from
/// `input_image` and no other media part, so that is the name a client sees;
/// the chat kinds this conversion never produces keep their own tag.
fn unfoldable_part_name(part: &ContentPart) -> Option<&'static str> {
    match part {
        ContentPart::Text { .. } | ContentPart::Refusal { .. } => None,
        ContentPart::ImageUrl { .. } => Some("input_image"),
        ContentPart::AudioUrl { .. } => Some("audio_url"),
        ContentPart::InputAudio { .. } => Some("input_audio"),
        ContentPart::VideoUrl { .. } => Some("video_url"),
        ContentPart::Unknown(_) => Some("unknown"),
    }
}

/// Replay one historical tool call as the assistant turn that issued it.
fn assistant_tool_call(
    call_id: &str,
    name: &str,
    namespace: Option<&str>,
    arguments: String,
) -> ChatMessage {
    ChatMessage::Assistant {
        content: None,
        name: None,
        refusal: None,
        audio: None,
        function_call: None,
        tool_calls: Some(vec![ToolCall {
            id: call_id.to_string(),
            tool_type: "function".to_string(),
            function: FunctionCallResponse {
                name: match namespace {
                    Some(namespace) => format!("{namespace}.{name}"),
                    None => name.to_string(),
                },
                arguments: Some(arguments),
            },
        }]),
        reasoning: Default::default(),
        ext: Default::default(),
        extra: Default::default(),
    }
}

/// Append a chat message, merging consecutive assistant-side items into one
/// assistant turn. One Responses assistant turn arrives as several items
/// (reasoning, message, function_call, ...); replayed as separate assistant
/// messages they render back-to-back assistant blocks the template never
/// produces, and tool results pair with the wrong (reasoning-only) message.
fn push_chat_message(messages: &mut Vec<ChatMessage>, message: ChatMessage) {
    match (messages.last_mut(), message) {
        (
            Some(ChatMessage::Assistant {
                content,
                tool_calls,
                reasoning,
                ..
            }),
            ChatMessage::Assistant {
                content: new_content,
                tool_calls: new_tool_calls,
                reasoning: new_reasoning,
                ..
            },
        ) => {
            if let Some(new_reasoning) = new_reasoning.text {
                let merged = reasoning.text.get_or_insert_with(String::new);
                if !merged.is_empty() {
                    merged.push('\n');
                }
                merged.push_str(&new_reasoning);
            }
            if let Some(new_content) = new_content {
                *content = Some(match content.take() {
                    Some(existing) => merge_message_content(existing, new_content),
                    None => new_content,
                });
            }
            if let Some(new_tool_calls) = new_tool_calls {
                tool_calls
                    .get_or_insert_with(Vec::new)
                    .extend(new_tool_calls);
            }
        }
        (_, message) => messages.push(message),
    }
}

fn merge_message_content(a: MessageContent, b: MessageContent) -> MessageContent {
    match (a, b) {
        (MessageContent::Text(mut a), MessageContent::Text(b)) => {
            a.push('\n');
            a.push_str(&b);
            MessageContent::Text(a)
        }
        // Add the parts of `b` to the list `a` already holds instead of
        // building a new list from both: the parts held move only when the
        // list grows, not at every merge of a turn of many items.
        (a, b) => {
            let mut parts = match a {
                MessageContent::Text(text) => vec![ContentPart::Text {
                    text,
                    extra: Default::default(),
                }],
                MessageContent::Parts(parts) => parts,
            };
            match b {
                MessageContent::Text(text) => parts.push(ContentPart::Text {
                    text,
                    extra: Default::default(),
                }),
                MessageContent::Parts(more) => parts.extend(more),
            }
            MessageContent::Parts(parts)
        }
    }
}

/// Convert role and text to ChatMessage
fn role_to_chat_message(role: &str, content: MessageContent) -> ChatMessage {
    match role {
        "user" => ChatMessage::User {
            content,
            name: None,
            ext: Default::default(),
            extra: Default::default(),
        },
        "assistant" => ChatMessage::Assistant {
            content: Some(content),
            name: None,
            refusal: None,
            audio: None,
            function_call: None,
            tool_calls: None,
            reasoning: Default::default(),
            ext: Default::default(),
            extra: Default::default(),
        },
        "system" => ChatMessage::System {
            content,
            name: None,
            ext: Default::default(),
            extra: Default::default(),
        },
        _ => {
            // Unknown role, treat as user message
            ChatMessage::User {
                content,
                name: None,
                ext: Default::default(),
                extra: Default::default(),
            }
        }
    }
}

/// Map TextConfig from Responses API to ResponseFormat for Chat API
///
/// Converts the structured output configuration from the Responses API format
/// to the Chat API format.
fn map_text_to_response_format(text: Option<&TextConfig>) -> Option<ResponseFormat> {
    let text_config = text?;
    let format = text_config.format.as_ref()?;

    match format {
        TextFormat::Text => Some(ResponseFormat::Text),
        TextFormat::JsonObject => Some(ResponseFormat::JsonObject),
        TextFormat::JsonSchema {
            name,
            schema,
            description,
            strict,
        } => Some(ResponseFormat::JsonSchema {
            json_schema: Box::new(JsonSchemaFormat {
                description: description.clone(),
                name: name.clone(),
                schema: schema.clone(),
                strict: *strict,
            }),
        }),
    }
}

/// Convert a ChatCompletionResponse to ResponsesResponse
///
/// # Conversion Logic
/// - `id` → `response_id_override` if provided, otherwise `chat_resp.id`
/// - `model` → `model` (pass through)
/// - `choices[0].message` → `output` array (convert to ResponseOutputItem::Message)
/// - `choices[0].finish_reason` → determines `status` (stop/length → Completed)
/// - `created` timestamp → `created_at`
pub(crate) fn chat_to_responses(
    chat_resp: &ChatCompletionResponse,
    original_req: &ResponsesRequest,
    effective_tools: Option<&[ResponseTool]>,
    response_id_override: Option<String>,
) -> Result<ResponsesResponse, String> {
    // Extract the first choice (responses API doesn't support n>1)
    let choice = chat_resp
        .choices
        .first()
        .ok_or_else(|| "Chat response contains no choices".to_string())?;

    // The assistant message as output items. Reasoning comes first (OpenAI
    // order), so items replayed in emitted order rebuild the same turn.
    let mut output: Vec<ResponseOutputItem> = Vec::new();
    output.extend(reasoning_output_item(choice, original_req));
    output.extend(message_output_item(choice, original_req, &chat_resp.id)?);
    // The cut-call read comes before the calls become items: a custom tool's
    // item carries no status.
    let cut = cut_call(
        choice.finish_reason.as_deref(),
        choice
            .message
            .tool_calls
            .iter()
            .flatten()
            .map(|call| call.function.arguments.as_deref().unwrap_or_default()),
    );
    push_tool_call_output_items(&mut output, choice, effective_tools);

    let (status, incomplete_details) = response_status(choice.finish_reason.as_deref(), cut);
    let usage = chat_resp.usage.as_ref().map(responses_usage);

    // Generate response
    let response_id = response_id_override.unwrap_or_else(|| chat_resp.id.clone());
    let mut builder = ResponsesResponse::builder(&response_id, &chat_resp.model)
        .copy_from_request(original_req)
        .created_at(chat_resp.created as i64)
        .status(status)
        .output(output)
        .maybe_text(original_req.text.clone())
        .maybe_usage(usage);
    if let Some(details) = incomplete_details {
        builder = builder.incomplete_details(details);
    }
    if let Some(error) = generation_failure_error(choice.finish_reason.as_deref()) {
        builder = builder.error(error);
    }
    Ok(builder.build())
}

/// The assistant's reasoning as the turn's first output item, when it
/// reasoned: with the opaque encrypted copy when the request asked for it.
/// Text or a call after it closed it; a generation that failed before
/// either leaves it in progress, as the streamed turn does.
fn reasoning_output_item(
    choice: &ChatChoice,
    original_req: &ResponsesRequest,
) -> Option<ResponseOutputItem> {
    let reasoning = choice.message.reasoning_content.as_ref()?;
    if reasoning.is_empty() {
        return None;
    }
    let id = OutputItemKind::Reasoning.new_id();
    let content = vec![ReasoningText {
        text: reasoning.clone(),
    }];
    let message = &choice.message;
    let followed = message.content.as_deref().is_some_and(|c| !c.is_empty())
        || message.tool_calls.as_deref().is_some_and(|c| !c.is_empty());
    let open = matches!(choice.finish_reason.as_deref(), Some("failed" | "error")) && !followed;
    let status = Some(if open { "in_progress" } else { "completed" }.to_string());
    let include_encrypted = original_req
        .include
        .as_deref()
        .is_some_and(|f| f.contains(&IncludeField::ReasoningEncryptedContent));
    Some(if include_encrypted {
        ResponseOutputItem::new_reasoning_encrypted(
            id,
            vec![],
            content,
            encode_reasoning_content(reasoning),
            status,
        )
    } else {
        ResponseOutputItem::new_reasoning(id, vec![], content, status)
    })
}

/// The assistant's text as a message item, when it said any; a generation
/// that failed leaves the message in progress.
fn message_output_item(
    choice: &ChatChoice,
    request: &ResponsesRequest,
    request_id: &str,
) -> Result<Option<ResponseOutputItem>, String> {
    let Some(content) = choice
        .message
        .content
        .as_ref()
        .filter(|text| !text.is_empty())
    else {
        return Ok(None);
    };
    let requested = wants_output_text_logprobs(request);
    let logprobs = match choice.logprobs.as_ref() {
        Some(ChatLogProbs::Detailed {
            content: Some(rows),
            ..
        }) if requested && scores_cover_text(rows, content) => {
            let entries = serde_json::to_value(rows)
                .map_err(|error| format!("Failed to serialize output text logprobs: {error}"))?;
            Some(ChatLogProbs::Raw(entries))
        }
        _ if requested => {
            debug!(request_id, "Withheld requested output text logprobs");
            None
        }
        _ => None,
    };
    Ok(Some(ResponseOutputItem::Message {
        id: OutputItemKind::Message.new_id(),
        role: "assistant".to_string(),
        content: vec![ResponseContentPart::OutputText {
            text: content.clone(),
            annotations: vec![],
            logprobs,
        }],
        status: if matches!(choice.finish_reason.as_deref(), Some("failed" | "error")) {
            "in_progress"
        } else {
            "completed"
        }
        .to_string(),
        phase: None,
    }))
}

fn scores_cover_text(rows: &[ChatLogProbsContent], text: &str) -> bool {
    let mut remaining = text.as_bytes();
    for row in rows {
        let Some(bytes) = row.bytes.as_deref().filter(|bytes| !bytes.is_empty()) else {
            return false;
        };
        let Some(rest) = remaining.strip_prefix(bytes) else {
            return false;
        };
        if row.top_logprobs.iter().any(|entry| entry.bytes.is_none()) {
            return false;
        }
        remaining = rest;
    }
    remaining.is_empty()
}

impl ResponseProcessor {
    /// Each generated ID needs one finite sample in order, even when hidden.
    /// Whole visible tokens must spell the answer, with alternatives decoded at the same positions.
    pub(in super::super) async fn output_text_logprobs(
        request_id: &str,
        events: &Events<'_>,
        ids: &[u32],
        scores: ProtoOutputLogProbs<'_>,
        tokenizer: &Arc<dyn TokenizerTrait>,
        skip_special_tokens: bool,
        request: &ChatResponseSpec,
    ) -> Result<Option<ChatLogProbs>, String> {
        if !request.logprobs {
            return Ok(None);
        }
        let layout = SCORE_LAYOUT.with(Cell::get);
        let Some(alternatives_at) = checked_alternative_limits(
            request_id,
            scores,
            ids,
            requested_alternatives(request.top_logprobs),
            layout,
        ) else {
            return Ok(None);
        };
        let spans = answer_spans(events);
        let Some(last) = spans.last() else {
            debug!(request_id, "No answer spans to score");
            return Ok(None);
        };
        let source = events.text();
        let Some((text, mut ends, windows)) =
            token_boundaries(ids, tokenizer, skip_special_tokens, &source, last.end).await?
        else {
            debug!(request_id, "Scores cannot follow the tokenizer's decoder");
            return Ok(None);
        };
        if !text
            .get(..last.end)
            .is_some_and(|prefix| source.starts_with(prefix))
        {
            debug!(
                request_id,
                "Scoring decoder did not reproduce the parsed text"
            );
            return Ok(None);
        }
        let decoder = ScoreDecoder {
            windows,
            tokenizer: tokenizer.as_ref(),
            skip_special_tokens,
            chain: decoder_chain(tokenizer.as_ref()).ok().flatten(),
        };
        let Some(positions) = visible_positions(ids, &text, &mut ends, &spans, &decoder).await?
        else {
            debug!(
                request_id,
                "Scored tokens did not align with the answer spans"
            );
            return Ok(None);
        };
        let mut rows = Vec::with_capacity(positions.len());
        let mut first_invalid = None;
        let mut ranked = Vec::new();
        let incomplete = in_chunks(positions.len(), |chunk| {
            for &index in &positions[chunk] {
                let Some(score) = scores.position(index) else {
                    return Ok::<_, String>(true);
                };
                let bytes = &text.as_bytes()[ends[index]..ends[index + 1]];
                let token = String::from_utf8_lossy(bytes).into_owned();
                let candidates = ranked_alternatives(
                    &mut ranked,
                    score.top_logprobs.iter(),
                    alternatives_at(index),
                );
                let mut top_logprobs = Vec::with_capacity(candidates.len());
                for &(id, logprob) in candidates {
                    let (token, bytes) = if id == score.token_id {
                        (token.clone(), bytes.to_vec())
                    } else {
                        let bytes = match decoder.alternative_bytes(index, id, &text, ends[index]) {
                            Ok(bytes) => bytes,
                            Err(_) => {
                                first_invalid.get_or_insert(id);
                                continue;
                            }
                        };
                        (String::from_utf8_lossy(&bytes).into_owned(), bytes)
                    };
                    top_logprobs.push(TopLogProb {
                        token,
                        logprob,
                        bytes: Some(bytes),
                    });
                }
                rows.push(ChatLogProbsContent {
                    token,
                    logprob: score.logprob,
                    bytes: Some(bytes.to_vec()),
                    top_logprobs,
                });
            }
            Ok(false)
        })
        .await?;
        if let Some(token_id) = first_invalid {
            warn!(
                request_id,
                token_id, "Skipped undecodable logprob alternative"
            );
        }
        Ok((!incomplete).then_some(ChatLogProbs::Detailed {
            content: Some(rows),
            refusal: None,
        }))
    }
}

fn ranked_alternatives(
    ranked: &mut Vec<(u32, f32)>,
    entries: impl Iterator<Item = (u32, f32)>,
    limit: usize,
) -> &[(u32, f32)] {
    ranked.clear();
    ranked.extend(entries.take(limit).filter(|(_, p)| p.is_finite()));
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}

// A missing row shifts every later position. Within a complete set of rows,
// unpaired candidate IDs and values invalidate just their own row.
fn checked_alternative_limits(
    request_id: &str,
    scores: ProtoOutputLogProbs<'_>,
    ids: &[u32],
    requested: usize,
    layout: RankLayout,
) -> Option<impl Fn(usize) -> usize> {
    let mut unpaired = HashSet::new();
    macro_rules! columns {
        ($rows:ident) => {{
            let ranked = &$rows.top_logprobs;
            if requested > 0 && ranked.len() == ids.len() {
                for (index, row) in ranked.iter().enumerate() {
                    if row.values.len() != row.token_ids.len() {
                        unpaired.insert(index);
                    }
                }
            }
            (
                $rows.token_ids.len(),
                $rows.token_logprobs.len(),
                ranked.len(),
            )
        }};
    }
    let (sampled_ids, sampled_scores, ranked_rows) = match scores {
        ProtoOutputLogProbs::Sglang(rows) => columns!(rows),
        ProtoOutputLogProbs::Vllm(rows) => columns!(rows),
        ProtoOutputLogProbs::Mlx(rows) => columns!(rows),
        ProtoOutputLogProbs::TokenSpeed(rows) => columns!(rows),
        ProtoOutputLogProbs::Trtllm(rows) => (rows.len(), rows.len(), rows.len()),
    };
    if sampled_ids != ids.len()
        || sampled_scores != ids.len()
        || !scores
            .positions()
            .map(|row| row.token_id)
            .eq(ids.iter().copied())
    {
        warn!(
            request_id,
            generated = ids.len(),
            sampled_ids,
            sampled_scores,
            "Engine logprobs do not match the generated tokens"
        );
        return None;
    }
    if let Some(index) = scores.positions().position(|row| !row.logprob.is_finite()) {
        warn!(
            request_id,
            index, "Engine returned a non-finite sampled logprob"
        );
        return None;
    }
    let shifted = ranked_rows != ids.len();
    if requested > 0 && ranked_rows > 0 && (shifted || !unpaired.is_empty()) {
        warn!(
            request_id,
            sampled_ids,
            ranked_rows,
            unpaired = unpaired.len(),
            "Skipped misaligned logprob alternatives"
        );
    }
    let legacy = layout == RankLayout::LegacyVllm;
    if requested > 0 && ranked_rows > 0 && legacy {
        warn!(
            request_id,
            "Skipped logprob alternatives from a vLLM servicer without ranked output rows"
        );
    }
    Some(move |index| {
        if legacy || shifted || unpaired.contains(&index) {
            0
        } else {
            requested
        }
    })
}

/// `Err` for a Hugging Face decoder the scores cannot follow.
fn decoder_chain(mut tokenizer: &dyn TokenizerTrait) -> Result<Option<DecoderChain<'_>>, ()> {
    while let Some(cached) = tokenizer.as_any().downcast_ref::<CachedTokenizer>() {
        tokenizer = cached.inner().as_ref();
    }
    let Some(hf) = tokenizer.as_any().downcast_ref::<HuggingFaceTokenizer>() else {
        return Ok(None);
    };
    let pipeline = hf.tokenizers_pipeline();
    match DecoderChain::new(pipeline) {
        None if pipeline.get_decoder().is_some() => Err(()),
        chain => Ok(chain),
    }
}

#[derive(Default)]
struct DecoderWindows {
    context: Vec<u32>,
    ranges: Vec<Range<usize>>,
    skipped: HashSet<u32>,
    flushed_at: Option<usize>,
}

impl DecoderWindows {
    /// Windows that share a start cover one stretch of the stream: each
    /// begins where the chain allows within its stretch.
    fn shorten(&mut self, chain: &DecoderChain<'_>) {
        let mut index = 0;
        while index < self.ranges.len() {
            let start = self.ranges[index].start;
            let count = self.ranges[index..]
                .iter()
                .take_while(|range| !range.is_empty() && range.start == start)
                .count();
            let stretch = &mut self.ranges[index..index + count];
            index += count.max(1);
            let Some(end) = stretch.last().map(|range| range.end) else {
                continue;
            };
            if end == start + 1 {
                continue;
            }
            let starts = chain.window_starts(&self.context[start..end]);
            for range in stretch {
                if let Some(from) = starts[range.end - 1 - start] {
                    range.start = range.start.max(start + from);
                }
            }
        }
    }
}

/// The bytes of `text[..at]` that begin a character `at` cuts.
fn pending_at(text: &str, at: usize) -> &[u8] {
    let mut start = at;
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    &text.as_bytes()[start..at]
}

enum RawSplit {
    Lengths(Vec<usize>),
    CutToken,
}

/// Samples and alternatives use the same byte boundaries and decoder context.
struct ScoreDecoder<'a> {
    windows: DecoderWindows,
    tokenizer: &'a dyn TokenizerTrait,
    skip_special_tokens: bool,
    chain: Option<DecoderChain<'a>>,
}

impl ScoreDecoder<'_> {
    fn window(&self, index: usize) -> &[u32] {
        self.windows
            .ranges
            .get(index)
            .map_or(&[][..], |range| &self.windows.context[range.clone()])
    }

    fn decode_at(
        &self,
        index: usize,
        id: u32,
        skip: bool,
        pending: &[u8],
    ) -> anyhow::Result<Vec<u8>> {
        let window = self.window(index);
        if window.is_empty() {
            return self.tokenizer.decode(&[id], skip).map(String::into_bytes);
        }
        // A rewrite can cross the emitted prefix. Keep the unfinished character
        // in the window, but never replay the completed bytes ahead of it.
        let held = self
            .chain
            .as_ref()
            .map_or(0, |chain| chain.pending_tokens(pending, id));
        let mut prefix_index = window.len().saturating_sub(held);
        let mut prefix = self.tokenizer.decode(&window[..prefix_index], skip)?;
        let mut ids = window.to_vec();
        let text =
            match self
                .tokenizer
                .decode_step(id, &mut ids, &mut prefix, &mut prefix_index, skip)?
            {
                Some(text) => text,
                None => self
                    .tokenizer
                    .finish_decode(&mut ids, &mut prefix, &mut prefix_index, skip)?
                    .into_text(),
            };
        // A later rewrite can leave the first character intact. Only that
        // complete character proves the pending bytes still belong to earlier IDs.
        let mut bytes = text.into_bytes();
        if let Some(rest) = bytes.strip_prefix(pending).filter(|_| !pending.is_empty()) {
            let continuation = rest.iter().take_while(|&&b| b & 0xc0 == 0x80).count();
            if self
                .chain
                .as_ref()
                .and_then(|chain| chain.raw_bytes(id, false))
                .is_some_and(|raw| raw.starts_with(&rest[..continuation]))
            {
                bytes.drain(..pending.len());
            }
        }
        Ok(bytes)
    }

    fn sampled_raw(&self, index: usize, id: u32) -> Option<(Vec<u8>, bool)> {
        if self.windows.skipped.contains(&id) {
            return Some((Vec::new(), true));
        }
        if let Some(bytes) = self.tokenizer.token_bytes(id) {
            return Some((bytes, true));
        }
        let chain = self.chain.as_ref()?;
        Some((chain.raw_bytes(id, self.window(index).is_empty())?, false))
    }

    /// A held release can split inside a character only when all the pieces agree.
    fn raw_split(&self, start: usize, ids: &[u32], release: &str) -> Option<RawSplit> {
        let mut raw = Vec::with_capacity(release.len());
        let mut exact = true;
        let mut lengths = Vec::with_capacity(ids.len());
        for (index, &id) in (start..).zip(ids) {
            let (bytes, own) = self.sampled_raw(index, id)?;
            exact &= own;
            raw.extend_from_slice(&bytes);
            lengths.push(bytes.len());
        }
        let kept = if exact {
            0..raw.len()
        } else {
            let chain = self.chain.as_ref()?;
            if self.windows.flushed_at == Some(start + ids.len())
                && chain.end_cuts_token(&raw, &lengths)
            {
                return Some(RawSplit::CutToken);
            }
            let unskipped = |id: &u32| !self.windows.skipped.contains(id);
            let window = self.window(start).iter().copied().filter(unskipped);
            let ids = ids.iter().copied().filter(unskipped);
            chain.preserved_range(window, ids, &[], &raw)?
        };
        if raw[kept.clone()] != *release.as_bytes() {
            return None;
        }
        let mut offset = 0;
        for length in &mut lengths {
            let end = offset + *length;
            *length = end.min(kept.end).saturating_sub(offset.max(kept.start));
            offset = end;
        }
        Some(RawSplit::Lengths(lengths))
    }

    fn preserved_bytes(
        &self,
        index: usize,
        id: u32,
        pending: &[u8],
        mut raw: Vec<u8>,
    ) -> Option<Vec<u8>> {
        let window = self.window(index).iter().copied();
        let kept = self
            .chain
            .as_ref()?
            .preserved_range(window, [id], pending, &raw)?;
        raw.truncate(kept.end);
        raw.drain(..kept.start);
        Some(raw)
    }

    /// Once a score ends inside a character, the following pieces must
    /// supply its actual continuation bytes before any later rewrite.
    fn held_bytes(
        &self,
        index: usize,
        id: u32,
        pending: &[u8],
        rest: &[u8],
        ends: bool,
    ) -> Result<Vec<u8>, String> {
        if let Some((raw, exact)) = self.sampled_raw(index, id) {
            let shifted = raw
                .iter()
                .zip(rest)
                .take_while(|&(_, &byte)| byte & 0xc0 == 0x80)
                .any(|(sampled, emitted)| sampled != emitted);
            if exact || shifted {
                return Ok(raw);
            }
            if let Some(kept) = self.preserved_bytes(index, id, pending, raw) {
                return Ok(kept);
            }
        }
        if ends {
            return Ok(rest.to_vec());
        }
        self.decode_at(index, id, self.skip_special_tokens, pending)
            .map_err(|error| format!("Failed to decode scored token {id}: {error}"))
    }

    /// What the alternative `id` writes at `index`, after `text[..at]`: its
    /// raw bytes where no later stage changes them, else the decoder's text.
    fn alternative_bytes(
        &self,
        index: usize,
        id: u32,
        text: &str,
        at: usize,
    ) -> Result<Vec<u8>, String> {
        if let Some(bytes) = self.tokenizer.token_bytes(id) {
            return Ok(bytes);
        }
        let window = self.window(index);
        let pending = pending_at(text, at);
        let raw = self
            .chain
            .as_ref()
            .and_then(|chain| chain.raw_bytes(id, window.is_empty()));
        if let Some(bytes) = raw.and_then(|raw| self.preserved_bytes(index, id, pending, raw)) {
            return Ok(bytes);
        }
        let decode = |skip| {
            self.decode_at(index, id, skip, pending)
                .map_err(|error| format!("Failed to decode alternative token {id}: {error}"))
        };
        let skip = self.skip_special_tokens;
        let bytes = decode(skip)?;
        if !bytes.is_empty() {
            return Ok(bytes);
        }
        if self.tokenizer.id_to_token(id).is_none() {
            return Err(format!("Unknown alternative token {id}"));
        }
        let skipped = skip
            && self
                .tokenizer
                .decode(&[id], true)
                .map_err(|error| error.to_string())?
                .is_empty();
        Ok(if skipped { decode(false)? } else { Vec::new() })
    }
}

fn answer_spans(events: &Events<'_>) -> Vec<Range<usize>> {
    let mut spans: Vec<Range<usize>> = Vec::new();
    let mut offset = 0_usize;
    let mut refused_end = 0_usize;
    for event in events {
        let (part, visible) = match event {
            Event::Content(part) | Event::Malformed { text: part, .. } => (part, true),
            Event::Dropped { text, why } => {
                offset += text.text.len();
                if *why == DropReason::MalformedCall {
                    refused_end = offset;
                }
                continue;
            }
            Event::Reasoning(part)
            | Event::ToolCallStart { source: part, .. }
            | Event::ToolCallArguments { source: part, .. }
            | Event::ToolCallEnd { source: part, .. } => (part, false),
            Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => continue,
        };
        // A refused call released at the end repeats bytes already counted as dropped.
        if visible && part.tokens.is_none() {
            let Some(start) = refused_end.checked_sub(part.text.len()) else {
                return Vec::new();
            };
            offset = start;
        }
        let end = offset + part.text.len();
        if visible && end > offset {
            match spans.last_mut() {
                Some(previous) if previous.end == offset => previous.end = end,
                _ => spans.push(offset..end),
            }
        }
        offset = end;
    }
    spans
}

/// The stop decoder can release several tokens at once or just the prefix of one.
/// Exact ranks can be checked against the parser text without replaying the decoder.
async fn token_boundaries<'a>(
    ids: &[u32],
    tokenizer: &Arc<dyn TokenizerTrait>,
    skip_special_tokens: bool,
    source: &'a str,
    last_byte: usize,
) -> Result<Option<(Cow<'a, str>, Vec<usize>, DecoderWindows)>, String> {
    use std::panic::resume_unwind;

    use tokio_util::task::AbortOnDropHandle;

    let mut ends = Vec::with_capacity(ids.len() + 1);
    ends.push(0);
    let mut end = 0;
    in_chunks(ids.len(), |chunk| {
        for &id in &ids[chunk] {
            let Some(bytes) = tokenizer.token_bytes(id) else {
                return Ok::<_, String>(true);
            };
            if !source.as_bytes()[end..].starts_with(&bytes) {
                return Ok(true);
            }
            end += bytes.len();
            ends.push(end);
            if end >= last_byte {
                return Ok(true);
            }
        }
        Ok(false)
    })
    .await?;
    if end >= last_byte {
        return Ok(Some((
            Cow::Borrowed(source),
            ends,
            DecoderWindows::default(),
        )));
    }
    // Inspecting the chain can build a deferred tokenizer model.
    ends.truncate(1);
    let ids = ids.to_vec();
    let tokenizer = Arc::clone(tokenizer);
    let task = tokio::task::spawn_blocking(move || {
        let Ok(chain) = decoder_chain(tokenizer.as_ref()) else {
            return Ok(None);
        };
        let (text, ends, mut windows) = replay_boundaries(
            &ids,
            tokenizer.as_ref(),
            skip_special_tokens,
            last_byte,
            chain.as_ref(),
            ends,
        )?;
        if let Some(chain) = chain {
            windows.shorten(&chain);
        }
        Ok::<_, String>(Some((text, ends, windows)))
    });
    let boundaries =
        AbortOnDropHandle::new(task)
            .await
            .map_err(|error| match error.try_into_panic() {
                Ok(payload) => resume_unwind(payload),
                Err(error) => format!("Failed to prepare logprob decoder windows: {error}"),
            })??;
    Ok(boundaries.map(|(text, ends, windows)| (Cow::Owned(text), ends, windows)))
}

fn replay_boundaries(
    ids: &[u32],
    tokenizer: &dyn TokenizerTrait,
    skip: bool,
    last_byte: usize,
    chain: Option<&DecoderChain<'_>>,
    mut ends: Vec<usize>,
) -> Result<(String, Vec<usize>, DecoderWindows), String> {
    let mut text = String::with_capacity(last_byte);
    let mut windows = DecoderWindows::default();
    let mut start = 0;
    let mut retained = Vec::new();
    let mut prefix = String::new();
    let mut prefix_index = 0;
    let mut incremental = tokenizer.incremental_decoder(skip);
    for (index, &id) in ids.iter().enumerate() {
        if start < windows.context.len() {
            windows.ranges.resize(index, 0..0);
            windows.ranges.push(start..windows.context.len());
        }
        if windows.skipped.contains(&id) {
            ends.push(text.len());
            continue;
        }
        let step = match &mut incremental {
            Some(decoder) => decoder
                .step_into(id, &mut text)
                .map(|appended| AppendedStep {
                    appended,
                    prefix_mismatch: false,
                }),
            // A skipped render keeps the decoder's state only when the window
            // already ends in U+FFFD, as it does after a piece that holds.
            None if retained.len() > prefix_index
                && chain.is_some_and(|c| {
                    retained
                        .last()
                        .is_some_and(|&last| c.holds_after_prefix(last))
                        && c.holds_after_prefix(id)
                }) =>
            {
                retained.push(id);
                Ok(AppendedStep::default())
            }
            None => tokenizer.decode_step_into(
                id,
                &mut retained,
                &mut prefix,
                &mut prefix_index,
                skip,
                false,
                &mut text,
            ),
        }
        .map_err(|error| format!("Failed to decode scored token {id}: {error}"))?;
        ends.push(text.len());
        if text.len() >= last_byte {
            return Ok((text, ends, windows));
        }
        if retained.is_empty() {
            if !step.appended
                && skip
                && tokenizer
                    .decode(&[id], true)
                    .is_ok_and(|piece| piece.is_empty())
            {
                windows.skipped.insert(id);
            }
            continue;
        }
        if step.appended || step.prefix_mismatch {
            // A rewrite can drain the window even when its remainder is empty.
            start = windows.context.len();
            windows.context.extend(
                retained
                    .iter()
                    .copied()
                    .filter(|id| !windows.skipped.contains(id)),
            );
            continue;
        }
        // An empty first WordPiece or Metaspace token still takes a position.
        // A skipped special leaves even a fresh window empty.
        let mut single = Vec::new();
        let step = tokenizer.decode_step(id, &mut single, &mut String::new(), &mut 0, skip);
        if matches!(step, Ok(None)) && single.is_empty() {
            windows.skipped.insert(id);
        } else {
            windows.context.push(id);
        }
    }
    let finish = match incremental {
        Some(mut decoder) => decoder.finish_into(&mut text).map(|_| ()),
        None => tokenizer
            .finish_unseeded_decode(&mut retained, &mut prefix, &mut prefix_index, skip)
            .map(|tail| text.push_str(&tail.into_text())),
    };
    finish.map_err(|error| format!("Failed to finish decoding scored tokens: {error}"))?;
    windows.flushed_at = Some(ids.len());
    if let Some(end) = ends.last_mut() {
        *end = text.len();
    }
    Ok((text, ends, windows))
}

/// One emission can finish several tokens, or only a prefix of one at the
/// end of input. Split it in token-sized steps so even a long hold yields.
async fn visible_positions(
    ids: &[u32],
    text: &str,
    ends: &mut [usize],
    spans: &[Range<usize>],
    decoder: &ScoreDecoder<'_>,
) -> Result<Option<Vec<usize>>, String> {
    let mut visible = spans.iter().peekable();
    let mut positions = Vec::new();
    let mut group_end = 0;
    let mut byte_end = 0;
    let mut split = false;
    let mut raw_lengths = None;
    let incomplete = in_chunks(ends.len() - 1, |chunk| {
        for index in chunk {
            let start = ends[index];
            while visible.next_if(|span| span.end <= start).is_some() {}
            let Some(span) = visible.peek() else {
                break;
            };
            if index == group_end {
                let Some(held) = ends[index + 1..].iter().position(|&end| end > start) else {
                    return Ok::<_, String>(true);
                };
                group_end = index + held + 1;
                byte_end = ends[group_end];
                split = byte_end > span.start
                    && (held > 0
                        || group_end == ends.len() - 1
                        || text
                            .get(start..byte_end)
                            .is_some_and(|part| part.contains(char::REPLACEMENT_CHARACTER)));
                let raw = split
                    .then(|| text.get(start..byte_end))
                    .flatten()
                    .and_then(|release| decoder.raw_split(index, &ids[index..group_end], release));
                raw_lengths = match raw {
                    Some(RawSplit::Lengths(lengths)) => Some(lengths.into_iter()),
                    Some(RawSplit::CutToken) => return Ok(true),
                    None => None,
                };
            }
            if split {
                let mut end = start;
                if let Some(length) = raw_lengths.as_mut().and_then(Iterator::next) {
                    end += length;
                } else if start < byte_end {
                    let rest = &text.as_bytes()[start..byte_end];
                    let ends_release = index + 1 == group_end;
                    let pending = pending_at(text, start);
                    let bytes =
                        decoder.held_bytes(index, ids[index], pending, rest, ends_release)?;
                    if !rest.starts_with(&bytes) {
                        return Ok(true);
                    }
                    end += bytes.len();
                }
                if index + 1 == group_end && end != byte_end {
                    return Ok(true);
                }
                ends[index + 1] = end;
            }
            let end = ends[index + 1];
            if start == end || end <= span.start {
                continue;
            }
            if start < span.start || end > span.end {
                return Ok(true);
            }
            positions.push(index);
        }
        Ok(false)
    })
    .await?;
    Ok((!incomplete).then_some(positions))
}

/// The assistant's tool calls as output items, in their order; a call to a
/// downgraded custom tool maps back to a `custom_tool_call` item.
fn push_tool_call_output_items(
    output: &mut Vec<ResponseOutputItem>,
    choice: &ChatChoice,
    effective_tools: Option<&[ResponseTool]>,
) {
    let Some(tool_calls) = &choice.message.tool_calls else {
        return;
    };
    let custom_names = custom_tool_names(effective_tools);
    for tool_call in tool_calls {
        let (name, namespace) =
            resolve_function_identity(effective_tools, &tool_call.function.name);
        if custom_names.contains(&tool_call.function.name) {
            output.push(ResponseOutputItem::CustomToolCall {
                call_id: tool_call.id.clone(),
                input: custom_tool_input(
                    tool_call.function.arguments.as_deref().unwrap_or_default(),
                ),
                name,
                id: Some(OutputItemKind::CustomToolCall.new_id()),
                namespace,
            });
            continue;
        }
        output.push(ResponseOutputItem::FunctionToolCall {
            id: Some(OutputItemKind::FunctionCall.new_id()),
            call_id: tool_call.id.clone(),
            name,
            namespace,
            arguments: tool_call.function.arguments.clone().unwrap_or_default(),
            output: None, // Tool execution belongs to the next turn.
            status: function_call_status(
                choice.finish_reason.as_deref(),
                tool_call.function.arguments.as_deref().unwrap_or_default(),
            )
            .to_string(),
        });
    }
}

/// The chat usage as the Responses API reports it, through the protocol's
/// one conversion: the streamed object reads it here as well.
pub(super) fn responses_usage(usage: &Usage) -> ResponsesUsage {
    ResponsesUsage::Modern(ResponseUsage::from(usage))
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/responses/conversions/tests.rs"]
mod tests;
