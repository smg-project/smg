//! Conversion utilities for translating between /v1/responses and /v1/chat/completions formats
//!
//! This module implements the conversion approach where:
//! 1. ResponsesRequest → ChatCompletionRequest (for backend processing)
//! 2. ChatCompletionResponse → ResponsesResponse (for client response)
//!
//! This allows the gRPC router to reuse the existing chat pipeline infrastructure
//! without requiring Python backend changes.

use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    ops::Range,
    sync::Arc,
};

use llm_tokenizer::{
    CachedTokenizer, HuggingFaceTokenizer, IncrementalDecoder, Sequence, TokenizerTrait,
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
use tokio::task::LocalKey;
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
        regular::processor::ResponseProcessor,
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
    /// A tool result no call before it issued (see
    /// `ProviderProfile::unanswerable_tool_result`).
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
/// items behind those and copies no earlier item again.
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
/// this one folded: the fold is a left fold over the input items, so the
/// messages kept from the last turn are the fold of the items that turn saw,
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
    for item in items.iter().skip(folded.items) {
        push_item(&mut folded.messages, item)?;
        folded.items += 1;
    }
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
            });
        }
        ResponseInput::Items(items) => {
            // Structured items → convert each to appropriate chat message.
            // Assistant-side items are merged into one assistant turn by
            // `push_chat_message`; see its doc comment.
            for item in items {
                push_item(&mut messages, item)?;
            }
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

    // A tool result no call of the assistant turn right before it issued,
    // under an unknown id or with no call before it at all, is a malformed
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

/// Fold one Responses input item into the chat messages: a message for its
/// role, a tool call of the history (and its result, once it ran), a
/// reasoning item as the assistant's thought, a tool output as a tool
/// message; the gateway's own records of a hosted tool session add nothing,
/// and the item kinds this path does not carry are refused.
fn push_item(
    messages: &mut Vec<ChatMessage>,
    item: &ResponseInputOutputItem,
) -> Result<(), ConversionError> {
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
                messages.push(tool_result(id, result));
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
/// its own. Under the loop the list is present even when both are empty, as
/// the loop has always sent one; the plain conversion carries none when there
/// are no tools.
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
        top_logprobs: req.top_logprobs.filter(|&count| !logprobs || count > 0),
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
                parts.push(ContentPart::Text { text: text.clone() });
            }
            ResponseContentPart::Refusal { refusal } => {
                parts.push(ContentPart::Text {
                    text: refusal.clone(),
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
                    },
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
        Some(ContentPart::Text { text }) if parts.is_empty() => MessageContent::Text(text),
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
                MessageContent::Text(text) => vec![ContentPart::Text { text }],
                MessageContent::Parts(parts) => parts,
            };
            match b {
                MessageContent::Text(text) => parts.push(ContentPart::Text { text }),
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
        },
        "system" => ChatMessage::System {
            content,
            name: None,
            ext: Default::default(),
        },
        _ => {
            // Unknown role, treat as user message
            ChatMessage::User {
                content,
                name: None,
                ext: Default::default(),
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
    /// Responses turns, including tool loops, score only visible text. Track which
    /// wire puts the sample first because every ZMQ engine returns the vLLM shape.
    pub(in crate::routers::grpc) fn responses_turn() -> &'static LocalKey<Cell<bool>> {
        tokio::task_local! {
            static TURN: Cell<bool>;
        }
        &TURN
    }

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
        let Some(alternatives_at) = checked_alternative_limits(
            request_id,
            scores,
            ids,
            requested_alternatives(request.top_logprobs),
        ) else {
            return Ok(None);
        };
        let spans = answer_spans(events);
        let Some(last) = spans.last() else {
            return Ok(None);
        };
        let sequence = Sequence::new_with_options(Arc::clone(tokenizer), skip_special_tokens);
        let (text, mut ends, decoder) = token_boundaries(ids, sequence, &spans, last.end).await?;
        let Some(prefix) = text.get(..last.end) else {
            return Ok(None);
        };
        if !events.text().starts_with(prefix) {
            return Ok(None);
        }
        let Some(mut decoder) = decoder.prepare_windows(ids).await? else {
            return Ok(None);
        };
        let Some(positions) =
            visible_positions(ids, &text, &mut ends, &spans, &mut decoder).await?
        else {
            return Ok(None);
        };
        let mut rows = Vec::with_capacity(positions.len());
        let mut first_invalid = None;
        let mut ranked = Vec::new();
        let sample_first = Self::responses_turn().with(Cell::get);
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
                    sample_first.then_some(score.token_id),
                );
                let mut top_logprobs = Vec::with_capacity(candidates.len());
                for &(id, logprob) in candidates {
                    let (token, bytes) = if id == score.token_id {
                        (token.clone(), bytes.to_vec())
                    } else {
                        let bytes = match decoder.bytes_at(index, ScoredToken::Alternative(id)) {
                            Ok(Some(bytes)) => bytes,
                            Ok(None) => continue,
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
    vllm_sample: Option<u32>,
) -> &[(u32, f32)] {
    ranked.clear();
    if limit == 0 {
        return ranked;
    }
    // Some servicers return the sample in addition to all K ranked tokens.
    let slots = limit.saturating_add(usize::from(vllm_sample.is_some()));
    ranked.extend(entries.take(slots).filter(|(_, p)| p.is_finite()));
    let sample_first = ranked.len() > 1 && Some(ranked[0].0) == vllm_sample;
    if sample_first {
        // In a tie the engine's ranked candidates come first.
        ranked.rotate_left(1);
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(limit);
    ranked
}

// A missing row shifts every later position. Within a complete set of rows,
// unpaired candidate IDs and values invalidate just their own row.
fn checked_alternative_limits(
    request_id: &str,
    scores: ProtoOutputLogProbs<'_>,
    ids: &[u32],
    requested: usize,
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
    Some(move |index| {
        if shifted || unpaired.contains(&index) {
            0
        } else {
            requested
        }
    })
}

fn uncached(mut tokenizer: &dyn TokenizerTrait) -> &dyn TokenizerTrait {
    while let Some(cached) = tokenizer.as_any().downcast_ref::<CachedTokenizer>() {
        tokenizer = cached.inner().as_ref();
    }
    tokenizer
}

fn decoder_config(tokenizer: &dyn TokenizerTrait) -> Option<serde_json::Value> {
    let hf = uncached(tokenizer)
        .as_any()
        .downcast_ref::<HuggingFaceTokenizer>()?;
    serde_json::to_value(hf.tokenizers_pipeline().get_decoder()?).ok()
}

// Only a ByteLevel decoder followed by byte-preserving joins has a fixed
// inverse alphabet. A text replacement can write U+FFFD for the same piece.
fn is_byte_level(tokenizer: &dyn TokenizerTrait) -> bool {
    fn preserves_bytes(step: &serde_json::Value, seen: &mut bool) -> bool {
        match step["type"].as_str() {
            Some("ByteLevel") => !std::mem::replace(seen, true),
            Some("Fuse") => *seen,
            Some("Sequence") => step["decoders"]
                .as_array()
                .is_some_and(|steps| steps.iter().all(|s| preserves_bytes(s, seen))),
            _ => false,
        }
    }

    let mut seen = false;
    !tokenizer.uses_byte_fallback()
        && decoder_config(tokenizer)
            .is_some_and(|config| preserves_bytes(&config, &mut seen) && seen)
}

// WordPiece and Metaspace distinguish the first kept token from later ones.
// CTC compares neighbours. After Fuse a replacement can rewrite any prefix.
fn needs_only_previous_piece(tokenizer: &dyn TokenizerTrait) -> bool {
    use serde_json::json;

    let Some(config) = decoder_config(tokenizer) else {
        return false;
    };
    let Some(steps) = config["decoders"].as_array() else {
        return matches!(
            config["type"].as_str(),
            Some("WordPiece" | "Metaspace" | "CTC" | "ByteFallback")
        );
    };
    let marker = json!({"type": "Replace", "pattern": {"String": "▁"}, "content": " "});
    let strip = json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
    let steps = steps.strip_prefix(&[marker]).unwrap_or(steps);
    let steps = steps.strip_suffix(&[strip]).unwrap_or(steps);
    matches!(steps, [bytes, fuse] if bytes["type"] == "ByteFallback" && fuse["type"] == "Fuse")
}

fn decode_at(
    tokenizer: &dyn TokenizerTrait,
    window: &[u32],
    id: u32,
    skip_special_tokens: bool,
) -> anyhow::Result<String> {
    if window.is_empty() {
        return tokenizer.decode(&[id], skip_special_tokens);
    }
    // A rewrite can cross the emitted prefix. Only the incremental step knows
    // which remainder the reader sees after that prefix.
    let mut ids = window.to_vec();
    let mut prefix = tokenizer.decode(window, skip_special_tokens)?;
    let mut prefix_index = ids.len();
    if let Some(text) = tokenizer.decode_step(
        id,
        &mut ids,
        &mut prefix,
        &mut prefix_index,
        skip_special_tokens,
    )? {
        return Ok(text);
    }
    Ok(tokenizer
        .finish_decode(
            &mut ids,
            &mut prefix,
            &mut prefix_index,
            skip_special_tokens,
        )?
        .into_text())
}

struct ScoreDecoder {
    sequence: Sequence,
    byte_level: bool,
    context: Vec<u32>,
    windows: Vec<Range<usize>>,
    skipped: HashSet<u32>,
    fragments: HashMap<u32, Option<Vec<u8>>>,
}

enum ScoredToken<'a> {
    Sampled {
        ids: &'a [u32],
        text: &'a str,
        start: usize,
    },
    Alternative(u32),
}

impl ScoreDecoder {
    async fn prepare_windows(mut self, ids: &[u32]) -> Result<Option<Self>, String> {
        use std::panic::resume_unwind;

        use tokio_util::task::AbortOnDropHandle;

        // Replaying one previous and one pending UTF-8 character per position
        // is linear. A longer hold needs a decoder that can forget earlier pieces.
        let budget = self.windows.len().saturating_mul(2 * char::MAX.len_utf8());
        if self
            .windows
            .iter()
            .zip(ids)
            .filter(|&(_, id)| !self.skipped.contains(id))
            .try_fold(budget, |left, (window, _)| left.checked_sub(window.len()))
            .is_some()
        {
            return Ok(Some(self));
        }

        // Asking for the decoder chain can load a deferred tokenizer model.
        let task = AbortOnDropHandle::new(tokio::task::spawn_blocking(move || {
            let tokenizer = self.sequence.tokenizer();
            if !needs_only_previous_piece(tokenizer.as_ref()) {
                return None;
            }
            for window in &mut self.windows {
                if window.len() <= 1 {
                    continue;
                }
                let first = window.start;
                window.start = window.end - 1;
                // Keep the lead byte with its continuations, even for literal U+FFFD.
                while tokenizer.uses_byte_fallback()
                    && window.start > first
                    && window.len() < char::MAX.len_utf8()
                {
                    let piece = tokenizer.id_to_token(self.context[window.start]);
                    if !matches!(piece.as_deref().and_then(fallback_byte), Some(0x80..=0xbf)) {
                        break;
                    }
                    window.start -= 1;
                }
            }
            Some(self)
        }));
        task.await.map_err(|error| match error.try_into_panic() {
            Ok(payload) => resume_unwind(payload),
            Err(error) => format!("Failed to prepare logprob decoder windows: {error}"),
        })
    }

    fn bytes_at(
        &mut self,
        index: usize,
        source: ScoredToken<'_>,
    ) -> Result<Option<Vec<u8>>, String> {
        let (id, kind) = match source {
            ScoredToken::Sampled { ids, .. } => {
                if self.skipped.contains(&ids[0]) {
                    return Ok(Some(Vec::new()));
                }
                (ids[0], "scored")
            }
            ScoredToken::Alternative(id) => {
                if let Some(bytes) = self.fragments.get(&id) {
                    return Ok(bytes.clone());
                }
                (id, "alternative")
            }
        };

        let tokenizer = self.sequence.tokenizer().as_ref();
        let skip = self.sequence.skip_special_tokens();
        let window = self
            .windows
            .get(index)
            .map_or(&[][..], |range| &self.context[range.clone()]);
        let mut token = decode_at(tokenizer, window, id, skip)
            .map_err(|error| format!("Failed to decode {kind} token {id}: {error}"))?;
        if matches!(source, ScoredToken::Alternative(_)) && token.is_empty() {
            if tokenizer.id_to_token(id).is_none() {
                return Err(format!("Unknown alternative token {id}"));
            }
            if skip
                && tokenizer
                    .decode(&[id], true)
                    .map_err(|error| error.to_string())?
                    .is_empty()
            {
                token =
                    decode_at(tokenizer, window, id, false).map_err(|error| error.to_string())?;
            }
        }
        if let Some(bytes) = vocabulary_bytes(tokenizer, window, id, &token, self.byte_level) {
            return Ok(Some(bytes));
        }

        // Candidates can reuse a rank's bytes. A sample must also fit the
        // current emission, which can end partway through a repeated rank.
        let bytes = match source {
            ScoredToken::Sampled { ids, text, start } => {
                let known = self.fragments.get(&id).and_then(Option::as_deref);
                sampled_rank(&self.sequence, ids, &token, text, start, known)
            }
            ScoredToken::Alternative(_) => complete_rank(tokenizer, id, &token),
        };
        self.fragments.insert(id, bytes.clone());
        Ok(bytes)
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
/// Decode the same IDs in sequence before stop filtering, up to the last visible byte.
async fn token_boundaries(
    ids: &[u32],
    mut sequence: Sequence,
    spans: &[Range<usize>],
    last_byte: usize,
) -> Result<(String, Vec<usize>, ScoreDecoder), String> {
    let byte_level = is_byte_level(sequence.tokenizer().as_ref());
    let mut text = String::with_capacity(last_byte);
    let mut ends = Vec::with_capacity(ids.len() + 1);
    let mut windows = Vec::new();
    let mut context = Vec::new();
    let mut start = 0;
    let mut skipped = HashSet::new();
    let mut visible = spans.iter().peekable();
    let mut group_start = 0;
    ends.push(0);
    in_chunks(ids.len(), |chunk| {
        for index in chunk {
            let id = ids[index];
            if start < context.len() {
                windows.resize(index, 0..0);
                windows.push(start..context.len());
            }
            let rewrites = sequence.prefix_mismatches();
            let emitted = sequence
                .append_token_into(id, &mut text)
                .map_err(|error| format!("Failed to decode scored token {id}: {error}"))?;
            ends.push(text.len());
            if text.len() >= last_byte {
                return Ok::<_, String>(true);
            }
            if emitted {
                while visible.next_if(|span| span.end <= ends[index]).is_some() {}
                if visible.peek().is_some_and(|span| text.len() <= span.start) {
                    windows[group_start..].fill(0..0);
                }
                group_start = windows.len();
            }
            if byte_level {
                continue;
            }
            let retained = sequence.token_ids();
            if retained.is_empty() {
                if !emitted && sequence.tokenizer().uses_byte_fallback() {
                    skipped.insert(id);
                }
                continue;
            }
            if emitted || sequence.prefix_mismatches() != rewrites {
                // A rewrite can drain the window even when its remainder
                // is empty. Share the retained IDs across the next holds.
                start = context.len();
                context.extend(retained.iter().copied().filter(|id| !skipped.contains(id)));
                continue;
            }
            if skipped.contains(&id) {
                continue;
            }
            // An empty first WordPiece or Metaspace token still takes a
            // position. A skipped special leaves even a fresh window empty.
            let tokenizer = sequence.tokenizer().as_ref();
            let mut single = Vec::new();
            let step = tokenizer.decode_step(
                id,
                &mut single,
                &mut String::new(),
                &mut 0,
                sequence.skip_special_tokens(),
            );
            if matches!(step, Ok(None)) && single.is_empty() {
                skipped.insert(id);
                continue;
            }
            context.push(id);
        }
        Ok(false)
    })
    .await?;
    if text.len() < last_byte {
        let tail = sequence
            .finish()
            .map_err(|error| format!("Failed to finish decoding scored tokens: {error}"))?;
        text.push_str(&tail);
        if let Some(end) = ends.last_mut() {
            *end = text.len();
        }
    }
    let decoder = ScoreDecoder {
        sequence,
        byte_level,
        context,
        windows,
        skipped,
        fragments: HashMap::new(),
    };
    Ok((text, ends, decoder))
}

fn decode_for_alignment(sequence: &Sequence, ids: &[u32]) -> Option<String> {
    match sequence
        .tokenizer()
        .decode(ids, sequence.skip_special_tokens())
    {
        Ok(text) => Some(text),
        Err(error) => {
            warn!(%error, "Could not align logprobs with the output text");
            None
        }
    }
}

fn fallback_byte(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// A partial character's display string has already lost its bytes. Recover
/// them from the byte fallback or ByteLevel spelling, never from U+FFFD.
fn vocabulary_bytes(
    tokenizer: &dyn TokenizerTrait,
    window: &[u32],
    id: u32,
    decoded: &str,
    byte_level: bool,
) -> Option<Vec<u8>> {
    let lossy = decoded.contains(char::REPLACEMENT_CHARACTER);
    if tokenizer.uses_byte_fallback() {
        let piece = tokenizer.id_to_token(id)?;
        if let Some(byte) = fallback_byte(&piece) {
            // A broken run masks even ASCII. After a complete run, only
            // a text rewrite can turn an ASCII byte into U+FFFD.
            if lossy && byte.is_ascii() {
                let mut run: Vec<_> = window
                    .iter()
                    .rev()
                    .map_while(|&id| fallback_byte(&tokenizer.id_to_token(id)?))
                    .collect();
                run.reverse();
                if std::str::from_utf8(&run).is_ok() {
                    return Some(decoded.as_bytes().to_vec());
                }
            }
            if lossy
                || (!byte.is_ascii()
                    && (decoded.is_empty() || decoded.as_bytes().last() == Some(&byte)))
            {
                return Some(vec![byte]);
            }
        }
        return Some(decoded.as_bytes().to_vec());
    }
    if !lossy {
        return Some(decoded.as_bytes().to_vec());
    }
    let piece = tokenizer.id_to_token(id)?;
    if !byte_level {
        return Some(decoded.as_bytes().to_vec());
    }
    let bytes = piece
        .chars()
        .map(|ch| match u32::from(ch) {
            n @ (0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) => Some(n as u8),
            n @ 0x100..=0x120 => Some((n - 0x100) as u8),
            n @ 0x121..=0x142 => Some((n - 0x121 + 0x7f) as u8),
            0x143 => Some(0xad),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_else(|| piece.into_bytes());
    (String::from_utf8_lossy(&bytes) == decoded).then_some(bytes)
}

/// A rank with no spelling can begin or end inside a character. Only a
/// complete, lossless join with other byte ranks reveals those bytes.
fn complete_rank(tokenizer: &dyn TokenizerTrait, id: u32, decoded: &str) -> Option<Vec<u8>> {
    fn flushed(decoder: &mut dyn IncrementalDecoder, ids: &[u32]) -> Option<String> {
        decoder.reset();
        let mut text = String::new();
        for &id in ids {
            decoder.step_into(id, &mut text).ok()?;
        }
        decoder.finish_into(&mut text).ok()?;
        Some(text)
    }

    let mut decoder = tokenizer.incremental_decoder(false)?;
    let decoder = decoder.as_mut();
    let kept = flushed(decoder, &[id])?;
    let body = kept.trim_start_matches(char::REPLACEMENT_CHARACTER);
    let leading = (kept.len() - body.len()) / char::REPLACEMENT_CHARACTER.len_utf8();
    if leading >= char::MAX.len_utf8() || body.contains(char::REPLACEMENT_CHARACTER) {
        return None;
    }

    // Byte ranks cluster with the ASCII ranks, sometimes after reserved IDs.
    let anchor = tokenizer.token_to_id("a").unwrap_or_default();
    let radius = u32::from(u8::MAX);
    let mut peers = anchor.saturating_sub(radius)
        ..=anchor.saturating_add(radius).min(tokenizer.max_token_id()?);
    let (prefix, joined, start) = if leading == 0 {
        (None, kept.clone(), 0)
    } else {
        peers.clone().find_map(|peer| {
            if !flushed(decoder, &[peer])?.is_empty() {
                return None;
            }
            let joined = flushed(decoder, &[peer, id])?;
            let head = joined.strip_suffix(body)?;
            let ch = head.chars().next()?;
            if ch == char::REPLACEMENT_CHARACTER
                || head.len() != ch.len_utf8()
                || head.len() <= leading
            {
                return None;
            }
            Some((Some(peer), joined, ch.len_utf8() - leading))
        })?
    };
    let bytes = if kept == decoded {
        joined.as_bytes()[start..].to_vec()
    } else {
        let mut trial = Vec::with_capacity(1 + char::MAX.len_utf8());
        trial.extend(prefix);
        trial.push(id);
        let before = trial.len();
        peers.find_map(|peer| {
            let alone = flushed(decoder, &[peer])?;
            if alone.is_empty()
                || !alone
                    .trim_start_matches(char::REPLACEMENT_CHARACTER)
                    .is_empty()
            {
                return None;
            }
            let width = alone.len() / char::REPLACEMENT_CHARACTER.len_utf8();
            trial.truncate(before);
            for n in 1..=(char::MAX.len_utf8() - 1) / width {
                trial.push(peer);
                let whole = flushed(decoder, &trial)?;
                let tail = whole.strip_prefix(joined.as_str())?;
                if tail.is_empty() {
                    continue;
                }
                let count = n * width;
                if tail.chars().count() != 1
                    || tail.len() <= count
                    || (tail == "�" && tokenizer.decode(&[peer], false).ok()? != alone)
                {
                    return None;
                }
                return Some(whole.as_bytes()[start..whole.len() - count].to_vec());
            }
            None
        })?
    };
    (String::from_utf8_lossy(&bytes) == decoded).then_some(bytes)
}

/// For a rank with no text spelling, joining its next bytes removes one
/// replacement per orphan continuation. Literal U+FFFDs cancel in the count.
fn sampled_rank(
    sequence: &Sequence,
    ids: &[u32],
    decoded: &str,
    text: &str,
    start: usize,
    known: Option<&[u8]>,
) -> Option<Vec<u8>> {
    // A character can need three more bytes. Skipped IDs supply none.
    let mut end = ids.len().min(char::MAX.len_utf8());
    let suffix = loop {
        let suffix = decode_for_alignment(sequence, &ids[1..end])?;
        if end == ids.len() || suffix.chars().count() >= char::MAX.len_utf8() - 1 {
            break suffix;
        }
        end = ids.len().min(end * 2);
    };
    let joined = decode_for_alignment(sequence, &ids[..end])?;
    let chars = decoded.chars().count();
    let leading = chars.min(text.ceil_char_boundary(start) - start);
    let trailing = (chars + suffix.chars().count()).checked_sub(joined.chars().count())?;
    let extra = char::REPLACEMENT_CHARACTER.len_utf8() - 1;
    let width = (joined.len() + trailing * extra).checked_sub(suffix.len() + leading * extra)?;
    let bytes = text.as_bytes()[start..].get(..width)?;
    if let Some(previous) = known {
        return (previous == bytes).then(|| bytes.to_vec());
    }
    let rendered = &text[text.ceil_char_boundary(start)..text.ceil_char_boundary(start + width)];
    if String::from_utf8_lossy(bytes) != decoded {
        return None;
    }
    // A malformed sequence can render as the same character across a different split.
    if rendered.contains(char::REPLACEMENT_CHARACTER)
        && complete_rank(sequence.tokenizer().as_ref(), ids[0], decoded).as_deref() != Some(bytes)
    {
        return None;
    }
    Some(bytes.to_vec())
}

/// One emission can finish several tokens, or only a prefix of one at the
/// end of input. Split it in token-sized steps so even a long hold yields.
async fn visible_positions(
    ids: &[u32],
    text: &str,
    ends: &mut [usize],
    spans: &[Range<usize>],
    decoder: &mut ScoreDecoder,
) -> Result<Option<Vec<usize>>, String> {
    let mut visible = spans.iter().peekable();
    let mut positions = Vec::new();
    let mut group_end = 0;
    let mut byte_end = 0;
    let mut split = false;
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
                        || text[start..byte_end].contains(char::REPLACEMENT_CHARACTER));
            }
            if split {
                let mut end = start;
                if start < byte_end {
                    let sampled = ScoredToken::Sampled {
                        ids: &ids[index..group_end],
                        text: &text[..byte_end],
                        start,
                    };
                    let Some(bytes) = decoder.bytes_at(index, sampled)? else {
                        return Ok(true);
                    };
                    if !text.as_bytes()[start..byte_end].starts_with(&bytes) {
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
