//! Converts Anthropic Messages API types (`CreateMessageRequest`, `InputMessage`) into the
//! internal chat template format. Parallel to `chat_utils.rs`, which does the same for
//! `ChatCompletionRequest` / `ChatMessage`.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use axum::response::Response;
use llm_multimodal::{MediaPartOrder, Modality};
use llm_tokenizer::{
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateParams, PreparedTools, ThinkingKeyName,
    },
    traits::{PromptEncoding, Tokenizer},
};
use openai_protocol::{
    common::{Tool as ChatTool, ToolChoice as ChatToolChoice},
    messages::{
        self, CountMessageTokensRequest, CreateMessageRequest, InputContent, InputContentBlock,
        InputMessage, SystemContent, ToolResultContent,
    },
    profile::ProviderProfile,
};
use serde_json::{json, Value};

use super::{
    chat_utils::{self, CallTurns, PromptError},
    prepared_tools::{prepare_tools_with_calls, ForcedCalls},
};
use crate::routers::grpc::{
    context::SharedComponents,
    multimodal::{self, anchor_rendered_markers, resolve_media, PlaceholderTokens, ResolvedMedia},
    regular::stages::reading,
    ProcessedMessages,
};

/// The parts of a Messages request its prompt is rendered from, so that `/v1/messages` and
/// `/v1/messages/count_tokens` render through one path.
pub(crate) struct MessagesPrompt<'a> {
    pub messages: &'a [InputMessage],
    pub system: Option<&'a SystemContent>,
    /// The thinking preference the prompt is rendered with
    /// (`CreateMessageRequest::template_thinking`).
    pub thinking: Option<bool>,
    /// Only the client's thinking block, without provider inference from effort.
    pub explicit_thinking: Option<bool>,
    /// `output_config.effort` as the provider profile hands it to the template
    /// (`CreateMessageRequest::template_reasoning_effort_for`); rendered as `reasoning_effort`.
    pub reasoning_effort: Option<&'a str>,
    /// The request's tool choice, given to the template as the chat path gives it; a renderer that
    /// declares the tools under `none` writes its instruction not to call them from it.
    pub tool_choice: Option<&'a messages::ToolChoice>,
}

impl<'a> MessagesPrompt<'a> {
    /// The prompt parts of `request`, with the model's provider profile the caller already
    /// derived; `From` derives it for a caller without one.
    pub(crate) fn for_request(
        request: &'a CreateMessageRequest,
        provider: ProviderProfile,
    ) -> Self {
        Self {
            messages: &request.messages,
            system: request.system.as_ref(),
            thinking: request.template_thinking_for(provider),
            explicit_thinking: request.thinking_toggle(),
            reasoning_effort: request.template_reasoning_effort_for(provider),
            tool_choice: request.tool_choice.as_ref(),
        }
    }
}

impl<'a> From<&'a CreateMessageRequest> for MessagesPrompt<'a> {
    fn from(request: &'a CreateMessageRequest) -> Self {
        Self::for_request(request, ProviderProfile::for_model(&request.model))
    }
}

impl<'a> From<&'a CountMessageTokensRequest> for MessagesPrompt<'a> {
    fn from(request: &'a CountMessageTokensRequest) -> Self {
        let provider = ProviderProfile::for_model(&request.model);
        Self {
            messages: &request.messages,
            system: request.system.as_ref(),
            thinking: request.template_thinking_for(provider),
            explicit_thinking: request
                .thinking
                .as_ref()
                .map(messages::ThinkingConfig::enabled),
            reasoning_effort: request.template_reasoning_effort_for(provider),
            tool_choice: request.tool_choice.as_ref(),
        }
    }
}

/// Converts the request's messages to the JSON the chat template expects and applies the
/// template, with `reasoning_effort` as the template kwarg of that name when set. Parallel to
/// `process_chat_messages()` in chat_utils. The second element says how the tokenize step must
/// encode the prompt. The caller holds no worker's cards, so what the template takes of a turn
/// with calls and of a tool with no description is read from the table keyed by the model's name.
pub fn process_messages(
    request: &CreateMessageRequest,
    tokenizer: &dyn Tokenizer,
    chat_tools: Option<&[ChatTool]>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
) -> Result<(ProcessedMessages, PromptEncoding), PromptError> {
    process_messages_with_kept_calls(
        request,
        tokenizer,
        chat_tools,
        placeholder_tokens,
        media_order,
        provider,
        &|| reading::call_turns_of_model(&request.model),
        &|| reading::needs_tool_descriptions_of_model(&request.model),
    )
    .map(|(processed, encoding, _)| (processed, encoding))
}

/// [`process_messages`] that also returns what the prepared set of `chat_tools` keeps for its
/// forced calls (`prepared_tools`). The constraint of a forced call reads that list instead of
/// walking the tools. `call_turns` and `needs_tool_descriptions` are the askers of
/// `chat_utils::process_chat_messages_with_kept_calls`, asked as there: at most once per request,
/// and only where the turns or the tools need them.
#[expect(
    clippy::too_many_arguments,
    reason = "the arguments of the render, and its two askers as the chat render takes them"
)]
pub(crate) fn process_messages_with_kept_calls(
    request: &CreateMessageRequest,
    tokenizer: &dyn Tokenizer,
    chat_tools: Option<&[ChatTool]>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
    call_turns: &dyn Fn() -> CallTurns,
    needs_tool_descriptions: &dyn Fn() -> bool,
) -> Result<(ProcessedMessages, PromptEncoding, Option<Arc<ForcedCalls>>), PromptError> {
    process_messages_prompt(
        MessagesPrompt::for_request(request, provider),
        tokenizer,
        chat_tools,
        placeholder_tokens,
        media_order,
        call_turns,
        needs_tool_descriptions,
    )
}

/// `process_messages` for a request without media: the entry point for callers outside the
/// pipeline (bindings, tests); the twin of `process_chat_messages_with_encoding`.
pub fn process_messages_with_encoding(
    request: &CreateMessageRequest,
    tokenizer: &dyn Tokenizer,
    chat_tools: Option<&[ChatTool]>,
) -> Result<(ProcessedMessages, PromptEncoding), String> {
    process_messages(
        request,
        tokenizer,
        chat_tools,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .map_err(String::from)
}

/// [`process_messages`] over the prompt parts alone.
fn process_messages_prompt(
    request: MessagesPrompt<'_>,
    tokenizer: &dyn Tokenizer,
    chat_tools: Option<&[ChatTool]>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    call_turns: &dyn Fn() -> CallTurns,
    needs_tool_descriptions: &dyn Fn() -> bool,
) -> Result<(ProcessedMessages, PromptEncoding, Option<Arc<ForcedCalls>>), PromptError> {
    let content_format = tokenizer.chat_template_content_format_for_request(chat_tools.is_some());
    let capabilities = tokenizer.renderer_capabilities();

    // A tool use's input goes as an object, for a renderer that reads objects.
    let mut transformed_messages = process_message_content_format_keyed(
        request.messages,
        content_format,
        placeholder_tokens,
        media_order,
        call_turns,
        !capabilities.raw_tool_call_arguments,
    )?;

    if let Some(system) = request.system {
        let system_text = match system {
            SystemContent::String(s) => s.clone(),
            SystemContent::Blocks(blocks) => blocks
                .iter()
                .map(|b| {
                    let messages::SystemContentBlock::Text(tb) = b;
                    tb.text.as_str()
                })
                .collect::<Vec<_>>()
                .join("\n"),
        };
        transformed_messages.insert(0, json!({"role": "system", "content": system_text}));
    }

    // A renderer whose reference writes no turn for a system message past the leading run gets
    // the ones inside `messages[]` after it as user turns at their positions. The leading run (the
    // top-level system prompt and any system messages that open the array) stays.
    if capabilities.leading_system_only {
        system_messages_after_the_first_as_user_turns(&mut transformed_messages);
    }

    // Tool call arguments are parsed, unless the renderer parses them itself as written; the
    // inputs of tool uses already arrive as objects and stay.
    if !capabilities.raw_tool_call_arguments {
        chat_utils::process_tool_call_arguments(&mut transformed_messages);
    }

    // The tools as the template reads them: prepared once per distinct tool set and shared by
    // requests with the same tools; an empty description where the template requires one.
    let described = chat_utils::described_tools(chat_tools, needs_tool_descriptions);
    let (prepared_tools, forced_calls) = described
        .as_deref()
        .or(chat_tools)
        .map(prepare_tools_with_calls)
        .transpose()?
        .unzip();

    // The thinking preference the request states, or its provider profile reads from the effort.
    let thinking = request.thinking;

    // The tool choice reaches the template as on the chat path (the chat value under the same
    // kwarg), only if the template reads the key. The effort rides under `reasoning_effort`.
    let mut kwargs = messages_thinking_kwargs(request.explicit_thinking, tokenizer)
        .unwrap_or_else(|| HashMap::with_capacity(2));
    if let Some(tool_choice) = request
        .tool_choice
        .filter(|_| tokenizer.template_reads(chat_utils::TOOL_CHOICE_KEY))
    {
        chat_utils::insert_tool_choice_kwarg(&mut kwargs, &ChatToolChoice::from(tool_choice));
    }
    if let Some(effort) = request.reasoning_effort {
        kwargs.insert(
            chat_utils::REASONING_EFFORT_KEY.to_string(),
            Value::String(effort.to_string()),
        );
    }
    let template_kwargs = (!kwargs.is_empty()).then_some(kwargs);
    // A trailing assistant message with text is a prefill the response continues. As for chat
    // `continue_final_message`, a renderer that continues it natively keeps it; any other gets it
    // popped and its text appended after the generation prompt. Only the text survives that, so a
    // message that also has thinking stays a closed turn there (a native renderer continues it).
    let continues_final_assistant = messages::continues_final_assistant(request.messages);
    let native_continuation = continues_final_assistant
        && tokenizer
            .renderer_capabilities()
            .native_assistant_continuation;
    let text_only = transformed_messages
        .last()
        .and_then(Value::as_object)
        .is_some_and(|message| message.keys().all(|key| key == "role" || key == "content"));
    let assistant_prefix = if continues_final_assistant && !native_continuation && text_only {
        transformed_messages.pop().and_then(|mut message| {
            match message.get_mut("content").map(Value::take) {
                Some(Value::String(text)) => Some(text),
                _ => None,
            }
        })
    } else {
        None
    };
    let params = ChatTemplateParams {
        add_generation_prompt: !native_continuation,
        continue_final_message: native_continuation,
        tools: prepared_tools.as_deref().map(PreparedTools::tools),
        prepared_tools: prepared_tools.as_deref(),
        template_kwargs: template_kwargs.as_ref(),
        thinking,
        ..Default::default()
    };

    let rendered = tokenizer
        .apply_chat_template_with_encoding_owned(
            transformed_messages,
            params,
            assistant_prefix.as_deref(),
        )
        .map_err(|e| PromptError::of_render(&e))?;

    let text = anchor_rendered_markers(placeholder_tokens, &rendered.encoding, rendered.text);
    Ok((
        ProcessedMessages {
            text,
            unbilled_prompt_tokens: rendered.unbilled_prompt_tokens,
            continued_final_message: rendered.continued_final_message,
            generation_prompt: rendered.generation_prompt,
        },
        rendered.encoding,
        forced_calls.flatten(),
    ))
}

/// The explicit Messages toggle in the form an opted-in renderer reads before its effort
/// setting. Rendering and parser initialization share it.
pub(crate) fn messages_thinking_kwargs(
    thinking: Option<bool>,
    tokenizer: &dyn Tokenizer,
) -> Option<HashMap<String, Value>> {
    if !tokenizer.messages_thinking_overrides_effort() {
        return None;
    }
    let key = match tokenizer.thinking_key_name()? {
        key @ (ThinkingKeyName::Thinking | ThinkingKeyName::EnableThinking) => key.as_kwarg(),
        _ => return None,
    };
    thinking.map(|enabled| HashMap::from([(key.to_string(), Value::Bool(enabled))]))
}

/// The tools `tool_choice` leaves a request: `chat_tools` narrowed by the choice (a forced tool
/// alone; `none` keeps them all, the choice reaching the template as a kwarg, as the engine's own
/// server hands it); borrowed when the choice does not narrow. The constraint and the reader read
/// this list; the prompt lists [`listed_tools`] of it, in the preparation stage and count_tokens.
pub fn template_tools<'a>(
    chat_tools: &'a [ChatTool],
    tool_choice: Option<&messages::ToolChoice>,
) -> Cow<'a, [ChatTool]> {
    match tool_choice
        .map(ChatToolChoice::from)
        .and_then(|choice| choice.narrow_tools(chat_tools))
    {
        Some(narrowed) => Cow::Owned(narrowed),
        None => Cow::Borrowed(chat_tools),
    }
}

/// The tools the prompt lists out of [`template_tools`]' list: those a model whose contract fixes
/// its prompt's tools lists (`ProviderProfile::prompt_tools`: DeepSeek's API lists none under
/// `tool_choice: none`), else the whole list. The constraint and the reader keep
/// [`template_tools`]' list, so a call the model writes anyway is still read and withheld.
pub fn listed_tools<'t>(
    template_tools: &'t [ChatTool],
    tool_choice: Option<&ChatToolChoice>,
    provider: ProviderProfile,
) -> Cow<'t, [ChatTool]> {
    provider
        .prompt_tools(template_tools, tool_choice)
        .map_or(Cow::Borrowed(template_tools), Cow::Owned)
}

/// Resolves what a Messages request's media needs before the template renders
/// ([`resolve_media`]). The refusals are the preparation stage's, so count_tokens answers a
/// request as `/v1/messages` would.
pub(crate) async fn resolve_messages_media(
    components: &SharedComponents,
    model_id: &str,
    tokenizer: &dyn Tokenizer,
    messages: &[InputMessage],
    record_media: bool,
    has_tools: bool,
) -> Result<ResolvedMedia, Response> {
    resolve_media(
        components,
        model_id,
        tokenizer,
        "resolve_messages_media",
        || multimodal::media_plan_messages(messages),
        record_media,
        has_tools,
    )
    .await
}

/// Why a count could not be produced: the request does not render (a client mistake, a 400 on
/// `/v1/messages`, or the template's own failure, a 500; the [`PromptError`] says which) or the
/// rendered prompt does not encode (a gateway fault, a 500).
#[derive(Debug)]
pub(crate) enum CountError {
    Render(PromptError),
    Encode(anyhow::Error),
}

/// The prompt tokens `/v1/messages` would send for `prompt`: the same tool set, media
/// placeholders, reasoning effort, rendering and encoding as the preparation stage, without media
/// processing (an image counts as the placeholder the template writes for it; it is not fetched).
/// A text or content-source document counts as its rendered text; a source with no text is
/// refused, as `/v1/messages` refuses it. `call_turns` and `needs_tool_descriptions` are the
/// askers of that render ([`process_messages_with_kept_calls`]).
pub(crate) async fn count_input_tokens(
    prompt: MessagesPrompt<'_>,
    tokenizer: Arc<dyn Tokenizer>,
    tools: &[ChatTool],
    placeholders: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    call_turns: &(dyn Fn() -> CallTurns + Sync),
    needs_tool_descriptions: &(dyn Fn() -> bool + Sync),
) -> Result<u32, CountError> {
    let (mut processed, encoding, _) = process_messages_prompt(
        prompt,
        &*tokenizer,
        (!tools.is_empty()).then_some(tools),
        placeholders,
        media_order,
        call_turns,
        needs_tool_descriptions,
    )
    .map_err(CountError::Render)?;
    let encoded = chat_utils::encode_prompt_blocking(tokenizer, &mut processed.text, encoding)
        .await
        .map_err(CountError::Encode)?;
    u32::try_from(encoded.token_ids().len()).map_err(|_| {
        CountError::Render(PromptError::Failed(
            "the prompt has more tokens than a count can report".to_owned(),
        ))
    })
}

/// Converts the `InputMessage` array to the JSON values the chat template expects; mirrors
/// `process_content_format()` in chat_utils.
///
/// - A user message with string content becomes `{"role": "user", "content": "text"}`.
/// - A user message with blocks keeps text and image blocks as user content; each ToolResult
///   block becomes a separate `{"role": "tool", ...}` message.
/// - An assistant message becomes `{"role": "assistant", "content", "tool_calls",
///   "reasoning_content"}`.
///
/// `call_turns` says what the model's template takes of an assistant turn with calls, as for Chat
/// (`chat_utils::CallTurns`): the thought of a turn with calls and no content under the key the
/// table names, and a turn of several calls as one message a call, each followed by its results.
/// Asked at most once per walk, by the first turn that needs it. `arguments_as_objects` gives a
/// tool use's input as its object, for a renderer that reads arguments as objects; else as JSON
/// text.
fn process_message_content_format_keyed(
    messages: &[InputMessage],
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    call_turns: &dyn Fn() -> CallTurns,
    arguments_as_objects: bool,
) -> Result<Vec<Value>, PromptError> {
    let table = std::cell::OnceCell::new();
    let mut several_calls = false;
    let values =
        messages
            .iter()
            .enumerate()
            .try_fold(Vec::new(), |mut result, (index, message)| {
                match message.role {
                    messages::Role::User => {
                        convert_user_message(
                            index,
                            &message.content,
                            content_format,
                            placeholder_tokens,
                            media_order,
                            &mut result,
                        )?;
                    }
                    messages::Role::Assistant => {
                        let mut turn = convert_assistant_message(
                            index,
                            &message.content,
                            content_format,
                            arguments_as_objects,
                        )?;
                        if let Some(obj) = turn.as_object_mut() {
                            let calls = obj
                                .get("tool_calls")
                                .and_then(Value::as_array)
                                .map_or(0, Vec::len);
                            several_calls |= calls > 1;
                            let thought = obj
                                .get("reasoning_content")
                                .and_then(Value::as_str)
                                .is_some_and(|text| !text.is_empty());
                            chat_utils::hand_thought_beside_calls(
                                obj,
                                calls > 0 && thought,
                                &table,
                                call_turns,
                            );
                        }
                        result.push(turn);
                    }
                    // A `system`-role message in `messages[]` (e.g. from Claude Code) is forwarded
                    // in place, so inline-`system` chat templates render it where it was sent. A
                    // renderer that writes no turn for it past the leading run gets a user turn
                    // instead (`system_messages_after_the_first_as_user_turns`).
                    messages::Role::System => {
                        result.push(convert_system_message(index, &message.content)?);
                    }
                }
                Ok::<_, PromptError>(result)
            })?;
    // Only a walk that met a turn of several calls asks.
    if several_calls && table.get_or_init(call_turns).one_call_a_message {
        return Ok(chat_utils::one_call_a_message(values, content_format));
    }
    Ok(values)
}

/// [`process_message_content_format_keyed`] for a caller with no table's answer on a turn with
/// calls.
#[cfg(test)]
fn process_message_content_format(
    messages: &[InputMessage],
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
) -> Result<Vec<Value>, PromptError> {
    process_message_content_format_keyed(
        messages,
        content_format,
        placeholder_tokens,
        media_order,
        &CallTurns::default,
        false,
    )
}

/// Converts a `system`-role message's content to a chat-template JSON value. Text blocks are
/// joined with newlines. An image, document, server tool result or container upload is refused
/// by name; the other non-text blocks are dropped.
fn convert_system_message(index: usize, content: &InputContent) -> Result<Value, PromptError> {
    let text = match content {
        InputContent::String(text) => text.clone(),
        InputContent::Blocks(blocks) => {
            let mut texts = Vec::<&str>::new();
            for (position, block) in blocks.iter().enumerate() {
                match block {
                    InputContentBlock::Text(t) => texts.push(t.text.as_str()),
                    InputContentBlock::Image(_) => {
                        return Err(user_turn_only_refusal("image", index, position));
                    }
                    InputContentBlock::Document(_) => {
                        return Err(user_turn_only_refusal("document", index, position));
                    }
                    InputContentBlock::WebFetchToolResult(_)
                    | InputContentBlock::CodeExecutionToolResult(_)
                    | InputContentBlock::BashCodeExecutionToolResult(_)
                    | InputContentBlock::TextEditorCodeExecutionToolResult(_)
                    | InputContentBlock::ContainerUpload(_) => {
                        return Err(server_tool_block_refusal(block, index, position));
                    }
                    _ => {}
                }
            }
            texts.join("\n")
        }
    };
    Ok(json!({"role": "system", "content": text}))
}

/// For a renderer whose reference writes no turn for a system message after the first
/// ([`llm_tokenizer::traits::RendererCapabilities::leading_system_only`]): turns every `system`
/// message past the leading run into a user turn at its position. A coding agent sends its
/// environment block and notes as `system`-role messages inside `messages[]`, after tool results
/// too; such a renderer would write one as bare text with no role marker, glued to the text before
/// it. As a user turn it keeps its place and is set off as the user's words. The leading run
/// stays: it is the system prompt, which every renderer writes.
fn system_messages_after_the_first_as_user_turns(messages: &mut [Value]) {
    let mut leading_run = true;
    for message in messages.iter_mut() {
        let is_system = message.get("role").and_then(Value::as_str) == Some("system");
        if is_system && !leading_run {
            message["role"] = Value::String("user".to_owned());
        }
        leading_run &= is_system;
    }
}

/// Converts a user message's content to JSON values. Tool results become separate "tool" role
/// messages, since the chat template expects them as their own messages.
///
/// The messages follow the order of the blocks: a run of blocks renders as one user message, then
/// the tool messages of its results; a text, image or document block behind a tool result starts
/// the next run, so it renders behind that result, as the request orders it.
fn convert_user_message(
    index: usize,
    content: &InputContent,
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    result: &mut Vec<Value>,
) -> Result<(), PromptError> {
    match content {
        InputContent::String(text) => {
            result.push(json!({"role": "user", "content": text}));
        }
        InputContent::Blocks(blocks) => {
            let mut user_parts = Vec::new();
            let mut tool_msgs = Vec::new();
            // The runs that a block behind a tool result closed, in block order. They render
            // once every block is read, so a refused block is named ahead of a missing image
            // placeholder.
            let mut closed = Vec::new();
            for (position, block) in blocks.iter().enumerate() {
                if !tool_msgs.is_empty()
                    && matches!(
                        block,
                        InputContentBlock::Text(_)
                            | InputContentBlock::Image(_)
                            | InputContentBlock::Document(_)
                    )
                {
                    closed.push((
                        std::mem::take(&mut user_parts),
                        std::mem::take(&mut tool_msgs),
                    ));
                }
                match block {
                    InputContentBlock::Text(t) => {
                        user_parts.push(json!({"type": "text", "text": t.text}));
                    }
                    InputContentBlock::Image(image) => {
                        file_image_refusal(image, index, position)?;
                        user_parts.push(json!({"type": "image"}));
                    }
                    // Prompt text for every template, not a media part a template may not know.
                    InputContentBlock::Document(document) => {
                        let text = render_document(
                            document,
                            &format!("messages.{index}.content.{position}"),
                        )?;
                        user_parts.push(json!({"type": "text", "text": text}));
                    }
                    InputContentBlock::ToolResult(tr) => {
                        tool_msgs.push(json!({
                            "role": "tool",
                            "tool_call_id": tr.tool_use_id,
                            "content": extract_tool_result_text(tr)
                        }));
                        // A tool result's images join the run's user content, in block order, so
                        // the model sees them. `media_plan_messages` lists them at the same
                        // position, which keeps the plan aligned with the rendered placeholders.
                        for image in tool_result_image_blocks(tr) {
                            file_image_refusal(image, index, position)?;
                            user_parts.push(json!({"type": "image"}));
                        }
                    }
                    // An MCP exchange belongs to the MCP loop, which no engine route runs: it is
                    // refused by name, never dropped.
                    InputContentBlock::McpToolUse(_) | InputContentBlock::McpToolResult(_) => {
                        return Err(mcp_block_refusal(block, index, position));
                    }
                    // A server tool's result or a container upload belongs to the public API's
                    // own server tools, which no engine route runs: refused by name. The older
                    // server tool blocks (`server_tool_use`, `web_search_tool_result`,
                    // `tool_search_tool_result`) are dropped: refusing them would turn requests
                    // that are answered into 400s.
                    InputContentBlock::WebFetchToolResult(_)
                    | InputContentBlock::CodeExecutionToolResult(_)
                    | InputContentBlock::BashCodeExecutionToolResult(_)
                    | InputContentBlock::TextEditorCodeExecutionToolResult(_)
                    | InputContentBlock::ContainerUpload(_) => {
                        return Err(server_tool_block_refusal(block, index, position));
                    }
                    _ => {}
                }
            }

            for (user_parts, tool_msgs) in closed.into_iter().chain([(user_parts, tool_msgs)]) {
                if !user_parts.is_empty() {
                    let content = format_content_parts(
                        user_parts,
                        content_format,
                        placeholder_tokens,
                        media_order,
                    )?;
                    result.push(json!({"role": "user", "content": content}));
                }
                result.extend(tool_msgs);
            }
        }
    }
    Ok(())
}

/// A document block as prompt text, so that any template reads it: the title and context the
/// request gave, then the document's text, in the tagged layout the public API documents. Only
/// text renders: a text source, or a content source given as a string or made of text blocks.
/// Any other source is refused, naming the block (`at`); this gateway has no document reader.
fn render_document(document: &messages::DocumentBlock, at: &str) -> Result<String, PromptError> {
    let text = match &document.source {
        messages::DocumentSource::Text { data }
        | messages::DocumentSource::Content {
            content: messages::DocumentContent::String(data),
        } => data.as_str(),
        messages::DocumentSource::Content {
            content: messages::DocumentContent::Blocks(content),
        } => {
            let mut texts = Vec::with_capacity(content.len());
            for block in content {
                match block {
                    InputContentBlock::Text(t) => texts.push(t.text.as_str()),
                    _ => {
                        return Err(PromptError::Refused(format!(
                            "{at}: a document content source may hold text blocks only"
                        )))
                    }
                }
            }
            return Ok(document_text(document, &texts.join("\n")));
        }
        messages::DocumentSource::Base64 { media_type, .. } => {
            return Err(PromptError::Refused(format!(
                "{at}: document source type 'base64' ({media_type}) is not supported; \
                 send the document as a text or content source"
            )))
        }
        messages::DocumentSource::Url { .. } => {
            return Err(PromptError::Refused(format!(
                "{at}: document source type 'url' is not supported; send the document \
                 as a text or content source"
            )))
        }
        messages::DocumentSource::File { .. } => {
            return Err(PromptError::Refused(format!(
                "{at}: document source type 'file' is not supported; send the document \
                 as a text or content source"
            )))
        }
    };
    Ok(document_text(document, text))
}

fn document_text(document: &messages::DocumentBlock, text: &str) -> String {
    let mut out = String::from("<document>\n");
    if let Some(title) = &document.title {
        out.push_str(&format!("<source>{title}</source>\n"));
    }
    if let Some(context) = &document.context {
        out.push_str(&format!("<document_context>{context}</document_context>\n"));
    }
    out.push_str("<document_content>\n");
    out.push_str(text);
    out.push_str("\n</document_content>\n</document>");
    out
}

/// The image blocks inside a ToolResult block's content, in order. Shared with media detection so
/// the plan and the rendered content agree on which images a tool result contributes and where.
pub(crate) fn tool_result_image_blocks(
    tool_result: &messages::ToolResultBlock,
) -> impl Iterator<Item = &messages::ImageBlock> {
    let blocks = match &tool_result.content {
        Some(ToolResultContent::Blocks(blocks)) => blocks.as_slice(),
        Some(ToolResultContent::String(_)) | None => &[],
    };
    blocks.iter().filter_map(|block| match block {
        messages::ToolResultContentBlock::Image(image) => Some(image),
        _ => None,
    })
}

/// Refuses, naming the block, an image whose source is a file of the public API's Files API,
/// which no engine route can read; any other image passes.
fn file_image_refusal(
    image: &messages::ImageBlock,
    index: usize,
    position: usize,
) -> Result<(), PromptError> {
    match image.source {
        messages::ImageSource::File { .. } => Err(PromptError::Refused(format!(
            "messages.{index}.content.{position}: image source type 'file' is not supported; \
             send the image as a base64 or url source"
        ))),
        _ => Ok(()),
    }
}

/// The text of a ToolResult block: its string, or its text blocks joined with newlines; empty if
/// it has no content.
fn extract_tool_result_text(tool_result: &messages::ToolResultBlock) -> String {
    match &tool_result.content {
        Some(ToolResultContent::String(s)) => s.clone(),
        Some(ToolResultContent::Blocks(blocks)) => blocks
            .iter()
            .filter_map(|b| match b {
                messages::ToolResultContentBlock::Text(t) => Some(t.text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n"),
        None => String::new(),
    }
}

/// The refusal of a replayed MCP block (`mcp_tool_use`, `mcp_tool_result`) on an engine route,
/// naming the block and its place. The exchange belongs to the MCP loop, which no engine route
/// runs: the prompt cannot carry it faithfully, and dropping it would answer without the call.
fn mcp_block_refusal(block: &InputContentBlock, index: usize, position: usize) -> PromptError {
    let kind = match block {
        InputContentBlock::McpToolResult(_) => "mcp_tool_result",
        _ => "mcp_tool_use",
    };
    PromptError::Refused(format!(
        "messages.{index}.content.{position}: block type '{kind}' is not supported on an engine \
         route, which runs no MCP loop; send the turn to a provider route or drop the exchange"
    ))
}

/// The tool call of a tool use, its input given as the template reads it: the object itself where
/// the renderer reads objects (what `process_tool_call_arguments` would parse back from its JSON
/// text, so the text is neither written nor read), else its JSON text. An input that is not an
/// object goes as text in both cases, so the step that reads arguments still turns it into the
/// empty object with its warning.
fn tool_use_call(tool_use: &messages::ToolUseBlock, arguments_as_objects: bool) -> Value {
    let arguments = if arguments_as_objects && tool_use.input.is_object() {
        tool_use.input.clone()
    } else {
        Value::String(serde_json::to_string(&tool_use.input).unwrap_or_else(|_| "{}".to_string()))
    };
    let mut function = serde_json::Map::new();
    function.insert("name".into(), Value::String(tool_use.name.clone()));
    function.insert("arguments".into(), arguments);
    let mut call = serde_json::Map::new();
    call.insert("id".into(), Value::String(tool_use.id.clone()));
    call.insert("type".into(), Value::String("function".into()));
    call.insert("function".into(), Value::Object(function));
    Value::Object(call)
}

/// The public API accepts image and document blocks only in user turns.
fn user_turn_only_refusal(kind: &str, index: usize, position: usize) -> PromptError {
    PromptError::Refused(format!(
        "messages.{index}.content.{position}: {kind} blocks are supported in user messages only"
    ))
}

/// The refusal of a block of the public API's server tools (a web fetch, code execution, bash or
/// text editor result, a container upload) on an engine route, naming the block and its place. No
/// engine route runs those tools, so the prompt cannot carry the block faithfully, and dropping it
/// would answer a turn whose input was thrown away (an upload-only user turn would leave no user
/// turn). The older server tool blocks (`server_tool_use`, `web_search_tool_result`,
/// `tool_search_tool_result`) are still dropped, since refusing them would turn answered
/// requests into 400s.
fn server_tool_block_refusal(
    block: &InputContentBlock,
    index: usize,
    position: usize,
) -> PromptError {
    let kind = match block {
        InputContentBlock::WebFetchToolResult(_) => "web_fetch_tool_result",
        InputContentBlock::CodeExecutionToolResult(_) => "code_execution_tool_result",
        InputContentBlock::BashCodeExecutionToolResult(_) => "bash_code_execution_tool_result",
        InputContentBlock::TextEditorCodeExecutionToolResult(_) => {
            "text_editor_code_execution_tool_result"
        }
        _ => "container_upload",
    };
    PromptError::Refused(format!(
        "messages.{index}.content.{position}: block type '{kind}' is not supported on an engine \
         route, which runs no server tools; send the turn to a provider route or drop the block"
    ))
}

/// Converts an assistant message's content to one JSON value with the text, tool calls and
/// thinking in the fields the chat template expects. An image, a document or a replayed MCP block
/// is refused by name rather than dropped.
fn convert_assistant_message(
    index: usize,
    content: &InputContent,
    content_format: ChatTemplateContentFormat,
    arguments_as_objects: bool,
) -> Result<Value, PromptError> {
    let blocks = match content {
        InputContent::String(text) => return Ok(json!({"role": "assistant", "content": text})),
        InputContent::Blocks(blocks) => blocks,
    };
    let mut text_parts = Vec::<String>::new();
    let mut tool_calls = Vec::<Value>::new();
    let mut thinking_parts = Vec::<String>::new();
    for (position, block) in blocks.iter().enumerate() {
        match block {
            InputContentBlock::Text(t) => text_parts.push(t.text.clone()),
            InputContentBlock::ToolUse(tu) => {
                tool_calls.push(tool_use_call(tu, arguments_as_objects));
            }
            InputContentBlock::Thinking(t) => thinking_parts.push(t.thinking.clone()),
            InputContentBlock::Image(_) => {
                return Err(user_turn_only_refusal("image", index, position));
            }
            InputContentBlock::Document(_) => {
                return Err(user_turn_only_refusal("document", index, position));
            }
            // Refused by name, never dropped from the prompt.
            InputContentBlock::McpToolUse(_) | InputContentBlock::McpToolResult(_) => {
                return Err(mcp_block_refusal(block, index, position));
            }
            // As in the user turn; the older server tool blocks are still dropped.
            InputContentBlock::WebFetchToolResult(_)
            | InputContentBlock::CodeExecutionToolResult(_)
            | InputContentBlock::BashCodeExecutionToolResult(_)
            | InputContentBlock::TextEditorCodeExecutionToolResult(_)
            | InputContentBlock::ContainerUpload(_) => {
                return Err(server_tool_block_refusal(block, index, position));
            }
            _ => {}
        }
    }

    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), Value::String("assistant".into()));

    // With no text blocks (a tool-use-only turn) the content is the empty content of the
    // template's format (`""` or `[]`), never null: a template that tests or concatenates every
    // assistant message's content cannot take null.
    let content = if text_parts.is_empty() {
        chat_utils::empty_content(content_format)
    } else {
        Value::String(text_parts.join(""))
    };
    obj.insert("content".into(), content);
    if !tool_calls.is_empty() {
        obj.insert("tool_calls".into(), Value::Array(tool_calls));
    }
    if !thinking_parts.is_empty() {
        obj.insert(
            "reasoning_content".into(),
            Value::String(thinking_parts.join("\n")),
        );
    }

    Ok(Value::Object(obj))
}

/// Formats content parts for the template's content format.
///
/// - `String`: the parts join into one string, media parts placed as `media_order` says (the
///   template cannot place them itself).
/// - `OpenAI`: an array of typed parts in the request's order; the template walks them and writes
///   each anchor where its part sits, as the engine's own server hands them to such a template.
fn format_content_parts(
    parts: Vec<Value>,
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
) -> Result<Value, PromptError> {
    match content_format {
        ChatTemplateContentFormat::String => {
            let ordered = order_media_parts(parts, media_order);
            // An image part becomes its placeholder. An image the placeholders hold no token for
            // is refused, as the chat renderer refuses it: left out, the prompt would carry no
            // anchor for media that still travels with the request. A caller without model
            // metadata passes no placeholders, and its media parts are left out.
            let text: String = ordered
                .iter()
                .filter_map(|p| {
                    let obj = p.as_object()?;
                    let type_str = obj.get("type")?.as_str()?;
                    match type_str {
                        "text" => obj.get("text")?.as_str().map(|text| Ok(String::from(text))),
                        "image" => placeholder_tokens.map(|tokens| {
                            tokens
                                .get(Modality::Image)
                                .map(String::from)
                                .ok_or_else(|| {
                                    PromptError::Refused(
                                        "missing image placeholder for string-format chat template"
                                            .to_owned(),
                                    )
                                })
                        }),
                        _ => None,
                    }
                })
                .collect::<Result<Vec<_>, PromptError>>()?
                .join("\n");
            Ok(Value::String(text))
        }
        ChatTemplateContentFormat::OpenAI => Ok(Value::Array(parts)),
    }
}

/// For a template that takes one string per message: under `MediaFirst`, hoists media parts
/// before text (the engine's own server's placement); `Authored` keeps the request's order. The
/// partition is stable, so the order within each group is kept.
fn order_media_parts(parts: Vec<Value>, media_order: MediaPartOrder) -> Vec<Value> {
    match media_order {
        MediaPartOrder::Authored => parts,
        MediaPartOrder::MediaFirst => {
            let (mut media, rest): (Vec<Value>, Vec<Value>) = parts.into_iter().partition(|p| {
                matches!(
                    p.get("type").and_then(|t| t.as_str()),
                    Some("image") | Some("video") | Some("audio")
                )
            });
            media.extend(rest);
            media
        }
    }
}

/// Empties the text of the thinking blocks in `content`, as a `thinking.display` of `omitted`
/// returns them: the blocks and their signature stay, the reasoning does not leave the gateway
/// (see `ThinkingDisplay::returns_text`).
pub(crate) fn omit_thinking_text(content: &mut [messages::ContentBlock]) {
    for block in content {
        if let messages::ContentBlock::Thinking { thinking, .. } = block {
            thinking.clear();
        }
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/message_utils/tests.rs"]
mod tests;
