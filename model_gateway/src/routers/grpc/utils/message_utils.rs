//! Converts Anthropic Messages API requests into the internal chat template format.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use axum::response::Response;
use llm_multimodal::{MediaPartOrder, Modality};
use llm_tokenizer::{
    chat_template::{
        ChatTemplateContentFormat, ChatTemplateParams, PreparedTools, ThinkingKeyName,
    },
    traits::{ControlSpan, PromptEncoding, Tokenizer, ToolCallArgumentsPolicy},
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

pub(crate) struct MessagesPrompt<'a> {
    pub messages: &'a [InputMessage],
    pub system: Option<&'a SystemContent>,
    pub thinking: Option<bool>,
    pub explicit_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub tool_choice: Option<&'a messages::ToolChoice>,
}

impl<'a> MessagesPrompt<'a> {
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

/// The caller holds no worker's cards, so what the template takes of a turn with calls and of a
/// tool with no description is read from the table keyed by the model's name.
pub fn process_messages(
    request: &CreateMessageRequest,
    tokenizer: &dyn Tokenizer,
    chat_tools: Option<&[ChatTool]>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    provider: ProviderProfile,
) -> Result<(ProcessedMessages, PromptEncoding), PromptError> {
    // This low-level entry takes a caller-prepared tool list. Only the router can
    // settle inline controls before selecting tools and constraining generation.
    if request.messages.iter().any(|message| {
        message.output_config.is_some() || matches!(&message.content, InputContent::Blocks(blocks) if blocks.iter().any(is_tool_change))
    }) {
        return Err(PromptError::Refused("Inline controls require the Messages routing pipeline".into()));
    }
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

/// `process_messages` for a Messages request without media, with the prompt's encoding; for
/// callers outside the pipeline.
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

fn process_messages_prompt(
    request: MessagesPrompt<'_>,
    tokenizer: &dyn Tokenizer,
    chat_tools: Option<&[ChatTool]>,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    call_turns: &dyn Fn() -> CallTurns,
    needs_tool_descriptions: &dyn Fn() -> bool,
) -> Result<(ProcessedMessages, PromptEncoding, Option<Arc<ForcedCalls>>), PromptError> {
    let has_tools = chat_tools.is_some();
    let content_format = tokenizer.chat_template_content_format_for_request(has_tools);
    let capabilities = tokenizer.renderer_capabilities();
    let needs_object = capabilities
        .tool_call_arguments_policies
        .normalization(has_tools, capabilities.raw_tool_call_arguments)
        .is_some();

    let mut anchors = Vec::new();
    let mut transformed_messages = process_message_content_format_keyed(
        request.messages,
        content_format,
        placeholder_tokens,
        media_order,
        call_turns,
        needs_object,
        &mut anchors,
    )?;
    if tokenizer.one_call_a_message(chat_tools.map(<[_]>::len))
        && chat_utils::can_split_by_template(&transformed_messages, &anchors, false)
    {
        transformed_messages =
            chat_utils::one_call_a_message(transformed_messages, content_format, &mut anchors);
    }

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
        for anchor in &mut anchors {
            anchor.message += 1;
        }
    }

    // A renderer whose reference writes no turn for a system message past the leading run gets
    // later system messages as user turns at their positions.
    if capabilities.leading_system_only {
        system_messages_after_the_first_as_user_turns(&mut transformed_messages);
    }

    if needs_object {
        // `/v1/messages` intentionally stays on `StrictJson` so non-object `tool_use.input`
        // values keep the documented fallback to `{}` with a warning.
        chat_utils::process_tool_call_arguments(
            &mut transformed_messages,
            ToolCallArgumentsPolicy::StrictJson,
        );
    }

    let described = chat_utils::described_tools(chat_tools, needs_tool_descriptions);
    let (prepared_tools, forced_calls) = described
        .as_deref()
        .or(chat_tools)
        .map(prepare_tools_with_calls)
        .transpose()?
        .unzip();

    // Render-side twin of `native_effort_thinking`: native off words own the effort switch.
    let thinking = if tokenizer.native_reasoning_effort_off_values().is_empty() {
        request.thinking
    } else {
        request.explicit_thinking
    };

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
    // A renderer without native continuation gets a text-only trailing prefill popped and appended
    // after the generation prompt; any other prefill stays a closed turn.
    let continues_final_assistant = messages::continues_final_assistant(request.messages);
    let native_continuation =
        continues_final_assistant && capabilities.native_assistant_continuation;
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
        .apply_chat_template_with_encoding_and_controls(
            transformed_messages,
            params,
            assistant_prefix.as_deref(),
            &anchors,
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

/// `none` keeps all tools, the choice reaching the template as a kwarg, as the engine's own server
/// hands it.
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

/// The constraint and the reader keep [`template_tools`]' list, so a call the model writes anyway
/// is still read and withheld.
pub fn listed_tools<'t>(
    template_tools: &'t [ChatTool],
    tool_choice: Option<&ChatToolChoice>,
    provider: ProviderProfile,
) -> Cow<'t, [ChatTool]> {
    provider
        .prompt_tools(template_tools, tool_choice)
        .map_or(Cow::Borrowed(template_tools), Cow::Owned)
}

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

#[derive(Debug)]
pub(crate) enum CountError {
    Render(PromptError),
    Encode(anyhow::Error),
}

/// An image counts as the placeholder the template writes for it; it is not fetched.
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

/// Apply turn-local settings before the engine validates effort and takes its tool list.
/// Both generation and token counting must see the same conversation.
pub(crate) fn apply_inline_settings(
    history: &[InputMessage],
    config: &mut Option<Box<messages::OutputConfig>>,
    tools: &mut Option<Vec<messages::Tool>>,
) -> Result<(), Response> {
    let active = messages::resolve_inline_tools(history, tools.as_deref().unwrap_or_default())
        .map_err(|err| openai_protocol::validated::validation_error_response(&err))?;
    let changed = active.is_some();
    if let Some(resolved) = active {
        *tools = (!resolved.is_empty()).then_some(resolved);
    }
    for tool in tools.iter().flatten() {
        let reason = match tool {
            messages::Tool::Custom(tool) => {
                let Some(callers) = tool.extra.get("allowed_callers").and_then(Value::as_array)
                else {
                    continue;
                };
                if callers.iter().any(|caller| caller == "direct") {
                    continue;
                }
                format!(
                    "Tool '{}' must allow the direct caller on an engine route",
                    tool.name
                )
            }
            messages::Tool::BuiltinToolset(_) => {
                "Built-in toolsets require a provider route".into()
            }
            _ if changed => "Inline provider tools require a provider route".into(),
            _ => continue,
        };
        return Err(PromptError::Refused(reason).answer());
    }

    let last_user = history.iter().rposition(|m| m.role == messages::Role::User);
    for (index, message) in history.iter().enumerate() {
        let Some(inline) = &message.output_config else {
            continue;
        };
        if message.expired(index, last_user) {
            continue;
        }
        if inline.format.is_some() || !inline.other.is_empty() {
            return Err(PromptError::Refused(format!(
                "messages.{index}.output_config: engine routes support only inline effort"
            ))
            .answer());
        }
        if let Some(value) = &inline.effort {
            config.get_or_insert_with(Default::default).effort = Some(value.clone());
        }
    }
    Ok(())
}

fn is_tool_change(block: &InputContentBlock) -> bool {
    matches!(
        block,
        InputContentBlock::ToolAddition(_) | InputContentBlock::ToolRemoval(_)
    )
}

fn process_message_content_format_keyed(
    messages: &[InputMessage],
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    call_turns: &dyn Fn() -> CallTurns,
    arguments_as_objects: bool,
    anchors: &mut Vec<ControlSpan>,
) -> Result<Vec<Value>, PromptError> {
    let table = std::cell::OnceCell::new();
    let last_user = messages
        .iter()
        .rposition(|m| m.role == messages::Role::User);
    let mut several_calls = false;
    let values =
        messages
            .iter()
            .enumerate()
            .try_fold(Vec::new(), |mut result, (index, message)| {
                if message.expired(index, last_user) {
                    return Ok(result);
                }
                if let InputContent::Blocks(blocks) = &message.content {
                    if (message.output_config.is_some() || !blocks.is_empty())
                        && blocks.iter().all(is_tool_change)
                    {
                        return Ok(result);
                    }
                }
                match message.role {
                    messages::Role::User => {
                        convert_user_message(
                            index,
                            &message.content,
                            content_format,
                            placeholder_tokens,
                            media_order,
                            &mut result,
                            anchors,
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
                    // in place, so inline-`system` chat templates render it where it was sent.
                    messages::Role::System => {
                        result.push(convert_system_message(index, &message.content)?);
                    }
                }
                Ok::<_, PromptError>(result)
            })?;
    if several_calls && table.get_or_init(call_turns).one_call_a_message {
        return Ok(chat_utils::one_call_a_message(
            values,
            content_format,
            anchors,
        ));
    }
    Ok(values)
}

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
        &mut Vec::new(),
    )
}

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
                    _ => refuse_provider_block(block, index, position)?,
                }
            }
            texts.join("\n")
        }
    };
    Ok(json!({"role": "system", "content": text}))
}

/// A renderer that writes only a leading system run would write a later system message as bare
/// text with no role marker, glued to the text before it; the leading run is the system prompt and
/// stays.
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

fn convert_user_message(
    index: usize,
    content: &InputContent,
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    result: &mut Vec<Value>,
    anchors: &mut Vec<ControlSpan>,
) -> Result<(), PromptError> {
    match content {
        InputContent::String(text) => {
            result.push(json!({"role": "user", "content": text}));
        }
        InputContent::Blocks(blocks) => {
            let mut user_parts = Vec::new();
            let mut tool_msgs = Vec::new();
            // Runs closed by a block behind a tool result render once every block is read, so a
            // refused block is named ahead of a missing image placeholder.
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
                    InputContentBlock::Document(document) => {
                        let text = render_document(
                            document,
                            &format!("messages.{index}.content.{position}"),
                        )?;
                        user_parts.push(json!({"type": "text", "text": text}));
                    }
                    InputContentBlock::ToolResult(tr) => {
                        refuse_provider_block(block, index, position)?;
                        let text = extract_tool_result_text(tr);
                        let text = if tr.status == Some(messages::ToolResultStatus::Running) {
                            format!("[tool status: running]\n{text}")
                        } else {
                            text
                        };
                        tool_msgs.push(json!({
                            "role": "tool",
                            "tool_call_id": tr.tool_use_id,
                            "content": text
                        }));
                        // A tool result's images join the run's user content in block order;
                        // `media_plan_messages` lists them at the same position, keeping the plan
                        // aligned with the placeholders.
                        for image in tool_result_image_blocks(tr) {
                            file_image_refusal(image, index, position)?;
                            user_parts.push(json!({"type": "image"}));
                        }
                    }
                    InputContentBlock::McpToolUse(_) | InputContentBlock::McpToolResult(_) => {
                        return Err(mcp_block_refusal(block, index, position));
                    }
                    // Server tool results and container uploads are refused by name; the older
                    // server tool blocks are dropped, since refusing them would turn answered
                    // requests into 400s.
                    _ => refuse_provider_block(block, index, position)?,
                }
            }

            for (user_parts, tool_msgs) in closed.into_iter().chain([(user_parts, tool_msgs)]) {
                if !user_parts.is_empty() {
                    let content = format_content_parts(
                        user_parts,
                        content_format,
                        placeholder_tokens,
                        media_order,
                        result.len(),
                        anchors,
                    )?;
                    result.push(json!({"role": "user", "content": content}));
                }
                result.extend(tool_msgs);
            }
        }
    }
    Ok(())
}

fn render_document(document: &messages::DocumentBlock, at: &str) -> Result<String, PromptError> {
    let text = match &document.source {
        messages::DocumentSource::Text { data, .. }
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

/// An input that is not an object goes as text, so the step that reads arguments still turns it
/// into the empty object with its warning.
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

fn refuse_provider_block(
    block: &InputContentBlock,
    index: usize,
    position: usize,
) -> Result<(), PromptError> {
    let kind = match block {
        InputContentBlock::Compaction(_) => "compaction",
        InputContentBlock::Fallback(_) => "fallback",
        InputContentBlock::AdvisorToolResult(_) => "advisor_tool_result",
        InputContentBlock::McpToolListing(_) => "mcp_tool_listing",
        InputContentBlock::ToolResult(tr) => {
            let Some(ToolResultContent::Blocks(parts)) = &tr.content else {
                return Ok(());
            };
            if !parts
                .iter()
                .any(|part| matches!(part, messages::ToolResultContentBlock::BrowserState(_)))
            {
                return Ok(());
            }
            "browser_state"
        }
        InputContentBlock::WebFetchToolResult(_) => "web_fetch_tool_result",
        InputContentBlock::CodeExecutionToolResult(_) => "code_execution_tool_result",
        InputContentBlock::BashCodeExecutionToolResult(_) => "bash_code_execution_tool_result",
        InputContentBlock::TextEditorCodeExecutionToolResult(_) => {
            "text_editor_code_execution_tool_result"
        }
        InputContentBlock::ContainerUpload(_) => "container_upload",
        _ => return Ok(()),
    };
    Err(PromptError::Refused(format!(
        "messages.{index}.content.{position}: block type '{kind}' is not supported on an engine route; send the turn to a provider route"
    )))
}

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
            InputContentBlock::McpToolUse(_) | InputContentBlock::McpToolResult(_) => {
                return Err(mcp_block_refusal(block, index, position));
            }
            _ => refuse_provider_block(block, index, position)?,
        }
    }

    let mut obj = serde_json::Map::new();
    obj.insert("role".into(), Value::String("assistant".into()));

    // With no text blocks the content is the template format's empty content, never null: a
    // template that tests or concatenates every assistant content cannot take null.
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

fn format_content_parts(
    parts: Vec<Value>,
    content_format: ChatTemplateContentFormat,
    placeholder_tokens: Option<&PlaceholderTokens>,
    media_order: MediaPartOrder,
    message: usize,
    anchors: &mut Vec<ControlSpan>,
) -> Result<Value, PromptError> {
    match content_format {
        ChatTemplateContentFormat::String => {
            let ordered = order_media_parts(parts, media_order);
            // An image with no placeholder token is refused, else the prompt would carry no anchor
            // for media that still travels; with no placeholders at all, media parts are left out.
            let parts = ordered
                .iter()
                .filter_map(|p| {
                    let obj = p.as_object()?;
                    let type_str = obj.get("type")?.as_str()?;
                    match type_str {
                        "text" => obj.get("text")?.as_str().map(|text| Ok((text, false))),
                        "image" => placeholder_tokens.map(|tokens| {
                            tokens
                                .get(Modality::Image)
                                .map(|token| (token, true))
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
                .collect::<Result<Vec<_>, PromptError>>()?;
            Ok(Value::String(chat_utils::join_parts(
                &parts, message, anchors,
            )))
        }
        ChatTemplateContentFormat::OpenAI => Ok(Value::Array(parts)),
    }
}

/// `MediaFirst` hoists media parts before text, the engine's own server's placement; the partition
/// is stable.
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
