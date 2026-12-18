//! Native Mistral v15 chat-template renderer (`InstructTokenizerV15`).
//!
//! Ported from `mistral_common` 2.0.0rc1 (`InstructRequestNormalizerV15` and
//! `InstructTokenizerV15` over its V13/V11/V7/V3/V2 hierarchy). It renders the
//! v15 checkpoints that ship only `tekken.json` (`config.version == "v15"`,
//! `model_settings_builder`) and no chat template; a v15 checkpoint with a
//! template renders through the template.
//!
//! Prompt layout:
//! ```text
//! <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS][MODEL_SETTINGS]{...}[/MODEL_SETTINGS][INST]u1[/INST][THINK]...[/THINK]a1</s>[INST]u2[/INST]
//! ```
//!
//! Every control token is written through [`marks::control!`] and request
//! strings are stripped of marks before rendering, so a literal control
//! spelling typed into a message stays plain BPE text while structural tokens
//! encode to their control IDs.
//!
//! Image content parts (`image_url` / `image`) emit a single `[IMG]` control
//! anchor (`IMAGE_PLACEHOLDER`), following `mistral_common`'s
//! `_maybe_put_image_first` rule when a trailing image follows text chunks;
//! the multimodal layer (`Mistral3Spec`) expands each `[IMG]` anchor into the
//! Pixtral `[IMG]` / `[IMG_BREAK]` / `[IMG_END]` grid once image dimensions
//! are known.

use std::collections::HashMap;

use anyhow::{anyhow, bail, Result};
use serde_json::{json, Map, Value};

use super::{
    marks::{self, control},
    RendererProfile,
};
use crate::{
    chat_template::{ChatTemplateContentFormat, ChatTemplateParams, ThinkingToggle},
    json_dumps,
    tekken::ModelSettingsBuilder,
    traits::{RendererCapabilities, ToolTurn},
};

/// The single image anchor token emitted per image content part.
pub const IMAGE_PLACEHOLDER: &str = "[IMG]";

/// The native `reasoning_effort` values declared by NemoChonk / Mistral v15.
pub const NATIVE_EFFORT_VALUES: &[&str] = &["low", "high", "max"];

/// What this renderer answers around a render (see [`RendererProfile`]).
///
/// Message parts stay in the OpenAI wire format so image parts reach the
/// renderer. Effort is a `[MODEL_SETTINGS]` field rather than a boolean
/// thinking switch, and generation prompts end at `[/INST]` (never inside
/// `[THINK]`), so `thinking_toggle` is `None` and `think_in_prefill` is
/// `false`. Trailing assistant messages are continued natively (`prefix=True`)
/// and tool-call `arguments` strings are parsed here.
pub(crate) const PROFILE: RendererProfile = RendererProfile {
    content_format: Some(ChatTemplateContentFormat::OpenAI),
    thinking_toggle: ThinkingToggle::None,
    thinking_key_name: None,
    native_effort_values: NATIVE_EFFORT_VALUES,
    native_effort_off_values: &[],
    think_in_prefill: false,
    capabilities: RendererCapabilities {
        native_assistant_continuation: true,
        raw_tool_call_arguments: true,
        ..RendererProfile::NO_CAPABILITIES
    },
    thinking_mode: None,
};

const BOS: &str = control!("<s>");
const EOS: &str = control!("</s>");
const BEGIN_INST: &str = control!("[INST]");
const END_INST: &str = control!("[/INST]");
const BEGIN_AVAILABLE_TOOLS: &str = control!("[AVAILABLE_TOOLS]");
const END_AVAILABLE_TOOLS: &str = control!("[/AVAILABLE_TOOLS]");
const BEGIN_TOOL_RESULTS: &str = control!("[TOOL_RESULTS]");
const END_TOOL_RESULTS: &str = control!("[/TOOL_RESULTS]");
const TOOL_CALLS: &str = control!("[TOOL_CALLS]");
const ARGS: &str = control!("[ARGS]");
const BEGIN_SYSTEM: &str = control!("[SYSTEM_PROMPT]");
const END_SYSTEM: &str = control!("[/SYSTEM_PROMPT]");
const BEGIN_THINK: &str = control!("[THINK]");
const END_THINK: &str = control!("[/THINK]");
const BEGIN_MODEL_SETTINGS: &str = control!("[MODEL_SETTINGS]");
const END_MODEL_SETTINGS: &str = control!("[/MODEL_SETTINGS]");
const IMG: &str = control!("[IMG]");

/// The control spellings the renderer writes, unmarked: a vocabulary that
/// names none of one cannot render, or its prompt would hold the spelling
/// as text (see `TiktokenTokenizer::render`).
pub(crate) const CONTROLS: [&str; 17] = [
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[ARGS]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[THINK]",
    "[/THINK]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[IMG]",
];

const MSG_JOIN: &str = "\n\n";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    fn parse(role: &str) -> Result<Self> {
        match role {
            "system" | "developer" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => bail!("Unknown message role: {other:?}"),
        }
    }
}

#[derive(Debug, Clone)]
enum Chunk {
    Text(String),
    Think { thinking: String, closed: bool },
    Image,
}

#[derive(Debug, Clone)]
enum Content {
    Text(String),
    Chunks(Vec<Chunk>),
}

#[derive(Debug, Clone)]
struct NormalizedToolCall {
    id: Option<String>,
    name: String,
    arguments: Value,
}

#[derive(Debug, Clone)]
enum NormalizedMessage {
    System(Content),
    User(Content),
    Assistant {
        content: Content,
        tool_calls: Vec<NormalizedToolCall>,
        prefix: bool,
    },
    Tool(Content),
}

/// Render a Mistral v15 chat prompt with control tokens marked (for
/// [`crate::tiktoken::TiktokenTokenizer`]).
///
/// Returns `(marked_prompt, continued_final_message)`.
pub(crate) fn render_marked(
    messages: &[Value],
    params: &ChatTemplateParams,
    settings_builder: Option<&ModelSettingsBuilder>,
) -> Result<(String, bool)> {
    let clean_messages = marks::without_marks(messages);
    let clean_tools = params.tools.map(marks::without_marks);
    let clean_kwargs = params.template_kwargs.map(marks::kwargs_without_marks);

    let settings_json = build_model_settings_json(settings_builder, clean_kwargs.as_deref())?;
    let (normalized, continued_final_message) =
        normalize_messages(&clean_messages, params.continue_final_message)?;

    let mut out = String::new();
    out.push_str(BOS);

    let first_user_idx = normalized
        .iter()
        .position(|msg| matches!(msg, NormalizedMessage::User(_)));

    for (idx, message) in normalized.iter().enumerate() {
        match message {
            NormalizedMessage::System(content) => {
                out.push_str(BEGIN_SYSTEM);
                write_content(&mut out, content, false, false);
                out.push_str(END_SYSTEM);
            }
            NormalizedMessage::User(content) => {
                if first_user_idx == Some(idx) {
                    if let Some(tools) = clean_tools.as_deref() {
                        if !tools.is_empty() {
                            let serialized = serialize_tools(tools)?;
                            out.push_str(BEGIN_AVAILABLE_TOOLS);
                            out.push_str(&serialized);
                            out.push_str(END_AVAILABLE_TOOLS);
                        }
                    }
                    if let Some(settings) = &settings_json {
                        out.push_str(BEGIN_MODEL_SETTINGS);
                        out.push_str(settings);
                        out.push_str(END_MODEL_SETTINGS);
                    }
                }
                out.push_str(BEGIN_INST);
                write_content(&mut out, content, true, false);
                out.push_str(END_INST);
            }
            NormalizedMessage::Assistant {
                content,
                tool_calls,
                prefix,
            } => {
                let has_content = match content {
                    Content::Text(s) => !s.is_empty(),
                    Content::Chunks(chunks) => !chunks.is_empty(),
                };
                if !has_content && tool_calls.is_empty() && !*prefix {
                    bail!("Invalid assistant message: must have non-empty content or tool_calls.");
                }
                if has_content {
                    write_content(&mut out, content, true, *prefix);
                }
                for call in tool_calls {
                    out.push_str(TOOL_CALLS);
                    out.push_str(&call.name);
                    out.push_str(ARGS);
                    // Parsing the arguments makes a mark a client escaped in JSON text
                    // (`\ufdd0`) a character after the request's marks were stripped:
                    // strip it here, so that only the renderer's own marks reach the prompt.
                    out.push_str(&marks::strip(&json_dumps::to_string(&call.arguments)));
                }
                if !*prefix {
                    out.push_str(EOS);
                }
            }
            NormalizedMessage::Tool(content) => {
                out.push_str(BEGIN_TOOL_RESULTS);
                write_content(&mut out, content, true, false);
                out.push_str(END_TOOL_RESULTS);
            }
        }
    }

    Ok((out, continued_final_message))
}

/// Build the `[MODEL_SETTINGS]` JSON payload with sorted top-level keys
/// (`json_schema`, `reasoning_effort`), preserving nested key order in the
/// user's JSON schema.
fn build_model_settings_json(
    settings_builder: Option<&ModelSettingsBuilder>,
    template_kwargs: Option<&HashMap<String, Value>>,
) -> Result<Option<String>> {
    let builder = settings_builder.ok_or_else(|| {
        anyhow!("Mistral v15 tokenizer requires model_settings_builder in tekken.json")
    })?;

    let raw_effort = template_kwargs.and_then(|k| k.get("reasoning_effort"));
    let reasoning_effort: Option<String> = match (&builder.reasoning_effort, raw_effort) {
        (Some(re), None | Some(Value::Null)) => {
            if !re.accepts_none {
                bail!("reasoning_effort should be set for this model.");
            }
            re.default.clone()
        }
        (Some(re), Some(Value::String(s))) => {
            if re.values.is_empty() {
                bail!("reasoning_effort not supported for this model.");
            }
            if !re.values.iter().any(|allowed| allowed == s) {
                bail!(
                    "reasoning_effort should be one of {:?}, got {s:?}.",
                    re.values
                );
            }
            Some(s.clone())
        }
        (Some(_), Some(other)) => {
            bail!("reasoning_effort must be a string, got {other}.");
        }
        (None, None | Some(Value::Null)) => None,
        (None, Some(_)) => {
            bail!("reasoning_effort not supported for this model.");
        }
    };

    let raw_rf = template_kwargs.and_then(|k| k.get("response_format"));
    let json_schema: Option<Value> = match (&builder.json_schema, raw_rf) {
        (Some(_), None | Some(Value::Null)) => None,
        (Some(_), Some(Value::Object(rf))) => extract_response_format_schema(rf)?,
        (Some(_), Some(other)) => {
            bail!("response_format must be an object, got {other}.");
        }
        (None, None | Some(Value::Null)) => None,
        (None, Some(Value::Object(rf))) => {
            if extract_response_format_schema(rf)?.is_some() {
                bail!("json_schema not supported for this model.");
            }
            None
        }
        (None, Some(other)) => {
            bail!("response_format must be an object, got {other}.");
        }
    };

    // Top-level keys in sorted order (`json_schema` < `reasoning_effort`);
    // nested schema keys retain their insertion order (`serde_json` has
    // `preserve_order` enabled workspace-wide).
    let mut ordered = Map::new();
    if let Some(schema) = json_schema {
        ordered.insert("json_schema".to_string(), schema);
    }
    if let Some(effort) = reasoning_effort {
        ordered.insert("reasoning_effort".to_string(), Value::String(effort));
    }

    if ordered.is_empty() {
        Ok(None)
    } else {
        Ok(Some(json_dumps::to_string(&Value::Object(ordered))))
    }
}

/// Resolve a `response_format` object into the schema encoded in
/// `[MODEL_SETTINGS]`, matching `ResponseFormat::get_schema(model_settings)`.
fn extract_response_format_schema(rf: &Map<String, Value>) -> Result<Option<Value>> {
    match rf.get("type").and_then(Value::as_str) {
        None | Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({
            "anyOf": [{"type": "object"}, {"type": "array"}]
        }))),
        Some("json_schema") => {
            let js = rf
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| anyhow!("Response format `json_schema` must define the schema"))?;
            let schema = js
                .get("schema")
                .or_else(|| js.get("custom_schema"))
                .ok_or_else(|| anyhow!("Response format `json_schema` must define the schema"))?;
            if !schema.is_object() {
                bail!("Response format `json_schema` schema must be a JSON object");
            }
            Ok(Some(schema.clone()))
        }
        // The gateway's `structural_tag` has no `[MODEL_SETTINGS]` form; the
        // engine's grammar constrains it, as it does under a `text` render.
        Some("structural_tag") => Ok(None),
        Some(other) => bail!("Unsupported response_format type: {other:?}"),
    }
}

/// Normalize OpenAI tool definitions as `mistral_common` `Tool.from_openai`
/// and `model_dump(exclude={"function": {"strict": True}})` do, and serialize
/// with Python `json.dumps(..., ensure_ascii=False)`.
fn serialize_tools(tools: &[Value]) -> Result<String> {
    let mut normalized = Vec::with_capacity(tools.len());
    for tool in tools {
        let obj = tool
            .as_object()
            .ok_or_else(|| anyhow!("Tool definition must be a JSON object"))?;
        let tool_type = obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("function");
        let func = obj
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("Tool definition missing `function` object"))?;
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Tool function missing `name`"))?;
        let description = match func.get("description") {
            Some(Value::String(s)) => s.as_str(),
            None | Some(Value::Null) => "",
            Some(other) => bail!("Tool function `description` must be a string, got {other}"),
        };
        let parameters = match func.get("parameters") {
            Some(Value::Object(map)) => Value::Object(map.clone()),
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(other) => bail!("Tool function `parameters` must be an object, got {other}"),
        };

        // Match Pydantic `Tool` / `Function` field order:
        // `type`, `function: { name, description, parameters }` (`strict` excluded).
        let mut func_map = Map::with_capacity(3);
        func_map.insert("name".to_string(), Value::String(name.to_string()));
        func_map.insert(
            "description".to_string(),
            Value::String(description.to_string()),
        );
        func_map.insert("parameters".to_string(), parameters);

        let mut tool_map = Map::with_capacity(2);
        tool_map.insert("type".to_string(), Value::String(tool_type.to_string()));
        tool_map.insert("function".to_string(), Value::Object(func_map));
        normalized.push(Value::Object(tool_map));
    }
    Ok(json_dumps::to_string(&Value::Array(normalized)))
}

/// Normalize messages as `InstructRequestNormalizerV15` does: map `developer`
/// to `system`, aggregate consecutive `user` and `assistant` messages, keep
/// individual `system` messages separate, and reorder consecutive `tool`
/// messages by the preceding assistant's `tool_calls` ID order.
fn normalize_messages(
    messages: &[Value],
    continue_final_message: bool,
) -> Result<(Vec<NormalizedMessage>, bool)> {
    if continue_final_message {
        let last_is_assistant = messages
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("assistant");
        if !last_is_assistant {
            bail!("continue_final_message=True requires final message to be an assistant.");
        }
    }

    let mut aggregated = Vec::with_capacity(messages.len());
    let mut run: Vec<(usize, &Value)> = Vec::new();
    let mut current_role: Option<Role> = None;
    let mut latest_call_ids: Vec<String> = Vec::new();
    let last_idx = messages.len().saturating_sub(1);

    for (idx, msg) in messages.iter().enumerate() {
        let role_str = msg
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("Message at index {idx} missing string `role`"))?;
        let role = Role::parse(role_str)?;
        if current_role != Some(role) {
            if let Some(prev_role) = current_role {
                flush_run(
                    prev_role,
                    &run,
                    last_idx,
                    continue_final_message,
                    &mut latest_call_ids,
                    &mut aggregated,
                )?;
                run.clear();
            }
            current_role = Some(role);
        }
        run.push((idx, msg));
    }
    if let Some(prev_role) = current_role {
        flush_run(
            prev_role,
            &run,
            last_idx,
            continue_final_message,
            &mut latest_call_ids,
            &mut aggregated,
        )?;
    }

    Ok((aggregated, continue_final_message))
}

fn flush_run(
    role: Role,
    run: &[(usize, &Value)],
    last_idx: usize,
    continue_final_message: bool,
    latest_call_ids: &mut Vec<String>,
    out: &mut Vec<NormalizedMessage>,
) -> Result<()> {
    match role {
        Role::System => {
            for &(_, msg) in run {
                let raw = msg
                    .get("content")
                    .ok_or_else(|| anyhow!("content must be provided for system messages."))?;
                if raw.is_null() {
                    bail!("System prompt must have content");
                }
                let content = coalesce_contents(&[parse_content(raw, Role::System)?]);
                out.push(NormalizedMessage::System(content));
            }
        }
        Role::User => {
            let mut contents = Vec::with_capacity(run.len());
            for &(_, msg) in run {
                let raw = msg
                    .get("content")
                    .ok_or_else(|| anyhow!("content must be provided for user messages."))?;
                contents.push(parse_content(raw, Role::User)?);
            }
            out.push(NormalizedMessage::User(coalesce_contents(&contents)));
        }
        Role::Assistant => {
            let mut contents = Vec::with_capacity(run.len());
            let mut tool_calls = Vec::new();
            let mut prefix = false;

            for &(idx, msg) in run {
                contents.push(parse_assistant_content(msg)?);
                if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for call in calls {
                        tool_calls.push(parse_tool_call(call)?);
                    }
                }
                if msg.get("prefix").and_then(Value::as_bool).unwrap_or(false) {
                    prefix = true;
                }
                if continue_final_message && idx == last_idx {
                    prefix = true;
                }
            }

            for call in &tool_calls {
                if let Some(id) = &call.id {
                    latest_call_ids.push(id.clone());
                }
            }

            out.push(NormalizedMessage::Assistant {
                content: coalesce_contents(&contents),
                tool_calls,
                prefix,
            });
        }
        Role::Tool => {
            let mut items: Vec<(Option<String>, usize, Content)> = Vec::with_capacity(run.len());
            for (pos, &(_, msg)) in run.iter().enumerate() {
                let raw = msg
                    .get("content")
                    .ok_or_else(|| anyhow!("content must be provided for tool messages."))?;
                let content = coalesce_contents(&[parse_content(raw, Role::Tool)?]);
                let call_id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .map(String::from);
                items.push((call_id, pos, content));
            }
            if !latest_call_ids.is_empty() && items.len() > 1 {
                let id_to_idx: HashMap<&str, usize> = latest_call_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| (id.as_str(), i))
                    .collect();
                items.sort_by_key(|(call_id, pos, _)| {
                    let rank = call_id
                        .as_deref()
                        .and_then(|id| id_to_idx.get(id).copied())
                        .unwrap_or(usize::MAX);
                    (rank, *pos)
                });
            }
            latest_call_ids.clear();
            for (_, _, content) in items {
                out.push(NormalizedMessage::Tool(content));
            }
        }
    }
    Ok(())
}

/// Raw parsed content of one input message before cross-message coalescing.
enum RawContent {
    None,
    Str(String),
    Chunks(Vec<Chunk>),
}

fn parse_content(value: &Value, role: Role) -> Result<RawContent> {
    match value {
        Value::Null => Ok(RawContent::None),
        Value::String(s) => Ok(RawContent::Str(s.clone())),
        Value::Array(items) => {
            let mut chunks = Vec::with_capacity(items.len());
            for item in items {
                chunks.push(parse_chunk(item, role)?);
            }
            Ok(RawContent::Chunks(chunks))
        }
        other => bail!("Unknown content type for {role:?} message: {other}"),
    }
}

fn parse_assistant_content(msg: &Value) -> Result<RawContent> {
    let base = match msg.get("content") {
        Some(v) => parse_content(v, Role::Assistant)?,
        None => RawContent::None,
    };

    let reasoning_content = match msg.get("reasoning_content") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => bail!("reasoning_content must be a string, got {other}"),
    };
    let reasoning = match msg.get("reasoning") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.as_str()),
        Some(other) => bail!("reasoning must be a string, got {other}"),
    };

    let thinking = match (reasoning_content, reasoning) {
        (None, None) => None,
        (Some(rc), None) => Some(rc),
        (None, Some(r)) => Some(r),
        (Some(rc), Some(r)) => {
            if rc != r {
                bail!("`reasoning_content` and `reasoning` should be equal.");
            }
            Some(r)
        }
    };

    let Some(thinking) = thinking.filter(|s| !s.is_empty()) else {
        return Ok(base);
    };

    let think_chunk = Chunk::Think {
        thinking: thinking.to_string(),
        closed: true,
    };

    match base {
        RawContent::None => Ok(RawContent::Chunks(vec![think_chunk])),
        RawContent::Str(text) => {
            let mut chunks = vec![think_chunk];
            if !text.is_empty() {
                chunks.push(Chunk::Text(text));
            }
            Ok(RawContent::Chunks(chunks))
        }
        RawContent::Chunks(mut chunks) => {
            if chunks.iter().any(|c| matches!(c, Chunk::Think { .. })) {
                bail!(
                    "Message cannot have both thinking chunks in `content` and a top-level \
                     `reasoning` or `reasoning_content` field."
                );
            }
            chunks.insert(0, think_chunk);
            Ok(RawContent::Chunks(chunks))
        }
    }
}

fn parse_chunk(value: &Value, role: Role) -> Result<Chunk> {
    let obj = value
        .as_object()
        .ok_or_else(|| anyhow!("Content chunk must be a mapping"))?;
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Content chunk must have a `type` field"))?;
    match kind {
        "text" => {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("Text chunk missing string `text`"))?;
            Ok(Chunk::Text(text.to_string()))
        }
        "thinking" => {
            if role != Role::Assistant {
                bail!("ThinkChunk is not supported in {role:?} message");
            }
            let thinking = obj
                .get("thinking")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("Thinking chunk missing string `thinking`"))?;
            let closed = obj.get("closed").and_then(Value::as_bool).unwrap_or(true);
            Ok(Chunk::Think {
                thinking: thinking.to_string(),
                closed,
            })
        }
        "image_url" | "image" => {
            if matches!(role, Role::System | Role::Assistant) {
                bail!("Image chunk cannot be used in {role:?} message");
            }
            Ok(Chunk::Image)
        }
        other => bail!("Unsupported content chunk type: {other:?}"),
    }
}

/// Coalesce neighboring text chunks within each message (joined with `""`,
/// V15's `_chunk_join_str`) and across merged messages (joined with `"\n\n"`,
/// `_msg_join_str`), matching `_aggregate_content_chunks_impl`.
fn coalesce_contents(contents: &[RawContent]) -> Content {
    let mut all_chunks: Vec<Chunk> = Vec::new();
    let mut cur_text = String::new();

    for content in contents {
        let mut needs_msg_sep = !cur_text.is_empty();
        match content {
            RawContent::None => continue,
            RawContent::Str(s) => {
                if s.is_empty() {
                    continue;
                }
                if needs_msg_sep {
                    cur_text.push_str(MSG_JOIN);
                }
                cur_text.push_str(s);
            }
            RawContent::Chunks(chunks) => {
                if chunks.is_empty() {
                    continue;
                }
                for chunk in chunks {
                    match chunk {
                        Chunk::Text(t) => {
                            if t.is_empty() {
                                continue;
                            }
                            if needs_msg_sep {
                                cur_text.push_str(MSG_JOIN);
                                needs_msg_sep = false;
                            }
                            cur_text.push_str(t);
                        }
                        other => {
                            if !cur_text.is_empty() {
                                all_chunks.push(Chunk::Text(std::mem::take(&mut cur_text)));
                            }
                            all_chunks.push(other.clone());
                            needs_msg_sep = false;
                        }
                    }
                }
            }
        }
    }

    if all_chunks.is_empty() {
        Content::Text(cur_text)
    } else {
        if !cur_text.is_empty() {
            all_chunks.push(Chunk::Text(cur_text));
        }
        Content::Chunks(all_chunks)
    }
}

fn parse_tool_call(value: &Value) -> Result<NormalizedToolCall> {
    let obj = value
        .as_object()
        .ok_or_else(|| anyhow!("Tool call must be a JSON object"))?;
    let id = obj.get("id").and_then(Value::as_str).map(String::from);
    let func = obj
        .get("function")
        .and_then(Value::as_object)
        .ok_or_else(|| anyhow!("Tool call missing `function` object"))?;
    let name = func
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Tool call function missing `name`"))?
        .to_string();
    let arguments = normalize_tool_arguments(func.get("arguments"));
    Ok(NormalizedToolCall {
        id,
        name,
        arguments,
    })
}

/// Normalize tool-call arguments as `mistral_common` does: `None` or `""` ->
/// `{}`, a JSON string is parsed into a `Value` (falling back to the raw
/// string on parse failure), and an already-parsed JSON value stays as-is.
fn normalize_tool_arguments(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => Value::Object(Map::new()),
        Some(Value::String(s)) if s.is_empty() => Value::Object(Map::new()),
        Some(Value::String(s)) => {
            serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(other) => other.clone(),
    }
}

fn write_content(
    out: &mut String,
    content: &Content,
    force_img_first: bool,
    strip_trailing_spaces_if_str: bool,
) {
    match content {
        Content::Text(s) => {
            let text = if strip_trailing_spaces_if_str {
                s.trim_end_matches(' ')
            } else {
                s.as_str()
            };
            out.push_str(text);
        }
        Content::Chunks(chunks) => {
            // Mirror `InstructTokenizerV3._maybe_put_image_first`: when a
            // trailing image follows one or more text chunks (and nothing
            // else), move the image to the front.
            let reorder = force_img_first
                && chunks.len() >= 2
                && matches!(chunks.last(), Some(Chunk::Image))
                && chunks[..chunks.len() - 1]
                    .iter()
                    .all(|c| matches!(c, Chunk::Text(_)));
            if reorder {
                write_chunk(out, &chunks[chunks.len() - 1]);
                for chunk in &chunks[..chunks.len() - 1] {
                    write_chunk(out, chunk);
                }
            } else {
                for chunk in chunks {
                    write_chunk(out, chunk);
                }
            }
        }
    }
}

fn write_chunk(out: &mut String, chunk: &Chunk) {
    match chunk {
        Chunk::Text(t) => out.push_str(t),
        Chunk::Think { thinking, closed } => {
            out.push_str(BEGIN_THINK);
            out.push_str(thinking);
            if *closed {
                out.push_str(END_THINK);
            }
        }
        Chunk::Image => out.push_str(IMG),
    }
}

/// Where Mistral v15 writes tool results of a request: a run of `tool`
/// messages is reordered to match the call IDs of every assistant message
/// since the previous run, preserving request order for ties and unknown IDs
/// (`InstructRequestNormalizerV15._inplace_sort_tool_messages`). The call IDs
/// accumulate as the renderer's `latest_call_ids` do, and are compared with
/// their marks stripped, as the renderer reads them.
pub(crate) fn rendered_tool_result_order(turns: &[ToolTurn<'_>]) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..turns.len()).collect();
    let mut calls: HashMap<std::borrow::Cow<'_, str>, usize> = HashMap::new();
    let mut next_rank = 0;
    let mut run: Vec<(usize, usize)> = Vec::new();
    let mut moved = false;

    for (place, turn) in turns.iter().chain([&ToolTurn::Other]).enumerate() {
        if let ToolTurn::Result(id) = turn {
            let rank = calls.get(&marks::strip(id)).copied().unwrap_or(usize::MAX);
            run.push((rank, place));
            continue;
        }
        if run.len() > 1 && !calls.is_empty() {
            let slots: Vec<usize> = run.iter().map(|&(_, place)| place).collect();
            run.sort_by_key(|&(rank, _)| rank);
            for (slot, &(_, place)) in slots.into_iter().zip(&run) {
                moved |= slot != place;
                order[slot] = place;
            }
        }
        if !run.is_empty() {
            run.clear();
            calls.clear();
            next_rank = 0;
        }
        if let ToolTurn::Calls(ids) = turn {
            for &id in ids {
                calls.insert(marks::strip(id), next_rank);
                next_rank += 1;
            }
        }
    }
    moved.then_some(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tekken::{JsonSchemaBuilder, ReasoningEffortBuilder};

    fn default_builder() -> ModelSettingsBuilder {
        ModelSettingsBuilder {
            reasoning_effort: Some(ReasoningEffortBuilder {
                kind: Some("enum".to_string()),
                accepts_none: true,
                default: Some("high".to_string()),
                values: vec!["low".to_string(), "high".to_string(), "max".to_string()],
            }),
            json_schema: Some(JsonSchemaBuilder {
                kind: Some("json_schema".to_string()),
                accepts_none: false,
                default: None,
            }),
        }
    }

    #[test]
    fn default_reasoning_effort_renders_high() {
        let messages = [json!({"role": "user", "content": "Hi"})];
        let (marked, continued) = render_marked(
            &messages,
            &ChatTemplateParams::default(),
            Some(&default_builder()),
        )
        .unwrap();
        assert!(!continued);
        assert_eq!(
            marks::strip(&marked),
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]"#
        );
    }

    #[test]
    fn unsupported_reasoning_effort_is_rejected() {
        let messages = [json!({"role": "user", "content": "Hi"})];
        for bad in ["none", "medium", "minimal", "xhigh"] {
            let kwargs = HashMap::from([("reasoning_effort".to_string(), json!(bad))]);
            let params = ChatTemplateParams {
                template_kwargs: Some(&kwargs),
                ..Default::default()
            };
            let err = render_marked(&messages, &params, Some(&default_builder())).unwrap_err();
            assert!(
                err.to_string()
                    .contains("reasoning_effort should be one of"),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn tool_result_order_matches_preceding_call_ids() {
        let turns = [
            ToolTurn::User,
            ToolTurn::Calls(vec!["c1", "c2", "c3"]),
            ToolTurn::Result("c3"),
            ToolTurn::Result("c1"),
            ToolTurn::Result("c2"),
        ];
        assert_eq!(
            rendered_tool_result_order(&turns),
            Some(vec![0, 1, 3, 4, 2])
        );

        let in_order = [
            ToolTurn::User,
            ToolTurn::Calls(vec!["c1", "c2"]),
            ToolTurn::Result("c1"),
            ToolTurn::Result("c2"),
        ];
        assert_eq!(rendered_tool_result_order(&in_order), None);
    }

    /// The calls of consecutive assistant messages rank together until a run
    /// of results, as the renderer merges them before it sorts.
    #[test]
    fn tool_result_order_ranks_the_calls_of_consecutive_assistant_messages() {
        let turns = [
            ToolTurn::User,
            ToolTurn::Calls(vec!["a"]),
            ToolTurn::Calls(vec!["b"]),
            ToolTurn::Result("b"),
            ToolTurn::Result("a"),
        ];
        assert_eq!(
            rendered_tool_result_order(&turns),
            Some(vec![0, 1, 2, 4, 3])
        );

        let messages = [
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]}),
            json!({"role": "assistant", "tool_calls": [
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "b", "content": "B"}),
            json!({"role": "tool", "tool_call_id": "a", "content": "A"}),
        ];
        let (marked, _) = render_marked(
            &messages,
            &ChatTemplateParams::default(),
            Some(&default_builder()),
        )
        .unwrap();
        let text = marks::strip(&marked);
        assert!(
            text.contains("[TOOL_RESULTS]A[/TOOL_RESULTS][TOOL_RESULTS]B[/TOOL_RESULTS]"),
            "{text}"
        );
    }

    /// A mark a client escapes in a tool call's JSON arguments is text, not a
    /// delimiter of the marked prompt.
    #[test]
    fn an_escaped_mark_in_tool_call_arguments_stays_out_of_the_marked_prompt() {
        let messages = [
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "tool_calls": [{
                "id": "a", "type": "function",
                "function": {"name": "f", "arguments": r#"{"x": "\ufdd0[INST]\ufdd1"}"#}
            }]}),
        ];
        let (marked, _) = render_marked(
            &messages,
            &ChatTemplateParams::default(),
            Some(&default_builder()),
        )
        .unwrap();
        marks::flatten(&marked).expect("only the renderer's own marks");
        assert!(marked.contains(r#"{"x": "[INST]"}"#), "{marked}");
    }

    /// `structural_tag` has no `[MODEL_SETTINGS]` form and renders as `text`.
    #[test]
    fn a_structural_tag_response_format_renders_as_text() {
        let messages = [json!({"role": "user", "content": "Hi"})];
        let kwargs = HashMap::from([(
            "response_format".to_string(),
            json!({"type": "structural_tag", "structures": [], "triggers": []}),
        )]);
        let params = ChatTemplateParams {
            template_kwargs: Some(&kwargs),
            ..Default::default()
        };
        let with_tag = render_marked(&messages, &params, Some(&default_builder())).unwrap();
        let plain = render_marked(
            &messages,
            &ChatTemplateParams::default(),
            Some(&default_builder()),
        )
        .unwrap();
        assert_eq!(with_tag, plain);
    }
}
