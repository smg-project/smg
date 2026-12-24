// Ported from the serving engine's `tokenizers/deepseek_v41_encoding.py` (itself a port
// of the `encoding/encoding.py` shipped with deepseek-ai/DeepSeek-V4.1-Flash),
// function by function and in the same order, plus the message normalisation
// that the engine keeps in `tokenizers/deepseek_v41.py::_normalize_messages`.
//
// V4.1 differs from V4 (`deepseek_v4.rs`) in four places: the DSML tag strings
// carry a leading space (` invoke`, ` parameter`, ` calls`), the reasoning
// effort is a number in a `<｜System｜>`-led prefix instead of a prose block,
// mid-conversation system messages count as user turns, and image content
// parts collapse to [`IMAGE_PLACEHOLDER`].

use std::{borrow::Cow, sync::OnceLock};

use memchr::memmem;
use serde_json::{json, Value};

// `DsEncodingError` lives in `deepseek_common` (one type for the three
// renderers); re-exported here because it is part of this module's public
// API, and `pub(super)` items are not reachable from outside `encoders` on
// their own.
pub use super::deepseek_common::DsEncodingError;
use super::deepseek_common::{
    drop_thinking_would_change_keeping, field, merge_tool_messages_would_change,
    tool_results_need_sorting, SMALL_OBJECT_MAX,
};
pub use super::deepseek_common::{
    BOS_TOKEN, DSML_TOKEN, EOS_TOKEN, THINKING_END_TOKEN, THINKING_START_TOKEN,
};
// Reuse the public ThinkingMode enum from the V3.2 module to keep the
// "thinking" / "chat" mode invariant identical across DeepSeek versions.
pub use super::deepseek_v32::ThinkingMode;
// The message read (`Turn`), message-shape preprocessing, drop-thinking, DSML
// argument rendering, the tools template and the tools-and-response-format
// section are V4's too, apart from the tag strings and the last-turn
// definition; see `deepseek_common` for the shared implementation and its
// own doc comments.
use super::{
    deepseek_common::{
        after_last_user, at_or_after_last_user, drop_thinking_messages_keeping, has_tools,
        merge_tool_messages, push_arguments_dsml, push_tools_and_response_format,
        render_system_message, render_v4_tools_template, sort_tool_results_by_call_order,
        task_sp_token, text, to_json, tool_schemas, tools_from_openai_format, DsmlTags,
        IncomingBlocks, Turn, KEPT_ROLES,
    },
    truthy, RendererProfile,
};
// The family's special tokens: the private markers for this module, the
// public ones re-exported under this renderer's path (the formatter keeps
// every `use` in this block; the version's own constants follow the imports).
use super::{
    deepseek_common::{
        mark_grounding_tokens, PromptScratchHold, ASSISTANT, BOS, DSML, EOS, LATEST_REMINDER,
        THINKING_END, THINKING_START, USER,
    },
    marks::{self, control},
};
use crate::{
    chat_template::{ChatTemplateContentFormat, ThinkingKeyName, ThinkingToggle},
    traits::RendererCapabilities,
};

// ---------------------------------------------------------------------------
// Special-token constants: this version's own; the family's shared ones are
// the `deepseek_common` re-exports above. Copied verbatim from the Python
// source.
// ---------------------------------------------------------------------------

/// What every image content part renders as; the image payload itself is the
/// serving layer's business, the prompt only carries this marker.
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// The placeholder as the renderer writes it for an image part: a control
/// token of its own (the spelling typed in text is refused, see
/// `validate_no_image_sp_tokens`).
const IMAGE: &str = control!("<｜deepseek_image｜>");
const SYSTEM: &str = control!("<｜System｜>");
/// V4.1's DSML dialect: a leading space on the block name and on both tags
/// (V4 uses bare `tool_calls`/`invoke`/`parameter`).
const TOOL_CALLS_BLOCK_NAME: &str = " calls";
const DSML_TAGS: DsmlTags = DsmlTags {
    invoke: " invoke",
    parameter: " parameter",
};

// ---------------------------------------------------------------------------
// Reasoning effort
// ---------------------------------------------------------------------------
/// The effort names the renderer takes as levels, as DeepSeek's API reads
/// them: the encoder's own `low`, `high` and `max`, and the names the API
/// accepts for compatibility, `minimal` as `low`, `medium` and `xhigh` as
/// `high` (<https://api-docs.deepseek.com/api/create-chat-completion/>) and
/// `ultra` as `max` (the API's list of accepted values names it; its prompt
/// is `max`'s). `none` is the API's switch to non-thinking mode, not a level.
pub const NATIVE_EFFORT_VALUES: &[&str] =
    &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"];

/// What this renderer answers around a render (see [`RendererProfile`]).
pub(crate) const PROFILE: RendererProfile = RendererProfile {
    // Message parts are preserved (OpenAI wire format) so the gateway passes
    // `image_url` / `image` parts through as a list instead of flattening to
    // a string, in the request's order (a parts-format renderer: the
    // multimodal spec's `MediaPartOrder` is not consulted); the encoder turns
    // each part into a placeholder at its position.
    content_format: Some(ChatTemplateContentFormat::OpenAI),
    // Thinking defaults ON: `reasoning_effort: "none"` or an explicit
    // `thinking: false` (or the engine's `enable_thinking` alias, see the
    // capabilities) turns it off.
    thinking_toggle: ThinkingToggle::DefaultOn,
    thinking_key_name: Some(ThinkingKeyName::Thinking),
    native_effort_values: NATIVE_EFFORT_VALUES,
    // `none` is chat mode; every level, `minimal` included, keeps thinking
    // on, as DeepSeek's API reads them. Declaring the off word keeps the
    // gateway's parser arming on that rule.
    native_effort_off_values: &["none"],
    // `<｜Assistant｜><think>` ends the prompt when thinking is on.
    think_in_prefill: true,
    // The shim honours the engine's `enable_thinking` alias, renders a
    // trailing assistant message itself when `continue_final_message` asks,
    // and parses tool-call `arguments` strings with the reference's
    // tolerance.
    capabilities: RendererCapabilities {
        enable_thinking_alias: true,
        native_assistant_continuation: true,
        raw_tool_call_arguments: true,
        ..RendererProfile::NO_CAPABILITIES
    },
    thinking_mode: None,
};
pub const REASONING_EFFORT_TEMPLATE: &str =
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
const DEFAULT_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::High;

/// Which budgets the effort names stand for: the checkpoint's own encoder
/// (`encoding/encoding.py`, its `REASONING_EFFORT_MAPPINGS`) moved them once.
///
/// The first published encoder mapped low/high/xhigh/max to 25/50/75/100.
/// The refresh that followed, the one DeepSeek's API serves, maps
/// low/high/max to 50/75/100 and has no `xhigh`. Under either table `xhigh`
/// is read as DeepSeek's API reads it, `high`, so a request renders the same
/// budget whether or not a DeepSeek profile aliased it first. A checkpoint
/// directory without its encoder (a tokenizer directory streamed from a
/// worker carries none) gets the rescaled table, the one the checkpoint
/// carries today.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EffortTable {
    /// low 25, high 50, max 100.
    Original,
    /// low 50, high 75, max 100.
    #[default]
    Rescaled,
}

impl EffortTable {
    /// The budget `effort` renders under this table.
    pub const fn budget(self, effort: ReasoningEffort) -> u8 {
        match (self, effort) {
            (_, ReasoningEffort::Budget(budget)) => budget,
            (_, ReasoningEffort::Max) => 100,
            (Self::Original, ReasoningEffort::Low) => 25,
            (
                Self::Original,
                ReasoningEffort::High | ReasoningEffort::Medium | ReasoningEffort::XHigh,
            ) => 50,
            (Self::Rescaled, ReasoningEffort::Low) => 50,
            (
                Self::Rescaled,
                ReasoningEffort::High | ReasoningEffort::Medium | ReasoningEffort::XHigh,
            ) => 75,
        }
    }

    /// Identify the table from the checkpoint's own `encoding/encoding.py`
    /// source: the budget its `REASONING_EFFORT_MAPPINGS` gives `low`, 25 in
    /// the first published encoder. Any other value, or no readable mapping,
    /// is the rescaled table.
    pub fn detect_from_encoder_source(source: &str) -> Self {
        const MAPPINGS: &str = "REASONING_EFFORT_MAPPINGS";
        const LOW: &str = "\"low\"";
        let Some(mappings) = source.find(MAPPINGS) else {
            return Self::Rescaled;
        };
        let after = &source[mappings + MAPPINGS.len()..];
        let Some(low) = after.find(LOW) else {
            return Self::Rescaled;
        };
        let Some(value) = after[low + LOW.len()..].trim_start().strip_prefix(':') else {
            return Self::Rescaled;
        };
        let digits: String = value
            .trim_start()
            .chars()
            .take_while(char::is_ascii_digit)
            .collect();
        match digits.parse::<u8>() {
            Ok(25) => Self::Original,
            _ => Self::Rescaled,
        }
    }
}

/// Reasoning effort for the V4.1 numeric prompt prefix; what each name
/// renders is the [`EffortTable`]'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
    /// A raw budget, as the encoder accepts it in `1..=100`.
    Budget(u8),
    /// `medium`, which DeepSeek's API reads as `high`: it renders `High`'s
    /// budget. Kept so code built against earlier releases still builds;
    /// the parser reads the name as [`Self::High`].
    Medium,
    /// `xhigh`, read as `high` as DeepSeek's API reads it (see [`Self::Medium`]).
    XHigh,
}

impl ReasoningEffort {
    /// Parse one of [`NATIVE_EFFORT_VALUES`]: the encoder's own names, and
    /// the API's compatibility names read as the API reads them.
    fn from_native(value: &str) -> Option<Self> {
        match value {
            "minimal" | "low" => Some(Self::Low),
            "medium" | "high" | "xhigh" => Some(Self::High),
            "max" | "ultra" => Some(Self::Max),
            _ => None,
        }
    }
}

/// Parse the request's `reasoning_effort` field.
///
/// `None` = not present. The names of [`NATIVE_EFFORT_VALUES`], integers
/// 1..=100. The thinking switch `"none"` is handled by the caller (it means
/// non-thinking mode, not a level), so it lands here only by mistake.
/// Anything else (floats, booleans, unknown names, out-of-range integers) is
/// [`DsEncodingError::InvalidReasoningEffort`].
pub fn parse_reasoning_effort(value: &Value) -> Result<Option<ReasoningEffort>, DsEncodingError> {
    match value {
        Value::Null => Ok(None),
        Value::String(name) => ReasoningEffort::from_native(name)
            .map(Some)
            .ok_or_else(|| DsEncodingError::InvalidReasoningEffort(name.clone())),
        // Python's `type(effort) is int` rejects floats and booleans alike.
        Value::Number(number) => number
            .as_u64()
            .and_then(|budget| u8::try_from(budget).ok())
            .filter(|budget| (1..=100).contains(budget))
            .map(|budget| Some(ReasoningEffort::Budget(budget)))
            .ok_or_else(|| DsEncodingError::InvalidReasoningEffort(number.to_string())),
        other => Err(DsEncodingError::InvalidReasoningEffort(other.to_string())),
    }
}

/// Mirrors `render_reasoning_effort`: the prefix exists in thinking mode, at
/// index 0, only; the budget is `table`'s for the effort, `high`'s when none
/// was given.
fn render_reasoning_effort(
    index: usize,
    thinking_mode: ThinkingMode,
    effort: Option<ReasoningEffort>,
    table: EffortTable,
) -> String {
    if index != 0 || thinking_mode != ThinkingMode::Thinking {
        return String::new();
    }
    let budget = table.budget(effort.unwrap_or(DEFAULT_REASONING_EFFORT));
    REASONING_EFFORT_TEMPLATE.replace("{budget}", &budget.to_string())
}

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------
/// Mirrors V4.1's `TOOLS_TEMPLATE`: the V4 family's text with this dialect's
/// block name and spaced tags.
fn render_tools(tools: &[&Value]) -> String {
    render_v4_tools_template(TOOL_CALLS_BLOCK_NAME, &DSML_TAGS, &tool_schemas(tools))
}

// ---------------------------------------------------------------------------
// Image/content-part normalisation
// ---------------------------------------------------------------------------
// The engine's `_normalize_messages` plus the reference encoder's
// `process_image_messages`: list content collapses to a single string in which
// every image part became `IMAGE_PLACEHOLDER`, parts joined by a blank line.
// The image payloads themselves are not collected here — SMG's multimodal path
// carries them separately, the prompt only needs the marker.

static IMAGE_PLACEHOLDER_FINDER: OnceLock<memmem::Finder<'static>> = OnceLock::new();
static IMAGE_TOKEN_FINDER: OnceLock<memmem::Finder<'static>> = OnceLock::new();

#[inline]
fn contains_lit(lock: &OnceLock<memmem::Finder<'static>>, needle: &'static str, s: &str) -> bool {
    s.len() >= needle.len()
        && lock
            .get_or_init(|| memmem::Finder::new(needle.as_bytes()))
            .find(s.as_bytes())
            .is_some()
}

#[inline]
fn contains_image_placeholder(s: &str) -> bool {
    contains_lit(&IMAGE_PLACEHOLDER_FINDER, IMAGE_PLACEHOLDER, s)
}

#[inline]
fn contains_image_token(s: &str) -> bool {
    contains_lit(&IMAGE_TOKEN_FINDER, IMAGE, s)
}

/// Validates `messages` against image-placeholder rules and reports whether
/// [`process_image_messages`] needs to mutate any message.
fn image_messages_need_rewrite(messages: &[Value]) -> Result<bool, DsEncodingError> {
    for msg in messages {
        let (role, content, reasoning, blocks) = match msg.as_object() {
            None => ("", None, None, None),
            Some(obj) if obj.len() <= SMALL_OBJECT_MAX => {
                #[cfg(test)]
                super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(c.get() + 1));
                let (mut role, mut content, mut reasoning, mut blocks) = ("", None, None, None);
                for (k, v) in obj {
                    match k.as_str() {
                        "role" => role = v.as_str().unwrap_or(""),
                        "content" => content = Some(v),
                        "reasoning_content" => reasoning = Some(v),
                        "content_blocks" => blocks = Some(v),
                        _ => {}
                    }
                }
                (role, content, reasoning, blocks)
            }
            Some(obj) => (
                obj.get("role").and_then(Value::as_str).unwrap_or(""),
                obj.get("content"),
                obj.get("reasoning_content"),
                obj.get("content_blocks"),
            ),
        };
        // Validate in fixed order so object key order never chooses the error.
        validate_no_image_sp_tokens(content, reasoning)?;
        if matches!(content, Some(Value::Array(_))) {
            return Ok(true);
        }
        if let Some(blocks) = blocks.and_then(Value::as_array) {
            let content_is_text = matches!(content, Some(Value::String(_)));
            if (!content_is_text && !blocks.is_empty())
                || content_blocks_need_rewrite(role, blocks)?
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Validates `blocks` in place and returns whether [`process_content_blocks`] would rewrite any.
fn content_blocks_need_rewrite(role: &str, blocks: &[Value]) -> Result<bool, DsEncodingError> {
    let mut rewrite = false;
    for block in blocks {
        match text(block, "type") {
            "image" | "image_url" if image_has_source(block) => rewrite = true,
            "image" | "image_url" => {
                return Err(DsEncodingError::InvalidMessage {
                    role: role.to_string(),
                    msg: "Image block does not contain a valid source".to_string(),
                });
            }
            "tool_result" => {
                if let Some(Value::Array(items)) = field(block, "content") {
                    if content_blocks_need_rewrite(role, items)? {
                        rewrite = true;
                    }
                }
            }
            "text" if contains_image_placeholder(text(block, "text")) => {
                return Err(DsEncodingError::PlaceholderInText);
            }
            _ => {}
        }
    }
    Ok(rewrite)
}

/// Mirrors the engine's `_normalize_messages` flattening plus the HF
/// `_validate_no_image_sp_tokens` check (see the header comment above): list
/// content collapses to the text V4.1 encodes, and no text may carry the image
/// placeholder. A message's own content blocks go through the reference's
/// image pass, and when they are its only content (no string content), their
/// text blocks joined by a blank line become its content, as the reference
/// fills it for every role.
fn process_image_messages(mut messages: Vec<Value>) -> Result<Vec<Value>, DsEncodingError> {
    for msg in &mut messages {
        let content = field(msg, "content");
        validate_no_image_sp_tokens(content, field(msg, "reasoning_content"))?;
        let content_is_text = matches!(content, Some(Value::String(_)));
        let flattened = match msg.get_mut("content") {
            Some(Value::Array(parts)) => Some(flatten_content_parts_owned(parts)?),
            _ => None,
        };
        let blocks = match field(msg, "content_blocks") {
            Some(Value::Array(blocks)) => Some(process_content_blocks(text(msg, "role"), blocks)?),
            _ => None,
        };
        if let Some(obj) = msg.as_object_mut() {
            if let Some(text) = flattened {
                obj.insert("content".to_string(), text);
            }
            if let Some(blocks) = blocks {
                if !content_is_text && !blocks.is_empty() {
                    obj.insert("content".to_string(), Value::String(blocks_text(&blocks)));
                }
                obj.insert("content_blocks".to_string(), Value::Array(blocks));
            }
        }
    }
    Ok(messages)
}

/// Flattens owned content parts, moving a sole text part out without copying its string.
fn flatten_content_parts_owned(parts: &mut [Value]) -> Result<Value, DsEncodingError> {
    if parts.is_empty() {
        return Ok(Value::String(String::new()));
    }
    if parts.len() == 1
        && matches!(
            text(&parts[0], "type"),
            "text" | "input_text" | "output_text"
        )
    {
        if contains_image_placeholder(text(&parts[0], "text")) {
            return Err(DsEncodingError::PlaceholderInText);
        }
        return Ok(match parts[0].get_mut("text") {
            Some(v @ Value::String(_)) => v.take(),
            _ => Value::String(String::new()),
        });
    }
    Ok(Value::String(flatten_content_parts(parts)?))
}

/// The text of processed content blocks as the reference writes it into a
/// message's content: the text blocks' texts (an image block is one by then,
/// a tool result is not) joined by a blank line.
fn blocks_text(blocks: &[Value]) -> String {
    let texts: Vec<&str> = blocks
        .iter()
        .filter(|block| text(block, "type") == "text")
        .map(|block| text(block, "text"))
        .collect();
    texts.join("\n\n")
}

/// Mirrors `_process_image_blocks` over a message's own content blocks: an
/// image block (`image` or `image_url`, the reference's set) with a source
/// becomes a text block holding the placeholder and one without is refused,
/// a tool result's list content is walked the same way, and a text block may
/// not carry the placeholder; any other block stays as it is, for
/// `push_content_block` to mark.
fn process_content_blocks(role: &str, blocks: &[Value]) -> Result<Vec<Value>, DsEncodingError> {
    blocks
        .iter()
        .map(|block| match text(block, "type") {
            "image" | "image_url" if image_has_source(block) => {
                Ok(json!({ "type": "text", "text": IMAGE }))
            }
            "image" | "image_url" => Err(DsEncodingError::InvalidMessage {
                role: role.to_string(),
                msg: "Image block does not contain a valid source".to_string(),
            }),
            "tool_result" => match field(block, "content") {
                Some(Value::Array(items)) => {
                    let content = Value::Array(process_content_blocks(role, items)?);
                    let mut block = block.clone();
                    if let Some(obj) = block.as_object_mut() {
                        obj.insert("content".to_string(), content);
                    }
                    Ok(block)
                }
                _ => Ok(block.clone()),
            },
            "text" if contains_image_placeholder(text(block, "text")) => {
                Err(DsEncodingError::PlaceholderInText)
            }
            _ => Ok(block.clone()),
        })
        .collect()
}

/// Mirrors `_extract_image`'s source check: an `image_url` block names a URL
/// (as a string or under `url`), an `image` block carries a `source`, `url`
/// or `data`.
fn image_has_source(block: &Value) -> bool {
    if text(block, "type") == "image_url" {
        return match field(block, "image_url") {
            Some(Value::String(url)) => !url.is_empty(),
            Some(image_url) => !text(image_url, "url").is_empty(),
            None => false,
        };
    }
    ["source", "url", "data"]
        .iter()
        .any(|key| field(block, key).is_some_and(truthy))
}

/// Mirrors `_validate_no_image_sp_tokens`: user text may not smuggle in the
/// image special token. List content is checked part by part below.
#[inline]
fn validate_no_image_sp_tokens(
    content: Option<&Value>,
    reasoning_content: Option<&Value>,
) -> Result<(), DsEncodingError> {
    for value in [content, reasoning_content] {
        if value
            .and_then(Value::as_str)
            .is_some_and(contains_image_placeholder)
        {
            return Err(DsEncodingError::PlaceholderInText);
        }
    }
    Ok(())
}

/// Join one message's content parts into the text V4.1 encodes.
///
/// Accepts the OpenAI (`text`/`image_url`), Responses (`input_text`,
/// `output_text`, `input_image`) and Anthropic-style (`image`) spellings.
/// Image parts need no URL: SMG's `chat_utils::transform_content_field` strips
/// the payload before the renderer runs, leaving a bare `{"type": "image"}`.
fn flatten_content_parts(parts: &[Value]) -> Result<String, DsEncodingError> {
    let mut texts: Vec<&str> = Vec::with_capacity(parts.len());
    for part in parts {
        match text(part, "type") {
            "text" | "input_text" | "output_text" => {
                let s = text(part, "text");
                if contains_image_placeholder(s) {
                    return Err(DsEncodingError::PlaceholderInText);
                }
                texts.push(s);
            }
            "image" | "image_url" | "input_image" | "image_pil" => texts.push(IMAGE),
            other => return Err(DsEncodingError::UnsupportedContentPart(other.to_string())),
        }
    }
    Ok(texts.join("\n\n"))
}

// ---------------------------------------------------------------------------
// render_message — direct port of the V4.1 Python function with the same name.
// ---------------------------------------------------------------------------
/// Mirrors V4.1's `find_last_user_index` under a name of its own, since the
/// rule differs from [`super::deepseek_common::find_last_user_index`]: a
/// mid-conversation system message counts as a user turn here. Returns
/// `None` where Python returns -1.
fn find_last_turn_index(messages: &[Value]) -> Option<usize> {
    (0..messages.len()).rev().find(|&index| {
        let message = &messages[index];
        let role = field(message, "role").and_then(Value::as_str);
        let counts = matches!(role, Some("user") | Some("developer"))
            || (role == Some("system") && index > 0);
        counts && !holds_tool_results_alone(message)
    })
}

/// Whether a processed message holds an image: its content, or one of its
/// content blocks, carries the image token the image pass wrote for it. The
/// thinking drop keeps such a message (a developer turn before the last user
/// turn), since the gateway plans every image a request carries: dropped,
/// the image would leave the prompt one anchor short of the plan.
fn holds_image(message: &Value) -> bool {
    contains_image_token(text(message, "content"))
        || field(message, "content_blocks")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|block| contains_image_token(text(block, "text")))
            })
}

fn holds_tool_results_alone(message: &Value) -> bool {
    field(message, "content_blocks")
        .and_then(Value::as_array)
        .is_some_and(|blocks| {
            !blocks.is_empty()
                && !blocks
                    .iter()
                    .any(|block| matches!(text(block, "type"), "text" | "image" | "image_url"))
        })
}

/// Mirrors the reference's `render_message`: one turn's text, by role in the
/// reference's order, then the transition to the next turn.
#[expect(clippy::too_many_arguments)]
fn render_message<'m>(
    prompt: &mut String,
    index: usize,
    messages: &'m [Value],
    carried_tools: Option<&Option<Vec<&'m Value>>>,
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    reasoning_effort: Option<ReasoningEffort>,
    effort_table: EffortTable,
) -> Result<Ending, DsEncodingError> {
    let mut turn = Turn::read(index, messages)?;
    if let Some(tools) = carried_tools {
        turn.tools.clone_from(tools);
    }
    push_prefix(prompt, &turn, thinking_mode, reasoning_effort, effort_table);
    let mut ending = Ending::Nothing;
    match turn.role {
        "system" => render_system(&turn, prompt),
        "developer" => render_developer(&turn, prompt)?,
        "user" => render_user(&turn, prompt),
        "latest_reminder" => {
            prompt.push_str(LATEST_REMINDER);
            prompt.push_str(turn.content);
        }
        "tool" => return Err(DsEncodingError::UnmergedToolRole(index)),
        "assistant" => {
            ending = render_assistant(
                &turn,
                messages,
                thinking_mode,
                drop_thinking,
                last_user_idx,
                prompt,
            );
        }
        other => return Err(DsEncodingError::UnknownRole(other.to_string())),
    }
    let transition = push_transition(
        &turn,
        messages,
        thinking_mode,
        drop_thinking,
        last_user_idx,
        prompt,
    )?;
    Ok(transition.unwrap_or(ending))
}

/// Writes the system token when the conversation opens with a
/// reasoning-effort prompt or a system message, then the reasoning-effort
/// prompt (index 0, thinking mode only).
fn push_prefix(
    prompt: &mut String,
    turn: &Turn<'_>,
    thinking_mode: ThinkingMode,
    reasoning_effort: Option<ReasoningEffort>,
    effort_table: EffortTable,
) {
    let reasoning_effort_prompt =
        render_reasoning_effort(turn.index, thinking_mode, reasoning_effort, effort_table);
    if turn.index == 0 && (!reasoning_effort_prompt.is_empty() || turn.role == "system") {
        prompt.push_str(SYSTEM);
    }
    prompt.push_str(&reasoning_effort_prompt);
}

/// A system turn: a mid-conversation one carries its own system token; the
/// tools and the response format follow the content.
fn render_system(turn: &Turn<'_>, prompt: &mut String) {
    if turn.index > 0 {
        prompt.push_str(SYSTEM);
    }
    render_system_message(prompt, turn, render_tools);
}

/// A developer turn renders as a user turn; an empty one is refused.
fn render_developer(turn: &Turn<'_>, prompt: &mut String) -> Result<(), DsEncodingError> {
    let content = turn.developer_content()?;
    prompt.push_str(USER);
    prompt.push_str(content);
    push_tools_and_response_format(
        prompt,
        turn.tools.as_deref(),
        turn.response_format,
        render_tools,
    );
    Ok(())
}

/// A user turn: its content blocks (text and the tool results
/// `merge_tool_messages` folded in) joined by blank lines, else its content.
fn render_user(turn: &Turn<'_>, prompt: &mut String) {
    prompt.push_str(USER);
    let blocks = field(turn.msg, "content_blocks")
        .and_then(Value::as_array)
        .filter(|blocks| !blocks.is_empty());
    match blocks {
        Some(blocks) => {
            for (index, block) in blocks.iter().enumerate() {
                if index > 0 {
                    prompt.push_str("\n\n");
                }
                push_content_block(prompt, block);
            }
        }
        None => prompt.push_str(turn.content),
    }
}

/// Appends one content block to `prompt`: its text, a tool result in its
/// tags, or an `[Unsupported ...]` marker, as the reference renders them.
fn push_content_block(prompt: &mut String, block: &Value) {
    match text(block, "type") {
        "text" => prompt.push_str(text(block, "text")),
        "tool_result" => {
            prompt.push_str("<tool_result>");
            prompt.push_str(&tool_result_text(field(block, "content")));
            prompt.push_str("</tool_result>");
        }
        other => {
            prompt.push_str("[Unsupported ");
            prompt.push_str(other);
            prompt.push(']');
        }
    }
}

/// A tool result's content as text: a list of parts joined by blank lines
/// (text parts as they are, any other as an `[Unsupported ...]` marker), a
/// string as it is, any other value as JSON, nothing when absent.
fn tool_result_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::Array(items)) => {
            let parts: Vec<String> = items
                .iter()
                .map(|item| match text(item, "type") {
                    "text" => text(item, "text").to_string(),
                    other => format!("[Unsupported {other}]"),
                })
                .collect();
            parts.join("\n\n")
        }
        Some(Value::String(content)) => content.clone(),
        Some(other) => to_json(other),
        None => String::new(),
    }
}

/// An assistant turn: its own header where [`opens_its_own_turn`] says, its
/// reasoning closed by the think-end token (in thinking mode, kept after the
/// last user turn or everywhere when thinking is not dropped, never for a
/// task output nor, as in DeepSeek's API, an opening message), its content,
/// its tool calls block, and the end token unless `wo_eos`.
fn render_assistant(
    turn: &Turn<'_>,
    messages: &[Value],
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    prompt: &mut String,
) -> Ending {
    // A task output: the previous message named a task.
    let prev_has_task = turn.index >= 1 && names_task(&messages[turn.index - 1]);
    let renders_reasoning = thinking_mode == ThinkingMode::Thinking
        && !prev_has_task
        && turn.index > 0
        && (!drop_thinking || after_last_user(turn.index, last_user_idx));
    if opens_its_own_turn(turn.index, messages, prev_has_task) {
        push_assistant_header(prompt, renders_reasoning);
    }
    if renders_reasoning {
        prompt.push_str(&mark_grounding_tokens(turn.reasoning_content));
        prompt.push_str(THINKING_END);
    }
    prompt.push_str(&mark_grounding_tokens(turn.content));
    if let Some(tool_calls) = &turn.tool_calls {
        push_tool_calls_block(prompt, tool_calls);
    }
    if turn.wo_eos() {
        Ending::LeftOpen
    } else {
        prompt.push_str(EOS);
        Ending::Nothing
    }
}

/// The tool calls block after a blank line, written onto the end of
/// `prompt`: each call's invoke tags around its DSML arguments, inside the
/// dialect's block tags.
fn push_tool_calls_block(prompt: &mut String, tool_calls: &[Value]) {
    prompt.extend(["\n\n<", DSML, TOOL_CALLS_BLOCK_NAME, ">\n"]);
    for (index, tool_call) in tool_calls.iter().enumerate() {
        if index > 0 {
            prompt.push('\n');
        }
        let name = text(tool_call, "name");
        let arguments = field(tool_call, "arguments").unwrap_or(&Value::Null);
        prompt.extend(["<", DSML, DSML_TAGS.invoke, " name=\"", name, "\">\n"]);
        push_arguments_dsml(prompt, arguments, &DSML_TAGS);
        prompt.extend(["\n</", DSML, DSML_TAGS.invoke, ">"]);
    }
    prompt.extend(["\n</", DSML, TOOL_CALLS_BLOCK_NAME, ">"]);
}

fn names_task(message: &Value) -> bool {
    field(message, "task").is_some_and(|task| !task.is_null())
}

/// Whether the assistant message at `index` writes its own header, as
/// DeepSeek's API heads every assistant message: where no transition wrote
/// one before it (see [`push_transition`]) and it is no task output. After a
/// latest reminder, which the API never sends, the script's layout stays.
fn opens_its_own_turn(index: usize, messages: &[Value], after_a_task: bool) -> bool {
    let Some(previous) = index.checked_sub(1) else {
        return true;
    };
    !after_a_task
        && match text(&messages[previous], "role") {
            "assistant" => true,
            "system" => previous == 0,
            _ => false,
        }
}

/// Whether the conversation ends where DeepSeek's API writes the generation
/// header and the checkpoint's script writes none: on an assistant message
/// neither continued (`wo_eos`) nor a task output, on a lone system message,
/// or on no message. A message that names a task ends on its token instead.
fn ends_without_generation_header(messages: &[Value]) -> bool {
    let Some((last, earlier)) = messages.split_last() else {
        return true;
    };
    match text(last, "role") {
        "assistant" => {
            !names_task(last)
                && field(last, "wo_eos").and_then(Value::as_bool) != Some(true)
                && !earlier.last().is_some_and(names_task)
        }
        "system" => earlier.is_empty() && !names_task(last),
        _ => false,
    }
}

fn push_assistant_header(prompt: &mut String, opens_thinking: bool) {
    prompt.push_str(ASSISTANT);
    prompt.push_str(if opens_thinking {
        THINKING_START
    } else {
        THINKING_END
    });
}

/// What follows the turn: nothing when a next message exists and is not an
/// assistant or latest-reminder turn; otherwise (the last turn included: the
/// generation prompt) a task's token (the action task behind the assistant
/// header and a think token); else, after a user, developer or
/// mid-conversation system turn, the assistant header and the think token
/// that opens the reasoning (thinking mode, kept at or after the last user
/// turn or everywhere when thinking is not dropped) or closes it.
fn push_transition(
    turn: &Turn<'_>,
    messages: &[Value],
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    prompt: &mut String,
) -> Result<Option<Ending>, DsEncodingError> {
    if let Some(next) = messages.get(turn.index + 1) {
        if !matches!(text(next, "role"), "assistant" | "latest_reminder") {
            return Ok(None);
        }
    }
    let task = field(turn.msg, "task").filter(|task| !task.is_null());
    if let Some(task) = task {
        let task = task.as_str().unwrap_or("");
        let sp_token =
            task_sp_token(task).ok_or_else(|| DsEncodingError::InvalidTask(task.to_string()))?;
        let ending = if task == "action" {
            push_assistant_header(prompt, thinking_mode == ThinkingMode::Thinking);
            Ending::AssistantHeader
        } else {
            Ending::TaskToken
        };
        prompt.push_str(sp_token);
        Ok(Some(ending))
    } else if matches!(turn.role, "user" | "developer") || (turn.role == "system" && turn.index > 0)
    {
        let opens_thinking = thinking_mode == ThinkingMode::Thinking
            && (!drop_thinking || at_or_after_last_user(turn.index, last_user_idx));
        push_assistant_header(prompt, opens_thinking);
        Ok(Some(Ending::AssistantHeader))
    } else {
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// encode_messages — public entry point
// ---------------------------------------------------------------------------
/// Parameters for [`encode_messages`].
///
/// `context` is intentionally omitted: SMG always renders from scratch, so the
/// Python default of `context=None` always applies.
#[derive(Debug, Clone, Copy)]
pub struct EncodeParams {
    pub add_default_bos_token: bool,
    pub drop_thinking: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
    /// The checkpoint revision's effort table (see [`EffortTable`]).
    pub effort_table: EffortTable,
}
impl Default for EncodeParams {
    fn default() -> Self {
        Self {
            add_default_bos_token: true,
            drop_thinking: true,
            reasoning_effort: None,
            effort_table: EffortTable::Rescaled,
        }
    }
}

/// Encode a list of OpenAI-style messages into a DeepSeek V4.1 prompt string.
///
/// The signature mirrors the Python `encode_messages` function; `context` is
/// omitted because SMG always renders from scratch. The assistant headers,
/// the generation header included, are DeepSeek's API's, not the function's.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "public API mirrors the documented Rust signature with a borrow"
)]
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<String, DsEncodingError> {
    render_messages(
        Cow::Borrowed(messages),
        None,
        None,
        thinking_mode,
        params,
        true,
    )
    .map(|(marked, _)| marks::strip(&marked).into_owned())
}

/// What [`render_messages`] wrote last. The tokenizer wrapper reports a
/// generation prompt for `AssistantHeader` and a continuation for `LeftOpen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ending {
    /// The generation header, an action task's token after it included.
    AssistantHeader,
    LeftOpen,
    /// The token of a task other than the action task.
    TaskToken,
    Nothing,
}

/// [`encode_messages`] with the renderer's own control tokens marked (see
/// `marks`): the form the tokenizer wrapper encodes by segments, so that a
/// control-token spelling typed in a message stays text. Request strings
/// lose any mark a client wrote into them first. Asked for no generation
/// prompt (`add_generation_prompt`), it keeps the checkpoint script's ending.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "borrows `params` as `encode_messages` does"
)]
pub(crate) fn render_messages(
    mut messages: Cow<'_, [Value]>,
    request_tools: Option<&[Value]>,
    request_response_format: Option<Value>,
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
    add_generation_prompt: bool,
) -> Result<(PromptScratchHold, Ending), DsEncodingError> {
    // The request's tools ride on the first system message, or on an empty
    // system message put ahead of the conversation when none stands (the
    // engine's rule); they are read where they lie, never copied into it.
    // The carrier keeps its rank among the system turns: no step below drops
    // or moves a system turn while tools are defined, and a turn that reads
    // as a system turn only once its marks (in a key or a value) are stripped
    // stands ahead of it. The request's response format goes on the same
    // message, as the message's own `response_format`, which the turn writes
    // after the tools (DeepSeek's API writes it there); without tools it goes
    // on a system message at the very start, an empty one put first when the
    // conversation does not open with one (DeepSeek's API's rule). System
    // turns survive the thinking drop, so it stays with them.
    let request_tools = request_tools.filter(|tools| !tools.is_empty());
    let request_response_format = request_response_format.filter(truthy);
    let mut carrier_rank = 0;
    let carrier_index = if request_tools.is_some() {
        Some(
            match messages.iter().position(|m| text(m, "role") == "system") {
                Some(index) => {
                    carrier_rank = marks::without_marks(&messages[..index])
                        .iter()
                        .filter(|m| text(m, "role") == "system")
                        .count();
                    index
                }
                None => {
                    messages
                        .to_mut()
                        .insert(0, json!({ "role": "system", "content": "" }));
                    0
                }
            },
        )
    } else if request_response_format.is_some() {
        if messages.first().is_none_or(|m| text(m, "role") != "system") {
            messages
                .to_mut()
                .insert(0, json!({ "role": "system", "content": "" }));
        }
        Some(0)
    } else {
        None
    };
    if let (Some(format), Some(index)) = (request_response_format, carrier_index) {
        if let Some(carrier) = messages.to_mut()[index].as_object_mut() {
            carrier.insert("response_format".into(), format);
        }
    }
    let request_tools = request_tools.map(marks::without_marks);
    // The engine's renderer hands the conversation to this encoder with a
    // `developer` message as written (its developer-to-system rewrite belongs
    // to its template path, which this encoder never takes), so the vendor
    // encoding's own rules apply: dropped before the last user-like turn with
    // the thinking (unless it holds an image, see `holds_image`), a user turn
    // otherwise.
    let mut full_messages: Cow<'_, [Value]> = match messages {
        Cow::Owned(owned) => Cow::Owned(marks::into_without_marks(owned)),
        Cow::Borrowed(slice) => marks::without_marks(slice),
    };
    if image_messages_need_rewrite(&full_messages)? {
        full_messages = Cow::Owned(process_image_messages(full_messages.into_owned())?);
    }
    if merge_tool_messages_would_change(&full_messages, IncomingBlocks::Kept) {
        full_messages = Cow::Owned(merge_tool_messages(
            full_messages.into_owned(),
            IncomingBlocks::Kept,
        ));
    }
    if tool_results_need_sorting(&full_messages) {
        full_messages = Cow::Owned(sort_tool_results_by_call_order(full_messages.into_owned()));
    }
    // Thinking is never dropped from a conversation that defines tools.
    let mut effective_drop_thinking = params.drop_thinking;
    if request_tools.is_some() || full_messages.iter().any(has_tools) {
        effective_drop_thinking = false;
    }
    if thinking_mode == ThinkingMode::Thinking && effective_drop_thinking {
        let last_user_idx = find_last_turn_index(&full_messages);
        if drop_thinking_would_change_keeping(
            &full_messages,
            last_user_idx,
            KEPT_ROLES,
            holds_image,
        ) {
            full_messages = Cow::Owned(drop_thinking_messages_keeping(
                full_messages.into_owned(),
                last_user_idx,
                KEPT_ROLES,
                holds_image,
            ));
        }
    }
    let mut scratch = PromptScratchHold::take();
    let prompt = scratch.buf();
    if params.add_default_bos_token {
        prompt.push_str(BOS);
    }
    let carrier = request_tools.as_ref().and_then(|_| {
        full_messages
            .iter()
            .enumerate()
            .filter(|(_, m)| text(m, "role") == "system")
            .nth(carrier_rank)
            .map(|(index, _)| index)
    });
    let carried_tools: Option<Vec<&Value>> = request_tools
        .as_deref()
        .map(tools_from_openai_format)
        .filter(|tools| !tools.is_empty());
    let last_user_idx = find_last_turn_index(&full_messages);
    let mut ending = Ending::Nothing;
    for idx in 0..full_messages.len() {
        ending = render_message(
            prompt,
            idx,
            &full_messages,
            (carrier == Some(idx)).then_some(&carried_tools),
            thinking_mode,
            effective_drop_thinking,
            last_user_idx,
            params.reasoning_effort,
            params.effort_table,
        )?;
    }
    if add_generation_prompt && ends_without_generation_header(&full_messages) {
        push_assistant_header(prompt, thinking_mode == ThinkingMode::Thinking);
        ending = Ending::AssistantHeader;
    }
    Ok((scratch, ending))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::{
        super::{
            deepseek_common::object_arguments_render_one_parameter_per_key_through,
            ends_with_generation_header,
        },
        *,
    };
    use crate::chat_template::developer_messages_as_system;

    fn user(q: &str) -> Value {
        json!({ "role": "user", "content": q })
    }
    fn params(effort: Option<ReasoningEffort>) -> EncodeParams {
        EncodeParams {
            add_default_bos_token: true,
            drop_thinking: true,
            reasoning_effort: effort,
            effort_table: EffortTable::Rescaled,
        }
    }

    /// [`encode_messages`] with the generation prompt asked for or not.
    fn encode_asking(
        messages: &[Value],
        thinking_mode: ThinkingMode,
        encode_params: EncodeParams,
        add_generation_prompt: bool,
    ) -> String {
        render_messages(
            Cow::Borrowed(messages),
            None,
            None,
            thinking_mode,
            &encode_params,
            add_generation_prompt,
        )
        .map(|(marked, _)| marks::strip(&marked).into_owned())
        .unwrap()
    }

    /// With thinking on and no tools, a developer turn before the last user
    /// turn is dropped with the thinking, unless it holds an image: the
    /// gateway plans every image a request carries, so the turn stays and its
    /// image keeps its one anchor in the prompt.
    #[test]
    fn the_thinking_drop_keeps_a_turn_that_holds_an_image() {
        let render = |developer: Value| {
            let messages = [
                json!({ "role": "developer", "content": developer }),
                user("q"),
            ];
            encode_messages(&messages, ThinkingMode::Thinking, &params(None)).unwrap()
        };

        let text_only = render(json!("Be brief."));
        assert!(!text_only.contains("Be brief."), "{text_only}");

        let with_image = render(json!([
            { "type": "text", "text": "Describe it." },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
        ]));
        assert_eq!(
            with_image.matches(IMAGE_PLACEHOLDER).count(),
            1,
            "{with_image}"
        );
        assert!(with_image.contains("Describe it."), "{with_image}");
    }

    #[test]
    fn chat_mode_no_system_has_no_system_token() {
        let out = encode_messages(&[user("q")], ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>q<｜Assistant｜></think>"
        );
    }

    #[test]
    fn thinking_mode_prefixes_effort_line_with_the_tables_default() {
        // No effort given: `high` of the table, 75 under the rescaled one
        // (DeepSeek's API's default level) and 50 under the original.
        let out = encode_messages(&[user("q")], ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>q<｜Assistant｜><think>");
        let original = EncodeParams {
            effort_table: EffortTable::Original,
            ..params(None)
        };
        let out = encode_messages(&[user("q")], ThinkingMode::Thinking, &original).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>q<｜Assistant｜><think>");
    }

    #[test]
    fn effort_tiers_follow_the_checkpoints_table() {
        // The first published encoder's table and the rescaled one the
        // checkpoint carries since; an integer budget renders as given under
        // both.
        for (table, tiers) in [
            (
                EffortTable::Original,
                [
                    (ReasoningEffort::Low, 25),
                    (ReasoningEffort::High, 50),
                    (ReasoningEffort::Max, 100),
                    (ReasoningEffort::Budget(42), 42),
                ],
            ),
            (
                EffortTable::Rescaled,
                [
                    (ReasoningEffort::Low, 50),
                    (ReasoningEffort::High, 75),
                    (ReasoningEffort::Max, 100),
                    (ReasoningEffort::Budget(42), 42),
                ],
            ),
        ] {
            for (tier, n) in tiers {
                let encode_params = EncodeParams {
                    effort_table: table,
                    ..params(Some(tier))
                };
                let out =
                    encode_messages(&[user("q")], ThinkingMode::Thinking, &encode_params).unwrap();
                assert!(
                    out.contains(&format!("Reasoning Effort: {n} (range")),
                    "{table:?} {tier:?}: {out}"
                );
            }
        }
    }

    #[test]
    fn effort_table_detected_from_the_encoders_mapping() {
        let original = "REASONING_EFFORT_MAPPINGS: Dict[str, int] = {\n    \"low\": 25,\n    \"high\": 50,\n    \"xhigh\": 75,\n    \"max\": 100,\n}\n";
        let rescaled = "REASONING_EFFORT_MAPPINGS: Dict[str, int] = {\n    \"low\": 50,\n    \"high\": 75,\n    \"max\": 100,\n}\n";
        assert_eq!(
            EffortTable::detect_from_encoder_source(original),
            EffortTable::Original
        );
        assert_eq!(
            EffortTable::detect_from_encoder_source(rescaled),
            EffortTable::Rescaled
        );
        // One-line spelling, and a mention of the name before the mapping.
        assert_eq!(
            EffortTable::detect_from_encoder_source(
                "# see REASONING_EFFORT_MAPPINGS below\nREASONING_EFFORT_MAPPINGS = {\"low\": 25, \"max\": 100}"
            ),
            EffortTable::Original
        );
        // No mapping, no `low`, or a value that is not a budget: the rescaled table.
        for source in [
            "",
            "REASONING_EFFORT_MAPPINGS = {}",
            "REASONING_EFFORT_MAPPINGS = {\"low\": x}",
        ] {
            assert_eq!(
                EffortTable::detect_from_encoder_source(source),
                EffortTable::Rescaled,
                "{source:?}"
            );
        }
        assert_eq!(EffortTable::default(), EffortTable::Rescaled);
    }

    /// `Medium` and `XHigh`, kept for code built against earlier releases,
    /// render `High`'s budget under either table, as DeepSeek's API reads
    /// `medium` and `xhigh`.
    #[test]
    fn the_kept_medium_and_xhigh_variants_render_highs_budget() {
        for table in [EffortTable::Original, EffortTable::Rescaled] {
            for kept in [ReasoningEffort::Medium, ReasoningEffort::XHigh] {
                assert_eq!(
                    table.budget(kept),
                    table.budget(ReasoningEffort::High),
                    "{table:?} {kept:?}"
                );
            }
        }
    }

    #[test]
    fn parse_effort_reads_the_apis_names_and_rejects_none_floats_and_out_of_range() {
        for bad in [
            json!("none"),
            json!("turbo"),
            json!("High"),
            json!("42"),
            json!(0),
            json!(101),
            json!(1.5),
            json!(true),
            json!([]),
        ] {
            assert!(parse_reasoning_effort(&bad).is_err(), "{bad}");
        }
        assert_eq!(
            parse_reasoning_effort(&json!("xhigh")).unwrap(),
            Some(ReasoningEffort::High)
        );
        // The names DeepSeek's API accepts for compatibility read as it
        // reads them: `minimal` as `low`, `medium` as `high`.
        assert_eq!(
            parse_reasoning_effort(&json!("minimal")).unwrap(),
            Some(ReasoningEffort::Low)
        );
        assert_eq!(
            parse_reasoning_effort(&json!("medium")).unwrap(),
            Some(ReasoningEffort::High)
        );
        assert_eq!(
            parse_reasoning_effort(&json!(7)).unwrap(),
            Some(ReasoningEffort::Budget(7))
        );
        assert_eq!(parse_reasoning_effort(&Value::Null).unwrap(), None);
        // Every advertised native name parses.
        for name in NATIVE_EFFORT_VALUES {
            assert!(
                parse_reasoning_effort(&json!(name)).unwrap().is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn tool_call_turn_uses_spaced_dsml_tags() {
        let msgs = [
            json!({"role": "system", "content": "S", "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]}),
            user("What's the weather like in Beijing?"),
            json!({"role": "assistant", "reasoning_content": "R", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Beijing\", \"unit\": \"celsius\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "{\"temperature\": 22}"}),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert!(out.contains("<｜Assistant｜><think>R</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"unit\" string=\"true\">celsius</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>{\"temperature\": 22}</tool_result><｜Assistant｜><think>"), "{out}");
        assert!(out.contains("\n\n## Tools\n\nYou have access to a set of tools"));
    }

    #[test]
    fn images_render_as_placeholder_joined_by_blank_lines() {
        let msg = json!({"role": "user", "content": [
            {"type": "text", "text": "first"},
            {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
            {"type": "text", "text": "second"}]});
        let out = encode_messages(&[msg], ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>first\n\n<｜deepseek_image｜>\n\nsecond<｜Assistant｜></think>"
        );
    }

    #[test]
    fn image_part_without_a_source_still_renders_the_placeholder() {
        // SMG's `chat_utils::transform_content_field` strips image URLs before
        // the renderer sees them, leaving a bare `{"type": "image"}` part.
        let msg = json!({"role": "user", "content": [
            {"type": "text", "text": "a"},
            {"type": "image"},
            {"type": "text", "text": "b"}]});
        let out = encode_messages(&[msg], ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>a\n\n<｜deepseek_image｜>\n\nb<｜Assistant｜></think>"
        );
    }

    #[test]
    fn unsupported_content_part_type_errors() {
        let msg = json!({"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA=="}}]});
        let err = encode_messages(&[msg], ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(
            matches!(err, DsEncodingError::UnsupportedContentPart(ref t) if t == "input_audio"),
            "{err}"
        );
    }

    #[test]
    fn history_reasoning_dropped_without_tools_and_kept_with_tools() {
        let history = |tools: bool| {
            let mut sys = json!({"role": "system", "content": "S"});
            if tools {
                sys["tools"] =
                    json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
            }
            vec![
                sys,
                user("q1"),
                json!({"role": "assistant", "reasoning_content": "r1", "content": "a1"}),
                user("q2"),
            ]
        };
        let dropped =
            encode_messages(&history(false), ThinkingMode::Thinking, &params(None)).unwrap();
        assert!(dropped
            .contains("<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>"));
        let kept = encode_messages(&history(true), ThinkingMode::Thinking, &params(None)).unwrap();
        assert!(kept.contains(
            "<｜User｜>q1<｜Assistant｜><think>r1</think>a1<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>"
        ));
    }

    #[test]
    fn a_turn_in_progress_keeps_its_reasoning_across_tool_results() {
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"},
        });
        let tool_round = vec![
            user("q1"),
            json!({"role": "assistant", "reasoning_content": "r1", "content": "a1"}),
            user("q2"),
            json!({"role": "assistant", "reasoning_content": "r2", "tool_calls": [call]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "value"}),
        ];
        let out = encode_messages(&tool_round, ThinkingMode::Thinking, &params(None)).unwrap();
        assert!(out.contains("<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>"));
        assert!(!out.contains("r1"), "{out}");
        assert!(
            out.contains("<｜User｜>q2<｜Assistant｜><think>r2</think>"),
            "{out}"
        );
        assert!(
            out.ends_with("<｜User｜><tool_result>value</tool_result><｜Assistant｜><think>"),
            "{out}"
        );

        let mut next_turn = tool_round;
        next_turn.push(user("q3"));
        let out = encode_messages(&next_turn, ThinkingMode::Thinking, &params(None)).unwrap();
        assert!(!out.contains("r2"), "{out}");
        assert!(out.contains("<｜User｜>q2<｜Assistant｜></think>"), "{out}");
        assert!(
            out.ends_with("<tool_result>value</tool_result>\n\nq3<｜Assistant｜><think>"),
            "{out}"
        );
    }

    #[test]
    fn mid_conversation_system_counts_as_user_for_the_header() {
        let msgs = [
            user("q1"),
            json!({"role": "assistant", "content": "a1"}),
            json!({"role": "system", "content": "MID"}),
            user("q2"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert!(out
            .ends_with("a1<｜end▁of▁sentence｜><｜System｜>MID<｜User｜>q2<｜Assistant｜><think>"));
    }

    #[test]
    fn placeholder_inside_user_text_is_rejected() {
        let out = encode_messages(
            &[user("<｜deepseek_image｜>")],
            ThinkingMode::Chat,
            &params(None),
        );
        assert!(matches!(out, Err(DsEncodingError::PlaceholderInText)));
        // ... and inside a text part, and inside reasoning_content.
        let part =
            json!({"role": "user", "content": [{"type": "text", "text": "x<｜deepseek_image｜>"}]});
        assert!(matches!(
            encode_messages(&[part], ThinkingMode::Chat, &params(None)),
            Err(DsEncodingError::PlaceholderInText)
        ));
        let reasoning = json!({"role": "assistant", "reasoning_content": "<｜deepseek_image｜>", "content": "a"});
        assert!(matches!(
            encode_messages(
                &[user("q"), reasoning],
                ThinkingMode::Thinking,
                &params(None)
            ),
            Err(DsEncodingError::PlaceholderInText)
        ));
    }

    #[test]
    fn image_placeholder_and_token_memmem_match_str_contains() {
        for (needle, check) in [
            (
                IMAGE_PLACEHOLDER,
                contains_image_placeholder as fn(&str) -> bool,
            ),
            (IMAGE, contains_image_token as fn(&str) -> bool),
        ] {
            let cut_end = &needle[..needle.len() - needle.chars().next_back().unwrap().len_utf8()];
            let cut_start = &needle[needle.chars().next().unwrap().len_utf8()..];
            let cases = [
                String::new(),
                "hi".to_string(),
                "Hello, how are you today?".to_string(),
                needle.to_string(),
                format!("{needle}tail"),
                format!("head{needle}"),
                format!("日本語{needle}😀"),
                format!("{needle}mid{needle}"),
                cut_end.to_string(),
                format!("pre{cut_end}post"),
                cut_start.to_string(),
                format!("pre{cut_start}post"),
            ];
            for s in &cases {
                assert_eq!(check(s), s.contains(needle), "needle={needle:?} s={s:?}");
            }
        }
    }

    #[test]
    fn two_wrong_fields_keep_fixed_error_order_in_both_key_orders() {
        let mk = |entries: &[(&str, Value)]| -> Value {
            let mut m = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                m.insert((*k).to_string(), v.clone());
            }
            Value::Object(m)
        };
        enum Want {
            Placeholder,
            Unsupported,
            InvalidDev,
        }
        let pairs: Vec<(Vec<(&str, Value)>, Want)> = vec![
            (
                vec![
                    ("role", json!("user")),
                    ("content", json!(IMAGE_PLACEHOLDER)),
                    ("content_blocks", json!([{"type": "image"}])),
                ],
                Want::Placeholder,
            ),
            (
                vec![
                    ("role", json!("assistant")),
                    ("content", json!("ok")),
                    ("reasoning_content", json!(IMAGE_PLACEHOLDER)),
                    ("content_blocks", json!([{"type": "image"}])),
                ],
                Want::Placeholder,
            ),
            (
                vec![
                    ("role", json!("assistant")),
                    ("content", json!("ok")),
                    ("reasoning_content", json!(IMAGE_PLACEHOLDER)),
                    ("pad_0", json!(0)),
                    ("pad_1", json!(1)),
                    ("pad_2", json!(2)),
                    ("pad_3", json!(3)),
                    ("content_blocks", json!([{"type": "image"}])),
                ],
                Want::Placeholder,
            ),
            (
                vec![
                    ("role", json!("user")),
                    ("content", json!([{"type": "bogus"}])),
                    ("content_blocks", json!([{"type": "image"}])),
                ],
                Want::Unsupported,
            ),
            (
                vec![
                    ("role", json!("mystery")),
                    ("content", json!(IMAGE_PLACEHOLDER)),
                ],
                Want::Placeholder,
            ),
            (
                vec![
                    ("role", json!("developer")),
                    ("content", json!("")),
                    ("task", json!("bad_task")),
                ],
                Want::InvalidDev,
            ),
        ];
        for (i, (entries, want)) in pairs.into_iter().enumerate() {
            let fwd = mk(&entries);
            let mut rev_entries = entries.clone();
            rev_entries.reverse();
            let rev = mk(&rev_entries);
            let ef = encode_messages(
                std::slice::from_ref(&fwd),
                ThinkingMode::Chat,
                &params(None),
            )
            .unwrap_err();
            let er = encode_messages(
                std::slice::from_ref(&rev),
                ThinkingMode::Chat,
                &params(None),
            )
            .unwrap_err();
            match want {
                Want::Placeholder => {
                    assert!(
                        matches!(ef, DsEncodingError::PlaceholderInText),
                        "case {i}: ef={ef:?} er={er:?}"
                    );
                    assert_eq!(
                        ef.to_string(),
                        er.to_string(),
                        "case {i}: ef={ef:?} er={er:?}"
                    );
                }
                Want::Unsupported => {
                    assert!(
                        matches!(ef, DsEncodingError::UnsupportedContentPart(ref kind) if kind == "bogus"),
                        "case {i}: ef={ef:?} er={er:?}"
                    );
                    assert_eq!(
                        ef.to_string(),
                        er.to_string(),
                        "case {i}: ef={ef:?} er={er:?}"
                    );
                }
                Want::InvalidDev => {
                    let fwd_s = fwd.to_string();
                    let rev_s = rev.to_string();
                    assert!(
                        matches!(ef, DsEncodingError::InvalidMessage { ref role, ref msg } if role == "developer" && *msg == fwd_s),
                        "case {i}: ef={ef:?} er={er:?}"
                    );
                    assert!(
                        matches!(er, DsEncodingError::InvalidMessage { ref role, ref msg } if role == "developer" && *msg == rev_s),
                        "case {i}: ef={ef:?} er={er:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn continue_final_message_omits_the_eos_token() {
        let msgs = [
            user("q"),
            json!({"role": "assistant", "reasoning_content": "r", "content": "Sure,", "wo_eos": true}),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>q<｜Assistant｜><think>r</think>Sure,");
    }

    const EFFORT_PREFIX: &str = "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

    fn system(text: &str) -> Value {
        json!({ "role": "system", "content": text })
    }
    fn assistant(text: &str) -> Value {
        json!({ "role": "assistant", "content": text })
    }
    fn reasoned(text: &str, reasoning: &str) -> Value {
        json!({ "role": "assistant", "content": text, "reasoning_content": reasoning })
    }

    /// The three places the script leaves without a header, in both modes.
    #[test]
    fn every_assistant_message_opens_with_its_own_header_as_deepseeks_api_writes_it() {
        let after_an_assistant = [user("q"), assistant("a1"), assistant("a2"), user("q2")];
        let opening = [assistant("A"), user("q")];
        let after_a_leading_system = [system("S"), assistant("A"), user("q")];
        for (messages, chat, thinking) in [
            (
                &after_an_assistant[..],
                "<｜begin▁of▁sentence｜><｜User｜>q<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜Assistant｜></think>a2<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜></think>",
                "<｜User｜>q<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜Assistant｜></think>a2<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>",
            ),
            (
                &opening[..],
                "<｜begin▁of▁sentence｜><｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜></think>",
                "<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜><think>",
            ),
            (
                &after_a_leading_system[..],
                "<｜begin▁of▁sentence｜><｜System｜>S<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜></think>",
                "S<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜><think>",
            ),
        ] {
            let out = encode_messages(messages, ThinkingMode::Chat, &params(None)).unwrap();
            assert_eq!(out, chat, "chat mode");
            let out = encode_messages(messages, ThinkingMode::Thinking, &params(None)).unwrap();
            assert_eq!(out, format!("{EFFORT_PREFIX}{thinking}"), "thinking mode");
        }
    }

    /// `<think>` before a rendered reasoning, else `</think>`; an opening message
    /// renders none, even where thinking is not dropped.
    #[test]
    fn an_assistant_messages_own_header_opens_the_reasoning_it_renders() {
        let after_the_last_user = [user("q"), reasoned("a1", "r1"), reasoned("a2", "r2")];
        let out =
            encode_messages(&after_the_last_user, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, format!("{EFFORT_PREFIX}<｜User｜>q<｜Assistant｜><think>r1</think>a1<｜end▁of▁sentence｜><｜Assistant｜><think>r2</think>a2<｜end▁of▁sentence｜><｜Assistant｜><think>"));
        let after_a_leading_system = [system("S"), reasoned("a", "r")];
        let out = encode_messages(
            &after_a_leading_system,
            ThinkingMode::Thinking,
            &params(None),
        )
        .unwrap();
        assert_eq!(out, format!("{EFFORT_PREFIX}S<｜Assistant｜><think>r</think>a<｜end▁of▁sentence｜><｜Assistant｜><think>"));
        let kept = EncodeParams {
            drop_thinking: false,
            ..params(None)
        };
        for (messages, encode_params, rest) in [
            (
                vec![reasoned("a", "r")],
                params(None),
                "<｜Assistant｜></think>a<｜end▁of▁sentence｜><｜Assistant｜><think>",
            ),
            (
                vec![reasoned("a", "r"), user("q")],
                kept,
                "<｜Assistant｜></think>a<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜><think>",
            ),
        ] {
            let out = encode_messages(&messages, ThinkingMode::Thinking, &encode_params).unwrap();
            assert_eq!(out, format!("{EFFORT_PREFIX}{rest}"), "{messages:?}");
        }
    }

    /// After a final assistant message, a lone system message and no message.
    #[test]
    fn the_prompt_ends_with_the_generation_header_whatever_the_conversation_ends_on() {
        for (messages, chat, thinking) in [
            (
                vec![user("hi"), assistant("Hello")],
                "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>Hello<｜end▁of▁sentence｜><｜Assistant｜></think>",
                format!("{EFFORT_PREFIX}<｜User｜>hi<｜Assistant｜><think></think>Hello<｜end▁of▁sentence｜><｜Assistant｜><think>"),
            ),
            (
                vec![system("S")],
                "<｜begin▁of▁sentence｜><｜System｜>S<｜Assistant｜></think>",
                format!("{EFFORT_PREFIX}S<｜Assistant｜><think>"),
            ),
            (
                vec![],
                "<｜begin▁of▁sentence｜><｜Assistant｜></think>",
                "<｜begin▁of▁sentence｜><｜Assistant｜><think>".to_string(),
            ),
        ] {
            let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
            assert_eq!(out, chat, "chat mode, {messages:?}");
            let out = encode_messages(&messages, ThinkingMode::Thinking, &params(None)).unwrap();
            assert_eq!(out, thinking, "thinking mode, {messages:?}");
        }
    }

    /// The headers inside the conversation stay the API's whatever is asked.
    #[test]
    fn the_scripts_ending_stays_without_the_generation_prompt_for_a_continuation_and_a_task() {
        let continued =
            |text: &str| json!({ "role": "assistant", "content": text, "wo_eos": true });
        let task =
            |text: &str, task: &str| json!({ "role": "user", "content": text, "task": task });
        for (messages, add_generation_prompt, expected) in [
            (
                vec![user("q"), assistant("a")],
                false,
                "<｜User｜>q<｜Assistant｜></think>a<｜end▁of▁sentence｜>",
            ),
            (vec![system("S")], false, "<｜System｜>S"),
            (vec![], false, ""),
            (vec![user("q")], false, "<｜User｜>q<｜Assistant｜></think>"),
            (
                vec![system("S"), assistant("A")],
                false,
                "<｜System｜>S<｜Assistant｜></think>A<｜end▁of▁sentence｜>",
            ),
            (
                vec![system("S"), continued("A")],
                true,
                "<｜System｜>S<｜Assistant｜></think>A",
            ),
            (vec![continued("A")], true, "<｜Assistant｜></think>A"),
            (
                vec![task("q", "query"), assistant("out")],
                true,
                "<｜User｜>q<｜query｜>out<｜end▁of▁sentence｜>",
            ),
            (
                vec![task("q", "action"), assistant("out")],
                true,
                "<｜User｜>q<｜Assistant｜></think><｜action｜>out<｜end▁of▁sentence｜>",
            ),
            (vec![task("q", "query")], true, "<｜User｜>q<｜query｜>"),
        ] {
            let out = encode_asking(
                &messages,
                ThinkingMode::Chat,
                params(None),
                add_generation_prompt,
            );
            assert_eq!(
                out,
                format!("<｜begin▁of▁sentence｜>{expected}"),
                "{messages:?}"
            );
        }
    }

    /// [`render_messages`]'s marked render and its ending, checked against each
    /// other (an empty continued message cannot show its end: the test pins it).
    fn rendered_ending(
        messages: &[Value],
        thinking_mode: ThinkingMode,
        add_generation_prompt: bool,
    ) -> (String, Ending) {
        let (marked, ending) = render_messages(
            Cow::Borrowed(messages),
            None,
            None,
            thinking_mode,
            &params(None),
            add_generation_prompt,
        )
        .map(|(marked, ending)| (marked.to_owned(), ending))
        .unwrap();
        let last = messages.last();
        let agrees = match ending {
            Ending::AssistantHeader => ends_with_generation_header(&marked),
            Ending::LeftOpen => {
                marked.ends_with(last.map_or("", |last| text(last, "content")))
                    && !marked.ends_with(EOS)
            }
            Ending::TaskToken => last
                .and_then(|last| task_sp_token(text(last, "task")))
                .is_some_and(|token| marked.ends_with(token)),
            Ending::Nothing => !ends_with_generation_header(&marked),
        };
        assert!(agrees, "{ending:?} for {marked:?}");
        (marked, ending)
    }

    /// Every shape's ending, with the generation prompt asked for or not.
    #[test]
    fn render_messages_reports_the_ending_it_wrote() {
        use Ending::{AssistantHeader, LeftOpen, Nothing, TaskToken};
        let continued =
            |text: &str| json!({ "role": "assistant", "content": text, "wo_eos": true });
        let task =
            |text: &str, task: &str| json!({ "role": "user", "content": text, "task": task });
        let open_naming = |name: &str| {
            let mut message = continued("A");
            message["task"] = json!(name);
            message
        };
        let open_under_marks =
            json!({ "role": "assistant", "content": "Sure,", "wo\u{FDD0}_eos": true });
        let reminder = json!({ "role": "latest_reminder", "content": "r" });
        for (messages, add_generation_prompt, expected) in [
            (vec![user("q")], true, AssistantHeader),
            (vec![user("q")], false, AssistantHeader),
            (vec![user("q"), assistant("a")], true, AssistantHeader),
            (vec![user("q"), assistant("a")], false, Nothing),
            (vec![system("S")], true, AssistantHeader),
            (vec![system("S")], false, Nothing),
            (vec![], true, AssistantHeader),
            (vec![], false, Nothing),
            (vec![user("q"), continued("Sure,")], true, LeftOpen),
            (vec![user("q"), continued("Sure,")], false, LeftOpen),
            (vec![user("q"), open_under_marks], true, LeftOpen),
            (vec![task("q", "query")], true, TaskToken),
            (vec![task("q", "query")], false, TaskToken),
            (vec![user("q"), open_naming("query")], true, TaskToken),
            (vec![task("q", "action")], false, AssistantHeader),
            (
                vec![user("q"), open_naming("action")],
                true,
                AssistantHeader,
            ),
            (vec![task("q", "action"), continued("out")], true, LeftOpen),
            (vec![task("q", "query"), assistant("out")], true, Nothing),
            (vec![user("q"), reminder], true, Nothing),
        ] {
            for thinking_mode in [ThinkingMode::Thinking, ThinkingMode::Chat] {
                let (_, ending) = rendered_ending(&messages, thinking_mode, add_generation_prompt);
                assert_eq!(
                    ending, expected,
                    "{messages:?}, {thinking_mode:?}, add_generation_prompt \
                     {add_generation_prompt}"
                );
            }
        }
        // An empty continuation has no text of its own: its render ends on the
        // header that opens it, or on the query task's token.
        let thinking_header = format!("{ASSISTANT}{THINKING_START}{THINKING_END}");
        let chat_header = format!("{ASSISTANT}{THINKING_END}");
        let query = task_sp_token("query").unwrap();
        for (messages, thinking, chat) in [
            (
                vec![user("q"), continued("")],
                thinking_header.as_str(),
                chat_header.as_str(),
            ),
            (
                vec![system("S"), continued("")],
                thinking_header.as_str(),
                chat_header.as_str(),
            ),
            (vec![task("q", "query"), continued("")], query, query),
        ] {
            for (thinking_mode, suffix) in [
                (ThinkingMode::Thinking, thinking),
                (ThinkingMode::Chat, chat),
            ] {
                let (marked, ending) = rendered_ending(&messages, thinking_mode, true);
                let case = format!("{messages:?}, {thinking_mode:?}: {marked:?}");
                assert_eq!(ending, LeftOpen, "{case}");
                assert!(marked.ends_with(suffix), "{case}");
            }
        }
    }

    fn developer(text: &str) -> Value {
        json!({ "role": "developer", "content": text })
    }

    /// The engine's renderer hands this encoder a `developer` message as
    /// written (its developer-to-system rewrite is the template path's), so
    /// the encoding's own rules apply: in thinking mode the thinking-drop
    /// removes a developer message before the last user-like turn entirely;
    /// in chat mode it is a user turn, the user token and the content. The
    /// recorded reference of the developer-role case is the thinking render,
    /// byte for byte; never the system turn's prompt. An empty developer
    /// message is refused where it is rendered and dropped where the
    /// thinking-drop reaches it first.
    #[test]
    fn developer_message_renders_as_the_encoder_developer_turn() {
        let msgs = [developer("Answer in one word."), user("Colour of the sky?")];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Colour of the sky?<｜Assistant｜><think>");
        let out = encode_messages(&msgs, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>Answer in one word.<｜User｜>Colour of the sky?<｜Assistant｜></think>");
        let as_system = [
            json!({"role": "system", "content": "Answer in one word."}),
            user("Colour of the sky?"),
        ];
        for mode in [ThinkingMode::Thinking, ThinkingMode::Chat] {
            assert_ne!(
                encode_messages(&msgs, mode, &params(None)).unwrap(),
                encode_messages(&as_system, mode, &params(None)).unwrap()
            );
        }
        let empty = [developer(""), user("q")];
        let out = encode_messages(&empty, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>q<｜Assistant｜><think>");
        let err = encode_messages(&empty, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidMessage { ref role, .. } if role == "developer"),
            "{err}"
        );
    }

    /// Earlier in the conversation the same rule: gone with the thinking-drop,
    /// a user turn in chat mode (the assistant turn after it closes as it does
    /// after a user turn).
    #[test]
    fn a_developer_message_before_the_last_user_turn_goes_with_the_thinking_drop() {
        let msgs = [
            developer("DEV"),
            user("q1"),
            json!({"role": "assistant", "content": "a1"}),
            user("q2"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜><think>");
        let out = encode_messages(&msgs, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>DEV<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜><｜User｜>q2<｜Assistant｜></think>");
    }

    /// In chat mode the developer message stays, a user turn before the header.
    #[test]
    fn an_assistant_message_the_thinking_drop_leaves_after_another_opens_with_its_own_header() {
        let msgs = [
            user("u"),
            assistant("A"),
            developer("D"),
            assistant("B"),
            user("q"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, format!("{EFFORT_PREFIX}<｜User｜>u<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜Assistant｜></think>B<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜><think>"));
        let out = encode_messages(&msgs, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>u<｜Assistant｜></think>A<｜end▁of▁sentence｜><｜User｜>D<｜Assistant｜></think>B<｜end▁of▁sentence｜><｜User｜>q<｜Assistant｜></think>");
    }

    /// A developer message that ends the conversation is the last user-like
    /// turn: kept in both modes, the assistant header and the thinking token
    /// after it. Before a system message that ends the conversation it goes
    /// with the thinking-drop (that system message is the last user-like turn
    /// here) and the lone system message left takes the header; in chat mode it
    /// stays a user turn and the mid-conversation system message, with its own
    /// system token, opens the turn.
    #[test]
    fn a_trailing_developer_message_is_the_last_user_turn() {
        let msgs = [user("Colour of the sky?"), developer("Answer in one word.")];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Colour of the sky?<｜User｜>Answer in one word.<｜Assistant｜><think>");
        let out = encode_messages(&msgs, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>Colour of the sky?<｜User｜>Answer in one word.<｜Assistant｜></think>");
        let developer_then_system = [
            developer("Be terse."),
            json!({"role": "system", "content": "Answer in French."}),
        ];
        let out = encode_messages(
            &developer_then_system,
            ThinkingMode::Thinking,
            &params(None),
        )
        .unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nAnswer in French.<｜Assistant｜><think>");
        let out =
            encode_messages(&developer_then_system, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>Be terse.<｜System｜>Answer in French.<｜Assistant｜></think>");
    }

    /// A developer message's own tools and response format render under its
    /// content after a blank line, as a system turn's do; declared tools keep
    /// the thinking-drop off, so the message stays in thinking mode too.
    #[test]
    fn a_developer_message_carries_its_tools_and_response_format() {
        let with_tools = [json!({
            "role": "developer",
            "content": "Follow the policy.",
            "tools": [{"type": "function", "function": {"name": "lookup_weather",
                "description": "Look up", "parameters": {"type": "object",
                "properties": {"query": {"type": "string"}}, "required": ["query"]}}}],
        })];
        let with_format = [json!({
            "role": "developer",
            "content": "Answer in one word.",
            "response_format": {"type": "json_object"},
        })];
        const EFFORT: &str = "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
        for (mode, prefix, thinking_token) in [
            (ThinkingMode::Thinking, EFFORT, "<think>"),
            (ThinkingMode::Chat, "<｜begin▁of▁sentence｜>", "</think>"),
        ] {
            let out = encode_messages(&with_tools, mode, &params(None)).unwrap();
            assert!(
                out.starts_with(&format!(
                    "{prefix}<｜User｜>Follow the policy.\n\n## Tools\n\n"
                )) && out.contains(r#""name": "lookup_weather""#)
                    && out.ends_with(&format!(
                        "schemas to invoke tool calls.\n<｜Assistant｜>{thinking_token}"
                    )),
                "{out}"
            );
            let out = encode_messages(&with_format, mode, &params(None)).unwrap();
            assert_eq!(
                out,
                format!(
                    "{prefix}<｜User｜>Answer in one word.\n\n## Response Format:\n\n\
                     You MUST strictly adhere to the following schema to reply:\n\
                     {{\"type\": \"json_object\"}}<｜Assistant｜>{thinking_token}"
                )
            );
        }
    }

    #[test]
    fn bare_tool_role_reaching_render_message_errors() {
        let msgs = [json!({"role": "tool", "content": "x"})];
        let mut prompt = String::new();
        let err = render_message(
            &mut prompt,
            0,
            &msgs,
            None,
            ThinkingMode::Chat,
            true,
            find_last_turn_index(&msgs),
            None,
            EffortTable::Rescaled,
        )
        .unwrap_err();
        assert!(matches!(err, DsEncodingError::UnmergedToolRole(0)), "{err}");
    }

    #[test]
    fn unknown_role_errors() {
        let msgs = [json!({ "role": "moderator", "content": "hi" })];
        let err = encode_messages(&msgs, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(matches!(err, DsEncodingError::UnknownRole(ref r) if r == "moderator"));
    }

    /// Acceptance oracle: every prompt recorded from the reference encoder,
    /// under the effort table of the revision that recorded it (the file's
    /// `revision` for the cases without an `encoder_revision` of their own,
    /// its `current_revision` for the others). With the generation prompt, a
    /// final assistant message takes a header.
    #[test]
    fn render_fixtures_match_recorded_text() {
        const FIXTURES: &str =
            include_str!("../../tests/fixtures/deepseek_v41/render_fixtures.json");

        let doc: Value = serde_json::from_str(FIXTURES).unwrap();
        let cases = doc["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 33, "fixture case count");
        let recorded_low = |tiers: &Value| tiers["low"].as_u64().unwrap();
        let table_of = |tiers: &Value| match recorded_low(tiers) {
            25 => EffortTable::Original,
            50 => EffortTable::Rescaled,
            other => panic!("no effort table gives low a budget of {other}"),
        };
        let recorded_table = table_of(&doc["effort_tiers"]);
        let current_table = table_of(&doc["current_effort_tiers"]);
        assert_ne!(
            recorded_table, current_table,
            "the fixture pins two revisions"
        );

        let mut headers_written = 0;
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let effort_table = match case.get("encoder_revision").and_then(Value::as_str) {
                None => recorded_table,
                Some(revision) if Some(revision) == doc["current_revision"].as_str() => {
                    current_table
                }
                Some(revision) => panic!("case {name}: unknown encoder revision {revision}"),
            };
            let mut messages: Vec<Value> = case["messages"].as_array().unwrap().clone();

            // Three cases were recorded with their developer message folded
            // into a system one by the recording script, not by the encoder
            // (the engine's renderer hands the role as written, and the
            // encoder drops the message or writes a user turn: the tests
            // above); the fold stays here so those recordings still describe
            // the system path they took.
            if let Some(rewritten) = developer_messages_as_system(&messages) {
                messages = rewritten;
            }

            // Rule D4, as the generator and `render_messages` apply it: the
            // request's tools land on the first system message wherever it
            // sits; without one, an empty system message is inserted up front
            // and carries them.
            if let Some(tools) = case.get("tools").filter(|t| !t.is_null()) {
                let system_index = messages.iter().position(|m| m["role"] == json!("system"));
                let index = system_index.unwrap_or_else(|| {
                    messages.insert(0, json!({ "role": "system", "content": "" }));
                    0
                });
                messages[index]["tools"] = tools.clone();
            }
            // `continue_final_message` was recorded as `wo_eos` on the last message.
            if case["continue_final_message"].as_bool().unwrap_or(false) {
                if let Some(last) = messages.last_mut() {
                    last["wo_eos"] = json!(true);
                }
            }

            let thinking_mode = match case["thinking_mode"].as_str().unwrap() {
                "thinking" => ThinkingMode::Thinking,
                "chat" => ThinkingMode::Chat,
                other => panic!("case {name}: unknown thinking_mode {other}"),
            };
            let encode_params = EncodeParams {
                add_default_bos_token: true,
                drop_thinking: case["drop_thinking"].as_bool().unwrap_or(true),
                reasoning_effort: parse_reasoning_effort(&case["reasoning_effort"]).unwrap(),
                effort_table,
            };

            let out = encode_asking(&messages, thinking_mode, encode_params, false);
            let expected = case["text"].as_str().unwrap();
            assert_eq!(
                out,
                expected,
                "case {name}\n{}",
                diff_excerpt(expected, &out)
            );

            let (last, earlier) = messages.split_last().unwrap();
            let task_output = earlier.last().is_some_and(|m| m.get("task").is_some());
            let closes_on_an_assistant = last["role"] == "assistant"
                && !case["continue_final_message"].as_bool().unwrap_or(false)
                && !task_output;
            let header = match (closes_on_an_assistant, thinking_mode) {
                (false, _) => "",
                (true, ThinkingMode::Thinking) => "<｜Assistant｜><think>",
                (true, ThinkingMode::Chat) => "<｜Assistant｜></think>",
            };
            headers_written += usize::from(closes_on_an_assistant);
            let out = encode_messages(&messages, thinking_mode, &encode_params).unwrap();
            assert_eq!(
                out,
                format!("{expected}{header}"),
                "case {name}: asked for the generation prompt"
            );
        }
        assert_eq!(
            headers_written, 4,
            "the recorded cases that close on an assistant message: hf_1, hf_2, hf_3 and \
             thinking_trailing_assistant"
        );
    }

    /// Unified-diff-style excerpt around the first diverging character.
    fn diff_excerpt(expected: &str, actual: &str) -> String {
        let expected_chars: Vec<char> = expected.chars().collect();
        let actual_chars: Vec<char> = actual.chars().collect();
        let common = expected_chars
            .iter()
            .zip(actual_chars.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let start = common.saturating_sub(40);
        let window = |chars: &[char]| -> String { chars.iter().skip(start).take(120).collect() };
        format!(
            "first difference at char {common}:\n- expected: {:?}\n+ actual:   {:?}",
            window(&expected_chars),
            window(&actual_chars)
        )
    }

    /// The reference keeps a `content_blocks` list a user message carries and
    /// renders it in place of the content; an empty list falls back to the
    /// content (the engine's own encoder copy renders these bytes).
    #[test]
    fn a_user_messages_own_content_blocks_render_in_place_of_its_content() {
        let with_block = [json!({
            "role": "user",
            "content": "ignored",
            "content_blocks": [{ "type": "text", "text": "from the block" }],
        })];
        let out = encode_messages(&with_block, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>from the block<｜Assistant｜></think>"
        );
        let empty_list = [json!({ "role": "user", "content": "hello", "content_blocks": [] })];
        let out = encode_messages(&empty_list, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>"
        );
    }

    #[test]
    fn object_form_tool_call_arguments_render_params() {
        object_arguments_render_one_parameter_per_key_through(
            |msgs| encode_messages(msgs, ThinkingMode::Chat, &params(None)),
            " parameter",
        );
    }

    #[test]
    fn a_kept_empty_content_blocks_list_drops_its_messages_content_through_a_merge() {
        // The reference rebuilds a user message's blocks from its content only
        // when the list is absent (`if content_blocks is None`), so an empty
        // list a message carries is kept and a following user message's blocks
        // extend it: the first message's content is not rendered.
        let with_empty_list = [
            json!({ "role": "user", "content": "A", "content_blocks": [] }),
            user("B"),
        ];
        let out = encode_messages(&with_empty_list, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>B<｜Assistant｜></think>"
        );
        let without = [user("A"), user("B")];
        let out = encode_messages(&without, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>A\n\nB<｜Assistant｜></think>"
        );
    }

    #[test]
    fn image_blocks_among_a_user_messages_own_content_blocks_render_the_placeholder() {
        let image = json!({ "type": "image_url", "image_url": { "url": "http://x" } });
        let beside_text = [json!({
            "role": "user",
            "content": "ignored",
            "content_blocks": [{ "type": "text", "text": "look" }, image.clone()],
        })];
        let out = encode_messages(&beside_text, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>look\n\n<｜deepseek_image｜><｜Assistant｜></think>"
        );
        let inside_a_tool_result = [json!({
            "role": "user",
            "content": "ignored",
            "content_blocks": [{
                "type": "tool_result",
                "tool_call_id": "c1",
                "content": [{ "type": "text", "text": "seen" }, image],
            }],
        })];
        let out =
            encode_messages(&inside_a_tool_result, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜><tool_result>seen\n\n<｜deepseek_image｜></tool_result><｜Assistant｜></think>"
        );
    }

    #[test]
    fn content_blocks_that_are_a_messages_only_content_render_their_text_for_every_role() {
        let system = [
            json!({
                "role": "system",
                "content_blocks": [
                    { "type": "text", "text": "Be brief." },
                    { "type": "text", "text": "Answer in French." },
                ],
            }),
            user("hello"),
        ];
        let out = encode_messages(&system, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜System｜>Be brief.\n\nAnswer in French.<｜User｜>hello<｜Assistant｜></think>"
        );
        let with_image = [
            json!({
                "role": "system",
                "content_blocks": [
                    { "type": "text", "text": "Look:" },
                    { "type": "image_url", "image_url": { "url": "http://x" } },
                ],
            }),
            user("hello"),
        ];
        let out = encode_messages(&with_image, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜System｜>Look:\n\n<｜deepseek_image｜><｜User｜>hello<｜Assistant｜></think>"
        );
        let history = [
            user("first"),
            json!({
                "role": "assistant",
                "content_blocks": [{ "type": "text", "text": "earlier answer" }],
            }),
            user("second"),
        ];
        let out = encode_messages(&history, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>first<｜Assistant｜></think>earlier answer<｜end▁of▁sentence｜><｜User｜>second<｜Assistant｜></think>"
        );
    }

    #[test]
    fn a_users_own_content_blocks_are_refused_as_the_reference_refuses_them() {
        let with_blocks = |blocks: Value| {
            [json!({ "role": "user", "content": "ignored", "content_blocks": blocks })]
        };
        let placeholder =
            with_blocks(json!([{ "type": "text", "text": "a <｜deepseek_image｜> b" }]));
        let err = encode_messages(&placeholder, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(matches!(err, DsEncodingError::PlaceholderInText), "{err}");
        let nested = with_blocks(json!([{
            "type": "tool_result",
            "tool_call_id": "c1",
            "content": [{ "type": "text", "text": "x<｜deepseek_image｜>" }],
        }]));
        let err = encode_messages(&nested, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(matches!(err, DsEncodingError::PlaceholderInText), "{err}");
        let no_source = with_blocks(json!([{ "type": "image" }]));
        let err = encode_messages(&no_source, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(
            matches!(
                err,
                DsEncodingError::InvalidMessage { ref role, ref msg }
                    if role == "user" && msg == "Image block does not contain a valid source"
            ),
            "{err}"
        );
        let wide_no_source = [json!({
            "role": "user",
            "content": "ignored",
            "content_blocks": [{ "type": "image" }],
            "p0": 0, "p1": 1, "p2": 2, "p3": 3, "p4": 4,
        })];
        let err = encode_messages(&wide_no_source, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(
            matches!(
                err,
                DsEncodingError::InvalidMessage { ref role, ref msg }
                    if role == "user" && msg == "Image block does not contain a valid source"
            ),
            "{err}"
        );
        let wide_placeholder = [json!({
            "role": "user",
            "content": IMAGE_PLACEHOLDER,
            "p0": 0, "p1": 1, "p2": 2, "p3": 3, "p4": 4,
        })];
        assert_eq!(
            wide_placeholder[0].as_object().unwrap().len(),
            SMALL_OBJECT_MAX + 1
        );
        let err =
            encode_messages(&wide_placeholder, ThinkingMode::Chat, &params(None)).unwrap_err();
        assert!(matches!(err, DsEncodingError::PlaceholderInText), "{err}");

        let wide_array_image = [json!({
            "role": "user",
            "content": [{ "type": "image", "url": "https://x" }],
            "p0": 0, "p1": 1, "p2": 2, "p3": 3, "p4": 4,
        })];
        assert_eq!(
            wide_array_image[0].as_object().unwrap().len(),
            SMALL_OBJECT_MAX + 1
        );
        let prompt = encode_messages(&wide_array_image, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜User｜><｜deepseek_image｜><｜Assistant｜></think>"
        );

        for len in [SMALL_OBJECT_MAX, SMALL_OBJECT_MAX + 1] {
            let mut m = serde_json::Map::with_capacity(len);
            m.insert("role".to_string(), json!("user"));
            m.insert("content".to_string(), json!("ok"));
            for i in 0..(len - 2) {
                m.insert(format!("p{i}"), json!(i));
            }
            let msgs = [Value::Object(m)];
            super::super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(0));
            assert!(!image_messages_need_rewrite(&msgs).unwrap());
            assert_eq!(
                super::super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.get()),
                usize::from(len <= SMALL_OBJECT_MAX),
                "image_messages_need_rewrite len={len} scan gate"
            );
        }

        let leading_array = json!({ "role": "user", "content": [{ "type": "text", "text": "q" }] });
        for (i, after_rewrite) in [
            json!({ "role": "assistant", "content": "ok", "reasoning_content": IMAGE_PLACEHOLDER }),
            json!({ "role": "user", "content": IMAGE_PLACEHOLDER }),
        ]
        .into_iter()
        .enumerate()
        {
            let msgs = [leading_array.clone(), after_rewrite];
            assert!(
                image_messages_need_rewrite(&msgs).unwrap(),
                "after_rewrite case {i}"
            );
            let err = encode_messages(&msgs, ThinkingMode::Chat, &params(None)).unwrap_err();
            assert!(
                matches!(err, DsEncodingError::PlaceholderInText),
                "after_rewrite case {i}: {err}"
            );
        }
        let rewrite_then_no_source = [
            leading_array,
            json!({ "role": "user", "content": "ok", "content_blocks": [{ "type": "image" }] }),
        ];
        assert!(image_messages_need_rewrite(&rewrite_then_no_source).unwrap());
        let err = encode_messages(&rewrite_then_no_source, ThinkingMode::Chat, &params(None))
            .unwrap_err();
        assert!(
            matches!(
                err,
                DsEncodingError::InvalidMessage { ref role, ref msg }
                    if role == "user" && msg == "Image block does not contain a valid source"
            ),
            "{err}"
        );
    }

    /// The image step edits the conversation it consumes in place: a message
    /// with nothing to flatten keeps the very text it came with.
    #[test]
    fn the_image_step_keeps_a_plain_message_as_it_came() {
        let conversation = vec![json!({ "role": "user", "content": "plain text" })];
        let text = conversation[0]["content"].as_str().map(str::as_ptr);
        let processed = process_image_messages(conversation).expect("no image token in the text");
        assert_eq!(processed[0]["content"].as_str().map(str::as_ptr), text);
    }

    /// A tool message's image sits in its tool result, and the placeholder
    /// spelled in a tool message's text is refused, as the 1214 encoder does.
    #[test]
    fn a_tool_messages_image_and_spelled_placeholder_are_written_as_1214_writes_them() {
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "f", "arguments": "{}"},
        });
        let answered = |content: Value| {
            vec![
                user("q"),
                json!({"role": "assistant", "content": "", "tool_calls": [call.clone()]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": content}),
            ]
        };
        let image = answered(json!([
            { "type": "text", "text": "seen" },
            { "type": "image_url", "image_url": { "url": "http://x/1" } },
        ]));
        let out = encode_messages(&image, ThinkingMode::Chat, &params(None)).unwrap();
        assert!(
            out.ends_with(
                "<｜User｜><tool_result>seen\n\n<｜deepseek_image｜></tool_result><｜Assistant｜></think>"
            ),
            "{out}"
        );
        for content in [
            json!("a <｜deepseek_image｜> b"),
            json!([{ "type": "text", "text": "x<｜deepseek_image｜>" }]),
        ] {
            let err =
                encode_messages(&answered(content), ThinkingMode::Chat, &params(None)).unwrap_err();
            assert!(matches!(err, DsEncodingError::PlaceholderInText), "{err}");
        }
    }

    fn render(messages: Vec<Value>, tools: Option<&[Value]>) -> String {
        render_messages(
            Cow::Owned(messages),
            tools,
            None,
            ThinkingMode::Chat,
            &params(None),
            true,
        )
        .map(|(marked, _)| marked.to_owned())
        .unwrap()
    }

    fn weather_tools() -> Vec<Value> {
        vec![json!({ "type": "function", "function": {
            "name": "lookup_weather",
            "description": "The weather of a city.",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
        } })]
    }

    #[test]
    fn request_tools_render_where_a_copy_would_lay_them() {
        let tools = weather_tools();
        let system = json!({ "role": "system", "content": "S" });
        for (case, messages) in [
            ("first", vec![system.clone(), user("q")]),
            ("middle", vec![user("q"), system.clone(), user("r")]),
            ("absent", vec![user("q")]),
            (
                "behind turns that read system once their marks go",
                vec![
                    json!({ "role": "sys\u{FDD0}tem", "content": "A" }),
                    json!({ "ro\u{FDD0}le": "system", "content": "B" }),
                    system.clone(),
                    user("q"),
                ],
            ),
        ] {
            let mut laid = messages.clone();
            let index = laid
                .iter()
                .position(|m| m["role"] == "system")
                .unwrap_or_else(|| {
                    laid.insert(0, json!({ "role": "system", "content": "" }));
                    0
                });
            laid[index]["tools"] = Value::Array(tools.clone());
            assert_eq!(
                render(messages, Some(&tools)),
                render(laid, None),
                "case {case}"
            );
        }
    }

    /// Runs the post-merge V4.1 pipeline on `messages` without calling `merge_tool_messages`.
    fn render_after_merge(
        messages: &[Value],
        thinking_mode: ThinkingMode,
        params: EncodeParams,
    ) -> Result<String, DsEncodingError> {
        let mut full: Cow<'_, [Value]> = Cow::Borrowed(messages);
        if tool_results_need_sorting(&full) {
            full = Cow::Owned(sort_tool_results_by_call_order(full.into_owned()));
        }
        let effective_drop = params.drop_thinking && !full.iter().any(has_tools);
        if thinking_mode == ThinkingMode::Thinking && effective_drop {
            let last = find_last_turn_index(&full);
            if drop_thinking_would_change_keeping(&full, last, KEPT_ROLES, holds_image) {
                full = Cow::Owned(drop_thinking_messages_keeping(
                    full.into_owned(),
                    last,
                    KEPT_ROLES,
                    holds_image,
                ));
            }
        }
        let mut prompt = String::new();
        if params.add_default_bos_token {
            prompt.push_str(BOS);
        }
        let last = find_last_turn_index(&full);
        for idx in 0..full.len() {
            render_message(
                &mut prompt,
                idx,
                &full,
                None,
                thinking_mode,
                effective_drop,
                last,
                params.reasoning_effort,
                params.effort_table,
            )?;
        }
        Ok(prompt)
    }

    /// Over 500 generated V4.1 conversations, whenever `merge_tool_messages_would_change` returns
    /// false the unmerged prompt equals the prompt rendered from `merge_tool_messages(..., Kept)`.
    #[test]
    fn merge_fast_road_matches_merged_prompt_across_generated_conversations() {
        let mut rng = 0x5EED_D541_9988_7766u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let roles = [
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
            "latest_reminder",
        ];
        let mut fast_ok_user_chat = 0usize;
        let mut fast_ok_user_thinking = 0usize;
        let mut fast_dev_before_last_user = 0usize;
        let mut fast_mid_system = 0usize;
        let mut slow_count = 0usize;
        let mut slow_tool_count = 0usize;
        for case in 0..500usize {
            let len = 1 + (next() as usize % 6);
            let mut msgs = Vec::with_capacity(len);
            let clean_shape = case % 2 == 0;
            for t in 0..len {
                let role = if clean_shape {
                    match t {
                        0 if case % 4 == 0 => "system",
                        _ if t % 2 == 0 => "user",
                        _ => "assistant",
                    }
                } else {
                    roles[next() as usize % roles.len()]
                };
                let mut m = serde_json::Map::new();
                m.insert("role".into(), json!(role));
                match next() % 8 {
                    0 => {
                        m.insert("content".into(), json!(format!("msg-{case}-{t}")));
                    }
                    1 => {
                        m.insert("content".into(), json!(""));
                    }
                    2 => {
                        m.insert("content".into(), Value::Null);
                    }
                    3 => {
                        m.insert("content".into(), json!(42));
                    }
                    4 => {} // absent content
                    5 => {
                        m.insert("content".into(), json!([{ "type": "text", "text": "p1" }]));
                    }
                    6 => {
                        m.insert(
                            "content".into(),
                            json!([{ "type": "input_text", "text": "in" }]),
                        );
                    }
                    _ => {
                        m.insert(
                            "content".into(),
                            json!([{ "type": "text", "text": "a" }, { "type": "output_text", "text": "b" }]),
                        );
                    }
                }
                if role == "user" {
                    match next() % 6 {
                        0 => {
                            m.insert("content_blocks".into(), json!([]));
                        }
                        1 => {
                            m.insert(
                                "content_blocks".into(),
                                json!([{ "type": "text", "text": "blk" }]),
                            );
                        }
                        2 => {
                            m.insert("content_blocks".into(), json!("not-array"));
                        }
                        _ => {}
                    }
                    match next() % 5 {
                        0 => {
                            m.insert("task".into(), Value::Null);
                        }
                        1 => {
                            m.insert("task".into(), json!("query"));
                        }
                        _ => {}
                    }
                }
                if role == "tool" {
                    m.insert("tool_call_id".into(), json!("c1"));
                }
                if role == "assistant" && next() % 3 == 0 {
                    m.insert("reasoning_content".into(), json!("thought"));
                }
                msgs.push(Value::Object(m));
            }
            let normalized = process_image_messages(marks::into_without_marks(msgs))
                .expect("generated shapes are valid");
            let mode = if next() % 2 == 0 {
                ThinkingMode::Thinking
            } else {
                ThinkingMode::Chat
            };
            let p = EncodeParams {
                add_default_bos_token: case % 3 != 0,
                drop_thinking: case % 4 != 0,
                ..EncodeParams::default()
            };
            let has_tool = normalized.iter().any(|m| text(m, "role") == "tool");
            if merge_tool_messages_would_change(&normalized, IncomingBlocks::Kept) {
                slow_count += 1;
                if has_tool {
                    slow_tool_count += 1;
                }
                continue;
            }
            let merge_rewrites_user = normalized.iter().any(|m| {
                text(m, "role") == "user" && !m.get("content_blocks").is_some_and(Value::is_array)
            });
            let last_user = find_last_turn_index(&normalized);
            let dev_before_last = last_user.is_some_and(|last| {
                normalized[..last]
                    .iter()
                    .any(|m| text(m, "role") == "developer")
            });
            let mid_sys = normalized
                .iter()
                .skip(1)
                .any(|m| text(m, "role") == "system");
            let direct = render_after_merge(&normalized, mode, p).map_err(|e| e.to_string());
            let merged = merge_tool_messages(normalized, IncomingBlocks::Kept);
            let via_merge = render_after_merge(&merged, mode, p).map_err(|e| e.to_string());
            assert_eq!(direct, via_merge, "case {case} diverged");
            if direct.is_ok() && merge_rewrites_user {
                match mode {
                    ThinkingMode::Chat => fast_ok_user_chat += 1,
                    ThinkingMode::Thinking => fast_ok_user_thinking += 1,
                }
                if dev_before_last {
                    fast_dev_before_last_user += 1;
                }
                if mid_sys {
                    fast_mid_system += 1;
                }
            }
        }
        assert!(
            fast_ok_user_chat >= 80,
            "expected >= 80 Ok fast Chat cases with a rewritten user turn, got {fast_ok_user_chat}"
        );
        assert!(
            fast_ok_user_thinking >= 90,
            "expected >= 90 Ok fast Thinking cases with a rewritten user turn, got {fast_ok_user_thinking}"
        );
        assert!(
            fast_dev_before_last_user >= 5,
            "expected >= 5 Ok fast cases with developer before last user and rewritten user, got {fast_dev_before_last_user}"
        );
        assert!(
            fast_mid_system >= 12,
            "expected >= 12 Ok fast cases with mid-conversation system and rewritten user, got {fast_mid_system}"
        );
        assert!(
            slow_tool_count >= 80,
            "expected >= 80 slow tool cases, got {slow_tool_count}"
        );
        assert!(
            slow_count >= 90,
            "expected >= 90 slow cases, got {slow_count}"
        );
    }
}
