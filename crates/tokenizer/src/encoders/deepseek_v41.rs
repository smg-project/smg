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

use std::{borrow::Cow, collections::HashMap, sync::OnceLock};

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
        merge_tool_messages, push_arguments_dsml, push_response_format,
        push_tools_and_response_format, render_system_message, render_v4_tools_head,
        render_v4_tools_template, resolve_request_tools_schemas, sort_tool_results_by_call_order,
        task_sp_token, text, to_json, tool_schemas, DsmlTags, IncomingBlocks, Turn, KEPT_ROLES,
        V4_TOOLS_TAIL,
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
    marks::{self, control, PromptSink, SpanPrompt},
};
use crate::{
    chat_template::{ChatTemplateContentFormat, PreparedTools, ThinkingKeyName, ThinkingToggle},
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

macro_rules! effort_prefix {
    () => {
        "Reasoning Effort: "
    };
}
macro_rules! effort_suffix {
    () => {
        " (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    };
}
macro_rules! effort_line {
    ($budget:expr) => {
        concat!(effort_prefix!(), $budget, effort_suffix!())
    };
}

pub const REASONING_EFFORT_TEMPLATE: &str =
    // The 8-byte "{budget}" placeholder outlasts any 3-digit u8, bounding `base_span_capacity`.
    effort_line!("{budget}");
const REASONING_EFFORT_PREFIX: &str = effort_prefix!();
const REASONING_EFFORT_SUFFIX: &str = effort_suffix!();
const REASONING_EFFORT_25: &str = effort_line!("25");
const REASONING_EFFORT_50: &str = effort_line!("50");
const REASONING_EFFORT_75: &str = effort_line!("75");
const REASONING_EFFORT_100: &str = effort_line!("100");
const DECIMAL_DIGITS: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

/// Writes `REASONING_EFFORT_TEMPLATE` with `{budget}` filled in without heap allocation.
fn push_reasoning_effort<S: PromptSink>(prompt: &mut S, budget: u8) {
    match budget {
        25 => prompt.push_str(REASONING_EFFORT_25),
        50 => prompt.push_str(REASONING_EFFORT_50),
        75 => prompt.push_str(REASONING_EFFORT_75),
        100 => prompt.push_str(REASONING_EFFORT_100),
        _ => {
            prompt.push_str(REASONING_EFFORT_PREFIX);
            if budget >= 100 {
                prompt.push_str(DECIMAL_DIGITS[(budget / 100) as usize]);
            }
            if budget >= 10 {
                prompt.push_str(DECIMAL_DIGITS[((budget / 10) % 10) as usize]);
            }
            prompt.push_str(DECIMAL_DIGITS[(budget % 10) as usize]);
            prompt.push_str(REASONING_EFFORT_SUFFIX);
        }
    }
}

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------
/// Mirrors V4.1's `TOOLS_TEMPLATE`: the V4 family's text with this dialect's
/// block name and spaced tags.
fn render_tools(tools: &[&Value]) -> String {
    render_v4_tools_template(TOOL_CALLS_BLOCK_NAME, &DSML_TAGS, &tool_schemas(tools))
}

/// Emits V4.1's tools section around pre-rendered mark-free `schemas` without
/// formatting a temporary template copy.
fn push_tools_schemas<S: PromptSink>(prompt: &mut S, schemas: &str) {
    if schemas.is_empty() {
        return;
    }
    static TOOLS_HEAD: OnceLock<String> = OnceLock::new();
    let head = TOOLS_HEAD.get_or_init(|| render_v4_tools_head(TOOL_CALLS_BLOCK_NAME, &DSML_TAGS));
    prompt.push_str("\n\n");
    prompt.push_marked(head);
    prompt.push_str(schemas);
    prompt.push_str(V4_TOOLS_TAIL);
}

#[inline]
fn push_grounding_text<S: PromptSink>(prompt: &mut S, text: &str) {
    match mark_grounding_tokens(text) {
        Cow::Owned(marked) => prompt.push_marked(&marked),
        Cow::Borrowed(plain) => prompt.push_str(plain),
    }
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

const _: () = assert!(!IMAGE_PLACEHOLDER.is_empty() && !IMAGE.is_empty());

#[cfg(test)]
thread_local! {
    static IMAGE_PLACEHOLDER_FINDER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static IMAGE_TOKEN_FINDER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[inline]
fn contains_lit(lock: &OnceLock<memmem::Finder<'static>>, needle: &'static str, s: &str) -> bool {
    let nb = needle.as_bytes();
    let Some(&lead) = nb.first() else {
        return true;
    };
    let bytes = s.as_bytes();
    if bytes.len() < nb.len() {
        return false;
    }
    let Some(pos) = memchr::memchr(lead, &bytes[..bytes.len() - nb.len() + 1]) else {
        return false;
    };
    #[cfg(test)]
    if std::ptr::eq(lock, &IMAGE_PLACEHOLDER_FINDER) {
        IMAGE_PLACEHOLDER_FINDER_CALLS.with(|c| c.set(c.get() + 1));
    } else if std::ptr::eq(lock, &IMAGE_TOKEN_FINDER) {
        IMAGE_TOKEN_FINDER_CALLS.with(|c| c.set(c.get() + 1));
    }
    lock.get_or_init(|| memmem::Finder::new(nb))
        .find(&bytes[pos..])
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

/// Validates `messages` against image-placeholder rules and reports
/// `(needs_rewrite, has_content_blocks)`. `has_content_blocks` is complete when
/// `needs_rewrite` is `false`; otherwise `process_image_messages` scans all messages.
fn image_messages_need_rewrite(messages: &[Value]) -> Result<(bool, bool), DsEncodingError> {
    let mut has_blocks = false;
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
            return Ok((true, has_blocks));
        }
        if let Some(blocks) = blocks.and_then(Value::as_array) {
            has_blocks = true;
            let content_is_text = matches!(content, Some(Value::String(_)));
            if (!content_is_text && !blocks.is_empty())
                || content_blocks_need_rewrite(role, blocks)?
            {
                return Ok((true, true));
            }
        }
    }
    Ok((false, has_blocks))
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

/// Mirrors `_normalize_messages` / `_validate_no_image_sp_tokens`: flattens
/// list content, rejects placeholder text, runs the `content_blocks` image
/// pass, and fills missing string content from text blocks. The returned flag
/// is set when any message carries `content_blocks` or an image became `IMAGE`;
/// `render_v41_with_prepared` takes direct spans only when `false`, so every `IMAGE` write must set it.
fn process_image_messages(mut messages: Vec<Value>) -> Result<(Vec<Value>, bool), DsEncodingError> {
    let mut needs_marked = false;
    for msg in &mut messages {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        let (content_is_text, has_content_array, has_content_blocks) = {
            // Separate from `image_messages_need_rewrite` to skip `"role"` on every turn;
            // `image_rewrite_and_process_scans_match_keys_and_cutoff` pins key/cutoff parity.
            let (content, reasoning, blocks) = if obj.len() <= SMALL_OBJECT_MAX {
                #[cfg(test)]
                super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(c.get() + 1));
                let (mut content, mut reasoning, mut blocks) = (None, None, None);
                for (k, v) in obj.iter() {
                    match k.as_str() {
                        "content" => content = Some(v),
                        "reasoning_content" => reasoning = Some(v),
                        "content_blocks" => blocks = Some(v),
                        _ => {}
                    }
                }
                (content, reasoning, blocks)
            } else {
                (
                    obj.get("content"),
                    obj.get("reasoning_content"),
                    obj.get("content_blocks"),
                )
            };
            validate_no_image_sp_tokens(content, reasoning)?;
            (
                matches!(content, Some(Value::String(_))),
                matches!(content, Some(Value::Array(_))),
                matches!(blocks, Some(Value::Array(_))),
            )
        };
        if has_content_array {
            if let Some(slot) = crate::small_map::get_mut(obj, "content", SMALL_OBJECT_MAX) {
                if let Value::Array(parts) = slot {
                    let text = flatten_content_parts_owned(parts, &mut needs_marked)?;
                    *slot = text;
                } else {
                    debug_assert!(false, "verified content array changed type");
                }
            } else {
                debug_assert!(false, "verified content key missing");
            }
        }
        if has_content_blocks {
            let role = crate::small_map::get(obj, "role", SMALL_OBJECT_MAX)
                .and_then(Value::as_str)
                .unwrap_or("");
            let processed = match crate::small_map::get(obj, "content_blocks", SMALL_OBJECT_MAX) {
                Some(Value::Array(blocks)) => {
                    needs_marked = true;
                    Some(process_content_blocks(role, blocks, &mut needs_marked)?)
                }
                _ => {
                    debug_assert!(false, "verified content_blocks array missing");
                    None
                }
            };
            if let Some(blocks) = processed {
                if !content_is_text && !blocks.is_empty() {
                    let replacement = Value::String(blocks_text(&blocks));
                    if let Some(slot) = crate::small_map::get_mut(obj, "content", SMALL_OBJECT_MAX)
                    {
                        *slot = replacement;
                    } else {
                        obj.insert("content".to_string(), replacement);
                    }
                }
                if let Some(slot) =
                    crate::small_map::get_mut(obj, "content_blocks", SMALL_OBJECT_MAX)
                {
                    *slot = Value::Array(blocks);
                } else {
                    debug_assert!(false, "verified content_blocks key missing at write-back");
                }
            }
        }
    }
    Ok((messages, needs_marked))
}

#[inline]
fn is_text_part_type(ty: &str) -> bool {
    matches!(ty, "text" | "input_text" | "output_text")
}

/// Flattens owned content parts, moving a sole text part out without copying its string.
fn flatten_content_parts_owned(
    parts: &mut [Value],
    wrote_image: &mut bool,
) -> Result<Value, DsEncodingError> {
    if parts.is_empty() {
        return Ok(Value::String(String::new()));
    }
    if parts.len() == 1 {
        if let Some(obj) = parts[0].as_object_mut() {
            let is_text_part = crate::small_map::get(obj, "type", SMALL_OBJECT_MAX)
                .and_then(Value::as_str)
                .is_some_and(is_text_part_type);
            if is_text_part {
                if let Some(slot) = crate::small_map::get_mut(obj, "text", SMALL_OBJECT_MAX) {
                    if let Value::String(s) = slot {
                        if contains_image_placeholder(s) {
                            return Err(DsEncodingError::PlaceholderInText);
                        }
                        return Ok(slot.take());
                    }
                }
                return Ok(Value::String(String::new()));
            }
        }
    }
    Ok(Value::String(flatten_content_parts(parts, wrote_image)?))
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
fn process_content_blocks(
    role: &str,
    blocks: &[Value],
    wrote_image: &mut bool,
) -> Result<Vec<Value>, DsEncodingError> {
    blocks
        .iter()
        .map(|block| match text(block, "type") {
            "image" | "image_url" if image_has_source(block) => {
                *wrote_image = true;
                Ok(json!({ "type": "text", "text": IMAGE }))
            }
            "image" | "image_url" => Err(DsEncodingError::InvalidMessage {
                role: role.to_string(),
                msg: "Image block does not contain a valid source".to_string(),
            }),
            "tool_result" => match field(block, "content") {
                Some(Value::Array(items)) => {
                    let content = Value::Array(process_content_blocks(role, items, wrote_image)?);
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
fn flatten_content_parts(
    parts: &[Value],
    wrote_image: &mut bool,
) -> Result<String, DsEncodingError> {
    let mut texts: Vec<&str> = Vec::with_capacity(parts.len());
    for part in parts {
        match text(part, "type") {
            ty if is_text_part_type(ty) => {
                let s = text(part, "text");
                if contains_image_placeholder(s) {
                    return Err(DsEncodingError::PlaceholderInText);
                }
                texts.push(s);
            }
            "image" | "image_url" | "input_image" | "image_pil" => {
                *wrote_image = true;
                texts.push(IMAGE);
            }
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
fn render_message<S: PromptSink>(
    prompt: &mut S,
    index: usize,
    messages: &[Value],
    carried_tools: Option<&(&[Value], Option<&PreparedTools>)>,
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    reasoning_effort: Option<ReasoningEffort>,
    effort_table: EffortTable,
    suppress_eos: bool,
) -> Result<(), DsEncodingError> {
    let turn = Turn::read(index, messages)?;
    push_prefix(prompt, &turn, thinking_mode, reasoning_effort, effort_table);
    match turn.role {
        "system" => match carried_tools {
            Some(&(req_tools, prep)) => {
                render_system_with_request_tools(&turn, req_tools, prep, prompt);
            }
            None => render_system(&turn, prompt),
        },
        "developer" => render_developer(&turn, prompt)?,
        "user" => render_user(&turn, prompt),
        "latest_reminder" => {
            prompt.push_control(LATEST_REMINDER);
            prompt.push_str(turn.content);
        }
        "tool" => return Err(DsEncodingError::UnmergedToolRole(index)),
        "assistant" => render_assistant(
            &turn,
            messages,
            thinking_mode,
            drop_thinking,
            last_user_idx,
            suppress_eos,
            prompt,
        ),
        other => return Err(DsEncodingError::UnknownRole(other.to_string())),
    }
    push_transition(
        &turn,
        messages,
        thinking_mode,
        drop_thinking,
        last_user_idx,
        prompt,
    )
}

/// System turn carrying request-level tools (overriding any embedded turn
/// tools, including wiping them when resolved schemas are empty). Kept out of
/// line so `OnceLock` and `PreparedTools` lookup stay off tool-less turns.
#[inline(never)]
fn render_system_with_request_tools<S: PromptSink>(
    turn: &Turn<'_>,
    request_tools: &[Value],
    prepared_tools: Option<&PreparedTools>,
    prompt: &mut S,
) {
    let schemas = resolve_request_tools_schemas(request_tools, prepared_tools);
    debug_assert!(!marks::has_marks(&schemas));
    if turn.index > 0 {
        prompt.push_control(SYSTEM);
    }
    prompt.push_str(turn.content);
    push_tools_schemas(prompt, &schemas);
    push_response_format(prompt, turn.response_format);
}

/// Writes the system token when the conversation opens with a
/// reasoning-effort prompt or a system message, then the reasoning-effort
/// prompt (index 0, thinking mode only).
fn push_prefix<S: PromptSink>(
    prompt: &mut S,
    turn: &Turn<'_>,
    thinking_mode: ThinkingMode,
    reasoning_effort: Option<ReasoningEffort>,
    effort_table: EffortTable,
) {
    if turn.index != 0 {
        return;
    }
    if thinking_mode == ThinkingMode::Thinking {
        prompt.push_control(SYSTEM);
        let budget = effort_table.budget(reasoning_effort.unwrap_or(DEFAULT_REASONING_EFFORT));
        push_reasoning_effort(prompt, budget);
    } else if turn.role == "system" {
        prompt.push_control(SYSTEM);
    }
}

/// A system turn: a mid-conversation one carries its own system token; the
/// tools and the response format follow the content.
fn render_system<S: PromptSink>(turn: &Turn<'_>, prompt: &mut S) {
    if turn.index > 0 {
        prompt.push_control(SYSTEM);
    }
    render_system_message(prompt, turn, render_tools);
}

/// A developer turn renders as a user turn; an empty one is refused.
fn render_developer<S: PromptSink>(turn: &Turn<'_>, prompt: &mut S) -> Result<(), DsEncodingError> {
    let content = turn.developer_content()?;
    prompt.push_control(USER);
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
fn render_user<S: PromptSink>(turn: &Turn<'_>, prompt: &mut S) {
    prompt.push_control(USER);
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
fn push_content_block<S: PromptSink>(prompt: &mut S, block: &Value) {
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
            prompt.push_str("]");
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

/// An assistant turn: its reasoning closed by the think-end token (in
/// thinking mode, kept after the last user turn or everywhere when thinking
/// is not dropped, never for a task output), its content, its tool calls
/// block, and the end token unless `wo_eos` or `suppress_eos`.
fn render_assistant<S: PromptSink>(
    turn: &Turn<'_>,
    messages: &[Value],
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    suppress_eos: bool,
    prompt: &mut S,
) {
    // A task output: the previous message named a task.
    let prev_has_task = turn.index >= 1
        && field(&messages[turn.index - 1], "task").is_some_and(|task| !task.is_null());
    if thinking_mode == ThinkingMode::Thinking
        && !prev_has_task
        && (!drop_thinking || after_last_user(turn.index, last_user_idx))
    {
        push_grounding_text(prompt, turn.reasoning_content);
        prompt.push_control(THINKING_END);
    }
    push_grounding_text(prompt, turn.content);
    if let Some(tool_calls) = &turn.tool_calls {
        if let Some(buf) = prompt.marked_buf() {
            push_tool_calls_block(buf, tool_calls, false);
        } else {
            let mut hold = PromptScratchHold::take();
            push_tool_calls_block(hold.buf(), tool_calls, false);
            prompt.push_marked(&hold);
        }
    }
    if !turn.wo_eos() && !suppress_eos {
        prompt.push_control(EOS);
    }
}

/// The tool calls block after a blank line, written onto the end of
/// `prompt`: each call's invoke tags around its DSML arguments, inside the
/// dialect's block tags. With `openai`, `tool_calls` is the request's own
/// list and each call's `function` holds its name and arguments (a call
/// without one is skipped, as `tool_calls_from_openai_format` skips it).
fn push_tool_calls_block(prompt: &mut String, tool_calls: &[Value], openai: bool) {
    prompt.extend(["\n\n<", DSML, TOOL_CALLS_BLOCK_NAME, ">\n"]);
    let mut emitted = 0usize;
    for tool_call in tool_calls {
        let Some(tc) = (if openai {
            field(tool_call, "function")
        } else {
            Some(tool_call)
        }) else {
            continue;
        };
        if emitted > 0 {
            prompt.push('\n');
        }
        emitted += 1;
        let name = text(tc, "name");
        let arguments = field(tc, "arguments").unwrap_or(&Value::Null);
        prompt.extend(["<", DSML, DSML_TAGS.invoke, " name=\"", name, "\">\n"]);
        push_arguments_dsml(prompt, arguments, &DSML_TAGS);
        prompt.extend(["\n</", DSML, DSML_TAGS.invoke, ">"]);
    }
    prompt.extend(["\n</", DSML, TOOL_CALLS_BLOCK_NAME, ">"]);
}

/// What follows the turn: nothing when a next message exists and is not an
/// assistant or latest-reminder turn; otherwise (the last turn included: the
/// generation prompt) a task's token (the action task behind the assistant
/// header and a think token); else, after a user, developer or
/// mid-conversation system turn, the assistant header and the think token
/// that opens the reasoning (thinking mode, kept at or after the last user
/// turn or everywhere when thinking is not dropped) or closes it.
fn push_transition<S: PromptSink>(
    turn: &Turn<'_>,
    messages: &[Value],
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    prompt: &mut S,
) -> Result<(), DsEncodingError> {
    if let Some(next) = messages.get(turn.index + 1) {
        if !matches!(text(next, "role"), "assistant" | "latest_reminder") {
            return Ok(());
        }
    }
    let task = field(turn.msg, "task").filter(|task| !task.is_null());
    if let Some(task) = task {
        let task = task.as_str().unwrap_or("");
        let sp_token =
            task_sp_token(task).ok_or_else(|| DsEncodingError::InvalidTask(task.to_string()))?;
        if task == "action" {
            prompt.push_control(ASSISTANT);
            prompt.push_control(if thinking_mode == ThinkingMode::Thinking {
                THINKING_START
            } else {
                THINKING_END
            });
        }
        prompt.push_control(sp_token);
    } else if matches!(turn.role, "user" | "developer") || (turn.role == "system" && turn.index > 0)
    {
        prompt.push_control(ASSISTANT);
        let opens_thinking = thinking_mode == ThinkingMode::Thinking
            && (!drop_thinking || at_or_after_last_user(turn.index, last_user_idx));
        prompt.push_control(if opens_thinking {
            THINKING_START
        } else {
            THINKING_END
        });
    }
    Ok(())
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
/// omitted because SMG always renders from scratch.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "public API mirrors the documented Rust signature with a borrow"
)]
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<String, DsEncodingError> {
    let m = Cow::Borrowed(messages);
    render_messages(m, None, None, thinking_mode, *params, false)
        .map(|(marked, _)| marks::strip(&marked).into_owned())
}

struct PreparedMessages<'a> {
    full_messages: Cow<'a, [Value]>,
    /// Caller's raw unstripped tools; only rendered via `resolve_request_tools_schemas`.
    request_tools: Option<&'a [Value]>,
    carrier_rank: usize,
    last_user_idx: Option<usize>,
    continued_final_message: bool,
    effective_drop_thinking: bool,
    needs_marked: bool,
}

/// What the direct path's scan found about client marks in the request messages,
/// handed to `prepare_messages` so they are never scanned twice. `Clean` skips the
/// strip, so it holds only for the exact slice `slice_carries_marks` cleared, with
/// nothing inserted after the scan (today `render_v41_direct` returns `Unknown` when a
/// request `response_format` is set; an inserted one would otherwise keep its marks).
#[derive(Clone, Copy, PartialEq, Eq)]
enum MarksState {
    Unknown,
    Clean,
    Dirty,
}

/// Outcome of attempting the direct-span path before falling back to preprocessing.
enum DirectOutcome {
    Done(V41Render),
    Fallback(MarksState),
}

/// Non-generic V4.1 preprocessing shared by marked-string and direct-span sinks;
/// reuses a prior [`MarksState`] scan result to avoid scanning marks twice.
fn prepare_messages<'a>(
    mut messages: Cow<'a, [Value]>,
    request_tools: Option<&'a [Value]>,
    request_response_format: Option<Value>,
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    continue_final_message: bool,
    marks_state: MarksState,
) -> Result<PreparedMessages<'a>, DsEncodingError> {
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
    // The engine's renderer hands the conversation to this encoder with a
    // `developer` message as written (its developer-to-system rewrite belongs
    // to its template path, which this encoder never takes), so the vendor
    // encoding's own rules apply: dropped before the last user-like turn with
    // the thinking (unless it holds an image, see `holds_image`), a user turn
    // otherwise.
    let mut full_messages: Cow<'_, [Value]> = match (marks_state, messages) {
        (MarksState::Clean, m) => m,
        (MarksState::Dirty, m) => Cow::Owned(marks::strip_slice(&m)),
        (MarksState::Unknown, Cow::Owned(owned)) => Cow::Owned(marks::into_without_marks(owned)),
        (MarksState::Unknown, Cow::Borrowed(slice)) => marks::without_marks(slice),
    };
    let continued_final_message = continue_final_message
        && full_messages
            .last()
            .is_some_and(|m| text(m, "role") == "assistant");
    let (need_rewrite, mut needs_marked) = image_messages_need_rewrite(&full_messages)?;
    if need_rewrite {
        let (rewritten, needs_marked_after) = process_image_messages(full_messages.into_owned())?;
        full_messages = Cow::Owned(rewritten);
        needs_marked |= needs_marked_after;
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
    let mut last_user_idx = find_last_turn_index(&full_messages);
    if thinking_mode == ThinkingMode::Thinking
        && effective_drop_thinking
        && drop_thinking_would_change_keeping(
            &full_messages,
            last_user_idx,
            KEPT_ROLES,
            holds_image,
        )
    {
        full_messages = Cow::Owned(drop_thinking_messages_keeping(
            full_messages.into_owned(),
            last_user_idx,
            KEPT_ROLES,
            holds_image,
        ));
        last_user_idx = find_last_turn_index(&full_messages);
    }
    Ok(PreparedMessages {
        full_messages,
        request_tools,
        carrier_rank,
        last_user_idx,
        continued_final_message,
        effective_drop_thinking,
        needs_marked,
    })
}

fn render_prepared<S: PromptSink>(
    prepared: PreparedMessages<'_>,
    prepared_tools: Option<&PreparedTools>,
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    sink: &mut S,
) -> Result<(), DsEncodingError> {
    let PreparedMessages {
        full_messages,
        request_tools,
        carrier_rank,
        last_user_idx,
        continued_final_message,
        effective_drop_thinking,
        needs_marked: _,
    } = prepared;
    if params.add_default_bos_token {
        sink.push_control(BOS);
    }
    let carrier = request_tools.and_then(|_| {
        full_messages
            .iter()
            .enumerate()
            .filter(|(_, m)| text(m, "role") == "system")
            .nth(carrier_rank)
            .map(|(index, _)| index)
    });
    let carried = request_tools.map(|tools| (tools, prepared_tools));
    let last_idx = full_messages.len().saturating_sub(1);
    for idx in 0..full_messages.len() {
        render_message(
            sink,
            idx,
            &full_messages,
            carried.as_ref().filter(|_| carrier == Some(idx)),
            thinking_mode,
            effective_drop_thinking,
            last_user_idx,
            params.reasoning_effort,
            params.effort_table,
            continued_final_message && idx == last_idx,
        )?;
    }
    Ok(())
}

const WRAP: usize = marks::START.len_utf8() + marks::END.len_utf8();
const TURN_CONTROLS: usize = 3;
const TURN_BYTES: usize = USER.len() + ASSISTANT.len() - 2 * WRAP + THINKING_END_TOKEN.len();
const SYSTEM_BYTES: usize = SYSTEM.len() - WRAP;
const TOOL_RESULT_OPEN: &str = "<tool_result>";
const TOOL_RESULT_CLOSE: &str = "</tool_result>";
const TOOL_RESULT_TAG_BYTES: usize = TOOL_RESULT_OPEN.len() + TOOL_RESULT_CLOSE.len();
/// Outer DSML block open and close bytes emitted once per block in `push_tool_calls_block`.
const TOOL_CALLS_BLOCK_BYTES: usize =
    "\n\n<".len() + DSML_TOKEN.len() * 2 + TOOL_CALLS_BLOCK_NAME.len() * 2 + ">\n\n</>".len();
/// Outer DSML block open and close control spans emitted once per block.
const TOOL_CALLS_BLOCK_CONTROLS: usize = 2;
/// Per-call byte allowance for DSML invoke/parameter wrapper tags and JSON-to-DSML overhead.
const TOOL_CALL_BYTES: usize = 256;
/// Control-span slots reserved per tool call and for the V4.1 tools header section.
const TOOL_CALL_CONTROLS: usize = 16;
/// Byte length of V4.1's rendered tools header plus its leading blank line (`\n\n`).
const TOOLS_HEAD_BYTES: usize = 886;

/// Charges user-turn overhead per message plus thinking-prefix bounds to cover
/// plain chat and thinking history without role scans; tool schemas and blocks
/// grow on demand.
fn base_span_capacity(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    prefix_reserve: usize,
) -> (usize, usize) {
    let effort_prefix =
        usize::from(!messages.is_empty() && thinking_mode == ThinkingMode::Thinking);
    let content_bytes = messages.iter().fold(0usize, |acc, m| {
        acc.saturating_add(text(m, "content").len())
            .saturating_add(TURN_BYTES)
    });
    let add_bos = usize::from(params.add_default_bos_token);
    let bytes = prefix_reserve
        .saturating_add(add_bos * BOS_TOKEN.len())
        .saturating_add(effort_prefix * (SYSTEM_BYTES + REASONING_EFFORT_TEMPLATE.len()))
        .saturating_add(content_bytes);
    let controls = add_bos
        .saturating_add(effort_prefix)
        .saturating_add(messages.len().saturating_mul(TURN_CONTROLS));
    (bytes, controls)
}

/// [`encode_messages`] with the renderer's own control tokens marked (see `marks`).
/// Returns `(marked, continued_final_message)`, where the flag reports whether
/// `continue_final_message` suppressed EOS on a rendered trailing assistant turn.
/// Request strings lose client marks before rendering.
pub(crate) fn render_messages(
    messages: Cow<'_, [Value]>,
    request_tools: Option<&[Value]>,
    request_response_format: Option<Value>,
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    continue_final_message: bool,
) -> Result<(PromptScratchHold, bool), DsEncodingError> {
    let prepared = prepare_messages(
        messages,
        request_tools,
        request_response_format,
        thinking_mode,
        params,
        continue_final_message,
        MarksState::Unknown,
    )?;
    let continued = prepared.continued_final_message;
    let mut scratch = PromptScratchHold::take();
    render_prepared(prepared, None, thinking_mode, params, scratch.buf())?;
    Ok((scratch, continued))
}

/// Outcome of [`render_v41_with_prepared`]: direct spans for non-image prompts,
/// or a marked scratch buffer for image / `content_blocks` prompts, from one
/// preprocessing pass.
pub(crate) enum V41Render {
    Direct {
        spans: SpanPrompt,
        continued_final_message: bool,
    },
    Marked {
        marked: PromptScratchHold,
        continued_final_message: bool,
    },
}

/// Borrows single-string/part text length or all-text multi-part joined length;
/// `None` means a non-text part needs flattening.
#[inline]
fn borrow_text_len(content: Option<&Value>) -> Option<usize> {
    match content {
        Some(Value::String(s)) => Some(s.len()),
        Some(Value::Array(p)) if !p.is_empty() => {
            let mut total = (p.len() - 1).saturating_mul(2);
            for part in p {
                if !is_text_part_type(text(part, "type")) {
                    return None;
                }
                total = total.saturating_add(text(part, "text").len());
            }
            Some(total)
        }
        _ => Some(0),
    }
}

#[inline]
fn push_direct_content(
    spans: &mut SpanPrompt,
    content: Option<&Value>,
    grounding: bool,
) -> Result<(), DsEncodingError> {
    let push = |spans: &mut SpanPrompt, s: &str| {
        if grounding {
            push_grounding_text(spans, s);
        } else {
            spans.push_str(s);
        }
    };
    match content {
        Some(Value::String(s)) => push(spans, s),
        Some(Value::Array(p)) => {
            for (i, part) in p.iter().enumerate() {
                let s = text(part, "text");
                if contains_image_placeholder(s) {
                    return Err(DsEncodingError::PlaceholderInText);
                }
                if i > 0 {
                    spans.push_str("\n\n");
                }
                push(spans, s);
            }
        }
        _ => {}
    }
    Ok(())
}

#[inline]
fn tool_call_id_str(tc: &Value) -> Option<&str> {
    field(tc, "id").and_then(Value::as_str).or_else(|| {
        field(tc, "function")
            .and_then(|f| field(f, "id"))
            .and_then(Value::as_str)
    })
}

fn build_tool_call_order(tcs: &[Value]) -> HashMap<&str, usize> {
    let mut map = HashMap::with_capacity(tcs.len());
    for (i, tc) in tcs.iter().enumerate() {
        if let Some(id) = tool_call_id_str(tc) {
            #[cfg(test)]
            tests::V41_TOOL_ORD_OPS.with(|c| c.set(c.get() + 1));
            map.insert(id, i);
        }
    }
    map
}

#[inline]
fn lookup_tool_call_ord(map: &HashMap<&str, usize>, tid: Option<&Value>) -> usize {
    #[cfg(test)]
    tests::V41_TOOL_ORD_OPS.with(|c| c.set(c.get() + 1));
    match tid {
        None => map.get("").copied().unwrap_or(0),
        Some(Value::String(s)) => map.get(s.as_str()).copied().unwrap_or(0),
        Some(_) => 0,
    }
}

#[inline]
fn renders_reasoning(thinking: bool, drop_t: bool, idx: usize, last_user: Option<usize>) -> bool {
    thinking && (!drop_t || after_last_user(idx, last_user))
}

/// Two-pass V4.1 direct-span path (eligibility/sizing, then emission) for text, multi-part
/// all-text, and in-order `user`/`tool` turns. Must match `prepare_messages` + `render_prepared`
/// on every accepted conversation (`direct_4000_conversations_cover_all_shapes_and_wo_eos` checks
/// parity). Hands its mark-scan outcome to fallback so `prepare_messages` never re-scans marks.
#[expect(clippy::too_many_arguments)]
fn render_v41_direct(
    messages: &[Value],
    req_tools: Option<&[Value]>,
    prepared_tools: Option<&PreparedTools>,
    has_rf: bool,
    mode: ThinkingMode,
    params: EncodeParams,
    continue_final: bool,
    prefix_reserve: usize,
) -> Result<DirectOutcome, DsEncodingError> {
    if has_rf
        || (req_tools.is_some() && messages.first().is_none_or(|m| text(m, "role") != "system"))
    {
        return Ok(DirectOutcome::Fallback(MarksState::Unknown));
    }
    if marks::slice_carries_marks(messages) {
        return Ok(DirectOutcome::Fallback(MarksState::Dirty));
    }
    let thinking = mode == ThinkingMode::Thinking;
    let drop_t = params.drop_thinking && req_tools.is_none();
    let (mut last_user, mut prev, mut bytes, mut reasoning_bytes, mut ctrls, mut turns) =
        (None, "", 0usize, 0usize, 0usize, 0usize);
    let (mut run_has_user, mut run_tools, mut prev_tool_ord) = (false, 0usize, 0usize);
    let mut prev_asst_tcs: Option<(&[Value], bool)> = None;
    let mut prev_asst_ord: Option<HashMap<&str, usize>> = None;
    let mut first_tool_id: Option<&Value> = None;
    for (idx, msg) in messages.iter().enumerate() {
        let role = text(msg, "role");
        let sys0 = role == "system" && idx == 0;
        let bad = !msg.is_object()
            || !(sys0 || matches!(role, "user" | "assistant" | "tool"))
            || field(msg, "content_blocks").is_some_and(Value::is_array)
            || field(msg, "tools").is_some_and(truthy)
            || field(msg, "response_format").is_some_and(truthy)
            || field(msg, "task").is_some_and(|v| !v.is_null());
        let content = field(msg, "content");
        let Some(txt_len) = (!bad).then(|| borrow_text_len(content)).flatten() else {
            return Ok(DirectOutcome::Fallback(MarksState::Clean));
        };
        if role == "tool"
            && content.is_some_and(|v| !matches!(v, Value::String(_) | Value::Array(_)))
        {
            return Ok(DirectOutcome::Fallback(MarksState::Clean));
        }
        bytes = bytes.saturating_add(txt_len);
        if matches!(role, "user" | "tool") {
            if matches!(prev, "user" | "tool") {
                bytes = bytes.saturating_add(2);
            } else {
                turns += 1;
            }
            if role == "user" {
                run_has_user = true;
                last_user = Some(idx);
                if drop_t {
                    reasoning_bytes = 0;
                }
            } else {
                bytes = bytes.saturating_add(TOOL_RESULT_TAG_BYTES);
                run_tools += 1;
                if let Some((tcs, true)) = prev_asst_tcs {
                    let tid = field(msg, "tool_call_id");
                    if run_tools == 1 {
                        first_tool_id = tid;
                    } else {
                        let map = prev_asst_ord.get_or_insert_with(|| build_tool_call_order(tcs));
                        if run_tools == 2 {
                            prev_tool_ord = lookup_tool_call_ord(map, first_tool_id);
                        }
                        let ord = lookup_tool_call_ord(map, tid);
                        if ord < prev_tool_ord {
                            return Ok(DirectOutcome::Fallback(MarksState::Clean));
                        }
                        prev_tool_ord = ord;
                    }
                }
                if run_has_user {
                    last_user = Some(idx);
                }
            }
        } else {
            turns += 1;
            run_has_user = false;
            run_tools = 0;
            prev_tool_ord = 0;
            if role == "assistant" {
                if thinking {
                    reasoning_bytes = reasoning_bytes.saturating_add(
                        field(msg, "reasoning_content")
                            .and_then(Value::as_str)
                            .map_or(0, str::len),
                    );
                }
                if let Some(tcs) = field(msg, "tool_calls").and_then(Value::as_array) {
                    let (mut any_id, mut has_fn) = (false, false);
                    for c in tcs {
                        any_id |= tool_call_id_str(c).is_some();
                        if let Some(f) = field(c, "function") {
                            has_fn = true;
                            let a = field(f, "arguments")
                                .and_then(Value::as_str)
                                .map_or(0, str::len);
                            bytes = bytes
                                .saturating_add(text(f, "name").len())
                                .saturating_add(a.saturating_mul(2))
                                .saturating_add(TOOL_CALL_BYTES);
                            ctrls = ctrls.saturating_add(TOOL_CALL_CONTROLS);
                        }
                    }
                    if has_fn {
                        bytes = bytes.saturating_add(TOOL_CALLS_BLOCK_BYTES);
                        ctrls = ctrls.saturating_add(TOOL_CALLS_BLOCK_CONTROLS);
                    }
                    prev_asst_tcs = Some((tcs.as_slice(), any_id));
                    prev_asst_ord = None;
                }
            }
        }
        prev = role;
    }
    bytes = bytes.saturating_add(reasoning_bytes);
    let resolved = req_tools.map(|t| resolve_request_tools_schemas(t, prepared_tools));
    let schemas = resolved.as_deref();
    let continued = continue_final && prev == "assistant";
    let (add_bos, effort) = (
        usize::from(params.add_default_bos_token),
        usize::from(!messages.is_empty() && thinking),
    );
    let tres = schemas.filter(|s| !s.is_empty()).map_or(0, |s| {
        s.len()
            .saturating_add(V4_TOOLS_TAIL.len() + TOOLS_HEAD_BYTES)
    });
    let hdr = prefix_reserve.saturating_add(
        add_bos * BOS_TOKEN.len() + effort * (SYSTEM_BYTES + REASONING_EFFORT_TEMPLATE.len()),
    );
    let cap = hdr
        .saturating_add(bytes)
        .saturating_add(tres)
        .saturating_add(turns.saturating_mul(TURN_BYTES));
    let ctrl_cap = add_bos
        .saturating_add(effort)
        .saturating_add(turns.saturating_mul(TURN_CONTROLS))
        .saturating_add(ctrls)
        .saturating_add(usize::from(tres > 0).saturating_mul(TOOL_CALL_CONTROLS));
    let mut spans = SpanPrompt::with_capacity(cap, ctrl_cap);
    if params.add_default_bos_token {
        spans.push_control(BOS);
    }
    let budget = params
        .effort_table
        .budget(params.reasoning_effort.unwrap_or(DEFAULT_REASONING_EFFORT));
    let mut prev_role = "";
    for (idx, msg) in messages.iter().enumerate() {
        let (role, content, reasoning) = (
            text(msg, "role"),
            field(msg, "content"),
            field(msg, "reasoning_content"),
        );
        validate_no_image_sp_tokens(content, reasoning)?;
        if idx == 0 && (thinking || role == "system") {
            spans.push_control(SYSTEM);
            if thinking {
                push_reasoning_effort(&mut spans, budget);
            }
        }
        match role {
            "system" => {
                push_direct_content(&mut spans, content, false)?;
                if let Some(s) = schemas {
                    push_tools_schemas(&mut spans, s);
                }
            }
            "user" | "tool" => {
                if matches!(prev_role, "user" | "tool") {
                    spans.push_str("\n\n");
                } else {
                    spans.push_control(USER);
                }
                if role == "tool" {
                    spans.push_str(TOOL_RESULT_OPEN);
                }
                push_direct_content(&mut spans, content, false)?;
                if role == "tool" {
                    spans.push_str(TOOL_RESULT_CLOSE);
                }
            }
            _ => {
                if renders_reasoning(thinking, drop_t, idx, last_user) {
                    push_grounding_text(&mut spans, text(msg, "reasoning_content"));
                    spans.push_control(THINKING_END);
                }
                push_direct_content(&mut spans, content, true)?;
                if let Some(tcs) = field(msg, "tool_calls").and_then(Value::as_array) {
                    if tcs.iter().any(|c| field(c, "function").is_some()) {
                        let mut hold = PromptScratchHold::take();
                        push_tool_calls_block(hold.buf(), tcs, true);
                        spans.push_marked(&hold);
                    }
                }
                if field(msg, "wo_eos").and_then(Value::as_bool) != Some(true)
                    && !(continued && idx + 1 == messages.len())
                {
                    spans.push_control(EOS);
                }
            }
        }
        if matches!(role, "user" | "tool") {
            let next_role = messages.get(idx + 1).map(|n| text(n, "role"));
            if !matches!(next_role, Some("user" | "tool"))
                && next_role.is_none_or(|r| r == "assistant")
            {
                spans.push_control(ASSISTANT);
                spans.push_control(
                    if thinking && (!drop_t || at_or_after_last_user(idx, last_user)) {
                        THINKING_START
                    } else {
                        THINKING_END
                    },
                );
            }
        }
        prev_role = role;
    }
    #[cfg(test)]
    {
        tests::V41_SPAN_CALLS.with(|c| c.set(c.get() + 1));
        tests::V41_FAST_DIRECT_CALLS.with(|c| c.set(c.get() + 1));
    }
    debug_assert!(!marks::has_marks(spans.text()));
    Ok(DirectOutcome::Done(V41Render::Direct {
        spans,
        continued_final_message: continued,
    }))
}

/// V4.1 renderer: tries the two-pass direct-span path [`render_v41_direct`] first,
/// falling back to [`prepare_messages`] + `render_prepared` when refused, and
/// consulting `prepared_tools`'s shared DeepSeek tool-schema cache on both paths.
#[expect(clippy::too_many_arguments)]
pub(crate) fn render_v41_with_prepared(
    messages: Cow<'_, [Value]>,
    request_tools: Option<&[Value]>,
    prepared_tools: Option<&PreparedTools>,
    request_response_format: Option<Value>,
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    continue_final_message: bool,
    prefix_reserve: usize,
) -> Result<V41Render, DsEncodingError> {
    let marks_state = match render_v41_direct(
        &messages,
        request_tools.filter(|t| !t.is_empty()),
        prepared_tools,
        request_response_format.as_ref().is_some_and(truthy),
        thinking_mode,
        params,
        continue_final_message,
        prefix_reserve,
    )? {
        DirectOutcome::Done(direct) => return Ok(direct),
        DirectOutcome::Fallback(ms) => ms,
    };
    let prepared = prepare_messages(
        messages,
        request_tools,
        request_response_format,
        thinking_mode,
        params,
        continue_final_message,
        marks_state,
    )?;
    let continued_final_message = prepared.continued_final_message;
    if prepared.needs_marked {
        #[cfg(test)]
        tests::V41_MARKED_CALLS.with(|c| c.set(c.get() + 1));
        let mut scratch = PromptScratchHold::take();
        render_prepared(
            prepared,
            prepared_tools,
            thinking_mode,
            params,
            scratch.buf(),
        )?;
        return Ok(V41Render::Marked {
            marked: scratch,
            continued_final_message,
        });
    }
    #[cfg(test)]
    tests::V41_SPAN_CALLS.with(|c| c.set(c.get() + 1));
    let (bytes, controls) = base_span_capacity(
        &prepared.full_messages,
        thinking_mode,
        params,
        prefix_reserve,
    );
    let mut spans = SpanPrompt::with_capacity(bytes, controls);
    render_prepared(prepared, prepared_tools, thinking_mode, params, &mut spans)?;
    debug_assert!(!marks::has_marks(spans.text()));
    Ok(V41Render::Direct {
        spans,
        continued_final_message,
    })
}

#[cfg(test)]
pub(crate) fn render_v41(
    messages: Cow<'_, [Value]>,
    request_tools: Option<&[Value]>,
    request_response_format: Option<Value>,
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    continue_final_message: bool,
    prefix_reserve: usize,
) -> Result<V41Render, DsEncodingError> {
    render_v41_with_prepared(
        messages,
        request_tools,
        None,
        request_response_format,
        thinking_mode,
        params,
        continue_final_message,
        prefix_reserve,
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
pub(crate) mod tests {
    use serde_json::{json, Value};

    thread_local! {
        pub(crate) static V41_SPAN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub(crate) static V41_FAST_DIRECT_CALLS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
        pub(crate) static V41_MARKED_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        pub(crate) static V41_TOOL_ORD_OPS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    use super::{
        super::deepseek_common::{
            object_arguments_render_one_parameter_per_key_through, USER_SP_TOKEN,
        },
        *,
    };
    use crate::chat_template::{
        developer_messages_as_system, NativeToolsFormat, MAX_NATIVE_TOOLS_TEXT_BYTES,
    };

    pub(crate) fn v41_span_calls() -> usize {
        V41_SPAN_CALLS.with(std::cell::Cell::get)
    }

    fn v41_fast_direct_calls() -> usize {
        V41_FAST_DIRECT_CALLS.with(std::cell::Cell::get)
    }

    pub(crate) fn v41_marked_calls() -> usize {
        V41_MARKED_CALLS.with(std::cell::Cell::get)
    }

    #[expect(clippy::too_many_arguments, reason = "test helper")]
    fn assert_v41_spans_match_flatten(
        label: &str,
        msgs: &[Value],
        tools: Option<&[Value]>,
        response_format: Option<Value>,
        mode: ThinkingMode,
        p: EncodeParams,
        continue_final_message: bool,
        prefix_reserve: usize,
    ) -> SpanPrompt {
        let v_before = v41_span_calls();
        let d_before = marks::DIRECT_SPAN_CALLS.with(std::cell::Cell::get);
        let f_before = marks::FLATTEN_CALLS.with(std::cell::Cell::get);
        let V41Render::Direct {
            spans,
            continued_final_message: continued,
        } = render_v41(
            Cow::Borrowed(msgs),
            tools,
            response_format.clone(),
            mode,
            p,
            continue_final_message,
            prefix_reserve,
        )
        .unwrap_or_else(|e| panic!("{label}: render_v41 failed: {e}"))
        else {
            panic!("{label}: render_v41 unexpectedly took marked path");
        };
        let want_continued = continue_final_message
            && marks::without_marks(msgs)
                .last()
                .is_some_and(|m| text(m, "role") == "assistant");
        assert_eq!(continued, want_continued, "{label}: continued mismatch");
        assert_eq!(v41_span_calls() - v_before, 1, "{label}: V41_SPAN_CALLS");
        assert_eq!(
            marks::DIRECT_SPAN_CALLS.with(std::cell::Cell::get) - d_before,
            1,
            "{label}: DIRECT_SPAN_CALLS"
        );
        assert_eq!(
            marks::FLATTEN_CALLS.with(std::cell::Cell::get),
            f_before,
            "{label}: render_v41 direct path must not call flatten"
        );

        let (marked, marked_continued) = render_messages(
            Cow::Borrowed(msgs),
            tools,
            response_format.clone(),
            mode,
            p,
            continue_final_message,
        )
        .unwrap_or_else(|e| panic!("{label}: render_messages failed: {e}"));
        assert_eq!(continued, marked_continued, "{label}: continued mismatch");
        let ref_marked = if want_continued {
            let mut owned = msgs.to_vec();
            if let Some(last) = owned.last_mut() {
                if let Cow::Owned(mut stripped) = marks::without_marks(std::slice::from_ref(last)) {
                    *last = stripped.swap_remove(0);
                }
                if let Some(obj) = last.as_object_mut() {
                    obj.insert("wo_eos".into(), json!(true));
                }
            }
            let (marked_out, ref_cont) =
                render_messages(Cow::Owned(owned), tools, response_format, mode, p, false)
                    .unwrap_or_else(|e| panic!("{label}: stamped ref failed: {e}"));
            assert!(!ref_cont, "{label}: stamped ref must not set continued");
            marked_out
        } else {
            let (marked_out, ref_cont) =
                render_messages(Cow::Borrowed(msgs), tools, response_format, mode, p, false)
                    .unwrap_or_else(|e| panic!("{label}: unstamped ref failed: {e}"));
            assert!(!ref_cont, "{label}: unstamped ref must not set continued");
            marked_out
        };
        assert_eq!(
            &*marked, &*ref_marked,
            "{label}: marked road disagreed with independent wo_eos reference"
        );
        let (flat_text, flat_controls) = marks::flatten(&ref_marked).expect(label);
        assert_eq!(spans.text(), flat_text, "{label}: text mismatch");
        assert_eq!(
            spans.controls(),
            flat_controls,
            "{label}: controls mismatch"
        );
        assert_eq!(
            marks::segments_from_spans(spans.text(), spans.controls()),
            marks::segments(&marked).expect(label),
            "{label}: segments mismatch"
        );
        assert_eq!(
            super::super::ends_with_generation_header_spans(spans.text(), spans.controls()),
            super::super::ends_with_generation_header(&marked),
            "{label}: generation header mismatch"
        );
        assert!(
            !marks::has_marks(spans.text()),
            "{label}: literal mark leaked"
        );
        spans
    }

    #[test]
    fn direct_borrows_fields_by_exact_message_index_and_presizes_tool_schemas() {
        let tc_args = "{\"k\":\"v\"}";
        let msgs = vec![
            json!({"role": "system", "content": [{"type": "text", "text": "SYS-ZERO"}]}),
            json!({"role": "user", "content": [{"type": "text", "text": "USR-ONE"}]}),
            json!({
                "role": "assistant",
                "content": [{"type": "text", "text": "ASST-TWO"}],
                "reasoning_content": "THINK-TWO",
                "tool_calls": [{
                    "type": "function",
                    "function": {"name": "lookup", "arguments": tc_args}
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "c1",
                "content": [{"type": "text", "text": "TOOL-THREE"}]
            }),
            json!({
                "role": "assistant",
                "content": "ASST-FOUR",
                "reasoning_content": "THINK-FOUR"
            }),
            json!({"role": "user", "content": [{"type": "text", "text": "USR-FIVE"}]}),
        ];
        let desc =
            "Detailed tool parameter schema description covering bounds and routing. ".repeat(14);
        let tools: Vec<Value> = (0..4)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("lookup_{i}"),
                        "description": desc,
                        "parameters": {"type": "object"}
                    }
                })
            })
            .collect();
        let fast_before = v41_fast_direct_calls();
        let spans = assert_v41_spans_match_flatten(
            "direct_indexed_tools",
            &msgs,
            Some(&tools),
            None,
            ThinkingMode::Thinking,
            params(Some(ReasoningEffort::High)),
            false,
            0,
        );
        assert_eq!(
            v41_fast_direct_calls(),
            fast_before + 1,
            "borrowed direct path must execute"
        );
        let t = spans.text();
        for (a, b) in [
            ("SYS-ZERO", "USR-ONE"),
            ("USR-ONE", "THINK-TWO"),
            ("THINK-TWO", "ASST-TWO"),
            ("ASST-TWO", "<tool_result>TOOL-THREE</tool_result>"),
            ("TOOL-THREE", "THINK-FOUR"),
            ("THINK-FOUR", "ASST-FOUR"),
            ("ASST-FOUR", "USR-FIVE"),
        ] {
            let pa = t.find(a).expect("first marker");
            let pb = t.find(b).expect("second marker");
            assert!(pa < pb, "{a} must precede {b}");
        }
        assert!(
            spans.text_capacity() >= t.len() && spans.text_capacity() <= t.len() + 1024,
            "presized capacity must hold rendered prompt without doubling: cap={} len={}",
            spans.text_capacity(),
            t.len()
        );
    }

    #[test]
    fn direct_handles_multi_part_and_tool_merges_and_preserves_errors() {
        let solo_multi = vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "part1"},
                {"type": "text", "text": "part2"}
            ]
        })];
        let fast_solo = v41_fast_direct_calls();
        let s_solo = assert_v41_spans_match_flatten(
            "solo_multipart",
            &solo_multi,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), fast_solo + 1);
        assert!(s_solo.text().contains("part1\n\npart2"));

        let multi = vec![
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "part1"},
                    {"type": "text", "text": "part2"}
                ]
            }),
            json!({"role": "user", "content": "merged-user"}),
        ];
        let fast_before = v41_fast_direct_calls();
        let _spans = assert_v41_spans_match_flatten(
            "multipart_and_merge",
            &multi,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(
            v41_fast_direct_calls(),
            fast_before + 1,
            "all-text multi-part and merged user turns must use direct path"
        );
        // Out-of-order parallel tool results with ids must fall back for sorting.
        let ooo_tools = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "second"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "first"}),
        ];
        let fast_ooo = v41_fast_direct_calls();
        let s_ooo = assert_v41_spans_match_flatten(
            "ooo_parallel_tools",
            &ooo_tools,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), fast_ooo);
        assert!(s_ooo.text().find("first").unwrap() < s_ooo.text().find("second").unwrap());
        // Pin direct path (+1) on in-order parallel tools and [user, tool].
        let in_order = vec![
            json!({"role": "user", "content": "go"}),
            json!({"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "first"}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "second"}),
        ];
        let fast_in = v41_fast_direct_calls();
        let _ = assert_v41_spans_match_flatten(
            "in_order_parallel_tools",
            &in_order,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), fast_in + 1);
        let user_tool = vec![
            json!({"role": "user", "content": "check"}),
            json!({"role": "tool", "content": "ok"}),
        ];
        let fast_ut = v41_fast_direct_calls();
        let _ = assert_v41_spans_match_flatten(
            "user_then_tool",
            &user_tool,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), fast_ut + 1);

        // Tool-call-id ordering matrix (absent/null/""/matching/other/number vs call ids).
        let mk_call = |id: Option<&str>, name: &str| {
            let mut m = serde_json::Map::new();
            if let Some(s) = id {
                m.insert("id".into(), json!(s));
            }
            m.insert("type".into(), json!("function"));
            m.insert("function".into(), json!({"name": name, "arguments": "{}"}));
            Value::Object(m)
        };
        let call_layouts: [Vec<Value>; 4] = [
            vec![mk_call(Some("c1"), "a"), mk_call(Some("c2"), "b")],
            vec![mk_call(Some("c1"), "a"), mk_call(Some(""), "b")],
            vec![mk_call(Some("c1"), "a"), mk_call(Some("c1"), "b")],
            vec![mk_call(None, "a"), mk_call(Some("c1"), "b")],
        ];
        let id_kinds: [Option<Value>; 6] = [
            None,
            Some(Value::Null),
            Some(json!("")),
            Some(json!("c1")),
            Some(json!("other")),
            Some(json!(7)),
        ];
        let mut pair_cases = 0usize;
        for tcs in &call_layouts {
            for k1 in &id_kinds {
                for k2 in &id_kinds {
                    let mut t1 = serde_json::Map::new();
                    t1.insert("role".into(), json!("tool"));
                    t1.insert("content".into(), json!("R1"));
                    if let Some(v) = k1 {
                        t1.insert("tool_call_id".into(), v.clone());
                    }
                    let mut t2 = serde_json::Map::new();
                    t2.insert("role".into(), json!("tool"));
                    t2.insert("content".into(), json!("R2"));
                    if let Some(v) = k2 {
                        t2.insert("tool_call_id".into(), v.clone());
                    }
                    let msgs = vec![
                        json!({"role": "assistant", "content": "", "tool_calls": tcs}),
                        Value::Object(t1),
                        Value::Object(t2),
                    ];
                    let _ = assert_v41_spans_match_flatten(
                        "tool_id_pair_matrix",
                        &msgs,
                        None,
                        None,
                        ThinkingMode::Chat,
                        params(None),
                        false,
                        0,
                    );
                    pair_cases += 1;
                }
            }
        }
        assert_eq!(pair_cases, 144);

        // 3-result ordering table (6 perms x 4 user-slot positions = 24 rows) + 2 extra rows.
        let calls3 = vec![
            mk_call(Some("c1"), "a"),
            mk_call(Some("c2"), "b"),
            mk_call(Some("c3"), "c"),
        ];
        let ids3 = ["c1", "c2", "c3"];
        let perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let (mut direct_rows, mut fallback_rows) = (0usize, 0usize);
        for perm in perms {
            for user_slot in [None, Some(0usize), Some(1), Some(2)] {
                let mut msgs =
                    vec![json!({"role": "assistant", "content": "", "tool_calls": calls3})];
                let mut run: Vec<Value> = perm
                    .iter()
                    .map(|&i| {
                        json!({"role": "tool", "tool_call_id": ids3[i], "content": format!("T{i}")})
                    })
                    .collect();
                if let Some(pos) = user_slot {
                    run.insert(pos, json!({"role": "user", "content": "mid"}));
                }
                msgs.extend(run);
                let before = v41_fast_direct_calls();
                let _ = assert_v41_spans_match_flatten(
                    &format!("ord3_{perm:?}_u{user_slot:?}"),
                    &msgs,
                    None,
                    None,
                    ThinkingMode::Chat,
                    params(None),
                    false,
                    0,
                );
                let took_direct = v41_fast_direct_calls() == before + 1;
                assert_eq!(
                    took_direct,
                    perm == [0, 1, 2],
                    "row perm={perm:?} user_slot={user_slot:?}"
                );
                if took_direct {
                    direct_rows += 1;
                } else {
                    fallback_rows += 1;
                }
            }
        }
        assert_eq!(direct_rows, 4);
        assert_eq!(fallback_rows, 20);
        assert_eq!(direct_rows + fallback_rows, 24);

        // Extra row 1: call ids nested under `function.id` (`tool_call_id_str` fallback branch).
        let fn_id_calls = vec![
            json!({"type": "function", "function": {"id": "f1", "name": "a", "arguments": "{}"}}),
            json!({"type": "function", "function": {"id": "f2", "name": "b", "arguments": "{}"}}),
        ];
        let fn_id_ooo = vec![
            json!({"role": "assistant", "content": "", "tool_calls": fn_id_calls}),
            json!({"role": "tool", "tool_call_id": "f2", "content": "S2"}),
            json!({"role": "tool", "tool_call_id": "f1", "content": "S1"}),
        ];
        let before_fn = v41_fast_direct_calls();
        let s_fn = assert_v41_spans_match_flatten(
            "fn_id_ooo",
            &fn_id_ooo,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), before_fn);
        assert!(s_fn.text().find("S1").unwrap() < s_fn.text().find("S2").unwrap());

        // Extra row 2: plain assistant turn between calls and results keeps `prev_asst_tcs`.
        let plain_between = vec![
            json!({"role": "assistant", "content": "", "tool_calls": [
                mk_call(Some("c1"), "a"),
                mk_call(Some("c2"), "b")
            ]}),
            json!({"role": "assistant", "content": "plain note"}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "S2"}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "S1"}),
        ];
        let before_pb = v41_fast_direct_calls();
        let s_pb = assert_v41_spans_match_flatten(
            "plain_assistant_between_calls_and_results",
            &plain_between,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), before_pb);
        assert!(s_pb.text().find("S1").unwrap() < s_pb.text().find("S2").unwrap());

        // Two-round parallel tool calls: second assistant resets `prev_asst_ord` & `prev_asst_tcs`.
        let two_rounds = [
            (
                "two_round_ooo",
                [("d1", "a"), ("d2", "b")],
                [("d2", "S2"), ("d1", "S1")],
                false,
            ),
            (
                "two_round_in_order",
                [("d1", "a"), ("d2", "b")],
                [("d1", "S1"), ("d2", "S2")],
                true,
            ),
            (
                "two_round_reused_rev",
                [("c2", "a"), ("c1", "b")],
                [("c1", "S1"), ("c2", "S2")],
                false,
            ),
        ];
        for (tag, calls2, res2, expect_direct) in two_rounds {
            let msgs = vec![
                json!({"role": "user", "content": "go"}),
                json!({"role": "assistant", "content": "", "tool_calls": [
                    mk_call(Some("c1"), "a"),
                    mk_call(Some("c2"), "b")
                ]}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "R1"}),
                json!({"role": "tool", "tool_call_id": "c2", "content": "R2"}),
                json!({"role": "assistant", "content": "", "tool_calls": [
                    mk_call(Some(calls2[0].0), calls2[0].1),
                    mk_call(Some(calls2[1].0), calls2[1].1)
                ]}),
                json!({"role": "tool", "tool_call_id": res2[0].0, "content": res2[0].1}),
                json!({"role": "tool", "tool_call_id": res2[1].0, "content": res2[1].1}),
            ];
            let before = v41_fast_direct_calls();
            let _ = assert_v41_spans_match_flatten(
                tag,
                &msgs,
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            );
            assert_eq!(
                v41_fast_direct_calls() == before + 1,
                expect_direct,
                "{tag} path mismatch"
            );
        }
        let ph = format!("x{IMAGE_PLACEHOLDER}y");
        let err_cases = [
            vec![json!({"role": "user", "content": [{"type": "text", "text": ph}]})],
            vec![json!({"role": "user", "content": [{"type": "video", "text": "bad"}]})],
            vec![json!({"role": "bogus", "content": "hi"})],
            vec![json!({"role": "developer", "content": ""})],
            vec![json!(42)],
        ];
        for (i, msgs) in err_cases.iter().enumerate() {
            let a = render_v41(
                Cow::Borrowed(msgs),
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            )
            .err()
            .map(|e| e.to_string());
            let b = render_messages(
                Cow::Borrowed(msgs),
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
            )
            .err()
            .map(|e| e.to_string());
            assert_eq!(a, b, "error mismatch on case {i}");
            assert!(a.is_some(), "case {i} must return an error");
        }
        // Tools without a leading system message must raise identical PlaceholderInText errors.
        let dummy_tools = vec![json!({
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}
        })];
        for pos in 0..3usize {
            let mut msgs = vec![
                json!({"role": "user", "content": [{"type": "text", "text": "q"}]}),
                json!({"role": "assistant", "content": [{"type": "text", "text": "a"}]}),
                json!({"role": "user", "content": [{"type": "text", "text": "f"}]}),
            ];
            msgs[pos]["content"][0]["text"] = json!(ph);
            let a = render_v41(
                Cow::Borrowed(&msgs),
                Some(&dummy_tools),
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            )
            .err()
            .map(|e| e.to_string());
            let b = render_messages(
                Cow::Borrowed(&msgs),
                Some(&dummy_tools),
                None,
                ThinkingMode::Chat,
                params(None),
                false,
            )
            .err()
            .map(|e| e.to_string());
            assert_eq!(a, b, "hoisted tools guard error mismatch at pos={pos}");
            assert!(a.is_some(), "pos={pos} must raise PlaceholderInText");
        }
    }

    #[test]
    fn direct_hostile_1mb_and_5000_msgs_bound_capacity() {
        let fast_before = v41_fast_direct_calls();
        let big = "a".repeat(1_048_576);
        let one_mb = vec![json!({"role": "user", "content": [{"type": "text", "text": big}]})];
        let s1 = assert_v41_spans_match_flatten(
            "hostile_1mb",
            &one_mb,
            None,
            None,
            ThinkingMode::Thinking,
            params(None),
            false,
            0,
        );
        assert!(
            s1.text_capacity() <= s1.text().len() + 4096,
            "1MB over-reserved: cap={} len={}",
            s1.text_capacity(),
            s1.text().len()
        );

        let mut many = Vec::with_capacity(5000);
        for i in 0..5000usize {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            many.push(json!({"role": role, "content": [{"type": "text", "text": "hello world"}]}));
        }
        let s2 = assert_v41_spans_match_flatten(
            "hostile_5000",
            &many,
            None,
            None,
            ThinkingMode::Thinking,
            params(None),
            false,
            0,
        );
        assert!(
            s2.text_capacity() <= s2.text().len() * 2,
            "5000-msg over-reserved: cap={} len={}",
            s2.text_capacity(),
            s2.text().len()
        );

        // Discarded 1 MiB reasoning must not inflate capacity in chat or drop_thinking mode.
        let discarded_reasoning = vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "a", "reasoning_content": big}),
            json!({"role": "user", "content": "f"}),
        ];
        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            let sr = assert_v41_spans_match_flatten(
                "discarded_reasoning",
                &discarded_reasoning,
                None,
                None,
                mode,
                params(None),
                false,
                0,
            );
            assert!(
                sr.text_capacity() <= sr.text().len() * 2,
                "discarded reasoning over-reserved ({mode:?}): cap={} len={}",
                sr.text_capacity(),
                sr.text().len()
            );
        }

        // Lone 1 MiB tool result in chat mode must reserve both tool_result tags with 0 reallocs.
        let lone_tool = vec![json!({"role": "tool", "content": big})];
        let st = assert_v41_spans_match_flatten(
            "lone_1mb_tool",
            &lone_tool,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        let expected_tool_cap = BOS_TOKEN.len() + big.len() + TOOL_RESULT_TAG_BYTES + TURN_BYTES;
        assert_eq!(
            st.text_capacity(),
            expected_tool_cap,
            "lone 1MB tool result must not reallocate: cap={} expected={} len={}",
            st.text_capacity(),
            expected_tool_cap,
            st.text().len()
        );

        // 5,000 consecutive one-byte user messages merge into 1 turn (exact cap, 0 reallocs).
        let consec_users: Vec<Value> = (0..5000)
            .map(|_| json!({"role": "user", "content": "a"}))
            .collect();
        let su = assert_v41_spans_match_flatten(
            "consec_5000_users",
            &consec_users,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        let exp_user_cap = BOS_TOKEN.len() + 5000 + 4999 * 2 + TURN_BYTES;
        assert_eq!(su.text_capacity(), exp_user_cap);
        assert_eq!(su.controls().len(), 4);
        assert_eq!(su.control_capacity(), 4);

        // Long consecutive tool run merges into 1 turn with exact cap and 0 reallocs.
        let long_tools: Vec<Value> = (0..2000)
            .map(|_| json!({"role": "tool", "content": "ok"}))
            .collect();
        let slt = assert_v41_spans_match_flatten(
            "consec_2000_tools",
            &long_tools,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        let exp_lt_cap =
            BOS_TOKEN.len() + 2000 * (2 + TOOL_RESULT_TAG_BYTES) + 1999 * 2 + TURN_BYTES;
        assert_eq!(slt.text_capacity(), exp_lt_cap);
        assert_eq!(slt.controls().len(), 4);
        assert_eq!(slt.control_capacity(), 4);

        // Parallel tool calls on a 1 MiB prompt reserve outer block delimiters without regrow.
        let par_msgs = vec![
            json!({"role": "user", "content": big}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{\"a\":1,\"b\":2,\"c\":3}"}
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {"name": "g", "arguments": "{\"a\":1,\"b\":2,\"c\":3,\"d\":4}"}
                    }
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
            json!({"role": "tool", "tool_call_id": "c2", "content": "ok"}),
        ];
        let sp = assert_v41_spans_match_flatten(
            "parallel_calls_1mib_outer_delims",
            &par_msgs,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        let exp_par_cap = BOS_TOKEN.len()
            + big.len()
            + TOOL_CALLS_BLOCK_BYTES
            + (1 + 19 * 2 + TOOL_CALL_BYTES)
            + (1 + 25 * 2 + TOOL_CALL_BYTES)
            + (2 + TOOL_RESULT_TAG_BYTES) * 2
            + 2
            + 3 * TURN_BYTES;
        let exp_par_ctrl =
            1 + 3 * TURN_CONTROLS + 2 * TOOL_CALL_CONTROLS + TOOL_CALLS_BLOCK_CONTROLS;
        assert!(sp.text_capacity() >= sp.text().len());
        assert_eq!(sp.text_capacity(), exp_par_cap);
        assert!(sp.control_capacity() >= sp.controls().len());
        assert_eq!(sp.control_capacity(), exp_par_ctrl);

        // Unemitted tool_calls (empty, no `function`, or non-array) reserve no block space.
        let base_no_tc = vec![
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "ok"}),
        ];
        let b_before = v41_fast_direct_calls();
        let s_base = assert_v41_spans_match_flatten(
            "no_tc_baseline",
            &base_no_tc,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), b_before + 1);
        for (tag, tc_val) in [
            ("empty_tc", json!([])),
            ("no_fn_tc", json!([{"id": "x"}, {"type": "function"}])),
            ("non_array_tc", json!("ignored")),
        ] {
            let mut m = base_no_tc.clone();
            m[1]["tool_calls"] = tc_val;
            let c_before = v41_fast_direct_calls();
            let s_tc = assert_v41_spans_match_flatten(
                tag,
                &m,
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            );
            assert_eq!(v41_fast_direct_calls(), c_before + 1, "{tag} direct hit");
            assert_eq!(
                s_tc.text_capacity(),
                s_base.text_capacity(),
                "{tag} must not reserve unemitted block bytes"
            );
            assert_eq!(
                s_tc.control_capacity(),
                s_base.control_capacity(),
                "{tag} must not reserve unemitted block controls"
            );
        }

        assert_eq!(
            v41_fast_direct_calls(),
            fast_before + 12,
            "all twelve hostile capacity cases must hit direct path"
        );
    }

    #[test]
    fn direct_tool_call_order_check_is_linear_on_hostile_runs() {
        let make_run = |n: usize, mode: u8| -> Vec<Value> {
            let calls: Vec<Value> = (0..n)
                .map(|i| {
                    let id = if mode == 2 {
                        "same".to_string()
                    } else {
                        format!("c{i}")
                    };
                    json!({
                        "id": id,
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"}
                    })
                })
                .collect();
            let mut msgs = Vec::with_capacity(n + 1);
            msgs.push(json!({"role": "assistant", "content": "", "tool_calls": calls}));
            for i in 0..n {
                let tid = match mode {
                    0 => format!("c{i}"),
                    1 => "x".to_string(),
                    _ => "same".to_string(),
                };
                msgs.push(json!({"role": "tool", "tool_call_id": tid, "content": ""}));
            }
            msgs
        };
        for mode in [0u8, 1, 2] {
            let mut ops = [0usize; 2];
            for (slot, n) in [2_000usize, 4_000].into_iter().enumerate() {
                let msgs = make_run(n, mode);
                let ops_before = V41_TOOL_ORD_OPS.with(std::cell::Cell::get);
                let fast_before = v41_fast_direct_calls();
                let _ = assert_v41_spans_match_flatten(
                    "hostile_tool_ord",
                    &msgs,
                    None,
                    None,
                    ThinkingMode::Chat,
                    params(None),
                    false,
                    0,
                );
                assert_eq!(v41_fast_direct_calls(), fast_before + 1);
                ops[slot] = V41_TOOL_ORD_OPS.with(std::cell::Cell::get) - ops_before;
            }
            assert_eq!(ops[0], 4_000, "N=2000 mode={mode}");
            assert_eq!(ops[1], 8_000, "N=4000 mode={mode}");
            assert!(
                ops[1] * 10 <= ops[0] * 22,
                "mode={mode}: N=4000 ops ({}) > 2.2x N=2000 ops ({})",
                ops[1],
                ops[0]
            );
        }
        // Lazy lookup pin: 4,000 calls followed by 0 or 1 tool result builds no lookup map.
        for n_results in [0usize, 1] {
            let mut msgs = make_run(4_000, 0);
            msgs.truncate(1 + n_results);
            let ops_before = V41_TOOL_ORD_OPS.with(std::cell::Cell::get);
            let _ = assert_v41_spans_match_flatten(
                "lazy_no_map",
                &msgs,
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            );
            assert_eq!(
                V41_TOOL_ORD_OPS.with(std::cell::Cell::get) - ops_before,
                0,
                "4,000 calls + {n_results} results must not build lookup map"
            );
        }
    }

    #[test]
    fn direct_response_format_carrying_client_mark_strips_mark_like_reference() {
        let msgs = vec![
            json!({"role": "system", "content": "You are helpful."}),
            json!({"role": "user", "content": "Reply in JSON."}),
        ];
        let marked_rf = json!({
            "type": "json_schema",
            "schema": {"note": format!("pre{}mid{}post", marks::START, marks::END)}
        });
        let fast_before = v41_fast_direct_calls();
        let got = render_v41(
            Cow::Borrowed(&msgs),
            None,
            Some(marked_rf.clone()),
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        )
        .unwrap();
        let (want, want_cont) = render_messages(
            Cow::Borrowed(&msgs),
            None,
            Some(marked_rf),
            ThinkingMode::Chat,
            params(None),
            false,
        )
        .unwrap();
        let V41Render::Direct {
            spans,
            continued_final_message,
        } = got
        else {
            panic!("expected Direct spans from fallback");
        };
        let (wt, wr) = marks::flatten(&want).expect("flatten");
        assert_eq!(spans.text(), wt);
        assert_eq!(spans.controls(), wr.as_slice());
        assert_eq!(continued_final_message, want_cont);
        assert!(!spans.text().contains(marks::START));
        assert!(!spans.text().contains(marks::END));
        assert_eq!(v41_fast_direct_calls(), fast_before);
    }

    #[test]
    fn direct_reordered_marks_with_errors_and_fallbacks_match_prepared() {
        let mark = format!("pre{}post", marks::START);
        let ph = format!("x{IMAGE_PLACEHOLDER}y");
        let split_ph = format!("<｜deep{}seek_image｜>", marks::START);
        let (mut cases, mut ok_cases, mut err_cases) = (0usize, 0usize, 0usize);
        let fast_before = v41_fast_direct_calls();
        for mark_pos in 0..5usize {
            for event_pos in 0..5usize {
                for kind in 0..10usize {
                    let mut msgs = vec![
                        json!({"role": "system", "content": "sys"}),
                        json!({"role": "user", "content": "u1"}),
                        json!({"role": "assistant", "content": "a1"}),
                        json!({"role": "tool", "content": "t1"}),
                        json!({"role": "user", "content": "u2"}),
                    ];
                    if mark_pos != event_pos {
                        msgs[mark_pos]["content"] = json!(mark);
                    } else if kind != 5 {
                        msgs[mark_pos]["_mark"] = json!(mark);
                    } else {
                        msgs[(mark_pos + 1) % 5]["content"] = json!(mark);
                    }
                    match kind {
                        0 => msgs[event_pos]["content"] = json!(ph),
                        1 => msgs[event_pos]["reasoning_content"] = json!(ph),
                        2 => msgs[event_pos]["content"] = json!([{"type": "text", "text": ph}]),
                        3 => msgs[event_pos]["content"] = json!(split_ph),
                        4 => {
                            msgs[event_pos]["content"] = json!([
                                {"type": "text", "text": "p1"},
                                {"type": "text", "text": "p2"}
                            ]);
                        }
                        5 => msgs[event_pos] = json!(42),
                        6 => msgs[event_pos]["role"] = json!("developer"),
                        7 => msgs[event_pos]["content_blocks"] = json!([]),
                        8 => msgs[event_pos]["task"] = json!("action"),
                        _ => {
                            msgs[event_pos]["role"] = json!("tool");
                            let adj = if event_pos + 1 < 5 {
                                event_pos + 1
                            } else {
                                event_pos - 1
                            };
                            msgs[adj]["role"] = json!("tool");
                        }
                    }
                    assert!(marks::slice_carries_marks(&msgs));
                    let got = render_v41(
                        Cow::Borrowed(&msgs),
                        None,
                        None,
                        ThinkingMode::Thinking,
                        params(None),
                        false,
                        0,
                    );
                    let want = render_messages(
                        Cow::Borrowed(&msgs),
                        None,
                        None,
                        ThinkingMode::Thinking,
                        params(None),
                        false,
                    );
                    match (got, want) {
                        (
                            Ok(V41Render::Direct {
                                spans,
                                continued_final_message,
                            }),
                            Ok((w, wc)),
                        ) => {
                            let (wt, wr) = marks::flatten(&w).expect("flatten");
                            assert_eq!(spans.text(), wt, "m={mark_pos} e={event_pos} k={kind}");
                            assert_eq!(spans.controls(), wr.as_slice());
                            assert_eq!(continued_final_message, wc);
                            ok_cases += 1;
                        }
                        (
                            Ok(V41Render::Marked {
                                marked,
                                continued_final_message,
                            }),
                            Ok((w, wc)),
                        ) => {
                            assert_eq!(&*marked, &*w);
                            assert_eq!(continued_final_message, wc);
                            ok_cases += 1;
                        }
                        (Err(ge), Err(we)) => {
                            assert_eq!(
                                ge.to_string(),
                                we.to_string(),
                                "m={mark_pos} e={event_pos} k={kind}"
                            );
                            err_cases += 1;
                        }
                        (g, w) => panic!(
                            "mismatch m={mark_pos} e={event_pos} k={kind}: got={:?} want={:?}",
                            g.err(),
                            w.err()
                        ),
                    }
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 250);
        assert_eq!(ok_cases, 145);
        assert_eq!(err_cases, 105);
        assert_eq!(v41_fast_direct_calls(), fast_before);
    }

    #[test]
    fn non_text_part_types_closed_against_is_text_part_type_and_render_v41() {
        const NON_TEXT: [&str; 9] = [
            "image",
            "image_url",
            "audio",
            "video",
            "refusal",
            "reasoning",
            "tool_use",
            "",
            "extra_text",
        ];
        assert_eq!(NON_TEXT.len(), 9);
        let fast_before = v41_fast_direct_calls();
        for ty in NON_TEXT {
            assert!(!is_text_part_type(ty), "non-text type {ty:?} accepted");
            let msgs = vec![json!({
                "role": "user",
                "content": [{"type": ty, "text": "x"}]
            })];
            let got = render_v41(
                Cow::Borrowed(&msgs),
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            );
            let want = render_messages(
                Cow::Borrowed(&msgs),
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
            );
            match (got, want) {
                (Ok(V41Render::Marked { marked, .. }), Ok((w, _))) => {
                    assert_eq!(&*marked, &*w, "image part {ty:?} mismatch");
                }
                (Err(ge), Err(we)) => {
                    assert_eq!(ge.to_string(), we.to_string(), "err {ty:?}");
                    assert!(matches!(ge, DsEncodingError::UnsupportedContentPart(_)));
                }
                (g, w) => panic!(
                    "unexpected outcome for {ty:?}: got={:?} want={:?}",
                    g.err(),
                    w.err()
                ),
            }
        }
        assert_eq!(v41_fast_direct_calls(), fast_before);
    }

    #[test]
    fn direct_capacity_constants_match_minimal_renders() {
        let no_bos = EncodeParams {
            add_default_bos_token: false,
            ..params(None)
        };
        let V41Render::Direct { spans: u_sp, .. } = render_v41(
            Cow::Owned(vec![json!({"role": "user", "content": ""})]),
            None,
            None,
            ThinkingMode::Chat,
            no_bos,
            false,
            0,
        )
        .unwrap() else {
            panic!("minimal user must hit direct path");
        };
        assert_eq!(TURN_BYTES, u_sp.text().len());
        assert_eq!(TURN_CONTROLS, u_sp.controls().len());

        let V41Render::Direct { spans: s_sp, .. } = render_v41(
            Cow::Owned(vec![json!({"role": "system", "content": ""})]),
            None,
            None,
            ThinkingMode::Chat,
            no_bos,
            false,
            0,
        )
        .unwrap() else {
            panic!("minimal system must hit direct path");
        };
        assert_eq!(SYSTEM_BYTES, s_sp.text().len());

        let V41Render::Direct { spans: t_sp, .. } = render_v41(
            Cow::Owned(vec![json!({"role": "tool", "content": ""})]),
            None,
            None,
            ThinkingMode::Chat,
            no_bos,
            false,
            0,
        )
        .unwrap() else {
            panic!("minimal tool must hit direct path");
        };
        assert_eq!(TOOL_RESULT_TAG_BYTES, t_sp.text().len() - u_sp.text().len());

        let tools = vec![json!({
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}
        })];
        let schema = resolve_request_tools_schemas(&tools, None);
        let V41Render::Direct { spans: th_sp, .. } = render_v41(
            Cow::Owned(vec![json!({"role": "system", "content": ""})]),
            Some(&tools),
            None,
            ThinkingMode::Chat,
            no_bos,
            false,
            0,
        )
        .unwrap() else {
            panic!("minimal system+tools must hit direct path");
        };
        assert_eq!(
            TOOLS_HEAD_BYTES,
            th_sp.text().len() - SYSTEM_BYTES - schema.len() - V4_TOOLS_TAIL.len()
        );

        let mut empty_block = String::new();
        push_tool_calls_block(&mut empty_block, &[], false);
        let (blk_text, blk_ctrls) = marks::flatten(&empty_block).expect("flatten empty block");
        assert_eq!(TOOL_CALLS_BLOCK_BYTES, blk_text.len());
        assert_eq!(TOOL_CALLS_BLOCK_CONTROLS, blk_ctrls.len());
    }

    #[test]
    fn direct_pass2_rejects_image_placeholder_across_roles_positions_and_parts() {
        // Walk the exact token list validated by `validate_no_image_sp_tokens`.
        const SP_TOKENS: [&str; 1] = [IMAGE_PLACEHOLDER];
        assert_eq!(SP_TOKENS.len(), 1);
        let check_err = |msgs: &[Value], tag: &str| {
            assert!(
                !marks::slice_carries_marks(msgs),
                "must be mark-free: {tag}"
            );
            let got = render_v41(
                Cow::Borrowed(msgs),
                None,
                None,
                ThinkingMode::Thinking,
                params(None),
                false,
                0,
            );
            let want = render_messages(
                Cow::Borrowed(msgs),
                None,
                None,
                ThinkingMode::Thinking,
                params(None),
                false,
            );
            let (Err(ge), Err(we)) = (got, want) else {
                panic!("expected matching error on {tag}");
            };
            assert_eq!(ge.to_string(), we.to_string(), "error mismatch on {tag}");
        };
        let make_conv = |role: &str, pos: usize| -> Vec<Value> {
            let mut msgs = vec![
                json!({"role": "user", "content": "u0"}),
                json!({"role": "assistant", "content": "a1"}),
                json!({"role": "user", "content": "u2"}),
            ];
            msgs[pos] = json!({"role": role, "content": "ok"});
            msgs
        };

        let fast_before = v41_fast_direct_calls();
        let (mut str_cases, mut rsn_cases, mut arr_cases) = (0usize, 0usize, 0usize);
        for tok in SP_TOKENS {
            let bad = format!("pre{tok}post");
            // 1. String content across all four accepted roles at first / middle / last position.
            let role_positions: [(&str, &[usize]); 4] = [
                ("system", &[0]),
                ("user", &[0, 1, 2]),
                ("assistant", &[0, 1, 2]),
                ("tool", &[0, 1, 2]),
            ];
            for (role, positions) in role_positions {
                for &pos in positions {
                    let mut msgs = make_conv(role, pos);
                    msgs[pos]["content"] = json!(bad);
                    check_err(&msgs, &format!("str/{role}/{pos}"));
                    str_cases += 1;

                    // 3. Array content with placeholder in each of three text parts.
                    for part_idx in 0..3usize {
                        let mut parts = [
                            json!({"type": "text", "text": "p0"}),
                            json!({"type": "input_text", "text": "p1"}),
                            json!({"type": "output_text", "text": "p2"}),
                        ];
                        parts[part_idx]["text"] = json!(bad);
                        let mut amsgs = make_conv(role, pos);
                        amsgs[pos]["content"] = Value::Array(parts.to_vec());
                        check_err(&amsgs, &format!("arr/{role}/{pos}/p{part_idx}"));
                        arr_cases += 1;
                    }
                }
            }
            // 2. String reasoning_content on accepted messages at first / middle / last position.
            for role in ["assistant", "user"] {
                for pos in 0..3usize {
                    let mut msgs = make_conv(role, pos);
                    msgs[pos]["reasoning_content"] = json!(bad);
                    check_err(&msgs, &format!("rsn/{role}/{pos}"));
                    rsn_cases += 1;
                }
            }
        }
        assert_eq!(str_cases, 10);
        assert_eq!(rsn_cases, 6);
        assert_eq!(arr_cases, 30);
        assert_eq!(str_cases + rsn_cases + arr_cases, 46);
        assert_eq!(v41_fast_direct_calls(), fast_before);
    }

    fn run_v41_direct_sweep(count: usize, seed: u64) -> (usize, usize, usize) {
        let mut rng = seed;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let efforts = [
            None,
            Some(ReasoningEffort::Low),
            Some(ReasoningEffort::Medium),
            Some(ReasoningEffort::High),
            Some(ReasoningEffort::XHigh),
            Some(ReasoningEffort::Max),
            Some(ReasoningEffort::Budget(1)),
            Some(ReasoningEffort::Budget(42)),
            Some(ReasoningEffort::Budget(100)),
        ];
        let roles = [
            "system",
            "user",
            "assistant",
            "tool",
            "developer",
            "unknown",
        ];
        let tools_pool = vec![json!({
            "type": "function",
            "function": {"name": "fn_a", "description": "d", "parameters": {"type": "object"}}
        })];
        let grounding_samples = [
            "<｜ref｜>x<｜/ref｜>",
            "<｜box｜>x<｜/box｜>",
            "<｜point｜>x<｜/point｜>",
            "<｜polygon｜>x<｜/polygon｜>",
        ];
        let rf_obj = json!({"type": "json_object"});
        let fast_start = v41_fast_direct_calls();
        let mut fallback_hits = 0usize;
        let mut grounding_direct_hits = 0usize;
        for _ in 0..count {
            let n = (next() as usize) % 6;
            let mut msgs = Vec::with_capacity(n);
            for i in 0..n {
                let role = if i == 0 && next().is_multiple_of(3) {
                    "system"
                } else {
                    roles[(next() as usize) % roles.len()]
                };
                let mut obj = serde_json::Map::new();
                obj.insert("role".into(), json!(role));
                match next() % 14 {
                    0 => {
                        obj.insert("content".into(), json!("hi"));
                    }
                    1 => {
                        obj.insert("content".into(), json!(""));
                    }
                    2 => {
                        obj.insert("content".into(), Value::Null);
                    }
                    3 => {}
                    4 => {
                        obj.insert("content".into(), json!([{"type": "text", "text": "part"}]));
                    }
                    5 => {
                        obj.insert(
                            "content".into(),
                            json!([{"type": "input_text", "text": "in"}]),
                        );
                    }
                    6 => {
                        obj.insert(
                            "content".into(),
                            json!([{"type": "output_text", "text": "out"}]),
                        );
                    }
                    7 => {
                        obj.insert("content".into(), json!([]));
                    }
                    8 => {
                        obj.insert(
                            "content".into(),
                            json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
                        );
                    }
                    9 => {
                        obj.insert("content".into(), json!([{"type": "image"}]));
                    }
                    10 => {
                        obj.insert(
                            "content".into(),
                            json!([{"type": "text", "text": "t"}, {"type": "image"}]),
                        );
                    }
                    11 => {
                        let g = grounding_samples[(next() as usize) % grounding_samples.len()];
                        if next().is_multiple_of(2) {
                            obj.insert("content".into(), json!(g));
                        } else {
                            obj.insert("content".into(), json!([{"type": "text", "text": g}]));
                        }
                    }
                    12 => {
                        obj.insert("content".into(), json!("x\u{fdd0}mark\u{fdd1}y"));
                    }
                    _ => {
                        if role == "assistant" {
                            let g = grounding_samples[(next() as usize) % grounding_samples.len()];
                            obj.insert("content".into(), json!(g));
                        } else {
                            obj.insert("content".into(), json!(123));
                        }
                    }
                }
                if next().is_multiple_of(5) {
                    obj.insert("name".into(), json!("alice"));
                }
                if next().is_multiple_of(13) {
                    let task = match next() % 3 {
                        0 => json!("action"),
                        1 => json!("query"),
                        _ => json!("bad_task"),
                    };
                    obj.insert("task".into(), task);
                }
                if next().is_multiple_of(17) {
                    obj.insert(
                        "content_blocks".into(),
                        json!([{"type": "text", "text": "blk"}]),
                    );
                }
                if next().is_multiple_of(19) {
                    let tval = if next().is_multiple_of(2) {
                        json!([])
                    } else {
                        Value::Array(tools_pool.clone())
                    };
                    obj.insert("tools".into(), tval);
                }
                if next().is_multiple_of(23) {
                    let rval = if next().is_multiple_of(2) {
                        json!({})
                    } else {
                        rf_obj.clone()
                    };
                    obj.insert("response_format".into(), rval);
                }
                if role == "assistant" && next().is_multiple_of(3) {
                    let r = if next().is_multiple_of(2) {
                        grounding_samples[(next() as usize) % grounding_samples.len()]
                    } else {
                        "thought"
                    };
                    obj.insert("reasoning_content".into(), json!(r));
                }
                if role == "assistant" && next().is_multiple_of(4) {
                    obj.insert("wo_eos".into(), json!(next().is_multiple_of(2)));
                }
                if role == "assistant" && next().is_multiple_of(4) {
                    let tc = match next() % 6 {
                        0 => json!([{
                            "type": "function",
                            "function": {"name": "fn_a", "arguments": "{\"x\":1}"}
                        }]),
                        1 => json!([{
                            "type": "function",
                            "function": {"name": "fn_a", "arguments": {"x": 1}}
                        }]),
                        2 => json!([
                            {
                                "id": "id_1",
                                "type": "function",
                                "function": {"name": "fn_a", "arguments": "{}"}
                            },
                            {"id": "id_2", "type": "function", "function": {"name": "fn_b"}}
                        ]),
                        3 => json!([
                            {"id": "id_1", "type": "function", "function": {"name": "fn_a"}},
                            {"id": "", "type": "function", "function": {"name": "fn_b"}}
                        ]),
                        4 => json!([
                            {"id": "x"},
                            {"type": "function", "function": {"name": "fn_a", "arguments": "{}"}}
                        ]),
                        _ => json!([{"id": "x"}]),
                    };
                    obj.insert("tool_calls".into(), tc);
                }
                if role == "tool" {
                    match next() % 5 {
                        0 => {}
                        1 => {
                            obj.insert("tool_call_id".into(), json!("id_1"));
                        }
                        2 => {
                            obj.insert("tool_call_id".into(), json!("id_2"));
                        }
                        3 => {
                            obj.insert("tool_call_id".into(), json!(""));
                        }
                        _ => {
                            obj.insert("tool_call_id".into(), Value::Null);
                        }
                    }
                }
                msgs.push(Value::Object(obj));
            }
            let mode = if next().is_multiple_of(2) {
                ThinkingMode::Thinking
            } else {
                ThinkingMode::Chat
            };
            let p = EncodeParams {
                add_default_bos_token: !next().is_multiple_of(5),
                drop_thinking: !next().is_multiple_of(3),
                reasoning_effort: efforts[(next() as usize) % efforts.len()],
                effort_table: if next().is_multiple_of(2) {
                    EffortTable::Rescaled
                } else {
                    EffortTable::Original
                },
            };
            let req_tools = next().is_multiple_of(4).then_some(tools_pool.as_slice());
            let req_rf = next().is_multiple_of(11).then(|| rf_obj.clone());
            let cont = next().is_multiple_of(5);
            let before = v41_fast_direct_calls();
            let got = render_v41(
                Cow::Borrowed(&msgs),
                req_tools,
                req_rf.clone(),
                mode,
                p,
                cont,
                0,
            );
            let hit_fast = v41_fast_direct_calls() > before;
            if !hit_fast {
                fallback_hits += 1;
            }
            let want = render_messages(Cow::Borrowed(&msgs), req_tools, req_rf, mode, p, cont);
            match (got, want) {
                (
                    Ok(V41Render::Direct {
                        spans,
                        continued_final_message,
                    }),
                    Ok((marked, wcont)),
                ) => {
                    let (ft, fc) = marks::flatten(&marked).expect("flatten");
                    assert_eq!(spans.text(), ft);
                    assert_eq!(spans.controls(), fc);
                    assert_eq!(continued_final_message, wcont);
                    if hit_fast
                        && spans.controls().iter().any(|r| {
                            matches!(
                                &spans.text()[r.clone()],
                                "<｜ref｜>"
                                    | "<｜/ref｜>"
                                    | "<｜box｜>"
                                    | "<｜/box｜>"
                                    | "<｜point｜>"
                                    | "<｜/point｜>"
                                    | "<｜polygon｜>"
                                    | "<｜/polygon｜>"
                            )
                        })
                    {
                        grounding_direct_hits += 1;
                    }
                }
                (
                    Ok(V41Render::Marked {
                        marked,
                        continued_final_message,
                    }),
                    Ok((wmarked, wcont)),
                ) => {
                    assert_eq!(&*marked, &*wmarked);
                    assert_eq!(continued_final_message, wcont);
                }
                (Err(e1), Err(e2)) => assert_eq!(e1.to_string(), e2.to_string()),
                (g, w) => panic!(
                    "result mismatch on {msgs:?}: got={} want={}",
                    g.is_ok(),
                    w.is_ok()
                ),
            }
        }
        (
            v41_fast_direct_calls() - fast_start,
            fallback_hits,
            grounding_direct_hits,
        )
    }

    #[test]
    fn direct_4000_conversations_cover_all_shapes_and_wo_eos() {
        let wo_msgs = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "q"}]}),
            json!({"role": "assistant", "content": "partial", "wo_eos": true}),
            json!({"role": "user", "content": "next"}),
        ];
        let fast_before = v41_fast_direct_calls();
        let spans = assert_v41_spans_match_flatten(
            "direct_wo_eos",
            &wo_msgs,
            None,
            None,
            ThinkingMode::Chat,
            params(None),
            false,
            0,
        );
        assert_eq!(v41_fast_direct_calls(), fast_before + 1);
        assert!(
            !spans.text().contains(EOS_TOKEN),
            "wo_eos assistant turn must omit EOS"
        );
        let (fast_hits, fallback_hits, grounding_hits) =
            run_v41_direct_sweep(4_000, 0x517C_C1B7_2722_0A95);
        assert!(
            fast_hits > 500,
            "direct fast path must hit widely: {fast_hits}"
        );
        assert!(
            fallback_hits > 500,
            "fallback path must hit widely: {fallback_hits}"
        );
        assert!(
            grounding_hits >= 20,
            "grounding tokens must be exercised on direct path: {grounding_hits}"
        );
    }

    #[test]
    #[ignore = "1M stress sweep; CI runs the 4,000-case sweep above"]
    fn direct_million_conversations_match_reference() {
        let (fast_hits, fallback_hits, grounding_hits) =
            run_v41_direct_sweep(1_000_000, 0x9E37_79B9_7F4A_7C15);
        assert!(fast_hits > 100_000, "direct path must execute widely");
        assert!(fallback_hits > 100_000, "fallback path must execute widely");
        assert!(
            grounding_hits >= 4_000,
            "grounding tokens must execute widely"
        );
    }

    #[test]
    fn direct_non_string_fields_and_tool_call_names_match_reference() {
        let non_strings: [(&str, Option<Value>); 4] = [
            ("num", Some(json!(123))),
            ("null", Some(Value::Null)),
            ("obj", Some(json!({"nested": 1}))),
            ("missing", None),
        ];
        let invoke_empty = format!("<{DSML_TOKEN}{} name=\"\">", DSML_TAGS.invoke);
        for (kind, val) in &non_strings {
            // 1. function.name
            let mut func = serde_json::Map::new();
            if let Some(v) = val {
                func.insert("name".into(), v.clone());
            }
            func.insert("arguments".into(), json!("{\"k\":\"v\"}"));
            let msgs_fn = vec![
                json!({"role": "user", "content": "q"}),
                json!({
                    "role": "assistant",
                    "content": "a",
                    "tool_calls": [{"type": "function", "function": Value::Object(func)}]
                }),
            ];
            let fb = v41_fast_direct_calls();
            let spans = assert_v41_spans_match_flatten(
                &format!("fn_name_{kind}"),
                &msgs_fn,
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            );
            assert_eq!(v41_fast_direct_calls(), fb + 1, "fn_name_{kind} direct");
            assert!(
                spans.text().contains(&invoke_empty),
                "fn_name_{kind} must render empty invoke name"
            );

            // 2. function.arguments
            let mut func_arg = serde_json::Map::new();
            func_arg.insert("name".into(), json!("lookup"));
            if let Some(v) = val {
                func_arg.insert("arguments".into(), v.clone());
            }
            let msgs_arg = vec![
                json!({"role": "user", "content": "q"}),
                json!({
                    "role": "assistant",
                    "content": "a",
                    "tool_calls": [{"type": "function", "function": Value::Object(func_arg)}]
                }),
            ];
            let fb = v41_fast_direct_calls();
            let _ = assert_v41_spans_match_flatten(
                &format!("fn_args_{kind}"),
                &msgs_arg,
                None,
                None,
                ThinkingMode::Chat,
                params(None),
                false,
                0,
            );
            assert_eq!(v41_fast_direct_calls(), fb + 1, "fn_args_{kind} direct");

            // 3. content (plain non-string), content[0].text, and reasoning_content
            let mut msg_c = serde_json::Map::new();
            msg_c.insert("role".into(), json!("user"));
            if let Some(v) = val {
                msg_c.insert("content".into(), v.clone());
            }
            let mut part = serde_json::Map::new();
            part.insert("type".into(), json!("text"));
            if let Some(v) = val {
                part.insert("text".into(), v.clone());
            }
            let mut msg_r = serde_json::Map::new();
            msg_r.insert("role".into(), json!("assistant"));
            msg_r.insert("content".into(), json!("ok"));
            if let Some(v) = val {
                msg_r.insert("reasoning_content".into(), v.clone());
            }
            for (tag, msgs) in [
                ("content", vec![Value::Object(msg_c)]),
                (
                    "part_text",
                    vec![json!({"role": "user", "content": [Value::Object(part)]})],
                ),
                (
                    "reasoning",
                    vec![
                        json!({"role": "user", "content": "q"}),
                        Value::Object(msg_r),
                    ],
                ),
            ] {
                let fb = v41_fast_direct_calls();
                let s = assert_v41_spans_match_flatten(
                    &format!("{tag}_{kind}"),
                    &msgs,
                    None,
                    None,
                    ThinkingMode::Thinking,
                    params(None),
                    false,
                    0,
                );
                assert_eq!(v41_fast_direct_calls(), fb + 1, "{tag}_{kind} direct");
                assert!(
                    !s.text().contains("123") && !s.text().contains("nested"),
                    "{tag}_{kind} must coerce non-string text to empty"
                );
            }
        }
    }

    #[test]
    fn direct_capacity_arithmetic_saturates_on_extreme_prefix_reserve() {
        let msgs = vec![
            json!({"role": "system", "content": "s".repeat(200)}),
            json!({"role": "user", "content": "u".repeat(200)}),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}
        })];
        let p_no_bos = EncodeParams {
            add_default_bos_token: false,
            ..params(None)
        };
        let cases: [(&str, Option<&[Value]>, EncodeParams, usize); 4] = [
            ("hdr_overflow", None, params(None), usize::MAX),
            ("bytes_overflow", None, p_no_bos, usize::MAX - 100),
            ("tools_overflow", Some(&tools), p_no_bos, usize::MAX - 1000),
            ("turns_overflow", None, p_no_bos, usize::MAX - 10),
        ];
        for (label, req_tools, ep, reserve) in cases {
            let fb = v41_fast_direct_calls();
            let V41Render::Direct { spans, .. } = render_v41(
                Cow::Borrowed(&msgs),
                req_tools,
                None,
                ThinkingMode::Chat,
                ep,
                false,
                reserve,
            )
            .unwrap_or_else(|e| panic!("{label}: saturated reserve must succeed: {e}")) else {
                panic!("{label}: expected direct render");
            };
            assert_eq!(v41_fast_direct_calls(), fb + 1, "{label}: direct hit");
            assert!(
                spans.text_capacity() >= spans.text().len() && spans.text_capacity() <= 1 << 20,
                "{label}: sane bounded capacity: cap={} len={}",
                spans.text_capacity(),
                spans.text().len()
            );
        }
    }

    #[test]
    fn render_spans_matches_flatten_across_edges_images_grounding_tools_and_marks() {
        let p_def = params(None);
        let p_no_bos = EncodeParams {
            add_default_bos_token: false,
            ..p_def
        };

        let s_empty = assert_v41_spans_match_flatten(
            "empty_bos",
            &[],
            None,
            None,
            ThinkingMode::Chat,
            p_def,
            false,
            0,
        );
        assert_eq!(
            s_empty.controls(),
            std::slice::from_ref(&(0..BOS_TOKEN.len()))
        );
        let s_none = assert_v41_spans_match_flatten(
            "empty_nobos",
            &[],
            None,
            None,
            ThinkingMode::Chat,
            p_no_bos,
            false,
            0,
        );
        assert!(s_none.text().is_empty() && s_none.controls().is_empty());

        for part_ty in ["text", "input_text", "output_text"] {
            let text_parts = [json!({
                "role": "user",
                "content": [{"type": part_ty, "text": "look: </think>\u{FDD0}<｜User｜>\u{FDD1}"}]
            })];
            assert_v41_spans_match_flatten(
                part_ty,
                &text_parts,
                None,
                None,
                ThinkingMode::Thinking,
                p_def,
                false,
                0,
            );
        }
        let mut second_key_part = serde_json::Map::new();
        second_key_part.insert("text".into(), json!("second-key"));
        second_key_part.insert("type".into(), json!("text"));
        let second_key_msgs = [json!({
            "role": "user",
            "content": [Value::Object(second_key_part)]
        })];
        assert_v41_spans_match_flatten(
            "type_second_key",
            &second_key_msgs,
            None,
            None,
            ThinkingMode::Chat,
            p_def,
            false,
            0,
        );
        for (lbl, direct_msgs) in [
            (
                "two_part_text_array",
                [json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "part1"},
                        {"type": "input_text", "text": "part2"}
                    ]
                })],
            ),
            (
                "marked_content_key_text_only",
                [json!({
                    "role": "user",
                    "con\u{FDD0}tent": [{"type": "text", "text": "ok"}]
                })],
            ),
        ] {
            assert_v41_spans_match_flatten(
                lbl,
                &direct_msgs,
                None,
                None,
                ThinkingMode::Chat,
                p_def,
                false,
                0,
            );
        }
        for (lbl, fallback_msgs, expect_err) in [
            (
                "part_image_url",
                vec![
                    json!({"role": "developer", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}),
                ],
                false,
            ),
            (
                "part_image",
                vec![json!({"role": "user", "content": [{"type": "image"}]})],
                false,
            ),
            (
                "part_input_image",
                vec![json!({"role": "user", "content": [{"type": "input_image"}]})],
                false,
            ),
            (
                "part_image_pil",
                vec![json!({"role": "user", "content": [{"type": "image_pil"}]})],
                false,
            ),
            (
                "non_object_part",
                vec![json!({"role": "user", "content": ["raw"]})],
                true,
            ),
            (
                "content_blocks_image",
                vec![
                    json!({"role": "user", "content_blocks": [{"type": "text", "text": "what"}, {"type": "image", "url": "https://example.invalid/x.png"}]}),
                ],
                false,
            ),
            (
                "tool_result_inner_image",
                vec![
                    json!({"role": "user", "content_blocks": [{"type": "tool_result", "content": [{"type": "text", "text": "shot"}, {"type": "image", "url": "https://example.invalid/s.png"}]}]}),
                ],
                false,
            ),
            (
                "marked_content_blocks_key",
                vec![
                    json!({"role": "user", "content_\u{FDD0}blocks": [{"type": "image", "url": "https://example.invalid/m.png"}]}),
                ],
                false,
            ),
            (
                "marked_content_key",
                vec![json!({"role": "user", "con\u{FDD0}tent": [{"type": "image"}]})],
                false,
            ),
            (
                "marked_part_type_key_collision",
                vec![
                    json!({"role": "user", "content": [{"type": "text", "ty\u{FDD0}pe": "image", "text": "x"}]}),
                ],
                false,
            ),
            (
                "text_array_before_content_blocks_image",
                vec![
                    json!({"role": "user", "content": [{"type": "text", "text": "a"}]}),
                    json!({"role": "user", "content_blocks": [{"type": "image", "url": "https://example.invalid/x.png"}]}),
                ],
                false,
            ),
            (
                "text_array_before_content_blocks_text",
                vec![
                    json!({"role": "user", "content": [{"type": "text", "text": "a"}]}),
                    json!({"role": "user", "content": "q", "content_blocks": [{"type": "text", "text": "b"}]}),
                ],
                false,
            ),
        ] {
            let res = render_v41(
                Cow::Borrowed(&fallback_msgs),
                None,
                None,
                ThinkingMode::Chat,
                p_def,
                false,
                0,
            );
            if expect_err {
                assert!(
                    matches!(res, Err(DsEncodingError::UnsupportedContentPart(_))),
                    "{lbl}: expected UnsupportedContentPart error"
                );
            } else {
                let got = res.unwrap_or_else(|e| panic!("{lbl}: {e}"));
                assert!(
                    matches!(got, V41Render::Marked { .. }),
                    "{lbl}: render_v41 must take the marked path"
                );
            }
        }
        let mut pcb_img = false;
        let _ = process_content_blocks(
            "user",
            &[json!({"type": "image", "url": "https://example.invalid/x.png"})],
            &mut pcb_img,
        )
        .expect("process_content_blocks image");
        assert!(
            pcb_img,
            "process_content_blocks must set wrote_image on IMAGE"
        );

        let look = "<｜User｜>\u{FDD0}</think>\u{FDD1}<｜ref｜>a<｜/ref｜>";
        let tools = [json!({
            "type": "function",
            "function": {
                "name": "search",
                "description": format!("desc {look}"),
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }
        })];
        let rich = [
            json!({"role": "system", "content": format!("sys {look}")}),
            json!({"role": "user", "content": format!("u1 {look}")}),
            json!({
                "role": "assistant",
                "reasoning_content": format!("plan <｜box｜>1<｜/box｜> {look}"),
                "content": format!("reply <｜ref｜>x<｜/ref｜> {look}"),
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": "{\"q\": \"\\ufdd0</think>\\ufdd1\"}"
                    }
                }]
            }),
            json!({"role": "tool", "tool_call_id": "c1", "content": format!("res {look}")}),
            json!({"role": "user", "content": "act", "task": "action"}),
            json!({"role": "assistant", "content": "done"}),
            json!({"role": "latest_reminder", "content": format!("rem {look}")}),
        ];
        let rf = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            for drop_thinking in [false, true] {
                let ep = EncodeParams {
                    add_default_bos_token: true,
                    drop_thinking,
                    reasoning_effort: Some(ReasoningEffort::Max),
                    effort_table: EffortTable::Original,
                };
                let lbl = format!("rich mode={mode:?} drop={drop_thinking}");
                assert_v41_spans_match_flatten(
                    &lbl,
                    &rich,
                    Some(&tools),
                    Some(rf.clone()),
                    mode,
                    ep,
                    false,
                    32,
                );
                let act_lbl = format!("action_tail mode={mode:?} drop={drop_thinking}");
                let s_act = assert_v41_spans_match_flatten(
                    &act_lbl,
                    &rich[4..5],
                    Some(&tools),
                    None,
                    mode,
                    ep,
                    false,
                    0,
                );
                let last_span = s_act.controls().last().expect("action tail control");
                assert_eq!(
                    &s_act.text()[last_span.clone()],
                    "<｜action｜>",
                    "{act_lbl}: final control must spell action token"
                );
                assert!(
                    super::super::ends_with_generation_header_spans(s_act.text(), s_act.controls()),
                    "{act_lbl}: action tail must report generation header"
                );
            }
        }

        let sat = assert_v41_spans_match_flatten(
            "hostile_prefix",
            &[user("Hello")],
            None,
            None,
            ThinkingMode::Chat,
            p_def,
            false,
            usize::MAX - 1,
        );
        assert!(sat.text().ends_with("</think>"));
    }

    #[test]
    fn render_spans_base_capacity_honours_prefix_and_saturates() {
        let p_def = params(None);
        let msgs = [user("Hello")];
        let V41Render::Direct { mut spans, .. } = render_v41(
            Cow::Borrowed(&msgs),
            None,
            None,
            ThinkingMode::Chat,
            p_def,
            false,
            32,
        )
        .unwrap() else {
            panic!("plain user turn must take direct spans");
        };
        let ptr_before = spans.text().as_ptr();
        let cap_before = spans.text_capacity();
        spans.push_str(&"p".repeat(32));
        assert_eq!(spans.text().as_ptr(), ptr_before, "prefix push reallocated");
        assert_eq!(
            spans.text_capacity(),
            cap_before,
            "prefix push grew capacity"
        );
        assert_eq!(
            base_span_capacity(&msgs, ThinkingMode::Chat, p_def, usize::MAX - 1).0,
            usize::MAX
        );
        let (think_b, think_c) = base_span_capacity(&msgs, ThinkingMode::Thinking, p_def, 0);
        let expected_think_b = BOS_TOKEN.len()
            + marks::unmark(SYSTEM).len()
            + REASONING_EFFORT_TEMPLATE.len()
            + "Hello".len()
            + marks::unmark(USER).len()
            + marks::unmark(ASSISTANT).len()
            + THINKING_END_TOKEN.len();
        assert_eq!((think_b, think_c), (expected_think_b, 5));
        assert!(SpanPrompt::with_capacity(0, 0).marked_buf().is_none());
        assert!(String::new().marked_buf().is_some());

        let p_max = EncodeParams {
            reasoning_effort: Some(ReasoningEffort::Max),
            ..p_def
        };
        let V41Render::Direct {
            spans: mut s_think, ..
        } = render_v41(
            Cow::Borrowed(&msgs),
            None,
            None,
            ThinkingMode::Thinking,
            p_max,
            false,
            32,
        )
        .unwrap()
        else {
            panic!("plain thinking user turn must take direct spans");
        };
        let tp0 = s_think.text().as_ptr();
        let tc0 = s_think.text_capacity();
        s_think.push_str(&"p".repeat(32));
        assert_eq!(s_think.text().as_ptr(), tp0, "thinking prefix reallocated");
        assert_eq!(s_think.text_capacity(), tc0, "thinking prefix grew cap");
    }

    #[test]
    fn render_spans_generated_lookalikes_tools_and_marks_match_flatten() {
        let mut rng = 0xD541_59A1_CAFE_BEEFu64;
        let next = |r: &mut u64| {
            *r ^= *r << 13;
            *r ^= *r >> 7;
            *r ^= *r << 17;
            *r
        };
        let baits = [
            "",
            "plain",
            "</think>",
            "<think>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜System｜>",
            "<｜ref｜>box<｜/ref｜>",
            "｜DSML｜",
            "x\u{FDD0}</think>\u{FDD1}y",
            "\u{FDD0}open",
            "close\u{FDD1}",
        ];
        let text_types = ["text", "input_text", "output_text"];
        let pick = |r: &mut u64| baits[next(r) as usize % baits.len()];
        let v_before = v41_span_calls();
        let (mut c_dev, mut c_tool, mut c_rem, mut c_task, mut c_rf, mut c_req_t, mut c_msg_t) =
            (0usize, 0, 0, 0, 0, 0, 0);
        let mut c_cont_after_tool = 0usize;
        let mut c_part = [0usize; 3];
        for case in 0..500usize {
            let mut msgs = Vec::new();
            let msg_tools = (case % 7 == 0).then(|| {
                c_msg_t += 1;
                json!([{"type": "function", "function": {"name": "mt", "description": pick(&mut rng), "parameters": {"type": "object"}}}])
            });
            if next(&mut rng) % 2 == 0 || msg_tools.is_some() {
                let mut sys = serde_json::Map::new();
                sys.insert("role".into(), json!("system"));
                sys.insert("content".into(), json!(pick(&mut rng)));
                if let Some(mt) = msg_tools {
                    sys.insert("tools".into(), mt);
                }
                msgs.push(Value::Object(sys));
            }
            if case % 5 == 0 {
                c_dev += 1;
                msgs.push(json!({"role": "developer", "content": format!("d{}", pick(&mut rng))}));
            }
            let pt_idx = case % 4;
            if pt_idx < 3 {
                c_part[pt_idx] += 1;
                msgs.push(json!({
                    "role": "user",
                    "content": [{"type": text_types[pt_idx], "text": pick(&mut rng)}]
                }));
            } else {
                let mut u = serde_json::Map::new();
                u.insert("role".into(), json!("user"));
                u.insert(
                    "content".into(),
                    json!(format!("{}{}", pick(&mut rng), pick(&mut rng))),
                );
                if case % 8 == 3 {
                    c_task += 1;
                    u.insert("task".into(), json!("action"));
                }
                msgs.push(Value::Object(u));
            }
            if next(&mut rng) % 2 == 0 {
                let mut a = serde_json::Map::new();
                a.insert("role".into(), json!("assistant"));
                a.insert("reasoning_content".into(), json!(pick(&mut rng)));
                a.insert("content".into(), json!(pick(&mut rng)));
                let with_tc = next(&mut rng) % 2 == 0;
                if with_tc {
                    a.insert(
                        "tool_calls".into(),
                        json!([{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {pick(&mut rng): pick(&mut rng)}}}]),
                    );
                }
                msgs.push(Value::Object(a));
                if with_tc && case % 3 == 0 {
                    c_tool += 1;
                    msgs.push(
                        json!({"role": "tool", "tool_call_id": "c1", "content": pick(&mut rng)}),
                    );
                    if case % 6 == 0 {
                        msgs.push(json!({"role": "assistant", "content": pick(&mut rng)}));
                    }
                }
            }
            if case % 9 == 0 {
                c_rem += 1;
                msgs.push(json!({"role": "latest_reminder", "content": pick(&mut rng)}));
            }
            let req_tools = (case % 6 == 1).then(|| {
                c_req_t += 1;
                vec![json!({"type": "function", "function": {"name": "rt", "description": pick(&mut rng), "parameters": {"type": "object"}}})]
            });
            let rf = (case % 10 == 0).then(|| {
                c_rf += 1;
                json!({"type": "object", "properties": {"ok": {"type": "boolean"}}})
            });
            let mode = if case % 2 == 0 {
                ThinkingMode::Thinking
            } else {
                ThinkingMode::Chat
            };
            let ep = EncodeParams {
                add_default_bos_token: case % 3 != 0,
                drop_thinking: case % 4 != 0,
                reasoning_effort: None,
                effort_table: EffortTable::Rescaled,
            };
            let cont = case % 5 == 0;
            if cont
                && msgs.iter().any(|m| text(m, "role") == "tool")
                && msgs.last().is_some_and(|m| text(m, "role") == "assistant")
            {
                c_cont_after_tool += 1;
            }
            let lbl = format!("gen case={case} mode={mode:?} cont={cont}");
            assert_v41_spans_match_flatten(
                &lbl,
                &msgs,
                req_tools.as_deref(),
                rf,
                mode,
                ep,
                cont,
                (case % 5) * 16,
            );
        }
        assert_eq!(v41_span_calls() - v_before, 500);
        assert!(
            c_dev > 0
                && c_tool > 0
                && c_cont_after_tool > 0
                && c_rem > 0
                && c_task > 0
                && c_rf > 0
                && c_req_t > 0
                && c_msg_t > 0
                && c_part.iter().all(|&n| n > 0),
            "shape counts must all be non-zero"
        );
    }

    #[test]
    fn text_part_type_lists_stay_in_sync_across_render_v41_and_flatten() {
        let candidates = [
            "text",
            "input_text",
            "output_text",
            "image",
            "image_url",
            "input_image",
            "image_pil",
            "audio",
            "video",
            "Text",
            "INPUT_TEXT",
            "",
            "future_type",
        ];
        let p_def = EncodeParams::default();
        for ty in candidates {
            let want_text = matches!(ty, "text" | "input_text" | "output_text");
            let want_image = matches!(ty, "image" | "image_url" | "input_image" | "image_pil");
            let mut owned_img = false;
            let mut single = [json!({"type": ty, "text": "ok"})];
            let owned_res = flatten_content_parts_owned(&mut single, &mut owned_img);
            let mut flat_img = false;
            let two_parts = [
                json!({"type": ty, "text": "ok"}),
                json!({"type": "text", "text": "tail"}),
            ];
            let flat_res = flatten_content_parts(&two_parts, &mut flat_img);
            let v41_res = render_v41(
                Cow::Owned(vec![json!({"role": "user", "content": two_parts})]),
                None,
                None,
                ThinkingMode::Chat,
                p_def,
                false,
                0,
            );
            let v41_single = render_v41(
                Cow::Owned(vec![json!({
                    "role": "user",
                    "content": [{"type": ty, "text": "ok"}]
                })]),
                None,
                None,
                ThinkingMode::Chat,
                p_def,
                false,
                0,
            );
            if want_text {
                assert!(
                    owned_res.as_ref().is_ok_and(|v| v.as_str() == Some("ok"))
                        && !owned_img
                        && single[0]["text"].is_null(),
                    "flatten_content_parts_owned must take text path on type={ty:?}"
                );
                assert!(
                    flat_res.as_deref().is_ok_and(|s| s == "ok\n\ntail") && !flat_img,
                    "flatten_content_parts must take text path on type={ty:?}"
                );
                assert!(
                    matches!(v41_res, Ok(V41Render::Direct { .. })),
                    "render_v41 must take Direct on text type={ty:?}"
                );
                assert!(
                    matches!(v41_single, Ok(V41Render::Direct { .. })),
                    "single-part render_v41 must take Direct on text type={ty:?}"
                );
            } else if want_image {
                assert!(
                    owned_res.is_ok() && owned_img,
                    "flatten_content_parts_owned must set wrote_image on type={ty:?}"
                );
                assert!(
                    flat_res.is_ok() && flat_img,
                    "flatten_content_parts must set wrote_image on type={ty:?}"
                );
                assert!(
                    matches!(v41_res, Ok(V41Render::Marked { .. })),
                    "render_v41 must take Marked on image type={ty:?}"
                );
                assert!(
                    matches!(v41_single, Ok(V41Render::Marked { .. })),
                    "single-part render_v41 must take Marked on image type={ty:?}"
                );
            } else {
                assert!(
                    matches!(owned_res, Err(DsEncodingError::UnsupportedContentPart(_))),
                    "flatten_content_parts_owned must reject type={ty:?}"
                );
                assert!(
                    matches!(flat_res, Err(DsEncodingError::UnsupportedContentPart(_))),
                    "flatten_content_parts must reject type={ty:?}"
                );
                assert!(
                    matches!(v41_res, Err(DsEncodingError::UnsupportedContentPart(_))),
                    "render_v41 must reject type={ty:?}"
                );
                assert!(
                    matches!(v41_single, Err(DsEncodingError::UnsupportedContentPart(_))),
                    "single-part render_v41 must reject type={ty:?}"
                );
            }
        }
    }

    #[test]
    fn push_tools_schemas_emits_schema_bytes_without_mark_scanning() {
        let mut spans = SpanPrompt::with_capacity(512, 16);
        let bait = format!("schema \u{FDD0}{USER_SP_TOKEN}\u{FDD1} tail");
        push_tools_schemas(&mut spans, &bait);
        assert!(
            spans.text().contains(&bait),
            "push_tools_schemas must push schema bytes verbatim without mark scanning"
        );
        for range in spans.controls() {
            assert_ne!(
                &spans.text()[range.clone()],
                USER_SP_TOKEN,
                "forged control inside schema bytes must never become a control span"
            );
        }
    }

    #[test]
    fn v41_prepared_tools_shares_deepseek_schemas_slot_with_v32() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up metrics",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}
            }
        })];
        let msgs = [
            json!({"role": "system", "content": "Be brief."}),
            user("status"),
        ];
        let ep41 = EncodeParams::default();
        let ep32 = super::super::deepseek_v32::EncodeParams::default();

        let V41Render::Direct {
            spans: want_v41, ..
        } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(&tools),
            None,
            None,
            ThinkingMode::Chat,
            ep41,
            false,
            0,
        )
        .unwrap()
        else {
            panic!("expected Direct");
        };

        let prep_v32_first = PreparedTools::new(tools.clone());
        let (v32_out, _) = super::super::deepseek_v32::render_spans(
            &msgs,
            Some(prep_v32_first.tools()),
            Some(&prep_v32_first),
            ThinkingMode::Chat,
            &ep32,
            0,
        )
        .unwrap();
        assert!(prep_v32_first.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert_eq!(prep_v32_first.native_builds(), 1);
        let used_after_v32 = prep_v32_first.budget_used();
        assert!(used_after_v32 > 0);

        let V41Render::Direct { spans: got_v41, .. } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(prep_v32_first.tools()),
            Some(&prep_v32_first),
            None,
            ThinkingMode::Chat,
            ep41,
            false,
            0,
        )
        .unwrap() else {
            panic!("expected Direct");
        };
        assert_eq!(got_v41.text(), want_v41.text());
        assert_eq!(got_v41.controls(), want_v41.controls());
        assert_eq!(prep_v32_first.native_builds(), 1);
        assert_eq!(prep_v32_first.budget_used(), used_after_v32);

        let prep_v41_first = PreparedTools::new(tools);
        let V41Render::Direct {
            spans: cold_v41, ..
        } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(prep_v41_first.tools()),
            Some(&prep_v41_first),
            None,
            ThinkingMode::Chat,
            ep41,
            false,
            0,
        )
        .unwrap()
        else {
            panic!("expected Direct");
        };
        assert_eq!(cold_v41.text(), want_v41.text());
        assert_eq!(prep_v41_first.native_builds(), 1);
        let used_after_v41 = prep_v41_first.budget_used();
        assert_eq!(used_after_v41, used_after_v32);

        let (v32_from_v41, _) = super::super::deepseek_v32::render_spans(
            &msgs,
            Some(prep_v41_first.tools()),
            Some(&prep_v41_first),
            ThinkingMode::Chat,
            &ep32,
            0,
        )
        .unwrap();
        assert_eq!(v32_from_v41.text(), v32_out.text());
        assert_eq!(v32_from_v41.controls(), v32_out.controls());
        assert_eq!(prep_v41_first.native_builds(), 1);
        assert_eq!(prep_v41_first.budget_used(), used_after_v41);

        // Reverse V4.1 (Direct & Marked) -> V3.2 sharing on hostile mark-carrying tools.
        let hostile = vec![json!({
            "type": "function",
            "function": {
                "name": "p\u{FDD0}ro\u{FDD1}be",
                "description": format!("\u{FDD0}{USER_SP_TOKEN}\u{FDD1} plain"),
                "parameters": {"type": "object", "properties": {"k\u{FDD0}": {"type": "string"}}}
            }
        })];
        let (want_v32_hostile, _) = super::super::deepseek_v32::render_spans(
            &msgs,
            Some(&hostile),
            None,
            ThinkingMode::Chat,
            &ep32,
            0,
        )
        .unwrap();
        let img_msgs = [
            json!({"role": "system", "content": "Be brief."}),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "status"},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/x.png"}}
                ]
            }),
        ];
        for (road, warm_msgs) in [("direct", &msgs[..]), ("marked", &img_msgs[..])] {
            let prep_h = PreparedTools::new(hostile.clone());
            let _ = render_v41_with_prepared(
                Cow::Borrowed(warm_msgs),
                Some(prep_h.tools()),
                Some(&prep_h),
                None,
                ThinkingMode::Chat,
                ep41,
                false,
                0,
            )
            .unwrap();
            assert_eq!(prep_h.native_builds(), 1, "{road}: V4.1 cold build");
            let (got_v32, _) = super::super::deepseek_v32::render_spans(
                &msgs,
                Some(prep_h.tools()),
                Some(&prep_h),
                ThinkingMode::Chat,
                &ep32,
                0,
            )
            .unwrap();
            assert_eq!(prep_h.native_builds(), 1, "{road}: V3.2 must hit V4.1 slot");
            assert_eq!(got_v32.text(), want_v32_hostile.text(), "{road}: V3.2 text");
            assert_eq!(
                got_v32.controls(),
                want_v32_hostile.controls(),
                "{road}: V3.2 controls"
            );
            assert!(
                !marks::has_marks(got_v32.text()),
                "{road}: V3.2 leaked marks"
            );
        }
    }

    #[test]
    fn v41_prepared_tools_direct_and_marked_roads_both_use_cache() {
        let marked_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "m\u{FDD0}ar\u{FDD1}ked",
                "description": format!("desc \u{FDD0}{USER_SP_TOKEN}\u{FDD1}"),
                "parameters": {"type": "object", "properties": {"k\u{FDD0}": {"type": "string"}}}
            }
        })];
        let want_schemas =
            super::super::deepseek_common::render_request_tools_schemas(&marked_tools);
        let ep = EncodeParams::default();

        let plain_msgs = [json!({"role": "system", "content": "sys"}), user("hi")];
        let prep_direct = PreparedTools::new(marked_tools.clone());
        let d0 = v41_span_calls();
        let m0 = v41_marked_calls();
        for pass in ["cold", "warm"] {
            let V41Render::Direct { spans, .. } = render_v41_with_prepared(
                Cow::Borrowed(&plain_msgs),
                Some(prep_direct.tools()),
                Some(&prep_direct),
                None,
                ThinkingMode::Chat,
                ep,
                false,
                0,
            )
            .unwrap() else {
                panic!("{pass}: expected Direct");
            };
            assert!(
                !marks::has_marks(spans.text()),
                "{pass}: direct road leaked mark bytes"
            );
            assert!(
                spans.text().contains("\"name\": \"marked\""),
                "{pass}: direct road missing stripped tool name"
            );
        }
        assert_eq!(v41_span_calls() - d0, 2);
        assert_eq!(v41_marked_calls() - m0, 0);
        assert_eq!(prep_direct.native_builds(), 1);

        let img_msgs = [
            json!({"role": "system", "content": "sys"}),
            json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "https://example.invalid/a.png"}}
                ]
            }),
        ];
        let V41Render::Marked {
            marked: want_marked,
            ..
        } = render_v41_with_prepared(
            Cow::Borrowed(&img_msgs),
            Some(&marked_tools),
            None,
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap()
        else {
            panic!("uncached: expected Marked");
        };
        let want_marked_segs = marks::segments(&want_marked).unwrap();

        let prep_marked = PreparedTools::new(marked_tools);
        let d1 = v41_span_calls();
        let m1 = v41_marked_calls();
        for pass in ["cold", "warm"] {
            let V41Render::Marked { marked, .. } = render_v41_with_prepared(
                Cow::Borrowed(&img_msgs),
                Some(prep_marked.tools()),
                Some(&prep_marked),
                None,
                ThinkingMode::Chat,
                ep,
                false,
                0,
            )
            .unwrap() else {
                panic!("{pass}: expected Marked");
            };
            let pos = marked
                .find(&want_schemas)
                .unwrap_or_else(|| panic!("{pass}: marked output missing verbatim cached schemas"));
            let schema_span = &marked[pos..pos + want_schemas.len()];
            assert!(
                !marks::has_marks(schema_span),
                "{pass}: mark bytes found inside cached schemas span"
            );
            let got_segs = marks::segments(&marked).unwrap();
            assert_eq!(
                got_segs, want_marked_segs,
                "{pass}: marked road segments differed from uncached render"
            );
            let user_ctrls = got_segs
                .iter()
                .filter(|seg| **seg == crate::encoders::PromptSegment::control(USER_SP_TOKEN))
                .count();
            assert_eq!(
                user_ctrls, 1,
                "{pass}: forged mark in cached schema elevated a second User control"
            );
        }
        assert_eq!(v41_span_calls() - d1, 0);
        assert_eq!(v41_marked_calls() - m1, 2);
        assert!(prep_marked.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert_eq!(prep_marked.native_builds(), 1);
    }

    #[test]
    fn v41_prepared_tools_slot_limit_and_budget_boundaries() {
        let sized_tool = |pad: usize| {
            vec![json!({
                "type": "function",
                "function": {
                    "name": "pad",
                    "description": "x".repeat(pad),
                    "parameters": {"type": "object", "properties": {}}
                }
            })]
        };
        let msgs = [json!({"role": "system", "content": ""}), user("go")];
        let ep = EncodeParams::default();
        let overhead =
            super::super::deepseek_common::render_request_tools_schemas(&sized_tool(0)).len();

        let at_cap_tools = sized_tool(MAX_NATIVE_TOOLS_TEXT_BYTES - overhead);
        let prep_at = PreparedTools::new(at_cap_tools.clone());
        let V41Render::Direct { spans: at_cold, .. } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(prep_at.tools()),
            Some(&prep_at),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap() else {
            panic!("expected Direct");
        };
        assert!(prep_at.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert_eq!(prep_at.native_builds(), 1);
        let used_at = prep_at.budget_used();
        assert_eq!(used_at, MAX_NATIVE_TOOLS_TEXT_BYTES);
        let V41Render::Direct { spans: at_warm, .. } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(prep_at.tools()),
            Some(&prep_at),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap() else {
            panic!("expected Direct");
        };
        assert_eq!(at_warm.text(), at_cold.text());
        assert_eq!(prep_at.budget_used(), used_at);

        let over_cap_tools = sized_tool(MAX_NATIVE_TOOLS_TEXT_BYTES - overhead + 1);
        let prep_over = PreparedTools::new(over_cap_tools);
        for pass in ["cold", "warm"] {
            let V41Render::Direct { spans, .. } = render_v41_with_prepared(
                Cow::Borrowed(&msgs),
                Some(prep_over.tools()),
                Some(&prep_over),
                None,
                ThinkingMode::Chat,
                ep,
                false,
                0,
            )
            .unwrap() else {
                panic!("{pass}: expected Direct");
            };
            assert!(
                spans.text().contains("\"name\": \"pad\""),
                "{pass}: over-cap tool missing from output"
            );
            assert!(
                !prep_over.has_native_tools_text(NativeToolsFormat::DeepseekSchemas),
                "{pass}: over-cap tool must not populate slot"
            );
        }
        assert_eq!(prep_over.native_builds(), 1);

        let prep_evicted = PreparedTools::new(sized_tool(64));
        let cap = prep_evicted.budget_cap_for_native();
        assert!(prep_evicted.precharge_budget_for_test(cap));
        for pass in ["cold", "warm"] {
            let V41Render::Direct { spans, .. } = render_v41_with_prepared(
                Cow::Borrowed(&msgs),
                Some(prep_evicted.tools()),
                Some(&prep_evicted),
                None,
                ThinkingMode::Chat,
                ep,
                false,
                0,
            )
            .unwrap() else {
                panic!("{pass}: expected Direct");
            };
            assert!(
                spans.text().contains(&"x".repeat(64)),
                "{pass}: evicted over-budget tool missing from output"
            );
            assert!(
                !prep_evicted.has_native_tools_text(NativeToolsFormat::DeepseekSchemas),
                "{pass}: evicted over-budget tool must not populate slot"
            );
        }
        assert_eq!(prep_evicted.native_builds(), 1);
    }

    #[test]
    fn v41_prepared_tools_guards_foreign_slice_empty_wipe_and_failing_turns() {
        let ep = EncodeParams::default();
        let tools_a = vec![json!({
            "type": "function",
            "function": {"name": "alpha", "description": "desc_A", "parameters": {}}
        })];
        let tools_b = vec![json!({
            "type": "function",
            "function": {"name": "alpha", "description": "desc_B", "parameters": {}}
        })];
        let prep_a = PreparedTools::new(tools_a);
        let msgs = [json!({"role": "system", "content": "sys"}), user("hi")];

        let _ = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(prep_a.tools()),
            Some(&prep_a),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap();
        assert!(prep_a.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));

        let V41Render::Direct { spans: foreign, .. } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            Some(&tools_b),
            Some(&prep_a),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap() else {
            panic!("expected Direct");
        };
        assert!(foreign.text().contains("desc_B"));
        assert!(!foreign.text().contains("desc_A"));

        let prep_non_fn = PreparedTools::new(vec![json!({"type": "other", "name": "x"})]);
        let embedded_sys = [
            json!({
                "role": "system",
                "content": "sys",
                "tools": [{"type": "function", "function": {"name": "old_fn", "parameters": {}}}]
            }),
            user("hi"),
        ];
        let V41Render::Direct { spans: wiped, .. } = render_v41_with_prepared(
            Cow::Borrowed(&embedded_sys),
            Some(prep_non_fn.tools()),
            Some(&prep_non_fn),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap() else {
            panic!("expected Direct");
        };
        let V41Render::Direct {
            spans: want_toolless,
            ..
        } = render_v41_with_prepared(
            Cow::Borrowed(&msgs),
            None,
            None,
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .unwrap()
        else {
            panic!("expected Direct toolless");
        };
        assert_eq!(
            wiped.text(),
            want_toolless.text(),
            "non-function request tools must match tool-less render text"
        );
        assert_eq!(
            wiped.controls(),
            want_toolless.controls(),
            "non-function request tools must match tool-less control spans"
        );
        assert!(!wiped.text().contains("old_fn"));
        assert!(
            !wiped.text().contains("## Tools"),
            "non-function request tools must render no tools section"
        );

        let dev_before = [
            json!({"role": "developer", "content": ""}),
            json!({"role": "system", "content": "sys"}),
            user("hi"),
        ];
        let prep_cold = PreparedTools::new(tools_b.clone());
        assert!(render_v41_with_prepared(
            Cow::Borrowed(&dev_before),
            Some(prep_cold.tools()),
            Some(&prep_cold),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .is_err());
        assert!(!prep_cold.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert!(render_v41_with_prepared(
            Cow::Borrowed(&dev_before),
            Some(prep_a.tools()),
            Some(&prep_a),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .is_err());

        let dev_after = [
            json!({"role": "system", "content": "sys"}),
            json!({"role": "developer", "content": ""}),
            user("hi"),
        ];
        assert!(render_v41_with_prepared(
            Cow::Borrowed(&dev_after),
            Some(prep_a.tools()),
            Some(&prep_a),
            None,
            ThinkingMode::Chat,
            ep,
            false,
            0,
        )
        .is_err());
    }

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
        for (needle, check, lead_decoy) in [
            (
                IMAGE_PLACEHOLDER,
                contains_image_placeholder as fn(&str) -> bool,
                "<",
            ),
            (IMAGE, contains_image_token as fn(&str) -> bool, "\u{FFFD}"),
        ] {
            let finder = memmem::Finder::new(needle.as_bytes());
            let cut_end = &needle[..needle.len() - needle.chars().next_back().unwrap().len_utf8()];
            let cut_start = &needle[needle.chars().next().unwrap().len_utf8()..];
            let cases = [
                String::new(),
                "hi".to_string(),
                "Hello, how are you today?".to_string(),
                lead_decoy.to_string(),
                format!("{}{lead_decoy}", "a".repeat(needle.len() + 4)),
                needle.to_string(),
                format!("{needle}tail"),
                format!("head{needle}"),
                format!("{lead_decoy}{needle}"),
                format!("{lead_decoy}mid{needle}"),
                format!("日本語{needle}😀"),
                format!("{needle}mid{needle}"),
                cut_end.to_string(),
                format!("pre{cut_end}post"),
                cut_start.to_string(),
                format!("pre{cut_start}post"),
                format!("\u{FDCF}{IMAGE_PLACEHOLDER}\u{FDD2}"),
                format!("\u{FDD1}{IMAGE_PLACEHOLDER}\u{FDD0}"),
                format!("\u{F000}｜\u{FFFD}{needle}"),
            ];
            for s in &cases {
                let want = finder.find(s.as_bytes()).is_some();
                assert_eq!(want, s.contains(needle), "needle={needle:?} s={s:?}");
                assert_eq!(check(s), want, "needle={needle:?} s={s:?}");
            }
        }
    }

    #[test]
    fn image_placeholder_and_token_prefilter_100k_generated_and_tail_bounds() {
        for (name, needle, check, counter, other_counter, lead_decoy) in [
            (
                "image_placeholder",
                IMAGE_PLACEHOLDER,
                contains_image_placeholder as fn(&str) -> bool,
                &IMAGE_PLACEHOLDER_FINDER_CALLS,
                &IMAGE_TOKEN_FINDER_CALLS,
                "<",
            ),
            (
                "image_token",
                IMAGE,
                contains_image_token as fn(&str) -> bool,
                &IMAGE_TOKEN_FINDER_CALLS,
                &IMAGE_PLACEHOLDER_FINDER_CALLS,
                "\u{FFFD}",
            ),
        ] {
            let finder = memmem::Finder::new(needle.as_bytes());

            let plain = "a".repeat(256);
            counter.with(|c| c.set(0));
            other_counter.with(|c| c.set(0));
            assert!(
                !check(&plain),
                "plain text matched {name} len={}",
                plain.len()
            );
            assert_eq!(
                counter.with(std::cell::Cell::get),
                0,
                "plain text without lead byte must skip {name} memmem finder"
            );
            assert_eq!(
                other_counter.with(std::cell::Cell::get),
                0,
                "{name} scan must not increment the other finder counter"
            );

            // Lead byte only in trailing `needle.len() - 1` bytes (including last byte): skip finder.
            let tail_pad = "a".repeat(needle.len() - lead_decoy.len());
            let tail_start = format!(
                "{}{lead_decoy}{}",
                "b".repeat(32),
                "c".repeat(needle.len() - lead_decoy.len() - 1)
            );
            let tail_last = format!("{tail_pad}{lead_decoy}");
            for s in [&tail_start, &tail_last] {
                counter.with(|c| c.set(0));
                other_counter.with(|c| c.set(0));
                assert!(!check(s), "tail-only lead must not match {name} s={s:?}");
                assert_eq!(
                    counter.with(std::cell::Cell::get),
                    0,
                    "tail-only lead must skip {name} memmem finder s={s:?}"
                );
                assert_eq!(other_counter.with(std::cell::Cell::get), 0);
            }

            let at_end = format!("{}{needle}", "z".repeat(37));
            counter.with(|c| c.set(0));
            other_counter.with(|c| c.set(0));
            assert!(check(&at_end), "{name} at very end must match s={at_end:?}");
            assert_eq!(
                counter.with(std::cell::Cell::get),
                1,
                "{name} at very end must invoke its memmem finder once s={at_end:?}"
            );
            assert_eq!(other_counter.with(std::cell::Cell::get), 0);

            let mut rng = 0x517c_c1b7_2722_0a95u64 ^ (needle.len() as u64);
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let atoms = [
                "a",
                "bcde",
                lead_decoy,
                "<",
                "\u{FDD0}",
                "\u{FDD1}",
                "｜",
                "\u{FFFD}",
                &needle[..needle.len() / 2],
                &needle[needle.len() / 2..],
                needle,
            ];
            let (
                mut short_cases,
                mut memchr_miss_cases,
                mut finder_no_match_cases,
                mut match_cases,
            ) = (0usize, 0usize, 0usize, 0usize);
            counter.with(|c| c.set(0));
            other_counter.with(|c| c.set(0));
            for case in 0..50_000usize {
                let mut s = String::new();
                let parts = match case % 4 {
                    0 => 8 + (next() % 8) as usize,
                    1 => 12 + (next() % 12) as usize,
                    2 => 16 + (next() % 16) as usize,
                    _ => 24 + (next() % 24) as usize,
                };
                for _ in 0..parts {
                    let idx = match case % 5 {
                        0 => (next() % 2) as usize,           // lead absent
                        1 => (next() % 8) as usize,           // dense lead decoys
                        _ => (next() as usize) % atoms.len(), // mixed + split/full needles
                    };
                    s.push_str(atoms[idx]);
                }
                let want = finder.find(s.as_bytes()).is_some();
                let before = counter.with(std::cell::Cell::get);
                let got = check(&s);
                let called = counter.with(std::cell::Cell::get) - before;
                assert_eq!(got, want, "case={case} {name} s={s:?}");
                let lead = needle.as_bytes()[0];
                if s.len() < needle.len() {
                    assert_eq!(called, 0, "short input must not invoke {name} finder");
                    short_cases += 1;
                } else if !s.as_bytes()[..=s.len() - needle.len()].contains(&lead) {
                    assert_eq!(
                        called, 0,
                        "case={case} {name}: absent lead byte in valid starts must skip finder"
                    );
                    assert!(!got, "skipped {name} finder cannot return true");
                    memchr_miss_cases += 1;
                } else if !got {
                    assert_eq!(
                        called, 1,
                        "case={case} {name}: lead byte in valid starts must invoke finder once"
                    );
                    finder_no_match_cases += 1;
                } else {
                    assert_eq!(
                        called, 1,
                        "case={case} {name}: matching input must invoke finder once"
                    );
                    match_cases += 1;
                }
            }
            assert_eq!(other_counter.with(std::cell::Cell::get), 0);
            assert_eq!(
                short_cases + memchr_miss_cases + finder_no_match_cases + match_cases,
                50_000
            );
            assert!(
                short_cases >= 1_000,
                "{name}: expected >=1000 short cases, got {short_cases}"
            );
            assert!(
                memchr_miss_cases >= 8_000,
                "{name}: expected >=8000 memchr-miss cases, got {memchr_miss_cases}"
            );
            assert!(
                finder_no_match_cases >= 11_000,
                "{name}: expected >=11000 finder-no-match cases, got {finder_no_match_cases}"
            );
            assert!(
                match_cases >= 25_000,
                "{name}: expected >=25000 match cases, got {match_cases}"
            );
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

    /// A developer message that ends the conversation is the last user-like
    /// turn: kept in both modes, the assistant header and the thinking token
    /// after it. Before a system message that ends the conversation it goes
    /// with the thinking-drop (that system message is the last user-like turn
    /// here) and the first system message left opens no turn; in chat mode it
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
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nAnswer in French.");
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
            false,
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
    /// its `current_revision` for the others).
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

            let out = encode_messages(&messages, thinking_mode, &encode_params).unwrap();
            let expected = case["text"].as_str().unwrap();
            assert_eq!(
                out,
                expected,
                "case {name}\n{}",
                diff_excerpt(expected, &out)
            );
        }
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
            assert!(!image_messages_need_rewrite(&msgs).unwrap().0);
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
                image_messages_need_rewrite(&msgs).unwrap().0,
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
        assert!(
            image_messages_need_rewrite(&rewrite_then_no_source)
                .unwrap()
                .0
        );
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
        let (processed, _) =
            process_image_messages(conversation).expect("no image token in the text");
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
            params(None),
            false,
        )
        .unwrap()
        .0
        .to_owned()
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
                false,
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
            let (normalized, _) = process_image_messages(marks::into_without_marks(msgs))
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

    #[test]
    fn push_reasoning_effort_matches_template_replace_for_all_named_and_u8_budgets() {
        let reference =
            |budget: u8| REASONING_EFFORT_TEMPLATE.replace("{budget}", &budget.to_string());

        for budget in 0u8..=u8::MAX {
            let want = reference(budget);
            let mut marked = String::new();
            push_reasoning_effort(&mut marked, budget);
            assert_eq!(marked, want, "marked sink mismatch for budget={budget}");

            let mut spans = SpanPrompt::with_capacity(want.len(), 0);
            push_reasoning_effort(&mut spans, budget);
            assert_eq!(spans.text(), want, "span sink mismatch for budget={budget}");
            assert!(
                spans.controls().is_empty(),
                "effort text must emit no control spans for budget={budget}"
            );
        }

        let single_turn = [json!({"role": "user", "content": "hi"})];
        let two_turns = [
            json!({"role": "user", "content": "first"}),
            json!({"role": "assistant", "content": "second"}),
        ];
        for table in [EffortTable::Original, EffortTable::Rescaled] {
            for effort in [
                None,
                Some(ReasoningEffort::Low),
                Some(ReasoningEffort::Medium),
                Some(ReasoningEffort::High),
                Some(ReasoningEffort::XHigh),
                Some(ReasoningEffort::Max),
                Some(ReasoningEffort::Budget(0)),
                Some(ReasoningEffort::Budget(1)),
                Some(ReasoningEffort::Budget(9)),
                Some(ReasoningEffort::Budget(10)),
                Some(ReasoningEffort::Budget(42)),
                Some(ReasoningEffort::Budget(99)),
                Some(ReasoningEffort::Budget(100)),
                Some(ReasoningEffort::Budget(101)),
                Some(ReasoningEffort::Budget(255)),
            ] {
                let budget = table.budget(effort.unwrap_or(DEFAULT_REASONING_EFFORT));
                let want_effort = reference(budget);
                let ep = EncodeParams {
                    reasoning_effort: effort,
                    effort_table: table,
                    ..EncodeParams::default()
                };
                let V41Render::Direct { spans, .. } = render_v41(
                    Cow::Borrowed(&single_turn),
                    None,
                    None,
                    ThinkingMode::Thinking,
                    ep,
                    false,
                    0,
                )
                .unwrap() else {
                    panic!("expected Direct");
                };
                let expected_prefix =
                    format!("<｜begin▁of▁sentence｜><｜System｜>{want_effort}<｜User｜>hi");
                assert!(
                    spans.text().starts_with(&expected_prefix),
                    "table={table:?} effort={effort:?}: got {:?}",
                    spans.text()
                );

                let V41Render::Direct { spans: two, .. } = render_v41(
                    Cow::Borrowed(&two_turns),
                    None,
                    None,
                    ThinkingMode::Thinking,
                    ep,
                    false,
                    0,
                )
                .unwrap() else {
                    panic!("expected Direct");
                };
                assert_eq!(
                    two.text().matches("Reasoning Effort:").count(),
                    1,
                    "table={table:?} effort={effort:?}: effort prefix must appear only at index 0"
                );

                let V41Render::Direct { spans: chat, .. } = render_v41(
                    Cow::Borrowed(&single_turn),
                    None,
                    None,
                    ThinkingMode::Chat,
                    ep,
                    false,
                    0,
                )
                .unwrap() else {
                    panic!("expected Direct");
                };
                assert!(
                    !chat.text().contains("Reasoning Effort:"),
                    "chat mode must not emit effort prefix for table={table:?} effort={effort:?}"
                );
            }
        }
    }

    fn process_image_messages_reference(
        mut messages: Vec<Value>,
    ) -> Result<(Vec<Value>, bool), DsEncodingError> {
        let mut needs_marked = false;
        for msg in &mut messages {
            let content = msg.get("content");
            validate_no_image_sp_tokens(content, msg.get("reasoning_content"))?;
            let content_is_text = matches!(content, Some(Value::String(_)));
            let flattened = match msg.get("content") {
                Some(Value::Array(parts)) => Some(Value::String(flatten_content_parts(
                    parts,
                    &mut needs_marked,
                )?)),
                _ => None,
            };
            let blocks = match msg.get("content_blocks") {
                Some(Value::Array(blocks)) => {
                    needs_marked = true;
                    Some(process_content_blocks(
                        msg.get("role").and_then(Value::as_str).unwrap_or(""),
                        blocks,
                        &mut needs_marked,
                    )?)
                }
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
        Ok((messages, needs_marked))
    }

    #[test]
    fn process_image_messages_inplace_flatten_precedence_key_order_and_small_object_cutoff() {
        let keys_of =
            |v: &Value| -> Vec<String> { v.as_object().unwrap().keys().cloned().collect() };

        let content_cases: [(&str, Option<Value>, bool, bool); 6] = [
            ("absent", None, false, false),
            ("string", Some(json!("keep-me")), true, false),
            ("empty_string", Some(json!("")), true, false),
            ("null", Some(Value::Null), false, false),
            ("empty_array", Some(json!([])), false, true),
            (
                "non_empty_array",
                Some(json!([{"type": "text", "text": "from-parts"}])),
                false,
                true,
            ),
        ];
        let block_cases: [(&str, Option<Value>, bool, bool); 4] = [
            ("absent", None, false, false),
            ("non_array", Some(json!(7)), false, false),
            ("empty_array", Some(json!([])), true, false),
            (
                "non_empty_array",
                Some(json!([
                    {"type": "text", "text": "from-blocks"},
                    {"type": "image", "url": "https://example.invalid/i.png"}
                ])),
                true,
                true,
            ),
        ];

        for &(c_name, ref c_val, c_is_str, c_is_arr) in &content_cases {
            for &(b_name, ref b_val, b_is_arr, b_non_empty) in &block_cases {
                for outer_len in [SMALL_OBJECT_MAX, SMALL_OBJECT_MAX + 1] {
                    let mut obj = serde_json::Map::with_capacity(outer_len);
                    if let Some(cv) = c_val {
                        obj.insert("content".to_string(), cv.clone());
                    }
                    obj.insert("role".to_string(), json!("user"));
                    if let Some(bv) = b_val {
                        obj.insert("content_blocks".to_string(), bv.clone());
                    }
                    let mut pad_idx = 0usize;
                    while obj.len() < outer_len {
                        obj.insert(format!("mp{pad_idx}"), json!(pad_idx));
                        pad_idx += 1;
                    }
                    let input = Value::Object(obj);
                    let (want_out, want_marked) =
                        process_image_messages_reference(vec![input.clone()]).unwrap();
                    let want_keys = keys_of(&want_out[0]);

                    super::super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(0));
                    let ((got_out, got_marked), _lin, got_hash) =
                        crate::small_map::count_lookups(|| {
                            process_image_messages(vec![input]).unwrap()
                        });
                    let got_scan =
                        super::super::deepseek_common::SMALL_SCAN_HITS.with(std::cell::Cell::get);

                    assert_eq!(
                        got_out, want_out,
                        "object mismatch cell=({c_name}, {b_name}) outer_len={outer_len}"
                    );
                    assert_eq!(
                        keys_of(&got_out[0]),
                        want_keys,
                        "key order mismatch cell=({c_name}, {b_name}) outer_len={outer_len}"
                    );
                    assert_eq!(
                        got_marked, want_marked,
                        "needs_marked mismatch cell=({c_name}, {b_name}) outer_len={outer_len}"
                    );
                    if b_non_empty {
                        assert_eq!(
                            got_out[0]["content_blocks"][1],
                            json!({"type": "text", "text": IMAGE}),
                            "rewritten image block missing cell=({c_name}, {b_name}) outer_len={outer_len}"
                        );
                    }

                    let want_scan = usize::from(outer_len <= SMALL_OBJECT_MAX);
                    let overwrites_content_from_blocks = b_is_arr && !c_is_str && b_non_empty;
                    let grew_past_cap = outer_len == SMALL_OBJECT_MAX
                        && c_val.is_none()
                        && overwrites_content_from_blocks;
                    let want_hash = if outer_len <= SMALL_OBJECT_MAX {
                        usize::from(grew_past_cap)
                    } else {
                        usize::from(c_is_arr)
                            + if b_is_arr { 3 } else { 0 }
                            + usize::from(overwrites_content_from_blocks)
                    };
                    assert_eq!(
                        (got_scan, got_hash),
                        (want_scan, want_hash),
                        "lookup gate mismatch cell=({c_name}, {b_name}) outer_len={outer_len}"
                    );
                }
            }
        }

        let err = process_image_messages(vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": IMAGE_PLACEHOLDER}],
            "content_blocks": [{"type": "image"}]
        })])
        .unwrap_err();
        assert!(
            matches!(err, DsEncodingError::PlaceholderInText),
            "content parts error must precede content_blocks error: {err}"
        );

        let make_padded = |outer_len: usize, part_len: usize| -> Value {
            let mut part = serde_json::Map::with_capacity(part_len);
            part.insert("type".to_string(), json!("text"));
            part.insert("text".to_string(), json!("ok"));
            for i in 0..(part_len - 2) {
                part.insert(format!("pp{i}"), json!(i));
            }
            let mut msg = serde_json::Map::with_capacity(outer_len);
            msg.insert(
                "content".to_string(),
                Value::Array(vec![Value::Object(part)]),
            );
            msg.insert("role".to_string(), json!("user"));
            for i in 0..(outer_len - 2) {
                msg.insert(format!("mp{i}"), json!(i));
            }
            Value::Object(msg)
        };
        for (outer_len, part_len, want_scan, want_lin, want_hash) in [
            (SMALL_OBJECT_MAX, SMALL_OBJECT_MAX, 1usize, 3usize, 0usize),
            (SMALL_OBJECT_MAX + 1, SMALL_OBJECT_MAX, 0, 2, 1),
            (SMALL_OBJECT_MAX, SMALL_OBJECT_MAX + 1, 1, 1, 2),
            (SMALL_OBJECT_MAX + 1, SMALL_OBJECT_MAX + 1, 0, 0, 3),
        ] {
            let msg = make_padded(outer_len, part_len);
            let want_keys = keys_of(&msg);
            super::super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(0));
            let ((out, marked), lin, hash) =
                crate::small_map::count_lookups(|| process_image_messages(vec![msg]).unwrap());
            let scan = super::super::deepseek_common::SMALL_SCAN_HITS.with(std::cell::Cell::get);
            assert!(!marked, "text part must not set needs_marked");
            assert_eq!(out[0]["content"], json!("ok"));
            assert_eq!(keys_of(&out[0]), want_keys);
            assert_eq!(
                (scan, lin, hash),
                (want_scan, want_lin, want_hash),
                "part cutoff mismatch outer_len={outer_len} part_len={part_len}"
            );
        }
    }

    #[test]
    fn image_rewrite_and_process_scans_match_keys_and_cutoff() {
        let pad_msg = |entries: &[(&str, Value)], total_len: usize| -> Value {
            let mut m = serde_json::Map::with_capacity(total_len);
            for (k, v) in entries {
                m.insert((*k).to_string(), v.clone());
            }
            let mut i = 0usize;
            while m.len() < total_len {
                m.insert(format!("p{i}"), json!(i));
                i += 1;
            }
            Value::Object(m)
        };

        for len in [SMALL_OBJECT_MAX, SMALL_OBJECT_MAX + 1] {
            let want_scan = usize::from(len <= SMALL_OBJECT_MAX);
            let plain = pad_msg(&[("role", json!("user")), ("content", json!("ok"))], len);

            super::super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(0));
            assert!(
                !image_messages_need_rewrite(std::slice::from_ref(&plain))
                    .unwrap()
                    .0
            );
            assert_eq!(
                super::super::deepseek_common::SMALL_SCAN_HITS.with(std::cell::Cell::get),
                want_scan,
                "image_messages_need_rewrite cutoff mismatch len={len}"
            );

            super::super::deepseek_common::SMALL_SCAN_HITS.with(|c| c.set(0));
            assert!(!process_image_messages(vec![plain]).unwrap().1);
            assert_eq!(
                super::super::deepseek_common::SMALL_SCAN_HITS.with(std::cell::Cell::get),
                want_scan,
                "process_image_messages cutoff mismatch len={len}"
            );

            for (label, key) in [
                ("content_placeholder", "content"),
                ("reasoning_placeholder", "reasoning_content"),
            ] {
                let bad = pad_msg(
                    &[("role", json!("user")), (key, json!(IMAGE_PLACEHOLDER))],
                    len,
                );
                assert!(
                    matches!(
                        image_messages_need_rewrite(std::slice::from_ref(&bad)),
                        Err(DsEncodingError::PlaceholderInText)
                    ),
                    "image_messages_need_rewrite missed {label} len={len}"
                );
                assert!(
                    matches!(
                        process_image_messages(vec![bad]),
                        Err(DsEncodingError::PlaceholderInText)
                    ),
                    "process_image_messages missed {label} len={len}"
                );
            }

            let with_blocks = pad_msg(
                &[
                    ("role", json!("user")),
                    ("content", json!("keep")),
                    ("content_blocks", json!([])),
                ],
                len,
            );
            assert!(
                image_messages_need_rewrite(std::slice::from_ref(&with_blocks))
                    .unwrap()
                    .1,
                "image_messages_need_rewrite missed content_blocks len={len}"
            );
            assert!(
                process_image_messages(vec![with_blocks]).unwrap().1,
                "process_image_messages missed content_blocks len={len}"
            );
        }
    }
}
