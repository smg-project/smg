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
//
// The assistant headers follow DeepSeek's API, not the checkpoint's script.
// The script writes `<｜Assistant｜>` and its think token only after a user,
// developer or mid-conversation system turn. DeepSeek's API writes them for
// every assistant message, and ends every prompt with them unless the final
// assistant message is continued. It also renders no reasoning on an
// assistant message that opens the conversation. Which other assistant
// messages render their reasoning stays the script's rule. The API's own
// conversion and encoder place the headers so (deepseek-recipe 0.2.3,
// `dsv41.rs`). A reference built on them gives the API's prompt token count
// for all 77,141 requests of a 2,963-conversation grid the API served on
// 2026-12-15/16, and the script's rule leaves out a header the API writes in
// 41,882 of them. `render_assistant` and `ends_without_generation_header`
// hold the rule. `render_messages` keeps the script's ending for a caller
// that asks for no generation prompt (its `add_generation_prompt`);
// `encode_messages` always ends the prompt as the API does.
//
// The conversation it renders is the API's too: a system message that
// carries nothing is dropped first, as the API's request conversion drops
// it, where the script renders an empty system turn
// (`drop_empty_system_messages`).

use serde_json::{json, Value};

// `DsEncodingError` lives in `deepseek_common` (one type for the three
// renderers); re-exported here because it is part of this module's public
// API, and `pub(super)` items are not reachable from outside `encoders` on
// their own.
pub use super::deepseek_common::DsEncodingError;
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
        mark_grounding_tokens, ASSISTANT, BOS, DSML, EOS, LATEST_REMINDER, THINKING_END,
        THINKING_START, USER,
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
    // `<｜Assistant｜><think>` ends the prompt when thinking is on: the
    // generation header, which the encoder writes whatever the conversation
    // ends on unless the final assistant message is continued, a task's
    // token ends the prompt, or the caller asks for no generation prompt
    // and the conversation ends where the checkpoint's script writes none.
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

/// Mirrors the engine's `_normalize_messages` flattening plus the HF
/// `_validate_no_image_sp_tokens` check (see the header comment above): list
/// content collapses to the text V4.1 encodes, and no text may carry the image
/// placeholder. A message's own content blocks go through the reference's
/// image pass, and when they are its only content (no string content), their
/// text blocks joined by a blank line become its content, as the reference
/// fills it for every role.
fn process_image_messages(mut messages: Vec<Value>) -> Result<Vec<Value>, DsEncodingError> {
    for msg in &mut messages {
        validate_no_image_sp_tokens(msg)?;
        let content_is_text = matches!(msg.get("content"), Some(Value::String(_)));
        let flattened = match msg.get("content") {
            Some(Value::Array(parts)) => Some(flatten_content_parts(parts)?),
            _ => None,
        };
        let blocks = match msg.get("content_blocks") {
            Some(Value::Array(blocks)) => Some(process_content_blocks(text(msg, "role"), blocks)?),
            _ => None,
        };
        if let Some(obj) = msg.as_object_mut() {
            if let Some(text) = flattened {
                obj.insert("content".to_string(), Value::String(text));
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
/// `render_content_block` to mark.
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
            "tool_result" => match block.get("content") {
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
            "text" if text(block, "text").contains(IMAGE_PLACEHOLDER) => {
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
        return match block.get("image_url") {
            Some(Value::String(url)) => !url.is_empty(),
            Some(image_url) => !text(image_url, "url").is_empty(),
            None => false,
        };
    }
    ["source", "url", "data"]
        .iter()
        .any(|key| block.get(key).is_some_and(truthy))
}

/// Mirrors `_validate_no_image_sp_tokens`: user text may not smuggle in the
/// image special token. List content is checked part by part below.
fn validate_no_image_sp_tokens(msg: &Value) -> Result<(), DsEncodingError> {
    for field in ["content", "reasoning_content"] {
        let text = msg.get(field).and_then(|v| v.as_str()).unwrap_or("");
        if text.contains(IMAGE_PLACEHOLDER) {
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
        let part_type = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match part_type {
            "text" | "input_text" | "output_text" => {
                let text = part.get("text").and_then(|v| v.as_str()).unwrap_or("");
                if text.contains(IMAGE_PLACEHOLDER) {
                    return Err(DsEncodingError::PlaceholderInText);
                }
                texts.push(text);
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
        let role = message.get("role").and_then(|v| v.as_str());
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
    text(message, "content").contains(IMAGE)
        || message
            .get("content_blocks")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks
                    .iter()
                    .any(|block| text(block, "text").contains(IMAGE))
            })
}

fn holds_tool_results_alone(message: &Value) -> bool {
    message
        .get("content_blocks")
        .and_then(Value::as_array)
        .is_some_and(|blocks| {
            !blocks.is_empty()
                && !blocks
                    .iter()
                    .any(|block| matches!(text(block, "type"), "text" | "image" | "image_url"))
        })
}

/// Drops each system message that carries nothing, as DeepSeek's API does:
/// its request conversion keeps a system message only when the message has
/// text or tools of its own (deepseek-recipe 0.2.3, `transform_messages`).
/// On deepseek-flash, `[system "", user "hi"]` counts the 5 prompt tokens
/// `[user "hi"]` counts, measured 2026-12-15. A conversation of empty system
/// messages alone renders as no message, 3 prompt tokens with thinking off
/// or on (2026-12-15/16).
///
/// [`render_messages`] drops them before the request's tools or response
/// format take a system message, as the API drops them before its encoder
/// puts those on one. Whether a message is empty is read as the client sent
/// it, before the marks come off: a content of marks alone is text to the
/// API, so that message stays.
///
/// One stays while an assistant's tool results are still awaited
/// (`awaited_tool_results`), and renders its empty system turn as the
/// checkpoint's script does. There is no API prompt to match: DeepSeek's
/// API refuses tool messages that do not follow their calls directly (400,
/// "An assistant message with 'tool_calls' must be followed by tool
/// messages responding to each 'tool_call_id'", measured 2026-12-16 on
/// deepseek-flash), and it does not read content blocks. Dropped, the
/// message would let the results on either side of it merge into one user
/// turn, which the encoder sorts into call order, and their images would
/// not move with them: the gateway plans a tool message's images from
/// `tool_results_in_call_order`, which ends a run of results at a system
/// message, and the checkpoint's script lists the images of content blocks
/// in request order. An image would bind to another result.
///
/// The results are read as the merge and the sort will read them, after the
/// marks come off: a role or a block type with a mark inside, in its key or
/// its value, reads as `tool` or `tool_result` to them, so it does here too.
/// The marks are skipped in place, key by key (`awaited_tool_results`): the
/// cost grows with the number of keys, not with the text, since no content
/// string is read, and nothing is copied.
fn drop_empty_system_messages(messages: &mut Vec<Value>) {
    if !messages.iter().any(is_empty_system) {
        return;
    }
    let mut awaited = awaited_tool_results(messages).into_iter();
    messages.retain(|message| {
        let among_awaited_results = awaited.next().unwrap_or(false);
        among_awaited_results || !is_empty_system(message)
    });
}

/// Whether each message stands where an assistant's tool results are still
/// awaited: after an assistant message with tool calls and before the last
/// of its results. Its results are the ones the encoder sorts by its calls
/// (`sort_tool_results_by_call_order`), up to the next assistant message
/// with a list of calls, whatever id each answers and whatever messages
/// stand between: every tool message, and every user message whose content
/// blocks hold a tool result. Empty when nothing but results stands there:
/// such a request allocates nothing here. Every request the gateway renders
/// for a conversation DeepSeek's API accepts is one: the API takes tool
/// messages only right after their calls, and the gateway sends no content
/// blocks.
///
/// The messages are read as the merge and the sort will read them, with the
/// marks off, but in place: each key looked up (`role`, `tool_calls`,
/// `content_blocks`, a block's `type`) and each role and block type is
/// compared with the marks skipped, so it answers as on the stripped
/// messages without copying them or reading any other string.
fn awaited_tool_results(messages: &[Value]) -> Vec<bool> {
    let mut awaited = Vec::new();
    // The first place still waiting for a result: after the last assistant
    // message with tool calls, then after its latest result.
    let mut waiting_from = None;
    for (index, message) in messages.iter().enumerate() {
        let is_result = match marks::get_without_marks(message, "role").and_then(Value::as_str) {
            Some(role) if marks::matches_without_marks(role, "assistant") => {
                if let Some(calls) =
                    marks::get_without_marks(message, "tool_calls").and_then(Value::as_array)
                {
                    waiting_from = (!calls.is_empty()).then_some(index + 1);
                }
                false
            }
            Some(role) if marks::matches_without_marks(role, "tool") => true,
            Some(role) if marks::matches_without_marks(role, "user") => {
                marks::get_without_marks(message, "content_blocks")
                    .and_then(Value::as_array)
                    .is_some_and(|blocks| blocks.iter().any(is_tool_result_without_marks))
            }
            _ => false,
        };
        if let (true, Some(from)) = (is_result, waiting_from) {
            if from < index {
                awaited.resize(messages.len(), false);
                awaited[from..index].fill(true);
            }
            waiting_from = Some(index + 1);
        }
    }
    awaited
}

/// Whether `block` is a tool result once its marks are off, the block the
/// sort reads with `is_tool_result`: its `type`, key and value, compared
/// with the marks skipped.
fn is_tool_result_without_marks(block: &Value) -> bool {
    marks::get_without_marks(block, "type")
        .and_then(Value::as_str)
        .is_some_and(|kind| marks::matches_without_marks(kind, "tool_result"))
}

/// Whether `message` is a system message with nothing to render: its
/// content is `""`, no part or one empty text part, and it has no content
/// blocks, tools, response format or task of its own. Whitespace is text,
/// and so are two empty parts, which join to a blank line. A task's token
/// follows its message, so a message that names one stays.
///
/// Content blocks (a `content_blocks` list with a block in it) are the
/// checkpoint encoder's own field, which DeepSeek's request conversion does
/// not read. A message that has them stays and renders as that encoder
/// renders it: the image pass fills a content that is no string from the
/// blocks, as that encoder does for every role, and refuses an image block
/// without a source (`process_image_messages`).
fn is_empty_system(message: &Value) -> bool {
    text(message, "role") == "system"
        && match message.get("content") {
            Some(Value::String(content)) => content.is_empty(),
            Some(Value::Array(parts)) => match parts.as_slice() {
                [] => true,
                [part] => text(part, "type") == "text" && text(part, "text").is_empty(),
                _ => false,
            },
            _ => false,
        }
        && !message
            .get("content_blocks")
            .and_then(Value::as_array)
            .is_some_and(|blocks| !blocks.is_empty())
        && !has_tools(message)
        && !message.get("response_format").is_some_and(truthy)
        && !names_task(message)
}

/// Mirrors the reference's `render_message`: one turn's text, by role in the
/// reference's order, then the transition to the next turn. Beside the text,
/// how the turn ends ([`Ending`]): what the transition wrote, else what the
/// turn's own render left.
#[expect(clippy::too_many_arguments)]
fn render_message<'m>(
    index: usize,
    messages: &'m [Value],
    carried_tools: Option<&Option<Vec<&'m Value>>>,
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    reasoning_effort: Option<ReasoningEffort>,
    effort_table: EffortTable,
) -> Result<(String, Ending), DsEncodingError> {
    let mut turn = Turn::read(index, messages)?;
    if let Some(tools) = carried_tools {
        turn.tools.clone_from(tools);
    }
    let mut prompt = render_prefix(&turn, thinking_mode, reasoning_effort, effort_table);
    let mut ending = Ending::Nothing;
    match turn.role {
        "system" => render_system(&turn, &mut prompt),
        "developer" => render_developer(&turn, &mut prompt)?,
        "user" => render_user(&turn, &mut prompt),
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
                &mut prompt,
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
        &mut prompt,
    )?;
    Ok((prompt, transition.unwrap_or(ending)))
}

/// The system token when the conversation opens with a reasoning-effort
/// prompt or a system message, then the reasoning-effort prompt (index 0,
/// thinking mode only).
fn render_prefix(
    turn: &Turn<'_>,
    thinking_mode: ThinkingMode,
    reasoning_effort: Option<ReasoningEffort>,
    effort_table: EffortTable,
) -> String {
    let reasoning_effort_prompt =
        render_reasoning_effort(turn.index, thinking_mode, reasoning_effort, effort_table);
    let mut prompt = String::new();
    if turn.index == 0 && (!reasoning_effort_prompt.is_empty() || turn.role == "system") {
        prompt.push_str(SYSTEM);
    }
    prompt.push_str(&reasoning_effort_prompt);
    prompt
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
    let blocks = turn
        .msg
        .get("content_blocks")
        .and_then(|v| v.as_array())
        .filter(|blocks| !blocks.is_empty());
    match blocks {
        Some(blocks) => {
            let parts: Vec<String> = blocks.iter().map(render_content_block).collect();
            prompt.push_str(&parts.join("\n\n"));
        }
        None => prompt.push_str(turn.content),
    }
}

/// One content block: its text, a tool result in its tags, or an
/// `[Unsupported ...]` marker, as the reference renders them.
fn render_content_block(block: &Value) -> String {
    match text(block, "type") {
        "text" => text(block, "text").to_string(),
        "tool_result" => format!(
            "<tool_result>{}</tool_result>",
            tool_result_text(block.get("content"))
        ),
        other => format!("[Unsupported {other}]"),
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

/// An assistant turn: its own header when no turn before it wrote one (see
/// [`opens_its_own_turn`]), its reasoning closed by the think-end token (in
/// thinking mode, kept after the last user turn or everywhere when thinking
/// is not dropped, never for a task output nor for a message that opens the
/// conversation), its content, its tool calls block, and the end token
/// unless `wo_eos`. Returns how the message ends: [`Ending::LeftOpen`] under
/// `wo_eos`, else [`Ending::Nothing`] after its end token.
///
/// Where the header goes, and that an opening message renders no
/// reasoning, are DeepSeek's API's rules, not the checkpoint script's, which
/// writes the header only from a user-like turn before the message and
/// renders an opening message's reasoning (see the module header): the
/// API's encoder writes `<｜Assistant｜>` with every assistant message and
/// renders reasoning only past index 0 (deepseek-recipe 0.2.3 `dsv41.rs`,
/// `render_message`). Which other messages render their reasoning stays the
/// script's rule, and the header's think token follows it: `<think>` before
/// a rendered reasoning, `</think>` otherwise.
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
        let arguments = tool_call.get("arguments").unwrap_or(&Value::Null);
        prompt.extend(["<", DSML, DSML_TAGS.invoke, " name=\"", name, "\">\n"]);
        push_arguments_dsml(prompt, arguments, &DSML_TAGS);
        prompt.extend(["\n</", DSML, DSML_TAGS.invoke, ">"]);
    }
    prompt.extend(["\n</", DSML, TOOL_CALLS_BLOCK_NAME, ">"]);
}

/// Whether `message` names a quick-instruction task (`task` set and not
/// null): its transition writes the task's token, which opens the next
/// message, a task output, in place of an assistant header.
fn names_task(message: &Value) -> bool {
    message.get("task").is_some_and(|task| !task.is_null())
}

/// Whether the assistant message at `index` writes its own assistant header:
/// it opens the conversation, or follows an assistant message or a system
/// message that opens the conversation, whose transitions write none (see
/// [`push_transition`]). A task output (`after_a_task`, the caller's read of
/// the message before it) follows its task's token instead; a user-like turn
/// before it wrote the header already, and after a latest reminder, which
/// the chat API never sends, the script's layout stays.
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

/// Whether the conversation ends where the checkpoint's script writes no
/// generation header and DeepSeek's API writes one: on an assistant message
/// that is neither continued (`wo_eos`) nor a task output, on a system
/// message that opens the conversation, or on no message at all (the API's
/// encoder writes the header after every conversation that it does not
/// continue, deepseek-recipe 0.2.3 `dsv41.rs`, `render_conversation`). A
/// message that names a task ends on the task's token instead.
fn ends_without_generation_header(messages: &[Value]) -> bool {
    let Some((last, earlier)) = messages.split_last() else {
        return true;
    };
    match text(last, "role") {
        "assistant" => {
            !names_task(last)
                && last.get("wo_eos").and_then(Value::as_bool) != Some(true)
                && !earlier.last().is_some_and(names_task)
        }
        "system" => earlier.is_empty() && !names_task(last),
        _ => false,
    }
}

/// The assistant header: the assistant token, then the think token that
/// opens the reasoning when `opens_thinking`, or closes it.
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
/// turn or everywhere when thinking is not dropped) or closes it. Any other
/// turn writes nothing here. After an assistant message or a system message
/// that opens the conversation, the next assistant message writes its own
/// header ([`render_assistant`]) and [`render_messages`] closes a
/// conversation that ends on one when the generation prompt is asked for;
/// after a latest reminder neither happens, as in the checkpoint's script.
/// Returns what it wrote: [`Ending::AssistantHeader`], the action task's
/// token after it included, or [`Ending::TaskToken`]; `None` when it writes
/// nothing.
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
    let task = turn.msg.get("task").filter(|task| !task.is_null());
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
/// omitted because SMG always renders from scratch. The assistant headers
/// are DeepSeek's API's, not the Python function's (see the module header).
/// Every assistant message opens with one, except a task output, which opens
/// with its task's token. The prompt ends with the generation header unless
/// its final assistant message is continued (`wo_eos`) or a task's token
/// ends it, also after a final assistant message, a lone system message or
/// no message, where the Python function writes none.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "public API mirrors the documented Rust signature with a borrow"
)]
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<String, DsEncodingError> {
    render_messages(messages.to_vec(), None, None, thinking_mode, params, true)
        .map(|(marked, _)| marks::strip(&marked).into_owned())
}

/// How [`render_messages`] ended a prompt: what it wrote last. The tokenizer
/// wrapper reports the render's flags from it, a continued final message for
/// [`Ending::LeftOpen`] and a generation prompt for
/// [`Ending::AssistantHeader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ending {
    /// The assistant header, the generation prompt: the assistant token and
    /// the think token that opens or closes the reasoning, with the action
    /// task's token after them for an action task.
    AssistantHeader,
    /// The final assistant message, left open (`wo_eos`): no end token and
    /// no header after its text.
    LeftOpen,
    /// The token of a task other than the action task.
    TaskToken,
    /// Nothing after the final message, which its own text or end token
    /// ends: a latest reminder, a task output, and, when the generation
    /// prompt is not asked for, a final assistant message, a system message
    /// that opens the conversation, or no message at all.
    Nothing,
}

/// [`encode_messages`] with the renderer's own control tokens marked (see
/// `marks`): the form the tokenizer wrapper encodes by segments, so that a
/// control-token spelling typed in a message stays text. Request strings
/// lose any mark a client wrote into them first. Beside the prompt, how it
/// ended it ([`Ending`]), recorded where it writes the ending.
///
/// `add_generation_prompt` ends the prompt with the generation header
/// wherever the conversation ends, as DeepSeek's API does (what
/// `encode_messages` always asks): also after a final assistant message that
/// is neither continued (`wo_eos`) nor a task output, after a system message
/// that is the conversation's only message, and after no message at all.
/// `false` keeps the ending of the checkpoint's script, which reads no such
/// flag: the header after a final user, developer or mid-conversation system
/// turn, whatever the flag says, and none after any other. The assistant
/// headers inside the conversation are the API's either way.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "borrows `params` as `encode_messages` does"
)]
pub(crate) fn render_messages(
    mut messages: Vec<Value>,
    request_tools: Option<&[Value]>,
    request_response_format: Option<Value>,
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
    add_generation_prompt: bool,
) -> Result<(String, Ending), DsEncodingError> {
    drop_empty_system_messages(&mut messages);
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
                    messages.insert(0, json!({ "role": "system", "content": "" }));
                    0
                }
            },
        )
    } else if request_response_format.is_some() {
        if messages.first().is_none_or(|m| text(m, "role") != "system") {
            messages.insert(0, json!({ "role": "system", "content": "" }));
        }
        Some(0)
    } else {
        None
    };
    if let (Some(format), Some(carrier)) = (
        request_response_format,
        carrier_index.and_then(|index| messages[index].as_object_mut()),
    ) {
        carrier.insert("response_format".into(), format);
    }
    let request_tools = request_tools.map(marks::without_marks);
    // The engine's renderer hands the conversation to this encoder with a
    // `developer` message as written (its developer-to-system rewrite belongs
    // to its template path, which this encoder never takes), so the vendor
    // encoding's own rules apply: dropped before the last user-like turn with
    // the thinking (unless it holds an image, see `holds_image`), a user turn
    // otherwise.
    let messages = marks::into_without_marks(messages);
    let normalized = process_image_messages(messages)?;
    let merged = merge_tool_messages(normalized, IncomingBlocks::Kept);
    let mut full_messages = sort_tool_results_by_call_order(merged);
    let mut prompt = if params.add_default_bos_token {
        BOS.to_string()
    } else {
        String::new()
    };
    // Thinking is never dropped from a conversation that defines tools.
    let mut effective_drop_thinking = params.drop_thinking;
    if request_tools.is_some() || full_messages.iter().any(has_tools) {
        effective_drop_thinking = false;
    }
    if thinking_mode == ThinkingMode::Thinking && effective_drop_thinking {
        let last_user_idx = find_last_turn_index(&full_messages);
        full_messages =
            drop_thinking_messages_keeping(full_messages, last_user_idx, KEPT_ROLES, holds_image);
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
        let (message, message_ending) = render_message(
            idx,
            &full_messages,
            (carrier == Some(idx)).then_some(&carried_tools),
            thinking_mode,
            effective_drop_thinking,
            last_user_idx,
            params.reasoning_effort,
            params.effort_table,
        )?;
        prompt.push_str(&message);
        ending = message_ending;
    }
    if add_generation_prompt && ends_without_generation_header(&full_messages) {
        push_assistant_header(&mut prompt, thinking_mode == ThinkingMode::Thinking);
        ending = Ending::AssistantHeader;
    }
    Ok((prompt, ending))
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

    /// [`encode_messages`] with the generation prompt asked for or not, as
    /// the tokenizer wrapper renders through `render_messages`.
    fn encode_asking(
        messages: &[Value],
        thinking_mode: ThinkingMode,
        encode_params: EncodeParams,
        add_generation_prompt: bool,
    ) -> String {
        render_messages(
            messages.to_vec(),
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
    fn continue_final_message_omits_the_eos_token() {
        let msgs = [
            user("q"),
            json!({"role": "assistant", "reasoning_content": "r", "content": "Sure,", "wo_eos": true}),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>q<｜Assistant｜><think>r</think>Sure,");
    }

    /// The thinking-mode prompt's opening: BOS, the system token and the
    /// default effort line.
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

    /// DeepSeek's API writes the assistant header for every assistant
    /// message, where the checkpoint's script writes it only from a user-like
    /// turn before the message: after another assistant message, at the
    /// start, and after a system message that opens the conversation. Live,
    /// deepseek-flash, thinking off, 2026-12-15: 18,
    /// 9 and 11 prompt tokens for these three conversations, where the
    /// script's renders count 16, 7 and 8.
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

    /// An assistant message's own header sits where DeepSeek's API writes one,
    /// and its think token follows the reasoning the message renders under
    /// the encoder's existing rule: `<think>` before a rendered reasoning,
    /// `</think>` when it renders none. The header's place is the API's; the
    /// reasoning inside it is not this rule's, except that a message that
    /// opens the conversation renders none, as DeepSeek's API renders none
    /// there, even where thinking is not dropped.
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

    /// The prompt ends with the generation header whatever the conversation
    /// ends on, as DeepSeek's API ends it: after a final assistant message,
    /// after a lone system message, and after no message at all. Live,
    /// deepseek-flash, thinking off, 2026-12-15: 9 prompt tokens for the
    /// first conversation and 5 for the second, where the script's renders
    /// count 7 and 3.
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

    /// The script's ending stays where the caller asks for no generation
    /// prompt, where the final assistant message is continued, and on a
    /// task's path, whose token opens the task output in place of a header.
    /// The assistant headers inside the conversation are the API's whatever
    /// the caller asks.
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

    /// [`render_messages`]'s marked render of `messages` and how it says it
    /// ended the prompt, checked against each other: the assistant header
    /// ends the render where the ending says so (the action task's token
    /// after it for an action task), the final message's text where it says
    /// the message is left open (which an empty message's text cannot show:
    /// the test pins those endings exactly), that message's task token where
    /// it says a task's token, and no header where it says nothing.
    fn rendered_ending(
        messages: &[Value],
        thinking_mode: ThinkingMode,
        add_generation_prompt: bool,
    ) -> (String, Ending) {
        let (marked, ending) = render_messages(
            messages.to_vec(),
            None,
            None,
            thinking_mode,
            &params(None),
            add_generation_prompt,
        )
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

    /// [`render_messages`] reports the ending it wrote: the assistant header
    /// after a final user turn whatever the caller asks, and after a final
    /// assistant message, a lone system message or no message when it asks
    /// for the generation prompt, else nothing after them; the final
    /// assistant message left open under `wo_eos`, as the wrapper sets it for
    /// `continue_final_message` and as a message carries it itself (here
    /// under a key spelled with marks, read as the encoder reads it), an
    /// empty one included, whose render ends exactly where the message
    /// opens; a task's token after a message that names a task, the action
    /// task's behind the header, whatever `wo_eos` says; a task output left
    /// open under `wo_eos`, else closed with nothing after it; and nothing
    /// after a latest reminder.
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
        // An empty continuation leaves no text of its own at the end of the
        // render, so the render's exact ending is pinned, marks included: the
        // assistant header that opens the message (the user turn's transition
        // writes it, or the message itself after a system message that opens
        // the conversation) with the think token of the mode, which the empty
        // reasoning's think-end token follows in thinking mode; or the query
        // task's token that opens a task output.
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

    /// The flat prompt [`render_messages`] writes for `messages` with the
    /// request's tools and response format, asking for the generation prompt.
    fn render_request(
        messages: Vec<Value>,
        tools: Option<&[Value]>,
        response_format: Option<Value>,
        thinking_mode: ThinkingMode,
    ) -> String {
        render_messages(
            messages,
            tools,
            response_format,
            thinking_mode,
            &params(None),
            true,
        )
        .map(|(marked, _)| marks::strip(&marked).into_owned())
        .unwrap()
    }

    /// DeepSeek's API drops a system message that carries nothing: an empty
    /// string, no part or one empty text part, named or not. Live,
    /// deepseek-flash, thinking off: `[system "", user "hi"]` counts the 5
    /// prompt tokens `[user "hi"]` counts, and `[user "a", system "", user
    /// "b"]` 7, the two user messages joined (2026-12-15); no part and one
    /// empty text part count 5 too (2026-12-16). Kept, the empty system turn
    /// made them 6 and 8.
    #[test]
    fn an_empty_system_message_is_dropped_as_deepseeks_api_drops_it() {
        for content in [
            json!(""),
            json!([]),
            json!([{ "type": "text", "text": "" }]),
        ] {
            for empty in [
                json!({ "role": "system", "content": content }),
                json!({ "role": "system", "content": content, "name": "n" }),
            ] {
                for (messages, expected) in [
                    (vec![empty.clone(), user("hi")], "<｜User｜>hi"),
                    (
                        vec![user("a"), empty.clone(), user("b")],
                        "<｜User｜>a\n\nb",
                    ),
                    (
                        vec![empty.clone(), system("S"), user("hi")],
                        "<｜System｜>S<｜User｜>hi",
                    ),
                ] {
                    let out =
                        encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
                    assert_eq!(
                        out,
                        format!("<｜begin▁of▁sentence｜>{expected}<｜Assistant｜></think>"),
                        "{messages:?}"
                    );
                }
            }
        }
    }

    /// The messages around a dropped empty system message render as
    /// DeepSeek's API renders them. Live, deepseek-flash, the grid of
    /// 2026-12-15/16: `[user, assistant, system "", assistant]` counts 20
    /// prompt tokens with thinking off, the second assistant message opening
    /// its own header, and `[user, assistant with reasoning, system ""]` 44
    /// with thinking on, the reasoning rendered after the last user turn.
    /// Kept, the empty system turn made them 21 and 41: a system turn past
    /// the first is a user turn here, so it also took the reasoning. A final
    /// assistant message the client continues (`wo_eos`) stays open.
    #[test]
    fn the_messages_around_a_dropped_empty_system_message_render_as_deepseeks_api_renders_them() {
        let between_two_answers = [
            user("USR1 json"),
            assistant("ANS2 json"),
            system(""),
            assistant("ANS4 json"),
        ];
        let out = encode_messages(&between_two_answers, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>USR1 json<｜Assistant｜></think>ANS2 json<｜end▁of▁sentence｜><｜Assistant｜></think>ANS4 json<｜end▁of▁sentence｜><｜Assistant｜></think>");
        let after_a_reasoned_answer =
            [user("USR1 json"), reasoned("ANS2 json", "THK2"), system("")];
        let out = encode_messages(
            &after_a_reasoned_answer,
            ThinkingMode::Thinking,
            &params(None),
        )
        .unwrap();
        assert_eq!(out, format!("{EFFORT_PREFIX}<｜User｜>USR1 json<｜Assistant｜><think>THK2</think>ANS2 json<｜end▁of▁sentence｜><｜Assistant｜><think>"));
        let continued = json!({ "role": "assistant", "content": "Sure,", "wo_eos": true });
        let (marked, ending) = rendered_ending(
            &[user("q"), system(""), continued],
            ThinkingMode::Thinking,
            true,
        );
        assert_eq!(ending, Ending::LeftOpen);
        assert_eq!(
            marks::strip(&marked),
            format!("{EFFORT_PREFIX}<｜User｜>q<｜Assistant｜><think></think>Sure,")
        );
    }

    /// The request's tools go where DeepSeek's API puts them once the empty
    /// system messages are gone: on the empty system message the encoder
    /// puts at the start when no system message stands. A leading empty
    /// message renders as before, the carrier in its place; a second one, or
    /// one between two user messages, renders no turn of its own and takes no
    /// tools. Live, deepseek-flash, two tools, thinking off, the grid of
    /// 2026-12-15/16: `[system "", user]` and `[system "", system "", user]`
    /// count 307 prompt tokens, where the second rendered 308 kept, and
    /// `[user, system "", user]` 312, where the kept message took the tools
    /// between the two user turns.
    #[test]
    fn a_dropped_empty_system_message_leaves_the_tools_to_the_carrier_at_the_start() {
        let tools = weather_tools();
        let prompt_of =
            |messages: Vec<Value>| render_request(messages, Some(&tools), None, ThinkingMode::Chat);
        for (messages, without) in [
            (vec![system(""), user("q")], vec![user("q")]),
            (vec![system(""), system(""), user("q")], vec![user("q")]),
            (
                vec![user("q"), system(""), user("r")],
                vec![user("q"), user("r")],
            ),
        ] {
            let out = prompt_of(messages.clone());
            assert_eq!(out, prompt_of(without), "{messages:?}");
            assert!(
                out.starts_with("<｜begin▁of▁sentence｜><｜System｜>\n\n## Tools\n\n"),
                "{out}"
            );
        }
    }

    /// Without tools, the request's response format goes where DeepSeek's
    /// API puts it once the empty system messages are gone: on a system
    /// message at the very start, an empty one the encoder puts there when
    /// another message opens the conversation. Live, deepseek-flash, thinking
    /// off, the grid of 2026-12-15/16: `[user, system "", user]` counts 37
    /// prompt tokens with `json_object` and 56 with a JSON schema, where the
    /// kept message rendered 38 and 57, and `[system "", user]` 51 with the
    /// schema, as before.
    #[test]
    fn a_dropped_empty_system_message_leaves_the_response_format_at_the_start() {
        let format = json!({ "type": "json_object" });
        let prompt_of = |messages: Vec<Value>| {
            render_request(messages, None, Some(format.clone()), ThinkingMode::Chat)
        };
        for (messages, without) in [
            (vec![system(""), user("q")], vec![user("q")]),
            (
                vec![user("q"), system(""), user("r")],
                vec![user("q"), user("r")],
            ),
        ] {
            let out = prompt_of(messages.clone());
            assert_eq!(out, prompt_of(without), "{messages:?}");
            assert!(
                out.starts_with("<｜begin▁of▁sentence｜><｜System｜>\n\n## Response Format:\n\n"),
                "{out}"
            );
        }
    }

    /// The drop takes only a system message that carries nothing: one with
    /// text, whitespace included, or with an image, a response format, tools
    /// or a task of its own stays where it stands beside the empty one that
    /// goes. Live, deepseek-flash, thinking off: `[system " ", user "hi"]`
    /// counts 7 prompt tokens, as a system message of two empty text parts
    /// does, which join to a blank line, where an empty one counts 5
    /// (2026-12-16). Whether a message is empty is read as the client sent
    /// it: a content of marks alone is text to the API, so it stays, though
    /// its marks come off before it renders.
    #[test]
    fn a_system_message_with_anything_to_render_stays_in_place() {
        let two_empty_parts = json!({ "role": "system", "content": [
            { "type": "text", "text": "" },
            { "type": "text", "text": "" },
        ] });
        let image = json!({ "role": "system", "content": [
            { "type": "image_url", "image_url": { "url": "http://x/1" } },
        ] });
        let with_format = json!({
            "role": "system",
            "content": "",
            "response_format": { "type": "json_object" },
        });
        for (kept, rendered) in [
            (system("S"), "<｜System｜>S"),
            (system(" "), "<｜System｜> "),
            (two_empty_parts, "<｜System｜>\n\n"),
            (image, "<｜System｜><｜deepseek_image｜>"),
            (
                with_format,
                "<｜System｜>\n\n## Response Format:\n\nYou MUST strictly adhere to the \
                 following schema to reply:\n{\"type\": \"json_object\"}",
            ),
            (system("\u{FDD0}"), "<｜System｜>"),
        ] {
            let messages = [system(""), user("q"), kept, user("r")];
            let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
            assert_eq!(
                out,
                format!("<｜begin▁of▁sentence｜><｜User｜>q{rendered}<｜User｜>r<｜Assistant｜></think>"),
                "{messages:?}"
            );
        }
        let with_tools = json!({
            "role": "system",
            "content": "",
            "tools": [{ "type": "function", "function": { "name": "f", "parameters": {} } }],
        });
        let out = encode_messages(
            &[system(""), user("q"), with_tools, user("r")],
            ThinkingMode::Chat,
            &params(None),
        )
        .unwrap();
        assert!(
            out.starts_with("<｜begin▁of▁sentence｜><｜User｜>q<｜System｜>\n\n## Tools\n\n")
                && out.ends_with("<｜User｜>r<｜Assistant｜></think>"),
            "{out}"
        );
        let naming_a_task = json!({ "role": "system", "content": "", "task": "query" });
        let out = encode_messages(
            &[system(""), user("q"), naming_a_task],
            ThinkingMode::Chat,
            &params(None),
        )
        .unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>q<｜System｜><｜query｜>"
        );
    }

    /// A conversation of empty system messages alone renders as no message
    /// at all, as DeepSeek's API renders it: the generation header after the
    /// BOS token, and the request's tools or response format on the system
    /// message the encoder puts at the start for them. Live, deepseek-flash,
    /// one to four empty system messages alike, the grid of 2026-12-15/16: 3
    /// prompt tokens with thinking off or on, 302 and 326 with two tools, 46
    /// and 70 with a JSON schema. Kept, one counted 4 with thinking off and
    /// 29 with it on, its system turn taking the effort line.
    #[test]
    fn a_conversation_of_empty_system_messages_alone_renders_as_no_message() {
        let tools = weather_tools();
        // The JSON schema the measured requests sent, as the shim hands it on.
        let format = json!({
            "type": "object",
            "properties": { "a": { "type": "integer" } },
            "required": ["a"],
        });
        for count in 1..=4 {
            let messages = vec![system(""); count];
            assert_eq!(
                encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap(),
                "<｜begin▁of▁sentence｜><｜Assistant｜></think>",
                "{count}"
            );
            assert_eq!(
                encode_messages(&messages, ThinkingMode::Thinking, &params(None)).unwrap(),
                "<｜begin▁of▁sentence｜><｜Assistant｜><think>",
                "{count}"
            );
            for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
                for (tools, format) in [(Some(&tools[..]), None), (None, Some(format.clone()))] {
                    assert_eq!(
                        render_request(messages.clone(), tools, format.clone(), mode),
                        render_request(vec![], tools, format, mode),
                        "{count}, {mode:?}"
                    );
                }
            }
        }
    }

    /// A system message whose content is empty but whose content blocks are
    /// not stays, and renders as the encoder rendered it before the drop:
    /// the image pass fills its content from the blocks, as the checkpoint's
    /// encoder does for every role, with a text block's text or an image
    /// block's placeholder. An image block without a source is still
    /// refused.
    #[test]
    fn a_system_message_with_content_blocks_stays_and_renders_them() {
        let with_blocks =
            |blocks: Value| json!({ "role": "system", "content": [], "content_blocks": blocks });
        let text_block = with_blocks(json!([{ "type": "text", "text": "Be brief." }]));
        let image_block = with_blocks(json!([
            { "type": "image_url", "image_url": { "url": "http://x/1" } },
        ]));
        for (messages, expected) in [
            (
                vec![text_block.clone(), user("q")],
                "<｜System｜>Be brief.<｜User｜>q",
            ),
            (
                vec![user("q"), text_block, user("r")],
                "<｜User｜>q<｜System｜>Be brief.<｜User｜>r",
            ),
            (
                vec![image_block.clone(), user("q")],
                "<｜System｜><｜deepseek_image｜><｜User｜>q",
            ),
            (
                vec![user("q"), image_block, user("r")],
                "<｜User｜>q<｜System｜><｜deepseek_image｜><｜User｜>r",
            ),
        ] {
            let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
            assert_eq!(
                out,
                format!("<｜begin▁of▁sentence｜>{expected}<｜Assistant｜></think>"),
                "{messages:?}"
            );
        }
        let no_source = with_blocks(json!([{ "type": "image" }]));
        let err = encode_messages(&[no_source, user("q")], ThinkingMode::Chat, &params(None))
            .unwrap_err();
        assert!(
            matches!(
                err,
                DsEncodingError::InvalidMessage { ref msg, .. }
                    if msg == "Image block does not contain a valid source"
            ),
            "{err}"
        );
    }

    /// An empty system message stays while an assistant's tool results are
    /// still awaited: after its tool calls and before the last tool
    /// message, whatever id that answers and whatever stands between.
    /// DeepSeek's API refuses such a request, so there is no API prompt to
    /// match, and the prompt is the one the encoder wrote before the drop,
    /// byte for byte. Dropped, `[calls a and b, tool b, system "", tool a]`
    /// would merge the two results and sort them into call order, where the
    /// gateway's media plan reads the system message as the end of a run and
    /// keeps the image of b first. After the last result the message is
    /// dropped.
    #[test]
    fn an_empty_system_message_stays_while_tool_results_are_awaited() {
        let shot = |name: &str| {
            let url = format!("https://example.com/{name}.png");
            json!([
                { "type": "image_url", "image_url": { "url": url } },
                { "type": "text", "text": format!("about-{name}") },
            ])
        };
        let call = |id: &str| {
            json!({
                "id": id,
                "type": "function",
                "function": { "name": "shot", "arguments": "{}" },
            })
        };
        let calls = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [call("a"), call("b")],
        });
        let result = |id: &str, name: &str| {
            json!({
                "role": "tool",
                "tool_call_id": id,
                "content": shot(name),
            })
        };
        let ask = user("take the screenshots");
        let opening = "<｜begin▁of▁sentence｜><｜User｜>take the screenshots<｜Assistant｜></think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
        for (messages, rest) in [
            (
                vec![ask.clone(), calls.clone(), result("b", "B"), system(""), result("a", "A")],
                "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-B</tool_result><｜System｜><｜User｜><tool_result><｜deepseek_image｜>\n\nabout-A</tool_result><｜Assistant｜></think>",
            ),
            (
                vec![ask.clone(), calls.clone(), system(""), result("b", "B"), result("a", "A")],
                "<｜System｜><｜User｜><tool_result><｜deepseek_image｜>\n\nabout-A</tool_result>\n\n<tool_result><｜deepseek_image｜>\n\nabout-B</tool_result><｜Assistant｜></think>",
            ),
            (
                vec![
                    ask.clone(),
                    calls.clone(),
                    result("b", "B"),
                    user("look again"),
                    system(""),
                    result("a", "A"),
                ],
                "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-B</tool_result>\n\nlook again<｜System｜><｜User｜><tool_result><｜deepseek_image｜>\n\nabout-A</tool_result><｜Assistant｜></think>",
            ),
            (
                vec![ask.clone(), calls.clone(), result("b", "B"), system(""), result("x", "X")],
                "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-B</tool_result><｜System｜><｜User｜><tool_result><｜deepseek_image｜>\n\nabout-X</tool_result><｜Assistant｜></think>",
            ),
        ] {
            let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
            assert_eq!(out, format!("{opening}{rest}"), "{messages:?}");
        }
        let answered = [ask, calls, result("b", "B"), result("a", "A")];
        let mut then_empty = answered.to_vec();
        then_empty.extend([system(""), user("next")]);
        let mut then_user = answered.to_vec();
        then_user.push(user("next"));
        assert_eq!(
            encode_messages(&then_empty, ThinkingMode::Chat, &params(None)).unwrap(),
            encode_messages(&then_user, ThinkingMode::Chat, &params(None)).unwrap(),
            "an empty system message after the last result is dropped"
        );
    }

    /// A user message whose content blocks hold a tool result is one of the
    /// results the encoder sorts by their calls, as a tool message is, so
    /// an empty system message before it stays too. `[calls a, b and c,
    /// tool c, system "", tool b with an image, system "", user with an
    /// image and a's result in its content blocks]` renders byte for byte as
    /// it does with nothing dropped, its images in request order, each where
    /// its message put it: b's inside b's result, then the user's ahead of
    /// a's result. Dropped, the second empty message would let b's result
    /// and the user's blocks merge into one turn, which the sort would open
    /// with a's result and the user's image, ahead of b's.
    #[test]
    fn an_empty_system_message_stays_while_a_result_in_content_blocks_is_awaited() {
        let image = |name: &str| {
            let url = format!("https://example.com/{name}.png");
            json!({ "type": "image_url", "image_url": { "url": url } })
        };
        let call = |id: &str| {
            json!({
                "id": id,
                "type": "function",
                "function": { "name": "shot", "arguments": "{}" },
            })
        };
        let messages = [
            user("take the screenshots"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [call("a"), call("b"), call("c")],
            }),
            json!({ "role": "tool", "tool_call_id": "c", "content": "about-C" }),
            system(""),
            json!({
                "role": "tool",
                "tool_call_id": "b",
                "content": [image("B"), { "type": "text", "text": "about-B" }],
            }),
            system(""),
            json!({
                "role": "user",
                "content_blocks": [
                    image("U"),
                    { "type": "tool_result", "tool_use_id": "a", "content": "about-A" },
                ],
            }),
        ];
        let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            concat!(
                "<｜begin▁of▁sentence｜><｜User｜>take the screenshots<｜Assistant｜></think>",
                "\n\n<｜DSML｜ calls>\n",
                "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                "</｜DSML｜ calls><｜end▁of▁sentence｜>",
                "<｜User｜><tool_result>about-C</tool_result>",
                "<｜System｜>",
                "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-B</tool_result>",
                "<｜System｜>",
                "<｜User｜><｜deepseek_image｜>\n\n<tool_result>about-A</tool_result>",
                "<｜Assistant｜></think>",
            )
        );
        let images: Vec<&str> = out.split(IMAGE_PLACEHOLDER).skip(1).collect();
        assert!(
            matches!(
                images.as_slice(),
                [of_b, of_user] if of_b.starts_with("\n\nabout-B</tool_result>")
                    && of_user.starts_with("\n\n<tool_result>about-A</tool_result>")
            ),
            "{out}"
        );
    }

    /// The results are read as the merge and the sort read them, after the
    /// marks come off. `[calls a, b and c, user with c's result, system "",
    /// user with b's result and its image, system "", user with an image and
    /// a's result]`, a's block typed `"tool_\u{FDD0}result"`, renders byte
    /// for byte as it does with nothing dropped, each image in its place:
    /// b's inside b's result, then the user's ahead of a's result. Read as
    /// sent, a's block would be no result, so the second empty message would
    /// go, and the sort would put a's result and the user's image ahead of
    /// b's: placeholders for the user's image then b's, payloads b's then
    /// the user's.
    #[test]
    fn an_empty_system_message_stays_while_a_result_typed_with_a_mark_is_awaited() {
        let image = |name: &str| {
            let url = format!("https://example.com/{name}.png");
            json!({ "type": "image_url", "image_url": { "url": url } })
        };
        let call = |id: &str| {
            json!({
                "id": id,
                "type": "function",
                "function": { "name": "shot", "arguments": "{}" },
            })
        };
        let user_with = |blocks: Value| json!({ "role": "user", "content_blocks": blocks });
        let messages = [
            user("take the screenshots"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [call("a"), call("b"), call("c")],
            }),
            user_with(json!([
                { "type": "tool_result", "tool_use_id": "c", "content": "about-C" },
            ])),
            system(""),
            user_with(json!([{
                "type": "tool_result",
                "tool_use_id": "b",
                "content": [image("B"), { "type": "text", "text": "about-B" }],
            }])),
            system(""),
            user_with(json!([
                image("U"),
                { "type": "tool_\u{FDD0}result", "tool_use_id": "a", "content": "about-A" },
            ])),
        ];
        let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
        assert_eq!(
            out,
            concat!(
                "<｜begin▁of▁sentence｜><｜User｜>take the screenshots<｜Assistant｜></think>",
                "\n\n<｜DSML｜ calls>\n",
                "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                "</｜DSML｜ calls><｜end▁of▁sentence｜>",
                "<｜User｜><tool_result>about-C</tool_result>",
                "<｜System｜>",
                "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-B</tool_result>",
                "<｜System｜>",
                "<｜User｜><｜deepseek_image｜>\n\n<tool_result>about-A</tool_result>",
                "<｜Assistant｜></think>",
            )
        );
        let images: Vec<&str> = out.split(IMAGE_PLACEHOLDER).skip(1).collect();
        assert!(
            matches!(
                images.as_slice(),
                [of_b, of_user] if of_b.starts_with("\n\nabout-B</tool_result>")
                    && of_user.starts_with("\n\n<tool_result>about-A</tool_result>")
            ),
            "{out}"
        );
    }

    /// A role is read as the merge reads it too: a tool message whose role
    /// has a mark inside, in its value or in its key, is a tool message once
    /// the marks come off, so an empty system message before it stays.
    /// `[calls a and b, tool b, system "", tool a]`, a's role so marked,
    /// renders byte for byte as it does with nothing dropped, each image in
    /// its own result. Read as sent, a's message would be no result, so the
    /// empty message would go, and the two results would merge and sort a's
    /// result and its image ahead of b's.
    #[test]
    fn an_empty_system_message_stays_while_a_tool_message_with_a_marked_role_is_awaited() {
        let shot = |name: &str| {
            let url = format!("https://example.com/{name}.png");
            json!([
                { "type": "image_url", "image_url": { "url": url } },
                { "type": "text", "text": format!("about-{name}") },
            ])
        };
        let call = |id: &str| {
            json!({
                "id": id,
                "type": "function",
                "function": { "name": "shot", "arguments": "{}" },
            })
        };
        let calls = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [call("a"), call("b")],
        });
        let result_of_b = json!({ "role": "tool", "tool_call_id": "b", "content": shot("B") });
        for result_of_a in [
            json!({ "role": "to\u{FDD0}ol", "tool_call_id": "a", "content": shot("A") }),
            json!({ "ro\u{FDD1}le": "tool", "tool_call_id": "a", "content": shot("A") }),
        ] {
            let messages = [
                user("take the screenshots"),
                calls.clone(),
                result_of_b.clone(),
                system(""),
                result_of_a,
            ];
            let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
            assert_eq!(
                out,
                concat!(
                    "<｜begin▁of▁sentence｜><｜User｜>take the screenshots<｜Assistant｜></think>",
                    "\n\n<｜DSML｜ calls>\n",
                    "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                    "<｜DSML｜ invoke name=\"shot\">\n\n</｜DSML｜ invoke>\n",
                    "</｜DSML｜ calls><｜end▁of▁sentence｜>",
                    "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-B</tool_result>",
                    "<｜System｜>",
                    "<｜User｜><tool_result><｜deepseek_image｜>\n\nabout-A</tool_result>",
                    "<｜Assistant｜></think>",
                ),
                "{messages:?}"
            );
        }
    }

    /// The other keys the wait reads are read with the marks skipped too: a
    /// mark in the assistant's `tool_calls` key, in a user message's
    /// `content_blocks` key or in a block's `type` key leaves the prompt of
    /// `[calls a and b, tool b, system "", a's result]` as it is with the
    /// marks taken off first, the two results apart. Read as sent, each would
    /// hide the calls or a's result, so the empty message would go, and the
    /// two results would merge and sort a's ahead of b's.
    #[test]
    fn an_empty_system_message_stays_while_a_result_behind_a_marked_key_is_awaited() {
        let shot = |name: &str| {
            let url = format!("https://example.com/{name}.png");
            json!([
                { "type": "image_url", "image_url": { "url": url } },
                { "type": "text", "text": format!("about-{name}") },
            ])
        };
        let call = |id: &str| {
            json!({
                "id": id,
                "type": "function",
                "function": { "name": "shot", "arguments": "{}" },
            })
        };
        let calls = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [call("a"), call("b")],
        });
        let result_of_a = json!({ "role": "tool", "tool_call_id": "a", "content": shot("A") });
        for (calls, result_of_a) in [
            (
                json!({
                    "role": "assistant",
                    "content": "",
                    "tool_\u{FDD1}calls": [call("a"), call("b")],
                }),
                result_of_a,
            ),
            (
                calls.clone(),
                json!({ "role": "user", "content_\u{FDD0}blocks": [
                    { "type": "tool_result", "tool_use_id": "a", "content": shot("A") },
                ] }),
            ),
            (
                calls.clone(),
                json!({ "role": "user", "content_blocks": [
                    { "ty\u{FDD1}pe": "tool_result", "tool_use_id": "a", "content": shot("A") },
                ] }),
            ),
        ] {
            let messages = [
                user("take the screenshots"),
                calls,
                json!({ "role": "tool", "tool_call_id": "b", "content": shot("B") }),
                system(""),
                result_of_a,
            ];
            let out = encode_messages(&messages, ThinkingMode::Chat, &params(None)).unwrap();
            let unmarked_first = encode_messages(
                &marks::without_marks(&messages),
                ThinkingMode::Chat,
                &params(None),
            )
            .unwrap();
            assert_eq!(out, unmarked_first, "{messages:?}");
            assert!(
                out.contains("about-B</tool_result><｜System｜><｜User｜><tool_result>"),
                "{out}"
            );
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

    /// The thinking-drop removes a developer message that comes before the
    /// last user turn, which can leave two assistant messages adjacent: the
    /// second then opens with its own header, `</think>` before the reasoning
    /// it does not render, as DeepSeek's API opens every assistant message
    /// (the API reads the developer message as a system message and keeps
    /// it). In chat mode the developer message stays, a user turn whose
    /// transition writes the header.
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
    /// here) and the system message left opens the conversation, so the
    /// generation header follows it as it follows any lone system message;
    /// in chat mode it stays a user turn and the mid-conversation system
    /// message, with its own system token, opens the turn.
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
        let err = render_message(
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
    /// its `current_revision` for the others). The recordings are the
    /// checkpoint script's, so they render with its ending (`render_messages`
    /// with `add_generation_prompt: false`). `encode_messages`, which always
    /// asks for the generation prompt, ends each case that closes on an
    /// assistant message (neither continued nor a task output) with the
    /// header DeepSeek's API writes there, and every other case as recorded.
    /// No recorded case holds an assistant message that the script leaves
    /// without a header.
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
                DsEncodingError::InvalidMessage { ref msg, .. }
                    if msg == "Image block does not contain a valid source"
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
            messages,
            tools,
            None,
            ThinkingMode::Chat,
            &params(None),
            true,
        )
        .map(|(marked, _)| marked)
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
}
