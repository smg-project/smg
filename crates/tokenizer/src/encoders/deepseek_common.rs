//! What the DeepSeek renderers (V3.2, V4, V4.1) share, implemented and
//! tested once: the error type (`DsEncodingError`), the JSON spelling and
//! the OpenAI-shape readers every one of them uses, the message read
//! (`Turn`) with the two refusals every dialect spells the same way, the
//! last-user index predicates, the quick-instruction task tokens, the
//! tools-and-response-format section of a system or developer turn, the
//! drop-thinking filter every revision runs with its own kept roles, and the
//! V4 family's message preprocessing
//! (tool-message merging, tool-result sorting, DSML argument
//! rendering, the tools template), which V4 and V4.1 run with their own DSML
//! tag strings (V4 bare `invoke`/`parameter`; V4.1 ` invoke`/` parameter`
//! with a leading space).
//!
//! V3.2's tool-message handling, drop-thinking role set, DSML argument
//! rendering and tools template are different algorithms and texts under
//! some of the same names; they stay in `deepseek_v32.rs`.

use std::{borrow::Cow, sync::OnceLock};

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use serde_json::{json, Value};
use thiserror::Error;

use super::{
    marks::{self, control, PromptSink},
    truthy,
};
use crate::{
    chat_template::{NativeToolsFormat, PreparedTools},
    json_dumps,
};

// ---------------------------------------------------------------------------
// The family's special tokens, shared by the V3.2, V4 and V4.1 renderers (each
// re-exports the public ones under its own path). Copied verbatim from the
// Python sources, which agree on them; a version's own markers stay with it.
// ---------------------------------------------------------------------------
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const THINKING_START_TOKEN: &str = "<think>";
pub const THINKING_END_TOKEN: &str = "</think>";
pub const DSML_TOKEN: &str = "｜DSML｜";
pub(super) const USER_SP_TOKEN: &str = "<｜User｜>";
pub(super) const ASSISTANT_SP_TOKEN: &str = "<｜Assistant｜>";
#[cfg(test)]
pub(super) const LATEST_REMINDER_SP_TOKEN: &str = "<｜latest_reminder｜>";

// The same tokens as the renderers write them into a prompt: marked as the
// renderer's own control tokens (see `marks`), so that the same spelling in
// request text stays text. The flat `encode_messages` output strips the marks.
pub(super) const BOS: &str = control!("<｜begin▁of▁sentence｜>");
pub(super) const EOS: &str = control!("<｜end▁of▁sentence｜>");
pub(super) const THINKING_START: &str = control!("<think>");
pub(super) const THINKING_END: &str = control!("</think>");
pub(super) const DSML: &str = control!("｜DSML｜");
pub(super) const USER: &str = control!("<｜User｜>");
pub(super) const ASSISTANT: &str = control!("<｜Assistant｜>");
pub(super) const LATEST_REMINDER: &str = control!("<｜latest_reminder｜>");

/// The grounding tokens of the V4 family. The renderer makes them control
/// tokens only in an assistant message's content or reasoning (a vision
/// model's earlier answer quotes them), as the family's reference library
/// says. Everywhere else they stay text, a tool call's parameters included.
/// vLLM's port does both the same way. DeepSeek's official API keeps them
/// text in parameters, content and reasoning alike, and
/// DeepSeek-V4.1-Flash-1214's own encoder makes them control tokens in all
/// three.
const GROUNDING_TOKENS: [&str; 8] = [
    "<｜ref｜>",
    "<｜/ref｜>",
    "<｜box｜>",
    "<｜/box｜>",
    "<｜point｜>",
    "<｜/point｜>",
    "<｜polygon｜>",
    "<｜/polygon｜>",
];

/// Assistant content or reasoning with each grounding token in it marked as
/// a control token, the rest left as it is; borrowed when it has none.
pub(super) fn mark_grounding_tokens(text: &str) -> Cow<'_, str> {
    static MATCHER: OnceLock<AhoCorasick> = OnceLock::new();
    if !text.contains('<') {
        return Cow::Borrowed(text);
    }
    let matcher = MATCHER.get_or_init(|| {
        #[expect(
            clippy::expect_used,
            reason = "a fixed list of non-empty literal patterns always builds"
        )]
        AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .build(GROUNDING_TOKENS)
            .expect("the grounding tokens form an automaton")
    });
    let mut marked = String::new();
    let mut cursor = 0;
    for found in matcher.find_iter(text) {
        marked.push_str(&text[cursor..found.start()]);
        marked.push_str(&marks::mark(GROUNDING_TOKENS[found.pattern().as_usize()]));
        cursor = found.end();
    }
    if cursor == 0 {
        return Cow::Borrowed(text);
    }
    marked.push_str(&text[cursor..]);
    Cow::Owned(marked)
}

/// DSML tag strings that differ between the V4-family DSML dialects.
///
/// V4 uses bare `invoke`/`parameter`; V4.1 uses ` invoke`/` parameter` (a
/// leading space on each). The block name (`tool_calls` vs. ` calls`) is
/// passed beside the tags where it is needed ([`render_v4_tools_template`]),
/// since each renderer's `render_message` writes it on its own as well.
#[derive(Debug)]
pub(super) struct DsmlTags {
    pub invoke: &'static str,
    pub parameter: &'static str,
}

/// Errors raised when a message list is malformed: one type for the three
/// renderers, each of which re-exports it under its own path as the error
/// of its `encode_messages`. The first three variants are the refusals
/// every dialect's reference raises with the same sentence; the rest are
/// grouped by the dialects that raise them (V3.2; V4 and V4.1; V4.1).
///
/// `pub`, not `pub(super)`: `deepseek_common` itself stays a private module,
/// so this is only ever reachable through the renderers' re-exports, never
/// directly.
#[derive(Debug, Error)]
pub enum DsEncodingError {
    #[error("Index {index} out of range for messages list of length {len}")]
    IndexOutOfRange { index: usize, len: usize },
    #[error("Invalid message for role `{role}`: {msg}")]
    InvalidMessage { role: String, msg: String },
    #[error("Unknown role: {0}")]
    UnknownRole(String),
    // --- V3.2 only -----------------------------------------------------
    #[error("{}", InvalidToolMessagesDisplay(Some(*index), context))]
    InvalidToolMessages { index: usize, context: String },
    #[error("No tool calls but found tool output")]
    NoToolCalls,
    #[error("thinking mode: invalid message without reasoning_content/tool_calls after last user message: {0}")]
    MissingReasoningOrToolCalls(String),
    #[error("Failed to parse tool-call arguments as JSON: {0}")]
    InvalidToolArgumentsJson(#[source] serde_json::Error),
    // --- V4 and V4.1 ---------------------------------------------------
    #[error("DeepSeek V4 merges tool messages into user; preprocess via merge_tool_messages first (got tool message at index {0})")]
    UnmergedToolRole(usize),
    #[error(
        "Invalid task `{0}`. Valid tasks are: action, query, authority, domain, title, read_url"
    )]
    InvalidTask(String),
    // --- V4.1 only -----------------------------------------------------
    #[error("Message text contains the image special token `<｜deepseek_image｜>`; images must be sent as image content parts")]
    PlaceholderInText,
    #[error("Invalid reasoning effort `{0}`: expected an integer within [1, 100] or one of minimal, low, medium, high, xhigh, max, ultra")]
    InvalidReasoningEffort(String),
    #[error("Unsupported content part type `{0}`: only text and image parts are supported")]
    UnsupportedContentPart(String),
}

pub(crate) struct InvalidToolMessagesDisplay<'a>(pub(crate) Option<usize>, pub(crate) &'a str);

impl std::fmt::Display for InvalidToolMessagesDisplay<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(index) => write!(f, "Invalid messages at {index}: {}", self.1),
            None => write!(f, "Invalid messages: {}", self.1),
        }
    }
}

/// Maximum field count scanned linearly before falling back to hashed lookup.
pub(crate) const SMALL_OBJECT_MAX: usize = 6;

#[cfg(test)]
thread_local! {
    pub(super) static SMALL_SCAN_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A field of a JSON object, as `Value::get` reads it. `preserve_order` makes `Map`
/// an `IndexMap`, whose `get` SipHashes the key; a scan is cheaper on the few-key
/// objects messages are, so objects up to [`SMALL_OBJECT_MAX`] keys are scanned.
#[inline]
pub(crate) fn field<'m>(msg: &'m Value, key: &str) -> Option<&'m Value> {
    crate::small_map::get(msg.as_object()?, key, SMALL_OBJECT_MAX)
}

/// Mirrors V4's `find_last_user_index`: returns `None` if no user/developer
/// message exists (Python returns -1).
///
/// V4.1 widens this definition (a mid-conversation system message also counts)
/// and therefore keeps its own version; only the "is this index at or after
/// the last user turn" predicate below is shared.
pub(super) fn find_last_user_index(messages: &[Value]) -> Option<usize> {
    for idx in (0..messages.len()).rev() {
        let role = field(&messages[idx], "role").and_then(Value::as_str);
        if matches!(role, Some("user") | Some("developer")) {
            return Some(idx);
        }
    }
    None
}

/// Returns `true` when `index >= last_user_idx` in the Python sense, treating
/// the "no user message" case (-1) as: every non-negative index satisfies it.
///
/// Used by [`drop_thinking_messages`] here and by the V3.2, V4, and V4.1
/// renderers.
pub(super) fn at_or_after_last_user(index: usize, last_user_idx: Option<usize>) -> bool {
    match last_user_idx {
        Some(idx) => index >= idx,
        None => true,
    }
}

/// Returns `true` when `index > last_user_idx` in the Python sense, with the
/// same reading of "no user message" as [`at_or_after_last_user`].
pub(super) fn after_last_user(index: usize, last_user_idx: Option<usize>) -> bool {
    match last_user_idx {
        Some(idx) => index > idx,
        None => true,
    }
}

/// The quick-instruction task tokens (`<｜action｜>`, `<｜query｜>`, ...) of
/// the V4 family, by the `task` a user message names, marked as the
/// renderer's control tokens; `None` for a task the encoders reject.
pub(super) fn task_sp_token(task: &str) -> Option<&'static str> {
    match task {
        "action" => Some(control!("<｜action｜>")),
        "query" => Some(control!("<｜query｜>")),
        "authority" => Some(control!("<｜authority｜>")),
        "domain" => Some(control!("<｜domain｜>")),
        "title" => Some(control!("<｜title｜>")),
        "read_url" => Some(control!("<｜read_url｜>")),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Preprocessing: merge tool messages and sort tool results.
// ---------------------------------------------------------------------------
/// What a user message's own `content_blocks` list means to a dialect's
/// merge: V4's reference rebuilds every user message from its `content` (a
/// list the message carries is dropped), V4.1's keeps the list it carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum IncomingBlocks {
    Rebuilt,
    Kept,
}

/// Whether [`merge_tool_messages`] could change the rendered prompt: a `tool` turn, a user
/// turn after a user whose `task` is absent or null, or (under [`IncomingBlocks::Rebuilt`])
/// a user turn with a key the rebuild drops. A lone user turn still gains `content_blocks`
/// (and clears `content`) when merged, rendering identically only because `render_user` and
/// `holds_tool_results_alone` treat missing or non-array `content_blocks` as that single block.
pub(super) fn merge_tool_messages_would_change(
    messages: &[Value],
    incoming: IncomingBlocks,
) -> bool {
    let mut prev_user_mergeable = false;
    for msg in messages {
        let role = text(msg, "role");
        if role == "tool" {
            return true;
        }
        if role == "user" {
            if prev_user_mergeable {
                return true;
            }
            if incoming == IncomingBlocks::Rebuilt
                && msg.as_object().is_some_and(|obj| {
                    obj.keys().any(|k| {
                        !matches!(k.as_str(), "role" | "content" | "task" | "wo_eos" | "mask")
                    })
                })
            {
                return true;
            }
            prev_user_mergeable = field(msg, "task").is_none_or(Value::is_null);
        } else {
            prev_user_mergeable = false;
        }
    }
    false
}

pub(super) fn merge_tool_messages(messages: Vec<Value>, incoming: IncomingBlocks) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::with_capacity(messages.len());
    for mut msg in messages {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let (is_tool, is_user) = (role == "tool", role == "user");
        if is_tool {
            let mut block = serde_json::Map::with_capacity(3);
            block.insert("type".to_string(), Value::String("tool_result".to_string()));
            block.insert(
                "tool_use_id".to_string(),
                taken_or_empty(&mut msg, "tool_call_id"),
            );
            block.insert("content".to_string(), taken_or_empty(&mut msg, "content"));
            let tool_block = Value::Object(block);
            // Append to a previous user message that already has content_blocks.
            let prev_blocks = merged.last_mut().and_then(|prev| {
                let prev_role = prev.get("role").and_then(|v| v.as_str()).unwrap_or("");
                if prev_role == "user" {
                    prev.get_mut("content_blocks")
                        .and_then(|v| v.as_array_mut())
                } else {
                    None
                }
            });
            match prev_blocks {
                Some(blocks) => blocks.push(tool_block),
                None => {
                    let mut user = serde_json::Map::with_capacity(2);
                    user.insert("role".to_string(), Value::String("user".to_string()));
                    user.insert("content_blocks".to_string(), Value::Array(vec![tool_block]));
                    merged.push(Value::Object(user));
                }
            }
        } else if is_user {
            let own = match incoming {
                IncomingBlocks::Kept => msg
                    .get_mut("content_blocks")
                    .and_then(Value::as_array_mut)
                    .map(std::mem::take),
                IncomingBlocks::Rebuilt => None,
            }
            .unwrap_or_else(|| {
                // Move `content` into the single non-empty text block; `render_user` reads
                // `content_blocks` when present and never reads `turn.content` again.
                let mut block = serde_json::Map::with_capacity(2);
                block.insert("type".to_string(), Value::String("text".to_string()));
                block.insert("text".to_string(), taken_or_empty(&mut msg, "content"));
                vec![Value::Object(block)]
            });
            let prev_blocks = merged.last_mut().and_then(|prev| {
                let prev_role = prev.get("role").and_then(|v| v.as_str()).unwrap_or("");
                let prev_task_none = prev.get("task").map(Value::is_null).unwrap_or(true);
                if prev_role == "user" && prev_task_none {
                    prev.get_mut("content_blocks")
                        .and_then(|v| v.as_array_mut())
                } else {
                    None
                }
            });
            if let Some(blocks) = prev_blocks {
                blocks.extend(own);
                continue;
            }
            let new_msg = match incoming {
                // The reference keeps the message as written, its blocks set.
                IncomingBlocks::Kept => {
                    if let Some(obj) = msg.as_object_mut() {
                        obj.insert("content_blocks".to_string(), Value::Array(own));
                    }
                    msg
                }
                IncomingBlocks::Rebuilt => {
                    let mut obj = serde_json::Map::with_capacity(6);
                    obj.insert("role".to_string(), Value::String("user".to_string()));
                    obj.insert("content".to_string(), Value::String(String::new()));
                    obj.insert("content_blocks".to_string(), Value::Array(own));
                    // Preserve extra fields (task, wo_eos, mask, etc.).
                    for key in ["task", "wo_eos", "mask"] {
                        if let Some(v) = msg.get_mut(key) {
                            obj.insert(key.to_string(), v.take());
                        }
                    }
                    Value::Object(obj)
                }
            };
            merged.push(new_msg);
        } else {
            merged.push(msg);
        }
    }
    merged
}

/// The value of `key` moved out of a message that is consumed, or an empty
/// string where the message has none.
fn taken_or_empty(msg: &mut Value, key: &str) -> Value {
    msg.get_mut(key)
        .map(Value::take)
        .unwrap_or_else(|| Value::String(String::new()))
}

/// Whether [`sort_tool_results_by_call_order`] has any user turn with multiple tool results.
pub(super) fn tool_results_need_sorting(messages: &[Value]) -> bool {
    messages.iter().any(|msg| {
        text(msg, "role") == "user"
            && field(msg, "content_blocks")
                .and_then(Value::as_array)
                .is_some_and(|blocks| {
                    blocks
                        .iter()
                        .filter(|b| text(b, "type") == "tool_result")
                        .count()
                        > 1
                })
    })
}

/// Sort `tool_result` blocks within user messages by the tool-call order
/// of the *preceding* assistant turn.
pub(super) fn sort_tool_results_by_call_order(messages: Vec<Value>) -> Vec<Value> {
    if !tool_results_need_sorting(&messages) {
        return messages;
    }
    let mut out = messages;
    let mut last_tool_call_order: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for msg in &mut out {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "assistant" {
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                last_tool_call_order.clear();
                for (idx, tc) in tcs.iter().enumerate() {
                    let tc_id = tc
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                        .or_else(|| {
                            tc.get("function")
                                .and_then(|f| f.get("id"))
                                .and_then(|v| v.as_str())
                                .map(str::to_string)
                        });
                    if let Some(id) = tc_id {
                        last_tool_call_order.insert(id, idx);
                    }
                }
            }
        } else if role == "user" {
            if let Some(blocks) = msg.get("content_blocks").and_then(|v| v.as_array()) {
                let tool_blocks: Vec<&Value> = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(|v| v.as_str()) == Some("tool_result"))
                    .collect();
                if tool_blocks.len() > 1 && !last_tool_call_order.is_empty() {
                    let mut sorted: Vec<Value> = tool_blocks.iter().map(|b| (*b).clone()).collect();
                    sorted.sort_by_key(|b| {
                        b.get("tool_use_id")
                            .and_then(|v| v.as_str())
                            .and_then(|id| last_tool_call_order.get(id).copied())
                            .unwrap_or(0)
                    });
                    let mut sorted_idx = 0;
                    let mut new_blocks: Vec<Value> = Vec::with_capacity(blocks.len());
                    for block in blocks {
                        if block.get("type").and_then(|v| v.as_str()) == Some("tool_result") {
                            new_blocks.push(sorted[sorted_idx].clone());
                            sorted_idx += 1;
                        } else {
                            new_blocks.push(block.clone());
                        }
                    }
                    if let Some(obj) = msg.as_object_mut() {
                        obj.insert("content_blocks".to_string(), Value::Array(new_blocks));
                    }
                }
            }
        }
    }
    out
}

/// The roles V4 and V4.1 keep whole in [`drop_thinking_messages`].
pub(super) const KEPT_ROLES: &[&str] = &[
    "user",
    "system",
    "tool",
    "latest_reminder",
    "direct_search_results",
];

/// Action [`drop_thinking_messages`] takes on one message.
enum Dropped {
    Kept,
    Stripped,
    Gone,
}

fn dropped(at: usize, msg: &Value, last_user_idx: Option<usize>, kept_roles: &[&str]) -> Dropped {
    let role = text(msg, "role");
    if kept_roles.contains(&role) || at_or_after_last_user(at, last_user_idx) {
        Dropped::Kept
    } else if role == "assistant" {
        Dropped::Stripped
    } else {
        Dropped::Gone
    }
}

/// Drop reasoning_content from earlier assistant turns and remove non-essential
/// developer messages before the last user.
///
/// `last_user_idx` is passed in rather than recomputed because the
/// revisions disagree on what the "last user turn" is: V3.2 and V4 count only
/// user/developer messages ([`find_last_user_index`]), while V4.1 also counts
/// mid-conversation system messages.
///
/// `kept_roles` are the roles a revision keeps whole wherever they stand:
/// [`KEPT_ROLES`] for V4 and V4.1; V3.2 has no reminder and search-result
/// roles and drops such a message before the last user turn. The rest of the
/// filtering is the same for every revision.
pub(super) fn drop_thinking_messages(
    messages: Vec<Value>,
    last_user_idx: Option<usize>,
    kept_roles: &[&str],
) -> Vec<Value> {
    retain_thinking_messages(messages, last_user_idx, kept_roles, |_| false, None)
}

/// [`drop_thinking_messages`], returning each surviving message's index in the
/// input slice alongside the filtered messages.
pub(super) fn drop_thinking_messages_with_indices(
    messages: Vec<Value>,
    last_user_idx: Option<usize>,
    kept_roles: &[&str],
) -> (Vec<Value>, Vec<usize>) {
    let mut indices = Vec::with_capacity(messages.len());
    let dropped = retain_thinking_messages(
        messages,
        last_user_idx,
        kept_roles,
        |_| false,
        Some(&mut indices),
    );
    (dropped, indices)
}

/// [`drop_thinking_messages`], keeping besides every message of another role
/// that `keep` holds to.
pub(super) fn drop_thinking_messages_keeping(
    messages: Vec<Value>,
    last_user_idx: Option<usize>,
    kept_roles: &[&str],
    keep: impl Fn(&Value) -> bool,
) -> Vec<Value> {
    retain_thinking_messages(messages, last_user_idx, kept_roles, keep, None)
}

fn retain_thinking_messages(
    mut messages: Vec<Value>,
    last_user_idx: Option<usize>,
    kept_roles: &[&str],
    keep: impl Fn(&Value) -> bool,
    mut orig_indices: Option<&mut Vec<usize>>,
) -> Vec<Value> {
    let mut idx = 0;
    messages.retain_mut(|msg| {
        let at = idx;
        idx += 1;
        let retained = match dropped(at, msg, last_user_idx, kept_roles) {
            Dropped::Kept => true,
            Dropped::Stripped => {
                if let Some(obj) = msg.as_object_mut() {
                    obj.remove("reasoning_content");
                }
                true
            }
            Dropped::Gone => keep(msg),
        };
        if retained {
            if let Some(indices) = orig_indices.as_deref_mut() {
                indices.push(at);
            }
        }
        retained
    });
    messages
}

/// Whether [`drop_thinking_messages`] would remove or edit any entry of `messages`.
pub(super) fn drop_thinking_would_change(
    messages: &[Value],
    last_user_idx: Option<usize>,
    kept_roles: &[&str],
) -> bool {
    drop_thinking_would_change_keeping(messages, last_user_idx, kept_roles, |_| false)
}

/// Whether [`drop_thinking_messages_keeping`] would remove or edit any entry of `messages`.
pub(super) fn drop_thinking_would_change_keeping(
    messages: &[Value],
    last_user_idx: Option<usize>,
    kept_roles: &[&str],
    keep: impl Fn(&Value) -> bool,
) -> bool {
    messages.iter().enumerate().any(
        |(at, msg)| match dropped(at, msg, last_user_idx, kept_roles) {
            Dropped::Kept => false,
            Dropped::Stripped => field(msg, "reasoning_content").is_some(),
            Dropped::Gone => !keep(msg),
        },
    )
}

/// Encode a single tool call's `arguments` value into `<DSML_TOKEN><parameter>`
/// blocks, mirroring the reference `encode_arguments_to_dsml` (HF
/// `encoding.py`, identical in the engine's port).
///
/// `arguments` may arrive as a JSON *string* (raw OpenAI tool_calls) or as an
/// already-parsed value — `model_gateway`'s `process_tool_call_arguments`
/// parses the client's string before the chat template runs, so an object
/// arrives as an object and any other payload (array, number, bool, null) as
/// that value. A string is JSON-parsed at most twice (tolerating a
/// double-encoded object), stopping at the first non-string result or the
/// first parse failure. Whatever is then not an object — an unparsable
/// string, a parsed or pre-parsed non-object, `Value::Null` for a call with no
/// `arguments` at all — renders as the single parameter `arguments` holding
/// the ORIGINAL value: `string="true"` with the raw text when it was a string,
/// otherwise `string="false"` with its JSON. Never errors (unlike V3.2, which
/// propagates a parse error).
pub(super) fn encode_arguments_to_dsml(arguments: &Value, tags: &DsmlTags) -> String {
    let mut out = String::new();
    push_arguments_dsml(&mut out, arguments, tags);
    out
}

/// [`encode_arguments_to_dsml`] written onto the end of `out`.
pub(super) fn push_arguments_dsml(out: &mut String, arguments: &Value, tags: &DsmlTags) {
    let mut parsed = Cow::Borrowed(arguments);
    // Tolerate JSON strings, including double-encoded ones.
    for _ in 0..2 {
        let Value::String(text) = parsed.as_ref() else {
            break;
        };
        match serde_json::from_str::<Value>(text) {
            Ok(value) => parsed = Cow::Owned(value),
            Err(_) => break,
        }
    }
    // The fallback wraps the ORIGINAL `arguments`, not the parsed value.
    let parameters: Vec<(&str, &Value)> = match parsed.as_object() {
        Some(object) => object
            .iter()
            .map(|(key, value)| (key.as_str(), value))
            .collect(),
        None => vec![("arguments", arguments)],
    };
    for (index, (key, value)) in parameters.into_iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        let (is_str, value_str) = match value {
            Value::String(text) => ("true", Cow::Borrowed(text.as_str())),
            other => ("false", Cow::Owned(to_json(other))),
        };
        // The parse above makes a mark a client escaped in JSON text (`\ufdd0`) a
        // character after the request's marks were stripped: strip it here, so that
        // only the renderer's own marks reach the prompt.
        let (key, value_str) = (marks::strip(key), marks::strip(&value_str));
        out.extend([
            "<",
            DSML,
            tags.parameter,
            " name=\"",
            &*key,
            "\" string=\"",
            is_str,
            "\">",
            &*value_str,
            "</",
            DSML,
            tags.parameter,
            ">",
        ]);
    }
}

/// Python's `to_json`: `json.dumps(value, ensure_ascii=False)`, spaced
/// separators and raw UTF-8. Compact `serde_json::to_string` would change the
/// prompt bytes the model was trained on.
pub(super) fn to_json(value: &Value) -> String {
    json_dumps::to_string(value)
}

/// `[tool["function"] for tool in tools]`
pub(super) fn tools_from_openai_format(tools: &[Value]) -> Vec<&Value> {
    tools
        .iter()
        .filter_map(|tool| field(tool, "function"))
        .collect()
}

/// `[{ "name": tc["function"]["name"], "arguments": tc["function"]["arguments"] } for tc in tool_calls]`
pub(super) fn tool_calls_from_openai_format(tool_calls: &[Value]) -> Vec<Value> {
    tool_calls
        .iter()
        .filter_map(|tool_call| {
            let function = field(tool_call, "function")?;
            Some(json!({
                "name": field(function, "name").cloned().unwrap_or(Value::Null),
                "arguments": field(function, "arguments").cloned().unwrap_or(Value::Null),
            }))
        })
        .collect()
}

/// One message as the family's renderers read it: the fields of the
/// OpenAI-shape value every renderer reads, read once, with the tools and
/// tool calls in the encoders' shape and empty lists dropped the way Python's
/// truthiness drops them (`if tools:`), and `response_format` dropped the
/// same way (`if response_format:`), so a renderer reads it only when its
/// reference would render it. A field only some arms read is read on demand
/// ([`Turn::wo_eos`]), so a renderer that never asks pays no lookup.
pub(super) struct Turn<'m> {
    pub(super) index: usize,
    pub(super) msg: &'m Value,
    pub(super) role: &'m str,
    pub(super) content: &'m str,
    pub(super) tools: Option<Vec<&'m Value>>,
    /// The turn's response format when the reference would render one: its
    /// encoders test the field with Python's truthiness (see [`truthy`]).
    pub(super) response_format: Option<&'m Value>,
    pub(super) tool_calls: Option<Vec<Value>>,
    /// The gateway's protocol takes the `reasoning` spelling as an alias of
    /// `reasoning_content`, so a history assistant's reasoning renders under
    /// either spelling for every renderer: a superset of the engines' copies
    /// of these encoders, each of which reads one spelling alone.
    pub(super) reasoning_content: &'m str,
}

impl<'m> Turn<'m> {
    /// The message at `index` of its conversation, refused past the end.
    pub(super) fn read(index: usize, messages: &'m [Value]) -> Result<Self, DsEncodingError> {
        let Some(msg) = messages.get(index) else {
            return Err(DsEncodingError::IndexOutOfRange {
                index,
                len: messages.len(),
            });
        };
        let (role, content, reasoning_content, tools_raw, tool_calls_raw, response_format) =
            match msg.as_object() {
                None => ("", "", "", None, None, None),
                Some(obj) if obj.len() <= SMALL_OBJECT_MAX => {
                    #[cfg(test)]
                    SMALL_SCAN_HITS.with(|c| c.set(c.get() + 1));
                    let (mut role, mut content, mut reasoning_content) = ("", "", "");
                    let (mut tools_raw, mut tool_calls_raw, mut response_format) =
                        (None, None, None);
                    for (k, v) in obj {
                        match k.as_str() {
                            "role" => role = v.as_str().unwrap_or(""),
                            "content" => content = v.as_str().unwrap_or(""),
                            "reasoning_content" => reasoning_content = v.as_str().unwrap_or(""),
                            "tools" => tools_raw = v.as_array(),
                            "tool_calls" => tool_calls_raw = v.as_array(),
                            "response_format" => response_format = Some(v).filter(|v| truthy(v)),
                            _ => {}
                        }
                    }
                    (
                        role,
                        content,
                        reasoning_content,
                        tools_raw,
                        tool_calls_raw,
                        response_format,
                    )
                }
                Some(obj) => (
                    obj.get("role").and_then(Value::as_str).unwrap_or(""),
                    obj.get("content").and_then(Value::as_str).unwrap_or(""),
                    obj.get("reasoning_content")
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                    obj.get("tools").and_then(Value::as_array),
                    obj.get("tool_calls").and_then(Value::as_array),
                    obj.get("response_format").filter(|v| truthy(v)),
                ),
            };
        let tools = tools_raw
            .map(|tools| tools_from_openai_format(tools))
            .filter(|tools| !tools.is_empty());
        let tool_calls = tool_calls_raw
            .map(|tool_calls| tool_calls_from_openai_format(tool_calls))
            .filter(|tool_calls| !tool_calls.is_empty());
        Ok(Self {
            index,
            msg,
            role,
            content,
            tools,
            response_format,
            tool_calls,
            reasoning_content,
        })
    }

    /// The content of a developer turn, which every dialect refuses empty.
    pub(super) fn developer_content(&self) -> Result<&'m str, DsEncodingError> {
        if self.content.is_empty() {
            return Err(DsEncodingError::InvalidMessage {
                role: self.role.to_string(),
                msg: self.msg.to_string(),
            });
        }
        Ok(self.content)
    }

    /// `wo_eos`: the message ends without the EOS token (read on demand by
    /// the assistant arms of V4 and V4.1; V3.2 never asks).
    pub(super) fn wo_eos(&self) -> bool {
        field(self.msg, "wo_eos")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }
}

/// A string field of a message, empty when absent or not a string, as the
/// references' `msg.get(key, "")` reads it.
#[inline]
pub(super) fn text<'m>(msg: &'m Value, key: &str) -> &'m str {
    field(msg, key).and_then(Value::as_str).unwrap_or("")
}

/// The tool schemas as V3.2's tools template takes them: each tool's JSON, one
/// per line, as its `encoding.py` writes them (DeepSeek's API serves no V3.2).
pub(super) fn tool_schemas(tools: &[&Value]) -> String {
    let schemas: Vec<String> = tools.iter().copied().map(to_json).collect();
    schemas.join("\n")
}

/// The V4 family's: each tool's [`v4_tool_line`], one per line.
pub(super) fn v4_tool_lines(tools: &[&Value]) -> String {
    let lines: Vec<String> = tools.iter().copied().map(v4_tool_line).collect();
    lines.join("\n")
}

/// One tool's line in a V4 or V4.1 tools section, as DeepSeek's API writes it
/// (<https://github.com/sgl-project/deepseek-recipe/blob/c925f6e495dde0e76cf098c4db5b76626da01e55/deepseek-recipe-encoding/src/v4/mod.rs#L45-L52>):
/// `name`, `description` (`""` when absent or null), `parameters` (`{}` when
/// absent or null; a strict tool's as declared), in this order, nothing else.
/// `encoding.py` and V3.2 (`tool_schemas`) write the whole function object.
fn v4_tool_line(function: &Value) -> String {
    #[derive(serde::Serialize)]
    struct ToolLine<'a> {
        name: &'a Value,
        description: &'a Value,
        parameters: &'a Value,
    }
    let (null, no_description, no_parameters) = (
        Value::Null,
        Value::String(String::new()),
        Value::Object(serde_json::Map::new()),
    );
    let present = |key: &str| field(function, key).filter(|value| !value.is_null());
    json_dumps::to_string(&ToolLine {
        name: field(function, "name").unwrap_or(&null),
        description: present("description").unwrap_or(&no_description),
        parameters: present("parameters").unwrap_or(&no_parameters),
    })
}

/// Renders borrowed request `tools` into V3.2's newline-joined JSON schema
/// lines after stripping client-supplied mark scalars.
pub(crate) fn render_request_tools_schemas(tools: &[Value]) -> String {
    let clean_tools = marks::without_marks(tools);
    let converted = tools_from_openai_format(&clean_tools);
    if converted.is_empty() {
        String::new()
    } else {
        tool_schemas(&converted)
    }
}

/// [`render_request_tools_schemas`] in the V4 family's lines.
pub(crate) fn render_request_v4_tool_lines(tools: &[Value]) -> String {
    v4_tool_lines(&tools_from_openai_format(&marks::without_marks(tools)))
}

/// Resolves V3.2's mark-free request tool schema lines from `prepared_tools`'s
/// [`NativeToolsFormat::DeepseekSchemas`] slot.
#[inline]
pub(super) fn resolve_request_tools_schemas<'a>(
    request_tools: &[Value],
    prepared_tools: Option<&'a PreparedTools>,
) -> Cow<'a, str> {
    resolve_request_tools(
        request_tools,
        prepared_tools,
        NativeToolsFormat::DeepseekSchemas,
        render_request_tools_schemas,
    )
}

/// Resolves V4.1's from its own [`NativeToolsFormat::DeepseekV4ToolLines`] slot.
#[inline]
pub(super) fn resolve_request_v4_tool_lines<'a>(
    request_tools: &[Value],
    prepared_tools: Option<&'a PreparedTools>,
) -> Cow<'a, str> {
    resolve_request_tools(
        request_tools,
        prepared_tools,
        NativeToolsFormat::DeepseekV4ToolLines,
        render_request_v4_tool_lines,
    )
}

#[inline]
fn resolve_request_tools<'a>(
    request_tools: &[Value],
    prepared_tools: Option<&'a PreparedTools>,
    format: NativeToolsFormat,
    render: fn(&[Value]) -> String,
) -> Cow<'a, str> {
    match prepared_tools {
        Some(prepared) => prepared
            .native_tools_text(request_tools, format)
            .unwrap_or_else(|_| Cow::Owned(render(request_tools))),
        None => Cow::Owned(render(request_tools)),
    }
}

/// Python's `if msg.get("tools"):` — absent, null and `[]` are all falsy.
#[inline]
pub(crate) fn has_tools(msg: &Value) -> bool {
    field(msg, "tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
}

/// Fixed trailer emitted after the schema lines in the V4 family's tools template.
pub(super) const V4_TOOLS_TAIL: &str =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

/// Renders the V4 family's `TOOLS_TEMPLATE` header ending right before `{tool_schemas}`.
pub(super) fn render_v4_tools_head(block: &str, tags: &DsmlTags) -> String {
    let dsml = DSML;
    let invoke = tags.invoke;
    let parameter = tags.parameter;
    let tstart = THINKING_START;
    let tend = THINKING_END;
    format!(
        "## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml}{block}>\" block like the following:

<{dsml}{block}>
<{dsml}{invoke} name=\"$TOOL_NAME\">
<{dsml}{parameter} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml}{parameter}>
...
</{dsml}{invoke}>
<{dsml}{invoke} name=\"$TOOL_NAME2\">
...
</{dsml}{invoke}>
</{dsml}{block}>

String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.

If thinking_mode is enabled (triggered by {tstart}), you MUST output your complete reasoning inside {tstart}...{tend} BEFORE any tool calls or final response.

Otherwise, output directly after {tend} with tool calls or final response.

### Available Tool Schemas

"
    )
}

/// The V4 family's `TOOLS_TEMPLATE`, one text for both dialects: `block` is
/// the tool-calls block name (`tool_calls` for V4, ` calls` for V4.1) and
/// `tags` the invoke and parameter tags, around the `tool_schemas` lines.
/// A system message's own tools get it too, as in `encoding.py`; the API writes
/// them under `### Updated Tool Schemas` on V4.1 and refuses the request on V4.
pub(super) fn render_v4_tools_template(block: &str, tags: &DsmlTags, tool_schemas: &str) -> String {
    let mut out = render_v4_tools_head(block, tags);
    out.push_str(tool_schemas);
    out.push_str(V4_TOOLS_TAIL);
    out
}

/// The response-format block shared by all DeepSeek dialects.
pub(super) fn push_response_format<S: PromptSink>(prompt: &mut S, response_format: Option<&Value>) {
    if let Some(schema) = response_format {
        prompt.push_str("\n\n");
        let _ = write!(
            prompt,
            "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
            to_json(schema)
        );
    }
}

/// The tools template and the response format a system or developer turn
/// carries, each after a blank line, when the turn has them; `render_tools`
/// is the dialect's tools template.
pub(super) fn push_tools_and_response_format<S: PromptSink>(
    prompt: &mut S,
    tools: Option<&[&Value]>,
    response_format: Option<&Value>,
    render_tools: fn(&[&Value]) -> String,
) {
    if let Some(tools) = tools {
        prompt.push_str("\n\n");
        prompt.push_marked(&render_tools(tools));
    }
    push_response_format(prompt, response_format);
}

/// A system message: its content (the families' `system_msg_template` is
/// "{content}"), then the tools and the response format it carries;
/// `render_tools` is the dialect's tools template.
pub(super) fn render_system_message<S: PromptSink>(
    prompt: &mut S,
    turn: &Turn<'_>,
    render_tools: fn(&[&Value]) -> String,
) {
    prompt.push_str(turn.content);
    push_tools_and_response_format(
        prompt,
        turn.tools.as_deref(),
        turn.response_format,
        render_tools,
    );
}

/// The renderer-level pin the three renderers share: a history tool call
/// whose `arguments` are already an object (the gateway parses the OpenAI
/// string before a renderer runs) renders one DSML parameter per key through
/// `encode`, spelled with the dialect's `parameter` tag. Dropping them once
/// erased every historical call's parameters in multi-turn prompts.
#[cfg(test)]
pub(super) fn object_arguments_render_one_parameter_per_key_through<F, E>(
    encode: F,
    parameter: &str,
) where
    F: FnOnce(&[Value]) -> Result<String, E>,
    E: std::fmt::Debug,
{
    let msgs = [
        json!({ "role": "user", "content": "call my tool" }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "type": "function",
                "function": { "name": "search", "arguments": { "query": "deepseek", "limit": 5 } }
            }]
        }),
    ];
    let out = encode(&msgs).unwrap();
    for line in [
        format!("<{DSML_TOKEN}{parameter} name=\"query\" string=\"true\">deepseek</{DSML_TOKEN}{parameter}>"),
        format!("<{DSML_TOKEN}{parameter} name=\"limit\" string=\"false\">5</{DSML_TOKEN}{parameter}>"),
    ] {
        assert!(out.contains(&line), "{line} is not in {out}");
    }
}

/// Max capacity a thread keeps in its DeepSeek prompt buffer (holds 100 KB turns after growth).
const PROMPT_SCRATCH_KEPT: usize = 256 * 1024;

thread_local! {
    /// This thread's reusable prompt buffer between DeepSeek renders.
    static PROMPT_SCRATCH: std::cell::Cell<String> = const {
        std::cell::Cell::new(String::new())
    };
}

/// A render's hold of its thread's prompt buffer, put back cleared on drop.
/// `!Send` so a hold stays on the thread that took it.
pub(crate) struct PromptScratchHold {
    buf: String,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl PromptScratchHold {
    /// Takes this thread's cleared buffer, or a fresh empty one on re-entry or teardown.
    pub(super) fn take() -> Self {
        let buf = PROMPT_SCRATCH
            .try_with(std::cell::Cell::take)
            .unwrap_or_default();
        debug_assert!(buf.is_empty());
        Self {
            buf,
            _not_send: std::marker::PhantomData,
        }
    }

    /// Mutable access to the held prompt buffer for rendering or appending a prefix.
    pub(crate) fn buf(&mut self) -> &mut String {
        &mut self.buf
    }
}

impl std::ops::Deref for PromptScratchHold {
    type Target = str;

    fn deref(&self) -> &str {
        &self.buf
    }
}

impl Drop for PromptScratchHold {
    fn drop(&mut self) {
        if self.buf.capacity() > 0 && self.buf.capacity() <= PROMPT_SCRATCH_KEPT {
            self.buf.clear();
            let buf = std::mem::take(&mut self.buf);
            // Fails only while the thread's locals are torn down, where the buffer drops.
            let _ = PROMPT_SCRATCH.try_with(|kept| kept.set(buf));
        }
    }
}

/// Capacity currently kept in this thread's prompt buffer (for tests).
#[cfg(test)]
pub(super) fn kept_prompt_scratch_capacity() -> usize {
    PROMPT_SCRATCH.with(|cell| {
        let buf = cell.take();
        let cap = buf.capacity();
        cell.set(buf);
        cap
    })
}

/// The tool lines `encode` writes for tools that differ from the API's line.
#[cfg(test)]
pub(super) fn tool_lines_through<F, E>(encode: F) -> Vec<String>
where
    F: FnOnce(&[Value]) -> Result<String, E>,
    E: std::fmt::Debug,
{
    let msgs = [
        json!({ "role": "system", "content": "", "tools": [
            { "type": "function", "function": {
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
                "strict": true,
                "description": "Get the weather.",
                "response": { "type": "object" },
                "name": "get_weather" } },
            { "type": "function", "function": { "name": "get_time", "strict": false } },
            { "type": "function", "function": {
                "name": "ping", "description": null, "parameters": null } },
        ] }),
        json!({ "role": "user", "content": "hi" }),
    ];
    let out = encode(&msgs).unwrap();
    out.lines()
        .filter(|line| line.starts_with('{'))
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
pub(super) const TOOL_LINES_AS_THE_API_WRITES_THEM: [&str; 3] = [
    r#"{"name": "get_weather", "description": "Get the weather.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}"#,
    r#"{"name": "get_time", "description": "", "parameters": {}}"#,
    r#"{"name": "ping", "description": "", "parameters": {}}"#,
];

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::*;

    /// The DSML arguments as the flat prompt spells them (the control-token
    /// marks around `｜DSML｜` stripped).
    fn dsml(arguments: &Value, tags: &DsmlTags) -> String {
        marks::strip(&encode_arguments_to_dsml(arguments, tags)).into_owned()
    }

    /// The family's special tokens, as the three renderers' Python sources
    /// spell them; each renderer re-exports these, so one value serves all.
    #[test]
    fn the_familys_special_tokens_are_the_ones_the_renderers_share() {
        assert_eq!(BOS_TOKEN, "<｜begin▁of▁sentence｜>");
        assert_eq!(EOS_TOKEN, "<｜end▁of▁sentence｜>");
        assert_eq!(THINKING_START_TOKEN, "<think>");
        assert_eq!(THINKING_END_TOKEN, "</think>");
        assert_eq!(DSML_TOKEN, "｜DSML｜");
        assert_eq!(USER_SP_TOKEN, "<｜User｜>");
        assert_eq!(ASSISTANT_SP_TOKEN, "<｜Assistant｜>");
        assert_eq!(LATEST_REMINDER_SP_TOKEN, "<｜latest_reminder｜>");
    }

    #[test]
    fn the_marked_tokens_spell_the_special_tokens() {
        for (marked, spelling) in [
            (BOS, BOS_TOKEN),
            (EOS, EOS_TOKEN),
            (THINKING_START, THINKING_START_TOKEN),
            (THINKING_END, THINKING_END_TOKEN),
            (DSML, DSML_TOKEN),
            (USER, USER_SP_TOKEN),
            (ASSISTANT, ASSISTANT_SP_TOKEN),
            (LATEST_REMINDER, LATEST_REMINDER_SP_TOKEN),
        ] {
            assert_eq!(marked, marks::mark(spelling));
            assert_eq!(marks::strip(marked), spelling);
        }
        for task in [
            "action",
            "query",
            "authority",
            "domain",
            "title",
            "read_url",
        ] {
            let token = task_sp_token(task).unwrap();
            assert_eq!(marks::strip(token), format!("<｜{task}｜>"));
        }
    }

    #[test]
    fn grounding_tokens_in_assistant_text_become_control_tokens_and_nothing_else_does() {
        assert!(matches!(mark_grounding_tokens("plain"), Cow::Borrowed(_)));
        assert!(matches!(
            mark_grounding_tokens("a </think> b <｜User｜>"),
            Cow::Borrowed(_)
        ));
        let marked =
            mark_grounding_tokens("see <｜ref｜>cat<｜/ref｜><｜box｜>[[1,2,3,4]]<｜/box｜>.");
        assert_eq!(
            marked,
            format!(
                "see {}cat{}{}[[1,2,3,4]]{}.",
                marks::mark("<｜ref｜>"),
                marks::mark("<｜/ref｜>"),
                marks::mark("<｜box｜>"),
                marks::mark("<｜/box｜>")
            )
        );
    }

    /// V4.1's dialect (a leading space on both tags), the one the fixture
    /// cases `assistant_tool_call_array_string_args` and
    /// `assistant_tool_call_double_encoded_args` record end to end.
    const V41_TAGS: DsmlTags = DsmlTags {
        invoke: " invoke",
        parameter: " parameter",
    };
    const V4_TAGS: DsmlTags = DsmlTags {
        invoke: "invoke",
        parameter: "parameter",
    };

    /// The helper is shared with V4: these are the three input shapes whose
    /// V4 output changed when it started mirroring the reference (they used
    /// to render an empty parameter list).
    #[test]
    fn v4_non_object_arguments_render_one_parameter_like_the_reference() {
        assert_eq!(
            dsml(&Value::Null, &V4_TAGS),
            "<｜DSML｜parameter name=\"arguments\" string=\"false\">null</｜DSML｜parameter>"
        );
        assert_eq!(
            dsml(&json!([1, 2]), &V4_TAGS),
            "<｜DSML｜parameter name=\"arguments\" string=\"false\">[1, 2]</｜DSML｜parameter>"
        );
        assert_eq!(
            dsml(&json!("\"{\\\"a\\\": 1}\""), &V4_TAGS),
            "<｜DSML｜parameter name=\"a\" string=\"false\">1</｜DSML｜parameter>"
        );
    }

    #[test]
    fn object_arguments_render_one_parameter_per_key() {
        assert_eq!(
            dsml(&json!({"n": 3, "s": "raw <x>"}), &V41_TAGS),
            "<｜DSML｜ parameter name=\"n\" string=\"false\">3</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"s\" string=\"true\">raw <x></｜DSML｜ parameter>"
        );
    }

    #[test]
    fn string_arguments_that_parse_to_an_object_render_its_keys() {
        assert_eq!(
            dsml(&json!("{\"a\": 1}"), &V41_TAGS),
            "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn raw_string_arguments_that_parse_to_an_array_wrap_the_raw_string() {
        // The reference wraps the ORIGINAL value: the client's raw string is
        // one string parameter, not the array it parses to.
        assert_eq!(
            dsml(&json!("[1, 2]"), &V41_TAGS),
            "<｜DSML｜ parameter name=\"arguments\" string=\"true\">[1, 2]</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn gateway_parsed_array_arguments_wrap_the_array_as_json() {
        // `process_tool_call_arguments` has already parsed the client's
        // `"[1, 2]"`, so the renderer receives the array itself.
        assert_eq!(
            dsml(&json!([1, 2]), &V41_TAGS),
            "<｜DSML｜ parameter name=\"arguments\" string=\"false\">[1, 2]</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn number_and_bool_arguments_wrap_the_value_as_json() {
        assert_eq!(
            dsml(&json!(42), &V41_TAGS),
            "<｜DSML｜ parameter name=\"arguments\" string=\"false\">42</｜DSML｜ parameter>"
        );
        assert_eq!(
            dsml(&json!(true), &V41_TAGS),
            "<｜DSML｜ parameter name=\"arguments\" string=\"false\">true</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn null_arguments_wrap_null_as_json() {
        assert_eq!(
            dsml(&Value::Null, &V41_TAGS),
            "<｜DSML｜ parameter name=\"arguments\" string=\"false\">null</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn double_encoded_string_arguments_are_parsed_twice() {
        // The JSON string `"{\"a\": 1}"`: the first parse yields the text
        // `{"a": 1}`, the second the object.
        assert_eq!(
            dsml(&json!("\"{\\\"a\\\": 1}\""), &V41_TAGS),
            "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>"
        );
    }

    #[test]
    fn triple_encoded_string_arguments_stop_after_two_parses() {
        // Encoding the object's text twice gives the double-encoded string
        // above; a third time is one level too many for the reference, so the
        // ORIGINAL text is wrapped verbatim.
        let twice = serde_json::to_string("{\"a\": 1}").unwrap();
        assert_eq!(twice, "\"{\\\"a\\\": 1}\"");
        let thrice = serde_json::to_string(&twice).unwrap();
        assert_eq!(
            dsml(&Value::String(thrice.clone()), &V41_TAGS),
            format!("<｜DSML｜ parameter name=\"arguments\" string=\"true\">{thrice}</｜DSML｜ parameter>")
        );
    }

    #[test]
    fn unparsable_string_arguments_are_wrapped_verbatim() {
        assert_eq!(
            dsml(&json!("{oops"), &V41_TAGS),
            "<｜DSML｜ parameter name=\"arguments\" string=\"true\">{oops</｜DSML｜ parameter>"
        );
    }

    /// The reference encoders test an optional section with Python's
    /// truthiness, so a turn's response format is nothing for every falsy
    /// value and the value itself otherwise.
    #[test]
    fn a_turns_response_format_is_the_references_truthy_value_or_nothing() {
        for falsy in [
            json!(null),
            json!(false),
            json!(0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            assert!(!truthy(&falsy), "{falsy}");
            let msg = json!({ "role": "system", "content": "x", "response_format": falsy });
            let turn = Turn::read(0, std::slice::from_ref(&msg)).unwrap();
            assert!(turn.response_format.is_none(), "{msg}");
        }
        let schema = json!({ "type": "json_object" });
        let msg = json!({ "role": "system", "content": "x", "response_format": schema });
        let turn = Turn::read(0, std::slice::from_ref(&msg)).unwrap();
        assert_eq!(turn.response_format, Some(&schema));
        let bare = json!({ "role": "system", "content": "x" });
        let turn = Turn::read(0, std::slice::from_ref(&bare)).unwrap();
        assert!(turn.response_format.is_none());
    }

    /// A turn reads the functions of its tools in place: each entry of its
    /// list is the function object of the message's own tool, not a copy,
    /// and a tool without a function stays out of the list.
    #[test]
    fn a_turn_reads_the_functions_of_its_tools_in_place() {
        let msg = json!({
            "role": "system",
            "content": "x",
            "tools": [
                { "type": "function", "function": { "name": "a", "parameters": { "type": "object" } } },
                { "type": "function" },
                { "type": "function", "function": { "name": "b" } },
            ],
        });
        let turn = Turn::read(0, std::slice::from_ref(&msg)).unwrap();
        let tools = turn.tools.expect("the turn's tools");
        assert_eq!(tools.len(), 2);
        assert!(std::ptr::eq(tools[0], &msg["tools"][0]["function"]));
        assert!(std::ptr::eq(tools[1], &msg["tools"][2]["function"]));
    }

    /// The two refusals the read spells for every dialect: an index past the
    /// end and a developer turn without content, in the family's sentences.
    #[test]
    fn the_read_refuses_an_index_past_the_end_and_an_empty_developer_turn() {
        let messages = [json!({ "role": "developer", "content": "" })];
        assert!(matches!(
            Turn::read(1, &messages),
            Err(DsEncodingError::IndexOutOfRange { index: 1, len: 1 })
        ));
        let turn = Turn::read(0, &messages).unwrap();
        let err = turn.developer_content().unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidMessage { ref role, .. } if role == "developer"),
            "{err}"
        );
        let spoken = [json!({ "role": "developer", "content": "Be brief." })];
        let turn = Turn::read(0, &spoken).unwrap();
        assert_eq!(turn.developer_content().unwrap(), "Be brief.");
    }

    #[test]
    fn small_object_field_matches_map_get_and_falls_back_above_cap() {
        for non_obj in [json!(null), json!(true), json!(7), json!("s"), json!([1])] {
            assert_eq!(
                field(&non_obj, "role"),
                non_obj.get("role"),
                "non_obj={non_obj:?}"
            );
        }
        assert_eq!(SMALL_OBJECT_MAX, 6);
        for len in 0..=12usize {
            let mut map = serde_json::Map::with_capacity(len);
            for i in 0..len {
                map.insert(format!("k{i}"), json!(i));
            }
            let val = Value::Object(map);
            let mut probes = vec!["absent".to_string()];
            if len > 0 {
                probes.push("k0".to_string());
                probes.push(format!("k{}", len - 1));
            }
            for key in &probes {
                crate::small_map::LINEAR_LOOKUPS.with(|c| c.set(0));
                crate::small_map::HASHED_LOOKUPS.with(|c| c.set(0));
                assert_eq!(field(&val, key), val.get(key), "len={len} key={key}");
                assert_eq!(
                    (
                        crate::small_map::LINEAR_LOOKUPS.with(|c| c.get()),
                        crate::small_map::HASHED_LOOKUPS.with(|c| c.get()),
                    ),
                    if len <= 6 { (1, 0) } else { (0, 1) },
                    "len={len} key={key} small_map dispatch"
                );
            }
        }
    }

    #[test]
    fn turn_read_single_pass_matches_map_get_across_keys_types_and_escapes() {
        let dup: Value = serde_json::from_str(
            r#"{"role":"user","role":"assistant","content":"a","content":"b"}"#,
        )
        .unwrap();
        let esc: Value =
            serde_json::from_str(r#"{"\u0072ole":"user","\u0063ontent":"ok"}"#).unwrap();
        let case_space = json!({
            "Role": "user", "role ": "system", " content": "x", "CONTENT": "y",
            "Reasoning_Content": "r", "Tools": [{"function": {"name": "f"}}],
        });
        let wrong_types = json!({
            "role": 5, "content": null, "tool_calls": [], "tools": null,
            "response_format": "", "reasoning_content": 42,
        });
        let truthy_rf =
            json!({"role": "system", "content": "", "response_format": {"type": "json"}});
        let all_six = json!({
            "role": "assistant",
            "content": "hello",
            "reasoning_content": "think",
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "NYC"}}}],
            "response_format": {"type": "json_schema"},
        });
        let wide_inner = json!({
            "role": "assistant",
            "content": "wide",
            "tools": [{
                "type": "function",
                "function": {"name": "calc", "parameters": {}, "e0": 0, "e1": 1, "e2": 2, "e3": 3, "e4": 4},
                "t0": 0, "t1": 1, "t2": 2, "t3": 3, "t4": 4,
            }],
            "tool_calls": [{
                "function": {"name": "calc", "arguments": {"x": 1}, "f0": 0, "f1": 1, "f2": 2, "f3": 3, "f4": 4},
                "c0": 0, "c1": 1, "c2": 2, "c3": 3, "c4": 4, "c5": 5,
            }],
        });
        let non_obj = json!([1, 2]);
        let empty = json!({});

        let padded = |m: &Value, extra: usize| {
            let mut m = m.clone();
            if let Some(obj) = m.as_object_mut() {
                for i in 0..extra {
                    obj.insert(format!("pad_{i}"), json!(i));
                }
            }
            m
        };
        let is_small = |v: &Value| v.as_object().is_some_and(|o| o.len() <= SMALL_OBJECT_MAX);
        let assert_turn_matches_map_get = |msg: &Value, label: &str| {
            let slice = [msg.clone()];
            SMALL_SCAN_HITS.with(|c| c.set(0));
            crate::small_map::LINEAR_LOOKUPS.with(|c| c.set(0));
            let turn = Turn::read(0, &slice).unwrap();
            let scan_hits = SMALL_SCAN_HITS.with(|c| c.get());
            let turn_linear = crate::small_map::LINEAR_LOOKUPS.with(|c| c.get());
            let tools = msg.get("tools").and_then(Value::as_array);
            let calls = msg.get("tool_calls").and_then(Value::as_array);
            crate::small_map::LINEAR_LOOKUPS.with(|c| c.set(0));
            let _ = tools.map(|a| tools_from_openai_format(a));
            let _ = calls.map(|a| tool_calls_from_openai_format(a));
            let helper_linear = crate::small_map::LINEAR_LOOKUPS.with(|c| c.get());
            assert_eq!(scan_hits, usize::from(is_small(msg)), "{label} scan gate");
            assert_eq!(turn_linear, helper_linear, "{label} helper linear lookups");
            let want_tools: Option<Vec<&Value>> = tools
                .map(|a| {
                    a.iter()
                        .filter_map(|t| t.get("function"))
                        .collect::<Vec<_>>()
                })
                .filter(|t| !t.is_empty());
            let want_calls: Option<Vec<Value>> = calls
                .map(|a| {
                    a.iter()
                        .filter_map(|tc| {
                            let f = tc.get("function")?;
                            Some(json!({
                                "name": f.get("name").cloned().unwrap_or(Value::Null),
                                "arguments": f.get("arguments").cloned().unwrap_or(Value::Null),
                            }))
                        })
                        .collect::<Vec<_>>()
                })
                .filter(|t| !t.is_empty());
            assert_eq!(
                turn.role,
                msg.get("role").and_then(Value::as_str).unwrap_or(""),
                "{label} role"
            );
            assert_eq!(
                turn.content,
                msg.get("content").and_then(Value::as_str).unwrap_or(""),
                "{label} content"
            );
            assert_eq!(
                turn.reasoning_content,
                msg.get("reasoning_content")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
                "{label} reasoning_content"
            );
            assert_eq!(
                turn.response_format,
                msg.get("response_format").filter(|v| truthy(v)),
                "{label} response_format"
            );
            assert_eq!(turn.tools, want_tools, "{label} tools");
            assert_eq!(turn.tool_calls, want_calls, "{label} tool_calls");
        };

        for (i, msg) in [
            &dup,
            &esc,
            &case_space,
            &wrong_types,
            &truthy_rf,
            &all_six,
            &wide_inner,
            &non_obj,
            &empty,
        ]
        .into_iter()
        .enumerate()
        {
            assert_turn_matches_map_get(msg, &format!("raw case {i}"));
            let pad_seven = padded(msg, SMALL_OBJECT_MAX + 1);
            assert_turn_matches_map_get(&pad_seven, &format!("padded+7 case {i}"));
            let pad_sixteen = padded(msg, SMALL_OBJECT_MAX + 10);
            assert_turn_matches_map_get(&pad_sixteen, &format!("padded+16 case {i}"));
        }
        assert_eq!(Turn::read(0, &[dup]).unwrap().role, "assistant");
        assert_eq!(Turn::read(0, &[esc]).unwrap().role, "user");
        assert_eq!(Turn::read(0, &[case_space]).unwrap().role, "");

        for len in [SMALL_OBJECT_MAX, SMALL_OBJECT_MAX + 1, SMALL_OBJECT_MAX + 6] {
            let msg = padded(&all_six, len - 6);
            assert_eq!(msg.as_object().unwrap().len(), len);
            assert_turn_matches_map_get(&msg, &format!("all_six len={len}"));
        }
    }

    /// The refusal sentences are the gateway's error bodies (its tokenizer
    /// wrapper reports a renderer's error through `Display`), so each stays as
    /// the renderers' references spell it.
    #[test]
    fn every_refusal_keeps_its_sentence() {
        let parse_error = serde_json::from_str::<Value>("{not json").unwrap_err();
        let parse_sentence = format!("Failed to parse tool-call arguments as JSON: {parse_error}");
        let sentences = [
            (
                DsEncodingError::IndexOutOfRange { index: 3, len: 2 },
                "Index 3 out of range for messages list of length 2".to_string(),
            ),
            (
                DsEncodingError::InvalidMessage {
                    role: "developer".to_string(),
                    msg: "{}".to_string(),
                },
                "Invalid message for role `developer`: {}".to_string(),
            ),
            (
                DsEncodingError::UnknownRole("narrator".to_string()),
                "Unknown role: narrator".to_string(),
            ),
            (
                DsEncodingError::InvalidToolMessages {
                    index: 1,
                    context: "{}".to_string(),
                },
                "Invalid messages at 1: {}".to_string(),
            ),
            (
                DsEncodingError::NoToolCalls,
                "No tool calls but found tool output".to_string(),
            ),
            (
                DsEncodingError::MissingReasoningOrToolCalls("{}".to_string()),
                "thinking mode: invalid message without reasoning_content/tool_calls after last user message: {}".to_string(),
            ),
            (
                DsEncodingError::InvalidToolArgumentsJson(parse_error),
                parse_sentence,
            ),
            (
                DsEncodingError::UnmergedToolRole(4),
                "DeepSeek V4 merges tool messages into user; preprocess via merge_tool_messages first (got tool message at index 4)".to_string(),
            ),
            (
                DsEncodingError::InvalidTask("bogus".to_string()),
                "Invalid task `bogus`. Valid tasks are: action, query, authority, domain, title, read_url".to_string(),
            ),
            (
                DsEncodingError::PlaceholderInText,
                "Message text contains the image special token `<｜deepseek_image｜>`; images must be sent as image content parts".to_string(),
            ),
            (
                DsEncodingError::InvalidReasoningEffort("huge".to_string()),
                "Invalid reasoning effort `huge`: expected an integer within [1, 100] or one of minimal, low, medium, high, xhigh, max, ultra".to_string(),
            ),
            (
                DsEncodingError::UnsupportedContentPart("input_audio".to_string()),
                "Unsupported content part type `input_audio`: only text and image parts are supported".to_string(),
            ),
        ];
        for (error, sentence) in sentences {
            assert_eq!(error.to_string(), sentence);
        }
    }

    /// V4's reference rebuilds every user message from its content; V4.1's
    /// keeps a `content_blocks` list the message carries (and builds one from
    /// the content when it carries none).
    #[test]
    fn a_user_messages_own_content_blocks_are_rebuilt_or_kept_by_dialect() {
        let with_block = [json!({
            "role": "user",
            "content": "ignored",
            "content_blocks": [{ "type": "text", "text": "from the block" }],
        })];
        let rebuilt = merge_tool_messages(with_block.to_vec(), IncomingBlocks::Rebuilt);
        assert_eq!(
            rebuilt[0]["content_blocks"],
            json!([{ "type": "text", "text": "ignored" }])
        );
        let kept = merge_tool_messages(with_block.to_vec(), IncomingBlocks::Kept);
        assert_eq!(
            kept[0]["content_blocks"],
            json!([{ "type": "text", "text": "from the block" }])
        );
        assert_eq!(kept[0]["content"], json!("ignored"));
        let without = [json!({ "role": "user", "content": "hello" })];
        assert_eq!(
            merge_tool_messages(without.to_vec(), IncomingBlocks::Kept)[0]["content_blocks"],
            json!([{ "type": "text", "text": "hello" }])
        );
    }

    /// The tool merge and the thinking drop move each message of the
    /// conversation they consume: a kept turn holds the very text it came
    /// with, not a copy of it, and loses only its reasoning.
    #[test]
    fn the_merge_and_the_thinking_drop_move_the_messages_they_keep() {
        let conversation = vec![
            json!({ "role": "user", "content": "question" }),
            json!({ "role": "assistant", "content": "answer", "reasoning_content": "thought" }),
            json!({ "role": "user", "content": "follow-up" }),
        ];
        let answer = conversation[1]["content"].as_str().map(str::as_ptr);
        let merged = merge_tool_messages(conversation, IncomingBlocks::Kept);
        let kept = drop_thinking_messages(merged, Some(2), KEPT_ROLES);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[1]["content"].as_str().map(str::as_ptr), answer);
        assert_eq!(kept[1].get("reasoning_content"), None);
    }

    /// `merge_tool_messages_would_change` triggers on tools, mergeable consecutive users, and
    /// `IncomingBlocks::Rebuilt` extra keys, and moves user content without copying on merge.
    #[test]
    fn merge_tool_messages_would_change_matches_all_shapes() {
        let plain = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "hi" }),
            json!({ "role": "assistant", "content": "ok" }),
        ];
        assert!(!merge_tool_messages_would_change(
            &plain,
            IncomingBlocks::Kept
        ));
        assert!(!merge_tool_messages_would_change(
            &plain,
            IncomingBlocks::Rebuilt
        ));

        // Tool message anywhere triggers merge.
        for with_tool in [
            vec![json!({ "role": "tool", "tool_call_id": "1", "content": "r" })],
            vec![
                json!({ "role": "user", "content": "u" }),
                json!({ "role": "tool", "tool_call_id": "1", "content": "r" }),
                json!({ "role": "assistant", "content": "a" }),
            ],
        ] {
            assert!(merge_tool_messages_would_change(
                &with_tool,
                IncomingBlocks::Kept
            ));
            assert!(merge_tool_messages_would_change(
                &with_tool,
                IncomingBlocks::Rebuilt
            ));
        }

        // Consecutive users merge unless `prev["task"]` is non-null.
        let two_users = vec![
            json!({ "role": "user", "content": "a" }),
            json!({ "role": "user", "content": "b" }),
        ];
        assert!(merge_tool_messages_would_change(
            &two_users,
            IncomingBlocks::Kept
        ));
        let null_task = vec![
            json!({ "role": "user", "content": "a", "task": null }),
            json!({ "role": "user", "content": "b" }),
        ];
        assert!(merge_tool_messages_would_change(
            &null_task,
            IncomingBlocks::Kept
        ));
        let with_task = vec![
            json!({ "role": "user", "content": "a", "task": "query" }),
            json!({ "role": "user", "content": "b" }),
        ];
        assert!(!merge_tool_messages_would_change(
            &with_task,
            IncomingBlocks::Kept
        ));
        assert!(!merge_tool_messages_would_change(
            &with_task,
            IncomingBlocks::Rebuilt
        ));

        // Existing `content_blocks` triggers rebuild under `Rebuilt`, stays kept under `Kept`.
        let with_blocks = vec![json!({
            "role": "user",
            "content": "ignored",
            "content_blocks": [{ "type": "text", "text": "blk" }],
        })];
        assert!(!merge_tool_messages_would_change(
            &with_blocks,
            IncomingBlocks::Kept
        ));
        assert!(merge_tool_messages_would_change(
            &with_blocks,
            IncomingBlocks::Rebuilt
        ));

        // Merging moves user content's buffer into `content_blocks[0]["text"]` without cloning.
        let big = "x".repeat(4096);
        let conv = vec![
            json!({ "role": "user", "content": big }),
            json!({ "role": "tool", "tool_call_id": "1", "content": "res" }),
        ];
        let ptr_before = conv[0]["content"].as_str().map(str::as_ptr);
        let merged = merge_tool_messages(conv, IncomingBlocks::Kept);
        assert_eq!(merged.len(), 1);
        assert_eq!(
            merged[0]["content_blocks"][0]["text"]
                .as_str()
                .map(str::as_ptr),
            ptr_before
        );
    }
    /// Pins `drop_thinking_would_change` against `drop_thinking_messages` over 1- and 2-message
    /// exhaustive lists plus 300 generated multi-turn lists.
    #[test]
    fn drop_thinking_would_change_matches_drop_thinking_messages() {
        let roles = [
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
            "latest_reminder",
            "direct_search_results",
            "custom",
        ];
        let kept_sets: &[&[&str]] = &[KEPT_ROLES, &["user", "system", "tool"]];
        let mut rng = 0x5EED_D209_1234_5678u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut lists: Vec<Vec<Value>> = Vec::new();
        for &r in &roles {
            for has_r in [false, true] {
                let mut m = json!({ "role": r, "content": "x" });
                if has_r {
                    m["reasoning_content"] = json!("thought");
                }
                lists.push(vec![m]);
            }
        }
        let singles: Vec<Value> = lists.iter().map(|list| list[0].clone()).collect();
        for a in &singles {
            for b in &singles {
                lists.push(vec![a.clone(), b.clone()]);
            }
        }
        for _ in 0..300 {
            let len = (next() as usize % 6) + 1;
            let mut list = Vec::with_capacity(len);
            for _ in 0..len {
                let r = roles[next() as usize % roles.len()];
                let mut m = json!({ "role": r, "content": "x" });
                if (next() & 1) == 1 {
                    m["reasoning_content"] = json!("thought");
                }
                list.push(m);
            }
            lists.push(list);
        }

        for list in &lists {
            for &kept in kept_sets {
                for last in (0..list.len()).map(Some).chain(std::iter::once(None)) {
                    let would = drop_thinking_would_change(list, last, kept);
                    let dropped = drop_thinking_messages(list.clone(), last, kept);
                    assert_eq!(
                        would,
                        dropped != *list,
                        "mismatch for kept={kept:?} last={last:?} list={list:?}"
                    );
                }
            }
        }
    }

    /// Pins the kept-capacity bound (including a prefix that grows the buffer past it),
    /// put-back after render and caller errors or panics, and re-entry.
    #[test]
    fn prompt_scratch_bound_error_panic_and_reentry() {
        use super::super::{deepseek_v32, deepseek_v41};

        // Run on a dedicated thread so TLS starts at 0 B.
        std::thread::spawn(|| {
            let p32 = deepseek_v32::EncodeParams::default();
            let p41 = deepseek_v41::EncodeParams::default();
            assert_eq!(kept_prompt_scratch_capacity(), 0);

            // 100 KB prompt is kept within PROMPT_SCRATCH_KEPT once the hold drops.
            let big = vec![json!({ "role": "user", "content": "x".repeat(102_400) })];
            let big_len = {
                let out_big =
                    deepseek_v32::render_messages(&big, deepseek_v32::ThinkingMode::Chat, &p32)
                        .unwrap();
                out_big.len()
            };
            let cap_100k = kept_prompt_scratch_capacity();
            assert!(cap_100k >= big_len && cap_100k <= PROMPT_SCRATCH_KEPT);

            // Shorter render after 100 KB leaves no stale tail bytes.
            let short = vec![json!({ "role": "user", "content": "hi" })];
            let out_short =
                deepseek_v32::render_messages(&short, deepseek_v32::ThinkingMode::Chat, &p32)
                    .unwrap()
                    .to_owned();
            let fresh_short = std::thread::spawn(move || {
                deepseek_v32::render_messages(&short, deepseek_v32::ThinkingMode::Chat, &p32)
                    .unwrap()
                    .to_owned()
            })
            .join()
            .unwrap();
            assert_eq!(out_short, fresh_short);

            // Error after partial writes puts the buffer back cleared for the next render.
            let bad = vec![
                json!({ "role": "user", "content": "partial prefix before error" }),
                json!({ "role": "unknown_role", "content": "boom" }),
            ];
            assert!(
                deepseek_v32::render_messages(&bad, deepseek_v32::ThinkingMode::Chat, &p32)
                    .is_err()
            );
            assert!(kept_prompt_scratch_capacity() > 0);
            let after_err = deepseek_v32::render_messages(
                &[json!({ "role": "user", "content": "hi" })],
                deepseek_v32::ThinkingMode::Chat,
                &p32,
            )
            .unwrap()
            .to_owned();
            assert_eq!(after_err, fresh_short);

            // Panic mid-render leaves the next render on this thread clean.
            let _ = std::panic::catch_unwind(|| {
                let mut hold = PromptScratchHold::take();
                hold.buf().push_str("stale-before-panic");
                panic!("simulated panic");
            });
            let after_panic = deepseek_v41::render_messages(
                Cow::Owned(vec![json!({ "role": "user", "content": "ok" })]),
                None,
                None,
                deepseek_v41::ThinkingMode::Chat,
                p41,
                false,
            )
            .unwrap()
            .0
            .to_owned();
            assert!(!after_panic.contains("stale-before-panic"));

            // V4.1 error after partial writes puts the buffer back cleared for the next render.
            let bad_v41 = vec![
                json!({ "role": "user", "content": "partial v41 prefix before error" }),
                json!({ "role": "unknown_role", "content": "boom" }),
            ];
            assert!(deepseek_v41::render_messages(
                Cow::Owned(bad_v41),
                None,
                None,
                deepseek_v41::ThinkingMode::Chat,
                p41,
                false,
            )
            .is_err());
            assert!(
                kept_prompt_scratch_capacity() > 0,
                "V4.1 error path must put prompt scratch back"
            );
            let fresh_v41 = std::thread::spawn(move || {
                deepseek_v41::render_messages(
                    Cow::Owned(vec![json!({ "role": "user", "content": "ok" })]),
                    None,
                    None,
                    deepseek_v41::ThinkingMode::Chat,
                    p41,
                    false,
                )
                .unwrap()
                .0
                .to_owned()
            })
            .join()
            .unwrap();
            let after_v41_err = deepseek_v41::render_messages(
                Cow::Owned(vec![json!({ "role": "user", "content": "ok" })]),
                None,
                None,
                deepseek_v41::ThinkingMode::Chat,
                p41,
                false,
            )
            .unwrap()
            .0
            .to_owned();
            assert_eq!(after_v41_err, fresh_v41);

            // Caller error after appending a continuation prefix still clears the buffer.
            fn run_failing_caller(p32: deepseek_v32::EncodeParams) -> Result<(), &'static str> {
                let mut hold = deepseek_v32::render_messages(
                    &[json!({ "role": "user", "content": "hi" })],
                    deepseek_v32::ThinkingMode::Chat,
                    &p32,
                )
                .unwrap();
                hold.buf().push_str("stale-continuation-prefix-err");
                Err("caller failed")
            }
            assert!(run_failing_caller(p32).is_err());
            assert!(kept_prompt_scratch_capacity() > 0);
            let after_caller_err = deepseek_v32::render_messages(
                &[json!({ "role": "user", "content": "hi" })],
                deepseek_v32::ThinkingMode::Chat,
                &p32,
            )
            .unwrap()
            .to_owned();
            assert_eq!(after_caller_err, fresh_short);
            assert!(!after_caller_err.contains("stale-continuation-prefix-err"));

            // Caller panic after appending a continuation prefix still clears the buffer.
            let _ = std::panic::catch_unwind(|| {
                let mut hold = deepseek_v32::render_messages(
                    &[json!({ "role": "user", "content": "hi" })],
                    deepseek_v32::ThinkingMode::Chat,
                    &p32,
                )
                .unwrap();
                hold.buf().push_str("stale-continuation-prefix-panic");
                panic!("caller panicked");
            });
            let after_caller_panic = deepseek_v32::render_messages(
                &[json!({ "role": "user", "content": "hi" })],
                deepseek_v32::ThinkingMode::Chat,
                &p32,
            )
            .unwrap()
            .to_owned();
            assert_eq!(after_caller_panic, fresh_short);
            assert!(!after_caller_panic.contains("stale-continuation-prefix-panic"));

            // Oversized 1 MiB prompt is not retained in TLS once its hold drops.
            let mib = vec![json!({ "role": "user", "content": "m".repeat(1024 * 1024) })];
            let out_mib =
                deepseek_v32::render_messages(&mib, deepseek_v32::ThinkingMode::Chat, &p32)
                    .unwrap();
            assert!(out_mib.len() > 1024 * 1024);
            drop(out_mib);
            assert_eq!(kept_prompt_scratch_capacity(), 0);

            // Re-entry: inner hold gets a fresh empty buffer and neither corrupts the other.
            let mut outer = PromptScratchHold::take();
            outer.buf().push_str("outer-text");
            let mut inner = PromptScratchHold::take();
            assert!(inner.buf().is_empty());
            inner.buf().push_str("inner");
            assert_eq!(&*inner, "inner");
            drop(inner);
            assert_eq!(&*outer, "outer-text");
            drop(outer);
        })
        .join()
        .unwrap();

        // Bound checks buffer capacity, not prompt length: 200/255/257 KiB on fresh threads
        // double past 256 KiB and keep 0 B afterwards.
        for kib in [200usize, 255, 257] {
            std::thread::spawn(move || {
                let p32 = deepseek_v32::EncodeParams::default();
                let msgs = vec![json!({ "role": "user", "content": "a".repeat(kib * 1024) })];
                let out =
                    deepseek_v32::render_messages(&msgs, deepseek_v32::ThinkingMode::Chat, &p32)
                        .unwrap();
                assert!(out.len() > kib * 1024);
                drop(out);
                assert_eq!(
                    kept_prompt_scratch_capacity(),
                    0,
                    "{kib} KiB prompt doubled past kept bound and must not be retained"
                );
            })
            .join()
            .unwrap();
        }

        // Continuation prefix pushing capacity past 256 KiB drops the buffer on put-back.
        std::thread::spawn(|| {
            let p32 = deepseek_v32::EncodeParams::default();
            let msgs = vec![json!({ "role": "user", "content": "x".repeat(102_400) })];
            {
                let mut hold =
                    deepseek_v32::render_messages(&msgs, deepseek_v32::ThinkingMode::Chat, &p32)
                        .unwrap();
                assert!(hold.buf().capacity() <= PROMPT_SCRATCH_KEPT);
                hold.buf().push_str(&"p".repeat(180 * 1024));
                assert!(hold.buf().capacity() > PROMPT_SCRATCH_KEPT);
            }
            assert_eq!(
                kept_prompt_scratch_capacity(),
                0,
                "prefix-grown buffer past 256 KiB must not be retained"
            );
        })
        .join()
        .unwrap();
    }

    /// Interleaves mixed-size, mixed-dialect renders on one thread against fresh renders.
    #[test]
    fn prompt_scratch_interleaved_requests_match_fresh_renders() {
        use super::super::{deepseek_v32, deepseek_v41};

        struct Rng(u64);
        impl Rng {
            fn next(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn u(&mut self, n: usize) -> usize {
                (self.next() as usize) % n
            }
            fn bit(&mut self, num: usize, den: usize) -> bool {
                self.u(den) < num
            }
        }

        fn gen_text(rng: &mut Rng, allow_large: bool) -> String {
            const SAMPLES: &[&str] = &[
                "",
                "hi",
                "Quote \"a\" and \\slash\nline2\t日本語",
                "url https://host:8080/a:b:c,d",
                "regular text with a \"quote\" and\nnewline",
            ];
            if allow_large && rng.bit(1, 400) {
                return "x".repeat(if rng.bit(1, 8) { 300_000 } else { 102_400 });
            }
            match rng.u(8) {
                0..=4 => SAMPLES[rng.u(SAMPLES.len())].to_string(),
                5 => "ab".repeat(rng.u(64)),
                6 => "w ".repeat(rng.u(256)),
                _ => "日本語".repeat(rng.u(40)),
            }
        }

        fn gen_json(rng: &mut Rng, depth: usize) -> Value {
            let pick = if depth >= 2 { rng.u(8) } else { rng.u(10) };
            match pick {
                0 => Value::Null,
                1 => Value::Bool(rng.bit(1, 2)),
                2 => json!(rng.u(2000) as i64 - 500),
                3 => json!(i64::MIN / 2 + rng.next() as i64 / 4),
                4 => json!((rng.u(100_000) as f64) * 0.125),
                5..=7 => Value::String(gen_text(rng, depth == 0)),
                8 => Value::Array((0..rng.u(4)).map(|_| gen_json(rng, depth + 1)).collect()),
                _ => {
                    let mut m = serde_json::Map::new();
                    for i in 0..rng.u(4) {
                        m.insert(format!("k{i}"), gen_json(rng, depth + 1));
                    }
                    Value::Object(m)
                }
            }
        }

        fn gen_tool(rng: &mut Rng) -> Value {
            if rng.bit(1, 12) {
                return json!({ "type": "function" });
            }
            let mut props = serde_json::Map::new();
            for i in 0..rng.u(4) {
                props.insert(
                    format!("p{i}"),
                    json!({ "type": "string", "description": gen_text(rng, true) }),
                );
            }
            json!({
                "type": "function",
                "function": {
                    "name": format!("fn_{}", rng.u(8)),
                    "description": gen_text(rng, true),
                    "parameters": { "type": "object", "properties": props }
                }
            })
        }

        fn gen_tool_call(rng: &mut Rng, v41: bool) -> Value {
            if rng.bit(1, 12) {
                return json!({ "type": "function" });
            }
            let n_params = match rng.u(6) {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 6,
                _ => 12,
            };
            let mut obj = serde_json::Map::new();
            for i in 0..n_params {
                obj.insert(format!("arg_{i}"), gen_json(rng, 1));
            }
            let args = match rng.u(8) {
                0..=2 => Value::Object(obj),
                3 => Value::String(serde_json::to_string(&Value::Object(obj)).unwrap()),
                4 => Value::String("[1, 2, 3]".into()),
                5 if v41 => Value::String(
                    serde_json::to_string(&serde_json::to_string(&Value::Object(obj)).unwrap())
                        .unwrap(),
                ),
                6 if v41 => Value::String(gen_text(rng, false)),
                _ => gen_json(rng, 1),
            };
            json!({
                "id": format!("call_{}", rng.u(5)),
                "type": "function",
                "function": { "name": format!("tool_{}", rng.u(8)), "arguments": args }
            })
        }

        fn gen_blocks(rng: &mut Rng) -> Value {
            let n = rng.u(5);
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let blk = match rng.u(6) {
                    0 | 1 => json!({ "type": "text", "text": gen_text(rng, true) }),
                    2 => {
                        let body = match rng.u(5) {
                            0 => Value::String(gen_text(rng, true)),
                            1 => Value::Array(
                                (0..rng.u(4))
                                    .map(|_| match rng.u(4) {
                                        0 => {
                                            json!({ "type": "text", "text": gen_text(rng, false) })
                                        }
                                        1 => json!({ "type": "image", "url": "https://img/t.png" }),
                                        2 => json!({ "type": "audio" }),
                                        _ => json!({}),
                                    })
                                    .collect(),
                            ),
                            2 => gen_json(rng, 1),
                            3 => Value::Null,
                            _ => json!("ok"),
                        };
                        json!({ "type": "tool_result", "tool_use_id": "call_0", "content": body })
                    }
                    3 => json!({ "type": "image", "url": "https://img/a.png" }),
                    4 => {
                        json!({ "type": "image_url", "image_url": { "url": "https://img/b.png" } })
                    }
                    _ => json!({ "type": "custom_kind", "data": 1 }),
                };
                out.push(blk);
            }
            Value::Array(out)
        }

        struct GenCase {
            msgs: Vec<Value>,
            req_tools: Option<Vec<Value>>,
            req_rf: Option<Value>,
            add_bos: bool,
            thinking: bool,
            drop_thinking: bool,
            effort: Option<deepseek_v41::ReasoningEffort>,
        }

        fn gen_case(seed: u64, v41: bool) -> GenCase {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_5A5A_5A5A);
            let add_bos = rng.bit(3, 4);
            let thinking = rng.bit(1, 2);
            let drop_thinking = rng.bit(1, 2);
            let effort = match rng.u(7) {
                0 => None,
                1 => Some(deepseek_v41::ReasoningEffort::Low),
                2 => Some(deepseek_v41::ReasoningEffort::Medium),
                3 => Some(deepseek_v41::ReasoningEffort::High),
                4 => Some(deepseek_v41::ReasoningEffort::XHigh),
                5 => Some(deepseek_v41::ReasoningEffort::Max),
                _ => Some(deepseek_v41::ReasoningEffort::Budget(
                    ((seed % 100) + 1) as u8,
                )),
            };
            let req_tools = if v41 && rng.bit(1, 4) {
                Some((0..rng.u(4)).map(|_| gen_tool(&mut rng)).collect())
            } else {
                None
            };
            let req_rf = if v41 && rng.bit(1, 4) {
                Some(match rng.u(4) {
                    0 => json!({}),
                    1 => json!({ "type": "json_object" }),
                    2 => json!({
                        "type": "object",
                        "properties": { "a": { "type": "string", "description": gen_text(&mut rng, true) } }
                    }),
                    _ => gen_json(&mut rng, 0),
                })
            } else {
                None
            };
            let n_msgs = rng.u(7);
            let mut msgs = Vec::with_capacity(n_msgs + 2);
            for i in 0..n_msgs {
                if rng.bit(1, 40) {
                    msgs.push(Value::Null);
                    continue;
                }
                let role = if i == 0 && rng.bit(1, 3) {
                    if rng.bit(2, 3) {
                        "system"
                    } else {
                        "developer"
                    }
                } else if v41 {
                    match rng.u(6) {
                        0 => "system",
                        1 => "developer",
                        2 | 3 => "user",
                        4 => "assistant",
                        _ => "latest_reminder",
                    }
                } else {
                    match rng.u(5) {
                        0 => "system",
                        1 => "developer",
                        2 | 3 => "user",
                        _ => "assistant",
                    }
                };
                let mut m = serde_json::Map::new();
                m.insert("role".into(), json!(role));
                if role == "developer" {
                    if v41 && rng.bit(1, 4) {
                        m.insert(
                            "content".into(),
                            json!([
                                { "type": "text", "text": format!("d{}", gen_text(&mut rng, false)) },
                                { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                            ]),
                        );
                    } else {
                        m.insert(
                            "content".into(),
                            Value::String(format!("d{}", gen_text(&mut rng, true))),
                        );
                    }
                } else {
                    match rng.u(6) {
                        0..=2 => {
                            m.insert("content".into(), Value::String(gen_text(&mut rng, true)));
                        }
                        3 => {
                            m.insert("content".into(), Value::Null);
                        }
                        4 => {}
                        _ if v41 => {
                            let parts = Value::Array(
                                (0..rng.u(4))
                                    .map(|_| match rng.u(6) {
                                        0 => json!({ "type": "text", "text": gen_text(&mut rng, false) }),
                                        1 => json!({ "type": "input_text", "text": gen_text(&mut rng, false) }),
                                        2 => json!({ "type": "output_text", "text": gen_text(&mut rng, false) }),
                                        3 => json!({ "type": "image" }),
                                        4 => json!({ "type": "input_image" }),
                                        _ => json!({ "type": "image_pil" }),
                                    })
                                    .collect(),
                            );
                            m.insert("content".into(), parts);
                        }
                        _ => {
                            m.insert("content".into(), json!({ "ignored": 123 }));
                        }
                    }
                }
                if rng.bit(1, 4) {
                    m.insert("content_blocks".into(), gen_blocks(&mut rng));
                }
                if rng.bit(1, 2) {
                    m.insert(
                        "reasoning_content".into(),
                        Value::String(gen_text(&mut rng, true)),
                    );
                }
                if matches!(role, "system" | "developer") || rng.bit(1, 8) {
                    if rng.bit(1, 3) {
                        let tools =
                            Value::Array((0..rng.u(3)).map(|_| gen_tool(&mut rng)).collect());
                        m.insert("tools".into(), tools);
                    }
                    if rng.bit(1, 4) {
                        let rf = match rng.u(4) {
                            0 => json!({}),
                            1 => Value::Null,
                            2 => json!({ "type": "json_object" }),
                            _ => gen_json(&mut rng, 0),
                        };
                        m.insert("response_format".into(), rf);
                    }
                }
                if v41 && rng.bit(1, 10) {
                    const TASKS: &[&str] = &[
                        "action",
                        "query",
                        "authority",
                        "domain",
                        "title",
                        "read_url",
                    ];
                    m.insert("task".into(), json!(TASKS[rng.u(TASKS.len())]));
                }
                let mut follow_tools = 0usize;
                if role == "assistant" {
                    if v41 && rng.bit(1, 6) {
                        m.insert("wo_eos".into(), Value::Bool(true));
                    }
                    if rng.bit(1, 3) {
                        let n_tc = rng.u(4);
                        let tcs: Vec<Value> =
                            (0..n_tc).map(|_| gen_tool_call(&mut rng, v41)).collect();
                        let valid_tcs = tcs.iter().filter(|t| t.get("function").is_some()).count();
                        if valid_tcs > 0 && rng.bit(2, 3) {
                            follow_tools = 1 + rng.u(valid_tcs);
                        }
                        m.insert("tool_calls".into(), Value::Array(tcs));
                    }
                    if !v41
                        && thinking
                        && m.get("tool_calls").is_none()
                        && m.get("reasoning_content")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .is_empty()
                    {
                        m.insert("reasoning_content".into(), json!("r"));
                    }
                }
                msgs.push(Value::Object(m));
                for _ in 0..follow_tools {
                    msgs.push(json!({
                        "role": "tool",
                        "tool_call_id": "call_0",
                        "content": gen_text(&mut rng, true),
                    }));
                }
            }
            GenCase {
                msgs,
                req_tools,
                req_rf,
                add_bos,
                thinking,
                drop_thinking,
                effort,
            }
        }

        let total: usize = std::env::var("DEEPSEEK_INTERLEAVED_COUNT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2_000);

        // Interleave V3.2 (with continuations) and V4.1 requests of mixed sizes on ONE thread;
        // compare each with a fresh empty-TLS render.
        let mut ok_count = 0usize;
        let mut rescaled_count = 0usize;
        let mut original_count = 0usize;
        let mut cont_count = 0usize;
        for idx in 0..total {
            let seed = (idx as u64) + 1;
            let v41 = idx.is_multiple_of(2);
            let GenCase {
                msgs,
                req_tools,
                req_rf,
                add_bos,
                thinking,
                drop_thinking,
                effort,
            } = gen_case(seed, v41);
            let mode = if thinking {
                deepseek_v32::ThinkingMode::Thinking
            } else {
                deepseek_v32::ThinkingMode::Chat
            };
            if v41 {
                let effort_table = if (idx / 2).is_multiple_of(2) {
                    rescaled_count += 1;
                    deepseek_v41::EffortTable::Rescaled
                } else {
                    original_count += 1;
                    deepseek_v41::EffortTable::Original
                };
                let params = deepseek_v41::EncodeParams {
                    add_default_bos_token: add_bos,
                    drop_thinking,
                    reasoning_effort: effort,
                    effort_table,
                };
                let warm = deepseek_v41::render_messages(
                    Cow::Borrowed(&msgs),
                    req_tools.as_deref(),
                    req_rf.clone(),
                    mode,
                    params,
                    false,
                )
                .map(|(h, _)| h.to_owned());
                // Save warm buffer, run on a fresh empty TLS cell, then restore warm buffer.
                let saved = PROMPT_SCRATCH.with(std::cell::Cell::take);
                let fresh = deepseek_v41::render_messages(
                    Cow::Owned(msgs),
                    req_tools.as_deref(),
                    req_rf,
                    mode,
                    params,
                    false,
                )
                .map(|(h, _)| h.to_owned());
                PROMPT_SCRATCH.with(|c| c.set(saved));
                match (warm, fresh) {
                    (Ok(w), Ok(f)) => {
                        ok_count += 1;
                        assert_eq!(w, f, "V4.1 warm vs fresh differed at seed={seed}");
                    }
                    (Err(we), Err(fe)) => assert_eq!(we.to_string(), fe.to_string()),
                    (w, f) => panic!("V4.1 ok/err mismatch at seed={seed}: {w:?} vs {f:?}"),
                }
            } else {
                let params = deepseek_v32::EncodeParams {
                    add_default_bos_token: add_bos,
                    drop_thinking,
                };
                let cont_prefix = if (idx / 2).is_multiple_of(2) {
                    cont_count += 1;
                    Some(if (idx / 4).is_multiple_of(2) {
                        "x"
                    } else {
                        "prefill-continuation-marker-100B-payload"
                    })
                } else {
                    None
                };
                let warm = deepseek_v32::render_messages(&msgs, mode, &params).map(|mut h| {
                    if let Some(prefix) = cont_prefix {
                        h.buf().push_str(prefix);
                    }
                    h.to_owned()
                });
                let saved = PROMPT_SCRATCH.with(std::cell::Cell::take);
                let fresh = deepseek_v32::render_messages(&msgs, mode, &params).map(|mut h| {
                    if let Some(prefix) = cont_prefix {
                        h.buf().push_str(prefix);
                    }
                    h.to_owned()
                });
                PROMPT_SCRATCH.with(|c| c.set(saved));
                match (warm, fresh) {
                    (Ok(w), Ok(f)) => {
                        ok_count += 1;
                        assert_eq!(w, f, "V3.2 warm vs fresh differed at seed={seed}");
                    }
                    (Err(we), Err(fe)) => assert_eq!(we.to_string(), fe.to_string()),
                    (w, f) => panic!("V3.2 ok/err mismatch at seed={seed}: {w:?} vs {f:?}"),
                }
            }
            assert!(kept_prompt_scratch_capacity() <= PROMPT_SCRATCH_KEPT);
        }
        if total >= 1 {
            assert!(rescaled_count > 0);
        }
        if total >= 2 {
            assert!(cont_count > 0);
        }
        if total >= 3 {
            assert!(original_count > 0);
            assert!(ok_count > 0);
        }
    }

    /// Compile-time pin that `PromptScratchHold` is `!Send` so a hold stays on its thread;
    /// removing `PhantomData<*const ()>` makes this trait resolution ambiguous.
    #[test]
    fn prompt_scratch_hold_is_not_send() {
        trait NotSend<Marker> {
            fn check() {}
        }
        impl<T: ?Sized> NotSend<()> for T {}
        impl<T: ?Sized + Send> NotSend<u8> for T {}
        <PromptScratchHold as NotSend<_>>::check();
    }
}
