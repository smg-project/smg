// Ported from https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/encoding/encoding_dsv32.py
//
// The tools template follows the serving engines' own copies of that module
// instead: they render this architecture from their copy, never from the
// checkpoint's file, and the copies agree with each other byte for byte
// (see `render_tools_template`).

use std::{borrow::Cow, collections::HashMap, fmt::Write as _, sync::OnceLock};

use serde_json::Value;

// The error type, the message read, the index predicates, the JSON spelling,
// the message-shape readers and the response-format block are the V4 family's
// too and come from `deepseek_common`. V3.2's tool-message handling,
// drop-thinking role set, DSML argument rendering and tools template are
// different algorithms and texts and stay here.
use super::{
    deepseek_common::{
        after_last_user, at_or_after_last_user, drop_thinking_messages_with_indices,
        drop_thinking_would_change, field, find_last_user_index, push_response_format,
        resolve_request_tools_schemas, text, to_json, tool_schemas, PromptScratchHold, Turn,
        ASSISTANT, ASSISTANT_SP_TOKEN, BOS, DSML, EOS, THINKING_END, THINKING_START, USER,
        USER_SP_TOKEN,
    },
    marks::{self, PromptSink, SpanPrompt},
    RendererProfile,
};
use crate::{
    chat_template::{PreparedTools, ThinkingKeyName, ThinkingToggle},
    traits::{RendererCapabilities, ToolTurn},
};

/// Mode for thinking/reasoning rendering.
///
/// Mirrors the Python `thinking_mode` parameter, which only accepts `"chat"`
/// and `"thinking"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingMode {
    Chat,
    Thinking,
}

impl ThinkingMode {
    fn is_thinking(self) -> bool {
        matches!(self, ThinkingMode::Thinking)
    }
}

/// Parameters for [`encode_messages`].
///
/// `context` is intentionally omitted: SMG always renders from scratch, so
/// the Python default of `context=None` always applies.
#[derive(Debug, Clone, Copy)]
pub struct EncodeParams {
    pub add_default_bos_token: bool,
    pub drop_thinking: bool,
}

impl Default for EncodeParams {
    fn default() -> Self {
        Self {
            add_default_bos_token: true,
            drop_thinking: true,
        }
    }
}

// ---------------------------------------------------------------------------
// The family's public items, re-exported under this renderer's path: the
// error type (one for the three renderers, returned from `encode_messages`;
// the Python `DS32EncodingError` sentences are among its variants) and the
// shared special-token constants, copied verbatim from the Python source.
// ---------------------------------------------------------------------------

pub use super::deepseek_common::{
    DsEncodingError, BOS_TOKEN, DSML_TOKEN, EOS_TOKEN, THINKING_END_TOKEN, THINKING_START_TOKEN,
};

/// What this renderer answers around a render (see [`RendererProfile`]).
pub(crate) const PROFILE: RendererProfile = RendererProfile {
    // No opinion on content parts: the (usually absent) template's format.
    content_format: None,
    // Thinking is gated on the `thinking` kwarg, default off.
    thinking_toggle: ThinkingToggle::DefaultOff,
    thinking_key_name: Some(ThinkingKeyName::Thinking),
    // Switches off on the protocol's `none` / `minimal`: no words of its own.
    native_effort_values: &[],
    native_effort_off_values: &[],
    // `<｜Assistant｜><think>` ends the prompt when thinking is on.
    think_in_prefill: true,
    // The engine's tokenizer wrapper switches thinking on from `thinking` or
    // its `enable_thinking` alias; the shim reads both, so the gateway arms
    // the reasoning parser from the alias as the prompt is rendered from it.
    capabilities: RendererCapabilities {
        enable_thinking_alias: true,
        ..RendererProfile::NO_CAPABILITIES
    },
    thinking_mode: None,
};

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------

/// Mirrors `TOOLS_SYSTEM_TEMPLATE` as the serving engines' own copies of the
/// encoder module write it (each renders this architecture from its copy of
/// `encoding_dsv32.py`, never from the checkpoint's file, and the copies agree
/// byte for byte): no blank line after the `## Tools` header or between the
/// paragraphs. The checkpoint's own file separates them with blank lines,
/// which the model is never served.
fn render_tools_template(tool_schemas: &str) -> String {
    let dsml = DSML;
    let tstart = THINKING_START;
    let tend = THINKING_END;
    format!(
"## Tools
You have access to a set of tools you can use to answer the user's question.
You can invoke functions by writing a \"<{dsml}function_calls>\" block like the following as part of your reply to the user:
<{dsml}function_calls>
<{dsml}invoke name=\"$FUNCTION_NAME\">
<{dsml}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml}parameter>
...
</{dsml}invoke>
<{dsml}invoke name=\"$FUNCTION_NAME2\">
...
</{dsml}invoke>
</{dsml}function_calls>
String and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).
If the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:
<{dsml}function_calls>
...
</{dsml}function_calls>
<function_results>
...
</function_results>
{tstart}...thinking about results{tend}
Here are the functions available in JSONSchema format:
<functions>
{tool_schemas}
</functions>
"
    )
}

fn push_user_msg<S: PromptSink>(prompt: &mut S, content: &str) {
    prompt.push_control(USER);
    prompt.push_str(content);
    prompt.push_control(ASSISTANT);
}

/// Mirrors `encode_arguments_to_dsml`. `tool_call["arguments"]` is a JSON
/// *string* in OpenAI schema; the Python code does `json.loads(...)` and
/// iterates over the resulting dict.
///
/// It may also arrive as an already-parsed object: `model_gateway`'s
/// `process_tool_call_arguments` converts the string into a dict before the
/// chat template runs. Reading only `as_str()` silently dropped object-form
/// args, which erased every historical tool call's parameters in multi-turn
/// prompts.
fn encode_arguments_to_dsml(tool_call: &Value) -> Result<String, DsEncodingError> {
    let arguments: Value = match field(tool_call, "arguments") {
        Some(Value::String(s)) => {
            serde_json::from_str(s).map_err(DsEncodingError::InvalidToolArgumentsJson)?
        }
        Some(v) if v.is_object() => v.clone(),
        _ => Value::Object(serde_json::Map::new()),
    };

    let obj = match arguments.as_object() {
        Some(obj) => obj,
        // Non-object payload — render nothing, matching Python behaviour
        // (`for k, v in arguments.items()` would raise; we tolerate it).
        None => return Ok(String::new()),
    };

    let mut parts = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let (is_str, value_str) = match v {
            Value::String(s) => ("true", s.clone()),
            other => ("false", to_json(other)),
        };
        // The parse above makes a mark a client escaped in JSON text (`\ufdd0`) a
        // character after the request's marks were stripped: strip it here, so that
        // only the renderer's own marks reach the prompt.
        let (k, value_str) = (marks::strip(k), marks::strip(&value_str));
        parts.push(format!(
            "<{DSML}parameter name=\"{k}\" string=\"{is_str}\">{value_str}</{DSML}parameter>",
        ));
    }
    Ok(parts.join("\n"))
}

/// Returns `true` when `index == last_user_idx`.
fn equals_last_user(index: usize, last_user_idx: Option<usize>) -> bool {
    last_user_idx == Some(index)
}

// ---------------------------------------------------------------------------
// render_message — direct port of the Python function for non-tool roles:
// the message read into its parts (the family's `Turn`), one function per
// role for the arms of its `match role` (`"tool"` runs are handled in
// `render_messages` and `render_tool_run`). The last user turn, which the
// Python finds again for every message, comes from the caller: one scan a
// render.
// ---------------------------------------------------------------------------

fn push_tools_schemas<S: PromptSink>(prompt: &mut S, schemas: &str) {
    if schemas.is_empty() {
        return;
    }
    static TOOLS_HEAD: OnceLock<String> = OnceLock::new();
    let head = TOOLS_HEAD.get_or_init(|| {
        #[expect(clippy::expect_used, reason = "fixed </functions> suffix")]
        render_tools_template("")
            .strip_suffix("\n</functions>\n")
            .expect("render_tools_template ends with \\n</functions>\\n")
            .to_owned()
    });
    prompt.push_str("\n\n");
    prompt.push_marked(head);
    prompt.push_str(schemas);
    prompt.push_str("\n</functions>\n");
}

fn push_tools_and_response_format<S: PromptSink>(
    prompt: &mut S,
    schemas: &str,
    response_format: Option<&Value>,
) {
    push_tools_schemas(prompt, schemas);
    push_response_format(prompt, response_format);
}

fn render_message<S: PromptSink>(
    prompt: &mut S,
    index: usize,
    messages: &[Value],
    last_user_idx: Option<usize>,
    thinking_mode: ThinkingMode,
) -> Result<(), DsEncodingError> {
    let turn = Turn::read(index, messages)?;

    // The thinking token after a user or developer message opens the thinking
    // at the last user turn in thinking mode and closes it everywhere else.
    let opens_thinking = equals_last_user(index, last_user_idx) && thinking_mode.is_thinking();

    match turn.role {
        "system" => {
            prompt.push_str(turn.content);
            let owned_schemas = turn.tools.as_deref().map(tool_schemas);
            push_tools_and_response_format(
                prompt,
                owned_schemas.as_deref().unwrap_or(""),
                turn.response_format,
            );
        }
        "developer" => render_developer(prompt, &turn, opens_thinking)?,
        "user" => render_user(prompt, turn.content, opens_thinking),
        "assistant" => {
            // The turn's thinking goes out in thinking mode after the last
            // user message.
            let emits_thinking =
                thinking_mode.is_thinking() && after_last_user(index, last_user_idx);
            render_assistant(prompt, &turn, emits_thinking)?;
        }
        other => return Err(DsEncodingError::UnknownRole(other.to_string())),
    }

    Ok(())
}

/// The thinking token that follows a user, developer or final tool message:
/// the opener when the turn thinks, the closer otherwise.
fn thinking_token(opens_thinking: bool) -> &'static str {
    if opens_thinking {
        THINKING_START
    } else {
        THINKING_END
    }
}

/// A developer message: a user message made of the tools and the response
/// format it carries and its content under a heading, then the thinking
/// token; an empty one is refused.
fn render_developer<S: PromptSink>(
    prompt: &mut S,
    turn: &Turn<'_>,
    opens_thinking: bool,
) -> Result<(), DsEncodingError> {
    let content = turn.developer_content()?;
    let owned_schemas = turn.tools.as_deref().map(tool_schemas);
    render_developer_validated(
        prompt,
        content,
        owned_schemas.as_deref().unwrap_or(""),
        turn.response_format,
        opens_thinking,
    );
    Ok(())
}

fn render_developer_validated<S: PromptSink>(
    prompt: &mut S,
    content: &str,
    schemas: &str,
    response_format: Option<&Value>,
    opens_thinking: bool,
) {
    prompt.push_control(USER);
    push_tools_and_response_format(prompt, schemas, response_format);
    let _ = write!(prompt, "\n\n# The user's message is: {content}");
    prompt.push_control(ASSISTANT);
    prompt.push_control(thinking_token(opens_thinking));
}

/// A user message: its content between the user and assistant tokens, then
/// the thinking token.
fn render_user<S: PromptSink>(prompt: &mut S, content: &str, opens_thinking: bool) {
    push_user_msg(prompt, content);
    prompt.push_control(thinking_token(opens_thinking));
}

/// Where a tool message stands in its block of results.
struct ToolResultPosition {
    /// The result's order among the originating assistant turn's tool calls,
    /// from one.
    order: usize,
    /// How many tool calls that turn made.
    count: usize,
}

/// Returns the preceding assistant turn's tool-call count for a tool run
/// starting at `run_start`. Refuses a leading tool message or a zero-call
/// assistant with [`DsEncodingError::NoToolCalls`], and a non-assistant
/// predecessor with [`DsEncodingError::InvalidToolMessages`].
fn tool_run_call_count(run_start: usize, messages: &[Value]) -> Result<usize, DsEncodingError> {
    let Some(prev) = run_start.checked_sub(1).and_then(|i| messages.get(i)) else {
        return Err(DsEncodingError::NoToolCalls);
    };
    let prev_role = text(prev, "role");
    if prev_role != "assistant" {
        return Err(DsEncodingError::InvalidToolMessages {
            index: run_start,
            context: format!(
                "tool result follows a {prev_role} message, not an assistant turn with tool_calls"
            ),
        });
    }
    let count = field(prev, "tool_calls")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if count == 0 {
        return Err(DsEncodingError::NoToolCalls);
    }
    Ok(count)
}

fn tool_call_id(tc: &Value) -> &str {
    field(tc, "id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| field(field(tc, "function")?, "id")?.as_str())
        .unwrap_or("")
}

enum ToolRunOrder {
    Unchanged,
    Reordered(Vec<usize>),
    Invalid { offset: usize },
}

// V3.2 emits `<result>` without call IDs, so a labeled run is valid only when
// its non-empty IDs match the preceding assistant's first `run_len` call IDs
// as a multiset, paired in arrival order; unlabeled runs keep request order.
// Departs from `encoding_dsv32.py` (request order).
fn order_tool_run<'a>(
    call_ids: impl ExactSizeIterator<Item = Cow<'a, str>> + Clone,
    result_ids: impl ExactSizeIterator<Item = Cow<'a, str>> + Clone,
    run_start: usize,
) -> ToolRunOrder {
    let (call_len, run_len) = (call_ids.len(), result_ids.len());
    if run_len == 0 || call_len == 0 || run_len > call_len {
        return ToolRunOrder::Unchanged;
    }
    if call_ids.clone().all(|id| id.is_empty()) || result_ids.clone().all(|id| id.is_empty()) {
        return ToolRunOrder::Unchanged;
    }
    if call_ids
        .clone()
        .take(run_len)
        .zip(result_ids.clone())
        .all(|(call, result)| !call.is_empty() && call == result)
    {
        return ToolRunOrder::Unchanged;
    }
    if run_len == 1 {
        return ToolRunOrder::Invalid { offset: 0 };
    }
    let mut slots: HashMap<Cow<'a, str>, (Vec<usize>, usize)> = HashMap::with_capacity(run_len);
    for (pos, id) in call_ids.take(run_len).enumerate() {
        if !id.is_empty() {
            slots.entry(id).or_default().0.push(pos);
        }
    }
    let mut order = vec![0; run_len];
    for (offset, id) in result_ids.enumerate() {
        let Some((positions, next)) = slots.get_mut(id.as_ref()) else {
            return ToolRunOrder::Invalid { offset };
        };
        let Some(&pos) = positions.get(*next) else {
            return ToolRunOrder::Invalid { offset };
        };
        *next += 1;
        order[pos] = run_start + offset;
    }
    ToolRunOrder::Reordered(order)
}

fn ordered_tool_run(run_start: usize, run_end: usize, messages: &[Value]) -> ToolRunOrder {
    let Some(calls) = run_start
        .checked_sub(1)
        .and_then(|prev| messages.get(prev))
        .filter(|m| text(m, "role") == "assistant")
        .and_then(|m| field(m, "tool_calls"))
        .and_then(Value::as_array)
    else {
        return ToolRunOrder::Unchanged;
    };
    order_tool_run(
        calls.iter().map(|tc| Cow::Borrowed(tool_call_id(tc))),
        messages[run_start..run_end]
            .iter()
            .map(|m| Cow::Borrowed(text(m, "tool_call_id"))),
        run_start,
    )
}

/// Mirrors [`ordered_tool_run`] and [`render_messages`] (including runs made
/// contiguous when `drop_thinking_messages` removes intervening turns): a
/// change to either changes this.
pub(crate) fn rendered_tool_result_order(turns: &[ToolTurn<'_>]) -> Option<Vec<usize>> {
    // Only `ToolTurn::Other` before the last user/developer turn can be dropped
    // in thinking mode; a kept `Other` before a tool result makes rendering fail.
    let last_drop_bound = turns
        .iter()
        .rposition(|t| matches!(t, ToolTurn::User | ToolTurn::Other));
    let surviving: Vec<(usize, &ToolTurn<'_>)> = turns
        .iter()
        .enumerate()
        .filter(|&(i, t)| {
            !matches!(t, ToolTurn::Other) || last_drop_bound.is_none_or(|last| i >= last)
        })
        .collect();
    let mut order: Option<Vec<usize>> = None;
    let mut idx = 0;
    while idx < surviving.len() {
        if !matches!(surviving[idx].1, ToolTurn::Result(_)) {
            idx += 1;
            continue;
        }
        let run_end = idx
            + surviving[idx..]
                .iter()
                .take_while(|&(_, t)| matches!(t, ToolTurn::Result(_)))
                .count();
        if let Some(&(_, ToolTurn::Calls(calls))) =
            idx.checked_sub(1).and_then(|p| surviving.get(p))
        {
            if run_end - idx > calls.len() {
                return None;
            }
            match order_tool_run(
                calls.iter().map(|&id| marks::strip(id)),
                surviving[idx..run_end].iter().map(|&(_, t)| match t {
                    ToolTurn::Result(id) => marks::strip(id),
                    _ => Cow::Borrowed(""),
                }),
                0,
            ) {
                ToolRunOrder::Reordered(run_order) => {
                    let perm = order.get_or_insert_with(|| (0..turns.len()).collect());
                    for (&(slot_idx, _), offset) in surviving[idx..run_end].iter().zip(run_order) {
                        perm[slot_idx] = surviving[idx + offset].0;
                    }
                }
                ToolRunOrder::Invalid { .. } => return None,
                ToolRunOrder::Unchanged => {}
            }
        }
        idx = run_end;
    }
    order
}

/// A tool message: the block's opener before its first result, the result
/// (`tool_output_template` is "\n<result>{content}</result>"), and after the
/// block's last result its closer and the thinking token.
fn render_tool<S: PromptSink>(
    prompt: &mut S,
    position: ToolResultPosition,
    content: &str,
    opens_thinking: bool,
) {
    if position.order == 1 {
        prompt.push_str("\n\n<function_results>");
    }

    let _ = write!(prompt, "\n<result>{content}</result>");

    if position.order == position.count {
        prompt.push_str("\n</function_results>");
        prompt.push_str("\n\n");
        prompt.push_control(thinking_token(opens_thinking));
    }
}

fn render_tool_run<S: PromptSink>(
    prompt: &mut S,
    indices: impl Iterator<Item = usize>,
    messages: &[Value],
    count: usize,
    opens_thinking: bool,
) {
    for (offset, msg_idx) in indices.enumerate() {
        render_tool(
            prompt,
            ToolResultPosition {
                order: offset + 1,
                count,
            },
            text(&messages[msg_idx], "content"),
            opens_thinking,
        );
    }
}

/// An assistant message (`assistant_msg_template` is
/// "{reasoning}{content}{tool_calls}<｜end▁of▁sentence｜>"): its reasoning and
/// the thinking end token when the turn's thinking goes out (a turn with
/// neither reasoning nor tool calls is refused then), its content, its tool
/// calls as a DSML block, and the EOS token.
fn render_assistant<S: PromptSink>(
    prompt: &mut S,
    turn: &Turn<'_>,
    emits_thinking: bool,
) -> Result<(), DsEncodingError> {
    if emits_thinking {
        let has_reasoning = !turn.reasoning_content.is_empty();
        let has_tool_calls = turn.tool_calls.is_some();
        if !has_reasoning && !has_tool_calls {
            return Err(DsEncodingError::MissingReasoningOrToolCalls(
                turn.msg.to_string(),
            ));
        }
    }

    let mut tool_calls_content = String::new();
    if let Some(tcs) = turn.tool_calls.as_deref() {
        let mut rendered = Vec::with_capacity(tcs.len());
        for tc in tcs {
            let name = field(tc, "name").and_then(|v| v.as_str()).unwrap_or("");
            let args = encode_arguments_to_dsml(tc)?;
            rendered.push(format!(
                "<{DSML}invoke name=\"{name}\">\n{args}\n</{DSML}invoke>",
            ));
        }
        let joined = rendered.join("\n");
        let _ = write!(
            tool_calls_content,
            "\n\n<{DSML}function_calls>\n{joined}\n</{DSML}function_calls>"
        );
    }

    if emits_thinking {
        prompt.push_str(turn.reasoning_content);
        prompt.push_control(THINKING_END);
    }
    prompt.push_str(turn.content);
    if !tool_calls_content.is_empty() {
        // Safe because `marks::without_marks` (in `render_into`) and `marks::strip`
        // (in `encode_arguments_to_dsml`) stripped all client marks from tool calls.
        prompt.push_marked(&tool_calls_content);
    }
    prompt.push_control(EOS);
    Ok(())
}

// ---------------------------------------------------------------------------
// encode_messages — public entry point
// ---------------------------------------------------------------------------

/// Encode a list of OpenAI-style messages into a DeepSeek V3.2 prompt string.
///
/// The signature mirrors the Python `encode_messages` function;
/// `context` is omitted because SMG always renders from scratch.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "public API mirrors the documented Rust signature with a borrow"
)]
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<String, DsEncodingError> {
    render_messages(messages, thinking_mode, params)
        .map(|marked| marks::strip(&marked).into_owned())
}

/// Shared V3.2 rendering core: strips request marks, applies `drop_thinking`,
/// attaches borrowed `request_tools` to the leading system turn without cloning,
/// and emits text and control tokens into `S`.
fn render_into<S: PromptSink>(
    messages: &[Value],
    request_tools: Option<&[Value]>,
    prepared_tools: Option<&PreparedTools>,
    thinking_mode: ThinkingMode,
    params: EncodeParams,
    make_sink: impl FnOnce(&[Value]) -> S,
) -> Result<S, DsEncodingError> {
    // The engine's renderer hands the conversation to this encoder with a
    // `developer` message as written (its developer-to-system rewrite belongs
    // to its template path, which this encoder never takes), so the vendor
    // encoding's developer branch renders it: a user turn under a heading.
    const KEPT: &[&str] = &["user", "system", "tool"];
    let request_tools = request_tools.filter(|tools| !tools.is_empty());
    let clean = marks::without_marks(messages);
    let owned_dropped;
    let mut orig_indices = None;
    let full_messages: &[Value] =
        if thinking_mode.is_thinking() && params.drop_thinking && request_tools.is_none() {
            let last_user_idx = find_last_user_index(&clean);
            if drop_thinking_would_change(&clean, last_user_idx, KEPT) {
                let (dropped, indices) =
                    drop_thinking_messages_with_indices(clean.into_owned(), last_user_idx, KEPT);
                owned_dropped = dropped;
                orig_indices = Some(indices);
                &owned_dropped
            } else {
                &clean
            }
        } else {
            &clean
        };
    let remap_err = |mut err: DsEncodingError| {
        if let (Some(map), DsEncodingError::InvalidToolMessages { index, .. }) =
            (&orig_indices, &mut err)
        {
            if let Some(&orig) = map.get(*index) {
                *index = orig;
            }
        }
        err
    };

    let mut sink = make_sink(full_messages);
    let prompt = &mut sink;
    if params.add_default_bos_token {
        prompt.push_control(BOS);
    }

    // Read behind the drop, which can move the last user turn.
    let last_user_idx = find_last_user_index(full_messages);
    let mut idx = 0;
    let mut synthetic_leading_system = false;
    // Checked only when tools exist and on raw messages so tool-less renders pay
    // zero cost and a marked `"system"` role still gets a synthetic leading turn.
    if let Some(request_tools) = request_tools {
        let first_is_system = messages
            .first()
            .and_then(|m| field(m, "role"))
            .and_then(Value::as_str)
            == Some("system");
        if !first_is_system {
            let schemas = resolve_request_tools_schemas(request_tools, prepared_tools);
            synthetic_leading_system = true;
            push_tools_and_response_format(prompt, &schemas, None);
        } else if let Some(first) = full_messages.first() {
            // Mirrors `render_message`'s system/developer arms inline so the main loop stays single-caller.
            match text(first, "role") {
                "system" => {
                    let turn = Turn::read(0, full_messages)?;
                    let schemas = resolve_request_tools_schemas(request_tools, prepared_tools);
                    prompt.push_str(turn.content);
                    push_tools_and_response_format(prompt, &schemas, turn.response_format);
                    idx = 1;
                }
                "developer" => {
                    let turn = Turn::read(0, full_messages)?;
                    let content = turn.developer_content()?;
                    let schemas = resolve_request_tools_schemas(request_tools, prepared_tools);
                    let opens_thinking =
                        equals_last_user(0, last_user_idx) && thinking_mode.is_thinking();
                    render_developer_validated(
                        prompt,
                        content,
                        &schemas,
                        turn.response_format,
                        opens_thinking,
                    );
                    idx = 1;
                }
                _ => {}
            }
        }
    }

    while idx < full_messages.len() {
        if text(&full_messages[idx], "role") == "tool" {
            let run_end = idx
                + full_messages[idx..]
                    .iter()
                    .take_while(|m| text(m, "role") == "tool")
                    .count();
            let run_len = run_end - idx;
            // Same context text as `tool_run_call_count` for a preceding `"system"` role.
            if idx == 0 && synthetic_leading_system {
                return Err(DsEncodingError::InvalidToolMessages {
                    index: 0,
                    context: "tool result follows a system message, not an assistant turn with tool_calls".to_string(),
                });
            }
            let call_count = tool_run_call_count(idx, full_messages).map_err(remap_err)?;
            if run_len > call_count {
                return Err(DsEncodingError::NoToolCalls);
            }
            // The last result of a block opens the thinking from the last user
            // turn on in thinking mode (not the user/developer rule in
            // `render_message`).
            let opens_thinking =
                at_or_after_last_user(idx, last_user_idx) && thinking_mode.is_thinking();
            match ordered_tool_run(idx, run_end, full_messages) {
                ToolRunOrder::Reordered(order) => {
                    render_tool_run(
                        prompt,
                        order.into_iter(),
                        full_messages,
                        call_count,
                        opens_thinking,
                    );
                }
                ToolRunOrder::Invalid { offset } => {
                    return Err(remap_err(DsEncodingError::InvalidToolMessages {
                        index: idx + offset,
                        context: format!(
                            "tool_call_id matches no unanswered call among the preceding assistant's first {run_len} tool_calls"
                        ),
                    }));
                }
                ToolRunOrder::Unchanged => {
                    render_tool_run(
                        prompt,
                        idx..run_end,
                        full_messages,
                        call_count,
                        opens_thinking,
                    );
                }
            }
            idx = run_end;
        } else {
            render_message(prompt, idx, full_messages, last_user_idx, thinking_mode)
                .map_err(remap_err)?;
            idx += 1;
        }
    }

    Ok(sink)
}

/// Charges user-turn overhead per message to cover chat history without role
/// scans; tool schemas, reasoning, and developer headings grow on demand.
fn base_span_capacity(messages: &[Value], add_bos: bool, prefix_reserve: usize) -> (usize, usize) {
    const USER_TURN_CONTROLS: usize = 3;
    const USER_TURN_BYTES: usize =
        USER_SP_TOKEN.len() + ASSISTANT_SP_TOKEN.len() + THINKING_END_TOKEN.len();
    let content_bytes = messages.iter().fold(0usize, |acc, m| {
        acc.saturating_add(text(m, "content").len())
            .saturating_add(USER_TURN_BYTES)
    });
    let bytes = prefix_reserve
        .saturating_add(usize::from(add_bos) * BOS_TOKEN.len())
        .saturating_add(content_bytes);
    let controls =
        usize::from(add_bos).saturating_add(messages.len().saturating_mul(USER_TURN_CONTROLS));
    (bytes, controls)
}

/// [`encode_messages`] with the renderer's own control tokens marked (see
/// `marks`), used by [`encode_messages`] and scratch-buffer tests. Request
/// strings lose any mark a client wrote into them first.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the same signature as `encode_messages`"
)]
pub(crate) fn render_messages(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<PromptScratchHold, DsEncodingError> {
    let mut scratch = PromptScratchHold::take();
    render_into(messages, None, None, thinking_mode, *params, |_| {
        scratch.buf()
    })?;
    Ok(scratch)
}

/// Test helper exercising `render_into<&mut String>` with borrowed `request_tools`.
#[cfg(test)]
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the same signature as `encode_messages`"
)]
pub(crate) fn render_messages_with_tools(
    messages: &[Value],
    request_tools: Option<&[Value]>,
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<PromptScratchHold, DsEncodingError> {
    let mut scratch = PromptScratchHold::take();
    render_into(
        messages,
        request_tools,
        None,
        thinking_mode,
        *params,
        |_| scratch.buf(),
    )?;
    Ok(scratch)
}

/// Direct-span counterpart of [`render_messages`]: emits plain prompt text,
/// control-token byte ranges, and whether the rendered final turn was an
/// assistant message, in one pass without `marks::flatten`.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the same signature as `encode_messages`"
)]
pub(crate) fn render_spans(
    messages: &[Value],
    request_tools: Option<&[Value]>,
    prepared_tools: Option<&PreparedTools>,
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
    prefix_reserve: usize,
) -> Result<(SpanPrompt, bool), DsEncodingError> {
    #[cfg(test)]
    tests::V32_SPAN_CALLS.with(|c| c.set(c.get() + 1));
    let mut last_is_assistant = false;
    let spans = render_into(
        messages,
        request_tools,
        prepared_tools,
        thinking_mode,
        *params,
        |full| {
            last_is_assistant = full.last().is_some_and(|m| text(m, "role") == "assistant");
            let (bytes, ctrls) =
                base_span_capacity(full, params.add_default_bos_token, prefix_reserve);
            SpanPrompt::with_capacity(bytes, ctrls)
        },
    )?;
    Ok((spans, last_is_assistant))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::json;

    thread_local! {
        pub(crate) static V32_SPAN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    use super::{
        super::deepseek_common::{
            kept_prompt_scratch_capacity, object_arguments_render_one_parameter_per_key_through,
            render_request_tools_schemas,
        },
        *,
    };
    use crate::chat_template::NativeToolsFormat;

    fn user(text: &str) -> Value {
        json!({ "role": "user", "content": text })
    }

    fn assistant_with_reasoning(reasoning: &str, content: &str) -> Value {
        json!({
            "role": "assistant",
            "reasoning_content": reasoning,
            "content": content,
        })
    }

    #[test]
    fn one_turn_user_chat_mode_closes_think() {
        let msgs = [user("Hello")];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();

        let expected =
            format!("{BOS_TOKEN}{USER_SP_TOKEN}Hello{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}",);
        assert_eq!(out, expected);
    }

    #[test]
    fn one_turn_user_thinking_mode_opens_think() {
        let msgs = [user("Hello")];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();

        let expected =
            format!("{BOS_TOKEN}{USER_SP_TOKEN}Hello{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}",);
        assert_eq!(out, expected);
    }

    pub(crate) fn v32_span_calls() -> usize {
        V32_SPAN_CALLS.with(std::cell::Cell::get)
    }

    fn assert_spans_match_flatten(
        label: &str,
        msgs: &[Value],
        mode: ThinkingMode,
        params: EncodeParams,
        prefix_reserve: usize,
    ) -> SpanPrompt {
        let v32_before = v32_span_calls();
        let direct_before = marks::DIRECT_SPAN_CALLS.with(std::cell::Cell::get);
        let flatten_before = marks::FLATTEN_CALLS.with(std::cell::Cell::get);
        let (spans, last_is_assistant) =
            render_spans(msgs, None, None, mode, &params, prefix_reserve).expect(label);
        assert_eq!(
            last_is_assistant,
            marks::without_marks(msgs)
                .last()
                .is_some_and(|m| text(m, "role") == "assistant"),
            "{label}: last_is_assistant mismatch"
        );
        assert_eq!(
            v32_span_calls() - v32_before,
            1,
            "{label}: V32_SPAN_CALLS must increment"
        );
        assert_eq!(
            marks::DIRECT_SPAN_CALLS.with(std::cell::Cell::get) - direct_before,
            1,
            "{label}: DIRECT_SPAN_CALLS must increment"
        );
        assert_eq!(
            marks::FLATTEN_CALLS.with(std::cell::Cell::get),
            flatten_before,
            "{label}: render_spans must not call marks::flatten"
        );

        let marked = render_messages(msgs, mode, &params).expect(label);
        let (flat_text, flat_controls) = marks::flatten(&marked).expect(label);
        assert_eq!(spans.text(), flat_text, "{label}: text mismatch");
        assert_eq!(
            spans.controls(),
            flat_controls,
            "{label}: controls mismatch"
        );
        assert_eq!(
            marks::segments_from_spans(spans.text(), spans.controls()),
            marks::segments(&marked).expect(label),
            "{label}: segments_from_spans mismatch"
        );
        assert!(
            !marks::has_marks(spans.text()),
            "{label}: literal mark leaked into flat text"
        );
        spans
    }

    #[test]
    fn render_spans_matches_flatten_across_edges_fields_and_literal_marks() {
        let default_p = EncodeParams::default();
        let no_bos = EncodeParams {
            add_default_bos_token: false,
            drop_thinking: false,
        };

        let s_empty_bos =
            assert_spans_match_flatten("empty_bos", &[], ThinkingMode::Chat, default_p, 0);
        assert_eq!(
            s_empty_bos.controls(),
            std::slice::from_ref(&(0..BOS_TOKEN.len()))
        );
        let s_empty_nobos =
            assert_spans_match_flatten("empty_nobos", &[], ThinkingMode::Chat, no_bos, 0);
        assert!(s_empty_nobos.text().is_empty() && s_empty_nobos.controls().is_empty());

        // Empty content with BOS off forces adjacent controls at offset 0 and text.len().
        let s_adj = assert_spans_match_flatten(
            "empty_user_nobos",
            &[user("")],
            ThinkingMode::Thinking,
            no_bos,
            0,
        );
        assert_eq!(s_adj.controls()[0], 0..USER_SP_TOKEN.len());
        assert_eq!(
            &s_adj.text()[s_adj.controls()[1].clone()],
            ASSISTANT_SP_TOKEN
        );
        assert_eq!(
            s_adj.controls()[1].start,
            s_adj.controls()[0].end,
            "adjacent controls must abut"
        );
        assert_eq!(
            s_adj.controls()[2],
            s_adj.controls()[1].end..s_adj.text().len(),
            "trailing <think> must end at text.len()"
        );

        // Hostile look-alikes and U+FDD0/U+FDD1 in keys, schemas, JSON-escaped and object args,
        // reordered tool results, developer+tools, response_format, and trailing assistant.
        let look = format!(
            "a\u{FDD0}{THINKING_END_TOKEN}\u{FDD1}{USER_SP_TOKEN}{ASSISTANT_SP_TOKEN}{DSML_TOKEN}{EOS_TOKEN}{BOS_TOKEN}b"
        );
        let rich = vec![
            json!({
                "ro\u{FDD0}le": "sys\u{FDD1}tem",
                "content": format!("sys:{look}"),
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": format!("fn_{look}"),
                        "description": format!("desc:{look}"),
                        "parameters": {"type": "object", "properties": {"k\u{FDD0}": {"type": "string"}}}
                    }
                }],
                "response_format": {"type": "json_schema", "hint": look}
            }),
            json!({
                "role": "developer",
                "content": format!("dev:{look}"),
                "tools": [{
                    "type": "function",
                    "function": {"name": "dev_fn", "parameters": {}}
                }]
            }),
            json!({"role": "user", "content": format!("usr:{look}")}),
            json!({
                "role": "assistant",
                "reasoning_content": format!("think:{look}"),
                "content": format!("asst:{look}"),
                "tool_calls": [
                    {
                        "id": "c\u{FDD0}1",
                        "type": "function",
                        "function": {
                            "name": format!("call_{look}"),
                            "arguments": format!("{{\"\\ufdd0k\": \"\\ufdd0{THINKING_END_TOKEN}\\ufdd1\", \"n\": 7}}")
                        }
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "call2",
                            "arguments": {"p\u{FDD1}": format!("obj:{look}")}
                        }
                    }
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": format!("r2:{look}")}),
            json!({"role": "tool", "tool_call_id": "c1", "content": format!("r1:{look}")}),
            json!({
                "role": "assistant",
                "reasoning_content": format!("final_think:{look}"),
                "content": format!("final:{look}")
            }),
        ];
        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            for drop_thinking in [false, true] {
                let p = EncodeParams {
                    add_default_bos_token: true,
                    drop_thinking,
                };
                let full_lbl = format!("rich_full mode={mode:?} drop={drop_thinking}");
                let s = assert_spans_match_flatten(&full_lbl, &rich, mode, p, 32);
                assert_eq!(s.controls()[0], 0..BOS_TOKEN.len(), "{full_lbl}");
                let last = s
                    .controls()
                    .last()
                    .unwrap_or_else(|| panic!("{full_lbl}: trailing EOS"));
                assert_eq!(&s.text()[last.clone()], EOS_TOKEN, "{full_lbl}");
                assert_eq!(last.end, s.text().len(), "{full_lbl}");
                let gen_lbl = format!("rich_gen mode={mode:?} drop={drop_thinking}");
                assert_spans_match_flatten(&gen_lbl, &rich[..6], mode, p, 16);
            }
        }
    }

    #[test]
    fn render_spans_reserves_prefix_capacity_without_realloc() {
        let msgs = [user("Hello")];
        let (mut spans, _) = render_spans(
            &msgs,
            None,
            None,
            ThinkingMode::Chat,
            &EncodeParams::default(),
            32,
        )
        .unwrap();
        let rendered_len = spans.text().len();
        let ptr_before = spans.text().as_ptr();
        let cap_before = spans.text_capacity();
        let prefix = "p".repeat(32);
        spans.push_str(&prefix);
        let ptr_after = spans.text().as_ptr();
        let cap_after = spans.text_capacity();
        let text = spans.into_text();
        assert_eq!(text.len(), rendered_len + 32);
        assert_eq!(ptr_after, ptr_before, "assistant_prefix append reallocated");
        assert_eq!(
            cap_after, cap_before,
            "assistant_prefix append grew capacity"
        );
    }

    #[test]
    fn render_spans_base_capacity_is_non_zero_and_saturates_hostile_prefix() {
        let msgs = [user("Hello")];
        let default_p = EncodeParams::default();
        let expected_len = BOS_TOKEN.len()
            + USER_SP_TOKEN.len()
            + "Hello".len()
            + ASSISTANT_SP_TOKEN.len()
            + THINKING_END_TOKEN.len();
        assert_eq!(base_span_capacity(&msgs, true, 0), (expected_len, 4));
        let (spans, _) =
            render_spans(&msgs, None, None, ThinkingMode::Chat, &default_p, 0).unwrap();
        let text = spans.into_text();
        assert_eq!(text.len(), expected_len);

        let hostile_reserve = usize::MAX - 1;
        assert_eq!(
            base_span_capacity(&msgs, true, hostile_reserve),
            (usize::MAX, 4)
        );
        let saturated = assert_spans_match_flatten(
            "hostile_prefix_reserve",
            &msgs,
            ThinkingMode::Chat,
            default_p,
            hostile_reserve,
        );
        assert_eq!(saturated.text().len(), expected_len);
    }

    #[test]
    fn render_spans_generated_lookalikes_and_literal_marks_match_flatten() {
        let mut rng = 0xD532_59A1_CAFE_BEEFu64;
        let next = |rng: &mut u64| {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            *rng
        };
        let baits = [
            "",
            "plain",
            "</think>",
            "<think>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "｜DSML｜",
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "x\u{FDD0}</think>\u{FDD1}y",
            "\u{FDD0}open",
            "close\u{FDD1}",
        ];
        let pick = |rng: &mut u64| baits[next(rng) as usize % baits.len()];
        let mut checked = 0usize;
        let v32_before = v32_span_calls();
        for case in 0..500usize {
            let mut msgs = Vec::new();
            if next(&mut rng) % 2 == 0 {
                let mut sys = serde_json::Map::new();
                sys.insert("role".into(), json!("system"));
                sys.insert(
                    "content".into(),
                    json!(format!("{}{}", pick(&mut rng), pick(&mut rng))),
                );
                if next(&mut rng) % 3 == 0 {
                    sys.insert(
                        "tools".into(),
                        json!([{"type":"function","function":{"name": format!("t_{}", pick(&mut rng)), "parameters": {"p": pick(&mut rng)}}}]),
                    );
                }
                msgs.push(Value::Object(sys));
            }
            if next(&mut rng) % 3 == 0 {
                msgs.push(json!({"role": "developer", "content": format!("d:{}", pick(&mut rng))}));
            }
            let turns = 1 + (next(&mut rng) as usize % 3);
            for t in 0..turns {
                msgs.push(json!({"role": "user", "content": format!("u{t}:{}{}", pick(&mut rng), pick(&mut rng))}));
                if next(&mut rng) % 2 == 0 {
                    let mut a = serde_json::Map::new();
                    a.insert("role".into(), json!("assistant"));
                    a.insert(
                        "reasoning_content".into(),
                        json!(format!("r:{}{}", pick(&mut rng), pick(&mut rng))),
                    );
                    a.insert(
                        "content".into(),
                        json!(format!("a:{}{}", pick(&mut rng), pick(&mut rng))),
                    );
                    let with_tc = next(&mut rng) % 3 == 0;
                    if with_tc {
                        let arg_val = pick(&mut rng);
                        let args = if next(&mut rng) % 2 == 0 {
                            json!(format!(
                                "{{\"k\": \"\\ufdd0{}\"}}",
                                arg_val.replace(['"', '\\'], "")
                            ))
                        } else {
                            json!({"k": arg_val, "n": case})
                        };
                        a.insert(
                            "tool_calls".into(),
                            json!([{"id": "c1", "type": "function", "function": {"name": format!("f_{}", pick(&mut rng)), "arguments": args}}]),
                        );
                    }
                    msgs.push(Value::Object(a));
                    if with_tc && next(&mut rng) % 2 == 0 {
                        msgs.push(json!({"role": "tool", "tool_call_id": "c1", "content": format!("tr:{}", pick(&mut rng))}));
                    }
                }
            }
            let mode = if case % 2 == 0 {
                ThinkingMode::Thinking
            } else {
                ThinkingMode::Chat
            };
            let params = EncodeParams {
                add_default_bos_token: case % 3 != 0,
                drop_thinking: case % 4 != 0,
            };
            let lbl = format!(
                "gen case={case} mode={mode:?} bos={} drop={}",
                params.add_default_bos_token, params.drop_thinking
            );
            assert_spans_match_flatten(&lbl, &msgs, mode, params, (case % 5) * 16);
            checked += 1;
        }
        assert_eq!(checked, 500);
        assert_eq!(v32_span_calls() - v32_before, 500);
    }

    #[test]
    fn request_tools_render_matches_injected_across_all_system_and_mark_shapes() {
        let tool = json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find records",
                "parameters": { "type": "object", "properties": { "q": { "type": "string" } } }
            }
        });
        let weather_tool = json!({
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Read forecast",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        });
        let marked_tool = json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "a\u{FDD0}b\u{FDD1}c",
                "parameters": { "type": "object" }
            }
        });
        let other_tool = json!({
            "type": "function",
            "function": { "name": "embedded", "description": "Old", "parameters": {} }
        });
        let spoof_tool = json!({
            "type": "function",
            "function": { "name": "spoof", "description": "Spoofed", "parameters": {} }
        });
        let lookalike_tool = json!({
            "type": "function",
            "function": {
                "name": "f_</think>",
                "description": "<｜User｜>\u{FDD0}</think>\u{FDD1}｜DSML｜",
                "parameters": { "type": "object", "properties": { "<｜Assistant｜>": { "type": "string" } } }
            }
        });
        let no_fn_tool = json!({ "type": "other" });

        let injected_render = |msgs: &[Value],
                               tools: Option<&[Value]>,
                               mode: ThinkingMode,
                               params: &EncodeParams|
         -> Result<String, DsEncodingError> {
            let tools = tools.filter(|t| !t.is_empty());
            let mut owned = msgs.to_vec();
            let prepended = if let Some(tools) = tools {
                let first_sys = owned
                    .first()
                    .and_then(|m| m.get("role"))
                    .and_then(Value::as_str)
                    == Some("system");
                if !first_sys {
                    owned.insert(0, json!({ "role": "system", "content": "" }));
                }
                if let Some(obj) = owned[0].as_object_mut() {
                    obj.insert("tools".into(), Value::Array(tools.to_vec()));
                }
                usize::from(!first_sys)
            } else {
                0
            };
            render_messages(&owned, mode, params)
                .map(|m| m.to_string())
                .map_err(|mut e| {
                    if prepended > 0 {
                        if let DsEncodingError::InvalidToolMessages { index, .. } = &mut e {
                            *index = index.saturating_sub(prepended);
                        }
                    }
                    e
                })
        };

        let cases = [
            ("none_tools", vec![user("hi")], None),
            ("empty_tools", vec![user("hi")], Some(vec![])),
            (
                "first_system",
                vec![
                    json!({"role": "system", "content": "Be brief."}),
                    user("hi"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "first_system_two_tools",
                vec![
                    json!({"role": "system", "content": "Be brief."}),
                    user("hi"),
                ],
                Some(vec![tool.clone(), weather_tool]),
            ),
            (
                "first_system_overrides_embedded_tools",
                vec![
                    json!({"role": "system", "content": "Sys.", "tools": [other_tool.clone()]}),
                    user("hi"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "first_system_overridden_by_non_function_tool",
                vec![
                    json!({"role": "system", "content": "Sys.", "tools": [other_tool.clone()]}),
                    user("hi"),
                ],
                Some(vec![no_fn_tool.clone()]),
            ),
            ("no_system", vec![user("hi")], Some(vec![tool.clone()])),
            (
                "non_first_system",
                vec![
                    user("first"),
                    json!({"role": "system", "content": "Mid.", "tools": [other_tool.clone()]}),
                    user("second"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "multiple_systems",
                vec![
                    json!({"role": "system", "content": "S0."}),
                    user("u1"),
                    json!({"role": "system", "content": "S2.", "tools": [other_tool]}),
                    user("u2"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "system_parts_null_empty",
                vec![
                    json!({"role": "system", "content": [{"type": "text", "text": "p"}]}),
                    json!({"role": "system", "content": null}),
                    json!({"role": "system", "content": ""}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "response_format_truthy_with_tools",
                vec![
                    json!({"role": "system", "content": "Sys.", "response_format": {"type": "json_object"}}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "response_format_falsy_with_tools",
                vec![
                    json!({"role": "system", "content": "Sys.", "response_format": {}}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "marked_tool_description",
                vec![json!({"role": "system", "content": "Sys."}), user("u")],
                Some(vec![marked_tool]),
            ),
            (
                "marked_system_role",
                vec![
                    json!({"role": "\u{FDD0}system", "content": "Sys."}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "colliding_marked_role_user",
                vec![
                    json!({"role": "system", "ro\u{FDD0}le": "user", "content": "hi"}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "colliding_marked_role_developer",
                vec![
                    json!({"role": "system", "ro\u{FDD0}le": "developer", "content": "dev"}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "colliding_marked_role_developer_is_last_user",
                vec![json!({"role": "system", "ro\u{FDD0}le": "developer", "content": "dev"})],
                Some(vec![tool.clone()]),
            ),
            (
                "colliding_marked_role_developer_overridden_by_non_function_tool",
                vec![
                    json!({"role": "system", "ro\u{FDD0}le": "developer", "content": "dev", "tools": [other_tool.clone()]}),
                    user("u"),
                ],
                Some(vec![no_fn_tool.clone()]),
            ),
            (
                "trailing_assistant_plain",
                vec![
                    json!({"role": "system", "content": "Sys."}),
                    user("u"),
                    json!({"role": "assistant", "reasoning_content": "th", "content": "done"}),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "trailing_assistant_marked_role",
                vec![
                    user("u"),
                    json!({"role": "\u{FDD0}assistant", "reasoning_content": "th", "content": "done"}),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "plain_leading_developer",
                vec![
                    json!({"role": "developer", "content": "Dev rules."}),
                    user("u"),
                ],
                Some(vec![tool.clone()]),
            ),
            (
                "empty_messages_with_tools",
                vec![],
                Some(vec![tool.clone()]),
            ),
            (
                "empty_tools_preserves_embedded",
                vec![
                    json!({"role": "system", "content": "Sys.", "tools": [other_tool.clone()]}),
                    user("u"),
                ],
                Some(vec![]),
            ),
            (
                "response_format_no_tools_none",
                vec![
                    json!({"role": "system", "content": "Sys.", "response_format": {"type": "json_object"}}),
                    user("u"),
                ],
                None,
            ),
            (
                "response_format_no_tools_empty",
                vec![
                    json!({"role": "system", "content": "Sys.", "response_format": {"type": "json_object"}}),
                    user("u"),
                ],
                Some(vec![]),
            ),
            (
                "tool_schema_control_lookalikes",
                vec![user("u")],
                Some(vec![lookalike_tool]),
            ),
        ];

        for (label, msgs, tools) in &cases {
            for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
                let p = EncodeParams {
                    add_default_bos_token: true,
                    drop_thinking: true,
                };
                let ref_p = EncodeParams {
                    add_default_bos_token: true,
                    drop_thinking: tools.as_deref().is_none_or(<[Value]>::is_empty),
                };
                let want = injected_render(msgs, tools.as_deref(), mode, &ref_p)
                    .unwrap_or_else(|e| panic!("{label} mode={mode:?} injected failed: {e}"));
                let got_marked = render_messages_with_tools(msgs, tools.as_deref(), mode, &p)
                    .unwrap_or_else(|e| {
                        panic!("{label} mode={mode:?} marked borrowed failed: {e}")
                    });
                assert_eq!(&*got_marked, want.as_str(), "marked {label} mode={mode:?}");

                let v32_before = v32_span_calls();
                let direct_before = marks::DIRECT_SPAN_CALLS.with(std::cell::Cell::get);
                let flatten_before = marks::FLATTEN_CALLS.with(std::cell::Cell::get);
                let (spans, last_is_assistant) =
                    render_spans(msgs, tools.as_deref(), None, mode, &p, 0).unwrap_or_else(|e| {
                        panic!("{label} mode={mode:?} spans borrowed failed: {e}")
                    });
                assert_eq!(
                    v32_span_calls() - v32_before,
                    1,
                    "{label} mode={mode:?}: v32_span_calls"
                );
                assert_eq!(
                    marks::DIRECT_SPAN_CALLS.with(std::cell::Cell::get) - direct_before,
                    1,
                    "{label} mode={mode:?}: direct_span_calls"
                );
                assert_eq!(
                    marks::FLATTEN_CALLS.with(std::cell::Cell::get),
                    flatten_before,
                    "{label} mode={mode:?}: render_spans must not call marks::flatten"
                );
                assert_eq!(
                    last_is_assistant,
                    marks::without_marks(msgs)
                        .last()
                        .is_some_and(|m| text(m, "role") == "assistant"),
                    "{label} mode={mode:?}: last_is_assistant"
                );
                let (want_text, want_controls) = marks::flatten(&want)
                    .unwrap_or_else(|e| panic!("{label} mode={mode:?} flatten want: {e}"));
                assert_eq!(spans.text(), want_text, "spans text {label} mode={mode:?}");
                assert_eq!(
                    spans.controls(),
                    want_controls,
                    "spans controls {label} mode={mode:?}"
                );
                assert!(
                    !marks::has_marks(spans.text()),
                    "{label} mode={mode:?}: residual mark in spans.text"
                );

                if *label == "first_system" {
                    assert_eq!(
                        spans.text().matches("## Tools\n").count(),
                        1,
                        "{label} mode={mode:?}: expected single tools block"
                    );
                }
                if *label == "first_system_two_tools" {
                    assert!(
                        spans.text().contains("\"name\": \"lookup\"")
                            && spans.text().contains("\"description\": \"Find records\"")
                            && spans.text().contains("\"name\": \"weather\"")
                            && spans.text().contains("\"description\": \"Read forecast\""),
                        "{label} mode={mode:?}: missing tool fields"
                    );
                }
                if *label == "no_system" || *label == "non_first_system" {
                    let tools_pos = spans
                        .text()
                        .find("## Tools\n")
                        .unwrap_or_else(|| panic!("{label} mode={mode:?}: tools block"));
                    let user_pos = spans
                        .text()
                        .find(USER_SP_TOKEN)
                        .unwrap_or_else(|| panic!("{label} mode={mode:?}: user turn"));
                    assert!(
                        tools_pos < user_pos,
                        "{label} mode={mode:?}: tools must precede first user turn"
                    );
                }
                if *label == "response_format_truthy_with_tools" {
                    let tools_pos = spans
                        .text()
                        .find("## Tools\n")
                        .unwrap_or_else(|| panic!("{label} mode={mode:?}: tools block"));
                    let rf_pos = spans
                        .text()
                        .find("## Response Format:")
                        .unwrap_or_else(|| panic!("{label} mode={mode:?}: response format block"));
                    assert!(
                        tools_pos < rf_pos,
                        "{label} mode={mode:?}: tools must precede response format"
                    );
                }
                if *label == "marked_tool_description" {
                    assert!(
                        spans.text().contains("abc"),
                        "{label} mode={mode:?}: expected stripped description"
                    );
                }
                if *label == "tool_schema_control_lookalikes" {
                    let s_start = spans
                        .text()
                        .find("<functions>\n")
                        .unwrap_or_else(|| panic!("{label} mode={mode:?}: functions open"))
                        + "<functions>\n".len();
                    let s_end = spans
                        .text()
                        .find("\n</functions>\n")
                        .unwrap_or_else(|| panic!("{label} mode={mode:?}: functions close"));
                    assert!(
                        spans
                            .controls()
                            .iter()
                            .all(|r| r.end <= s_start || r.start >= s_end),
                        "{label} mode={mode:?}: control span inside tool schema: {:?}",
                        spans.controls()
                    );
                }
            }
        }

        // `render_into` itself disables `drop_thinking` when `request_tools` is `Some`.
        let keep_msgs = vec![
            json!({"role": "developer", "content": "Keep dev."}),
            user("u1"),
            json!({"role": "assistant", "reasoning_content": "earlier", "content": "a1"}),
            user("u2"),
            json!({"role": "assistant", "reasoning_content": "final-thought", "content": "a2"}),
        ];
        let (keep_spans, _) = render_spans(
            &keep_msgs,
            Some(std::slice::from_ref(&tool)),
            None,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
            0,
        )
        .expect("keep earlier developer turn with tools");
        assert!(keep_spans.text().contains("Keep dev."));
        assert!(!keep_spans.text().contains("earlier"));
        assert!(
            keep_spans.text().contains("final-thought"),
            "final assistant reasoning after last user turn renders regardless of drop_thinking"
        );

        // An invalid colliding leading turn omits server-injected tools from the error dump.
        let diff_a_msgs = vec![
            json!({"role": "system", "ro\u{FDD0}le": "developer", "content": ""}),
            user("u"),
        ];
        let Err(DsEncodingError::InvalidMessage { msg, .. }) = render_spans(
            &diff_a_msgs,
            Some(std::slice::from_ref(&tool)),
            None,
            ThinkingMode::Chat,
            &EncodeParams::default(),
            0,
        ) else {
            panic!("expected InvalidMessage on empty colliding developer turn");
        };
        assert!(
            !msg.contains("\"tools\""),
            "error dump must not include server-injected tools: {msg}"
        );

        // `request_tools` overrides a colliding marked `"to\u{FDD0}ols"` key.
        let diff_b_msgs = vec![
            json!({
                "role": "system",
                "tools": [other_tool],
                "to\u{FDD0}ols": [spoof_tool],
                "content": "Sys."
            }),
            user("u"),
        ];
        let (diff_b_spans, _) = render_spans(
            &diff_b_msgs,
            Some(std::slice::from_ref(&tool)),
            None,
            ThinkingMode::Chat,
            &EncodeParams::default(),
            0,
        )
        .expect("colliding marked tools key");
        assert!(diff_b_spans.text().contains("\"name\": \"lookup\""));
        assert!(!diff_b_spans.text().contains("\"name\": \"spoof\""));
        assert!(!diff_b_spans.text().contains("\"name\": \"embedded\""));

        let lead_tool = vec![json!({"role": "tool", "content": "orphan"})];
        let p = EncodeParams {
            add_default_bos_token: true,
            drop_thinking: false,
        };
        for (kind, t) in [("fn_tool", &tool), ("non_fn_tool", &no_fn_tool)] {
            let Err(want_err) = injected_render(
                &lead_tool,
                Some(std::slice::from_ref(t)),
                ThinkingMode::Chat,
                &p,
            ) else {
                panic!("{kind}: expected leading tool error from injected_render");
            };
            let Err(got_marked_err) = render_messages_with_tools(
                &lead_tool,
                Some(std::slice::from_ref(t)),
                ThinkingMode::Chat,
                &p,
            ) else {
                panic!("{kind}: expected leading tool error from render_messages_with_tools");
            };
            let Err(got_spans_err) = render_spans(
                &lead_tool,
                Some(std::slice::from_ref(t)),
                None,
                ThinkingMode::Chat,
                &p,
                0,
            ) else {
                panic!("{kind}: expected leading tool error from render_spans");
            };
            assert_eq!(got_marked_err.to_string(), want_err.to_string(), "{kind}");
            assert_eq!(got_spans_err.to_string(), want_err.to_string(), "{kind}");
            assert!(
                matches!(
                    got_spans_err,
                    DsEncodingError::InvalidToolMessages { index: 0, .. }
                ),
                "{kind}: got {got_spans_err:?}"
            );
        }
    }

    #[test]
    fn native_tools_text_charges_tojson_budget_enforces_boundary_and_handles_empty() {
        let empty_prep = PreparedTools::new(vec![]);
        let empty_out = empty_prep
            .native_tools_text(&[], NativeToolsFormat::DeepseekSchemas)
            .unwrap();
        assert!(matches!(empty_out, Cow::Borrowed("")));
        assert_eq!(empty_prep.native_builds(), 0);
        assert!(!empty_prep.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));

        let make_tools = |count: usize| -> Vec<Value> {
            (0..count)
                .map(|i| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": format!("tool_{i}"),
                            "description": format!("Tool {i} executes indexed operations."),
                            "parameters": {
                                "type": "object",
                                "properties": {"q": {"type": "string"}},
                                "required": ["q"]
                            }
                        }
                    })
                })
                .collect()
        };

        for count in [4usize, 64] {
            let tools = make_tools(count);
            let want = render_request_tools_schemas(&tools);
            let prep = PreparedTools::new(tools);
            let first = prep
                .native_tools_text(prep.tools(), NativeToolsFormat::DeepseekSchemas)
                .unwrap();
            assert!(matches!(first, Cow::Borrowed(_)), "count={count}");
            assert_eq!(&*first, want, "count={count}");
            assert!(prep.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
            assert_eq!(prep.native_builds(), 1, "count={count}");
            assert_eq!(prep.budget_used(), want.len(), "count={count}");
            let weight_texts =
                prep.compact_json_len_for_test() * PreparedTools::KEPT_TOJSON_TEXTS_PER_TOOL;
            assert!(
                prep.budget_used() <= weight_texts,
                "count={count}: kept {} B exceeded gateway texts weight {weight_texts} B",
                prep.budget_used()
            );
            let first_ptr = first.as_ptr();
            let second = prep
                .native_tools_text(prep.tools(), NativeToolsFormat::DeepseekSchemas)
                .unwrap();
            assert_eq!(second.as_ptr(), first_ptr, "count={count}");
            assert_eq!(prep.native_builds(), 1, "count={count}");
        }

        // Exact budget boundary: fits at cap vs. 1 byte over remaining budget.
        let boundary_tools = make_tools(2);
        let want_boundary = render_request_tools_schemas(&boundary_tools);
        let prep_at_cap = PreparedTools::new(boundary_tools.clone());
        let cap = prep_at_cap.budget_cap_for_native();
        assert!(cap > want_boundary.len());
        assert!(prep_at_cap.precharge_budget_for_test(cap - want_boundary.len()));
        let got_at = prep_at_cap
            .native_tools_text(prep_at_cap.tools(), NativeToolsFormat::DeepseekSchemas)
            .unwrap();
        assert!(matches!(got_at, Cow::Borrowed(_)));
        assert_eq!(&*got_at, want_boundary);
        assert!(prep_at_cap.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert_eq!(prep_at_cap.budget_used(), cap);

        let prep_over = PreparedTools::new(boundary_tools.clone());
        let pre_over = cap - want_boundary.len() + 1;
        assert!(prep_over.precharge_budget_for_test(pre_over));
        let got_over_first = prep_over
            .native_tools_text(prep_over.tools(), NativeToolsFormat::DeepseekSchemas)
            .unwrap();
        assert!(matches!(got_over_first, Cow::Owned(_)));
        assert_eq!(&*got_over_first, want_boundary);
        assert!(!prep_over.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert_eq!(prep_over.budget_used(), pre_over);
        let got_over_second = prep_over
            .native_tools_text(prep_over.tools(), NativeToolsFormat::DeepseekSchemas)
            .unwrap();
        assert!(matches!(got_over_second, Cow::Owned(_)));
        assert_eq!(&*got_over_second, want_boundary);

        let msgs = [user("hi")];
        let ep = EncodeParams::default();
        let (want_sp, _) = render_spans(
            &msgs,
            Some(&boundary_tools),
            None,
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        let prep_over_render = PreparedTools::new(boundary_tools);
        assert!(prep_over_render.precharge_budget_for_test(pre_over));
        let builds_before = prep_over_render.native_builds();
        assert_eq!(builds_before, 0);
        for pass in ["cold", "warm"] {
            let (got_sp, _) = render_spans(
                &msgs,
                Some(prep_over_render.tools()),
                Some(&prep_over_render),
                ThinkingMode::Chat,
                &ep,
                0,
            )
            .unwrap();
            assert_eq!(got_sp.text(), want_sp.text(), "over-budget render {pass}");
            assert_eq!(
                prep_over_render.native_builds(),
                builds_before + 1,
                "over-budget render build count {pass}"
            );
            assert!(!prep_over_render.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
            assert_eq!(prep_over_render.budget_used(), pre_over);
        }

        // Per-slot 128 KiB limit checked before TojsonBudget: exact limit kept,
        // one byte over and 200 KiB single-tool rejected with 0 B budget charged.
        use crate::chat_template::MAX_NATIVE_TOOLS_TEXT_BYTES;
        let sized_tool = |desc_len: usize| -> Vec<Value> {
            vec![json!({
                "type": "function",
                "function": {
                    "name": "sized",
                    "description": "z".repeat(desc_len),
                    "parameters": {"type": "object"}
                }
            })]
        };
        let overhead = render_request_tools_schemas(&sized_tool(0)).len();
        let at_slot_tools = sized_tool(MAX_NATIVE_TOOLS_TEXT_BYTES - overhead);
        let at_slot_want = render_request_tools_schemas(&at_slot_tools);
        assert_eq!(at_slot_want.len(), MAX_NATIVE_TOOLS_TEXT_BYTES);
        let prep_at_slot = PreparedTools::new(at_slot_tools);
        let got_at_slot = prep_at_slot
            .native_tools_text(prep_at_slot.tools(), NativeToolsFormat::DeepseekSchemas)
            .unwrap();
        assert!(matches!(got_at_slot, Cow::Borrowed(_)));
        assert_eq!(&*got_at_slot, at_slot_want);
        assert!(prep_at_slot.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert_eq!(prep_at_slot.budget_used(), MAX_NATIVE_TOOLS_TEXT_BYTES);

        for (label, extra) in [
            ("one_over_slot", MAX_NATIVE_TOOLS_TEXT_BYTES - overhead + 1),
            ("200kib_tool", 200 * 1024),
        ] {
            let big_tools = sized_tool(extra);
            let big_want = render_request_tools_schemas(&big_tools);
            assert!(big_want.len() > MAX_NATIVE_TOOLS_TEXT_BYTES, "{label}");
            let prep_big = PreparedTools::new(big_tools);
            let got_cold = prep_big
                .native_tools_text(prep_big.tools(), NativeToolsFormat::DeepseekSchemas)
                .unwrap();
            assert!(matches!(got_cold, Cow::Owned(_)), "{label} cold");
            assert_eq!(&*got_cold, big_want, "{label} cold text");
            assert!(
                !prep_big.has_native_tools_text(NativeToolsFormat::DeepseekSchemas),
                "{label} must not retain oversized schema"
            );
            assert_eq!(
                prep_big.budget_used(),
                0,
                "{label} must check slot limit before charging TojsonBudget"
            );
            let got_warm = prep_big
                .native_tools_text(prep_big.tools(), NativeToolsFormat::DeepseekSchemas)
                .unwrap();
            assert!(matches!(got_warm, Cow::Owned(_)), "{label} warm");
            assert_eq!(&*got_warm, big_want, "{label} warm text");
            assert_eq!(prep_big.budget_used(), 0, "{label} warm budget_used");
        }
    }

    #[test]
    fn prepared_tools_cache_matches_uncached_strips_marks_guards_slices_and_ignores_embedded() {
        let mk_fn = |name: &str, desc: &str| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"]
                    }
                }
            })
        };
        let marked_tool = mk_fn(
            "m\u{FDD0}ar\u{FDD1}ked",
            "desc <\u{ff5c}User\u{ff5c}> \u{FDD0}hi\u{FDD1} \u{4e2d}\u{6587}",
        );
        let tool_lists: [(&str, Vec<Value>); 5] = [
            ("empty", vec![]),
            ("non_fn", vec![json!({"type": "code_interpreter"})]),
            ("one", vec![mk_fn("alpha", "First tool")]),
            (
                "four",
                (0..4)
                    .map(|i| mk_fn(&format!("t_{i}"), &format!("Tool {i}")))
                    .collect(),
            ),
            ("marked", vec![marked_tool]),
        ];
        let msgs_table: [(&str, Vec<Value>); 4] = [
            ("user_only", vec![user("hi")]),
            (
                "system_rf",
                vec![
                    json!({
                        "role": "system",
                        "content": "Be brief.",
                        "response_format": {"type": "json_object"}
                    }),
                    user("hi"),
                ],
            ),
            (
                "colliding_dev",
                vec![
                    json!({
                        "role": "system",
                        "ro\u{FDD0}le": "developer",
                        "content": "Dev body.",
                        "response_format": {"type": "json_object"}
                    }),
                    user("hi"),
                ],
            ),
            (
                "multi_turn",
                vec![
                    json!({"role": "system", "content": "Sys."}),
                    user("q1"),
                    json!({"role": "assistant", "content": "a1"}),
                    user("q2"),
                ],
            ),
        ];
        let ep = EncodeParams {
            add_default_bos_token: true,
            drop_thinking: false,
        };
        for (tlabel, list) in &tool_lists {
            for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
                for (mlabel, msgs) in &msgs_table {
                    let prep = PreparedTools::new(list.clone());
                    assert!(
                        !prep.has_native_tools_text(NativeToolsFormat::DeepseekSchemas),
                        "fresh prep must start cold {tlabel}/{mlabel}/{mode:?}"
                    );
                    let (want, want_a) =
                        render_spans(msgs, Some(list), None, mode, &ep, 0).unwrap();
                    let (cold, cold_a) =
                        render_spans(msgs, Some(prep.tools()), Some(&prep), mode, &ep, 0).unwrap();
                    assert_eq!(
                        prep.has_native_tools_text(NativeToolsFormat::DeepseekSchemas),
                        !list.is_empty(),
                        "slot fill after cold {tlabel}/{mlabel}/{mode:?}"
                    );
                    let (warm, warm_a) =
                        render_spans(msgs, Some(prep.tools()), Some(&prep), mode, &ep, 0).unwrap();
                    assert_eq!(
                        prep.native_builds(),
                        usize::from(!list.is_empty()),
                        "warm must not rebuild {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert_eq!(
                        cold.text(),
                        want.text(),
                        "cold text {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert_eq!(
                        cold.controls(),
                        want.controls(),
                        "cold controls {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert_eq!(
                        cold_a, want_a,
                        "cold last_is_assistant {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert_eq!(
                        warm.text(),
                        want.text(),
                        "warm text {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert_eq!(
                        warm.controls(),
                        want.controls(),
                        "warm controls {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert_eq!(
                        warm_a, want_a,
                        "warm last_is_assistant {tlabel}/{mlabel}/{mode:?}"
                    );
                    assert!(
                        !marks::has_marks(warm.text()),
                        "marks leaked into cached text {tlabel}/{mlabel}/{mode:?}"
                    );
                    if *mlabel == "colliding_dev" && *tlabel == "one" {
                        let fn_pos = warm
                            .text()
                            .find("\"name\": \"alpha\"")
                            .expect("developer tool schema");
                        let rf_pos = warm
                            .text()
                            .find("## Response Format:")
                            .expect("developer response format");
                        let body_pos = warm
                            .text()
                            .find("# The user's message is: Dev body.")
                            .expect("developer heading");
                        assert!(
                            fn_pos < rf_pos && rf_pos < body_pos,
                            "developer tool/response_format/heading order {tlabel}/{mlabel}/{mode:?}"
                        );
                    }
                }
            }
            // Cross-context reuse: one PreparedTools warmed in Chat reused across modes and shapes.
            let shared_prep = PreparedTools::new(list.clone());
            for (mode, (mlabel, msgs)) in [
                (ThinkingMode::Chat, &msgs_table[0]),
                (ThinkingMode::Thinking, &msgs_table[1]),
                (ThinkingMode::Thinking, &msgs_table[2]),
                (ThinkingMode::Chat, &msgs_table[3]),
            ] {
                let (want, _) = render_spans(msgs, Some(list), None, mode, &ep, 0).unwrap();
                let (got, _) = render_spans(
                    msgs,
                    Some(shared_prep.tools()),
                    Some(&shared_prep),
                    mode,
                    &ep,
                    0,
                )
                .unwrap();
                assert_eq!(
                    got.text(),
                    want.text(),
                    "cross-context reuse {tlabel}/{mlabel}/{mode:?}"
                );
            }
            assert_eq!(
                shared_prep.native_builds(),
                usize::from(!list.is_empty()),
                "cross-context reuse built more than once for {tlabel}"
            );
            if *tlabel == "marked" {
                let (sp, _) = render_spans(
                    &[user("hi")],
                    Some(shared_prep.tools()),
                    Some(&shared_prep),
                    ThinkingMode::Chat,
                    &ep,
                    0,
                )
                .unwrap();
                let functions_start = sp.text().find("<functions>\n").expect("functions block");
                let block = &sp.text()[functions_start..];
                assert!(block.contains("\"name\": \"marked\""));
                assert!(block.contains("desc <\u{ff5c}User\u{ff5c}> hi \u{4e2d}\u{6587}"));
                assert!(!block.contains(marks::START));
                assert!(!block.contains(marks::END));
            }
        }

        // Prefix sub-slice shares as_ptr() with prep_four.tools() and differs only in len().
        let four_tools = &tool_lists[3].1;
        let prep_four = PreparedTools::new(four_tools.clone());
        let (want_prefix, _) = render_spans(
            &[user("hi")],
            Some(&four_tools[..1]),
            None,
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        let (cold_prefix, _) = render_spans(
            &[user("hi")],
            Some(&prep_four.tools()[..1]),
            Some(&prep_four),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert_eq!(
            cold_prefix.text(),
            want_prefix.text(),
            "cold prefix sub-slice"
        );
        assert!(!prep_four.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        let _ = render_spans(
            &[user("warm")],
            Some(prep_four.tools()),
            Some(&prep_four),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert!(prep_four.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        let (warm_prefix, _) = render_spans(
            &[user("hi")],
            Some(&prep_four.tools()[..1]),
            Some(&prep_four),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert_eq!(
            warm_prefix.text(),
            want_prefix.text(),
            "warm prefix sub-slice"
        );
        assert!(!warm_prefix.text().contains("\"name\": \"t_1\""));

        let prep_a = PreparedTools::new(vec![mk_fn("tool_a", "A")]);
        let tools_b = vec![mk_fn("tool_b", "B")];
        let _ = render_spans(
            &[user("warm")],
            Some(prep_a.tools()),
            Some(&prep_a),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert!(prep_a.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        let (guarded_warm, _) = render_spans(
            &[user("hi")],
            Some(&tools_b),
            Some(&prep_a),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert!(guarded_warm.text().contains("\"name\": \"tool_b\""));
        assert!(!guarded_warm.text().contains("\"name\": \"tool_a\""));

        let prep_cold = PreparedTools::new(vec![mk_fn("tool_a", "A")]);
        let (guarded_cold, _) = render_spans(
            &[user("hi")],
            Some(&tools_b),
            Some(&prep_cold),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert!(guarded_cold.text().contains("\"name\": \"tool_b\""));
        assert!(!prep_cold.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));

        let embedded_msgs = [
            json!({"role": "system", "content": "Sys.", "tools": [mk_fn("embedded_fn", "Emb")]}),
            user("hi"),
        ];
        for req_slice in [None, Some([].as_slice())] {
            let prep_req = PreparedTools::new(vec![mk_fn("req_only", "Req")]);
            let (sp, _) = render_spans(
                &embedded_msgs,
                req_slice,
                Some(&prep_req),
                ThinkingMode::Chat,
                &ep,
                0,
            )
            .unwrap();
            assert!(
                sp.text().contains("\"name\": \"embedded_fn\""),
                "embedded tool missing for req_slice={req_slice:?}"
            );
            assert!(
                !sp.text().contains("\"name\": \"req_only\""),
                "request tool leaked for req_slice={req_slice:?}"
            );
            assert!(
                !prep_req.has_native_tools_text(NativeToolsFormat::DeepseekSchemas),
                "cache filled for req_slice={req_slice:?}"
            );
        }

        let prep_ov = PreparedTools::new(vec![mk_fn("override_fn", "Ov")]);
        let (want_ov, _) = render_spans(
            &embedded_msgs,
            Some(prep_ov.tools()),
            None,
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        let (got_ov, _) = render_spans(
            &embedded_msgs,
            Some(prep_ov.tools()),
            Some(&prep_ov),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert_eq!(got_ov.text(), want_ov.text());
        assert!(got_ov.text().contains("\"name\": \"override_fn\""));
        assert!(!got_ov.text().contains("\"name\": \"embedded_fn\""));

        let diff_a_msgs = [
            json!({"role": "system", "ro\u{FDD0}le": "developer", "content": ""}),
            user("u"),
        ];
        let prep_empty_dev = PreparedTools::new(vec![mk_fn("empty_dev_fn", "Ed")]);
        let Err(want_err) = render_spans(
            &diff_a_msgs,
            Some(prep_empty_dev.tools()),
            None,
            ThinkingMode::Chat,
            &ep,
            0,
        ) else {
            panic!("expected uncached InvalidMessage on empty colliding developer turn");
        };
        let Err(got_err) = render_spans(
            &diff_a_msgs,
            Some(prep_empty_dev.tools()),
            Some(&prep_empty_dev),
            ThinkingMode::Chat,
            &ep,
            0,
        ) else {
            panic!("expected InvalidMessage on empty colliding developer turn with prepared_tools");
        };
        assert_eq!(got_err.to_string(), want_err.to_string());
        assert_eq!(
            prep_empty_dev.native_builds(),
            0,
            "empty developer turn must reject before serializing request tools"
        );
        assert!(!prep_empty_dev.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        let DsEncodingError::InvalidMessage { msg, .. } = got_err else {
            panic!("expected InvalidMessage, got {got_err:?}");
        };
        assert!(!msg.contains("\"tools\""));

        let empty_dev_embedded = [
            json!({"role": "developer", "content": "", "tools": [mk_fn("emb_dev", "E")]}),
            user("u"),
        ];
        assert!(matches!(
            render_spans(&empty_dev_embedded, None, None, ThinkingMode::Chat, &ep, 0),
            Err(DsEncodingError::InvalidMessage { .. })
        ));

        let diff_b_msgs = [
            json!({
                "role": "system",
                "tools": [mk_fn("embedded_fn", "E")],
                "to\u{FDD0}ols": [mk_fn("spoof_fn", "S")],
                "content": "Sys."
            }),
            user("u"),
        ];
        let (want_b, _) = render_spans(
            &diff_b_msgs,
            Some(prep_ov.tools()),
            None,
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        let (got_b, _) = render_spans(
            &diff_b_msgs,
            Some(prep_ov.tools()),
            Some(&prep_ov),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert_eq!(got_b.text(), want_b.text());
        assert!(got_b.text().contains("\"name\": \"override_fn\""));
        assert!(!got_b.text().contains("\"name\": \"spoof_fn\""));
        assert!(!got_b.text().contains("\"name\": \"embedded_fn\""));

        let first_text = {
            let p1 = PreparedTools::new(vec![mk_fn("seq_first", "1")]);
            let (s1, _) = render_spans(
                &[user("hi")],
                Some(p1.tools()),
                Some(&p1),
                ThinkingMode::Chat,
                &ep,
                0,
            )
            .unwrap();
            s1.into_text()
        };
        let p2 = PreparedTools::new(vec![mk_fn("seq_second", "2")]);
        let (s2, _) = render_spans(
            &[user("hi")],
            Some(p2.tools()),
            Some(&p2),
            ThinkingMode::Chat,
            &ep,
            0,
        )
        .unwrap();
        assert!(first_text.contains("\"name\": \"seq_first\""));
        assert!(s2.text().contains("\"name\": \"seq_second\""));
        assert!(!s2.text().contains("\"name\": \"seq_first\""));
    }

    #[test]
    fn prepared_tools_cache_concurrent_64_threads_builds_once_with_one_text() {
        use std::sync::{Arc, Barrier};

        let tools: Vec<Value> = (0..4)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("race_{i}"),
                        "description": format!("Concurrent tool {i}"),
                        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}
                    }
                })
            })
            .collect();
        let want_schemas = render_request_tools_schemas(&tools);

        let prep_direct = Arc::new(PreparedTools::new(tools.clone()));
        let barrier = Arc::new(Barrier::new(64));
        let direct_results: Vec<(usize, String)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..64)
                .map(|_| {
                    let p = Arc::clone(&prep_direct);
                    let bar = Arc::clone(&barrier);
                    s.spawn(move || {
                        bar.wait();
                        let text = p
                            .native_tools_text(p.tools(), NativeToolsFormat::DeepseekSchemas)
                            .unwrap();
                        assert!(matches!(text, Cow::Borrowed(_)));
                        (text.as_ptr() as usize, text.into_owned())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(prep_direct.native_builds(), 1);
        let (first_ptr, ref first_str) = direct_results[0];
        assert_eq!(first_str, &want_schemas);
        for (tid, (ptr, txt)) in direct_results.iter().enumerate() {
            assert_eq!(*ptr, first_ptr, "thread {tid} pointer mismatch");
            assert_eq!(txt, first_str, "thread {tid} text mismatch");
        }

        // Over-budget 64-thread race: one keep/reject decision, every caller still gets full text.
        let prep_over = Arc::new(PreparedTools::new(tools.clone()));
        let cap = prep_over.budget_cap_for_native();
        assert!(prep_over.precharge_budget_for_test(cap));
        let barrier_over = Arc::new(Barrier::new(64));
        let over_results: Vec<(bool, String)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..64)
                .map(|_| {
                    let p = Arc::clone(&prep_over);
                    let bar = Arc::clone(&barrier_over);
                    s.spawn(move || {
                        bar.wait();
                        let text = p
                            .native_tools_text(p.tools(), NativeToolsFormat::DeepseekSchemas)
                            .unwrap();
                        let owned = matches!(text, Cow::Owned(_));
                        (owned, text.into_owned())
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(prep_over.native_builds(), 1);
        assert!(!prep_over.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        for (tid, (owned, txt)) in over_results.iter().enumerate() {
            assert!(*owned, "over-budget thread {tid} must return Cow::Owned");
            assert_eq!(txt, &want_schemas, "over-budget thread {tid} text mismatch");
        }

        let msgs = [user("hi")];
        let msgs_ref: &[Value] = &msgs;
        let ep = EncodeParams::default();
        let (want, _) =
            render_spans(msgs_ref, Some(&tools), None, ThinkingMode::Chat, &ep, 0).unwrap();
        let prep_spans = Arc::new(PreparedTools::new(tools.clone()));
        let barrier2 = Arc::new(Barrier::new(64));
        let outputs: Vec<String> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..64)
                .map(|_| {
                    let p = Arc::clone(&prep_spans);
                    let bar = Arc::clone(&barrier2);
                    s.spawn(move || {
                        bar.wait();
                        let (sp, _) = render_spans(
                            msgs_ref,
                            Some(p.tools()),
                            Some(&p),
                            ThinkingMode::Chat,
                            &ep,
                            0,
                        )
                        .unwrap();
                        sp.into_text()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(prep_spans.native_builds(), 1);
        for (tid, out) in outputs.iter().enumerate() {
            assert_eq!(out, want.text(), "thread {tid} rendered prompt mismatch");
        }

        let prep_spans_over = Arc::new(PreparedTools::new(tools));
        assert!(prep_spans_over.precharge_budget_for_test(cap));
        let barrier3 = Arc::new(Barrier::new(64));
        let over_outputs: Vec<String> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..64)
                .map(|_| {
                    let p = Arc::clone(&prep_spans_over);
                    let bar = Arc::clone(&barrier3);
                    s.spawn(move || {
                        bar.wait();
                        let (sp, _) = render_spans(
                            msgs_ref,
                            Some(p.tools()),
                            Some(&p),
                            ThinkingMode::Chat,
                            &ep,
                            0,
                        )
                        .unwrap();
                        sp.into_text()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(prep_spans_over.native_builds(), 1);
        assert!(!prep_spans_over.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        for (tid, out) in over_outputs.iter().enumerate() {
            assert_eq!(
                out,
                want.text(),
                "over-budget thread {tid} rendered prompt mismatch"
            );
        }
    }

    #[test]
    fn prepared_tools_cache_keeps_v32_v41_and_kimi_k3_apart_and_is_untouched_by_v4_or_jinja() {
        use crate::{
            chat_template::ChatTemplateParams, huggingface::HuggingFaceTokenizer,
            tiktoken::TiktokenTokenizer, traits::Tokenizer,
        };

        let minimal_tok = r#"{
            "version": "1.0",
            "model": {"type": "WordLevel", "vocab": {"<unk>": 0}, "unk_token": "<unk>"},
            "added_tokens": []
        }"#;
        let load_hf = |cfg: &str, tok_cfg: Option<&str>| {
            let dir = tempfile::tempdir().unwrap();
            let tok_path = dir.path().join("tokenizer.json");
            std::fs::write(&tok_path, minimal_tok).unwrap();
            std::fs::write(dir.path().join("config.json"), cfg).unwrap();
            if let Some(tc) = tok_cfg {
                std::fs::write(dir.path().join("tokenizer_config.json"), tc).unwrap();
            }
            HuggingFaceTokenizer::from_file(tok_path.to_str().unwrap()).unwrap()
        };
        let load_kimi_k3 = || {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("tiktoken.model"), "YQ== 0\nYg== 1\n").unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                r#"{"architectures":["KimiK3ForConditionalGeneration"]}"#,
            )
            .unwrap();
            std::fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
            TiktokenTokenizer::from_dir(dir.path()).unwrap()
        };
        let v32 = load_hf(
            r#"{"architectures":["DeepseekV32ForCausalLM"],"model_type":"deepseek_v32"}"#,
            None,
        );
        let v4 = load_hf(
            r#"{"architectures":["DeepseekV4ForCausalLM"],"model_type":"deepseek_v4"}"#,
            None,
        );
        let v41 = load_hf(
            r#"{"architectures":["DeepseekV41ForCausalLM"],"model_type":"deepseek_v41"}"#,
            None,
        );
        let kimi_k3 = load_kimi_k3();
        let jinja = load_hf(
            r#"{"architectures":["LlamaForCausalLM"]}"#,
            Some(
                r#"{"chat_template":"{% for t in tools %}{{ t.function.name }}{% endfor %}{% for m in messages %}{{ m.content }}{% endfor %}"}"#,
            ),
        );
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Ping endpoint",
                "parameters": {"type": "object", "properties": {"host": {"type": "string"}}}
            }
        })];
        let msgs = [user("hi")];

        let v32_uncached = v32
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        let warmed_v32 = PreparedTools::new(tools.clone());
        let v32_cached = v32
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(warmed_v32.tools()),
                    prepared_tools: Some(&warmed_v32),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(v32_cached, v32_uncached);
        assert!(warmed_v32.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert!(!warmed_v32.has_native_tools_text(NativeToolsFormat::KimiK3Declare));

        let v41_uncached = v41
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        let fresh_v41 = PreparedTools::new(tools.clone());
        let v41_cold = v41
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(fresh_v41.tools()),
                    prepared_tools: Some(&fresh_v41),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(v41_cold, v41_uncached);
        assert!(fresh_v41.has_native_tools_text(NativeToolsFormat::DeepseekV4ToolLines));
        assert!(!fresh_v41.has_native_tools_text(NativeToolsFormat::DeepseekSchemas));
        assert!(!fresh_v41.has_native_tools_text(NativeToolsFormat::KimiK3Declare));
        let v41_from_v32 = v41
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(warmed_v32.tools()),
                    prepared_tools: Some(&warmed_v32),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(v41_from_v32, v41_uncached);
        assert_eq!(warmed_v32.native_builds(), 2);

        // Warm Kimi K3 on the same PreparedTools, then verify K3 -> V4.1 -> K3 isolation.
        let k3_uncached = kimi_k3
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        let k3_on_shared = kimi_k3
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(warmed_v32.tools()),
                    prepared_tools: Some(&warmed_v32),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(k3_on_shared, k3_uncached);
        assert!(warmed_v32.has_native_tools_text(NativeToolsFormat::KimiK3Declare));
        assert_eq!(warmed_v32.native_builds(), 3);
        let v41_after_k3 = v41
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(warmed_v32.tools()),
                    prepared_tools: Some(&warmed_v32),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(v41_after_k3, v41_uncached);
        let k3_after_v41 = kimi_k3
            .apply_chat_template(
                &msgs,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: Some(warmed_v32.tools()),
                    prepared_tools: Some(&warmed_v32),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(k3_after_v41, k3_uncached);
        assert_eq!(warmed_v32.native_builds(), 3);

        let non_users: [(&str, &dyn Tokenizer); 3] = [
            ("deepseek-v4", &v4),
            ("kimi-k3", &kimi_k3),
            ("jinja", &jinja),
        ];
        for (label, tok) in non_users {
            let uncached = tok
                .apply_chat_template(
                    &msgs,
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        tools: Some(&tools),
                        ..Default::default()
                    },
                )
                .unwrap();
            let fresh = PreparedTools::new(tools.clone());
            let with_fresh = tok
                .apply_chat_template(
                    &msgs,
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        tools: Some(fresh.tools()),
                        prepared_tools: Some(&fresh),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(with_fresh, uncached, "{label} cold prepared mismatch");
            assert_eq!(
                fresh.native_builds(),
                usize::from(label == "kimi-k3"),
                "{label} must consult or fill no slot but Kimi K3's own"
            );
            assert_eq!(
                fresh.has_native_tools_text(NativeToolsFormat::KimiK3Declare),
                label == "kimi-k3",
                "{label} KimiK3Declare slot"
            );
            let with_warm = tok
                .apply_chat_template(
                    &msgs,
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        tools: Some(warmed_v32.tools()),
                        prepared_tools: Some(&warmed_v32),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(
                with_warm, uncached,
                "{label} warmed-slots prepared mismatch"
            );
        }
    }

    #[test]
    fn drop_thinking_strips_earlier_reasoning() {
        // Three-turn conversation: the assistant turn at index 1 carries
        // reasoning_content. The Python encoder only emits reasoning on
        // assistant messages strictly *after* the last user turn, so an
        // earlier assistant turn never leaks reasoning regardless of the
        // drop_thinking flag. The flag controls whether the field is
        // *retained on the message dict* — verify the rendered prompt is
        // unchanged in either direction.
        let msgs = [
            user("Q1"),
            assistant_with_reasoning("private thought", "A1"),
            user("Q2"),
        ];

        let out_drop =
            encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert!(!out_drop.contains("private thought"));

        let params = EncodeParams {
            drop_thinking: false,
            ..EncodeParams::default()
        };
        let out_keep = encode_messages(&msgs, ThinkingMode::Thinking, &params).unwrap();
        assert!(!out_keep.contains("private thought"));

        // Sanity: the most-recent assistant turn (after the last user) DOES
        // emit reasoning_content, proving the dropper acted only on the
        // earlier turn.
        let msgs2 = [user("Q1"), assistant_with_reasoning("recent thought", "A1")];
        let out_recent =
            encode_messages(&msgs2, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert!(out_recent.contains("recent thought"));
    }

    #[test]
    fn assistant_tool_call_renders_dsml() {
        let msgs = [
            user("call my tool"),
            json!({
                "role": "assistant",
                "reasoning_content": "thinking about tool",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": "{\"query\": \"deepseek\", \"limit\": 5}"
                        }
                    }
                ]
            }),
        ];

        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();

        assert!(out.contains(&format!("<{DSML_TOKEN}function_calls>")));
        assert!(out.contains(&format!("<{DSML_TOKEN}invoke name=\"search\">")));
        assert!(out.contains(&format!(
            "<{DSML_TOKEN}parameter name=\"query\" string=\"true\">deepseek</{DSML_TOKEN}parameter>"
        )));
        assert!(out.contains(&format!(
            "<{DSML_TOKEN}parameter name=\"limit\" string=\"false\">5</{DSML_TOKEN}parameter>"
        )));
        assert!(out.contains(&format!("</{DSML_TOKEN}function_calls>")));
        assert!(out.ends_with(EOS_TOKEN));
    }

    #[test]
    fn tools_template_renders_as_the_engines_copy_of_the_encoder_writes_it() {
        // The serving engines render this architecture with their own copies
        // of the encoder, whose tools template has no blank line after the
        // `## Tools` header nor between its paragraphs; the checkpoint's own
        // `encoding_dsv32.py` separates them with blank lines, which the
        // model is never served.
        let msgs = [
            json!({
                "role": "system",
                "content": "",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": { "city": { "type": "string" } },
                            "required": ["city"]
                        }
                    }
                }]
            }),
            user("What is the weather in Paris?"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        let start = out.find("## Tools").expect("the tools block");
        let block = &out[start..];
        let expected_head = format!(
            "## Tools\n\
             You have access to a set of tools you can use to answer the user's question.\n\
             You can invoke functions by writing a \"<{DSML_TOKEN}function_calls>\" block like the following as part of your reply to the user:\n\
             <{DSML_TOKEN}function_calls>\n\
             <{DSML_TOKEN}invoke name=\"$FUNCTION_NAME\">\n\
             <{DSML_TOKEN}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{DSML_TOKEN}parameter>\n\
             ...\n\
             </{DSML_TOKEN}invoke>\n\
             <{DSML_TOKEN}invoke name=\"$FUNCTION_NAME2\">\n\
             ...\n\
             </{DSML_TOKEN}invoke>\n\
             </{DSML_TOKEN}function_calls>\n\
             String and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The \"string\" attribute should be set to \"true\" for string type parameters and \"false\" for other types (numbers, booleans, arrays, objects).\n\
             If the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:\n\
             <{DSML_TOKEN}function_calls>\n\
             ...\n\
             </{DSML_TOKEN}function_calls>\n\
             <function_results>\n\
             ...\n\
             </function_results>\n\
             {THINKING_START_TOKEN}...thinking about results{THINKING_END_TOKEN}\n\
             Here are the functions available in JSONSchema format:\n\
             <functions>\n"
        );
        assert!(block.starts_with(&expected_head), "{block}");
        assert!(
            block.contains(&format!(
                "\n</functions>\n{USER_SP_TOKEN}What is the weather in Paris?"
            )),
            "{block}"
        );
    }

    #[test]
    fn object_form_tool_call_arguments_render_params() {
        object_arguments_render_one_parameter_per_key_through(
            |msgs| encode_messages(msgs, ThinkingMode::Chat, &EncodeParams::default()),
            "parameter",
        );
    }

    #[test]
    fn a_tool_is_written_as_its_function_object() {
        use super::super::deepseek_common::tool_lines_through;
        assert_eq!(
            tool_lines_through(|msgs| encode_messages(
                msgs,
                ThinkingMode::Chat,
                &EncodeParams::default()
            )),
            [
                r#"{"parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "strict": true, "description": "Get the weather.", "response": {"type": "object"}, "name": "get_weather"}"#,
                r#"{"name": "get_time", "strict": false}"#,
                r#"{"name": "ping", "description": null, "parameters": null}"#,
            ]
        );
    }

    #[test]
    fn unknown_role_errors() {
        let msgs = [json!({ "role": "moderator", "content": "hi" })];
        let err = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(matches!(err, DsEncodingError::UnknownRole(ref r) if r == "moderator"));
    }

    #[test]
    fn skip_bos_when_disabled() {
        let msgs = [user("Hi")];
        let params = EncodeParams {
            add_default_bos_token: false,
            ..EncodeParams::default()
        };
        let out = encode_messages(&msgs, ThinkingMode::Chat, &params).unwrap();
        assert!(!out.starts_with(BOS_TOKEN));
        assert!(out.starts_with(USER_SP_TOKEN));
    }

    #[test]
    fn drop_thinking_does_not_overrun_when_filtering_shrinks_messages() {
        // `drop_thinking_messages` can leave `full_messages` shorter than
        // `messages` (the roles it drops before the last user turn: here the
        // developer message, dropped as the encoder drops it), so the outer
        // loop must iterate the filtered length, not the original, or it
        // walks off the end and returns IndexOutOfRange.
        let msgs = [
            json!({ "role": "developer", "content": "earlier developer note" }),
            json!({ "role": "user", "content": "now" }),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default())
            .expect("filtered message length must not blow up the loop");
        assert!(
            out.contains("now") && !out.contains("earlier developer note"),
            "the last user turn stays, the earlier developer turn goes: {out}"
        );
    }

    #[test]
    fn the_thinking_opens_at_the_last_user_turn_the_drop_moved() {
        // The drop takes the developer message out from before the last user
        // turn, which moves from index 2 to 1: the opener follows that turn,
        // and the earlier user turn keeps the closer.
        let msgs = [
            user("first"),
            json!({ "role": "developer", "content": "earlier developer note" }),
            user("now"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();

        let expected = format!(
            "{BOS_TOKEN}{USER_SP_TOKEN}first{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
             {USER_SP_TOKEN}now{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
        );
        assert_eq!(out, expected);
    }

    /// The engine's renderer hands this encoder a `developer` message as
    /// written (its developer-to-system rewrite is the template path's), so
    /// the encoding's own developer branch renders it: a user turn made of the
    /// content under its heading, followed by the thinking token of a turn
    /// before the last user message. The recorded reference of the
    /// developer-role case, byte for byte; not the system message's prompt.
    #[test]
    fn developer_message_renders_as_the_encoder_developer_turn() {
        let msgs = [
            json!({ "role": "developer", "content": "Answer in one word." }),
            json!({ "role": "user", "content": "Colour of the sky?" }),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>\n\n# The user's message is: Answer in one word.<｜Assistant｜></think><｜User｜>Colour of the sky?<｜Assistant｜></think>"
        );
        let as_system = [
            json!({ "role": "system", "content": "Answer in one word." }),
            json!({ "role": "user", "content": "Colour of the sky?" }),
        ];
        assert_ne!(
            out,
            encode_messages(&as_system, ThinkingMode::Chat, &EncodeParams::default()).unwrap()
        );
        // In thinking mode the thought opens at the last user turn only: the
        // developer turn before it is closed, and kept when nothing is dropped.
        let keep_reasoning = EncodeParams {
            add_default_bos_token: true,
            drop_thinking: false,
        };
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &keep_reasoning).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>\n\n# The user's message is: Answer in one word.<｜Assistant｜></think><｜User｜>Colour of the sky?<｜Assistant｜><think>"
        );
        // A developer message as the final turn is the last user turn: the
        // thought opens after it.
        let developer_last = [
            json!({ "role": "user", "content": "Colour of the sky?" }),
            json!({ "role": "developer", "content": "Answer in one word." }),
        ];
        let out =
            encode_messages(&developer_last, ThinkingMode::Thinking, &keep_reasoning).unwrap();
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>Colour of the sky?<｜Assistant｜></think><｜User｜>\n\n# The user's message is: Answer in one word.<｜Assistant｜><think>"
        );
    }

    /// A system message renders its content first, then the tools block and
    /// the response-format section it carries, each after a blank line, in
    /// that order, before the user turn; the same in both thinking modes.
    #[test]
    fn a_system_message_renders_its_content_then_its_tools_then_its_response_format() {
        let messages = [
            json!({
                "role": "system",
                "content": "Use the tool.",
                "tools": [{ "type": "function", "function": { "name": "lookup_weather",
                    "description": "Look up", "parameters": { "type": "object",
                    "properties": { "query": { "type": "string" } }, "required": ["query"] } } }],
                "response_format": { "type": "json_object" },
            }),
            user("hello"),
        ];
        for (mode, thinking_token) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let out = encode_messages(&messages, mode, &EncodeParams::default()).unwrap();
            let tools = out.find("## Tools\n").expect("the tools block");
            let format = out
                .find("## Response Format:\n\n")
                .expect("the response-format section");
            assert!(
                out.starts_with(&format!(
                    "{BOS_TOKEN}Use the tool.\n\n## Tools\nYou have access"
                )),
                "{out}"
            );
            assert!(tools < format, "{out}");
            assert!(
                out[tools..format].contains(r#""name": "lookup_weather""#)
                    && out.ends_with(&format!(
                        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n\
                         {{\"type\": \"json_object\"}}{USER_SP_TOKEN}hello{ASSISTANT_SP_TOKEN}{thinking_token}"
                    )),
                "{out}"
            );
        }
    }

    /// The reference writes the response-format section under `if
    /// response_format:`, so `null` and `{}` render no section (the engine's
    /// own encoder copy renders these bytes).
    #[test]
    fn a_falsy_response_format_renders_no_section() {
        for (mode, thinking_token) in [
            (ThinkingMode::Chat, THINKING_END_TOKEN),
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
        ] {
            for falsy in [json!(null), json!({})] {
                let messages = [
                    json!({ "role": "system", "content": "You are terse.", "response_format": falsy }),
                    user("hello"),
                ];
                let out = encode_messages(&messages, mode, &EncodeParams::default()).unwrap();
                assert_eq!(
                    out,
                    format!(
                        "{BOS_TOKEN}You are terse.{USER_SP_TOKEN}hello{ASSISTANT_SP_TOKEN}{thinking_token}"
                    ),
                    "{falsy}"
                );
            }
        }
    }

    fn tool_call(id: Option<&str>, name: &str, args: &str) -> Value {
        let mut tc = json!({
            "type": "function",
            "function": { "name": name, "arguments": args }
        });
        if let Some(id) = id {
            tc["id"] = json!(id);
        }
        tc
    }

    fn tool_result(id: Option<&str>, content: &str) -> Value {
        let mut msg = json!({ "role": "tool", "content": content });
        if let Some(id) = id {
            msg["tool_call_id"] = json!(id);
        }
        msg
    }

    #[test]
    fn out_of_order_tool_results_render_in_call_id_order() {
        let assistant = json!({
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "",
            "tool_calls": [
                tool_call(Some("call_c"), "client_tool", "{\"k\": \"v\"}"),
                tool_call(Some("call_a"), "mcp_tool", "{\"n\": 1}"),
            ]
        });
        let in_order = [
            user("run both"),
            assistant.clone(),
            tool_result(Some("call_c"), "client result"),
            tool_result(Some("call_a"), "mcp result"),
        ];
        let out_of_order = [
            user("run both"),
            assistant,
            tool_result(Some("call_a"), "mcp result"),
            tool_result(Some("call_c"), "client result"),
        ];

        for mode in [ThinkingMode::Chat, ThinkingMode::Thinking] {
            let expected = encode_messages(&in_order, mode, &EncodeParams::default()).unwrap();
            let actual = encode_messages(&out_of_order, mode, &EncodeParams::default()).unwrap();
            assert_eq!(actual, expected);
            assert!(
                actual.contains(
                    "\n\n<function_results>\n<result>client result</result>\n<result>mcp result</result>\n</function_results>"
                ),
                "{actual}"
            );
        }

        let three_calls = json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                tool_call(Some("c1"), "f1", "{}"),
                tool_call(Some("c2"), "f2", "{}"),
                tool_call(Some("c3"), "f3", "{}"),
            ]
        });
        let shuffled = [
            user("three"),
            three_calls,
            tool_result(Some("c3"), "r3"),
            tool_result(Some("c1"), "r1"),
            tool_result(Some("c2"), "r2"),
        ];
        let out = encode_messages(&shuffled, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        assert!(
            out.contains(
                "\n\n<function_results>\n<result>r1</result>\n<result>r2</result>\n<result>r3</result>\n</function_results>"
            ),
            "{out}"
        );
    }

    #[test]
    fn in_order_tool_results_render_byte_identical() {
        let msgs = [
            user("two calls"),
            json!({
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "",
                "tool_calls": [
                    tool_call(Some("c1"), "f1", "{\"a\": 1}"),
                    tool_call(Some("c2"), "f2", "{\"b\": \"two\"}"),
                ]
            }),
            tool_result(Some("c1"), "first"),
            tool_result(Some("c2"), "second"),
        ];

        let chat = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        let expected_chat = format!(
            "{BOS_TOKEN}{USER_SP_TOKEN}two calls{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
             \n\n<{DSML_TOKEN}function_calls>\n\
             <{DSML_TOKEN}invoke name=\"f1\">\n\
             <{DSML_TOKEN}parameter name=\"a\" string=\"false\">1</{DSML_TOKEN}parameter>\n\
             </{DSML_TOKEN}invoke>\n\
             <{DSML_TOKEN}invoke name=\"f2\">\n\
             <{DSML_TOKEN}parameter name=\"b\" string=\"true\">two</{DSML_TOKEN}parameter>\n\
             </{DSML_TOKEN}invoke>\n\
             </{DSML_TOKEN}function_calls>{EOS_TOKEN}\
             \n\n<function_results>\n<result>first</result>\n<result>second</result>\n</function_results>\n\n{THINKING_END_TOKEN}"
        );
        assert_eq!(chat, expected_chat);

        let thinking =
            encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        let expected_thinking = format!(
            "{BOS_TOKEN}{USER_SP_TOKEN}two calls{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}\
             plan{THINKING_END_TOKEN}\
             \n\n<{DSML_TOKEN}function_calls>\n\
             <{DSML_TOKEN}invoke name=\"f1\">\n\
             <{DSML_TOKEN}parameter name=\"a\" string=\"false\">1</{DSML_TOKEN}parameter>\n\
             </{DSML_TOKEN}invoke>\n\
             <{DSML_TOKEN}invoke name=\"f2\">\n\
             <{DSML_TOKEN}parameter name=\"b\" string=\"true\">two</{DSML_TOKEN}parameter>\n\
             </{DSML_TOKEN}invoke>\n\
             </{DSML_TOKEN}function_calls>{EOS_TOKEN}\
             \n\n<function_results>\n<result>first</result>\n<result>second</result>\n</function_results>\n\n{THINKING_START_TOKEN}"
        );
        assert_eq!(thinking, expected_thinking);
    }

    #[test]
    fn tool_result_order_table_covers_all_id_sequences() {
        enum Expected {
            Rendered(&'static [&'static str]),
            Invalid(usize),
            NoToolCalls,
        }

        type ResultSpec<'a> = (Option<&'a str>, &'a str);
        type Case<'a> = (
            &'a str,
            &'a [Option<&'a str>],
            &'a [ResultSpec<'a>],
            Expected,
        );

        let cases: &[Case<'_>] = &[
            // Unique IDs
            (
                "unique: single in-order",
                &[Some("a")],
                &[(Some("a"), "ra")],
                Expected::Rendered(&["ra"]),
            ),
            (
                "unique: two in-order",
                &[Some("a"), Some("b")],
                &[(Some("a"), "ra"), (Some("b"), "rb")],
                Expected::Rendered(&["ra", "rb"]),
            ),
            (
                "unique: two reversed",
                &[Some("a"), Some("b")],
                &[(Some("b"), "rb"), (Some("a"), "ra")],
                Expected::Rendered(&["ra", "rb"]),
            ),
            (
                "unique: three shuffled",
                &[Some("c1"), Some("c2"), Some("c3")],
                &[(Some("c3"), "r3"), (Some("c1"), "r1"), (Some("c2"), "r2")],
                Expected::Rendered(&["r1", "r2", "r3"]),
            ),
            // Repeated IDs
            (
                "repeated: aligned",
                &[Some("a"), Some("b"), Some("a")],
                &[(Some("a"), "a1"), (Some("b"), "rb"), (Some("a"), "a2")],
                Expected::Rendered(&["a1", "rb", "a2"]),
            ),
            (
                "repeated: shuffled",
                &[Some("a"), Some("b"), Some("a")],
                &[(Some("b"), "rb"), (Some("a"), "a1"), (Some("a"), "a2")],
                Expected::Rendered(&["a1", "rb", "a2"]),
            ),
            (
                "repeated: two groups reversed plus unique",
                &[Some("a"), Some("a"), Some("b"), Some("b"), Some("c")],
                &[
                    (Some("c"), "rc"),
                    (Some("b"), "b1"),
                    (Some("b"), "b2"),
                    (Some("a"), "a1"),
                    (Some("a"), "a2"),
                ],
                Expected::Rendered(&["a1", "a2", "b1", "b2", "rc"]),
            ),
            (
                "repeated: two groups only",
                &[Some("a"), Some("a"), Some("b"), Some("b")],
                &[
                    (Some("b"), "b1"),
                    (Some("b"), "b2"),
                    (Some("a"), "a1"),
                    (Some("a"), "a2"),
                ],
                Expected::Rendered(&["a1", "a2", "b1", "b2"]),
            ),
            (
                "repeated: interleaved",
                &[Some("a"), Some("b"), Some("a"), Some("b")],
                &[
                    (Some("b"), "b1"),
                    (Some("a"), "a1"),
                    (Some("b"), "b2"),
                    (Some("a"), "a2"),
                ],
                Expected::Rendered(&["a1", "b1", "a2", "b2"]),
            ),
            // Empty / missing IDs
            (
                "empty: all result IDs absent",
                &[Some("c1"), Some("c2")],
                &[(None, "r1"), (None, "r2")],
                Expected::Rendered(&["r1", "r2"]),
            ),
            (
                "empty: all result IDs empty string",
                &[Some("c1"), Some("c2")],
                &[(Some(""), "r1"), (Some(""), "r2")],
                Expected::Rendered(&["r1", "r2"]),
            ),
            (
                "empty: all call IDs absent",
                &[None, None],
                &[(Some("c2"), "r2"), (Some("c1"), "r1")],
                Expected::Rendered(&["r2", "r1"]),
            ),
            (
                "empty: both sides absent",
                &[None, None],
                &[(None, "r1"), (None, "r2")],
                Expected::Rendered(&["r1", "r2"]),
            ),
            (
                "empty: absent call ID past matched prefix",
                &[Some("a"), Some("b"), None],
                &[(Some("b"), "rb"), (Some("a"), "ra")],
                Expected::Rendered(&["ra", "rb"]),
            ),
            (
                "empty: mixed empty result ID in unique run",
                &[Some("c1"), Some("c2")],
                &[(Some(""), "r1"), (Some("c2"), "r2")],
                Expected::Invalid(2),
            ),
            (
                "empty: mixed empty result ID in repeated run",
                &[Some("a"), Some("a")],
                &[(Some(""), "r1"), (Some("a"), "r2")],
                Expected::Invalid(2),
            ),
            (
                "empty: mixed absent call ID in prefix",
                &[Some("a"), None, Some("c")],
                &[(Some("a"), "ra"), (Some("b"), "rb"), (Some("c"), "rc")],
                Expected::Invalid(3),
            ),
            (
                "empty: absent first call ID with later match",
                &[None, Some("b")],
                &[(Some("b"), "rb")],
                Expected::Invalid(2),
            ),
            (
                "empty: matching absent slot beside labeled sibling",
                &[None, Some("b")],
                &[(None, "r1"), (Some("b"), "r2")],
                Expected::Invalid(2),
            ),
            // Unknown and contradictory IDs
            (
                "missing: all result IDs unknown",
                &[Some("a"), Some("b")],
                &[(Some("u1"), "r1"), (Some("u2"), "r2")],
                Expected::Invalid(2),
            ),
            (
                "missing: unknown ID in middle of aligned run",
                &[Some("a"), Some("b"), Some("c")],
                &[
                    (Some("a"), "ra"),
                    (Some("unknown"), "ru"),
                    (Some("c"), "rc"),
                ],
                Expected::Invalid(3),
            ),
            (
                "missing: unknown ID in reversed run",
                &[Some("a"), Some("b"), Some("c")],
                &[
                    (Some("c"), "rc"),
                    (Some("unknown"), "ru"),
                    (Some("a"), "ra"),
                ],
                Expected::Invalid(3),
            ),
            (
                "missing: mixed matched, unknown, and absent",
                &[Some("c1"), Some("c2"), Some("c3"), Some("c4")],
                &[
                    (Some("c2"), "r2"),
                    (Some("unknown"), "u1"),
                    (Some("c1"), "r1"),
                    (None, "u2"),
                ],
                Expected::Invalid(3),
            ),
            (
                "contradictory: stale ID echoed on all results",
                &[Some("a"), Some("b"), Some("c")],
                &[(Some("c"), "r1"), (Some("c"), "r2"), (Some("c"), "r3")],
                Expected::Invalid(3),
            ),
            (
                "contradictory: stale ID echoed on pair",
                &[Some("a"), Some("b")],
                &[(Some("b"), "r1"), (Some("b"), "r2")],
                Expected::Invalid(3),
            ),
            (
                "contradictory: trailing stale ID",
                &[Some("a"), Some("b"), Some("c")],
                &[(Some("a"), "r1"), (Some("c"), "r2"), (Some("c"), "r3")],
                Expected::Invalid(4),
            ),
            (
                "contradictory: duplicate result ID in aligned prefix",
                &[Some("a"), Some("b"), Some("c")],
                &[(Some("a"), "a1"), (Some("b"), "rb"), (Some("a"), "a2")],
                Expected::Invalid(4),
            ),
            (
                "contradictory: duplicate ID beyond partial prefix",
                &[Some("a"), Some("b"), Some("c")],
                &[(Some("c"), "c1"), (Some("c"), "c2")],
                Expected::Invalid(2),
            ),
            (
                "contradictory: repeated call with unknown in aligned run",
                &[Some("a"), Some("b"), Some("a")],
                &[
                    (Some("unknown"), "ru"),
                    (Some("b"), "rb"),
                    (Some("a"), "ra"),
                ],
                Expected::Invalid(2),
            ),
            // Partial runs and gaps
            (
                "partial: single result for first call",
                &[Some("a"), Some("b")],
                &[(Some("a"), "ra")],
                Expected::Rendered(&["ra"]),
            ),
            (
                "partial: single result for first call repeated later",
                &[Some("a"), Some("b"), Some("a")],
                &[(Some("a"), "ra")],
                Expected::Rendered(&["ra"]),
            ),
            (
                "partial: swapped prefix of unique calls",
                &[Some("a"), Some("b"), Some("c")],
                &[(Some("b"), "rb"), (Some("a"), "ra")],
                Expected::Rendered(&["ra", "rb"]),
            ),
            (
                "partial: prefix of repeated calls",
                &[
                    Some("a"),
                    Some("b"),
                    Some("c"),
                    Some("d"),
                    Some("a"),
                    Some("b"),
                    Some("c"),
                ],
                &[
                    (Some("d"), "rd"),
                    (Some("b"), "rb"),
                    (Some("c"), "rc"),
                    (Some("a"), "ra"),
                ],
                Expected::Rendered(&["ra", "rb", "rc", "rd"]),
            ),
            (
                "partial: interleaved prefix of repeated calls",
                &[Some("a"), Some("b"), Some("a"), Some("b")],
                &[(Some("b"), "rb"), (Some("a"), "ra")],
                Expected::Rendered(&["ra", "rb"]),
            ),
            (
                "partial: single result for second call",
                &[Some("a"), Some("b")],
                &[(Some("b"), "rb")],
                Expected::Invalid(2),
            ),
            (
                "partial: single result for repeated non-first call",
                &[Some("b"), Some("a"), Some("a")],
                &[(Some("a"), "ra")],
                Expected::Invalid(2),
            ),
            (
                "partial: missing first call of three",
                &[Some("a"), Some("b"), Some("c")],
                &[(Some("c"), "rc"), (Some("b"), "rb")],
                Expected::Invalid(2),
            ),
            (
                "partial: missing first call with repeated trailing ID",
                &[Some("a"), Some("b"), Some("c"), Some("d"), Some("d")],
                &[
                    (Some("d"), "d1"),
                    (Some("b"), "rb"),
                    (Some("c"), "rc"),
                    (Some("d"), "d2"),
                ],
                Expected::Invalid(5),
            ),
            (
                "partial: missing interior call with swapped prefix",
                &[Some("a"), Some("b"), Some("c"), Some("d")],
                &[(Some("b"), "rb"), (Some("a"), "ra"), (Some("d"), "rd")],
                Expected::Invalid(4),
            ),
            (
                "partial: repeated call ID past prefix with unknown",
                &[Some("x"), Some("y"), Some("b"), Some("b")],
                &[(Some("b"), "rb"), (Some("z"), "rz")],
                Expected::Invalid(2),
            ),
            (
                "partial: two results for repeated ID spanning past prefix",
                &[Some("a"), Some("b"), Some("a")],
                &[(Some("a"), "a1"), (Some("a"), "a2")],
                Expected::Invalid(3),
            ),
            // Extra / excess results
            (
                "extra: more results than calls out of order",
                &[Some("c1"), Some("c2")],
                &[
                    (Some("c2"), "r2"),
                    (Some("c1"), "r1"),
                    (Some("c3"), "extra"),
                ],
                Expected::NoToolCalls,
            ),
            (
                "extra: more results than calls with contradictory IDs",
                &[Some("a"), Some("b")],
                &[(Some("b"), "r1"), (Some("b"), "r2"), (Some("b"), "r3")],
                Expected::NoToolCalls,
            ),
            (
                "extra: results with zero tool calls",
                &[],
                &[(Some("c1"), "r1")],
                Expected::NoToolCalls,
            ),
        ];

        for (name, call_ids, results, expected) in cases {
            let calls: Vec<Value> = call_ids
                .iter()
                .enumerate()
                .map(|(i, &id)| tool_call(id, &format!("f{}", i + 1), "{}"))
                .collect();
            let mut msgs = vec![
                user(name),
                json!({ "role": "assistant", "content": "", "tool_calls": calls }),
            ];
            for &(id, content) in *results {
                msgs.push(tool_result(id, content));
            }
            let call_turn: Vec<&str> = call_ids.iter().map(|id| id.unwrap_or("")).collect();
            let mut turns = vec![ToolTurn::User, ToolTurn::Calls(call_turn)];
            for &(id, _) in *results {
                turns.push(ToolTurn::Result(id.unwrap_or("")));
            }

            let encoded = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default());
            let query = rendered_tool_result_order(&turns);
            match expected {
                Expected::Rendered(want) => {
                    let out = encoded.unwrap_or_else(|e| panic!("{name}: unexpected error {e}"));
                    let rendered: Vec<&str> = out
                        .split("<result>")
                        .skip(1)
                        .filter_map(|part| part.split("</result>").next())
                        .collect();
                    assert_eq!(rendered, *want, "{name}: {out}");
                    let order = query.clone().unwrap_or_else(|| (0..msgs.len()).collect());
                    let queried: Vec<&str> = order[2..]
                        .iter()
                        .map(|&idx| text(&msgs[idx], "content"))
                        .collect();
                    assert_eq!(queried, *want, "{name}: order query mismatch");
                    let moved = order.iter().enumerate().any(|(i, &p)| i != p);
                    assert_eq!(query.is_some(), moved, "{name}: query Some/None mismatch");
                    if moved {
                        let mut aligned_msgs = vec![msgs[0].clone(), msgs[1].clone()];
                        aligned_msgs.extend(order[2..].iter().map(|&idx| msgs[idx].clone()));
                        let expected_chat = encode_messages(
                            &aligned_msgs,
                            ThinkingMode::Chat,
                            &EncodeParams::default(),
                        )
                        .unwrap();
                        assert_eq!(out, expected_chat, "{name}: full chat prompt mismatch");
                        if results.len() < call_ids.len() {
                            assert!(
                                !out.contains("</function_results>"),
                                "{name}: partial run must not close function_results: {out}"
                            );
                        }
                        let mut with_next = msgs.clone();
                        with_next.push(user("next"));
                        let mut aligned_with_next = aligned_msgs;
                        aligned_with_next.push(user("next"));
                        let out_thinking = encode_messages(
                            &with_next,
                            ThinkingMode::Thinking,
                            &EncodeParams::default(),
                        )
                        .unwrap();
                        let expected_thinking = encode_messages(
                            &aligned_with_next,
                            ThinkingMode::Thinking,
                            &EncodeParams::default(),
                        )
                        .unwrap();
                        assert_eq!(
                            out_thinking, expected_thinking,
                            "{name}: full thinking prompt mismatch"
                        );
                        if results.len() == call_ids.len() {
                            assert!(
                                out_thinking.contains(&format!(
                                    "</function_results>\n\n{THINKING_END_TOKEN}"
                                )),
                                "{name}: reordered run before trailing user must close thinking: {out_thinking}"
                            );
                        }
                    }
                }
                Expected::Invalid(want_idx) => {
                    let err = encoded.expect_err(&format!("{name}: expected InvalidToolMessages"));
                    assert!(
                        matches!(err, DsEncodingError::InvalidToolMessages { index, .. } if index == *want_idx),
                        "{name}: expected InvalidToolMessages at {want_idx}, got {err}"
                    );
                    assert_eq!(query, None, "{name}: invalid run must query as None");
                }
                Expected::NoToolCalls => {
                    let err = encoded.expect_err(&format!("{name}: expected NoToolCalls"));
                    assert!(
                        matches!(err, DsEncodingError::NoToolCalls),
                        "{name}: expected NoToolCalls, got {err}"
                    );
                }
            }
        }
    }

    #[test]
    fn tool_call_id_reads_nested_function_id_fallback() {
        let msgs = [
            user("nested ids"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "type": "function", "function": { "id": "c1", "name": "f1", "arguments": "{}" } },
                    { "id": "", "type": "function", "function": { "id": "c2", "name": "f2", "arguments": "{}" } },
                ]
            }),
            tool_result(Some("c2"), "r2"),
            tool_result(Some("c1"), "r1"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        assert!(
            out.contains("<result>r1</result>\n<result>r2</result>"),
            "{out}"
        );
    }

    pub(crate) fn padded_obj(entries: &[(&str, Value)], total_keys: usize) -> Value {
        let mut map = serde_json::Map::new();
        let pad = total_keys.saturating_sub(entries.len());
        for i in 0..pad {
            map.insert(format!("pad_{i}"), json!(i));
        }
        for (k, v) in entries {
            map.insert((*k).to_owned(), v.clone());
        }
        assert_eq!(map.len(), total_keys);
        Value::Object(map)
    }

    #[test]
    fn deepseek_v32_field_lookups_match_value_get_at_threshold_and_non_objects() {
        use crate::small_map::count_lookups;

        let cap = crate::encoders::SMALL_OBJECT_MAX;
        let tool = json!({
            "type": "function",
            "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}}
        });

        let sys6 = padded_obj(&[("role", json!("system")), ("content", json!("S6"))], cap);
        let sys7 = padded_obj(
            &[("role", json!("system")), ("content", json!("S7"))],
            cap + 1,
        );

        // Pin exact lookup counts per site at cap (linear) and cap + 1 (hashed).
        for (n, want_lin, want_hash) in [(cap, 1, 0), (cap + 1, 0, 1)] {
            let tc_args = padded_obj(
                &[("name", json!("f")), ("arguments", json!("{\"k\":1}"))],
                n,
            );
            let (res, lin, hash) = count_lookups(|| encode_arguments_to_dsml(&tc_args));
            assert!(res.unwrap().contains("name=\"k\" string=\"false\">1<"));
            assert_eq!((lin, hash), (want_lin, want_hash), "encode_arguments n={n}");

            let asst = padded_obj(
                &[
                    ("role", json!("assistant")),
                    ("content", json!("")),
                    (
                        "tool_calls",
                        json!([padded_obj(&[("id", json!("c1")), ("name", json!("f"))], n)]),
                    ),
                ],
                n,
            );
            let tr = padded_obj(
                &[
                    ("role", json!("tool")),
                    ("tool_call_id", json!("c1")),
                    ("content", json!("r")),
                ],
                n,
            );
            let pair = [asst.clone(), tr.clone()];
            let (cnt, lin, hash) = count_lookups(|| tool_run_call_count(1, &pair));
            assert_eq!(cnt.unwrap(), 1);
            assert_eq!(
                (lin, hash),
                (want_lin * 2, want_hash * 2),
                "tool_run_call_count n={n}"
            );

            let (_, lin, hash) = count_lookups(|| ordered_tool_run(1, 2, &pair));
            assert_eq!(
                (lin, hash),
                (want_lin * 6, want_hash * 6),
                "ordered_tool_run n={n}"
            );

            let turn = Turn {
                index: 0,
                msg: &asst,
                role: "assistant",
                content: "",
                tools: None,
                response_format: None,
                tool_calls: Some(vec![padded_obj(
                    &[("name", json!("f")), ("arguments", json!("{\"a\":2}"))],
                    n,
                )]),
                reasoning_content: "",
            };
            let mut sink = SpanPrompt::with_capacity(64, 4);
            let (res, lin, hash) = count_lookups(|| render_assistant(&mut sink, &turn, false));
            res.unwrap();
            assert!(sink.text().contains("invoke name=\"f\""));
            assert!(sink.text().contains("name=\"a\" string=\"false\">2<"));
            assert_eq!(
                (lin, hash),
                (want_lin * 2, want_hash * 2),
                "render_assistant n={n}"
            );
        }

        // Pin `first_is_system` on `[sys7]`: request tools add its hashed `role` read and the
        // `text(first, "role")` read but skip the main loop's read at index 0, a net +1 that falls
        // to 0 if `first_is_system` goes back to `Value::get`.
        let (_, _, hash_no_tools) = count_lookups(|| {
            render_spans(
                std::slice::from_ref(&sys7),
                None,
                None,
                ThinkingMode::Chat,
                &EncodeParams::default(),
                0,
            )
            .unwrap()
        });
        let (_, _, hash_with_tools) = count_lookups(|| {
            render_spans(
                std::slice::from_ref(&sys7),
                Some(std::slice::from_ref(&tool)),
                None,
                ThinkingMode::Chat,
                &EncodeParams::default(),
                0,
            )
            .unwrap()
        });
        assert_eq!(hash_with_tools, hash_no_tools + 1);

        let (_, lin_no_tools, _) = count_lookups(|| {
            render_spans(
                std::slice::from_ref(&sys6),
                None,
                None,
                ThinkingMode::Chat,
                &EncodeParams::default(),
                0,
            )
            .unwrap()
        });
        let (_, lin_with_tools, hash_sys6) = count_lookups(|| {
            render_spans(
                std::slice::from_ref(&sys6),
                Some(std::slice::from_ref(&tool)),
                None,
                ThinkingMode::Chat,
                &EncodeParams::default(),
                0,
            )
            .unwrap()
        });
        assert_eq!(hash_sys6, 0);
        assert_eq!(lin_with_tools, lin_no_tools + 2);

        // Wide leading system message with request tools must not emit a duplicate system turn.
        let wide_convo = [
            sys7,
            user("go"),
            padded_obj(
                &[
                    ("role", json!("assistant")),
                    ("content", json!("")),
                    (
                        "tool_calls",
                        json!([padded_obj(
                            &[
                                ("id", json!("k1")),
                                ("type", json!("function")),
                                (
                                    "function",
                                    padded_obj(
                                        &[
                                            ("name", json!("lookup")),
                                            ("arguments", json!("{\"q\":1}")),
                                        ],
                                        cap + 1,
                                    ),
                                ),
                            ],
                            cap + 1,
                        )]),
                    ),
                ],
                cap + 1,
            ),
            padded_obj(
                &[
                    ("role", json!("tool")),
                    ("tool_call_id", json!("k1")),
                    ("content", json!("ok")),
                ],
                cap + 1,
            ),
        ];
        let rendered = render_spans(
            &wide_convo,
            Some(std::slice::from_ref(&tool)),
            None,
            ThinkingMode::Chat,
            &EncodeParams::default(),
            0,
        )
        .expect("wide conversation renders")
        .0
        .into_text();
        assert!(rendered.starts_with("<｜begin▁of▁sentence｜>S7\n\n## Tools"));
        assert!(rendered.contains("invoke name=\"lookup\""));
        assert!(rendered.contains("name=\"q\" string=\"false\">1<"));
        assert!(rendered.contains("<result>ok</result>"));

        // Non-objects return None and null-valued keys return Some(&Value::Null), matching Value::get.
        for odd in [
            json!(null),
            json!([1, 2]),
            json!("text"),
            json!({"role": null, "tool_calls": null}),
        ] {
            assert_eq!(field(&odd, "role"), odd.get("role"), "{odd:?}");
            assert_eq!(field(&odd, "tool_calls"), odd.get("tool_calls"), "{odd:?}");
        }
    }

    #[test]
    fn deepseek_v32_tool_call_id_and_arguments_cover_nested_wide_and_missing() {
        use crate::small_map::count_lookups;

        let cap = crate::encoders::SMALL_OBJECT_MAX;
        fn ref_tool_call_id(tc: &Value) -> &str {
            tc.get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| tc.get("function")?.get("id")?.as_str())
                .unwrap_or("")
        }

        for (n, want_lin, want_hash) in [(cap, 1, 0), (cap + 1, 0, 1)] {
            let both_non_empty = padded_obj(
                &[
                    ("id", json!("top")),
                    ("function", padded_obj(&[("id", json!("nested"))], n)),
                ],
                n,
            );
            let (id, lin, hash) = count_lookups(|| tool_call_id(&both_non_empty));
            assert_eq!(id, ref_tool_call_id(&both_non_empty), "both n={n}");
            assert_eq!(id, "top", "top-level id wins over function.id at n={n}");
            assert_eq!((lin, hash), (want_lin, want_hash), "top id road n={n}");

            let nested_only = padded_obj(
                &[
                    ("id", json!("")),
                    ("function", padded_obj(&[("id", json!("nest"))], n)),
                ],
                n,
            );
            let (id, lin, hash) = count_lookups(|| tool_call_id(&nested_only));
            assert_eq!(id, ref_tool_call_id(&nested_only), "nested n={n}");
            assert_eq!(id, "nest");
            assert_eq!(
                (lin, hash),
                (want_lin * 3, want_hash * 3),
                "nested fallback road n={n}"
            );
        }

        let top_empty_nested = json!({"id": "top", "function": {"id": ""}});
        let null_top_nested = padded_obj(
            &[
                ("id", json!(null)),
                ("function", padded_obj(&[("id", json!("nest6"))], cap)),
            ],
            cap,
        );
        let non_obj_fn = json!({"id": "", "function": "not_an_object"});
        for tc in [
            top_empty_nested,
            null_top_nested,
            non_obj_fn,
            json!(null),
            json!([]),
        ] {
            assert_eq!(tool_call_id(&tc), ref_tool_call_id(&tc), "{tc:?}");
        }

        let msgs = [
            user("reorder"),
            padded_obj(
                &[
                    ("role", json!("assistant")),
                    ("content", json!("")),
                    (
                        "tool_calls",
                        json!([
                            padded_obj(
                                &[
                                    ("id", json!("")),
                                    (
                                        "function",
                                        padded_obj(
                                            &[
                                                ("id", json!("n1")),
                                                ("name", json!("f1")),
                                                ("arguments", json!("{\"a\":1}")),
                                            ],
                                            cap + 1,
                                        ),
                                    ),
                                ],
                                cap + 1,
                            ),
                            padded_obj(
                                &[
                                    ("id", json!("n2")),
                                    ("function", padded_obj(&[("name", json!("f2"))], cap + 1),),
                                ],
                                cap + 1,
                            ),
                        ]),
                    ),
                ],
                cap + 1,
            ),
            tool_result(Some("n2"), "res2"),
            tool_result(Some("n1"), "res1"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default())
            .expect("wide tool call reorder renders");
        assert!(out.contains("<result>res1</result>\n<result>res2</result>"));
        assert!(out.contains("invoke name=\"f1\""));
        assert!(out.contains("name=\"a\" string=\"false\">1<"));
        assert!(out.contains("<｜DSML｜invoke name=\"f2\">\n\n</｜DSML｜invoke>"));

        for n in [cap, cap + 1] {
            let missing_args = padded_obj(&[("name", json!("f"))], n);
            let null_args = padded_obj(&[("name", json!("f")), ("arguments", json!(null))], n);
            let str_args = padded_obj(
                &[("name", json!("f")), ("arguments", json!("{\"k\":\"v\"}"))],
                n,
            );
            let obj_args = padded_obj(&[("name", json!("f")), ("arguments", json!({"k": 2}))], n);
            assert_eq!(
                encode_arguments_to_dsml(&missing_args).unwrap(),
                "",
                "missing n={n}"
            );
            assert_eq!(
                encode_arguments_to_dsml(&null_args).unwrap(),
                "",
                "null n={n}"
            );
            assert!(
                encode_arguments_to_dsml(&str_args)
                    .unwrap()
                    .contains("name=\"k\" string=\"true\">v<"),
                "str n={n}"
            );
            assert!(
                encode_arguments_to_dsml(&obj_args)
                    .unwrap()
                    .contains("name=\"k\" string=\"false\">2<"),
                "obj n={n}"
            );
        }
    }

    #[test]
    fn thinking_drop_reorders_joined_runs_and_preserves_error_indices() {
        let split_by_developer = [
            user("first"),
            json!({
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "",
                "tool_calls": [
                    tool_call(Some("a"), "f1", "{}"),
                    tool_call(Some("b"), "f2", "{}"),
                ]
            }),
            tool_result(Some("b"), "rb"),
            json!({ "role": "developer", "content": "interlude" }),
            tool_result(Some("a"), "ra"),
            user("next"),
        ];
        let out = encode_messages(
            &split_by_developer,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
        )
        .unwrap();
        assert!(
            out.contains("<result>ra</result>\n<result>rb</result>"),
            "{out}"
        );

        let split_partial_repeated = [
            user("first"),
            json!({
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "",
                "tool_calls": [
                    tool_call(Some("a"), "f1", "{}"),
                    tool_call(Some("b"), "f2", "{}"),
                    tool_call(Some("c"), "f3", "{}"),
                    tool_call(Some("d"), "f4", "{}"),
                    tool_call(Some("a"), "f5", "{}"),
                    tool_call(Some("b"), "f6", "{}"),
                    tool_call(Some("c"), "f7", "{}"),
                ]
            }),
            tool_result(Some("d"), "rd"),
            json!({ "role": "developer", "content": "interlude" }),
            tool_result(Some("b"), "rb"),
            tool_result(Some("c"), "rc"),
            tool_result(Some("a"), "ra"),
            user("next"),
        ];
        let out = encode_messages(
            &split_partial_repeated,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
        )
        .unwrap();
        assert!(
            out.contains(
                "<result>ra</result>\n<result>rb</result>\n<result>rc</result>\n<result>rd</result>"
            ),
            "{out}"
        );

        let gap_at_offset_zero = [
            user("first"),
            json!({
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "",
                "tool_calls": [
                    tool_call(Some("a"), "f1", "{}"),
                    tool_call(Some("b"), "f2", "{}"),
                ]
            }),
            json!({ "role": "developer", "content": "interlude" }),
            tool_result(Some("b"), "rb"),
            user("next"),
        ];
        let err = encode_messages(
            &gap_at_offset_zero,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidToolMessages { index: 3, .. }),
            "{err}"
        );

        let gap_at_nonzero_offset = [
            user("first"),
            json!({
                "role": "assistant",
                "reasoning_content": "plan",
                "content": "",
                "tool_calls": [
                    tool_call(Some("a"), "f1", "{}"),
                    tool_call(Some("b"), "f2", "{}"),
                    tool_call(Some("c"), "f3", "{}"),
                    tool_call(Some("d"), "f4", "{}"),
                ]
            }),
            tool_result(Some("a"), "ra"),
            json!({ "role": "developer", "content": "interlude" }),
            tool_result(Some("d"), "rd"),
            user("next"),
        ];
        let err = encode_messages(
            &gap_at_nonzero_offset,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidToolMessages { index: 4, .. }),
            "{err}"
        );

        let anchor_after_dropped_developer = [
            user("first"),
            json!({ "role": "developer", "content": "interlude" }),
            user("middle"),
            tool_result(Some("a"), "ra"),
            user("next"),
        ];
        let err = encode_messages(
            &anchor_after_dropped_developer,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
        )
        .unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidToolMessages { index: 3, .. }),
            "{err}"
        );
    }

    #[test]
    fn excess_out_of_order_run_rejects_without_rendering_results() {
        std::thread::spawn(|| {
            assert_eq!(kept_prompt_scratch_capacity(), 0);
            let big = "r".repeat(32 * 1024);
            let msgs = [
                user("excess"),
                json!({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        tool_call(Some("c1"), "f1", "{}"),
                        tool_call(Some("c2"), "f2", "{}"),
                    ]
                }),
                tool_result(Some("c2"), &big),
                tool_result(Some("c1"), &big),
                tool_result(Some("extra"), &big),
            ];
            let err =
                encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
            assert!(matches!(err, DsEncodingError::NoToolCalls), "{err}");
            assert!(
                kept_prompt_scratch_capacity() < 4096,
                "excess run rendered tool results into scratch buffer: capacity={}",
                kept_prompt_scratch_capacity()
            );
        })
        .join()
        .unwrap();

        let n = 512;
        let calls: Vec<Value> = (1..=n)
            .map(|i| tool_call(Some(&format!("c{i}")), "f", "{}"))
            .collect();
        let mut msgs = vec![
            user("large excess"),
            json!({ "role": "assistant", "content": "", "tool_calls": calls }),
            tool_result(Some("c2"), "r2"),
            tool_result(Some("c1"), "r1"),
        ];
        for i in 3..=n {
            msgs.push(tool_result(Some(&format!("c{i}")), "r"));
        }
        msgs.push(tool_result(Some("extra"), "extra"));
        let err = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(matches!(err, DsEncodingError::NoToolCalls), "{err}");
    }

    #[test]
    fn invalid_tool_run_error_wording_covers_exhausted_ids() {
        let exhausted = [
            user("stale echoed id"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    tool_call(Some("a"), "f1", "{}"),
                    tool_call(Some("b"), "f2", "{}"),
                    tool_call(Some("c"), "f3", "{}"),
                ]
            }),
            tool_result(Some("c"), "r1"),
            tool_result(Some("c"), "r2"),
            tool_result(Some("c"), "r3"),
        ];
        let err =
            encode_messages(&exhausted, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidToolMessages { index: 3, .. }),
            "{err}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains(
                "matches no unanswered call among the preceding assistant's first 3 tool_calls"
            ),
            "{msg}"
        );
    }

    #[test]
    fn invalid_tool_run_error_omits_oversized_id() {
        let huge_id = "x".repeat(1024 * 1024);
        let oversized = [
            user("oversized id"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    tool_call(Some("a"), "f1", "{}"),
                    tool_call(Some(&huge_id), "f2", "{}"),
                ]
            }),
            tool_result(Some(&huge_id), "rx"),
        ];
        let err =
            encode_messages(&oversized, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidToolMessages { index: 2, .. }),
            "{err}"
        );
        let msg = err.to_string();
        assert!(
            msg.len() < 256,
            "diagnostic echoed oversized tool_call_id: len={}",
            msg.len()
        );
        assert!(
            msg.contains(
                "matches no unanswered call among the preceding assistant's first 1 tool_calls"
            ),
            "{msg}"
        );
    }

    #[test]
    fn leading_tool_message_returns_no_tool_calls() {
        let msgs = [tool_result(Some("a"), "ra")];
        let err = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(matches!(err, DsEncodingError::NoToolCalls), "{err}");
    }

    #[test]
    fn anchor_error_names_role_without_preceding_content() {
        let huge_content = "q".repeat(1024 * 1024);
        let msgs = [user(&huge_content), tool_result(Some("a"), "ra")];
        let err = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidToolMessages { index: 1, .. }),
            "{err}"
        );
        let msg = err.to_string();
        assert!(
            msg.len() < 256,
            "anchor error echoed preceding message content: len={}",
            msg.len()
        );
        assert!(
            msg.contains(
                "tool result follows a user message, not an assistant turn with tool_calls"
            ),
            "{msg}"
        );
        assert!(
            !msg.contains("qqqq"),
            "anchor error contained preceding message content"
        );
    }
}
