// Ported from the `encoding/encoding_dsv4.py` shipped with the DeepSeek V4
// checkpoints (deepseek-ai/DeepSeek-V4-Flash and -Flash-0731 on HF). The two
// revisions differ only in the reasoning-effort block, and the serving engine
// renders every V4 checkpoint with its own copy of the encoder, which carries
// the refreshed table: that table is the one here, whatever the checkpoint's
// own file says (the engine never reads it).
//
// Two rules follow DeepSeek's API instead of that script, on purpose. The
// first is where the assistant header (`<｜Assistant｜>` and its thinking
// token) goes. The script writes it after a user or developer message only;
// the engine's copy also writes it after a system message that ends the
// conversation or that an assistant message follows. The API writes it
// before every assistant message, whatever comes before it, and ends every
// prompt with it: after a final assistant message, and with no message at all
// (deepseek-recipe's V4 encoding, `dsv4.rs` L169 and L205-L213 at
// c925f6e495). This encoder writes it there too, except that a task output
// opens with its task's token, as the script writes it (the gateway's
// requests name no task). Of the 77,141 requests deepseek-v4-pro accepted on
// a grid of 2,963 message sequences in 30 variants (2026-12-15/16), 36,411
// take a header where the script writes none. The 920 whose only difference
// from the API's prompt is such a header render it exactly under this rule,
// where none did under the script's. Live with thinking off (2026-12-15),
// `[user, assistant]` and `[assistant, user]` count 9 tokens and `[user,
// assistant, assistant, user]` 18, where the script's prompts count 7, 7 and
// 16. See `opens_a_turn`.
//
// The second is the order of the messages. The API moves the system messages
// to the start and joins adjacent user messages before it renders
// (deepseek-recipe's V4 `normalize_messages`, the first step of its render,
// `dsv4.rs` L121 and L221-L232 at c925f6e495); the script and the engine's
// copy of it render each message where it stands. This encoder moves them as
// the API does, except where a conversation keeps its order. Live,
// deepseek-v4-pro counts `[system "SYS1 json", user "USR2 json", system "SYS3
// json", user "USR4 json"]` as 22 prompt tokens, the count of the moved
// render (21 in place), and `[user "USER1 json", user ""]` as 7, one user
// message's, where the script's join of the two counts 8 (2026-12-15/16). See
// `system_messages_first`.

use std::{borrow::Cow, fmt::Write as _};

use serde_json::Value;

// `DsEncodingError` lives in `deepseek_common` (one type for the three
// renderers) and is re-exported here unchanged: it is part of this module's
// public API (returned from `encode_messages`), and `pub(super)` items are
// only reachable within `encoders` on their own.
pub use super::deepseek_common::DsEncodingError;
// Reuse the public ThinkingMode enum from the V3.2 module to keep the
// "thinking" / "chat" mode invariant identical across DeepSeek versions.
pub use super::deepseek_v32::ThinkingMode;
// The message read, message-shape preprocessing, drop-thinking, DSML argument
// rendering, the tools template and the tools-and-response-format section are
// the V4.1 renderer's too, apart from the tag strings; see `deepseek_common`
// for the shared implementation and its own doc comments.
use super::{
    deepseek_common::{
        after_last_user, at_or_after_last_user, drop_thinking_messages, encode_arguments_to_dsml,
        find_last_user_index, merge_tool_messages, push_tools_and_response_format,
        render_system_message, render_v4_tools_template, sort_tool_results_by_call_order,
        task_sp_token, text, to_json, tool_schemas, DsmlTags, IncomingBlocks, Turn, KEPT_ROLES,
    },
    truthy, RendererProfile,
};
use crate::{
    chat_template::{ChatTemplateContentFormat, ThinkingKeyName, ThinkingToggle},
    traits::RendererCapabilities,
};

/// The effort names the renderer takes as levels, as DeepSeek's API reads
/// them: the encoder's own `low`, `high` and `max` (the keys of its effort
/// table), and the names the API accepts for compatibility, `minimal` as
/// `low`, `medium` and `xhigh` as `high`
/// (<https://api-docs.deepseek.com/api/create-chat-completion/>) and `ultra`
/// as `max` (the API's list of accepted values names it; its prompt is
/// `max`'s).
const NATIVE_EFFORT_VALUES: &[&str] =
    &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"];

/// What this renderer answers around a render (see [`RendererProfile`]).
pub(crate) const PROFILE: RendererProfile = RendererProfile {
    // One string per message: the encoder reads a message's content as text
    // and has no reading of a part list (V4.1's flattens one itself), so the
    // gateway joins a message's text parts before the render, whatever
    // format a chat template the checkpoint ships would take.
    content_format: Some(ChatTemplateContentFormat::String),
    // Thinking defaults ON like the engine's own server: `thinking: false`,
    // its `enable_thinking` alias or `reasoning_effort: "none"` turns it off.
    thinking_toggle: ThinkingToggle::DefaultOn,
    thinking_key_name: Some(ThinkingKeyName::Thinking),
    native_effort_values: NATIVE_EFFORT_VALUES,
    // `reasoning_effort` is read as DeepSeek's API reads it: `"none"` is chat
    // mode, every level (`"minimal"` included, which the API maps to `low`)
    // keeps thinking on. Declaring the off word keeps the gateway's parser
    // arming on that rule.
    native_effort_off_values: &["none"],
    // `<｜Assistant｜><think>` ends the prompt when thinking is on.
    think_in_prefill: true,
    // The shim reads the engine's `enable_thinking` alias too. The encoder
    // moves a system message after the first to the start, as DeepSeek's API
    // does (`system_messages_first`); where a conversation keeps its order it
    // writes one as bare text with no role marker, and the assistant header
    // after it only when it ends the conversation or an assistant message
    // follows, as after any other message (`render_turn_open`). On the
    // Messages path the gateway renders a system message sent after the first
    // as a user turn, which sets the text off from the turn before it (a role
    // marker of its own after an assistant turn, a blank line inside a user
    // turn).
    capabilities: RendererCapabilities {
        enable_thinking_alias: true,
        leading_system_only: true,
        ..RendererProfile::NO_CAPABILITIES
    },
    thinking_mode: None,
};

/// Reasoning effort for the V4 prompt prefix: the levels of the table the
/// serving engine's copy of the encoder renders (`low` writes no prefix,
/// `high` the text the checkpoint's original file reserved for `max`, `max`
/// the refreshed, stronger one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

/// Parameters for [`encode_messages`].
///
/// `context` is intentionally omitted: SMG always renders from scratch, so
/// the Python default of `context=None` always applies.
#[derive(Debug, Clone, Copy)]
pub struct EncodeParams {
    pub add_default_bos_token: bool,
    pub drop_thinking: bool,
    pub reasoning_effort: Option<ReasoningEffort>,
}
impl Default for EncodeParams {
    fn default() -> Self {
        Self {
            add_default_bos_token: true,
            drop_thinking: true,
            reasoning_effort: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Special-token constants: the family's shared ones come from `deepseek_common`
// (re-exported under this renderer's path), this version's own follow. Copied
// verbatim from the Python source.
// ---------------------------------------------------------------------------
pub use super::deepseek_common::{
    BOS_TOKEN, DSML_TOKEN, EOS_TOKEN, THINKING_END_TOKEN, THINKING_START_TOKEN,
};
use super::{
    deepseek_common::{
        mark_grounding_tokens, ASSISTANT, BOS, DSML, EOS, LATEST_REMINDER, THINKING_END,
        THINKING_START, USER,
    },
    marks,
};
const TOOL_CALLS_BLOCK_NAME: &str = "tool_calls";
/// V4's DSML tag strings: bare `invoke`/`parameter`, no leading space. The
/// V4.1 renderer builds its own `DsmlTags` with a leading space on each and
/// passes it to the same shared [`encode_arguments_to_dsml`].
const DSML_TAGS: DsmlTags = DsmlTags {
    invoke: "invoke",
    parameter: "parameter",
};

// ---------------------------------------------------------------------------
// Templates
// ---------------------------------------------------------------------------
// Original `max` prefix; the 0731 refresh reuses this exact text for `high`.
const REASONING_EFFORT_ABSOLUTE_MAXIMUM: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\nYou MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\nExplicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";
const REASONING_EFFORT_BEYOND_MAXIMUM: &str = "Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.\nYou MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\nDo not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

/// Mirrors V4's `TOOLS_TEMPLATE`: the V4 family's text with this dialect's
/// block name (`tool_calls`, not `function_calls` like V3.2) and bare tags.
fn render_tools(tools: &[&Value]) -> String {
    render_v4_tools_template(TOOL_CALLS_BLOCK_NAME, &DSML_TAGS, &tool_schemas(tools))
}

// ---------------------------------------------------------------------------
// render_message — direct port of the V4 Python function with the same name:
// the message read into its parts (the family's `Turn`), one function per
// role for the arms of its `match role`, and the turn opener after it.
// ---------------------------------------------------------------------------
fn render_message(
    index: usize,
    messages: &[Value],
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    reasoning_effort: Option<ReasoningEffort>,
    add_generation_prompt: bool,
) -> Result<String, DsEncodingError> {
    let turn = Turn::read(index, messages)?;
    let last_user_idx = find_last_user_index(messages);
    let mut prompt = String::new();

    if index == 0 {
        push_reasoning_effort(&mut prompt, thinking_mode, reasoning_effort);
    }

    match turn.role {
        "system" => render_system_message(&mut prompt, &turn, render_tools),
        "developer" => render_developer(&mut prompt, &turn)?,
        "user" => render_user(&mut prompt, turn.msg, turn.content),
        "latest_reminder" => {
            prompt.push_str(LATEST_REMINDER);
            prompt.push_str(turn.content);
        }
        "tool" => {
            return Err(DsEncodingError::UnmergedToolRole(index));
        }
        "assistant" => {
            // prev_has_task: if previous message had a task, this is a task
            // output (no thinking).
            let prev_has_task = index >= 1
                && messages[index - 1].get("task").is_some()
                && !messages[index - 1]
                    .get("task")
                    .map(Value::is_null)
                    .unwrap_or(true);
            // The turn's thinking goes out: thinking mode, the previous
            // message gave no task (a task output has no thinking), and the
            // thinking is kept (not dropped, or after the last user message).
            let emits_thinking = thinking_mode == ThinkingMode::Thinking
                && !prev_has_task
                && (!drop_thinking || after_last_user(index, last_user_idx));
            // No message before this one to write its header (DeepSeek's
            // API; see `opens_a_turn`).
            if index == 0 {
                push_assistant_header(&mut prompt, emits_thinking);
            }
            render_assistant(&mut prompt, &turn, emits_thinking);
        }
        other => return Err(DsEncodingError::UnknownRole(other.to_string())),
    }

    render_turn_open(
        &mut prompt,
        messages,
        &turn,
        thinking_mode,
        drop_thinking,
        last_user_idx,
        add_generation_prompt,
    )?;
    Ok(prompt)
}

/// The reasoning-effort prefix at the start of the prompt: thinking mode
/// only, the table the engine's copy of the encoder renders for every V4
/// checkpoint.
fn push_reasoning_effort(
    prompt: &mut String,
    thinking_mode: ThinkingMode,
    reasoning_effort: Option<ReasoningEffort>,
) {
    if thinking_mode != ThinkingMode::Thinking {
        return;
    }
    match reasoning_effort {
        Some(ReasoningEffort::High) => prompt.push_str(REASONING_EFFORT_ABSOLUTE_MAXIMUM),
        Some(ReasoningEffort::Max) => prompt.push_str(REASONING_EFFORT_BEYOND_MAXIMUM),
        None | Some(ReasoningEffort::Low) => {}
    }
}

/// The assistant header: the assistant token, then the thinking token that
/// opens the turn's thinking when it goes out, or closes it at once.
fn push_assistant_header(prompt: &mut String, opens_thinking: bool) {
    prompt.push_str(ASSISTANT);
    prompt.push_str(if opens_thinking {
        THINKING_START
    } else {
        THINKING_END
    });
}

/// A developer message: the user token, its content, then the tools and
/// the response format it carries; an empty one is refused.
fn render_developer(prompt: &mut String, turn: &Turn<'_>) -> Result<(), DsEncodingError> {
    let content = turn.developer_content()?;
    let mut content_developer = String::new();
    content_developer.push_str(USER);
    content_developer.push_str(content);
    push_tools_and_response_format(
        &mut content_developer,
        turn.tools.as_deref(),
        turn.response_format,
        render_tools,
    );
    prompt.push_str(&content_developer);
    Ok(())
}

/// A user message: the user token, then its content blocks (tool results
/// mixed with text) joined, or its plain content.
fn render_user(prompt: &mut String, msg: &Value, content: &str) {
    prompt.push_str(USER);
    // Handle content blocks (tool results mixed with text)
    if let Some(content_blocks) = msg.get("content_blocks").and_then(|v| v.as_array()) {
        let mut parts: Vec<String> = Vec::with_capacity(content_blocks.len());
        for block in content_blocks {
            let block_type = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match block_type {
                "text" => {
                    let text = block.get("text").and_then(|v| v.as_str()).unwrap_or("");
                    parts.push(text.to_string());
                }
                "tool_result" => {
                    let tool_content = render_tool_result_content(block.get("content"));
                    parts.push(format!("<tool_result>{tool_content}</tool_result>"));
                }
                other => parts.push(format!("[Unsupported {other}]")),
            }
        }
        prompt.push_str(&parts.join("\n\n"));
    } else {
        prompt.push_str(content);
    }
}

/// A tool result's content as text: its text parts joined (another part
/// kind named as unsupported), a string as it is, any other JSON as JSON,
/// nothing for none.
fn render_tool_result_content(content: Option<&Value>) -> String {
    match content {
        Some(Value::Array(items)) => {
            let mut text_parts: Vec<String> = Vec::with_capacity(items.len());
            for b in items {
                let bt = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if bt == "text" {
                    text_parts.push(
                        b.get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                    );
                } else {
                    text_parts.push(format!("[Unsupported {bt}]"));
                }
            }
            text_parts.join("\n\n")
        }
        Some(Value::String(s)) => s.clone(),
        Some(other) => to_json(other),
        None => String::new(),
    }
}

/// An assistant message: its thinking (reasoning and the thinking end
/// token) when the turn keeps it (`emits_thinking`), its content, its tool
/// calls as a DSML block, and the EOS token unless the message says
/// otherwise.
fn render_assistant(prompt: &mut String, turn: &Turn<'_>, emits_thinking: bool) {
    let mut thinking_part = String::new();
    let mut tc_content = String::new();
    if let Some(tcs) = turn.tool_calls.as_deref() {
        let mut tc_list = Vec::with_capacity(tcs.len());
        for tc in tcs {
            let name = tc.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let arguments = tc.get("arguments").unwrap_or(&Value::Null);
            let args = encode_arguments_to_dsml(arguments, &DSML_TAGS);
            tc_list.push(format!(
                "<{DSML}{invoke} name=\"{name}\">\n{args}\n</{DSML}{invoke}>",
                invoke = DSML_TAGS.invoke,
            ));
        }
        let joined = tc_list.join("\n");
        let _ = write!(
            tc_content,
            "\n\n<{DSML}{TOOL_CALLS_BLOCK_NAME}>\n{joined}\n</{DSML}{TOOL_CALLS_BLOCK_NAME}>"
        );
    }
    if emits_thinking {
        thinking_part.push_str(&mark_grounding_tokens(turn.reasoning_content));
        thinking_part.push_str(THINKING_END);
    }
    prompt.push_str(&thinking_part);
    prompt.push_str(&mark_grounding_tokens(turn.content));
    prompt.push_str(&tc_content);
    if !turn.wo_eos() {
        prompt.push_str(EOS);
    }
}

/// The transition tokens after a message, by what follows it: nothing
/// before a message that is neither the assistant's nor a latest reminder;
/// a task's token (an action task after the assistant token and the
/// thinking token); otherwise the assistant header where it opens a turn
/// ([`opens_a_turn`]), with the thinking token that opens or closes the
/// turn's thinking.
fn render_turn_open(
    prompt: &mut String,
    messages: &[Value],
    turn: &Turn<'_>,
    thinking_mode: ThinkingMode,
    drop_thinking: bool,
    last_user_idx: Option<usize>,
    add_generation_prompt: bool,
) -> Result<(), DsEncodingError> {
    let index = turn.index;
    // Append transition tokens based on what follows.
    let next_role = messages.get(index + 1).map(|next| text(next, "role"));
    if next_role.is_some_and(|role| !matches!(role, "assistant" | "latest_reminder")) {
        return Ok(());
    }

    let task = turn
        .msg
        .get("task")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    if let Some(task) = task {
        let sp_token =
            task_sp_token(task).ok_or_else(|| DsEncodingError::InvalidTask(task.to_string()))?;
        if task == "action" {
            // Action task: append Assistant + thinking token + action sp token.
            push_assistant_header(prompt, thinking_mode == ThinkingMode::Thinking);
            prompt.push_str(sp_token);
        } else {
            // Non-action tasks: append task sp token directly after the message.
            prompt.push_str(sp_token);
        }
    } else if opens_a_turn(turn, next_role, add_generation_prompt) {
        // The turn's thinking opens in thinking mode where it is kept: the
        // thinking-drop is off, or the turn follows the last user message.
        push_assistant_header(
            prompt,
            thinking_mode == ThinkingMode::Thinking
                && (!drop_thinking || at_or_after_last_user(index, last_user_idx)),
        );
    }
    Ok(())
}

/// Whether the assistant header follows `turn`, a message that names no
/// task, given the role of the message after it (`None` at the end of the
/// conversation): as DeepSeek's API writes it, not as the checkpoint's
/// script does (see the module header).
///
/// - Before an assistant message, after a user, developer, system or
///   assistant message: the script writes it after the first two only, the
///   API after any message.
/// - At the end of the conversation (the generation header), after a user,
///   developer or system message, and after an assistant message unless the
///   caller asks for no generation prompt or the message is continued
///   (`wo_eos`). The API ends every prompt with the header except a prefix
///   continuation; the script writes none after an assistant message.
/// - Around a latest reminder, the script's rule: the header goes before a
///   reminder after a user or developer message, and never after one, so an
///   assistant message after a reminder takes no header of its own (the
///   reminder stands inside the turn whose header came before it). The
///   gateway's requests carry no such role, so the script's rule stays;
///   deepseek-recipe's encoding, which takes the role, writes the header
///   after a reminder.
fn opens_a_turn(turn: &Turn<'_>, next_role: Option<&str>, add_generation_prompt: bool) -> bool {
    if turn.role == "latest_reminder" {
        return false;
    }
    match next_role {
        Some("assistant") => true,
        Some("latest_reminder") => matches!(turn.role, "user" | "developer"),
        Some(_) => false,
        None => turn.role != "assistant" || (add_generation_prompt && !turn.wo_eos()),
    }
}

// ---------------------------------------------------------------------------
// The API's order: the system messages first, adjacent user messages joined
// ---------------------------------------------------------------------------

/// The conversation in the order DeepSeek's API renders it (the module
/// header's second rule): the system messages go to the start, and then
/// adjacent user messages of text become one, a blank line between their
/// non-empty texts.
///
/// The system messages become one, the first of them, with the non-empty
/// texts of all of them in order, a blank line apart, and the first's own
/// tools and response format (the shim puts the request's there): the API
/// writes every system text and then the tool list and the response format,
/// where this encoder writes a system message after the first as bare text
/// glued to the text before it, and after the first one's tools. An empty
/// system message leaves nothing, as the API drops it.
///
/// A conversation keeps its order where:
/// - a system message is more than text: a list of parts (which may carry
///   media), a task, or, on one after the first, a response format or any
///   `tools` that is not `null` (an empty list too keeps the thinking history,
///   see [`declares_tools`]);
/// - a message that names a task stands next to a system message that leaves
///   its place: the message after a task decides whether its token is
///   written, an assistant message right after it is its output, and the
///   merge of the turns takes a user message into the user message before it,
///   its task lost;
/// - a tool message follows a system message that leaves its place, with
///   only user and system messages between them: the move would put its
///   result in one turn with the results before the system message, and this
///   encoder writes a turn's results in the order of their calls, so the
///   prompt would no longer hold them where `tool_results_in_call_order`
///   says (the API refuses a system message among the results of a call, as
///   the gateway's validation does for a DeepSeek model);
/// - the caller writes a continued message's text after a render that ends
///   with no header after a final assistant message (`headerless_prefix`, a
///   continuation in thinking mode), and the move would leave an assistant
///   message last: the text would follow that message's end token, where in
///   place the final system message takes the header.
///
/// Copies no message: a conversation that keeps its order is returned as it
/// came, and one that moves is rearranged in place, a joined text growing the
/// text it joins.
fn system_messages_first(mut messages: Vec<Value>, headerless_prefix: bool) -> Vec<Value> {
    if !reorders(&messages, headerless_prefix) {
        return messages;
    }
    // The messages that stay are packed at the front of the list, in order;
    // the places behind them hold what was taken out.
    let mut system: Option<Value> = None;
    let mut kept = 0;
    let mut last_kept_is_user = false;
    for index in 0..messages.len() {
        let role = text(&messages[index], "role");
        let (is_system, is_user) = (role == "system", role == "user");
        if is_system {
            let message = std::mem::take(&mut messages[index]);
            match &mut system {
                Some(first) => push_paragraph(first, text(&message, "content")),
                None => system = Some(message),
            }
        } else if is_user && last_kept_is_user && joins(&messages[kept - 1], &messages[index]) {
            let message = std::mem::take(&mut messages[index]);
            push_paragraph(&mut messages[kept - 1], text(&message, "content"));
        } else {
            messages.swap(kept, index);
            kept += 1;
            last_kept_is_user = is_user;
        }
    }
    messages.truncate(kept);
    if let Some(system) = system {
        messages.insert(0, system);
    }
    messages
}

/// Whether [`system_messages_first`] changes `messages`, read without
/// changing them: a system message stands after another message, or two
/// user messages of text stand side by side once the system messages have
/// gone, and the conversation does not keep its order. The first read takes
/// each message's role alone; the rules that keep the order are read only
/// for a conversation the move would change.
fn reorders(messages: &[Value], headerless_prefix: bool) -> bool {
    let mut changes = false;
    let mut system_seen = false;
    // The last message that stays, and its role.
    let mut previous: Option<(&Value, &str)> = None;
    for message in messages {
        let role = text(message, "role");
        if role == "system" {
            changes |= system_seen || previous.is_some();
            system_seen = true;
            continue;
        }
        if let Some((previous, "user")) = previous {
            changes |= role == "user" && joins(previous, message);
        }
        previous = Some((message, role));
    }
    changes && !keeps_its_order(messages, headerless_prefix)
}

/// Whether a conversation the move would change keeps its order, by the
/// rules [`system_messages_first`] lists.
fn keeps_its_order(messages: &[Value], headerless_prefix: bool) -> bool {
    let mut system_seen = false;
    // The last message that stays and its role, whether a system message left
    // its place since it, and whether one left its place with only user
    // messages since (the turn a tool result would join).
    let mut previous: Option<(&Value, &str)> = None;
    let mut left_since_previous = false;
    let mut system_left = false;
    for message in messages {
        let role = text(message, "role");
        if role == "system" {
            let more_than_text = text_content(message).is_none()
                || names_a_task(message)
                || (system_seen
                    && (declares_tools(message)
                        || message.get("response_format").is_some_and(truthy)));
            if more_than_text {
                return true;
            }
            system_seen = true;
            left_since_previous |= previous.is_some();
            system_left |= previous.is_some();
            continue;
        }
        let a_task_beside_the_move = left_since_previous
            && (names_a_task(message)
                || previous.is_some_and(|(previous, _)| names_a_task(previous)));
        if a_task_beside_the_move {
            return true;
        }
        match role {
            "tool" if system_left => return true,
            "user" => {}
            _ => system_left = false,
        }
        previous = Some((message, role));
        left_since_previous = false;
    }
    // System messages that leave their place end the conversation: the move
    // would leave the message before them last, a task's message, or an
    // assistant message the caller's prefix would follow with no header.
    left_since_previous
        && previous.is_some_and(|(previous, role)| {
            names_a_task(previous) || (headerless_prefix && role == "assistant")
        })
}

/// Whether `message` joins `previous`, the message that stays before it: two
/// user messages of text that name no task (the merge of the turns keeps a
/// user message after one that names a task apart, as the script does, and
/// the join would lose the second one's).
fn joins(previous: &Value, message: &Value) -> bool {
    let text_user = |message: &Value| {
        text(message, "role") == "user" && text_content(message).is_some() && !names_a_task(message)
    };
    text_user(message) && text_user(previous)
}

/// Whether `message` names a task: any `task` that is not `null`, as the
/// merge of the turns and an assistant message after it read one.
fn names_a_task(message: &Value) -> bool {
    message.get("task").is_some_and(|task| !task.is_null())
}

/// Whether `message` declares tools for the thinking history: any `tools`
/// that is not `null`, an empty list too, keeps the thinking of every
/// message (`render_messages`), whether or not the turn writes a tools block.
fn declares_tools(message: &Value) -> bool {
    message.get("tools").is_some_and(|tools| !tools.is_null())
}

/// A message's text as the API reads it: its content string, empty when the
/// content is `null` or absent; `None` for a list of parts.
fn text_content(message: &Value) -> Option<&str> {
    match message.get("content") {
        None | Some(Value::Null) => Some(""),
        Some(Value::String(content)) => Some(content),
        Some(_) => None,
    }
}

/// `paragraph` after the text of `message`, a blank line between them when
/// both have text: an empty paragraph adds nothing.
fn push_paragraph(message: &mut Value, paragraph: &str) {
    if paragraph.is_empty() {
        return;
    }
    let Some(message) = message.as_object_mut() else {
        return;
    };
    match message.get_mut("content") {
        Some(Value::String(content)) => {
            if !content.is_empty() {
                content.push_str("\n\n");
            }
            content.push_str(paragraph);
        }
        // No content (`null` or absent): the paragraph is all of it.
        _ => {
            message.insert("content".to_owned(), Value::String(paragraph.to_owned()));
        }
    }
}

// ---------------------------------------------------------------------------
// encode_messages — public entry point
// ---------------------------------------------------------------------------
// Preprocessing (merge tool messages, sort tool results, drop-thinking) now
// lives in `deepseek_common`, shared with the upcoming V4.1 renderer; see
// that module for `merge_tool_messages`, `sort_tool_results_by_call_order`
// and `drop_thinking_messages`, all used unchanged below.

/// Encode a list of OpenAI-style messages into a DeepSeek V4 prompt string.
///
/// The signature mirrors the Python `encode_messages` function;
/// `context` is omitted because SMG always renders from scratch.
///
/// The messages render in DeepSeek's API's order: the system messages first,
/// adjacent user messages joined (the module header's second rule).
///
/// The prompt ends as DeepSeek's API ends it: with the generation header,
/// after a final assistant message too and alone in an empty conversation.
/// A final message that names a task ends with its task's token instead, and
/// a continued final assistant message (`wo_eos`) with its own text. A caller
/// that wants a finished conversation as the checkpoint's script ends it, a
/// final assistant message closed with nothing after it (a training sample,
/// say), strips the trailing header, or renders through the tokenizer's
/// `apply_chat_template` with `add_generation_prompt: false`.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "public API mirrors the documented Rust signature with a borrow"
)]
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
) -> Result<String, DsEncodingError> {
    render_messages(Cow::Borrowed(messages), thinking_mode, params, true, false)
        .map(|marked| marks::strip(&marked).into_owned())
}

/// [`encode_messages`] with the renderer's own control tokens marked (see
/// `marks`): the form the tokenizer wrapper encodes by segments, so that a
/// control-token spelling typed in a message stays text. Request strings
/// lose any mark a client wrote into them first.
///
/// `add_generation_prompt` is the request's flag. `true` ends the prompt
/// as [`encode_messages`] does. `false` keeps the checkpoint's script's
/// ending where the script writes no header: a final assistant message
/// closed with nothing after it, and BOS alone for an empty conversation.
/// The header after a final user, developer or system message is written
/// either way, as the engines' encoders write it whatever the request asks.
///
/// `prefix_follows` says the caller writes a continued final assistant
/// message's text after the render (the shim's `appends_prefix`). Where the
/// render then writes no header after a final assistant message
/// (`add_generation_prompt` false), a conversation keeps its order if moving
/// its system messages first would leave an assistant message last
/// (`system_messages_first`).
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "borrows `params` as `encode_messages` does"
)]
pub(crate) fn render_messages(
    messages: Cow<'_, [Value]>,
    thinking_mode: ThinkingMode,
    params: &EncodeParams,
    add_generation_prompt: bool,
    prefix_follows: bool,
) -> Result<String, DsEncodingError> {
    // The engine's renderer hands the conversation to this encoder with a
    // `developer` message as written (its developer-to-system rewrite belongs
    // to its template path, which this encoder never takes), so the vendor
    // encoding's own rules apply: dropped before the last user turn with the
    // thinking, a user turn otherwise.
    // A conversation the caller already copied (the shim's, with the tools
    // and the response format on its leading system message) is moved, not
    // copied again.
    let messages = match messages {
        Cow::Owned(messages) => marks::into_without_marks(messages),
        Cow::Borrowed(messages) => marks::without_marks(messages).into_owned(),
    };
    // The API's order, its render's first step, read on the request's text
    // as this encoder renders it (without marks).
    let messages = system_messages_first(messages, prefix_follows && !add_generation_prompt);
    // Preprocess: merge tool messages and sort tool results.
    let merged = merge_tool_messages(messages, IncomingBlocks::Rebuilt);
    let mut full_messages = sort_tool_results_by_call_order(merged);
    let mut prompt = if params.add_default_bos_token {
        BOS.to_string()
    } else {
        String::new()
    };
    // Resolve drop_thinking: if any message has tools defined, never drop.
    let mut effective_drop_thinking = params.drop_thinking;
    if full_messages.iter().any(declares_tools) {
        effective_drop_thinking = false;
    }
    if thinking_mode == ThinkingMode::Thinking && effective_drop_thinking {
        let last_user_idx = find_last_user_index(&full_messages);
        full_messages = drop_thinking_messages(full_messages, last_user_idx, KEPT_ROLES);
    }
    if full_messages.is_empty() && add_generation_prompt {
        // No message to follow: the effort prefix and the generation header
        // alone, as DeepSeek's API writes them (the script writes BOS alone).
        push_reasoning_effort(&mut prompt, thinking_mode, params.reasoning_effort);
        push_assistant_header(&mut prompt, thinking_mode == ThinkingMode::Thinking);
    }
    for idx in 0..full_messages.len() {
        prompt.push_str(&render_message(
            idx,
            &full_messages,
            thinking_mode,
            effective_drop_thinking,
            params.reasoning_effort,
            add_generation_prompt,
        )?);
    }
    Ok(prompt)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        super::{
            deepseek_common::{
                object_arguments_render_one_parameter_per_key_through, ASSISTANT_SP_TOKEN,
                LATEST_REMINDER_SP_TOKEN, USER_SP_TOKEN,
            },
            tool_results_in_call_order,
        },
        *,
    };
    use crate::traits::ToolTurn;

    // The task tokens as the recorded prompts spell them, independent of
    // `task_sp_token`.
    const TASK_ACTION: &str = "<｜action｜>";
    const TASK_QUERY: &str = "<｜query｜>";
    fn user(text: &str) -> Value {
        json!({ "role": "user", "content": text })
    }
    #[test]
    fn one_turn_user_chat_mode() {
        let msgs = [user("Hello")];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        let expected =
            format!("{BOS_TOKEN}{USER_SP_TOKEN}Hello{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}");
        assert_eq!(out, expected);
    }
    #[test]
    fn one_turn_user_thinking_mode() {
        let msgs = [user("Hello")];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        let expected =
            format!("{BOS_TOKEN}{USER_SP_TOKEN}Hello{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}");
        assert_eq!(out, expected);
    }

    #[test]
    fn effort_levels_render_the_engines_table() {
        // The table the serving engine's copy of the encoder renders for
        // every V4 checkpoint: `low` and no effort write nothing, `high` the
        // text the checkpoint's original file reserved for `max`, `max` the
        // refreshed, stronger one; nothing outside thinking mode.
        let msgs = [user("Hello")];
        for (effort, expected_prefix) in [
            (None, None),
            (Some(ReasoningEffort::Low), None),
            (
                Some(ReasoningEffort::High),
                Some(REASONING_EFFORT_ABSOLUTE_MAXIMUM),
            ),
            (
                Some(ReasoningEffort::Max),
                Some(REASONING_EFFORT_BEYOND_MAXIMUM),
            ),
        ] {
            let params = EncodeParams {
                reasoning_effort: effort,
                ..EncodeParams::default()
            };
            let out = encode_messages(&msgs, ThinkingMode::Thinking, &params).unwrap();
            match expected_prefix {
                Some(prefix) => assert!(
                    out.starts_with(&format!("{BOS_TOKEN}{prefix}")),
                    "effort {effort:?}: {:?}",
                    &out[..120.min(out.len())]
                ),
                None => assert!(!out.contains("Reasoning Effort"), "effort {effort:?}"),
            }
            let out_chat = encode_messages(&msgs, ThinkingMode::Chat, &params).unwrap();
            assert!(
                !out_chat.contains("Reasoning Effort"),
                "effort {effort:?} outside thinking mode"
            );
        }
        assert_eq!(
            PROFILE.native_effort_values,
            &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
        );
    }

    #[test]
    fn quick_instruction_action_token() {
        // A user message tagged with `task: "action"` triggers the action
        // quick-instruction sequence: ASSISTANT_SP + thinking-end + ACTION token.
        let msgs = [json!({
            "role": "user",
            "content": "Take some action",
            "task": "action",
        })];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        let expected = format!(
            "{BOS_TOKEN}{USER_SP_TOKEN}Take some action{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}{TASK_ACTION}"
        );
        assert_eq!(out, expected);
        // Same in thinking mode but uses thinking-start.
        let out_t =
            encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert!(out_t.contains(&format!(
            "{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}{TASK_ACTION}"
        )));
    }
    #[test]
    fn quick_instruction_query_token() {
        // Non-action quick-instruction tasks just append the task token.
        let msgs = [json!({
            "role": "user",
            "content": "What is X?",
            "task": "query",
        })];
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        let expected = format!("{BOS_TOKEN}{USER_SP_TOKEN}What is X?{TASK_QUERY}");
        assert_eq!(out, expected);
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
        // V4 wraps in `<｜DSML｜tool_calls>` (not `function_calls` like V3.2).
        assert!(out.contains(&format!("<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>")));
        assert!(out.contains(&format!("<{DSML_TOKEN}invoke name=\"search\">")));
        assert!(out.contains(&format!(
            "<{DSML_TOKEN}parameter name=\"query\" string=\"true\">deepseek</{DSML_TOKEN}parameter>"
        )));
        assert!(out.contains(&format!(
            "<{DSML_TOKEN}parameter name=\"limit\" string=\"false\">5</{DSML_TOKEN}parameter>"
        )));
        // The call closes the message, and the generation header follows.
        assert!(out.ends_with(&format!(
            "</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>{EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
        )));
    }
    #[test]
    fn object_form_tool_call_arguments_render_params() {
        object_arguments_render_one_parameter_per_key_through(
            |msgs| encode_messages(msgs, ThinkingMode::Chat, &EncodeParams::default()),
            "parameter",
        );
    }
    /// A system message after the first goes to the start, as DeepSeek's API
    /// renders the conversation (the module header's second rule): the
    /// system messages become one, a blank line between their texts, and the
    /// user turns stay where they are. The same messages as user turns, what
    /// the gateway's Messages path renders for a `leading_system_only`
    /// renderer, stay in place, each joined to the user turn before it by a
    /// blank line.
    #[test]
    fn a_system_message_after_the_first_goes_to_the_start() {
        let system = |text: &str| json!({ "role": "system", "content": text });
        let assistant = json!({ "role": "assistant", "content": "A" });
        let sent = [
            system("S"),
            user("Task"),
            system("Env"),
            assistant.clone(),
            user("Q2"),
            system("Note"),
        ];
        let out = encode_messages(&sent, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}S\n\nEnv\n\nNote{USER_SP_TOKEN}Task{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}A\
                 {EOS_TOKEN}{USER_SP_TOKEN}Q2{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );

        let as_user_turns = [
            system("S"),
            user("Task"),
            user("Env"),
            assistant,
            user("Q2"),
            user("Note"),
        ];
        let out = encode_messages(
            &as_user_turns,
            ThinkingMode::Thinking,
            &EncodeParams::default(),
        )
        .unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}S{USER_SP_TOKEN}Task\n\nEnv{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}A{EOS_TOKEN}\
                 {USER_SP_TOKEN}Q2\n\nNote{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
    }

    /// A system message that ends the conversation joins the first one, and
    /// the user turn writes the header, in both modes: DeepSeek's API's
    /// prompt (deepseek-recipe's V4 render; Bellwether's `text-system-last`),
    /// where the engine's copy of the encoder glues the note to the user's
    /// text and writes the header after it.
    #[test]
    fn a_trailing_system_message_joins_the_first() {
        let msgs = [
            json!({ "role": "system", "content": "You are a terse assistant." }),
            user("Hello."),
            json!({ "role": "system", "content": "Answer in French." }),
        ];
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let out = encode_messages(&msgs, mode, &EncodeParams::default()).unwrap();
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}You are a terse assistant.\n\nAnswer in French.{USER_SP_TOKEN}Hello.\
                     {ASSISTANT_SP_TOKEN}{think}"
                )
            );
        }
    }

    /// The neighbours of the trailing case (Bellwether's
    /// `text-system-after-user` and `text-system-before-assistant`): the note
    /// goes to the start, the user messages it kept apart join, and an
    /// assistant turn after it takes the header from the user turn before it
    /// (closed thinking before the last user turn under the default
    /// `drop_thinking`). DeepSeek's API's prompts, in both modes.
    #[test]
    fn a_system_message_inside_the_conversation_goes_to_the_start() {
        let note = json!({ "role": "system", "content": "Answer in French." });
        let before_user = [user("Hello."), note.clone(), user("How are you?")];
        let before_assistant = [
            user("Hello."),
            note,
            json!({ "role": "assistant", "content": "Bonjour." }),
            user("How are you?"),
        ];
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let out = encode_messages(&before_user, mode, &EncodeParams::default()).unwrap();
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}Answer in French.{USER_SP_TOKEN}Hello.\n\nHow are you?\
                     {ASSISTANT_SP_TOKEN}{think}"
                )
            );
            let out = encode_messages(&before_assistant, mode, &EncodeParams::default()).unwrap();
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}Answer in French.{USER_SP_TOKEN}Hello.{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
                     Bonjour.{EOS_TOKEN}{USER_SP_TOKEN}How are you?{ASSISTANT_SP_TOKEN}{think}"
                )
            );
        }
    }

    /// The text a system message writes for a response format of
    /// `{"type": "json_object"}`, after its content: such a message after the
    /// first keeps a conversation in its order.
    const NOTE_WITH_A_FORMAT: &str = "Note\n\n## Response Format:\n\nYou MUST strictly adhere \
                                      to the following schema to reply:\n\
                                      {\"type\": \"json_object\"}";

    fn note_with_a_format() -> Value {
        json!({ "role": "system", "content": "Note", "response_format": { "type": "json_object" } })
    }

    /// Where a conversation keeps its order, a system message after the first
    /// renders as the engine's copy of the encoder renders it: bare text with
    /// no role marker, and the assistant header after it when it ends the
    /// conversation or an assistant turn follows, none before a user turn.
    #[test]
    fn a_system_message_kept_in_place_opens_the_turn_it_ends_or_an_assistant_turn_follows() {
        let system = json!({ "role": "system", "content": "S" });
        let open = format!("{BOS_TOKEN}S{USER_SP_TOKEN}Hello.{NOTE_WITH_A_FORMAT}");
        for (msgs, rest) in [
            (
                vec![system.clone(), user("Hello."), note_with_a_format(), user("How are you?")],
                format!("{USER_SP_TOKEN}How are you?{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"),
            ),
            (
                vec![
                    system.clone(),
                    user("Hello."),
                    note_with_a_format(),
                    assistant("Bonjour."),
                    user("How are you?"),
                ],
                format!(
                    "{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Bonjour.{EOS_TOKEN}{USER_SP_TOKEN}How are you?\
                     {ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
                ),
            ),
            (
                vec![system, user("Hello."), note_with_a_format()],
                format!("{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"),
            ),
        ] {
            assert_eq!(
                render(&msgs, ThinkingMode::Thinking, EncodeParams::default()),
                format!("{open}{rest}")
            );
        }
    }

    /// The first system message takes the header before a history assistant
    /// turn too: the serving engine's copy of the encoder has no index rule
    /// (the family's newer encoder leaves a first system message bare there).
    #[test]
    fn the_first_system_message_takes_the_header_before_an_assistant_turn() {
        let msgs = [
            json!({ "role": "system", "content": "S" }),
            json!({ "role": "assistant", "content": "Hi!" }),
            user("Q"),
        ];
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let out = encode_messages(&msgs, mode, &EncodeParams::default()).unwrap();
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}S{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Hi!{EOS_TOKEN}\
                     {USER_SP_TOKEN}Q{ASSISTANT_SP_TOKEN}{think}"
                )
            );
        }
    }

    /// A system message before a latest reminder goes to the start, and the
    /// reminder follows the header of the user turn before it, as with no
    /// system message. Kept in place, a system message a latest reminder
    /// follows stays bare text with no header.
    #[test]
    fn a_system_message_before_a_latest_reminder_moves_or_stays_bare_text() {
        let reminder = json!({ "role": "latest_reminder", "content": "Reminder" });
        let header_then_reminder = format!(
            "{USER_SP_TOKEN}Hello.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}{LATEST_REMINDER_SP_TOKEN}Reminder"
        );
        let params = EncodeParams::default();
        let after_user = [user("Hello."), reminder.clone()];
        assert_eq!(
            render(&after_user, ThinkingMode::Thinking, params),
            format!("{BOS_TOKEN}{header_then_reminder}")
        );
        let after_system = [
            user("Hello."),
            json!({ "role": "system", "content": "Note" }),
            reminder.clone(),
        ];
        assert_eq!(
            render(&after_system, ThinkingMode::Thinking, params),
            format!("{BOS_TOKEN}Note{header_then_reminder}")
        );
        let kept = [
            json!({ "role": "system", "content": "S" }),
            user("Hello."),
            note_with_a_format(),
            reminder,
        ];
        assert_eq!(
            render(&kept, ThinkingMode::Thinking, params),
            format!(
                "{BOS_TOKEN}S{USER_SP_TOKEN}Hello.{NOTE_WITH_A_FORMAT}{LATEST_REMINDER_SP_TOKEN}Reminder"
            )
        );
    }

    fn assistant(text: &str) -> Value {
        json!({ "role": "assistant", "content": text })
    }

    fn render(messages: &[Value], mode: ThinkingMode, params: EncodeParams) -> String {
        encode_messages(messages, mode, &params).unwrap()
    }

    /// The render the shim makes for a request that sets
    /// `add_generation_prompt: false`.
    fn render_closed(messages: &[Value], mode: ThinkingMode, params: EncodeParams) -> String {
        marks::strip(
            &render_messages(Cow::Borrowed(messages), mode, &params, false, false).unwrap(),
        )
        .into_owned()
    }

    /// Every assistant message opens with the assistant header, as DeepSeek's
    /// API writes it, except a task output, which opens with its task's token
    /// (`a_task_token_stands_where_the_assistant_header_would`): first in the
    /// conversation and right after another assistant message too, where the
    /// checkpoint's script writes none (live on deepseek-v4-pro, 2026-12-15:
    /// 9 and 18 tokens with thinking off, where the script's prompts count 7
    /// and 16). Before the last user message the header closes the thinking
    /// at once, in both modes.
    #[test]
    fn every_assistant_message_opens_with_the_assistant_header() {
        let first = [assistant("A"), user("q")];
        let after_another = [user("q"), assistant("a1"), assistant("a2"), user("q2")];
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let params = EncodeParams::default();
            assert_eq!(
                render(&first, mode, params),
                format!(
                    "{BOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}A{EOS_TOKEN}\
                     {USER_SP_TOKEN}q{ASSISTANT_SP_TOKEN}{think}"
                )
            );
            assert_eq!(
                render(&after_another, mode, params),
                format!(
                    "{BOS_TOKEN}{USER_SP_TOKEN}q{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a1{EOS_TOKEN}\
                     {ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a2{EOS_TOKEN}\
                     {USER_SP_TOKEN}q2{ASSISTANT_SP_TOKEN}{think}"
                )
            );
        }
    }

    /// After the last user message an assistant message's thinking goes out
    /// in thinking mode: its header opens the thinking, its reasoning and
    /// the thinking end follow, whatever message precedes it.
    #[test]
    fn an_assistant_message_after_the_last_user_message_opens_its_thinking() {
        fn reasoned(reasoning: &str, text: &str) -> Value {
            json!({ "role": "assistant", "reasoning_content": reasoning, "content": text })
        }
        let msgs = [user("q"), reasoned("r1", "a1"), reasoned("r2", "a2")];
        assert_eq!(
            render(&msgs, ThinkingMode::Thinking, EncodeParams::default()),
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}q{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r1{THINKING_END_TOKEN}\
                 a1{EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r2{THINKING_END_TOKEN}a2{EOS_TOKEN}\
                 {ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
        let first = [reasoned("r", "a")];
        assert_eq!(
            render(&first, ThinkingMode::Thinking, EncodeParams::default()),
            format!(
                "{BOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}r{THINKING_END_TOKEN}a{EOS_TOKEN}\
                 {ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
    }

    /// A conversation that ends with an assistant message ends with the
    /// generation header, as DeepSeek's API writes it (live on
    /// deepseek-v4-pro, 2026-12-15: 9 tokens with thinking off, where the
    /// script's prompt, which ends at the end-of-sentence token, counts 7).
    /// `add_generation_prompt: false` keeps the script's ending, and a
    /// continued message (`wo_eos`) takes no header either way.
    #[test]
    fn a_final_assistant_message_is_followed_by_the_generation_header() {
        let msgs = [user("hi"), assistant("Hello")];
        let params = EncodeParams::default();
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            // In thinking mode the message follows the last user message:
            // its (empty) thinking goes out.
            let open = match mode {
                ThinkingMode::Thinking => format!("{THINKING_START_TOKEN}{THINKING_END_TOKEN}"),
                ThinkingMode::Chat => THINKING_END_TOKEN.to_string(),
            };
            let history =
                format!("{BOS_TOKEN}{USER_SP_TOKEN}hi{ASSISTANT_SP_TOKEN}{open}Hello{EOS_TOKEN}");
            assert_eq!(
                render(&msgs, mode, params),
                format!("{history}{ASSISTANT_SP_TOKEN}{think}")
            );
            assert_eq!(render_closed(&msgs, mode, params), history);
        }
        let continued = [
            user("hi"),
            json!({ "role": "assistant", "content": "Sure,", "wo_eos": true }),
        ];
        for out in [
            render(&continued, ThinkingMode::Chat, params),
            render_closed(&continued, ThinkingMode::Chat, params),
        ] {
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}{USER_SP_TOKEN}hi{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Sure,"
                )
            );
        }
    }

    /// An empty conversation is the generation header alone, after the
    /// effort prefix in thinking mode, as DeepSeek's API writes it; the
    /// script writes the BOS token alone, which `add_generation_prompt:
    /// false` keeps. A final user or system message takes the header either
    /// way, as the engines' encoders write it whatever the request asks.
    #[test]
    fn an_empty_conversation_is_the_generation_header_alone() {
        let none: [Value; 0] = [];
        let high = EncodeParams {
            reasoning_effort: Some(ReasoningEffort::High),
            ..EncodeParams::default()
        };
        assert_eq!(
            render(&none, ThinkingMode::Thinking, high),
            format!(
                "{BOS_TOKEN}{REASONING_EFFORT_ABSOLUTE_MAXIMUM}{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
        assert_eq!(
            render(&none, ThinkingMode::Chat, high),
            format!("{BOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}")
        );
        assert_eq!(
            render_closed(&none, ThinkingMode::Thinking, high),
            BOS_TOKEN
        );
        for (last, text) in [
            (user("q"), format!("{USER_SP_TOKEN}q")),
            (json!({ "role": "system", "content": "S" }), "S".to_string()),
        ] {
            assert_eq!(
                render_closed(&[last], ThinkingMode::Chat, high),
                format!("{BOS_TOKEN}{text}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}")
            );
        }
    }

    /// `add_generation_prompt: false` governs the final header alone: the
    /// headers inside the conversation belong to its messages and are
    /// written whatever the caller asks.
    #[test]
    fn the_headers_inside_the_conversation_do_not_follow_the_generation_prompt() {
        let msgs = [assistant("a1"), assistant("a2")];
        assert_eq!(
            render_closed(&msgs, ThinkingMode::Chat, EncodeParams::default()),
            format!(
                "{BOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a1{EOS_TOKEN}\
                 {ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a2{EOS_TOKEN}"
            )
        );
    }

    /// A message that names a task keeps the script's transition: its task
    /// token stands where the header would (after the header for an action
    /// task), and the task's output, the assistant message after it, takes
    /// no header of its own. A conversation that ends with that output ends
    /// with the generation header, as after any assistant message.
    #[test]
    fn a_task_token_stands_where_the_assistant_header_would() {
        let task = |name: &str| json!({ "role": "user", "content": "Q", "task": name });
        let params = EncodeParams::default();
        assert_eq!(
            render(&[task("query"), assistant("X")], ThinkingMode::Chat, params),
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}Q{TASK_QUERY}X{EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
        assert_eq!(
            render(&[task("action"), assistant("X")], ThinkingMode::Thinking, params),
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}Q{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}{TASK_ACTION}X\
                 {EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
    }

    /// A latest reminder stands inside the turn whose header came before it,
    /// in the script's order, which this encoder keeps since the gateway's
    /// requests carry no such role: an assistant message after it takes no
    /// second header.
    #[test]
    fn an_assistant_message_after_a_latest_reminder_takes_no_second_header() {
        let msgs = [
            user("q"),
            json!({ "role": "latest_reminder", "content": "Reminder" }),
            assistant("a"),
        ];
        assert_eq!(
            render(&msgs, ThinkingMode::Chat, EncodeParams::default()),
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}q{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
                 {LATEST_REMINDER_SP_TOKEN}Remindera{EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
    }

    #[test]
    fn unknown_role_errors() {
        let msgs = [json!({ "role": "moderator", "content": "hi" })];
        let err = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(matches!(err, DsEncodingError::UnknownRole(ref r) if r == "moderator"));
    }

    fn developer(text: &str) -> Value {
        json!({ "role": "developer", "content": text })
    }

    /// The engine's renderer hands this encoder a `developer` message as
    /// written (its developer-to-system rewrite is the template path's), so
    /// the encoding's own rules apply: in thinking mode the thinking-drop
    /// removes a developer message before the last user turn entirely; in
    /// chat mode it is a user turn, the user token and the content. The
    /// recorded reference of the developer-role case is the thinking render,
    /// byte for byte; never the system message's prompt.
    #[test]
    fn developer_message_renders_as_the_encoder_developer_turn() {
        let msgs = [developer("Answer in one word."), user("Colour of the sky?")];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}Colour of the sky?{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}Answer in one word.{USER_SP_TOKEN}Colour of the sky?\
                 {ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
        let as_system = [
            json!({ "role": "system", "content": "Answer in one word." }),
            user("Colour of the sky?"),
        ];
        for mode in [ThinkingMode::Thinking, ThinkingMode::Chat] {
            assert_ne!(
                encode_messages(&msgs, mode, &EncodeParams::default()).unwrap(),
                encode_messages(&as_system, mode, &EncodeParams::default()).unwrap()
            );
        }
    }

    /// Earlier in the conversation the same rule: gone with the thinking-drop,
    /// a user turn in chat mode (the assistant turn after it closes as it does
    /// after a user turn). An empty developer message is refused where it is
    /// rendered and dropped where the thinking-drop reaches it first.
    #[test]
    fn a_developer_message_before_the_last_user_turn_goes_with_the_thinking_drop() {
        let msgs = [
            developer("DEV"),
            user("q1"),
            json!({ "role": "assistant", "content": "a1" }),
            user("q2"),
        ];
        let out = encode_messages(&msgs, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}q1{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a1{EOS_TOKEN}\
                 {USER_SP_TOKEN}q2{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
        let out = encode_messages(&msgs, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}DEV{USER_SP_TOKEN}q1{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}a1\
                 {EOS_TOKEN}{USER_SP_TOKEN}q2{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
        let empty = [developer(""), user("q")];
        let out =
            encode_messages(&empty, ThinkingMode::Thinking, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!("{BOS_TOKEN}{USER_SP_TOKEN}q{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
        );
        let err =
            encode_messages(&empty, ThinkingMode::Chat, &EncodeParams::default()).unwrap_err();
        assert!(
            matches!(err, DsEncodingError::InvalidMessage { ref role, .. } if role == "developer"),
            "{err}"
        );
    }

    /// A developer message that ends the conversation is the last user turn:
    /// kept in both modes, the assistant header and the thinking token after
    /// it.
    #[test]
    fn a_trailing_developer_message_is_the_last_user_turn() {
        let msgs = [user("Colour of the sky?"), developer("Answer in one word.")];
        for (mode, thinking_token) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let out = encode_messages(&msgs, mode, &EncodeParams::default()).unwrap();
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}{USER_SP_TOKEN}Colour of the sky?{USER_SP_TOKEN}Answer in one word.\
                     {ASSISTANT_SP_TOKEN}{thinking_token}"
                )
            );
        }
    }

    /// A developer message's own tools and response format render under its
    /// content after a blank line, as a system message's do; declared tools
    /// keep the thinking-drop off, so the message stays in thinking mode too.
    #[test]
    fn a_developer_message_carries_its_tools_and_response_format() {
        let with_tools = [json!({
            "role": "developer",
            "content": "Follow the policy.",
            "tools": [{ "type": "function", "function": { "name": "lookup_weather",
                "description": "Look up", "parameters": { "type": "object",
                "properties": { "query": { "type": "string" } }, "required": ["query"] } } }],
        })];
        let with_format = [json!({
            "role": "developer",
            "content": "Answer in one word.",
            "response_format": { "type": "json_object" },
        })];
        for (mode, thinking_token) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let out = encode_messages(&with_tools, mode, &EncodeParams::default()).unwrap();
            assert!(
                out.starts_with(&format!(
                    "{BOS_TOKEN}{USER_SP_TOKEN}Follow the policy.\n\n## Tools\n\n"
                )) && out.contains(r#""name": "lookup_weather""#)
                    && out.ends_with(&format!(
                        "schemas to invoke tool calls.\n{ASSISTANT_SP_TOKEN}{thinking_token}"
                    )),
                "{out}"
            );
            let out = encode_messages(&with_format, mode, &EncodeParams::default()).unwrap();
            assert_eq!(
                out,
                format!(
                    "{BOS_TOKEN}{USER_SP_TOKEN}Answer in one word.\n\n## Response Format:\n\n\
                     You MUST strictly adhere to the following schema to reply:\n\
                     {{\"type\": \"json_object\"}}{ASSISTANT_SP_TOKEN}{thinking_token}"
                )
            );
        }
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
                    "{BOS_TOKEN}Use the tool.\n\n## Tools\n\nYou have access"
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
    /// response_format:`, so `null` and `{}` render no section, on a system
    /// and on a developer message (the engine's own encoder copy renders
    /// these bytes).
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
        let messages = [
            json!({ "role": "developer", "content": "Answer in one line.", "response_format": null }),
            user("hello"),
        ];
        let out = encode_messages(&messages, ThinkingMode::Chat, &EncodeParams::default()).unwrap();
        assert_eq!(
            out,
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}Answer in one line.{USER_SP_TOKEN}hello\
                 {ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
    }

    fn system(text: &str) -> Value {
        json!({ "role": "system", "content": text })
    }

    /// Several system messages become one, their texts a blank line apart,
    /// ahead of the tools and the response format the first carries, where
    /// the shim puts the request's (on an empty system message it puts first
    /// when the conversation opens with another message): DeepSeek's API
    /// writes every system text and then the tool list and the response
    /// format. Kept apart, a system message after the first would be glued,
    /// as bare text, to the first one's tools or response format.
    #[test]
    fn several_system_messages_join_ahead_of_the_tools_and_the_response_format() {
        let weather = json!({ "type": "function", "function": { "name": "get_weather",
            "parameters": { "type": "object" } } });
        let first = |content: &str| {
            json!({ "role": "system", "content": content, "tools": [weather],
                "response_format": { "type": "json_object" } })
        };
        let format = format!(
            "tool calls.\n\n\n## Response Format:\n\nYou MUST strictly adhere to the following \
             schema to reply:\n{{\"type\": \"json_object\"}}{USER_SP_TOKEN}"
        );
        for (msgs, users) in [
            (
                vec![
                    first("Be brief."),
                    system("Answer in French."),
                    user("Weather?"),
                ],
                "Weather?",
            ),
            (
                vec![
                    first("Be brief."),
                    user("Hi"),
                    system("Answer in French."),
                    user("Weather?"),
                ],
                "Hi\n\nWeather?",
            ),
            (
                vec![
                    first(""),
                    user("Weather?"),
                    system("Be brief."),
                    system("Answer in French."),
                ],
                "Weather?",
            ),
        ] {
            let out = render(&msgs, ThinkingMode::Chat, EncodeParams::default());
            assert!(
                out.starts_with(&format!(
                    "{BOS_TOKEN}Be brief.\n\nAnswer in French.\n\n## Tools\n\n"
                )),
                "{out}"
            );
            assert!(
                out.ends_with(&format!(
                    "{format}{users}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
                )),
                "{out}"
            );
        }
    }

    /// An empty system message leaves nothing, as DeepSeek's API drops it:
    /// the user messages it kept apart join, and among the system messages
    /// it adds no blank line.
    #[test]
    fn an_empty_system_message_leaves_nothing() {
        let between_users = [user("Hi"), system(""), user("Weather?")];
        let among_assistants = [
            user("Hi"),
            assistant("Hello"),
            system(""),
            system("Answer in French."),
            assistant("Bonjour"),
            user("Weather?"),
        ];
        let first = [system(""), user("Hi"), system("Note")];
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let params = EncodeParams::default();
            assert_eq!(
                render(&between_users, mode, params),
                format!("{BOS_TOKEN}{USER_SP_TOKEN}Hi\n\nWeather?{ASSISTANT_SP_TOKEN}{think}")
            );
            assert_eq!(
                render(&among_assistants, mode, params),
                format!(
                    "{BOS_TOKEN}Answer in French.{USER_SP_TOKEN}Hi{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
                     Hello{EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}Bonjour{EOS_TOKEN}\
                     {USER_SP_TOKEN}Weather?{ASSISTANT_SP_TOKEN}{think}"
                )
            );
            assert_eq!(
                render(&first, mode, params),
                format!("{BOS_TOKEN}Note{USER_SP_TOKEN}Hi{ASSISTANT_SP_TOKEN}{think}")
            );
        }
    }

    /// Adjacent user messages become one, a blank line between their
    /// non-empty texts, as DeepSeek's API joins them: an empty text adds
    /// nothing, where the script's join sets a blank line beside it too
    /// (deepseek-v4-pro counts `[user "USER1 json", user ""]` as one user
    /// message's 7 tokens, the script's join 8). The user messages a system
    /// message kept apart join once it moves. A user message after one that
    /// names a task stays apart, as in the script.
    #[test]
    fn adjacent_user_messages_join_with_a_blank_line_between_their_texts() {
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let params = EncodeParams::default();
            for (msgs, text) in [
                (vec![user("Hi"), user("there")], "Hi\n\nthere"),
                (vec![user("Hi"), user("")], "Hi"),
                (vec![user(""), user("Hi")], "Hi"),
                (vec![user(""), user("ab"), user(""), user("cd")], "ab\n\ncd"),
            ] {
                assert_eq!(
                    render(&msgs, mode, params),
                    format!("{BOS_TOKEN}{USER_SP_TOKEN}{text}{ASSISTANT_SP_TOKEN}{think}"),
                    "{msgs:?}"
                );
            }
            let around_a_system_message = [user(""), user("ab"), user(""), system("S")];
            assert_eq!(
                render(&around_a_system_message, mode, params),
                format!("{BOS_TOKEN}S{USER_SP_TOKEN}ab{ASSISTANT_SP_TOKEN}{think}")
            );
            let after_a_task = [
                json!({ "role": "user", "content": "Q", "task": "query" }),
                user("more"),
            ];
            assert_eq!(
                render(&after_a_task, mode, params),
                format!(
                    "{BOS_TOKEN}{USER_SP_TOKEN}Q{USER_SP_TOKEN}more{ASSISTANT_SP_TOKEN}{think}"
                )
            );
        }
    }

    /// A conversation keeps its order where a system message is more than
    /// text: a list of parts (which may carry media; this encoder writes no
    /// text for one), a task, or tools or a response format on one after the
    /// first. The same conversation with a note of text moves it.
    #[test]
    fn a_system_message_of_more_than_text_keeps_the_conversation_in_its_order() {
        let weather = json!({ "type": "function", "function": { "name": "get_weather",
            "parameters": { "type": "object" } } });
        let sent = |note: Value| [system("S"), user("Hello."), note, user("How are you?")];
        let in_place = |note: &str| {
            format!(
                "{BOS_TOKEN}S{USER_SP_TOKEN}Hello.{note}{USER_SP_TOKEN}How are you?\
                 {ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        };
        let params = EncodeParams::default();
        for (note, written) in [
            (
                json!({ "role": "system", "content": [{ "type": "text", "text": "Note" }] }),
                "",
            ),
            (
                json!({ "role": "system", "content": "Note", "task": "query" }),
                "Note",
            ),
            (note_with_a_format(), NOTE_WITH_A_FORMAT),
        ] {
            let msgs = sent(note);
            assert!(!reorders(&msgs, false), "{msgs:?}");
            assert_eq!(render(&msgs, ThinkingMode::Chat, params), in_place(written));
        }
        let with_tools = sent(json!({ "role": "system", "content": "Note", "tools": [weather] }));
        assert!(!reorders(&with_tools, false));
        let out = render(&with_tools, ThinkingMode::Chat, params);
        assert!(
            out.starts_with(&format!(
                "{BOS_TOKEN}S{USER_SP_TOKEN}Hello.Note\n\n## Tools\n\n"
            )) && out.ends_with(&format!(
                "tool calls.\n{USER_SP_TOKEN}How are you?{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )),
            "{out}"
        );
        assert_eq!(
            render(&sent(system("Note")), ThinkingMode::Chat, params),
            format!(
                "{BOS_TOKEN}S\n\nNote{USER_SP_TOKEN}Hello.\n\nHow are you?{ASSISTANT_SP_TOKEN}\
                 {THINKING_END_TOKEN}"
            )
        );
    }

    /// The move leaves every tool result where `tool_results_in_call_order`
    /// says the prompt holds it, read from the request as sent (the gateway's
    /// `rendered_tool_result_order`): a run of results stays the run it was,
    /// its results in the order of their calls. Where the move would join a
    /// result to the run before a system message that leaves its place (a
    /// tool message after it with only user messages between them, the empty
    /// system message the move drops too), the conversation keeps its order;
    /// moved, the results would sort across the two runs.
    #[test]
    fn the_move_leaves_the_tool_results_where_the_call_order_says() {
        let calls = |ids: &[&str]| {
            let calls: Vec<Value> = ids
                .iter()
                .map(|id| {
                    json!({ "id": id, "type": "function",
                        "function": { "name": "f", "arguments": "{}" } })
                })
                .collect();
            json!({ "role": "assistant", "content": "", "tool_calls": calls })
        };
        let result = |id: &str| json!({ "role": "tool", "tool_call_id": id, "content": format!("result {id}") });
        for (msgs, moves) in [
            (
                vec![
                    user("q"),
                    calls(&["a", "b"]),
                    result("b"),
                    result("a"),
                    system("S"),
                    user("more"),
                ],
                true,
            ),
            (
                vec![
                    user("q"),
                    system("S"),
                    calls(&["a", "b"]),
                    result("b"),
                    result("a"),
                    user("more"),
                ],
                true,
            ),
            (
                vec![
                    user("q"),
                    calls(&["a", "b"]),
                    result("b"),
                    system("S"),
                    result("a"),
                ],
                false,
            ),
            (
                vec![
                    user("q"),
                    calls(&["a", "b"]),
                    result("b"),
                    system("S"),
                    user("more"),
                    result("a"),
                ],
                false,
            ),
            (
                vec![
                    user("q"),
                    calls(&["a", "b"]),
                    result("b"),
                    system(""),
                    result("a"),
                ],
                false,
            ),
        ] {
            assert_eq!(reorders(&msgs, false), moves, "{msgs:?}");
            let turns: Vec<ToolTurn<'_>> = msgs
                .iter()
                .map(|message| match text(message, "role") {
                    "user" => ToolTurn::User,
                    "tool" => ToolTurn::Result(text(message, "tool_call_id")),
                    _ => match message.get("tool_calls").and_then(Value::as_array) {
                        Some(calls) => {
                            ToolTurn::Calls(calls.iter().map(|call| text(call, "id")).collect())
                        }
                        None => ToolTurn::Other,
                    },
                })
                .collect();
            let order =
                tool_results_in_call_order(&turns).unwrap_or_else(|| (0..msgs.len()).collect());
            let expected: Vec<String> = order
                .iter()
                .map(|&place| &msgs[place])
                .filter(|message| text(message, "role") == "tool")
                .map(|message| format!("<tool_result>{}</tool_result>", text(message, "content")))
                .collect();
            for mode in [ThinkingMode::Thinking, ThinkingMode::Chat] {
                let prompt = render(&msgs, mode, EncodeParams::default());
                let written: Vec<&str> = prompt
                    .match_indices("<tool_result>")
                    .map(|(at, _)| {
                        let end = at
                            + prompt[at..].find("</tool_result>").unwrap()
                            + "</tool_result>".len();
                        &prompt[at..end]
                    })
                    .collect();
                assert_eq!(written, expected, "{msgs:?}");
            }
        }
    }

    /// A conversation keeps its order where the caller writes a continued
    /// message's text after a render that ends with no header after a final
    /// assistant message (`prefix_follows` without the generation prompt: the
    /// shim's continuation in thinking mode) and the move would leave an
    /// assistant message last: in place the final system message takes the
    /// header the text follows. The system message moves where the header
    /// follows a final assistant message (thinking off), where no text
    /// follows, and where a user message ends the conversation.
    #[test]
    fn a_continuation_the_move_would_leave_after_an_assistant_message_keeps_its_order() {
        let rendered = |msgs: &[Value], mode, add_generation_prompt, prefix_follows| {
            let params = EncodeParams::default();
            let marked = render_messages(
                Cow::Borrowed(msgs),
                mode,
                &params,
                add_generation_prompt,
                prefix_follows,
            )
            .unwrap();
            marks::strip(&marked).into_owned()
        };
        let msgs = [user("Hi"), assistant("Hello"), system("Answer in French.")];
        assert_eq!(
            rendered(&msgs, ThinkingMode::Thinking, false, true),
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}Hi{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}{THINKING_END_TOKEN}\
                 Hello{EOS_TOKEN}Answer in French.{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
        assert_eq!(
            rendered(&msgs, ThinkingMode::Chat, true, true),
            format!(
                "{BOS_TOKEN}Answer in French.{USER_SP_TOKEN}Hi{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
                 Hello{EOS_TOKEN}{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
        assert_eq!(
            rendered(&msgs, ThinkingMode::Thinking, false, false),
            format!(
                "{BOS_TOKEN}Answer in French.{USER_SP_TOKEN}Hi{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}\
                 {THINKING_END_TOKEN}Hello{EOS_TOKEN}"
            )
        );
        let user_last = [
            user("Hi"),
            assistant("Hello"),
            system("Answer in French."),
            user("Weather?"),
        ];
        assert_eq!(
            rendered(&user_last, ThinkingMode::Thinking, false, true),
            format!(
                "{BOS_TOKEN}Answer in French.{USER_SP_TOKEN}Hi{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}\
                 Hello{EOS_TOKEN}{USER_SP_TOKEN}Weather?{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}"
            )
        );
    }

    /// A conversation already in the API's order comes back as it went in,
    /// the same list; one that moves is rearranged in place. The step copies
    /// no message and allocates no list either way.
    #[test]
    fn the_move_copies_nothing() {
        let weather = json!({ "type": "function", "function": { "name": "f" } });
        for in_order in [
            vec![],
            vec![system("S"), user("q"), assistant("a"), user("q2")],
            vec![
                json!({ "role": "system", "content": "", "tools": [weather] }),
                user("q"),
            ],
            vec![system("S"), assistant("a"), user("q")],
            vec![user("q"), assistant("a"), assistant("b"), user("q2")],
        ] {
            assert!(!reorders(&in_order, false), "{in_order:?}");
            let sent = in_order.clone();
            let at = sent.as_ptr();
            let out = system_messages_first(sent, false);
            assert_eq!(out.as_ptr(), at);
            assert_eq!(out, in_order);
        }
        let sent = vec![
            user("q"),
            assistant("a"),
            system("S"),
            user("q2"),
            user("q3"),
            system("T"),
        ];
        let at = sent.as_ptr();
        let out = system_messages_first(sent, false);
        assert_eq!(out.as_ptr(), at);
        assert_eq!(
            out,
            [
                system("S\n\nT"),
                user("q"),
                assistant("a"),
                user("q2\n\nq3")
            ]
        );
    }

    fn user_with_task(text: &str, task: &str) -> Value {
        json!({ "role": "user", "content": text, "task": task })
    }

    /// A user message that names a task keeps it where the move would set it
    /// beside another user message: the conversation keeps its order, so the
    /// task's token ends the prompt, where the join or the merge of the turns
    /// would take the message into the one before it and lose its task, and a
    /// task this encoder does not know is still refused. The same holds with
    /// the task on the first of the two.
    #[test]
    fn a_task_the_move_would_join_to_another_user_message_keeps_the_order() {
        for (mode, think) in [
            (ThinkingMode::Thinking, THINKING_START_TOKEN),
            (ThinkingMode::Chat, THINKING_END_TOKEN),
        ] {
            let params = EncodeParams::default();
            let named_last = [user("A"), system("S"), user_with_task("B", "query")];
            assert!(!reorders(&named_last, false));
            assert_eq!(
                render(&named_last, mode, params),
                format!("{BOS_TOKEN}{USER_SP_TOKEN}AS{USER_SP_TOKEN}B{TASK_QUERY}")
            );
            let named_first = [user_with_task("A", "query"), system("S"), user("B")];
            assert!(!reorders(&named_first, false));
            assert_eq!(
                render(&named_first, mode, params),
                format!("{BOS_TOKEN}{USER_SP_TOKEN}AS{USER_SP_TOKEN}B{ASSISTANT_SP_TOKEN}{think}")
            );
            let unknown = [user("A"), system("S"), user_with_task("B", "bogus")];
            let err = encode_messages(&unknown, mode, &params).unwrap_err();
            assert!(
                matches!(err, DsEncodingError::InvalidTask(ref task) if task == "bogus"),
                "{err}"
            );
        }
    }

    /// A message that names a task keeps the conversation in its order where
    /// a system message after it leaves its place: the message after a task
    /// decides whether its token is written, and an assistant message right
    /// after it is its output, so the move would write a token the
    /// conversation as sent does not take (a query's before the assistant's
    /// answer, an action's at the end).
    #[test]
    fn a_task_before_a_system_message_that_leaves_its_place_keeps_the_order() {
        let params = EncodeParams::default();
        let answered = [user_with_task("Q", "query"), system("S"), assistant("X")];
        assert!(!reorders(&answered, false));
        assert_eq!(
            render(&answered, ThinkingMode::Chat, params),
            format!(
                "{BOS_TOKEN}{USER_SP_TOKEN}QS{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}X{EOS_TOKEN}\
                 {ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}"
            )
        );
        let last = [user_with_task("Q", "action"), system("S")];
        assert!(!reorders(&last, false));
        assert_eq!(
            render(&last, ThinkingMode::Chat, params),
            format!("{BOS_TOKEN}{USER_SP_TOKEN}QS{ASSISTANT_SP_TOKEN}{THINKING_END_TOKEN}")
        );
    }

    /// A system message after the first that declares tools keeps the
    /// conversation in its order whatever its list holds: any `tools` that is
    /// not `null`, an empty list too, keeps the thinking history, so a
    /// developer message before the last user turn stays in thinking mode.
    /// Joined into the first system message, the declaration would be lost
    /// and the developer message dropped with the thinking, as it is with no
    /// declaration. The first system message moves with its own declaration.
    #[test]
    fn a_system_message_that_declares_tools_keeps_the_thinking_history() {
        let declaring = |text: &str, tools: &Value| json!({ "role": "system", "content": text, "tools": tools });
        let params = EncodeParams::default();
        for tools in [json!([]), json!({})] {
            for (note, written) in [(declaring("N", &tools), "N"), (declaring("", &tools), "")] {
                let msgs = [system("S"), developer("D"), note, user("Q")];
                assert!(!reorders(&msgs, false), "{msgs:?}");
                assert_eq!(
                    render(&msgs, ThinkingMode::Thinking, params),
                    format!(
                        "{BOS_TOKEN}S{USER_SP_TOKEN}D{written}{USER_SP_TOKEN}Q{ASSISTANT_SP_TOKEN}\
                         {THINKING_START_TOKEN}"
                    )
                );
            }
            let first = [developer("D"), declaring("S", &tools), user("Q")];
            assert_eq!(
                render(&first, ThinkingMode::Thinking, params),
                format!(
                    "{BOS_TOKEN}S{USER_SP_TOKEN}D{USER_SP_TOKEN}Q{ASSISTANT_SP_TOKEN}\
                     {THINKING_START_TOKEN}"
                )
            );
        }
        let undeclared = [system("S"), developer("D"), system("N"), user("Q")];
        assert_eq!(
            render(&undeclared, ThinkingMode::Thinking, params),
            format!("{BOS_TOKEN}S\n\nN{USER_SP_TOKEN}Q{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}")
        );
    }
}
