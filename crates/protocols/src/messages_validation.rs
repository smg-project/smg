//! Refuses the shapes the public Messages API refuses with `invalid_request_error`, before
//! rendering. Tighter on purpose: `top_p` 0 and `top_k` outside 1 to `i32::MAX` are refused, as the
//! engines' wires cannot tell a zero from a field left out and carry `top_k` as an `i32`.
//! Thinking beside `temperature` or a forced `tool_choice`, and the per-model output-token cap, are
//! not refused: a served model may take them.

use std::collections::{HashMap, HashSet};

use validator::ValidationError;

use crate::{
    common::{invalid, json_type_name, validate_stop_sequence_len},
    messages::{
        CreateMessageRequest, InputContent, InputContentBlock, InputMessage, MessageThread,
        MessagesBetas, Role, ThinkingConfig, Tool, ToolUseBlock,
    },
    profile::ProviderProfile,
};

/// Custom-tool fields the public API accepts that the typed definition does not model; they pass
/// through, anything else is refused as the public API refuses it.
const PASSTHROUGH_CUSTOM_TOOL_FIELDS: &[&str] = &[
    "strict",
    "input_examples",
    "eager_input_streaming",
    "allowed_callers",
];

pub(crate) fn validate(req: &CreateMessageRequest) -> Result<(), ValidationError> {
    if req.temperature.is_some() || req.top_p.is_some() || req.top_k.is_some() {
        validate_sampling(req)?;
    }
    if matches!(req.thread, Some(MessageThread::Continue { .. })) {
        validate_message_contents::<false>(&req.messages)?;
        validate_thread_continue_fields(req)?;
    } else {
        match req.messages.as_slice() {
            [only] if only.role == Role::User => {
                if let InputContent::String(text) = &only.content {
                    if is_blank(text) {
                        return Err(empty_content_error(0, &Role::User));
                    }
                } else if let Some(start) = validate_message_contents::<true>(&req.messages)? {
                    validate_tool_pairing(&req.messages, start, req.messages.len())?;
                }
            }
            messages => {
                if let Some(start) = validate_message_contents::<true>(messages)? {
                    validate_tool_pairing(messages, start, messages.len())?;
                }
            }
        }
    }
    if let Some(sequences) = req.stop_sequences.as_deref() {
        if !sequences.is_empty() {
            validate_stop_sequences(sequences)?;
        }
    }
    if let Some(tools) = req.tools.as_deref() {
        if !tools.is_empty() {
            validate_tools(tools)?;
        }
    }
    if req.output_config.is_some() || req.output_format.is_some() {
        validate_output_format(req)?;
    }
    if req.thinking.is_some() {
        validate_thinking(req)?;
    }
    Ok(())
}

/// The rules that read the request's betas ([`MessagesBetas`]) beside its body, refused with the
/// public API's own codes. The caller applies them after the field-level validation.
pub fn validate_with_betas(
    req: &CreateMessageRequest,
    betas: MessagesBetas,
) -> Result<(), ValidationError> {
    validate_thinking_budget(req, betas)?;
    validate_thread_beta(req, betas)
}

/// Validates `thinking.enabled.budget_tokens` (`None` max_tokens checks presence only for `count_tokens`).
pub(crate) fn validate_thinking_budget_for(
    thinking: Option<&ThinkingConfig>,
    max_tokens: Option<u32>,
    betas: MessagesBetas,
    ignored: bool,
) -> Result<(), ValidationError> {
    let Some(ThinkingConfig::Enabled { budget_tokens, .. }) = thinking else {
        return Ok(());
    };
    if ignored {
        return Ok(());
    }
    let Some(budget) = *budget_tokens else {
        return Err(invalid(
            "missing_required_parameter",
            "thinking.enabled.budget_tokens: Field required",
        ));
    };
    if let Some(max_tokens) = max_tokens {
        if budget < 1024 {
            return Err(invalid(
                "thinking_budget_too_small",
                "thinking.enabled.budget_tokens: Input should be greater than or equal to 1024",
            ));
        }
        if !betas.interleaved_thinking() && budget >= max_tokens {
            return Err(invalid(
                "thinking_budget_exceeds_max_tokens",
                "`max_tokens` must be greater than `thinking.budget_tokens`",
            ));
        }
    }
    Ok(())
}

/// Validates `top_k` (`1..=i32::MAX` unless the model profile ignores `top_k`).
pub(crate) fn validate_top_k(top_k: Option<u32>, ignored: bool) -> Result<(), ValidationError> {
    if !ignored && top_k.is_some_and(|k| !(1..=i32::MAX as u32).contains(&k)) {
        return Err(invalid(
            "value_out_of_range",
            "top_k: range: 1..2147483647".to_owned(),
        ));
    }
    Ok(())
}

/// Under the interleaved-thinking beta the budget covers every thinking block of the turn, and the
/// public API takes a budget at or above `max_tokens`.
fn validate_thinking_budget(
    req: &CreateMessageRequest,
    betas: MessagesBetas,
) -> Result<(), ValidationError> {
    let Some(ThinkingConfig::Enabled { budget_tokens, .. }) = &req.thinking else {
        return Ok(());
    };
    if betas.interleaved_thinking()
        || budget_tokens.is_none_or(|b| b < req.max_tokens)
        || ProviderProfile::for_model(&req.model).mutates_messages()
    {
        Ok(())
    } else {
        Err(invalid(
            "thinking_budget_exceeds_max_tokens",
            "`max_tokens` must be greater than `thinking.budget_tokens`",
        ))
    }
}

/// A header-less `thread` turn on the raw pass-through path never reaches this rule and is
/// forwarded unparsed.
fn validate_thread_beta(
    req: &CreateMessageRequest,
    betas: MessagesBetas,
) -> Result<(), ValidationError> {
    if req.thread.is_none() || betas.message_threads() {
        Ok(())
    } else {
        Err(invalid(
            "thread_beta_required",
            "`thread` requires the `anthropic-beta: message-threads-2026-08-12` header",
        ))
    }
}

/// The `top_p` lower bound is judged on the `f32` the engines' wires carry, the `top_k` ceiling on
/// `i32`; a value within one rounding step above 1 is refused here.
#[inline(never)]
fn validate_sampling(req: &CreateMessageRequest) -> Result<(), ValidationError> {
    if req.temperature.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
        return Err(invalid(
            "value_out_of_range",
            "temperature: range: 0..1".to_owned(),
        ));
    }
    if req.top_p.is_some_and(|v| !(v <= 1.0 && (v as f32) > 0.0)) {
        return Err(invalid(
            "value_out_of_range",
            "top_p: range: (0, 1]".to_owned(),
        ));
    }
    if req
        .top_k
        .is_some_and(|k| !(1..=i32::MAX as u32).contains(&k))
    {
        validate_top_k(
            req.top_k,
            ProviderProfile::for_model(&req.model).mutates_messages(),
        )?;
    }
    Ok(())
}

/// A `continue` request's tool pairing is judged on the conversation the gateway rebuilds, where an
/// opening `tool_result` answers the stored answer's `tool_use`.
#[cold]
#[inline(never)]
fn validate_thread_continue_fields(req: &CreateMessageRequest) -> Result<(), ValidationError> {
    let kept = match (req.system.is_some(), req.tools.is_some()) {
        (false, false) => return Ok(()),
        (true, false) => "system",
        (false, true) => "tools",
        (true, true) => "system or tools",
    };
    Err(invalid(
        "thread_continue_carries_create_fields",
        format!(
            "thread: a continue request sends no {kept}: the thread keeps the create request's"
        ),
    ))
}

fn role_name(role: &Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
    }
}

/// Matches `text.trim().is_empty()` while checking ASCII bytes inline.
#[inline(always)]
fn is_blank(text: &str) -> bool {
    for &byte in text.as_bytes() {
        if byte >= 0x80 {
            return is_blank_non_ascii(text);
        }
        // `char::is_whitespace` includes `0x0B` (VT), which `u8::is_ascii_whitespace` omits.
        if !matches!(byte, b' ' | b'\t'..=b'\r') {
            return false;
        }
    }
    true
}

#[cold]
#[inline(never)]
fn is_blank_non_ascii(text: &str) -> bool {
    text.trim().is_empty()
}

/// Matches `text.ends_with(char::is_whitespace)` with an inline ASCII check.
#[inline(always)]
fn ends_with_whitespace(text: &str) -> bool {
    let Some(&last) = text.as_bytes().last() else {
        return false;
    };
    if last < 0x80 {
        matches!(last, b' ' | b'\t'..=b'\r')
    } else {
        ends_with_whitespace_non_ascii(text)
    }
}

#[cold]
#[inline(never)]
fn ends_with_whitespace_non_ascii(text: &str) -> bool {
    text.ends_with(char::is_whitespace)
}

#[cold]
#[inline(never)]
fn empty_content_error(index: usize, role: &Role) -> ValidationError {
    invalid(
        "empty_content",
        format!(
            "messages.{index}: {} messages must have non-empty content",
            role_name(role)
        ),
    )
}

#[cold]
#[inline(never)]
fn empty_text_block_error(index: usize) -> ValidationError {
    invalid(
        "empty_text_block",
        format!("messages.{index}: text content blocks must be non-empty"),
    )
}

#[cold]
#[inline(never)]
fn tool_use_input_not_an_object_error(
    index: usize,
    position: usize,
    tool_use: &ToolUseBlock,
) -> ValidationError {
    invalid(
        "tool_use_input_not_an_object",
        format!(
            "messages.{index}.content.{position}.tool_use.input: Input should be a valid \
             dictionary (the tool_use block {} for {} carries {})",
            tool_use.id,
            tool_use.name,
            json_type_name(&tool_use.input)
        ),
    )
}

#[cold]
#[inline(never)]
fn prefill_trailing_whitespace_error() -> ValidationError {
    invalid(
        "prefill_trailing_whitespace",
        "messages: final assistant content cannot end with trailing whitespace".to_owned(),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PairPhase {
    Start,
    Assistant,
    AssistantMany,
    UserUnanswered,
    UserDone,
    UserMany,
}

#[inline(never)]
fn check_many_turn_pair(messages: &[InputMessage], start: usize, end: usize) -> bool {
    validate_tool_pairing(messages, start, end).is_ok()
}

#[inline(never)]
fn validate_message_contents<const CHECK_PAIRING: bool>(
    messages: &[InputMessage],
) -> Result<Option<usize>, ValidationError> {
    let last = messages.len().saturating_sub(1);
    let mut phase = PairPhase::Start;
    let mut turn_start = 0usize;
    let mut pending_id: Option<&str> = None;
    let mut slow_start = usize::MAX;

    for (index, message) in messages.iter().enumerate() {
        if message.role == Role::System {
            continue;
        }
        let is_assistant = message.role == Role::Assistant;
        if CHECK_PAIRING && slow_start == usize::MAX {
            if is_assistant {
                match phase {
                    PairPhase::Start | PairPhase::UserDone => {
                        phase = PairPhase::Assistant;
                        turn_start = index;
                        pending_id = None;
                    }
                    PairPhase::UserUnanswered => {
                        if pending_id.is_some() {
                            slow_start = turn_start;
                        } else {
                            phase = PairPhase::Assistant;
                            turn_start = index;
                        }
                    }
                    PairPhase::UserMany => {
                        if check_many_turn_pair(messages, turn_start, index) {
                            phase = PairPhase::Assistant;
                            turn_start = index;
                            pending_id = None;
                        } else {
                            slow_start = turn_start;
                        }
                    }
                    PairPhase::Assistant | PairPhase::AssistantMany => {}
                }
            } else {
                match phase {
                    PairPhase::Start => {
                        phase = PairPhase::UserUnanswered;
                        turn_start = index;
                    }
                    PairPhase::Assistant => {
                        phase = PairPhase::UserUnanswered;
                    }
                    PairPhase::AssistantMany => {
                        phase = PairPhase::UserMany;
                    }
                    PairPhase::UserUnanswered | PairPhase::UserDone | PairPhase::UserMany => {}
                }
            }
        }
        let final_assistant = index == last && is_assistant;
        match &message.content {
            InputContent::String(text) => {
                if is_blank(text) && !final_assistant {
                    return Err(empty_content_error(index, &message.role));
                }
                if final_assistant && ends_with_whitespace(text) {
                    return Err(prefill_trailing_whitespace_error());
                }
            }
            InputContent::Blocks(blocks) => {
                if blocks.is_empty() {
                    if !final_assistant {
                        return Err(empty_content_error(index, &message.role));
                    }
                    continue;
                }
                // Single pass preserving `empty_text_block` precedence over
                // `tool_use_input_not_an_object`.
                let mut first_bad_tool_use: Option<(usize, &ToolUseBlock)> = None;
                for (position, block) in blocks.iter().enumerate() {
                    match block {
                        InputContentBlock::Text(text) if is_blank(&text.text) => {
                            return Err(empty_text_block_error(index));
                        }
                        InputContentBlock::ToolUse(tool_use) => {
                            if first_bad_tool_use.is_none() && !tool_use.input.is_object() {
                                first_bad_tool_use = Some((position, tool_use));
                            }
                            if CHECK_PAIRING
                                && phase == PairPhase::Assistant
                                && slow_start == usize::MAX
                            {
                                let id = tool_use.id.as_str();
                                match pending_id {
                                    None => pending_id = Some(id),
                                    Some(first) if first == id => {}
                                    Some(_) => phase = PairPhase::AssistantMany,
                                }
                            }
                        }
                        InputContentBlock::ToolResult(result)
                            if CHECK_PAIRING
                                && !is_assistant
                                && phase != PairPhase::UserMany
                                && slow_start == usize::MAX =>
                        {
                            if phase == PairPhase::UserUnanswered
                                && pending_id == Some(result.tool_use_id.as_str())
                            {
                                phase = PairPhase::UserDone;
                            } else {
                                slow_start = turn_start;
                            }
                        }
                        _ => {}
                    }
                }
                if let Some((position, tool_use)) = first_bad_tool_use {
                    return Err(tool_use_input_not_an_object_error(
                        index, position, tool_use,
                    ));
                }
                if final_assistant {
                    if let Some(InputContentBlock::Text(text)) = blocks.last() {
                        if ends_with_whitespace(&text.text) {
                            return Err(prefill_trailing_whitespace_error());
                        }
                    }
                }
            }
        }
    }
    if CHECK_PAIRING && slow_start == usize::MAX {
        match phase {
            PairPhase::AssistantMany | PairPhase::UserMany => slow_start = turn_start,
            PairPhase::Assistant | PairPhase::UserUnanswered if pending_id.is_some() => {
                slow_start = turn_start;
            }
            _ => {}
        }
    }
    Ok((slow_start != usize::MAX).then_some(slow_start))
}

/// Non-system message roles that form conversation turns.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TurnRole {
    User,
    Assistant,
}

fn turn_role(role: &Role) -> Option<TurnRole> {
    match role {
        Role::User => Some(TurnRole::User),
        Role::Assistant => Some(TurnRole::Assistant),
        Role::System => None,
    }
}

/// Returns the next user or assistant turn at or after `pos` as `(role, start, slice)`,
/// combining consecutive same-role messages with `Role::System` transparent. `start` indexes
/// the first non-system message; `slice` runs up to the next turn (or the end of `messages`)
/// and holds any `Role::System` messages between or after the turn's messages, which readers skip.
fn next_turn(messages: &[InputMessage], pos: usize) -> Option<(TurnRole, usize, &[InputMessage])> {
    let (offset, role) = messages
        .get(pos..)?
        .iter()
        .enumerate()
        .find_map(|(i, message)| turn_role(&message.role).map(|r| (i, r)))?;
    let start = pos + offset;
    let mut end = start + 1;
    while messages
        .get(end)
        .is_some_and(|message| turn_role(&message.role).is_none_or(|r| r == role))
    {
        end += 1;
    }
    Some((role, start, messages.get(start..end)?))
}

fn turn_tool_use_ids(turn: &[InputMessage]) -> impl Iterator<Item = &str> + Clone {
    turn.iter()
        .filter(|message| message.role != Role::System)
        .flat_map(|message| match &message.content {
            InputContent::Blocks(blocks) => blocks.as_slice(),
            InputContent::String(_) => &[],
        })
        .filter_map(|block| match block {
            InputContentBlock::ToolUse(tool_use) => {
                #[cfg(test)]
                count_pending_ids_read(1);
                Some(tool_use.id.as_str())
            }
            _ => None,
        })
}

enum AnswerStatus {
    Unexpected,
    Answered,
    Duplicate,
}

/// Pending `tool_use` ids from the preceding assistant turn: 0 or 1 distinct id
/// stays inline without allocating; 2 or more spill once to a pre-sized
/// `HashMap` so probing stays O(1) per `tool_result` without rehashing.
enum PendingToolUses<'a> {
    None,
    One {
        id: &'a str,
        answered: bool,
    },
    Many {
        answered: HashMap<&'a str, bool>,
        open: usize,
    },
}

impl<'a> PendingToolUses<'a> {
    fn from_ids(mut ids: impl Iterator<Item = &'a str> + Clone) -> Self {
        let Some(first) = ids.next() else {
            return Self::None;
        };
        let second = loop {
            let Some(id) = ids.next() else {
                return Self::One {
                    id: first,
                    answered: false,
                };
            };
            if id != first {
                break id;
            }
        };
        let mut answered = HashMap::with_capacity(2 + ids.clone().count());
        answered.insert(first, false);
        answered.insert(second, false);
        let mut open = 2;
        for id in ids {
            if answered.insert(id, false).is_none() {
                open += 1;
            }
        }
        Self::Many { answered, open }
    }

    fn mark_answered(&mut self, id: &str) -> AnswerStatus {
        match self {
            Self::None => AnswerStatus::Unexpected,
            Self::One { id: only, .. } if *only != id => AnswerStatus::Unexpected,
            Self::One { answered, .. } => {
                if std::mem::replace(answered, true) {
                    AnswerStatus::Duplicate
                } else {
                    AnswerStatus::Answered
                }
            }
            Self::Many { answered, open } => {
                let Some(done) = answered.get_mut(id) else {
                    return AnswerStatus::Unexpected;
                };
                if std::mem::replace(done, true) {
                    AnswerStatus::Duplicate
                } else {
                    *open -= 1;
                    AnswerStatus::Answered
                }
            }
        }
    }

    fn is_open(&self) -> bool {
        match self {
            Self::None => false,
            Self::One { answered, .. } => !answered,
            Self::Many { open, .. } => *open != 0,
        }
    }

    fn is_answered(&self, id: &str) -> bool {
        match self {
            Self::None => false,
            Self::One { id: only, answered } => *only == id && *answered,
            Self::Many { answered, .. } => answered.get(id) == Some(&true),
        }
    }
}

#[cold]
#[inline(never)]
fn unexpected_tool_use_id_error(index: usize, position: usize, id: &str) -> ValidationError {
    invalid(
        "unexpected_tool_use_id",
        format!(
            "messages.{index}.content.{position}: unexpected `tool_use_id` \
             found in `tool_result` blocks: {id}. Each `tool_result` block \
             must have a corresponding `tool_use` block in the previous \
             message."
        ),
    )
}

#[cold]
#[inline(never)]
fn duplicate_tool_result_error(index: usize, position: usize, id: &str) -> ValidationError {
    invalid(
        "duplicate_tool_result",
        format!(
            "messages.{index}.content.{position}: `tool_result` blocks must \
             each answer a different `tool_use_id`: {id} is answered twice."
        ),
    )
}

#[cold]
#[inline(never)]
fn unanswered_tool_uses<'a>(at: usize, ids: impl IntoIterator<Item = &'a str>) -> ValidationError {
    let mut joined = String::new();
    for (index, id) in ids.into_iter().enumerate() {
        if index > 0 {
            joined.push_str(", ");
        }
        joined.push_str(id);
    }
    invalid(
        "tool_use_without_tool_result",
        format!(
            "messages.{at}: `tool_use` ids were found without `tool_result` blocks \
             immediately after: {joined}. Each `tool_use` block must have a corresponding \
             `tool_result` block in the next message."
        ),
    )
}

#[inline(never)]
fn validate_tool_pairing(
    messages: &[InputMessage],
    start_pos: usize,
    end_pos: usize,
) -> Result<(), ValidationError> {
    let slice = messages.get(..end_pos).unwrap_or(messages);
    let mut pending_turn: Option<(usize, &[InputMessage])> = None;
    let mut pos = start_pos;
    while let Some((role, start, turn)) = next_turn(slice, pos) {
        pos = start + turn.len();
        match role {
            TurnRole::Assistant => {
                pending_turn = Some((start, turn));
            }
            TurnRole::User => {
                let prev = pending_turn.take();
                let mut pending = prev.map_or(PendingToolUses::None, |(_, assistant_turn)| {
                    PendingToolUses::from_ids(turn_tool_use_ids(assistant_turn))
                });
                for (offset, message) in turn.iter().enumerate() {
                    if message.role == Role::System {
                        continue;
                    }
                    let InputContent::Blocks(blocks) = &message.content else {
                        continue;
                    };
                    let index = start + offset;
                    for (position, block) in blocks.iter().enumerate() {
                        let InputContentBlock::ToolResult(result) = block else {
                            continue;
                        };
                        let id = result.tool_use_id.as_str();
                        #[cfg(test)]
                        count_pending_ids_read(1);
                        match pending.mark_answered(id) {
                            AnswerStatus::Unexpected => {
                                return Err(unexpected_tool_use_id_error(index, position, id));
                            }
                            AnswerStatus::Duplicate => {
                                return Err(duplicate_tool_result_error(index, position, id));
                            }
                            AnswerStatus::Answered => {}
                        }
                    }
                }
                if let Some((pending_at, assistant_turn)) = prev.filter(|_| pending.is_open()) {
                    return Err(unanswered_tool_uses(
                        pending_at,
                        turn_tool_use_ids(assistant_turn).filter(|id| !pending.is_answered(id)),
                    ));
                }
            }
        }
    }
    if let Some((pending_at, assistant_turn)) = pending_turn {
        let mut ids = turn_tool_use_ids(assistant_turn).peekable();
        if ids.peek().is_some() {
            return Err(unanswered_tool_uses(pending_at, ids));
        }
    }
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// Kept per thread because the test harness runs each test on its own thread.
    static PENDING_IDS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_pending_ids_read(ids: usize) {
    PENDING_IDS_READ.with(|count| count.set(count.get() + ids as u64));
}

#[cfg(test)]
fn pending_ids_read() -> u64 {
    PENDING_IDS_READ.with(std::cell::Cell::get)
}

const MAX_STOP_SEQUENCES: usize = 64;

#[inline(never)]
fn validate_stop_sequences(sequences: &[String]) -> Result<(), ValidationError> {
    if sequences.len() > MAX_STOP_SEQUENCES {
        return Err(invalid(
            "too_many_stop_sequences",
            format!(
                "stop_sequences: at most {MAX_STOP_SEQUENCES} stop sequences are allowed, but \
                 the request has {}",
                sequences.len()
            ),
        ));
    }
    if sequences.iter().any(|sequence| is_blank(sequence)) {
        return Err(invalid(
            "invalid_stop_sequence",
            "stop_sequences: each stop sequence must contain non-whitespace".to_owned(),
        ));
    }
    sequences
        .iter()
        .try_for_each(|sequence| validate_stop_sequence_len("stop_sequences", sequence))
}

fn tool_name(tool: &Tool) -> Option<&str> {
    match tool {
        Tool::Custom(tool) => Some(&tool.name),
        Tool::ToolSearch(tool) => Some(&tool.name),
        Tool::Bash(tool) => Some(&tool.name),
        Tool::TextEditor(tool) => Some(&tool.name),
        Tool::WebSearch(tool) => Some(&tool.name),
        Tool::McpToolset(_) => None,
    }
}

fn validate_single_tool(index: usize, tool: &Tool) -> Result<(), ValidationError> {
    let Tool::Custom(custom) = tool else {
        return Ok(());
    };
    if custom.name.len() > 128 && custom.name.chars().count() > 128 {
        return Err(invalid(
            "tool_name_too_long",
            format!("tools.{index}.custom.name: String should have at most 128 characters"),
        ));
    }
    let well_formed = !custom.name.is_empty()
        && custom
            .name
            .as_bytes()
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || *byte == b'-');
    if !well_formed {
        return Err(invalid(
            "invalid_tool_name",
            format!(
                "tools.{index}.custom.name: String should match pattern '^[a-zA-Z0-9_-]{{1,128}}$'"
            ),
        ));
    }
    if custom.input_schema.schema_type != "object" {
        return Err(invalid(
            "invalid_input_schema_type",
            format!("tools.{index}.custom.input_schema.type: Input should be 'object'"),
        ));
    }
    if let Some(field) = custom
        .extra
        .keys()
        .find(|key| !PASSTHROUGH_CUSTOM_TOOL_FIELDS.contains(&key.as_str()))
    {
        return Err(invalid(
            "unknown_tool_field",
            format!("tools.{index}.custom.{field}: Extra inputs are not permitted"),
        ));
    }
    Ok(())
}

#[inline(never)]
fn validate_tools(tools: &[Tool]) -> Result<(), ValidationError> {
    match tools {
        [] => Ok(()),
        [only] => validate_single_tool(0, only),
        [first, second] => {
            validate_single_tool(0, first)?;
            if let (Some(a), Some(b)) = (tool_name(first), tool_name(second)) {
                if a == b {
                    return Err(invalid(
                        "duplicate_tool_names",
                        "tools: Tool names must be unique.".to_owned(),
                    ));
                }
            }
            validate_single_tool(1, second)
        }
        _ => {
            let mut names: HashSet<&str> = HashSet::with_capacity(tools.len());
            for (index, tool) in tools.iter().enumerate() {
                if let Some(name) = tool_name(tool) {
                    if !names.insert(name) {
                        return Err(invalid(
                            "duplicate_tool_names",
                            "tools: Tool names must be unique.".to_owned(),
                        ));
                    }
                }
                validate_single_tool(index, tool)?;
            }
            Ok(())
        }
    }
}

#[inline(never)]
fn validate_output_format(req: &CreateMessageRequest) -> Result<(), ValidationError> {
    let under = [
        (
            "output_config.format",
            req.output_config
                .as_ref()
                .and_then(|config| config.format.as_ref()),
        ),
        ("output_format", req.output_format.as_deref()),
    ];
    for (field, format) in under {
        if format.is_some_and(|format| !format.schema().is_object()) {
            return Err(invalid(
                "output_format_schema_not_an_object",
                format!("{field}.schema: Input should be a valid dictionary"),
            ));
        }
    }
    Ok(())
}

/// `enabled` needs a budget of at least 1024 tokens (that it stays under
/// `max_tokens` depends on the betas, the rule of [`validate_with_betas`]);
/// `between_tools` takes `type` alone (the public API refuses `display`,
/// `budget_tokens` or `block_binding` sent with it).
#[inline(never)]
fn validate_thinking(req: &CreateMessageRequest) -> Result<(), ValidationError> {
    match &req.thinking {
        Some(ThinkingConfig::Enabled { budget_tokens, .. })
            if budget_tokens.is_none_or(|b| b < 1024) =>
        {
            validate_thinking_budget_for(
                req.thinking.as_ref(),
                Some(u32::MAX),
                MessagesBetas::default(),
                ProviderProfile::for_model(&req.model).mutates_messages(),
            )
        }
        Some(ThinkingConfig::BetweenTools { other }) if !other.is_empty() => {
            let mut fields: Vec<&str> = other.keys().map(String::as_str).collect();
            fields.sort_unstable();
            let refusals: Vec<String> = fields
                .iter()
                .map(|field| {
                    format!("thinking.between_tools.{field}: Extra inputs are not permitted")
                })
                .collect();
            Err(invalid(
                "thinking_between_tools_takes_no_other_field",
                refusals.join("; "),
            ))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};
    use validator::Validate;

    fn request(body: Value) -> CreateMessageRequest {
        let mut body = body;
        let object = body.as_object_mut().expect("an object");
        object.entry("model").or_insert(json!("m"));
        object.entry("max_tokens").or_insert(json!(64));
        object
            .entry("messages")
            .or_insert(json!([{"role": "user", "content": "hi"}]));
        serde_json::from_value(body).expect("a well-formed request")
    }

    fn rejection(body: Value) -> String {
        request(body)
            .validate()
            .expect_err("the public API refuses this shape")
            .to_string()
    }

    fn accepted(body: Value) {
        request(body)
            .validate()
            .expect("the public API accepts this shape");
    }

    use super::*;
    use crate::{
        messages::CountMessageTokensRequest,
        sampling_params::{validate_top_k_value, validate_top_p_value},
    };

    #[test]
    fn sampling_parameters_take_the_public_range() {
        assert!(rejection(json!({"temperature": 2.0})).contains("temperature: range: 0..1"));
        assert!(rejection(json!({"temperature": -1.0})).contains("temperature: range: 0..1"));
        assert!(rejection(json!({"top_p": 1.5})).contains("top_p: range: (0, 1]"));
        assert!(rejection(json!({"top_p": -0.5})).contains("top_p: range: (0, 1]"));
        accepted(json!({"temperature": 1.0, "top_p": 1.0, "top_k": 1}));
        accepted(json!({"temperature": 0.0, "top_p": 0.5, "top_k": 40}));
    }

    #[test]
    fn a_nucleus_of_nothing_and_a_top_k_of_zero_are_refused() {
        assert!(rejection(json!({"top_p": 0.0})).contains("top_p: range: (0, 1]"));
        assert!(rejection(json!({"top_k": 0})).contains("top_k: range: 1..2147483647"));
    }

    #[test]
    fn a_top_p_the_wires_would_carry_as_zero_is_refused() {
        // The engines' wires carry top_p as an f32: a positive value below its smallest magnitude
        // arrives as the zero the engines read as an omitted field.
        assert_eq!((1e-46_f64 as f32).to_bits(), 0);
        assert!((1e-45_f64 as f32) > 0.0);
        accepted(json!({"top_p": 1e-45}));
        assert!(rejection(json!({"top_p": 1e-46})).contains("top_p: range: (0, 1]"));
    }

    #[test]
    fn a_top_k_above_the_wires_signed_range_is_refused() {
        // The engines' wires carry top_k as an i32: u32::MAX wraps to -1 ("disabled") and
        // i32::MAX + 1 to i32::MIN (an engine error).
        accepted(json!({"top_k": i32::MAX}));
        assert!(rejection(json!({"top_k": i32::MAX as u32 + 1}))
            .contains("top_k: range: 1..2147483647"));
        assert!(rejection(json!({"top_k": u32::MAX})).contains("top_k: range: 1..2147483647"));
    }

    #[test]
    fn the_bounds_are_the_chat_and_responses_bounds() {
        // A value within a rounding step above 1 is 1.0 as an f32 and passes Chat and Responses;
        // Messages keeps the public API's bound as given.
        for (value, chat_accepts, messages_accepts) in [
            (json!(0.0), false, false),
            (json!(1e-46), false, false),
            (json!(1e-45), true, true),
            (json!(0.5), true, true),
            (json!(1.0), true, true),
            (json!(1.000_000_01), true, false),
            (json!(1.5), false, false),
            (json!(-0.5), false, false),
        ] {
            let as_chat: f32 = serde_json::from_value(value.clone()).expect("a number");
            assert_eq!(
                validate_top_p_value(as_chat).is_ok(),
                chat_accepts,
                "chat top_p {value}"
            );
            assert_eq!(
                request(json!({"top_p": value})).validate().is_ok(),
                messages_accepts,
                "messages top_p {value}"
            );
        }
        for (value, accepted_everywhere) in [(0, false), (1, true), (40, true), (i32::MAX, true)] {
            assert_eq!(
                validate_top_k_value(value).is_ok(),
                accepted_everywhere,
                "chat top_k {value}"
            );
            assert_eq!(
                request(json!({"top_k": value})).validate().is_ok(),
                accepted_everywhere,
                "messages top_k {value}"
            );
        }
    }

    #[test]
    fn messages_carry_content_except_the_final_prefill() {
        assert!(
            rejection(json!({"messages": [{"role": "user", "content": ""}]}))
                .contains("messages.0: user messages must have non-empty content")
        );
        assert!(
            rejection(json!({"messages": [{"role": "user", "content": []}]}))
                .contains("messages.0: user messages must have non-empty content")
        );
        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "   "}
        ]}))
        .contains("messages.2: user messages must have non-empty content"));
        assert!(rejection(json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": ""}]}
        ]}))
        .contains("messages.0: text content blocks must be non-empty"));
        accepted(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": ""}
        ]}));
        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "The answer is "}
        ]}))
        .contains("final assistant content cannot end with trailing whitespace"));
        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "The answer is\n"}]}
        ]}))
        .contains("final assistant content cannot end with trailing whitespace"));
        accepted(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "system", "content": []},
            {"role": "system", "content": [{"type": "text", "text": ""}]},
            {"role": "user", "content": "again"}
        ]}));
    }

    fn tool_use(id: &str) -> Value {
        json!({"type": "tool_use", "id": id, "name": "get_weather", "input": {"city": "Paris"}})
    }

    fn tool_result(id: &str) -> Value {
        json!({"type": "tool_result", "tool_use_id": id, "content": "sunny"})
    }

    #[test]
    fn tool_use_and_tool_result_blocks_pair_up() {
        accepted(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_b"), tool_result("toolu_a")]}
        ]}));
        let missing = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a")]}
        ]}));
        assert!(
            missing.contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_b"),
            "{missing}"
        );
        let unknown = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_wrong")]}
        ]}));
        assert!(
            unknown.contains("messages.2.content.0: unexpected `tool_use_id` found in `tool_result` blocks: toolu_wrong"),
            "{unknown}"
        );
        let orphan = rejection(json!({"messages": [
            {"role": "user", "content": [tool_result("toolu_probe")]}
        ]}));
        assert!(
            orphan.contains("messages.0.content.0: unexpected `tool_use_id` found in `tool_result` blocks: toolu_probe"),
            "{orphan}"
        );
        let trailing = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]}
        ]}));
        assert!(
            trailing.contains("messages.1: `tool_use` ids were found without"),
            "{trailing}"
        );
        let twice = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a"), tool_result("toolu_a")]}
        ]}));
        assert!(
            twice.contains("messages.2.content.1: `tool_result` blocks must each answer a different `tool_use_id`: toolu_a is answered twice."),
            "{twice}"
        );
    }

    #[test]
    fn a_call_id_that_stands_twice_in_a_turn_is_one_id_to_answer() {
        accepted(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a")]}
        ]}));
        let again = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a"), tool_result("toolu_a")]}
        ]}));
        assert!(
            again.contains("messages.2.content.1: `tool_result` blocks must each answer a different `tool_use_id`: toolu_a is answered twice."),
            "{again}"
        );
        let open = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_b")]}
        ]}));
        assert!(
            open.contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a, toolu_a. Each `tool_use` block"),
            "{open}"
        );
    }

    /// Pairing a spilled turn of `N` distinct calls costs `3 * N - 2` reads: `N` to index, `N - 2`
    /// to size the map once, and `N` to probe.
    #[test]
    fn a_turn_of_many_tool_calls_pairs_up_in_linear_reads() {
        let reads = [1_000usize, 8_000].map(|calls| {
            let ids: Vec<String> = (0..calls).map(|i| format!("toolu_{i:06}")).collect();
            let uses: Vec<Value> = ids.iter().map(|id| tool_use(id)).collect();
            let results: Vec<Value> = ids.iter().map(|id| tool_result(id)).collect();
            let req = request(json!({"messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": uses},
                {"role": "user", "content": results}
            ]}));
            let before = pending_ids_read();
            req.validate().expect("every call is answered once");
            pending_ids_read() - before
        });
        assert_eq!(reads, [2_998, 23_998]);
    }

    #[test]
    fn a_tool_use_input_is_an_object() {
        let with_input = |input: Value| {
            json!({"messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "toolu_a", "name": "get_weather", "input": input}
                ]},
                {"role": "user", "content": [tool_result("toolu_a")]}
            ], "system": "You are terse."})
        };
        let string = rejection(with_input(json!("Paris")));
        assert!(
            string.contains(
                "messages.1.content.1.tool_use.input: Input should be a valid dictionary \
                 (the tool_use block toolu_a for get_weather carries a string)"
            ),
            "{string}"
        );
        for (other, kind) in [
            (json!(["Paris"]), "an array"),
            (json!(1), "a number"),
            (json!(null), "null"),
        ] {
            let refused = rejection(with_input(other.clone()));
            assert!(
                refused.contains(&format!(
                    "messages.1.content.1.tool_use.input: Input should be a valid dictionary \
                     (the tool_use block toolu_a for get_weather carries {kind})"
                )),
                "{other}: {refused}"
            );
        }
        accepted(with_input(json!({"city": "Paris"})));
        accepted(with_input(json!({})));
    }

    #[test]
    fn consecutive_same_role_messages_pair_as_one_turn() {
        accepted(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_b")]}
        ]}));
        accepted(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "assistant", "content": "Let me check that."},
            {"role": "system", "content": "stay brief"},
            {"role": "user", "content": [tool_result("toolu_a")]}
        ]}));
        let still_missing = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a")]},
            {"role": "user", "content": "and tomorrow?"}
        ]}));
        assert!(still_missing.contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_b"), "{still_missing}");
    }

    #[test]
    fn tool_pairing_preserves_refusals_across_inline_and_interleaved_system_turns() {
        accepted(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "system", "content": [tool_use("toolu_sys")]},
            {"role": "assistant", "content": [tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a")]},
            {"role": "system", "content": [tool_result("toolu_sys_res")]},
            {"role": "user", "content": [tool_result("toolu_b")]}
        ]}));
        accepted(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b"), tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a"), tool_result("toolu_b")]}
        ]}));
        accepted(json!({"messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a")]}
        ]}));
        accepted(json!({"messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "system", "content": "stay brief"},
            {"role": "user", "content": [tool_result("toolu_a")]}
        ]}));
        let leading_system = rejection(json!({"messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": "never mind"}
        ]}));
        assert!(
            leading_system.contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a."),
            "{leading_system}"
        );
        let shifted = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": "checking"},
            {"role": "system", "content": "stay brief"},
            {"role": "user", "content": [tool_result("toolu_wrong")]}
        ]}));
        assert!(
            shifted.contains("messages.4.content.0: unexpected `tool_use_id` found in `tool_result` blocks: toolu_wrong"),
            "{shifted}"
        );
        let missing_dup = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_a")]},
            {"role": "user", "content": "never mind"}
        ]}));
        assert!(
            missing_dup.contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a, toolu_a. Each `tool_use` block"),
            "{missing_dup}"
        );
        let trailing_multi = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]}
        ]}));
        assert!(
            trailing_multi.contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a, toolu_b. Each `tool_use` block"),
            "{trailing_multi}"
        );
        let extra_after_one = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a"), tool_result("toolu_extra")]}
        ]}));
        assert!(
            extra_after_one.contains("messages.2.content.1: unexpected `tool_use_id` found in `tool_result` blocks: toolu_extra"),
            "{extra_after_one}"
        );
        let unknown_in_many = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a"), tool_result("toolu_b"), tool_result("toolu_x")]}
        ]}));
        assert!(
            unknown_in_many.contains("messages.2.content.2: unexpected `tool_use_id` found in `tool_result` blocks: toolu_x"),
            "{unknown_in_many}"
        );
        let dup_in_many = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "user", "content": [tool_result("toolu_a"), tool_result("toolu_a")]}
        ]}));
        assert!(
            dup_in_many.contains("messages.2.content.1: `tool_result` blocks must each answer a different `tool_use_id`: toolu_a is answered twice."),
            "{dup_in_many}"
        );
        let result_after_plain = rejection(json!({"messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "sunny"},
            {"role": "user", "content": [tool_result("toolu_orphan")]}
        ]}));
        assert!(
            result_after_plain.contains("messages.2.content.0: unexpected `tool_use_id` found in `tool_result` blocks: toolu_orphan"),
            "{result_after_plain}"
        );
    }

    #[test]
    fn stop_sequences_carry_text() {
        assert!(rejection(json!({"stop_sequences": ["   "]}))
            .contains("stop_sequences: each stop sequence must contain non-whitespace"));
        accepted(json!({"stop_sequences": ["END", " stop "]}));
    }

    #[test]
    fn stop_sequences_are_bounded_in_count_and_length() {
        accepted(json!({"stop_sequences": vec!["s".repeat(1024); 64]}));

        assert!(rejection(json!({"stop_sequences": vec!["END"; 65]}))
            .contains("stop_sequences: at most 64 stop sequences are allowed"));
        assert!(
            rejection(json!({"stop_sequences": ["END", "s".repeat(1025)]})).contains(
                "Invalid 'stop_sequences': each stop sequence must be at most 1024 bytes"
            )
        );
    }

    fn custom_tool(name: &str) -> Value {
        json!({"name": name, "description": "d", "input_schema": {"type": "object", "properties": {}}})
    }

    #[test]
    fn tool_definitions_follow_the_public_contract() {
        assert!(
            rejection(json!({"tools": [custom_tool("a"), custom_tool("a")]}))
                .contains("tools: Tool names must be unique.")
        );
        assert!(rejection(json!({"tools": [custom_tool("get weather!")]}))
            .contains("tools.0.custom.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'"));
        assert!(rejection(json!({"tools": [custom_tool(&"x".repeat(129))]}))
            .contains("tools.0.custom.name: String should have at most 128 characters"));
        assert!(rejection(json!({"tools": [
            {"name": "a", "input_schema": {"type": "string"}}
        ]}))
        .contains("tools.0.custom.input_schema.type: Input should be 'object'"));
        assert!(rejection(json!({"tools": [
            {"name": "a", "input_schema": {"type": "object"}, "banana": 1}
        ]}))
        .contains("tools.0.custom.banana: Extra inputs are not permitted"));
        accepted(json!({"tools": [
            {"name": "a", "input_schema": {"type": "object"}, "strict": true}
        ]}));
        accepted(json!({"tools": [custom_tool("get_weather-v2"), custom_tool("other")]}));
    }

    #[test]
    fn thinking_budget_is_bounded() {
        assert!(rejection(
            json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 1023}})
        )
        .contains("thinking.enabled.budget_tokens: Input should be greater than or equal to 1024"));
        accepted(
            json!({"max_tokens": 4096, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
        );
        // Whether the budget stays under max_tokens depends on the betas:
        // validate_with_betas decides, not the body alone.
        accepted(
            json!({"max_tokens": 1024, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
        );
        // Thinking beside `temperature` is accepted: a served model may take both.
        accepted(
            json!({"max_tokens": 4096, "temperature": 0.6, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
        );
    }

    #[test]
    fn betas_are_the_headers_dated_names() {
        let none = MessagesBetas::from_header_values([]);
        assert!(!none.message_threads() && !none.interleaved_thinking());
        let values = [
            "fine-grained-tool-streaming-2025-05-14, interleaved-thinking-2025-05-14",
            "message-threads-2026-08-12",
        ];
        let listed = MessagesBetas::from_header_values(values);
        assert!(listed.interleaved_thinking() && listed.message_threads());
        assert!(MessagesBetas::values_name(
            values,
            "fine-grained-tool-streaming"
        ));
        assert!(!MessagesBetas::values_name(values, "fine-grained"));
        assert!(!MessagesBetas::values_name(values, "threads"));
        for undated in [
            "message-threads",
            "message-threads-2026-8-12",
            "message-threads-v2-2026-08-12",
        ] {
            let betas = MessagesBetas::from_header_values([undated]);
            assert!(!betas.message_threads(), "{undated}");
            assert!(
                !MessagesBetas::values_name([undated], "message-threads"),
                "{undated}"
            );
        }
        assert!(MessagesBetas::values_name(
            ["token-counting-2024-11-01"],
            "token-counting"
        ));
        assert!(!MessagesBetas::values_name(
            ["token-counting-2024-11-01"],
            "token"
        ));
    }

    #[test]
    fn thinking_budget_must_stay_under_max_tokens_unless_interleaved() {
        let with_budget = |max_tokens: u32, budget_tokens: u32| {
            request(json!({
                "max_tokens": max_tokens,
                "thinking": {"type": "enabled", "budget_tokens": budget_tokens},
            }))
        };
        let plain = MessagesBetas::default();
        assert!(validate_with_betas(&with_budget(4096, 1024), plain).is_ok());
        let refused = validate_with_betas(&with_budget(1024, 1024), plain).expect_err("refused");
        assert_eq!(refused.code, "thinking_budget_exceeds_max_tokens");
        assert_eq!(
            refused.message.as_deref(),
            Some("`max_tokens` must be greater than `thinking.budget_tokens`")
        );
        let interleaved = MessagesBetas::from_header_values([
            "fine-grained-tool-streaming-2025-05-14,interleaved-thinking-2025-05-14",
        ]);
        assert!(validate_with_betas(&with_budget(1024, 1024), interleaved).is_ok());
        assert!(validate_with_betas(&with_budget(1024, 8192), interleaved).is_ok());
    }

    #[test]
    fn a_thread_field_needs_the_message_threads_beta() {
        let thread = request(json!({"thread": {"type": "create"}}));
        let plain = MessagesBetas::default();
        assert!(validate_with_betas(&request(json!({})), plain).is_ok());
        let refused = validate_with_betas(&thread, plain).expect_err("refused");
        assert_eq!(refused.code, "thread_beta_required");
        assert_eq!(
            refused.message.as_deref(),
            Some("`thread` requires the `anthropic-beta: message-threads-2026-08-12` header")
        );
        let named = MessagesBetas::from_header_values([
            "interleaved-thinking-2025-05-14, message-threads-2026-08-12",
        ]);
        assert!(validate_with_betas(&thread, named).is_ok());
    }

    #[test]
    fn an_unknown_field_in_a_message_does_not_deserialize() {
        let err = serde_json::from_value::<CreateMessageRequest>(json!({
            "model": "m", "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi", "extra": 1}]
        }))
        .expect_err("the public API refuses an unknown field in a message")
        .to_string();
        assert!(err.contains("extra"), "{err}");
    }

    #[test]
    fn between_tools_takes_no_other_field() {
        assert!(request(json!({"thinking": {"type": "between_tools"}}))
            .validate()
            .is_ok());
        let refusal = rejection(json!({
            "thinking": {"type": "between_tools", "display": "omitted", "budget_tokens": 2048}
        }));
        assert!(
            refusal.contains(
                "thinking.between_tools.budget_tokens: Extra inputs are not permitted; \
                 thinking.between_tools.display: Extra inputs are not permitted"
            ),
            "{refusal}"
        );
    }

    #[test]
    fn an_output_formats_schema_is_an_object() {
        for field in ["output_config.format", "output_format"] {
            let body = |schema: Value| {
                let format = json!({"type": "json_schema", "schema": schema});
                match field {
                    "output_format" => json!({"output_format": format}),
                    _ => json!({"output_config": {"format": format}}),
                }
            };
            accepted(body(json!({"type": "object"})));
            assert!(
                rejection(body(json!("an object"))).contains(&format!(
                    "{field}.schema: Input should be a valid dictionary"
                )),
                "{field}"
            );
        }
    }

    #[test]
    fn the_thread_field_reads_the_public_shapes() {
        assert_eq!(
            request(json!({"thread": {"type": "create"}})).thread,
            Some(MessageThread::Create)
        );
        assert_eq!(
            request(json!({"thread": {"type": "continue", "previous_message_id": "msg_1"}})).thread,
            Some(MessageThread::Continue {
                previous_message_id: "msg_1".to_string()
            })
        );
        let body = json!({
            "model": "m", "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}],
            "thread": {"type": "continue"}
        });
        let refused = serde_json::from_value::<CreateMessageRequest>(body)
            .expect_err("a continue names its previous message")
            .to_string();
        assert!(refused.contains("previous_message_id"), "{refused}");
    }

    #[test]
    fn a_continue_request_sends_no_system_or_tools() {
        let cont = json!({"type": "continue", "previous_message_id": "msg_1"});
        accepted(json!({"thread": cont}));
        assert!(rejection(json!({"thread": cont, "system": "be brief"}))
            .contains("thread: a continue request sends no system:"));
        let tools = json!([{"name": "f", "input_schema": {"type": "object"}}]);
        assert!(rejection(json!({"thread": cont, "tools": tools}))
            .contains("thread: a continue request sends no tools:"));
        assert!(
            rejection(json!({"thread": cont, "system": "be brief", "tools": tools}))
                .contains("thread: a continue request sends no system or tools:")
        );
        let result_first = json!([{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}
        ]}]);
        accepted(json!({"thread": cont, "messages": result_first}));
        // The fixed fields a continue request repeats include `tool_choice`,
        // judged against the thread's tools once the conversation is rebuilt.
        accepted(json!({"thread": cont, "tool_choice": {"type": "tool", "name": "f"}}));
        assert!(
            rejection(json!({"tool_choice": {"type": "tool", "name": "f"}}))
                .contains("'tool_choice' is only allowed when 'tools' are specified")
        );
        assert!(
            rejection(json!({"thread": {"type": "create"}, "messages": result_first}))
                .contains("unexpected `tool_use_id`")
        );
        assert!(rejection(json!({"messages": result_first})).contains("unexpected `tool_use_id`"));
    }

    #[test]
    fn a_count_takes_no_thread() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "thread": {"type": "create"}
        });
        let request: CountMessageTokensRequest =
            serde_json::from_value(body).expect("a well-formed count request");
        let refused = request
            .validate()
            .expect_err("a count takes no thread")
            .to_string();
        assert!(
            refused.contains("thread: count_tokens takes no thread"),
            "{refused}"
        );
    }

    /// `is_blank` and `ends_with_whitespace` match `str::trim().is_empty()` and
    /// `str::ends_with(char::is_whitespace)` for all 128 ASCII bytes (including
    /// `0x0B` vertical tab) and all 19 non-ASCII Unicode `White_Space` chars.
    #[test]
    fn ascii_and_unicode_whitespace_helpers_match_std() {
        assert!(is_blank(""));
        assert!(!ends_with_whitespace(""));
        for byte in 0u8..=0x7Fu8 {
            let s = (byte as char).to_string();
            assert_eq!(is_blank(&s), s.trim().is_empty(), "byte {byte:#04x}");
            let trailed = format!("x{}", byte as char);
            assert_eq!(
                ends_with_whitespace(&trailed),
                trailed.ends_with(char::is_whitespace),
                "trailing byte {byte:#04x}"
            );
        }
        let unicode_samples = [
            "\u{0085}",
            "\u{00A0}",
            "\u{1680}",
            "\u{2000}",
            "\u{2001}",
            "\u{2002}",
            "\u{2003}",
            "\u{2004}",
            "\u{2005}",
            "\u{2006}",
            "\u{2007}",
            "\u{2008}",
            "\u{2009}",
            "\u{200A}",
            "\u{2028}",
            "\u{2029}",
            "\u{202F}",
            "\u{205F}",
            "\u{3000}",
            " \t\x0b\u{00A0}",
            " \t\u{00A0}x",
            "\u{200B}",
            "\u{FEFF}",
            "é",
            "中",
        ];
        for sample in unicode_samples {
            assert_eq!(is_blank(sample), sample.trim().is_empty(), "{sample:?}");
            let trailed = format!("ok{sample}");
            assert_eq!(
                ends_with_whitespace(&trailed),
                trailed.ends_with(char::is_whitespace),
                "trailing {sample:?}"
            );
        }
    }

    /// Single-pass block validation preserves `empty_text_block` precedence over
    /// `tool_use_input_not_an_object`, and lazy `validate_tools` preserves exact
    /// error order across 0, 1, 2, 3, and 10 tools (including multi-byte names).
    #[test]
    fn single_pass_blocks_and_lazy_tools_preserve_precedence() {
        let bad_tool_then_vt_text = rejection(json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "f", "input": "not_obj"},
                {"type": "text", "text": "\x0b"}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "r"}]}
        ]}));
        assert!(
            bad_tool_then_vt_text.contains("text content blocks must be non-empty"),
            "{bad_tool_then_vt_text}"
        );

        let two_bad_tools = rejection(json!({"messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "f1", "input": 123},
                {"type": "tool_use", "id": "t2", "name": "f2", "input": "str"}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "r1"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "r2"}
            ]}
        ]}));
        assert!(
            two_bad_tools.contains("messages.1.content.0.tool_use.input"),
            "{two_bad_tools}"
        );

        // 128 multi-byte chars (>128 bytes) must report pattern mismatch, not length.
        let utf8_128 = "é".repeat(128);
        assert!(rejection(
            json!({"tools": [{"name": utf8_128, "input_schema": {"type": "object"}}]})
        )
        .contains("String should match pattern"));
        let utf8_129 = "é".repeat(129);
        assert!(rejection(
            json!({"tools": [{"name": utf8_129, "input_schema": {"type": "object"}}]})
        )
        .contains("String should have at most 128 characters"));

        // On 2 tools, tool 0's invalid name must fail before tool 1's duplicate check.
        assert!(rejection(json!({"tools": [
            {"name": "bad!", "input_schema": {"type": "object"}},
            {"name": "bad!", "input_schema": {"type": "object"}}
        ]}))
        .contains("tools.0.custom.name: String should match pattern"));
        assert!(rejection(json!({"tools": [
            {"name": "ok", "input_schema": {"type": "object"}},
            {"name": "ok", "input_schema": {"type": "object"}}
        ]}))
        .contains("Tool names must be unique."));
        accepted(json!({"tools": []}));
        accepted(json!({"tools": [{"name": "a", "input_schema": {"type": "object"}}]}));
        accepted(json!({"tools": [
            {"name": "a", "input_schema": {"type": "object"}},
            {"name": "b", "input_schema": {"type": "object"}}
        ]}));
        let tool = |name: &str| json!({"name": name, "input_schema": {"type": "object"}});
        accepted(json!({"tools": [tool("a"), tool("b"), tool("c")]}));
        assert!(
            rejection(json!({"tools": [tool("a"), tool("b"), tool("a")]}))
                .contains("Tool names must be unique.")
        );
        let ten_ok: Vec<Value> = (0..10).map(|i| tool(&format!("tool_{i}"))).collect();
        accepted(json!({"tools": ten_ok}));
        let mut ten_dup: Vec<Value> = (0..10).map(|i| tool(&format!("tool_{i}"))).collect();
        ten_dup[9] = tool("tool_3");
        assert!(rejection(json!({"tools": ten_dup})).contains("Tool names must be unique."));
    }

    #[test]
    fn single_pass_pairing_preserves_precedence_turn_starts_and_multi_turn_tools() {
        assert!(rejection(json!({"messages": [
            {"role": "user", "content": [tool_result("toolu_orphan")]},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "hi"}
        ]}))
        .contains("messages.1: assistant messages must have non-empty content"));

        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "thinking"},
            {"role": "system", "content": "stay brief"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": "never mind"}
        ]}))
        .contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a."));

        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": "no result"},
            {"role": "assistant", "content": []}
        ]}))
        .contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a."));

        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [tool_use("toolu_a"), tool_use("toolu_b")]},
            {"role": "system", "content": "trailing"}
        ]}))
        .contains("messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: toolu_a, toolu_b."));

        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [tool_use("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a")]},
            {"role": "user", "content": [tool_result("toolu_a")]}
        ]}))
        .contains("messages.3.content.0: `tool_result` blocks must each answer a different `tool_use_id`: toolu_a is answered twice."));

        accepted(json!({"messages": [
            {"role": "user", "content": "turn 0"},
            {"role": "assistant", "content": [tool_use("t1"), tool_use("t2")]},
            {"role": "user", "content": [tool_result("t2"), tool_result("t1")]},
            {"role": "assistant", "content": [tool_use("t3")]},
            {"role": "user", "content": [tool_result("t3")]},
            {"role": "assistant", "content": [tool_use("t4"), tool_use("t5"), tool_use("t6")]},
            {"role": "user", "content": [tool_result("t6"), tool_result("t4"), tool_result("t5")]},
            {"role": "assistant", "content": "all done"}
        ]}));

        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [tool_use("t1"), tool_use("t2")]},
            {"role": "user", "content": [tool_result("t1")]},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "next"}
        ]}))
        .contains("messages.3: assistant messages must have non-empty content"));

        assert!(rejection(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [tool_use("t1"), tool_use("t2")]},
            {"role": "user", "content": [tool_result("t2"), tool_result("t1")]},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [tool_result("orphan")]}
        ]}))
        .contains("messages.4.content.0: unexpected `tool_use_id`"));
    }

    #[test]
    fn deepseek_messages_controls_budget_top_k_and_effort() {
        use crate::{
            messages::{MessagesBetas, ThinkingConfig},
            profile::ProviderProfile,
        };

        const STARTUP_ALIAS: &str = "ds-ctrl-test/fast";
        const WORKER_ALIAS: &str = "ds-ctrl-test/worker-alias";
        const OPAQUE_CKPT: &str = "ds-ctrl-test/opaque-ckpt";
        const GLM_SHADOW: &str = "ds-ctrl-test/deepseek-v4-pro";
        ProviderProfile::register_model_aliases([(STARTUP_ALIAS, "deepseek-v4-pro")]);

        let betas = MessagesBetas::default();
        let interleaved = MessagesBetas::from_header_values(["interleaved-thinking-2025-05-14"]);
        let count_req = |body: Value| {
            serde_json::from_value::<CountMessageTokensRequest>(body).expect("count_tokens")
        };

        for bad in [json!(-1), json!("1024"), json!(1.5), json!(true)] {
            let body = json!({
                "model": "deepseek-v4-pro", "max_tokens": 64,
                "thinking": {"type": "enabled", "budget_tokens": bad},
                "messages": [{"role": "user", "content": "hi"}],
            });
            assert!(serde_json::from_value::<CreateMessageRequest>(body).is_err());
        }

        // Ingress-identifiable DeepSeek targets pass ingress with omitted/null/any u32 budget and
        // top_k: 0, keep budget verbatim, clear top_k, and normalize all 8 efforts.
        for (requested, canonical) in [
            ("deepseek-v4-pro", None),
            ("deepseek-v4.1-flash", None),
            (STARTUP_ALIAS, None),
            ("deepseek-v4-pro", Some(OPAQUE_CKPT)),
        ] {
            let provider = ProviderProfile::for_resolved_model(requested, canonical);
            assert!(provider.mutates_messages());
            for (thinking, expected_budget) in [
                (json!({"type": "enabled"}), None),
                (json!({"type": "enabled", "budget_tokens": null}), None),
                (json!({"type": "enabled", "budget_tokens": 0}), Some(0)),
                (json!({"type": "enabled", "budget_tokens": 128}), Some(128)),
                (
                    json!({"type": "enabled", "budget_tokens": u32::MAX}),
                    Some(u32::MAX),
                ),
            ] {
                let mut req = request(json!({
                    "model": requested, "max_tokens": 64, "thinking": thinking, "top_k": 0,
                }));
                req.validate().expect("ingress");
                validate_with_betas(&req, betas).expect("beta ingress");
                provider
                    .prepare_resolved_messages(&mut req, requested, canonical, betas)
                    .expect("resolved DeepSeek");
                assert!(matches!(
                    req.thinking,
                    Some(ThinkingConfig::Enabled { budget_tokens, .. }) if budget_tokens == expected_budget
                ));
                assert_eq!(req.top_k, None);
            }
            for (raw, mapped) in [
                ("none", "none"),
                ("minimal", "low"),
                ("low", "low"),
                ("medium", "high"),
                ("high", "high"),
                ("xhigh", "high"),
                ("ultra", "max"),
                ("max", "max"),
            ] {
                let mut req = request(
                    json!({"model": requested, "top_k": 40, "output_config": {"effort": raw}}),
                );
                req.validate().expect("effort ingress");
                provider
                    .prepare_resolved_messages(&mut req, requested, canonical, betas)
                    .expect("official effort");
                assert_eq!((req.top_k, req.reasoning_effort()), (None, Some(mapped)));
            }
            let mut bad_effort =
                request(json!({"model": requested, "output_config": {"effort": "extreme"}}));
            let err = provider
                .prepare_resolved_messages(&mut bad_effort, requested, canonical, betas)
                .expect_err("unknown effort");
            assert_eq!(err.code.as_ref(), "reasoning_effort_not_allowed");
            assert_eq!(
                err.params.get("field").and_then(Value::as_str),
                Some("output_config.effort")
            );
            for (thinking, expected_budget) in [
                (json!({"type": "enabled"}), None),
                (json!({"type": "enabled", "budget_tokens": 0}), Some(0)),
            ] {
                let mut count = count_req(json!({
                    "model": requested, "messages": [{"role": "user", "content": "hi"}],
                    "thinking": thinking, "output_config": {"effort": "ultra"},
                }));
                count.validate().expect("count_tokens ingress");
                provider
                    .prepare_resolved_messages_count_tokens(&mut count, requested, canonical)
                    .expect("count_tokens prepare");
                assert!(matches!(
                    count.thinking,
                    Some(ThinkingConfig::Enabled { budget_tokens, .. }) if budget_tokens == expected_budget
                ));
                assert_eq!(count.reasoning_effort(), Some("max"));
            }
        }

        // Unregistered opaque worker-card alias keeps strict ingress bounds while dispatch clears
        // in-range top_k and validates/maps DeepSeek effort.
        assert!(request(json!({"model": WORKER_ALIAS, "top_k": 0}))
            .validate()
            .is_err());
        assert!(request(
            json!({"model": WORKER_ALIAS, "max_tokens": 2048, "thinking": {"type": "enabled"}})
        )
        .validate()
        .is_err());
        let mut card_req = request(json!({
            "model": WORKER_ALIAS, "max_tokens": 4096,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "top_k": 40, "output_config": {"effort": "ultra"},
        }));
        card_req.validate().expect("ingress");
        validate_with_betas(&card_req, betas).expect("beta");
        let card_provider =
            ProviderProfile::for_resolved_model(WORKER_ALIAS, Some("deepseek-v4-pro"));
        card_provider
            .prepare_resolved_messages(&mut card_req, WORKER_ALIAS, Some("deepseek-v4-pro"), betas)
            .expect("worker alias prepare");
        assert_eq!(
            (card_req.top_k, card_req.reasoning_effort()),
            (None, Some("max"))
        );
        let mut card_bad =
            request(json!({"model": WORKER_ALIAS, "output_config": {"effort": "extreme"}}));
        assert!(card_provider
            .prepare_resolved_messages(&mut card_bad, WORKER_ALIAS, Some("deepseek-v4-pro"), betas)
            .is_err());

        // Non-DeepSeek ingress and GLM shadowing preserve strict Anthropic rules & interleaved beta.
        for (requested, canonical) in [("claude-sonnet-4-5", None), (GLM_SHADOW, Some("glm-5.2"))] {
            let provider = ProviderProfile::for_resolved_model(requested, canonical);
            assert!(!provider.mutates_messages());
            for bad in [
                json!({"model": requested, "max_tokens": 2048, "thinking": {"type": "enabled"}}),
                json!({"model": requested, "max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": null}}),
                json!({"model": requested, "max_tokens": 2048, "thinking": {"type": "enabled", "budget_tokens": 512}}),
                json!({"model": requested, "top_k": 0}),
                json!({"model": requested, "top_k": u32::MAX}),
            ] {
                let mut req = request(bad);
                if canonical.is_none() {
                    assert!(req.validate().is_err());
                } else {
                    assert!(req.validate().is_ok());
                    assert!(provider
                        .prepare_resolved_messages(&mut req, requested, canonical, betas)
                        .is_err());
                }
            }
            let mut over_max = request(json!({
                "model": requested, "max_tokens": 64,
                "thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 40,
            }));
            if canonical.is_none() {
                assert!(validate_with_betas(&over_max, betas).is_err());
                validate_with_betas(&over_max, interleaved).expect("interleaved beta");
            } else {
                assert!(provider
                    .prepare_resolved_messages(&mut over_max, requested, canonical, betas)
                    .is_err());
            }
            provider
                .prepare_resolved_messages(&mut over_max, requested, canonical, interleaved)
                .expect("interleaved beta");
            assert_eq!(over_max.top_k, Some(40));

            let mut missing_cnt = count_req(json!({
                "model": requested, "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled"},
            }));
            if canonical.is_none() {
                assert!(missing_cnt.validate().is_err());
            } else {
                assert!(provider
                    .prepare_resolved_messages_count_tokens(&mut missing_cnt, requested, canonical)
                    .is_err());
            }
            let mut small_cnt = count_req(json!({
                "model": requested, "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": 512},
            }));
            small_cnt.validate().expect("count_tokens allows <1024");
            provider
                .prepare_resolved_messages_count_tokens(&mut small_cnt, requested, canonical)
                .expect("count_tokens prepare");
        }

        // Non-DeepSeek GLM-5.3 leaves output_config.effort untouched in prepare_resolved_messages.
        let mut glm53 = request(json!({"model": "glm-5.3", "output_config": {"effort": "none"}}));
        ProviderProfile::for_resolved_model("glm-5.3", None)
            .prepare_resolved_messages(&mut glm53, "glm-5.3", None, betas)
            .expect("non-DeepSeek leaves GLM effort untouched");
        assert_eq!(glm53.reasoning_effort(), Some("none"));

        // Direct startup alias stays DeepSeek while a directly served vendor name shadows it.
        const SHADOW_GLM: &str = "ds-msg-shadow/glm-5.2";
        ProviderProfile::register_model_aliases([(SHADOW_GLM, "deepseek-v4-pro")]);
        assert_eq!(
            ProviderProfile::for_resolved_model(STARTUP_ALIAS, None)
                .effective_dispatch_profile(STARTUP_ALIAS, None),
            ProviderProfile::DeepSeek
        );
        assert_eq!(
            ProviderProfile::for_resolved_model(SHADOW_GLM, None)
                .effective_dispatch_profile(SHADOW_GLM, None),
            ProviderProfile::Zai
        );
        assert_eq!(
            ProviderProfile::for_resolved_model(STARTUP_ALIAS, Some(OPAQUE_CKPT))
                .effective_dispatch_profile(STARTUP_ALIAS, Some(OPAQUE_CKPT)),
            ProviderProfile::Generic
        );
        assert_eq!(
            ProviderProfile::for_resolved_model(GLM_SHADOW, Some("glm-5.2"))
                .effective_dispatch_profile(GLM_SHADOW, Some("glm-5.2")),
            ProviderProfile::Zai
        );
    }
}
