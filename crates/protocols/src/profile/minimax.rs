use std::collections::HashSet;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent},
    common::{invalid, ContentPart},
};

pub(super) const EFFORT_LEVELS: [&str; 5] = [EFFORT_LOW, "medium", "high", "xhigh", "max"];
pub(super) const EFFORT_LOW: &str = "low";
pub(super) const EFFORT_MINIMAL: &str = "minimal";
pub(super) const THINKING_MODE_KEY: &str = "thinking_mode";
pub(super) const THINKING_MODE_ENABLED: &str = "enabled";
pub(super) const THINKING_MODE_DISABLED: &str = "disabled";

pub(super) fn is_m31_flash_name(model: &str) -> bool {
    const FLASH: &str = "MiniMax-M3.1-Flash";
    model.split('/').any(|segment| {
        super::starts_with_ignore_ascii_case(segment, FLASH)
            && !segment[FLASH.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
    })
}

pub(super) fn is_versioned_name(model: &str) -> bool {
    const SERIES: &str = "MiniMax-M";
    model.split('/').any(|segment| {
        super::starts_with_ignore_ascii_case(segment, SERIES)
            && segment[SERIES.len()..].starts_with(|c: char| c.is_ascii_digit())
    })
}

pub(super) fn validate_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut pending: HashSet<&str> = HashSet::new();
    // Call order, so the reported unanswered id is stable.
    let mut order: Vec<&str> = Vec::new();

    for msg in &req.messages {
        match msg {
            ChatMessage::Assistant { tool_calls, .. } => {
                for tc in tool_calls.iter().flatten() {
                    if !seen.insert(tc.id.as_str()) {
                        return Err(invalid(
                            "tool_call_id_duplicate",
                            format!("duplicate tool_call id '{}'", tc.id),
                        ));
                    }
                    pending.insert(tc.id.as_str());
                    order.push(tc.id.as_str());
                    // An empty string is how several providers spell a call without arguments.
                    let arguments = tc.function.arguments.as_deref();
                    if let Some(arguments) = arguments.filter(|a| !a.trim().is_empty()) {
                        if serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(
                            arguments,
                        )
                        .is_err()
                        {
                            return Err(invalid(
                                "tool_call_arguments_invalid_json",
                                format!("tool_call '{}' arguments are not a JSON object", tc.id),
                            ));
                        }
                    }
                }
            }
            ChatMessage::Tool { tool_call_id, .. } => {
                let answered = pending.remove(tool_call_id.as_str());
                if !answered {
                    return Err(invalid(
                        "tool_call_id_mismatch",
                        format!("no pending tool_call with id '{tool_call_id}'"),
                    ));
                }
            }
            _ => {}
        }
    }

    if let Some(id) = order.iter().find(|id| pending.contains(*id)) {
        return Err(invalid(
            "tool_call_unanswered",
            format!("tool_call '{id}' has no matching tool message"),
        ));
    }

    Ok(())
}

/// The newest template reads a leading `root` into its high-priority system slot and reads only one
/// root, hence the hoist and merge with the role kept.
pub(super) fn normalize_chat(req: &mut ChatCompletionRequest) {
    let root_count = req.messages.iter().filter(|msg| is_root(msg)).count();
    if root_count == 0 || (root_count == 1 && req.messages.first().is_some_and(is_root)) {
        return;
    }
    hoist_roots(req, root_count);
}

fn is_root(msg: &ChatMessage) -> bool {
    matches!(msg, ChatMessage::Root { .. })
}

#[inline(never)]
fn hoist_roots(req: &mut ChatCompletionRequest, root_count: usize) {
    let (roots, rest): (Vec<_>, Vec<_>) = req.messages.drain(..).partition(is_root);
    tracing::debug!(
        model = %req.model,
        count = root_count,
        "merged the root messages into one leading root"
    );
    req.messages = merge_roots(roots).into_iter().chain(rest).collect();
}

/// The root messages as one: the first one's name, the contents joined in
/// order, and for the date and for the location the first one a root names
/// (the template prints one of each, and no line for an empty text, so an
/// empty one names none).
fn merge_roots(roots: Vec<ChatMessage>) -> Option<ChatMessage> {
    let mut merged: Option<(MessageContent, Option<String>)> = None;
    let (mut date, mut location) = (None, None);
    for root in roots {
        let ChatMessage::Root {
            content,
            name,
            current_date,
            current_location,
        } = root
        else {
            continue;
        };
        date = date.or_else(|| current_date.filter(|text| !text.is_empty()));
        location = location.or_else(|| current_location.filter(|text| !text.is_empty()));
        merged = Some(match merged {
            None => (content, name),
            Some((joined, first_name)) => (join_content(joined, content), first_name),
        });
    }
    merged.map(|(content, name)| ChatMessage::Root {
        content,
        name,
        current_date: date,
        current_location: location,
    })
}

fn join_content(first: MessageContent, second: MessageContent) -> MessageContent {
    match (first, second) {
        (MessageContent::Text(first), MessageContent::Text(second)) => {
            MessageContent::Text(match (first.is_empty(), second.is_empty()) {
                (true, _) => second,
                (_, true) => first,
                (false, false) => {
                    let mut joined = first;
                    joined.reserve(second.len() + 2);
                    joined.push_str("\n\n");
                    joined.push_str(&second);
                    joined
                }
            })
        }
        (first, second) => {
            let mut parts = into_parts(first);
            parts.extend(into_parts(second));
            MessageContent::Parts(parts)
        }
    }
}

fn into_parts(content: MessageContent) -> Vec<ContentPart> {
    match content {
        MessageContent::Parts(parts) => parts,
        MessageContent::Text(text) => vec![ContentPart::Text { text }],
    }
}
