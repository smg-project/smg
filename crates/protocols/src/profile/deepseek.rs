//! Bounded DeepSeek V4 / V4.1 Chat dialect, calibrated by
//! smg-project/deepseek-provider-verifier against deepseek-flash and deepseek-v4-pro.
//! See <https://api-docs.deepseek.com/api/create-chat-completion/>.
//!
//! Older V3/R1 models and opaque aliases retain the baseline. This profile
//! does not claim the vendor's context window, sampling behavior or JSON
//! constraints for a self-hosted worker, nor enforce documented history and
//! identifier restrictions the official API did not enforce in calibration,
//! nor the vendor's refusal of a forced tool choice while thinking is on: a
//! self-hosted engine serves that call (the gateway shapes the call's grammar
//! for where the engine starts it, after the thought or around it), and the
//! vendor's own API refuses it by itself where it still does.
//!
//! The sampling and length fields are the client's: this profile fills none
//! of them. The family's reference library (the vendor's own request
//! conversion, deepseek-recipe 0.2.0) resolves them for the vendor's serving:
//! `temperature` 1.0 in thinking mode; `top_p` at least 0.95 under V4.1
//! thinking, 0.95 under V4 thinking with tools, 1.0 under V4 thinking without
//! them and under V4.1 outside thinking; an absent `max_tokens` 8192 outside
//! thinking, 65536 in it and 131072 at `max` effort, within the context left
//! after the prompt; a `max_tokens` above 393216 and an `n` other than 1
//! refused; `thinking.type: adaptive` read as `enabled`. A self-hosted engine
//! fills an absent value with its own default (the checkpoint's generation
//! config through the worker's sampling defaults, the engine's length
//! default), bounds the budget by its own window, serves `n` choices and
//! honours a value the client wrote; the gateway's window check reads the
//! input alone. `thinking.type: adaptive` reads as `enabled` here too, as the
//! vendor's API reads it (measured 2026-12-16). The thinking toggle resolves
//! as the library resolves it, and
//! the effort spellings as the vendor's API documents them for both versions:
//! `minimal` is `low`, `medium` and `xhigh` are `high`, `ultra` is `max`, and
//! every level keeps thinking on (see `normalize_chat` and
//! `alias_effort_for_upstream`;
//! <https://api-docs.deepseek.com/api/create-chat-completion/>).

use serde_json::Value;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent, ThinkingType},
    common::invalid,
};

/// The V4 names, as a segment of a model id carries them (`deepseek-v4-pro`,
/// `deepseek-ai/DeepSeek-V4-Flash`). The vendor's `deepseek-flash` is V4.1
/// (V4.1-Flash-1214).
const V4_MODELS: [&str; 2] = ["deepseek-v4-flash", "deepseek-v4-pro"];

const V41_MODELS: [&str; 3] = [
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash-1214",
];

pub(super) fn matches_model(segment: &str) -> bool {
    const NAMES: [&str; 1] = ["deepseek-flash"];
    // A segment reaches this test under the letter `d` only, in
    // `ProviderProfile::from_model_segments`: a name under another letter
    // does not build before it has its arm there.
    const _: () = assert!(
        super::every_name_starts_with(&NAMES, b"d")
            && super::every_name_starts_with(&V4_MODELS, b"d")
            && super::every_name_starts_with(&V41_MODELS, b"d")
    );
    NAMES
        .iter()
        .chain(&V4_MODELS)
        .chain(&V41_MODELS)
        .any(|model| segment.eq_ignore_ascii_case(model))
}

/// Whether `model` is served as V4, read from the name alone and
/// conservatively: a `/`-separated segment of the name is one of
/// [`V4_MODELS`] (`deepseek-ai/DeepSeek-V4-Pro` is V4), read through the
/// names that carry an opaque alias's contract (`served_under`). The API's
/// `deepseek-flash`, the V4.1 names and a model served under the names of
/// both versions are not V4, so a rule only V4's API follows reaches no
/// other model.
fn is_v4(model: &str) -> bool {
    super::served_under(model, |name| {
        name.split('/')
            .any(|segment| V4_MODELS.iter().any(|v4| segment.eq_ignore_ascii_case(v4)))
    })
}

/// The effort names the vendor's API reads as aliases of its levels:
/// `minimal` means `low`; `medium` and `xhigh` mean `high` (its documentation);
/// `ultra` means `max` (its list of accepted values names it, and its prompt
/// is `max`'s, measured 2026-12-15).
fn vendor_alias(effort: &str) -> Option<&'static str> {
    match effort {
        "minimal" => Some("low"),
        "medium" | "xhigh" => Some("high"),
        "ultra" => Some("max"),
        _ => None,
    }
}

pub(super) fn normalize_chat(req: &mut ChatCompletionRequest) {
    // The vendor's API reads `adaptive` as `enabled` (measured 2026-12-16 on
    // both versions: each effort renders `enabled`'s prompt, and `none` keeps
    // thinking on), so the request reads as `enabled` from here on.
    if let Some(thinking) = req.thinking.as_mut() {
        if thinking.r#type == Some(ThinkingType::Adaptive) {
            thinking.r#type = Some(ThinkingType::Enabled);
        }
    }
    for effort in super::effort_fields(req) {
        if let Some(level) = vendor_alias(effort) {
            *effort = level.into();
        }
    }
    // Native V4 and V4.1 renderers have different defaults and effort
    // precedence. Resolve the provider contract once and pass the same
    // highest-priority toggle to rendering, parser arming and validation.
    let enabled = thinking_enabled(req);
    let kwargs = req.chat_template_kwargs.get_or_insert_default();
    if kwargs.get("thinking").is_none_or(Value::is_null) {
        kwargs.insert("thinking".into(), Value::Bool(enabled));
    }
    hoist_v4_system_messages(req);
}

/// The vendor's reading of the effort for a request the gateway forwards to
/// an upstream that renders the prompt itself: its levels, which every
/// upstream knows (a server that renders with the model's own prompt encoder
/// has no `minimal` or `medium`). [`normalize_chat`] has already aliased a
/// request that went through it; this holds the forwarded body to the same
/// reading whatever path it took. A chat-template kwarg is the client's word
/// to the upstream's template and goes out as sent.
pub(super) fn alias_effort_for_upstream(req: &mut ChatCompletionRequest) {
    for effort in super::effort_fields(req) {
        if let Some(level) = vendor_alias(effort) {
            *effort = level.into();
        }
    }
}

pub(super) fn validate_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    // Never let a malformed override block projection and make validation
    // disagree with a renderer that ignores that value.
    if let Some(kwargs) = &req.chat_template_kwargs {
        // Each override is looked up once: the type check and the agreement
        // check read the same two values.
        let thinking = kwargs.get("thinking");
        let alias = kwargs.get("enable_thinking");
        for value in [thinking, alias].into_iter().flatten() {
            if !value.is_null() && !value.is_boolean() {
                return Err(invalid(
                    "invalid_thinking_override",
                    "DeepSeek thinking template overrides must be booleans or null",
                ));
            }
        }
        if let (Some(thinking), Some(alias)) = (
            thinking.and_then(Value::as_bool),
            alias.and_then(Value::as_bool),
        ) {
            if thinking != alias {
                return Err(invalid(
                    "conflicting_thinking_overrides",
                    "DeepSeek thinking and enable_thinking template overrides must agree",
                ));
            }
        }
    }
    // Both versions take the names alone, as the vendor's API does: it
    // refuses an integer (a 400 for a JSON number, a 422 for a digit string,
    // measured 2026-12-15), though V4.1's encoder reads one as a budget.
    // Validate both spellings, including one hidden by the other's precedence.
    for effort in [
        req.reasoning_effort.as_deref(),
        req.thinking
            .as_ref()
            .and_then(|thinking| thinking.effort.as_deref()),
    ]
    .into_iter()
    .flatten()
    {
        if ![
            "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
        ]
        .contains(&effort)
        {
            return Err(invalid(
                "reasoning_effort_not_allowed",
                "DeepSeek reasoning effort must be none, low, high or max (minimal is accepted as low, medium and xhigh as high, ultra as max)",
            ));
        }
    }
    Ok(())
}

/// SMG template overrides stay explicit; public `thinking.type` then
/// decides ahead of public effort, with thinking enabled by default. A
/// template kwarg effort reads as the API reads the public one: `none` is
/// non-thinking mode, every level (`minimal` included) thinks. It speaks only
/// for a request that carries no effort of its own: the request's effort
/// (`thinking.effort`, else the top-level field) is what the gateway renders
/// in that kwarg's place.
fn thinking_enabled(req: &ChatCompletionRequest) -> bool {
    let kwargs = req.chat_template_kwargs.as_ref();
    kwargs
        .and_then(|kwargs| {
            kwargs
                .get("thinking")
                .and_then(Value::as_bool)
                .or_else(|| kwargs.get("enable_thinking").and_then(Value::as_bool))
        })
        .or_else(|| {
            if req.effective_reasoning_effort().is_some() {
                return None;
            }
            kwargs
                .and_then(|kwargs| kwargs.get("reasoning_effort").and_then(Value::as_str))
                .and_then(|effort| match effort {
                    "none" => Some(false),
                    "minimal" | "low" | "medium" | "high" | "xhigh" | "max" | "ultra" => Some(true),
                    _ => None,
                })
        })
        .or_else(|| req.thinking_toggle())
        .unwrap_or_else(|| req.effective_reasoning_effort() != Some("none"))
}

/// V4's system messages go first, as the vendor's API renders a V4 request:
/// the system messages with text leave their places for one system message
/// at the start, their texts in order and joined by a blank line, and the
/// user messages that then meet become one, their non-empty texts joined by
/// a blank line (deepseek-recipe's V4 `normalize_messages`, the vendor's own
/// request conversion). deepseek-v4-pro counts `[system "SYS1 json", user
/// "USR2 json", system "SYS3 json", user "USR4 json"]` as 22 prompt tokens,
/// as this render does (21 with the messages in place), and `[user "USER1
/// json", user ""]` as 7, the count of one user message, where the
/// encoder's own join of the two counts 8 (measured 2026-12-15 and
/// 2026-12-16). The texts become one system message, not several at the
/// start: the V4 encoder writes a system message after the first as bare
/// text glued to the text before it, and the tool list after the first
/// one's text, where the API writes all the system text and then the tool
/// list. V4.1's API keeps each system message where it stands.
///
/// An empty system message stays where it stands. A request keeps its
/// order:
/// - when a system message is a list of parts: the rule moves texts, and
///   such a message may carry media;
/// - when a tool message follows a system message: the system message
///   stands among the results of a call, which the vendor's API refuses, as
///   validation does here, and moving it would let the request through;
/// - when it ends with system messages after an assistant message: moved,
///   they would leave that assistant message last, and the V4 encoder opens
///   the assistant turn after a trailing system message but not after an
///   assistant one, so the prompt would end without the header the answer
///   follows.
fn hoist_v4_system_messages(req: &mut ChatCompletionRequest) {
    if !reorders(&req.messages) || !is_v4(&req.model) {
        return;
    }
    let mut system: Option<ChatMessage> = None;
    let mut messages = Vec::with_capacity(req.messages.len());
    for message in std::mem::take(&mut req.messages) {
        match message {
            ChatMessage::System {
                content: MessageContent::Text(text),
                name,
                ext,
            } if !text.is_empty() => {
                if let Some(ChatMessage::System {
                    content: MessageContent::Text(joined),
                    ..
                }) = &mut system
                {
                    append_paragraph(joined, &text);
                } else {
                    system = Some(ChatMessage::System {
                        content: MessageContent::Text(text),
                        name,
                        ext,
                    });
                }
            }
            ChatMessage::User {
                content: MessageContent::Text(text),
                name,
                ext,
            } => match messages.last_mut() {
                Some(ChatMessage::User {
                    content: MessageContent::Text(previous),
                    ..
                }) => append_paragraph(previous, &text),
                _ => messages.push(ChatMessage::User {
                    content: MessageContent::Text(text),
                    name,
                    ext,
                }),
            },
            message => messages.push(message),
        }
    }
    if let Some(system) = system {
        messages.insert(0, system);
    }
    req.messages = messages;
}

/// Whether `hoist_v4_system_messages` changes `messages`, read without
/// changing them: a system message with text stands after the first
/// message, or two user messages of text meet once the system messages have
/// moved. Never for a request it keeps in its order.
fn reorders(messages: &[ChatMessage]) -> bool {
    let mut changes = false;
    // Of the messages that stay: whether the last one is a user message of
    // text, and whether a system message that moves has come since it.
    let mut after_user = false;
    let mut after_moved = false;
    for (index, message) in messages.iter().enumerate() {
        if moves(message) {
            changes |= index > 0;
            after_moved = true;
            continue;
        }
        let user = is_text_user(message);
        match message {
            ChatMessage::System {
                content: MessageContent::Parts(_),
                ..
            } => return false,
            ChatMessage::Tool { .. } if after_moved => return false,
            _ => changes |= user && after_user,
        }
        after_user = user;
        after_moved = false;
    }
    changes && !leaves_an_assistant_message_last(messages)
}

/// A user message of text: one that joins the user message of text before
/// it once nothing but moved system messages stood between them.
fn is_text_user(message: &ChatMessage) -> bool {
    matches!(
        message,
        ChatMessage::User {
            content: MessageContent::Text(_),
            ..
        }
    )
}

/// Whether moving the system messages would leave an assistant message
/// last: the request ends with a system message with text, and the last
/// message that stays in place is the assistant's.
fn leaves_an_assistant_message_last(messages: &[ChatMessage]) -> bool {
    messages.last().is_some_and(moves)
        && messages
            .iter()
            .rev()
            .find(|message| !moves(message))
            .is_some_and(|message| matches!(message, ChatMessage::Assistant { .. }))
}

/// A system message with text: one that moves to the start.
fn moves(message: &ChatMessage) -> bool {
    matches!(
        message,
        ChatMessage::System {
            content: MessageContent::Text(text),
            ..
        } if !text.is_empty()
    )
}

/// `text` after `joined`, a blank line between them when both have text.
/// An empty `text` adds nothing, and nothing goes before the first text.
fn append_paragraph(joined: &mut String, text: &str) {
    if text.is_empty() {
        return;
    }
    if !joined.is_empty() {
        joined.push_str("\n\n");
    }
    joined.push_str(text);
}
