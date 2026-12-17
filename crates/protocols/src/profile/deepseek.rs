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
//!
//! The prompt lists only the tools a `tool_choice` lets the model call, as the
//! vendor's API renders it (see `prompt_tools`).

use serde_json::Value;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent, ThinkingType},
    common::{invalid, ContentPart, Tool, ToolChoice, ToolChoiceValue},
};

const V41_MODELS: [&str; 3] = [
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash-1214",
];

pub(super) fn matches_model(segment: &str) -> bool {
    const NAMES: [&str; 3] = ["deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro"];
    // A segment reaches this test under the letter `d` only, in
    // `ProviderProfile::from_model_segments`: a name under another letter
    // does not build before it has its arm there.
    const _: () = assert!(
        super::every_name_starts_with(&NAMES, b"d")
            && super::every_name_starts_with(&V41_MODELS, b"d")
    );
    NAMES
        .iter()
        .chain(&V41_MODELS)
        .any(|model| segment.eq_ignore_ascii_case(model))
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
    drop_empty_system_messages(req);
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

/// The tools the vendor's prompt lists under `choice`: none under `none` and
/// the named tool alone under a named choice; an `allowed_tools` choice keeps
/// its subset, as the gateway narrows it for every model; `None` (every
/// declared tool) under `auto` and `required`. Measured
/// on both versions, on `/chat/completions` (2026-12-15) and on the Anthropic
/// endpoint's `/v1/messages` (2026-12-16): a request with two tools under
/// `none` counts the prompt tokens of the same request without tools, and one
/// naming either tool counts those of the request that declares that tool
/// alone. With thinking off the API also opens the named call in the prompt;
/// here the output constraint forces the call instead.
pub(super) fn prompt_tools(declared: &[Tool], choice: &ToolChoice) -> Option<Vec<Tool>> {
    match choice {
        ToolChoice::Value(ToolChoiceValue::None) => Some(Vec::new()),
        choice => choice.narrow_tools(declared),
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

/// Drops the system messages whose content is empty from a DeepSeek V4.1
/// request, as DeepSeek's API does (deepseek-recipe's request conversion drops
/// them): `[system "", user "hi"]` counts 5 prompt tokens, as `[user "hi"]`
/// does, and `[user "a", system "", user "b"]` 7, the two user messages joined
/// (measured 2026-12-15 on deepseek-flash).
///
/// The API drops them on V4 too (the same counts on deepseek-v4-pro), but a
/// V4 request keeps them here for now. V4's encoder here writes the assistant
/// header after a system message that ends the conversation or that an
/// assistant follows, but not after a final assistant message, nor before an
/// assistant message that opens the conversation or follows another, where
/// the API writes it; an empty system message in those places gives the
/// header the API writes. Dropping it waits for the encoder to write those
/// headers itself: on V4 it lost the API's prompt on 167 grid requests that
/// had it (measured 2026-12-16). The version is read from the model name
/// (`is_v41`).
///
/// Empty means no text once the parts are joined by a blank line, as the
/// vendor's conversion joins them: an empty string, no part, or one empty
/// text part (each counts 5 beside `user "hi"` on deepseek-flash). Whitespace
/// is text: one space stays (7 on deepseek-flash), and so do two empty text
/// parts, which join to a blank line (7). Measured 2026-12-16.
///
/// The first one stays when it is the carrier the API itself puts at the
/// start for the tool list (`opens_with_the_tool_carrier`): the API drops it,
/// then adds an empty system message at the start when the request lists
/// tools and another role opens the conversation, so keeping it gives the
/// API's prompt. `[system "", user "q", system "SYS3"]` with two tools counts
/// 312 prompt tokens on deepseek-flash as the API renders it; with the
/// message dropped, the tools went onto `SYS3` and the prompt counted 311
/// (measured on the grid, 2026-12-15/16).
///
/// One also stays where dropping it would leave an assistant message last or
/// put two assistant messages side by side. V4.1's encoder here writes no
/// assistant header after an assistant message, where the API writes one,
/// and opens the turn after a system message past the first instead. With
/// thinking on, `[user, assistant, system ""]` ends in
/// `<｜System｜><｜Assistant｜><think>` here; dropped, it would end on the
/// assistant's end token with no header to answer after, and the assistant's
/// reasoning would render, as the last turn moves back to the user message.
/// This holds until the encoder writes those headers.
///
/// One stays where the API refuses it instead of dropping it: among the
/// results an assistant's tool calls still wait for, the API answers 400 ("An
/// assistant message with 'tool_calls' must be followed by tool messages
/// responding to each 'tool_call_id'", measured 2026-12-16 on
/// deepseek-flash), and validation refuses the request as before.
///
/// A request of empty system messages alone is left as sent. The API renders
/// it with no message in the prompt, one to four of them alike (measured on
/// both models in each of 30 request variants), but validation refuses an
/// empty message list, and keeping only one would lose the generation header
/// V4.1's encoder writes after a system message past the first.
fn drop_empty_system_messages(req: &mut ChatCompletionRequest) {
    let messages = &req.messages;
    if !messages.iter().any(is_empty_system)
        || messages.iter().all(is_empty_system)
        || !is_v41(&req.model)
    {
        return;
    }
    let mut stays = staying_messages(req).into_iter();
    req.messages.retain(|_| stays.next().unwrap_or(true));
}

/// Whether each message of a request `drop_empty_system_messages` rewrites
/// stays. Every message but an empty system message stays; a run of empty
/// system messages is decided as a whole, once the message after it is
/// known. It stays as sent among the results an assistant's tool calls still
/// wait for. Its first message stays as the tool carrier at the start, and
/// where the run parts an assistant message from another or from the end.
/// The rest of the run is dropped.
fn staying_messages(req: &ChatCompletionRequest) -> Vec<bool> {
    let messages = &req.messages;
    let carrier = opens_with_the_tool_carrier(req);
    let is_assistant = |message: &ChatMessage| matches!(message, ChatMessage::Assistant { .. });
    let mut stays = vec![true; messages.len()];
    // The results the last assistant's tool calls still wait for, one message
    // per call, as the API counts them.
    let mut awaited = 0;
    let mut start = 0;
    while let Some(message) = messages.get(start) {
        if !is_empty_system(message) {
            awaited = match message {
                ChatMessage::Assistant { tool_calls, .. } => {
                    tool_calls.as_ref().map_or(0, Vec::len)
                }
                ChatMessage::Tool { .. } => awaited.saturating_sub(1),
                _ => 0,
            };
            start += 1;
            continue;
        }
        let end = messages[start..]
            .iter()
            .position(|message| !is_empty_system(message))
            .map_or(messages.len(), |length| start + length);
        let parts_assistants = start
            .checked_sub(1)
            .and_then(|before| messages.get(before))
            .is_some_and(is_assistant)
            && messages.get(end).is_none_or(is_assistant);
        let kept = if awaited > 0 {
            end - start
        } else if (start == 0 && carrier) || parts_assistants {
            1
        } else {
            0
        };
        stays[start + kept..end].fill(false);
        start = end;
    }
    stays
}

/// Whether the request opens with the empty system message DeepSeek's API
/// itself puts at the start to carry the tool list: the request lists tools
/// (`lists_tools`), and the first message that is not an empty system
/// message is not a system message either, so no system message of the
/// client's opens the conversation.
fn opens_with_the_tool_carrier(req: &ChatCompletionRequest) -> bool {
    req.messages.first().is_some_and(is_empty_system)
        && lists_tools(req)
        && req
            .messages
            .iter()
            .find(|message| !is_empty_system(message))
            .is_some_and(|message| !matches!(message, ChatMessage::System { .. }))
}

/// Whether the request's prompt lists tools, as DeepSeek's API reads it: the
/// request declares tools, and its `tool_choice` is not `none`. The
/// deprecated `functions` are not read here: they become `tools` after the
/// profile's rewrites.
fn lists_tools(req: &ChatCompletionRequest) -> bool {
    let declares_tools = req.tools.as_deref().is_some_and(|tools| !tools.is_empty());
    declares_tools
        && match &req.tool_choice {
            Some(ToolChoice::Value(ToolChoiceValue::None)) => false,
            // The gateway lists the allowed ones, every one of them declared
            // (validation refuses another name).
            Some(ToolChoice::AllowedTools { tools, .. }) => !tools.is_empty(),
            // An absent choice is `auto`, the default the request takes
            // after the profile's rewrites.
            Some(
                ToolChoice::Value(ToolChoiceValue::Auto | ToolChoiceValue::Required)
                | ToolChoice::Function { .. },
            )
            | None => true,
        }
}

/// Whether `model` is served as DeepSeek V4.1, read from its name the way
/// the other profiles read a version (through the names that carry the
/// contract, so an opaque alias of a V4.1 model is V4.1): a `/`-separated
/// segment that is `deepseek-flash`, the name the vendor's API serves
/// V4.1-Flash-1214 under, or a V4.1 checkpoint name. Conservative: any other
/// DeepSeek name, V4's among them, and a model served under the names of
/// both versions read as not V4.1.
fn is_v41(model: &str) -> bool {
    super::served_under(model, |name| {
        name.split('/').any(|segment| {
            segment.eq_ignore_ascii_case("deepseek-flash")
                || V41_MODELS
                    .iter()
                    .any(|v41| segment.eq_ignore_ascii_case(v41))
        })
    })
}

/// A system message with no text once its parts are joined by a blank line:
/// an empty string, no part, or one empty text part. A refusal part is not
/// text here: the vendor's request conversion has no refusal part, and the
/// gRPC path refuses one outside an assistant message, which it could not do
/// if the message were dropped first.
fn is_empty_system(message: &ChatMessage) -> bool {
    let ChatMessage::System { content, .. } = message else {
        return false;
    };
    match content {
        MessageContent::Text(text) => text.is_empty(),
        MessageContent::Parts(parts) => match parts.as_slice() {
            [] => true,
            [ContentPart::Text { text }] => text.is_empty(),
            _ => false,
        },
    }
}
