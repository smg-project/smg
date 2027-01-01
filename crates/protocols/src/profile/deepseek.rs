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
    chat::{ChatCompletionRequest, ThinkingType},
    common::{invalid, invalid_at, Tool, ToolChoice, ToolChoiceValue},
    responses::{ReasoningEffort, ResponsesRequest, ServiceTier},
};

/// Official DeepSeek Chat Completions maximum number of `stop` sequences.
pub(super) const MAX_CHAT_STOP_SEQUENCES: usize = 16;

const V41_MODELS: [&str; 3] = [
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash-1214",
];

const DEEPSEEK_MODELS: [&str; 3] = ["deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro"];
const MIN_MODEL_LEN: usize = 14;
const MAX_MODEL_LEN: usize = 24;

const fn every_len_in(names: &[&str], min_len: usize, max_len: usize) -> bool {
    let mut i = 0;
    while i < names.len() {
        let len = names[i].len();
        if len < min_len || len > max_len {
            return false;
        }
        i += 1;
    }
    true
}

const _: () = assert!(
    super::every_name_starts_with(&DEEPSEEK_MODELS, b"d")
        && super::every_name_starts_with(&V41_MODELS, b"d")
        && super::every_name_is_valid_segment(&DEEPSEEK_MODELS, super::MIN_VENDOR_SEGMENT_LEN)
        && super::every_name_is_valid_segment(&V41_MODELS, super::MIN_VENDOR_SEGMENT_LEN)
        && every_len_in(&DEEPSEEK_MODELS, MIN_MODEL_LEN, MAX_MODEL_LEN)
        && every_len_in(&V41_MODELS, MIN_MODEL_LEN, MAX_MODEL_LEN)
);

#[inline]
pub(super) fn matches_model_bytes(segment: &[u8]) -> bool {
    if segment.len() < MIN_MODEL_LEN || segment.len() > MAX_MODEL_LEN {
        return false;
    }
    let last = segment[segment.len() - 1] | 0x20;
    DEEPSEEK_MODELS.iter().chain(&V41_MODELS).any(|model| {
        let b = model.as_bytes();
        segment.len() == b.len()
            && last == (b[b.len() - 1] | 0x20)
            && super::eq_ascii_ci(segment, b)
    })
}

pub(super) fn is_deepseek_name(model: &str) -> bool {
    model
        .split('/')
        .any(|segment| matches_model_bytes(segment.as_bytes()))
}

pub(super) fn is_v4_pro_name(model: &str) -> bool {
    model
        .split('/')
        .any(|segment| segment.eq_ignore_ascii_case("deepseek-v4-pro"))
}

pub(super) fn has_responses_only_fields(req: &ResponsesRequest) -> bool {
    matches!(req.service_tier, Some(ServiceTier::Fast))
        || req.max_tool_calls == Some(0)
        || req.reasoning.as_ref().and_then(|r| r.effort) == Some(ReasoningEffort::Ultra)
}

pub(super) fn reject_responses_only_fields(
    req: &ResponsesRequest,
    check_zero_max_tool_calls: bool,
) -> Result<(), validator::ValidationError> {
    if matches!(req.service_tier, Some(ServiceTier::Fast)) {
        return Err(invalid_at(
            "service_tier",
            "invalid_value",
            "Invalid 'service_tier': 'fast' is supported only for DeepSeek models.",
        ));
    }
    if check_zero_max_tool_calls && req.max_tool_calls == Some(0) {
        return Err(invalid_at(
            "max_tool_calls",
            "integer_below_min_value",
            "Invalid 'max_tool_calls': integer below minimum value. Expected an integer >= 1, but got 0 instead.",
        ));
    }
    if req.reasoning.as_ref().and_then(|r| r.effort) == Some(ReasoningEffort::Ultra) {
        return Err(invalid_at(
            "reasoning.effort",
            "invalid_value",
            "Invalid 'reasoning.effort': 'ultra' is supported only for DeepSeek models.",
        ));
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn matches_model(segment: &str) -> bool {
    DEEPSEEK_MODELS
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
    normalize_thinking(req);
    drop_forced_choice_without_tools(req);
}

pub(super) fn normalize_thinking(req: &mut ChatCompletionRequest) {
    // The vendor's API reads `adaptive` as `enabled` (measured 2026-12-16 on
    // both versions: each effort renders `enabled`'s prompt, and `none` keeps
    // thinking on), so the request reads as `enabled` from here on.
    if let Some(thinking) = req.thinking.as_mut() {
        if thinking.r#type == Some(ThinkingType::Adaptive) {
            req.profile_rewrites.get_or_insert_default().adaptive = true;
            thinking.r#type = Some(ThinkingType::Enabled);
        }
    }
    super::map_chat_efforts(req, vendor_alias);
    // Native V4 and V4.1 renderers have different defaults and effort
    // precedence. Resolve the provider contract once and pass the same
    // highest-priority toggle to rendering, parser arming and validation.
    let enabled = thinking_enabled(req);
    let before = match &req.chat_template_kwargs {
        None => super::ThinkingBeforeProjection::NoKwargs,
        Some(kwargs) => match kwargs.get("thinking") {
            None => super::ThinkingBeforeProjection::Missing,
            Some(Value::Null) => super::ThinkingBeforeProjection::Null,
            Some(_) => return,
        },
    };
    req.profile_rewrites
        .get_or_insert_default()
        .projected_thinking = Some(before);
    req.chat_template_kwargs
        .get_or_insert_default()
        .insert("thinking".into(), Value::Bool(enabled));
}

/// DeepSeek's API reads a forced tool choice as `auto` on a request without
/// tools: there is no tool to call, and it renders the prompt without the
/// choice. The choice is dropped here, so the request validates and renders
/// that prompt. With thinking off, `tool_choice: "required"` on `[user "q"]`
/// counts 5 prompt tokens on deepseek-flash and deepseek-v4-pro, the count of
/// the prompt without it (measured 2026-12-15). A named function counts 5 as
/// well with thinking off, and 31 on deepseek-flash with thinking on, again
/// the count without the choice (measured 2026-12-16). The vendor's own
/// request conversion resolves a choice over no tools to `auto`
/// (deepseek-recipe 0.2.3, `convert_tools`).
///
/// A forced choice is `required` or a named choice of type `function`.
/// `normalize` migrates the deprecated fields before the profile's rewrites,
/// so the rule reads `tool_choice` and `tools` alone. By then a
/// `function_call` sent without a `tool_choice` is the choice it names, and
/// `functions` sent without `tools` are the tools. The API has no
/// `function_call` field and serves the plain prompt for one naming a
/// function (5 tokens on deepseek-flash with thinking off, measured
/// 2026-12-16). `none` and `auto` stay as sent. A choice of another type
/// stays too, and validation refuses it without tools: an allowed-tools
/// choice, which the API does not have either (a 422 on deepseek-flash,
/// measured 2026-12-16), or an allowed-tools object carrying a `function`
/// member, which reads as a named choice of type `allowed_tools`.
///
/// The migration leaves a `function_call` sent beside a `tool_choice` as
/// sent, so the rule clears it with the choice. Kept, it would take the
/// dropped choice's place when the request is normalized again, as a worker
/// that runs SMG does with the body the HTTP router forwards.
///
/// An empty `tools` list lists no tool: with thinking off, `required` beside
/// one counts 5 on deepseek-flash as well. Under every other profile, core
/// validation refuses a forced choice without tools
/// (`tool_choice_requires_tools`).
#[expect(
    deprecated,
    reason = "a function_call sent beside the dropped tool_choice is cleared with it"
)]
fn drop_forced_choice_without_tools(req: &mut ChatCompletionRequest) {
    let forced = match &req.tool_choice {
        Some(ToolChoice::Value(ToolChoiceValue::Required)) => true,
        Some(ToolChoice::Function { tool_type, .. }) => tool_type == "function",
        Some(
            ToolChoice::Value(ToolChoiceValue::None | ToolChoiceValue::Auto)
            | ToolChoice::AllowedTools { .. },
        )
        | None => false,
    };
    if forced && req.tools.as_deref().is_none_or(<[Tool]>::is_empty) {
        req.tool_choice = None;
        req.function_call = None;
    }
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
    if let Some(kwargs) = req.chat_template_kwargs.as_ref() {
        if let Some(enabled) = kwargs
            .get("thinking")
            .and_then(Value::as_bool)
            .or_else(|| kwargs.get("enable_thinking").and_then(Value::as_bool))
        {
            return enabled;
        }
        if req.effective_reasoning_effort().is_none() {
            if let Some(effort) = kwargs.get("reasoning_effort").and_then(Value::as_str) {
                match effort {
                    "none" => return false,
                    "minimal" | "low" | "medium" | "high" | "xhigh" | "max" | "ultra" => {
                        return true;
                    }
                    _ => {}
                }
            }
        }
    }
    req.thinking_toggle()
        .unwrap_or_else(|| req.effective_reasoning_effort() != Some("none"))
}
