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
    common::{invalid, FunctionCall, Tool, ToolChoice, ToolChoiceValue, ToolReference},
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
    drop_forced_choice_without_tools(req);
    // Native V4 and V4.1 renderers have different defaults and effort
    // precedence. Resolve the provider contract once and pass the same
    // highest-priority toggle to rendering, parser arming and validation.
    let enabled = thinking_enabled(req);
    let kwargs = req.chat_template_kwargs.get_or_insert_default();
    if kwargs.get("thinking").is_none_or(Value::is_null) {
        kwargs.insert("thinking".into(), Value::Bool(enabled));
    }
    open_with_a_system_message_for_tools(req);
}

/// The vendor's API writes the tool list on a system message at the start of
/// the conversation, and puts an empty one there first when a user,
/// assistant or tool message opens it (its request conversion, deepseek-recipe
/// 0.2.3: `render_conversation` for V4.1). V4.1's encoder writes the tools on
/// the first system message wherever it stands, so a V4.1 request whose
/// prompt lists tools (`lists_tools`) and whose first message is not a system
/// message gets that empty message here; a system message further on keeps
/// its place, without the tools. Measured on deepseek-flash (2026-12-15): a
/// user, a system and a user message with one tool, thinking off, count 267
/// prompt tokens, as this prompt does; with the tools on the second message
/// the prompt counts 266. A request whose prompt lists no tool, under
/// `tool_choice: none` among others, is left as sent: the API puts no
/// message there for tools.
///
/// A developer message that opens the conversation gets the empty message
/// ahead of it too, the gateway's shape until a developer message reads as a
/// system message here (smg-project/smg#12660, which runs first in
/// `normalize_chat`; this rule then inserts nothing). The API reads
/// `developer` as `system` and writes the tools on that message instead.
///
/// The Responses and Messages APIs build their conversations without
/// `normalize`, so their prompts keep the encoder's placement: the tools on
/// the first system message wherever it stands.
///
/// A V4 request keeps its messages: V4's renderer already opens such a
/// conversation with the same empty message, so its prompt would not change
/// (none of the 38,394 grid requests the rule would change, measured
/// 2026-12-16), a body forwarded to a worker would carry the message for
/// nothing, and the API places a V4 system message that follows the first
/// turn by moving it to the front instead. The version is read from the
/// model name (`is_v41`).
fn open_with_a_system_message_for_tools(req: &mut ChatCompletionRequest) {
    let opens_with_another_role = req
        .messages
        .first()
        .is_some_and(|message| !matches!(message, ChatMessage::System { .. }));
    if opens_with_another_role
        && req.declared_functions().next().is_some()
        && is_v41(&req.model)
        && lists_tools(req)
    {
        req.messages.insert(
            0,
            ChatMessage::System {
                content: MessageContent::default(),
                name: None,
                ext: Default::default(),
            },
        );
    }
}

/// Whether the request's prompt lists a tool: whether `prompt_tools` keeps
/// one of the tools the request declares under its choice, or the choice
/// narrows nothing (`ToolChoice::narrow_tools` answers `None`) and the request
/// declares one. It reads the request in place and copies no tool, matching
/// tools by name as `narrow_tools` does: `none` lists nothing; a named choice
/// lists a declared tool of its name; an allowed-tools choice lists the
/// declared tools among the functions it names; `auto`, `required` and an
/// absent choice list every declared tool. An allowed-tools choice is asked
/// about the first function it names: validation refuses one that names a
/// function the request does not declare, so for every request the gateway
/// renders, the first is declared exactly when any is. Searching every name
/// against every tool would take time in the product of two lengths the
/// client sets. The request is read as `normalize` leaves it, through the
/// readers its migration of the deprecated fields uses
/// (`declared_functions`, `tool_choice_after_migration`), since the
/// profile's rewrites run before that migration.
fn lists_tools(req: &ChatCompletionRequest) -> bool {
    let declares = |wanted: &str| {
        req.declared_functions()
            .any(|function| function.name == wanted)
    };
    match req.tool_choice_after_migration().as_deref() {
        Some(ToolChoice::Value(ToolChoiceValue::None)) => false,
        Some(ToolChoice::Function { function, .. }) => declares(&function.name),
        Some(ToolChoice::AllowedTools { tools: allowed, .. }) => allowed
            .iter()
            .find_map(ToolReference::function_name)
            .is_some_and(declares),
        Some(ToolChoice::Value(ToolChoiceValue::Auto | ToolChoiceValue::Required)) | None => {
            req.declared_functions().next().is_some()
        }
    }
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
/// A forced choice is `required` or a named choice of type `function`. Where
/// `tool_choice` is absent, the deprecated `function_call` naming a function
/// is one too: `normalize` moves it into `tool_choice` after the profile's
/// rewrites. The API has no such field and serves the plain prompt (5 tokens
/// on deepseek-flash with thinking off, measured 2026-12-16). Both fields are
/// cleared together, so a `function_call` that a dropped `tool_choice`
/// shadowed does not take its place. `none` and `auto` stay as sent. A choice
/// of another type stays too, and validation refuses it without tools: an
/// allowed-tools choice, which the API does not have either (a 422 on
/// deepseek-flash, measured 2026-12-16), or an allowed-tools object carrying a
/// `function` member, which reads as a named choice of type `allowed_tools`.
///
/// An empty `tools` list lists no tool: with thinking off, `required` beside
/// one counts 5 on deepseek-flash as well. Where `tools` is absent, the
/// deprecated `functions` are the request's tools, because `normalize` moves
/// them into `tools` after the profile's rewrites. Under every other profile,
/// core validation refuses a forced choice without tools
/// (`tool_choice_requires_tools`).
#[expect(
    deprecated,
    reason = "the deprecated fields become `tools` and `tool_choice` after the profile's rewrites"
)]
fn drop_forced_choice_without_tools(req: &mut ChatCompletionRequest) {
    let forced = match &req.tool_choice {
        Some(ToolChoice::Value(ToolChoiceValue::Required)) => true,
        Some(ToolChoice::Function { tool_type, .. }) => tool_type == "function",
        Some(
            ToolChoice::Value(ToolChoiceValue::None | ToolChoiceValue::Auto)
            | ToolChoice::AllowedTools { .. },
        ) => false,
        None => matches!(req.function_call, Some(FunctionCall::Function { .. })),
    };
    if !forced {
        return;
    }
    let has_tools = match req.tools.as_deref() {
        Some(tools) => !tools.is_empty(),
        None => req
            .functions
            .as_deref()
            .is_some_and(|functions| !functions.is_empty()),
    };
    if !has_tools {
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

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};
    use validator::Validate;

    use super::{lists_tools, prompt_tools};
    use crate::{chat::ChatCompletionRequest, common::ToolChoice, validated::Normalizable};

    /// `lists_tools` answers what `prompt_tools` keeps, without copying a
    /// tool: for each choice, typed or deprecated, and each declared list,
    /// the prompt lists a tool exactly when `prompt_tools` keeps one of the
    /// tools the migrated request declares, or narrows nothing and it
    /// declares one. They part only where an allowed-tools choice names a
    /// function the request does not declare first, a request validation
    /// refuses.
    #[test]
    fn lists_tools_agrees_with_prompt_tools_on_every_request_validation_accepts() {
        let tool = |name: &str| {
            json!({"type": "function", "function": {"name": name,
                "parameters": {"type": "object", "properties": {}}}})
        };
        let function =
            |name: &str| json!({"name": name, "parameters": {"type": "object", "properties": {}}});
        let named = |name: &str| json!({"type": "function", "function": {"name": name}});
        let allowed = |names: &[&str]| {
            let tools: Vec<Value> = names
                .iter()
                .map(|name| json!({"type": "function", "name": name}))
                .collect();
            json!({"type": "allowed_tools", "mode": "auto", "tools": tools})
        };
        let mut declarations = vec![json!({})];
        for names in [&[][..], &["a"], &["a", "b"]] {
            let tools: Vec<Value> = names.iter().map(|name| tool(name)).collect();
            let functions: Vec<Value> = names.iter().map(|name| function(name)).collect();
            declarations.push(json!({"tools": tools}));
            declarations.push(json!({"functions": functions}));
        }
        let mut choices = vec![json!({})];
        for choice in [
            json!("none"),
            json!("auto"),
            json!("required"),
            named("a"),
            named("b"),
            named("c"),
            allowed(&[]),
            allowed(&["a"]),
            allowed(&["b"]),
            allowed(&["c"]),
            allowed(&["a", "b"]),
            allowed(&["a", "c"]),
            allowed(&["c", "a"]),
        ] {
            choices.push(json!({"tool_choice": choice}));
        }
        for call in [
            json!("none"),
            json!("auto"),
            json!({"name": "a"}),
            json!({"name": "c"}),
        ] {
            choices.push(json!({"function_call": call}));
        }
        for declaration in &declarations {
            for choice in &choices {
                let mut body = json!({
                    "model": "deepseek-flash",
                    "messages": [{"role": "user", "content": "q"}],
                });
                for (key, value) in declaration.as_object().into_iter().flatten() {
                    body[key] = value.clone();
                }
                for (key, value) in choice.as_object().into_iter().flatten() {
                    body[key] = value.clone();
                }
                let sent: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
                let mut migrated = sent.clone();
                migrated.normalize();
                let declared = migrated.tools.as_deref().unwrap_or_default();
                let kept = migrated
                    .tool_choice
                    .as_ref()
                    .and_then(|choice| prompt_tools(declared, choice));
                let expected = kept.map_or(!declared.is_empty(), |listed| !listed.is_empty());
                if lists_tools(&sent) == expected {
                    continue;
                }
                assert!(
                    matches!(migrated.tool_choice, Some(ToolChoice::AllowedTools { .. })),
                    "{body}: only an allowed-tools choice parts"
                );
                assert!(
                    migrated.validate().is_err(),
                    "{body}: validation refuses it"
                );
            }
        }
        // Where the two may part, validation refuses the request: an
        // allowed-tools choice whose first name the request does not declare.
        let mut refused: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "deepseek-flash",
            "messages": [{"role": "user", "content": "q"}],
            "tools": [tool("a")],
            "tool_choice": allowed(&["c", "a"]),
        }))
        .unwrap();
        refused.normalize();
        assert!(refused.validate().is_err());
    }
}
