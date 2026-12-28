//! Kimi/Moonshot contract rules (Kimi-Vendor-Verifier); sampling and thinking rules are K3-only.
//! Only requests entering through `ValidatedJson` reach them, not the Responses conversion.

mod endless;

use std::collections::HashSet;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent, ThinkingType},
    common::{invalid, Tool},
    ext::kimi::DeclaredTools,
};

/// Tool names longer than this are rejected (KVV pins 257).
const MAX_TOOL_NAME_LEN: usize = 256;

/// Applied when the client omits a field so a self-hosted engine does not use its own; `max_tokens`
/// is left to the engine as the manual's default is ambiguous.
const DEFAULT_TEMPERATURE: f32 = TEMPERATURES[2];
const DEFAULT_TOP_P: f32 = TOP_P;

/// Values the verifier requires accepted; the official API pins temperature to 1.0 alone, but the
/// verifier asserts 0.0 and 0.6 accepted too.
const TEMPERATURES: [f32; 3] = [0.0, 0.6, 1.0];
const TOP_P: f32 = 0.95;

const THINKING_EFFORTS: [&str; 3] = ["low", "high", "max"];

pub(super) fn normalize_chat(req: &mut ChatCompletionRequest) {
    normalize_chat_with(req, is_k3(&req.model));
}

pub(super) fn normalize_chat_with(req: &mut ChatCompletionRequest, k3: bool) {
    super::default_stream_usage(req);
    if k3 {
        apply_k3_defaults(req);
    }
}

pub(super) fn apply_k3_defaults(req: &mut ChatCompletionRequest) {
    req.temperature.get_or_insert(DEFAULT_TEMPERATURE);
    req.top_p.get_or_insert(DEFAULT_TOP_P);
    req.presence_penalty.get_or_insert(0.0);
    req.frequency_penalty.get_or_insert(0.0);
    req.n.get_or_insert(1);
}

pub(super) fn validate_k3(
    req: &ChatCompletionRequest,
    is_k31: impl FnOnce() -> bool,
) -> Result<(), validator::ValidationError> {
    validate_sampling(req)?;
    validate_thinking(req, is_k31)?;
    endless::validate_strict_tools(req)
}

pub(super) fn validate_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    validate_chat_with(req, is_k3(&req.model), || {
        super::served_under(&req.model, is_k31_name)
    })
}

pub(super) fn validate_chat_with(
    req: &ChatCompletionRequest,
    k3: bool,
    is_k31: impl FnOnce() -> bool,
) -> Result<(), validator::ValidationError> {
    if k3 {
        validate_k3(req, is_k31)?;
    }
    validate_message_tools(req)
}

pub(super) fn dynamic_tools(req: &ChatCompletionRequest) -> impl Iterator<Item = &Tool> {
    req.messages.iter().flat_map(|message| match message {
        ChatMessage::System { ext, .. } => ext
            .tools
            .as_ref()
            .and_then(DeclaredTools::typed)
            .unwrap_or_default(),
        ChatMessage::Developer { ext, .. } => ext
            .tools
            .as_ref()
            .and_then(DeclaredTools::typed)
            .unwrap_or_default(),
        _ => &[],
    })
}

fn validate_message_tools(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    // Request-level names only seed the duplicate set; their shape is not judged.
    let mut seen: HashSet<&str> = req
        .tools
        .as_deref()
        .into_iter()
        .flatten()
        .map(|t| t.function.name.as_str())
        .collect();
    for (i, msg) in req.messages.iter().enumerate() {
        let (role, content, tools) = match msg {
            ChatMessage::User { ext, .. } if ext.tools.is_some() => {
                return Err(on_role("tools_role_restricted", "user", "is not allowed"));
            }
            ChatMessage::Assistant { ext, .. } if ext.tools.is_some() => {
                return Err(on_role(
                    "tools_role_restricted",
                    "assistant",
                    "is not allowed",
                ));
            }
            ChatMessage::System { content, ext, .. } => ("system", content, ext.tools.as_ref()),
            ChatMessage::Developer { content, ext, .. } => {
                ("developer", content, ext.tools.as_ref())
            }
            _ => continue,
        };
        let tools = match tools {
            None => continue,
            Some(DeclaredTools::Malformed(_)) => {
                return Err(on_role(
                    "tools_malformed",
                    role,
                    "must be a list of tool declarations",
                ));
            }
            Some(DeclaredTools::Tools(tools)) => tools,
        };
        // An empty list renders as a plain system message, so its content stays legal.
        if tools.is_empty() {
            continue;
        }
        if has_content(content) {
            return Err(on_role(
                "tools_content_conflict",
                role,
                "requires empty content",
            ));
        }
        for (j, tool) in tools.iter().enumerate() {
            let at = || format!("messages[{i}].tools[{j}]");
            if tool.tool_type != "function" {
                return Err(invalid(
                    "tool_type_unsupported",
                    format!("{}: tool type must be 'function'", at()),
                ));
            }
            let name = tool.function.name.as_str();
            if !is_valid_tool_name(name) {
                return Err(invalid(
                    "tool_name_invalid",
                    format!(
                        "{}: tool name must match [A-Za-z_][A-Za-z0-9_]* and be at most {MAX_TOOL_NAME_LEN} characters",
                        at()
                    ),
                ));
            }
            if !seen.insert(name) {
                return Err(invalid(
                    "tool_name_duplicate",
                    format!("{}: duplicate tool name '{name}'", at()),
                ));
            }
        }
    }
    Ok(())
}

fn has_content(content: &MessageContent) -> bool {
    match content {
        MessageContent::Text(text) => !text.is_empty(),
        MessageContent::Parts(parts) => !parts.is_empty(),
    }
}

fn is_valid_tool_name(name: &str) -> bool {
    let mut chars = name.chars();
    name.len() <= MAX_TOOL_NAME_LEN
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn on_role(code: &'static str, role: &str, rule: &str) -> validator::ValidationError {
    invalid(
        code,
        format!("'tools' on a message with role '{role}' {rule}"),
    )
}

pub(super) fn is_k2_name(model: &str) -> bool {
    model.split('/').any(|segment| {
        ["kimi-k2", "kimi_k2"].iter().any(|prefix| {
            super::starts_with_ignore_ascii_case(segment, prefix)
                && !segment[prefix.len()..].starts_with(|c: char| c.is_ascii_digit())
        })
    })
}

pub(super) fn is_k3_name(model: &str) -> bool {
    model.split('/').any(|segment| {
        super::starts_with_ignore_ascii_case(segment, "kimi-k3")
            || super::starts_with_ignore_ascii_case(segment, "kimi_k3")
    })
}

pub(super) fn is_k31_name(model: &str) -> bool {
    model.split('/').any(|segment| {
        ["kimi-k3.1", "kimi_k3.1"].iter().any(|prefix| {
            super::starts_with_ignore_ascii_case(segment, prefix)
                && !segment[prefix.len()..].starts_with(|c: char| c.is_ascii_alphanumeric())
        })
    })
}

/// An opaque alias of a K3 served model is K3.
fn is_k3(model: &str) -> bool {
    super::served_under(model, is_k3_name)
}

fn validate_sampling(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if let Some(t) = req.temperature {
        // The tolerance around zero must not admit negative values restored after Flash.
        if !crate::chat::is_valid_temperature(t)
            || !TEMPERATURES.iter().any(|allowed| approx_eq(t, *allowed))
        {
            return Err(pinned(
                "temperature_not_allowed",
                "temperature",
                "0, 0.6 or 1",
            ));
        }
    }
    if req.top_p.is_some_and(|p| !approx_eq(p, TOP_P)) {
        return Err(pinned("top_p_not_allowed", "top_p", "0.95"));
    }
    if req.presence_penalty.is_some_and(|p| !approx_eq(p, 0.0)) {
        return Err(pinned(
            "presence_penalty_not_allowed",
            "presence_penalty",
            "0",
        ));
    }
    if req.frequency_penalty.is_some_and(|p| !approx_eq(p, 0.0)) {
        return Err(pinned(
            "frequency_penalty_not_allowed",
            "frequency_penalty",
            "0",
        ));
    }
    if req.n.is_some_and(|n| n != 1) {
        return Err(pinned("n_not_allowed", "n", "1"));
    }
    Ok(())
}

fn validate_thinking(
    req: &ChatCompletionRequest,
    is_k31: impl FnOnce() -> bool,
) -> Result<(), validator::ValidationError> {
    let Some(thinking) = &req.thinking else {
        return Ok(());
    };
    if thinking.r#type == Some(ThinkingType::Adaptive) {
        return Err(pinned(
            "thinking_type_not_supported",
            "thinking.type",
            "enabled or disabled",
        ));
    }
    if let Some(effort) = thinking.effort.as_deref() {
        if !THINKING_EFFORTS.contains(&effort) {
            let k31 = is_k31();
            if k31 && effort == "medium" {
                return Ok(());
            }
            return Err(pinned(
                "thinking_effort_invalid",
                "thinking.effort",
                if k31 {
                    "low, medium, high or max"
                } else {
                    "low, high or max"
                },
            ));
        }
    }
    Ok(())
}

fn approx_eq(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-6
}

fn pinned(code: &'static str, field: &str, allowed: &str) -> validator::ValidationError {
    invalid(
        code,
        format!("invalid {field}: only {allowed} is allowed for this model"),
    )
}
