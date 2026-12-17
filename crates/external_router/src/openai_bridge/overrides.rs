//! Merges caller-declared hosted-tool configuration into model-emitted tool-call arguments
//! before MCP dispatch. Pure functions: no session state, no I/O.
//!
//! The Responses API lets a request declare hosted-tool settings, e.g.
//! `{"type": "image_generation", "size": "512x512"}`. The model's call often carries only the
//! dynamic arguments (`{"prompt": "a cat"}`), so the declared settings are merged in here.
//!
//! - [`extract_hosted_tool_overrides`] reads the first declaration of a kind and drops `type`
//!   (the kind is already known) and null entries (an absent field must not overwrite a
//!   model-supplied value).
//! - [`apply_hosted_tool_overrides`] writes them into the arguments; overrides win.
//!
//! Symmetric with [`super::transformer`], which handles the inverse direction (MCP result to
//! `ResponseOutputItem`).

use openai_protocol::responses::ResponseTool;
use serde_json::Value;
use smg_mcp::BuiltinToolType;

/// Extracts the configuration the request declared for the hosted-tool `kind`.
///
/// Matches the first declaration in `tools` for `kind`, serializes it, and drops the `type`
/// discriminator and null entries. Returns `None` if there is no such declaration or no field
/// remains. Fields are forwarded verbatim, so a field added to a tool struct needs no change
/// here.
pub fn extract_hosted_tool_overrides(
    tools: &[ResponseTool],
    kind: BuiltinToolType,
) -> Option<Value> {
    let declaration = tools.iter().find(|tool| matches_kind(tool, kind))?;
    let serialized = serde_json::to_value(declaration).ok()?;
    let Value::Object(mut map) = serialized else {
        return None;
    };

    map.remove("type");
    map.retain(|_, value| !value.is_null());

    if map.is_empty() {
        None
    } else {
        Some(Value::Object(map))
    }
}

/// Merges `overrides` into the model's tool-call `arguments`; an override wins on a shared key.
/// A no-op if `arguments` or `overrides` is not an object.
pub fn apply_hosted_tool_overrides(arguments: &mut Value, overrides: &Value) {
    let Value::Object(args_map) = arguments else {
        return;
    };
    let Some(overrides_map) = overrides.as_object() else {
        return;
    };

    for (key, value) in overrides_map {
        args_map.insert(key.clone(), value.clone());
    }
}

/// Whether `tool` is the `ResponseTool` variant for `kind`. Only the four kinds listed below
/// match.
fn matches_kind(tool: &ResponseTool, kind: BuiltinToolType) -> bool {
    matches!(
        (tool, kind),
        (
            ResponseTool::ImageGeneration(_),
            BuiltinToolType::ImageGeneration,
        ) | (
            ResponseTool::WebSearchPreview(_),
            BuiltinToolType::WebSearchPreview,
        ) | (
            ResponseTool::CodeInterpreter(_),
            BuiltinToolType::CodeInterpreter,
        ) | (ResponseTool::FileSearch(_), BuiltinToolType::FileSearch,)
    )
}

#[cfg(test)]
#[path = "../../tests/unit/openai_bridge/overrides/tests.rs"]
mod tests;
