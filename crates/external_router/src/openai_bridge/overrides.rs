//! Drops the `type` discriminator and null entries, so an absent field does not overwrite a
//! model-supplied value.

use openai_protocol::responses::ResponseTool;
use serde_json::Value;
use smg_mcp::BuiltinToolType;

/// The non-null fields, `type` left out, of the request's declaration of the hosted tool `kind`;
/// `None` when it declared no such tool or no field.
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
