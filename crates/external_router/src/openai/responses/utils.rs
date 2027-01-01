use std::{collections::HashSet, fmt};

use openai_protocol::{
    event_types::is_response_event,
    responses::{ResponseTool, ResponsesRequest},
};
use serde::{de, Serialize};
use serde_json::{json, Map, Value};
use smg_mcp::McpToolSession;
use tracing::warn;

use super::common::parse_sse_block;
use crate::{
    json_utils::is_missing_or_empty, mcp_utils::collect_user_function_names, openai_bridge,
};

fn insert_if<F>(obj: &mut Map<String, Value>, key: &str, value: &str, condition: F)
where
    F: FnOnce(&Map<String, Value>) -> bool,
{
    if condition(obj) {
        obj.insert(key.to_string(), Value::String(value.to_string()));
    }
}

/// The request's `store` (default `true`) and its `conversation`, if any, override the upstream's.
/// [`rewrite_streaming_block`] and `apply_event_transformations_inplace` repeat the `store` and
/// `previous_response_id` rules.
pub(super) fn patch_response_with_request_metadata(
    response_json: &mut Value,
    original_body: &ResponsesRequest,
    original_previous_response_id: Option<&str>,
) {
    let Some(obj) = response_json.as_object_mut() else {
        return;
    };

    if let Some(prev_id) = original_previous_response_id {
        insert_if(obj, "previous_response_id", prev_id, |o| {
            is_missing_or_empty(o.get("previous_response_id"))
        });
    }

    if let Some(instructions) = &original_body.instructions {
        insert_if(obj, "instructions", instructions, |o| {
            is_missing_or_empty(o.get("instructions"))
        });
    }

    if is_missing_or_empty(obj.get("metadata")) {
        if let Some(metadata) = &original_body.metadata {
            let metadata_map: Map<String, Value> = metadata
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            obj.insert("metadata".to_string(), Value::Object(metadata_map));
        }
    }

    obj.insert(
        "store".to_string(),
        Value::Bool(original_body.store.unwrap_or(true)),
    );

    insert_if(obj, "model", &original_body.model, |o| {
        is_missing_or_empty(o.get("model"))
    });

    if let Some(user) = &original_body.user {
        if obj
            .get("safety_identifier")
            .is_some_and(|v: &Value| v.is_null())
        {
            obj.insert("safety_identifier".to_string(), Value::String(user.clone()));
        }
    }

    if let Some(conv_ref) = &original_body.conversation {
        obj.insert(
            "conversation".to_string(),
            json!({ "id": conv_ref.as_id() }),
        );
    }
}

#[cfg(test)]
thread_local! {
    static DOM_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct ValidJson;

impl<'de> de::Deserialize<'de> for ValidJson {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(Self)
    }
}

impl<'de> de::Visitor<'de> for ValidJson {
    type Value = Self;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_str<E>(self, _: &str) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_unit<E>(self) -> Result<Self, E> {
        Ok(Self)
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self, A::Error> {
        while seq.next_element::<Self>()?.is_some() {}
        Ok(Self)
    }

    fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self, A::Error> {
        while map.next_entry::<Self, Self>()?.is_some() {}
        Ok(Self)
    }
}

struct EventTypeProbe<'a> {
    event_type: Option<&'a str>,
}

impl<'de: 'a, 'a> de::Deserialize<'de> for EventTypeProbe<'a> {
    fn deserialize<D: de::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ProbeVisitor;

        impl<'de> de::Visitor<'de> for ProbeVisitor {
            type Value = EventTypeProbe<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut event_type = None;
                while let Some(key) = map.next_key::<&'de str>()? {
                    if key == "type" {
                        event_type = map.next_value::<Option<&'de str>>()?;
                    } else {
                        map.next_value::<ValidJson>()?;
                    }
                }
                Ok(EventTypeProbe { event_type })
            }
        }

        deserializer.deserialize_map(ProbeVisitor)
    }
}

fn rebuild_sse_block(block: &str, new_payload: &str) -> String {
    let mut out = String::with_capacity(block.len().saturating_add(new_payload.len()));
    let mut data_written = false;
    let mut has_lines = false;

    for line in block.lines() {
        if line.starts_with("data:") {
            if data_written {
                continue;
            }
            if has_lines {
                out.push('\n');
            }
            out.push_str("data: ");
            out.push_str(new_payload);
            data_written = true;
            has_lines = true;
        } else {
            if has_lines {
                out.push('\n');
            }
            out.push_str(line);
            has_lines = true;
        }
    }

    if !data_written {
        if has_lines {
            out.push('\n');
        }
        out.push_str("data: ");
        out.push_str(new_payload);
    }

    out
}

pub(super) fn rewrite_streaming_block(
    block: &str,
    original_body: &ResponsesRequest,
    original_previous_response_id: Option<&str>,
) -> Option<String> {
    let trimmed = block.trim();
    if trimmed.is_empty() {
        return None;
    }

    let (_, data) = parse_sse_block(trimmed);
    if data.is_empty() {
        return None;
    }

    if let Ok(probe) = serde_json::from_str::<EventTypeProbe>(&data) {
        if !probe.event_type.is_some_and(is_response_event) {
            return None;
        }
    }

    #[cfg(test)]
    DOM_PARSES.set(DOM_PARSES.get() + 1);
    let mut parsed: Value = serde_json::from_str(&data)
        .map_err(|e| warn!("Failed to parse streaming JSON payload: {}", e))
        .ok()?;

    let event_type = parsed
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or_default();

    if !is_response_event(event_type) {
        return None;
    }

    let response_obj = parsed.get_mut("response").and_then(|v| v.as_object_mut())?;
    let mut changed = false;

    let desired_store = Value::Bool(original_body.store.unwrap_or(true));
    if response_obj.get("store") != Some(&desired_store) {
        response_obj.insert("store".to_string(), desired_store);
        changed = true;
    }

    if let Some(prev_id) = original_previous_response_id {
        if is_missing_or_empty(response_obj.get("previous_response_id")) {
            response_obj.insert("previous_response_id".to_string(), json!(prev_id));
            changed = true;
        }
    }

    if let Some(conv_ref) = &original_body.conversation {
        response_obj.insert(
            "conversation".to_string(),
            json!({ "id": conv_ref.as_id() }),
        );
        changed = true;
    }

    if !changed {
        return None;
    }

    let new_payload = serde_json::to_string(&parsed)
        .map_err(|e| warn!("Failed to serialize modified streaming payload: {}", e))
        .ok()?;

    Some(rebuild_sse_block(trimmed, &new_payload))
}

pub(super) fn insert_optional_value<T: Serialize>(
    map: &mut Map<String, Value>,
    key: &str,
    value: Option<&T>,
) {
    if let Some(v) = value {
        match serde_json::to_value(v) {
            Ok(val) => {
                map.insert(key.to_string(), val);
            }
            Err(e) => {
                warn!(field = key, error = %e, "Failed to serialize optional field");
            }
        }
    }
}

pub(super) fn response_tool_to_value(tool: &ResponseTool) -> Option<Value> {
    match tool {
        ResponseTool::Mcp(mcp) => {
            let mut m = Map::new();
            m.insert("type".to_string(), json!("mcp"));
            m.insert("server_label".to_string(), json!(&mcp.server_label));
            insert_optional_value(&mut m, "server_url", mcp.server_url.as_ref());
            insert_optional_value(
                &mut m,
                "server_description",
                mcp.server_description.as_ref(),
            );
            insert_optional_value(&mut m, "require_approval", mcp.require_approval.as_ref());
            insert_optional_value(&mut m, "allowed_tools", mcp.allowed_tools.as_ref());
            insert_optional_value(&mut m, "connector_id", mcp.connector_id.as_ref());
            insert_optional_value(&mut m, "defer_loading", mcp.defer_loading.as_ref());
            insert_optional_value(&mut m, "allowed_callers", mcp.allowed_callers.as_ref());
            insert_optional_value(&mut m, "tunnel_id", mcp.tunnel_id.as_ref());
            Some(Value::Object(m))
        }
        ResponseTool::WebSearchPreview(_) => serde_json::to_value(tool).ok(),
        ResponseTool::WebSearch(_) => serde_json::to_value(tool).ok(),
        ResponseTool::CodeInterpreter(_) => serde_json::to_value(tool).ok(),
        ResponseTool::FileSearch(_) => serde_json::to_value(tool).ok(),
        ResponseTool::ImageGeneration(_) => serde_json::to_value(tool).ok(),
        ResponseTool::Computer | ResponseTool::ComputerUsePreview(_) => {
            serde_json::to_value(tool).ok()
        }
        ResponseTool::Custom(_) => serde_json::to_value(tool).ok(),
        ResponseTool::Namespace(_) => serde_json::to_value(tool).ok(),
        ResponseTool::Shell(_) => serde_json::to_value(tool).ok(),
        ResponseTool::ApplyPatch(_) => serde_json::to_value(tool).ok(),
        ResponseTool::Function(_) => None,
        // Echo `LocalShell` for schema compatibility only.
        ResponseTool::LocalShell => serde_json::to_value(tool).ok(),
        ResponseTool::ToolSearch(_) => serde_json::to_value(tool).ok(),
        ResponseTool::ProgrammaticToolCalling => serde_json::to_value(tool).ok(),
    }
}

pub(super) fn restore_original_tools(
    resp: &mut Value,
    original_body: &ResponsesRequest,
    session: Option<&McpToolSession<'_>>,
) {
    let user_function_names = collect_user_function_names(original_body);
    strip_internal_mcp_output_items(resp, session, &user_function_names);
    strip_internal_mcp_tools(resp, session, &user_function_names);
    restore_client_tool_view(resp, original_body, session, &user_function_names);
}

fn restore_client_tool_view(
    resp: &mut Value,
    original_body: &ResponsesRequest,
    session: Option<&McpToolSession<'_>>,
    user_function_names: &HashSet<String>,
) {
    let Some(original_tools) = original_body.tools.as_ref() else {
        return;
    };

    if original_tools
        .iter()
        .all(|tool| matches!(tool, ResponseTool::Function(_)))
    {
        return;
    }

    let mut restored_tools: Vec<Value> = Vec::with_capacity(original_tools.len());
    for original_tool in original_tools {
        match original_tool {
            ResponseTool::Function(_) => {
                if let Ok(value) = serde_json::to_value(original_tool) {
                    restored_tools.push(value);
                }
            }
            _ => {
                if let Some(value) = response_tool_to_value(original_tool) {
                    let should_hide = session.is_some_and(|s| {
                        openai_bridge::should_hide_tool_json(s, &value, user_function_names)
                    });
                    if !should_hide {
                        restored_tools.push(value);
                    }
                }
            }
        }
    }

    let Some(obj) = resp.as_object_mut() else {
        return;
    };
    if restored_tools.is_empty() {
        obj.remove("tools");
        obj.remove("tool_choice");
        return;
    }

    obj.insert("tools".to_string(), Value::Array(restored_tools));

    if let Some(tool_choice) = obj.get("tool_choice") {
        let selected_name = tool_choice
            .as_object()
            .and_then(|choice| {
                choice
                    .get("type")
                    .and_then(Value::as_str)
                    .zip(choice.get("name").and_then(Value::as_str))
            })
            .and_then(|(choice_type, name)| (choice_type == "function").then_some(name));
        if let Some(name) = selected_name {
            let has_selected_tool =
                obj.get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|tools| {
                        tools
                            .iter()
                            .filter_map(function_tool_name)
                            .any(|tool_name| tool_name == name)
                    });
            if !has_selected_tool {
                obj.insert("tool_choice".to_string(), json!("auto"));
            }
        }
    }

    obj.entry("tool_choice").or_insert(json!("auto"));
}

fn strip_internal_mcp_tools(
    resp: &mut Value,
    session: Option<&McpToolSession<'_>>,
    user_function_names: &HashSet<String>,
) {
    let Some(obj) = resp.as_object_mut() else {
        return;
    };

    let Some(tools) = obj.get_mut("tools").and_then(|value| value.as_array_mut()) else {
        return;
    };

    tools.retain(|tool| {
        !session.is_some_and(|s| openai_bridge::should_hide_tool_json(s, tool, user_function_names))
    });
}

fn strip_internal_mcp_output_items(
    resp: &mut Value,
    session: Option<&McpToolSession<'_>>,
    user_function_names: &HashSet<String>,
) {
    let Some(obj) = resp.as_object_mut() else {
        return;
    };

    let Some(output) = obj.get_mut("output").and_then(|value| value.as_array_mut()) else {
        return;
    };

    output.retain(|item| {
        !session.is_some_and(|s| {
            openai_bridge::should_hide_output_item_json(s, item, user_function_names)
        })
    });
}

pub(crate) fn function_tool_name(tool: &Value) -> Option<&str> {
    let tool_type = tool.get("type").and_then(|value| value.as_str());
    if tool_type != Some("function") {
        return None;
    }
    tool.get("name")
        .and_then(|value| value.as_str())
        .or_else(|| {
            tool.get("function")
                .and_then(|function| function.get("name"))
                .and_then(|value| value.as_str())
        })
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/responses/utils/tests.rs"]
mod tests;
