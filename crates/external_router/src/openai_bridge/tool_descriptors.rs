//! Builders for Responses/Chat tool payloads derived from MCP tool inventory.
//!
//! `ToolEntry` stores its JSON Schema as `Arc<serde_json::Map>`. Downstream
//! protocol types require an owned `serde_json::Map` inside `Value::Object`,
//! so every builder copies the schema once per tool per call: the copy the
//! payload owns, built key by key where `json!` (which copies its operands)
//! or a typed item serialised to JSON would copy it a second time.

use openai_protocol::{
    common::{Function, Tool},
    event_types::ItemType,
    responses::{
        generate_id, FunctionTool, McpAllowedTools, McpToolInfo, RequireApproval,
        RequireApprovalMode, ResponseOutputItem, ResponseTool,
    },
};
use serde_json::{json, Value};
use smg_mcp::{ApprovalMode, BuiltinToolType, McpToolSession};

/// The `BuiltinToolType` of a hosted `ResponseTool` (web search, code interpreter, file search,
/// image generation); `None` for any other tool.
pub fn builtin_type_for_response_tool(tool: &ResponseTool) -> Option<BuiltinToolType> {
    match tool {
        ResponseTool::WebSearchPreview(_) => Some(BuiltinToolType::WebSearchPreview),
        ResponseTool::CodeInterpreter(_) => Some(BuiltinToolType::CodeInterpreter),
        ResponseTool::FileSearch(_) => Some(BuiltinToolType::FileSearch),
        ResponseTool::ImageGeneration(_) => Some(BuiltinToolType::ImageGeneration),
        _ => None,
    }
}

#[inline]
fn schema_to_value(schema: &serde_json::Map<String, Value>) -> Value {
    Value::Object(schema.clone())
}

fn exposed_tool_fields<'a>(
    session: &'a McpToolSession<'a>,
) -> impl Iterator<Item = (&'a str, Option<&'a str>, &'a serde_json::Map<String, Value>)> + 'a {
    let exposed = session.exposed_name_by_qualified();
    session.mcp_tools().iter().map(move |entry| {
        let name = exposed
            .get(&entry.qualified_name)
            .map(String::as_str)
            .unwrap_or_else(|| entry.tool_name());
        let description = entry.tool.description.as_deref();
        (name, description, &*entry.tool.input_schema)
    })
}

/// Function-tool JSON payloads (`{"type": "function", ...}`) for upstream model calls.
pub fn function_tools_json(session: &McpToolSession<'_>) -> Vec<Value> {
    exposed_tool_fields(session)
        .map(|(name, description, parameters)| {
            let mut tool = serde_json::Map::with_capacity(4);
            tool.insert("type".to_string(), Value::String("function".to_string()));
            tool.insert("name".to_string(), Value::String(name.to_string()));
            tool.insert(
                "description".to_string(),
                description.map_or(Value::Null, |text| Value::String(text.to_string())),
            );
            tool.insert("parameters".to_string(), schema_to_value(parameters));
            Value::Object(tool)
        })
        .collect()
}

pub fn chat_function_tools(session: &McpToolSession<'_>) -> Vec<Tool> {
    exposed_tool_fields(session)
        .map(|(name, description, parameters)| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: description.map(str::to_string),
                parameters: Some(schema_to_value(parameters)),
                strict: None,
                extra: Default::default(),
            },
        })
        .collect()
}

/// The session's exposed MCP tools as Responses API function tools.
pub fn response_tools(session: &McpToolSession<'_>) -> Vec<ResponseTool> {
    exposed_tool_fields(session)
        .map(|(name, description, parameters)| {
            ResponseTool::Function(FunctionTool {
                function: Function {
                    name: name.to_string(),
                    description: description.map(str::to_string),
                    parameters: Some(schema_to_value(parameters)),
                    strict: None,
                    extra: Default::default(),
                },
            })
        })
        .collect()
}

/// The read-only hint is read from the rmcp tool, not the SMG `ToolAnnotations` wrapper, whose
/// approval defaults would report the wrong `read_only` for unannotated tools.
pub fn build_mcp_tool_infos(entries: &[smg_mcp::ToolEntry]) -> Vec<McpToolInfo> {
    entries
        .iter()
        .map(|entry| McpToolInfo {
            name: entry.tool_name().to_string(),
            description: entry.tool.description.as_ref().map(|d| d.to_string()),
            input_schema: schema_to_value(&entry.tool.input_schema),
            annotations: Some(json!({ "read_only": read_only_hint(entry) })),
        })
        .collect()
}

fn read_only_hint(entry: &smg_mcp::ToolEntry) -> bool {
    entry
        .tool
        .annotations
        .as_ref()
        .and_then(|a| a.read_only_hint)
        .unwrap_or(false)
}

fn mcp_tool_info_json(entry: &smg_mcp::ToolEntry) -> Value {
    let mut info = serde_json::Map::with_capacity(4);
    info.insert(
        "name".to_string(),
        Value::String(entry.tool_name().to_string()),
    );
    if let Some(description) = entry.tool.description.as_deref() {
        info.insert(
            "description".to_string(),
            Value::String(description.to_string()),
        );
    }
    info.insert(
        "input_schema".to_string(),
        schema_to_value(&entry.tool.input_schema),
    );
    info.insert(
        "annotations".to_string(),
        json!({ "read_only": read_only_hint(entry) }),
    );
    Value::Object(info)
}

/// Typed `mcp_list_tools` output item for one server's exposed tools.
pub fn mcp_list_tools_item(
    session: &McpToolSession<'_>,
    server_label: &str,
    server_key: &str,
) -> ResponseOutputItem {
    let tools = session.list_tools_for_label(server_label, server_key);
    ResponseOutputItem::McpListTools {
        id: generate_id("mcpl"),
        server_label: server_label.to_string(),
        tools: build_mcp_tool_infos(&tools),
        error: session.list_error_for_binding(server_label, server_key),
    }
}

/// The JSON form of [`mcp_list_tools_item`], built directly so each tool's schema is copied once.
pub fn mcp_list_tools_json(
    session: &McpToolSession<'_>,
    server_label: &str,
    server_key: &str,
) -> Value {
    let tools = session.list_tools_for_label(server_label, server_key);
    let mut item = serde_json::Map::with_capacity(4);
    item.insert(
        "type".to_string(),
        Value::String(ItemType::MCP_LIST_TOOLS.to_string()),
    );
    item.insert("id".to_string(), Value::String(generate_id("mcpl")));
    item.insert(
        "server_label".to_string(),
        Value::String(server_label.to_string()),
    );
    item.insert(
        "tools".to_string(),
        Value::Array(tools.iter().map(mcp_tool_info_json).collect()),
    );
    if let Some(error) = session.list_error_for_binding(server_label, server_key) {
        item.insert("error".to_string(), Value::String(error));
    }
    Value::Object(item)
}

/// Inject only client-visible MCP metadata and call items into a response output array.
pub fn inject_client_visible_mcp_output_items(
    session: &McpToolSession<'_>,
    output: &mut Vec<ResponseOutputItem>,
    tool_call_items: Vec<ResponseOutputItem>,
    user_function_names: &std::collections::HashSet<String>,
) {
    let existing = std::mem::take(output);
    let servers = session.mcp_servers();
    output.reserve(servers.len() + tool_call_items.len() + existing.len());

    for binding in servers {
        if !session.is_internal_non_builtin_server_label(&binding.label) {
            output.push(mcp_list_tools_item(
                session,
                &binding.label,
                &binding.server_key,
            ));
        }
    }

    for item in tool_call_items {
        if is_client_visible_output_item(session, &item, user_function_names) {
            output.push(item);
        }
    }

    for item in existing {
        if is_client_visible_output_item(session, &item, user_function_names) {
            output.push(item);
        }
    }
}

/// A `read_only` filter is unimplemented and ignored, so the approval over-gates: it covers every
/// tool the entry allows.
pub fn configure_response_tools_approval(session: &mut McpToolSession<'_>, tools: &[ResponseTool]) {
    for tool in tools {
        let ResponseTool::Mcp(mcp_tool) = tool else {
            continue;
        };

        let always_names: Option<&[String]> = match mcp_tool.require_approval.as_ref() {
            Some(RequireApproval::Mode(RequireApprovalMode::Always)) => None,
            Some(RequireApproval::Rules(rules)) => match rules.always.as_ref() {
                Some(always) => always
                    .tool_names
                    .as_deref()
                    .filter(|_| always.read_only.is_none()),
                None => continue,
            },
            _ => continue,
        };

        let allowed_tool_names: Option<&[String]> = always_names.or_else(|| {
            mcp_tool.allowed_tools.as_ref().and_then(|at| match at {
                McpAllowedTools::List(names) => Some(names.as_slice()),
                McpAllowedTools::Filter(filter) => filter.tool_names.as_deref(),
            })
        });
        session.set_approval_mode(
            &mcp_tool.server_label,
            allowed_tool_names,
            ApprovalMode::Interactive,
        );
    }
}

/// True when a JSON tool entry should be hidden from client-facing responses.
pub fn should_hide_tool_json(
    session: &McpToolSession<'_>,
    tool: &Value,
    user_function_names: &std::collections::HashSet<String>,
) -> bool {
    match tool.get("type").and_then(|v| v.as_str()) {
        Some("function") => function_tool_name_json(tool)
            .is_some_and(|name| session.should_hide_function_call_like(name, user_function_names)),
        Some("mcp") => tool
            .get("server_label")
            .and_then(|v| v.as_str())
            .is_some_and(|label| session.is_internal_non_builtin_server_label(label)),
        _ => false,
    }
}

/// True when a JSON output item should be hidden from client-facing responses.
pub fn should_hide_output_item_json(
    session: &McpToolSession<'_>,
    item: &Value,
    user_function_names: &std::collections::HashSet<String>,
) -> bool {
    match item.get("type").and_then(|v| v.as_str()) {
        Some("mcp_list_tools") => item
            .get("server_label")
            .and_then(|v| v.as_str())
            .is_some_and(|label| {
                session.is_builtin_server_label(label)
                    || session.is_internal_non_builtin_server_label(label)
            }),
        Some("mcp_call") | Some("mcp_approval_request") => {
            let matches_internal = item
                .get("server_label")
                .and_then(|v| v.as_str())
                .is_some_and(|label| session.is_internal_non_builtin_server_label(label));
            match item.get("name").and_then(|v| v.as_str()) {
                Some(name) => {
                    session.should_hide_mcp_call_like_by_server_flag(name, matches_internal)
                }
                None => matches_internal,
            }
        }
        Some("function_call") | Some("function_tool_call") => item
            .get("name")
            .and_then(|v| v.as_str())
            .is_some_and(|name| session.should_hide_function_call_like(name, user_function_names)),
        _ => false,
    }
}

fn function_tool_name_json(tool: &Value) -> Option<&str> {
    if tool.get("type").and_then(|v| v.as_str()) != Some("function") {
        return None;
    }
    tool.get("name").and_then(|v| v.as_str()).or_else(|| {
        tool.get("function")
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
    })
}

/// True when a typed output item should stay visible in client-facing responses.
pub fn is_client_visible_output_item(
    session: &McpToolSession<'_>,
    item: &ResponseOutputItem,
    user_function_names: &std::collections::HashSet<String>,
) -> bool {
    match item {
        ResponseOutputItem::McpListTools { server_label, .. } => {
            !session.is_builtin_server_label(server_label)
                && !session.is_internal_non_builtin_server_label(server_label)
        }
        ResponseOutputItem::McpCall {
            server_label, name, ..
        }
        | ResponseOutputItem::McpApprovalRequest {
            server_label, name, ..
        } => !session.should_hide_mcp_call_like_by_label(name, server_label),
        ResponseOutputItem::FunctionToolCall {
            name, namespace, ..
        } => {
            // Namespace members are advertised and classified by qualified name.
            // A same-named internal MCP tool must not hide a client function.
            let qualified_name = namespace
                .as_ref()
                .map(|namespace| format!("{namespace}.{name}"));
            !session.should_hide_function_call_like(
                qualified_name.as_deref().unwrap_or(name),
                user_function_names,
            )
        }
        ResponseOutputItem::CustomToolCall { .. } => true,
        ResponseOutputItem::WebSearchCall { .. }
        | ResponseOutputItem::CodeInterpreterCall { .. }
        | ResponseOutputItem::FileSearchCall { .. }
        | ResponseOutputItem::ImageGenerationCall { .. }
        | ResponseOutputItem::ComputerCall { .. }
        | ResponseOutputItem::ComputerCallOutput { .. }
        | ResponseOutputItem::ShellCall { .. }
        | ResponseOutputItem::ShellCallOutput { .. }
        | ResponseOutputItem::ApplyPatchCall { .. }
        | ResponseOutputItem::ApplyPatchCallOutput { .. }
        | ResponseOutputItem::Message { .. }
        | ResponseOutputItem::Reasoning { .. }
        | ResponseOutputItem::Compaction { .. }
        | ResponseOutputItem::LocalShellCall { .. }
        | ResponseOutputItem::LocalShellCallOutput { .. } => true,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/openai_bridge/tool_descriptors/tests.rs"]
mod tests;
