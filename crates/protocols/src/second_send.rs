use serde::Serialize;
use serde_json::{Map, Value};

use crate::common::SecondSend::{self, Harmless, ReachesOut, Unjudged};

/// Kinds of objects, and the fields that are harmless in one beside its text, files and tools. The
/// last rows hold the request's own fields: ones that no type knows, and typed ones that do harm.
const LISTED: [&str; 12] = [
    "message: role name refusal reasoning_content tool_calls function_call tool_call_id",
    "text base64 redacted_thinking: type data media_type citations cache_control",
    "tool_use tool_result: type id name input tool_use_id is_error cache_control",
    "function custom: type name description parameters strict input_schema cache_control",
    "function custom: input_examples defer_loading response",
    "image image_url audio_url video_url url content: type cache_control",
    "refusal input_audio thinking: type refusal input_audio thinking signature",
    "document search_result tool_reference: type title context citations tool_name cache_control",
    "passed: cache_salt do_sample extra_key include_reasoning priority tool_stream tools user",
    "reaches: container mcp_servers web_search_options kv_transfer_params ec_transfer_params",
    "reaches: bootstrap_host bootstrap_port bootstrap_room bootstrap_pair_key",
    "held: thread session_params conversation_id background lora_path lora_id custom_logit_processor",
];

fn listed(kind: &str, name: &str) -> bool {
    let has = |list: &str, word| list.split(' ').any(|own| own == word);
    let mut rows = LISTED.iter().filter_map(|row| row.split_once(": "));
    rows.any(|(kinds, names)| has(kinds, kind) && has(names, name))
}

fn most(answers: impl Iterator<Item = SecondSend>) -> SecondSend {
    answers.max().unwrap_or(Harmless)
}

/// Reads the JSON that is sent. `other` holds the fields that no type knows, at any depth.
pub(crate) fn judged(req: &impl Serialize, other: &[Option<&Map<String, Value>>]) -> SecondSend {
    let Ok(Value::Object(fields)) = serde_json::to_value(req) else {
        return Unjudged;
    };
    let unknown = |(name, value): (&String, &Value)| !value.is_null() && !listed("passed", name);
    let unknown = other.iter().copied().flatten().flatten().any(unknown);
    most(fields.iter().map(field).chain(unknown.then_some(Unjudged)))
}

fn field((name, value): (&String, &Value)) -> SecondSend {
    match name.as_str() {
        _ if matches!(value, Value::Null | Value::Bool(false)) => Harmless,
        _ if value.as_array().is_some_and(Vec::is_empty) => Harmless,
        // Both keep fields that no type knows.
        _ if value["type"] == "between_tools" || value["type"] == "structural_tag" => Unjudged,
        "messages" | "system" | "input" => object(value, false),
        "tools" | "functions" => object(value, true),
        "image_data" | "video_data" | "audio_data" | "input_embeds" => address(value),
        _ if listed("reaches", name) => ReachesOut,
        _ if listed("held", name) => Unjudged,
        _ => Harmless,
    }
}

/// Messages, their blocks and an embedding's input, where a string is text; or tools.
fn object(value: &Value, tool: bool) -> SecondSend {
    let fields = match value {
        Value::Object(fields) => fields,
        Value::Array(items) => return most(items.iter().map(|item| object(item, tool))),
        _ => return if tool { Unjudged } else { Harmless },
    };
    let kind = match fields.get("type") {
        Some(kind) => kind.as_str().unwrap_or_default(),
        None if tool => "custom",
        None if fields.contains_key("role") => "message",
        None => "member",
    };
    most(fields.iter().map(|(name, value)| match name.as_str() {
        "text" | "content" if !tool => object(value, false),
        "source" if value.is_object() || kind == "search_result" => object(value, false),
        _ if name == "url" || kind == "member" => address(value),
        "image_url" | "audio_url" | "video_url" => address(value.get("url").unwrap_or(value)),
        "tools" | "function" => object(value, true),
        _ if listed(kind, name) => Harmless,
        // The server runs a tool of another kind, or may.
        "type" if tool && !kind.is_empty() => ReachesOut,
        _ => Unjudged,
    }))
}

/// A file, by its address or as it is: `data:` holds it, and any other URL is fetched.
fn address(value: &Value) -> SecondSend {
    match value {
        Value::Array(items) => most(items.iter().map(address)),
        Value::Object(fields) => most(fields.values().map(address)),
        Value::String(url) if url.starts_with("data:") => Harmless,
        Value::String(url) if url.contains("://") => ReachesOut,
        Value::String(_) => Unjudged,
        _ => Harmless,
    }
}
