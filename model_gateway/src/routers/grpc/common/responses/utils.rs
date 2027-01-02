use std::{borrow::Cow, fmt, future::Future, sync::Arc};

use axum::response::Response;
use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
use openai_protocol::{
    common::{Tool, Usage},
    responses::{
        CustomTool, IncompleteDetails, IncompleteReason, InputTokensDetails, NamespaceTool,
        OutputTokensDetails, ResponseContentPart, ResponseOutputItem, ResponseReasoningContent,
        ResponseStatus, ResponseTool, ResponseUsage, ResponsesRequest, ResponsesResponse,
    },
};
use serde::de::{self, Deserialize, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{json, to_value, Value};
use smg_data_connector::{
    ConversationItemStorage, ConversationStorage, RequestContext as StorageRequestContext,
    ResponseId, ResponseStorage, ResponseStorageError, StoredResponse,
};
use smg_mcp::{McpOrchestrator, McpServerBinding};
use tracing::{debug, error, warn};

use super::background;
use crate::{
    observability::metrics::Metrics,
    routers::{
        common::{
            mcp_utils::{ensure_request_mcp_routing, DEFAULT_MAX_ITERATIONS},
            openai_bridge,
            persistence_utils::{
                persist_conversation_items_if_open, persist_conversation_items_owned, PersistError,
                PersistStep,
            },
        },
        error,
    },
};

pub(crate) fn generation_failure_error(finish_reason: Option<&str>) -> Option<Value> {
    matches!(finish_reason, Some("failed" | "error")).then(|| {
        serde_json::json!({
            "code": "server_error",
            "message": "Upstream generation failed",
        })
    })
}

/// Matches `serde_json::Value`'s first-key sentinel when `serde_json/raw_value` is unified;
/// exact parity also assumes `serde_json/arbitrary_precision` remains disabled.
const RAW_VALUE_SENTINEL: &str = "$serde_json::private::RawValue";

struct KeyCheck(bool);

impl<'de> Deserialize<'de> for KeyCheck {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;

        impl Visitor<'_> for KeyVisitor {
            type Value = KeyCheck;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_str<E>(self, v: &str) -> Result<KeyCheck, E> {
                Ok(KeyCheck(v == RAW_VALUE_SENTINEL))
            }
        }

        deserializer.deserialize_identifier(KeyVisitor)
    }
}

struct ValidJson<'a>(&'a mut bool);

impl<'de> DeserializeSeed<'de> for ValidJson<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        struct JsonValidator<'a>(&'a mut bool);

        impl<'de> Visitor<'de> for JsonValidator<'_> {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value")
            }

            fn visit_bool<E>(self, _: bool) -> Result<(), E> {
                Ok(())
            }

            fn visit_i64<E>(self, _: i64) -> Result<(), E> {
                Ok(())
            }

            fn visit_u64<E>(self, _: u64) -> Result<(), E> {
                Ok(())
            }

            fn visit_f64<E>(self, _: f64) -> Result<(), E> {
                Ok(())
            }

            fn visit_str<E>(self, _: &str) -> Result<(), E> {
                Ok(())
            }

            fn visit_unit<E>(self) -> Result<(), E> {
                Ok(())
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
                while seq.next_element_seed(ValidJson(self.0))?.is_some() {}
                Ok(())
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
                let mut first = true;
                while let Some(KeyCheck(is_raw_sentinel)) = map.next_key()? {
                    if first && is_raw_sentinel {
                        *self.0 = true;
                        return Err(de::Error::custom("raw value sentinel"));
                    }
                    first = false;
                    map.next_value_seed(ValidJson(self.0))?;
                }
                Ok(())
            }
        }

        deserializer.deserialize_any(JsonValidator(self.0))
    }
}

/// Validates JSON with exact `serde_json::Value` acceptance semantics without materializing a DOM.
pub(crate) fn is_valid_json(input: &str) -> bool {
    let mut needs_value_fallback = false;
    let mut de = serde_json::Deserializer::from_str(input);
    if ValidJson(&mut needs_value_fallback)
        .deserialize(&mut de)
        .is_ok()
        && de.end().is_ok()
    {
        return true;
    }
    needs_value_fallback && serde_json::from_str::<Value>(input).is_ok()
}

/// A call whose arguments are no JSON value is `incomplete` whatever the finish, since a client
/// must not run it as a whole call; a failed or cancelled generation stays `in_progress`.
pub(crate) fn function_call_status(finish_reason: Option<&str>, arguments: &str) -> &'static str {
    match finish_reason {
        Some("failed" | "error" | "cancelled") => "in_progress",
        _ if !is_valid_json(arguments) => "incomplete",
        _ => "completed",
    }
}

pub(crate) fn cut_call<'a>(
    finish_reason: Option<&str>,
    arguments: impl IntoIterator<Item = &'a str>,
) -> bool {
    arguments
        .into_iter()
        .any(|arguments| function_call_status(finish_reason, arguments) == "incomplete")
}

/// `cancelled` is the gateway's own finish for a stream stopped before its end.
pub(crate) fn response_status(
    finish_reason: Option<&str>,
    cut_call: bool,
) -> (ResponseStatus, Option<IncompleteDetails>) {
    match finish_reason {
        Some("failed" | "error") => (ResponseStatus::Failed, None),
        Some("cancelled") => (ResponseStatus::Cancelled, None),
        Some("length") => (
            ResponseStatus::Incomplete,
            Some(IncompleteDetails {
                reason: IncompleteReason::MaxOutputTokens,
            }),
        ),
        _ if cut_call => (ResponseStatus::Incomplete, None),
        _ => (ResponseStatus::Completed, None),
    }
}

pub(crate) fn tool_call_limit(max_tool_calls: Option<usize>) -> usize {
    max_tool_calls.map_or(DEFAULT_MAX_ITERATIONS, |user_max| {
        user_max.min(DEFAULT_MAX_ITERATIONS)
    })
}

pub(crate) fn tool_call_allowance(max_tool_calls: Option<usize>, executed: usize) -> usize {
    tool_call_limit(max_tool_calls).saturating_sub(executed)
}

pub(crate) fn add_model_call_usage(total: &mut Option<ResponseUsage>, usage: Option<&Usage>) {
    let Some(usage) = usage else {
        return;
    };
    let total = total.get_or_insert_with(|| ResponseUsage {
        input_tokens: 0,
        output_tokens: 0,
        total_tokens: 0,
        input_tokens_details: InputTokensDetails::default(),
        output_tokens_details: OutputTokensDetails::default(),
    });
    total.input_tokens = total.input_tokens.saturating_add(usage.prompt_tokens);
    total.output_tokens = total.output_tokens.saturating_add(usage.completion_tokens);
    total.total_tokens = total.total_tokens.saturating_add(usage.total_tokens);
    if let Some(details) = &usage.prompt_tokens_details {
        total.input_tokens_details.cached_tokens = total
            .input_tokens_details
            .cached_tokens
            .saturating_add(details.cached_tokens);
    }
    if let Some(tokens) = usage
        .completion_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens)
    {
        total.output_tokens_details.reasoning_tokens = total
            .output_tokens_details
            .reasoning_tokens
            .saturating_add(tokens);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum McpToolCallLimit {
    User,
    Safety,
}

/// A user cap wins over the safety limit when both are equal.
pub(crate) fn tool_call_overflow(
    max_tool_calls: Option<usize>,
    executed: usize,
    batch: usize,
) -> Option<(McpToolCallLimit, usize)> {
    let remaining = tool_call_allowance(max_tool_calls, executed);
    if batch <= remaining {
        return None;
    }
    let limit = if max_tool_calls.is_some_and(|limit| limit <= DEFAULT_MAX_ITERATIONS) {
        McpToolCallLimit::User
    } else {
        McpToolCallLimit::Safety
    };
    Some((limit, remaining))
}

pub(crate) async fn ensure_mcp_connection(
    mcp_orchestrator: &Arc<McpOrchestrator>,
    format_registry: &openai_bridge::FormatRegistry,
    tools: Option<&[ResponseTool]>,
) -> Result<(bool, Vec<McpServerBinding>), Response> {
    let has_explicit_mcp_tools = tools
        .map(|t| t.iter().any(|tool| matches!(tool, ResponseTool::Mcp(_))))
        .unwrap_or(false);

    // `ImageGeneration` counts because hosted `image_generation` calls dispatch through MCP
    // routing; without it the registered MCP server gets no dispatches.
    let has_builtin_tools = tools
        .map(|t| {
            t.iter()
                .any(|tool| openai_bridge::builtin_type_for_response_tool(tool).is_some())
        })
        .unwrap_or(false);

    if !has_explicit_mcp_tools && !has_builtin_tools {
        return Ok((false, Vec::new()));
    }

    if let Some(tools) = tools {
        // TODO: Thread real request headers through the gRPC responses path if/when
        // gRPC MCP flows need the same forwarded-header preservation contract.
        if let Some(mcp_servers) =
            ensure_request_mcp_routing(mcp_orchestrator, format_registry, tools).await?
        {
            return Ok((true, mcp_servers));
        }
        debug!(
            function = "ensure_mcp_connection",
            "No MCP routing configured for builtin tools, passing through to model"
        );
    }

    Ok((false, Vec::new()))
}

pub(crate) fn refuse_tools_without_a_direct_caller(
    tools: Option<&[ResponseTool]>,
) -> Option<Response> {
    let refused_at = |idx: usize, tool: &ResponseTool| match tool {
        ResponseTool::Namespace(namespace) => {
            namespace
                .tools
                .iter()
                .enumerate()
                .find_map(|(member_idx, member)| {
                    let direct = match member {
                        NamespaceTool::Function(ft) => ft.allows_direct_calls(),
                        NamespaceTool::Custom(ct) => ct.allows_direct_calls(),
                    };
                    (!direct).then(|| format!("tools[{idx}].tools[{member_idx}]"))
                })
        }
        _ => (!tool.allows_direct_calls()).then(|| format!("tools[{idx}]")),
    };
    let at = tools
        .unwrap_or_default()
        .iter()
        .enumerate()
        .find_map(|(idx, tool)| refused_at(idx, tool))?;
    Some(error::bad_request(
        "tool_not_supported",
        format!(
            "Invalid '{at}.allowed_callers': this backend runs no programmatic tool calls, so a tool must allow the 'direct' caller."
        ),
    ))
}

pub(crate) fn extract_tools_from_response_tools(
    response_tools: Option<&[ResponseTool]>,
) -> Vec<Tool> {
    let Some(tools) = response_tools else {
        return Vec::new();
    };

    tools
        .iter()
        .flat_map(|tool| match tool {
            ResponseTool::Function(ft) => vec![Tool {
                tool_type: "function".to_string(),
                function: ft.chat_function(),
            }],
            ResponseTool::Custom(ct) => vec![Tool {
                tool_type: "function".to_string(),
                function: custom_tool_as_function(ct),
            }],
            ResponseTool::Namespace(namespace) => namespace
                .tools
                .iter()
                .map(|member| {
                    let mut function = match member {
                        NamespaceTool::Function(ft) => ft.chat_function(),
                        NamespaceTool::Custom(ct) => custom_tool_as_function(ct),
                    };
                    function.name = format!("{}.{}", namespace.name, function.name);
                    Tool {
                        tool_type: "function".to_string(),
                        function,
                    }
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect()
}

pub(crate) fn custom_tool_as_function(ct: &CustomTool) -> openai_protocol::common::Function {
    openai_protocol::common::Function {
        name: ct.name.clone(),
        description: ct.description.clone(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "The raw payload to pass to this custom tool."
                }
            },
            "required": ["input"],
            "additionalProperties": false
        })),
        strict: Some(false),
        extra: Default::default(),
    }
}

/// Keeps the raw `arguments` string if the model emitted plain text or another JSON shape.
pub(crate) fn custom_tool_input(arguments: &str) -> String {
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|v| v.get("input")?.as_str().map(str::to_owned))
        .unwrap_or_else(|| arguments.to_owned())
}

pub(crate) fn custom_tool_names(
    response_tools: Option<&[ResponseTool]>,
) -> std::collections::HashSet<String> {
    let mut names = std::collections::HashSet::new();
    let Some(tools) = response_tools else {
        return names;
    };
    for tool in tools {
        match tool {
            ResponseTool::Custom(ct) => {
                names.insert(ct.name.clone());
            }
            ResponseTool::Namespace(namespace) => {
                for member in &namespace.tools {
                    if let NamespaceTool::Custom(ct) = member {
                        names.insert(format!("{}.{}", namespace.name, ct.name));
                    }
                }
            }
            _ => {}
        }
    }
    names
}

pub(crate) fn is_custom_tool_name(response_tools: Option<&[ResponseTool]>, name: &str) -> bool {
    response_tools
        .unwrap_or_default()
        .iter()
        .any(|tool| match tool {
            ResponseTool::Custom(ct) => ct.name == name,
            ResponseTool::Namespace(namespace) => {
                name.strip_prefix(namespace.name.as_str())
                    .and_then(|rest| rest.strip_prefix('.'))
                    .is_some_and(|member| {
                        namespace.tools.iter().any(
                            |tool| matches!(tool, NamespaceTool::Custom(ct) if ct.name == member),
                        )
                    })
            }
            _ => false,
        })
}

const REASONING_BLOB_PREFIX: &str = "smg-reasoning-v1.";

/// The gateway is stateless, so the blob carries the text itself (version-tagged base64): opaque,
/// not confidential.
pub(crate) fn encode_reasoning_content(text: &str) -> String {
    format!("{REASONING_BLOB_PREFIX}{}", BASE64_STANDARD.encode(text))
}

pub(crate) fn decode_reasoning_content(blob: &str) -> Option<String> {
    let payload = blob.strip_prefix(REASONING_BLOB_PREFIX)?;
    String::from_utf8(BASE64_STANDARD.decode(payload).ok()?).ok()
}

fn is_namespaced(name: &str, namespace: &str, member: &str) -> bool {
    name.strip_prefix(namespace)
        .and_then(|rest| rest.strip_prefix('.'))
        .is_some_and(|rest| rest == member)
}

/// Literal top-level names (including dots) take precedence over namespace matches.
pub(crate) fn resolve_function_identity(
    tools: Option<&[ResponseTool]>,
    name: &str,
) -> (String, Option<String>) {
    let tools = tools.unwrap_or_default();
    if !tools.iter().any(|tool| match tool {
        ResponseTool::Function(ft) => ft.function.name == name,
        ResponseTool::Custom(ct) => ct.name == name,
        _ => false,
    }) {
        for tool in tools {
            if let ResponseTool::Namespace(namespace) = tool {
                for member in &namespace.tools {
                    let member_name = match member {
                        NamespaceTool::Function(ft) => &ft.function.name,
                        NamespaceTool::Custom(ct) => &ct.name,
                    };
                    if is_namespaced(name, &namespace.name, member_name) {
                        return (member_name.clone(), Some(namespace.name.clone()));
                    }
                }
            }
        }
    }
    (name.to_string(), None)
}

#[cfg(test)]
pub(crate) fn namespace_test_request() -> ResponsesRequest {
    serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "input": "Check the weather",
        "tools": [
            {"type": "namespace", "name": "weather", "description": "Weather tools", "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]},
            {"type": "namespace", "name": "travel", "description": "Travel tools", "tools": [
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]}
        ]
    })).unwrap()
}

/// 12 input and 7 output tokens, 3 cached and 2 reasoning; `assert_responses_api_usage` reads these
/// back.
#[cfg(test)]
pub(crate) fn responses_api_test_usage() -> Usage {
    Usage::from_counts(12, 7)
        .with_cached_tokens(3)
        .with_reasoning_tokens(2)
}

#[cfg(test)]
pub(crate) fn assert_responses_api_usage(wire: &Value) {
    let usage = wire.get("usage").expect("usage should be present");

    assert_eq!(usage.get("input_tokens"), Some(&serde_json::json!(12)));
    assert_eq!(usage.get("output_tokens"), Some(&serde_json::json!(7)));
    assert_eq!(usage.get("total_tokens"), Some(&serde_json::json!(19)));
    assert_eq!(
        usage.pointer("/input_tokens_details/cached_tokens"),
        Some(&serde_json::json!(3))
    );
    assert_eq!(
        usage.pointer("/output_tokens_details/reasoning_tokens"),
        Some(&serde_json::json!(2))
    );
    assert!(usage.get("prompt_tokens").is_none());
    assert!(usage.get("completion_tokens").is_none());
}

#[derive(Debug)]
pub(crate) struct NotStored {
    pub retryable: bool,
    pub message: String,
}

impl NotStored {
    fn new(retryable: bool, error: impl fmt::Display) -> Self {
        Self {
            retryable,
            message: format!("The response was not stored: {error}"),
        }
    }

    pub(crate) fn code(&self) -> &'static str {
        if self.retryable {
            "storage_unavailable"
        } else {
            "store_response_failed"
        }
    }

    pub(crate) fn error_object(&self) -> Value {
        json!({"code": self.code(), "message": self.message})
    }

    pub(crate) fn into_response(self) -> Response {
        if self.retryable {
            error::service_unavailable(self.code(), self.message)
        } else {
            error::internal_error(self.code(), self.message)
        }
    }
}

pub(crate) const PREVIOUS_RESPONSE_NOT_FOUND_CODE: &str = "previous_response_not_found";

/// A chain ending in a record its client asked not to store, or with no record the `tenant` may
/// see, answers `previous_response_not_found`.
pub(crate) async fn previous_response_chain(
    storage: &Arc<dyn ResponseStorage>,
    prev_id_str: &str,
    tenant: Option<&str>,
) -> Result<Vec<Arc<StoredResponse>>, Response> {
    let prev_id = ResponseId::from(prev_id_str);
    match storage.get_response_chain_for(&prev_id, tenant).await {
        Ok(chain) if !chain.responses.is_empty() => Ok(chain.responses),
        Ok(_) | Err(ResponseStorageError::ResponseNotFound(_)) => Err(error::not_found(
            PREVIOUS_RESPONSE_NOT_FOUND_CODE,
            format!("Previous response with id '{prev_id_str}' not found."),
        )),
        Err(e) => {
            error!(
                prev_id = %prev_id_str,
                error = %e,
                "Failed to load previous response chain from storage"
            );
            Err(error::storage_failure(
                "load_previous_response_chain_failed",
                format!("Failed to load previous response chain for {prev_id_str}"),
                &e,
            ))
        }
    }
}

pub(crate) fn stored_foreground(request: &ResponsesRequest) -> bool {
    request.store.unwrap_or(true) && !request.background.unwrap_or(false)
}

pub(crate) fn writes_record(request: &ResponsesRequest) -> bool {
    request.store.unwrap_or(true) || request.background.unwrap_or(false)
}

/// Answers `Err` for a foreground response the client expects stored whose record could not be
/// written; the caller fails the request with it.
pub(crate) fn persist_response_if_needed<'a>(
    conversation_storage: Arc<dyn ConversationStorage>,
    conversation_item_storage: Arc<dyn ConversationItemStorage>,
    response_storage: Arc<dyn ResponseStorage>,
    response: Cow<'a, ResponsesResponse>,
    original_request: &'a ResponsesRequest,
    tenant: Option<&'a str>,
    request_context: Option<StorageRequestContext>,
) -> impl Future<Output = Result<(), NotStored>> + 'a {
    let store = original_request.store.unwrap_or(true);
    let background = original_request.background.unwrap_or(false);
    let built = writes_record(original_request).then(|| match response {
        Cow::Borrowed(response) => (
            Cow::Borrowed(response.id.as_str()),
            stored_object(response, Vec::new()),
        ),
        Cow::Owned(mut response) => {
            let texts = take_output_texts(&mut response);
            let object = stored_object(&response, texts);
            (Cow::Owned(std::mem::take(&mut response.id)), object)
        }
    });
    async move {
        let Some((id, object)) = built else {
            return Ok(());
        };
        if !store {
            match object {
                Ok(raw) => {
                    background::finish_unstored(&response_storage, &id, raw, request_context).await;
                }
                Err(e) => {
                    warn!(response_id = %id, error = %e, "Failed to serialize the background response");
                }
            }
            return Ok(());
        }
        let mode = if background {
            "background"
        } else {
            "foreground"
        };
        let mut response_json = match object {
            Ok(json) => json,
            Err(e) => {
                warn!(response_id = %id, error = %e, "Failed to serialize the response for storage");
                Metrics::record_response_not_stored(mode, "record");
                return if background {
                    Ok(())
                } else {
                    Err(NotStored::new(false, e))
                };
            }
        };
        // A background record may be closed by a cancel while the work runs, so its terminal object
        // is stored with one conditional write; only that write is retried, never the linking.
        let every = background::STATUS_WATCH;
        let deadline = tokio::time::Instant::now() + background::terminal_write_window(every);
        let mut attempts = 0u32;
        loop {
            let persisted = if background {
                persist_conversation_items_if_open(
                    conversation_storage.clone(),
                    conversation_item_storage.clone(),
                    response_storage.clone(),
                    &response_json,
                    original_request,
                    tenant,
                    request_context.clone(),
                )
                .await
            } else {
                debug_assert!(
                    !response_json.is_null(),
                    "a foreground persist runs once; its tree is taken"
                );
                persist_conversation_items_owned(
                    conversation_storage.clone(),
                    conversation_item_storage.clone(),
                    response_storage.clone(),
                    std::mem::take(&mut response_json),
                    original_request,
                    tenant,
                    request_context.clone(),
                )
                .await
                .map(|()| true)
            };
            match persisted {
                Ok(true) => {
                    debug!("Persisted response: {id}");
                    return Ok(());
                }
                Ok(false) => {
                    debug!(
                        response_id = %id,
                        "Background response record already closed; the result is not stored"
                    );
                    return Ok(());
                }
                Err(e)
                    if background
                        && e.step == PersistStep::ResponseRecord
                        && e.retryable
                        && tokio::time::Instant::now() < deadline =>
                {
                    if attempts == 0 {
                        warn!(
                            response_id = %id,
                            error = %e,
                            "Failed to persist the background response; retrying while the store is unreachable"
                        );
                    } else {
                        debug!(response_id = %id, attempts, error = %e, "The background response persist still fails");
                    }
                    attempts += 1;
                    tokio::time::sleep(every).await;
                }
                Err(e)
                    if matches!(
                        e.step,
                        PersistStep::ConversationLookup | PersistStep::Linking
                    ) =>
                {
                    warn!(
                        response_id = %id,
                        error = %e,
                        "Response stored; its items were not linked into the conversation"
                    );
                    Metrics::record_response_not_stored(mode, "linking");
                    return Ok(());
                }
                Err(e) => {
                    warn!(response_id = %id, error = %e, "Failed to persist response; nothing of it is stored");
                    Metrics::record_response_not_stored(mode, "record");
                    return if background {
                        Ok(())
                    } else {
                        Err(not_stored(&e))
                    };
                }
            }
        }
    }
}

fn not_stored(error: &PersistError) -> NotStored {
    NotStored::new(error.retryable, error)
}

/// The `f32` as it prints (`0.7`), not widened to 64 bits (`0.699999988079071`).
pub(crate) fn exact_f32(value: f32) -> Value {
    let mut text = [0u8; 32];
    let mut rest = &mut text[..];
    let exact = match serde_json::to_writer(&mut rest, &value) {
        Ok(()) => {
            let left = rest.len();
            serde_json::from_slice(&text[..text.len() - left]).ok()
        }
        Err(_) => None,
    };
    exact.unwrap_or_else(|| Value::from(value))
}

fn stored_object(
    response: &ResponsesResponse,
    texts: Vec<(usize, usize, String)>,
) -> serde_json::Result<Value> {
    let mut json = to_value(response)?;
    exact_sampling_numbers(&mut json, response);
    restore_output_texts(&mut json, texts);
    Ok(json)
}

fn take_output_texts(response: &mut ResponsesResponse) -> Vec<(usize, usize, String)> {
    let mut texts = Vec::new();
    for (item, output) in response.output.iter_mut().enumerate() {
        match output {
            ResponseOutputItem::Message { content, .. } => {
                for (part, content) in content.iter_mut().enumerate() {
                    if let ResponseContentPart::OutputText { text, .. } = content {
                        texts.push((item, part, std::mem::take(text)));
                    }
                }
            }
            ResponseOutputItem::Reasoning { content, .. } => {
                for (part, ResponseReasoningContent::ReasoningText { text }) in
                    content.iter_mut().enumerate()
                {
                    texts.push((item, part, std::mem::take(text)));
                }
            }
            _ => {}
        }
    }
    texts
}

/// Both kinds of part always write their `text` key.
fn restore_output_texts(raw: &mut Value, texts: Vec<(usize, usize, String)>) {
    for (item, part, text) in texts {
        let slot = raw
            .get_mut("output")
            .and_then(|output| output.get_mut(item))
            .and_then(|output| output.get_mut("content"))
            .and_then(|content| content.get_mut(part))
            .and_then(|content| content.get_mut("text"));
        if let Some(slot) = slot {
            *slot = Value::String(text);
        }
    }
}

pub(crate) fn exact_sampling_numbers(raw: &mut Value, response: &ResponsesResponse) {
    for (key, value) in [
        ("temperature", response.temperature),
        ("top_p", response.top_p),
    ] {
        if let (Some(slot), Some(value)) = (raw.get_mut(key), value) {
            *slot = exact_f32(value);
        }
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/utils/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/utils/json_validation_tests.rs"]
mod json_validation_tests;
