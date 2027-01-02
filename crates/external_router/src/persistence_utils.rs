use std::{borrow::Cow, sync::Arc};

use chrono::{DateTime, Utc};
use openai_protocol::responses::{
    generate_id, MessagePhase, ResponseInput, ResponseInputOutputItem, ResponsesRequest,
    StringOrContentParts,
};
use serde_json::{json, Value};
use smg_data_connector::{
    with_request_context, AddedAtSequence, ConditionalStore, ConversationId, ConversationItem,
    ConversationItemId, ConversationItemStorage, ConversationStorage, NewConversationItem,
    RequestContext as StorageRequestContext, ResponseId, ResponseStorage, ResponseStorageError,
    StorageFailure, StoredResponse,
};
use tracing::{debug, info, warn};

use super::openai_bridge;

/// Per item type, the fields of its stored `content` that `item_to_json` returns.
pub const ITEM_TYPE_FIELDS: &[(&str, &[&str])] = &[
    (
        "mcp_call",
        &[
            "name",
            "arguments",
            "output",
            "server_label",
            "approval_request_id",
            "error",
        ],
    ),
    ("mcp_list_tools", &["tools", "server_label", "error"]),
    (
        "function_call",
        &[
            "call_id",
            "caller",
            "name",
            "namespace",
            "arguments",
            "output",
        ],
    ),
    (
        "function_call_output",
        &["call_id", "caller", "name", "namespace", "output"],
    ),
];

/// The object the Conversations API returns for a stored item: id, type, role, the content fields,
/// then status.
pub fn item_to_json(item: ConversationItem) -> Value {
    let ConversationItem {
        id,
        item_type,
        role,
        content,
        status,
        ..
    } = item;

    let fields = ITEM_TYPE_FIELDS
        .iter()
        .find(|(t, _)| *t == item_type)
        .map(|(_, fields)| *fields);
    let is_message = item_type == "message";

    let mut obj = serde_json::Map::new();
    obj.insert("id".to_string(), Value::String(id.0));
    obj.insert("type".to_string(), Value::String(item_type));

    if let Some(role) = role {
        obj.insert("role".to_string(), Value::String(role));
    }

    if let Some(fields) = fields {
        if let Value::Object(mut content_obj) = content {
            for field in fields {
                if let Some(value) = content_obj.remove(*field) {
                    obj.insert((*field).to_string(), value);
                }
            }
        }
    } else if is_message {
        let (content_value, phase) = split_stored_message_content(content);
        obj.insert("content".to_string(), content_value);
        if let Some(phase) = phase {
            if let Ok(phase_value) = serde_json::to_value(phase) {
                obj.insert("phase".to_string(), phase_value);
            }
        }
    } else if let Value::Object(content_obj) = content {
        // Stored whole by `item_to_new_conversation_item`: hoist its fields back, or a replayed
        // item loses `revised_prompt`, `status`, etc. on the wire.
        for (k, v) in content_obj {
            if matches!(k.as_str(), "id" | "type" | "role" | "status") {
                continue;
            }
            obj.insert(k, v);
        }
    } else {
        obj.insert("content".to_string(), content);
    }

    if let Some(status) = status {
        obj.insert("status".to_string(), Value::String(status));
    }

    Value::Object(obj)
}

/// Split stored message content `{content, phase}` into `(content parts, phase)`; any other value
/// comes back whole with no phase.
pub fn split_stored_message_content(raw: Value) -> (Value, Option<MessagePhase>) {
    if let Value::Object(mut map) = raw {
        // Only an object with a `content` key is the wrapped shape; any other object (malformed or
        // a future extension) is returned unchanged so the caller's error path surfaces it.
        if map.contains_key("content") {
            let content = map.remove("content").unwrap_or(Value::Array(Vec::new()));
            let phase = map
                .get("phase")
                .cloned()
                .and_then(|v| serde_json::from_value::<MessagePhase>(v).ok());
            return (content, phase);
        }
        return (Value::Object(map), None);
    }
    (raw, None)
}

async fn create_checked_item(
    item_storage: &Arc<dyn ConversationItemStorage>,
    mut new_item: NewConversationItem,
    tenant: Option<&str>,
    check_tenant: bool,
) -> Result<ConversationItem, String> {
    if new_item.status.is_none() {
        new_item.status = Some("completed".to_string());
    }

    let created = item_storage
        .create_item(new_item)
        .await
        .map_err(|e| format!("Failed to create item: {e}"))?;

    // The item under an echoed id may be another tenant's: linked here, it would be read
    // through this conversation. Tenant scope decides before the link, as for a referenced id.
    if check_tenant && !created.is_visible_to(tenant) {
        return Err(format!(
            "Failed to link item {}: the item under this id is held by another tenant",
            created.id.0
        ));
    }

    Ok(created)
}

/// An id the store already holds yields the stored item, linked only when the caller's tenant may
/// read it; `added_at` stamps from one [`AddedAtSequence`] keep link order.
pub async fn create_and_link_item(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conv_id_opt: Option<&ConversationId>,
    new_item: NewConversationItem,
    added_at: DateTime<Utc>,
) -> Result<(), String> {
    let tenant = conv_id_opt
        .is_some()
        .then(|| new_item.tenant.clone())
        .flatten();
    let created = create_checked_item(
        item_storage,
        new_item,
        tenant.as_deref(),
        conv_id_opt.is_some(),
    )
    .await?;

    if let Some(conv_id) = conv_id_opt {
        item_storage
            .link_item(conv_id, &created.id, added_at)
            .await
            .map_err(|e| format!("Failed to link item: {e}"))?;

        debug!(
            conversation_id = %conv_id.0,
            item_id = %created.id.0,
            item_type = %created.item_type,
            "Persisted conversation item and link"
        );
    } else {
        debug!(
            item_id = %created.id.0,
            item_type = %created.item_type,
            "Persisted conversation item (no conversation link)"
        );
    }

    Ok(())
}

fn get_string(json: &Value, key: &str) -> Option<String> {
    json.get(key).and_then(|v| v.as_str()).map(String::from)
}

/// The [`StoredResponse`] for a response's JSON, with gaps such as the model filled from the
/// original request.
pub fn build_stored_response(
    response_json: Value,
    original_body: &ResponsesRequest,
) -> StoredResponse {
    let mut stored = StoredResponse::new(None);

    stored.input = Value::Array(vec![]);

    stored.model =
        get_string(&response_json, "model").or_else(|| Some(original_body.model.clone()));

    stored.safety_identifier.clone_from(&original_body.user);
    stored.conversation_id = original_body
        .conversation
        .as_ref()
        .map(|c| c.as_id().to_string());

    stored.previous_response_id = get_string(&response_json, "previous_response_id")
        .map(|s| ResponseId::from(s.as_str()))
        .or_else(|| {
            original_body
                .previous_response_id
                .as_deref()
                .map(ResponseId::from)
        });

    if let Some(id_str) = get_string(&response_json, "id") {
        stored.id = ResponseId::from(id_str.as_str());
    }

    stored.raw_response = response_json;
    stored
}

/// Normalize `input` into item JSON values; each item gets an id (generated if missing).
pub fn extract_input_items(input: &ResponseInput) -> Result<Vec<Value>, String> {
    let items = match input {
        ResponseInput::Text(text) => {
            vec![json!({
                "id": generate_id("msg"),
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
                "status": "completed"
            })]
        }
        ResponseInput::Items(items) => {
            items
                .iter()
                .map(|item| {
                    match item {
                        ResponseInputOutputItem::SimpleInputMessage {
                            content,
                            role,
                            phase,
                            ..
                        } => {
                            let content_json = match content {
                                StringOrContentParts::String(s) => {
                                    json!([{"type": "input_text", "text": s}])
                                }
                                StringOrContentParts::Array(parts) => {
                                    serde_json::to_value(parts)
                                        .map_err(|e| format!("Failed to serialize content: {e}"))?
                                }
                            };

                            let mut msg = json!({
                                "id": generate_id("msg"),
                                "type": "message",
                                "role": role,
                                "content": content_json,
                                "status": "completed"
                            });
                            if let Some(phase) = phase {
                                if let (Some(obj), Ok(phase_val)) =
                                    (msg.as_object_mut(), serde_json::to_value(phase))
                                {
                                    obj.insert("phase".to_string(), phase_val);
                                }
                            }
                            Ok(msg)
                        }
                        _ => {
                            let mut value = serde_json::to_value(item)
                                .map_err(|e| format!("Failed to serialize item: {e}"))?;

                            if let Some(obj) = value.as_object_mut() {
                                if !obj.contains_key("id")
                                    || obj
                                        .get("id")
                                        .and_then(|v| v.as_str())
                                        .map(|s| s.is_empty())
                                        .unwrap_or(true)
                                {
                                    let item_type =
                                        obj.get("type").and_then(|v| v.as_str()).unwrap_or("item");
                                    let prefix = match item_type {
                                        "function_call" | "function_call_output" => "fc",
                                        "message" => "msg",
                                        _ => "item",
                                    };
                                    obj.insert("id".to_string(), json!(generate_id(prefix)));
                                }
                            }

                            // Strip `image_generation_call.result` base64 from replayed items
                            // before persistence (a no-op for other item types).
                            openai_bridge::compact_image_generation_outputs_json(
                                std::slice::from_mut(&mut value),
                            );

                            Ok(value)
                        }
                    }
                })
                .collect::<Result<Vec<_>, String>>()?
        }
    };

    Ok(items)
}

fn item_to_new_conversation_item(
    item_value: Value,
    response_id: Option<String>,
    _is_input: bool,
    tenant: Option<&str>,
) -> NewConversationItem {
    let item_type = item_value
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("message")
        .to_string();
    let id = item_value
        .get("id")
        .and_then(|v| v.as_str())
        .map(ConversationItemId::from);
    let role = item_value
        .get("role")
        .and_then(|v| v.as_str())
        .map(String::from);
    let status = item_value
        .get("status")
        .and_then(|v| v.as_str())
        .map(String::from);

    // Non-message items carry their fields at the top level, so reading `content` would collapse
    // replayed items to `[]`.
    let store_whole_item = item_type != "message";

    let content = if store_whole_item {
        item_value
    } else {
        let (content, phase) = match item_value {
            Value::Object(mut fields) => (fields.remove("content"), fields.remove("phase")),
            _ => (None, None),
        };
        let content = content.unwrap_or_else(|| json!([]));
        match phase {
            Some(phase) if !phase.is_null() => {
                let mut wrapped = serde_json::Map::new();
                wrapped.insert("content".to_string(), content);
                wrapped.insert("phase".to_string(), phase);
                Value::Object(wrapped)
            }
            _ => content,
        }
    };

    NewConversationItem {
        id,
        response_id,
        item_type,
        role,
        content,
        status,
        tenant: tenant.map(str::to_string),
    }
}

async fn link_items_to_conversation(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conv_id: &ConversationId,
    input_items: Vec<Value>,
    output_items: Vec<Value>,
    response_id: &str,
    tenant: Option<&str>,
) -> Result<(), String> {
    let total = input_items.len() + output_items.len();
    if total == 0 {
        return Ok(());
    }

    let response_id_opt = Some(response_id.to_string());
    let mut links = Vec::with_capacity(total);

    for (is_input, item) in input_items
        .into_iter()
        .map(|item| (true, item))
        .chain(output_items.into_iter().map(|item| (false, item)))
    {
        let new_item =
            item_to_new_conversation_item(item, response_id_opt.clone(), is_input, tenant);
        let created = create_checked_item(item_storage, new_item, tenant, true).await?;
        links.push((created.id, DateTime::<Utc>::MIN_UTC));
    }

    let mut stamps = AddedAtSequence::new();
    for (_, added_at) in &mut links {
        *added_at = stamps.next_added_at();
    }

    item_storage
        .link_items(conv_id, &links)
        .await
        .map_err(|e| format!("Failed to link items: {e}"))?;

    Ok(())
}

/// Persist the response record, which holds all the turn's items, and link the items to the
/// request's conversation if it names one that exists and is visible to `tenant`.
pub async fn persist_conversation_items(
    conversation_storage: Arc<dyn ConversationStorage>,
    item_storage: Arc<dyn ConversationItemStorage>,
    response_storage: Arc<dyn ResponseStorage>,
    response_json: &Value,
    original_body: &ResponsesRequest,
    tenant: Option<&str>,
    request_context: Option<StorageRequestContext>,
) -> Result<(), PersistError> {
    let inner = persist_conversation_items_inner(
        conversation_storage,
        item_storage,
        response_storage,
        Cow::Borrowed(response_json),
        original_body,
        tenant,
        false,
    );
    match request_context {
        Some(ctx) => with_request_context(ctx, inner).await,
        None => inner.await,
    }
    .map(|_| ())
}

/// [`persist_conversation_items`] taking the response JSON by value, so it is not copied.
pub async fn persist_conversation_items_owned(
    conversation_storage: Arc<dyn ConversationStorage>,
    item_storage: Arc<dyn ConversationItemStorage>,
    response_storage: Arc<dyn ResponseStorage>,
    response_json: Value,
    original_body: &ResponsesRequest,
    tenant: Option<&str>,
    request_context: Option<StorageRequestContext>,
) -> Result<(), PersistError> {
    let inner = persist_conversation_items_inner(
        conversation_storage,
        item_storage,
        response_storage,
        Cow::Owned(response_json),
        original_body,
        tenant,
        false,
    );
    match request_context {
        Some(ctx) => with_request_context(ctx, inner).await,
        None => inner.await,
    }
    .map(|_| ())
}

/// `Ok(true)` when stored, or when the record already held this persist's object (an earlier write
/// whose answer was lost); the items are linked then.
pub async fn persist_conversation_items_if_open(
    conversation_storage: Arc<dyn ConversationStorage>,
    item_storage: Arc<dyn ConversationItemStorage>,
    response_storage: Arc<dyn ResponseStorage>,
    response_json: &Value,
    original_body: &ResponsesRequest,
    tenant: Option<&str>,
    request_context: Option<StorageRequestContext>,
) -> Result<bool, PersistError> {
    let inner = persist_conversation_items_inner(
        conversation_storage,
        item_storage,
        response_storage,
        Cow::Borrowed(response_json),
        original_body,
        tenant,
        true,
    );
    match request_context {
        Some(ctx) => with_request_context(ctx, inner).await,
        None => inner.await,
    }
}

/// Only a `ConversationLookup` or `Linking` failure leaves the record stored; retrying the whole
/// persist then stores it again and may link the items twice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersistStep {
    Input,
    /// The response record itself; nothing is stored when it fails.
    ResponseRecord,
    ConversationLookup,
    Linking,
}

/// Retryable only when the record write failed because the store is unavailable (`is_unavailable`);
/// refusals and unstorable records are not retried.
#[derive(Debug, Clone)]
pub struct PersistError {
    pub step: PersistStep,
    pub retryable: bool,
    pub message: String,
}

impl PersistError {
    fn new(step: PersistStep, retryable: bool, message: impl Into<String>) -> Self {
        Self {
            step,
            retryable,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for PersistError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PersistError {}

/// The run also writes its own `failed` object through the persist, so status alone does not tell a
/// write of this run from a close elsewhere; the output items do.
pub fn is_result_status(status: &str) -> bool {
    matches!(status, "completed" | "incomplete")
}

fn output_item_ids(output: &[Value]) -> Vec<String> {
    output
        .iter()
        .filter_map(|item| item.get("id").and_then(Value::as_str))
        .map(str::to_string)
        .collect()
}

/// Same status and output ids mean this run's own earlier write; without output items only a result
/// status counts, since a bare `failed` may be a failure written elsewhere.
fn holds_this_write(current: &Value, status: Option<&str>, output_ids: &[String]) -> bool {
    let Some(status) = status else {
        return false;
    };
    if current["status"].as_str() != Some(status) {
        return false;
    }
    let current_ids = current["output"]
        .as_array()
        .map(|items| output_item_ids(items))
        .unwrap_or_default();
    current_ids == output_ids && (!output_ids.is_empty() || is_result_status(status))
}

async fn persist_conversation_items_inner(
    conversation_storage: Arc<dyn ConversationStorage>,
    item_storage: Arc<dyn ConversationItemStorage>,
    response_storage: Arc<dyn ResponseStorage>,
    response_json: Cow<'_, Value>,
    original_body: &ResponsesRequest,
    tenant: Option<&str>,
    if_open: bool,
) -> Result<bool, PersistError> {
    if !original_body.store.unwrap_or(true) {
        return Ok(false);
    }

    // Own the tree, then strip multi-MB base64 from `image_generation_call` items before storage:
    // replay references images by `id`, so storing the bytes per turn would balloon the chain.
    let mut response_json = response_json.into_owned();
    if let Some(outputs) = response_json
        .get_mut("output")
        .and_then(|v| v.as_array_mut())
    {
        openai_bridge::compact_image_generation_outputs_json(outputs);
        outputs.shrink_to_fit();
    }
    if let Some(tools) = response_json
        .get_mut("tools")
        .and_then(|v| v.as_array_mut())
    {
        tools.shrink_to_fit();
    }

    // Read the id and the (already-compacted) output array in place before `build_stored_response`
    // moves `response_json` into `raw_response`.
    let response_id_str = response_json
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| PersistError::new(PersistStep::Input, false, "Response missing id field"))?
        .to_string();
    let response_id = ResponseId::from(response_id_str.as_str());

    let input_items = extract_input_items(&original_body.input)
        .map_err(|e| PersistError::new(PersistStep::Input, false, e))?;

    let output_items = response_json
        .get("output")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            PersistError::new(PersistStep::Input, false, "No output array in response")
        })?;
    let written_status = response_json
        .get("status")
        .and_then(Value::as_str)
        .map(str::to_string);
    let written_output_ids = output_item_ids(output_items);
    let (input_count, output_count) = (input_items.len(), output_items.len());
    let to_link = original_body
        .conversation
        .is_some()
        .then(|| (input_items.clone(), output_items.clone()));

    let mut stored_response = build_stored_response(response_json, original_body);
    stored_response.id = response_id.clone();
    stored_response.input = Value::Array(input_items);
    stored_response.tenant = tenant.map(str::to_string);

    let store_error = |e: ResponseStorageError| {
        PersistError::new(
            PersistStep::ResponseRecord,
            e.is_unavailable(),
            format!("Failed to store response: {e}"),
        )
    };
    if if_open {
        match response_storage
            .store_response_if_open(stored_response)
            .await
            .map_err(store_error)?
        {
            ConditionalStore::Stored => {}
            ConditionalStore::Closed(current) => {
                let closed_with = current.raw_response["status"].as_str().unwrap_or("");
                if holds_this_write(
                    &current.raw_response,
                    written_status.as_deref(),
                    &written_output_ids,
                ) {
                    debug!(
                        response_id = %response_id.0,
                        status = closed_with,
                        "Response record already holds this result; linking its items"
                    );
                } else {
                    debug!(
                        response_id = %response_id.0,
                        status = closed_with,
                        "Response record already closed; its late result is not stored"
                    );
                    return Ok(false);
                }
            }
            ConditionalStore::Missing => {
                debug!(
                    response_id = %response_id.0,
                    "Response record gone; its late result is not stored"
                );
                return Ok(false);
            }
        }
    } else {
        response_storage
            .store_response(stored_response)
            .await
            .map_err(store_error)?;
    }

    let conv_id_opt = if let Some(conv_ref) = &original_body.conversation {
        let conv_id = ConversationId::from(conv_ref.as_id());
        match conversation_storage.get_conversation(&conv_id).await {
            Ok(Some(conversation)) if conversation.is_visible_to(tenant) => Some(conv_id),
            Ok(Some(_)) => {
                warn!(conversation_id = %conv_id.0, "Conversation belongs to another tenant, skipping item linking");
                None
            }
            Ok(None) => {
                warn!(conversation_id = %conv_id.0, "Conversation not found, skipping item linking");
                None
            }
            Err(e) => {
                return Err(PersistError::new(
                    PersistStep::ConversationLookup,
                    false,
                    format!("Failed to get conversation: {e}"),
                ))
            }
        }
    } else {
        None
    };

    if let (Some(conv_id), Some((input_items, output_items))) = (conv_id_opt, to_link) {
        link_items_to_conversation(
            &item_storage,
            &conv_id,
            input_items,
            output_items,
            &response_id_str,
            tenant,
        )
        .await
        .map_err(|e| PersistError::new(PersistStep::Linking, false, e))?;
        info!(
            conversation_id = %conv_id.0,
            response_id = %response_id.0,
            input_count = input_count,
            output_count = output_count,
            "Persisted response and linked items to conversation"
        );
    } else {
        info!(
            response_id = %response_id.0,
            input_count = input_count,
            output_count = output_count,
            "Persisted response without conversation linking"
        );
    }

    Ok(true)
}

#[cfg(test)]
#[path = "../tests/unit/persistence_utils/tests.rs"]
mod tests;
