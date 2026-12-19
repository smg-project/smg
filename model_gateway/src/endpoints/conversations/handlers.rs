//! Conversation CRUD handlers for the /v1/conversations API - shared across routers

use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
    sync::Arc,
};

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::{
    common::json_type_name,
    responses::{
        validate_input_message_role, validate_metadata_pair_count, validate_metadata_pairs,
        ResponseContentPart,
    },
};
use serde_json::{json, Value};
use smg_data_connector::{
    AddedAtSequence, Conversation, ConversationId, ConversationItem, ConversationItemId,
    ConversationItemStorage, ConversationStorage, ListParams, NewConversation, NewConversationItem,
    SortOrder, StorageFailure,
};
use tracing::{info, warn};

use crate::routers::{
    common::{openai_bridge, persistence_utils::item_to_json},
    error as route_error,
};

const MAX_ITEMS_PER_REQUEST: usize = 20;
/// Rows of a list page when the request names no `limit`; also the fewest a further store
/// read of one list asks for.
const DEFAULT_LIST_LIMIT: usize = 100;
/// The most rows a list page holds (the public API's top `limit`); a larger `limit` reads
/// this many, and `has_more` and `last_id` page on as from any full page.
const MAX_LIST_LIMIT: usize = 100;
/// The longest client-supplied item id, in bytes: the SQL stores' id columns are 64 wide.
/// Checked before any store is asked, so every backend refuses alike.
pub const MAX_ITEM_ID_LENGTH: usize = 64;
/// The `status` values a message item may carry; other item types keep the status sent.
const MESSAGE_STATUSES: [&str; 3] = ["in_progress", "completed", "incomplete"];

const SUPPORTED_ITEM_TYPES: &[&str] = &[
    "message",
    "reasoning",
    "mcp_list_tools",
    "mcp_call",
    "item_reference",
    "function_call",
    "function_call_output",
    "file_search_call",
    "computer_call",
    "computer_call_output",
    "web_search_call",
    "image_generation_call",
    "code_interpreter_call",
    "local_shell_call",
    "local_shell_call_output",
    "mcp_approval_request",
    "mcp_approval_response",
    "custom_tool_call",
    "custom_tool_call_output",
];

const IMPLEMENTED_ITEM_TYPES: &[&str] = &[
    "message",
    "reasoning",
    "mcp_list_tools",
    "mcp_call",
    "item_reference",
];

// Errors use the gateway's envelope (`{"error": {"message", "type", "param", "code"}}`):
// an SDK decodes `error` as an object.

fn bad_request(message: impl Into<String>) -> Response {
    route_error::bad_request("invalid_request", message)
}

fn not_found(message: impl Into<String>) -> Response {
    route_error::not_found("not_found", message)
}

/// A failed store call: `503 storage_unavailable` when the store did not answer within its
/// bound, else `500 internal_error`; `context` opens the message.
fn store_error(context: &str, error: &(impl StorageFailure + Display)) -> Response {
    route_error::storage_failure("internal_error", context, error)
}

fn bad_request_structured(error_obj: Value) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": error_obj}))).into_response()
}

/// Refusal of an item the conversation already has, as an `item_reference` or under its own id.
fn item_already_in_conversation() -> Response {
    bad_request_structured(json!({
        "message": "Item already in conversation",
        "type": "invalid_request_error",
        "param": "items",
        "code": "item_already_in_conversation"
    }))
}

/// Refusal of an item id over `MAX_ITEM_ID_LENGTH`.
fn item_id_above_max_length(id: &str) -> Response {
    bad_request_structured(json!({
        "message": format!(
            "Item id must be at most {MAX_ITEM_ID_LENGTH} bytes long, got {}",
            id.len()
        ),
        "type": "invalid_request_error",
        "param": "items[].id",
        "code": "string_above_max_length"
    }))
}

/// A refusal with `code` and `message` as a protocols-crate validator gives them; `param` is
/// `None` for the body as a whole.
fn refused(param: Option<&str>, code: &str, message: &str) -> Response {
    bad_request_structured(json!({
        "message": message,
        "type": "invalid_request_error",
        "param": param,
        "code": code
    }))
}

/// Refusal of `metadata` outside the public API's bounds, worded as `validate_metadata_pairs`.
fn metadata_refused(code: &str, message: Option<&str>) -> Response {
    refused(Some("metadata"), code, message.unwrap_or_default())
}

/// Refuses a body that is not a JSON object as the typed extractors do (`invalid_type`).
fn object_body(body: &Value) -> Result<(), Response> {
    if body.is_object() {
        return Ok(());
    }
    Err(refused(
        None,
        "invalid_type",
        &format!(
            "Invalid type for the request body: expected an object, but got {} instead.",
            json_type_name(body)
        ),
    ))
}

/// The conversation under `conv_id` if `tenant` may see it. Another tenant's conversation
/// answers as an unknown id, so an id reveals nothing about it.
async fn ensure_conversation_exists(
    storage: &Arc<dyn ConversationStorage>,
    conv_id: &ConversationId,
    tenant: Option<&str>,
) -> Result<Conversation, Response> {
    match storage.get_conversation(conv_id).await {
        Ok(Some(conv)) if conv.is_visible_to(tenant) => Ok(conv),
        Ok(_) => Err(not_found("Conversation not found")),
        Err(e) => Err(store_error("Failed to get conversation", &e)),
    }
}

/// The `metadata` of a create body: `None` when absent, else the object if it holds the
/// public API's bounds (`validate_metadata_pairs`: 16 pairs, 64-character keys, 512-character
/// string values, strings only). A crossed bound or a non-object is refused.
fn validate_metadata(value: &Value) -> Result<Option<serde_json::Map<String, Value>>, Response> {
    match value.get("metadata") {
        Some(Value::Object(map)) => {
            validate_metadata_pairs(map.iter())
                .map_err(|error| metadata_refused(&error.code, error.message.as_deref()))?;
            Ok(Some(map.clone()))
        }
        Some(other) => Err(metadata_not_an_object(other)),
        None => Ok(None),
    }
}

/// `current` with the update body's `metadata` patch applied (a null value removes its key).
/// Key and value rules apply to the patch's own pairs, so a pair stored before those rules
/// does not block an unrelated patch; the 16-pair bound applies to the merged result.
/// A patch that crosses either changes nothing.
fn apply_metadata_patches(
    current: Option<serde_json::Map<String, Value>>,
    body: &Value,
) -> Result<Option<serde_json::Map<String, Value>>, Response> {
    let patch_map = match body.get("metadata") {
        Some(Value::Object(map)) => map,
        Some(other) => return Err(metadata_not_an_object(other)),
        None => return Ok(current),
    };

    // A null removes its key, so it is not checked as a value.
    let patched: Vec<(&String, &Value)> = patch_map
        .iter()
        .filter(|(_, value)| !value.is_null())
        .collect();
    validate_metadata_pairs(patched.iter().copied())
        .map_err(|error| metadata_refused(&error.code, error.message.as_deref()))?;
    let mut result = current.unwrap_or_default();
    for (k, v) in patch_map {
        if v.is_null() {
            result.remove(k);
        } else {
            result.insert(k.clone(), v.clone());
        }
    }
    validate_metadata_pair_count(result.len())
        .map_err(|error| metadata_refused(&error.code, error.message.as_deref()))?;

    Ok(if result.is_empty() {
        None
    } else {
        Some(result)
    })
}

/// The refusal of a `metadata` field that is not an object.
fn metadata_not_an_object(value: &Value) -> Response {
    metadata_refused(
        "invalid_type",
        Some(&format!(
            "Invalid type for 'metadata': expected an object, but got {} instead.",
            json_type_name(value)
        )),
    )
}

/// `POST /v1/conversations`, scoped to the caller's `tenant`. Any `items` go through the
/// add-items path (`prepare_items`, `store_items`: same bounds, refusals and `warnings`).
/// The whole batch is checked before the conversation exists, so a refusal creates nothing.
/// A store fault during the writes, a reference the writes evicted from a bounded store, or
/// an id another caller's write took since the prepare deletes the new conversation; the
/// records the batch wrote stay in the item store, unlinked.
pub async fn create_conversation(
    storage: &Arc<dyn ConversationStorage>,
    item_storage: &Arc<dyn ConversationItemStorage>,
    tenant: Option<&str>,
    body: Value,
) -> Response {
    if let Err(response) = object_body(&body) {
        return response;
    }
    let metadata = match validate_metadata(&body) {
        Ok(m) => m,
        Err(response) => return response,
    };
    let items = match items_of(&body, false) {
        Ok(items) => items,
        Err(response) => return response,
    };
    let prepared = match prepare_items(item_storage, None, items, tenant).await {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    let new_conv = NewConversation {
        id: None,
        metadata,
        tenant: tenant.map(str::to_string),
    };

    let conversation = match storage.create_conversation(new_conv).await {
        Ok(conversation) => conversation,
        Err(e) => return store_error("Failed to create conversation", &e),
    };
    info!(conversation_id = %conversation.id.0, "Created conversation");
    let mut answer = conversation_to_json(&conversation);
    if !prepared.is_empty() {
        match store_items(item_storage, &conversation.id, prepared, tenant).await {
            Ok((_, warnings)) => {
                if !warnings.is_empty() {
                    if let Some(obj) = answer.as_object_mut() {
                        obj.insert("warnings".to_string(), json!(warnings));
                    }
                }
            }
            Err(response) => {
                // Only write-time failures reach here; the prepare step found every other refusal.
                if let Err(e) = storage.delete_conversation(&conversation.id).await {
                    warn!(
                        conversation_id = %conversation.id.0,
                        error = %e,
                        "A conversation whose items were refused could not be deleted"
                    );
                }
                return response;
            }
        }
    }
    (StatusCode::OK, Json(answer)).into_response()
}

pub async fn get_conversation(
    storage: &Arc<dyn ConversationStorage>,
    tenant: Option<&str>,
    conv_id: &str,
) -> Response {
    let conversation_id = ConversationId::from(conv_id);

    match ensure_conversation_exists(storage, &conversation_id, tenant).await {
        Ok(conversation) => {
            (StatusCode::OK, Json(conversation_to_json(&conversation))).into_response()
        }
        Err(response) => response,
    }
}

pub async fn update_conversation(
    storage: &Arc<dyn ConversationStorage>,
    tenant: Option<&str>,
    conv_id: &str,
    body: Value,
) -> Response {
    if let Err(response) = object_body(&body) {
        return response;
    }
    let conversation_id = ConversationId::from(conv_id);

    let current = match ensure_conversation_exists(storage, &conversation_id, tenant).await {
        Ok(c) => c,
        Err(response) => return response,
    };

    let final_metadata = match apply_metadata_patches(current.metadata.clone(), &body) {
        Ok(m) => m,
        Err(response) => return response,
    };

    match storage
        .update_conversation(&conversation_id, final_metadata)
        .await
    {
        Ok(Some(conversation)) => {
            info!(conversation_id = %conversation_id.0, "Updated conversation");
            (StatusCode::OK, Json(conversation_to_json(&conversation))).into_response()
        }
        Ok(None) => not_found("Conversation not found"),
        Err(e) => store_error("Failed to update conversation", &e),
    }
}

pub async fn delete_conversation(
    storage: &Arc<dyn ConversationStorage>,
    tenant: Option<&str>,
    conv_id: &str,
) -> Response {
    let conversation_id = ConversationId::from(conv_id);

    if let Err(response) = ensure_conversation_exists(storage, &conversation_id, tenant).await {
        return response;
    }

    match storage.delete_conversation(&conversation_id).await {
        Ok(true) => {
            info!(conversation_id = %conversation_id.0, "Deleted conversation");
            (
                StatusCode::OK,
                Json(json!({
                    "id": conversation_id.0,
                    "object": "conversation.deleted",
                    "deleted": true
                })),
            )
                .into_response()
        }
        Ok(false) => not_found("Conversation not found"),
        Err(e) => store_error("Failed to delete conversation", &e),
    }
}

pub async fn list_conversation_items(
    conversation_storage: &Arc<dyn ConversationStorage>,
    item_storage: &Arc<dyn ConversationItemStorage>,
    tenant: Option<&str>,
    conv_id: &str,
    limit: Option<usize>,
    order: Option<&str>,
    after: Option<&str>,
) -> Response {
    let conversation_id = ConversationId::from(conv_id);

    if let Err(response) =
        ensure_conversation_exists(conversation_storage, &conversation_id, tenant).await
    {
        return response;
    }

    let limit = limit.map_or(DEFAULT_LIST_LIMIT, |limit| limit.min(MAX_LIST_LIMIT));
    let order = match order {
        Some("asc") => SortOrder::Asc,
        _ => SortOrder::Desc,
    };

    // Rows the caller may not read are read past, a further store page at a time, so the
    // paging fields describe `data`. The walk reads no further page of a list that ended.
    let mut after = after.map(String::from);
    let mut visible = Vec::new();
    let mut read = limit;
    let listed = loop {
        let params = ListParams {
            limit: read,
            order,
            after: after.take(),
        };
        let (page, ended) = match item_storage.list_page(&conversation_id, params).await {
            Ok(page) => page,
            Err(e) => break Err(e),
        };
        let last_page = page.len() < read;
        after = page.last().map(|item| item.id.0.clone());
        visible.extend(page.into_iter().filter(|item| item.is_visible_to(tenant)));
        if last_page || ended || visible.len() >= limit {
            // Nothing follows if the list ended behind this read and the page holds every
            // row the caller may read.
            let ended = ended && visible.len() <= limit;
            visible.truncate(limit);
            break Ok((visible, ended));
        }
        // At least a default page, so a small `limit` does not cost one store read per row.
        read = limit.max(DEFAULT_LIST_LIMIT);
    };

    match listed {
        Ok((items, ended)) => {
            // A full page has more unless the store said its list ended there.
            let has_more = items.len() == limit && !ended;
            let first_id = items.first().map(|item| item.id.0.clone());
            let last_id = items.last().map(|item| item.id.0.clone());
            // The same object the single-item GET answers.
            let item_values: Vec<Value> = items.into_iter().map(item_to_json).collect();

            (
                StatusCode::OK,
                Json(json!({
                    "object": "list",
                    "data": item_values,
                    "has_more": has_more,
                    "first_id": first_id,
                    "last_id": last_id,
                })),
            )
                .into_response()
        }
        Err(e) => store_error("Failed to list items", &e),
    }
}

pub async fn create_conversation_items(
    conversation_storage: &Arc<dyn ConversationStorage>,
    item_storage: &Arc<dyn ConversationItemStorage>,
    tenant: Option<&str>,
    conv_id: &str,
    body: Value,
) -> Response {
    if let Err(response) = object_body(&body) {
        return response;
    }
    let conversation_id = ConversationId::from(conv_id);

    if let Err(response) =
        ensure_conversation_exists(conversation_storage, &conversation_id, tenant).await
    {
        return response;
    }

    let items = match items_of(&body, true) {
        Ok(items) => items,
        Err(response) => return response,
    };
    let prepared = match prepare_items(item_storage, Some(&conversation_id), items, tenant).await {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };
    let (created_items, warnings) =
        match store_items(item_storage, &conversation_id, prepared, tenant).await {
            Ok(stored) => stored,
            Err(response) => return response,
        };

    let mut response = json!({
        "object": "list",
        "data": created_items,
        "first_id": created_items.first().and_then(|v| v.get("id")),
        "last_id": created_items.last().and_then(|v| v.get("id")),
        "has_more": false
    });

    if !warnings.is_empty() {
        if let Some(obj) = response.as_object_mut() {
            obj.insert("warnings".to_string(), json!(warnings));
        }
    }

    (StatusCode::OK, Json(response)).into_response()
}

/// The `items` array of a request body, checked against the per-request and id-length
/// bounds before any store is asked. An absent or null field is refused when `required`
/// (add-items) and an empty batch otherwise (create).
fn items_of(body: &Value, required: bool) -> Result<&[Value], Response> {
    let items_array: &[Value] = match body.get("items") {
        Some(Value::Array(items)) => items,
        None | Some(Value::Null) if !required => &[],
        _ => return Err(bad_request("Missing or invalid 'items' field")),
    };

    if items_array.len() > MAX_ITEMS_PER_REQUEST {
        return Err(bad_request(format!(
            "Cannot add more than {MAX_ITEMS_PER_REQUEST} items at a time"
        )));
    }

    // Whole batch first, so a later item's over-long id leaves no earlier item behind.
    if let Some(id_str) = items_array
        .iter()
        .filter_map(|item| item.get("id").and_then(Value::as_str))
        .find(|id| id.len() > MAX_ITEM_ID_LENGTH)
    {
        return Err(item_id_above_max_length(id_str));
    }
    Ok(items_array)
}

/// A parsed item and the warning of an accepted-but-unimplemented type, if any.
type OwnContent = (NewConversationItem, Option<String>);

/// One batch item after the stores were asked and before any write: an existing item taken
/// as it is, a new item to write, or a repeat of an earlier item of the same batch.
enum PreparedItem {
    /// An `item_reference`: the stored item it names.
    Existing(ConversationItem),
    /// An item under its client-supplied id: the stored item, and the request's own content
    /// to write if the batch's writes evict it (`None` for a bare id the parser rejects).
    Adopted(ConversationItem, Option<Box<OwnContent>>),
    New(NewConversationItem, Option<String>),
    SameAs(usize),
}

/// An adopted item awaiting the re-check after the batch's writes.
struct Adoption {
    id: ConversationItemId,
    own: Option<Box<OwnContent>>,
}

/// Checks the whole batch against the stores, in order, before any write: every refusal
/// known before the writes is found here, so a batch refused here stores nothing on either
/// route. `conversation_id` is `None` on the create route, where nothing can be linked yet.
async fn prepare_items(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conversation_id: Option<&ConversationId>,
    items: &[Value],
    tenant: Option<&str>,
) -> Result<Vec<PreparedItem>, Response> {
    let mut prepared = Vec::with_capacity(items.len());
    // Ids of new items this batch brings: a later item naming one is a repeat, not a lookup
    // the store cannot answer before the write.
    let mut batch_ids: HashMap<&str, usize> = HashMap::new();
    for item_val in items {
        let item_type = item_val
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        let id = item_val.get("id").and_then(Value::as_str);
        if let Some(index) = id.and_then(|id| batch_ids.get(id)) {
            prepared.push(PreparedItem::SameAs(*index));
            continue;
        }
        let item = if item_type == "item_reference" {
            prepare_item_reference(item_storage, conversation_id, id, tenant).await?
        } else if let Some(id_str) = id {
            prepare_item_with_id(item_storage, conversation_id, item_val, id_str, tenant).await?
        } else {
            let (new_item, warning) = parse_item_from_value(item_val, tenant)?;
            PreparedItem::New(new_item, warning)
        };
        if let (Some(id_str), PreparedItem::New(..)) = (id, &item) {
            batch_ids.insert(id_str, prepared.len());
        }
        prepared.push(item);
    }
    Ok(prepared)
}

/// An `item_reference`: the item it names, if `tenant` may see it. One the conversation
/// already has is refused, as the public API does not re-add it (a store would move it).
async fn prepare_item_reference(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conversation_id: Option<&ConversationId>,
    id: Option<&str>,
    tenant: Option<&str>,
) -> Result<PreparedItem, Response> {
    let ref_id = id.ok_or_else(|| bad_request("item_reference requires 'id' field"))?;
    let item_id = ConversationItemId::from(ref_id);
    refuse_an_item_the_conversation_has(item_storage, conversation_id, &item_id).await?;

    // Another tenant's item answers as missing.
    match item_storage.get_item(&item_id).await {
        Ok(Some(item)) if item.is_visible_to(tenant) => Ok(PreparedItem::Existing(item)),
        Ok(_) => Err(not_found(format!("Referenced item '{ref_id}' not found"))),
        Err(e) => Err(store_error("Failed to get referenced item", &e)),
    }
}

/// An item under its own id: a visible stored item is taken as it is, another tenant's is
/// refused, and an id the store does not hold is parsed as a new item under that id.
async fn prepare_item_with_id(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conversation_id: Option<&ConversationId>,
    item_val: &Value,
    id_str: &str,
    tenant: Option<&str>,
) -> Result<PreparedItem, Response> {
    // Before any store is asked, so the 400 is the same on every backend.
    if id_str.len() > MAX_ITEM_ID_LENGTH {
        return Err(item_id_above_max_length(id_str));
    }
    let item_id = ConversationItemId::from(id_str);
    refuse_an_item_the_conversation_has(item_storage, conversation_id, &item_id).await?;

    match item_storage.get_item(&item_id).await {
        Ok(Some(existing)) if existing.is_visible_to(tenant) => {
            // Kept to write under this id if the batch's writes evict the stored item.
            let own = parse_item_from_value(item_val, tenant)
                .ok()
                .map(|(mut item, warning)| {
                    item.id = Some(item_id.clone());
                    Box::new((item, warning))
                });
            Ok(PreparedItem::Adopted(existing, own))
        }
        Ok(Some(_)) => Err(bad_request(format!("Item id '{id_str}' cannot be used"))),
        Ok(None) => {
            let (mut new_item, warning) = parse_item_from_value(item_val, tenant)?;
            new_item.id = Some(item_id);
            Ok(PreparedItem::New(new_item, warning))
        }
        Err(e) => Err(store_error("Failed to check item existence", &e)),
    }
}

/// Refuses an item a write answered that the caller may not see: a store keeps the item
/// already under an id, so a caller that lost a race on a prepared-as-absent id is answered
/// the other caller's item.
fn refuse_an_item_the_caller_may_not_see(
    item: &ConversationItem,
    tenant: Option<&str>,
) -> Result<(), Response> {
    if item.is_visible_to(tenant) {
        Ok(())
    } else {
        Err(bad_request(format!(
            "Item id '{}' cannot be used",
            item.id.0
        )))
    }
}

/// Refuses an item the conversation already has; with no conversation yet, nothing is linked.
async fn refuse_an_item_the_conversation_has(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conversation_id: Option<&ConversationId>,
    item_id: &ConversationItemId,
) -> Result<(), Response> {
    let Some(conversation_id) = conversation_id else {
        return Ok(());
    };
    let is_linked = item_storage
        .is_item_linked(conversation_id, item_id)
        .await
        .map_err(|e| store_error("Failed to check item link", &e))?;
    if is_linked {
        return Err(item_already_in_conversation());
    }
    Ok(())
}

/// Writes the prepared items and links them into `conversation_id` in order; returns each
/// item as the public API lists it and the warnings of accepted-but-unimplemented types.
/// `prepare_items` found every refusal known before the writes; what fails the batch here
/// is a store fault, an id taken since the prepare by an item `tenant` may not see, or an item
/// the batch's own writes evicted (a bounded store drops its oldest records on a write). After a
/// batch that wrote a new item, every reference and adoption is read again before the link:
/// - a gone reference fails the batch with nothing linked (new records stay, unlinked: the
///   store's delete only unlinks, and a retry under the same id adopts them);
/// - a gone adopted id takes the request's own content (a bare id with none answers as
///   missing), and every entry naming that id (adoption, reference, repeat) lists the
///   item as then stored;
/// - an item another caller wrote under the id since the prepare, which `tenant` may not
///   see, is refused (an adoption) or reported missing (a reference), as in the prepare step.
async fn store_items(
    item_storage: &Arc<dyn ConversationItemStorage>,
    conversation_id: &ConversationId,
    items: Vec<PreparedItem>,
    tenant: Option<&str>,
) -> Result<(Vec<Value>, Vec<String>), Response> {
    let mut created_items: Vec<Value> = Vec::with_capacity(items.len());
    let mut item_ids: Vec<ConversationItemId> = Vec::with_capacity(items.len());
    let mut warnings = Vec::new();
    let mut link_pairs = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut referenced: Vec<ConversationItemId> = Vec::new();
    let mut adopted: Vec<Adoption> = Vec::new();
    let mut wrote = false;
    // One stamp per item, each later than the one before: the stores order a conversation's
    // items by `added_at`, so the items of this call list in the order the request gave them.
    let mut stamps = AddedAtSequence::new();

    for prepared in items {
        let added_at = stamps.next_added_at();
        let (item_json, item_id, warning) = match prepared {
            PreparedItem::Existing(item) => {
                referenced.push(item.id.clone());
                let id = item.id.clone();
                (item_to_json(item), id, None)
            }
            PreparedItem::Adopted(item, own) => {
                adopted.push(Adoption {
                    id: item.id.clone(),
                    own,
                });
                let id = item.id.clone();
                (item_to_json(item), id, None)
            }
            PreparedItem::New(new_item, warning) => {
                wrote = true;
                let created = item_storage
                    .create_item(new_item)
                    .await
                    .map_err(|e| store_error("Failed to create item", &e))?;
                refuse_an_item_the_caller_may_not_see(&created, tenant)?;
                let id = created.id.clone();
                (item_to_json(created), id, warning)
            }
            PreparedItem::SameAs(index) => {
                (created_items[index].clone(), item_ids[index].clone(), None)
            }
        };
        if seen_ids.insert(item_id.0.clone()) {
            link_pairs.push((item_id.clone(), added_at));
        }
        created_items.push(item_json);
        item_ids.push(item_id);
        if let Some(w) = warning {
            warnings.push(w);
        }
    }

    // A bounded store may have dropped a resolved reference or adoption to make room for
    // this batch's new items. Adoptions go first: a gone one with its own content is
    // re-written, and that write must precede the reference reads (a reference may name its
    // id, or be what that write evicts).
    if wrote {
        for Adoption { id: item_id, own } in adopted {
            match item_storage.get_item(&item_id).await {
                Ok(Some(item)) => refuse_an_item_the_caller_may_not_see(&item, tenant)?,
                Ok(None) => match own.map(|boxed| *boxed) {
                    Some((new_item, warning)) => {
                        let created = item_storage
                            .create_item(new_item)
                            .await
                            .map_err(|e| store_error("Failed to create item", &e))?;
                        refuse_an_item_the_caller_may_not_see(&created, tenant)?;
                        let written = item_to_json(created);
                        for (entry, id) in created_items.iter_mut().zip(&item_ids) {
                            if *id == item_id {
                                *entry = written.clone();
                            }
                        }
                        if let Some(w) = warning {
                            warnings.push(w);
                        }
                    }
                    None => return Err(not_found(format!("Item '{}' not found", item_id.0))),
                },
                Err(e) => return Err(store_error("Failed to re-check item", &e)),
            }
        }
        for item_id in &referenced {
            match item_storage.get_item(item_id).await {
                Ok(Some(item)) if item.is_visible_to(tenant) => {}
                Ok(_) => {
                    return Err(not_found(format!(
                        "Referenced item '{}' not found",
                        item_id.0
                    )))
                }
                Err(e) => return Err(store_error("Failed to re-check referenced item", &e)),
            }
        }
    }

    item_storage
        .link_items(conversation_id, &link_pairs)
        .await
        .map_err(|e| store_error("Failed to link items to conversation", &e))?;
    Ok((created_items, warnings))
}

/// The `include` values a conversation item GET accepts.
const ITEM_INCLUDE_VALUES: [&str; 8] = [
    "code_interpreter_call.outputs",
    "computer_call_output.output.image_url",
    "file_search_call.results",
    "message.input_image.image_url",
    "message.output_text.logprobs",
    "reasoning.encrypted_content",
    "web_search_call.action.sources",
    "web_search_call.results",
];

/// Parses `include` of `GET /v1/conversations/{id}/items/{item}` from the raw query
/// (`include[]=x`, `include=x`, `include[0]=x`). An empty or unknown value is rejected with
/// `invalid_value` on `include[<index>]`.
pub fn parse_item_include_query(query: Option<&str>) -> Result<Option<Vec<String>>, Response> {
    let Some(query) = query else {
        return Ok(None);
    };
    let mut include = Vec::new();
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        let is_include = key == "include"
            || key
                .strip_prefix("include[")
                .is_some_and(|rest| rest.ends_with(']'));
        if !is_include {
            continue;
        }
        if !ITEM_INCLUDE_VALUES.contains(&value.as_ref()) {
            let index = include.len();
            return Err(bad_request_structured(json!({
                "message": format!(
                    "Invalid value: '{value}'. Supported values are: {}.",
                    ITEM_INCLUDE_VALUES
                        .iter()
                        .map(|v| format!("'{v}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                "type": "invalid_request_error",
                "param": format!("include[{index}]"),
                "code": "invalid_value"
            })));
        }
        include.push(value.into_owned());
    }
    Ok((!include.is_empty()).then_some(include))
}

pub async fn get_conversation_item(
    conversation_storage: &Arc<dyn ConversationStorage>,
    item_storage: &Arc<dyn ConversationItemStorage>,
    tenant: Option<&str>,
    conv_id: &str,
    item_id: &str,
    _include: Option<Vec<String>>,
) -> Response {
    let conversation_id = ConversationId::from(conv_id);
    let item_id = ConversationItemId::from(item_id);

    if let Err(response) =
        ensure_conversation_exists(conversation_storage, &conversation_id, tenant).await
    {
        return response;
    }

    let is_linked = match item_storage
        .is_item_linked(&conversation_id, &item_id)
        .await
    {
        Ok(linked) => linked,
        Err(e) => return store_error("Failed to check item link", &e),
    };

    if !is_linked {
        return not_found("Item not found in this conversation");
    }

    match item_storage.get_item(&item_id).await {
        Ok(Some(item)) if item.is_visible_to(tenant) => {
            (StatusCode::OK, Json(item_to_json(item))).into_response()
        }
        Ok(_) => not_found("Item not found in this conversation"),
        Err(e) => store_error("Failed to get item", &e),
    }
}

pub async fn delete_conversation_item(
    conversation_storage: &Arc<dyn ConversationStorage>,
    item_storage: &Arc<dyn ConversationItemStorage>,
    tenant: Option<&str>,
    conv_id: &str,
    item_id: &str,
) -> Response {
    let conversation_id = ConversationId::from(conv_id);
    let item_id = ConversationItemId::from(item_id);

    let conversation =
        match ensure_conversation_exists(conversation_storage, &conversation_id, tenant).await {
            Ok(conv) => conv,
            Err(response) => return response,
        };

    match item_storage.delete_item(&conversation_id, &item_id).await {
        Ok(()) => {
            info!(
                conversation_id = %conversation_id.0,
                item_id = %item_id.0,
                "Deleted conversation item"
            );
            (StatusCode::OK, Json(conversation_to_json(&conversation))).into_response()
        }
        Err(e) => store_error("Failed to delete item", &e),
    }
}

/// A request item as the stores take it, with the warning of an accepted-but-unimplemented
/// type; a refusal is the response to answer with. A message item's `role`, `status` and
/// content parts are checked (`validate_message_fields`) before any store is asked.
fn parse_item_from_value(
    item_val: &Value,
    tenant: Option<&str>,
) -> Result<(NewConversationItem, Option<String>), Response> {
    let item_type = item_val
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("message");

    if !SUPPORTED_ITEM_TYPES.contains(&item_type) {
        return Err(bad_request(format!(
            "Unsupported item type '{}'. Supported types: {}",
            item_type,
            SUPPORTED_ITEM_TYPES.join(", ")
        )));
    }

    let warning = if IMPLEMENTED_ITEM_TYPES.contains(&item_type) {
        None
    } else {
        Some(format!(
            "Item type '{item_type}' is accepted but not yet implemented. \
             The item will be stored but may not function as expected."
        ))
    };

    let role = item_val
        .get("role")
        .and_then(|v| v.as_str())
        .map(String::from);

    if item_type == "message" {
        if let Some(other) = item_val
            .get("role")
            .filter(|role| !role.is_null() && !role.is_string())
        {
            return Err(refused(
                Some("items[].role"),
                "invalid_type",
                &format!(
                    "Invalid type for 'items[].role': expected a string, but got {} instead.",
                    json_type_name(other)
                ),
            ));
        }
        if role.is_none() {
            return Err(bad_request("Message items require 'role' field"));
        }
        validate_message_fields(item_val)?;
    }

    let status = item_val
        .get("status")
        .and_then(|v| v.as_str())
        .map(String::from)
        .or_else(|| Some("completed".to_string()));

    let content = if item_type == "message" {
        message_content_parts(role.as_deref(), item_val.get("content"))
    } else if item_type == "reasoning" {
        item_val.get("content").cloned().unwrap_or(json!([]))
    } else {
        // Strips image_generation_call.result base64 before storage; a no-op for other types.
        let mut content = item_val.clone();
        openai_bridge::compact_image_generation_outputs_json(std::slice::from_mut(&mut content));
        content
    };

    Ok((
        NewConversationItem {
            id: None,
            response_id: None,
            item_type: item_type.to_string(),
            role,
            content,
            status,
            tenant: tenant.map(str::to_string),
        },
        warning,
    ))
}

/// A message item's `role`, `status` and `content` under the public API's
/// sets, refused in its words before any store is asked: the role through the
/// rule the Responses request validates with, the status in the message set,
/// the content a string or an array of the content parts the Responses
/// request takes (each part read with the typed part, so an unknown type, a
/// missing field and a wrong shape are refused as the typed extractors refuse
/// them). An item of another type keeps its fields as sent.
fn validate_message_fields(item_val: &Value) -> Result<(), Response> {
    if let Some(role) = item_val.get("role").and_then(Value::as_str) {
        validate_input_message_role(role).map_err(|error| {
            refused(
                Some("items[].role"),
                &error.code,
                error.message.as_deref().unwrap_or_default(),
            )
        })?;
    }
    if let Some(status) = item_val.get("status").filter(|status| !status.is_null()) {
        if !status
            .as_str()
            .is_some_and(|status| MESSAGE_STATUSES.contains(&status))
        {
            let shown = status
                .as_str()
                .map_or_else(|| status.to_string(), str::to_owned);
            return Err(refused(
                Some("items[].status"),
                "invalid_value",
                &format!(
                    "Invalid value: '{shown}'. Supported values are: 'in_progress', 'completed', and 'incomplete'."
                ),
            ));
        }
    }
    match item_val.get("content") {
        None | Some(Value::String(_)) => Ok(()),
        Some(Value::Array(parts)) => {
            for (index, part) in parts.iter().enumerate() {
                if let Err(error) = serde_json::from_value::<ResponseContentPart>(part.clone()) {
                    return Err(part_refused(index, part, &error.to_string()));
                }
            }
            Ok(())
        }
        Some(other) => Err(refused(
            Some("items[].content"),
            "invalid_type",
            &format!(
                "Invalid type for 'items[].content': expected a string or an array of content parts, but got {} instead.",
                json_type_name(other)
            ),
        )),
    }
}

/// Refusal of a content part the typed part does not read, on the field the serde reason
/// names without guessing:
/// - a part that is not an object: `invalid_type`;
/// - no `type`: `missing_required_parameter` on `type`; a non-string `type`: `invalid_type`
///   on it; a `type` outside the part set: `invalid_value` on it (a type the set knows is
///   never blamed for a nested variant of the same name);
/// - a missing field of a part holding nothing nested: `missing_required_parameter` on it.
///
/// serde names a missing field or unknown variant without its path, so an error that may
/// come from a nested value (an annotation's field, a `detail` outside its set) names the
/// part itself, under the code of its kind.
fn part_refused(index: usize, part: &Value, reason: &str) -> Response {
    let part_param = format!("items[].content[{index}]");
    let missing_field = reason
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split_once('`'))
        .map(|(field, _)| field);
    let (param, code) = match part.get("type") {
        _ if !part.is_object() => (part_param.clone(), "invalid_type"),
        None | Some(Value::Null) => (format!("{part_param}.type"), "missing_required_parameter"),
        Some(Value::String(own)) if unknown_variant_is(reason, own) && !part_type_is_known(own) => {
            (format!("{part_param}.type"), "invalid_value")
        }
        Some(Value::String(_)) => {
            let nested = part
                .as_object()
                .is_some_and(|fields| fields.values().any(|v| v.is_object() || v.is_array()));
            match missing_field {
                Some(field) if !nested => (
                    format!("{part_param}.{field}"),
                    "missing_required_parameter",
                ),
                Some(_) => (part_param.clone(), "missing_required_parameter"),
                None if reason.starts_with("unknown variant") => {
                    (part_param.clone(), "invalid_value")
                }
                None => (part_param.clone(), "invalid_type"),
            }
        }
        Some(_) => (format!("{part_param}.type"), "invalid_type"),
    };
    refused(
        Some(&param),
        code,
        &format!("Invalid '{part_param}': {reason}"),
    )
}

/// Whether the part set knows `type_name`: a part of that type alone fails only on a missing
/// field (or passes), so an unknown-variant reason on it comes from a nested value.
fn part_type_is_known(type_name: &str) -> bool {
    match serde_json::from_value::<ResponseContentPart>(json!({ "type": type_name })) {
        Ok(_) => true,
        Err(error) => !error.to_string().starts_with("unknown variant"),
    }
}

/// Whether serde's reason is the unknown-variant refusal of `name` itself, not of a nested value.
fn unknown_variant_is(reason: &str, name: &str) -> bool {
    reason
        .strip_prefix("unknown variant `")
        .and_then(|rest| rest.strip_prefix(name))
        .is_some_and(|rest| rest.starts_with('`'))
}

/// A message item's content as stored and listed: a plain string becomes one typed part, so
/// `"content": "text"` has the shape of typed parts or a response's. An assistant message gets
/// `output_text` (empty `annotations`), the text part the public API accepts on that role
/// when history loaders replay the conversation upstream; any other role gets `input_text`.
/// Typed parts stay as sent; absent content is `[]`.
fn message_content_parts(role: Option<&str>, content: Option<&Value>) -> Value {
    match content {
        Some(Value::String(text)) if role == Some("assistant") => {
            json!([{ "type": "output_text", "text": text, "annotations": [] }])
        }
        Some(Value::String(text)) => json!([{ "type": "input_text", "text": text }]),
        Some(parts) => parts.clone(),
        None => json!([]),
    }
}

/// The Conversation object; `metadata` is always present, `{}` when none was given.
pub fn conversation_to_json(conversation: &Conversation) -> Value {
    json!({
        "id": conversation.id.0,
        "object": "conversation",
        "created_at": conversation.created_at.timestamp(),
        "metadata": Value::Object(conversation.metadata.clone().unwrap_or_default()),
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/endpoints/conversations/handlers/tests.rs"]
mod tests;
