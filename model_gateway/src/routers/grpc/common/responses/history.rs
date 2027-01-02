//! The history a Responses request continues, as the input items the engine-side builders consume.

use std::{collections::HashMap, sync::Arc};

use axum::response::Response;
use openai_protocol::{
    responses::{
        from_turn_boundary, generate_id, normalize_input_item, without_calls_answered_by,
        without_outputs_of_missing_calls, McpToolCallError, ResponseContentPart, ResponseInput,
        ResponseInputOutputItem, ResponsesRequest, StringOrContentParts,
    },
    validated::Normalizable,
};
use serde::Deserialize;
use serde_json::Value;
use smg_data_connector::{
    self as data_connector, ConversationId, ConversationItem, ConversationItemStorage,
    ConversationStorage, ResponseStorage, StoredResponse,
};
use tracing::{debug, warn};

use super::{
    previous_response_chain, streaming::serde_error_kind,
    utils::refuse_tools_without_a_direct_caller, ResponsesContext,
};
use crate::routers::{
    common::{
        persistence_utils::split_stored_message_content,
        responses_compat::lower_responses_request_for_local_backend_mapped,
    },
    error,
};

pub(crate) struct LoadedHistory {
    pub request: ResponsesRequest,
    /// Maps each `request.input` item index to the caller's submitted `input` index,
    /// or `None` for replayed history, text inputs, and gateway-appended items.
    pub input_item_indices: Vec<Option<usize>>,
}

pub(crate) const CONVERSATION_NOT_FOUND_CODE: &str = "conversation_not_found";
pub(crate) const ITEM_NOT_FOUND_CODE: &str = "item_not_found";

/// A cut window begins at its first turn boundary (a client message, or a call with its output).
const MAX_CONVERSATION_HISTORY_ITEMS: usize = 100;

#[derive(Clone, Copy)]
pub(crate) struct HistoryStores<'a> {
    pub responses: &'a Arc<dyn ResponseStorage>,
    pub conversations: &'a dyn ConversationStorage,
    pub conversation_items: &'a dyn ConversationItemStorage,
}

impl ResponsesContext {
    pub(crate) fn history_stores(&self) -> HistoryStores<'_> {
        HistoryStores {
            responses: &self.response_storage,
            conversations: self.conversation_storage.as_ref(),
            conversation_items: self.conversation_item_storage.as_ref(),
        }
    }
}

/// A previous response or a conversation of another tenant answers as a missing one does.
#[cfg(test)]
pub(crate) async fn load_history(
    stores: HistoryStores<'_>,
    request: &ResponsesRequest,
    tenant: Option<&str>,
) -> Result<ResponsesRequest, Response> {
    load_history_mapped(stores, request, tenant)
        .await
        .map(|loaded| loaded.request)
}

pub(crate) async fn load_history_mapped(
    stores: HistoryStores<'_>,
    request: &ResponsesRequest,
    tenant: Option<&str>,
) -> Result<LoadedHistory, Response> {
    let mut history: Vec<ResponseInputOutputItem> = Vec::new();
    let mut continues = false;

    if let Some(prev_id) = request.previous_response_id.as_deref() {
        let chain = previous_response_chain(stores.responses, prev_id, tenant).await?;
        history.extend(
            chain
                .iter()
                .flat_map(|stored| stored_response_items(stored)),
        );
        continues = true;
    }
    // Resolution maps each item to one item, so this position still holds after it.
    let chain_items = history.len();

    if let Some(conversation) = &request.conversation {
        history.extend(conversation_items(stores, conversation.as_id(), tenant).await?);
        continues = true;
    }

    let own_len = match &request.input {
        ResponseInput::Items(items) => Some(items.len()),
        ResponseInput::Text(_) => None,
    };
    let mut loaded = request.clone();
    if continues {
        let own_input = std::mem::replace(&mut loaded.input, ResponseInput::Items(Vec::new()));
        history.extend(current_input_items(own_input));
        loaded.input = ResponseInput::Items(history);
        loaded.previous_response_id = None;
    }

    if let ResponseInput::Items(items) = &loaded.input {
        if items
            .iter()
            .any(|item| matches!(item, ResponseInputOutputItem::ItemReference { .. }))
        {
            let resolved =
                resolve_item_references(stores.responses.as_ref(), items.clone(), tenant).await?;
            loaded.input = ResponseInput::Items(resolved);
        }
    }

    // The chain is cut silently at the store's depth cap or at an expired, deleted or other
    // tenant's record, and the profiles refuse a result with no call; the request's own items keep
    // that refusal.
    if chain_items > 0 {
        if let ResponseInput::Items(items) = &mut loaded.input {
            let rest = items.split_off(chain_items);
            let before = items.len();
            let mut kept = without_outputs_of_missing_calls(std::mem::take(items));
            if kept.len() < before {
                debug!(
                    dropped = before - kept.len(),
                    "dropped the chain's stored tool results whose calls did not survive the reload"
                );
            }
            kept.extend(rest);
            *items = kept;
        }
    }

    // After chain pruning above, the caller's items are the final `own_len` items.
    let own_start = match (&loaded.input, own_len) {
        (ResponseInput::Items(items), Some(len)) if continues => items.len().saturating_sub(len),
        _ => 0,
    };
    // The caller's `request` stays untouched for persistence, so later turns can replay its
    // `additional_tools` and `agent_message` items.
    let kept = lower_responses_request_for_local_backend_mapped(&mut loaded)?;
    let input_item_indices = match (&loaded.input, own_len) {
        (ResponseInput::Items(items), Some(_)) => (0..items.len())
            .map(|i| kept.as_deref().map_or(i, |m| m[i]).checked_sub(own_start))
            .collect(),
        _ => Vec::new(),
    };
    if continues && loaded.tool_choice.is_none() {
        loaded.normalize();
    }
    if let Some(error_response) = refuse_tools_without_a_direct_caller(loaded.tools.as_deref()) {
        return Err(error_response);
    }

    debug!(
        has_previous_response = request.previous_response_id.is_some(),
        has_conversation = request.conversation.is_some(),
        "Loaded conversation history"
    );

    Ok(LoadedHistory {
        request: loaded,
        input_item_indices,
    })
}

pub(crate) fn current_input_items(input: ResponseInput) -> Vec<ResponseInputOutputItem> {
    match input {
        ResponseInput::Text(text) => vec![ResponseInputOutputItem::Message {
            id: generate_id("msg"),
            role: "user".to_string(),
            content: vec![ResponseContentPart::InputText { text }],
            status: Some("completed".to_string()),
            phase: None,
        }],
        ResponseInput::Items(items) => items.into_iter().map(normalize_input_item).collect(),
    }
}

fn stored_response_items(stored: &StoredResponse) -> Vec<ResponseInputOutputItem> {
    let output = stored.raw_response.get("output").and_then(Value::as_array);
    stored
        .input
        .as_array()
        .into_iter()
        .flatten()
        .chain(output.into_iter().flatten())
        .filter_map(stored_item_as_input)
        .filter(replays)
        .map(replayed_parts)
        .collect()
}

fn replays(item: &ResponseInputOutputItem) -> bool {
    match unreplayed_kind(item) {
        Some(kind) => {
            debug!(
                item_type = kind,
                "Stored item of a kind the history does not replay; left out"
            );
            false
        }
        None => true,
    }
}

/// The chat conversion never carried an `input_file`, an `input_image` without an `image_url`, or a
/// media part of a `developer` message.
fn chat_carried(role: &str, part: &ResponseContentPart) -> bool {
    match part {
        ResponseContentPart::InputFile { .. } => false,
        ResponseContentPart::InputImage { image_url, .. } => {
            image_url.is_some() && role != "developer"
        }
        ResponseContentPart::OutputText { .. }
        | ResponseContentPart::InputText { .. }
        | ResponseContentPart::Refusal { .. } => true,
    }
}

fn replayed_parts(mut item: ResponseInputOutputItem) -> ResponseInputOutputItem {
    fn keep_carried(role: &str, parts: &mut Vec<ResponseContentPart>) {
        parts.retain(|part| {
            let carried = chat_carried(role, part);
            if !carried {
                let part_type = match part {
                    ResponseContentPart::InputFile { .. } => "input_file",
                    _ => "input_image",
                };
                debug!(
                    part_type,
                    "Stored message part the pipeline never carried; left out of the replay"
                );
            }
            carried
        });
    }
    match &mut item {
        ResponseInputOutputItem::Message { role, content, .. } => keep_carried(role, content),
        ResponseInputOutputItem::SimpleInputMessage {
            role,
            content: StringOrContentParts::Array(parts),
            ..
        } => keep_carried(role, parts),
        _ => {}
    }
    item
}

/// Kinds neither conversion takes as input are left out at load, not refused later: the gateway
/// wrote them itself, and a continuation could not be carried on until the client deletes them.
fn unreplayed_kind(item: &ResponseInputOutputItem) -> Option<&'static str> {
    match item {
        ResponseInputOutputItem::ImageGenerationCall { .. } => Some("image_generation_call"),
        ResponseInputOutputItem::McpApprovalResponse { .. } => Some("mcp_approval_response"),
        ResponseInputOutputItem::ComputerCall { .. } => Some("computer_call"),
        ResponseInputOutputItem::ComputerCallOutput { .. } => Some("computer_call_output"),
        ResponseInputOutputItem::Compaction { .. } => Some("compaction"),
        ResponseInputOutputItem::ShellCall { .. } => Some("shell_call"),
        ResponseInputOutputItem::ShellCallOutput { .. } => Some("shell_call_output"),
        ResponseInputOutputItem::ApplyPatchCall { .. } => Some("apply_patch_call"),
        ResponseInputOutputItem::ApplyPatchCallOutput { .. } => Some("apply_patch_call_output"),
        ResponseInputOutputItem::LocalShellCall { .. } => Some("local_shell_call"),
        ResponseInputOutputItem::LocalShellCallOutput { .. } => Some("local_shell_call_output"),
        ResponseInputOutputItem::Program { .. } => Some("program"),
        ResponseInputOutputItem::ProgramOutput { .. } => Some("program_output"),
        ResponseInputOutputItem::AdditionalTools { .. }
        | ResponseInputOutputItem::AgentMessage { .. }
        | ResponseInputOutputItem::ToolSearchCall { .. }
        | ResponseInputOutputItem::ToolSearchOutput { .. }
        | ResponseInputOutputItem::WebSearchCall { .. }
        | ResponseInputOutputItem::Message { .. }
        | ResponseInputOutputItem::SimpleInputMessage { .. }
        | ResponseInputOutputItem::Reasoning { .. }
        | ResponseInputOutputItem::FunctionToolCall { .. }
        | ResponseInputOutputItem::FunctionCallOutput { .. }
        | ResponseInputOutputItem::McpApprovalRequest { .. }
        | ResponseInputOutputItem::McpCall { .. }
        | ResponseInputOutputItem::McpListTools { .. }
        | ResponseInputOutputItem::CustomToolCall { .. }
        | ResponseInputOutputItem::CustomToolCallOutput { .. }
        | ResponseInputOutputItem::ItemReference { .. } => None,
    }
}

/// A failed call stores an empty output and the failure under `error`; an empty result would tell
/// the model the call succeeded and said nothing.
pub(crate) fn hosted_call_result(
    output: Option<&str>,
    error: Option<&McpToolCallError>,
    status: Option<&str>,
) -> Option<String> {
    if let Some(output) = output.filter(|output| !output.is_empty()) {
        return Some(output.to_owned());
    }
    match error {
        Some(McpToolCallError::ProtocolError { code, message }) => Some(format!(
            "The tool call failed (protocol error {code}): {message}"
        )),
        Some(McpToolCallError::HttpError { code, message }) => {
            Some(format!("The tool call failed (HTTP {code}): {message}"))
        }
        Some(McpToolCallError::ToolExecutionError { content }) => Some(format!(
            "The tool call failed: {}",
            content
                .as_str()
                .map_or_else(|| content.to_string(), str::to_owned)
        )),
        None if status == Some("failed") => Some("The tool call failed.".to_owned()),
        None => output.map(str::to_owned),
    }
}

fn conversation_item_as_input(item: ConversationItem) -> Option<ResponseInputOutputItem> {
    match item.item_type.as_str() {
        "message" => {
            let (content, phase) = split_stored_message_content(item.content);
            match serde_json::from_value::<Vec<ResponseContentPart>>(content) {
                Ok(content) => Some(ResponseInputOutputItem::Message {
                    id: item.id.0,
                    role: item.role.unwrap_or_else(|| "user".to_string()),
                    content,
                    status: item.status,
                    phase,
                }),
                Err(e) => {
                    warn!(item_id = %item.id.0, error_kind = serde_error_kind(&e), "Stored message item has no readable content; left out of the history");
                    None
                }
            }
        }
        "reasoning" if item.content.is_array() => match serde_json::from_value(item.content) {
            Ok(content) => Some(ResponseInputOutputItem::new_reasoning(
                item.id.0,
                vec![],
                content,
                item.status,
            )),
            Err(e) => {
                warn!(item_id = %item.id.0, error_kind = serde_error_kind(&e), "Stored reasoning item has no readable content; left out of the history");
                None
            }
        },
        _ => {
            // A row added through the conversations API carries its id on the row only; the id
            // is written into the item when it has none, as an item is found by id when referenced.
            let mut whole = item.content;
            let id = item.id.0;
            if let Some(fields) = whole.as_object_mut() {
                fields
                    .entry("id")
                    .or_insert_with(|| Value::String(id.clone()));
            }
            match serde_json::from_value(whole) {
                Ok(input) => Some(input),
                Err(e) => {
                    warn!(item_id = %id, item_type = %item.item_type, error_kind = serde_error_kind(&e), "Stored item has no readable form; left out of the history");
                    None
                }
            }
        }
    }
}

/// What a log line holds of a stored ID or type, which a client may have written.
fn shown(text: &str) -> &str {
    &text[..text.floor_char_boundary(128)]
}

fn stored_item_as_input(item: &Value) -> Option<ResponseInputOutputItem> {
    ResponseInputOutputItem::deserialize(item)
        .map_err(|e| {
            warn!(
                item_id = item["id"].as_str().map(shown),
                item_type = item["type"].as_str().map(shown),
                error_kind = serde_error_kind(&e),
                "Failed to deserialize stored item"
            );
            debug!(error = %e, %item, "Stored item that does not deserialize");
        })
        .ok()
}

async fn conversation_items(
    stores: HistoryStores<'_>,
    conversation_id: &str,
    tenant: Option<&str>,
) -> Result<Vec<ResponseInputOutputItem>, Response> {
    let conv_id = ConversationId::from(conversation_id);
    let conversation = stores
        .conversations
        .get_conversation(&conv_id)
        .await
        .map_err(|e| {
            error::storage_failure(
                "check_conversation_failed",
                "Failed to check conversation",
                &e,
            )
        })?;
    if !conversation.is_some_and(|conversation| conversation.is_visible_to(tenant)) {
        return Err(error::not_found(
            CONVERSATION_NOT_FOUND_CODE,
            format!(
                "Conversation '{conversation_id}' not found. Please create the conversation first using the conversations API."
            ),
        ));
    }

    // One more than the limit is asked for: a conversation of exactly the limit replays whole, and
    // only one with an item past the window is cut.
    let params = data_connector::ListParams {
        limit: MAX_CONVERSATION_HISTORY_ITEMS + 1,
        order: data_connector::SortOrder::Desc,
        after: None,
    };
    let mut stored = stores
        .conversation_items
        .list_items(&conv_id, params)
        .await
        .map_err(|e| {
            error::storage_failure(
                "load_conversation_history_failed",
                "Failed to load conversation history",
                &e,
            )
        })?;
    stored.reverse();
    let cut = stored.len() > MAX_CONVERSATION_HISTORY_ITEMS;
    if cut {
        stored.drain(..stored.len() - MAX_CONVERSATION_HISTORY_ITEMS);
    }
    let mut hidden = false;
    let mut skipped = Vec::new();
    // A row the client added itself (no response id) was answered by nobody and keeps every part,
    // so the conversion refuses it as it would the request's own.
    let items: Vec<ResponseInputOutputItem> = stored
        .into_iter()
        .filter_map(|row| {
            let visible = row.is_visible_to(tenant);
            hidden |= !visible;
            let answered = row.response_id.is_some();
            let item = conversation_item_as_input(row).filter(replays)?;
            if !visible {
                skipped.push(item);
                return None;
            }
            Some(if answered { replayed_parts(item) } else { item })
        })
        .collect();
    let mut items = without_calls_answered_by(items, &skipped);
    if cut {
        debug!(
            conversation_id,
            limit = MAX_CONVERSATION_HISTORY_ITEMS,
            "Conversation history cut to its newest items"
        );
        items = from_turn_boundary(items);
    }
    let lost_rows = cut || hidden;
    let references: Vec<(usize, ResponseInputOutputItem)> = items
        .iter()
        .enumerate()
        .filter(|(_, item)| matches!(item, ResponseInputOutputItem::ItemReference { .. }))
        .map(|(at, item)| (at, item.clone()))
        .collect();
    if !references.is_empty() {
        let mut marked = resolve_item_references(stores.responses.as_ref(), items, tenant).await?;
        // Each reference row goes back in front of the item it named, as a mark: the pair rule
        // passes it by, whatever it takes out.
        for (at, row) in references.into_iter().rev() {
            marked.insert(at, row);
        }
        if !cut {
            // Not after a cut: the boundary may have dropped the output the first run kept a stored
            // call for, and a run here would take that call from under the output the request
            // brings.
            marked = without_calls_answered_by(marked, &skipped);
        }
        // An output before a reference pairs with the calls before that reference alone: a call
        // a reference names must not keep an older output of its id.
        items = Vec::with_capacity(marked.len());
        for item in marked {
            if !matches!(item, ResponseInputOutputItem::ItemReference { .. }) {
                items.push(item);
            } else if lost_rows {
                items = without_outputs_of_missing_calls(items);
            }
        }
    }
    Ok(if lost_rows {
        without_outputs_of_missing_calls(items)
    } else {
        items
    })
}

async fn resolve_item_references(
    storage: &dyn ResponseStorage,
    items: Vec<ResponseInputOutputItem>,
    tenant: Option<&str>,
) -> Result<Vec<ResponseInputOutputItem>, Response> {
    let mut resolved = ResolvedRows::with_capacity(items.len());
    let mut held: Option<HeldOutput> = None;
    for item in items {
        let ResponseInputOutputItem::ItemReference { id, .. } = &item else {
            resolved.push(item);
            continue;
        };
        if resolved.push_copy_of(id) {
            continue;
        }
        let mut at = held.as_mut().and_then(|held| held.position_of(id));
        if at.is_none() {
            // One stored response at a time: the held one goes before the look-up.
            drop(held.take());
            #[cfg(test)]
            OUTPUT_ITEM_LOOKUPS.set(OUTPUT_ITEM_LOOKUPS.get() + 1);
            held = storage
                .find_response_by_output_item(id)
                .await
                .map_err(|e| {
                    error::storage_failure(
                        "resolve_item_reference_failed",
                        format!("Failed to resolve item '{id}'"),
                        &e,
                    )
                })?
                // The items of a response its client asked not to store are not stored items, and a
                // response of another tenant has none the caller may see.
                .filter(|response| {
                    !data_connector::is_unstored(response) && response.is_visible_to(tenant)
                })
                .map(HeldOutput::new);
            at = held.as_mut().and_then(|held| held.position_of(id));
        }
        let Some(candidate) = at.and_then(|at| held.as_ref()?.item(at)) else {
            return Err(error::not_found(
                ITEM_NOT_FOUND_CODE,
                format!("Item with id '{id}' not found."),
            ));
        };
        match ResponseInputOutputItem::deserialize(candidate) {
            Ok(found) => resolved.push(found),
            Err(e) => {
                let item_type = candidate
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                warn!(
                    item_id = shown(id),
                    item_type = shown(item_type),
                    error_kind = serde_error_kind(&e),
                    "item_reference names a stored output item that cannot be used as input"
                );
                debug!(error = %e, "Stored output item error text");
                return Err(error::bad_request(
                    "item_not_usable_as_input",
                    format!("Item '{id}' of type '{item_type}' cannot be used as an input item."),
                ));
            }
        }
    }
    Ok(resolved.rows)
}

const WALKS_BEFORE_ID_INDEX: usize = 4;

#[cfg(test)]
thread_local! {
    static REFERENCE_ROWS_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ID_KEYS_COPIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static HELD_OUTPUT_WALKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static OUTPUT_ITEM_LOOKUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Default)]
struct FirstOfId {
    walked: usize,
    index: Option<HashMap<String, usize>>,
}

impl FirstOfId {
    fn note<T>(&mut self, entry: &T, at: usize, id_of: impl Fn(&T) -> Option<&str>) {
        if let Some(index) = &mut self.index {
            if let Some(id) = id_of(entry) {
                #[cfg(test)]
                ID_KEYS_COPIED.set(ID_KEYS_COPIED.get() + 1);
                index.entry(id.to_string()).or_insert(at);
            }
        }
    }

    fn find<T>(
        &mut self,
        entries: &[T],
        id: &str,
        id_of: impl Fn(&T) -> Option<&str>,
    ) -> Option<usize> {
        if self.index.is_none() && self.walked > WALKS_BEFORE_ID_INDEX.saturating_mul(entries.len())
        {
            let mut index = HashMap::with_capacity(entries.len());
            for (at, entry) in entries.iter().enumerate() {
                if let Some(id) = id_of(entry) {
                    index.entry(id.to_string()).or_insert(at);
                }
            }
            self.index = Some(index);
        }
        match &self.index {
            Some(index) => index.get(id).copied(),
            None => {
                let at = entries.iter().position(|entry| id_of(entry) == Some(id));
                self.walked += at.map_or(entries.len(), |at| at + 1);
                at
            }
        }
    }
}

struct HeldOutput {
    items: Vec<Value>,
    ids: FirstOfId,
}

impl HeldOutput {
    fn new(mut response: StoredResponse) -> Self {
        let items = match response.raw_response.get_mut("output").map(Value::take) {
            Some(Value::Array(items)) => items,
            _ => Vec::new(),
        };
        Self {
            items,
            ids: FirstOfId::default(),
        }
    }

    fn position_of(&mut self, id: &str) -> Option<usize> {
        #[cfg(test)]
        let walked = self.ids.walked;
        let at = self.ids.find(&self.items, id, output_item_id);
        #[cfg(test)]
        HELD_OUTPUT_WALKED.set(HELD_OUTPUT_WALKED.get() + (self.ids.walked - walked));
        at
    }

    fn item(&self, at: usize) -> Option<&Value> {
        self.items.get(at)
    }
}

fn output_item_id(item: &Value) -> Option<&str> {
    item.get("id").and_then(Value::as_str)
}

struct ResolvedRows {
    rows: Vec<ResponseInputOutputItem>,
    ids: FirstOfId,
}

impl ResolvedRows {
    fn with_capacity(rows: usize) -> Self {
        Self {
            rows: Vec::with_capacity(rows),
            ids: FirstOfId::default(),
        }
    }

    fn push(&mut self, row: ResponseInputOutputItem) {
        self.ids.note(&row, self.rows.len(), input_item_id);
        self.rows.push(row);
    }

    /// That first row stays the one a reference finds, so the id index is left as it stands.
    fn push_copy_of(&mut self, id: &str) -> bool {
        let Some(found) = self.first_of(id).cloned() else {
            return false;
        };
        self.rows.push(found);
        true
    }

    fn first_of(&mut self, id: &str) -> Option<&ResponseInputOutputItem> {
        #[cfg(test)]
        let walked = self.ids.walked;
        let at = self.ids.find(&self.rows, id, input_item_id);
        #[cfg(test)]
        REFERENCE_ROWS_WALKED.set(REFERENCE_ROWS_WALKED.get() + (self.ids.walked - walked));
        at.and_then(|at| self.rows.get(at))
    }
}

fn input_item_id(item: &ResponseInputOutputItem) -> Option<&str> {
    match item {
        ResponseInputOutputItem::Message { id, .. }
        | ResponseInputOutputItem::McpApprovalRequest { id, .. }
        | ResponseInputOutputItem::ComputerCall { id, .. }
        | ResponseInputOutputItem::LocalShellCallOutput { id, .. }
        | ResponseInputOutputItem::McpCall { id, .. }
        | ResponseInputOutputItem::McpListTools { id, .. } => Some(id.as_str()),
        ResponseInputOutputItem::Reasoning { id, .. }
        | ResponseInputOutputItem::AdditionalTools { id, .. }
        | ResponseInputOutputItem::AgentMessage { id, .. }
        | ResponseInputOutputItem::ToolSearchCall { id, .. }
        | ResponseInputOutputItem::ToolSearchOutput { id, .. }
        | ResponseInputOutputItem::WebSearchCall { id, .. }
        | ResponseInputOutputItem::Program { id, .. }
        | ResponseInputOutputItem::ProgramOutput { id, .. }
        | ResponseInputOutputItem::ImageGenerationCall { id, .. }
        | ResponseInputOutputItem::LocalShellCall { id, .. }
        | ResponseInputOutputItem::FunctionToolCall { id, .. }
        | ResponseInputOutputItem::FunctionCallOutput { id, .. }
        | ResponseInputOutputItem::McpApprovalResponse { id, .. }
        | ResponseInputOutputItem::Compaction { id, .. }
        | ResponseInputOutputItem::ComputerCallOutput { id, .. }
        | ResponseInputOutputItem::CustomToolCall { id, .. }
        | ResponseInputOutputItem::CustomToolCallOutput { id, .. }
        | ResponseInputOutputItem::ShellCall { id, .. }
        | ResponseInputOutputItem::ShellCallOutput { id, .. }
        | ResponseInputOutputItem::ApplyPatchCall { id, .. }
        | ResponseInputOutputItem::ApplyPatchCallOutput { id, .. } => id.as_deref(),
        ResponseInputOutputItem::ItemReference { .. }
        | ResponseInputOutputItem::SimpleInputMessage { .. } => None,
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/history/tests.rs"]
pub(crate) mod tests;
