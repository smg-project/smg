//! Streaming tool call handling for MCP interception.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use openai_protocol::event_types::{
    is_function_call_type, FunctionCallEvent, OutputItemEvent, OutputTextEvent, ResponseEvent,
};
use rustc_hash::{FxHashMap, FxHashSet};
use serde_json::Value;
use tracing::warn;

use crate::{
    openai::responses::{extract_output_index, get_event_type, StreamingResponseAccumulator},
    openai_bridge,
};

/// True for item types whose upstream `output_item.done` must be suppressed: the loop emits
/// its own after `<type>.completed`, so that `output_item.done` is the item's last event.
/// `mcp_call` is excluded: the loop synthesizes that one.
fn is_tool_call_item_type(item_type: &str) -> bool {
    is_function_call_type(item_type) || openai_bridge::is_hosted_tool_call_item_type(item_type)
}

fn closing_item_arguments(parsed: &Value) -> Option<&str> {
    let item = parsed.get("item")?;
    if !is_function_call_type(item.get("type")?.as_str()?) {
        return None;
    }
    item.get("arguments")?.as_str()
}

#[derive(Debug)]
pub(crate) enum StreamAction {
    /// Pass this event to the client.
    Forward,
    /// Accumulate the event for tool execution, do not send downstream.
    Buffer,
    /// Drop the event, no tool run: a hosted call's early `output_item.done`, the upstream's
    /// `output_item.done` of a call the loop took, or a `function_call_arguments.done` that leaves
    /// a pending call with no arguments (the call then waits for its closing item).
    Drop,
    /// Run the MCP tool. A triggering `function_call_arguments.done` is forwarded (as
    /// `mcp_call_arguments.done`) if the flag is set; a triggering `output_item.done` is not.
    ExecuteTools { forward_triggering_event: bool },
}

/// Maps upstream output indices to sequential downstream indices
#[derive(Debug, Default)]
pub(crate) struct OutputIndexMapper {
    next_index: usize,
    assigned: HashMap<usize, usize>,
}

impl OutputIndexMapper {
    pub fn with_start(next_index: usize) -> Self {
        Self {
            next_index,
            assigned: HashMap::new(),
        }
    }

    pub fn ensure_mapping(&mut self, upstream_index: usize) -> usize {
        *self.assigned.entry(upstream_index).or_insert_with(|| {
            let assigned = self.next_index;
            self.next_index += 1;
            assigned
        })
    }

    pub fn lookup(&self, upstream_index: usize) -> Option<usize> {
        self.assigned.get(&upstream_index).copied()
    }

    pub fn allocate_synthetic(&mut self) -> usize {
        let assigned = self.next_index;
        self.next_index += 1;
        assigned
    }

    pub fn next_index(&self) -> usize {
        self.next_index
    }
}

#[derive(Debug, Clone)]
pub(crate) struct FunctionCallInProgress {
    pub call_id: String,
    pub name: String,
    pub arguments_buffer: String,
    pub item_id: Option<String>,
    pub output_index: usize,
    pub last_obfuscation: Option<String>,
    pub assigned_output_index: Option<usize>,
    /// Arguments may still stream until `function_call_arguments.done` or `output_item.done`.
    /// See `end_waiting_calls` for empty arguments and `end_arguments` for unknown indices.
    pub arguments_ended: bool,
}

impl FunctionCallInProgress {
    pub fn new(call_id: String, output_index: usize) -> Self {
        Self {
            call_id,
            name: String::new(),
            arguments_buffer: String::new(),
            item_id: None,
            output_index,
            last_obfuscation: None,
            assigned_output_index: None,
            arguments_ended: false,
        }
    }

    pub fn is_complete(&self) -> bool {
        !self.name.is_empty()
    }

    /// Dispatch requires both a name and closed arguments.
    pub fn is_closed(&self) -> bool {
        self.is_complete() && self.arguments_ended
    }

    /// Upstreams may send arguments only at close: fill the buffer only if no delta did.
    fn lay_closing_arguments(&mut self, arguments: Option<&str>) {
        if self.arguments_buffer.is_empty() {
            if let Some(arguments) = arguments {
                self.arguments_buffer.push_str(arguments);
            }
        }
    }

    pub fn effective_output_index(&self) -> usize {
        self.assigned_output_index.unwrap_or(self.output_index)
    }
}

pub(crate) struct StreamingToolHandler {
    accumulator: StreamingResponseAccumulator,
    pending_calls: Vec<FunctionCallInProgress>,
    output_index_mapper: OutputIndexMapper,
    /// The id of the first `response.created` event; the accessor falls back to the accumulator's.
    original_response_id: Option<String>,
    /// Upstream indices of native hosted calls announced outside `pending_calls`.
    native_passthrough_tool_call_indices: HashSet<usize>,
    /// Upstream indices taken by `take_pending_calls` or `take_half_open_calls`. The loop writes
    /// their `output_item.done` (also for calls closed unexecuted), so the upstream's is dropped.
    dispatched_tool_call_indices: HashSet<usize>,
    /// Items not yet closed to the client, by upstream index: client calls from the whole turn and
    /// non-function items opened after a handoff. A cut turn closes them (see
    /// [`Self::take_open_items`]).
    open_items: OpenItems,
    /// Upstream indices of non-function items, and of client calls, closed this turn (see
    /// [`Self::take_closed_items`]).
    closed_items: Vec<usize>,
    client_functions: Option<Arc<HashSet<String>>>,
    /// Upstream indices announced this turn for client functions.
    client_call_indices: FxHashSet<usize>,
    /// Pending indices awaiting a closing item. See [`Self::end_waiting_calls`].
    waiting_call_indices: Vec<usize>,
}

/// Each row gives the event, parts list, part index key, part type and text key.
const OPEN_ITEM_TEXT_DELTAS: [(&str, &str, &str, &str, &str); 4] = [
    (
        OutputTextEvent::DELTA,
        "content",
        "content_index",
        "output_text",
        "text",
    ),
    (
        "response.refusal.delta",
        "content",
        "content_index",
        "refusal",
        "refusal",
    ),
    (
        "response.reasoning_summary_text.delta",
        "summary",
        "summary_index",
        "summary_text",
        "text",
    ),
    (
        "response.reasoning_text.delta",
        "content",
        "content_index",
        "reasoning_text",
        "text",
    ),
];

/// Preserve opening order and find an item by upstream output index in one hash lookup.
#[derive(Debug, Default)]
struct OpenItems {
    /// Closed slots stay empty until compaction or until all items close.
    slots: Vec<Option<(usize, Value)>>,
    /// For a repeated index, read the first open slot and close all its slots together.
    slots_of: FxHashMap<usize, Vec<usize>>,
    live: usize,
    /// Count slot reads, removals and moves plus the capacity of maps dropped on compaction.
    #[cfg(test)]
    steps: usize,
}

impl OpenItems {
    fn is_empty(&self) -> bool {
        self.slots_of.is_empty()
    }

    fn open(&mut self, output_index: usize, item: Value) {
        self.slots_of
            .entry(output_index)
            .or_default()
            .push(self.slots.len());
        self.slots.push(Some((output_index, item)));
        self.live += 1;
    }

    fn get_mut(&mut self, output_index: usize) -> Option<&mut Value> {
        let slot = *self.slots_of.get(&output_index)?.first()?;
        self.count_steps(1);
        self.slots.get_mut(slot)?.as_mut().map(|(_, item)| item)
    }

    fn close(&mut self, output_index: usize) {
        let Some(slots) = self.slots_of.remove(&output_index) else {
            return;
        };
        self.count_steps(slots.len());
        for slot in slots {
            if self.slots.get_mut(slot).and_then(Option::take).is_some() {
                self.live -= 1;
            }
        }
        if self.live == 0 {
            self.slots.clear();
        } else if self.slots.len() > 2 * self.live + 16 {
            // Clearing in place would scan the map's peak capacity on each compaction.
            self.count_steps(self.slots.len() + self.slots_of.capacity());
            self.slots.retain(Option::is_some);
            self.slots_of =
                FxHashMap::with_capacity_and_hasher(self.slots_of.len(), Default::default());
            for (slot, (index, _)) in self.slots.iter().flatten().enumerate() {
                self.slots_of.entry(*index).or_default().push(slot);
            }
        }
    }

    #[cfg_attr(
        not(test),
        expect(
            unused_variables,
            clippy::unused_self,
            reason = "only a test build keeps the sum"
        )
    )]
    fn count_steps(&mut self, slots: usize) {
        #[cfg(test)]
        {
            self.steps += slots;
        }
    }

    fn into_items(self) -> impl Iterator<Item = (usize, Value)> {
        self.slots.into_iter().flatten()
    }
}

impl StreamingToolHandler {
    pub fn with_starting_index(start: usize) -> Self {
        Self {
            accumulator: StreamingResponseAccumulator::new(),
            pending_calls: Vec::new(),
            output_index_mapper: OutputIndexMapper::with_start(start),
            original_response_id: None,
            native_passthrough_tool_call_indices: HashSet::new(),
            dispatched_tool_call_indices: HashSet::new(),
            open_items: OpenItems::default(),
            closed_items: Vec::new(),
            client_functions: None,
            client_call_indices: FxHashSet::default(),
            waiting_call_indices: Vec::new(),
        }
    }

    /// Names of the functions the request declares itself that the session does not expose.
    /// Their calls pass through to the client: not in `pending_calls`, none go to the tool loop.
    pub fn with_client_functions(mut self, names: Option<Arc<HashSet<String>>>) -> Self {
        self.client_functions = names;
        self
    }

    pub fn with_original_response_id(mut self, id: Option<String>) -> Self {
        self.original_response_id = id;
        self
    }

    /// Whether this turn announced a call for a function the client runs: the turn is then the
    /// loop's last.
    pub fn holds_client_call(&self) -> bool {
        !self.client_call_indices.is_empty()
    }

    /// A closed client call awaits the client's answer even if the turn is cut later.
    pub fn holds_closed_client_call(&self) -> bool {
        self.closed_items
            .iter()
            .any(|index| self.client_call_indices.contains(index))
    }

    pub fn is_client_call_event(&self, event: &Value) -> bool {
        self.holds_client_call()
            && extract_output_index(event)
                .is_some_and(|index| self.client_call_indices.contains(&index))
    }

    pub fn ensure_output_index(&mut self, upstream_index: usize) -> usize {
        self.output_index_mapper.ensure_mapping(upstream_index)
    }

    pub fn mapped_output_index(&self, upstream_index: usize) -> Option<usize> {
        self.output_index_mapper.lookup(upstream_index)
    }

    pub fn allocate_synthetic_output_index(&mut self) -> usize {
        self.output_index_mapper.allocate_synthetic()
    }

    pub fn next_output_index(&self) -> usize {
        self.output_index_mapper.next_index()
    }

    pub fn original_response_id(&self) -> Option<&str> {
        self.original_response_id
            .as_deref()
            .or_else(|| self.accumulator.original_response_id())
    }

    pub fn keep_unfinished_outcome(&mut self, event: &Value) {
        self.accumulator.keep_unfinished_outcome(event);
    }

    /// Whether the upstream's `response.completed` arrived.
    pub fn turn_completed(&self) -> bool {
        self.accumulator.is_completed()
    }

    pub fn into_final_response(self, keep_unfinished_outcome: bool) -> Option<Value> {
        let accumulator = if keep_unfinished_outcome {
            self.accumulator
        } else {
            self.accumulator.without_unfinished_outcome()
        };
        accumulator.into_final_response()
    }

    /// Parse the payload once for [`Self::process_parsed`]. An unparsable payload reaches the
    /// accumulator (which logs it) and is forwarded.
    pub fn process_event(&mut self, event_name: Option<&str>, data: &str) -> StreamAction {
        match serde_json::from_str::<Value>(data) {
            Ok(parsed) => self.process_parsed(event_name, &parsed),
            Err(_) => {
                self.accumulator.ingest_event(event_name, data);
                StreamAction::Forward
            }
        }
    }

    /// Decide the action for an event the reader parsed already. The accumulator records the
    /// same value, so storage and dispatch see the same payload, multiline SSE data included.
    pub fn process_parsed(&mut self, event_name: Option<&str>, parsed: &Value) -> StreamAction {
        self.accumulator.ingest_parsed(event_name, parsed);

        match get_event_type(event_name, parsed) {
            ResponseEvent::CREATED => {
                if self.original_response_id.is_none() {
                    self.original_response_id = parsed
                        .get("response")
                        .and_then(|v| v.get("id"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string());
                }
                StreamAction::Forward
            }
            ResponseEvent::COMPLETED => StreamAction::Forward,
            OutputItemEvent::ADDED => self.handle_output_item_added(parsed),
            FunctionCallEvent::ARGUMENTS_DELTA => self.handle_arguments_delta(parsed),
            FunctionCallEvent::ARGUMENTS_DONE => self.handle_arguments_done(parsed),
            OutputItemEvent::DELTA => self.process_output_delta(parsed),
            OutputItemEvent::DONE => {
                let done_output_index = extract_output_index(parsed);
                if let Some(output_index) = done_output_index {
                    self.ensure_output_index(output_index);
                    if let Some(call) = self.find_call_mut(output_index) {
                        call.lay_closing_arguments(closing_item_arguments(parsed));
                    }
                }
                // Even with pending calls, unrelated items such as messages, reasoning and
                // `mcp_list_tools` must keep their closing events.
                let is_tool_call_done = parsed
                    .get("item")
                    .and_then(|item| item.get("type"))
                    .and_then(|value| value.as_str())
                    .is_some_and(is_tool_call_item_type);
                // Match by index in mixed streams. The loop re-emits closing events
                // for calls it takes, so a native call must not trigger dispatch.
                let belongs_to_pending_call = done_output_index
                    .is_some_and(|idx| self.pending_calls.iter().any(|c| c.output_index == idx));
                if is_tool_call_done && belongs_to_pending_call {
                    self.end_arguments(done_output_index);
                }
                if is_tool_call_done && belongs_to_pending_call && self.has_closed_calls() {
                    StreamAction::ExecuteTools {
                        forward_triggering_event: false,
                    }
                } else if is_tool_call_done
                    && done_output_index
                        .is_some_and(|idx| self.dispatched_tool_call_indices.contains(&idx))
                {
                    StreamAction::Drop
                } else if is_tool_call_done
                    && done_output_index
                        .is_some_and(|idx| self.native_passthrough_tool_call_indices.remove(&idx))
                {
                    // OpenAI may send `output_item.done` before `<type>.completed`, then repeat
                    // it after. Remove the index so only the first is dropped; the completion and
                    // the repeat are forwarded as they arrive.
                    StreamAction::Drop
                } else {
                    // Dropping the first native closing event leaves a tracked item open.
                    if let Some(output_index) = done_output_index {
                        self.open_items.close(output_index);
                    }
                    if let (Some(upstream_index), Some(item)) =
                        (done_output_index, parsed.get("item"))
                    {
                        let is_function_call = item
                            .get("type")
                            .and_then(Value::as_str)
                            .is_some_and(is_function_call_type);
                        if !is_function_call {
                            self.closed_items.push(upstream_index);
                        }
                    }
                    if let Some(upstream_index) = done_output_index {
                        if self.client_call_indices.contains(&upstream_index) {
                            self.closed_items.push(upstream_index);
                        }
                    }
                    StreamAction::Forward
                }
            }
            event_type => {
                if !self.open_items.is_empty() {
                    self.record_open_item_text(event_type, parsed);
                }
                StreamAction::Forward
            }
        }
    }

    /// Open parts in order on their first delta so a cut turn retains streamed text.
    fn record_open_item_text(&mut self, event_type: &str, parsed: &Value) {
        let Some(&(_, list, index_key, part_type, text_key)) =
            OPEN_ITEM_TEXT_DELTAS.iter().find(|row| row.0 == event_type)
        else {
            return;
        };
        let (Some(output_index), Some(delta)) = (
            extract_output_index(parsed),
            parsed.get("delta").and_then(Value::as_str),
        ) else {
            return;
        };
        let Some(item) = self
            .open_items
            .get_mut(output_index)
            .and_then(Value::as_object_mut)
        else {
            return;
        };
        // `Map::entry` would copy the list key on every delta.
        let parts = match item.get_mut(list) {
            Some(parts) => parts,
            None => item.entry(list).or_insert_with(|| Value::Array(Vec::new())),
        };
        let Some(parts) = parts.as_array_mut() else {
            return;
        };
        let part_index = parsed
            .get(index_key)
            .and_then(Value::as_u64)
            .and_then(|index| usize::try_from(index).ok())
            .unwrap_or(0);
        if part_index == parts.len() {
            let mut part = serde_json::Map::new();
            part.insert("type".to_string(), Value::String(part_type.to_string()));
            part.insert(text_key.to_string(), Value::String(String::new()));
            if part_type == "output_text" {
                part.insert("annotations".to_string(), Value::Array(Vec::new()));
            }
            parts.push(Value::Object(part));
        }
        if let Some(Value::String(text)) = parts
            .get_mut(part_index)
            .and_then(|part| part.get_mut(text_key))
        {
            text.push_str(delta);
        }
    }

    /// Take closed non-function items and client calls from anywhere in the turn, including
    /// before the first handoff. Keep their upstream values at the client's output indices.
    /// Moving them out of the accumulator avoids duplicates when the loop runs or stops
    /// a call and assembles the final response, including at the tool-call limit.
    pub fn take_closed_items(&mut self) -> Vec<(usize, Value)> {
        let closed_items = std::mem::take(&mut self.closed_items);
        closed_items
            .into_iter()
            .filter_map(|upstream_index| {
                let item = self.accumulator.take_output_item(upstream_index)?;
                let output_index = self
                    .mapped_output_index(upstream_index)
                    .unwrap_or(upstream_index);
                Some((output_index, item))
            })
            .collect()
    }

    /// On a cut or stop, close open client calls from the whole turn and non-function items
    /// opened after a handoff, at their client indices. If the client missed a closing event,
    /// take the closed item from the accumulator. Otherwise keep the announcement and streamed
    /// text or arguments, marking hosted calls `failed` and other open items `incomplete`.
    pub fn take_open_items(&mut self) -> Vec<(usize, Value)> {
        let open_items = std::mem::take(&mut self.open_items);
        open_items
            .into_items()
            .map(|(upstream_index, mut item)| {
                if let Some(closed) = self.accumulator.take_output_item(upstream_index) {
                    item = closed;
                } else {
                    let status = match item.get("type").and_then(Value::as_str) {
                        Some(item_type) if is_function_call_type(item_type) => "incomplete",
                        Some(item_type) if is_tool_call_item_type(item_type) => "failed",
                        _ => "incomplete",
                    };
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert("status".to_string(), Value::String(status.to_string()));
                    }
                }
                let output_index = self
                    .mapped_output_index(upstream_index)
                    .unwrap_or(upstream_index);
                (output_index, item)
            })
            .collect()
    }

    fn handle_output_item_added(&mut self, parsed: &Value) -> StreamAction {
        let cached_output_index = extract_output_index(parsed);
        if let Some(output_index) = cached_output_index {
            self.ensure_output_index(output_index);
        }

        let Some(item) = parsed.get("item") else {
            return StreamAction::Forward;
        };
        let Some(item_type) = item.get("type").and_then(|v| v.as_str()) else {
            return StreamAction::Forward;
        };

        if !is_function_call_type(item_type) {
            if is_tool_call_item_type(item_type) {
                if let Some(output_index) = cached_output_index {
                    self.native_passthrough_tool_call_indices
                        .insert(output_index);
                }
            }
            if !self.dispatched_tool_call_indices.is_empty() {
                if let Some(output_index) = cached_output_index {
                    self.open_items.open(output_index, item.clone());
                }
            }
            return StreamAction::Forward;
        }

        let Some(output_index) = cached_output_index else {
            warn!(
                "Missing output_index in function_call added event, \
                 forwarding without processing for tool execution"
            );
            return StreamAction::Forward;
        };

        let assigned_index = self.ensure_output_index(output_index);
        let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");

        if self
            .client_functions
            .as_ref()
            .is_some_and(|names| names.contains(name))
        {
            // Track client calls even before a handoff in case the turn is cut.
            self.client_call_indices.insert(output_index);
            self.open_items.open(output_index, item.clone());
            return StreamAction::Forward;
        }

        let call = self.get_or_create_call(output_index, item);
        call.call_id = call_id.to_string();
        call.name = name.to_string();
        call.item_id = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(|id| id.to_string());
        call.assigned_output_index = Some(assigned_index);

        StreamAction::Forward
    }

    fn handle_arguments_delta(&mut self, parsed: &Value) -> StreamAction {
        let Some(output_index) = extract_output_index(parsed) else {
            return StreamAction::Forward;
        };

        let assigned_index = self.ensure_output_index(output_index);

        if let Some(delta) = parsed.get("delta").and_then(|v| v.as_str()) {
            if let Some(call) = self.find_call_mut(output_index) {
                call.arguments_buffer.push_str(delta);
                if let Some(obfuscation) = parsed.get("obfuscation").and_then(|v| v.as_str()) {
                    keep_obfuscation(&mut call.last_obfuscation, obfuscation);
                }
                if call.assigned_output_index.is_none() {
                    call.assigned_output_index = Some(assigned_index);
                }
            } else if self.client_call_indices.contains(&output_index) {
                if let Some(written) = self.client_call_arguments_mut(output_index) {
                    written.push_str(delta);
                }
            }
        }
        StreamAction::Forward
    }

    /// Keep streamed arguments on the open client call in case the turn is cut.
    fn client_call_arguments_mut(&mut self, output_index: usize) -> Option<&mut String> {
        let item = self
            .open_items
            .get_mut(output_index)
            .and_then(Value::as_object_mut)?;
        match item
            .entry("arguments")
            .or_insert_with(|| Value::String(String::new()))
        {
            Value::String(arguments) => Some(arguments),
            _ => None,
        }
    }

    fn handle_arguments_done(&mut self, parsed: &Value) -> StreamAction {
        let output_index = extract_output_index(parsed);
        if let Some(output_index) = output_index {
            let assigned_index = self.ensure_output_index(output_index);
            let arguments = parsed.get("arguments").and_then(|v| v.as_str());
            if let Some(call) = self.find_call_mut(output_index) {
                call.lay_closing_arguments(arguments);
                if call.assigned_output_index.is_none() {
                    call.assigned_output_index = Some(assigned_index);
                }
                if call.arguments_buffer.is_empty() {
                    // The closing item may still supply arguments. Suppress this empty
                    // event and defer dispatch until then or the end of the turn.
                    self.waiting_call_indices.push(output_index);
                    return StreamAction::Drop;
                }
            } else if self.client_call_indices.contains(&output_index) {
                // As in `lay_closing_arguments`, streamed arguments take precedence.
                if let (Some(arguments), Some(written)) =
                    (arguments, self.client_call_arguments_mut(output_index))
                {
                    if written.is_empty() {
                        written.push_str(arguments);
                    }
                }
            }
        }

        self.end_arguments(output_index);
        if self.has_closed_calls() {
            StreamAction::ExecuteTools {
                forward_triggering_event: true,
            }
        } else {
            StreamAction::Forward
        }
    }

    pub fn pending_call_at(&self, output_index: usize) -> Option<&FunctionCallInProgress> {
        self.pending_calls
            .iter()
            .find(|c| c.output_index == output_index)
    }

    fn find_call_mut(&mut self, output_index: usize) -> Option<&mut FunctionCallInProgress> {
        self.pending_calls
            .iter_mut()
            .find(|c| c.output_index == output_index)
    }

    fn process_output_delta(&mut self, event: &Value) -> StreamAction {
        let output_index = extract_output_index(event).unwrap_or(0);
        let assigned_index = self.ensure_output_index(output_index);

        let delta = match event.get("delta") {
            Some(d) => d,
            None => return StreamAction::Forward,
        };

        let item_type = delta.get("type").and_then(|v| v.as_str());

        if item_type.is_some_and(is_function_call_type) {
            if self.client_call_indices.contains(&output_index) {
                if let (Some(arguments), Some(written)) = (
                    delta.get("arguments").and_then(Value::as_str),
                    self.client_call_arguments_mut(output_index),
                ) {
                    written.push_str(arguments);
                }
                return StreamAction::Forward;
            }
            let call = self.get_or_create_call(output_index, delta);
            call.assigned_output_index = Some(assigned_index);

            if let Some(call_id) = delta.get("call_id").and_then(|v| v.as_str()) {
                call.call_id = call_id.to_string();
            }
            if let Some(item_id) = delta.get("id").and_then(|v| v.as_str()) {
                call.item_id = Some(item_id.to_string());
            }
            if let Some(name) = delta.get("name").and_then(|v| v.as_str()) {
                call.name.push_str(name);
            }
            if let Some(args) = delta.get("arguments").and_then(|v| v.as_str()) {
                call.arguments_buffer.push_str(args);
            }

            if let Some(obfuscation) = delta.get("obfuscation").and_then(|v| v.as_str()) {
                keep_obfuscation(&mut call.last_obfuscation, obfuscation);
            }

            return StreamAction::Buffer;
        }

        StreamAction::Forward
    }

    fn get_or_create_call(
        &mut self,
        output_index: usize,
        delta: &Value,
    ) -> &mut FunctionCallInProgress {
        if let Some(pos) = self
            .pending_calls
            .iter()
            .position(|c| c.output_index == output_index)
        {
            return &mut self.pending_calls[pos];
        }

        let call_id = delta
            .get("call_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let mut call = FunctionCallInProgress::new(call_id, output_index);
        if let Some(obfuscation) = delta.get("obfuscation").and_then(|v| v.as_str()) {
            keep_obfuscation(&mut call.last_obfuscation, obfuscation);
        }

        self.pending_calls.push(call);
        #[expect(
            clippy::expect_used,
            reason = "just pushed an element; last_mut is infallible"
        )]
        self.pending_calls
            .last_mut()
            .expect("Just pushed to pending_calls, must have at least one element")
    }

    /// End the matching pending call's arguments. With no match, a dispatched or client
    /// index closes nothing. A missing or unknown index cannot identify one call, so
    /// it ends the arguments of every pending call.
    fn end_arguments(&mut self, output_index: Option<usize>) {
        let named = output_index.and_then(|index| {
            self.pending_calls
                .iter()
                .position(|call| call.output_index == index)
        });
        if named.is_none()
            && output_index.is_some_and(|index| {
                self.dispatched_tool_call_indices.contains(&index)
                    || self.client_call_indices.contains(&index)
            })
        {
            return;
        }
        for (position, call) in self.pending_calls.iter_mut().enumerate() {
            if named.is_none_or(|at| at == position) {
                call.arguments_ended = true;
            }
        }
    }

    pub fn has_waiting_calls(&self) -> bool {
        !self.waiting_call_indices.is_empty()
    }

    /// Call where a turn ends (end of stream, an upstream terminal other than
    /// `response.completed`, a stream error): ends the arguments of every call left waiting by
    /// an empty `function_call_arguments.done`, so a named one runs with no arguments. Returns
    /// whether there were waiting calls and a pending call can now go to the tool loop.
    pub fn end_waiting_calls(&mut self) -> bool {
        if self.waiting_call_indices.is_empty() {
            return false;
        }
        for index in std::mem::take(&mut self.waiting_call_indices) {
            if let Some(call) = self.find_call_mut(index) {
                call.arguments_ended = true;
            }
        }
        self.has_closed_calls()
    }

    fn has_closed_calls(&self) -> bool {
        self.pending_calls
            .iter()
            .any(FunctionCallInProgress::is_closed)
    }

    /// Take calls ready for dispatch (see [`FunctionCallInProgress::is_closed`]).
    /// Leave calls with arguments still streaming in `pending_calls`.
    pub fn take_pending_calls(&mut self) -> Vec<FunctionCallInProgress> {
        // Usually each call closes before the next opens, so the whole list can move.
        let closed: Vec<_> = if self
            .pending_calls
            .iter()
            .all(FunctionCallInProgress::is_closed)
        {
            std::mem::take(&mut self.pending_calls)
        } else {
            self.pending_calls
                .extract_if(.., |call| call.is_closed())
                .collect()
        };
        self.dispatched_tool_call_indices
            .extend(closed.iter().map(|call| call.output_index));
        if !self.waiting_call_indices.is_empty() {
            self.waiting_call_indices
                .retain(|index| !closed.iter().any(|call| call.output_index == *index));
        }
        closed
    }

    /// Take all pending calls, even those still streaming arguments. On a cut or stop after
    /// a handoff, the loop closes them as unexecuted.
    pub fn take_half_open_calls(&mut self) -> Vec<FunctionCallInProgress> {
        self.dispatched_tool_call_indices
            .extend(self.pending_calls.iter().map(|call| call.output_index));
        std::mem::take(&mut self.pending_calls)
    }
}

/// Reuse the last obfuscation buffer across deltas.
fn keep_obfuscation(kept: &mut Option<String>, text: &str) {
    match kept.as_mut() {
        Some(buffer) => text.clone_into(buffer),
        None => *kept = Some(text.to_owned()),
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/mcp/tool_handler/tests.rs"]
mod tests;
