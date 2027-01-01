use std::{borrow::Cow, collections::HashSet};

use openai_protocol::event_types::{OutputItemEvent, ResponseEvent};
use serde::Deserialize;
use serde_json::Value;
use tracing::warn;

use super::common::{extract_output_index, get_event_type, parse_sse_block};

#[cfg(test)]
thread_local! {
    static DOM_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Deserialize)]
struct EventTypeProbe<'a> {
    #[serde(rename = "type", default, borrow)]
    event_type: Option<&'a str>,
}

enum TrackedEvent {
    Created,
    Completed,
    ItemDone,
    Error,
}

fn take_field(parsed: &mut Cow<'_, Value>, key: &str) -> Option<Value> {
    match parsed {
        Cow::Owned(value) => value.get_mut(key).map(Value::take),
        Cow::Borrowed(value) => value.get(key).cloned(),
    }
}

pub(crate) struct StreamingResponseAccumulator {
    initial_response: Option<Value>,
    completed_response: Option<Value>,
    output_items: Vec<(usize, Value)>,
    taken_item_ids: HashSet<String>,
    taken_calls_without_id: Vec<(String, String)>,
    taken_items_by_place: Vec<(Option<String>, usize)>,
    unfinished_outcome: serde_json::Map<String, Value>,
    encountered_error: Option<Value>,
}

impl StreamingResponseAccumulator {
    pub fn new() -> Self {
        Self {
            initial_response: None,
            completed_response: None,
            output_items: Vec::new(),
            taken_item_ids: HashSet::new(),
            taken_calls_without_id: Vec::new(),
            taken_items_by_place: Vec::new(),
            unfinished_outcome: serde_json::Map::new(),
            encountered_error: None,
        }
    }

    pub fn ingest_block(&mut self, block: &str) {
        if block.trim().is_empty() {
            return;
        }
        self.process_block(block);
    }

    /// Ingest an unterminated EOF remainder, validating its JSON even for untracked event names
    /// since the passthrough rewriter never sees it.
    pub fn ingest_remaining_block(&mut self, block: &str) {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            return;
        }
        let (event_name, data) = parse_sse_block(trimmed);
        if data.trim().is_empty() {
            return;
        }
        match serde_json::from_str::<Value>(&data) {
            Ok(parsed) => self.record_event(event_name, Cow::Owned(parsed)),
            Err(err) => warn!("Failed to parse streaming event JSON: {err}"),
        }
    }

    pub fn ingest_event(&mut self, event_name: Option<&str>, data: &str) {
        if data.trim().is_empty() {
            return;
        }
        match event_name {
            Some(name) if self.tracked_event(name).is_none() => return,
            None => {
                if let Ok(probe) = serde_json::from_str::<EventTypeProbe>(data) {
                    if !probe
                        .event_type
                        .is_some_and(|t| self.tracked_event(t).is_some())
                    {
                        return;
                    }
                }
            }
            Some(_) => {}
        }
        #[cfg(test)]
        DOM_PARSES.set(DOM_PARSES.get() + 1);
        match serde_json::from_str::<Value>(data) {
            Ok(parsed) => self.record_event(event_name, Cow::Owned(parsed)),
            Err(err) => warn!("Failed to parse streaming event JSON: {}", err),
        }
    }

    /// Record an event whose data the relay has already parsed.
    pub fn ingest_parsed(&mut self, event_name: Option<&str>, parsed: &Value) {
        self.record_event(event_name, Cow::Borrowed(parsed));
    }

    /// The final response: the upstream's completed one, else one built from the events seen;
    /// `None` when no response was created.
    pub fn into_final_response(mut self) -> Option<Value> {
        if let Some(mut response) = self.completed_response.take() {
            if !self.taken_item_ids.is_empty()
                || !self.taken_calls_without_id.is_empty()
                || !self.taken_items_by_place.is_empty()
            {
                if let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) {
                    let mut place = 0;
                    output.retain(|item| {
                        let taken = self.is_taken(item, place);
                        place += 1;
                        !taken
                    });
                }
            }
            return Some(response);
        }

        self.build_fallback_response()
    }

    /// Match the keys recorded by [`Self::take_output_item`] in the same order.
    fn is_taken(&self, item: &Value, place: usize) -> bool {
        let text = |key: &str| item.get(key).and_then(Value::as_str);
        match text("id") {
            Some(id) => self.taken_item_ids.contains(id),
            None => match text("type").zip(text("call_id")) {
                Some((item_type, call_id)) => {
                    self.taken_calls_without_id
                        .iter()
                        .any(|(taken_type, taken_call)| {
                            taken_type == item_type && taken_call == call_id
                        })
                }
                None => self
                    .taken_items_by_place
                    .iter()
                    .any(|(taken_type, taken_at)| {
                        *taken_at == place && taken_type.as_deref() == text("type")
                    }),
            },
        }
    }

    /// A supplied status overrides the `completed` default.
    pub fn keep_unfinished_outcome(&mut self, event: &Value) {
        let Some(response) = event.get("response") else {
            return;
        };
        for key in ["status", "incomplete_details", "error"] {
            if let Some(value) = response.get(key) {
                self.unfinished_outcome
                    .insert(key.to_string(), value.clone());
            }
        }
    }

    /// Drop the kept unfinished outcome, so a response built from the events reads `completed`.
    pub fn without_unfinished_outcome(mut self) -> Self {
        self.unfinished_outcome.clear();
        self
    }

    pub fn is_completed(&self) -> bool {
        self.completed_response.is_some()
    }

    /// A taken item is left out of the final response, matched by `id`, else type and `call_id`
    /// (function calls may lack an `id`), else type and position: the upstream output index must
    /// agree with the final list position.
    pub fn take_output_item(&mut self, index: usize) -> Option<Value> {
        let mut taken = None;
        self.output_items.retain_mut(|(closed_at, item)| {
            if *closed_at != index {
                return true;
            }
            let text = |key: &str| item.get(key).and_then(Value::as_str);
            if let Some(id) = text("id") {
                self.taken_item_ids.insert(id.to_string());
            } else if let Some((item_type, call_id)) = text("type").zip(text("call_id")) {
                self.taken_calls_without_id
                    .push((item_type.to_string(), call_id.to_string()));
            } else {
                self.taken_items_by_place
                    .push((text("type").map(str::to_string), index));
            }
            taken = Some(item.take());
            false
        });
        taken
    }

    pub fn encountered_error(&self) -> Option<&Value> {
        self.encountered_error.as_ref()
    }

    pub fn original_response_id(&self) -> Option<&str> {
        self.initial_response
            .as_ref()
            .and_then(|response| response.get("id"))
            .and_then(|id| id.as_str())
    }

    fn process_block(&mut self, block: &str) {
        let trimmed = block.trim();
        if trimmed.is_empty() {
            return;
        }

        let (event_name, data) = parse_sse_block(trimmed);
        self.ingest_event(event_name, &data);
    }

    fn tracked_event(&self, event_type: &str) -> Option<TrackedEvent> {
        match event_type {
            ResponseEvent::CREATED if self.initial_response.is_none() => {
                Some(TrackedEvent::Created)
            }
            ResponseEvent::COMPLETED => Some(TrackedEvent::Completed),
            OutputItemEvent::DONE => Some(TrackedEvent::ItemDone),
            "response.error" => Some(TrackedEvent::Error),
            _ => None,
        }
    }

    fn record_event(&mut self, event_name: Option<&str>, mut parsed: Cow<'_, Value>) {
        let Some(tracked) = self.tracked_event(get_event_type(event_name, &parsed)) else {
            return;
        };
        match tracked {
            TrackedEvent::Created => {
                if let Some(response) = take_field(&mut parsed, "response") {
                    self.initial_response = Some(response);
                }
            }
            TrackedEvent::Completed => {
                if let Some(response) = take_field(&mut parsed, "response") {
                    self.completed_response = Some(response);
                }
            }
            TrackedEvent::ItemDone => {
                if let Some(index) = extract_output_index(&parsed) {
                    if let Some(item) = take_field(&mut parsed, "item") {
                        self.output_items.push((index, item));
                    }
                }
            }
            TrackedEvent::Error => {
                self.encountered_error = Some(parsed.into_owned());
            }
        }
    }

    fn build_fallback_response(&mut self) -> Option<Value> {
        let mut response = self.initial_response.take()?;

        if let Some(obj) = response.as_object_mut() {
            obj.insert("status".to_string(), Value::String("completed".to_string()));
            obj.append(&mut self.unfinished_outcome);

            self.output_items.sort_by_key(|(index, _)| *index);
            let outputs: Vec<Value> = std::mem::take(&mut self.output_items)
                .into_iter()
                .map(|(_, item)| item)
                .collect();
            obj.insert("output".to_string(), Value::Array(outputs));
        }

        Some(response)
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/openai/responses/accumulator/tests.rs"]
mod tests;
