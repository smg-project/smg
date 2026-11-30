//! Streaming response accumulator for persisting responses.

use std::{borrow::Cow, collections::HashSet};

use openai_protocol::event_types::{OutputItemEvent, ResponseEvent};
use serde_json::Value;
use tracing::warn;

use super::common::{extract_output_index, get_event_type, parse_sse_block};

/// Helper that parses SSE frames from the OpenAI responses stream and
/// accumulates enough information to persist the final response locally.
pub(crate) struct StreamingResponseAccumulator {
    /// The initial `response.created` payload (if emitted).
    initial_response: Option<Value>,
    /// The final `response.completed` payload (if emitted).
    completed_response: Option<Value>,
    /// Collected output items keyed by the upstream output index, used when
    /// a final response payload is absent and we need to synthesize one.
    output_items: Vec<(usize, Value)>,
    /// The ids of the items taken out of the collected ones: the final
    /// `response.completed` payload lists none of them either.
    taken_item_ids: HashSet<String>,
    /// Captured error payload (if the upstream stream fails midway).
    encountered_error: Option<Value>,
}

impl StreamingResponseAccumulator {
    pub fn new() -> Self {
        Self {
            initial_response: None,
            completed_response: None,
            output_items: Vec::new(),
            taken_item_ids: HashSet::new(),
            encountered_error: None,
        }
    }

    /// Feed the accumulator with the next SSE chunk.
    pub fn ingest_block(&mut self, block: &str) {
        if block.trim().is_empty() {
            return;
        }
        self.process_block(block);
    }

    /// Feed the accumulator one event already split into its name and data
    /// payload; the payload is parsed here.
    pub fn ingest_event(&mut self, event_name: Option<&str>, data: &str) {
        if data.trim().is_empty() {
            return;
        }
        match serde_json::from_str::<Value>(data) {
            Ok(parsed) => self.record_event(event_name, Cow::Owned(parsed)),
            Err(err) => warn!("Failed to parse streaming event JSON: {}", err),
        }
    }

    /// Feed the accumulator one event whose data payload the caller has
    /// parsed already, so a relayed event is parsed once.
    pub fn ingest_parsed(&mut self, event_name: Option<&str>, parsed: &Value) {
        self.record_event(event_name, Cow::Borrowed(parsed));
    }

    /// Consume the accumulator and produce the best-effort final response value.
    pub fn into_final_response(mut self) -> Option<Value> {
        if let Some(mut response) = self.completed_response.take() {
            // An item a caller took and placed itself is not listed again
            // by the upstream's own payload.
            if !self.taken_item_ids.is_empty() {
                if let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) {
                    output.retain(|item| {
                        !item
                            .get("id")
                            .and_then(Value::as_str)
                            .is_some_and(|id| self.taken_item_ids.contains(id))
                    });
                }
            }
            return Some(response);
        }

        self.build_fallback_response()
    }

    /// Whether the stream carried its `response.completed`.
    pub fn is_completed(&self) -> bool {
        self.completed_response.is_some()
    }

    /// Moves the item the stream closed at the upstream output index
    /// `index` out of the collected output items: a caller that places the
    /// item itself does not meet it in the final response again: neither in
    /// the fallback response nor, by its `id`, in the upstream's
    /// `response.completed` payload. Where the stream closed that index
    /// more than once, every such item leaves and the last is returned.
    pub fn take_output_item(&mut self, index: usize) -> Option<Value> {
        let mut taken = None;
        self.output_items.retain_mut(|(closed_at, item)| {
            if *closed_at != index {
                return true;
            }
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                self.taken_item_ids.insert(id.to_string());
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

    /// Record what the final response needs from one parsed event; the
    /// error event's payload is kept whole, so a borrowed one is copied there
    /// and nowhere else.
    fn record_event(&mut self, event_name: Option<&str>, parsed: Cow<'_, Value>) {
        match get_event_type(event_name, &parsed) {
            ResponseEvent::CREATED if self.initial_response.is_none() => {
                if let Some(response) = parsed.get("response") {
                    self.initial_response = Some(response.clone());
                }
            }
            ResponseEvent::COMPLETED => {
                if let Some(response) = parsed.get("response") {
                    self.completed_response = Some(response.clone());
                }
            }
            OutputItemEvent::DONE => {
                if let (Some(index), Some(item)) =
                    (extract_output_index(&parsed), parsed.get("item"))
                {
                    self.output_items.push((index, item.clone()));
                }
            }
            "response.error" => {
                self.encountered_error = Some(parsed.into_owned());
            }
            _ => {}
        }
    }

    fn build_fallback_response(&mut self) -> Option<Value> {
        let mut response = self.initial_response.clone()?;

        if let Some(obj) = response.as_object_mut() {
            obj.insert("status".to_string(), Value::String("completed".to_string()));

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
