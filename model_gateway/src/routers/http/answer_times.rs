//! The times of a worker's HTTP answer from its send, on the clock of the gRPC routers' answers.

use std::time::{Duration, Instant};

use memchr::memmem;
use serde::Deserialize;
use serde_json::Value;

use crate::routers::common::sse::SseDecoder;

/// A worker that shows no text in so many events holds tokens back.
const MAX_EVENTS: u8 = 16;

pub(crate) struct AnswerTimes {
    sent: Instant,
    hides_first_token: bool,
    /// The events still to read for the first token: none once it is seen or given up.
    left: u8,
    events: Option<SseDecoder>,
    first_token: Option<Duration>,
    failed: bool,
}

impl AnswerTimes {
    /// `None` for a route of other answers. One of `/v1/responses` can hold several turns.
    pub(crate) fn sent_now(route: &str, hides_first_token: bool) -> Option<Self> {
        let timed = matches!(
            route,
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/generate"
        );
        timed.then(|| Self {
            sent: Instant::now(),
            hides_first_token,
            left: MAX_EVENTS,
            events: None,
            first_token: None,
            failed: false,
        })
    }

    #[inline(always)]
    pub(crate) fn read(&mut self, chunk: &[u8]) {
        if self.left > 0 && self.search(chunk).is_none() {
            self.left = 0;
        }
    }

    /// `None` ends the search, and its buffer goes.
    fn search(&mut self, chunk: &[u8]) -> Option<()> {
        let mut events = self.events.take().unwrap_or_default();
        events.push(chunk).ok()?;
        while let Some(event) = events.next_frame() {
            let event = event.ok()?;
            self.failed = states_failure(event.data.as_bytes());
            if !event.data.is_empty() {
                self.read_event(&event.decode_data().ok()?)?;
            }
        }
        events.compact();
        self.events = Some(events);
        Some(())
    }

    fn read_event(&mut self, event: &Value) -> Option<()> {
        let choices = event["choices"].as_array().map_or(&[][..], Vec::as_slice);
        let deltas = |name: &str| choices.iter().any(|choice| holds(&choice["delta"][name]));
        let text = deltas("content")
            || deltas("reasoning")
            || deltas("reasoning_content")
            || choices.iter().any(|choice| holds(&choice["text"]))
            || holds(&event["text"])
            || holds(&event["output_ids"]);
        self.first_token = (text && !self.hides_first_token).then(|| self.sent.elapsed());
        self.left -= 1;
        // A worker may write a tool call once it is whole, long behind its first token, and may
        // hold a message's thinking back.
        let done = text || self.failed || deltas("tool_calls") || holds(&event["delta"]);
        (!done && self.left > 0).then_some(())
    }

    /// The first token's time, where the stream shows it, and the whole. `None` for a failure.
    pub(crate) fn ended(self) -> Option<(Option<Duration>, Duration)> {
        (!self.failed).then(|| (self.first_token, self.sent.elapsed()))
    }
}

/// Whether a collected answer, or an event of a stream, says that it failed. Each failure holds one
/// of three words as a JSON string, so only what holds one is parsed for it.
pub(crate) fn states_failure(answer: &[u8]) -> bool {
    let says = |word: &str| memmem::find(answer, word.as_bytes()).is_some();
    if !(says("\"error\"") || says("\"abort\"") || says("\"failed\"")) {
        return false;
    }
    let batch = serde_json::from_slice::<Vec<Said>>(answer);
    let said = batch.or_else(|_| serde_json::from_slice(answer).map(|one| vec![one]));
    said.map_or(true, |said| said.iter().any(Said::fails))
}

/// What an answer, an event, a choice or a `meta_info` says of its end.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Said {
    error: Value,
    object: Value,
    r#type: Value,
    finish_reason: Value,
    meta_info: Option<Box<Said>>,
    choices: Option<Vec<Said>>,
}

impl Said {
    fn fails(&self) -> bool {
        let reason = &self.finish_reason;
        let reason = reason.as_str().or_else(|| reason["type"].as_str());
        matches!(reason, Some("error" | "abort" | "failed"))
            || self.object == "error"
            || self.r#type == "error"
            || holds(&self.error)
            || self.meta_info.iter().any(|info| info.fails())
            || self.choices.iter().flatten().any(Self::fails)
    }
}

fn holds(member: &Value) -> bool {
    !member.is_null() && *member != "" && member.as_array().is_none_or(|items| !items.is_empty())
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/answer_times/tests.rs"]
mod tests;
