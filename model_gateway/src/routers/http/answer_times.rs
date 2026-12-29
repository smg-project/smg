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
    /// True for messages too, as their thinking can be held back. No event is read for output then.
    hides_first_token: bool,
    /// The events still to search, for the first token or a failure: none once the search ends.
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
            hides_first_token: hides_first_token || route == "/v1/messages",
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
    fn search(&mut self, mut chunk: &[u8]) -> Option<()> {
        let mut events = self.events.take().unwrap_or_default();
        while !chunk.is_empty() {
            events.push_part(&mut chunk).ok()?;
            while let Some(event) = events.next_frame().transpose().ok()? {
                self.failed = event.event_type.as_deref() == Some("error")
                    || states_failure(event.data.as_bytes());
                let output = !self.hides_first_token && !event.data.is_empty();
                let done = self.failed || output && self.shows_output(&event.decode_data().ok()?);
                self.left -= 1;
                (!done && self.left > 0).then_some(())?;
            }
        }
        events.compact();
        self.events = Some(events);
        Some(())
    }

    fn shows_output(&mut self, event: &Value) -> bool {
        let choices = event["choices"].as_array().map_or(&[][..], Vec::as_slice);
        let deltas = |name: &str| choices.iter().any(|choice| holds(&choice["delta"][name]));
        let written = ["content", "reasoning", "reasoning_content"];
        let text = written.into_iter().any(deltas)
            || choices.iter().any(|choice| holds(&choice["text"]))
            || holds(&event["text"])
            || holds(&event["output_ids"]);
        self.first_token = text.then(|| self.sent.elapsed());
        // A worker may write a tool call once it is whole, long behind its first token.
        text || deltas("tool_calls")
    }

    /// The first token's time, where the stream shows it, and the whole. `None` for a failure.
    pub(crate) fn ended(self) -> Option<(Option<Duration>, Duration)> {
        (!self.failed).then(|| (self.first_token, self.sent.elapsed()))
    }
}

/// Whether a collected answer, or an event of a stream, says that it failed. Each failure holds one
/// of three words as a JSON string, or a letter of it as an escape, so little else is parsed.
pub(crate) fn states_failure(answer: &[u8]) -> bool {
    let marks = ["\"error\"", "\"abort\"", "\"failed\"", "\\u006", "\\u007"];
    let marked = |mark: &str| memmem::find(answer, mark.as_bytes()).is_some();
    if !marks.into_iter().any(marked) {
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
