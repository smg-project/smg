//! The times of a worker's HTTP answer from its send, on the clock of the gRPC routers' answers.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// A worker that shows no text in so many events holds tokens back.
const MAX_EVENTS: u8 = 16;
const MAX_LINE_BYTES: usize = 1 << 20;

pub(crate) struct AnswerTimes {
    sent: Instant,
    hides_reasoning: bool,
    /// The events still to read for the first token: none once it is seen or given up.
    left: u8,
    line: Vec<u8>,
    first_token: Option<Duration>,
    failed: bool,
}

impl AnswerTimes {
    /// `None` for a route of other answers. One of `/v1/responses` can hold several turns.
    pub(crate) fn sent_now(route: &str, hides_reasoning: bool) -> Option<Self> {
        let timed = matches!(
            route,
            "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/generate"
        );
        timed.then(|| Self {
            sent: Instant::now(),
            hides_reasoning,
            left: MAX_EVENTS,
            line: Vec::new(),
            first_token: None,
            failed: false,
        })
    }

    #[inline(always)]
    pub(crate) fn read(&mut self, mut chunk: &[u8]) {
        while self.left > 0 {
            let Some(end) = memchr::memchr2(b'\n', b'\r', chunk) else {
                self.line.extend_from_slice(chunk);
                if self.line.len() > MAX_LINE_BYTES {
                    (self.left, self.line) = (0, Vec::new());
                }
                return;
            };
            self.line.extend_from_slice(&chunk[..end]);
            chunk = &chunk[end + 1..];
            if let Some(event) = self.line.strip_prefix(b"data:") {
                self.read_event(&serde_json::from_slice(event).unwrap_or_default());
            }
            self.line.clear();
        }
    }

    fn read_event(&mut self, event: &Value) {
        let holds = |member: &Value| ![Value::Null, json!(""), json!([])].contains(member);
        let choices = event["choices"].as_array().map_or(&[][..], Vec::as_slice);
        let deltas = |name: &str| choices.iter().any(|choice| holds(&choice["delta"][name]));
        let text = deltas("content")
            || deltas("reasoning")
            || deltas("reasoning_content")
            || choices.iter().any(|choice| holds(&choice["text"]))
            || holds(&event["text"])
            || holds(&event["output_ids"]);
        self.first_token = (text && !self.hides_reasoning).then(|| self.sent.elapsed());
        self.failed = holds(&event["error"]) || event["object"] == "error";
        // A worker may write a tool call once it is whole, long behind its first token.
        let done = text || self.failed || event.is_null() || deltas("tool_calls");
        self.left = if done { 0 } else { self.left - 1 };
    }

    /// The first token's time, where the stream shows it, and the whole. `None` for an error.
    pub(crate) fn ended(self) -> Option<(Option<Duration>, Duration)> {
        (!self.failed).then(|| (self.first_token, self.sent.elapsed()))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/answer_times/tests.rs"]
mod tests;
