//! The times of a worker's HTTP answer from its send, on the clock of the gRPC routers' answers.

use std::{
    fmt,
    time::{Duration, Instant},
};

use memchr::memmem;
use serde::{
    de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor},
    Deserialize,
};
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
    let mut de = serde_json::Deserializer::from_slice(answer);
    Shape::Top
        .deserialize(&mut de)
        .and_then(|failed| de.end().map(|()| failed))
        .unwrap_or(true)
}

/// Streamed JSON structure shapes for `states_failure` without materializing objects or arrays.
#[derive(Clone, Copy)]
enum Shape {
    Top,
    Object,
    Seq,
    OptObject,
    OptSeq,
}

impl<'de> DeserializeSeed<'de> for Shape {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        match self {
            Self::Top => d.deserialize_any(self),
            Self::Object => d.deserialize_map(self),
            Self::Seq => d.deserialize_seq(self),
            Self::OptObject | Self::OptSeq => d.deserialize_option(self),
        }
    }
}

impl<'de> Visitor<'de> for Shape {
    type Value = bool;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object or array of objects")
    }
    fn visit_none<E>(self) -> Result<bool, E> {
        Ok(false)
    }
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        match self {
            Self::OptObject => Self::Object.deserialize(d),
            Self::OptSeq => Self::Seq.deserialize(d),
            _ => Err(de::Error::custom("unexpected option")),
        }
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let mut failed = false;
        while let Some(item) = seq.next_element_seed(Self::Object)? {
            failed |= item;
        }
        Ok(failed)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        let mut failed = false;
        let mut seen: u8 = 0;
        let mut mark = |bit: u8, name: &'static str| -> Result<(), A::Error> {
            if seen & (1 << bit) != 0 {
                return Err(de::Error::duplicate_field(name));
            }
            seen |= 1 << bit;
            Ok(())
        };
        while let Some(key) = map.next_key::<SaidKey>()? {
            match key {
                SaidKey::Error => {
                    mark(0, "error")?;
                    failed |= map.next_value_seed(ValueKind::Holds)?;
                }
                SaidKey::Object => {
                    mark(1, "object")?;
                    failed |= map.next_value_seed(ValueKind::IsError)?;
                }
                SaidKey::Type => {
                    mark(2, "type")?;
                    failed |= map.next_value_seed(ValueKind::IsError)?;
                }
                SaidKey::FinishReason => {
                    mark(3, "finish_reason")?;
                    failed |= map.next_value_seed(ValueKind::FailReason)?;
                }
                SaidKey::MetaInfo => {
                    mark(4, "meta_info")?;
                    failed |= map.next_value_seed(Self::OptObject)?;
                }
                SaidKey::Choices => {
                    mark(5, "choices")?;
                    failed |= map.next_value_seed(Self::OptSeq)?;
                }
                SaidKey::Other => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(failed)
    }
}

enum SaidKey {
    Error,
    Object,
    Type,
    FinishReason,
    MetaInfo,
    Choices,
    Other,
}

impl<'de> Deserialize<'de> for SaidKey {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = SaidKey;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "error" => SaidKey::Error,
                    "object" => SaidKey::Object,
                    "type" => SaidKey::Type,
                    "finish_reason" => SaidKey::FinishReason,
                    "meta_info" => SaidKey::MetaInfo,
                    "choices" => SaidKey::Choices,
                    _ => SaidKey::Other,
                })
            }
        }
        d.deserialize_identifier(V)
    }
}

#[derive(Clone, Copy)]
enum ValueKind {
    Holds,
    IsError,
    FailReason,
    FailReasonStr,
}

impl<'de> DeserializeSeed<'de> for ValueKind {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for ValueKind {
    type Value = bool;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }
    fn visit_unit<E>(self) -> Result<bool, E> {
        Ok(false)
    }
    fn visit_bool<E>(self, _: bool) -> Result<bool, E> {
        Ok(matches!(self, Self::Holds))
    }
    fn visit_i64<E>(self, _: i64) -> Result<bool, E> {
        Ok(matches!(self, Self::Holds))
    }
    fn visit_u64<E>(self, _: u64) -> Result<bool, E> {
        Ok(matches!(self, Self::Holds))
    }
    fn visit_f64<E>(self, _: f64) -> Result<bool, E> {
        Ok(matches!(self, Self::Holds))
    }
    fn visit_str<E>(self, v: &str) -> Result<bool, E> {
        Ok(match self {
            Self::Holds => !v.is_empty(),
            Self::IsError => v == "error",
            Self::FailReason | Self::FailReasonStr => matches!(v, "error" | "abort" | "failed"),
        })
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let first = seq.next_element::<IgnoredAny>()?.is_some();
        while seq.next_element::<IgnoredAny>()?.is_some() {}
        Ok(matches!(self, Self::Holds) && first)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        if matches!(self, Self::FailReason) {
            let mut failed = false;
            while let Some(key) = map.next_key::<SaidKey>()? {
                if matches!(key, SaidKey::Type) {
                    failed = map.next_value_seed(Self::FailReasonStr)?;
                } else {
                    map.next_value::<IgnoredAny>()?;
                }
            }
            return Ok(failed);
        }
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(matches!(self, Self::Holds))
    }
}

fn holds(member: &Value) -> bool {
    !member.is_null() && *member != "" && member.as_array().is_none_or(|items| !items.is_empty())
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/answer_times/tests.rs"]
mod tests;
