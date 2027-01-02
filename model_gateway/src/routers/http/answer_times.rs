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
    ended: Option<Duration>,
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
            ended: None,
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

    pub(crate) fn stop(&mut self) {
        self.ended = Some(self.sent.elapsed());
    }

    /// The first token's time, where the stream shows it, and the whole. `None` for a failure.
    pub(crate) fn ended(self) -> Option<(Option<Duration>, Duration)> {
        (!self.failed).then(|| {
            (
                self.first_token,
                self.ended.unwrap_or_else(|| self.sent.elapsed()),
            )
        })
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
    let mut de = Scan {
        rest: answer,
        ..Default::default()
    };
    Shape::Top
        .deserialize(&mut de)
        .and_then(|failed| or_fail(de.ws().is_none().then_some(failed)))
        .unwrap_or(true)
}

const RAW_SENTINEL: &str = "$serde_json::private::RawValue";
const BUF: usize = RAW_SENTINEL.len();
const _: () = assert!("error".len() <= BUF && "object".len() <= BUF && "type".len() <= BUF);
const _: () = assert!("abort".len() <= BUF && "failed".len() <= BUF && "choices".len() <= BUF);
const _: () = assert!("meta_info".len() <= BUF && "finish_reason".len() <= BUF);
type Res<T> = Result<T, de::value::Error>;
fn or_fail<T>(opt: Option<T>) -> Res<T> {
    opt.ok_or_else(|| de::Error::custom(""))
}
fn hex(rest: &mut &[u8]) -> Option<u16> {
    *rest = rest.strip_prefix(b"\\u")?;
    let digits = rest.split_off(..4).filter(|w| w[0].is_ascii_hexdigit())?;
    u16::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
}
/// Validates a JSON string in place; strings past `BUF` visit `"*"`, so every matched literal fits.
fn scan_str<'b>(rest: &mut &[u8], buf: &'b mut [u8; BUF]) -> Option<&'b str> {
    let (mut s, mut len, mut out) = (rest.strip_prefix(b"\"")?, 0, [0; 4]);
    loop {
        let at = s.iter().position(|&b| b < 32 || b == b'"' || b == b'\\')?;
        let piece = if at > 0 {
            std::str::from_utf8(s.split_off(..at)?).ok()?
        } else if let Some(after) = s.strip_prefix(b"\"") {
            *rest = after;
            return std::str::from_utf8(buf.get(..len).unwrap_or(b"*")).ok();
        } else if let Some(i) = memchr::memchr(*s.strip_prefix(b"\\")?.first()?, b"\"\\/bfnrt") {
            s = &s[2..];
            &"\"\\/\x08\x0c\n\r\t"[i..=i]
        } else {
            let hi = hex(&mut s)?;
            let pair = [hi, if hi >> 10 == 0x36 { hex(&mut s)? } else { 0 }];
            char::decode_utf16(pair).next()?.ok()?.encode_utf8(&mut out)
        };
        let dst = buf.get_mut(len..len + piece.len()).unwrap_or(&mut []);
        dst.copy_from_slice(&piece.as_bytes()[..dst.len()]);
        len = (len + piece.len()).min(BUF + 1);
    }
}
/// Streaming JSON reader; `depth` mirrors serde_json's limit of 128, `first` omits a leading comma.
#[derive(Default)]
struct Scan<'a> {
    rest: &'a [u8],
    depth: u8,
    first: bool,
    skip: Vec<u8>,
}
impl<'a> Scan<'a> {
    fn ws(&mut self) -> Option<u8> {
        let s = self.rest;
        self.rest = &s[s.iter().take_while(|b| b" \n\t\r".contains(b)).count()..];
        self.rest.first().copied()
    }
    fn take<T: Deserialize<'a>>(&mut self) -> Res<()> {
        let mut it = serde_json::Deserializer::from_slice(self.rest).into_iter::<T>();
        or_fail(it.next().and_then(Result::ok)).map(|_| self.rest = &self.rest[it.byte_offset()..])
    }
    fn nest<T>(&mut self, open: u8, end: u8, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        let rest = or_fail((self.depth < 127 && self.ws() == Some(open)).then(|| &self.rest[1..]))?;
        let prev = (self.depth, std::mem::replace(&mut self.first, true));
        (self.rest, self.depth) = (rest, self.depth + 1);
        let out = f(self)?;
        (self.depth, self.first) = prev;
        or_fail((self.ws() == Some(end)).then(|| self.rest = &self.rest[1..])).map(|()| out)
    }
    fn next<T: DeserializeSeed<'a>>(&mut self, end: u8, key: bool, s: T) -> Res<Option<T::Value>> {
        let (peek, first) = (or_fail(self.ws())?, std::mem::take(&mut self.first));
        if peek == end {
            return Ok(None);
        }
        let raw = self.rest;
        self.rest = or_fail(first.then_some(raw).or_else(|| raw.strip_prefix(b",")))?;
        or_fail(self.ws().filter(|&b| b != end && (!key || b == b'"')))?;
        s.deserialize(self).map(Some)
    }
}
impl<'de> Deserializer<'de> for &mut Scan<'de> {
    type Error = de::value::Error;
    fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Res<V::Value> {
        match or_fail(self.ws())? {
            b'"' => v.visit_str(or_fail(scan_str(&mut self.rest, &mut [0; BUF]))?),
            b'[' => self.deserialize_seq(v),
            b'{' => self.deserialize_map(v),
            b'n' => self.take::<Value>().and_then(|()| v.visit_unit()),
            _ => self.take::<Value>().and_then(|()| v.visit_bool(true)),
        }
    }
    fn deserialize_seq<V: Visitor<'de>>(self, v: V) -> Res<V::Value> {
        self.nest(b'[', b']', |sub| v.visit_seq(sub))
    }
    fn deserialize_map<V: Visitor<'de>>(self, v: V) -> Res<V::Value> {
        self.nest(b'{', b'}', |sub| v.visit_map(sub))
    }
    fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Res<V::Value> {
        match self.ws() {
            Some(b'n') => self.take::<Value>().and_then(|()| v.visit_none()),
            _ => v.visit_some(self),
        }
    }
    /// Skips a value as serde_json's `ignore_value` does, with frames past the 64 in `buf` in the
    /// reused `self.skip` (empty while `depth <= 64`); `after` means a `,` or the closer comes next.
    fn deserialize_ignored_any<V: Visitor<'de>>(self, v: V) -> Res<V::Value> {
        let (mut buf, mut depth) = ([0u8; 64], 0usize);
        self.skip.clear();
        loop {
            let mut after = true;
            if let Some(b @ (b'[' | b'{')) = self.ws() {
                let ov = &mut self.skip;
                buf.get_mut(depth).map_or_else(|| ov.push(b), |s| *s = b);
                (depth, self.rest, after) = (depth + 1, &self.rest[1..], false);
            } else {
                self.take::<IgnoredAny>()?;
            }
            while let Some(i) = depth.checked_sub(1) {
                let top = self.skip.last().copied().unwrap_or_else(|| buf[i]);
                if !matches!((top, or_fail(self.ws())?), (b'[', b']') | (b'{', b'}')) {
                    let s = self.rest;
                    self.rest = or_fail((!after).then_some(s).or_else(|| s.strip_prefix(b",")))?;
                    if top == b'{' {
                        or_fail((self.ws() == Some(b'"')).then_some(()))?;
                        self.take::<IgnoredAny>()?;
                        or_fail((self.ws() == Some(b':')).then(|| self.rest = &self.rest[1..]))?;
                    }
                    break;
                }
                (self.rest, depth, after) = (&self.rest[1..], i, true);
                self.skip.truncate(i.saturating_sub(buf.len()));
            }
            if depth == 0 {
                return v.visit_unit();
            }
        }
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf unit unit_struct newtype_struct tuple tuple_struct struct enum identifier
    }
}
impl<'a> SeqAccess<'a> for Scan<'a> {
    type Error = de::value::Error;
    fn next_element_seed<T: DeserializeSeed<'a>>(&mut self, seed: T) -> Res<Option<T::Value>> {
        self.next(b']', false, seed)
    }
}
impl<'a> MapAccess<'a> for Scan<'a> {
    type Error = de::value::Error;
    fn next_key_seed<K: DeserializeSeed<'a>>(&mut self, seed: K) -> Res<Option<K::Value>> {
        self.next(b'}', true, seed)
    }
    fn next_value_seed<V: DeserializeSeed<'a>>(&mut self, seed: V) -> Res<V::Value> {
        or_fail((self.ws() == Some(b':')).then(|| self.rest = &self.rest[1..]))?;
        seed.deserialize(self)
    }
}

/// Streamed JSON structure shapes for `states_failure`; `bool` means "states a failure".
#[derive(Clone, Copy)]
enum Shape {
    Top,
    Object,
    Seq,
}

impl<'de> DeserializeSeed<'de> for Shape {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        match self {
            Self::Top => d.deserialize_any(self),
            Self::Object => d.deserialize_map(self),
            Self::Seq => d.deserialize_seq(self),
        }
    }
}

impl<'de> Visitor<'de> for Shape {
    type Value = bool;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON object or array of objects")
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
        while let Some(key) = map.next_key::<Key>()? {
            match key {
                Key::Error => {
                    mark(0, "error")?;
                    failed |= map.next_value_seed(Check::Holds)?;
                }
                Key::Object => {
                    mark(1, "object")?;
                    failed |= map.next_value_seed(Check::IsError)?;
                }
                Key::Type => {
                    mark(2, "type")?;
                    failed |= map.next_value_seed(Check::IsError)?;
                }
                Key::FinishReason => {
                    mark(3, "finish_reason")?;
                    failed |= map.next_value_seed(Check::FailReason)?;
                }
                Key::MetaInfo => {
                    mark(4, "meta_info")?;
                    failed |= map.next_value_seed(Opt(Self::Object))?;
                }
                Key::Choices => {
                    mark(5, "choices")?;
                    failed |= map.next_value_seed(Opt(Self::Seq))?;
                }
                Key::Other | Key::RawSentinel => {
                    // Matches the reference derive, which skips unknown fields with `IgnoredAny`.
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(failed)
    }
}

/// Optional wrapper around `Shape` that accepts JSON `null` as `false`.
#[derive(Clone, Copy)]
struct Opt(Shape);

impl<'de> DeserializeSeed<'de> for Opt {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        d.deserialize_option(self)
    }
}

impl<'de> Visitor<'de> for Opt {
    type Value = bool;
    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("null or a JSON object or array")
    }
    fn visit_none<E>(self) -> Result<bool, E> {
        Ok(false)
    }
    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        self.0.deserialize(d)
    }
}

/// Classifies JSON object keys inspected by `states_failure` without allocating a `String`.
enum Key {
    Error,
    Object,
    Type,
    FinishReason,
    MetaInfo,
    Choices,
    RawSentinel,
    Other,
}

impl<'de> Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = Key;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object key")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "error" => Key::Error,
                    "object" => Key::Object,
                    "type" => Key::Type,
                    "finish_reason" => Key::FinishReason,
                    "meta_info" => Key::MetaInfo,
                    "choices" => Key::Choices,
                    RAW_SENTINEL => Key::RawSentinel,
                    _ => Key::Other,
                })
            }
        }
        d.deserialize_identifier(V)
    }
}

/// Checks applied to a streamed JSON value without materializing it; `bool` means "states a failure".
#[derive(Clone, Copy)]
enum Check {
    Holds,
    IsError,
    FailReason,
    ReasonType,
    /// Parses discarded children as `Value` does, so any value `Value` refuses fails the body.
    Skip,
}

impl<'de> DeserializeSeed<'de> for Check {
    type Value = bool;
    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<bool, D::Error> {
        d.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Check {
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
            Self::FailReason | Self::ReasonType => matches!(v, "error" | "abort" | "failed"),
            Self::Skip => false,
        })
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<bool, A::Error> {
        let first = seq.next_element_seed(Self::Skip)?.is_some();
        while seq.next_element_seed(Self::Skip)?.is_some() {}
        Ok(matches!(self, Self::Holds) && first)
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<bool, A::Error> {
        let mut failed = matches!(self, Self::Holds);
        let mut first = true;
        while let Some(key) = map.next_key::<Key>()? {
            if first && matches!(key, Key::RawSentinel) {
                return Err(de::Error::custom("raw value sentinel"));
            }
            first = false;
            if matches!((self, key), (Self::FailReason, Key::Type)) {
                failed = map.next_value_seed(Self::ReasonType)?;
            } else {
                map.next_value_seed(Self::Skip)?;
            }
        }
        Ok(failed)
    }
}

fn holds(member: &Value) -> bool {
    !member.is_null() && *member != "" && member.as_array().is_none_or(|items| !items.is_empty())
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/answer_times/tests.rs"]
mod tests;
