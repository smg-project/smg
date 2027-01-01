//! Re-slice single-choice chat deltas when the requested model's `Wire::rechunk_policy`
//! sets size limits, as MiniMax does. Engines may send one token per event or all tool
//! arguments at once. HTTP drives [`SseRechunker`] inline and gRPC uses `rechunk_stream`.
//!
//! - Buffer `reasoning_content`, `reasoning`, `content` and tool-call `arguments` under
//!   [`RechunkPolicy`]. Both relays show each synthesized slice to [`DeltaObserver`]
//!   before writing it. The default [`NoopObserver`] accepts every slice.
//! - Frames forwarded intact bypass the observer. Frames without a `data:` line
//!   (including keep-alive comments) pass through without flushing. Flush before
//!   forwarding mixed or multiline data frames, data that fails to parse as a JSON
//!   object, or events with non-null choice metadata such as `logprobs`.
//! - Flush and switch to passthrough for a single-line `data: [DONE]` frame,
//!   multiple choices, a nonzero `u64` choice index or an unterminated frame over
//!   `MAX_FRAME_BYTES`. If the observer returns [`Verdict::Terminate`] during any
//!   flush, its error ends the stream instead.

use std::{borrow::Cow, collections::BTreeMap, fmt, pin::Pin, time::Duration};

use bytes::Bytes;
use futures::{Stream, StreamExt};
use serde::{
    de::{self, MapAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::value::RawValue;

/// Sizes are in characters. A cut leaves zero or at least `min_tail_chars`, reserving a tail for
/// closing punctuation that may arrive alone after a pause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RechunkPolicy {
    pub slice_chars: usize,
    pub emit_threshold: usize,
    pub min_tail_chars: usize,
    pub flush: FlushTiming,
}

/// `Idle` counts silence from the last chunk. Under `Deadline`, arrivals and cuts do not reset an
/// ongoing wait; once a cut or flush ends it, newly eligible text starts a new wait, even within
/// the same chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushTiming {
    Idle(Duration),
    /// Requires `min_tail_chars > 0`, or empty buffers can repeatedly trigger an expired timer.
    Deadline {
        after: Duration,
        /// Must be at least `after`. Never releases tool arguments.
        tiny_after: Duration,
    },
}

/// An unterminated frame longer than this is forwarded as it comes.
pub(crate) const MAX_FRAME_BYTES: usize = 1 << 20;

const PAYLOAD_FIELDS: [&str; 3] = ["reasoning_content", "reasoning", "content"];

/// Emit the rendered prompt (`return_prompt_text`) once with its event or its opening
/// half. Repeating it on synthesized slices would duplicate the payload.
const PROMPT_TEXT: &str = "prompt_text";

/// Re-chunks one SSE stream's text deltas: the caller feeds it the body chunks in order and
/// forwards the bytes it returns.
pub struct SseRechunker<O = NoopObserver> {
    policy: RechunkPolicy,
    partial: Vec<u8>,
    scanned: usize,
    envelope: Envelope,
    scratch: Vec<u8>,
    fields: [Pending; PAYLOAD_FIELDS.len()],
    tool_args: BTreeMap<Option<u64>, Pending>,
    /// Flush the last slot before switching buffers to preserve stream order.
    last: Option<Slot>,
    waits: u64,
    role_sent: bool,
    passthrough: bool,
    forwarded_unknown: usize,
    observer: O,
    stopped: Option<StreamStop>,
    ended: bool,
}

/// Cache the character count to avoid rescanning. Drain the emitted prefix only on
/// the next append. Moving the tail on each cut would make a large delta quadratic.
#[derive(Default)]
struct Pending {
    text: String,
    start: usize,
    chars: usize,
    /// Text fields return to the normal threshold on their first cut or flush.
    text_threshold: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Field(usize),
    /// Keep a missing tool index absent so fragments are not attributed to call 0.
    ToolArgs(Option<u64>),
}

/// One observer per stream, called in client order on the relay task. A slow observer
/// holds up the slice and the bounded channel behind it without losing the slice.
pub trait DeltaObserver {
    /// Called once when the stream opens, before any slice.
    fn open(&mut self) {}

    /// Decides whether this slice is emitted; called before any of its bytes are written.
    fn on_slice(&mut self, slice: DeltaSlice<'_>) -> Verdict;

    /// Relays skip this if the observer stops the stream or the client leaves first; use `Drop` for
    /// settlement required in all cases.
    fn end(&mut self) {}
}

/// The observer of a stream nobody watches: its calls compile away.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopObserver;

impl DeltaObserver for NoopObserver {
    fn on_slice(&mut self, _: DeltaSlice<'_>) -> Verdict {
        Verdict::Continue
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSlice<'a> {
    pub field: DeltaField,
    pub text: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaField {
    Text(&'static str),
    ToolArguments(Option<u64>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Continue,
    /// Discard this slice and buffered text. End with a separate gateway error frame.
    /// Nothing follows it, even `[DONE]`.
    Terminate(StreamStop),
}

/// Supplies the `message` and `type` of the gateway's final error event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamStop {
    pub message: String,
    pub error_type: String,
}

impl SseRechunker {
    pub fn new(policy: RechunkPolicy) -> Self {
        Self::with_observer(policy, NoopObserver)
    }
}

impl<O: DeltaObserver> SseRechunker<O> {
    pub fn with_observer(policy: RechunkPolicy, mut observer: O) -> Self {
        if let FlushTiming::Deadline { after, tiny_after } = policy.flush {
            debug_assert!(
                tiny_after >= after,
                "a tiny remainder waits at least as long as other held text"
            );
            debug_assert!(
                policy.min_tail_chars > 0,
                "a deadline holds back a tail of at least one character"
            );
        }
        observer.open();
        Self {
            policy,
            partial: Vec::new(),
            scanned: 0,
            envelope: Envelope {
                head: b"{".to_vec(),
                usage: Vec::new(),
                usage_null: false,
            },
            scratch: Vec::new(),
            fields: PAYLOAD_FIELDS.map(|_| Pending {
                text_threshold: policy.emit_threshold,
                ..Pending::default()
            }),
            tool_args: BTreeMap::new(),
            last: None,
            waits: 0,
            role_sent: false,
            passthrough: false,
            forwarded_unknown: 0,
            observer,
            stopped: None,
            ended: false,
        }
    }

    /// Start reasoning immediately but keep an answer of `min_tail_chars` in one event.
    pub(crate) fn start_text_early(&mut self) {
        for (field, pending) in PAYLOAD_FIELDS.iter().zip(&mut self.fields) {
            pending.text_threshold = if *field == "content" {
                self.policy.min_tail_chars.max(1)
            } else {
                1
            };
        }
    }

    /// If stopped, forward the bytes containing the final error frame, then drop
    /// the upstream to cancel engine work.
    pub fn stopped(&self) -> Option<&StreamStop> {
        self.stopped.as_ref()
    }

    pub fn policy(&self) -> RechunkPolicy {
        self.policy
    }

    pub fn feed(&mut self, chunk: Bytes) -> Bytes {
        if self.stopped.is_some() {
            return Bytes::new();
        }
        if self.passthrough {
            return chunk;
        }
        let mut out = Vec::new();
        if self.partial.is_empty() {
            let rest = self.consume(&chunk, 0, &mut out);
            self.partial.extend_from_slice(rest);
        } else {
            self.partial.extend_from_slice(&chunk);
            let mut buffered = std::mem::take(&mut self.partial);
            let consumed = {
                let rest = self.consume(&buffered, self.scanned, &mut out);
                buffered.len() - rest.len()
            };
            buffered.drain(..consumed);
            self.partial = buffered;
        }
        if self.partial.len() > MAX_FRAME_BYTES {
            self.flush(&mut out);
            if self.stopped.is_none() {
                out.append(&mut self.partial);
                self.passthrough = true;
            }
        }
        self.scanned = self.partial.len();
        Bytes::from(out)
    }

    /// Whether [`Self::flush_pending`] has enough to emit.
    pub fn has_pending(&self) -> bool {
        let tail = self.policy.min_tail_chars;
        self.fields.iter().any(|pending| pending.chars >= tail)
            || self
                .tool_args
                .values()
                .any(|pending| pending.holds_a_tail_beyond(tail))
    }

    /// Flush at the normal [`FlushTiming`] minimum, preserving the reserved argument tail.
    /// A pause between tokens must not turn each token into its own event.
    pub fn flush_pending(&mut self) -> Bytes {
        let mut out = Vec::new();
        let tail = self.policy.min_tail_chars;
        self.flush_from(tail, Some(tail), &mut out);
        Bytes::from(out)
    }

    /// After each chunk and flush, arm one timer if needed or disarm it otherwise, and call
    /// [`Self::flush_due`] when it fires.
    pub fn flush_wait(&self) -> Option<Duration> {
        match self.policy.flush {
            FlushTiming::Idle(silence) => self.has_pending().then_some(silence),
            FlushTiming::Deadline { after, tiny_after } => {
                if self.has_pending() {
                    Some(after)
                } else if self.fields.iter().any(|pending| pending.chars > 0) {
                    Some(tiny_after)
                } else {
                    None
                }
            }
        }
    }

    /// Like [`Self::flush_pending`], except a deadline can release a short text field
    /// alone. Neither timer releases the reserved argument tail.
    pub fn flush_due(&mut self) -> Bytes {
        if self.has_pending() || matches!(self.policy.flush, FlushTiming::Idle(_)) {
            return self.flush_pending();
        }
        let mut out = Vec::new();
        self.flush_from(1, None, &mut out);
        Bytes::from(out)
    }

    /// Flushes buffered text and, unless the observer stopped the stream, adds any unfinished
    /// frame.
    pub fn finish(&mut self) -> Bytes {
        let mut out = Vec::new();
        self.flush(&mut out);
        if self.stopped.is_none() {
            out.append(&mut self.partial);
            if !self.ended {
                self.ended = true;
                self.observer.end();
            }
        }
        self.scanned = 0;
        if self.forwarded_unknown > 0 {
            tracing::debug!(
                events = self.forwarded_unknown,
                "SSE events forwarded whole: they carried fields this module does not merge"
            );
        }
        Bytes::from(out)
    }

    /// Return the unfinished frame. The first `searched` bytes contain no complete delimiter.
    fn consume<'a>(&mut self, input: &'a [u8], searched: usize, out: &mut Vec<u8>) -> &'a [u8] {
        let mut start = 0;
        let mut from = searched.saturating_sub(DELIMITER_OVERLAP);
        while let Some((end, delimiter)) = find_frame_end(&input[start..], from) {
            let frame_end = start + end + delimiter;
            self.handle_frame(&input[start..frame_end], out);
            start = frame_end;
            from = 0;
            if self.stopped.is_some() {
                return &[];
            }
            if self.passthrough {
                out.extend_from_slice(&input[start..]);
                return &[];
            }
        }
        &input[start..]
    }

    fn handle_frame(&mut self, frame: &[u8], out: &mut Vec<u8>) {
        let data = match classify_frame(frame) {
            Frame::Data(data) => data,
            Frame::Comment => {
                out.extend_from_slice(frame);
                return;
            }
            Frame::Other => {
                self.forward(frame, out);
                return;
            }
        };
        if data.starts_with(b"[DONE]") {
            self.forward(frame, out);
            self.passthrough = true;
            return;
        }
        let event = std::str::from_utf8(data)
            .ok()
            .and_then(|text| serde_json::from_str::<RawObject>(text).ok());
        match event {
            Some(event) => self.handle_event(&event, frame, out),
            None => self.forward(frame, out),
        }
    }

    fn forward(&mut self, frame: &[u8], out: &mut Vec<u8>) {
        self.flush(out);
        if self.stopped.is_none() {
            out.extend_from_slice(frame);
        }
    }

    fn write_structural(
        &self,
        structural: &Structural<'_, '_>,
        variant: Variant,
        out: &mut Vec<u8>,
    ) {
        if self.stopped.is_none() {
            write_event(structural, variant, out);
        }
    }

    fn handle_event(&mut self, event: &RawObject<'_>, frame: &[u8], out: &mut Vec<u8>) {
        let choices = event
            .get("choices")
            .and_then(parse_array)
            .unwrap_or_default();
        let choice = choices.first().and_then(|raw| parse_object(raw));
        let other_choice = choice
            .as_ref()
            .and_then(|choice| choice.get("index"))
            .and_then(parse_u64)
            .is_some_and(|index| index != 0);
        if choices.len() > 1 || other_choice {
            self.forward(frame, out);
            self.passthrough = true;
            return;
        }

        let delta = choice
            .as_ref()
            .and_then(|choice| choice.get("delta"))
            .and_then(parse_object);
        let ends = choice.is_none()
            || delta.is_none()
            || choice
                .as_ref()
                .and_then(|choice| choice.get("finish_reason"))
                .is_some_and(|finish| !is_null(finish));
        // With a `usage: null` placeholder and no snapshot, usage on an ending event stays on that
        // event; other non-null usage is a cumulative snapshot.
        let usage = event
            .get("usage")
            .filter(|usage| !is_null(usage))
            .filter(|_| !(ends && self.usage_arrives_once()));
        if choice.as_ref().is_some_and(has_choice_metadata) {
            if delta
                .as_ref()
                .and_then(|delta| delta.get("role"))
                .is_some_and(|role| !is_null(role))
            {
                self.role_sent = true;
            }
            self.forward(frame, out);
            self.forwarded_unknown += 1;
            // If this event has a snapshot, remember it after flushing earlier text
            // so later slices don't revert to the previous snapshot.
            self.remember_usage(usage);
            return;
        }

        let mut shape = Shape {
            closes: ends,
            ..Shape::default()
        };
        if let Some(delta) = &delta {
            self.inspect_delta(delta, &mut shape);
        }
        let brings_prompt = choices.len() == 1 && self.update_envelope(event);

        let structural = Structural {
            event,
            choice: choice.as_ref(),
            delta: delta.as_ref(),
            shape: &shape,
            snapshot: usage.is_some(),
        };
        // Flush with the prior snapshot before an opening or a textless closing; a prompt needs its
        // own opening if the event would neither open nor close.
        let opens = shape.opens || (brings_prompt && !shape.closes);
        match (opens, shape.closes) {
            (true, true) => {
                self.flush(out);
                self.remember_usage(usage);
                self.write_structural(&structural, Variant::Opening, out);
                self.push_text(&shape, out);
                self.flush(out);
                self.write_structural(&structural, Variant::Closing, out);
            }
            (true, false) => {
                self.flush(out);
                self.remember_usage(usage);
                self.write_structural(&structural, Variant::Whole, out);
                self.push_text(&shape, out);
                self.drain_ready(out);
            }
            (false, true) => {
                if shape.carries_text() {
                    self.remember_usage(usage);
                    self.push_text(&shape, out);
                    self.flush(out);
                } else {
                    self.flush(out);
                    self.remember_usage(usage);
                }
                self.write_structural(&structural, Variant::Whole, out);
            }
            (false, false) => {
                self.remember_usage(usage);
                if usage.is_some() && !shape.carries_text() && !self.holds_text() {
                    self.write_structural(&structural, Variant::Whole, out);
                    return;
                }
                self.push_text(&shape, out);
                self.drain_ready(out);
            }
        }
    }

    fn remember_usage(&mut self, usage: Option<&RawValue>) {
        if self.stopped.is_some() {
            return;
        }
        if let Some(usage) = usage {
            self.envelope.usage.clear();
            self.envelope
                .usage
                .extend_from_slice(usage.get().as_bytes());
        }
    }

    fn usage_arrives_once(&self) -> bool {
        self.envelope.usage_null && self.envelope.usage.is_empty()
    }

    fn holds_text(&self) -> bool {
        self.fields.iter().any(|pending| pending.chars > 0)
            || self.tool_args.values().any(|pending| pending.chars > 0)
    }

    fn inspect_delta<'a>(&mut self, delta: &RawObject<'a>, shape: &mut Shape<'a>) {
        let mut unknown = false;
        for (key, value) in &delta.entries {
            if is_null(value) {
                continue;
            }
            match key.as_ref() {
                "role" if self.role_sent => {}
                "role" => {
                    self.role_sent = true;
                    shape.first_role = true;
                    shape.opens = true;
                }
                "tool_calls" => unknown |= !inspect_tool_calls(value, shape),
                key => match PAYLOAD_FIELDS.iter().position(|field| *field == key) {
                    Some(slot) => match parse_text(value) {
                        Some(text) if text.is_empty() => {}
                        Some(text) => shape.texts[slot] = Some(text),
                        None => unknown = true,
                    },
                    None => unknown = true,
                },
            }
        }
        if unknown {
            shape.closes = true;
            self.forwarded_unknown += 1;
        }
    }

    fn update_envelope(&mut self, event: &RawObject<'_>) -> bool {
        self.scratch.clear();
        self.scratch.push(b'{');
        let mut usage_null = Some(false);
        let mut brings_prompt = false;
        for (key, value) in &event.entries {
            if key == "choices" {
                continue;
            }
            if key == PROMPT_TEXT {
                brings_prompt = true;
                continue;
            }
            if key == "usage" {
                usage_null = is_null(value).then_some(true);
                continue;
            }
            write_json(&mut self.scratch, key.as_ref());
            self.scratch.push(b':');
            self.scratch.extend_from_slice(value.get().as_bytes());
            self.scratch.push(b',');
        }
        if self.scratch != self.envelope.head {
            std::mem::swap(&mut self.scratch, &mut self.envelope.head);
        }
        if let Some(usage_null) = usage_null {
            self.envelope.usage_null = usage_null;
        }
        brings_prompt
    }

    fn push_text(&mut self, shape: &Shape<'_>, out: &mut Vec<u8>) {
        for (slot, text) in shape.texts.iter().enumerate() {
            if let Some(text) = text {
                self.push(Slot::Field(slot), text, out);
            }
        }
        for call in &shape.tool_calls {
            if let Some(arguments) = &call.arguments {
                self.push(Slot::ToolArgs(call.index), arguments, out);
            }
        }
    }

    fn push(&mut self, slot: Slot, text: &str, out: &mut Vec<u8>) {
        if self.last.is_some_and(|last| last != slot) {
            self.flush(out);
        }
        if self.stopped.is_some() {
            return;
        }
        self.last = Some(slot);
        let tail = self.policy.min_tail_chars;
        let pending = match slot {
            Slot::Field(field) => &mut self.fields[field],
            Slot::ToolArgs(index) => self.tool_args.entry(index).or_default(),
        };
        // Only this slot can hold text. Count waits per event so a cut leaving just
        // the reserved tail ends the wait even if more arguments share the chunk.
        let waited = pending.waits(slot, tail);
        pending.push(text);
        if !waited && pending.waits(slot, tail) {
            self.waits += 1;
        }
    }

    fn drain_ready(&mut self, out: &mut Vec<u8>) {
        if let Err(stop) = self.emit_ready(out) {
            self.stop(stop, out);
        }
    }

    fn emit_ready(&mut self, out: &mut Vec<u8>) -> Result<(), StreamStop> {
        let policy = self.policy;
        for (field, pending) in PAYLOAD_FIELDS.iter().zip(&mut self.fields) {
            while pending.chars >= pending.text_threshold {
                emit_text(
                    policy,
                    &self.envelope,
                    &mut self.observer,
                    field,
                    pending,
                    out,
                )?;
            }
        }
        for (index, pending) in &mut self.tool_args {
            while pending.chars >= policy.emit_threshold + policy.min_tail_chars {
                emit_arguments(
                    policy,
                    &self.envelope,
                    &mut self.observer,
                    *index,
                    pending,
                    policy.min_tail_chars,
                    out,
                )?;
            }
        }
        Ok(())
    }

    fn flush(&mut self, out: &mut Vec<u8>) {
        self.flush_from(1, Some(0), out);
    }

    /// Arguments keep their last `held` characters; with `None`, all tool arguments are skipped.
    fn flush_from(&mut self, min_chars: usize, held: Option<usize>, out: &mut Vec<u8>) {
        if let Err(stop) = self.emit_from(min_chars, held, out) {
            self.stop(stop, out);
        }
    }

    fn emit_from(
        &mut self,
        min_chars: usize,
        held: Option<usize>,
        out: &mut Vec<u8>,
    ) -> Result<(), StreamStop> {
        let policy = self.policy;
        for (field, pending) in PAYLOAD_FIELDS.iter().zip(&mut self.fields) {
            if pending.chars >= min_chars {
                while pending.chars > 0 {
                    emit_text(
                        policy,
                        &self.envelope,
                        &mut self.observer,
                        field,
                        pending,
                        out,
                    )?;
                }
            }
        }
        let Some(held) = held else {
            return Ok(());
        };
        for (index, pending) in &mut self.tool_args {
            if pending.chars >= min_chars + held {
                while pending.chars > held {
                    emit_arguments(
                        policy,
                        &self.envelope,
                        &mut self.observer,
                        *index,
                        pending,
                        held,
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn stop(&mut self, stop: StreamStop, out: &mut Vec<u8>) {
        for pending in &mut self.fields {
            pending.clear();
        }
        self.tool_args.clear();
        self.last = None;
        self.envelope.usage.clear();
        write_error_event(&stop, out);
        self.stopped = Some(stop);
    }
}

#[derive(Default)]
struct Shape<'a> {
    opens: bool,
    closes: bool,
    first_role: bool,
    drop_tool_calls: bool,
    texts: [Option<Text<'a>>; PAYLOAD_FIELDS.len()],
    tool_calls: Vec<ToolCall<'a>>,
}

impl Shape<'_> {
    fn carries_text(&self) -> bool {
        self.texts.iter().any(Option::is_some)
            || self.tool_calls.iter().any(|call| call.arguments.is_some())
    }
}

/// Repeat the latest cumulative snapshot after each slice; never add snapshots or infer usage from
/// characters. Missing or null usage keeps the snapshot.
struct Envelope {
    head: Vec<u8>,
    usage: Vec<u8>,
    /// Without a snapshot, write the `include_usage` placeholder after choices if the
    /// latest envelope update set or retained `usage: null`. An update without usage clears it.
    usage_null: bool,
}

impl Envelope {
    fn write_end(&self, out: &mut Vec<u8>) {
        if !self.usage.is_empty() {
            out.extend_from_slice(b",\"usage\":");
            out.extend_from_slice(&self.usage);
        } else if self.usage_null {
            out.extend_from_slice(b",\"usage\":null");
        }
        out.extend_from_slice(b"}\n\n");
    }
}

struct ToolCall<'a> {
    raw: &'a RawValue,
    object: Option<RawObject<'a>>,
    function: Option<RawObject<'a>>,
    index: Option<u64>,
    arguments: Option<Text<'a>>,
}

fn inspect_tool_calls<'a>(value: &'a RawValue, shape: &mut Shape<'a>) -> bool {
    let Some(entries) = parse_array(value) else {
        shape.closes = true;
        return false;
    };
    let mut identity = false;
    let mut merged = true;
    for raw in entries {
        let object = parse_object(raw);
        let function = object
            .as_ref()
            .and_then(|object| object.get("function"))
            .and_then(parse_object);
        let arguments = function
            .as_ref()
            .and_then(|function| function.get("arguments"))
            .filter(|arguments| !is_null(arguments))
            .and_then(parse_text)
            .filter(|arguments| !arguments.is_empty());
        identity |= function
            .as_ref()
            .and_then(|function| function.get("name"))
            .is_some_and(|name| !is_null(name));
        identity |= object
            .as_ref()
            .and_then(|object| object.get("id"))
            .is_some_and(|id| !is_null(id));
        merged &= object.is_some();
        shape.tool_calls.push(ToolCall {
            raw,
            index: object
                .as_ref()
                .and_then(|object| object.get("index"))
                .and_then(parse_u64),
            object,
            function,
            arguments,
        });
    }
    if identity {
        shape.opens = true;
    } else if merged && shape.tool_calls.iter().all(is_shell) {
        shape.drop_tool_calls = true;
    } else {
        shape.closes = true;
        return false;
    }
    true
}

fn is_shell(call: &ToolCall<'_>) -> bool {
    call.object.as_ref().is_some_and(|object| {
        object.entries.iter().all(|(key, value)| {
            is_null(value)
                || key == "index"
                || key == "type"
                || (key == "function"
                    && call.function.as_ref().is_some_and(|function| {
                        function
                            .entries
                            .iter()
                            .all(|(key, value)| is_null(value) || key == "arguments")
                    }))
        })
    })
}

fn has_choice_metadata(choice: &RawObject<'_>) -> bool {
    choice.entries.iter().any(|(key, value)| {
        !matches!(key.as_ref(), "index" | "delta" | "finish_reason") && !is_null(value)
    })
}

struct Structural<'s, 'a> {
    event: &'s RawObject<'a>,
    choice: Option<&'s RawObject<'a>>,
    delta: Option<&'s RawObject<'a>>,
    shape: &'s Shape<'a>,
    /// If present, a snapshot goes on both halves. Once-only usage goes on the closing half.
    snapshot: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    Whole,
    /// Null out any `finish_reason`. Keep `usage: null` and any snapshot.
    Opening,
    Closing,
}

fn write_event(structural: &Structural<'_, '_>, variant: Variant, out: &mut Vec<u8>) {
    out.extend_from_slice(b"data: {");
    let mut comma = Comma::default();
    for (key, value) in &structural.event.entries {
        match (key.as_ref(), structural.choice) {
            ("choices", Some(choice)) => {
                comma.key(out, key);
                out.push(b'[');
                write_choice(choice, structural, variant, out);
                out.push(b']');
            }
            ("usage", _)
                if variant == Variant::Opening && !is_null(value) && !structural.snapshot => {}
            (PROMPT_TEXT, _) if variant == Variant::Closing => {}
            _ => comma.raw(out, key, value),
        }
    }
    out.extend_from_slice(b"}\n\n");
}

fn write_choice(
    choice: &RawObject<'_>,
    structural: &Structural<'_, '_>,
    variant: Variant,
    out: &mut Vec<u8>,
) {
    out.push(b'{');
    let mut comma = Comma::default();
    for (key, value) in &choice.entries {
        match (key.as_ref(), structural.delta) {
            ("delta", _) if variant == Variant::Closing => {
                comma.key(out, key);
                out.extend_from_slice(b"{}");
            }
            ("delta", Some(delta)) => {
                comma.key(out, key);
                write_delta(delta, structural.shape, out);
            }
            ("finish_reason", _) if variant == Variant::Opening => {
                comma.key(out, key);
                out.extend_from_slice(b"null");
            }
            _ => comma.raw(out, key, value),
        }
    }
    out.push(b'}');
}

fn write_delta(delta: &RawObject<'_>, shape: &Shape<'_>, out: &mut Vec<u8>) {
    out.push(b'{');
    let mut comma = Comma::default();
    for (key, value) in &delta.entries {
        if is_null(value) {
            continue;
        }
        match key.as_ref() {
            "role" if !shape.first_role => {}
            "tool_calls" if shape.drop_tool_calls => {}
            "tool_calls" if !shape.tool_calls.is_empty() => {
                comma.key(out, key);
                write_tool_calls(&shape.tool_calls, out);
            }
            key if PAYLOAD_FIELDS.contains(&key) && value.get().starts_with('"') => {}
            _ => comma.raw(out, key, value),
        }
    }
    out.push(b'}');
}

fn write_tool_calls(calls: &[ToolCall<'_>], out: &mut Vec<u8>) {
    out.push(b'[');
    for (position, call) in calls.iter().enumerate() {
        if position > 0 {
            out.push(b',');
        }
        let Some(object) = &call.object else {
            out.extend_from_slice(call.raw.get().as_bytes());
            continue;
        };
        out.push(b'{');
        let mut comma = Comma::default();
        for (key, value) in &object.entries {
            if is_null(value) {
                continue;
            }
            match (key.as_ref(), &call.function) {
                ("function", Some(function)) => {
                    comma.key(out, key);
                    write_function(function, out);
                }
                _ => comma.raw(out, key, value),
            }
        }
        out.push(b'}');
    }
    out.push(b']');
}

fn write_function(function: &RawObject<'_>, out: &mut Vec<u8>) {
    out.push(b'{');
    let mut comma = Comma::default();
    for (key, value) in &function.entries {
        let taken = key == "arguments" && value.get().starts_with('"');
        if !is_null(value) && !taken {
            comma.raw(out, key, value);
        }
    }
    out.push(b'}');
}

fn emit_text<O: DeltaObserver>(
    policy: RechunkPolicy,
    envelope: &Envelope,
    observer: &mut O,
    field: &'static str,
    pending: &mut Pending,
    out: &mut Vec<u8>,
) -> Result<(), StreamStop> {
    let (bytes, chars) = pending.next_slice(policy, 0);
    let slice = &pending.rest()[..bytes];
    observe(observer, DeltaField::Text(field), slice)?;
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(&envelope.head);
    out.extend_from_slice(b"\"choices\":[{\"index\":0,\"delta\":{");
    write_json(out, field);
    out.push(b':');
    write_json(out, slice);
    out.extend_from_slice(b"},\"finish_reason\":null}]");
    envelope.write_end(out);
    pending.text_threshold = policy.emit_threshold;
    pending.cut(bytes, chars);
    Ok(())
}

fn emit_arguments<O: DeltaObserver>(
    policy: RechunkPolicy,
    envelope: &Envelope,
    observer: &mut O,
    index: Option<u64>,
    pending: &mut Pending,
    keep: usize,
    out: &mut Vec<u8>,
) -> Result<(), StreamStop> {
    let (bytes, chars) = pending.next_slice(policy, keep);
    let slice = &pending.rest()[..bytes];
    observe(observer, DeltaField::ToolArguments(index), slice)?;
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(&envelope.head);
    out.extend_from_slice(b"\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{");
    if let Some(index) = index {
        out.extend_from_slice(b"\"index\":");
        write_json(out, &index);
        out.push(b',');
    }
    out.extend_from_slice(b"\"function\":{\"arguments\":");
    write_json(out, slice);
    out.extend_from_slice(b"}}]},\"finish_reason\":null}]");
    envelope.write_end(out);
    pending.cut(bytes, chars);
    Ok(())
}

fn observe<O: DeltaObserver>(
    observer: &mut O,
    field: DeltaField,
    text: &str,
) -> Result<(), StreamStop> {
    match observer.on_slice(DeltaSlice { field, text }) {
        Verdict::Continue => Ok(()),
        Verdict::Terminate(stop) => Err(stop),
    }
}

/// Match the gateway's streaming error format `data: {"error":{"message":...,"type":...}}`.
fn write_error_event(stop: &StreamStop, out: &mut Vec<u8>) {
    #[derive(Serialize)]
    struct ErrorEvent<'a> {
        error: ErrorBody<'a>,
    }

    #[derive(Serialize)]
    struct ErrorBody<'a> {
        message: &'a str,
        #[serde(rename = "type")]
        error_type: &'a str,
    }

    out.extend_from_slice(b"data: ");
    write_json(
        out,
        &ErrorEvent {
            error: ErrorBody {
                message: &stop.message,
                error_type: &stop.error_type,
            },
        },
    );
    out.extend_from_slice(b"\n\n");
}

impl Pending {
    fn rest(&self) -> &str {
        &self.text[self.start..]
    }

    fn push(&mut self, text: &str) {
        if self.start > 0 {
            self.text.drain(..self.start);
            self.start = 0;
        }
        self.text.push_str(text);
        self.chars += text.chars().count();
    }

    fn clear(&mut self) {
        self.text.clear();
        self.start = 0;
        self.chars = 0;
    }

    /// Returns (bytes, characters); `keep` must be less than the buffered character count.
    fn next_slice(&self, policy: RechunkPolicy, keep: usize) -> (usize, usize) {
        let free = self.chars - keep;
        let chars = if free <= policy.slice_chars {
            free
        } else if free - policy.slice_chars < policy.min_tail_chars {
            free - policy.min_tail_chars
        } else {
            policy.slice_chars
        };
        let rest = self.rest();
        let bytes = rest
            .char_indices()
            .nth(chars)
            .map_or(rest.len(), |(byte, _)| byte);
        (bytes, chars)
    }

    /// Use the byte and character counts from the same `next_slice` call.
    fn cut(&mut self, bytes: usize, chars: usize) {
        self.start += bytes;
        self.chars -= chars;
    }

    fn waits(&self, slot: Slot, tail: usize) -> bool {
        match slot {
            Slot::Field(_) => self.chars > 0,
            Slot::ToolArgs(_) => self.holds_a_tail_beyond(tail),
        }
    }

    fn holds_a_tail_beyond(&self, tail: usize) -> bool {
        self.chars >= 2 * tail
    }
}

#[derive(Default)]
struct Comma {
    started: bool,
}

impl Comma {
    fn key(&mut self, out: &mut Vec<u8>, key: &str) {
        if self.started {
            out.push(b',');
        }
        self.started = true;
        write_json(out, key);
        out.push(b':');
    }

    fn raw(&mut self, out: &mut Vec<u8>, key: &str, value: &RawValue) {
        self.key(out, key);
        out.extend_from_slice(value.get().as_bytes());
    }
}

#[expect(clippy::expect_used, reason = "serializing into a Vec cannot fail")]
fn write_json<T: Serialize + ?Sized>(out: &mut Vec<u8>, value: &T) {
    serde_json::to_writer(&mut *out, value).expect("serialize JSON into a Vec");
}

struct RawObject<'a> {
    entries: Vec<(Cow<'a, str>, &'a RawValue)>,
}

impl<'a> RawObject<'a> {
    fn get(&self, key: &str) -> Option<&'a RawValue> {
        self.entries
            .iter()
            .find(|(candidate, _)| candidate == key)
            .map(|(_, value)| *value)
    }
}

impl<'de> Deserialize<'de> for RawObject<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = RawObject<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((key, value)) = map.next_entry::<Text<'de>, &'de RawValue>()? {
                    entries.push((key.0, value));
                }
                Ok(RawObject { entries })
            }
        }

        deserializer.deserialize_map(ObjectVisitor)
    }
}

struct Text<'a>(Cow<'a, str>);

impl std::ops::Deref for Text<'_> {
    type Target = str;

    fn deref(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for Text<'de> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TextVisitor;

        impl<'de> Visitor<'de> for TextVisitor {
            type Value = Text<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string")
            }

            fn visit_borrowed_str<E: de::Error>(self, text: &'de str) -> Result<Self::Value, E> {
                Ok(Text(Cow::Borrowed(text)))
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
                Ok(Text(Cow::Owned(text.to_owned())))
            }

            fn visit_string<E: de::Error>(self, text: String) -> Result<Self::Value, E> {
                Ok(Text(Cow::Owned(text)))
            }
        }

        deserializer.deserialize_str(TextVisitor)
    }
}

fn parse_object(raw: &RawValue) -> Option<RawObject<'_>> {
    serde_json::from_str(raw.get()).ok()
}

fn parse_array(raw: &RawValue) -> Option<Vec<&RawValue>> {
    serde_json::from_str(raw.get()).ok()
}

fn parse_text(raw: &RawValue) -> Option<Text<'_>> {
    raw.get()
        .starts_with('"')
        .then(|| serde_json::from_str(raw.get()).ok())
        .flatten()
}

fn parse_u64(raw: &RawValue) -> Option<u64> {
    raw.get().parse().ok()
}

fn is_null(raw: &RawValue) -> bool {
    raw.get() == "null"
}

enum Frame<'a> {
    Data(&'a [u8]),
    Comment,
    Other,
}

fn classify_frame(frame: &[u8]) -> Frame<'_> {
    let mut data = None;
    let mut data_lines = 0;
    let mut other_lines = false;
    for line in frame.split(|byte| *byte == b'\n' || *byte == b'\r') {
        if line.is_empty() {
            continue;
        }
        match line.strip_prefix(b"data:") {
            Some(rest) => {
                data_lines += 1;
                data = Some(rest.strip_prefix(b" ").unwrap_or(rest));
            }
            None => other_lines = true,
        }
    }
    match (data, data_lines, other_lines) {
        (Some(data), 1, false) => Frame::Data(data),
        (_, 0, _) => Frame::Comment,
        _ => Frame::Other,
    }
}

/// Rescan up to three bytes in case a chunk boundary split `\r\n\r\n`.
pub(crate) const DELIMITER_OVERLAP: usize = 3;

pub(crate) fn find_frame_end(buf: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut pos = from;
    while let Some(rel) = buf
        .get(pos..)
        .and_then(|tail| memchr::memchr2(b'\n', b'\r', tail))
    {
        let i = pos + rel;
        let rest = &buf[i..];
        if rest.starts_with(b"\r\n\r\n") {
            return Some((i, 4));
        }
        if rest.starts_with(b"\n\n") || rest.starts_with(b"\r\r") {
            return Some((i, 2));
        }
        pos = i + 1;
    }
    None
}

/// Rearming restarts idle timing but preserves the start of an ongoing deadline wait.
#[derive(Default)]
pub(crate) struct FlushTimer {
    wait: u64,
    /// When the wait began; `None` while the timer is not armed.
    since: Option<tokio::time::Instant>,
}

impl FlushTimer {
    pub(crate) fn armed(&self) -> bool {
        self.since.is_some()
    }

    pub(crate) fn arm<O: DeltaObserver>(
        &mut self,
        rechunker: &SseRechunker<O>,
        timer: Pin<&mut tokio::time::Sleep>,
    ) {
        let restart = match rechunker.policy.flush {
            FlushTiming::Idle(_) => true,
            FlushTiming::Deadline { .. } => self.wait != rechunker.waits,
        };
        if restart {
            self.wait = rechunker.waits;
            self.since = None;
        }
        match rechunker.flush_wait() {
            None => self.since = None,
            Some(wait) => {
                let since = *self.since.get_or_insert_with(tokio::time::Instant::now);
                timer.reset(since + wait);
            }
        }
    }
}

/// Deliver any upstream error after the tail unless the observer stops the stream, in which case
/// its error frame ends output.
pub(crate) fn rechunk_stream<S, E, O>(
    rechunker: SseRechunker<O>,
    inner: S,
) -> impl Stream<Item = Result<Bytes, E>> + Send
where
    S: Stream<Item = Result<Bytes, E>> + Send + Unpin + 'static,
    E: Send + 'static,
    O: DeltaObserver + Send + 'static,
{
    struct State<S, E, O> {
        inner: S,
        rechunker: SseRechunker<O>,
        flush: FlushTimer,
        timer: Pin<Box<tokio::time::Sleep>>,
        deferred: Option<E>,
        ended: bool,
    }

    impl<S, E, O: DeltaObserver> State<S, E, O> {
        fn arm(&mut self) {
            self.flush.arm(&self.rechunker, self.timer.as_mut());
        }
    }

    let state = State {
        inner,
        rechunker,
        flush: FlushTimer::default(),
        timer: Box::pin(tokio::time::sleep(Duration::ZERO)),
        deferred: None,
        ended: false,
    };
    futures::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(err) = st.deferred.take() {
                return Some((Err(err), st));
            }
            if st.ended {
                return None;
            }
            tokio::select! {
                chunk = st.inner.next() => match chunk {
                    Some(Ok(bytes)) => {
                        let out = st.rechunker.feed(bytes);
                        st.arm();
                        st.ended |= st.rechunker.stopped().is_some();
                        if !out.is_empty() {
                            return Some((Ok(out), st));
                        }
                    }
                    Some(Err(err)) => {
                        st.ended = true;
                        let tail = st.rechunker.finish();
                        if tail.is_empty() {
                            return Some((Err(err), st));
                        }
                        // Yielding the upstream error after a veto on the tail would
                        // abort the body after the observer's final error frame.
                        if st.rechunker.stopped().is_none() {
                            st.deferred = Some(err);
                        }
                        return Some((Ok(tail), st));
                    }
                    None => {
                        st.ended = true;
                        let tail = st.rechunker.finish();
                        if tail.is_empty() {
                            return None;
                        }
                        return Some((Ok(tail), st));
                    }
                },
                () = st.timer.as_mut(), if st.flush.armed() => {
                    let out = st.rechunker.flush_due();
                    st.arm();
                    st.ended |= st.rechunker.stopped().is_some();
                    if !out.is_empty() {
                        return Some((Ok(out), st));
                    }
                }
            }
        }
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/sse_rechunk/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../tests/unit/routers/common/sse_rechunk/delimiter_scan_tests.rs"]
mod delimiter_scan_tests;
