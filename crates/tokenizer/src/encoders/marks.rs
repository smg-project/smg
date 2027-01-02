//! The control tokens a renderer writes itself, told apart from the same
//! spellings in request text.
//!
//! A renderer with an encoder of its own builds the prompt as text, and the
//! text alone cannot say which `</think>` the renderer wrote and which one a
//! user typed: a flat encode matches every spelling in the added vocabulary.
//! The renderer therefore writes each control token between two marks, the
//! Unicode noncharacters U+FDD0 and U+FDD1 (reserved for internal use and
//! never meaningful in interchange), and strips both code points from every
//! request string before it renders, so no request can forge a mark. The
//! tokenizer wrapper splits the marked prompt into control segments (one id
//! each) and plain segments (encoded without the added vocabulary, as the
//! family's reference library encodes them), and hands out the flat prompt
//! (the marks removed) for logs, routing and parity.

use std::{borrow::Cow, collections::HashMap, ops::Range};

use anyhow::{bail, ensure, Result};
use serde_json::Value;

use super::PromptSegment;
use crate::{
    chat_template::{ChatTemplateParams, PreparedTools},
    native::AddedTokens,
    traits::{ControlSpan, SpecialTokens},
};

/// The mark before a control token the renderer wrote.
pub(crate) const START: char = '\u{FDD0}';
/// The mark after it.
pub(crate) const END: char = '\u{FDD1}';

/// Builds a marked control token at compile time from its spelling.
macro_rules! control {
    ($spelling:literal) => {
        concat!("\u{FDD0}", $spelling, "\u{FDD1}")
    };
}
pub(crate) use control;

/// Lead byte shared by both marks (`EF B7 90` and `EF B7 91`).
const LEAD: u8 = 0xEF;
/// Middle byte shared by both marks (`EF B7 90` and `EF B7 91`).
const MIDDLE: u8 = 0xB7;
// Tunable thresholds selected by an instruction-count sweep across string lengths and densities.
/// Minimum byte length before `has_marks` dispatches to rotating SIMD.
const HAS_MARKS_THRESHOLD: usize = 64;
/// Minimum byte length before `middle` uses `memchr` instead of 8-byte SWAR.
const MIDDLE_THRESHOLD: usize = 32;
/// Minimum prompt length before `pieces` enters the SIMD-backed loop.
const PIECES_THRESHOLD: usize = 80;
/// Consecutive close false middle hits before `pieces_long` hands off.
const PIECES_HANDOFF_STREAK: u8 = 4;
/// Minimum remaining bytes before `pieces_long` hands off to `next_mark_long`.
const PIECES_HANDOFF_MIN_TAIL: usize = 64;
/// False-hit distance below which `next_mark_long` rotates search bytes.
const DENSE_GAP: usize = 32;
/// Consecutive close false hits across rotated bytes before backing off scalar.
const DENSE_ROTATE_MIN_STREAK: u8 = 6;
/// Initial bounded scalar stretch after dense false hits across all 3 bytes.
const INIT_SCALAR: usize = 256;
/// Cap on the exponential backoff scalar stretch.
const MAX_SCALAR: usize = 2048;

/// Whether `text` carries either control mark (`EF B7 90` or `EF B7 91`).
#[inline(never)]
pub(crate) fn has_marks(text: &str) -> bool {
    has_marks_bytes(text.as_bytes())
}

#[inline]
fn has_marks_bytes(bytes: &[u8]) -> bool {
    if bytes.len() < 3 {
        return false;
    }
    if bytes.len() >= HAS_MARKS_THRESHOLD {
        return next_mark_long(bytes, 0).is_some();
    }
    if bytes.is_ascii() {
        return false;
    }
    has_marks_short_non_ascii(bytes)
}

#[cold]
#[inline(never)]
fn has_marks_short_non_ascii(bytes: &[u8]) -> bool {
    let scan = &bytes[..bytes.len() - 2];
    let mut from = 0;
    while let Some(at) = scan[from..].iter().position(|&b| b == LEAD) {
        let pos = from + at;
        if bytes[pos + 1] == MIDDLE && matches!(bytes[pos + 2], 0x90 | 0x91) {
            return true;
        }
        from = pos + 1;
    }
    false
}

/// Out-of-line rotating SIMD scan (`0xB7` -> `0xEF` -> `0x90|0x91`) with bounded
/// scalar fallback when all three mark bytes recur within [`DENSE_GAP`].
#[inline(never)]
fn next_mark_long(bytes: &[u8], mut cur: usize) -> Option<(usize, bool)> {
    if bytes.len() < cur + 3 {
        return None;
    }
    let limit = bytes.len() - 2;
    let mut mode: u8 = 0;
    let mut close_streak: u8 = 0;
    let mut scalar_len = INIT_SCALAR;

    while cur < limit {
        let hit = match mode {
            0 => memchr::memchr(MIDDLE, &bytes[cur + 1..limit + 1]),
            1 => memchr::memchr(LEAD, &bytes[cur..limit]),
            _ => memchr::memchr2(0x90, 0x91, &bytes[cur + 2..limit + 2]),
        };
        let at = hit?;
        let lead = cur + at;
        if bytes[lead] == LEAD && bytes[lead + 1] == MIDDLE {
            match bytes[lead + 2] {
                0x90 => return Some((lead, true)),
                0x91 => return Some((lead, false)),
                _ => {}
            }
        }
        cur = lead + 1;
        if at >= DENSE_GAP {
            close_streak = 0;
            scalar_len = INIT_SCALAR;
            continue;
        }
        close_streak += 1;
        if close_streak < DENSE_ROTATE_MIN_STREAK {
            mode = (mode + 1) % 3;
            continue;
        }
        let stop = cur.saturating_add(scalar_len).min(limit);
        let mut s = cur;
        while let Some(rel) = bytes[s..stop].iter().position(|&b| b == LEAD) {
            let pos = s + rel;
            if bytes[pos + 1] == MIDDLE {
                match bytes[pos + 2] {
                    0x90 => return Some((pos, true)),
                    0x91 => return Some((pos, false)),
                    _ => {}
                }
            }
            s = pos + 1;
        }
        cur = stop;
        close_streak = 0;
        mode = 0;
        scalar_len = (scalar_len << 1).min(MAX_SCALAR);
    }
    None
}

/// `text` without the marks: the flat prompt a marked rendering spells, or
/// a request string a client wrote marks into. Borrowed when there is none.
pub(crate) fn strip(text: &str) -> Cow<'_, str> {
    if has_marks(text) {
        Cow::Owned(
            text.chars()
                .filter(|c| !matches!(*c, START | END))
                .collect(),
        )
    } else {
        Cow::Borrowed(text)
    }
}

/// `spelling` as a control token: the marks around it.
pub(crate) fn mark(spelling: &str) -> String {
    let mut marked = String::with_capacity(spelling.len() + START.len_utf8() + END.len_utf8());
    marked.push(START);
    marked.push_str(spelling);
    marked.push(END);
    marked
}

/// The request messages (or tools, or documents) with the marks removed
/// from every string in them (keys included), however deep; borrowed when
/// no string carries one.
pub(crate) fn without_marks(messages: &[Value]) -> Cow<'_, [Value]> {
    if slice_carries_marks(messages) {
        Cow::Owned(strip_slice(messages))
    } else {
        Cow::Borrowed(messages)
    }
}

/// [`without_marks`] of an owned conversation: moved as it is when no string
/// carries a mark.
pub(crate) fn into_without_marks(messages: Vec<Value>) -> Vec<Value> {
    if slice_carries_marks(&messages) {
        strip_slice(&messages)
    } else {
        messages
    }
}

pub(crate) fn strip_slice(values: &[Value]) -> Vec<Value> {
    values.iter().map(stripped).collect()
}

/// The request's template keyword arguments with the marks removed the
/// same way; borrowed when no string carries one.
pub(crate) fn kwargs_without_marks(
    kwargs: &HashMap<String, Value>,
) -> Cow<'_, HashMap<String, Value>> {
    if kwargs
        .iter()
        .any(|(key, value)| has_marks_bytes(key.as_bytes()) || carries_marks(value))
    {
        Cow::Owned(
            kwargs
                .iter()
                .map(|(key, value)| (strip(key).into_owned(), stripped(value)))
                .collect(),
        )
    } else {
        Cow::Borrowed(kwargs)
    }
}

#[cfg(test)]
thread_local! {
    static SLICE_SCAN_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn slice_carries_marks_calls() -> usize {
    SLICE_SCAN_COUNT.with(std::cell::Cell::get)
}

/// Whether any string (key or value) in `values` carries a control mark.
pub(crate) fn slice_carries_marks(values: &[Value]) -> bool {
    #[cfg(test)]
    SLICE_SCAN_COUNT.with(|c| c.set(c.get() + 1));
    values.iter().any(carries_marks)
}

fn carries_marks(value: &Value) -> bool {
    match value {
        Value::String(text) => has_marks_bytes(text.as_bytes()),
        Value::Array(items) => items.iter().any(carries_marks),
        Value::Object(map) => map
            .iter()
            .any(|(key, value)| has_marks_bytes(key.as_bytes()) || carries_marks(value)),
        Value::Null | Value::Bool(_) | Value::Number(_) => false,
    }
}
fn stripped(value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(strip(text).into_owned()),
        Value::Array(items) => Value::Array(items.iter().map(stripped).collect()),
        Value::Object(map) => map
            .iter()
            .map(|(key, value)| (strip(key).into_owned(), stripped(value)))
            .collect(),
        other => other.clone(),
    }
}

/// The first place of [`MIDDLE`] in `bytes`, read eight bytes a step: with
/// every [`MIDDLE`] of a step turned to zero, the step holds a zero byte
/// exactly when taking one from each byte sets a high bit that was clear.
#[inline]
fn middle_swar(bytes: &[u8]) -> Option<usize> {
    const ONES: u64 = u64::from_ne_bytes([0x01; 8]);
    const HIGHS: u64 = u64::from_ne_bytes([0x80; 8]);
    const MIDDLES: u64 = u64::from_ne_bytes([MIDDLE; 8]);
    let (steps, _) = bytes.as_chunks::<8>();
    let clear = steps
        .iter()
        .take_while(|step| {
            let step = u64::from_ne_bytes(**step) ^ MIDDLES;
            step.wrapping_sub(ONES) & !step & HIGHS == 0
        })
        .count();
    let read = clear * 8;
    bytes[read..]
        .iter()
        .position(|&byte| byte == MIDDLE)
        .map(|at| read + at)
}

/// First index of [`MIDDLE`] in `bytes`, using 8-byte SWAR below [`MIDDLE_THRESHOLD`].
#[inline]
fn middle(bytes: &[u8]) -> Option<usize> {
    if bytes.len() >= MIDDLE_THRESHOLD {
        return memchr::memchr(MIDDLE, bytes);
    }
    middle_swar(bytes)
}

/// Where the stretch being read begins; whether a mark stands open, and
/// whether another opened behind it.
struct PieceState {
    cursor: usize,
    open: bool,
    nested: bool,
}

impl PieceState {
    const fn new() -> Self {
        Self {
            cursor: 0,
            open: false,
            nested: false,
        }
    }

    /// Emits the stretch before the mark at `begin..end` and advances state.
    #[inline(always)]
    fn push<'a>(
        &mut self,
        marked: &'a str,
        begin: usize,
        end: usize,
        opens: bool,
        piece: &mut impl FnMut(bool, &'a str),
    ) -> Result<()> {
        if self.open && opens {
            self.nested = true;
            return Ok(());
        }
        let stretch = &marked[self.cursor..begin];
        if self.open {
            if self.nested || stretch.is_empty() {
                bail!("a control-token mark holds no single spelling");
            }
            piece(true, stretch);
        } else if !opens {
            bail!("a control-token mark closes before one opens");
        } else if !stretch.is_empty() {
            piece(false, stretch);
        }
        self.open = opens;
        self.cursor = end;
        Ok(())
    }

    /// Checks that no mark remains open and emits any trailing plain stretch.
    #[inline(always)]
    fn finish<'a>(self, marked: &'a str, piece: &mut impl FnMut(bool, &'a str)) -> Result<()> {
        if self.open {
            bail!("a control-token mark opens and never closes");
        }
        if self.cursor < marked.len() {
            piece(false, &marked[self.cursor..]);
        }
        Ok(())
    }
}

/// Emits stretches for prompts >= [`PIECES_THRESHOLD`], switching to [`next_mark_long`]
/// on dense false `0xB7` runs while keeping real-mark fast paths minimal.
#[inline(never)]
fn pieces_long<'a>(marked: &'a str, piece: &mut impl FnMut(bool, &'a str)) -> Result<()> {
    let bytes = marked.as_bytes();
    let mut from = 0;
    let mut state = PieceState::new();
    let mut false_streak = 0u8;
    while let Some(rel) = middle(&bytes[from..]) {
        let at = from + rel;
        let (begin, opens) = match at.checked_sub(1).and_then(|lead| bytes.get(lead..at + 2)) {
            Some([LEAD, MIDDLE, 0x90]) => (at - 1, true),
            Some([LEAD, MIDDLE, 0x91]) => (at - 1, false),
            _ => {
                from = at + 1;
                if rel < DENSE_GAP {
                    false_streak += 1;
                    if false_streak >= PIECES_HANDOFF_STREAK
                        && bytes.len() - from >= PIECES_HANDOFF_MIN_TAIL
                    {
                        let Some((lead, op)) = next_mark_long(bytes, from) else {
                            break;
                        };
                        false_streak = 0;
                        let end = lead + 3;
                        from = end;
                        state.push(marked, lead, end, op, piece)?;
                    }
                } else {
                    false_streak = 0;
                }
                continue;
            }
        };
        false_streak = 0;
        let end = begin + 3;
        from = end;
        state.push(marked, begin, end, opens, piece)?;
    }
    state.finish(marked, piece)
}

/// Calls `piece` with each stretch of a marked prompt, in order: the
/// spelling between two marks (`true`) and the text outside them (`false`,
/// never empty). One scan of the bytes. An error when the marks do not pair
/// up, which a renderer never produces.
fn pieces<'a>(marked: &'a str, mut piece: impl FnMut(bool, &'a str)) -> Result<()> {
    let bytes = marked.as_bytes();
    if bytes.len() >= PIECES_THRESHOLD {
        return pieces_long(marked, &mut piece);
    }
    let mut from = 0;
    let mut state = PieceState::new();
    while let Some(at) = middle_swar(&bytes[from..]).map(|at| from + at) {
        let opens = match at.checked_sub(1).and_then(|lead| bytes.get(lead..at + 2)) {
            Some([LEAD, MIDDLE, 0x90]) => true,
            Some([LEAD, MIDDLE, 0x91]) => false,
            _ => {
                from = at + 1;
                continue;
            }
        };
        let (begin, end) = (at - 1, at + 2);
        from = end;
        state.push(marked, begin, end, opens, &mut piece)?;
    }
    state.finish(marked, &mut piece)
}

/// Whether `marked` holds only properly paired, non-empty, non-nested marks.
pub(crate) fn are_balanced(marked: &str) -> bool {
    pieces(marked, |_, _| {}).is_ok()
}

/// The segments of a marked prompt, in order: each marked control token as a
/// control segment, the text between as a plain segment (never empty). An
/// error when the marks do not pair up, which a renderer never produces.
pub(crate) fn segments(marked: &str) -> Result<Vec<PromptSegment>> {
    let mut segments = Vec::new();
    pieces(marked, |control, piece| {
        segments.push(if control {
            PromptSegment::control(piece)
        } else {
            PromptSegment::text(piece)
        });
    })?;
    Ok(segments)
}

#[cfg(test)]
thread_local! {
    pub(crate) static FLATTEN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static DIRECT_SPAN_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Strips the wrapping [`START`] and [`END`] marks from a [`control!`] literal.
#[inline]
pub(crate) fn unmark(marked: &str) -> &str {
    #[expect(clippy::expect_used, reason = "compile-time control! literals only")]
    let spelling = marked
        .strip_prefix(START)
        .and_then(|rest| rest.strip_suffix(END))
        .expect("push_control requires a control! literal wrapped in START/END");
    debug_assert!(!spelling.is_empty() && !has_marks(spelling));
    spelling
}

/// Flat prompt built directly with its control-token byte ranges, bypassing
/// `marks::flatten`. Spans are recorded from `text.len()` at push time, and
/// private fields plus `pub(super)` [`PromptSink`] ensure callers outside
/// `encoders` can only append plain text via [`SpanPrompt::push_str`].
pub(crate) struct SpanPrompt {
    text: String,
    controls: Vec<Range<usize>>,
}

impl SpanPrompt {
    #[inline]
    pub(crate) fn with_capacity(text_bytes: usize, control_count: usize) -> Self {
        #[cfg(test)]
        DIRECT_SPAN_CALLS.with(|c| c.set(c.get() + 1));
        // Sizes are hints: a reserve that fails (a saturated estimate past
        // `isize::MAX`) leaves the buffer to grow on demand instead of panicking.
        let mut text = String::new();
        let _ = text.try_reserve_exact(text_bytes);
        let mut controls = Vec::new();
        let _ = controls.try_reserve_exact(control_count);
        Self { text, controls }
    }

    #[inline]
    pub(crate) fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }

    #[inline]
    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    #[inline]
    pub(crate) fn controls(&self) -> &[Range<usize>] {
        &self.controls
    }

    #[inline]
    pub(crate) fn into_text(self) -> String {
        self.text
    }
}

impl std::fmt::Write for SpanPrompt {
    #[inline]
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.text.push_str(s);
        Ok(())
    }
}

/// Output sink shared by marked-string rendering (`String`) and direct span
/// emission ([`SpanPrompt`]).
pub(super) trait PromptSink: std::fmt::Write {
    fn push_str(&mut self, text: &str);
    fn push_control(&mut self, marked_token: &str);
    fn push_marked(&mut self, marked: &str);
    /// Returns the underlying buffer only for sinks storing `START`/`END`-marked
    /// text to be flattened later; flat and span sinks must return `None`.
    fn marked_buf(&mut self) -> Option<&mut String>;
}

impl PromptSink for String {
    #[inline]
    fn push_str(&mut self, text: &str) {
        String::push_str(self, text);
    }
    #[inline]
    fn push_control(&mut self, marked_token: &str) {
        String::push_str(self, marked_token);
    }
    #[inline]
    fn push_marked(&mut self, marked: &str) {
        String::push_str(self, marked);
    }
    #[inline]
    fn marked_buf(&mut self) -> Option<&mut String> {
        Some(self)
    }
}

impl PromptSink for SpanPrompt {
    #[inline]
    fn push_str(&mut self, text: &str) {
        self.text.push_str(text);
    }
    #[inline]
    fn push_control(&mut self, marked_token: &str) {
        let start = self.text.len();
        self.text.push_str(unmark(marked_token));
        self.controls.push(start..self.text.len());
    }
    fn push_marked(&mut self, marked: &str) {
        #[expect(clippy::expect_used, reason = "renderer-marked fragments only")]
        pieces(marked, |control, piece| {
            let start = self.text.len();
            self.text.push_str(piece);
            if control {
                self.controls.push(start..self.text.len());
            }
        })
        .expect("push_marked requires paired control marks");
    }
    #[inline]
    fn marked_buf(&mut self) -> Option<&mut String> {
        None
    }
}

impl<S: PromptSink + ?Sized> PromptSink for &mut S {
    #[inline]
    fn push_str(&mut self, text: &str) {
        (**self).push_str(text);
    }
    #[inline]
    fn push_control(&mut self, marked_token: &str) {
        (**self).push_control(marked_token);
    }
    #[inline]
    fn push_marked(&mut self, marked: &str) {
        (**self).push_marked(marked);
    }
    #[inline]
    fn marked_buf(&mut self) -> Option<&mut String> {
        (**self).marked_buf()
    }
}

/// The segments of a flat `text` whose control tokens stand at `controls`
/// (sorted, non-overlapping, in bounds), matching [`segments`].
pub(crate) fn segments_from_spans(text: &str, controls: &[Range<usize>]) -> Vec<PromptSegment> {
    let mut out = Vec::with_capacity(controls.len() * 2 + 1);
    let mut cursor = 0;
    for span in controls {
        assert!(
            cursor <= span.start && span.start < span.end,
            "control spans must be sorted, non-overlapping, and non-empty"
        );
        if cursor < span.start {
            out.push(PromptSegment::text(&text[cursor..span.start]));
        }
        out.push(PromptSegment::control(&text[span.start..span.end]));
        cursor = span.end;
    }
    if cursor < text.len() {
        out.push(PromptSegment::text(&text[cursor..]));
    }
    out
}

/// The flat prompt a marked prompt spells (the marks removed) and the byte
/// ranges of the control tokens in it, in order: what [`segments`] would
/// yield, in one pass and one copy, for the common case where the flat text
/// is what gets encoded. An error when the marks do not pair up.
pub(crate) fn flatten(marked: &str) -> Result<(String, Vec<Range<usize>>)> {
    #[cfg(test)]
    FLATTEN_CALLS.with(|c| c.set(c.get() + 1));
    let mut text = String::with_capacity(marked.len());
    // The controls of a few turns stand in the first allocation.
    let mut controls = Vec::with_capacity(32);
    pieces(marked, |control, piece| {
        if control {
            controls.push(text.len()..text.len() + piece.len());
        }
        text.push_str(piece);
    })?;
    Ok((text, controls))
}

/// Whether the flat encode of `text`, a prompt whose control tokens stand at
/// `controls`, reads what the segment encode of that prompt reads under
/// `kept`, the ids, in order, of the added tokens that keep their id where a
/// request types them: every added token `added` finds in the text is the
/// next control or a token of `kept`, and no control is left over. An added
/// token of any other kind is a control spelling a request typed, which the
/// segment encode reads as text ([`with_kept`]).
pub(crate) fn flat_encode_keeps(
    added: &AddedTokens,
    kept: &[u32],
    text: &str,
    controls: &[Range<usize>],
) -> bool {
    let mut controls = controls.iter().peekable();
    added.tokens(text).all(|(range, id)| {
        controls.next_if(|control| **control == range).is_some() || kept.binary_search(&id).is_ok()
    }) && controls.next().is_none()
}

/// `segments` with each token of `kept` that a plain segment holds as a
/// control segment of its own, which the segment encode reads as its id.
/// The added tokens of a plain segment are found as the flat encode finds
/// them (`added`: leftmost, and the longest at one place). One that is not
/// of `kept` is a control spelling a request typed: it stays text, whole,
/// with the text around it, and no token is read inside it.
pub(crate) fn with_kept(
    segments: Vec<PromptSegment>,
    added: &AddedTokens,
    kept: &[u32],
) -> Vec<PromptSegment> {
    let mut cut = Vec::with_capacity(segments.len());
    for segment in segments {
        let mut cursor = 0;
        if !segment.allow_special() {
            let text = segment.text_ref().as_str();
            for (range, id) in added.tokens(text) {
                if kept.binary_search(&id).is_ok() {
                    if cursor < range.start {
                        cut.push(PromptSegment::text(&text[cursor..range.start]));
                    }
                    cut.push(PromptSegment::control(&text[range.start..range.end]));
                    cursor = range.end;
                }
            }
        }
        if cursor == 0 {
            cut.push(segment);
        } else if cursor < segment.text_ref().len() {
            cut.push(PromptSegment::text(&segment.text_ref()[cursor..]));
        }
    }
    cut
}

/// `source`, a chat template, with every control spelling `controls` knows
/// written between the marks: compiled so, the template writes control
/// tokens where it writes the spellings, while the same spellings in request
/// text (stripped of marks before the render) stay text. Borrowed when the
/// template writes none.
pub(crate) fn mark_controls<'a>(source: &'a str, controls: &AddedTokens) -> Cow<'a, str> {
    let mut ranges = controls.ranges(source).peekable();
    if ranges.peek().is_none() {
        return Cow::Borrowed(source);
    }
    let mut out = String::with_capacity(source.len());
    write_control_ranges(&mut out, source, ranges);
    Cow::Owned(out)
}

/// Appends `text` to `out`, bracketing each control spelling in `controls` with marks.
pub(crate) fn write_controls(out: &mut String, text: &str, controls: &AddedTokens) {
    write_control_ranges(out, text, controls.ranges(text));
}

fn write_control_ranges(out: &mut String, text: &str, ranges: impl Iterator<Item = Range<usize>>) {
    let mut cursor = 0;
    for range in ranges {
        out.push_str(&text[cursor..range.start]);
        out.push(START);
        out.push_str(&text[range.clone()]);
        out.push(END);
        cursor = range.end;
    }
    out.push_str(&text[cursor..]);
}

/// The special tokens a marked template reads (`bos_token`, `eos_token` and
/// the rest), each between the marks.
pub(crate) fn marked_special_tokens(tokens: &SpecialTokens) -> SpecialTokens {
    let marked = |token: &Option<String>| token.as_deref().map(mark);
    SpecialTokens {
        bos_token: marked(&tokens.bos_token),
        eos_token: marked(&tokens.eos_token),
        unk_token: marked(&tokens.unk_token),
        sep_token: marked(&tokens.sep_token),
        pad_token: marked(&tokens.pad_token),
        cls_token: marked(&tokens.cls_token),
        mask_token: marked(&tokens.mask_token),
        additional_special_tokens: tokens
            .additional_special_tokens
            .iter()
            .map(|token| mark(token))
            .collect(),
    }
}

/// The messages and parameters a template renders. For a marked template
/// (see `ChatTemplateState::mark_controls`), every request string (the
/// messages, the tools, the documents, the template keyword arguments) has
/// its marks removed except validated `control_spans`, which are marked, and
/// the special tokens the template reads are marked; for any other template,
/// the request as given, the tokenizer's special tokens standing in when the
/// caller passed none. Owns the copies it had to make (including when
/// `control_spans` is non-empty), borrows the rest.
pub(crate) struct TemplateInputs<'a> {
    tools: Option<Cow<'a, [Value]>>,
    documents: Option<Cow<'a, [Value]>>,
    template_kwargs: Option<Cow<'a, HashMap<String, Value>>>,
    special_tokens: Cow<'a, SpecialTokens>,
    messages_rewritten: bool,
}

impl<'a> TemplateInputs<'a> {
    /// The inputs of `messages` under `params`: unmarked when `marked_tokens`
    /// is given (with validated `control_spans` marked against `controls` and
    /// special tokens marked), else as given, with `special_tokens` standing in
    /// for the caller's. Returns owned messages when marks were stripped or
    /// spans applied, else the caller's own.
    pub(crate) fn new(
        messages: Cow<'a, [Value]>,
        params: &ChatTemplateParams<'a>,
        marked_tokens: Option<&'a SpecialTokens>,
        special_tokens: &'a SpecialTokens,
        control_spans: &[ControlSpan],
        controls: Option<&AddedTokens>,
    ) -> Result<(Cow<'a, [Value]>, Self)> {
        let Some(marked_tokens) = marked_tokens else {
            let inputs = Self {
                tools: params.tools.map(Cow::Borrowed),
                documents: params.documents.map(Cow::Borrowed),
                template_kwargs: params.template_kwargs.map(Cow::Borrowed),
                special_tokens: Cow::Borrowed(params.special_tokens.unwrap_or(special_tokens)),
                messages_rewritten: false,
            };
            return Ok((messages, inputs));
        };
        let (messages, messages_rewritten) = if control_spans.is_empty() {
            match without_marks(&messages) {
                Cow::Owned(unmarked) => (Cow::Owned(unmarked), true),
                Cow::Borrowed(_) => (messages, false),
            }
        } else {
            (
                strip_and_mark_controls(messages, control_spans, controls)?,
                true,
            )
        };
        Ok((
            messages,
            Self {
                tools: params
                    .tools
                    .map(|tools| tools_without_marks(tools, params.prepared_tools)),
                documents: params.documents.map(without_marks),
                template_kwargs: params.template_kwargs.map(kwargs_without_marks),
                special_tokens: match params.special_tokens {
                    Some(given) => Cow::Owned(marked_special_tokens(given)),
                    None => Cow::Borrowed(marked_tokens),
                },
                messages_rewritten,
            },
        ))
    }

    /// Whether mark stripping or control-span marking rewrote `messages`.
    pub(crate) fn messages_rewritten(&self) -> bool {
        self.messages_rewritten
    }

    /// `params` with its strings replaced by these (a prepared form of the
    /// tools is of the tools as given, so a copy of them drops it).
    pub(crate) fn split<'b>(&'b self, params: ChatTemplateParams<'b>) -> ChatTemplateParams<'b> {
        let tools_copied = matches!(self.tools, Some(Cow::Owned(_)));
        ChatTemplateParams {
            tools: self.tools.as_deref(),
            documents: self.documents.as_deref(),
            template_kwargs: self.template_kwargs.as_deref(),
            special_tokens: Some(&self.special_tokens),
            prepared_tools: if tools_copied {
                None
            } else {
                params.prepared_tools
            },
            ..params
        }
    }
}

#[inline(never)]
fn tools_without_marks<'a>(
    tools: &'a [Value],
    prepared: Option<&PreparedTools>,
) -> Cow<'a, [Value]> {
    match prepared.and_then(|prep| prep.marks_clean_for(tools)) {
        Some(true) => Cow::Borrowed(tools),
        Some(false) => Cow::Owned(strip_slice(tools)),
        None => without_marks(tools),
    }
}

/// Validates `control_spans` against `controls`, strips untrusted marks from
/// every message field, and marks only the trusted control spans.
fn strip_and_mark_controls<'a>(
    messages: Cow<'a, [Value]>,
    control_spans: &[ControlSpan],
    controls: Option<&AddedTokens>,
) -> Result<Cow<'a, [Value]>> {
    let mut spans = Cow::Borrowed(control_spans);
    if !spans.is_sorted_by_key(|s| (s.message, s.range.start)) {
        spans.to_mut().sort_by_key(|s| (s.message, s.range.start));
    }
    let mut prev: Option<(usize, usize)> = None;
    for s in spans.iter() {
        let text = messages
            .get(s.message)
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                anyhow::anyhow!("control span message {} has no string content", s.message)
            })?;
        ensure!(
            s.range.start < s.range.end
                && s.range.end <= text.len()
                && text.is_char_boundary(s.range.start)
                && text.is_char_boundary(s.range.end)
                && prev.is_none_or(|(m, end)| m != s.message || s.range.start >= end),
            "invalid control span {:?} in message {}",
            s.range,
            s.message
        );
        let anchor = strip(&text[s.range.clone()]);
        let covered = !anchor.is_empty()
            && controls.is_some_and(|c| {
                c.ranges(&anchor)
                    .try_fold(0, |end, r| (r.start == end).then_some(r.end))
                    == Some(anchor.len())
            });
        ensure!(
            covered,
            "control span {:?} in message {} does not consist solely of control tokens",
            s.range,
            s.message
        );
        prev = Some((s.message, s.range.end));
    }
    let mut out = messages.into_owned();
    let mut cursor = 0;
    for (idx, msg) in out.iter_mut().enumerate() {
        let start = cursor;
        while cursor < spans.len() && spans[cursor].message == idx {
            cursor += 1;
        }
        if start == cursor {
            if carries_marks(msg) {
                *msg = stripped(msg);
            }
            continue;
        }
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        let marked = mark_content_spans(
            obj["content"].as_str().unwrap_or_default(),
            &spans[start..cursor],
            controls,
        );
        if obj
            .iter()
            .any(|(k, v)| has_marks(k) || (k != "content" && carries_marks(v)))
        {
            *obj = obj
                .iter()
                .filter(|(k, _)| k.as_str() != "content")
                .map(|(k, v)| (strip(k).into_owned(), stripped(v)))
                .collect();
        }
        obj.insert("content".into(), Value::String(marked));
    }
    Ok(Cow::Owned(out))
}

/// Strips marks outside `spans` and marks control spellings inside each span.
fn mark_content_spans(text: &str, spans: &[ControlSpan], controls: Option<&AddedTokens>) -> String {
    let mut out =
        String::with_capacity(text.len() + spans.len() * (START.len_utf8() + END.len_utf8()));
    let mut pos = 0;
    for s in spans {
        out.push_str(&strip(&text[pos..s.range.start]));
        let anchor = strip(&text[s.range.clone()]);
        match controls {
            Some(c) => out.push_str(&mark_controls(&anchor, c)),
            None => out.push_str(&anchor),
        }
        pos = s.range.end;
    }
    out.push_str(&strip(&text[pos..]));
    out
}

fn has_control_match(v: &Value, controls: &AddedTokens) -> bool {
    match v {
        Value::String(s) => controls.ranges(s).next().is_some(),
        Value::Array(a) => a.iter().any(|x| has_control_match(x, controls)),
        Value::Object(o) => o.values().any(|x| has_control_match(x, controls)),
        _ => false,
    }
}

fn perturb_in_place(v: &mut Value, controls: &AddedTokens) {
    match v {
        Value::String(s) => {
            let (mut out, mut at) = (String::new(), 0);
            for r in controls.ranges(s) {
                out.push_str(&s[at..r.start]);
                let all_ws = s[r.clone()].chars().all(char::is_whitespace);
                let sub = |c: char| {
                    if !all_ws && c.is_whitespace() {
                        c
                    } else {
                        START
                    }
                };
                out.extend(s[r.clone()].chars().map(sub));
                at = r.end;
            }
            if at > 0 {
                out.push_str(&s[at..]);
                *s = out;
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| perturb_in_place(x, controls)),
        Value::Object(o) => o.values_mut().for_each(|x| perturb_in_place(x, controls)),
        _ => {}
    }
}

/// Returns perturbed copies of `user`/`system`/`developer`/`tool` message `content` values for
/// Render 2, or `None` with zero allocations when clean.
pub(crate) fn perturb_messages(messages: &[Value], controls: &AddedTokens) -> Option<Vec<Value>> {
    let ok = |m: &Value| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("user" | "system" | "developer" | "tool")
        )
    };
    let hit = messages
        .iter()
        .filter(|m| ok(m))
        .filter_map(|m| m.get("content"))
        .any(|c| has_control_match(c, controls));
    if !hit {
        return None;
    }
    let mut out = messages.to_vec();
    out.iter_mut()
        .filter(|m| ok(m))
        .filter_map(|m| m.get_mut("content"))
        .for_each(|c| perturb_in_place(c, controls));
    Some(out)
}

/// Aligns Render 1 (`text`) against Render 2 (`probe`) up to `prefix_start` and builds segments
/// with full-match masked replay; on probe absence or divergence keeps `prefix_start..` protected.
pub(crate) fn provenance_segments(
    text: &str,
    probe: Option<&str>,
    prefix_start: usize,
    controls: &AddedTokens,
) -> Option<(Vec<PromptSegment>, Box<str>)> {
    let mut untrusted: Vec<Range<usize>> = Vec::new();
    if let Some(probe) = probe {
        let (mut aligned, mut pi) = (true, probe.chars());
        for (off, tc) in text[..prefix_start].char_indices() {
            match pi.next() {
                Some(pc) if tc == pc => {}
                Some(pc) if pc == START => {
                    let end = off + tc.len_utf8();
                    match untrusted.last_mut().filter(|r| r.end == off) {
                        Some(last) => last.end = end,
                        None => untrusted.push(off..end),
                    }
                }
                _ => {
                    aligned = false;
                    break;
                }
            }
        }
        if !aligned || pi.next().is_some() {
            tracing::debug!("provenance probe diverged from render; falling back");
            untrusted.clear();
        }
    }
    if prefix_start < text.len() {
        untrusted.push(prefix_start..text.len());
    }
    let (mut segs, mut replay) = (Vec::new(), String::with_capacity(text.len()));
    let (mut seg_at, mut rep_at, mut ui, mut masked) = (0, 0, 0, false);
    let mask = |c: char| if c == ' ' { '_' } else { ' ' };
    for r in controls.ranges(text) {
        while untrusted.get(ui).is_some_and(|u| u.end <= r.start) {
            ui += 1;
        }
        if untrusted.get(ui).is_some_and(|u| u.start < r.end) {
            replay.push_str(&text[rep_at..r.start]);
            replay.extend(text[r.clone()].chars().map(mask));
            (rep_at, masked) = (r.end, true);
        } else {
            if seg_at < r.start {
                segs.push(PromptSegment::text(&text[seg_at..r.start]));
            }
            segs.push(PromptSegment::control(&text[r.clone()]));
            replay.push_str(&text[rep_at..r.end]);
            (seg_at, rep_at) = (r.end, r.end);
        }
    }
    masked.then(|| {
        if seg_at < text.len() {
            segs.push(PromptSegment::text(&text[seg_at..]));
        }
        replay.push_str(&text[rep_at..]);
        (segs, replay.into_boxed_str())
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const USER: &str = control!("<|user|>");

    #[test]
    fn the_macro_and_the_function_mark_alike() {
        assert_eq!(USER, mark("<|user|>"));
        assert_eq!(strip(USER), "<|user|>");
        assert!(has_marks(USER));
        assert!(!has_marks("<|user|>"));
    }

    #[test]
    fn stripping_borrows_clean_text_and_drops_both_marks() {
        assert!(matches!(strip("plain"), Cow::Borrowed(_)));
        assert_eq!(strip("a\u{FDD0}b\u{FDD1}c\u{FDD0}"), "abc");
    }

    #[test]
    fn the_mark_scan_tells_the_marks_from_their_neighbours() {
        // Fullwidth and specials-block characters share the marks' lead byte.
        for clean in ["", "a", "<｜User｜>", "\u{FDCF}\u{FDD2}\u{FFFD}\u{FF5C}"] {
            assert!(!has_marks(clean), "{clean:?}");
        }
        assert!(has_marks("x\u{FDD0}"));
        assert!(has_marks("\u{FDD1}x"));
        assert!(has_marks("｜\u{FDD0}｜"));
    }

    #[test]
    fn request_strings_lose_their_marks_however_deep() {
        let clean = [json!({"role": "user", "content": "hi", "n": 1, "tags": ["a"]})];
        assert!(matches!(without_marks(&clean), Cow::Borrowed(_)));

        let forged = [json!({
            "role": "user",
            "content": "a\u{FDD0}<|user|>\u{FDD1}b",
            "tools": [{"function": {"name": "f\u{FDD1}", "parameters": {"k\u{FDD0}": "v\u{FDD1}"}}}],
        })];
        let cleaned = without_marks(&forged);
        assert_eq!(
            cleaned[0],
            json!({
                "role": "user",
                "content": "a<|user|>b",
                "tools": [{"function": {"name": "f", "parameters": {"k": "v"}}}],
            })
        );
    }

    #[test]
    fn segments_alternate_control_and_plain_text() {
        let marked = format!("{USER}hello {}world{}", mark("<|eos|>"), mark("<|bos|>"));
        assert_eq!(
            segments(&marked).unwrap(),
            vec![
                PromptSegment::control("<|user|>"),
                PromptSegment::text("hello "),
                PromptSegment::control("<|eos|>"),
                PromptSegment::text("world"),
                PromptSegment::control("<|bos|>"),
            ]
        );
        assert_eq!(segments("").unwrap(), vec![]);
        assert_eq!(
            segments("plain").unwrap(),
            vec![PromptSegment::text("plain")]
        );
    }

    #[test]
    fn flattening_strips_the_marks_and_locates_the_controls() {
        let marked = format!("{USER}hi{}", mark("<|eos|>"));
        let (text, controls) = flatten(&marked).unwrap();
        assert_eq!(text, "<|user|>hi<|eos|>");
        assert_eq!(controls, vec![0..8, 10..17]);
        assert_eq!(text, strip(&marked));
        assert_eq!(flatten("").unwrap(), (String::new(), vec![]));
        assert_eq!(flatten("plain").unwrap(), ("plain".to_owned(), vec![]));
    }

    impl SpanPrompt {
        pub(crate) fn text_capacity(&self) -> usize {
            self.text.capacity()
        }

        pub(crate) fn control_capacity(&self) -> usize {
            self.controls.capacity()
        }
    }

    #[test]
    fn span_prompt_and_segments_from_spans_match_flatten_and_segments() {
        let before_direct = DIRECT_SPAN_CALLS.with(std::cell::Cell::get);
        let empty = SpanPrompt::with_capacity(0, 0);
        assert_eq!(
            DIRECT_SPAN_CALLS.with(std::cell::Cell::get) - before_direct,
            1
        );
        assert!(empty.text.is_empty());
        assert!(empty.controls.is_empty());
        assert_eq!(segments_from_spans(&empty.text, &empty.controls), vec![]);

        // Offset-0, adjacent, look-alike plain text, push_marked after prior bytes, and trailing control.
        let before_flatten = FLATTEN_CALLS.with(std::cell::Cell::get);
        let mut spans = SpanPrompt::with_capacity(128, 8);
        assert!(spans.text.capacity() >= 128);
        assert!(spans.controls.capacity() >= 8);
        spans.push_control(control!("<bos>"));
        spans.push_control(control!("<usr>"));
        spans.push_str("plain</think>text");
        spans.push_marked(&format!(
            "mid{}<end>{}tail",
            control!("<c1>"),
            control!("<c2>")
        ));
        spans.push_control(control!("<eos>"));
        assert_eq!(
            FLATTEN_CALLS.with(std::cell::Cell::get),
            before_flatten,
            "SpanPrompt must not call flatten"
        );

        let marked = format!(
            "{}{}plain</think>textmid{}<end>{}tail{}",
            control!("<bos>"),
            control!("<usr>"),
            control!("<c1>"),
            control!("<c2>"),
            control!("<eos>"),
        );
        let (flat_text, flat_controls) = flatten(&marked).expect("paired marks");
        assert_eq!(FLATTEN_CALLS.with(std::cell::Cell::get) - before_flatten, 1);
        assert_eq!(spans.text, flat_text);
        assert_eq!(spans.controls, flat_controls);
        assert_eq!(spans.controls[0], 0..5);
        assert_eq!(&spans.text[spans.controls[0].clone()], "<bos>");
        assert_eq!(spans.controls[1], 5..10);
        assert_eq!(&spans.text[spans.controls[1].clone()], "<usr>");
        let lookalike_pos = spans.text.find("</think>").expect("look-alike text");
        assert!(
            spans
                .controls
                .iter()
                .all(|r| r.end <= lookalike_pos || r.start >= lookalike_pos + "</think>".len()),
            "plain look-alike must not fall inside any control span"
        );
        let last = spans.controls.last().expect("trailing eos span");
        assert_eq!(last.end, spans.text.len());
        assert_eq!(&spans.text[last.clone()], "<eos>");

        let from_spans = segments_from_spans(&spans.text, &spans.controls);
        let from_marked = segments(&marked).expect("paired marks");
        assert_eq!(from_spans, from_marked);

        // Fail-closed contract checks (no silent fallback on bad inputs).
        assert!(std::panic::catch_unwind(|| unmark("<bos>")).is_err());
        #[cfg(debug_assertions)]
        {
            assert!(std::panic::catch_unwind(|| unmark("\u{FDD0}\u{FDD1}")).is_err());
            assert!(std::panic::catch_unwind(|| unmark(
                "\u{FDD0}<a>\u{FDD1}plain\u{FDD0}<b>\u{FDD1}"
            ))
            .is_err());
        }
        assert!(std::panic::catch_unwind(|| {
            let mut s = SpanPrompt::with_capacity(16, 2);
            s.push_marked("\u{FDD0}<unclosed>");
        })
        .is_err());
        assert!(
            std::panic::catch_unwind(|| segments_from_spans("abcdefgh", &[0..5, 4..8])).is_err()
        );
        assert!(std::panic::catch_unwind(|| segments_from_spans(
            "abcd",
            std::slice::from_ref(&(2..2))
        ))
        .is_err());
    }

    /// The one scan of a marked prompt, held to the reading by two searches a
    /// mark that it took the place of.
    mod one_scan {
        use super::*;

        /// `marked` read by two searches a mark, as both readers read it before
        /// the one scan: the reading the scan is held to.
        fn segments_by_searches(marked: &str) -> Result<Vec<PromptSegment>> {
            let mut segments = Vec::new();
            let mut rest = marked;
            while let Some(start) = rest.find(START) {
                let (plain, after) = rest.split_at(start);
                if !plain.is_empty() {
                    if plain.contains(END) {
                        bail!("a control-token mark closes before one opens");
                    }
                    segments.push(PromptSegment::text(plain));
                }
                let after = &after[START.len_utf8()..];
                let Some(end) = after.find(END) else {
                    bail!("a control-token mark opens and never closes");
                };
                let spelling = &after[..end];
                if spelling.is_empty() || spelling.contains(START) {
                    bail!("a control-token mark holds no single spelling");
                }
                segments.push(PromptSegment::control(spelling));
                rest = &after[end + END.len_utf8()..];
            }
            if !rest.is_empty() {
                if rest.contains(END) {
                    bail!("a control-token mark closes before one opens");
                }
                segments.push(PromptSegment::text(rest));
            }
            Ok(segments)
        }

        fn flatten_by_searches(marked: &str) -> Result<(String, Vec<Range<usize>>)> {
            let mut text = String::with_capacity(marked.len());
            let mut controls = Vec::new();
            let mut rest = marked;
            while let Some(start) = rest.find(START) {
                let (plain, after) = rest.split_at(start);
                if plain.contains(END) {
                    bail!("a control-token mark closes before one opens");
                }
                text.push_str(plain);
                let after = &after[START.len_utf8()..];
                let Some(end) = after.find(END) else {
                    bail!("a control-token mark opens and never closes");
                };
                let spelling = &after[..end];
                if spelling.is_empty() || spelling.contains(START) {
                    bail!("a control-token mark holds no single spelling");
                }
                controls.push(text.len()..text.len() + spelling.len());
                text.push_str(spelling);
                rest = &after[end + END.len_utf8()..];
            }
            if rest.contains(END) {
                bail!("a control-token mark closes before one opens");
            }
            text.push_str(rest);
            Ok((text, controls))
        }

        #[test]
        fn the_one_scan_reads_what_two_searches_a_mark_read() {
            // Both marks, their two neighbours in the code space, a character
            // that ends as the opening mark does behind another lead byte, one
            // that holds the marks' middle byte, and a letter.
            const SYMBOLS: [&str; 7] = [
                "\u{FDD0}", "\u{FDD1}", "\u{FDCF}", "\u{FDD2}", "\u{0DD0}", "\u{B7}", "a",
            ];
            // Every string of up to five symbols.
            let mut strings = vec![String::new()];
            let mut last = 0..1;
            for _ in 0..5 {
                let from = strings.len();
                for index in last {
                    for symbol in SYMBOLS {
                        let longer = format!("{}{symbol}", strings[index]);
                        strings.push(longer);
                    }
                }
                last = from..strings.len();
            }
            assert_eq!(strings.len(), 19_608);
            let read = |marked: &str| {
                let text = |error: anyhow::Error| error.to_string();
                assert_eq!(
                    flatten(marked).map_err(text),
                    flatten_by_searches(marked).map_err(text),
                    "{marked:?}"
                );
                assert_eq!(
                    segments(marked).map_err(text),
                    segments_by_searches(marked).map_err(text),
                    "{marked:?}"
                );
            };
            // Behind zero to seven plain bytes, so that a mark stands at every
            // place of a step.
            for string in &strings {
                for pad in 0..8 {
                    read(&format!("{}{string}", &"xxxxxxx"[..pad]));
                }
            }
            // A control behind and before plain runs of many steps.
            for run in [8, 9, 15, 16, 17, 64, 200] {
                let plain = "x".repeat(run);
                read(&format!("{plain}{USER}{plain}"));
                read(&format!("{plain}\u{FDD1}{plain}"));
                read(&format!("{plain}{USER}{plain}\u{FDD0}{plain}"));
            }
        }

        /// Verifies `pieces_long` -> `next_mark_long` handoffs on malformed and dense marks.
        #[test]
        fn dense_handoffs_and_malformed_marks_match_search_oracle() {
            let text = |error: anyhow::Error| error.to_string();
            let check = |marked: &str| {
                assert_eq!(
                    flatten(marked).map_err(text),
                    flatten_by_searches(marked).map_err(text),
                    "flatten mismatch on len={}",
                    marked.len()
                );
                assert_eq!(
                    segments(marked).map_err(text),
                    segments_by_searches(marked).map_err(text),
                    "segments mismatch on len={}",
                    marked.len()
                );
            };

            // Explicit malformed forms through both memchr (`η`) and scalar (`\u{F437}`) handoffs.
            for dense in ["η".repeat(20), "\u{F437}".repeat(20)] {
                let pad = "a".repeat(80);
                // 1. END without BEGIN.
                let end_only = format!("{dense}{pad}\u{FDD1}{pad}");
                assert_eq!(
                    flatten(&end_only).unwrap_err().to_string(),
                    flatten("<|a|>\u{FDD1}").unwrap_err().to_string()
                );
                check(&end_only);
                // 2. BEGIN left open.
                let open_only = format!("{dense}{pad}\u{FDD0}<|a|>{pad}");
                assert_eq!(
                    flatten(&open_only).unwrap_err().to_string(),
                    flatten("\u{FDD0}<|a|>").unwrap_err().to_string()
                );
                check(&open_only);
                // 3. Nested BEGIN.
                let nested = format!("{dense}{pad}\u{FDD0}x\u{FDD0}y\u{FDD1}{pad}");
                assert_eq!(
                    flatten(&nested).unwrap_err().to_string(),
                    flatten("\u{FDD0}x\u{FDD0}y\u{FDD1}")
                        .unwrap_err()
                        .to_string()
                );
                check(&nested);
                // 4. Empty mark pair.
                let empty = format!("{dense}{pad}\u{FDD0}\u{FDD1}{pad}");
                assert_eq!(
                    flatten(&empty).unwrap_err().to_string(),
                    flatten("\u{FDD0}\u{FDD1}").unwrap_err().to_string()
                );
                check(&empty);
            }

            // First mark found after a handoff is END (memchr path and scalar path) or START.
            for inner in ["η".repeat(5), "\u{F437}".repeat(20)] {
                let s = format!("{}{}{}", "a".repeat(10), mark(&inner), "a".repeat(70));
                assert_eq!(flatten(&s).unwrap().1, vec![10..10 + inner.len()]);
                check(&s);
                let after_dense = format!("{}{}{}", inner, mark("tok"), "a".repeat(70));
                assert_eq!(
                    flatten(&after_dense).unwrap().1,
                    vec![inner.len()..inner.len() + 3]
                );
                check(&after_dense);
            }

            // 600 generated dense strings mixing valid, unpaired, and nested marks across handoffs.
            const CHUNKS: &[&str] = &[
                "\u{F437}\u{F437}\u{F437}\u{F437}",
                "\u{FDD2}\u{FDD2}\u{FDD2}\u{FDD2}",
                "\u{00B7}\u{00B7}\u{00B7}\u{00B7}\u{00B7}\u{00B7}",
                "ηηηηηη",
                "aaaaaaaaaaaa",
                "\u{FDD0}",
                "\u{FDD1}",
            ];
            let mut st = 0xD1B5_4A32_D192_ED03u64;
            let mut buf = String::with_capacity(640);
            for _ in 0..600 {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let n = 10 + (st as usize) % 35;
                buf.clear();
                for _ in 0..n {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    let idx = if (st & 15) == 0 {
                        5 + ((st >> 4) as usize & 1)
                    } else {
                        (st as usize) % 5
                    };
                    buf.push_str(CHUNKS[idx]);
                }
                check(&buf);
            }
        }
    }

    #[test]
    fn unpaired_marks_are_an_error() {
        for malformed in [
            "\u{FDD0}<|a|>",
            "<|a|>\u{FDD1}",
            "\u{FDD0}\u{FDD1}",
            "\u{FDD0}x\u{FDD0}y\u{FDD1}",
        ] {
            assert!(segments(malformed).is_err(), "{malformed:?}");
            assert!(flatten(malformed).is_err(), "{malformed:?}");
        }
    }

    fn has_marks_oracle(text: &str) -> bool {
        let bytes = text.as_bytes();
        let mut from = 0;
        while let Some(at) = bytes[from..].iter().position(|&b| b == 0xEF) {
            let at = from + at;
            if bytes.get(at + 1) == Some(&0xB7) && matches!(bytes.get(at + 2), Some(0x90 | 0x91)) {
                return true;
            }
            from = at + 1;
        }
        false
    }

    /// Compares `has_marks` and `middle` against the byte walk across edge cases
    /// and a seeded sweep of one million strings.
    #[test]
    fn has_marks_and_middle_match_byte_walk_oracle() {
        let check = |s: &str| {
            let got = has_marks(s);
            let want = has_marks_oracle(s);
            assert_eq!(got, want, "has_marks mismatch on len={} {s:?}", s.len());
            assert_eq!(
                middle(s.as_bytes()),
                s.as_bytes().iter().position(|&b| b == MIDDLE),
                "middle mismatch on len={}",
                s.len()
            );
        };

        // Empty, tiny, single-byte, cut-short trailing bytes, and repeated 0xEF/0xB7.
        check("");
        check("a");
        check("ab");
        check("η");
        check("з");
        check("\u{FF01}");
        check("\u{FDD2}");
        check("\u{FDCF}");
        assert_eq!(middle(&[0xEF]), None);
        assert_eq!(middle(&[0xEF, 0xB7]), Some(1));
        assert_eq!(middle(&[0xEF, 0xEF, 0xEF, 0xB7]), Some(3));
        assert_eq!(middle(&[0xB7]), Some(0));

        // Every mark and back-to-back pair at offsets 0..=80, ASCII and multibyte neighbors.
        let mut buf = String::new();
        for offset in 0..=80 {
            for mark_seq in [
                "\u{FDD0}",
                "\u{FDD1}",
                "\u{FDD0}\u{FDD1}",
                "\u{FDD1}\u{FDD0}",
                "\u{FDD0}\u{FDD0}",
                "\u{FDD2}",
                "\u{FDCF}",
            ] {
                for pad in ["a", "η", "\u{FF01}", "中"] {
                    buf.clear();
                    while buf.len() < offset {
                        buf.push_str(pad);
                    }
                    buf.push_str(mark_seq);
                    check(&buf);
                    buf.push_str("η\u{FF01}z");
                    check(&buf);
                }
            }
        }

        // 1 MiB unmarked and 1 MiB with one mark in the last three bytes.
        let mut meg = "a".repeat(1_048_576);
        check(&meg);
        meg.truncate(1_048_573);
        meg.push(START);
        assert!(has_marks(&meg));
        check(&meg);
        meg.pop();
        meg.push(END);
        assert!(has_marks(&meg));
        check(&meg);

        // Seeded sweep of 1,000,000 strings spanning short, >=64, >=80, >=256, and >=2048 B.
        const ATOMS: &[&str] = &[
            "a",
            "bc",
            "01234567",
            "η",
            "з",
            "\u{FF01}",
            "\u{FEFF}",
            "\u{FDD2}",
            "\u{FDCF}",
            "中文",
            "\u{F437}\u{F437}\u{F437}\u{F437}",
            "aaaaaaaaaaaaaaaa",
            "ηηηηηηηη",
            "\u{FDD2}\u{FDD2}\u{FDD2}\u{FDD2}",
            "\u{00B7}\u{00B7}\u{00B7}\u{00B7}\u{00B7}\u{00B7}\u{00B7}\u{00B7}",
            "0123456789abcdef0123456789abcdef",
        ];
        let mut st = 0x517C_C1B7_2722_0A95u64;
        let (mut ge64, mut ge80, mut ge256, mut ge2048) =
            ((0u32, 0u32), (0u32, 0u32), (0u32, 0u32), (0u32, 0u32));
        for i in 0..1_000_000usize {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            // Stratified lengths so every threshold (64, 80, 256, 2048) is reached in number.
            let target = match i & 255 {
                0 => 2048 + ((st as usize) & 511),
                1..=7 => 256 + ((st as usize) & 511),
                8..=63 => 64 + ((st as usize) & 127),
                _ => (st as usize) % 64,
            };
            buf.clear();
            while buf.len() < target {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let atom = if target >= 64 {
                    ATOMS[10 + ((st as usize) % 6)]
                } else {
                    ATOMS[(st as usize) % 10]
                };
                buf.push_str(atom);
            }
            if (((i >> 8) ^ i) & 3) == 0 && !buf.is_empty() {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                let mark_ch = if (st & 1) == 0 { START } else { END };
                let at = buf.floor_char_boundary((st as usize) % (buf.len() + 1));
                buf.insert(at, mark_ch);
            }
            let got = has_marks(&buf);
            let want = has_marks_oracle(&buf);
            assert_eq!(got, want, "has_marks mismatch on len={}", buf.len());
            assert_eq!(
                middle(buf.as_bytes()),
                buf.as_bytes().iter().position(|&b| b == MIDDLE)
            );
            let len = buf.len();
            let bump = |pair: &mut (u32, u32)| {
                if want {
                    pair.1 += 1;
                } else {
                    pair.0 += 1;
                }
            };
            if len >= 64 {
                bump(&mut ge64);
            }
            if len >= 80 {
                bump(&mut ge80);
            }
            if len >= 256 {
                bump(&mut ge256);
            }
            if len >= 2048 {
                bump(&mut ge2048);
            }
        }
        // Of the 1M strings (unmarked / marked): >=64 202,950 / 76,634, >=80 178,497 / 59,515,
        // >=256 23,442 / 7,814, >=2048 2,930 / 977.
        assert!(ge64.0 > 100_000 && ge64.1 > 40_000, "ge64={ge64:?}");
        assert!(ge80.0 > 100_000 && ge80.1 > 40_000, "ge80={ge80:?}");
        assert!(ge256.0 > 20_000 && ge256.1 > 5_000, "ge256={ge256:?}");
        assert!(ge2048.0 > 2_000 && ge2048.1 > 500, "ge2048={ge2048:?}");
    }

    #[test]
    fn has_marks_bytes_matches_plain_loop_across_lengths_0_to_66_and_invalid_utf8() {
        fn plain_has_marks_ref(bytes: &[u8]) -> bool {
            let mut i = 0;
            while i + 2 < bytes.len() {
                if bytes[i] == 0xEF
                    && bytes[i + 1] == 0xB7
                    && (bytes[i + 2] == 0x90 || bytes[i + 2] == 0x91)
                {
                    return true;
                }
                i += 1;
            }
            false
        }

        let literals: [(&[u8], bool); 16] = [
            (b"", false),
            (b"\xEF", false),
            (b"\xEF\xB7", false),
            (b"\xEF\xB7\x90", true),
            (b"\xEF\xB7\x91", true),
            (b"\xEF\xB7\x8F", false),
            (b"\xEF\xB7\x92", false),
            (b"\xEF\xB6\x90", false),
            (b"\xEE\xB7\x90", false),
            (b"\xFF\xFE\xEF\xB7\x90", true),
            (b"\x80\xEF\xB7\x80", false),
            (b"abc\xEF\xB7", false),
            (b"\xEF\xEF\xB7\x91", true),
            ("plain_ascii_short_key".as_bytes(), false),
            ("caf\u{00E9}_\u{4E2D}\u{6587}_\u{FF01}".as_bytes(), false),
            ("caf\u{00E9}\u{FDD0}\u{4E2D}".as_bytes(), true),
        ];
        for (bytes, want) in literals {
            assert_eq!(has_marks_bytes(bytes), want, "literal {bytes:02X?}");
            if let Ok(s) = std::str::from_utf8(bytes) {
                assert_eq!(has_marks(s), want, "literal str {s:?}");
            }
        }

        for len in [3usize, 7, 8, 15, 16, 31, 32, 62, 63, 64, 65, 66] {
            let ascii = vec![b'a'; len];
            assert!(!has_marks_bytes(&ascii), "ascii len={len}");
            let mut non_ascii = vec![b'a'; len];
            non_ascii[0] = 0xC3;
            non_ascii[1] = 0xA9;
            assert!(!has_marks_bytes(&non_ascii), "clean non-ascii len={len}");
            for mark_tail in [0x90u8, 0x91] {
                for pos in 0..=(len - 3) {
                    let mut buf = vec![b'x'; len];
                    buf[pos] = 0xEF;
                    buf[pos + 1] = 0xB7;
                    buf[pos + 2] = mark_tail;
                    assert!(
                        has_marks_bytes(&buf),
                        "missed mark 0x{mark_tail:02X} at pos={pos} len={len}"
                    );
                    let s = std::str::from_utf8(&buf).unwrap();
                    assert!(
                        has_marks(s),
                        "missed str mark 0x{mark_tail:02X} at pos={pos} len={len}"
                    );
                }
            }
        }

        const ALPHA: [u8; 8] = [b'a', 0x7F, 0x80, 0xEF, 0xB7, 0x90, 0x91, 0x92];
        let mut tested = 0usize;
        let mut buf = Vec::with_capacity(66);
        for len in 0..=4usize {
            let total = ALPHA.len().pow(len as u32);
            for mut code in 0..total {
                buf.clear();
                for _ in 0..len {
                    buf.push(ALPHA[code % ALPHA.len()]);
                    code /= ALPHA.len();
                }
                let want = plain_has_marks_ref(&buf);
                assert_eq!(has_marks_bytes(&buf), want, "exhaustive {buf:02X?}");
                if let Ok(s) = std::str::from_utf8(&buf) {
                    assert_eq!(has_marks(s), want, "exhaustive str {s:?}");
                }
                tested += 1;
            }
        }

        const CHUNKS: [&[u8]; 13] = [
            b"a",
            b"ab",
            b"\xEF",
            b"\xEF\xB7",
            b"\xB7\x90",
            b"\xEF\xB7\x8F",
            b"\xEF\xB7\x92",
            b"\xEF\xB7\x90",
            b"\xEF\xB7\x91",
            b"\xC3\xA9",
            b"\xE4\xB8\xAD",
            b"\xFF",
            b"\x80",
        ];
        let mut st = 0x5A17_0064_CAFE_BABEu64;
        let mut next = || -> u64 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };
        for len in 5..=66usize {
            for _ in 0..1_000 {
                buf.clear();
                while buf.len() < len {
                    let c = CHUNKS[(next() as usize) % CHUNKS.len()];
                    let take = (len - buf.len()).min(c.len());
                    buf.extend_from_slice(&c[..take]);
                }
                let want = plain_has_marks_ref(&buf);
                assert_eq!(
                    has_marks_bytes(&buf),
                    want,
                    "dense len={len} buf={buf:02X?}"
                );
                if let Ok(s) = std::str::from_utf8(&buf) {
                    assert_eq!(has_marks(s), want, "dense str len={len} {s:?}");
                }
                tested += 1;
            }
        }
        assert_eq!(tested, 66_681);
    }

    /// Verifies `has_marks`, `flatten`, and `segments` across dense runs, exits, and thresholds.
    #[test]
    fn dense_runs_and_mode_switches_match_oracle_at_every_boundary_offset() {
        let carriers = ["\u{00B7}", "\u{03B7}", "\u{FDD2}", "\u{FF0C}", "\u{F437}"];
        let marked_ctrl = mark("<|c|>");

        for &carrier in &carriers {
            let dense_block = carrier.repeat(320 / carrier.len());
            let sparse_block = "a".repeat(160);
            let alt = format!("{dense_block}{sparse_block}{dense_block}");
            assert!(!has_marks(&alt));
            assert_eq!(flatten(&alt).unwrap().0, alt);

            // Check five boundary windows: start (<=48), scalar exit (240..=295), dense->sparse
            // (310..=345), sparse->dense (465..=505), and tail (last 40 bytes).
            let base = format!("{dense_block}{sparse_block}{dense_block}{sparse_block}");
            let mut boundaries: Vec<usize> = base.char_indices().map(|(i, _)| i).collect();
            boundaries.push(base.len());
            for &pos in &boundaries {
                let near_start = pos <= 48;
                let near_scalar_end = (240..=295).contains(&pos);
                let near_dense_sparse = (310..=345).contains(&pos);
                let near_sparse_dense = (465..=505).contains(&pos);
                let near_tail = pos + 40 >= base.len();
                if !(near_start
                    || near_scalar_end
                    || near_dense_sparse
                    || near_sparse_dense
                    || near_tail)
                {
                    continue;
                }
                let mut with_mark = String::with_capacity(base.len() + marked_ctrl.len());
                with_mark.push_str(&base[..pos]);
                with_mark.push_str(&marked_ctrl);
                with_mark.push_str(&base[pos..]);
                assert!(
                    has_marks(&with_mark),
                    "missed mark at {pos} for {carrier:?}"
                );
                let mut end_only = String::with_capacity(base.len() + 3);
                end_only.push_str(&base[..pos]);
                end_only.push(END);
                end_only.push_str(&base[pos..]);
                assert!(has_marks(&end_only), "missed END mark at {pos}");
                let (flat, ranges) = flatten(&with_mark).unwrap();
                assert_eq!(ranges, vec![pos..pos + 5], "flatten mismatch at {pos}");
                assert_eq!(flat.len(), base.len() + 5);
                let segs = segments(&with_mark).unwrap();
                assert!(segs
                    .iter()
                    .any(|s| s.allow_special() && s.text_ref() == "<|c|>"));
            }
        }

        // Scalar-stretch exit pins: marks at stop-1, stop, stop+1, stop+2 after 1 and 2 stretches.
        let end_at_stop = format!("{}{}\u{FDD1}", "\u{F437}".repeat(10), "a".repeat(238));
        assert!(has_marks(&end_at_stop));
        assert_eq!(
            strip(&end_at_stop),
            format!("{}{}", "\u{F437}".repeat(10), "a".repeat(238))
        );
        for reps in [10usize, 100] {
            let prefix = "\u{F437}".repeat(reps);
            for gap in 0..=700 {
                let mut s = String::with_capacity(prefix.len() + gap + 3);
                s.push_str(&prefix);
                for _ in 0..gap {
                    s.push('a');
                }
                for mark_ch in [START, END] {
                    s.push(mark_ch);
                    assert!(has_marks(&s), "missed {mark_ch:?} reps={reps} gap={gap}");
                    assert_eq!(strip(&s).len(), prefix.len() + gap);
                    s.pop();
                }
            }
        }

        // Exact total-length threshold sweep (63/64/65 for has_marks, 79/80/81 for pieces).
        for target_len in [
            11usize, 12, 13, 27, 31, 32, 33, 62, 63, 64, 65, 66, 78, 79, 80, 81, 82,
        ] {
            let pad_len = target_len - marked_ctrl.len();
            for pos in 0..=pad_len {
                let mut s = "a".repeat(pad_len);
                s.insert_str(pos, &marked_ctrl);
                assert_eq!(s.len(), target_len);
                assert!(has_marks(&s), "missed mark at pos={pos} len={target_len}");
                let (flat, ranges) = flatten(&s).unwrap();
                assert_eq!(
                    ranges,
                    vec![pos..pos + 5],
                    "flatten pos={pos} len={target_len}"
                );
                assert_eq!(flat.len(), pad_len + 5);
            }
        }
    }

    #[test]
    fn strip_and_mark_controls_sorts_walks_messages_and_rejects_non_control_spans() {
        use crate::native::Added;

        let controls = AddedTokens::build(&[
            Added::plain("[IMG]".to_string(), 10),
            Added::plain("[IMG_END]".to_string(), 11),
            Added::plain("[/INST]".to_string(), 4),
        ])
        .unwrap()
        .unwrap();

        let messages = vec![
            json!({"role": "user", "content": "[IMG][IMG_END] text [IMG]"}),
            json!({"role": "user", "content": "middle \u{FDD0}[IMG]\u{FDD1}"}),
            json!({"role": "user", "content": "last [IMG]"}),
        ];
        let spans = [
            ControlSpan {
                message: 2,
                range: 5..10,
            },
            ControlSpan {
                message: 0,
                range: 5..14,
            },
            ControlSpan {
                message: 0,
                range: 0..5,
            },
        ];
        let out = strip_and_mark_controls(Cow::Owned(messages), &spans, Some(&controls)).unwrap();
        assert_eq!(
            out[0]["content"].as_str().unwrap(),
            format!("{}{} text [IMG]", mark("[IMG]"), mark("[IMG_END]"))
        );
        assert_eq!(out[1]["content"].as_str().unwrap(), "middle [IMG]");
        assert_eq!(
            out[2]["content"].as_str().unwrap(),
            format!("last {}", mark("[IMG]"))
        );

        let too_short = vec![json!({"role": "user", "content": "[IMG]"})];
        assert!(strip_and_mark_controls(
            Cow::Owned(too_short),
            &[ControlSpan {
                message: 0,
                range: 0..4,
            }],
            Some(&controls),
        )
        .is_err());

        let too_wide = vec![json!({"role": "user", "content": "[IMG] x [/INST]"})];
        assert!(strip_and_mark_controls(
            Cow::Owned(too_wide),
            &[ControlSpan {
                message: 0,
                range: 0..15,
            }],
            Some(&controls),
        )
        .is_err());
    }

    #[test]
    fn template_inputs_prepared_tools_marks_verdict_guards_strips_and_races() {
        use std::{
            sync::{Arc, Condvar, Mutex},
            thread,
            time::{Duration, Instant},
        };

        use serde_json::json;

        use crate::chat_template::PreparedTools;

        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<PreparedTools>(), 96);

        let plain = SpecialTokens::default();
        let marked = SpecialTokens::default();
        let clean_msgs = vec![json!({"role": "user", "content": "hi"})];

        // Measure message-only scans once so tool scan counts stay decoupled from messages.
        let msg_scans_start = slice_carries_marks_calls();
        let (msg_only_out, msg_only_inputs) = TemplateInputs::new(
            Cow::Borrowed(&clean_msgs),
            &ChatTemplateParams::default(),
            Some(&marked),
            &plain,
            &[],
            None,
        )
        .unwrap();
        let msg_scans = slice_carries_marks_calls() - msg_scans_start;
        assert!(matches!(msg_only_out, Cow::Borrowed(_)));
        assert!(!msg_only_inputs.messages_rewritten());
        assert!(msg_only_inputs.tools.is_none());

        // Clean PreparedTools records true once and borrows tools without re-scanning.
        let clean_tools = vec![
            json!({"type": "function", "function": {"name": "get_weather", "description": "Fetch weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}),
            json!({"type": "function", "function": {"name": "list_alerts", "description": "List active alerts", "parameters": {"type": "object"}}}),
        ];
        let clean_prep = PreparedTools::new(clean_tools.clone());
        let clean_params = ChatTemplateParams {
            tools: Some(clean_prep.tools()),
            prepared_tools: Some(&clean_prep),
            ..Default::default()
        };
        for (pass, want_tool_scans) in [("cold", 1usize), ("warm", 0)] {
            let scans0 = slice_carries_marks_calls();
            let (_, inputs) = TemplateInputs::new(
                Cow::Borrowed(&clean_msgs),
                &clean_params,
                Some(&marked),
                &plain,
                &[],
                None,
            )
            .unwrap();
            assert_eq!(
                (slice_carries_marks_calls() - scans0) - msg_scans,
                want_tool_scans,
                "clean tools scan count {pass} (above {msg_scans} message scans)"
            );
            assert!(
                matches!(inputs.tools, Some(Cow::Borrowed(_))),
                "clean tools borrowed {pass}"
            );
            assert_eq!(
                clean_prep.marks_verdict_builds(),
                1,
                "verdict computed once {pass}"
            );
            let split = inputs.split(ChatTemplateParams {
                tools: Some(clean_prep.tools()),
                prepared_tools: Some(&clean_prep),
                ..Default::default()
            });
            assert!(
                split.prepared_tools.is_some(),
                "clean split keeps prep {pass}"
            );
            assert_eq!(
                clean_prep.marks_clean_for(clean_prep.tools()),
                Some(true),
                "clean verdict {pass}"
            );
        }

        // Marks across schema positions and multi-tool lists: direct strip without a second scan.
        let marked_cases: [(&str, Vec<Value>, Vec<Value>); 5] = [
            (
                "object_key",
                vec![json!({format!("bad{START}key"): "ok", "type": "function"})],
                vec![json!({"badkey": "ok", "type": "function"})],
            ),
            (
                "description",
                vec![
                    json!({"type": "function", "function": {"name": "f", "description": format!("a{START}b{END}c")}}),
                ],
                vec![json!({"type": "function", "function": {"name": "f", "description": "abc"}})],
            ),
            (
                "nested_value",
                vec![
                    json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {"p": {"default": format!("x{END}y")}}}}}),
                ],
                vec![
                    json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {"p": {"default": "xy"}}}}}),
                ],
            ),
            (
                "enum_entry",
                vec![
                    json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {"mode": {"enum": ["fast", format!("s{START}low")]}}}}}),
                ],
                vec![
                    json!({"type": "function", "function": {"name": "f", "parameters": {"properties": {"mode": {"enum": ["fast", "slow"]}}}}}),
                ],
            ),
            (
                "second_tool_mark",
                vec![
                    json!({"type": "function", "function": {"name": "clean_fn"}}),
                    json!({"type": "function", "function": {"name": format!("two{END}fold")}}),
                ],
                vec![
                    json!({"type": "function", "function": {"name": "clean_fn"}}),
                    json!({"type": "function", "function": {"name": "twofold"}}),
                ],
            ),
        ];
        for (label, dirty_tools, want_tools) in marked_cases {
            let dirty_prep = PreparedTools::new(dirty_tools);
            let p = ChatTemplateParams {
                tools: Some(dirty_prep.tools()),
                prepared_tools: Some(&dirty_prep),
                ..Default::default()
            };
            for (pass, want_tool_scans) in [("cold", 1usize), ("warm", 0)] {
                let scans0 = slice_carries_marks_calls();
                let (_, inputs) = TemplateInputs::new(
                    Cow::Borrowed(&clean_msgs),
                    &p,
                    Some(&marked),
                    &plain,
                    &[],
                    None,
                )
                .unwrap();
                assert_eq!(
                    (slice_carries_marks_calls() - scans0) - msg_scans,
                    want_tool_scans,
                    "{label}/{pass}: Some(false) tool scan count (above {msg_scans} message scans)"
                );
                assert!(
                    matches!(inputs.tools, Some(Cow::Owned(_))),
                    "{label}/{pass}: dirty tools must be owned stripped copy"
                );
                assert_eq!(
                    inputs.tools.as_deref(),
                    Some(want_tools.as_slice()),
                    "{label}/{pass}"
                );
                let split = inputs.split(ChatTemplateParams {
                    tools: Some(dirty_prep.tools()),
                    prepared_tools: Some(&dirty_prep),
                    ..Default::default()
                });
                assert!(
                    split.prepared_tools.is_none(),
                    "{label}/{pass}: dirty tools must drop prepared_tools"
                );
                assert_eq!(
                    dirty_prep.marks_verdict_builds(),
                    1,
                    "{label}/{pass}: single build"
                );
                assert_eq!(
                    dirty_prep.marks_clean_for(dirty_prep.tools()),
                    Some(false),
                    "{label}/{pass}: verdict must be false"
                );
            }
            let scans0 = slice_carries_marks_calls();
            let direct = tools_without_marks(dirty_prep.tools(), Some(&dirty_prep));
            assert_eq!(
                slice_carries_marks_calls() - scans0,
                0,
                "{label}: warm Some(false) runs zero slice scans"
            );
            assert!(matches!(direct, Cow::Owned(_)));
            assert_eq!(direct.as_ref(), want_tools.as_slice(), "{label}: direct");
        }

        // Uncached None branch scans once and borrows clean tools without copying.
        for (label, prep_opt) in [("no_prepared", None), ("distinct_alloc", Some(&clean_prep))] {
            let scans0 = slice_carries_marks_calls();
            let out = tools_without_marks(&clean_tools, prep_opt);
            assert_eq!(
                slice_carries_marks_calls() - scans0,
                1,
                "{label}: None branch scans once"
            );
            assert!(
                matches!(out, Cow::Borrowed(_)),
                "{label}: clean None branch borrows without copying"
            );
        }

        // Cross-slice guard: equal content, equal-length marked slice, and shorter prefix sub-slice.
        let other_marked_pair = vec![
            json!({"type": "function", "function": {"name": format!("m{START}n")}}),
            json!({"type": "function", "function": {"name": format!("p{END}q")}}),
        ];
        assert_eq!(
            clean_prep.marks_clean_for(&clean_tools),
            None,
            "equal content in distinct allocation must miss is_of"
        );
        assert_eq!(
            clean_prep.marks_clean_for(&other_marked_pair),
            None,
            "same-length marked slice in distinct allocation must miss is_of"
        );
        assert_eq!(
            clean_prep.marks_clean_for(&clean_prep.tools()[..1]),
            None,
            "shorter prefix sub-slice must miss is_of"
        );
        let cross_params = ChatTemplateParams {
            tools: Some(&other_marked_pair),
            prepared_tools: Some(&clean_prep),
            ..Default::default()
        };
        let scans0 = slice_carries_marks_calls();
        let (_, cross_in) = TemplateInputs::new(
            Cow::Borrowed(&clean_msgs),
            &cross_params,
            Some(&marked),
            &plain,
            &[],
            None,
        )
        .unwrap();
        assert_eq!(
            (slice_carries_marks_calls() - scans0) - msg_scans,
            1,
            "cross-slice None branch tool scan count (above {msg_scans} message scans)"
        );
        assert!(matches!(cross_in.tools, Some(Cow::Owned(_))));
        assert_eq!(
            cross_in.tools.as_deref(),
            Some(
                &[
                    json!({"type": "function", "function": {"name": "mn"}}),
                    json!({"type": "function", "function": {"name": "pq"}}),
                ][..]
            )
        );
        assert!(cross_in.split(cross_params).prepared_tools.is_none());

        // Messages, documents, and kwargs are still scanned and stripped when tools are clean.
        let dirty_msgs = vec![json!({"role": "user", "content": format!("msg{START}text")})];
        let dirty_docs = vec![json!({"text": format!("doc{END}body")})];
        let dirty_kwargs = HashMap::from([(format!("k{START}1"), json!(format!("v{END}1")))]);
        let mixed_params = ChatTemplateParams {
            tools: Some(clean_prep.tools()),
            documents: Some(&dirty_docs),
            template_kwargs: Some(&dirty_kwargs),
            prepared_tools: Some(&clean_prep),
            ..Default::default()
        };
        let (out_msgs, mixed_in) = TemplateInputs::new(
            Cow::Borrowed(&dirty_msgs),
            &mixed_params,
            Some(&marked),
            &plain,
            &[],
            None,
        )
        .unwrap();
        assert!(mixed_in.messages_rewritten());
        assert_eq!(out_msgs[0]["content"], "msgtext");
        assert!(matches!(mixed_in.tools, Some(Cow::Borrowed(_))));
        assert_eq!(
            mixed_in.documents.as_deref(),
            Some(&[json!({"text": "docbody"})][..])
        );
        assert_eq!(
            mixed_in.template_kwargs.as_deref(),
            Some(&HashMap::from([("k1".to_string(), json!("v1"))]))
        );

        // Two-fault request: marked tool + invalid control span returns control-span error first.
        let bad_span = [ControlSpan {
            message: 0,
            range: 0..99,
        }];
        let bad_tool_prep = PreparedTools::new(vec![
            json!({"type": "function", "function": {"name": format!("x{START}y")}}),
        ]);
        let err_uncached = TemplateInputs::new(
            Cow::Borrowed(&clean_msgs),
            &ChatTemplateParams {
                tools: Some(bad_tool_prep.tools()),
                ..Default::default()
            },
            Some(&marked),
            &plain,
            &bad_span,
            None,
        )
        .err()
        .expect("uncached invalid span error")
        .to_string();
        let err_prepared = TemplateInputs::new(
            Cow::Borrowed(&clean_msgs),
            &ChatTemplateParams {
                tools: Some(bad_tool_prep.tools()),
                prepared_tools: Some(&bad_tool_prep),
                ..Default::default()
            },
            Some(&marked),
            &plain,
            &bad_span,
            None,
        )
        .err()
        .expect("prepared invalid span error")
        .to_string();
        assert_eq!(err_uncached, "invalid control span 0..99 in message 0");
        assert_eq!(err_prepared, "invalid control span 0..99 in message 0");

        for (label, list, want) in [
            ("race_clean", clean_tools, true),
            ("race_marked", other_marked_pair, false),
        ] {
            let prep = Arc::new(PreparedTools::new(list));
            let state = Arc::new((Mutex::new((0usize, false, false)), Condvar::new()));
            let deadline = Instant::now() + Duration::from_secs(5);
            let results: Vec<Option<bool>> = thread::scope(|s| {
                let mut handles = Vec::with_capacity(8);
                for idx in 0..8 {
                    let p = Arc::clone(&prep);
                    let st = Arc::clone(&state);
                    match thread::Builder::new().spawn_scoped(s, move || {
                        let (lock, cv) = &*st;
                        let mut g = lock.lock().unwrap();
                        g.0 += 1;
                        if g.0 == 8 {
                            g.1 = true;
                            cv.notify_all();
                        }
                        while !g.1 && !g.2 {
                            let rem = deadline.saturating_duration_since(Instant::now());
                            assert!(!rem.is_zero(), "{label}: barrier timeout");
                            let (ng, _) = cv.wait_timeout(g, rem).unwrap();
                            g = ng;
                        }
                        assert!(!g.2, "{label}: aborted on spawn error");
                        drop(g);
                        p.marks_clean_for(p.tools())
                    }) {
                        Ok(h) => handles.push(h),
                        Err(e) => {
                            let (lock, cv) = &*state;
                            lock.lock().unwrap().2 = true;
                            cv.notify_all();
                            panic!("{label}: failed to spawn worker {idx}: {e}");
                        }
                    }
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            assert_eq!(results, vec![Some(want); 8], "{label}");
            assert_eq!(
                prep.marks_verdict_builds(),
                1,
                "{label}: single verdict build"
            );
        }
    }

    #[test]
    fn template_inputs_reports_message_rewrites() {
        use crate::native::Added;

        let plain = SpecialTokens::default();
        let marked = SpecialTokens::default();
        let params = ChatTemplateParams::default();
        let clean = vec![serde_json::json!({"role": "user", "content": "hi"})];
        let dirty = vec![serde_json::json!({"role": "user", "content": format!("a{START}b")})];
        // Untrusted mark on a non-content field beside a trusted span must still be stripped.
        let spanned = vec![serde_json::json!({
            "role": "user",
            "content": "[IMG] ok",
            "extra": format!("x{START}y"),
        })];
        let controls = AddedTokens::build(&[Added::plain("[IMG]".to_string(), 10)])
            .unwrap()
            .unwrap();

        let (_, i_unmarked) =
            TemplateInputs::new(Cow::Borrowed(&dirty), &params, None, &plain, &[], None).unwrap();
        assert!(!i_unmarked.messages_rewritten());

        let (_, i_clean) = TemplateInputs::new(
            Cow::Borrowed(&clean),
            &params,
            Some(&marked),
            &plain,
            &[],
            None,
        )
        .unwrap();
        assert!(!i_clean.messages_rewritten());

        let (out, i_dirty) =
            TemplateInputs::new(Cow::Owned(dirty), &params, Some(&marked), &plain, &[], None)
                .unwrap();
        assert!(i_dirty.messages_rewritten());
        assert_eq!(out[0]["content"], "ab");

        let (out_span, i_span) = TemplateInputs::new(
            Cow::Owned(spanned),
            &params,
            Some(&marked),
            &plain,
            &[ControlSpan {
                message: 0,
                range: 0..5,
            }],
            Some(&controls),
        )
        .unwrap();
        assert!(i_span.messages_rewritten());
        assert_eq!(out_span[0]["content"], format!("{} ok", mark("[IMG]")));
        assert_eq!(out_span[0]["extra"], "xy");
    }
}
