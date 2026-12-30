//! A request's stop strings, matched by the engine on the bytes it has not read yet: outside a
//! thought the output ends at the first of them, and inside one they rest. The engine's own state
//! says where a thought is, so an opener written in a call's arguments is text and a stop after
//! it still counts.

use std::{ops::Range, sync::Arc};

use memchr::memmem;

use super::{longest_stop_prefix_suffix, Engine, Stage};
use crate::{
    event::Events,
    format::Format,
    input::{EngineFinish, Input, TokenSpan},
    parser::ParseError,
};

/// The stop strings of one request, shared by the engine of every choice.
#[derive(Clone, Debug)]
pub struct StopStrings {
    rules: Arc<Rules>,
}

#[derive(Clone, Debug)]
struct Rules {
    /// The hidden stops, then from `visible_from` the visible ones.
    patterns: Box<[Box<str>]>,
    visible_from: usize,
    min_tokens: usize,
    thought: Option<Thought>,
    /// First bytes to look for: a stop's or the opener's outside a thought, the close's inside.
    starts: [[u64; 4]; 2],
}

#[derive(Clone, Debug)]
struct Thought {
    open: Box<str>,
    close: Box<str>,
}

impl StopStrings {
    /// A `hidden` stop ends the output before its text, a `visible` one after it; an empty string
    /// is no stop. `format` is the model's table before a request's variant is made of it, which
    /// the engine given the stops may run; whether they rest in its thoughts is
    /// [`Self::rest_in_thoughts`]'s answer.
    pub fn new(format: &Format, hidden: &[String], visible: &[String]) -> Self {
        let stops = |list: &[String]| -> Vec<Box<str>> {
            list.iter()
                .filter(|stop| !stop.is_empty())
                .map(|stop| stop.as_str().into())
                .collect()
        };
        let mut patterns = stops(hidden);
        let visible_from = patterns.len();
        patterns.extend(stops(visible));
        // A stop that holds one of the thought's markers could never end the output there.
        let thought = format
            .thought_opener_and_close()
            .filter(|(open, close)| {
                let holds = |stop: &str| stop.contains(open) || stop.contains(close);
                !patterns.iter().any(|stop| holds(stop))
            })
            .map(|(open, close)| Thought {
                open: open.into(),
                close: close.into(),
            });
        let mut starts = [[0; 4]; 2];
        let firsts = patterns.iter().filter_map(|stop| stop.bytes().next());
        let open = thought
            .iter()
            .filter_map(|thought| thought.open.bytes().next());
        for first in firsts.chain(open) {
            mark(&mut starts[0], first);
        }
        if let Some(first) = thought
            .as_ref()
            .and_then(|thought| thought.close.bytes().next())
        {
            mark(&mut starts[1], first);
        }
        Self {
            rules: Arc::new(Rules {
                patterns: patterns.into(),
                visible_from,
                min_tokens: 0,
                thought,
                starts,
            }),
        }
    }

    /// A stop counts only where the token that brought its last byte comes after the first
    /// `min_tokens`.
    #[must_use]
    pub fn after(mut self, min_tokens: u32) -> Self {
        Arc::make_mut(&mut self.rules).min_tokens = min_tokens as usize;
        self
    }

    pub fn is_empty(&self) -> bool {
        self.rules.patterns.is_empty()
    }

    /// Whether the stops rest inside a thought: the table bounds its thoughts by one opener and
    /// one close, and no stop holds either. They count everywhere otherwise.
    pub fn rest_in_thoughts(&self) -> bool {
        self.rules.thought.is_some()
    }
}

fn mark(starts: &mut [u64; 4], byte: u8) {
    starts[usize::from(byte >> 6)] |= 1 << (byte & 63);
}

/// How long an end of `text` begins `marker` without being all of it.
fn begun(text: &str, marker: &str) -> usize {
    longest_stop_prefix_suffix(text, &[marker])
}

/// Where `marker` first ends in `text`, when the `carried` bytes before the text spell the
/// marker's beginning; or else how much of the marker the text's end has begun.
fn marker_end(marker: &str, carried: usize, text: &str) -> Result<usize, usize> {
    if carried == 0 {
        return text
            .find(marker)
            .map(|at| at + marker.len())
            .ok_or_else(|| begun(text, marker));
    }
    let mut joined = String::with_capacity(carried + text.len());
    joined.push_str(&marker[..carried]);
    joined.push_str(text);
    joined
        .find(marker)
        .map(|at| at + marker.len() - carried)
        .ok_or_else(|| begun(&joined, marker))
}

impl Rules {
    /// The match that ends first past `ignored`, and of those that end there the longest: the one
    /// the stop decoder's automaton reports. Its start, its end and its stop.
    fn find(&self, text: &str, ignored: usize) -> Option<(usize, usize, usize)> {
        let bytes = text.as_bytes();
        let mut first: Option<(usize, usize, usize)> = None;
        for (stop, pattern) in self.patterns.iter().enumerate() {
            let from = (ignored + 1).saturating_sub(pattern.len());
            let Some(found) = bytes
                .get(from..)
                .and_then(|rest| memmem::find(rest, pattern.as_bytes()))
            else {
                continue;
            };
            let (start, end) = (from + found, from + found + pattern.len());
            if first.is_none_or(|(known, known_end, _)| (end, start) < (known_end, known)) {
                first = Some((start, end, stop));
            }
        }
        first
    }

    /// How long an end of `text` begins a stop without being all of it: the bytes held.
    fn held(&self, text: &str) -> usize {
        longest_stop_prefix_suffix(text, &self.patterns)
    }

    /// How much of `held`, the beginning of a stop, no stop can claim once `opener` follows it as
    /// text: the engine reads those bytes whatever the opener is.
    fn dead_before(&self, held: &str, opener: &str, ignored: usize) -> usize {
        let mut both = String::with_capacity(held.len() + opener.len());
        both.push_str(held);
        both.push_str(opener);
        for (at, _) in held.char_indices() {
            let rest = &both[at..];
            let live = self.patterns.iter().any(|stop| {
                (rest.starts_with(&**stop) && at + stop.len() > ignored)
                    || (stop.len() > rest.len() && stop.starts_with(rest))
            });
            if live {
                return at;
            }
        }
        held.len()
    }
}

#[derive(Debug)]
pub(super) struct Stopping {
    rules: Arc<Rules>,
    /// The states of the engine's table the opener opens a thought from, one bit a state; `None`
    /// where its state cannot say what an opener is, and a copy of the engine reads ahead.
    opens_from: Option<u64>,
    /// [`Rules::starts`], and none once the stops are settled: every delta passes then.
    starts: [[u64; 4]; 2],
    inside: bool,
    /// No stop matched and nothing is held or waits on `min_tokens`: a delta may pass unread.
    idle: bool,
    /// [`Engine::settle_stops`] read the output's end: what comes after is read as it comes.
    settled: bool,
    /// The beginning of an opener outside a thought, unread until the opener follows or does not.
    pending: String,
    /// Inside a thought: how many bytes at the end of what the engine read begin the close.
    carried: usize,
    /// The beginning of a stop, not read until it is known whether the stop follows.
    jail: String,
    tokens: usize,
    bytes: usize,
    /// The bytes the first `min_tokens` tokens brought: a stop that ends in them does not count.
    bytes_before_min: usize,
    /// For each token with bytes in `pending`, where its bytes end and its place in the output.
    token_ends: Vec<(usize, usize)>,
    matched: Option<usize>,
    matched_at: Option<usize>,
}

impl Stopping {
    fn new(rules: Arc<Rules>, opens_from: Option<u64>, inside: bool) -> Self {
        let mut stopping = Self {
            starts: rules.starts,
            rules,
            opens_from,
            inside: false,
            idle: false,
            settled: false,
            pending: String::new(),
            carried: 0,
            jail: String::new(),
            tokens: 0,
            bytes: 0,
            bytes_before_min: 0,
            token_ends: Vec::new(),
            matched: None,
            matched_at: None,
        };
        stopping.stand(inside);
        stopping
    }

    fn stand(&mut self, thinks: bool) {
        self.inside = thinks && self.rules.thought.is_some();
        let held = !self.jail.is_empty()
            || !self.pending.is_empty()
            || self.carried > 0
            || self.tokens < self.rules.min_tokens;
        self.idle = self.matched.is_none() && (self.settled || !held);
    }

    /// Whether `text` is read as an engine without stop strings reads it, and if so counts it.
    /// Inlined: on a delta with none of the bytes of `starts` this test is the stops' whole cost.
    #[inline]
    pub(super) fn passes(&mut self, text: &str, spans: &[TokenSpan]) -> bool {
        if !self.idle {
            return false;
        }
        let starts = &self.starts[usize::from(self.inside)];
        let begins = |byte: u8| (starts[usize::from(byte >> 6)] >> (byte & 63)) & 1 == 1;
        if let Some(first) = text.bytes().position(begins) {
            if spans.len() > 1 || self.may_begin_one(text, first) {
                return false;
            }
        }
        self.tokens += spans.iter().filter(|span| !span.continued).count();
        self.bytes += text.len();
        true
    }

    /// Whether a stop, or the marker into or out of a thought, is written or begun in `text` from
    /// `first` on. A byte one begins with is common; text that goes on as one does is not.
    #[inline(never)]
    fn may_begin_one(&self, text: &str, first: usize) -> bool {
        let bytes = text.as_bytes();
        let starts = &self.starts[usize::from(self.inside)];
        let begins = |byte: u8| (starts[usize::from(byte >> 6)] >> (byte & 63)) & 1 == 1;
        let agrees = |at: usize, pattern: &str| {
            let rest = bytes[at..].iter();
            rest.zip(pattern.as_bytes())
                .all(|(read, written)| read == written)
        };
        let thought = self.rules.thought.as_ref();
        let marker = thought.map(|thought| {
            if self.inside {
                &*thought.close
            } else {
                &*thought.open
            }
        });
        (first..bytes.len())
            .filter(|&at| begins(bytes[at]))
            .any(|at| {
                let stop = !self.inside && self.rules.patterns.iter().any(|stop| agrees(at, stop));
                stop || marker.is_some_and(|marker| agrees(at, marker))
            })
    }

    /// [`Self::passes`] for one token's `text`, which it does not count.
    fn passes_one(&self, text: &str) -> bool {
        let starts = &self.starts[usize::from(self.inside)];
        let begins = |byte: u8| (starts[usize::from(byte >> 6)] >> (byte & 63)) & 1 == 1;
        self.idle
            && text
                .bytes()
                .position(begins)
                .is_none_or(|first| !self.may_begin_one(text, first))
    }

    /// The token that brought the byte before `last`, a stop's end: this step's, or the one whose
    /// bytes waited in `pending` when the stop ends before `offset`, where this step's begin.
    fn token_of(&self, last: usize, offset: usize) -> Option<usize> {
        if last > offset {
            return Some(self.tokens);
        }
        self.token_ends
            .iter()
            .find(|&&(end, _)| end >= last)
            .map(|&(_, token)| token)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Count {
    /// A token's bytes: counted where its first byte is read, or the next byte's when all are held.
    Token,
    Continued,
    Uncounted,
}

/// Bytes for the engine: in the delta, which an event may borrow, or held over, which it owns.
#[derive(Clone, Copy)]
enum Bytes<'h, 'd> {
    Lent(&'d str),
    Kept(&'h str),
}

impl<'h, 'd> Bytes<'h, 'd> {
    fn text(&self) -> &str {
        match self {
            Bytes::Lent(text) => text,
            Bytes::Kept(text) => text,
        }
    }

    fn part(self, range: Range<usize>) -> Self {
        match self {
            Bytes::Lent(text) => Bytes::Lent(&text[range]),
            Bytes::Kept(text) => Bytes::Kept(&text[range]),
        }
    }
}

impl Engine {
    /// The engine that ends its output at the request's stop strings. Outside a thought it reads
    /// no byte that may begin one until the bytes after it decide, and at a match it reads what
    /// the stop leaves and nothing after, so a call the stop falls in stays cut; inside a thought
    /// the stops rest. The driver feeds each token's text as its own span and matches none itself.
    #[must_use]
    pub fn stopping_at(mut self, stops: &StopStrings) -> Self {
        if !stops.is_empty() {
            let thought = stops.rules.thought.as_ref();
            let opens = thought.and_then(|thought| self.format.thought_opens_from(&thought.open));
            let opens_from = opens.map(|(_, from)| from);
            let stopping = Stopping::new(Arc::clone(&stops.rules), opens_from, self.thinks());
            self.stops = Some(Box::new(stopping));
        }
        self
    }

    /// The stop string that ended the output, once one has.
    pub fn stopped_at(&self) -> Option<&str> {
        let stops = self.stops.as_deref()?;
        stops.matched.map(|stop| &*stops.rules.patterns[stop])
    }

    /// How many of the tokens fed are resolved: through the one that completed a matched stop,
    /// through the first whose bytes may still begin an opener, and all of them otherwise.
    /// `None` for an engine given no stop string.
    pub fn tokens_resolved(&self) -> Option<usize> {
        let stops = self.stops.as_deref()?;
        let waiting = || stops.token_ends.first().map(|&(_, token)| token);
        Some(stops.matched_at.or_else(waiting).unwrap_or(stops.tokens))
    }

    /// Reads what is held for the stop strings as the output's end, where a stop may still end it.
    /// [`Input::End`] does this first; a driver calls it earlier to learn how
    /// the output ended ([`Self::stopped_at`]) or to feed text no stop applies to, a stop token's.
    pub fn settle_stops<'d>(&mut self, out: &mut Events<'d>) {
        let Some(mut stops) = self.stops.take() else {
            return;
        };
        if !stops.settled && stops.matched.is_none() {
            let rules = Arc::clone(&stops.rules);
            self.stop_step(&mut stops, &rules, "", Count::Continued, true, out);
        }
        stops.settled = true;
        stops.starts = [[0; 4]; 2];
        stops.stand(self.thinks());
        self.stops = Some(stops);
    }

    fn stand_for_stops(&mut self) {
        let thinks = self.thinks();
        if let Some(stops) = &mut self.stops {
            stops.stand(thinks);
        }
    }

    /// [`Parser::feed`](crate::Parser::feed) for an engine given stop strings. What reads as
    /// without them, and every lifecycle error, goes to `feed_plain`.
    #[inline(never)]
    pub(super) fn feed_for_stops<'d>(
        &mut self,
        input: Input<'d>,
        out: &mut Events<'d>,
    ) -> Result<(), ParseError> {
        match input {
            Input::Prompt { .. } => {
                self.feed_plain(input, out)?;
                self.stand_for_stops();
                Ok(())
            }
            Input::Delta { text, spans, .. } => {
                // No stop string or thought marker can be in a delta that passes.
                let ended = self.stage == Stage::Ended;
                if ended
                    || self
                        .stops
                        .as_mut()
                        .is_none_or(|stops| stops.passes(text, spans))
                {
                    return self.feed_plain(input, out);
                }
                self.stage = Stage::Streaming;
                self.read_for_stops(text, spans, out);
                Ok(())
            }
            Input::End { finish } => {
                if self.stage == Stage::Ended {
                    return self.feed_plain(Input::End { finish }, out);
                }
                self.settle_stops(out);
                // The end a stop string makes is no stop of the model's: it completes no call.
                let finish = if self.stopped_at().is_some() {
                    EngineFinish::Other("stop".to_string())
                } else {
                    finish
                };
                self.feed_plain(Input::End { finish }, out)
            }
        }
    }

    /// Reads a delta [`Stopping::passes`] did not pass, token by token.
    #[inline(never)]
    pub(super) fn read_for_stops<'d>(
        &mut self,
        text: &'d str,
        spans: &[TokenSpan],
        out: &mut Events<'d>,
    ) {
        let Some(mut stops) = self.stops.take() else {
            return;
        };
        if stops.matched.is_some() {
            // The output ended at the stop: nothing after it is read.
        } else {
            let rules = Arc::clone(&stops.rules);
            if !spans.is_empty() && TokenSpan::partitions(text, spans) {
                for span in spans {
                    let token = &text[span.start..span.end];
                    if !span.continued && stops.passes_one(token) {
                        stops.tokens += 1;
                        stops.bytes += token.len();
                        self.tokens.note_token(token.len(), false);
                        if !token.is_empty() {
                            self.read_apart(token, out);
                        }
                        continue;
                    }
                    let count = if span.continued {
                        Count::Continued
                    } else {
                        Count::Token
                    };
                    self.stop_step(&mut stops, &rules, token, count, false, out);
                    if stops.matched.is_some() {
                        break;
                    }
                    stops.stand(self.thinks());
                }
            } else {
                stops.tokens += spans.iter().filter(|span| !span.continued).count();
                self.stop_step(&mut stops, &rules, text, Count::Uncounted, false, out);
            }
            stops.stand(self.thinks());
        }
        self.stops = Some(stops);
    }

    /// Reads the bytes one token brought, or at `finish` what is held as the output's end.
    fn stop_step<'d>(
        &mut self,
        stops: &mut Stopping,
        rules: &Rules,
        new: &'d str,
        mut count: Count,
        finish: bool,
        out: &mut Events<'d>,
    ) {
        if count == Count::Token {
            stops.tokens += 1;
        }
        if new.is_empty() && !finish {
            self.count_held(&mut count);
            return;
        }
        stops.bytes += new.len();
        if rules.min_tokens > 0 && stops.tokens <= rules.min_tokens {
            stops.bytes_before_min = stops.bytes;
        }
        let offset = stops.bytes - new.len();
        let joined;
        let text = if stops.pending.is_empty() {
            Bytes::Lent(new)
        } else {
            let mut pending = std::mem::take(&mut stops.pending);
            pending.push_str(new);
            joined = pending;
            Bytes::Kept(&joined)
        };
        let whole = text.text().len();
        let mut at = 0;
        loop {
            let rest = text.part(at..whole);
            let thought = rules.thought.as_ref().filter(|_| self.thinks());
            if let Some(thought) = thought {
                // The thought's bytes are the engine's as they come, its close among them, behind
                // what was held when the engine entered it.
                if !stops.jail.is_empty() {
                    let held = std::mem::take(&mut stops.jail);
                    self.give(Bytes::Kept(&held), &mut count, out);
                }
                match marker_end(&thought.close, stops.carried, rest.text()) {
                    Ok(end) => {
                        self.give(rest.part(0..end), &mut count, out);
                        stops.carried = 0;
                        at += end;
                    }
                    Err(carried) => {
                        self.give(rest, &mut count, out);
                        stops.carried = carried;
                        at = whole;
                    }
                }
                if at == whole {
                    break;
                }
                continue;
            }
            let found = rules
                .thought
                .as_ref()
                .and_then(|thought| Some((thought, rest.text().find(&*thought.open)?)));
            // Where the output's unread bytes begin: the held beginning of a stop, then `rest`.
            let unread = stops.bytes - rest.text().len() - stops.jail.len();
            let ignored = stops.bytes_before_min.saturating_sub(unread);
            let Some((thought, opener)) = found else {
                // No opener ends here: all but the beginning of one at the end is read for a stop.
                let end = match &rules.thought {
                    Some(thought) if !finish => {
                        rest.text().len() - begun(rest.text(), &thought.open)
                    }
                    _ => rest.text().len(),
                };
                let piece = rest.part(0..end);
                if let Some(last) = self.scan(stops, rules, piece, finish, ignored, &mut count, out)
                {
                    stops.matched_at = stops.token_of(unread + last, offset);
                    at = whole;
                } else {
                    at += end;
                }
                break;
            };
            let end = opener + thought.open.len();
            let stopped = self
                .read_through_opener(stops, rules, thought, rest, opener, finish, &mut count, out);
            if let Some(last) = stopped {
                stops.matched_at = stops.token_of(last, offset);
                at = whole;
                break;
            }
            at += end;
            if at == whole {
                break;
            }
        }
        // What is left is the beginning of an opener: the tokens that brought it are not settled.
        let left = &text.text()[at..];
        if left.is_empty() || (rules.thought.is_some() && self.thinks()) {
            stops.token_ends.clear();
        } else {
            let from = stops.bytes - left.len();
            stops.token_ends.retain(|&(end, _)| end > from);
            if !new.is_empty() {
                stops.token_ends.push((stops.bytes, stops.tokens));
            }
        }
        stops.pending.push_str(left);
        self.count_held(&mut count);
    }

    /// Reads the held beginning of a stop and `piece` for one. At a match the engine reads what
    /// the stop leaves, and the match's end is returned.
    #[expect(
        clippy::too_many_arguments,
        reason = "one step's state, passed to its only helper"
    )]
    fn scan<'d>(
        &mut self,
        stops: &mut Stopping,
        rules: &Rules,
        piece: Bytes<'_, 'd>,
        flush: bool,
        ignored: usize,
        count: &mut Count,
        out: &mut Events<'d>,
    ) -> Option<usize> {
        let kept = |stop: usize, start: usize, end: usize| {
            if stop >= rules.visible_from {
                end
            } else {
                start
            }
        };
        if stops.jail.is_empty() {
            // Nothing was held: the piece is read where it lies and only what it leaves is copied.
            let text = piece.text();
            if let Some((start, end, stop)) = rules.find(text, ignored) {
                stops.matched = Some(stop);
                self.give(piece.part(0..kept(stop, start, end)), count, out);
                return Some(end);
            }
            let held = if flush { 0 } else { rules.held(text) };
            let read = text.len() - held;
            self.give(piece.part(0..read), count, out);
            stops.jail.push_str(&piece.text()[read..]);
            return None;
        }
        let mut jail = std::mem::take(&mut stops.jail);
        jail.push_str(piece.text());
        let matched = rules.find(&jail, ignored);
        let read = match matched {
            Some((start, end, stop)) => {
                stops.matched = Some(stop);
                kept(stop, start, end)
            }
            None if flush => jail.len(),
            None => jail.len() - rules.held(&jail),
        };
        // One read, as the bytes of one step are: an engine may say more of bytes it reads apart.
        self.give(Bytes::Kept(&jail[..read]), count, out);
        if matched.is_some() {
            jail.clear();
        } else {
            jail.drain(..read);
        }
        stops.jail = jail;
        matched.map(|(_, end, _)| end)
    }

    /// Reads `rest` through the thought's opener at `opener`. A stop can end before an opener
    /// that opens a thought and cannot run into it; in an opener that is text, such as one in a
    /// call's arguments, a stop counts. Where a stop matched, its end in the output.
    #[expect(
        clippy::too_many_arguments,
        reason = "one step's state, passed to its only helper"
    )]
    fn read_through_opener<'d>(
        &mut self,
        stops: &mut Stopping,
        rules: &Rules,
        thought: &Thought,
        rest: Bytes<'_, 'd>,
        opener: usize,
        finish: bool,
        count: &mut Count,
        out: &mut Events<'d>,
    ) -> Option<usize> {
        let unread = stops.bytes - rest.text().len() - stops.jail.len();
        let ignored = stops.bytes_before_min.saturating_sub(unread);
        let before = rest.part(0..opener);
        let end = opener + thought.open.len();
        let through = rest.part(0..end);
        let flush = finish && end == rest.text().len();
        // A stop that ends before the opener ends the output whatever the opener is.
        let mut unread_before = stops.jail.clone();
        unread_before.push_str(before.text());
        if rules.find(&unread_before, ignored).is_some() {
            let last = self.scan(stops, rules, before, false, ignored, count, out);
            return last.map(|last| unread + last);
        }
        if !self.scanner.ends_a_marker(&unread_before) {
            // No marker ends in what is unread: where the engine stands says what the opener is.
            if !self.opens_a_thought(&unread_before, thought, stops.opens_from) {
                let last = self.scan(stops, rules, through, flush, ignored, count, out);
                return last.map(|last| unread + last);
            }
            if stops.jail.is_empty() {
                self.give(through, count, out);
            } else {
                unread_before.push_str(&through.text()[opener..]);
                stops.jail.clear();
                self.give(Bytes::Kept(&unread_before), count, out);
            }
            return None;
        }
        // A marker ends in what is unread: the engine reads all of it no stop can still claim.
        let matched = self.scan(stops, rules, before, false, ignored, count, out);
        debug_assert!(matched.is_none(), "no stop ends before the opener");
        let held_at = stops.bytes - rest.text().len() + opener - stops.jail.len();
        let ignored = stops.bytes_before_min.saturating_sub(held_at);
        let ended = rules.dead_before(&stops.jail, &thought.open, ignored);
        if ended > 0 {
            let read: String = stops.jail.drain(..ended).collect();
            self.give(Bytes::Kept(&read), count, out);
        }
        let held = std::mem::take(&mut stops.jail);
        // Where the bytes a stop still claims end a marker, as a stop that begins with a marker's
        // last byte does, only reading them says where the engine will stand: a copy does.
        let stands = stops
            .opens_from
            .filter(|_| !self.scanner.ends_a_marker(&held));
        let opens = self.opens_a_thought(&held, thought, stands);
        let marker = rest.part(opener..end);
        if opens {
            let mut read = held;
            read.push_str(marker.text());
            self.give(Bytes::Kept(&read), count, out);
            return None;
        }
        stops.jail = held;
        let unread = stops.bytes - rest.text().len() + opener - stops.jail.len();
        let ignored = stops.bytes_before_min.saturating_sub(unread);
        let last = self.scan(stops, rules, marker, flush, ignored, count, out);
        last.map(|last| unread + last)
    }

    /// Whether the opener, read after `unread`, opens a thought. Where the engine stands says so
    /// by the states in `from`, right where no marker ends in `unread`, since text moves it to no
    /// other state; with no `from`, a copy of the engine reads both ahead.
    fn opens_a_thought(&mut self, unread: &str, thought: &Thought, from: Option<u64>) -> bool {
        let Some(from) = from else {
            let mut ahead = self.copied();
            // The copy's events are not this output's: they go to the spare buffer and are dropped.
            let mut events: Events<'_> = std::mem::take(&mut self.scratch);
            ahead.read_apart(unread, &mut events);
            ahead.read_apart(&thought.open, &mut events);
            self.scratch = events.recycle();
            return ahead.thinks();
        };
        if self.pending.is_some() || self.state >= 64 {
            return false;
        }
        let quoted = (self.json_answer || self.json_calls_quoted) && {
            let mut quoted = self.quoted;
            quoted.advance(unread);
            quoted.in_string && self.in_json()
        };
        from & (1 << self.state) != 0 && !quoted
    }

    fn give<'d>(&mut self, bytes: Bytes<'_, 'd>, count: &mut Count, out: &mut Events<'d>) {
        let text = bytes.text();
        if text.is_empty() {
            return;
        }
        match *count {
            Count::Token => self.tokens.note_token(text.len(), false),
            Count::Continued => self.tokens.note_token(text.len(), true),
            Count::Uncounted => self.tokens.note_uncounted(text.len()),
        }
        if *count == Count::Token {
            *count = Count::Continued;
        }
        match bytes {
            Bytes::Lent(text) => self.read_apart(text, out),
            Bytes::Kept(text) => self.read_kept(text, out),
        }
    }

    /// A token none of whose bytes the engine read in its step is counted where the next byte is.
    fn count_held(&mut self, count: &mut Count) {
        if *count == Count::Token {
            self.tokens.note_token(0, false);
            *count = Count::Continued;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        event::{CallEnd, Event, FinishReason},
        format::CallSyntax,
        formats::{glm4, qwen3, Table},
        input::{EngineFinish, Input},
        parser::Parser,
        testing::{arguments, bytes, content, drive_to, finish, reasoning, weather_declared},
        Declared, ForcedCall,
    };

    const TURN: &str = "<|im_start|>assistant\n";
    const OPENED: &str = "<|im_start|>assistant\n<think>\n";
    const STOP: &str = "STOP";

    fn marked(text: &str) -> Vec<&str> {
        let mut tokens = Vec::new();
        let mut rest = text;
        while let Some(character) = rest.chars().next() {
            let marker = ["<think>", "</think>"]
                .into_iter()
                .find(|marker| rest.starts_with(marker));
            let len = marker.map_or_else(|| character.len_utf8(), str::len);
            tokens.push(&rest[..len]);
            rest = &rest[len..];
        }
        tokens
    }

    fn marked_with_calls(text: &str) -> Vec<&str> {
        let mut tokens = Vec::new();
        let mut rest = text;
        while let Some(character) = rest.chars().next() {
            let marker = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
                .into_iter()
                .find(|marker| rest.starts_with(marker));
            let len = marker.map_or_else(|| character.len_utf8(), str::len);
            tokens.push(&rest[..len]);
            rest = &rest[len..];
        }
        tokens
    }

    fn spelled(text: &str) -> Vec<&str> {
        text.char_indices()
            .map(|(at, character)| &text[at..at + character.len_utf8()])
            .collect()
    }

    fn hidden(format: &Format, stop: &str) -> StopStrings {
        StopStrings::new(format, &[stop.to_string()], &[])
    }

    struct Read {
        events: Vec<Event<'static>>,
        stop: Option<String>,
        resolved: Vec<usize>,
    }

    fn read_by(
        format: Format,
        declared: Declared,
        prompt: &str,
        stops: &StopStrings,
        tokens: &[&str],
        width: usize,
    ) -> Read {
        let mut engine = Engine::new(format, declared).stopping_at(stops);
        let mut events = Vec::new();
        let mut resolved = Vec::new();
        let mut out = Events::new();
        let prompt = Input::Prompt {
            token_ids: &[],
            text: prompt,
        };
        engine.feed(prompt, &mut out).expect("the prompt");
        events.extend(out.into_owned().drain());
        for delta in tokens.chunks(width.max(1)) {
            let text = delta.concat();
            let mut spans = Vec::new();
            let mut at = 0;
            for token in delta {
                spans.push(TokenSpan {
                    token_id: 0,
                    start: at,
                    end: at + token.len(),
                    continued: false,
                });
                at += token.len();
            }
            let mut out = Events::new();
            let delta = Input::Delta {
                token_ids: &[],
                text: &text,
                spans: &spans,
            };
            engine.feed(delta, &mut out).expect("a delta");
            events.extend(out.into_owned().drain());
            resolved.push(engine.tokens_resolved().expect("an engine with stops"));
            if engine.stopped_at().is_some() {
                break;
            }
        }
        let mut out = Events::new();
        let end = Input::End {
            finish: EngineFinish::Length,
        };
        engine.feed(end, &mut out).expect("the end");
        events.extend(out.into_owned().drain());
        resolved.push(engine.tokens_resolved().expect("an engine with stops"));
        Read {
            events,
            stop: engine.stopped_at().map(str::to_owned),
            resolved,
        }
    }

    fn read(format: Format, prompt: &str, stops: &StopStrings, tokens: &[&str]) -> Read {
        read_by(format, Declared::default(), prompt, stops, tokens, 1)
    }

    fn reasoning_tokens(events: &[Event]) -> u32 {
        events
            .iter()
            .find_map(|event| match event {
                Event::Finish {
                    reasoning_tokens, ..
                } => Some(*reasoning_tokens),
                _ => None,
            })
            .expect("a finish")
    }

    #[test]
    fn a_stop_rests_in_the_thought_and_ends_the_answer_however_the_tokens_fall() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        assert!(stops.rest_in_thoughts());
        for (prompt, output, thought, answer) in [
            (TURN, "Hello STOP more", "", "Hello "),
            (OPENED, "plan</think>Hello STOP more", "plan", "Hello "),
            (
                OPENED,
                "weigh the STOP sign</think>Hello STOP and more",
                "weigh the STOP sign",
                "Hello ",
            ),
            (
                OPENED,
                "plan</think>preface<think>STOP</think>answer STOP more",
                "planSTOP",
                "prefaceanswer ",
            ),
            (
                TURN,
                "preface<think>STOP</think>Hello STOP more",
                "STOP",
                "prefaceHello ",
            ),
        ] {
            for tokens in [marked(output), spelled(output)] {
                for width in [1, 2, 3, 7, tokens.len()] {
                    let declared = Declared::default();
                    let read = read_by(qwen.clone(), declared, prompt, &stops, &tokens, width);
                    let said = (reasoning(&read.events), content(&read.events));
                    assert_eq!(
                        said,
                        (thought.to_string(), answer.to_string()),
                        "{output} by {width}"
                    );
                    assert_eq!(read.stop.as_deref(), Some(STOP), "{output} by {width}");
                    let end = (FinishReason::Other("stop".into()), 0);
                    assert_eq!(finish(&read.events), end, "{output} by {width}");
                }
            }
        }
    }

    #[test]
    fn an_output_no_stop_ends_reads_as_it_does_without_stops() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        let output = concat!(
            "plan STOP</think>Some ST and S and <b>bold</b> text ",
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"STO"}}</tool_call>"#,
            " tail STO"
        );
        for tokens in [marked(output), spelled(output)] {
            let plain = {
                let mut engine = Engine::new(qwen.clone(), weather_declared());
                drive_to(&mut engine, OPENED, &tokens, EngineFinish::Length)
            };
            for width in [1, 3, tokens.len()] {
                let read = read_by(
                    qwen.clone(),
                    weather_declared(),
                    OPENED,
                    &stops,
                    &tokens,
                    width,
                );
                assert_eq!(read.stop, None);
                assert_eq!(bytes(&read.events), bytes(&plain), "by {width}");
                assert_eq!(content(&read.events), content(&plain), "by {width}");
                assert_eq!(reasoning(&read.events), reasoning(&plain), "by {width}");
                assert_eq!(arguments(&read.events), arguments(&plain), "by {width}");
                assert_eq!(finish(&read.events), finish(&plain), "by {width}");
                assert_eq!(read.resolved.last(), Some(&tokens.len()), "by {width}");
            }
        }
    }

    #[test]
    fn a_stop_inside_a_calls_arguments_cuts_the_call() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        let before = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris "#;
        let output = format!("{before}STOP\"}}}}</tool_call>after");
        for tokens in [marked(&output), vec![output.as_str()]] {
            let read = read_by(qwen.clone(), weather_declared(), TURN, &stops, &tokens, 1);
            assert_eq!(read.stop.as_deref(), Some(STOP));
            assert_eq!(bytes(&read.events), before);
            assert_eq!(arguments(&read.events), r#"{"city":"Paris "#);
            assert_eq!(content(&read.events), "");
            let ended: Vec<CallEnd> = read
                .events
                .iter()
                .filter_map(|event| match event {
                    Event::ToolCallEnd { ended, .. } => Some(*ended),
                    _ => None,
                })
                .collect();
            assert_eq!(ended, [CallEnd::Cut]);
            assert_eq!(
                finish(&read.events),
                (FinishReason::Other("stop".into()), 1)
            );
        }
    }

    #[test]
    fn a_thoughts_opener_in_a_calls_arguments_is_text_and_the_stop_after_the_call_counts() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        let output = concat!(
            r#"plan</think><tool_call>{"name":"get_weather","arguments":{"city":"<think>"}}"#,
            "</tool_call>Hello STOP more"
        );
        for tokens in [marked(output), spelled(output)] {
            let read = read_by(qwen.clone(), weather_declared(), OPENED, &stops, &tokens, 5);
            assert_eq!(read.stop.as_deref(), Some(STOP));
            assert_eq!(arguments(&read.events), r#"{"city":"<think>"}"#);
            assert_eq!(reasoning(&read.events), "plan");
            assert_eq!(content(&read.events), "Hello ");
        }
    }

    #[test]
    fn a_stop_that_shares_bytes_with_the_opener_leaves_an_opener_that_opens_a_thought_whole() {
        let qwen = qwen3(CallSyntax::Json);
        let glm = glm4();
        for (format, prompt, prefix, stop, thought, tokens) in [
            (&qwen, OPENED, "a</think>", ">END", "ab", 2),
            (&qwen, OPENED, "a</think>", "<", "ab", 2),
            (&qwen, OPENED, "a</think>", "think", "ab", 2),
            (&qwen, OPENED, "a</think>x", "x<", "ab", 2),
            (&glm, "<|assistant|>", "\n", "<", "b", 1),
            (&glm, "<|assistant|>", "\n", ">END", "b", 1),
        ] {
            let stops = hidden(format, stop);
            let text = format!("{prefix}<think>b</think>Hello {stop}end");
            for output in [marked(&text), spelled(&text)] {
                for width in [1, 2, 3, output.len()] {
                    let declared = Declared::default();
                    let read = read_by(format.clone(), declared, prompt, &stops, &output, width);
                    assert_eq!(reasoning(&read.events), thought, "{stop:?} by {width}");
                    let answer =
                        format!("{}Hello ", prefix.rsplit("</think>").next().unwrap_or(""));
                    let answer = answer.trim_start_matches('\n');
                    assert_eq!(content(&read.events), answer, "{stop:?} by {width}");
                    assert_eq!(read.stop.as_deref(), Some(stop), "{stop:?} by {width}");
                    assert_eq!(
                        reasoning_tokens(&read.events),
                        if output.len() == text.chars().count() {
                            thought.len() as u32
                        } else {
                            tokens
                        },
                        "{stop:?} by {width}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_stop_runs_through_an_opener_that_is_text() {
        let qwen = qwen3(CallSyntax::Json);
        let before = r#"plan</think><tool_call>{"name":"get_weather","arguments":{"city":"<think"#;
        for (stop, after, read_bytes) in [
            (">x", ">x tail", before.to_string()),
            ("y<", "", String::new()),
            (
                "think",
                ">x",
                before[..before.len() - "think".len()].to_string(),
            ),
        ] {
            let stops = hidden(&qwen, stop);
            let text = if stop == "y<" {
                r#"plan</think><tool_call>{"name":"get_weather","arguments":{"city":"y<think>"}}"#
                    .to_string()
            } else {
                format!("{before}{after}")
            };
            let read_bytes = if stop == "y<" {
                r#"plan</think><tool_call>{"name":"get_weather","arguments":{"city":""#.to_string()
            } else {
                read_bytes
            };
            for output in [marked(&text), spelled(&text), vec![text.as_str()]] {
                let read = read_by(qwen.clone(), weather_declared(), OPENED, &stops, &output, 1);
                assert_eq!(read.stop.as_deref(), Some(stop), "{stop:?}");
                assert_eq!(bytes(&read.events), read_bytes, "{stop:?}");
            }
        }
    }

    #[test]
    fn the_beginning_of_a_close_in_a_thought_is_the_thoughts_and_counted_as_its_tokens() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        for thought in ["<", "</", "</thi", "</think"] {
            let text = format!("{thought}</think>Hi STOP extra");
            let output = marked(&text);
            for width in 1..=thought.len() + 1 {
                let read = read_by(
                    qwen.clone(),
                    Declared::default(),
                    OPENED,
                    &stops,
                    &output,
                    width,
                );
                assert_eq!(reasoning(&read.events), thought);
                assert_eq!(content(&read.events), "Hi ");
                assert_eq!(reasoning_tokens(&read.events), thought.len() as u32);
            }
        }
    }

    #[test]
    fn a_stop_counts_only_past_the_first_min_tokens() {
        let qwen = qwen3(CallSyntax::Json);
        for (stop, min_tokens, output, answer) in [
            ("X", 3, "a</think>XyX tail", "Xy"),
            ("XX", 4, "a</think>XXX tail", "X"),
            (STOP, 5, "a</think>STOP tail", ""),
            (STOP, 6, "a</think>STOP again STOP tail", "STOP again "),
            (STOP, 0, "a</think>STOP again STOP tail", ""),
        ] {
            let stops = hidden(&qwen, stop).after(min_tokens);
            let tokens = marked(output);
            for width in [1, 2, 3, tokens.len()] {
                let declared = Declared::default();
                let read = read_by(qwen.clone(), declared, OPENED, &stops, &tokens, width);
                assert_eq!(content(&read.events), answer, "{stop} past {min_tokens}");
                assert_eq!(read.stop.as_deref(), Some(stop), "{stop} past {min_tokens}");
            }
        }
    }

    #[test]
    fn the_tokens_settled_run_through_the_one_that_completed_the_stop() {
        let qwen = qwen3(CallSyntax::Json);
        // `plan` and the close are five tokens; the answer's follow.
        for (stop, answer, resolved) in [
            (
                STOP,
                "answer STOP extra",
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16],
            ),
            (
                "<",
                "answer <tx",
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 13],
            ),
            (
                "th",
                "answer <thix",
                vec![
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 13, 15, 15,
                ],
            ),
            (
                "<",
                "answer <thi",
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 13, 13],
            ),
        ] {
            let stops = hidden(&qwen, stop);
            let text = format!("plan</think>{answer}");
            let read = read(qwen.clone(), OPENED, &stops, &marked(&text));
            assert_eq!(read.stop.as_deref(), Some(stop), "{answer}");
            assert_eq!(read.resolved, resolved, "{stop:?} in {answer}");
        }
    }

    #[test]
    fn a_visible_stop_is_read_and_a_hidden_one_is_not() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = StopStrings::new(&qwen, &["HIDE".to_string()], &["SHOW".to_string()]);
        for (output, answer, stop) in [
            ("one SHOW two HIDE", "one SHOW", "SHOW"),
            ("one HIDE two SHOW", "one ", "HIDE"),
        ] {
            let read = read(qwen.clone(), TURN, &stops, &spelled(output));
            assert_eq!(content(&read.events), answer);
            assert_eq!(read.stop.as_deref(), Some(stop));
        }
    }

    #[test]
    fn a_request_that_shows_the_thought_as_content_keeps_the_same_boundaries() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        let shown = qwen.clone().without_calls().without_reasoning();
        for (prompt, output, answer) in [
            (
                OPENED,
                "plan STOP</think>answer STOP more",
                "plan STOP</think>answer ",
            ),
            (
                "<|im_start|>assistant\n<tool_call>",
                "<think>STOP more",
                "<think>",
            ),
        ] {
            for tokens in [marked(output), spelled(output)] {
                let read = read(shown.clone(), prompt, &stops, &tokens);
                assert_eq!(content(&read.events), answer, "{prompt}");
                assert_eq!(reasoning(&read.events), "");
                assert_eq!(read.stop.as_deref(), Some(STOP));
            }
        }
    }

    #[test]
    fn a_table_without_one_opener_and_one_close_counts_its_stops_everywhere() {
        let kimi = Table::KimiK2.format();
        let stops = hidden(&kimi, STOP);
        assert!(!stops.rest_in_thoughts());
        let read = read(kimi, "", &stops, &spelled("Hello STOP more"));
        assert_eq!(content(&read.events), "Hello ");
        assert_eq!(read.stop.as_deref(), Some(STOP));
    }

    #[test]
    fn what_is_held_at_the_end_is_read_and_a_stop_in_it_ends_the_output() {
        let qwen = qwen3(CallSyntax::Json);
        for (stop, output, answer, matched) in [
            (STOP, "Hello STO", "Hello STO", None),
            ("<", "Hello <thi", "Hello ", Some("<")),
            (STOP, "Hello <thi", "Hello <thi", None),
        ] {
            let stops = hidden(&qwen, stop);
            let read = read(qwen.clone(), TURN, &stops, &spelled(output));
            assert_eq!(content(&read.events), answer, "{output}");
            assert_eq!(read.stop.as_deref(), matched, "{output}");
        }
    }

    #[test]
    fn text_fed_after_the_stops_are_settled_is_read_as_it_comes() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, STOP);
        let mut engine = Engine::new(qwen, Declared::default()).stopping_at(&stops);
        let mut out = Events::new();
        let delta = Input::Delta {
            token_ids: &[],
            text: "Hello ST",
            spans: &[],
        };
        engine.feed(delta, &mut out).expect("a delta");
        engine.settle_stops(&mut out);
        let delta = Input::Delta {
            token_ids: &[],
            text: "OP",
            spans: &[],
        };
        engine.feed(delta, &mut out).expect("a delta");
        assert_eq!(content(out.as_slice()), "Hello STOP");
        assert_eq!(engine.stopped_at(), None);
    }

    #[test]
    fn two_stops_that_end_together_match_as_the_longer() {
        let qwen = qwen3(CallSyntax::Json);
        let stops = StopStrings::new(&qwen, &["bc".to_string(), "abc".to_string()], &[]);
        let read = read(qwen, TURN, &stops, &spelled("xabcd"));
        assert_eq!(content(&read.events), "x");
        assert_eq!(read.stop.as_deref(), Some("abc"));
    }

    #[test]
    fn every_table_that_bounds_its_thoughts_says_where_its_opener_opens_one() {
        let mut tables = 0;
        for table in Table::ALL {
            let format = table.format();
            let Some((open, _)) = format.thought_opener_and_close() else {
                continue;
            };
            tables += 1;
            let asked = [
                format.clone(),
                format.clone().without_calls(),
                format.clone().without_reasoning(),
                format.clone().without_calls().without_reasoning(),
            ];
            for variant in asked {
                let opens = variant.thought_opens_from(open);
                assert!(
                    opens.is_some_and(|(_, from)| from != 0),
                    "{}: {opens:?}",
                    table.name()
                );
            }
            assert!(hidden(&format, STOP).rest_in_thoughts(), "{}", table.name());
        }
        assert_eq!(tables, 20, "the tables that bound their thoughts");
        let mut groups = 0;
        for (model, _, _) in crate::formats::groups() {
            let format = crate::formats::for_model(model).expect("a group's table");
            let Some((open, _)) = format.thought_opener_and_close() else {
                continue;
            };
            groups += 1;
            let asked = [
                format.clone(),
                format.clone().without_calls(),
                format.clone().without_reasoning(),
                format.clone().without_calls().without_reasoning(),
            ];
            for variant in asked {
                let opens = variant.thought_opens_from(open);
                assert!(
                    opens.is_some_and(|(_, from)| from != 0),
                    "{model}: {opens:?}"
                );
            }
        }
        assert!(groups > 200, "{groups} groups bound their thoughts");
    }

    #[test]
    fn a_table_whose_state_cannot_say_what_an_opener_is_rests_its_stops_by_reading_ahead() {
        // `!<` ends as the opener begins and takes its first byte where it is written.
        let odd = || qwen3(CallSyntax::Json).ignores("odd", "!<");
        assert_eq!(odd().thought_opens_from("<think>"), None);
        let stops = hidden(&odd(), STOP);
        assert!(stops.rest_in_thoughts());
        for (output, thought, answer) in [
            ("x<think>STOP</think>Hi STOP tail", "STOP", "xHi "),
            ("x!<think>STOP tail", "", "xthink>"),
            ("x<think>a</think>!<think>STOP tail", "a", "xthink>"),
        ] {
            for tokens in [marked(output), spelled(output)] {
                let read = read(odd(), TURN, &stops, &tokens);
                assert_eq!(read.stop.as_deref(), Some(STOP), "{output}");
                assert_eq!(reasoning(&read.events), thought, "{output}");
                assert_eq!(content(&read.events), answer, "{output}");
            }
        }
        // A stop that begins as the opener does counts in the one that is text alone.
        let into = hidden(&odd(), "<th");
        for (output, stop, thought, answer) in [
            ("x!<think> tail", Some("<th"), "", "x!"),
            ("x<think>a</think>b", None, "a", "xb"),
        ] {
            for tokens in [marked(output), spelled(output)] {
                let read = read(odd(), TURN, &into, &tokens);
                assert_eq!(read.stop.as_deref(), stop, "{output}");
                assert_eq!(reasoning(&read.events), thought, "{output}");
                assert_eq!(content(&read.events), answer, "{output}");
            }
        }
    }

    #[test]
    fn a_delta_without_spans_ends_at_a_stop_too() {
        let qwen = qwen3(CallSyntax::Json);
        for (format, deltas) in [
            (qwen.clone(), &["Hello STOP more"][..]),
            (qwen, &["Hello ST", "OP more"]),
            (Table::KimiK2.format(), &["Hello STOP more"]),
        ] {
            let stops = hidden(&format, STOP);
            let mut engine = Engine::new(format, Declared::default()).stopping_at(&stops);
            let events = drive_to(&mut engine, "", deltas, EngineFinish::Length);
            assert_eq!(engine.stopped_at(), Some(STOP), "{deltas:?}");
            assert_eq!(content(&events), "Hello ", "{deltas:?}");
        }
    }

    #[test]
    fn a_variant_whose_state_cannot_say_what_an_opener_is_reads_ahead_and_keeps_every_byte() {
        let qwen = qwen3(CallSyntax::Json);
        let forced = || qwen.clone().with_forced_call(ForcedCall::Arguments);
        assert_eq!(forced().thought_opens_from("<think>"), None);
        // Each stop begins as the opener ends, and none runs into an opener that opens a thought.
        for (stop, tokens) in [
            (">x", &["<think>", "a>", "b"][..]),
            (">x", &["<think>", "a>", "b", "</think>", "{}"]),
            (
                ">S",
                &["<think>", "Should I?", "</think>", r#"{"city":"Paris"}"#],
            ),
        ] {
            let plain = {
                let mut engine = Engine::new(forced(), weather_declared());
                drive_to(&mut engine, "", tokens, EngineFinish::Length)
            };
            let stops = hidden(&qwen, stop);
            let read = read_by(forced(), weather_declared(), "", &stops, tokens, 1);
            assert_eq!(read.stop, None, "{tokens:?}");
            assert_eq!(bytes(&read.events), bytes(&plain), "{tokens:?}");
            assert_eq!(reasoning(&read.events), reasoning(&plain), "{tokens:?}");
            assert_eq!(arguments(&read.events), arguments(&plain), "{tokens:?}");
        }
    }

    #[test]
    fn what_is_held_as_the_engine_enters_a_thought_by_another_marker_is_read_before_the_thought() {
        let qwen = qwen3(CallSyntax::Json);
        let variant = || {
            let other = qwen.clone().terminal("other", "<plan>");
            other.transition("content", "other", "reasoning")
        };
        let tokens = ["<plan>", "a>", "b", "</think>", "c"];
        let plain = {
            let mut engine = Engine::new(variant(), Declared::default());
            drive_to(&mut engine, "", &tokens, EngineFinish::Length)
        };
        let read = read(variant(), "", &hidden(&qwen, ">x"), &tokens);
        assert_eq!(read.stop, None);
        assert_eq!(bytes(&read.events), bytes(&plain));
        assert_eq!(reasoning(&read.events), "a>b");
    }

    /// The byte ranges of `text` that are a thought's, as an engine fed a character at a time says.
    fn thoughts(
        format: &Format,
        declared: &Declared,
        prompt: &str,
        text: &str,
        open: usize,
    ) -> Vec<Range<usize>> {
        let mut engine = Engine::new(format.clone(), declared.clone());
        let prompt = Input::Prompt {
            token_ids: &[],
            text: prompt,
        };
        engine.feed(prompt, &mut Events::new()).expect("the prompt");
        let (mut thoughts, mut from) = (Vec::new(), engine.thinks().then_some(0));
        for (at, character) in text.char_indices() {
            let end = at + character.len_utf8();
            let delta = Input::Delta {
                token_ids: &[],
                text: &text[at..end],
                spans: &[],
            };
            engine.feed(delta, &mut Events::new()).expect("a character");
            match (from, engine.thinks()) {
                (None, true) => from = Some(end.saturating_sub(open)),
                (Some(start), false) => {
                    thoughts.push(start..end);
                    from = None;
                }
                _ => {}
            }
        }
        thoughts.extend(from.map(|start| start..text.len()));
        thoughts
    }

    /// Over generated outputs on every table that bounds its thoughts, regular and not.
    #[test]
    fn an_engine_given_the_stops_reads_as_one_fed_the_output_cut_at_the_first_stop_that_counts() {
        const CASES: usize = 150;
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut below = |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        let (mut stopped, mut rested) = (0, 0);
        let tables = Table::ALL.into_iter();
        for (table, odd) in tables.flat_map(|table| [(table, false), (table, true)]) {
            let pair = table.format();
            let Some((open, close)) = pair.thought_opener_and_close() else {
                continue;
            };
            let base = if odd {
                table.format().ignores("odd", &format!("!{}", &open[..1]))
            } else {
                table.format()
            };
            let mut pieces: Vec<String> = base.terminal_texts().map(str::to_owned).collect();
            let mut pool: Vec<String> = ["STOP", "END", "x", "é", "OP\n", "\n\n", " ", "}", "ST"]
                .map(str::to_string)
                .to_vec();
            for marker in [open, close] {
                for (at, _) in marker.char_indices().skip(1) {
                    pieces.extend([marker[..at].to_string(), marker[at..].to_string()]);
                    pool.extend([
                        marker[..at].to_string(),
                        format!("x{}", &marker[..at]),
                        format!("{}x", &marker[at..]),
                    ]);
                }
                pieces.extend([marker.to_string(), marker.to_string()]);
            }
            pieces.extend(
                [
                    "plan ",
                    "answer ",
                    "STOP",
                    "ST",
                    "OP",
                    "END",
                    "\n",
                    " ",
                    "x",
                    "é",
                    "",
                    r#"{"name":"get_weather","arguments":{"city":""#,
                    r#""}}"#,
                ]
                .map(str::to_string),
            );
            let prompts = [String::new(), TURN.to_string(), format!("{open}\n")];
            for case in 0..CASES {
                let visible = below(5) == 0;
                let chosen: Vec<String> = (0..1 + below(2))
                    .map(|_| pool[below(pool.len())].clone())
                    .collect();
                let prompt = &prompts[below(prompts.len())];
                let min_tokens = below(4);
                let mut variant = base.clone();
                let declared = if below(2) == 0 {
                    weather_declared()
                } else {
                    variant = variant.without_calls();
                    Declared::default()
                };
                if below(4) == 0 {
                    variant = variant.without_reasoning();
                }
                let mut tokens: Vec<&str> = Vec::new();
                for _ in 0..=below(20) {
                    let piece = &pieces[below(pieces.len())];
                    if below(4) == 0 {
                        tokens.extend(spelled(piece));
                    } else {
                        tokens.push(piece);
                    }
                }
                let text = tokens.concat();
                // The token, counted from one, that brought each byte.
                let token_of: Vec<usize> = tokens
                    .iter()
                    .enumerate()
                    .flat_map(|(at, token)| std::iter::repeat_n(at + 1, token.len()))
                    .collect();
                let strings = if visible {
                    StopStrings::new(&base, &[], &chosen)
                } else {
                    StopStrings::new(&base, &chosen, &[])
                }
                .after(min_tokens as u32);
                let thoughts = if strings.rest_in_thoughts() {
                    thoughts(&variant, &declared, prompt, &text, open.len())
                } else {
                    Vec::new()
                };
                // A stop counts where no byte of it is a thought's and its last is past `min_tokens`.
                let mut first = |stop: &str| {
                    let mut from = 0;
                    while let Some(found) = text[from..].find(stop) {
                        let (start, end) = (from + found, from + found + stop.len());
                        let thought = thoughts.iter().any(|t| start < t.end && t.start < end);
                        rested += usize::from(thought);
                        if !thought && token_of[end - 1] > min_tokens {
                            return Some((end, start));
                        }
                        from = start + text[start..].chars().next().map_or(1, char::len_utf8);
                    }
                    None
                };
                let cut = chosen
                    .iter()
                    .enumerate()
                    .filter_map(|(at, stop)| first(stop).map(|(end, start)| (end, start, at)))
                    .min();
                let (kept, stop, resolved, finish_given) = match cut {
                    Some((end, start, at)) => (
                        if visible { end } else { start },
                        Some(chosen[at].clone()),
                        token_of[end - 1],
                        EngineFinish::Other("stop".to_string()),
                    ),
                    None => (text.len(), None, tokens.len(), EngineFinish::Length),
                };
                stopped += usize::from(stop.is_some());
                let expected = {
                    let mut engine = Engine::new(variant.clone(), declared.clone());
                    drive_to(&mut engine, prompt, &[&text[..kept]], finish_given)
                };
                let width = 1 + below(4);
                let read = read_by(variant, declared, prompt, &strings, &tokens, width);
                let said = format!(
                    "{} odd {odd} case {case}: {tokens:?}, stops {chosen:?} visible {visible}, \
                     prompt {prompt:?}, min_tokens {min_tokens}, by {width}, thoughts {thoughts:?}",
                    table.name()
                );
                assert_eq!(read.stop, stop, "{said}");
                assert_eq!(read.resolved.last(), Some(&resolved), "{said}");
                assert_eq!(bytes(&read.events), bytes(&expected), "{said}");
                assert_eq!(content(&read.events), content(&expected), "{said}");
                assert_eq!(reasoning(&read.events), reasoning(&expected), "{said}");
                assert_eq!(arguments(&read.events), arguments(&expected), "{said}");
                assert_eq!(finish(&read.events), finish(&expected), "{said}");
            }
        }
        assert!(stopped > 1_000, "{stopped} outputs ended at a stop");
        assert!(rested > 1_000, "{rested} stops stood in a thought");
    }

    #[test]
    fn a_held_byte_that_ends_a_marker_is_read_before_the_opener_after_it_is_judged() {
        // The stop begins as `<tool_call>` ends: in the call the opener is text, and the stop
        // runs through its end.
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, ">END");
        for (output, read_bytes, thought, matched) in [
            ("<tool_call><think>END tail", "<tool_call><think", "", true),
            (
                "x<think>END</think>Hi >END tail",
                "x<think>END</think>Hi ",
                "END",
                true,
            ),
        ] {
            for tokens in [marked_with_calls(output), spelled(output)] {
                for width in [1, 2, tokens.len()] {
                    let read = read_by(
                        qwen.clone(),
                        weather_declared(),
                        TURN,
                        &stops,
                        &tokens,
                        width,
                    );
                    assert_eq!(bytes(&read.events), read_bytes, "{output} by {width}");
                    assert_eq!(reasoning(&read.events), thought, "{output} by {width}");
                    assert_eq!(read.stop.is_some(), matched, "{output} by {width}");
                }
            }
        }
    }

    #[test]
    fn a_stop_from_a_markers_end_into_the_opener_counts_where_the_opener_is_text() {
        // After `<tool_call>` the opener is text and `><` ends the output inside the marker;
        // after `</tool_call>` the opener opens a thought, which no stop runs into.
        let qwen = qwen3(CallSyntax::Json);
        let stops = hidden(&qwen, "><");
        let call = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#;
        let thinks = format!("{call}<think>plan</think>Hi ><x");
        for (output, read_bytes, thought) in [
            ("<tool_call><think>plan", "<tool_call", ""),
            (
                thinks.as_str(),
                &thinks[..thinks.len() - "><x".len()],
                "plan",
            ),
        ] {
            for tokens in [marked_with_calls(output), spelled(output)] {
                for width in [1, 2, tokens.len()] {
                    let read = read_by(
                        qwen.clone(),
                        weather_declared(),
                        TURN,
                        &stops,
                        &tokens,
                        width,
                    );
                    assert_eq!(bytes(&read.events), read_bytes, "{output} by {width}");
                    assert_eq!(reasoning(&read.events), thought, "{output} by {width}");
                    assert_eq!(read.stop.as_deref(), Some("><"), "{output} by {width}");
                }
            }
        }
    }
}
