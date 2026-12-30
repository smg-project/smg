//! Turns a tool-call object's JSON, arriving in pieces, into one call's events; argument fragments
//! are never revised and are the model's bytes, but for `{}` where no arguments came and a raw
//! control character inside a string, written as its escape.

use crate::{
    event::{CallEnd, Event, Events, MalformedReason, Text},
    json::{
        fragments::{Arrived, Fragments},
        outline::{Scanner, Span},
        prefix::Prefix,
    },
};

/// A delta of at most this many bytes goes to an object whole; a longer one goes in pieces, each
/// at most as long as the larger of this and what the object then holds ([`Assembler::feed`]).
const FIRST_PIECE: usize = 1024;

const FIRST_ROOM: usize = 256;

/// The events of one tool call, from the bytes of its object.
#[derive(Clone, Debug)]
pub struct Assembler {
    index: u32,
    id: String,
    text: String,
    scanner: Scanner,
    strict: Option<Box<Prefix>>,
    markers_in_strings: bool,
    started: bool,
    at_name: bool,
    unsaid: Option<usize>,
    fragments: Fragments,
    done: bool,
    /// Whether the object ends where its bytes stop being a call's object; the bytes from there on
    /// are then the caller's ([`Self::refused_tail`]).
    ends_where_refused: bool,
    ended_at: Option<usize>,
}

impl Assembler {
    /// An assembler for the call at `index` with the id the format minted for it.
    pub fn new(index: u32, id: impl Into<String>) -> Self {
        Self {
            index,
            id: id.into(),
            text: String::new(),
            scanner: Scanner::default(),
            strict: None,
            markers_in_strings: false,
            started: false,
            at_name: false,
            unsaid: None,
            fragments: Fragments::default(),
            done: false,
            ends_where_refused: false,
            ended_at: None,
        }
    }

    pub(crate) fn start_at_name(&mut self, at_name: bool) {
        self.at_name = at_name;
    }

    /// Whether a marker inside a string is the string's text (see `closes`).
    pub(crate) fn keeping_markers_in_strings(mut self, keep: bool) -> Self {
        self.markers_in_strings = keep;
        self
    }

    #[cfg(test)]
    pub fn refused(&self) -> bool {
        self.fragments.refused()
    }

    /// The object ends where its bytes stop being a call's object, its arguments and other members'
    /// values judged as JSON (see [`Self::refused_tail`]).
    pub fn ending_where_refused(mut self) -> Self {
        self.ends_where_refused = true;
        self.scanner = std::mem::take(&mut self.scanner).judging_values();
        self
    }

    /// The object names the call at the key `name` alone and holds its arguments at the key
    /// `arguments` alone, as the shape of an envelope names them.
    pub fn keyed(mut self, name: &str, arguments: &str) -> Self {
        self.scanner = std::mem::take(&mut self.scanner).keyed(name, arguments);
        self
    }

    /// Whether the object ended where its arguments stopped being a JSON prefix: it ends there
    /// ([`Self::ending_where_refused`]), and they did.
    pub fn ended_where_refused(&self) -> bool {
        self.ends_where_refused && self.fragments.refused()
    }

    fn stopped_at(&self) -> Option<usize> {
        self.scanner
            .stopped_at()
            .filter(|_| self.ends_where_refused)
    }

    /// For an object that ended where refused: the bytes from there on, handed back once with the
    /// character before them, for the caller to read as what follows the arguments; else `None`.
    pub fn refused_tail(&mut self) -> Option<(String, Option<char>)> {
        let at = self.ended_at.take()?;
        let tail = self.text.split_off(at);
        let before = self.text.chars().next_back();
        Some((tail, before))
    }

    /// Whether the object has closed, as a call or as an object that named none; `feed` takes
    /// nothing after that.
    pub fn done(&self) -> bool {
        self.done
    }

    /// Whether a call has started, that is, whether `ToolCallStart` has been pushed. A format
    /// counts its calls and advances their index by this, not by the markers it saw.
    pub fn started(&self) -> bool {
        self.started
    }

    /// Returns how many of the bytes the object took: all before the close (maybe fewer for one
    /// that ends where refused), up to the closing brace in the piece that carries it, none after.
    pub fn feed<'d>(&mut self, bytes: &'d str, out: &mut Events<'d>) -> usize {
        if self.done {
            return 0;
        }
        let before = self.text.len();
        let mut fed = bytes.len();
        if bytes.len() <= FIRST_PIECE {
            let first = self.text.capacity() == 0 && !bytes.is_empty();
            self.text.push_str(bytes);
            self.scanner.advance(&self.text);
            if first && self.scanner.found().close.is_none() {
                self.text
                    .reserve(FIRST_ROOM.saturating_sub(self.text.len()));
            }
        } else {
            // A long delta goes in pieces until the object closes, since what follows the close is
            // the caller's; appending it whole would copy the rest once per object of a run.
            fed = 0;
            while fed < bytes.len() && self.scanner.found().close.is_none() {
                let end = bytes.floor_char_boundary(fed + self.text.len().max(FIRST_PIECE));
                self.text.push_str(&bytes[fed..end]);
                self.scanner.advance(&self.text);
                fed = end;
                if self.stopped_at().is_some() {
                    break;
                }
            }
        }
        let taken = match self.scanner.found().close {
            Some(close) => {
                self.text.truncate(close);
                close - before
            }
            None => fed,
        };
        let arrived = Arrived {
            at: before,
            text: &bytes[..taken],
        };
        let close = self.scanner.found().close;
        let arguments = self.scanner.found().arguments.clone();
        if !self.started {
            let Some(name) = self.scanner.found().name.clone() else {
                if let Some(end) = close.or_else(|| self.stopped_at()) {
                    if end > 0 {
                        out.push(Event::Malformed {
                            text: Text::uncounted(self.text[..end].to_owned()),
                            why: MalformedReason::CallWithoutName,
                        });
                    }
                    if close.is_none() {
                        self.ended_at = Some(end);
                    }
                    self.done = true;
                }
                return taken;
            };
            let head_end = if self.at_name {
                let name_end = self.scanner.found().name_end;
                match &arguments {
                    Some(span) if span.start < name_end => span.start,
                    _ => {
                        self.unsaid = Some(name_end);
                        name_end
                    }
                }
            } else {
                match (&arguments, close) {
                    (Some(span), _) => span.start,
                    (None, Some(close)) => close,
                    (None, None) => match self.stopped_at() {
                        Some(at) => at,
                        None => return taken,
                    },
                }
            };
            out.push(Event::ToolCallStart {
                index: self.index,
                id: self.id.clone(),
                name,
                source: Text::uncounted(Arrived::bytes(&self.text, 0, head_end, Some(arrived))),
            });
            self.started = true;
        }
        self.emit_new_argument_bytes(arguments.as_ref(), arrived, out);
        if self.ended_at.is_none() {
            self.ended_at = self.stopped_at();
        }
        if let Some(at) = self.ended_at {
            self.send_held(arguments.as_ref(), Some(arrived), out);
            self.no_arguments(arguments.as_ref(), out);
            if !self.fragments.refused() && !self.arguments_whole(arguments.as_ref()) {
                out.push(Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                });
            }
            let tail_start = self.unsaid.take().unwrap_or_else(|| {
                arguments
                    .as_ref()
                    .and_then(|span| span.end)
                    .map_or(at, |end| end.min(at))
            });
            out.push(Event::ToolCallEnd {
                index: self.index,
                source: Text::uncounted(Arrived::bytes(&self.text, tail_start, at, Some(arrived))),
                ended: CallEnd::Closed,
            });
            self.done = true;
            return taken;
        }
        if let Some(close) = close {
            self.send_held(arguments.as_ref(), Some(arrived), out);
            self.no_arguments(arguments.as_ref(), out);
            if !self.fragments.refused() && !self.arguments_whole(arguments.as_ref()) {
                out.push(Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                });
            }
            let tail_start = self.unsaid.take().unwrap_or_else(|| {
                arguments
                    .as_ref()
                    .and_then(|span| span.end)
                    .unwrap_or(close)
            });
            out.push(Event::ToolCallEnd {
                index: self.index,
                source: Text::uncounted(Arrived::bytes(
                    &self.text,
                    tail_start,
                    close,
                    Some(arrived),
                )),
                ended: CallEnd::Closed,
            });
            self.done = true;
        }
        taken
    }

    /// A member whose key came and whose value never began gets no `{}`: the call ends with what
    /// arrived.
    fn no_arguments(&self, arguments: Option<&Span>, out: &mut Events) {
        if arguments.is_none() && !self.scanner.found().arguments_named {
            out.push(Event::ToolCallArguments {
                index: self.index,
                json: "{}".into(),
                source: Text::default(),
            });
        }
    }

    /// Ends the object at the end of the stream, sending what it held and reporting a call left
    /// open; does nothing once the object has closed.
    pub fn finish(self, out: &mut Events) {
        self.end(returned, out);
    }

    pub(super) fn finish_forced(self, out: &mut Events) {
        self.end(crate::tagged::refuse, out);
    }

    fn end(mut self, left_over: fn(String, MalformedReason, &mut Events), out: &mut Events) {
        if self.done {
            return;
        }
        let found = self.scanner.found().clone();
        if self.started {
            self.send_held(found.arguments.as_ref(), None, out);
            let whole = found.arguments.is_some() && self.fragments.whole();
            if !self.fragments.refused() && !whole {
                out.push(Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::UnterminatedRegion,
                });
            }
            let tail_start = self.unsaid.take().unwrap_or_else(|| {
                found
                    .arguments
                    .as_ref()
                    .and_then(|span| span.end)
                    .unwrap_or(self.text.len())
            });
            if tail_start < self.text.len() {
                left_over(
                    self.text[tail_start..].to_owned(),
                    MalformedReason::UnterminatedRegion,
                    out,
                );
            }
            out.push(Event::ToolCallEnd {
                index: self.index,
                source: Text::default(),
                ended: CallEnd::Closed,
            });
            return;
        }
        if !self.text.is_empty() {
            left_over(self.text, MalformedReason::UnterminatedRegion, out);
        }
    }

    fn arguments_whole(&self, arguments: Option<&Span>) -> bool {
        match arguments {
            Some(_) => self.fragments.whole(),
            None => !self.scanner.found().arguments_named,
        }
    }

    fn send_held<'d>(
        &mut self,
        arguments: Option<&Span>,
        arrived: Option<Arrived<'d>>,
        out: &mut Events<'d>,
    ) {
        if let Some(span) = arguments {
            let from = out.len();
            self.fragments.send_held(
                span.text(&self.text),
                arrived.map(|arrived| arrived.from(span.start)),
                self.index,
                out,
            );
            if let Some(gap) = self.unsaid {
                self.unsaid = self.say_the_gap(gap, span, from, arrived, out);
            }
        }
    }

    /// Says the bytes between the name and the arguments value (`unsaid`) in front of the value's
    /// first event, where it can; returns the mark that still stands, none once they are said.
    #[cold]
    #[inline(never)]
    fn say_the_gap<'d>(
        &self,
        gap: usize,
        span: &Span,
        from: usize,
        arrived: Option<Arrived<'d>>,
        out: &mut Events<'d>,
    ) -> Option<usize> {
        if matches!(out.as_slice().get(from), Some(Event::Malformed { .. })) {
            if self.ended_where_refused() {
                return Some(gap);
            }
            let Some(broke) = out.pop() else {
                return Some(gap);
            };
            out.push(Event::ToolCallArguments {
                index: self.index,
                json: "".into(),
                source: Text::uncounted(Arrived::bytes(&self.text, gap, span.start, arrived)),
            });
            out.push(broke);
        } else if let Some(Event::ToolCallArguments { source, .. }) =
            out.as_mut_slice().get_mut(from)
        {
            let end = span.start + source.text.len();
            source.text = Arrived::bytes(&self.text, gap, end, arrived);
        } else {
            return Some(gap);
        }
        None
    }

    fn emit_new_argument_bytes<'d>(
        &mut self,
        arguments: Option<&Span>,
        arrived: Arrived<'d>,
        out: &mut Events<'d>,
    ) {
        let Some(span) = arguments else {
            return;
        };
        let bytes = span.text(&self.text);
        let from = out.len();
        let within = Some(arrived.from(span.start));
        let sent_to = self
            .fragments
            .send(bytes, within, span.end.is_none(), self.index, out);
        if let Some(gap) = self.unsaid {
            self.unsaid = self.say_the_gap(gap, span, from, Some(arrived), out);
        }
        let Some(sent_to) = sent_to else {
            return;
        };
        if self.ends_where_refused && self.fragments.refused() {
            self.ended_at = Some(span.start + sent_to);
            return;
        }
        self.fragments.send_rest(bytes, within, self.index, out);
    }
}

fn returned(text: String, why: MalformedReason, out: &mut Events) {
    out.push(Event::Malformed {
        text: Text::uncounted(text),
        why,
    });
}

impl crate::engine::CallAssembler for Assembler {
    fn feed<'d>(
        &mut self,
        text: &'d str,
        _declared: &crate::Declared,
        out: &mut Events<'d>,
    ) -> usize {
        self.feed(text, out)
    }

    fn start_at_name(&mut self) {
        self.at_name = true;
    }

    /// A marker in a string's plain text is text while the call (opened with `\n`) holds strictly
    /// valid JSON; the judge reads each byte once, however many markers arrive.
    fn closes(&mut self, _terminal: &str) -> bool {
        if !self.markers_in_strings || !self.scanner.in_string() || !self.text.starts_with('\n') {
            return true;
        }
        let judge = self.strict.get_or_insert_with(Box::default);
        judge.feed(&self.text[judge.judged()..]);
        !judge.in_strict_string()
    }

    /// The object closed the call at its brace; the region's closing marker is the region's.
    fn close(self: Box<Self>, _terminal: &str, out: &mut Events) -> bool {
        (*self).finish(out);
        false
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::arguments;

    const CALL: &str = r#"{"name": "get_weather", "arguments": {"city": "Paris", "days": [1, 2]}}"#;
    const ARGUMENTS: &str = r#"{"city": "Paris", "days": [1, 2]}"#;

    fn run(pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, &mut out);
        }
        assembler.finish(&mut out);
        out.into_owned().drain()
    }

    fn sources(events: &[Event]) -> String {
        events
            .iter()
            .map(|e| match e {
                Event::ToolCallStart { source, .. }
                | Event::ToolCallArguments { source, .. }
                | Event::ToolCallEnd { source, .. } => &*source.text,
                Event::Malformed { text, .. } => &*text.text,
                _ => "",
            })
            .collect()
    }

    fn starts<'a>(events: &'a [Event<'_>]) -> Vec<(&'a str, &'a str)> {
        events
            .iter()
            .filter_map(|e| match e {
                Event::ToolCallStart { name, source, .. } => Some((name.as_str(), &*source.text)),
                _ => None,
            })
            .collect()
    }

    fn malformed(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn said_before(events: &[Event]) -> Option<String> {
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))?;
        Some(arguments(&events[..at]))
    }

    #[test]
    fn a_top_level_string_a_surrogate_breaks_says_the_same_whole_and_in_pieces() {
        let object = r#"{"name": "f", "arguments": "ab\udc00"}"#;
        let per_char: Vec<&str> = object
            .char_indices()
            .map(|(i, c)| &object[i..i + c.len_utf8()])
            .collect();
        for (how, events, before) in [
            ("whole", run(&[object]), ""),
            ("per character", run(&per_char), r#""ab"#),
        ] {
            assert_eq!(arguments(&events), r#""ab\udc00""#, "{how}");
            assert_eq!(said_before(&events), Some(before.to_string()), "{how}");
            assert_eq!(malformed(&events), "", "{how}: the break carries no bytes");
            assert_eq!(sources(&events), object, "{how}");
        }
    }

    #[test]
    fn a_word_under_way_is_held_so_the_pieces_say_of_it_what_the_whole_says() {
        let cases = [
            ("nosuch", Some("")),
            ("trash", Some("")),
            ("nul", Some("nul")),
            ("null", None),
            ("true", None),
            ("1x", Some("1")),
            (r#"{"a": nosuch}"#, Some(r#"{"a": "#)),
            (r#"{"a": null}"#, None),
            ("[true, trash]", Some("[true, ")),
            (r#"{"e": "\ud83c\x"}"#, Some(r#"{"e": "\ud83c"#)),
            (r#"{"e": "\ud83c\ude00"}"#, None),
            (r#""ab\ud83c\ude00 c""#, None),
            // The outline keeps the whitespace before the value out of the arguments' span.
            ("\tnosuch", Some("")),
            (" null", None),
        ];
        for (value, expected_before) in cases {
            for closed in [false, true] {
                let brace = if closed { "}" } else { "" };
                let object = format!(r#"{{"name": "f", "arguments": {value}{brace}"#);
                let whole = run(&[&object]);
                let per_char: Vec<&str> = object
                    .char_indices()
                    .map(|(i, c)| &object[i..i + c.len_utf8()])
                    .collect();
                let streamed = run(&per_char);
                for (how, events) in [("whole", &whole), ("per character", &streamed)] {
                    assert_eq!(
                        arguments(events),
                        value.trim_start(),
                        "{object:?} {how}: arguments"
                    );
                    assert_eq!(
                        said_before(events),
                        expected_before.map(str::to_string),
                        "{object:?} {how}: said before"
                    );
                    assert_eq!(malformed(events), "", "{object:?} {how}: no bytes reported");
                    assert!(
                        events
                            .iter()
                            .filter(|event| matches!(event, Event::Malformed { .. }))
                            .count()
                            <= 1,
                        "{object:?} {how}: said once"
                    );
                    assert_eq!(sources(events), object, "{object:?} {how}: every byte");
                }
            }
        }
    }

    #[test]
    fn a_whole_object_gives_start_arguments_and_end_with_every_byte_accounted_for() {
        let events = run(&[CALL]);
        assert_eq!(
            events,
            vec![
                Event::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "get_weather".into(),
                    source: Text::uncounted(r#"{"name": "get_weather", "arguments": "#),
                },
                Event::ToolCallArguments {
                    index: 0,
                    json: ARGUMENTS.into(),
                    source: Text::uncounted(ARGUMENTS),
                },
                Event::ToolCallEnd {
                    index: 0,
                    source: Text::uncounted("}"),
                    ended: CallEnd::Closed,
                },
            ]
        );
        assert_eq!(sources(&events), CALL);
    }

    #[test]
    fn the_start_and_the_end_of_a_whole_object_borrow_its_delta() {
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        assembler.feed(CALL, &mut out);
        let delta = CALL.as_bytes().as_ptr_range();
        let borrowed = out
            .as_slice()
            .iter()
            .filter(|event| match event {
                Event::ToolCallStart { source, .. } | Event::ToolCallEnd { source, .. } => {
                    delta.contains(&source.text.as_ptr())
                }
                _ => false,
            })
            .count();
        assert_eq!(
            borrowed,
            2,
            "the start or the end copied the bytes of its delta: {:?}",
            out.as_slice()
        );
    }

    #[test]
    fn every_cut_gives_the_same_call_with_the_arguments_in_the_models_bytes() {
        let whole = run(&[CALL]);
        let mut cuts: Vec<Vec<&str>> = (1..CALL.len())
            .filter(|&cut| CALL.is_char_boundary(cut))
            .map(|cut| vec![&CALL[..cut], &CALL[cut..]])
            .collect();
        let bytes: Vec<&str> = CALL
            .char_indices()
            .map(|(i, c)| &CALL[i..i + c.len_utf8()])
            .collect();
        cuts.push(bytes);
        for pieces in cuts {
            let events = run(&pieces);
            assert_eq!(starts(&events), starts(&whole), "{pieces:?}");
            assert_eq!(arguments(&events), ARGUMENTS, "{pieces:?}");
            assert_eq!(
                sources(&events),
                CALL,
                "{pieces:?}: every byte in exactly one event"
            );
            assert_eq!(
                events.last(),
                whole.last(),
                "{pieces:?}: the same end, with the same tail"
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(e, Event::ToolCallEnd { .. }))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn arguments_before_the_name_are_held_until_the_name_is_whole() {
        let text = r#"{"arguments": {"city": "Paris"}, "name": "get_weather"}"#;
        let cut = r#"{"arguments": {"city": "Paris"}, "na"#.len();
        let mut assembler = Assembler::new(1, "call_1");
        let mut out = Events::new();
        assembler.feed(&text[..cut], &mut out);
        assert!(out.is_empty(), "nothing is said before the name is known");
        assembler.feed(&text[cut..], &mut out);
        let events = out.drain();
        assert_eq!(starts(&events), vec![("get_weather", r#"{"arguments": "#)]);
        assert_eq!(arguments(&events), r#"{"city": "Paris"}"#);
        assert_eq!(
            events.last(),
            Some(&Event::ToolCallEnd {
                index: 1,
                source: Text::uncounted(r#", "name": "get_weather"}"#),
                ended: CallEnd::Closed,
            })
        );
        assert_eq!(sources(&events), text);
    }

    #[test]
    fn an_object_without_arguments_is_a_call_with_an_empty_object_that_starts_and_ends_at_its_close(
    ) {
        let expected = vec![
            Event::ToolCallStart {
                index: 0,
                id: "call_0".into(),
                name: "f".into(),
                source: Text::uncounted(r#"{"name": "f"}"#),
            },
            Event::ToolCallArguments {
                index: 0,
                json: "{}".into(),
                source: Text::default(),
            },
            Event::ToolCallEnd {
                index: 0,
                source: Text::default(),
                ended: CallEnd::Closed,
            },
        ];
        let text = r#"{"name": "f"}"#;
        assert_eq!(run(&[text]), expected);
        let per_char: Vec<&str> = text
            .char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect();
        assert_eq!(run(&per_char), expected, "byte by byte");
        for (text, expected, end) in [
            (r#"{"name": "f", "id": 7}"#, "{}", ""),
            (r#"{"id": 7, "name": "f"}"#, "{}", ""),
            (r#"{"name": "f", "arguments": {}}"#, "{}", "}"),
        ] {
            let events = run(&[text]);
            assert_eq!(arguments(&events), expected, "{text}");
            assert_eq!(
                events.last(),
                Some(&Event::ToolCallEnd {
                    index: 0,
                    source: Text::uncounted(end),
                    ended: CallEnd::Closed,
                }),
                "{text}"
            );
            assert_eq!(sources(&events), text, "{text}");
        }
    }

    #[test]
    fn the_start_waits_for_the_arguments_to_begin_or_the_object_to_close() {
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        assembler.feed(r#"{"name": "f", "arguments":"#, &mut out);
        assert!(
            out.is_empty(),
            "the head is not complete until the value begins"
        );
        assembler.feed(" {", &mut out);
        assert_eq!(
            starts(out.as_slice()),
            vec![("f", r#"{"name": "f", "arguments": "#)]
        );
    }

    #[test]
    fn under_an_engine_that_starts_calls_at_the_name_the_call_starts_before_its_arguments() {
        use crate::engine::CallAssembler;
        const CUT: &str = r#"{"name": "f", "argu"#;
        let declared = crate::Declared::default();
        let mut assembler = Assembler::new(0, "call_0");
        CallAssembler::start_at_name(&mut assembler);
        let mut out = Events::new();
        for piece in ["{\"", "name", "\": \"", "f", "\""] {
            CallAssembler::feed(&mut assembler, piece, &declared, &mut out);
        }
        assert_eq!(
            starts(out.as_slice()),
            vec![("f", r#"{"name": "f""#)],
            "the name is whole: the call starts before the arguments' key comes"
        );
        for piece in [",", " \"", "arguments", "\":"] {
            CallAssembler::feed(&mut assembler, piece, &declared, &mut out);
        }
        assert_eq!(out.len(), 1, "the key says nothing");
        CallAssembler::feed(&mut assembler, " {", &declared, &mut out);
        assert_eq!(arguments(out.as_slice()), "{");
        assert_eq!(sources(out.as_slice()), r#"{"name": "f", "arguments": {"#);
        let mut cut = Assembler::new(0, "call_0");
        CallAssembler::start_at_name(&mut cut);
        let mut out = Events::new();
        CallAssembler::feed(&mut cut, CUT, &declared, &mut out);
        cut.finish(&mut out);
        assert_eq!(
            out.into_owned().drain(),
            vec![
                Event::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "f".into(),
                    source: Text::uncounted(r#"{"name": "f""#),
                },
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::UnterminatedRegion,
                },
                Event::Malformed {
                    text: Text::uncounted(r#", "argu"#),
                    why: MalformedReason::UnterminatedRegion,
                },
                Event::ToolCallEnd {
                    index: 0,
                    source: Text::default(),
                    ended: CallEnd::Closed,
                },
            ]
        );
        assert_eq!(
            run(&[CUT]),
            vec![Event::Malformed {
                text: Text::uncounted(CUT),
                why: MalformedReason::UnterminatedRegion,
            }]
        );
    }

    #[test]
    fn string_valued_arguments_stream_as_written() {
        let text = r#"{"name": "f", "arguments": "{\"a\": 1}"}"#;
        let events = run(&[text]);
        assert_eq!(arguments(&events), r#""{\"a\": 1}""#);
        assert_eq!(sources(&events), text);
    }

    #[test]
    fn an_object_that_never_names_its_call_comes_back_malformed() {
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        assert_eq!(assembler.feed(r#"{"foo": 1}  more"#, &mut out), 10);
        assert!(assembler.done(), "closed, as an object that named no call");
        assert_eq!(
            out.drain(),
            vec![Event::Malformed {
                text: Text::uncounted(r#"{"foo": 1}"#),
                why: MalformedReason::CallWithoutName,
            }]
        );
        assembler.finish(&mut out);
        assert!(out.is_empty(), "nothing more to say at the end");
        assert_eq!(
            run(&[r#"{"arguments": {"a"#]),
            vec![Event::Malformed {
                text: Text::uncounted(r#"{"arguments": {"a"#),
                why: MalformedReason::UnterminatedRegion,
            }]
        );
        assert_eq!(run(&[]), vec![], "nothing fed, nothing said");
    }

    #[test]
    fn a_surrogate_pair_escape_in_the_arguments_streams_as_written() {
        let text = r#"{"name": "f", "arguments": {"e": "\ud83c\udf0d", "f": 1}}"#;
        let whole = run(&[text]);
        assert_eq!(arguments(&whole), r#"{"e": "\ud83c\udf0d", "f": 1}"#);
        assert!(
            !whole.iter().any(|e| matches!(e, Event::Malformed { .. })),
            "valid JSON, nothing malformed"
        );
        let pieces: Vec<&str> = text
            .char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect();
        let bytewise = run(&pieces);
        assert_eq!(arguments(&bytewise), arguments(&whole));
        assert!(!bytewise
            .iter()
            .any(|e| matches!(e, Event::Malformed { .. })));
        assert_eq!(sources(&bytewise), text);
    }

    #[test]
    fn a_started_call_cut_short_is_closed_with_what_arrived() {
        let events = run(&[r#"{"name": "f", "arguments": {"a": 1"#]);
        assert_eq!(arguments(&events), r#"{"a": 1"#);
        assert_eq!(
            &events[events.len() - 2..],
            [
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::UnterminatedRegion,
                },
                Event::ToolCallEnd {
                    index: 0,
                    source: Text::default(),
                    ended: CallEnd::Closed,
                },
            ],
            "the value was cut: the call says so before its end"
        );
        let events = run(&[r#"{"name": "f", "arguments": {},"#]);
        assert_eq!(arguments(&events), "{}");
        assert_eq!(
            &events[events.len() - 2..],
            [
                Event::Malformed {
                    text: Text::uncounted(","),
                    why: MalformedReason::UnterminatedRegion,
                },
                Event::ToolCallEnd {
                    index: 0,
                    source: Text::default(),
                    ended: CallEnd::Closed,
                },
            ]
        );
    }

    #[test]
    fn a_call_cut_inside_its_arguments_says_so_before_its_end() {
        let said_cut = |events: &[Event]| {
            matches!(
                &events[events.len() - 2..],
                [
                    Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                    Event::ToolCallEnd { .. }
                ] if text.text.is_empty()
            )
        };
        let cases = [
            (
                "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par\n",
                "{\"city\": \"Par\\n",
            ),
            ("{\"name\": \"ch\", \"arguments\":\"dname\n", "\"dname\\n"),
            (
                r#"{"name": "f", "arguments": {"a": [1, 2"#,
                r#"{"a": [1, 2"#,
            ),
            (r#"{"name": "f", "arguments": {"a": nul"#, r#"{"a": nul"#),
            (r#"{"name": "f", "arguments": {"a": 1.5e"#, r#"{"a": 1.5e"#),
        ];
        for (object, expected) in cases {
            let whole = run(&[object]);
            assert_eq!(arguments(&whole), expected, "{object:?}");
            assert!(said_cut(&whole), "{object:?}: {whole:?}");
            let per_char: Vec<&str> = object
                .char_indices()
                .map(|(i, c)| &object[i..i + c.len_utf8()])
                .collect();
            let streamed = run(&per_char);
            assert_eq!(arguments(&streamed), expected, "{object:?} per character");
            assert!(said_cut(&streamed), "{object:?} per character");
            assert_eq!(sources(&streamed), object);
        }
        let whole = run(&[r#"{"name": "f", "arguments": {"a": 1}"#]);
        assert_eq!(arguments(&whole), r#"{"a": 1}"#);
        assert!(!whole
            .iter()
            .any(|event| matches!(event, Event::Malformed { .. })));
        let broken = run(&[r#"{"name": "f", "arguments": {"a": 12abc"#]);
        assert_eq!(arguments(&broken), r#"{"a": 12abc"#);
        assert_eq!(said_before(&broken), Some(r#"{"a": 12"#.to_string()));
        assert_eq!(malformed(&broken), "");
        assert_eq!(
            broken
                .iter()
                .filter(|event| matches!(event, Event::Malformed { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn a_raw_control_character_inside_a_string_reaches_the_client_escaped() {
        let object = "{\"name\": \"f\", \"arguments\": {\"city\": \"Pa\nris\", \"k\u{12}\": \"\\\n\",\n\"days\": 3}}";
        let expected = "{\"city\": \"Pa\\nris\", \"k\\u0012\": \"\\n\",\n\"days\": 3}";
        let per_char: Vec<&str> = object
            .char_indices()
            .map(|(i, c)| &object[i..i + c.len_utf8()])
            .collect();
        for (how, events) in [("whole", run(&[object])), ("per character", run(&per_char))] {
            assert_eq!(arguments(&events), expected, "{how}");
            assert_eq!(sources(&events), object, "{how}");
            assert!(
                serde_json::from_str::<serde_json::Value>(&arguments(&events)).is_ok(),
                "{how}"
            );
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Event::Malformed { .. })),
                "{how}: {events:?}"
            );
        }
        let cut = run(&["{\"name\": \"f\", \"arguments\": {\"city\": \"Pa\nris\", \"days\": 3"]);
        assert_eq!(arguments(&cut), "{\"city\": \"Pa\\nris\", \"days\": 3");
        assert!(matches!(
            &cut[cut.len() - 2..],
            [Event::Malformed { .. }, Event::ToolCallEnd { .. }]
        ));
        let whole_value = run(&["{\"name\": \"f\", \"arguments\": {\"city\": \"Pa\nris\"}"]);
        assert_eq!(arguments(&whole_value), "{\"city\": \"Pa\\nris\"}");
        assert!(
            !whole_value
                .iter()
                .any(|event| matches!(event, Event::Malformed { .. })),
            "whole arguments, the object's brace missing: no word"
        );
    }

    #[test]
    fn arguments_a_strict_reader_refuses_are_said_to_at_the_first_such_byte_and_kept_whole() {
        let strict_prefix = |text: &str| match serde_json::from_str::<serde_json::Value>(text) {
            Ok(_) => true,
            Err(error) => error.is_eof(),
        };
        for (text, prefix, rest) in [
            (
                r#"{"name": "get_weather", "arguments": {"city": "Paris", "days": ,}}"#,
                r#"{"city": "Paris", "days": "#,
                ",}",
            ),
            (
                r#"{"name": "f", "arguments": {"city": "Paris", "days": 3, }}"#,
                r#"{"city": "Paris", "days": 3, "#,
                "}",
            ),
            (
                r#"{"name": "f", "arguments": {"city": "Paris",}}"#,
                r#"{"city": "Paris","#,
                "}",
            ),
            (
                r#"{"name": "f", "arguments": {"tags": [,,]}}"#,
                r#"{"tags": ["#,
                ",,]}",
            ),
            // An escape is held from its backslash until it is decided, so the fragments end
            // before the one the reader refuses.
            (
                r#"{"name": "f", "arguments": {"city": "Pa\yris"}}"#,
                r#"{"city": "Pa"#,
                "\\yris\"}",
            ),
            (
                r#"{"name": "f", "arguments": {"city": "\u12G4"}}"#,
                r#"{"city": ""#,
                "\\u12G4\"}",
            ),
            // The outline counts a closing bracket of either kind, so the arguments run to the
            // second brace and the third closes the object.
            (
                r#"{"name": "f", "arguments": {"a": [1}}}"#,
                r#"{"a": [1"#,
                "}}",
            ),
            (
                "{\"name\": \"f\", \"arguments\": {\"a\":\u{a0}1}}",
                "{\"a\":",
                "\u{a0}1}",
            ),
            (
                r#"{"name": "f", "arguments": {"n": 1.}}"#,
                r#"{"n": 1."#,
                "}",
            ),
            (
                r#"{"name": "f", "arguments": {"flag": nu}}"#,
                r#"{"flag": "#,
                "nu}",
            ),
        ] {
            let whole = run(&[text]);
            let pieces: Vec<&str> = text
                .char_indices()
                .map(|(i, c)| &text[i..i + c.len_utf8()])
                .collect();
            let by_char = run(&pieces);
            for (events, how) in [(&whole, "whole"), (&by_char, "by the character")] {
                assert_eq!(
                    arguments(events),
                    format!("{prefix}{rest}"),
                    "{text:?} {how}"
                );
                assert_eq!(
                    said_before(events),
                    Some(prefix.to_string()),
                    "{text:?} {how}"
                );
                assert!(
                    strict_prefix(prefix),
                    "{text:?}: the arguments before the break are a prefix a strict reader takes"
                );
                assert_eq!(
                    malformed(events),
                    "",
                    "{text:?} {how}: the break carries no bytes"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, Event::Malformed { .. }))
                        .count(),
                    1,
                    "{text:?} {how}: said once"
                );
                assert!(
                    events.iter().all(|event| !matches!(
                        event,
                        Event::Malformed { why, .. } if *why != MalformedReason::InvalidArguments
                    )),
                    "{text:?} {how}: {events:#?}"
                );
                assert_eq!(
                    events.last(),
                    Some(&Event::ToolCallEnd {
                        index: 0,
                        source: Text::uncounted("}"),
                        ended: CallEnd::Closed,
                    }),
                    "{text:?} {how}"
                );
                assert_eq!(
                    sources(events),
                    text,
                    "{text:?} {how}: every byte accounted for"
                );
            }
        }
    }

    #[test]
    fn a_value_the_objects_brace_cuts_short_is_said_to_be_none_before_the_end() {
        for (text, expected_arguments) in [
            (r#"{"name": "f", "arguments": 1.}"#, "1."),
            (r#"{"name": "f", "arguments": -}"#, "-"),
            (r#"{"name": "f", "arguments": nu}"#, "nu"),
        ] {
            let events = run(&[text]);
            assert_eq!(arguments(&events), expected_arguments, "{text:?}");
            assert_eq!(
                &events[events.len() - 2..],
                &[
                    Event::Malformed {
                        text: Text::default(),
                        why: MalformedReason::InvalidArguments,
                    },
                    Event::ToolCallEnd {
                        index: 0,
                        source: Text::uncounted("}"),
                        ended: CallEnd::Closed,
                    },
                ],
                "{text:?}: {events:#?}"
            );
            assert_eq!(sources(&events), text, "{text:?}");
        }
    }

    #[test]
    fn the_first_short_delta_takes_room_for_a_usual_object_at_once() {
        assert!(CALL.len() <= FIRST_ROOM);
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        let mut room = None;
        for piece in CALL.as_bytes().chunks(8) {
            let piece = std::str::from_utf8(piece).expect("the call is ASCII");
            assert_eq!(assembler.feed(piece, &mut out), piece.len());
            let now = assembler.text.capacity();
            assert!(now >= FIRST_ROOM, "{now} bytes of room after {piece:?}");
            let first = *room.get_or_insert(now);
            assert_eq!(first, now, "the text took new room at {piece:?}");
        }
        assert!(assembler.done());
        assert_eq!(sources(out.as_slice()), CALL);
        let mut whole = Assembler::new(0, "call_0");
        assert_eq!(whole.feed(CALL, &mut Events::new()), CALL.len());
        assert!(
            whole.text.capacity() < FIRST_ROOM,
            "a whole object took more than its length"
        );
    }

    #[test]
    fn an_empty_first_piece_takes_no_room() {
        let long = format!(
            r#"{{"name": "f", "arguments": {{"q": "{}"}}}}"#,
            "x".repeat(FIRST_ROOM)
        );
        let mut whole = Assembler::new(0, "call_0");
        assert_eq!(whole.feed("", &mut Events::new()), 0);
        assert_eq!(whole.text.capacity(), 0, "an empty piece took room");
        assert_eq!(whole.feed(&long, &mut Events::new()), long.len());
        assert!(whole.done());
        assert_eq!(
            whole.text.capacity(),
            long.len(),
            "a whole object took more than its length"
        );
        let mut pieces = Assembler::new(0, "call_0");
        assert_eq!(pieces.feed("", &mut Events::new()), 0);
        let mut out = Events::new();
        for piece in CALL.as_bytes().chunks(8) {
            let piece = std::str::from_utf8(piece).expect("the call is ASCII");
            assert_eq!(pieces.feed(piece, &mut out), piece.len());
            assert_eq!(
                pieces.text.capacity(),
                FIRST_ROOM,
                "the room after {piece:?}"
            );
        }
        assert!(pieces.done());
        assert_eq!(sources(out.as_slice()), CALL);
    }

    #[test]
    fn feed_says_how_many_bytes_the_object_took_and_takes_none_after_the_close() {
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        let piece = format!("{CALL}\n</tool_call>\nmore text");
        assert_eq!(assembler.feed(&piece, &mut out), CALL.len());
        assert!(assembler.done());
        assert_eq!(
            out.as_slice().last(),
            Some(&Event::ToolCallEnd {
                index: 0,
                source: Text::uncounted("}"),
                ended: CallEnd::Closed,
            }),
            "the surplus after the brace is the format's, not the end's"
        );
        assert_eq!(sources(out.as_slice()), CALL);
        let before = out.len();
        assert_eq!(assembler.feed("}}", &mut out), 0);
        assert_eq!(out.len(), before);
        assembler.finish(&mut out);
        assert_eq!(out.len(), before);
        let mut assembler = Assembler::new(0, "call_0");
        let cut = r#"{"name": "f", "arg"#.len();
        assert_eq!(
            assembler.feed(&CALL[..cut], &mut out),
            cut,
            "before the close every byte is taken"
        );
    }

    #[test]
    fn arguments_that_stop_being_a_json_prefix_say_so_there_and_go_on_as_written() {
        let events = run(&[r#"{"name": "f", "arguments": 12abc}"#]);
        assert_eq!(
            events,
            vec![
                Event::ToolCallStart {
                    index: 0,
                    id: "call_0".into(),
                    name: "f".into(),
                    source: Text::uncounted(r#"{"name": "f", "arguments": "#),
                },
                Event::ToolCallArguments {
                    index: 0,
                    json: "12".into(),
                    source: Text::uncounted("12"),
                },
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                },
                Event::ToolCallArguments {
                    index: 0,
                    json: "abc".into(),
                    source: Text::uncounted("abc"),
                },
                Event::ToolCallEnd {
                    index: 0,
                    source: Text::uncounted("}"),
                    ended: CallEnd::Closed,
                },
            ]
        );
        let text = r#"{"name": "f", "arguments": {"a": 1} junk}"#;
        let pieces: Vec<&str> = text
            .char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect();
        let events = run(&pieces);
        assert_eq!(arguments(&events), r#"{"a": 1}"#);
        let malformed: String = events
            .iter()
            .filter_map(|e| match e {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(malformed, " junk}");
        assert_eq!(sources(&events), text);
    }

    #[test]
    fn a_word_refused_hands_the_same_tail_back_whole_and_in_pieces() {
        let feed = |text: &str, by_char: bool| {
            let mut assembler = Assembler::new(0, "call_0").ending_where_refused();
            let mut out = Events::new();
            let mut back = String::new();
            let pieces: Vec<&str> = if by_char {
                text.char_indices()
                    .map(|(i, c)| &text[i..i + c.len_utf8()])
                    .collect()
            } else {
                vec![text]
            };
            for piece in pieces {
                let taken = assembler.feed(piece, &mut out);
                if let Some((tail, _)) = assembler.refused_tail() {
                    back.push_str(&tail);
                }
                back.push_str(&piece[taken..]);
            }
            assembler.finish(&mut out);
            let events = out.drain();
            (arguments(&events), malformed(&events), back)
        };
        for (text, expected_arguments, expected_back) in [
            (r#"{"name": "f", "arguments": nosuch</f>"#, "", "nosuch</f>"),
            (r#"{"name": "f", "arguments": nul</f>"#, "", "nul</f>"),
            (r#"{"name": "f", "arguments": null</f>"#, "null", "</f>"),
            (
                r#"{"name": "f", "arguments": {"a": nosuch}</f>"#,
                r#"{"a": "#,
                "nosuch}</f>",
            ),
        ] {
            let whole = feed(text, false);
            let in_pieces = feed(text, true);
            assert_eq!(whole, in_pieces, "{text:?}: whole and in pieces");
            assert_eq!(whole.0, expected_arguments, "{text:?}: arguments");
            assert_eq!(whole.2, expected_back, "{text:?}: handed back");
        }
    }

    #[test]
    fn an_object_ending_where_refused_ends_where_its_outline_stops() {
        let feed = |text: &str, by_char: bool| {
            let mut assembler = Assembler::new(0, "call_0").ending_where_refused();
            let mut out = Events::new();
            if by_char {
                for (i, c) in text.char_indices() {
                    assembler.feed(&text[i..i + c.len_utf8()], &mut out);
                }
            } else {
                assert_eq!(assembler.feed(text, &mut out), text.len(), "{text:?}");
            }
            let tail = assembler.refused_tail();
            assert!(
                assembler.done() && !assembler.refused() && !assembler.ended_where_refused(),
                "{text:?}"
            );
            assert_eq!(assembler.feed("more", &mut out), 0, "{text:?}");
            assembler.finish(&mut out);
            (out.into_owned().drain(), tail)
        };
        let start = |source: &str| Event::ToolCallStart {
            index: 0,
            id: "call_0".into(),
            name: "f".into(),
            source: Text::uncounted(source.to_owned()),
        };
        let end = |source: &str| Event::ToolCallEnd {
            index: 0,
            source: Text::uncounted(source.to_owned()),
            ended: CallEnd::Closed,
        };
        let head = r#"{"name": "f", "arguments": "#;
        let value = Event::ToolCallArguments {
            index: 0,
            json: r#"{"a": 1}"#.into(),
            source: Text::uncounted(r#"{"a": 1}"#),
        };

        let text = r#"{"name": "f", "arguments": {"a": 1}</f>"#;
        let (events, tail) = feed(text, false);
        assert_eq!(
            events,
            vec![start(head), value.clone(), end("")],
            "a brace left off"
        );
        assert_eq!(tail, Some(("</f>".to_string(), Some('}'))));
        let (events, tail) = feed(text, true);
        assert_eq!(events.first(), Some(&start(head)), "byte by byte");
        assert_eq!(arguments(&events), r#"{"a": 1}"#, "byte by byte");
        assert_eq!(events.last(), Some(&end("")), "byte by byte");
        assert_eq!(
            tail,
            Some(("<".to_string(), Some('}'))),
            "the tail is what came in the piece the stop came in"
        );

        let (events, tail) = feed(
            r#"{"name": "f", "arguments": {"a": 1}, "strict": true</f>"#,
            false,
        );
        assert_eq!(
            events,
            vec![start(head), value.clone(), end(r#", "strict": true"#)],
            "a literal in another member runs into the trailer"
        );
        assert_eq!(tail, Some(("</f>".to_string(), Some('e'))));

        let (events, tail) = feed(r#"{"name": "f", "arguments": {"a": 1}, junk</f>"#, false);
        assert_eq!(
            events,
            vec![start(head), value, end(", ")],
            "what the outline read after the arguments is the end's"
        );
        assert_eq!(tail, Some(("junk</f>".to_string(), Some(' '))));

        let (events, tail) = feed(r#"{"name": "f"</f>"#, false);
        assert_eq!(
            events,
            vec![
                start(r#"{"name": "f""#),
                Event::ToolCallArguments {
                    index: 0,
                    json: "{}".into(),
                    source: Text::default(),
                },
                end("")
            ],
            "a call without arguments has `{{}}`"
        );
        assert_eq!(tail, Some(("</f>".to_string(), Some('"'))));

        let (events, tail) = feed(r#"{"name": "f", "arguments": }</f>"#, false);
        assert_eq!(
            events,
            vec![
                start(r#"{"name": "f", "arguments": "#),
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                },
                end("")
            ],
            "an arguments member without a value is not a call with `{{}}`"
        );
        assert_eq!(tail, Some(("}</f>".to_string(), Some(' '))));

        let (events, tail) = feed(r#"{"arguments": {"a": 1}, x</f>"#, false);
        assert_eq!(
            events,
            vec![Event::Malformed {
                text: Text::uncounted(r#"{"arguments": {"a": 1}, "#),
                why: MalformedReason::CallWithoutName,
            }],
            "stopped before its name: no call"
        );
        assert_eq!(tail, Some(("x</f>".to_string(), Some(' '))));

        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        assert_eq!(assembler.feed(text, &mut out), text.len());
        assert!(!assembler.done());
        assert_eq!(assembler.refused_tail(), None);
    }

    #[test]
    fn a_long_arguments_string_fed_by_the_character_costs_time_linear_in_its_length() {
        let patch: String = (0..4_000)
            .map(|i| format!("line {i}: let value = compute(input[{i}]) + {i};\\n"))
            .collect();
        let call = format!(
            r#"{{"name": "write", "arguments": {{"path": "a.rs", "content": "{patch}"}}}}"#
        );
        assert!(call.len() > 200_000, "{} bytes", call.len());
        let started = std::time::Instant::now();
        let mut assembler = Assembler::new(0, "call_0");
        let mut out = Events::new();
        for (i, c) in call.char_indices() {
            assembler.feed(&call[i..i + c.len_utf8()], &mut out);
        }
        let by_char = out.drain();
        let elapsed = started.elapsed();
        let mut whole = Events::new();
        Assembler::new(0, "call_0").feed(&call, &mut whole);
        let whole = whole.drain();
        assert_eq!(arguments(&by_char), arguments(&whole));
        assert!(
            matches!(by_char.last(), Some(Event::ToolCallEnd { .. })),
            "{:?}",
            by_char.last()
        );
        assert!(
            elapsed.as_secs() < 10,
            "a character at a time took {elapsed:?}; the cost is not linear"
        );
    }

    #[test]
    fn an_object_that_ends_where_refused_takes_a_piece_of_a_long_delta_past_its_stop() {
        let behind = "x".repeat(200_000);
        let text = format!(r#"{{"arguments": {{"a": 1}}, x</f>{behind}"#);
        let mut assembler = Assembler::new(0, "call_0").ending_where_refused();
        let mut out = Events::new();
        let taken = assembler.feed(&text, &mut out);
        assert!(assembler.done());
        let (tail, before) = assembler.refused_tail().expect("it ended where refused");
        assert_eq!(before, Some(' '));
        assert_eq!(
            format!("{tail}{}", &text[taken..]),
            format!("x</f>{behind}")
        );
        assert!(
            taken <= 2 * FIRST_PIECE && tail.len() <= 2 * FIRST_PIECE,
            "of {} bytes the object took {taken} and handed {} back",
            text.len(),
            tail.len()
        );
    }

    #[test]
    fn the_index_and_id_ride_on_every_event() {
        let mut assembler = Assembler::new(7, "call_seven");
        let mut out = Events::new();
        assembler.feed(CALL, &mut out);
        for event in out.as_slice() {
            match event {
                Event::ToolCallStart { index, id, .. } => {
                    assert_eq!((*index, id.as_str()), (7, "call_seven"));
                }
                Event::ToolCallArguments { index, .. } | Event::ToolCallEnd { index, .. } => {
                    assert_eq!(*index, 7);
                }
                other => panic!("unexpected {other:?}"),
            }
        }
    }
}
