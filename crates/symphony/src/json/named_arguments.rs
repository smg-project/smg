//! The arguments object of a call named before it: the events of the object alone, from its first
//! byte, for a call that started with the name the template wrote before its marker
//! ([`named`](super::named), with [`After::Arguments`](super::named::After::Arguments)).
//!
//! Every byte of the object is a fragment for as long as the bytes keep it a JSON prefix
//! ([`Prefix`](super::Prefix)), and `Malformed { InvalidArguments }` from the first byte that does
//! not. The object's close, found by the outline's scanner ([`Scanner`]), is the call's end; bytes
//! after it are not taken, so the caller routes what follows. The bytes are accounted for through
//! the judge the JSON assembler uses ([`Fragments`]), so the two readers say the same of the same
//! bytes.
//!
//! The close ends the call for the named reader ([`Object::feed`], [`Object::finish`]). A syntax
//! whose call ends at a marker of its own after the object (DSML's invoke close, read by
//! `tagged::attributed`) reads the object alone ([`Object::read`], [`Object::cut`]) and ends the
//! call itself, with that marker's bytes.
//!
//! Left open: a value that is not an object streams for as long as it is a JSON prefix and ends
//! with the region, since the outline finds no close for it; a word is held until it is spelled
//! or refused, so the pieces say of it what the whole says. The templates write none.

use crate::{
    event::{CallEnd, Event, Events, MalformedReason, Text},
    json::{
        fragments::{Arrived, Fragments},
        outline::Scanner,
    },
};

/// The arguments object as it arrives.
#[derive(Clone, Debug)]
pub(crate) struct Object {
    index: u32,
    text: String,
    /// The outline of `text`, read as it grows: its close is the object's.
    scanner: Scanner,
    /// The bytes, sent, held or reported as they arrive.
    fragments: Fragments,
    done: bool,
}

impl Object {
    /// The reader of the arguments of the call at `index`, positioned at the object's first byte.
    pub(crate) fn new(index: u32) -> Self {
        Self {
            index,
            text: String::new(),
            scanner: Scanner::default(),
            fragments: Fragments::default(),
            done: false,
        }
    }

    /// Pushes the fragments and the end the next bytes complete; returns how many bytes the
    /// object took.
    pub(super) fn feed<'d>(&mut self, bytes: &'d str, out: &mut Events<'d>) -> usize {
        let open = !self.done;
        let taken = self.read(bytes, out);
        if open && self.done {
            out.push(Event::ToolCallEnd {
                index: self.index,
                source: Text::default(),
                ended: CallEnd::Closed,
            });
        }
        taken
    }

    /// Whether the object's closing brace arrived.
    pub(crate) fn closed(&self) -> bool {
        self.done
    }

    /// Whether the bytes so far end inside a string of the open object, where any text, a marker
    /// of the table included, is the string's.
    pub(crate) fn in_string(&self) -> bool {
        !self.done && self.scanner.in_string()
    }

    /// Whether the object closed as one whole JSON value a strict reader takes.
    pub(crate) fn whole(&self) -> bool {
        self.done && !self.fragments.refused() && self.fragments.whole()
    }

    /// Drops the text and the scanner (which keeps a decoded copy of a top-level name) of an
    /// object that closed: nothing reads either after the brace, so a reader kept to the call's
    /// end ([`Self::cut`]) holds none of the call's bytes. That the object closed, and what the
    /// fragments said of it, stay.
    pub(crate) fn give_back(&mut self) {
        debug_assert!(self.done, "only a closed object gives its text back");
        self.text = String::new();
        self.scanner = Scanner::default();
    }

    /// The bytes the reader holds: the text and the scanner's decoded top-level name.
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        let name = self.scanner.found().name.as_ref();
        self.text.capacity() + name.map_or(0, String::capacity)
    }

    /// [`Self::feed`] without the call's end: pushes the fragments the bytes complete and, at the
    /// close, the `Malformed` event that says the object is no whole value where it is none;
    /// returns how many bytes the object took, up to its closing brace.
    pub(crate) fn read<'d>(&mut self, bytes: &'d str, out: &mut Events<'d>) -> usize {
        if self.done {
            return 0;
        }
        let before = self.text.len();
        self.text.push_str(bytes);
        self.scanner.advance(&self.text);
        let close = self.scanner.found().close;
        let taken = match close {
            Some(close) => {
                // The scanner stopped at the brace; what follows it is not the object's.
                self.text.truncate(close);
                close - before
            }
            None => bytes.len(),
        };
        let arrived = Arrived {
            at: before,
            text: &bytes[..taken],
        };
        self.emit_new_bytes(close.is_none(), Some(arrived), out);
        if close.is_some() {
            // A value the judge refused said so at the break; one the outline ended whole for the
            // partial parser but a strict reader finds cut short gets a `Malformed` event of no
            // bytes, as in the JSON assembler.
            if !self.fragments.refused() && !self.fragments.whole() {
                out.push(Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                });
            }
            self.done = true;
        }
        taken
    }

    /// No more bytes will come: a closed object has said everything; one that never closed ends
    /// with what arrived, after what [`Self::cut`] says.
    pub(super) fn finish(self, out: &mut Events) {
        if self.done {
            return;
        }
        let index = self.index;
        self.cut(out);
        out.push(Event::ToolCallEnd {
            index,
            source: Text::default(),
            ended: CallEnd::Closed,
        });
    }

    /// [`Self::finish`] without the call's end: sends the word still held, as the prefix it is,
    /// then a `Malformed` event of no bytes that says the arguments are no whole value, unless
    /// the bytes happen to be one (a value that is no object, which the template never writes).
    /// Nothing for an object that closed.
    pub(crate) fn cut(mut self, out: &mut Events) {
        if self.done {
            return;
        }
        self.fragments.send_held(&self.text, None, self.index, out);
        if !self.fragments.refused() && !self.fragments.whole() {
            out.push(Event::Malformed {
                text: Text::default(),
                why: MalformedReason::UnterminatedRegion,
            });
        }
    }

    /// Sends the bytes that arrived since the last call ([`Fragments::send`],
    /// [`Fragments::send_rest`]), holding those the judge may still go back to while the object
    /// is `open`; they go with its close, or when no more bytes can come ([`Self::finish`]).
    fn emit_new_bytes<'d>(
        &mut self,
        open: bool,
        arrived: Option<Arrived<'d>>,
        out: &mut Events<'d>,
    ) {
        if self
            .fragments
            .send(&self.text, arrived, open, self.index, out)
            .is_some()
        {
            self.fragments
                .send_rest(&self.text, arrived, self.index, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::arguments;

    /// The object fed in `pieces` and finished: its events and how many bytes it took.
    fn run(pieces: &[&str]) -> (Vec<Event<'static>>, usize) {
        let mut object = Object::new(0);
        let mut out = Events::new();
        let mut taken = 0;
        for piece in pieces {
            taken += object.feed(piece, &mut out);
        }
        object.finish(&mut out);
        (out.into_owned().drain(), taken)
    }

    fn per_char(text: &str) -> Vec<&str> {
        text.char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect()
    }

    /// Every byte the events account for, in order.
    fn bytes(events: &[Event]) -> String {
        events
            .iter()
            .map(|e| match e {
                Event::ToolCallArguments { source, .. } | Event::ToolCallEnd { source, .. } => {
                    &*source.text
                }
                Event::Malformed { text, .. } => &*text.text,
                other => panic!("an event the object never pushes: {other:?}"),
            })
            .collect()
    }

    /// The malformed text of the events, joined.
    fn malformed(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|e| match e {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    /// The fragments sent before the first `Malformed` event, joined; `None` when none came.
    fn said_before(events: &[Event]) -> Option<String> {
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))?;
        Some(arguments(&events[..at]))
    }

    #[test]
    fn a_word_under_way_is_held_so_the_pieces_say_of_it_what_the_whole_says() {
        // A word that is no literal is refused from its first letter, so the break stands before
        // it however the bytes were cut; a literal is sent once spelled or once nothing more can
        // come; a number streams as far as it is one. A value that broke or was cut short says so
        // once, with no bytes; `said_before` is what the call had sent by then, `None` if nothing.
        let cases = [
            ("nosuch", Some("")),
            ("trash", Some("")),
            ("nul", Some("nul")),
            ("null", None),
            ("1x", Some("1")),
            ("{\"a\": nosuch}", Some("{\"a\": ")),
            ("{\"a\": null}", None),
            ("{\"e\": \"\\ud83c\\x\"}", Some("{\"e\": \"\\ud83c")),
            ("\"ab\\ud83c\\ude00 c\"", None),
            ("\tnosuch", Some("")),
            (" null", None),
        ];
        for (value, expected_before) in cases {
            let (whole, _) = run(&[value]);
            let (streamed, _) = run(&per_char(value));
            for (how, events) in [("whole", &whole), ("per character", &streamed)] {
                assert_eq!(arguments(events), value, "{value:?} {how}: arguments");
                assert_eq!(
                    said_before(events),
                    expected_before.map(str::to_string),
                    "{value:?} {how}: said before"
                );
                assert_eq!(malformed(events), "", "{value:?} {how}: no bytes reported");
                assert_eq!(bytes(events), value, "{value:?} {how}: every byte");
                assert!(
                    matches!(events.last(), Some(Event::ToolCallEnd { .. })),
                    "{value:?} {how}: the end"
                );
            }
        }
    }

    #[test]
    fn a_closed_object_takes_its_bytes_up_to_the_brace_and_a_cut_one_ends_with_what_arrived() {
        let object = "{\"city\": \"Paris\", \"days\": [1, 2]}";
        let text = format!("{object} and more");
        let (events, taken) = run(&[&text]);
        assert_eq!(taken, object.len());
        assert_eq!(bytes(&events), object);
        assert_eq!(arguments(&events), object);
        assert_eq!(
            events.last(),
            Some(&Event::ToolCallEnd {
                index: 0,
                source: Text::default(),
                ended: CallEnd::Closed,
            })
        );
        let cut = "{\"city\": \"Par";
        let (events, taken) = run(&[cut]);
        assert_eq!(taken, cut.len());
        assert_eq!(bytes(&events), cut);
        assert_eq!(arguments(&events), cut);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::UnterminatedRegion } if text.text.is_empty()
        )));
        assert!(matches!(events.last(), Some(Event::ToolCallEnd { .. })));
    }

    /// What the partial parser tolerates and a strict reader refuses (a value left out, a
    /// trailing comma): the break is said at the first refused byte, the rest stays the call's.
    #[test]
    fn arguments_a_strict_reader_refuses_are_said_to_at_the_first_such_byte_and_kept_whole() {
        for (text, prefix, rest) in [
            (
                "{\"city\": \"Paris\", \"days\": ,}",
                "{\"city\": \"Paris\", \"days\": ",
                ",}",
            ),
            ("{\"city\": \"Paris\", }", "{\"city\": \"Paris\", ", "}"),
        ] {
            let (whole, _) = run(&[text]);
            let (by_char, _) = run(&per_char(text));
            for (events, how) in [(&whole, "whole"), (&by_char, "by the character")] {
                assert_eq!(bytes(events), text, "{text:?} {how}");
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
                assert_eq!(
                    malformed(events),
                    "",
                    "{text:?} {how}: the break carries no bytes"
                );
                assert!(
                    events.iter().all(|event| !matches!(
                        event,
                        Event::Malformed { why, .. } if *why != MalformedReason::InvalidArguments
                    )),
                    "{text:?} {how}: {events:#?}"
                );
                assert!(
                    matches!(events.last(), Some(Event::ToolCallEnd { .. })),
                    "{text:?} {how}"
                );
            }
        }
    }

    #[test]
    fn bytes_that_break_the_json_prefix_are_said_to_from_there_whatever_the_cut() {
        // `@` is no JSON value's first byte, so the boundary does not depend on the cut (a word
        // that begins like a literal is held until it is decided, so neither does its boundary).
        let text = "{\"city\": @}";
        let (whole, _) = run(&[text]);
        assert_eq!(bytes(&whole), text);
        assert_eq!(arguments(&whole), text);
        assert_eq!(said_before(&whole), Some("{\"city\": ".to_string()));
        assert!(whole.iter().any(|e| matches!(
            e,
            Event::Malformed { why: MalformedReason::InvalidArguments, text } if text.text.is_empty()
        )));
        for cut in 1..text.len() {
            let (pieces, _) = run(&[&text[..cut], &text[cut..]]);
            assert_eq!(arguments(&pieces), arguments(&whole), "cut at {cut}");
            assert_eq!(said_before(&pieces), said_before(&whole), "cut at {cut}");
            assert_eq!(bytes(&pieces), text, "cut at {cut}");
        }
    }
}
