//! The arguments object of a call named before it; bytes after the object's close are not taken, so
//! the caller routes what follows.

use crate::{
    event::{CallEnd, Event, Events, MalformedReason, Text},
    json::{
        fragments::{Arrived, Fragments},
        outline::Scanner,
    },
};

#[derive(Clone, Debug)]
pub(crate) struct Object {
    index: u32,
    text: String,
    scanner: Scanner,
    fragments: Fragments,
    done: bool,
}

impl Object {
    pub(crate) fn new(index: u32) -> Self {
        Self {
            index,
            text: String::new(),
            scanner: Scanner::default(),
            fragments: Fragments::default(),
            done: false,
        }
    }

    /// Returns how many bytes the object took.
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

    pub(crate) fn closed(&self) -> bool {
        self.done
    }

    /// Whether the bytes so far end inside a string of the open object, where any text, a marker
    /// of the table included, is the string's.
    pub(crate) fn in_string(&self) -> bool {
        !self.done && self.scanner.in_string()
    }

    pub(crate) fn whole(&self) -> bool {
        self.done && !self.fragments.refused() && self.fragments.whole()
    }

    /// Drops the text and the scanner of a closed object, so a reader kept to the call's end
    /// ([`Self::cut`]) holds none of the call's bytes.
    pub(crate) fn give_back(&mut self) {
        debug_assert!(self.done, "only a closed object gives its text back");
        self.text = String::new();
        self.scanner = Scanner::default();
    }

    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        let name = self.scanner.found().name.as_ref();
        self.text.capacity() + name.map_or(0, String::capacity)
    }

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
            // An object the outline ended whole but a strict reader finds cut short, and the
            // judge never refused, gets a `Malformed` event of no bytes, as in the JSON assembler.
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
    fn a_word_under_way_is_held_so_the_pieces_say_of_it_what_the_whole_says() {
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
