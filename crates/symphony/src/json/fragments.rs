//! The fragments of an arguments value: which of its bytes are sent, which are held, and where
//! the value stopped being JSON.
//!
//! A value's bytes arrive in pieces cut wherever the model's chunks fell. [`Fragments`] judges
//! them as they come ([`Prefix`]) and accounts for every byte once:
//! - a fragment for each run that keeps the value a valid JSON prefix;
//! - while the value is open, the bytes the judge may yet go back to are held until the next
//!   bytes settle them, the value closes, or the stream ends;
//! - from the first byte a strict reader refuses, one `Malformed { InvalidArguments }` event of
//!   no bytes says where the value stopped being JSON, then the rest of the value is fragments
//!   again, the bytes as the model wrote them.
//!
//! A call so carries every byte of its arguments, what the model wrote and nothing else, and
//! says once that they are no JSON, whole and in pieces alike: a client that reads them as JSON
//! is told, and one that shows them sees what the model wrote. The object readers of this module
//! ([`Assembler`](super::Assembler), [`named_arguments`](super::named_arguments)) keep their
//! accounting here, so that the two say the same of the same bytes.

use std::borrow::Cow;

use crate::{
    event::{Event, Events, MalformedReason, Text},
    json::prefix::Prefix,
};

/// The bytes of the value that arrived with the delta being read: `at` is the offset of their
/// first byte in the value and `text` the delta's own slice from there. A fragment within them
/// borrows the delta ([`Event::ToolCallArguments`]'s `json` and `source`); one that reaches back
/// into an earlier delta's bytes, or that a reader holds past the delta, is copied.
#[derive(Clone, Copy, Debug)]
pub(super) struct Arrived<'d> {
    pub(super) at: usize,
    pub(super) text: &'d str,
}

impl<'d> Arrived<'d> {
    /// The same bytes placed against a value that begins `start` bytes into the text they were
    /// placed against: the part from the value's start on.
    pub(super) fn from(self, start: usize) -> Self {
        if self.at >= start {
            Self {
                at: self.at - start,
                text: self.text,
            }
        } else {
            let skip = (start - self.at).min(self.text.len());
            Self {
                at: 0,
                text: &self.text[skip..],
            }
        }
    }
}

impl<'d> Arrived<'d> {
    /// `value[from..to]`, borrowed from the delta where the whole of it arrived with it, copied
    /// where it did not.
    pub(super) fn bytes(
        value: &str,
        from: usize,
        to: usize,
        arrived: Option<Self>,
    ) -> Cow<'d, str> {
        match arrived {
            Some(Arrived { at, text }) if from >= at && to <= at + text.len() => {
                Cow::Borrowed(&text[from - at..to - at])
            }
            _ => Cow::Owned(value[from..to].to_owned()),
        }
    }

    /// `bytes`, a fragment that begins `from` bytes into the value, with raw control characters
    /// inside strings written as escapes ([`Prefix::escaped`]); the borrow stays where none is.
    pub(super) fn escaped(prefix: &Prefix, from: usize, bytes: &Cow<'d, str>) -> Cow<'d, str> {
        match bytes {
            Cow::Borrowed(text) => prefix.escaped(from, text),
            Cow::Owned(text) => Cow::Owned(prefix.escaped(from, text).into_owned()),
        }
    }
}

/// The argument bytes of one value, accounted for as they arrive.
#[derive(Clone, Debug, Default)]
pub(super) struct Fragments {
    /// Bytes sent as fragments so far.
    emitted: usize,
    /// Bytes the prefix has judged so far.
    judged: usize,
    /// Whether the bytes are still a JSON prefix, judged as they arrive.
    prefix: Prefix,
    /// The byte from which the value stopped being a valid JSON prefix, if it did.
    invalid_from: Option<usize>,
}

impl Fragments {
    /// Whether the bytes stopped being a JSON prefix.
    pub(super) fn refused(&self) -> bool {
        self.invalid_from.is_some()
    }

    /// Whether the bytes judged so far are one whole JSON value ([`Prefix::whole`]).
    pub(super) fn whole(&self) -> bool {
        self.prefix.whole()
    }

    /// Judges the bytes of `value` that arrived since the last call and sends the part that keeps
    /// it a valid JSON prefix as a fragment of the call at `index`. Returns where the sent bytes
    /// end, the held ones excluded; `None` when every byte was accounted for already.
    /// While `open`, bytes the judge may still go back to (a word being spelled, `nu`; an escape;
    /// the whitespace before a top-level value) are held, since a fragment cannot be taken back.
    /// They go once later bytes settle them, on a call with `open` false, or by
    /// [`Self::send_held`] when no more bytes can come. A string where the value should be
    /// streams as written (`Prefix::held_from`). A fragment keeps the model's bytes, but for a
    /// raw control character inside a string, written as its escape ([`Prefix::escaped`]);
    /// `source` keeps the byte.
    /// Where the bytes stop being a JSON prefix, one `Malformed { InvalidArguments }` event of no
    /// bytes follows the last fragment; the bytes from there on are the caller's: send them as
    /// written ([`Self::send_rest`]) or hand them back.
    pub(super) fn send<'d>(
        &mut self,
        value: &str,
        arrived: Option<Arrived<'d>>,
        open: bool,
        index: u32,
        out: &mut Events<'d>,
    ) -> Option<usize> {
        if value.len() <= self.emitted {
            return None;
        }
        // Only the bytes that arrived are judged; the prefix keeps its place between pieces.
        let verdict = self.prefix.feed(&value[self.judged..]);
        self.judged = value.len();
        let breaks_here = self.invalid_from.is_none() && verdict.is_some();
        let valid_end = match self.invalid_from {
            Some(from) => from,
            None => match verdict {
                None => value.len(),
                Some(from) => *self.invalid_from.insert(from.max(self.emitted)),
            },
        };
        let valid_end = match self.prefix.held_from() {
            Some(start) if open && self.invalid_from.is_none() => {
                valid_end.min(start).max(self.emitted)
            }
            _ => valid_end,
        };
        if self.emitted < valid_end {
            let fresh = Arrived::bytes(value, self.emitted, valid_end, arrived);
            out.push(Event::ToolCallArguments {
                index,
                json: Arrived::escaped(&self.prefix, self.emitted, &fresh),
                source: Text::uncounted(fresh),
            });
            self.emitted = valid_end;
        }
        if breaks_here {
            out.push(Event::Malformed {
                text: Text::default(),
                why: MalformedReason::InvalidArguments,
            });
        }
        Some(valid_end)
    }

    /// Past the break, sends the bytes of `value` not yet sent as a fragment of the call at
    /// `index`, as written; before any break it sends nothing, since unsent bytes are held.
    pub(super) fn send_rest<'d>(
        &mut self,
        value: &str,
        arrived: Option<Arrived<'d>>,
        index: u32,
        out: &mut Events<'d>,
    ) {
        if self.invalid_from.is_some() && self.emitted < value.len() {
            let rest = Arrived::bytes(value, self.emitted, value.len(), arrived);
            out.push(Event::ToolCallArguments {
                index,
                json: rest.clone(),
                source: Text::uncounted(rest),
            });
            self.emitted = value.len();
        }
    }

    /// Sends the bytes held back ([`Self::send`]) as the prefix they are, once the value can take
    /// no more: at its end, or the stream's. A broken value holds nothing.
    pub(super) fn send_held<'d>(
        &mut self,
        value: &str,
        arrived: Option<Arrived<'d>>,
        index: u32,
        out: &mut Events<'d>,
    ) {
        if self.invalid_from.is_none() && self.emitted < value.len() {
            let held = Arrived::bytes(value, self.emitted, value.len(), arrived);
            out.push(Event::ToolCallArguments {
                index,
                json: Arrived::escaped(&self.prefix, self.emitted, &held),
                source: Text::uncounted(held),
            });
            self.emitted = value.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn said(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .map(|event| match event {
                Event::ToolCallArguments { json, .. } => format!("fragment {json}"),
                Event::Malformed { text, why } => format!("malformed {} ({why:?})", text.text),
                other => format!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn a_word_being_spelled_is_held_while_the_value_is_open_and_sent_when_it_closes() {
        let mut fragments = Fragments::default();
        let mut out = Events::new();
        let value = r#"{"a": nu"#;
        assert_eq!(fragments.send(value, None, true, 0, &mut out), Some(6));
        assert_eq!(said(&out.drain()), ["fragment {\"a\": "]);
        // Nothing new: nothing said, the word still held.
        assert_eq!(fragments.send(value, None, true, 0, &mut out), Some(6));
        assert!(out.drain().is_empty());
        let value = r#"{"a": null}"#;
        assert_eq!(
            fragments.send(value, None, false, 0, &mut out),
            Some(value.len())
        );
        assert_eq!(said(&out.drain()), ["fragment null}"]);
        assert!(!fragments.refused());
    }

    #[test]
    fn the_break_is_said_once_with_no_bytes_and_the_rest_goes_on_as_fragments() {
        let mut fragments = Fragments::default();
        let mut out = Events::new();
        let value = r#"{"a": 1} tail"#;
        assert_eq!(fragments.send(value, None, true, 0, &mut out), Some(8));
        assert!(fragments.refused());
        fragments.send_rest(value, None, 0, &mut out);
        assert_eq!(
            said(&out.drain()),
            [
                "fragment {\"a\": 1}",
                "malformed  (InvalidArguments)",
                "fragment  tail"
            ]
        );
        // More bytes after the break: fragments as written, the break not said again, nothing
        // sent twice, and a broken value is never whole.
        let value = r#"{"a": 1} tail more"#;
        assert_eq!(fragments.send(value, None, true, 0, &mut out), Some(8));
        fragments.send_rest(value, None, 0, &mut out);
        assert_eq!(said(&out.drain()), ["fragment  more"]);
        assert!(!fragments.whole());
        fragments.send_held(value, None, 0, &mut out);
        assert!(out.drain().is_empty(), "a broken value holds nothing");
    }

    #[test]
    fn what_is_held_goes_as_the_prefix_it_is_when_no_more_bytes_can_come() {
        let mut fragments = Fragments::default();
        let mut out = Events::new();
        let value = r#"{"a": tr"#;
        assert_eq!(fragments.send(value, None, true, 0, &mut out), Some(6));
        out.drain();
        fragments.send_held(value, None, 0, &mut out);
        assert_eq!(said(&out.drain()), ["fragment tr"]);
        fragments.send_held(value, None, 0, &mut out);
        assert!(out.drain().is_empty(), "sent once");
    }

    #[test]
    fn a_raw_control_character_inside_a_string_is_sent_as_its_escape() {
        let mut fragments = Fragments::default();
        let mut out = Events::new();
        let value = "{\"a\": \"x\ny\"}";
        assert_eq!(
            fragments.send(value, None, false, 0, &mut out),
            Some(value.len())
        );
        assert_eq!(said(&out.drain()), ["fragment {\"a\": \"x\\ny\"}"]);
        assert!(fragments.whole() && !fragments.refused());
    }
}
