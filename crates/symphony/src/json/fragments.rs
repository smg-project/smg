//! The fragments of an arguments value: which of its bytes are sent, which are held, and where the
//! value stopped being JSON.

use std::borrow::Cow;

use crate::{
    event::{Event, Events, MalformedReason, Text},
    json::prefix::Prefix,
};

/// The value's bytes that came with the delta being read: a fragment within them borrows the delta;
/// one that reaches back into an earlier delta's bytes, or that a reader holds past it, is copied.
#[derive(Clone, Copy, Debug)]
pub(super) struct Arrived<'d> {
    pub(super) at: usize,
    pub(super) text: &'d str,
}

impl<'d> Arrived<'d> {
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

    pub(super) fn escaped(prefix: &Prefix, from: usize, bytes: &Cow<'d, str>) -> Cow<'d, str> {
        match bytes {
            Cow::Borrowed(text) => prefix.escaped(from, text),
            Cow::Owned(text) => Cow::Owned(prefix.escaped(from, text).into_owned()),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Fragments {
    emitted: usize,
    judged: usize,
    prefix: Prefix,
    invalid_from: Option<usize>,
}

impl Fragments {
    pub(super) fn refused(&self) -> bool {
        self.invalid_from.is_some()
    }

    pub(super) fn whole(&self) -> bool {
        self.prefix.whole()
    }

    /// Returns where the sent bytes end, held ones excluded, `None` when all were accounted for;
    /// while `open`, bytes the judge may go back to are held, since a fragment cannot be taken
    /// back.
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
