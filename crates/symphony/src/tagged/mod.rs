//! Tool calls written as tagged parameters, whose arguments the parser builds as JSON, since the
//! model writes none.

pub(crate) mod assembler;
pub(crate) mod attributed;
pub(crate) mod keyed;
mod object;
pub(crate) mod value;
pub(crate) mod xml;

use std::borrow::Cow;

pub(crate) use assembler::Assembler;
pub use assembler::{Placement, Spelling};

use crate::{
    event::{CallEnd, DropReason, Event, Events, MalformedReason, Text},
    markers::{Piece, Scanner},
    Declared,
};

/// The model's own end of output left the call or a string open; the event carries no bytes and
/// stands before the fragment that closes it. A cut by token limit or abort never comes here.
pub(crate) fn open_at_the_stop(out: &mut Events) {
    left_open(MalformedReason::OpenAtTheStop, out);
}

pub(super) fn take_owned<'d>(
    text: &str,
    scratch: &mut Events<'static>,
    out: &mut Events<'d>,
    take: impl for<'t> FnOnce(&'t str, &mut Events<'t>),
) {
    let mut events: Events<'_> = std::mem::take(scratch);
    take(text, &mut events);
    for event in events.consume() {
        out.push(event.into_owned());
    }
    *scratch = events.recycle();
}

pub(super) trait TaggedAssembler {
    fn done(&self) -> bool;
    fn scanner(&mut self) -> &mut Scanner;
    fn scratch(&mut self) -> &mut Events<'static>;
    fn text<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>);
    fn tag(&mut self, tag: usize, declared: &Declared, out: &mut Events);

    fn feed<'d>(&mut self, bytes: &'d str, declared: &Declared, out: &mut Events<'d>) {
        if self.done() {
            return;
        }
        let scanned = self.scanner().feed(bytes);
        for piece in scanned.pieces_of_delta() {
            self.take(piece, declared, out);
        }
        self.scanner().reclaim(scanned);
    }

    fn take<'d>(&mut self, piece: Piece<'d>, declared: &Declared, out: &mut Events<'d>) {
        match piece {
            Piece::Text(Cow::Borrowed(text)) => self.text(text, declared, out),
            Piece::Text(Cow::Owned(text)) => {
                let mut scratch = std::mem::take(self.scratch());
                take_owned(&text, &mut scratch, out, |text, out| {
                    self.text(text, declared, out);
                });
                *self.scratch() = scratch;
            }
            Piece::Marker(tag) => self.tag(tag, declared, out),
        }
    }
}

/// A `Malformed` event of no bytes, mostly for a value the model left open: it stands before the
/// fragment that closes the value for it.
pub(crate) fn left_open(why: MalformedReason, out: &mut Events) {
    out.push(Event::Malformed {
        text: Text::uncounted(String::new()),
        why,
    });
}

/// Sent fragments stand, as a fragment passed on cannot be taken back, and nothing is made up for
/// what the model never finished; one `Malformed` event says the arguments are no whole value.
pub(crate) fn end_cut_call(index: u32, held: String, terminal: &str, out: &mut Events) {
    out.push(Event::Malformed {
        text: Text::uncounted(held),
        why: MalformedReason::UnterminatedRegion,
    });
    out.push(Event::ToolCallEnd {
        index,
        source: Text::uncounted(terminal.to_owned()),
        ended: CallEnd::Closed,
    });
}

/// The `Malformed` event of no bytes stands before the refused bytes so that a reader's offset
/// points at them, and the bytes leave as `Dropped { MalformedCall }`, never as content.
pub(crate) fn refuse(text: String, why: MalformedReason, out: &mut Events) {
    if text.is_empty() {
        return;
    }
    out.push(Event::Malformed {
        text: Text::uncounted(String::new()),
        why,
    });
    drop_refused(text, out);
}

pub(crate) fn drop_refused(text: String, out: &mut Events) {
    if text.is_empty() {
        return;
    }
    out.push(Event::Dropped {
        text: Text::uncounted(text),
        why: DropReason::MalformedCall,
    });
}

/// In a release build a position past the carried bytes reads as no text, not a panic, since a
/// reader never panics on bytes.
pub(super) fn held_text(carried: &str, start: usize, end: Option<usize>) -> &str {
    let end = end.unwrap_or(carried.len()).min(carried.len());
    debug_assert!(start <= end, "a value held past the carried bytes");
    carried.get(start..end).unwrap_or_default()
}

#[cfg(test)]
pub(crate) fn nothing_empty(events: &[Event]) {
    for (at, event) in events.iter().enumerate() {
        match event {
            Event::ToolCallArguments { json, .. } => assert!(!json.is_empty(), "{event:?}"),
            Event::Malformed { text, .. } if text.text.is_empty() => assert!(
                matches!(
                    events.get(at + 1),
                    Some(Event::Dropped { text, why: DropReason::MalformedCall })
                        if !text.text.is_empty()
                ),
                "{event:?}: an empty report with no refused bytes after it"
            ),
            Event::Malformed { text, .. } | Event::Dropped { text, .. } => {
                assert!(!text.text.is_empty(), "{event:?}");
            }
            _ => {}
        }
    }
}

#[cfg(test)]
pub(crate) fn dropped(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Dropped {
                text,
                why: DropReason::Wrapper,
            } => Some(text.text.to_string()),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn refused(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Dropped {
                text,
                why: DropReason::MalformedCall,
            } => Some(text.text.to_string()),
            _ => None,
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn shown(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Content(text) | Event::Malformed { text, .. } => Some(&*text.text),
            _ => None,
        })
        .collect()
}
