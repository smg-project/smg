//! Typed events; every byte of model output appears in exactly one event, and an event's text
//! borrows the delta (`'d`) unless the engine held or merged it.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

/// A run of text and, when the parser saw token ids, the number of engine tokens it came from.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Text<'d> {
    pub text: Cow<'d, str>,
    /// How many engine tokens produced it. `None` when the parser was not given token ids, as
    /// through the compatibility bridge over the old crates.
    pub tokens: Option<u32>,
}

impl<'d> Text<'d> {
    pub fn new(text: impl Into<Cow<'d, str>>, tokens: u32) -> Self {
        Self {
            text: text.into(),
            tokens: Some(tokens),
        }
    }

    pub fn uncounted(text: impl Into<Cow<'d, str>>) -> Self {
        Self {
            text: text.into(),
            tokens: None,
        }
    }

    /// Returns this run with its text copied into an owned string, so it outlives the parsed delta.
    pub fn into_owned(self) -> Text<'static> {
        Text {
            text: Cow::Owned(self.text.into_owned()),
            tokens: self.tokens,
        }
    }

    fn is_nothing(&self) -> bool {
        self.text.is_empty() && self.tokens.unwrap_or(0) == 0
    }

    fn append(&mut self, other: &Text<'_>) {
        self.text.to_mut().push_str(&other.text);
        self.tokens = match (self.tokens, other.tokens) {
            (Some(a), Some(b)) => Some(a + b),
            _ => None,
        };
    }
}

pub(crate) fn runs(text: &str) -> impl Iterator<Item = (&str, bool)> {
    runs_at(text).map(move |(range, space)| (&text[range], space))
}

pub(crate) fn runs_at(text: &str) -> impl Iterator<Item = (std::ops::Range<usize>, bool)> + '_ {
    let mut at = 0;
    std::iter::from_fn(move || {
        let rest = &text[at..];
        let space = rest.chars().next()?.is_whitespace();
        let length = rest
            .char_indices()
            .find(|(_, c)| c.is_whitespace() != space)
            .map_or(rest.len(), |(end, _)| end);
        let start = at;
        at += length;
        Some((start..at, space))
    })
}

pub(crate) fn drop_carried(carried: String, out: &mut Events) {
    if carried.is_empty() {
        return;
    }
    out.push(Event::Dropped {
        text: Text::uncounted(carried),
        why: DropReason::Wrapper,
    });
}

/// The reader must clear `released` where its syntax reads its structure again; before any release,
/// carried whitespace is dropped as `Dropped { Wrapper }`, after one it leaves with the piece.
pub(crate) fn release_between<'d>(
    carried: &mut String,
    released: &mut bool,
    text: Cow<'d, str>,
    why: MalformedReason,
    out: &mut Events<'d>,
) {
    if !*released {
        drop_carried(std::mem::take(carried), out);
    }
    let text = if carried.is_empty() {
        text
    } else {
        carried.push_str(&text);
        Cow::Owned(std::mem::take(carried))
    };
    if text.is_empty() {
        return;
    }
    out.push(Event::Malformed {
        text: Text::uncounted(text),
        why,
    });
    *released = true;
}

/// Why text was dropped rather than shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DropReason {
    ControlToken,
    Wrapper,
    Whitespace,
    LaterCall,
    ForbiddenCall,
    /// The bytes never reach a client as content; a `Malformed` event of no bytes stands right
    /// before them, or for a cut call right after them and before its `ToolCallEnd`.
    MalformedCall,
}

macro_rules! malformed_reasons {
    ($($(#[$doc:meta])* $name:ident => $sentence:literal,)*) => {
        /// Why a region could not be parsed.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        #[non_exhaustive]
        pub enum MalformedReason {
            $($(#[$doc])* $name,)*
        }

        impl MalformedReason {
            /// Every reason, in the enum's order, for a reader that labels or counts the reasons
            /// (the enum is non-exhaustive outside the crate).
            pub const ALL: &'static [Self] = &[$(Self::$name,)*];

            pub fn sentence(self) -> &'static str {
                match self {
                    $(Self::$name => $sentence,)*
                }
            }
        }
    };
}

malformed_reasons! {
    UnterminatedRegion => "the stream ended inside a region that never closed",
    InvalidArguments => "arguments that did not parse under the call's syntax",
    /// The engine's own event, for every syntax: no bytes, right before the call's start; the call
    /// goes out as the syntax read it, and a request that declares no tools is not asked.
    UnknownTool => "a call to a function the request did not declare",
    TextBetweenTags => "text between a call's tags",
    TagOutOfPlace => "a tag where the call's syntax has none",
    TagCutShort => "a tag that another tag or the call's end cut short",
    TagTail => "text after a tag's name",
    EmptyName => "a tag without a name",
    CallWithoutName => "a call without a name",
    CallWithoutFunctionTag => "a tool call without a function tag",
    SecondFunctionTag => "a second function tag inside a call",
    ClosedBeforeTheName => "a call that closed before its name closed",
    TextWhereTheNameShouldBe => "text where the call's name should be",
    TextBetweenCalls => "text between calls",
    TextWhereAnArgumentShouldBegin => "text where an argument should begin",
    TextInPlaceOfTheList => "text where the list of calls should be",
    TextAfterTheArguments => "text after a call's arguments",
    TextAfterTheList => "text after the list's end",
    NameWithoutArguments => "a call that names a tool and writes no arguments",
    NameWithoutACall => "a name without a call",
    KeyWrittenTwice => "a parameter whose key the call already wrote",
    KeyWithoutAValue => "a key without a value",
    KeyCutShort => "a key the call's end cut short",
    ValueCutShort => "a value the call's end cut short",
    EmptyKey => "a key with no text",
    BlockWithoutACompleteCall => "a tool-call block that closed without a complete call",
    NoForcedFunction => "arguments with no forced function to name them",
    MarkerOutOfPlace => "a marker of the table where no row leads, kept as text",
    OpenAtTheStop => "a call, or a string value in it, left open at the stream's stop",
    OpenAtTheMarker => "a string value left open at the call's closing marker",
    OpenAtASiblingsTag => "a string value left open at the tag of a parameter declared beside it",
    /// A closing tag of the XML syntax that names nothing open, where the syntax has the next
    /// member's tag, the next call or a close: between a call's members, or between a block's calls
    /// with no text before it since the last call. The tag is ignored: it carries no member, the
    /// call is as whole after it as before, and what follows is read where it stands. The event
    /// carries no bytes and stands before the tag's own, which leave as `Dropped { MalformedCall
    /// }`, never content. Only the XML syntax gives the reason: the other tag syntaxes count a
    /// closing tag between a call's members as a tag out of its place ([`Self::TagOutOfPlace`]).
    StrayClosingTag => "a closing tag that names nothing open",
    /// An element of the XML syntax that the close of an element around it (its closing tag) or
    /// of the call (its closing marker, the block's close or the next invoke's opening) found
    /// open: the model left the element's own close out, and the syntax closes it there with what
    /// it holds (its text as its value, nothing as the empty value of its declared type, its
    /// members as they stand), and the elements between it and the one the tag names after it.
    /// The call's close counts only an element that holds text or nothing yet: a container it
    /// finds open closes with its members as every end of a call closes one, uncounted. Inside a
    /// key written again ([`Self::KeyWrittenTwice`]) only an element outside the repeated one
    /// counts. Nothing is refused and the call stays whole. The event carries no bytes and stands
    /// before the first fragment that closes an element. A streamed string the call's marker
    /// found open says [`Self::OpenAtTheMarker`] instead.
    OpenAtTheParentsClose => "an element left open at the close of its parent or of the call",
    /// A closing tag behind the template's separator that names nothing open, inside an
    /// element of the XML syntax that holds text, or nothing yet: the syntax reads it as that
    /// element's own close under another name, and closes the element with the text before
    /// it. The event carries no bytes and stands before the fragment that closes the element.
    /// This is a reading of what the model meant, where [`Self::StrayClosingTag`] ignores a
    /// tag that changes nothing: had the model meant the tag as the value's text, the value
    /// ends early here, and what follows it is read as the syntax reads it there (text between
    /// elements is refused; closing tags are ignored). The reason is its own so that the rate
    /// of the reading can be counted.
    MisnamedClosingTag => "a value closed by a closing tag of another name",
}

impl std::fmt::Display for MalformedReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.sentence())
    }
}

/// Only a call the end of the output found open ends as `Stop` or `Cut`, so at most the output's
/// last call does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallEnd {
    #[default]
    Closed,
    Stop,
    /// Nothing is closed for the client; a `Malformed` event before the end says the arguments are
    /// no whole value, except forced number arguments, which may be a prefix (`12` of `123`).
    Cut,
}

impl CallEnd {
    pub fn is_closed(self) -> bool {
        matches!(self, Self::Closed)
    }

    #[expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "serde's `skip_serializing_if` passes the field by reference"
    )]
    fn is_unwritten(&self) -> bool {
        self.is_closed()
    }
}

/// The finish reason the parser reports after refining the engine's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Abort,
    Other(String),
}

/// One parsed unit of model output, in wire order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event<'d> {
    Content(Text<'d>),
    ReasoningStart,
    Reasoning(Text<'d>),
    ReasoningEnd,
    /// A tool call began; the id is assigned by the parser so the caller never mints one.
    ToolCallStart {
        index: u32,
        id: String,
        name: String,
        source: Text<'d>,
    },
    /// Concatenated fragments for one index are a prefix of strict JSON until a `Malformed {
    /// InvalidArguments }` event of no bytes; from there they are the model's bytes as written.
    ToolCallArguments {
        index: u32,
        json: Cow<'d, str>,
        source: Text<'d>,
    },
    ToolCallEnd {
        index: u32,
        source: Text<'d>,
        /// How the call ended. Not written for a call the model closed, and read as closed when
        /// absent, so an event recorded before the field reads and writes as it did.
        #[serde(default, skip_serializing_if = "CallEnd::is_unwritten")]
        ended: CallEnd,
    },
    Dropped {
        text: Text<'d>,
        why: DropReason,
    },
    Malformed {
        text: Text<'d>,
        why: MalformedReason,
    },
    Finish {
        reason: FinishReason,
        tool_calls: u32,
        reasoning_tokens: u32,
    },
}

impl Event<'_> {
    /// Returns this event with its text owned, for a caller that keeps events past the step that
    /// produced them.
    pub fn into_owned(self) -> Event<'static> {
        match self {
            Event::Content(text) => Event::Content(text.into_owned()),
            Event::ReasoningStart => Event::ReasoningStart,
            Event::Reasoning(text) => Event::Reasoning(text.into_owned()),
            Event::ReasoningEnd => Event::ReasoningEnd,
            Event::ToolCallStart {
                index,
                id,
                name,
                source,
            } => Event::ToolCallStart {
                index,
                id,
                name,
                source: source.into_owned(),
            },
            Event::ToolCallArguments {
                index,
                json,
                source,
            } => Event::ToolCallArguments {
                index,
                json: Cow::Owned(json.into_owned()),
                source: source.into_owned(),
            },
            Event::ToolCallEnd {
                index,
                source,
                ended,
            } => Event::ToolCallEnd {
                index,
                source: source.into_owned(),
                ended,
            },
            Event::Dropped { text, why } => Event::Dropped {
                text: text.into_owned(),
                why,
            },
            Event::Malformed { text, why } => Event::Malformed {
                text: text.into_owned(),
                why,
            },
            Event::Finish {
                reason,
                tool_calls,
                reasoning_tokens,
            } => Event::Finish {
                reason,
                tool_calls,
                reasoning_tokens,
            },
        }
    }
}

/// Merges adjacent `Content` or `Reasoning` events; merging only touches events the caller has not
/// taken yet, so the next push after `recycle` starts a new event.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Events<'d> {
    items: Vec<Event<'d>>,
}

impl<'d> Events<'d> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            items: Vec::with_capacity(capacity),
        }
    }

    /// Appends an event; `Content` or `Reasoning` merges into a previous event of its kind, and one
    /// with no text and no tokens is skipped.
    pub fn push(&mut self, event: Event<'d>) {
        match (&event, self.items.last_mut()) {
            (Event::Content(t), _) | (Event::Reasoning(t), _) if t.is_nothing() => {}
            (Event::Content(t), Some(Event::Content(prev))) => prev.append(t),
            (Event::Reasoning(t), Some(Event::Reasoning(prev))) => prev.append(t),
            _ => self.items.push(event),
        };
    }

    pub fn push_content(&mut self, text: Text<'d>) {
        self.push(Event::Content(text));
    }

    pub fn push_reasoning(&mut self, text: Text<'d>) {
        self.push(Event::Reasoning(text));
    }

    pub(crate) fn pop(&mut self) -> Option<Event<'d>> {
        self.items.pop()
    }

    pub fn as_slice(&self) -> &[Event<'d>] {
        &self.items
    }

    pub fn as_mut_slice(&mut self) -> &mut [Event<'d>] {
        &mut self.items
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Event<'d>> {
        self.items.iter()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.items.capacity()
    }

    /// For a complete, well-formed parse this equals the model's output byte for byte.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for event in &self.items {
            match event {
                Event::Content(t) | Event::Reasoning(t) => out.push_str(&t.text),
                Event::Dropped { text, .. }
                | Event::Malformed { text, .. }
                | Event::ToolCallStart { source: text, .. }
                | Event::ToolCallArguments { source: text, .. }
                | Event::ToolCallEnd { source: text, .. } => out.push_str(&text.text),
                Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => {}
            };
        }
        out
    }

    /// Take every event recorded so far, leaving the list empty.
    pub fn drain(&mut self) -> Vec<Event<'d>> {
        std::mem::take(&mut self.items)
    }

    /// The events so far, moved out one by one; the list is left empty with its room kept.
    pub fn consume(&mut self) -> std::vec::Drain<'_, Event<'d>> {
        self.items.drain(..)
    }

    /// An empty vector collected into the next lifetime's keeps its buffer, since the standard
    /// library collects a vector into one of the same layout in place.
    pub fn recycle<'e>(mut self) -> Events<'e> {
        self.items.clear();
        Events {
            items: self.items.into_iter().map(Event::into_owned).collect(),
        }
    }

    /// Returns these events with their text owned, so they outlive the parsed delta.
    pub fn into_owned(self) -> Events<'static> {
        Events {
            items: self.items.into_iter().map(Event::into_owned).collect(),
        }
    }
}

impl<'d> IntoIterator for Events<'d> {
    type Item = Event<'d>;
    type IntoIter = std::vec::IntoIter<Event<'d>>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}

impl<'a, 'd> IntoIterator for &'a Events<'d> {
    type Item = &'a Event<'d>;
    type IntoIter = std::slice::Iter<'a, Event<'d>>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

/// The engine tokens the reasoning text among `events` cost.
pub fn reasoning_text_tokens(events: &[Event]) -> u32 {
    events
        .iter()
        .map(|event| match event {
            Event::Reasoning(text) => text.tokens.unwrap_or(0),
            _ => 0,
        })
        .sum()
}

/// Turns every call after the first into `Dropped { LaterCall }` text and caps the finish's call
/// count at one, for a request that allows a single call.
pub fn first_call_only(events: &mut [Event]) {
    drop_calls_from(events, 1, DropReason::LaterCall);
}

/// Turns every call into `Dropped { ForbiddenCall }` text and a `tool_calls` finish into `stop`,
/// for a request that forbids calls (`tool_choice: none`).
pub fn forbidden_calls(events: &mut [Event]) {
    drop_calls_from(events, 0, DropReason::ForbiddenCall);
}

fn drop_calls_from(events: &mut [Event], kept: u32, why: DropReason) {
    // A call that began before `events` goes on in them: its next event is then no start.
    let mut inside = events
        .iter()
        .find_map(|event| match event {
            Event::ToolCallStart { .. } => Some(false),
            Event::ToolCallArguments { index, .. } | Event::ToolCallEnd { index, .. } => {
                Some(*index >= kept)
            }
            _ => None,
        })
        .unwrap_or(false);
    for event in events {
        match event {
            Event::ToolCallStart { index, source, .. }
            | Event::ToolCallArguments { index, source, .. }
                if *index >= kept =>
            {
                inside = true;
                *event = Event::Dropped {
                    text: std::mem::take(source),
                    why,
                };
            }
            Event::ToolCallEnd { index, source, .. } if *index >= kept => {
                inside = false;
                *event = Event::Dropped {
                    text: std::mem::take(source),
                    why,
                };
            }
            Event::ToolCallStart { .. }
            | Event::ToolCallArguments { .. }
            | Event::ToolCallEnd { .. } => inside = false,
            Event::Malformed { text, .. } if inside => {
                *event = Event::Dropped {
                    text: std::mem::take(text),
                    why,
                };
            }
            Event::Finish {
                tool_calls, reason, ..
            } => {
                *tool_calls = (*tool_calls).min(kept);
                if *tool_calls == 0 && *reason == FinishReason::ToolCalls {
                    *reason = FinishReason::Stop;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_between_drops_the_carried_whitespace_before_the_first_piece_and_keeps_it_after() {
        let mut out = Events::new();
        let (mut carried, mut released) = (String::from("\n"), false);
        let why = MalformedReason::TextBetweenTags;
        release_between(&mut carried, &mut released, "please".into(), why, &mut out);
        carried.push(' ');
        release_between(&mut carried, &mut released, "note".into(), why, &mut out);
        release_between(&mut carried, &mut released, "".into(), why, &mut out);
        carried.push(' ');
        release_between(&mut carried, &mut released, "".into(), why, &mut out);
        let events = out.drain();
        assert!(matches!(
            &events[0],
            Event::Dropped { text, why: DropReason::Wrapper } if text.text == "\n"
        ));
        assert!(matches!(
            &events[1],
            Event::Malformed { text, why: MalformedReason::TextBetweenTags } if text.text == "please"
        ));
        assert!(matches!(&events[2], Event::Malformed { text, .. } if text.text == " note"));
        assert!(matches!(&events[3], Event::Malformed { text, .. } if text.text == " "));
        assert_eq!(events.len(), 4);
        assert!(released);
        assert!(carried.is_empty());
        let mut out = Events::new();
        let (mut carried, mut released) = (String::new(), false);
        release_between(
            &mut carried,
            &mut released,
            Cow::Borrowed("word"),
            why,
            &mut out,
        );
        let events = out.drain();
        assert_eq!(events.len(), 1);
        assert!(matches!(
            &events[0],
            Event::Malformed { text, .. } if matches!(text.text, Cow::Borrowed("word"))
        ));
    }

    #[test]
    fn every_reason_is_in_all_once_with_its_own_sentence_and_name() {
        let mut seen = std::collections::HashSet::new();
        let mut sentences = std::collections::HashSet::new();
        for why in MalformedReason::ALL.iter().copied() {
            assert!(seen.insert(why), "{why:?} is listed twice");
            assert!(!why.sentence().is_empty(), "{why:?}");
            assert!(
                sentences.insert(why.sentence()),
                "{why:?} shares its sentence with another reason"
            );
            let name = serde_json::to_value(why).expect("a reason serializes");
            let back: MalformedReason =
                serde_json::from_value(name.clone()).expect("the name reads back");
            assert_eq!(back, why, "{name}");
        }
        assert_eq!(seen.len(), MalformedReason::ALL.len());
    }

    #[test]
    fn a_closed_end_serializes_as_before_and_the_other_two_say_their_word() {
        let end = |ended| Event::ToolCallEnd {
            index: 0,
            source: Text::uncounted("</c>"),
            ended,
        };
        let closed = serde_json::to_value(end(CallEnd::Closed)).expect("an event serializes");
        assert_eq!(
            closed,
            serde_json::json!({
                "kind": "tool_call_end", "index": 0, "source": {"text": "</c>", "tokens": null}
            })
        );
        let read: Event = serde_json::from_value(closed).expect("the event reads back");
        assert_eq!(read, end(CallEnd::Closed));
        assert!(CallEnd::default().is_closed());
        for (ended, word) in [(CallEnd::Stop, "stop"), (CallEnd::Cut, "cut")] {
            assert!(!ended.is_closed());
            let written = serde_json::to_value(end(ended)).expect("an event serializes");
            assert_eq!(written["ended"], word);
            let read: Event = serde_json::from_value(written).expect("the event reads back");
            assert_eq!(read, end(ended));
        }
    }

    #[test]
    fn an_end_keeps_how_the_call_ended_when_it_is_owned() {
        let end = Event::ToolCallEnd {
            index: 0,
            source: Text::uncounted("x"),
            ended: CallEnd::Cut,
        };
        assert!(matches!(
            end.clone().into_owned(),
            Event::ToolCallEnd {
                ended: CallEnd::Cut,
                ..
            }
        ));
        let mut events = [end];
        forbidden_calls(&mut events);
        assert!(matches!(
            &events[0],
            Event::Dropped {
                why: DropReason::ForbiddenCall,
                ..
            }
        ));
    }

    #[test]
    fn reasoning_text_tokens_sum_the_reasoning_texts_alone() {
        let events = vec![
            Event::Content(Text::new("a", 3)),
            Event::Reasoning(Text::new("b", 2)),
            Event::Reasoning(Text::uncounted("c")),
            Event::Reasoning(Text::new("d", 5)),
        ];
        assert_eq!(reasoning_text_tokens(&events), 7);
        assert_eq!(reasoning_text_tokens(&[]), 0);
    }

    fn call(index: u32) -> [Event<'static>; 3] {
        [
            Event::ToolCallStart {
                index,
                id: format!("call_{index}"),
                name: "f".to_string(),
                source: Text::uncounted("<"),
            },
            Event::ToolCallArguments {
                index,
                json: "{}".into(),
                source: Text::uncounted("{}"),
            },
            Event::ToolCallEnd {
                index,
                source: Text::uncounted(">"),
                ended: CallEnd::Closed,
            },
        ]
    }

    fn content_then_two_calls() -> Vec<Event<'static>> {
        let mut events = vec![Event::Content(Text::uncounted("x"))];
        events.extend(call(0));
        events.extend(call(1));
        events
    }

    #[test]
    fn text_inside_a_dropped_call_is_dropped_with_it() {
        fn dropped(events: &[Event]) -> Vec<String> {
            let text = |event: &Event| match event {
                Event::Dropped { text, .. } => Some(text.text.to_string()),
                _ => None,
            };
            events.iter().filter_map(text).collect()
        }
        let tail = |text: &'static str| Event::Malformed {
            text: Text::uncounted(text),
            why: MalformedReason::UnterminatedRegion,
        };
        let mut events: Vec<Event> = call(0).into();
        events.insert(2, tail("a"));
        events.push(tail("b"));
        forbidden_calls(&mut events);
        assert_eq!(dropped(&events), ["<", "{}", "a", ">"]);
        assert!(matches!(events.last(), Some(Event::Malformed { text, .. }) if text.text == "b"));

        let end = Event::ToolCallEnd {
            index: 1,
            source: Text::uncounted(">"),
            ended: CallEnd::Closed,
        };
        let mut events = vec![tail("a"), end, tail("b")];
        first_call_only(&mut events);
        assert_eq!(dropped(&events), ["a", ">"]);
        assert!(matches!(events.last(), Some(Event::Malformed { text, .. }) if text.text == "b"));

        let mut events: Vec<Event> = call(0).into();
        events.insert(2, tail("a"));
        first_call_only(&mut events);
        assert!(dropped(&events).is_empty(), "{events:?}");
        assert!(matches!(&events[2], Event::Malformed { text, .. } if text.text == "a"));
    }

    #[test]
    fn forbidden_calls_drops_every_call_and_the_finish_counts_none() {
        let mut events = content_then_two_calls();
        events.push(Event::Finish {
            reason: FinishReason::ToolCalls,
            tool_calls: 2,
            reasoning_tokens: 3,
        });

        forbidden_calls(&mut events);

        assert!(
            events.iter().all(|event| !matches!(
                event,
                Event::ToolCallStart { .. }
                    | Event::ToolCallArguments { .. }
                    | Event::ToolCallEnd { .. }
            )),
            "no call is left: {events:?}"
        );
        assert!(matches!(events.first(), Some(Event::Content(_))));
        let dropped: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::ForbiddenCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(
            dropped,
            ["<", "{}", ">", "<", "{}", ">"],
            "every call's bytes stay, in place, as dropped text"
        );
        assert_eq!(events.len(), 8);
        assert_eq!(
            events.last(),
            Some(&Event::Finish {
                reason: FinishReason::Stop,
                tool_calls: 0,
                reasoning_tokens: 3,
            }),
            "the finish counts no call and is the engine's stop again"
        );
        let mut events = vec![Event::Finish {
            reason: FinishReason::Length,
            tool_calls: 1,
            reasoning_tokens: 0,
        }];
        forbidden_calls(&mut events);
        assert!(matches!(
            events.last(),
            Some(Event::Finish {
                reason: FinishReason::Length,
                tool_calls: 0,
                ..
            })
        ));
    }

    #[test]
    fn first_call_only_keeps_the_first_call_and_caps_the_finish() {
        let mut events = content_then_two_calls();
        events.push(Event::Finish {
            reason: FinishReason::ToolCalls,
            tool_calls: 2,
            reasoning_tokens: 0,
        });

        first_call_only(&mut events);

        let indices: Vec<u32> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { index, .. }
                | Event::ToolCallArguments { index, .. }
                | Event::ToolCallEnd { index, .. } => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(indices, [0, 0, 0]);
        assert!(matches!(events.first(), Some(Event::Content(_))));
        let dropped: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::LaterCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(
            dropped,
            ["<", "{}", ">"],
            "the second call's bytes stay, in place"
        );
        assert_eq!(events.len(), 8);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn adjacent_content_merges_and_counts_tokens() {
        let mut events = Events::new();
        events.push_content(Text::new("Hel", 1));
        events.push_content(Text::new("lo", 2));
        assert_eq!(events.as_slice(), &[Event::Content(Text::new("Hello", 3))]);
    }

    #[test]
    fn adjacent_reasoning_merges_but_not_across_kinds() {
        let mut events = Events::new();
        events.push(Event::ReasoningStart);
        events.push_reasoning(Text::new("think", 1));
        events.push_reasoning(Text::new("ing", 1));
        events.push(Event::ReasoningEnd);
        events.push_content(Text::new("answer", 1));
        events.push_reasoning(Text::new("late", 1));
        assert_eq!(
            events.as_slice(),
            &[
                Event::ReasoningStart,
                Event::Reasoning(Text::new("thinking", 2)),
                Event::ReasoningEnd,
                Event::Content(Text::new("answer", 1)),
                Event::Reasoning(Text::new("late", 1)),
            ]
        );
    }

    #[test]
    fn drained_events_are_final_and_later_text_starts_a_new_event() {
        let mut events = Events::new();
        events.push_content(Text::new("Hel", 1));
        let taken = events.drain();
        assert_eq!(taken, vec![Event::Content(Text::new("Hel", 1))]);
        assert!(events.is_empty());
        events.push_content(Text::new("lo", 1));
        assert_eq!(events.as_slice(), &[Event::Content(Text::new("lo", 1))]);
    }

    #[test]
    fn empty_text_is_not_recorded_but_tokens_without_text_are() {
        let mut events = Events::new();
        events.push_content(Text::new("", 0));
        events.push_content(Text::uncounted(""));
        assert!(events.is_empty());
        events.push_content(Text::new("", 1));
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn a_merge_with_an_uncounted_run_loses_the_count() {
        let mut events = Events::new();
        events.push_content(Text::new("a", 1));
        events.push_content(Text::uncounted("b"));
        assert_eq!(events.as_slice(), &[Event::Content(Text::uncounted("ab"))]);
    }

    #[test]
    fn text_concatenates_shown_dropped_and_malformed_in_order() {
        let mut events = Events::new();
        events.push_content(Text::new("a", 1));
        events.push(Event::Dropped {
            text: Text::new("<m>", 1),
            why: DropReason::ControlToken,
        });
        events.push(Event::ToolCallStart {
            index: 0,
            id: "call_1".into(),
            name: "f".into(),
            source: Text::new("<tool_call>f", 3),
        });
        events.push(Event::ToolCallArguments {
            index: 0,
            json: "{\"a\":1".into(),
            source: Text::new("<arg a=1>", 4),
        });
        events.push(Event::Malformed {
            text: Text::new("{broken", 2),
            why: MalformedReason::InvalidArguments,
        });
        assert_eq!(events.text(), "a<m><tool_call>f<arg a=1>{broken");
    }

    #[test]
    fn events_serialize_with_a_kind_tag() {
        let event = Event::ToolCallArguments {
            index: 2,
            json: "{\"a\":".into(),
            source: Text::new("<a>", 1),
        };
        let json = serde_json::to_string(&event).expect("serializes");
        assert_eq!(
            json,
            r#"{"kind":"tool_call_arguments","index":2,"json":"{\"a\":","source":{"text":"<a>","tokens":1}}"#
        );
        let back: Event = serde_json::from_str(&json).expect("deserializes");
        assert_eq!(back, event);
        let finish = serde_json::to_string(&Event::Finish {
            reason: FinishReason::ToolCalls,
            tool_calls: 1,
            reasoning_tokens: 7,
        })
        .expect("serializes");
        assert_eq!(
            finish,
            r#"{"kind":"finish","reason":"tool_calls","tool_calls":1,"reasoning_tokens":7}"#
        );
        let other = serde_json::to_string(&FinishReason::Other("content_filter".into()))
            .expect("serializes");
        assert_eq!(other, r#"{"other":"content_filter"}"#);
        let malformed = serde_json::to_string(&Event::Malformed {
            text: Text::uncounted("<parameter"),
            why: MalformedReason::TextBetweenTags,
        })
        .expect("serializes");
        assert_eq!(
            malformed,
            r#"{"kind":"malformed","text":{"text":"<parameter","tokens":null},"why":"text_between_tags"}"#
        );
        let back: Event = serde_json::from_str(&malformed).expect("deserializes");
        assert!(matches!(
            back,
            Event::Malformed {
                why: MalformedReason::TextBetweenTags,
                ..
            }
        ));
        assert_eq!(
            MalformedReason::TextBetweenTags.to_string(),
            "text between a call's tags"
        );
        assert_eq!(
            MalformedReason::BlockWithoutACompleteCall.sentence(),
            "a tool-call block that closed without a complete call"
        );
    }

    #[test]
    fn runs_alternate_whitespace_and_the_rest_on_character_boundaries_and_join_back() {
        assert_eq!(runs("").count(), 0);
        assert_eq!(runs(" \n\t").collect::<Vec<_>>(), vec![(" \n\t", true)]);
        assert_eq!(runs("ab").collect::<Vec<_>>(), vec![("ab", false)]);
        assert_eq!(
            runs(" a  bc\n").collect::<Vec<_>>(),
            vec![
                (" ", true),
                ("a", false),
                ("  ", true),
                ("bc", false),
                ("\n", true)
            ]
        );
        // A no-break space and an ideographic space are whitespace; the letters around them are
        // two, three and four bytes long.
        assert_eq!(
            runs("\u{e9}\u{a0}\u{65e5}\u{672c}\u{3000}\u{1f327}").collect::<Vec<_>>(),
            vec![
                ("\u{e9}", false),
                ("\u{a0}", true),
                ("\u{65e5}\u{672c}", false),
                ("\u{3000}", true),
                ("\u{1f327}", false)
            ]
        );
        for text in ["", " ", "a", " a b ", "\u{e9}\u{a0}\u{65e5} \u{1f327}"] {
            assert_eq!(runs(text).map(|(run, _)| run).collect::<String>(), text);
        }
    }

    #[test]
    fn a_run_borrowed_from_the_delta_is_owned_once_merged_or_taken_past_the_step() {
        let delta = String::from("Hello, world");
        let mut events = Events::new();
        events.push_content(Text::new(&delta[..5], 1));
        assert!(matches!(
            events.as_slice(),
            [Event::Content(Text {
                text: Cow::Borrowed("Hello"),
                ..
            })]
        ));
        events.push_content(Text::new(&delta[5..], 2));
        let [Event::Content(merged)] = events.as_slice() else {
            panic!("one merged event, got {events:?}");
        };
        assert!(matches!(merged.text, Cow::Owned(_)), "a merge copies once");
        assert_eq!(*merged, Text::new("Hello, world", 3));
        let kept = events.drain().remove(0).into_owned();
        drop(delta);
        assert_eq!(kept, Event::Content(Text::new("Hello, world", 3)));
    }

    #[test]
    fn a_recycled_buffer_is_empty_and_keeps_its_allocation_for_the_next_step() {
        let mut spare: Events<'static> = Events::with_capacity(16);
        let buffer = spare.as_slice().as_ptr().cast::<u8>();
        for step in ["one", "two", "three"] {
            let delta = step.to_string();
            let mut events: Events<'_> = spare;
            events.push_content(Text::uncounted(delta.as_str()));
            events.push(Event::ReasoningStart);
            assert_eq!(events.len(), 2);
            spare = events.recycle();
            assert!(spare.is_empty());
            assert_eq!(spare.capacity(), 16, "the allocation outlives the step");
            assert!(
                std::ptr::eq(spare.as_slice().as_ptr().cast::<u8>(), buffer),
                "the same buffer"
            );
        }
    }
}
