//! JSON calls, `[{"name": …, "arguments": {…}}, …]` or, by the [`Framing`], a lone object or
//! objects joined by `;` or whitespace; alone in the output, where other text is content, or
//! between markers, where it is malformed.

use crate::{
    event::{release_between, Event, Events, MalformedReason, Text},
    ids::CallIds,
    json,
};

/// What a JSON list writes between two calls; the grammar and the list tables' layouts share it.
pub(crate) const BETWEEN_CALLS: &str = ", ";

/// The events of a JSON list of calls, each call with its own index from `first` and its id from
/// the engine's [`CallIds`].
#[derive(Clone, Debug)]
pub struct Assembler {
    next_index: u32,
    ids: CallIds,
    stage: Stage,
    carried: String,
    objects: u32,
    lone_object: bool,
    listed: bool,
    framed: bool,
    forced: bool,
    prose_after: bool,
    /// If text between objects was released since the `[` or the last object, held wrapping is the
    /// model's and leaves with the next piece ([`release_between`]); else the template's.
    released: bool,
    opener: Option<&'static str>,
    separated: bool,
    value: Vec<std::ops::Range<usize>>,
    /// Whether `value` is recorded, as the JSON-answer option asks (`track_value`); off, a feed
    /// records nothing, so a request without the option pays nothing per piece.
    tracked: bool,
    at_name: bool,
}

/// What frames the calls: how the first byte that is not whitespace reads, and what text in place
/// of a list is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    Bare,
    Framed,
    FramedObjectOrList,
    ObjectOrList { opener: Option<&'static str> },
    Forced,
}

impl Framing {
    fn lone_object(self) -> bool {
        matches!(
            self,
            Self::ObjectOrList { .. } | Self::FramedObjectOrList | Self::Forced
        )
    }

    fn opener(self) -> Option<&'static str> {
        match self {
            Self::ObjectOrList { opener } => opener,
            Self::Bare | Self::Framed | Self::FramedObjectOrList | Self::Forced => None,
        }
    }
}

#[derive(Clone, Debug)]
enum Stage {
    Deciding,
    Opening { matched: usize },
    Content,
    Malformed,
    Between,
    Object(Box<json::Assembler>),
    After,
}

impl Assembler {
    /// An assembler at the output's start or after the list's opening marker; the first call takes
    /// index `first`, the ids count from `ids`, and `framing` says what frames the calls.
    pub fn new(first: u32, ids: CallIds, framing: Framing) -> Self {
        Self {
            next_index: first,
            ids,
            stage: Stage::Deciding,
            carried: String::new(),
            objects: 0,
            lone_object: framing.lone_object(),
            listed: false,
            framed: matches!(framing, Framing::Framed | Framing::FramedObjectOrList),
            forced: framing == Framing::Forced,
            prose_after: false,
            released: false,
            opener: framing.opener(),
            separated: false,
            value: Vec::new(),
            tracked: false,
            at_name: false,
        }
    }

    /// Append the next bytes and push the events they complete; every byte is taken.
    pub fn feed<'d>(&mut self, bytes: &'d str, out: &mut Events<'d>) {
        let mut rest = bytes;
        if !self.tracked {
            while !rest.is_empty() {
                rest = self.take(rest, out);
            }
            return;
        }
        self.value.clear();
        while !rest.is_empty() {
            let at = bytes.len() - rest.len();
            let from_object = matches!(self.stage, Stage::Object(_));
            let from_inside = from_object || matches!(self.stage, Stage::Between);
            rest = self.take(rest, out);
            let counted = match self.stage {
                Stage::Object(_) | Stage::Content => true,
                Stage::After => from_inside,
                Stage::Between => from_object,
                Stage::Deciding | Stage::Opening { .. } | Stage::Malformed => false,
            };
            if counted {
                let end = bytes.len() - rest.len();
                match self.value.last_mut() {
                    Some(run) if run.end == at => run.end = end,
                    _ => self.value.push(at..end),
                }
            }
        }
    }

    /// The region closed by a marker, for a table that puts the list between markers.
    pub fn close(mut self, out: &mut Events) {
        if !self.framed && matches!(self.stage, Stage::Deciding) {
            self.drop_carried(out);
        }
        self.finish(out);
    }

    /// The stream ended: an open object is finished as its JSON assembler finishes one, and what
    /// the list held comes back as content or as a `Malformed` event.
    pub fn finish(mut self, out: &mut Events) {
        match std::mem::replace(&mut self.stage, Stage::After) {
            Stage::Object(object) => {
                self.drop_carried(out);
                if self.forced {
                    object.finish_forced(out);
                } else {
                    object.finish(out);
                }
            }
            Stage::Deciding | Stage::Opening { .. } | Stage::Content => {
                if !self.carried.is_empty() {
                    out.push(Event::Content(Text::uncounted(std::mem::take(
                        &mut self.carried,
                    ))));
                }
            }
            Stage::After if self.separated => {
                out.push(Event::Malformed {
                    text: Text::uncounted(std::mem::take(&mut self.carried)),
                    why: MalformedReason::TextAfterTheArguments,
                });
            }
            Stage::After => self.drop_carried(out),
            Stage::Malformed => {}
            Stage::Between if self.forced && self.objects > 0 => {
                crate::tagged::refuse(
                    std::mem::take(&mut self.carried),
                    MalformedReason::UnterminatedRegion,
                    out,
                );
            }
            Stage::Between => {
                if !self.carried.is_empty() {
                    out.push(Event::Malformed {
                        text: Text::uncounted(std::mem::take(&mut self.carried)),
                        why: MalformedReason::UnterminatedRegion,
                    });
                }
            }
        }
    }

    fn take<'d>(&mut self, text: &'d str, out: &mut Events<'d>) -> &'d str {
        match &mut self.stage {
            Stage::Deciding => {
                let Some((at, first)) = text.char_indices().find(|(_, c)| !c.is_whitespace())
                else {
                    self.carried.push_str(text);
                    return "";
                };
                self.carried.push_str(&text[..at]);
                // The marker is read once, at the output's start: whatever the first byte is,
                // a later one is text.
                let opener = self.opener.take();
                if first == '[' {
                    // Held until the first object or the `]` says this is a list: prose after a
                    // `[` takes it back as content.
                    self.carried.push('[');
                    self.listed = true;
                    self.stage = Stage::Between;
                    &text[at + 1..]
                } else if first == '{' && self.lone_object {
                    self.open_object(out);
                    &text[at..]
                } else if opener.is_some_and(|opener| opener.starts_with(first)) {
                    self.opener = opener;
                    self.stage = Stage::Opening { matched: 0 };
                    &text[at..]
                } else {
                    self.not_a_list(&text[at..], out);
                    ""
                }
            }
            Stage::Opening { matched } => {
                let matched = *matched;
                let opener = self.opener.unwrap_or_default();
                let pending = &opener[matched..];
                let common = text
                    .bytes()
                    .zip(pending.bytes())
                    .take_while(|(byte, expected)| byte == expected)
                    .count();
                if common == pending.len() {
                    self.carried.push_str(&text[..common]);
                    self.drop_carried(out);
                    self.opener = None;
                    self.stage = Stage::Deciding;
                    &text[common..]
                } else if common == text.len() {
                    self.carried.push_str(text);
                    self.stage = Stage::Opening {
                        matched: matched + common,
                    };
                    ""
                } else {
                    self.opener = None;
                    self.not_a_list(text, out);
                    ""
                }
            }
            Stage::Content => {
                out.push(Event::Content(Text::uncounted(text)));
                ""
            }
            Stage::Malformed => {
                out.push(Event::Malformed {
                    text: Text::uncounted(text),
                    why: MalformedReason::TextInPlaceOfTheList,
                });
                ""
            }
            Stage::Between => {
                let Some((at, first)) = text
                    .char_indices()
                    .find(|(_, c)| !c.is_whitespace() && *c != ',')
                else {
                    self.carried.push_str(text);
                    return "";
                };
                self.carried.push_str(&text[..at]);
                match first {
                    '{' => {
                        self.open_object(out);
                        &text[at..]
                    }
                    ']' => {
                        self.carried.push(']');
                        self.drop_carried(out);
                        self.stage = Stage::After;
                        &text[at + 1..]
                    }
                    _ if self.objects == 0 => {
                        self.not_a_list(&text[at..], out);
                        ""
                    }
                    _ => {
                        let end = text[at..]
                            .char_indices()
                            .find(|(_, c)| c.is_whitespace() || matches!(c, ',' | '{' | ']'))
                            .map_or(text.len(), |(i, _)| at + i);
                        release_between(
                            &mut self.carried,
                            &mut self.released,
                            text[at..end].to_owned().into(),
                            MalformedReason::TextBetweenCalls,
                            out,
                        );
                        &text[end..]
                    }
                }
            }
            Stage::Object(object) => {
                let taken = object.feed(text, out);
                if object.done() {
                    // The index is spent only by an object that started a call.
                    if object.started() {
                        self.next_index += 1;
                    }
                    self.stage = if self.listed {
                        Stage::Between
                    } else {
                        Stage::After
                    };
                }
                &text[taken..]
            }
            Stage::After => {
                // Held whitespace is wrapping if nothing follows; after a lone object, it and one
                // `;` are wrapping before another object. Once text follows, every byte is prose.
                if !self.prose_after {
                    let Some((at, first)) = text.char_indices().find(|(_, c)| !c.is_whitespace())
                    else {
                        self.carried.push_str(text);
                        return "";
                    };
                    if self.lone_object && !self.listed {
                        if first == ';' && !self.separated {
                            self.separated = true;
                            self.carried.push_str(&text[..=at]);
                            return &text[at + 1..];
                        }
                        if first == '{' {
                            self.separated = false;
                            self.carried.push_str(&text[..at]);
                            self.open_object(out);
                            return &text[at..];
                        }
                    }
                    self.separated = false;
                    self.prose_after = true;
                }
                self.carried.push_str(text);
                out.push(Event::Malformed {
                    text: Text::uncounted(std::mem::take(&mut self.carried)),
                    why: if self.listed {
                        MalformedReason::TextAfterTheList
                    } else {
                        MalformedReason::TextAfterTheArguments
                    },
                });
                ""
            }
        }
    }

    fn open_object(&mut self, out: &mut Events) {
        self.drop_carried(out);
        self.released = false;
        let index = self.next_index;
        self.objects += 1;
        let mut object = json::Assembler::new(index, self.ids.id(index));
        object.start_at_name(self.at_name);
        self.stage = Stage::Object(Box::new(object));
    }

    fn not_a_list(&mut self, text: &str, out: &mut Events) {
        self.carried.push_str(text);
        let text = Text::uncounted(std::mem::take(&mut self.carried));
        if self.framed {
            self.stage = Stage::Malformed;
            out.push(Event::Malformed {
                text,
                why: MalformedReason::TextInPlaceOfTheList,
            });
        } else {
            self.stage = Stage::Content;
            out.push(Event::Content(text));
        }
    }

    fn drop_carried(&mut self, out: &mut Events) {
        crate::event::drop_carried(std::mem::take(&mut self.carried), out);
    }
}

impl crate::engine::CallAssembler for Assembler {
    fn feed<'d>(
        &mut self,
        text: &'d str,
        _declared: &crate::Declared,
        out: &mut Events<'d>,
    ) -> usize {
        self.feed(text, out);
        text.len()
    }

    fn start_at_name(&mut self) {
        self.at_name = true;
    }

    /// Without markers around the calls, a terminal leaves the state only before the first
    /// non-whitespace byte; after it every terminal is the calls' text or the prose's.
    fn closes(&mut self, _terminal: &str) -> bool {
        self.framed || matches!(self.stage, Stage::Deciding)
    }

    /// With no markers around the calls, a terminal the table ignores is text inside a call's
    /// object; between objects and around the list it is wrapping, which the engine drops.
    fn markers_are_text(&self) -> bool {
        !self.framed && matches!(self.stage, Stage::Object(_))
    }

    fn track_value(&mut self) {
        self.tracked = true;
    }

    fn quote_value(&self, taken: usize, piece: &str, quoted: &mut crate::engine::Quoted) {
        for run in &self.value {
            quoted.advance(&piece[run.start.min(taken)..run.end.min(taken)]);
        }
    }

    fn close(self: Box<Self>, _terminal: &str, out: &mut Events) -> bool {
        (*self).close(out);
        false
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        event::DropReason,
        testing::{bytes, indexed_calls as calls},
    };

    fn ids() -> CallIds {
        CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex")
    }

    const LIST: &str = concat!(
        "[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}, ",
        "{\"name\": \"get_stock_price\", \"arguments\": {}}]"
    );

    #[test]
    fn the_value_runs_are_recorded_under_the_json_answer_option_alone() {
        let mut out = Events::new();
        let mut untracked = Assembler::new(0, ids(), Framing::Bare);
        untracked.feed("The forecast ", &mut out);
        untracked.feed("stays mild", &mut out);
        assert!(untracked.value.is_empty());
        let mut tracked = Assembler::new(0, ids(), Framing::Bare);
        crate::engine::CallAssembler::track_value(&mut tracked);
        tracked.feed("The forecast ", &mut out);
        assert_eq!(tracked.value, vec![0..13]);
        tracked.feed("stays mild", &mut out);
        assert_eq!(tracked.value, vec![0..10]);
    }

    fn run(pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(0, ids(), Framing::Bare);
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, &mut out);
        }
        assembler.finish(&mut out);
        out.into_owned().drain()
    }

    #[test]
    fn an_object_without_arguments_is_a_call_with_an_empty_object_in_a_list_and_alone() {
        let list = "[{\"name\": \"f\"}, {\"name\": \"g\", \"arguments\": {}}]";
        let per_char: Vec<&str> = list
            .char_indices()
            .map(|(i, c)| &list[i..i + c.len_utf8()])
            .collect();
        for events in [run(&[list]), run(&per_char)] {
            assert_eq!(bytes(&events), list);
            assert_eq!(
                calls(&events),
                [
                    (0, "f".to_string(), "{}".to_string()),
                    (1, "g".to_string(), "{}".to_string()),
                ]
            );
        }
        let alone = "{\"name\": \"f\"}";
        let events = run_alone(&[alone]);
        assert_eq!(bytes(&events), alone);
        assert_eq!(calls(&events), [(0, "f".to_string(), "{}".to_string())]);
    }

    #[test]
    fn a_list_gives_each_object_as_a_call_with_the_brackets_and_commas_dropped() {
        let events = run(&[LIST]);
        assert_eq!(bytes(&events), LIST);
        assert_eq!(
            calls(&events),
            [
                (
                    0,
                    "get_weather".to_string(),
                    r#"{"city": "Paris"}"#.to_string()
                ),
                (1, "get_stock_price".to_string(), "{}".to_string()),
            ]
        );
        let dropped: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(dropped, ["[", ", ", "]"]);
    }

    #[test]
    fn prose_after_the_first_delta_is_borrowed_from_its_delta() {
        let mut assembler = Assembler::new(0, ids(), Framing::Bare);
        let mut out = Events::new();
        let second = "and more prose";
        assembler.feed("Hello, ", &mut out);
        out.consume().for_each(drop);
        assembler.feed(second, &mut out);
        let borrowed = out.as_slice().iter().any(|event| match event {
            Event::Content(text) => text.text.as_ptr() == second.as_ptr(),
            _ => false,
        });
        assert!(borrowed, "the content of a prose delta was copied");
    }

    #[test]
    fn prose_is_content_whole_and_a_cut_list_closes_nothing() {
        let events = run(&["  Hello, ", "[not a list]"]);
        let content: String = events
            .iter()
            .filter_map(|event| match event {
                Event::Content(text) => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(content, "  Hello, [not a list]");
        assert!(calls(&events).is_empty());

        let events = run(&["[{\"name\": \"get_weather\", \"argu"]);
        assert!(!events
            .iter()
            .any(|event| matches!(event, Event::ToolCallEnd { .. })));
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: MalformedReason::UnterminatedRegion,
                ..
            }
        )));
        assert_eq!(bytes(&events), "[{\"name\": \"get_weather\", \"argu");
    }

    #[test]
    fn an_object_that_names_no_call_spends_no_index_and_wrapping_after_the_list_is_dropped() {
        let output = "[{\"foo\": 1}, {\"name\": \"f\", \"arguments\": {}}]\n";
        let events = run(&[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(calls(&events), [(0, "f".to_string(), "{}".to_string())]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if text.text == "\n"
        )));
        let output =
            "[{\"name\": \"f\", \"arguments\": {}} junk {\"name\": \"g\", \"arguments\": {}}] tail";
        let events = run(&[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(calls(&events).len(), 2);
        let malformed: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(malformed, ["junk", " tail"]);
    }

    #[test]
    fn text_between_objects_keeps_the_models_whitespace_between_its_words() {
        let output =
            "[{\"name\": \"f\", \"arguments\": {}} some words here {\"name\": \"g\", \"arguments\": {}}]";
        let whole = whole_and_per_char(run, output);
        assert_eq!(calls(&whole).len(), 2);
        assert_eq!(
            malformed(&whole, MalformedReason::TextBetweenCalls),
            "some words here"
        );
        let words: Vec<&str> = whole
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(words, ["some", " words", " here"]);
        assert_eq!(dropped(&whole), ["[", " ", " ", "]"]);
        at_every_cut(run, output);
        let output = "[{\"name\": \"f\", \"arguments\": {}}, some, words, {\"name\": \"g\"}]";
        let whole = whole_and_per_char(run, output);
        assert_eq!(
            malformed(&whole, MalformedReason::TextBetweenCalls),
            "some, words"
        );
        assert_eq!(dropped(&whole), ["[", ", ", ", ", "]"]);
    }

    #[test]
    fn a_bracket_that_opens_no_list_of_calls_is_prose() {
        for output in [
            "[Note: draft] ok",
            "[1] First, then second.",
            "[docs](https://x) and more",
        ] {
            let events = run(&[output]);
            let content: String = events
                .iter()
                .filter_map(|event| match event {
                    Event::Content(text) => Some(&*text.text),
                    _ => None,
                })
                .collect();
            assert_eq!(content, output, "{output:?}");
            assert!(calls(&events).is_empty(), "{output:?}");
        }
    }

    fn run_alone(pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(0, ids(), Framing::ObjectOrList { opener: None });
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, &mut out);
        }
        assembler.finish(&mut out);
        out.into_owned().drain()
    }

    #[test]
    fn a_lone_object_is_one_call_and_what_follows_it_is_wrapping() {
        let output = "  {\"name\": \"f\", \"parameters\": {\"a\": 1}}\n";
        let events = run_alone(&[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [(0, "f".to_string(), r#"{"a": 1}"#.to_string())]
        );
        let dropped: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(dropped, ["  ", "\n"]);
        let output = "{\"name\": \"f\", \"arguments\": {}} tail";
        let events = run_alone(&[output]);
        assert_eq!(bytes(&events), output);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::TextAfterTheArguments }
                if text.text == " tail"
        )));
        assert_eq!(calls(&run_alone(&[LIST])).len(), 2);
        assert!(calls(&run_alone(&["Sure: {\"name\": \"f\"}"])).is_empty());
        let events = run_alone(&["{\"name\": \"f\", \"argu"]);
        assert!(!events
            .iter()
            .any(|event| matches!(event, Event::ToolCallEnd { .. })));
        assert_eq!(bytes(&events), "{\"name\": \"f\", \"argu");
        let events = run(&["{\"name\": \"f\", \"arguments\": {}}"]);
        assert!(calls(&events).is_empty());
        let whole = calls(&run_alone(&[output]));
        for cut in 1..output.len() {
            let events = run_alone(&[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            assert_eq!(calls(&events), whole, "cut at {cut}");
        }
    }

    fn malformed(events: &[Event], why: MalformedReason) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why: reason } if *reason == why => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn dropped(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped { text, .. } => Some(text.text.to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn prose_after_a_lone_object_keeps_its_whitespace_whole_and_in_pieces() {
        let output = "{\n \"a\": true\n} \nA baseball game can be described as exciting.";
        let prose = " \nA baseball game can be described as exciting.";
        let whole = run_alone(&[output]);
        assert_eq!(bytes(&whole), output);
        assert_eq!(
            malformed(&whole, MalformedReason::TextAfterTheArguments),
            prose
        );
        assert!(dropped(&whole).is_empty(), "{whole:?}");
        let pieces: Vec<String> = output.chars().map(String::from).collect();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let cut = run_alone(&refs);
        assert_eq!(bytes(&cut), output);
        assert_eq!(
            malformed(&cut, MalformedReason::TextAfterTheArguments),
            prose
        );
        assert!(dropped(&cut).is_empty(), "{cut:?}");
        let output = "{\"name\": \"f\", \"arguments\": {}}\n\nDone, see above.";
        for events in [
            run_alone(&[output]),
            run_alone(&[
                "{\"name\": \"f\", \"arguments\": {}}\n",
                "\nDone, see above.",
            ]),
        ] {
            assert_eq!(calls(&events).len(), 1);
            assert_eq!(
                malformed(&events, MalformedReason::TextAfterTheArguments),
                "\n\nDone, see above."
            );
            assert!(dropped(&events).is_empty(), "{events:?}");
        }
        let output = "[{\"name\": \"f\", \"arguments\": {}}] and so on";
        for events in [
            run(&[output]),
            run(&["[{\"name\": \"f\", \"arguments\": {}}]", " ", "and so on"]),
        ] {
            assert_eq!(
                malformed(&events, MalformedReason::TextAfterTheList),
                " and so on"
            );
            assert_eq!(dropped(&events), ["[", "]"]);
        }
        for events in [
            run_alone(&["{\"name\": \"f\", \"arguments\": {}} \n"]),
            run_alone(&["{\"name\": \"f\", \"arguments\": {}}", " ", "\n"]),
        ] {
            assert_eq!(dropped(&events), [" \n"]);
            assert!(malformed(&events, MalformedReason::TextAfterTheArguments).is_empty());
        }
    }

    fn run_opened(pieces: &[&str]) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(
            0,
            ids(),
            Framing::ObjectOrList {
                opener: Some("<|python_tag|>"),
            },
        );
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, &mut out);
        }
        assembler.finish(&mut out);
        out.into_owned().drain()
    }

    fn whole_and_per_char(
        run: fn(&[&str]) -> Vec<Event<'static>>,
        output: &str,
    ) -> Vec<Event<'static>> {
        let whole = run(&[output]);
        assert_eq!(bytes(&whole), output);
        let pieces: Vec<String> = output.chars().map(String::from).collect();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let cut = run(&refs);
        assert_eq!(bytes(&cut), output);
        assert_eq!(calls(&cut), calls(&whole), "{output:?}");
        assert_eq!(
            dropped(&cut).concat(),
            dropped(&whole).concat(),
            "{output:?}"
        );
        for why in [
            MalformedReason::TextAfterTheArguments,
            MalformedReason::TextAfterTheList,
            MalformedReason::TextBetweenCalls,
        ] {
            assert_eq!(malformed(&cut, why), malformed(&whole, why), "{output:?}");
        }
        whole
    }

    #[test]
    fn a_semicolon_after_a_lone_object_separates_the_next_call() {
        let (a, b, c) = (
            "{\"name\": \"a\", \"parameters\": {\"n\": 1}}",
            "{\"name\": \"b\", \"parameters\": {\"n\": 2}}",
            "{\"name\": \"c\"}",
        );
        let expected = [
            (0, "a".to_string(), r#"{"n": 1}"#.to_string()),
            (1, "b".to_string(), r#"{"n": 2}"#.to_string()),
            (2, "c".to_string(), "{}".to_string()),
        ];
        for separator in ["; ", ";", " ;\n "] {
            let output = format!("{a}{separator}{b}{separator}{c}");
            let events = whole_and_per_char(run_alone, &output);
            assert_eq!(calls(&events), expected, "{separator:?}");
            assert_eq!(dropped(&events), [separator, separator], "{separator:?}");
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Event::Malformed { .. })),
                "{separator:?}: {events:?}"
            );
        }
        let events = whole_and_per_char(run_alone, &format!("{a}; {b}\n"));
        assert_eq!(calls(&events).len(), 2);
        assert_eq!(dropped(&events), ["; ", "\n"]);
        assert!(calls(&run(&[&format!("{a}; {b}")])).is_empty());
    }

    #[test]
    fn a_semicolon_that_no_object_follows_is_text_after_the_arguments() {
        let a = "{\"name\": \"a\", \"parameters\": {\"n\": 1}}";
        for tail in [
            ";",
            "; ",
            ";\n\n",
            "; and then some",
            "; [{\"name\": \"b\"}]",
            ";;",
        ] {
            let output = format!("{a}{tail}");
            let events = whole_and_per_char(run_alone, &output);
            assert_eq!(calls(&events).len(), 1, "{tail:?}");
            assert_eq!(
                malformed(&events, MalformedReason::TextAfterTheArguments),
                tail,
                "{tail:?}"
            );
            assert!(dropped(&events).is_empty(), "{tail:?}: {events:?}");
            let malformed_events = events
                .iter()
                .filter(|event| matches!(event, Event::Malformed { .. }))
                .count();
            assert_eq!(malformed_events, 1, "{tail:?}: {events:?}");
            assert!(
                !events.iter().any(|event| matches!(
                    event,
                    Event::Malformed { text, .. } | Event::Content(text) if text.text.is_empty()
                )),
                "{tail:?}: {events:?}"
            );
        }
        let events = whole_and_per_char(run_alone, &format!("[{a}]; {a}"));
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(
            malformed(&events, MalformedReason::TextAfterTheList),
            format!("; {a}")
        );
    }

    fn at_every_cut(run: fn(&[&str]) -> Vec<Event<'static>>, output: &str) {
        let whole = run(&[output]);
        for cut in 1..output.len() {
            if !output.is_char_boundary(cut) {
                continue;
            }
            let events = run(&[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            assert_eq!(calls(&events), calls(&whole), "cut at {cut}");
            assert_eq!(
                dropped(&events).concat(),
                dropped(&whole).concat(),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn objects_that_follow_a_lone_object_on_whitespace_alone_are_further_calls() {
        let objects = [
            "{\"name\": \"a\", \"parameters\": {\"n\": 1}}",
            "{\n    \"name\": \"b\",\n    \"parameters\": {\n        \"n\": 2\n    }\n}",
            "{\"name\": \"c\"}",
            "{\"name\": \"d\", \"arguments\": {\"n\": 4}}",
        ];
        let expected = [
            (0, "a".to_string(), r#"{"n": 1}"#.to_string()),
            (1, "b".to_string(), "{\n        \"n\": 2\n    }".to_string()),
            (2, "c".to_string(), "{}".to_string()),
            (3, "d".to_string(), r#"{"n": 4}"#.to_string()),
        ];
        for count in 2..=4 {
            for separator in ["\n\n", "\n", " ", "", "\n\n\n", " \n "] {
                let output = objects[..count].join(separator);
                let events = whole_and_per_char(run_alone, &output);
                assert_eq!(calls(&events), expected[..count], "{count} {separator:?}");
                let wrapping: Vec<&str> = if separator.is_empty() {
                    Vec::new()
                } else {
                    vec![separator; count - 1]
                };
                assert_eq!(dropped(&events), wrapping, "{count} {separator:?}");
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, Event::Malformed { .. })),
                    "{count} {separator:?}: {events:?}"
                );
                at_every_cut(run_alone, &output);
            }
        }
        let [a, b, c, _] = objects;
        let events = whole_and_per_char(run_alone, &format!("{a}; {b}\n\n{c}\n"));
        assert_eq!(calls(&events), expected[..3]);
        assert_eq!(dropped(&events), ["; ", "\n\n", "\n"]);
        let events = whole_and_per_char(run_alone, &format!("{a}\n\n{b}\n\nDone."));
        assert_eq!(calls(&events), expected[..2]);
        assert_eq!(
            malformed(&events, MalformedReason::TextAfterTheArguments),
            "\n\nDone."
        );
        assert_eq!(dropped(&events), ["\n\n"]);
        at_every_cut(run_alone, &format!("{a}\n\n{b}\n\nDone."));
        let events = whole_and_per_char(run_opened, &format!("<|python_tag|>{a}\n\n{b}"));
        assert_eq!(calls(&events), expected[..2]);
        assert_eq!(dropped(&events), ["<|python_tag|>", "\n\n"]);
        let events = whole_and_per_char(run_alone, &format!("[{a}]\n\n{b}"));
        assert_eq!(calls(&events), expected[..1]);
        assert_eq!(
            malformed(&events, MalformedReason::TextAfterTheList),
            format!("\n\n{b}")
        );
        assert!(calls(&run(&[&format!("{a}\n\n{b}")])).is_empty());
    }

    #[test]
    fn the_call_marker_at_the_start_is_wrapping_and_elsewhere_or_cut_short_it_is_text() {
        let a = "{\"name\": \"a\", \"parameters\": {\"n\": 1}}";
        let one = [(0, "a".to_string(), r#"{"n": 1}"#.to_string())];
        for (output, wrapping) in [
            (format!("<|python_tag|>{a}"), vec!["<|python_tag|>"]),
            (
                format!("  <|python_tag|>\n{a}"),
                vec!["  <|python_tag|>", "\n"],
            ),
            (
                format!("<|python_tag|>[{a}]"),
                vec!["<|python_tag|>", "[", "]"],
            ),
        ] {
            let events = whole_and_per_char(run_opened, &output);
            assert_eq!(calls(&events), one, "{output:?}");
            assert_eq!(dropped(&events), wrapping, "{output:?}");
        }
        let events = whole_and_per_char(run_opened, &format!("<|python_tag|>{a}; {a}"));
        assert_eq!(calls(&events).len(), 2);
        assert_eq!(dropped(&events), ["<|python_tag|>", "; "]);
        assert_eq!(calls(&whole_and_per_char(run_opened, a)), one);
        let events = whole_and_per_char(run_opened, "<|python_tag|>no call");
        assert!(calls(&events).is_empty());
        assert_eq!(dropped(&events), ["<|python_tag|>"]);
        assert_eq!(
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Content(text) => Some(&*text.text),
                    _ => None,
                })
                .collect::<String>(),
            "no call"
        );
        for output in [
            format!("Sure: <|python_tag|>{a}"),
            "<|python_".to_string(),
            "<|python_tag|".to_string(),
            "<|pyxx".to_string(),
            "<".to_string(),
            " <x>".to_string(),
        ] {
            let events = whole_and_per_char(run_opened, &output);
            assert!(calls(&events).is_empty(), "{output:?}");
            assert!(dropped(&events).is_empty(), "{output:?}");
            assert!(
                events
                    .iter()
                    .all(|event| matches!(event, Event::Content(_))),
                "{output:?}: {events:?}"
            );
        }
        let events = whole_and_per_char(run_opened, &format!("{a}<|python_tag|>{a}"));
        assert_eq!(calls(&events), one);
        assert_eq!(
            malformed(&events, MalformedReason::TextAfterTheArguments),
            format!("<|python_tag|>{a}")
        );
        let events = whole_and_per_char(run_alone, &format!("<|python_tag|>{a}"));
        assert!(calls(&events).is_empty());
        assert!(events
            .iter()
            .all(|event| matches!(event, Event::Content(_))));
    }

    #[test]
    fn between_markers_text_in_place_of_the_list_is_malformed() {
        let alone = "{\"name\": \"f\", \"arguments\": {}}";
        for (framing, output, held) in [
            (Framing::Framed, "not a list", 0),
            (Framing::Framed, "  [Note: draft] ok", 0),
            (Framing::Framed, alone, 0),
            (Framing::Framed, LIST, 2),
            (Framing::FramedObjectOrList, "not a list", 0),
            (Framing::FramedObjectOrList, "  [Note: draft] ok", 0),
            (Framing::FramedObjectOrList, alone, 1),
            (Framing::FramedObjectOrList, LIST, 2),
        ] {
            let mut assembler = Assembler::new(0, ids(), framing);
            let mut out = Events::new();
            assembler.feed(output, &mut out);
            assembler.close(&mut out);
            let events = out.drain();
            assert_eq!(bytes(&events), output, "{framing:?} {output:?}");
            assert_eq!(calls(&events).len(), held, "{framing:?} {output:?}");
            let malformed = |event: &Event| matches!(event, Event::Malformed { .. });
            if held == 0 {
                assert!(
                    events.iter().all(malformed),
                    "{framing:?} {output:?}: {events:?}"
                );
            } else {
                assert!(
                    !events.iter().any(malformed),
                    "{framing:?} {output:?}: {events:?}"
                );
            }
        }
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let whole = calls(&run(&[LIST]));
        for cut in 1..LIST.len() {
            let events = run(&[&LIST[..cut], &LIST[cut..]]);
            assert_eq!(bytes(&events), LIST, "cut at {cut}");
            assert_eq!(calls(&events), whole, "cut at {cut}");
        }
    }

    #[test]
    fn a_list_starts_its_objects_at_the_name_under_an_engine_that_starts_calls_there() {
        use crate::engine::CallAssembler;
        let started = |at_name: bool| {
            let mut assembler = Assembler::new(0, ids(), Framing::Bare);
            if at_name {
                CallAssembler::start_at_name(&mut assembler);
            }
            let mut out = Events::new();
            let piece = "[{\"name\": \"get_weather\"";
            assembler.feed(piece, &mut out);
            out.as_slice().iter().any(
                |event| matches!(event, Event::ToolCallStart { name, .. } if name == "get_weather"),
            )
        };
        assert!(started(true), "the name is whole");
        assert!(
            !started(false),
            "by default the start waits for the arguments"
        );
    }
}
