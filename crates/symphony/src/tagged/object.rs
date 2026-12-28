use std::borrow::Cow;

use crate::{
    event::{Event, Events, MalformedReason, Text},
    tagged::{
        assembler::{escaped, push_escaped, push_quoted},
        value::NULL_WORDS,
    },
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Mode {
    /// A declared string, pushed piece by piece once its opening fragment is out.
    Streaming { opened: bool },
    /// Written at the close with [`json`](super::value::json).
    Whole,
    /// A string that may be null: held until its text rules the null words out.
    Undecided,
}

#[derive(Clone, Debug)]
pub(super) struct Object {
    pub(super) index: u32,
    /// An assembler that holds a value by its position in here writes or reports it before any
    /// other event takes the bytes: no position outlives the bytes it points into.
    pub(super) carried: String,
    written: u32,
}

impl Object {
    pub(super) fn new(index: u32) -> Self {
        Self {
            index,
            carried: String::new(),
            written: 0,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.written == 0
    }

    fn separator(&self) -> &'static str {
        if self.written == 0 {
            "{"
        } else {
            ", "
        }
    }

    pub(super) fn push_fragment<'d>(
        &self,
        json: impl Into<Cow<'d, str>>,
        source: Text<'d>,
        out: &mut Events<'d>,
    ) {
        out.push(Event::ToolCallArguments {
            index: self.index,
            json: json.into(),
            source,
        });
    }

    pub(super) fn close<'d>(&mut self, source: Text<'d>, out: &mut Events<'d>) {
        let json = if self.written == 0 { "{}" } else { "}" }.to_string();
        self.push_fragment(json, source, out);
    }

    pub(super) fn refuse(&mut self, why: MalformedReason, out: &mut Events) {
        super::refuse(std::mem::take(&mut self.carried), why, out);
    }

    pub(super) fn drop_carried(&mut self, out: &mut Events) {
        crate::event::drop_carried(std::mem::take(&mut self.carried), out);
    }

    pub(super) fn value_bytes<'d>(
        &mut self,
        key: &str,
        start: usize,
        mode: &mut Mode,
        text: Cow<'d, str>,
        out: &mut Events<'d>,
    ) {
        if text.is_empty() {
            return;
        }
        match *mode {
            Mode::Whole => self.carried.push_str(&text),
            Mode::Undecided => {
                self.carried.push_str(&text);
                let so_far = &self.carried[start..];
                if !NULL_WORDS.iter().any(|word| word.starts_with(so_far)) {
                    let arrived = self.carried.split_off(start);
                    *mode = Mode::Streaming { opened: false };
                    self.stream(key, mode, Cow::Owned(arrived), out);
                }
            }
            Mode::Streaming { .. } => self.stream(key, mode, text, out),
        }
    }

    fn stream<'d>(&mut self, key: &str, mode: &mut Mode, text: Cow<'d, str>, out: &mut Events<'d>) {
        let Mode::Streaming { opened } = mode else {
            return;
        };
        if !*opened {
            *opened = true;
            let mut opening = String::with_capacity(key.len() + 8);
            opening.push_str(self.separator());
            push_quoted(&mut opening, key);
            opening.push_str(": \"");
            let source = Text::uncounted(std::mem::take(&mut self.carried));
            self.push_fragment(opening, source, out);
            self.written += 1;
        }
        if text.is_empty() {
            return;
        }
        let (json, source) = match text {
            Cow::Borrowed(text) => (escaped(text), Text::uncounted(text)),
            Cow::Owned(text) => {
                let mut json = String::with_capacity(text.len());
                push_escaped(&mut json, &text);
                (Cow::Owned(json), Text::uncounted(text))
            }
        };
        self.push_fragment(json, source, out);
    }

    pub(super) fn member(&mut self, key: &str, json: &str) -> String {
        let mut member = String::with_capacity(key.len() + json.len() + 8);
        member.push_str(self.separator());
        push_quoted(&mut member, key);
        member.push_str(": ");
        member.push_str(json);
        self.written += 1;
        member
    }

    pub(super) fn close_member(&mut self, fragment: String, tag: &str, out: &mut Events) {
        let mut source = std::mem::take(&mut self.carried);
        source.push_str(tag);
        self.push_fragment(fragment, Text::uncounted(source), out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fragments(events: &Events) -> Vec<(String, String)> {
        events
            .as_slice()
            .iter()
            .map(|event| match event {
                Event::ToolCallArguments { json, source, .. } => {
                    (json.to_string(), source.text.to_string())
                }
                Event::Dropped { text, .. } => ("dropped".to_string(), text.text.to_string()),
                Event::Malformed { text, .. } => ("malformed".to_string(), text.text.to_string()),
                other => panic!("unexpected {other:?}"),
            })
            .collect()
    }

    #[test]
    fn members_open_the_object_then_follow_a_comma_and_the_close_matches_the_count() {
        let mut object = Object::new(3);
        let mut out = Events::new();
        let first = object.member("a", "1");
        object.close_member(first, "</v>", &mut out);
        let mut mode = Mode::Streaming { opened: false };
        object.carried.push_str("<v>");
        object.value_bytes("b", 0, &mut mode, "x\"y".into(), &mut out);
        object.close_member("\"".to_string(), "</v>", &mut out);
        object.close(Text::uncounted("</f>"), &mut out);
        assert_eq!(
            fragments(&out),
            vec![
                ("{\"a\": 1".to_string(), "</v>".to_string()),
                (", \"b\": \"".to_string(), "<v>".to_string()),
                ("x\\\"y".to_string(), "x\"y".to_string()),
                ("\"".to_string(), "</v>".to_string()),
                ("}".to_string(), "</f>".to_string()),
            ]
        );
        let mut out = Events::new();
        Object::new(0).close(Text::uncounted("</f>"), &mut out);
        assert_eq!(
            fragments(&out),
            vec![("{}".to_string(), "</f>".to_string())]
        );
    }

    #[test]
    fn a_string_that_may_be_null_is_held_while_a_null_word_fits_and_streams_once_it_does_not() {
        let mut object = Object::new(0);
        let mut out = Events::new();
        let mut mode = Mode::Undecided;
        let start = object.carried.len();
        object.value_bytes("k", start, &mut mode, "nu".into(), &mut out);
        assert!(out.is_empty(), "held: {:?}", out.as_slice());
        assert!(matches!(mode, Mode::Undecided));
        object.value_bytes("k", start, &mut mode, "mber".into(), &mut out);
        assert!(matches!(mode, Mode::Streaming { opened: true }));
        assert_eq!(
            fragments(&out),
            vec![
                ("{\"k\": \"".to_string(), String::new()),
                ("number".to_string(), "number".to_string()),
            ]
        );
        let mut whole = Object::new(0);
        let mut mode = Mode::Whole;
        whole.value_bytes("k", 0, &mut mode, "12".into(), &mut out);
        assert_eq!(whole.carried, "12");
    }

    #[test]
    fn carried_bytes_are_refused_or_dropped_once_and_nothing_is_pushed_for_none() {
        let mut object = Object::new(0);
        let mut out = Events::new();
        object.refuse(MalformedReason::TextBetweenTags, &mut out);
        object.drop_carried(&mut out);
        assert!(out.is_empty());
        object.carried.push_str("  ");
        object.drop_carried(&mut out);
        object.carried.push('x');
        object.refuse(MalformedReason::TextBetweenTags, &mut out);
        assert_eq!(
            fragments(&out),
            vec![
                ("dropped".to_string(), "  ".to_string()),
                ("malformed".to_string(), String::new()),
                ("dropped".to_string(), "x".to_string()),
            ]
        );
        assert!(object.carried.is_empty());
    }
}
