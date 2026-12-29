//! Tells a tag the model wrote as its token from one it spells in several, which is a quote. A
//! parser compares only text, so [`Quoted`] breaks a quote with a mark before the text is parsed and
//! takes the marks out of the events.

use std::{borrow::Cow, ops::Range};

use crate::{engine::event_text, event::Event};

/// A Unicode noncharacter, for a program's own use; one the model writes unescaped is lost.
pub(crate) const MARK: char = '\u{FDD0}';

#[derive(Clone, Debug, Default)]
pub struct Quoted {
    tokens: Vec<(u32, &'static str)>,
    /// Where the tokens the model wrote end in the output, until their text is read.
    written: Vec<usize>,
    /// The end of the text read that may begin a tag.
    open: String,
    read: usize,
    marked: bool,
}

impl Quoted {
    pub fn new(tokens: Vec<(u32, &'static str)>) -> Self {
        Self {
            tokens,
            ..Self::default()
        }
    }

    pub fn token(&self, id: u32) -> Option<&'static str> {
        self.tokens.iter().find(|token| token.0 == id).map(|t| t.1)
    }

    /// Reads the output's next text, `text[from..]`, and marks the tags quoted in it. `written` is
    /// where a tag's token the model just wrote stands in the output, in this text or later.
    pub fn mark(&mut self, text: &mut String, from: usize, written: Option<Range<usize>>) {
        self.written.extend(written.map(|token| token.end));
        let mut at = from;
        while let Some(next) = text[at..].chars().next() {
            self.read += next.len_utf8();
            self.marked |= next == MARK;
            let mut tags = self.tokens.iter().map(|token| token.1);
            if !self.open.is_empty() || tags.clone().any(|tag| tag.starts_with(next)) {
                self.open.push(next);
                while !tags.clone().any(|tag| tag.starts_with(&*self.open)) {
                    self.open.remove(0);
                }
                if tags.any(|tag| tag == self.open) && !self.written.contains(&self.read) {
                    text.insert(at, MARK);
                    at += MARK.len_utf8();
                    self.marked = true;
                }
            }
            at += next.len_utf8();
        }
        self.written.retain(|&end| end > self.read);
    }

    /// Takes the marks out of the events of the text read.
    pub fn unmark(&self, events: &mut [Event<'_>]) {
        if !self.marked {
            return;
        }
        let clean = |text: &mut Cow<'_, str>| {
            if text.contains(MARK) {
                *text = Cow::Owned(text.replace(MARK, ""));
            }
        };
        for event in events {
            match event {
                Event::ToolCallStart { name, .. } => name.retain(|c| c != MARK),
                Event::ToolCallArguments { json, .. } => clean(json),
                _ => {}
            }
            if let Some(text) = event_text(event) {
                clean(&mut text.text);
            }
        }
    }
}
