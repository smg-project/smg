//! A shaped call's tagged parameters, read as the bytes arrive as Hugging Face's parser reads them
//! with `finditer`; text between parameters is dropped as wrapping.

use std::collections::HashSet;

use crate::{
    event::{DropReason, Event, Events, MalformedReason, Text},
    shape::{
        Atom, CallShape, Duplicates, End, Match, Matcher, Pattern, Schema, Slot, Suffix,
        ValueParser, Values, Verdict,
    },
    tagged::assembler::push_quoted,
    Declared,
};

#[cfg(test)]
thread_local! {
    pub(crate) static STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const LISTED: usize = 64;

#[derive(Clone, Debug)]
pub(crate) struct Params {
    index: u32,
    shape: &'static CallShape,
    tag: &'static Pattern,
    ends: &'static [End],
    trigger: &'static str,
    parser: &'static ValueParser,
    values: Values,
    name: String,
    keys: Vec<String>,
    many: HashSet<String>,
    search: Search,
    before: Option<char>,
    written: u32,
    /// The trailer's search, over the bytes since the last parameter's end, the floor.
    tail: Option<Suffix<'static>>,
    floor_before: Option<char>,
    since_floor: usize,
    dropped: usize,
    trailer_at: Option<usize>,
}

#[derive(Clone, Debug)]
enum Search {
    Scanning(String),
    Matching(Box<Matcher<'static>>),
}

impl Params {
    pub(crate) fn new(
        index: u32,
        shape: &'static CallShape,
        (tag, ends, parser): (&'static Pattern, &'static [End], &'static ValueParser),
        (name, values): (String, Values),
        before: Option<char>,
    ) -> Self {
        let trigger = match tag.0.first() {
            Some(Atom::Lit(trigger)) => &**trigger,
            _ => "",
        };
        Self {
            index,
            shape,
            tag,
            ends,
            trigger,
            parser,
            values,
            name,
            keys: Vec::new(),
            many: HashSet::new(),
            search: Search::Scanning(String::new()),
            before,
            written: 0,
            tail: None,
            floor_before: before,
            since_floor: 0,
            dropped: 0,
            trailer_at: None,
        }
    }

    pub(crate) fn feed(&mut self, bytes: &str, declared: &Declared, out: &mut Events) {
        let mut rest = bytes;
        loop {
            let (piece, after) = rest.split_at(rest.floor_char_boundary(PIECE));
            self.feed_piece(piece, declared, out);
            if after.is_empty() {
                return;
            }
            rest = after;
        }
    }

    fn feed_piece(&mut self, bytes: &str, declared: &Declared, out: &mut Events) {
        if !self.shape.trailer.0.is_empty() {
            let (shape, before) = (self.shape, self.floor_before);
            self.tail
                .get_or_insert_with(|| trailer_search(shape, before))
                .feed(bytes);
        }
        self.since_floor += bytes.len();
        match &mut self.search {
            Search::Scanning(tail) => tail.push_str(bytes),
            Search::Matching(matcher) => {
                let verdict = matcher.feed(bytes);
                if !self.decided(verdict, declared, out) {
                    return;
                }
            }
        }
        self.scan(declared, out);
    }

    /// Whether the trailer ends right before `terminal` (empty for the stream's stop); the stream's
    /// stop closes the region either way.
    pub(crate) fn closes(&mut self, terminal: &str) -> bool {
        let at = if self.shape.trailer.0.is_empty() {
            Some(self.since_floor)
        } else {
            let next = terminal.chars().next();
            match &mut self.tail {
                Some(tail) => tail.start(next),
                None => trailer_search(self.shape, self.floor_before).start(next),
            }
        };
        self.trailer_at = at;
        at.is_some() || terminal.is_empty()
    }

    /// Returns the trailer's bytes still held, for the call's end.
    pub(crate) fn close(mut self, declared: &Declared, out: &mut Events) -> String {
        let at = self.trailer_at.unwrap_or(self.since_floor);
        let held = self.take_held();
        // The trailer starts at `at` counted from the floor; the held bytes start at `dropped`.
        let split = at.saturating_sub(self.dropped).min(held.len());
        let (text, trailer) = held.split_at(split);
        let open = self.settle(text, declared, out);
        self.skip(open, out);
        self.close_object(out);
        trailer.to_string()
    }

    /// Returns the bytes of a parameter the cut left open, neither written nor dropped here: the
    /// call reports them with the cut.
    pub(crate) fn finish(mut self, declared: &Declared, out: &mut Events) -> String {
        let held = self.take_held();
        let open = self.settle(&held, declared, out).to_owned();
        self.close_object(out);
        open
    }

    fn close_object(&self, out: &mut Events) {
        let close = if self.written == 0 { "{}" } else { "}" };
        out.push(Event::ToolCallArguments {
            index: self.index,
            json: close.to_string().into(),
            source: Text::default(),
        });
    }

    fn take_held(&mut self) -> String {
        match std::mem::replace(&mut self.search, Search::Scanning(String::new())) {
            Search::Scanning(tail) => tail,
            Search::Matching(matcher) => matcher.into_held(),
        }
    }

    fn scan(&mut self, declared: &Declared, out: &mut Events) {
        loop {
            let Search::Scanning(tail) = &mut self.search else {
                return;
            };
            let Some(at) = tail.find(self.trigger) else {
                let keep = longest_start_of(tail, self.trigger);
                let passed = tail[..tail.len() - keep].to_string();
                tail.drain(..tail.len() - keep);
                self.skip(&passed, out);
                return;
            };
            let passed = tail[..at].to_string();
            let from = behind(tail, at);
            tail.clear();
            self.skip(&passed, out);
            let mut matcher =
                Matcher::new(self.tag, self.ends, &self.shape.word, self.before).hold_cap(None);
            let verdict = matcher.feed(&from);
            self.search = Search::Matching(Box::new(matcher));
            if !self.decided(verdict, declared, out) {
                return;
            }
        }
    }

    /// Returns whether the search goes on.
    fn decided(&mut self, verdict: Verdict, declared: &Declared, out: &mut Events) -> bool {
        let found = match verdict {
            Verdict::Pending => return false,
            Verdict::Matched(found) => Some(found),
            Verdict::NoMatch => None,
        };
        let Search::Matching(matcher) =
            std::mem::replace(&mut self.search, Search::Scanning(String::new()))
        else {
            return false;
        };
        let mut held = matcher.into_held();
        match found {
            Some(found) => {
                let rest = behind(&mut held, found.end());
                self.write(&held, &found, declared, out);
                self.set_floor(&held, &rest);
                self.search = Search::Scanning(rest);
            }
            None => {
                let first = held.chars().next().map_or(0, char::len_utf8);
                let rest = behind(&mut held, first);
                self.skip(&held, out);
                self.search = Search::Scanning(rest);
            }
        }
        true
    }

    /// Returns the bytes of a parameter still open at the end of the text, undecided and not
    /// dropped.
    fn settle<'t>(&mut self, text: &'t str, declared: &Declared, out: &mut Events) -> &'t str {
        let mut rest = text;
        while let Some(at) = rest.find(self.trigger) {
            self.skip(&rest[..at], out);
            rest = &rest[at..];
            let mut matcher =
                Matcher::new(self.tag, self.ends, &self.shape.word, self.before).hold_cap(None);
            let open = matcher.feed(rest) == Verdict::Pending;
            match matcher.finish() {
                Verdict::Matched(found) => {
                    let (parameter, after) = rest.split_at(found.end());
                    self.write(parameter, &found, declared, out);
                    self.before = parameter.chars().next_back();
                    rest = after;
                }
                Verdict::NoMatch | Verdict::Pending if open => return rest,
                Verdict::NoMatch | Verdict::Pending => {
                    let first = rest.chars().next().map_or(0, char::len_utf8);
                    self.skip(&rest[..first], out);
                    rest = &rest[first..];
                }
            }
        }
        let keep = longest_start_of(rest, self.trigger);
        let (passed, open) = rest.split_at(rest.len() - keep);
        self.skip(passed, out);
        open
    }

    /// Whether `key` was written before in this call; a key that was not is recorded as written.
    fn written_before(&mut self, key: &str) -> bool {
        if self.many.is_empty() {
            let listed = self.keys.iter().any(|written| {
                #[cfg(test)]
                STEPS.with(|steps| steps.set(steps.get() + 1));
                written == key
            });
            if listed {
                return true;
            }
            if self.keys.len() < LISTED {
                self.keys.push(key.to_string());
                return false;
            }
            self.many.extend(std::mem::take(&mut self.keys));
        }
        #[cfg(test)]
        STEPS.with(|steps| steps.set(steps.get() + 1));
        !self.many.insert(key.to_string())
    }

    fn write(&mut self, parameter: &str, found: &Match, declared: &Declared, out: &mut Events) {
        let span = |slot| found.span(slot).map_or("", |span| &parameter[span]);
        let (key, value) = (span(Slot::Key), span(Slot::Value));
        if self.values.reader().duplicates() == Duplicates::First && self.written_before(key) {
            out.push(Event::Malformed {
                text: Text::uncounted(parameter.to_owned()),
                why: MalformedReason::KeyWrittenTwice,
            });
            return;
        }
        let schema = declared
            .parameter(&self.name, key)
            .map(|(root, property)| Schema { root, property });
        let mut member = String::from(if self.written == 0 { "{" } else { ", " });
        push_quoted(&mut member, key);
        member.push_str(": ");
        member.push_str(&self.values.reader().read(self.parser, value, schema));
        out.push(Event::ToolCallArguments {
            index: self.index,
            json: member.into(),
            source: Text::uncounted(parameter.to_owned()),
        });
        self.written += 1;
    }

    fn skip(&mut self, text: &str, out: &mut Events) {
        if text.is_empty() {
            return;
        }
        out.push(Event::Dropped {
            text: Text::uncounted(text.to_owned()),
            why: DropReason::Wrapper,
        });
        self.dropped += text.len();
        self.before = text.chars().next_back().or(self.before);
    }

    fn set_floor(&mut self, parameter: &str, rest: &str) {
        self.before = parameter.chars().next_back().or(self.before);
        self.floor_before = self.before;
        self.since_floor = rest.len();
        self.dropped = 0;
        self.trailer_at = None;
        if !self.shape.trailer.0.is_empty() {
            let mut tail = trailer_search(self.shape, self.floor_before);
            tail.feed(rest);
            self.tail = Some(tail);
        }
    }
}

fn trailer_search(shape: &'static CallShape, before: Option<char>) -> Suffix<'static> {
    Suffix::new(&shape.trailer, &shape.word, before).hold_cap(Some(shape.cap()))
}

fn longest_start_of(text: &str, literal: &str) -> usize {
    (1..literal.len())
        .rev()
        .find(|&length| {
            text.len() >= length
                && literal.is_char_boundary(length)
                && text.is_char_boundary(text.len() - length)
                && text.ends_with(&literal[..length])
        })
        .unwrap_or(0)
}

/// The most bytes of a call the writer takes in one step: a longer delta is taken in pieces of at
/// most this many bytes, so that what the search holds behind a parameter stays within a piece.
const PIECE: usize = 4096;

#[cfg(test)]
thread_local! {
    pub(crate) static BEHIND: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn behind(held: &mut String, at: usize) -> String {
    let rest = held.split_off(at);
    #[cfg(test)]
    BEHIND.with(|behind| behind.set(behind.get() + rest.len()));
    rest
}
