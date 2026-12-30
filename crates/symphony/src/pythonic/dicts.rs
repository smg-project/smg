//! Calls written as Python dict literals with no markers, as Sarashina writes them: single-quoted
//! strings and Python's words for a boolean and a null.

use serde_json::Value;

use crate::{
    event::{drop_carried, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    ids::CallIds,
    json::{outline::Scanner, PartialJson, Prefix},
    tagged::value::literal_with_json_strings,
    Declared,
};

#[derive(Clone, Debug)]
pub(crate) struct Assembler {
    next_index: u32,
    ids: CallIds,
    stage: Stage,
    carried: String,
    opener: Option<&'static str>,
    listed: bool,
    /// Whether text followed the calls: from then on every byte, whitespace included, is prose.
    /// Before that, whitespace is held, the template's wrapping if nothing follows.
    prose_after: bool,
    said: bool,
}

#[derive(Clone, Debug)]
enum Stage {
    Start,
    Opening,
    Prose,
    Dict(Extent),
    Between,
    After,
}

#[derive(Clone, Debug, Default)]
struct Extent {
    depth: u32,
    quote: Option<char>,
    escaped: bool,
}

impl Extent {
    fn ends_at(&mut self, c: char) -> bool {
        if let Some(quote) = self.quote {
            if self.escaped {
                self.escaped = false;
            } else if c == '\\' {
                self.escaped = true;
            } else if c == quote {
                self.quote = None;
            }
            return false;
        }
        match c {
            '\'' | '"' => self.quote = Some(c),
            '{' | '[' | '(' => self.depth += 1,
            '}' | ']' | ')' => {
                self.depth = self.depth.saturating_sub(1);
                return self.depth == 0;
            }
            _ => {}
        }
        false
    }
}

fn beginning_held(marker: &str, text: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&n| marker.is_char_boundary(n) && text.ends_with(&marker[..n]))
        .unwrap_or(0)
}

impl Assembler {
    pub(crate) fn new(first: u32, ids: CallIds, opener: Option<&'static str>) -> Self {
        Self {
            next_index: first,
            ids,
            stage: Stage::Start,
            carried: String::new(),
            opener: opener.filter(|marker| !marker.is_empty()),
            listed: false,
            prose_after: false,
            said: false,
        }
    }

    pub(crate) fn feed<'d>(&mut self, bytes: &'d str, out: &mut Events<'d>) {
        for (at, c) in bytes.char_indices() {
            if matches!(self.stage, Stage::Prose) && self.opener.is_none() {
                self.release_content(out);
                self.said = true;
                out.push(Event::Content(Text::uncounted(&bytes[at..])));
                return;
            }
            self.take(c, out);
        }
        match self.stage {
            Stage::Prose => self.release_prose(out),
            Stage::After if self.prose_after && !self.carried.ends_with(char::is_whitespace) => {
                self.release_after(out);
            }
            _ => {}
        }
    }

    /// The output's end, or a marker that closes the region: what is held comes back as what
    /// it is, and a dict that is not whole makes no call.
    pub(crate) fn finish(mut self, out: &mut Events) {
        match self.stage {
            Stage::Start | Stage::Opening | Stage::Prose => self.release_content(out),
            Stage::After => self.release_after(out),
            Stage::Dict(_) | Stage::Between => {
                if !self.carried.is_empty() {
                    out.push(Event::Malformed {
                        text: Text::uncounted(std::mem::take(&mut self.carried)),
                        why: MalformedReason::UnterminatedRegion,
                    });
                }
            }
        }
    }

    fn take(&mut self, c: char, out: &mut Events) {
        match &mut self.stage {
            Stage::Dict(extent) => {
                self.carried.push(c);
                if extent.ends_at(c) {
                    self.end_dict(out);
                }
            }
            Stage::Start | Stage::Opening | Stage::Between if c == '{' => {
                self.listed |= matches!(self.stage, Stage::Opening);
                drop_carried(std::mem::take(&mut self.carried), out);
                self.opener = None;
                self.carried.push(c);
                let mut extent = Extent::default();
                extent.ends_at(c);
                self.stage = Stage::Dict(extent);
            }
            Stage::Start | Stage::Opening | Stage::Between | Stage::After if c.is_whitespace() => {
                self.carried.push(c);
            }
            Stage::Start if c == '[' => {
                self.carried.push(c);
                self.stage = Stage::Opening;
            }
            Stage::Start | Stage::Opening | Stage::Prose => {
                self.carried.push(c);
                self.stage = Stage::Prose;
                self.read_opener(out);
            }
            Stage::Between if c == ',' => self.carried.push(c),
            Stage::Between if c == ']' => {
                self.carried.push(c);
                drop_carried(std::mem::take(&mut self.carried), out);
                self.stage = Stage::After;
            }
            Stage::Between | Stage::After => {
                self.carried.push(c);
                self.prose_after = true;
                self.stage = Stage::After;
            }
        }
    }

    fn end_dict(&mut self, out: &mut Events) {
        let source = std::mem::take(&mut self.carried);
        self.stage = if self.listed {
            Stage::Between
        } else {
            Stage::After
        };
        // The outline of a JSON call finds the arguments' bytes so they leave as written: an
        // integer past 64 bits keeps every digit, which re-serialising would round.
        let call = literal_with_json_strings(&source)
            .filter(|json| serde_json::from_str::<Value>(json).is_ok())
            .ok_or(MalformedReason::CallWithoutName)
            .and_then(|json| {
                let mut scanner = Scanner::default();
                scanner.advance(&json);
                let outline = scanner.found();
                let name = outline
                    .name
                    .clone()
                    .ok_or(MalformedReason::CallWithoutName)?;
                let arguments = outline.arguments.as_ref().map(|span| span.text(&json));
                let nested_past_the_bound = arguments.is_some_and(|arguments| {
                    arguments
                        .bytes()
                        .filter(|b| matches!(b, b'[' | b'{'))
                        .count()
                        > PartialJson::DEFAULT_MAX_DEPTH
                        && Prefix::default().feed(arguments).is_some()
                });
                if nested_past_the_bound {
                    return Err(MalformedReason::InvalidArguments);
                }
                Ok((name, arguments.map(str::to_string)))
            });
        let (name, arguments) = match call {
            Ok(call) => call,
            Err(why) => {
                out.push(Event::Malformed {
                    text: Text::uncounted(source),
                    why,
                });
                return;
            }
        };
        let index = self.next_index;
        self.next_index += 1;
        out.push(Event::ToolCallStart {
            index,
            id: self.ids.id(index),
            name,
            source: Text::uncounted(source),
        });
        out.push(Event::ToolCallArguments {
            index,
            json: arguments.unwrap_or_else(|| "{}".to_string()).into(),
            source: Text::uncounted(""),
        });
        out.push(Event::ToolCallEnd {
            index,
            source: Text::uncounted(""),
            ended: CallEnd::Closed,
        });
    }

    fn read_opener(&mut self, out: &mut Events) {
        let Some(opener) = self.opener else {
            return;
        };
        if !self.carried.ends_with(opener) {
            return;
        }
        self.opener = None;
        self.stage = Stage::Start;
        let before = self.carried.len() - opener.len();
        if self.said || !self.carried[..before].trim().is_empty() {
            let marker = self.carried.split_off(before);
            self.release_content(out);
            self.carried = marker;
        }
        drop_carried(std::mem::take(&mut self.carried), out);
    }

    /// The content read so far, given back, but for what may still begin the opener and for
    /// whitespace alone before it at the output's start, which the opener would make wrapping.
    fn release_prose(&mut self, out: &mut Events) {
        let held = self
            .opener
            .map_or(0, |opener| beginning_held(opener, &self.carried));
        let content = self.carried.len() - held;
        if !self.said && self.carried[..content].trim().is_empty() {
            return;
        }
        let rest = self.carried.split_off(content);
        self.release_content(out);
        self.carried = rest;
    }

    fn release_content(&mut self, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        self.said = true;
        out.push(Event::Content(Text::uncounted(std::mem::take(
            &mut self.carried,
        ))));
    }

    fn release_after(&mut self, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        let text = Text::uncounted(std::mem::take(&mut self.carried));
        out.push(if self.prose_after {
            Event::Malformed {
                text,
                why: MalformedReason::TextAfterTheList,
            }
        } else {
            Event::Dropped {
                text,
                why: DropReason::Wrapper,
            }
        });
    }
}

impl crate::engine::CallAssembler for Assembler {
    fn feed<'d>(&mut self, text: &'d str, _declared: &Declared, out: &mut Events<'d>) -> usize {
        self.feed(text, out);
        text.len()
    }

    /// The table has no marker that closes its calls; one of a variant of it ends the output's
    /// calls as the stream's end does.
    fn close(self: Box<Self>, _terminal: &str, out: &mut Events) -> bool {
        (*self).finish(out);
        false
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }
}
