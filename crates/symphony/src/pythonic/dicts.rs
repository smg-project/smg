//! Calls written as Python dict literals, with no markers around them: the whole output is
//! `[{'name': 'NAME', 'arguments': {…}}, …]`, one such dict alone, or content. Sarashina writes
//! this, its strings in single quotes and Python's words for a boolean and a null.
//!
//! The format's one state is an arguments state entered at the output's start, so this assembler
//! sees every byte of the output and decides at the first one that is not whitespace:
//!
//! - `[` with a `{` behind it, whitespace between them or none, opens the list; `{` is one call
//!   alone. Each dict is held until its own `}`, its brackets counted and its strings skipped,
//!   and is then read whole as the Python literal it is ([`literal_with_json_strings`]: a
//!   double-quoted string that is a JSON string keeps JSON's reading): a dict whose
//!   `name` is a string is a call, sent whole (the start with every byte of the dict as its
//!   source, the JSON of its `arguments` as one fragment, `{}` where it has none, and the end).
//!   The name and the arguments are found as the outline of a JSON call finds them: `name` or
//!   `tool_name`, and `arguments`, `parameters` or `args`, the first of each, and the
//!   arguments are the literal's own bytes as JSON, every digit of a number as written, nested
//!   no deeper than the crate's JSON reader lets a call's arguments nest, their own object the
//!   first container; any other dict is malformed text and spends no index: `Malformed {
//!   InvalidArguments }` where it names its call and its arguments nest deeper, `Malformed {
//!   CallWithoutName }` where it is no literal or names none. The hold is one
//!   call's bytes, which the output's own length bounds. The whitespace before the calls, the
//!   `[`, the commas and the whitespace between two dicts and the `]` are the template's and
//!   come back as `Dropped { Wrapper }`.
//! - Anything else makes the output content, a `[` that no dict follows included (`[1, 2]`,
//!   `[Note]`), with the whitespace held before it.
//!
//! Text where the list's next dict or its `]` should stand ends the calls: it and every byte
//! after it, as every byte after the `]` or after the dict alone once text follows, is the
//! model's prose after its calls, `Malformed { TextAfterTheList }`, which the chat surface shows
//! as content; whitespace that ends the output there is the template's wrapping.
//!
//! Where the table names the family's call marker (`<|tool_calls|>`, a token the decoder
//! usually leaves out), the model may write it before the calls, at the output's start or after
//! its prose: the text before the marker is the turn's content, the marker is dropped as
//! wrapping (with the whitespace before it where nothing else stands there), and what follows
//! decides as the first byte did. It is read once; a delta that ends inside it is held until
//! the next decides.
//!
//! Either ending gives back what is held: content as content, the text after the calls as what
//! it was, and a dict the output never closed, or the wrapping of a list it never closed, as
//! `Malformed { UnterminatedRegion }`: no call is made of a dict that is not whole.

use serde_json::Value;

use crate::{
    event::{drop_carried, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    ids::CallIds,
    json::{outline::Scanner, PartialJson, Prefix},
    tagged::value::literal_with_json_strings,
    Declared,
};

/// The events of an output of Python dict literals, each call with its own index from `first`
/// and its id from the engine's [`CallIds`].
#[derive(Debug)]
pub(crate) struct Assembler {
    next_index: u32,
    /// Where the calls' ids count from.
    ids: CallIds,
    stage: Stage,
    /// Bytes no event has accounted for yet; the next event takes them as its source.
    carried: String,
    /// The family's call marker, until the output wrote it or began its calls.
    opener: Option<&'static str>,
    /// Whether a `[` opened a list, so that a dict's end returns to the list.
    listed: bool,
    /// Whether text followed the calls: from there on every byte, whitespace included, is the
    /// model's prose after them. Before it, whitespace is held, the template's wrapping if
    /// nothing follows.
    prose_after: bool,
    /// Whether content left already, so that whitespace before the opener is content too.
    said: bool,
}

#[derive(Debug)]
enum Stage {
    /// Before the first byte that is not whitespace, of the output or behind the opener.
    Start,
    /// After a `[` whose next byte that is not whitespace says whether it opens the list.
    Opening,
    /// The model's prose: content.
    Prose,
    /// Inside a dict, held until its own `}`.
    Dict(Extent),
    /// Between two dicts of the list.
    Between,
    /// After the list's `]` or the dict alone.
    After,
}

/// Where a held dict ends: its brackets counted, its strings skipped.
#[derive(Debug, Default)]
struct Extent {
    depth: u32,
    quote: Option<char>,
    escaped: bool,
}

impl Extent {
    /// Whether `c`, the dict's next character, is the bracket that closes it.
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

/// How many bytes at the end of `text` begin `marker` without being all of it.
fn beginning_held(marker: &str, text: &str) -> usize {
    (1..marker.len())
        .rev()
        .find(|&n| marker.is_char_boundary(n) && text.ends_with(&marker[..n]))
        .unwrap_or(0)
}

impl Assembler {
    /// The assembler of an output whose calls count from `first`; `opener` is the family's call
    /// marker, where the table names one.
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

    /// Append the next bytes of the output and push the events they complete. Content with no
    /// marker left to read is the delta's own text; a dict, the whitespace around the calls and
    /// what may still begin the opener stay held.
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
            // A dict begins: the whitespace before the calls, the `[` and what stands between
            // two dicts are the template's, and the opener has no place left.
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
            // Text where a dict or the list's end should stand, or after the calls: the model's
            // prose from here on, with what was held before it.
            Stage::Between | Stage::After => {
                self.carried.push(c);
                self.prose_after = true;
                self.stage = Stage::After;
            }
        }
    }

    /// The held dict, whole: the call it is, or the bytes of a dict that is none, under the
    /// reason it is none.
    fn end_dict(&mut self, out: &mut Events) {
        let source = std::mem::take(&mut self.carried);
        self.stage = if self.listed {
            Stage::Between
        } else {
            Stage::After
        };
        // The literal is JSON a strict reader takes whole, and the outline that reads a JSON call
        // finds the name and the arguments' bytes in it, so the arguments leave as the dict
        // wrote them: an integer past 64 bits keeps every digit, which a JSON value written
        // again would round. Their nesting is judged on those bytes alone, by the judge every
        // table's arguments pass (`json::Prefix`), so the arguments object is the first of the
        // containers it allows and the dict around it takes none. Arguments with no more
        // brackets than the bound cannot pass it: they cost one scan, never the judge. A dict
        // the judge refuses names its call, so its reason is the one every table gives arguments
        // that did not parse; a dict with no name is asked nothing more.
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

    /// The opener where the prose just wrote its last byte: the text before it is the turn's
    /// content, the marker the template's wrapping, and what follows decides as the output's
    /// start did.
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

    /// What is held after the calls, given back: the model's prose once text followed them,
    /// whitespace included; whitespace nothing followed as the template's wrapping.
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
