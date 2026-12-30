//! Gemma 4's call syntax `call:NAME{key:value,…}` between the table's markers, assembled into JSON
//! argument events as its bytes arrive.

use crate::{
    event::{release_between, runs, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    json::PartialJson,
    tagged::{
        assembler::{push_escaped, push_quoted},
        end_cut_call,
        value::json_prefix,
    },
};

/// How a template spells the syntax: the token around a string's text, the word for a null value,
/// and the marker that closes a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spelling {
    pub string: &'static str,
    pub null: &'static str,
    pub close: &'static str,
}

impl Spelling {
    /// Gemma 4's: `<|"|>` around a string, `null`.
    pub const GEMMA4: Self = Self {
        string: "<|\"|>",
        null: "null",
        close: "<tool_call|>",
    };
    /// FunctionGemma's: `<escape>` around a string, `None` (Python's word for the value, where
    /// `true` and `false` keep JSON's).
    pub const FUNCTION_GEMMA: Self = Self {
        string: "<escape>",
        null: "None",
        close: "<end_function_call>",
    };
}
const HEADER: &str = "call:";

fn header_name(head: &str) -> Result<&str, MalformedReason> {
    match head.strip_prefix(HEADER).map(str::trim) {
        None => Err(MalformedReason::TextBetweenCalls),
        Some("") => Err(MalformedReason::CallWithoutName),
        Some(name) if name.contains(char::is_whitespace) => {
            Err(MalformedReason::TextWhereTheNameShouldBe)
        }
        Some(name) => Ok(name),
    }
}

/// The prefix parser's bound, so the fragments stay a prefix it takes. Containers of a member that
/// is not written do not count.
const DEEPEST: usize = PartialJson::DEFAULT_MAX_DEPTH;

#[derive(Clone, Debug)]
pub(crate) struct Assembler {
    index: u32,
    id: String,
    carried: String,
    /// `blank` and `searched` are offsets into what the stage in force reads, kept across a hold
    /// and zeroed once a byte is taken or the stage turns.
    blank: usize,
    searched: usize,
    /// Length of the key and colon held at the front of the held bytes: a member is written only
    /// once its value's first byte is there.
    key: Option<usize>,
    stage: Stage,
    containers: Vec<Container>,
    skipping: Option<Skipped>,
    started: bool,
    done: bool,
    released: bool,
    spelling: Spelling,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Header,
    Key,
    Value,
    Text,
    AfterValue,
    Refused,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Container {
    list: bool,
    members: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Skipped {
    depth: usize,
    why: MalformedReason,
}

impl Assembler {
    /// An assembler for the call at `index` with the id the format minted for it, positioned just
    /// after the call's opening marker, reading by `spelling`.
    pub fn new(index: u32, id: impl Into<String>, spelling: Spelling) -> Self {
        Self {
            index,
            id: id.into(),
            carried: String::new(),
            blank: 0,
            searched: 0,
            key: None,
            stage: Stage::Header,
            containers: Vec::new(),
            skipping: None,
            started: false,
            done: false,
            released: false,
            spelling,
        }
    }

    /// Reads the next bytes of the call and pushes the events they complete.
    pub fn feed(&mut self, bytes: &str, out: &mut Events) {
        if self.done || bytes.is_empty() {
            return;
        }
        let mut text = std::mem::take(&mut self.carried);
        text.push_str(bytes);
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let stage = self.stage;
            let taken = match self.stage {
                Stage::Header => self.header(rest, out),
                Stage::Key => self.key(rest, out),
                Stage::Value => self.value(rest, out),
                Stage::Text => self.text(rest, out),
                Stage::AfterValue => self.after_value(rest, out),
                Stage::Refused => refused(rest, out),
                Stage::Closed => self.after_the_object(rest, out),
            };
            if taken == 0 && self.stage == stage {
                // No byte taken and the stage stands: the bytes wait for the next feed.
                if rest.len() == text.len() {
                    self.carried = text;
                } else {
                    self.carried.push_str(rest);
                }
                return;
            }
            self.blank = 0;
            self.searched = 0;
            rest = &rest[taken..];
        }
    }

    /// An object still open is closed for the client unless a string is open: nothing is made up
    /// for a value the model never finished.
    pub fn close(mut self, terminal: &str, out: &mut Events) {
        if self.done {
            return;
        }
        self.end(out);
        if self.started {
            out.push(Event::ToolCallEnd {
                index: self.index,
                source: Text::uncounted(terminal.to_owned()),
                ended: CallEnd::Closed,
            });
        } else if !terminal.is_empty() {
            out.push(Event::Malformed {
                text: Text::uncounted(terminal.to_owned()),
                why: MalformedReason::BlockWithoutACompleteCall,
            });
        }
        self.done = true;
    }

    /// The stream's end inside the call closes nothing, so cut arguments never read as whole; a
    /// started call whose object is still open ends after one empty `Malformed {
    /// UnterminatedRegion }`.
    pub fn finish(mut self, out: &mut Events) {
        if self.done {
            return;
        }
        self.end_skipped(out);
        if self.stage == Stage::Closed {
            self.drop_held(out);
            if self.started {
                out.push(Event::ToolCallEnd {
                    index: self.index,
                    source: Text::default(),
                    ended: CallEnd::Closed,
                });
            }
            self.done = true;
            return;
        }
        if !self.started {
            let held = self.take_held();
            if !held.is_empty() {
                out.push(Event::Malformed {
                    text: Text::uncounted(held),
                    why: MalformedReason::UnterminatedRegion,
                });
            }
            self.done = true;
            return;
        }
        let cut_token = match self.stage {
            Stage::Text => {
                let held = self.take_held();
                if !held.is_empty() {
                    let mut json = String::with_capacity(held.len());
                    push_escaped(&mut json, &held);
                    self.push_fragment(json, Text::uncounted(held), out);
                }
                None
            }
            Stage::Value => self.cut_member(out),
            Stage::Closed | Stage::Header | Stage::Key | Stage::AfterValue | Stage::Refused => {
                self.drop_held(out);
                None
            }
        };
        end_cut_call(self.index, String::new(), "", out);
        if let Some(token) = cut_token {
            out.push(Event::Dropped {
                text: Text::uncounted(token),
                why: DropReason::Wrapper,
            });
        }
        self.done = true;
    }

    fn drop_held(&mut self, out: &mut Events) {
        let held = self.take_held();
        if !held.is_empty() {
            out.push(Event::Dropped {
                text: Text::uncounted(held),
                why: DropReason::Wrapper,
            });
        }
    }

    fn cut_member(&mut self, out: &mut Events) -> Option<String> {
        let key = self.key.unwrap_or(0);
        let held = self.take_held();
        let text = held[key..].trim_start();
        let cut_token =
            (!text.is_empty() && self.spelling.string.starts_with(text)).then(|| text.to_owned());
        let value = if cut_token.is_some() {
            ""
        } else {
            text.trim_end()
        };
        let source = &held[..held.len() - cut_token.as_ref().map_or(0, String::len)];
        if key == 0 && value.is_empty() {
            if !source.is_empty() {
                out.push(Event::Dropped {
                    text: Text::uncounted(source.to_owned()),
                    why: DropReason::Wrapper,
                });
            }
            return cut_token;
        }
        let mut json = self.separator();
        if key > 0 {
            push_quoted(&mut json, held[..key - 1].trim());
            json.push_str(": ");
        }
        // A lone `-` is the start of a number, as `tr` is of a literal: digits follow it far more
        // often than a member closes on it.
        let number = (value == "-"
            || value
                .strip_prefix('-')
                .unwrap_or(value)
                .starts_with(|c: char| c.is_ascii_digit()))
            && json_prefix(value);
        if !value.is_empty() {
            if self.spelling.null.starts_with(value) {
                json.push_str(&"null"[..value.len()]);
            } else if number || "true".starts_with(value) || "false".starts_with(value) {
                json.push_str(value);
            } else {
                json.push('"');
                push_escaped(&mut json, value);
            }
        }
        self.push_fragment(json, Text::uncounted(source.to_owned()), out);
        cut_token
    }

    fn header(&mut self, rest: &str, out: &mut Events) -> usize {
        let Some(brace) = self.search(rest, |unsearched| unsearched.find('{')) else {
            return 0;
        };
        match header_name(&rest[..brace]) {
            Ok(name) => {
                self.started = true;
                out.push(Event::ToolCallStart {
                    index: self.index,
                    id: self.id.clone(),
                    name: name.to_string(),
                    source: Text::uncounted(rest[..=brace].to_owned()),
                });
                self.push_fragment("{".to_string(), Text::default(), out);
                self.containers.push(Container {
                    list: false,
                    members: 0,
                });
                self.stage = Stage::Key;
            }
            Err(why) => {
                out.push(Event::Malformed {
                    text: Text::uncounted(rest[..=brace].to_owned()),
                    why,
                });
                self.stage = Stage::Closed;
            }
        }
        brace + 1
    }

    fn key(&mut self, rest: &str, out: &mut Events) -> usize {
        let space = self.blank(rest);
        if space == rest.len() {
            return 0;
        }
        if rest[space..].starts_with('}') {
            self.close_container(&rest[..=space], out);
            return space + 1;
        }
        let Some(colon) = self
            .search(&rest[space..], |unsearched| unsearched.find(':'))
            .map(|at| space + at)
        else {
            return 0;
        };
        if rest[space..colon].trim_end().is_empty() {
            out.push(Event::Malformed {
                text: Text::uncounted(rest[..=colon].to_owned()),
                why: MalformedReason::EmptyKey,
            });
            self.skip(MalformedReason::EmptyKey);
            self.stage = Stage::Value;
            return colon + 1;
        }
        self.key = Some(colon + 1);
        self.stage = Stage::Value;
        0
    }

    fn value(&mut self, rest: &str, out: &mut Events) -> usize {
        let key = self.key.unwrap_or(0);
        let text = &rest[key..];
        let space = self.blank(text);
        if space == text.len() {
            return 0;
        }
        let after = &text[space..];
        let first = after.chars().next().unwrap_or_default();
        let token = self.spelling.string;
        let string = after.starts_with(token);
        if (!string && token.starts_with(after))
            || (!string
                && !matches!(first, '{' | '[' | ']')
                && self
                    .search(after, |unsearched| unsearched.find([',', '}', ']']))
                    .is_none())
        {
            return 0;
        }
        if matches!(first, ']' | '}') && self.in_list() {
            debug_assert!(self.key.is_none());
            self.close_container(&text[..=space], out);
            return key + space + 1;
        }
        if matches!(first, ',' | '}' | ']') {
            self.key = None;
            self.skip(MalformedReason::KeyWithoutAValue);
            self.push_fragment(
                String::new(),
                Text::uncounted(rest[..key + space].to_owned()),
                out,
            );
            self.stage = Stage::AfterValue;
            return key + space;
        }
        if matches!(first, '{' | '[') && self.skipping.is_none() && self.containers.len() >= DEEPEST
        {
            self.key = None;
            self.stage = Stage::Refused;
            return refused(rest, out);
        }
        if self.key.take().is_some() {
            let mut json = self.separator();
            push_quoted(&mut json, rest[..key - 1].trim());
            json.push_str(": ");
            self.push_fragment(json, Text::uncounted(rest[..key].to_owned()), out);
        }
        let separator = if self.in_list() {
            self.separator()
        } else {
            String::new()
        };
        if string {
            let json = format!("{separator}\"");
            self.push_fragment(
                json,
                Text::uncounted(text[..space + token.len()].to_owned()),
                out,
            );
            self.stage = Stage::Text;
            return key + space + token.len();
        }
        match first {
            '{' | '[' => {
                let json = format!("{separator}{first}");
                self.push_fragment(json, Text::uncounted(text[..=space].to_owned()), out);
                self.containers.push(Container {
                    list: first == '[',
                    members: 0,
                });
                self.stage = if first == '[' {
                    Stage::Value
                } else {
                    Stage::Key
                };
                key + space + 1
            }
            _ => {
                let end = after.find([',', '}', ']']).unwrap_or(after.len());
                let literal = after[..end].trim_end();
                let mut json = separator;
                push_bare(&mut json, literal, self.spelling.null);
                self.push_fragment(json, Text::uncounted(text[..space + end].to_owned()), out);
                self.stage = Stage::AfterValue;
                key + space + end
            }
        }
    }

    fn text(&mut self, rest: &str, out: &mut Events) -> usize {
        let token = self.spelling.string;
        if let Some(at) = rest.find(token) {
            let mut json = String::with_capacity(at + 1);
            push_escaped(&mut json, &rest[..at]);
            json.push('"');
            self.push_fragment(
                json,
                Text::uncounted(rest[..at + token.len()].to_owned()),
                out,
            );
            self.stage = Stage::AfterValue;
            return at + token.len();
        }
        let keep = (1..token.len())
            .rev()
            .find(|&n| {
                rest.len() >= n
                    && rest.is_char_boundary(rest.len() - n)
                    && token.starts_with(&rest[rest.len() - n..])
            })
            .unwrap_or(0);
        let give = &rest[..rest.len() - keep];
        if give.is_empty() {
            return 0;
        }
        let mut json = String::with_capacity(give.len());
        push_escaped(&mut json, give);
        self.push_fragment(json, Text::uncounted(give.to_owned()), out);
        give.len()
    }

    fn after_value(&mut self, rest: &str, out: &mut Events) -> usize {
        let space = self.blank(rest);
        if space == rest.len() {
            return 0;
        }
        let first = rest[space..].chars().next().unwrap_or_default();
        match first {
            ',' => {
                self.push_fragment(
                    String::new(),
                    Text::uncounted(rest[..=space].to_owned()),
                    out,
                );
                self.member_done();
                self.stage = if self.in_list() {
                    Stage::Value
                } else {
                    Stage::Key
                };
            }
            '}' | ']' => self.close_container(&rest[..=space], out),
            _ => {
                if space > 0 {
                    out.push(Event::Malformed {
                        text: Text::uncounted(rest[..space].to_owned()),
                        why: MalformedReason::ValueCutShort,
                    });
                }
                self.member_done();
                self.stage = if self.in_list() {
                    Stage::Value
                } else {
                    Stage::Key
                };
                return space;
            }
        }
        space + 1
    }

    fn close_container(&mut self, source: &str, out: &mut Events) {
        self.member_done();
        let container = self.containers.pop();
        let json = if container.is_some_and(|c| c.list) {
            "]"
        } else {
            "}"
        };
        self.push_fragment(json.to_string(), Text::uncounted(source.to_owned()), out);
        self.stage = if self.containers.is_empty() {
            Stage::Closed
        } else {
            Stage::AfterValue
        };
    }

    fn in_list(&self) -> bool {
        self.containers.last().is_some_and(|c| c.list)
    }

    fn skip(&mut self, why: MalformedReason) {
        if self.skipping.is_none() {
            self.skipping = Some(Skipped {
                depth: self.containers.len(),
                why,
            });
        }
    }

    fn member_done(&mut self) {
        if self
            .skipping
            .is_some_and(|skipped| skipped.depth == self.containers.len())
        {
            self.skipping = None;
        }
    }

    fn end_skipped(&mut self, out: &mut Events) {
        let Some(skipped) = self.skipping.take() else {
            return;
        };
        let held = self.take_held();
        if !held.is_empty() {
            out.push(Event::Malformed {
                text: Text::uncounted(held),
                why: skipped.why,
            });
        }
        self.containers.truncate(skipped.depth);
        self.stage = Stage::AfterValue;
    }

    fn take_held(&mut self) -> String {
        self.key = None;
        std::mem::take(&mut self.carried)
    }

    fn blank(&mut self, text: &str) -> usize {
        let uncounted = &text[self.blank..];
        self.blank += uncounted.len() - uncounted.trim_start().len();
        self.blank
    }

    /// The ends are single bytes, so none lies across where the last search stopped.
    fn search(&mut self, text: &str, find: impl Fn(&str) -> Option<usize>) -> Option<usize> {
        let found = find(&text[self.searched..]).map(|at| self.searched + at);
        if found.is_none() {
            self.searched = text.len();
        }
        found
    }

    fn separator(&mut self) -> String {
        match self.containers.last_mut() {
            Some(container) => {
                container.members += 1;
                if container.members > 1 {
                    ", ".to_string()
                } else {
                    String::new()
                }
            }
            None => String::new(),
        }
    }

    fn end(&mut self, out: &mut Events) {
        self.end_skipped(out);
        let held = self.take_held();
        match self.stage {
            Stage::Header if !held.is_empty() => {
                let why = header_name(&held)
                    .map_or_else(|why| why, |_| MalformedReason::NameWithoutACall);
                out.push(Event::Malformed {
                    text: Text::uncounted(held),
                    why,
                });
            }
            Stage::Key if !held.trim().is_empty() => out.push(Event::Malformed {
                text: Text::uncounted(held),
                why: MalformedReason::KeyCutShort,
            }),
            Stage::Value if !held.trim().is_empty() => {
                out.push(Event::Malformed {
                    text: Text::uncounted(held),
                    why: MalformedReason::ValueCutShort,
                });
            }
            Stage::Text => {
                if !held.is_empty() {
                    let mut json = String::with_capacity(held.len());
                    push_escaped(&mut json, &held);
                    self.push_fragment(json, Text::uncounted(held), out);
                }
                out.push(Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::ValueCutShort,
                });
            }
            _ if !held.is_empty() => out.push(Event::Dropped {
                text: Text::uncounted(held),
                why: DropReason::Wrapper,
            }),
            _ => {}
        }
        if self.started && self.stage != Stage::Text {
            self.close_open_containers(out);
        }
    }

    fn close_open_containers(&mut self, out: &mut Events) {
        while let Some(container) = self.containers.pop() {
            let json = if container.list { "]" } else { "}" };
            self.push_fragment(json.to_string(), Text::default(), out);
        }
        self.stage = Stage::Closed;
    }

    fn after_the_object(&mut self, text: &str, out: &mut Events) -> usize {
        if self.blank(text) == text.len() {
            if self.released {
                return 0;
            }
            out.push(Event::Dropped {
                text: Text::uncounted(text.to_owned()),
                why: DropReason::Wrapper,
            });
            return text.len();
        }
        let kept = text.trim_end().len();
        let mut before = String::new();
        for (run, space) in runs(&text[..kept]) {
            if space {
                before.push_str(run);
            } else {
                release_between(
                    &mut before,
                    &mut self.released,
                    run.to_owned().into(),
                    MalformedReason::TextAfterTheArguments,
                    out,
                );
            }
        }
        kept
    }

    fn push_fragment<'d>(&self, json: String, source: Text<'d>, out: &mut Events<'d>) {
        if let Some(skipped) = self.skipping {
            if !source.text.is_empty() {
                out.push(Event::Malformed {
                    text: source,
                    why: skipped.why,
                });
            }
            return;
        }
        out.push(Event::ToolCallArguments {
            index: self.index,
            json: json.into(),
            source,
        });
    }
}

fn refused(text: &str, out: &mut Events) -> usize {
    if !text.is_empty() {
        out.push(Event::Malformed {
            text: Text::uncounted(text.to_owned()),
            why: MalformedReason::InvalidArguments,
        });
    }
    text.len()
}

/// Bare text the template never writes becomes a JSON string, so the arguments stay an object a
/// client can read.
fn push_bare(json: &mut String, literal: &str, null: &str) {
    let is_number = literal
        .strip_prefix('-')
        .unwrap_or(literal)
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit())
        && serde_json::from_str::<serde_json::Value>(literal).is_ok();
    if is_number || matches!(literal, "true" | "false") {
        json.push_str(literal);
    } else if literal == null {
        json.push_str("null");
    } else {
        push_quoted(json, literal);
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

    fn reopens(&self) -> bool {
        self.started && self.stage == Stage::Closed && !self.released
    }

    /// Gemma 4's closing marker is the call's own, carried by its end; a recovery opener belongs
    /// to the next call and is dropped by the engine.
    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool {
        if terminal == self.spelling.close {
            (*self).close(terminal, out);
            true
        } else {
            (*self).close("", out);
            false
        }
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{arguments, bytes, malformed};

    const CLOSE: &str = "<tool_call|>";

    fn run(pieces: &[&str], cut: bool) -> Vec<Event<'static>> {
        let mut assembler = Assembler::new(0, "call_0", Spelling::GEMMA4);
        let mut out = Events::new();
        for piece in pieces {
            assembler.feed(piece, &mut out);
        }
        if cut {
            assembler.finish(&mut out);
        } else {
            assembler.close(CLOSE, &mut out);
        }
        out.drain()
    }

    const CALL: &str = concat!(
        "call:get_weather{city:<|\"|>Paris, \"la\" ville\n<|\"|>,days:3,metric:true,",
        "options:{tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],none:null,ratio:-0.5},empty:[]}"
    );

    #[test]
    fn a_member_that_follows_a_value_without_a_separator_keeps_its_first_byte() {
        let cases = [
            (
                "call:f{a:<|\"|>x<|\"|>coconut<|\"|>,b:1}",
                r#"{"a": "x", "coconut<|\"|>,b": 1}"#,
            ),
            ("call:f{a:<|\"|>x<|\"|>  coconut}", r#"{"a": "x"}"#),
            ("call:f{a:<|\"|>x<|\"|>:2}", r#"{"a": "x"}"#),
            ("call:f{:2}", "{}"),
            ("call:f{a:[<|\"|>x<|\"|>y]}", r#"{"a": ["x", "y"]}"#),
        ];
        for (text, expected) in cases {
            let whole = run(&[text], false);
            assert_eq!(bytes(&whole), format!("{text}{CLOSE}"), "{text:?}: whole");
            assert_eq!(arguments(&whole), expected, "{text:?}");
            assert!(
                serde_json::from_str::<serde_json::Value>(&arguments(&whole)).is_ok(),
                "{text:?}: a valid object"
            );
            let per_char: Vec<&str> = text
                .char_indices()
                .map(|(i, c)| &text[i..i + c.len_utf8()])
                .collect();
            let in_pieces = run(&per_char, false);
            assert_eq!(
                bytes(&in_pieces),
                format!("{text}{CLOSE}"),
                "{text:?}: in pieces"
            );
            assert_eq!(arguments(&in_pieces), expected, "{text:?}: in pieces");
            assert_eq!(
                malformed(&in_pieces),
                malformed(&whole),
                "{text:?}: in pieces"
            );
        }
    }

    #[test]
    fn a_missing_value_before_a_comma_reads_on_however_the_bytes_are_cut() {
        let text = "call:f{a:,<|\"|>X<|\"|>}";
        let whole = run(&[text], false);
        let per_char: Vec<&str> = text
            .char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect();
        let in_pieces = run(&per_char, false);
        assert_eq!(bytes(&whole), format!("{text}{CLOSE}"));
        assert_eq!(bytes(&in_pieces), format!("{text}{CLOSE}"));
        assert_eq!(arguments(&whole), "{}");
        assert_eq!(
            malformed(&whole),
            vec![
                ("a:".to_string(), MalformedReason::KeyWithoutAValue),
                (",".to_string(), MalformedReason::KeyWithoutAValue),
                ("<|\"|>X<|\"|>}".to_string(), MalformedReason::KeyCutShort),
            ]
        );
        assert_eq!(whole, in_pieces, "the same events");
    }

    #[test]
    fn a_member_without_a_value_is_reported_and_nothing_of_it_is_written() {
        let reported = |events: &[Event], reason: MalformedReason| -> String {
            malformed(events)
                .iter()
                .filter(|(_, why)| *why == reason)
                .map(|(text, _)| text.as_str())
                .collect()
        };
        let made_up = |events: &[Event]| -> bool {
            events.iter().any(|event| {
                matches!(
                    event,
                    Event::ToolCallArguments { json, source, .. }
                        if json.ends_with("\"\"") && source.text.trim().is_empty()
                )
            })
        };
        for (output, expected, bytes_reported) in [
            ("call:f{city:,days:3}", r#"{"days": 3}"#, "city:,"),
            ("call:f{city:}", "{}", "city:"),
            ("call:f{a:1,city: ,b:2}", r#"{"a": 1, "b": 2}"#, "city: ,"),
            ("call:f{a:1,city:}", r#"{"a": 1}"#, "city:"),
            (
                "call:f{a:{x:},b:[1,,2]}",
                r#"{"a": {}, "b": [1, 2]}"#,
                "x:,",
            ),
            ("call:f{a:[,<|\"|>x<|\"|>]}", r#"{"a": ["x"]}"#, ","),
            ("call:f{a:<|\"|><|\"|>,b:1}", r#"{"a": "", "b": 1}"#, ""),
        ] {
            let per_char: Vec<&str> = output
                .char_indices()
                .map(|(i, c)| &output[i..i + c.len_utf8()])
                .collect();
            for (pieces, how) in [(&[output][..], "whole"), (&per_char[..], "per character")] {
                let events = run(pieces, false);
                assert_eq!(arguments(&events), expected, "{output:?} {how}");
                assert!(
                    serde_json::from_str::<serde_json::Value>(&arguments(&events)).is_ok(),
                    "{output:?} {how}: a valid object"
                );
                assert_eq!(
                    reported(&events, MalformedReason::KeyWithoutAValue),
                    bytes_reported,
                    "{output:?} {how}"
                );
                assert!(
                    malformed(&events)
                        .iter()
                        .all(|(_, why)| *why == MalformedReason::KeyWithoutAValue),
                    "{output:?} {how}: {events:?}"
                );
                assert!(!made_up(&events), "{output:?} {how}: {events:?}");
                assert_eq!(
                    bytes(&events),
                    format!("{output}{CLOSE}"),
                    "{output:?} {how}"
                );
            }
        }
        for (output, expected, bytes_skipped) in [
            ("call:f{:,a:1}", r#"{"a": 1}"#, ":,"),
            ("call:f{:{x:},a:1}", r#"{"a": 1}"#, ":{x:},"),
            ("call:f{:{:1},a:2}", r#"{"a": 2}"#, ":{:1},"),
        ] {
            let per_char: Vec<&str> = output
                .char_indices()
                .map(|(i, c)| &output[i..i + c.len_utf8()])
                .collect();
            for (pieces, how) in [(&[output][..], "whole"), (&per_char[..], "per character")] {
                let events = run(pieces, false);
                assert_eq!(arguments(&events), expected, "{output:?} {how}");
                assert_eq!(
                    reported(&events, MalformedReason::EmptyKey),
                    bytes_skipped,
                    "{output:?} {how}"
                );
                assert!(
                    malformed(&events)
                        .iter()
                        .all(|(_, why)| *why == MalformedReason::EmptyKey),
                    "{output:?} {how}: {events:?}"
                );
                assert_eq!(
                    bytes(&events),
                    format!("{output}{CLOSE}"),
                    "{output:?} {how}"
                );
            }
        }
    }

    #[test]
    fn function_gemmas_spelling_reads_escape_strings_and_none_as_null() {
        let output =
            "call:save_note{body:<escape>Line one\nLine two with \"quotes\" and a backslash \
                      \\<escape>,meta:{nested:{deep:[1,2.5,true,None]}},tags:[<escape>a<escape>,\
                      <escape>b<escape>],title:<escape>Plan<escape>}";
        let mut assembler = Assembler::new(0, "call_0", Spelling::FUNCTION_GEMMA);
        let mut out = Events::new();
        assembler.feed(output, &mut out);
        assembler.close("<end_function_call>", &mut out);
        let events = out.drain();
        assert_eq!(bytes(&events), format!("{output}<end_function_call>"));
        assert_eq!(
            arguments(&events),
            "{\"body\": \"Line one\\nLine two with \\\"quotes\\\" and a backslash \\\\\", \
             \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}, \"tags\": [\"a\", \"b\"], \
             \"title\": \"Plan\"}"
        );
        let mut assembler = Assembler::new(0, "call_0", Spelling::FUNCTION_GEMMA);
        let mut out = Events::new();
        for piece in ["call:f{a:null,b:<esc", "ape>x<escape>}"] {
            assembler.feed(piece, &mut out);
        }
        assembler.close("<end_function_call>", &mut out);
        assert_eq!(arguments(&out.drain()), "{\"a\": \"null\", \"b\": \"x\"}");
    }

    #[test]
    fn a_rendered_call_gives_its_name_its_arguments_as_json_and_every_byte() {
        let events = run(&[CALL], false);
        assert_eq!(bytes(&events), format!("{CALL}{CLOSE}"));
        assert!(matches!(
            &events[0],
            Event::ToolCallStart { index: 0, name, source, .. }
                if name == "get_weather" && source.text == "call:get_weather{"
        ));
        assert_eq!(
            arguments(&events),
            concat!(
                r#"{"city": "Paris, \"la\" ville\n", "days": 3, "metric": true, "#,
                r#""options": {"tags": ["a", "b"], "none": null, "ratio": -0.5}, "empty": []}"#
            )
        );
        assert!(matches!(
            events.last(),
            Some(Event::ToolCallEnd { source, .. }) if source.text == CLOSE
        ));
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn the_call_reads_the_same_however_the_bytes_are_cut() {
        let whole = run(&[CALL], false);
        let expected = arguments(&whole);
        let boundaries: Vec<usize> = CALL.char_indices().map(|(at, _)| at).collect();
        for &at in &boundaries[1..] {
            let events = run(&[&CALL[..at], &CALL[at..]], false);
            assert_eq!(bytes(&events), format!("{CALL}{CLOSE}"), "cut at {at}");
            assert_eq!(arguments(&events), expected, "cut at {at}");
            assert!(malformed(&events).is_empty(), "cut at {at}");
        }
        let one_by_one: Vec<&str> = CALL
            .char_indices()
            .map(|(at, c)| &CALL[at..at + c.len_utf8()])
            .collect();
        let events = run(&one_by_one, false);
        assert_eq!(arguments(&events), expected);
        assert_eq!(bytes(&events), format!("{CALL}{CLOSE}"));
    }

    #[test]
    fn a_string_streams_as_its_pieces_arrive() {
        let events = run(
            &[
                "call:f{patch:<|\"|>diff --git",
                " a/x\n+if a < b",
                "<|\"|>}",
            ],
            false,
        );
        let fragments: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } if !json.is_empty() => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(
            fragments,
            [
                "{",
                "\"patch\": ",
                "\"",
                "diff --git",
                " a/x\\n+if a < b",
                "\"",
                "}"
            ]
        );
    }

    #[test]
    fn no_arguments_is_an_empty_object_and_a_cut_stream_closes_nothing() {
        let none = run(&["call:ping{}"], false);
        assert_eq!(arguments(&none), "{}");
        assert!(malformed(&none).is_empty());
        let cut = run(&["call:f{tags:[<|\"|>a<|\"|>,"], true);
        assert_eq!(arguments(&cut), r#"{"tags": ["a""#);
        assert_eq!(
            malformed(&cut),
            vec![(String::new(), MalformedReason::UnterminatedRegion)]
        );
        assert!(cut.iter().any(
            |event| matches!(event, Event::ToolCallEnd { source, .. } if source.text.is_empty())
        ));
        let cut_in_key = run(&["call:f{ci"], true);
        assert_eq!(arguments(&cut_in_key), "{");
        assert_eq!(bytes(&cut_in_key), "call:f{ci");
        assert!(cut_in_key.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if text.text == "ci"
        )));
    }

    #[test]
    fn a_member_without_a_key_is_reported_and_nothing_of_it_is_written() {
        let skipped = |events: &[Event]| -> String {
            malformed(events)
                .iter()
                .filter(|(_, why)| *why == MalformedReason::EmptyKey)
                .map(|(text, _)| text.as_str())
                .collect()
        };
        for (output, expected, bytes_skipped) in [
            ("call:f{:1,a:2}", r#"{"a": 2}"#, ":1,"),
            (
                "call:f{a:2,:<|\"|>x<|\"|>}",
                r#"{"a": 2}"#,
                ":<|\"|>x<|\"|>",
            ),
            (
                "call:f{:{x:[1,<|\"|>y<|\"|>]},a:2}",
                r#"{"a": 2}"#,
                ":{x:[1,<|\"|>y<|\"|>]},",
            ),
            ("call:f{:[1,2]}", "{}", ":[1,2]"),
            ("call:f{:{:1},a:2}", r#"{"a": 2}"#, ":{:1},"),
            ("call:f{:{:1,b:2},a:2}", r#"{"a": 2}"#, ":{:1,b:2},"),
        ] {
            let per_char: Vec<&str> = output
                .char_indices()
                .map(|(i, c)| &output[i..i + c.len_utf8()])
                .collect();
            for (pieces, how) in [(&[output][..], "whole"), (&per_char[..], "per character")] {
                let events = run(pieces, false);
                assert_eq!(arguments(&events), expected, "{output:?} {how}");
                assert_eq!(skipped(&events), bytes_skipped, "{output:?} {how}");
                assert!(
                    malformed(&events)
                        .iter()
                        .all(|(_, why)| *why == MalformedReason::EmptyKey),
                    "{output:?} {how}: {events:?}"
                );
                assert_eq!(
                    bytes(&events),
                    format!("{output}{CLOSE}"),
                    "{output:?} {how}"
                );
            }
        }
        for (output, cut) in [
            ("call:f{:<|\"|>te", false),
            ("call:f{:<|\"|>te", true),
            ("call:f{:{x:", false),
            ("call:f{:{x:", true),
            ("call:f{:{:1", false),
            ("call:f{:{:1", true),
        ] {
            let events = run(&[output], cut);
            assert_eq!(
                arguments(&events),
                if cut { "{" } else { "{}" },
                "{output:?} cut {cut}"
            );
            assert_eq!(
                skipped(&events),
                &output["call:f{".len()..],
                "{output:?} cut {cut}"
            );
            let others: Vec<(String, MalformedReason)> = malformed(&events)
                .into_iter()
                .filter(|(_, why)| *why != MalformedReason::EmptyKey)
                .collect();
            assert_eq!(
                others,
                if cut {
                    vec![(String::new(), MalformedReason::UnterminatedRegion)]
                } else {
                    Vec::new()
                },
                "{output:?} cut {cut}: {events:?}"
            );
        }
    }

    #[test]
    fn a_string_cut_by_the_calls_end_stays_open_and_nothing_is_made_up() {
        for (output, expected) in [
            ("call:get_weather{city:<|\"|>Par", r#"{"city": "Par"#),
            ("call:f{tags:[<|\"|>a<|\"|>,<|\"|>b", r#"{"tags": ["a", "b"#),
            ("call:f{city:<|\"|>", r#"{"city": ""#),
        ] {
            let closed = run(&[output], false);
            assert_eq!(arguments(&closed), expected, "{output:?}");
            assert_eq!(
                malformed(&closed),
                vec![(String::new(), MalformedReason::ValueCutShort)],
                "{output:?}"
            );
            assert!(
                matches!(
                    &closed[closed.len() - 2..],
                    [Event::Malformed { .. }, Event::ToolCallEnd { source, .. }]
                        if source.text == CLOSE
                ),
                "{output:?}: {closed:?}"
            );
            assert_eq!(bytes(&closed), format!("{output}{CLOSE}"));
            let cut = run(&[output], true);
            assert_eq!(arguments(&cut), expected, "{output:?} cut");
            assert!(
                matches!(
                    &cut[cut.len() - 2..],
                    [
                        Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                        Event::ToolCallEnd { source, .. }
                    ] if text.text.is_empty() && source.text.is_empty()
                ),
                "{output:?} cut: {cut:?}"
            );
            assert_eq!(bytes(&cut), output, "{output:?} cut");
        }
        let held = run(&["call:f{city:<|\"|>Par<|"], false);
        assert_eq!(arguments(&held), r#"{"city": "Par<|"#);
        assert_eq!(
            malformed(&held),
            vec![(String::new(), MalformedReason::ValueCutShort)]
        );
        let held = run(&["call:f{city:<|\"|>Par<|"], true);
        assert_eq!(arguments(&held), r#"{"city": "Par<|"#);
        assert_eq!(
            malformed(&held),
            vec![(String::new(), MalformedReason::UnterminatedRegion)]
        );
        let whole = run(&["call:f{city:<|\"|>Paris<|\"|>"], false);
        assert_eq!(arguments(&whole), r#"{"city": "Paris"}"#);
        assert!(malformed(&whole).is_empty());
    }

    #[test]
    fn a_member_cut_before_its_value_is_reported_and_nothing_is_made_up() {
        let closed = run(&["call:get_weather{city:"], false);
        assert_eq!(arguments(&closed), "{}");
        assert_eq!(
            malformed(&closed),
            vec![("city:".to_string(), MalformedReason::ValueCutShort)]
        );
        assert!(
            matches!(
                &closed[closed.len() - 3..],
                [
                    Event::Malformed { .. },
                    Event::ToolCallArguments { json, .. },
                    Event::ToolCallEnd { source, .. }
                ] if json == "}" && source.text == CLOSE
            ),
            "{closed:?}"
        );
        assert_eq!(bytes(&closed), format!("call:get_weather{{city:{CLOSE}"));
        let second = run(&["call:get_weather{city:<|\"|>Paris<|\"|>,days:"], false);
        assert_eq!(arguments(&second), r#"{"city": "Paris"}"#);
        assert_eq!(
            malformed(&second),
            vec![("days:".to_string(), MalformedReason::ValueCutShort)]
        );
        let spaced = run(&["call:get_weather{city: "], false);
        assert_eq!(arguments(&spaced), "{}");
        assert_eq!(
            malformed(&spaced),
            vec![("city: ".to_string(), MalformedReason::ValueCutShort)]
        );
        let cut = run(&["call:get_weather{city:"], true);
        assert_eq!(arguments(&cut), r#"{"city": "#);
        assert_eq!(
            malformed(&cut),
            vec![(String::new(), MalformedReason::UnterminatedRegion)]
        );
        assert_eq!(bytes(&cut), "call:get_weather{city:");
        for (output, closed, open) in [
            ("call:f{tags:[", r#"{"tags": []}"#, r#"{"tags": ["#),
            ("call:f{a:1,", r#"{"a": 1}"#, r#"{"a": 1"#),
            ("call:f{", "{}", "{"),
        ] {
            let events = run(&[output], false);
            assert_eq!(arguments(&events), closed, "{output:?}");
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Event::Malformed { .. })),
                "{output:?}: {events:?}"
            );
            let events = run(&[output], true);
            assert_eq!(arguments(&events), open, "{output:?} cut");
            assert_eq!(
                malformed(&events),
                vec![(String::new(), MalformedReason::UnterminatedRegion)],
                "{output:?} cut"
            );
        }
    }

    #[test]
    fn nesting_past_the_prefix_parsers_bound_is_reported_from_the_bracket_that_passes_it() {
        let deep = |levels: usize| {
            format!(
                "call:f{{days:{}1{}}}",
                "[".repeat(levels),
                "]".repeat(levels)
            )
        };
        let within = deep(DEEPEST - 1);
        for cut in [false, true] {
            let events = run(&[&within], cut);
            let json = arguments(&events);
            assert!(
                PartialJson::default().parse(&json, false).is_ok(),
                "cut {cut}: {json}"
            );
            assert!(
                !events.iter().any(|e| matches!(e, Event::Malformed { .. })),
                "cut {cut}"
            );
        }
        let objects = |levels: usize| {
            format!(
                "call:f{{{}a:1{}}}",
                "a:{".repeat(levels),
                "}".repeat(levels)
            )
        };
        let within_objects = objects(DEEPEST - 1);
        let events = run(&[&within_objects], false);
        assert!(PartialJson::default()
            .parse(&arguments(&events), false)
            .is_ok());
        assert!(!events.iter().any(|e| matches!(e, Event::Malformed { .. })));
        let past_objects = objects(DEEPEST);
        for cut in [false, true] {
            let events = run(&[&past_objects], cut);
            let json = arguments(&events);
            assert!(
                PartialJson::default().parse(&json, false).is_ok(),
                "objects cut {cut}: a prefix the parser takes: {json}"
            );
            let written = format!("{{{}", "\"a\": {".repeat(DEEPEST - 1));
            assert_eq!(
                json,
                if cut {
                    written.clone()
                } else {
                    format!("{written}{}", "}".repeat(DEEPEST))
                },
                "objects cut {cut}: the refused member not written; the objects close whole at \
                 the marker and stay open at the stream's end"
            );
            let reported: String = events
                .iter()
                .filter_map(|e| match e {
                    Event::Malformed {
                        text,
                        why: MalformedReason::InvalidArguments,
                    } => Some(&*text.text),
                    _ => None,
                })
                .collect();
            assert_eq!(
                reported,
                format!("a:{{a:1{}}}", "}".repeat(DEEPEST)),
                "objects cut {cut}: from the refused member's key to the object's own close"
            );
        }
        let past = deep(DEEPEST);
        let per_char: Vec<&str> = past
            .char_indices()
            .map(|(i, c)| &past[i..i + c.len_utf8()])
            .collect();
        for (how, pieces) in [("whole", vec![past.as_str()]), ("per character", per_char)] {
            for cut in [false, true] {
                let events = run(&pieces, cut);
                let json = arguments(&events);
                assert!(
                    PartialJson::default().parse(&json, false).is_ok(),
                    "{how} cut {cut}: the fragments stay a value the prefix parser takes: {json}"
                );
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&json).is_ok(),
                    !cut,
                    "{how} cut {cut}: the marker closes what is open, the stream's end does \
                     not: {json}"
                );
                let reported: String = events
                    .iter()
                    .filter_map(|e| match e {
                        Event::Malformed {
                            text,
                            why: MalformedReason::InvalidArguments,
                        } => Some(&*text.text),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    reported,
                    format!("[1{}}}", "]".repeat(DEEPEST)),
                    "{how} cut {cut}: from the bracket past the bound to the object's own close"
                );
                assert_eq!(
                    bytes(&events),
                    if cut {
                        past.clone()
                    } else {
                        format!("{past}{CLOSE}")
                    },
                    "{how} cut {cut}"
                );
            }
        }
        let skipped = format!(
            "call:f{{:{}1{},b:1}}",
            "[".repeat(DEEPEST + 8),
            "]".repeat(DEEPEST + 8)
        );
        for cut in [false, true] {
            let events = run(&[&skipped], cut);
            assert_eq!(arguments(&events), "{\"b\": 1}", "skipped cut {cut}");
            assert!(
                malformed(&events)
                    .iter()
                    .all(|(_, why)| *why == MalformedReason::EmptyKey),
                "skipped cut {cut}: {:?}",
                malformed(&events)
            );
            assert_eq!(
                bytes(&events),
                if cut {
                    skipped.clone()
                } else {
                    format!("{skipped}{CLOSE}")
                },
                "skipped cut {cut}"
            );
        }
    }

    #[test]
    fn what_is_not_a_call_is_reported_and_so_is_text_after_the_object() {
        let not = run(&["hello{x:1}"], false);
        assert!(!not
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { .. })));
        assert_eq!(bytes(&not), format!("hello{{x:1}}{CLOSE}"));
        assert_eq!(malformed(&not)[0].1, MalformedReason::TextBetweenCalls);
        for pieces in [&["call:f{x:1} trailing"][..], &["call:f{x:1} ", "trailing"]] {
            let tail = run(pieces, false);
            assert_eq!(arguments(&tail), r#"{"x": 1}"#);
            assert_eq!(
                malformed(&tail),
                vec![(
                    "trailing".to_string(),
                    MalformedReason::TextAfterTheArguments
                )]
            );
            assert!(tail.iter().any(|event| matches!(
                event,
                Event::Dropped { text, why: DropReason::Wrapper } if text.text == " "
            )));
            assert_eq!(bytes(&tail), format!("call:f{{x:1}} trailing{CLOSE}"));
        }
    }

    #[test]
    fn text_after_the_object_keeps_the_models_whitespace_between_its_words() {
        let text = "call:f{x:1} please note this and that ";
        let words = |events: &[Event]| -> Vec<(String, MalformedReason)> { malformed(events) };
        let dropped = |events: &[Event]| -> Vec<String> {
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
        };
        let expected: Vec<(String, MalformedReason)> =
            ["please", " note", " this", " and", " that"]
                .into_iter()
                .map(|word| (word.to_string(), MalformedReason::TextAfterTheArguments))
                .collect();
        let whole = run(&[text], false);
        assert_eq!(bytes(&whole), format!("{text}{CLOSE}"));
        assert_eq!(arguments(&whole), r#"{"x": 1}"#);
        assert_eq!(words(&whole), expected);
        assert_eq!(dropped(&whole), [" ", " "]);
        for cut in 1..text.len() {
            let events = run(&[&text[..cut], &text[cut..]], false);
            assert_eq!(bytes(&events), format!("{text}{CLOSE}"), "cut at {cut}");
            assert_eq!(
                words(&events)
                    .iter()
                    .map(|(word, _)| word.as_str())
                    .collect::<String>(),
                "please note this and that",
                "cut at {cut}"
            );
            assert_eq!(dropped(&events), [" ", " "], "cut at {cut}");
        }
        let pieces: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let events = run(&refs, false);
        assert_eq!(bytes(&events), format!("{text}{CLOSE}"));
        assert_eq!(dropped(&events), [" ", " "]);
        assert_eq!(
            words(&events)
                .iter()
                .map(|(word, _)| word.as_str())
                .collect::<String>(),
            "please note this and that"
        );
        let events = run(&["call:f{x:1} please note "], true);
        assert_eq!(bytes(&events), "call:f{x:1} please note ");
        assert_eq!(words(&events), expected[..2].to_vec());
        assert_eq!(dropped(&events), [" ", " "]);
        assert!(events
            .iter()
            .any(|event| matches!(event, Event::ToolCallEnd { .. })));
    }

    #[test]
    fn a_header_that_is_no_call_says_which_shape_it_saw() {
        for (text, why) in [
            ("hello{x:1}", MalformedReason::TextBetweenCalls),
            ("call:{x:1}", MalformedReason::CallWithoutName),
            (
                "call:get weather{x:1}",
                MalformedReason::TextWhereTheNameShouldBe,
            ),
            ("call:", MalformedReason::CallWithoutName),
            ("call:get_weather", MalformedReason::NameWithoutACall),
        ] {
            let reasons = malformed(&run(&[text], false));
            assert_eq!(reasons[0].1, why, "{text:?}");
            assert_eq!(
                reasons.last().map(|(_, why)| *why),
                Some(MalformedReason::BlockWithoutACompleteCall),
                "{text:?}: the close with no call started"
            );
        }
    }

    #[test]
    fn a_bare_value_that_is_no_literal_is_kept_as_a_string() {
        let events = run(&["call:f{mode:fast,n:12}"], false);
        assert_eq!(arguments(&events), r#"{"mode": "fast", "n": 12}"#);
    }

    #[test]
    fn a_member_the_stream_end_cuts_leaves_as_the_calls_own_bytes_and_nothing_closes() {
        let cases: [(&str, &str, &[&str]); 25] = [
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:1",
                r#"{"artist": "Taylor", "n": 1"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:12",
                r#"{"artist": "Taylor", "n": 12"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:tr",
                r#"{"artist": "Taylor", "n": tr"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:-1",
                r#"{"artist": "Taylor", "n": -1"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:-",
                r#"{"artist": "Taylor", "n": -"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:nu",
                r#"{"artist": "Taylor", "n": nu"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:hel",
                r#"{"artist": "Taylor", "n": "hel"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:True",
                r#"{"artist": "Taylor", "n": "True"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:None",
                r#"{"artist": "Taylor", "n": "None"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:'ab",
                r#"{"artist": "Taylor", "n": "'ab"#,
                &[],
            ),
            ("call:play{city:\"Par", r#"{"city": "\"Par"#, &[]),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n:",
                r#"{"artist": "Taylor", "n": "#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n: ",
                r#"{"artist": "Taylor", "n": "#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,n",
                r#"{"artist": "Taylor""#,
                &["n"],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,",
                r#"{"artist": "Taylor""#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>",
                r#"{"artist": "Taylor""#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|> ",
                r#"{"artist": "Taylor""#,
                &[" "],
            ),
            ("call:play{artist:<|\"|>Tay", r#"{"artist": "Tay"#, &[]),
            ("call:play{artist:<|\"|>Tay<|", r#"{"artist": "Tay<|"#, &[]),
            ("call:play{artist:<|\"", r#"{"artist": "#, &["<|\""]),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,prefs:{size:<|\"|>lar",
                r#"{"artist": "Taylor", "prefs": {"size": "lar"#,
                &[],
            ),
            (
                "call:play{artist:<|\"|>Taylor<|\"|>,prefs:{size:2",
                r#"{"artist": "Taylor", "prefs": {"size": 2"#,
                &[],
            ),
            (
                "call:play{tags:[<|\"|>a<|\"|>,1",
                r#"{"tags": ["a", 1"#,
                &[],
            ),
            ("call:play{tags:[", r#"{"tags": ["#, &[]),
            ("call:play{", "{", &[]),
        ];
        for (call, expected, wrapping) in cases {
            let characters: Vec<&str> = call
                .char_indices()
                .map(|(at, c)| &call[at..at + c.len_utf8()])
                .collect();
            for (how, pieces) in [("whole", vec![call]), ("by character", characters)] {
                let events = run(&pieces, true);
                assert_eq!(bytes(&events), call, "{call:?} {how}");
                assert_eq!(arguments(&events), expected, "{call:?} {how}: {events:?}");
                // The contract of every fragment: the arguments so far are a strict prefix of a
                // JSON value, one `serde_json` reads whole or stops reading only at its end.
                let strict_prefix = match serde_json::from_str::<serde_json::Value>(expected) {
                    Ok(_) => true,
                    Err(error) => error.is_eof(),
                };
                assert!(
                    strict_prefix,
                    "{call:?}: no JSON value begins with {expected:?}"
                );
                assert_eq!(
                    malformed(&events),
                    vec![(String::new(), MalformedReason::UnterminatedRegion)],
                    "{call:?} {how}: {events:?}"
                );
                let ended = events
                    .iter()
                    .position(|event| matches!(event, Event::ToolCallEnd { .. }))
                    .expect("the call ends");
                assert!(
                    matches!(
                        &events[ended - 1..],
                        [Event::Malformed { .. }, Event::ToolCallEnd { source, .. }]
                            | [
                                Event::Malformed { .. },
                                Event::ToolCallEnd { source, .. },
                                Event::Dropped { why: DropReason::Wrapper, .. }
                            ] if source.text.is_empty()
                    ),
                    "{call:?} {how}: {events:?}"
                );
                let dropped_after_the_start: Vec<&str> = events
                    .iter()
                    .skip_while(|event| !matches!(event, Event::ToolCallStart { .. }))
                    .filter_map(|event| match event {
                        Event::Dropped { text, .. } => Some(&*text.text),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    dropped_after_the_start, wrapping,
                    "{call:?} {how}: {events:?}"
                );
            }
        }
        let closed = run(&["call:play{artist:<|\"|>Taylor<|\"|>} "], true);
        assert_eq!(arguments(&closed), r#"{"artist": "Taylor"}"#);
        assert!(malformed(&closed).is_empty(), "{closed:?}");
        let function_gemma = |call: &str| {
            let mut assembler = Assembler::new(0, "call_0", Spelling::FUNCTION_GEMMA);
            let mut out = Events::new();
            assembler.feed(call, &mut out);
            assembler.finish(&mut out);
            arguments(&out.drain())
        };
        assert_eq!(function_gemma("call:f{n:No"), r#"{"n": nu"#);
        assert_eq!(function_gemma("call:f{n:nul"), r#"{"n": "nul"#);
        assert_eq!(function_gemma("call:f{n:null"), r#"{"n": "null"#);
        assert_eq!(function_gemma("call:f{n:True"), r#"{"n": "True"#);
        assert_eq!(function_gemma("call:f{n:tr"), r#"{"n": tr"#);
        assert_eq!(function_gemma("call:f{n:"), r#"{"n": "#);
        let null = run(&["call:f{n:nul"], true);
        assert_eq!(arguments(&null), r#"{"n": nul"#, "{null:?}");
        let rejected = run(&["cal:x{ hello  "], true);
        assert_eq!(bytes(&rejected), "cal:x{ hello  ");
        assert!(
            !rejected.iter().any(|event| matches!(
                event,
                Event::Malformed {
                    why: MalformedReason::UnterminatedRegion,
                    ..
                }
            )),
            "{rejected:?}"
        );
        assert!(
            rejected.iter().any(|event| matches!(
                event,
                Event::Dropped { text, why: DropReason::Wrapper } if text.text == "  "
            )),
            "{rejected:?}"
        );
        let header = run(&["call:pl"], true);
        assert_eq!(
            malformed(&header),
            vec![("call:pl".to_string(), MalformedReason::UnterminatedRegion)]
        );
        assert!(!header
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { .. })));
    }

    #[test]
    fn a_hold_has_read_all_it_holds() {
        for (call, unit) in [
            ("call:", "a"),
            ("call:f{", "a"),
            ("call:f{ k:", "1"),
            ("call:f{", " "),
            ("call:f{k:", " "),
            ("call:f{k:[]", " "),
            ("call:f{}x", " "),
        ] {
            let mut assembler = Assembler::new(0, "call_0", Spelling::GEMMA4);
            let mut out = Events::new();
            assembler.feed(call, &mut out);
            for _ in 0..3 {
                assembler.feed(unit, &mut out);
                assert!(assembler.carried.ends_with(unit), "{call:?}: held");
                assert_eq!(
                    assembler.blank + assembler.searched,
                    assembler.carried.len() - assembler.key.unwrap_or(0),
                    "{call:?} and {unit:?}: {assembler:?}"
                );
            }
        }
    }

    #[test]
    fn a_search_goes_on_from_where_the_last_one_stopped() {
        let mut assembler = Assembler::new(0, "call_0", Spelling::GEMMA4);
        assert_eq!(
            assembler.search("ab", |unsearched| unsearched.find('{')),
            None
        );
        let found = assembler.search("ab{", |unsearched| {
            assert_eq!(unsearched, "{");
            unsearched.find('{')
        });
        assert_eq!(found, Some(2));
        assert_eq!(assembler.blank(" \n"), 2);
        assert_eq!(assembler.blank(" \n\t x"), 4);
    }
}
