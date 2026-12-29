//! Turns the tagged calls of one block (`<function=NAME>`, `<parameter=KEY>`) into tool-call
//! events; the engines' parsers read every function block in one region as a call, and so does
//! this.

use std::borrow::Cow;

use crate::{
    event::{runs, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    ids::CallIds,
    markers::Scanner,
    tagged::{
        end_cut_call, held_text,
        value::{json, Kind, NULL_WORDS},
        TaggedAssembler,
    },
    Declared,
};

const FUNCTION_OPEN: usize = 0;
const PARAMETER_OPEN: usize = 1;
const PARAMETER_CLOSE: usize = 2;
const FUNCTION_CLOSE: usize = 3;
/// The four tags of the syntax: a function's opening up to its name, a parameter's opening up to
/// its key, a parameter's close, a function's close.
pub const TAGS: [&str; 4] = ["<function=", "<parameter=", "</parameter>", "</function>"];

/// How a family's template writes a value that is not a string. Qwen 3.5, Qwen3-Coder and their
/// kin write an object or a list as JSON (`tojson`) and a boolean or null as Python's word
/// (`True`, `None`); Seed-OSS writes every value with Python's `str`, an object or a list as its
/// repr (`{'size': 'large'}`). The grammar pins an object's or a list's shape only under `Json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spelling {
    Json,
    Python,
}

/// `OwnLine`: the template writes a newline after `<parameter=KEY>` and one before `</parameter>`,
/// which the assembler takes away; under `Direct` a value's final newline is the value's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    OwnLine,
    Direct,
}

/// The events of one block's tool calls, from the bytes of their tags.
#[derive(Clone, Debug)]
pub struct Assembler {
    index: u32,
    ids: CallIds,
    scanner: Scanner,
    carried: String,
    stage: Stage,
    function: Option<String>,
    written: u32,
    ended: bool,
    placement: Placement,
    released: bool,
    /// Whether the syntax refused bytes inside the started call: such a call is no whole call, and
    /// nothing is made up for its close.
    refused: bool,
    scratch: Events<'static>,
}

#[derive(Clone, Debug)]
enum Stage {
    Opening,
    FunctionName { start: usize },
    Between,
    ParameterName { start: usize },
    Value(ValueState),
    AfterCall,
}

#[derive(Clone, Debug)]
struct ValueState {
    key: String,
    kind: Option<Kind>,
    leading: bool,
    mode: Mode,
}

#[derive(Clone, Debug)]
enum Mode {
    Streaming { held_newline: bool, wrote: bool },
    Whole { start: usize },
    Undecided { start: usize },
}

impl Assembler {
    /// An assembler for the block's calls, the first at `index` and their ids counting from `ids`,
    /// reading the values where the family's template puts them.
    pub fn new(index: u32, ids: CallIds, placement: Placement) -> Self {
        Self {
            index,
            ids,
            scanner: Scanner::new(TAGS),
            carried: String::new(),
            stage: Stage::Opening,
            scratch: Events::new(),
            function: None,
            written: 0,
            ended: false,
            placement,
            released: false,
            refused: false,
        }
    }

    /// Whether a call has started, that is, whether `ToolCallStart` has been pushed.
    pub fn started(&self) -> bool {
        self.function.is_some()
    }

    /// Returns how many bytes were taken: all of them, since the block's closing marker is the
    /// format's to read.
    pub fn feed<'d>(&mut self, bytes: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize {
        let scanned = self.scanner.feed(bytes);
        for piece in scanned.pieces_of_delta() {
            self.take(piece, declared, out);
        }
        self.scanner.reclaim(scanned);
        bytes.len()
    }

    /// The model ended the block before `</function>`: a call read whole gets its object closed,
    /// and a name, a tag or a value cut short is refused ([`refuse`](super::refuse)).
    pub fn close(mut self, out: &mut Events) {
        self.close_open_string(MalformedReason::OpenAtTheMarker, out);
        let held = self.held_tag();
        if matches!(self.stage, Stage::AfterCall) {
            self.carried.push_str(&held);
            self.report_tag(MalformedReason::TagCutShort, out);
            return;
        }
        if !self.started() {
            self.carried.push_str(&held);
            if matches!(self.stage, Stage::Opening) {
                self.leftover(MalformedReason::CallWithoutFunctionTag, out);
            } else {
                self.report_tag(MalformedReason::ClosedBeforeTheName, out);
            }
            return;
        }
        if matches!(self.stage, Stage::Between) {
            if held.is_empty() {
                self.close_object_if_whole(out);
            } else {
                self.carried.push_str(&held);
                self.report_tag(MalformedReason::TagCutShort, out);
            }
        } else if self.open_string() {
            self.carried.push_str(&held);
            end_cut_call(self.index, std::mem::take(&mut self.carried), "", out);
            return;
        } else {
            let why = match self.stage {
                Stage::ParameterName { .. } => MalformedReason::KeyCutShort,
                Stage::Value(_) => MalformedReason::ValueCutShort,
                Stage::FunctionName { .. } => MalformedReason::ClosedBeforeTheName,
                // Not reached once the call started; the match stays exhaustive.
                Stage::Opening | Stage::Between | Stage::AfterCall => MalformedReason::TagCutShort,
            };
            self.carried.push_str(&held);
            self.report_tag(why, out);
            self.refused = true;
        }
        out.push(Event::ToolCallEnd {
            index: self.index,
            source: Text::default(),
            ended: CallEnd::Closed,
        });
    }

    /// No more bytes will come, and the call never closed.
    pub fn finish(mut self, out: &mut Events) {
        let held = self.held_tag();
        self.carried.push_str(&held);
        if self.started() {
            end_cut_call(self.index, std::mem::take(&mut self.carried), "", out);
        } else if matches!(self.stage, Stage::AfterCall) {
            self.report_tag(MalformedReason::UnterminatedRegion, out);
        } else {
            self.leftover(MalformedReason::UnterminatedRegion, out);
        }
    }

    /// The stream's stop inside the block: the model's own end of output, not a cut.
    pub fn stop(mut self, as_marker: bool, out: &mut Events) {
        let string_open = self.started() && self.open_string();
        let whole =
            !self.refused && matches!(self.stage, Stage::Between) && self.scanner.held().is_empty();
        let string_closed = self.close_open_string(MalformedReason::OpenAtTheStop, out);
        if !string_closed && !string_open && self.started() && !as_marker && whole {
            super::open_at_the_stop(out);
        }
        self.close(out);
    }

    /// Says whether a string was closed; a string no byte of whose value went out is left open,
    /// since nothing is made up for a value the model never wrote.
    fn close_open_string(&mut self, why: MalformedReason, out: &mut Events) -> bool {
        let written = matches!(
            &self.stage,
            Stage::Value(ValueState {
                mode: Mode::Streaming { wrote: true, .. },
                ..
            })
        );
        if !self.started() || !written {
            return false;
        }
        let held = self.scanner.set_aside();
        if !held.is_empty() {
            self.stream(Cow::Owned(held), out);
        }
        super::left_open(why, out);
        let source = Text::uncounted(std::mem::take(&mut self.carried));
        self.push_fragment("\"".to_string(), source, out);
        self.stage = Stage::Between;
        true
    }

    /// The engine drops this whitespace after the block's last call as the region's wrapping;
    /// taking it from the block keeps the block's ending from saying it again.
    pub fn trailing_whitespace(&mut self) -> String {
        if matches!(self.stage, Stage::AfterCall)
            && !(self.released && !self.scanner.held().is_empty())
        {
            std::mem::take(&mut self.carried)
        } else {
            String::new()
        }
    }

    fn held_tag(&mut self) -> String {
        self.scanner.held().to_string()
    }

    fn idle(&self) -> Stage {
        if self.ended {
            Stage::AfterCall
        } else {
            Stage::Opening
        }
    }

    fn ended(&mut self) {
        self.index += 1;
        self.function = None;
        self.written = 0;
        self.ended = true;
        self.stage = Stage::AfterCall;
        self.released = false;
        self.refused = false;
    }

    fn open_string(&self) -> bool {
        matches!(
            &self.stage,
            Stage::Value(ValueState {
                mode: Mode::Streaming { .. },
                ..
            })
        )
    }

    fn leftover(&mut self, why: MalformedReason, out: &mut Events) {
        let text = std::mem::take(&mut self.carried);
        if !text.is_empty() {
            super::refuse(text, why, out);
            self.released = true;
            self.refused |= self.started();
        }
    }

    fn report_tag(&mut self, why: MalformedReason, out: &mut Events) {
        self.wrapper_before_tag(out);
        self.leftover(why, out);
    }

    fn wrapper_before_tag(&mut self, out: &mut Events) {
        if self.released {
            return;
        }
        let tag_at = self
            .carried
            .char_indices()
            .find(|(_, c)| !c.is_whitespace())
            .map_or(self.carried.len(), |(at, _)| at);
        if tag_at > 0 {
            let space: String = self.carried.drain(..tag_at).collect();
            out.push(Event::Dropped {
                text: Text::uncounted(space),
                why: DropReason::Wrapper,
            });
        }
    }

    fn drop_carried(&mut self, out: &mut Events) {
        crate::event::drop_carried(std::mem::take(&mut self.carried), out);
    }

    fn tag(&mut self, tag: usize, declared: &Declared, out: &mut Events) {
        let bytes = TAGS[tag];
        match self.stage {
            Stage::Opening | Stage::Between | Stage::AfterCall => self.tag_between(tag, out),
            Stage::FunctionName { .. } => {
                self.report_tag(MalformedReason::TagCutShort, out);
                self.stage = if self.started() {
                    Stage::Between
                } else {
                    self.idle()
                };
                self.tag_between(tag, out);
            }
            Stage::ParameterName { .. } => {
                self.report_tag(MalformedReason::TagCutShort, out);
                self.stage = Stage::Between;
                self.tag_between(tag, out);
            }
            Stage::Value(_) if tag == PARAMETER_CLOSE => self.close_value(bytes, out),
            Stage::Value(_) => self.text(bytes, declared, out),
        }
    }

    fn tag_between(&mut self, tag: usize, out: &mut Events) {
        let bytes = TAGS[tag];
        let between = matches!(self.stage, Stage::Between);
        match tag {
            FUNCTION_OPEN => {
                self.carried.push_str(bytes);
                self.stage = Stage::FunctionName {
                    start: self.carried.len(),
                };
            }
            PARAMETER_OPEN if between => {
                self.carried.push_str(bytes);
                self.stage = Stage::ParameterName {
                    start: self.carried.len(),
                };
            }
            FUNCTION_CLOSE if between => {
                self.close_object_if_whole(out);
                out.push(Event::ToolCallEnd {
                    index: self.index,
                    source: Text::uncounted(bytes),
                    ended: CallEnd::Closed,
                });
                self.ended();
            }
            FUNCTION_CLOSE if matches!(self.stage, Stage::Opening) => {
                self.carried.push_str(bytes);
                self.leftover(MalformedReason::CallWithoutFunctionTag, out);
            }
            PARAMETER_CLOSE if between => self.release_stray_close(bytes, out),
            _ => self.release(bytes, MalformedReason::TagOutOfPlace, out),
        }
    }

    fn text<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) {
        match self.stage {
            Stage::Opening | Stage::Between => {
                self.text_between(text, MalformedReason::TextBetweenTags, out);
            }
            Stage::AfterCall => self.text_between(text, MalformedReason::TextBetweenCalls, out),
            Stage::FunctionName { start } => match text.split_once('>') {
                Some((head, rest)) => {
                    self.carried.push_str(head);
                    let name = self.carried[start..].to_string();
                    self.carried.push('>');
                    self.function_named(name, out);
                    self.text(rest, declared, out);
                }
                None => self.carried.push_str(text),
            },
            Stage::ParameterName { start } => match text.split_once('>') {
                Some((head, rest)) => {
                    self.carried.push_str(head);
                    let key = self.carried[start..].to_string();
                    self.carried.push('>');
                    self.parameter_named(key, declared, out);
                    self.text(rest, declared, out);
                }
                None => self.carried.push_str(text),
            },
            Stage::Value(_) => self.value_text(text, out),
        }
    }

    fn text_between(&mut self, text: &str, why: MalformedReason, out: &mut Events) {
        for (run, space) in runs(text) {
            if space {
                self.carried.push_str(run);
            } else {
                self.release(run, why, out);
            }
        }
    }

    fn release(&mut self, text: &str, why: MalformedReason, out: &mut Events) {
        if !self.released {
            self.drop_carried(out);
        }
        self.carried.push_str(text);
        self.leftover(why, out);
    }

    /// Refused like any tag out of its place, but costs the call nothing, since the tag carries no
    /// member the client could lose.
    fn release_stray_close(&mut self, bytes: &str, out: &mut Events) {
        let whole = !self.refused;
        self.release(bytes, MalformedReason::TagOutOfPlace, out);
        self.refused = !whole;
    }

    fn function_named(&mut self, name: String, out: &mut Events) {
        if name.is_empty() {
            self.report_tag(MalformedReason::EmptyName, out);
            self.stage = if self.started() {
                Stage::Between
            } else {
                self.idle()
            };
        } else if self.started() {
            self.report_tag(MalformedReason::SecondFunctionTag, out);
            self.stage = Stage::Between;
        } else {
            out.push(Event::ToolCallStart {
                index: self.index,
                id: self.ids.id(self.index),
                name: name.clone(),
                source: Text::uncounted(std::mem::take(&mut self.carried)),
            });
            self.function = Some(name);
            self.stage = Stage::Between;
            self.released = false;
        }
    }

    fn parameter_named(&mut self, key: String, declared: &Declared, out: &mut Events) {
        if key.is_empty() {
            // The engine's parser writes an empty name as `"": value`; here it is refused.
            self.report_tag(MalformedReason::EmptyName, out);
            self.stage = Stage::Between;
            return;
        }
        let function = self.function.as_deref().unwrap_or_default();
        let kind = declared.kind(function, &key);
        let mode = match kind {
            Some(Kind::String) => {
                self.open_string_fragment(&key, out);
                Mode::Streaming {
                    held_newline: false,
                    wrote: false,
                }
            }
            Some(Kind::NullableString) => Mode::Undecided {
                start: self.carried.len(),
            },
            Some(Kind::Integer | Kind::Array | Kind::Object) | None => Mode::Whole {
                start: self.carried.len(),
            },
        };
        self.stage = Stage::Value(ValueState {
            key,
            kind,
            leading: self.placement == Placement::OwnLine,
            mode,
        });
        self.released = false;
    }

    fn open_string_fragment(&mut self, key: &str, out: &mut Events) {
        let mut opening = String::with_capacity(key.len() + 8);
        opening.push_str(self.separator());
        push_quoted(&mut opening, key);
        opening.push_str(": \"");
        let source = Text::uncounted(std::mem::take(&mut self.carried));
        self.push_fragment(opening, source, out);
        self.written += 1;
    }

    fn value_text<'d>(&mut self, text: &'d str, out: &mut Events<'d>) {
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        if text.is_empty() {
            return;
        }
        let mut text = text;
        if value.leading {
            value.leading = false;
            if let Some(rest) = text.strip_prefix('\n') {
                self.carried.push('\n');
                if let Mode::Whole { start } | Mode::Undecided { start } = &mut value.mode {
                    *start = self.carried.len();
                }
                text = rest;
            }
        }
        if text.is_empty() {
            return;
        }
        match value.mode {
            Mode::Streaming { .. } => self.stream(Cow::Borrowed(text), out),
            Mode::Whole { .. } => self.carried.push_str(text),
            Mode::Undecided { start } => {
                self.carried.push_str(text);
                let so_far = self.whole_text(start);
                if !NULL_WORDS.iter().any(|word| word.starts_with(so_far)) {
                    self.open_string_late(start, out);
                }
            }
        }
    }

    fn open_string_late(&mut self, start: usize, out: &mut Events) {
        let arrived = self.carried.split_off(start);
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        let key = value.key.clone();
        value.mode = Mode::Streaming {
            held_newline: false,
            wrote: false,
        };
        self.open_string_fragment(&key, out);
        self.stream(Cow::Owned(arrived), out);
    }

    /// Under a template that writes a newline before the closing tag, a newline the piece ends with
    /// is held, since it may be the template's.
    fn stream<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let own_line = self.placement == Placement::OwnLine;
        let Stage::Value(ValueState {
            mode:
                Mode::Streaming {
                    held_newline,
                    wrote,
                },
            ..
        }) = &mut self.stage
        else {
            return;
        };
        let had_newline = *held_newline;
        let (body, ends_with_newline) = match text {
            Cow::Borrowed(text) => match text.strip_suffix('\n') {
                Some(body) if own_line => (Cow::Borrowed(body), true),
                _ => (Cow::Borrowed(text), false),
            },
            Cow::Owned(mut text) => {
                let ends_with_newline = own_line && text.ends_with('\n');
                if ends_with_newline {
                    text.pop();
                }
                (Cow::Owned(text), ends_with_newline)
            }
        };
        *held_newline = ends_with_newline;
        if body.is_empty() && !had_newline {
            self.carried.push('\n');
            return;
        }
        *wrote = true;
        let (json, source) = match body {
            Cow::Borrowed(body) if !had_newline && self.carried.is_empty() => {
                (escaped(body), Text::uncounted(body))
            }
            body => {
                let mut json = String::with_capacity(body.len() + 2);
                if had_newline {
                    json.push_str("\\n");
                }
                push_escaped(&mut json, &body);
                let mut source = std::mem::take(&mut self.carried);
                source.push_str(&body);
                (Cow::Owned(json), Text::uncounted(source))
            }
        };
        if ends_with_newline {
            self.carried.push('\n');
        }
        self.push_fragment(json, source, out);
    }

    fn close_value(&mut self, tag: &str, out: &mut Events) {
        let Stage::Value(value) = &self.stage else {
            return;
        };
        let fragment = match value.mode {
            Mode::Streaming { .. } => "\"".to_string(),
            Mode::Whole { start } | Mode::Undecided { start } => {
                let written = json(self.whole_text(start), value.kind);
                let mut member = String::with_capacity(value.key.len() + written.len() + 8);
                member.push_str(self.separator());
                push_quoted(&mut member, &value.key);
                member.push_str(": ");
                member.push_str(&written);
                self.written += 1;
                member
            }
        };
        let mut source = std::mem::take(&mut self.carried);
        source.push_str(tag);
        self.push_fragment(fragment, Text::uncounted(source), out);
        self.stage = Stage::Between;
        self.released = false;
    }

    fn whole_text(&self, start: usize) -> &str {
        let text = held_text(&self.carried, start, None);
        match self.placement {
            Placement::OwnLine => text.strip_suffix('\n').unwrap_or(text),
            Placement::Direct => text,
        }
    }

    fn separator(&self) -> &'static str {
        if self.written == 0 {
            "{"
        } else {
            ", "
        }
    }

    fn close_object_if_whole(&mut self, out: &mut Events) {
        if self.refused {
            self.drop_carried(out);
        } else {
            let source = Text::uncounted(std::mem::take(&mut self.carried));
            self.close_object(source, out);
        }
    }

    fn close_object<'d>(&mut self, source: Text<'d>, out: &mut Events<'d>) {
        let closing = if self.written == 0 { "{}" } else { "}" };
        self.push_fragment(closing.to_string(), source, out);
    }

    fn push_fragment<'d>(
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
}

pub(crate) fn push_quoted(out: &mut String, text: &str) {
    out.push('"');
    push_escaped(out, text);
    out.push('"');
}

pub(crate) fn escaped(text: &str) -> Cow<'_, str> {
    match text
        .bytes()
        .position(|byte| matches!(byte, b'"' | b'\\') || byte < b' ')
    {
        None => Cow::Borrowed(text),
        Some(at) => {
            let mut out = String::with_capacity(text.len() + 2);
            out.push_str(&text[..at]);
            push_escaped(&mut out, &text[at..]);
            Cow::Owned(out)
        }
    }
}

/// Appends `text` as the inside of a JSON string, escaped as `serde_json` escapes it: the quote,
/// the backslash and the control characters, nothing else.
pub(crate) fn push_escaped(out: &mut String, text: &str) {
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' => {
                out.push_str("\\u00");
                out.push(char::from_digit(u32::from(c) >> 4, 16).unwrap_or('0'));
                out.push(char::from_digit(u32::from(c) & 0xf, 16).unwrap_or('0'));
            }
            c => out.push(c),
        }
    }
}

impl TaggedAssembler for Assembler {
    /// The block is never done before its close: its calls follow one another.
    fn done(&self) -> bool {
        false
    }

    fn scanner(&mut self) -> &mut Scanner {
        &mut self.scanner
    }

    fn scratch(&mut self) -> &mut Events<'static> {
        &mut self.scratch
    }

    fn text<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) {
        Assembler::text(self, text, declared, out);
    }

    fn tag(&mut self, tag: usize, declared: &Declared, out: &mut Events) {
        Assembler::tag(self, tag, declared, out);
    }
}

impl crate::engine::CallAssembler for Assembler {
    fn feed<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize {
        self.feed(text, declared, out)
    }

    fn trailing_whitespace(&mut self) -> String {
        self.trailing_whitespace()
    }

    /// The region's marker belongs to the region, not to the call.
    fn close(self: Box<Self>, _terminal: &str, out: &mut Events) -> bool {
        (*self).close(out);
        false
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }

    fn stop(self: Box<Self>, as_marker: bool, out: &mut Events) {
        (*self).stop(as_marker, out);
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::{json as value, Value};

    use super::*;
    use crate::{
        json::Prefix,
        tagged::{dropped, nothing_empty, refused, shown},
        testing::{arguments, arguments_of, bytes, malformed},
    };

    fn ids() -> CallIds {
        CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex")
    }

    fn declared() -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "limit": {"type": "integer"},
                    "note": {"type": ["string", "null"]},
                }})),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }])
    }

    const CALL: &str = concat!(
        "\n<function=f>\n<parameter=city>\nParis\n</parameter>\n<parameter=limit>\n5\n</parameter>",
        "\n<parameter=note>\nNo rain\n</parameter>\n</function>"
    );
    const CALL_ARGUMENTS: &str = r#"{"city": "Paris", "limit": 5, "note": "No rain"}"#;

    fn run<'p>(
        pieces: &[&'p str],
        placement: Placement,
        ending: fn(Assembler, &mut Events),
    ) -> (Vec<Event<'p>>, Vec<usize>) {
        let declared = declared();
        let mut assembler = Assembler::new(0, ids(), placement);
        let mut out = Events::new();
        let mut taken = Vec::new();
        for &piece in pieces {
            taken.push(assembler.feed(piece, &declared, &mut out));
        }
        ending(assembler, &mut out);
        (out.drain(), taken)
    }

    fn finished<'p>(pieces: &[&'p str]) -> Vec<Event<'p>> {
        run(pieces, Placement::OwnLine, Assembler::finish).0
    }

    fn finished_direct<'p>(pieces: &[&'p str]) -> Vec<Event<'p>> {
        run(pieces, Placement::Direct, Assembler::finish).0
    }

    fn closed<'p>(pieces: &[&'p str]) -> Vec<Event<'p>> {
        run(pieces, Placement::OwnLine, Assembler::close).0
    }

    fn name_of<'a>(events: &'a [Event<'_>]) -> Option<&'a str> {
        events.iter().find_map(|event| match event {
            Event::ToolCallStart { name, .. } => Some(name.as_str()),
            _ => None,
        })
    }

    fn ends(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|event| matches!(event, Event::ToolCallEnd { .. }))
            .count()
    }

    fn fragment(json: &str, source: &str) -> Event<'static> {
        Event::ToolCallArguments {
            index: 0,
            json: json.to_string().into(),
            source: Text::uncounted(source.to_owned()),
        }
    }

    fn end(source: &str) -> Event<'static> {
        Event::ToolCallEnd {
            index: 0,
            source: Text::uncounted(source.to_owned()),
            ended: CallEnd::Closed,
        }
    }

    #[test]
    fn a_call_streams_its_strings_and_writes_its_integer_at_the_close() {
        let (events, taken) = run(&[CALL], Placement::OwnLine, Assembler::finish);
        assert_eq!(
            events,
            vec![
                Event::ToolCallStart {
                    index: 0,
                    id: ids().id(0),
                    name: "f".to_string(),
                    source: Text::uncounted("\n<function=f>"),
                },
                fragment("{\"city\": \"", "\n<parameter=city>"),
                fragment("Paris", "\nParis"),
                fragment("\"", "\n</parameter>"),
                fragment(", \"limit\": 5", "\n<parameter=limit>\n5\n</parameter>"),
                fragment(", \"note\": \"", "\n<parameter=note>\n"),
                fragment("No rain", "No rain"),
                fragment("\"", "\n</parameter>"),
                fragment("}", "\n"),
                end("</function>"),
            ]
        );
        assert_eq!(arguments(&events), CALL_ARGUMENTS);
        assert_eq!(bytes(&events), CALL);
        assert_eq!(taken, vec![CALL.len()]);
    }

    #[test]
    fn every_chunking_gives_the_same_arguments_and_accounts_for_every_byte() {
        for cut in 1..CALL.len() {
            if !CALL.is_char_boundary(cut) {
                continue;
            }
            let (events, taken) = run(
                &[&CALL[..cut], &CALL[cut..]],
                Placement::OwnLine,
                Assembler::finish,
            );
            assert_eq!(arguments(&events), CALL_ARGUMENTS, "cut at {cut}");
            assert_eq!(bytes(&events), CALL, "cut at {cut}");
            assert_eq!(name_of(&events), Some("f"), "cut at {cut}");
            assert_eq!(taken.iter().sum::<usize>(), CALL.len(), "cut at {cut}");
            assert!(malformed(&events).is_empty(), "cut at {cut}");
            nothing_empty(&events);
        }
        let pieces: Vec<&str> = CALL
            .char_indices()
            .map(|(at, c)| &CALL[at..at + c.len_utf8()])
            .collect();
        let (events, _) = run(&pieces, Placement::OwnLine, Assembler::finish);
        assert_eq!(arguments(&events), CALL_ARGUMENTS);
        assert_eq!(bytes(&events), CALL);
        nothing_empty(&events);
    }

    #[test]
    fn a_string_keeps_its_own_newlines_and_loses_the_templates_two() {
        let call = "<function=f>\n<parameter=city>\n\nTwo\nlines\n\n</parameter>\n</function>";
        let events = finished(&[call]);
        assert_eq!(arguments(&events), r#"{"city": "\nTwo\nlines\n"}"#);
        assert_eq!(bytes(&events), call);
        let pieces = [
            "<function=f>\n<parameter=city>",
            "\n",
            "\n",
            "Two\n",
            "lines\n",
            "\n",
            "</parameter>\n</function>",
        ];
        let events = finished(&pieces);
        assert_eq!(arguments(&events), r#"{"city": "\nTwo\nlines\n"}"#);
        assert_eq!(bytes(&events), call);
        nothing_empty(&events);
    }

    #[test]
    fn a_value_without_the_templates_newlines_is_read_as_written() {
        let call = concat!(
            "<function=f><parameter=city>Paris</parameter>",
            "<parameter=limit>5</parameter></function>"
        );
        let events = finished(&[call]);
        assert_eq!(arguments(&events), r#"{"city": "Paris", "limit": 5}"#);
        assert_eq!(bytes(&events), call);
        let empty = "<function=f>\n<parameter=city>\n</parameter>\n</function>";
        assert_eq!(arguments(&finished(&[empty])), r#"{"city": ""}"#);
    }

    #[test]
    fn a_type_beside_an_enum_decides_and_an_array_stays_one() {
        let declared = Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "enum": ["temperature", "humidity"],
                    },
                }})),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }]);
        let call = "<function=f>\n<parameter=metrics>\n[]\n</parameter>\n</function>";
        let mut assembler = Assembler::new(0, ids(), Placement::OwnLine);
        let mut out = Events::new();
        assembler.feed(call, &declared, &mut out);
        assembler.finish(&mut out);
        let events = out.drain();
        assert_eq!(arguments(&events), r#"{"metrics": []}"#);
        assert_eq!(bytes(&events), call);
    }

    #[test]
    fn a_string_that_may_be_null_streams_once_its_text_rules_null_out() {
        for (text, expected) in [
            ("null", "null"),
            ("None", "null"),
            ("Paris", r#""Paris""#),
            ("Nonesuch", r#""Nonesuch""#),
            ("nul", r#""nul""#),
            ("", r#""""#),
        ] {
            let call = format!("<function=f>\n<parameter=note>\n{text}\n</parameter>\n</function>");
            let events = finished(&[&call]);
            assert_eq!(
                arguments(&events),
                format!(r#"{{"note": {expected}}}"#),
                "{text:?}"
            );
            assert_eq!(bytes(&events), call, "{text:?}");
        }
        let events = finished(&[
            "<function=f>\n<parameter=note>\nNo",
            "tes",
            " here\n</parameter>\n</function>",
        ]);
        assert_eq!(
            events[1..5],
            [
                fragment("{\"note\": \"", "\n<parameter=note>\n"),
                fragment("Notes", "Notes"),
                fragment(" here", " here"),
                fragment("\"", "\n</parameter>"),
            ]
        );
    }

    #[test]
    fn an_undeclared_value_is_inferred_and_a_second_member_opens_with_a_comma() {
        let call = concat!(
            "<function=f>\n<parameter=extra>\n{\"a\": [1, 2]}\n</parameter>",
            "\n<parameter=limit>\n007\n</parameter>\n</function>"
        );
        let events = finished(&[call]);
        assert_eq!(
            arguments(&events),
            r#"{"extra": {"a": [1, 2]}, "limit": 7}"#
        );
        assert_eq!(bytes(&events), call);
    }

    #[test]
    fn a_call_without_parameters_is_an_empty_object() {
        let call = "\n<function=f>\n</function>";
        let events = finished(&[call]);
        assert_eq!(arguments(&events), "{}");
        assert_eq!(events[1..], [fragment("{}", "\n"), end("</function>")]);
    }

    #[test]
    fn a_function_the_request_did_not_declare_has_every_value_inferred() {
        let call = concat!(
            "<function=g>\n<parameter=city>\nParis\n</parameter>",
            "\n<parameter=n>\n5\n</parameter>\n</function>"
        );
        let events = finished(&[call]);
        assert_eq!(name_of(&events), Some("g"));
        assert_eq!(arguments(&events), r#"{"city": "Paris", "n": 5}"#);
    }

    #[test]
    fn keys_and_text_are_escaped_as_json() {
        let call = concat!(
            "<function=f>\n<parameter=a\"b>\nx\n</parameter>",
            "\n<parameter=city>\nsay \"hi\" \\ tab\tend \u{1}\n</parameter>\n</function>"
        );
        let events = finished(&[call]);
        assert_eq!(
            arguments(&events),
            r#"{"a\"b": "x", "city": "say \"hi\" \\ tab\tend \u0001"}"#
        );
        assert!(serde_json::from_str::<Value>(&arguments(&events)).is_ok());
        assert_eq!(bytes(&events), call);
    }

    #[test]
    fn the_escaping_is_serde_jsons() {
        let texts = [
            "plain",
            "quote \" backslash \\ slash / tab \t newline \n return \r",
            "\u{8}\u{c}\u{1}\u{1f}\u{7f}",
            "Café 🌍 \u{200d} \u{10ffff}",
            "",
        ];
        for text in texts {
            let mut escaped = String::new();
            push_escaped(&mut escaped, text);
            let expected = serde_json::to_string(text).unwrap_or_default();
            assert_eq!(escaped, expected[1..expected.len() - 1], "{text:?}");
        }
    }

    #[test]
    fn tags_inside_a_value_are_its_text() {
        let call = concat!(
            "<function=f>\n<parameter=city>\na <function=x> b <parameter=y> c </function>",
            "\n</parameter>\n</function>"
        );
        let events = finished(&[call]);
        assert_eq!(
            arguments(&events),
            r#"{"city": "a <function=x> b <parameter=y> c </function>"}"#
        );
        assert_eq!(bytes(&events), call);
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_second_function_block_in_the_block_is_the_next_call() {
        let block = "<function=f>\n</function>\n<function=f>\n<parameter=limit>\n5\n</parameter>\n\
                     </function>\n";
        let start = |index: u32, source: &str| Event::ToolCallStart {
            index,
            id: ids().id(index),
            name: "f".to_string(),
            source: Text::uncounted(source.to_owned()),
        };
        let fragment_of = |index: u32, json: &str, source: &str| Event::ToolCallArguments {
            index,
            json: json.to_string().into(),
            source: Text::uncounted(source.to_owned()),
        };
        let end_of = |index: u32| Event::ToolCallEnd {
            index,
            source: Text::uncounted("</function>"),
            ended: CallEnd::Closed,
        };
        let expected = vec![
            start(3, "<function=f>"),
            fragment_of(3, "{}", "\n"),
            end_of(3),
            start(4, "\n<function=f>"),
            fragment_of(4, "{\"limit\": 5", "\n<parameter=limit>\n5\n</parameter>"),
            fragment_of(4, "}", "\n"),
            end_of(4),
            Event::Dropped {
                text: Text::uncounted("\n"),
                why: DropReason::Wrapper,
            },
        ];
        let declared = declared();
        let mut cuts: Vec<Vec<&str>> = vec![vec![block]];
        cuts.extend((1..block.len()).map(|cut| vec![&block[..cut], &block[cut..]]));
        cuts.push(
            block
                .char_indices()
                .map(|(at, c)| &block[at..at + c.len_utf8()])
                .collect(),
        );
        for pieces in cuts {
            let mut assembler = Assembler::new(3, ids(), Placement::OwnLine);
            let mut out = Events::new();
            for piece in &pieces {
                assert_eq!(assembler.feed(piece, &declared, &mut out), piece.len());
            }
            assembler.close(&mut out);
            let events = out.drain();
            assert_eq!(arguments(&events), "{}{\"limit\": 5}", "{pieces:?}");
            assert_eq!(bytes(&events), block, "{pieces:?}");
            assert_eq!(ends(&events), 2, "{pieces:?}");
            assert!(malformed(&events).is_empty(), "{pieces:?}");
            nothing_empty(&events);
            if pieces.len() == 1 {
                assert_eq!(events, expected);
            }
        }
    }

    #[test]
    fn after_a_call_text_is_between_calls_and_a_stray_or_cut_tag_is_refused() {
        let block = "<function=f>\n</function>\nstray words\n<fun";
        let events = closed(&[block]);
        assert_eq!(ends(&events), 1);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TextBetweenCalls),
                (String::new(), MalformedReason::TextBetweenCalls),
                (String::new(), MalformedReason::TagCutShort),
            ]
        );
        assert_eq!(refused(&events), ["stray", " words", "\n<fun"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        assert_eq!(bytes(&events), block);
        nothing_empty(&events);
        let events = finished(&["<function=f>\n</function>\n<fun"]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::UnterminatedRegion)]
        );
        assert_eq!(refused(&events), ["<fun"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        for ending in [finished, closed] {
            let events = ending(&["<function=f>\n</function>\n"]);
            assert!(malformed(&events).is_empty());
            assert_eq!(dropped(&events), vec!["\n"]);
            assert_eq!(ends(&events), 1);
            let events = ending(&["<function=f>\n</function>"]);
            assert_eq!(events.last(), Some(&end("</function>")));
        }
        let events =
            closed(&["<function=f>\n</function>\n</function>\n<parameter=x>y</parameter>"]);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TagOutOfPlace),
                (String::new(), MalformedReason::TagOutOfPlace),
                (String::new(), MalformedReason::TextBetweenCalls),
                (String::new(), MalformedReason::TagOutOfPlace),
            ]
        );
        assert_eq!(
            refused(&events),
            ["</function>", "\n<parameter=", "x>y", "</parameter>"]
        );
        assert_eq!(dropped(&events), vec!["\n"]);
        assert_eq!(ends(&events), 1);
    }

    #[test]
    fn the_whitespace_after_the_last_call_is_handed_back_and_the_endings_add_nothing_for_it() {
        let declared = declared();
        for ending in [Assembler::close, Assembler::finish] {
            let mut assembler = Assembler::new(0, ids(), Placement::OwnLine);
            let mut out = Events::new();
            assembler.feed("<function=f>\n</function>\n \n", &declared, &mut out);
            assert_eq!(assembler.trailing_whitespace(), "\n \n");
            assert_eq!(assembler.trailing_whitespace(), "");
            let before = out.len();
            ending(assembler, &mut out);
            assert_eq!(out.len(), before, "{:?}", out.as_slice());
        }
        let mut assembler = Assembler::new(0, ids(), Placement::OwnLine);
        let mut out = Events::new();
        assembler.feed("<function=f>\n</function>\n<fun", &declared, &mut out);
        assert_eq!(assembler.trailing_whitespace(), "\n");
        assembler.close(&mut out);
        let events = out.drain();
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::TagCutShort)]
        );
        assert_eq!(refused(&events), ["<fun"]);
        let mut assembler = Assembler::new(0, ids(), Placement::OwnLine);
        assembler.feed("\n", &declared, &mut out);
        assert_eq!(assembler.trailing_whitespace(), "");
        assembler.feed("<function=f>\n", &declared, &mut out);
        assert_eq!(assembler.trailing_whitespace(), "");
    }

    #[test]
    fn after_released_text_the_whitespace_before_a_cut_tag_stays_with_it_for_the_ending() {
        let declared = declared();
        for (ending, why) in [Assembler::close, Assembler::finish].into_iter().zip([
            MalformedReason::TagCutShort,
            MalformedReason::UnterminatedRegion,
        ]) {
            let mut assembler = Assembler::new(0, ids(), Placement::OwnLine);
            let mut out = Events::new();
            assembler.feed(
                "<function=f>\n</function>\nstray words\n<fun",
                &declared,
                &mut out,
            );
            assert_eq!(assembler.trailing_whitespace(), "");
            ending(assembler, &mut out);
            let events = out.drain();
            assert_eq!(
                malformed(&events),
                vec![
                    (String::new(), MalformedReason::TextBetweenCalls),
                    (String::new(), MalformedReason::TextBetweenCalls),
                    (String::new(), why),
                ]
            );
            assert_eq!(refused(&events), ["stray", " words", "\n<fun"]);
            assert_eq!(dropped(&events), vec!["\n"]);
            assert_eq!(ends(&events), 1);
        }
        let mut assembler = Assembler::new(0, ids(), Placement::OwnLine);
        let mut out = Events::new();
        assembler.feed(
            "<function=f>\n</function>\nstray words\n",
            &declared,
            &mut out,
        );
        assert_eq!(assembler.trailing_whitespace(), "\n");
        let before = out.len();
        assembler.close(&mut out);
        assert_eq!(out.len(), before, "{:?}", out.as_slice());
    }

    #[test]
    fn a_close_before_the_first_function_tag_leaves_the_block_open_for_its_call() {
        let block = "</function>\n<function=f>\n</function>";
        let events = finished(&[block]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::CallWithoutFunctionTag)]
        );
        assert_eq!(refused(&events), ["</function>"]);
        assert_eq!(name_of(&events), Some("f"));
        assert_eq!(arguments(&events), "{}");
        assert_eq!(ends(&events), 1);
        assert_eq!(bytes(&events), block);
    }

    #[test]
    fn text_between_tags_keeps_the_models_whitespace_and_loses_the_templates_newline_before_it() {
        let call = concat!(
            "<function=f>\n<parameter city>\nParis\n</parameter>",
            "\n<parameter=limit>\n5\n</parameter>\n</function>"
        );
        let events = finished(&[call]);
        assert_eq!(arguments(&events), r#"{"limit": 5"#);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TagOutOfPlace),
            ]
        );
        assert_eq!(
            refused(&events),
            ["<parameter", " city>", "\nParis", "\n</parameter>"]
        );
        assert_eq!(shown(&events), "");
        assert_eq!(dropped(&events), vec!["\n", "\n"]);
        assert_eq!(bytes(&events), call);
        nothing_empty(&events);
        let events = finished(&["I will call it now <function=f>\n</function>"]);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
            ]
        );
        assert_eq!(refused(&events), ["I", " will", " call", " it", " now"]);
        assert_eq!(shown(&events), "");
        assert_eq!(
            events
                .iter()
                .find(|e| matches!(e, Event::ToolCallStart { .. })),
            Some(&Event::ToolCallStart {
                index: 0,
                id: ids().id(0),
                name: "f".to_string(),
                source: Text::uncounted(" <function=f>"),
            })
        );
        assert_eq!(
            bytes(&events),
            "I will call it now <function=f>\n</function>"
        );
    }

    #[test]
    fn text_between_tags_is_refused_as_the_model_wrote_it_however_the_bytes_are_cut() {
        let call = concat!(
            "<function=f>\n<parameter name=\"city\">Paris</parameter>\n",
            "<parameter name=\"limit\">three or four days</parameter>\n</function>"
        );
        let lines = concat!(
            "<parameter name=\"city\">Paris</parameter>\n",
            "<parameter name=\"limit\">three or four days</parameter>"
        );
        let whole = finished(&[call]);
        assert_eq!(name_of(&whole), Some("f"));
        assert_eq!(arguments(&whole), "");
        assert_eq!(ends(&whole), 1);
        assert_eq!(shown(&whole), "");
        assert_eq!(refused(&whole).concat(), lines);
        assert_eq!(dropped(&whole), vec!["\n", "\n"]);
        assert_eq!(bytes(&whole), call);
        nothing_empty(&whole);
        let mut cuts: Vec<Vec<&str>> = (1..call.len())
            .filter(|&cut| call.is_char_boundary(cut))
            .map(|cut| vec![&call[..cut], &call[cut..]])
            .collect();
        cuts.push(
            call.char_indices()
                .map(|(at, c)| &call[at..at + c.len_utf8()])
                .collect(),
        );
        for pieces in cuts {
            let events = finished(&pieces);
            assert_eq!(shown(&events), "", "{pieces:?}");
            assert_eq!(refused(&events).concat(), lines, "{pieces:?}");
            assert_eq!(arguments(&events), "", "{pieces:?}");
            assert_eq!(dropped(&events), vec!["\n", "\n"], "{pieces:?}");
            assert_eq!(bytes(&events), call, "{pieces:?}");
            nothing_empty(&events);
        }
    }

    #[test]
    fn a_tag_inside_a_name_cuts_the_name_short() {
        let piece = "<function=f</function>rest";
        let (events, taken) = run(&[piece], Placement::OwnLine, Assembler::finish);
        assert_eq!(name_of(&events), None);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TagCutShort),
                (String::new(), MalformedReason::CallWithoutFunctionTag),
                (String::new(), MalformedReason::TextBetweenTags),
            ]
        );
        assert_eq!(refused(&events), ["<function=f", "</function>", "rest"]);
        assert_eq!(taken, vec![piece.len()]);
        assert_eq!(ends(&events), 0);
        let call = "<function=f>\n<parameter=a</function>";
        let events = finished(&[call]);
        assert_eq!(arguments(&events), "");
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::TagCutShort)]
        );
        assert_eq!(refused(&events), ["<parameter=a"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        assert_eq!(events.last(), Some(&end("</function>")));
        assert_eq!(bytes(&events), call);
        let call = "<function=f>\n<parameter=a<parameter=limit>\n5\n</parameter>\n</function>";
        let events = finished(&[call]);
        assert_eq!(arguments(&events), r#"{"limit": 5"#);
        assert_eq!(bytes(&events), call);
    }

    #[test]
    fn an_empty_name_is_malformed() {
        let events = finished(&["<function=>\n<parameter=limit>\n5\n</parameter>\n</function>"]);
        assert_eq!(name_of(&events), None);
        assert_eq!(
            malformed(&events)[0],
            (String::new(), MalformedReason::EmptyName)
        );
        assert_eq!(refused(&events)[0], "<function=>");
        assert_eq!(arguments(&events), "");
        let call = concat!(
            "<function=f>\n<parameter=>\nx\n</parameter>",
            "\n<parameter=limit>\n5\n</parameter>\n</function>"
        );
        let events = finished(&[call]);
        assert_eq!(arguments(&events), r#"{"limit": 5"#);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::EmptyName),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TagOutOfPlace),
            ]
        );
        assert_eq!(refused(&events), ["<parameter=>", "\nx", "\n</parameter>"]);
        assert_eq!(dropped(&events), vec!["\n", "\n"]);
        assert_eq!(bytes(&events), call);
    }

    #[test]
    fn a_block_that_closed_before_its_function_tag_closed_leaves_the_arguments_no_whole_value() {
        let events =
            closed(&["<function=f>\n<parameter=city>\nParis\n</parameter>\n<parameter=limit>\n5"]);
        assert_eq!(arguments(&events), r#"{"city": "Paris""#);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::ValueCutShort)]
        );
        assert_eq!(refused(&events), ["<parameter=limit>\n5"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        let events = closed(&["<function=f>\n<parameter=note>\nnul"]);
        assert_eq!(arguments(&events), "");
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::ValueCutShort)]
        );
        assert_eq!(refused(&events), ["<parameter=note>\nnul"]);
        let events = closed(&["<function=f>\n<parameter=ci"]);
        assert_eq!(arguments(&events), "");
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::KeyCutShort)]
        );
        assert_eq!(refused(&events), ["<parameter=ci"]);
        let events = closed(&["<function=f>\n<param"]);
        assert_eq!(
            events[1..],
            [
                Event::Dropped {
                    text: Text::uncounted("\n"),
                    why: DropReason::Wrapper,
                },
                Event::Malformed {
                    text: Text::uncounted(""),
                    why: MalformedReason::TagCutShort,
                },
                Event::Dropped {
                    text: Text::uncounted("<param"),
                    why: DropReason::MalformedCall,
                },
                end(""),
            ]
        );
        let events = closed(&["<function=f>\n"]);
        assert_eq!(events[1..], [fragment("{}", "\n"), end("")]);
        assert_eq!(bytes(&events), "<function=f>\n");
    }

    #[test]
    fn a_block_that_closed_inside_a_streamed_string_closes_it_there_and_says_so() {
        let said_closed = |events: &[Event], held: &str| {
            let at = events
                .iter()
                .position(|event| matches!(event, Event::Malformed { .. }));
            matches!(
                (at.map(|at| &events[at..]), &events[events.len() - 1]),
                (
                    Some([
                        Event::Malformed { text, why: MalformedReason::OpenAtTheMarker },
                        Event::ToolCallArguments { json, source, .. },
                        Event::ToolCallArguments { json: brace, .. },
                        ..
                    ]),
                    Event::ToolCallEnd { source: end, .. }
                ) if text.text.is_empty() && json == "\"" && source.text == held && brace == "}" && end.text.is_empty()
            )
        };
        for (call, placement, held) in [
            (
                "<function=f>\n<parameter=city>\nPar\n",
                Placement::OwnLine,
                "\n",
            ),
            (
                "<function=f>\n<parameter=city>\nPar",
                Placement::OwnLine,
                "",
            ),
            ("<function=f><parameter=city>Par", Placement::Direct, ""),
        ] {
            let whole = run(&[call], placement, Assembler::close).0;
            assert_eq!(arguments(&whole), r#"{"city": "Par"}"#, "{call:?}");
            assert!(said_closed(&whole, held), "{call:?}: {whole:?}");
            assert_eq!(malformed(&whole).len(), 1, "{call:?}");
            assert!(dropped(&whole).is_empty(), "{call:?}");
            assert_eq!(bytes(&whole), call, "{call:?}");
            let per_char: Vec<&str> = call
                .char_indices()
                .map(|(i, c)| &call[i..i + c.len_utf8()])
                .collect();
            let streamed = run(&per_char, placement, Assembler::close).0;
            assert_eq!(
                arguments(&streamed),
                r#"{"city": "Par"}"#,
                "{call:?} per character"
            );
            assert!(
                said_closed(&streamed, held),
                "{call:?} per character: {streamed:?}"
            );
            assert_eq!(bytes(&streamed), call, "{call:?} per character");
        }
        let held = closed(&["<function=f>\n<parameter=city>\nPar", "is\n</param"]);
        assert_eq!(arguments(&held), "{\"city\": \"Paris\\n</param\"}");
        assert!(said_closed(&held, ""), "{held:?}");
        assert_eq!(
            bytes(&held),
            "<function=f>\n<parameter=city>\nParis\n</param"
        );
        assert_eq!(ends(&held), 1);
        let unwritten = closed(&["<function=f>\n<parameter=city>\n"]);
        assert_eq!(arguments(&unwritten), r#"{"city": ""#);
        assert_eq!(
            malformed(&unwritten),
            vec![("\n".to_string(), MalformedReason::UnterminatedRegion)]
        );
        let closed = closed(&["<function=f>\n<parameter=city>\nParis\n</parameter>\n"]);
        assert_eq!(arguments(&closed), r#"{"city": "Paris"}"#);
        assert!(malformed(&closed).is_empty());
    }

    #[test]
    fn a_cut_stream_leaves_an_open_string_open_and_returns_what_was_held() {
        let events = finished(&["<function=f>\n<parameter=city>\nPar", "is\n</param"]);
        assert_eq!(arguments(&events), r#"{"city": "Paris"#);
        assert_eq!(
            malformed(&events),
            vec![("\n</param".to_string(), MalformedReason::UnterminatedRegion)]
        );
        assert_eq!(
            bytes(&events),
            "<function=f>\n<parameter=city>\nParis\n</param"
        );
        assert_eq!(events.last(), Some(&end("")));
        let events = finished(&["<function=f>\n<parameter=limit>\n5"]);
        assert_eq!(arguments(&events), "");
        assert_eq!(
            malformed(&events),
            vec![(
                "\n<parameter=limit>\n5".to_string(),
                MalformedReason::UnterminatedRegion
            )]
        );
        let events = finished(&["<function=f>\n"]);
        assert_eq!(
            events[1..],
            [
                Event::Malformed {
                    text: Text::uncounted("\n"),
                    why: MalformedReason::UnterminatedRegion
                },
                end(""),
            ]
        );
        let events = finished(&["<function=f>"]);
        assert_eq!(
            events[1..],
            [
                Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::UnterminatedRegion
                },
                end(""),
            ]
        );
    }

    #[test]
    fn a_call_cut_inside_a_string_value_says_so_before_its_end() {
        let said_cut = |events: &[Event]| {
            matches!(
                &events[events.len() - 2..],
                [
                    Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                    Event::ToolCallEnd { .. }
                ] if text.text.is_empty()
            )
        };
        for (call, placement) in [
            ("<function=f>\n<parameter=city>\nPar", Placement::OwnLine),
            ("<function=f><parameter=city>Par", Placement::Direct),
        ] {
            let whole = run(&[call], placement, Assembler::finish).0;
            assert_eq!(arguments(&whole), r#"{"city": "Par"#, "{call:?}");
            assert!(said_cut(&whole), "{call:?}: {whole:?}");
            assert_eq!(malformed(&whole).len(), 1, "{call:?}");
            assert_eq!(bytes(&whole), call, "{call:?}");
            let per_char: Vec<&str> = call
                .char_indices()
                .map(|(i, c)| &call[i..i + c.len_utf8()])
                .collect();
            let streamed = run(&per_char, placement, Assembler::finish).0;
            assert_eq!(
                arguments(&streamed),
                r#"{"city": "Par"#,
                "{call:?} per character"
            );
            assert!(said_cut(&streamed), "{call:?} per character: {streamed:?}");
            assert_eq!(malformed(&streamed).len(), 1, "{call:?} per character");
            assert_eq!(bytes(&streamed), call, "{call:?} per character");
        }
        let held = finished(&["<function=f>\n<parameter=city>\nPar\n"]);
        assert_eq!(arguments(&held), r#"{"city": "Par"#);
        assert_eq!(
            malformed(&held),
            vec![("\n".to_string(), MalformedReason::UnterminatedRegion)]
        );
        assert_eq!(held.last(), Some(&end("")));
        let closed = closed(&["<function=f>\n<parameter=city>\nParis\n</parameter>\n</function>"]);
        assert_eq!(arguments(&closed), r#"{"city": "Paris"}"#);
        assert!(malformed(&closed).is_empty());
    }

    #[test]
    fn a_block_without_a_function_tag_refuses_every_byte_however_the_block_ends() {
        let events = finished(&["\n{\"name\": \"f\"}\n"]);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::UnterminatedRegion),
            ]
        );
        assert_eq!(refused(&events), ["{\"name\":", " \"f\"}", "\n"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        assert_eq!(ends(&events), 0);
        assert_eq!(bytes(&events), "\n{\"name\": \"f\"}\n");
        let events = finished(&["\n<function=f"]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::UnterminatedRegion)]
        );
        assert_eq!(refused(&events), ["\n<function=f"]);
        assert_eq!(events.len(), 2);
        let events = closed(&["\n<parameter=city>\nParis\n"]);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TagOutOfPlace),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::CallWithoutFunctionTag),
            ]
        );
        assert_eq!(refused(&events), ["<parameter=", "city>", "\nParis", "\n"]);
        assert_eq!(bytes(&events), "\n<parameter=city>\nParis\n");
        let events = closed(&["\n"]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::CallWithoutFunctionTag)]
        );
        assert_eq!(refused(&events), ["\n"]);
        assert!(closed(&[]).is_empty());
        let events = closed(&["\n<para"]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::CallWithoutFunctionTag)]
        );
        assert_eq!(refused(&events), ["\n<para"]);
        let events = closed(&["<function=f</fun"]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::ClosedBeforeTheName)]
        );
        assert_eq!(refused(&events), ["<function=f</fun"]);
        assert_eq!(ends(&events), 0);
        let piece = "\nx</function>rest";
        let (events, taken) = run(&[piece], Placement::OwnLine, Assembler::finish);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::CallWithoutFunctionTag),
                (String::new(), MalformedReason::TextBetweenTags),
            ]
        );
        assert_eq!(refused(&events), ["x", "</function>", "rest"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        assert_eq!(taken, vec![piece.len()]);
    }

    #[test]
    fn a_second_function_tag_inside_a_call_is_refused_and_the_call_goes_on() {
        let call = "<function=f>\n<function=g>\n<parameter=limit>\n5\n</parameter>\n</function>";
        let events = finished(&[call]);
        assert_eq!(name_of(&events), Some("f"));
        assert_eq!(arguments(&events), r#"{"limit": 5"#);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::SecondFunctionTag)]
        );
        assert_eq!(refused(&events), ["<function=g>"]);
        assert_eq!(dropped(&events), vec!["\n", "\n"]);
        assert_eq!(bytes(&events), call);
        let events = closed(&["<function=f>\n<parameter=city>\nParis\n</parameter>\n<function=g"]);
        assert_eq!(arguments(&events), r#"{"city": "Paris""#);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::ClosedBeforeTheName)]
        );
        assert_eq!(refused(&events), ["<function=g"]);
        assert_eq!(events.last(), Some(&end("")));
        assert_eq!(ends(&events), 1);
        let events = closed(&["<function=f>\n<function="]);
        assert_eq!(arguments(&events), "");
        assert_eq!(ends(&events), 1);
    }

    #[test]
    fn a_refusal_with_no_whitespace_before_it_drops_nothing() {
        let events = finished(&["<function=f>x<function=g>y</function>"]);
        assert_eq!(
            malformed(&events),
            vec![
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::SecondFunctionTag),
                (String::new(), MalformedReason::TextBetweenTags),
            ]
        );
        assert_eq!(refused(&events), ["x", "<function=g>", "y"]);
        assert!(dropped(&events).is_empty());
        nothing_empty(&events);
        let events = finished(&["<function=f>\u{3000}\u{a0}x</function>"]);
        assert_eq!(dropped(&events), vec!["\u{3000}\u{a0}"]);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::TextBetweenTags)]
        );
        assert_eq!(refused(&events), ["x"]);
    }

    #[test]
    fn a_string_that_may_be_null_is_read_without_the_templates_newlines_too() {
        for (text, expected) in [
            ("null", "null"),
            ("Paris", r#""Paris""#),
            ("nul", r#""nul""#),
        ] {
            let call = format!("<function=f><parameter=note>{text}</parameter></function>");
            let events = finished(&[&call]);
            assert_eq!(
                arguments(&events),
                format!(r#"{{"note": {expected}}}"#),
                "{text:?}"
            );
            assert_eq!(bytes(&events), call, "{text:?}");
        }
    }

    #[test]
    fn a_closing_parameter_tag_between_parameters_is_out_of_place() {
        let call = "<function=f>\n<parameter=limit>\n5\n</parameter>\n</parameter>\n</function>";
        let events = finished(&[call]);
        assert_eq!(arguments(&events), r#"{"limit": 5}"#);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::TagOutOfPlace)]
        );
        assert_eq!(refused(&events), ["</parameter>"]);
        assert_eq!(dropped(&events), vec!["\n"]);
        assert_eq!(bytes(&events), call);
    }

    #[test]
    fn whitespace_between_tags_is_carried_into_the_next_events_source() {
        let call = "<function=f>  \n\n<parameter=limit>\n5\n</parameter>  \n</function>";
        let events = finished(&[call]);
        assert_eq!(
            events[1..],
            [
                fragment("{\"limit\": 5", "  \n\n<parameter=limit>\n5\n</parameter>"),
                fragment("}", "  \n"),
                end("</function>"),
            ]
        );
    }

    #[test]
    fn a_value_written_between_the_tags_directly_keeps_every_byte_newlines_included() {
        let call = concat!(
            "<function=f>\n<parameter=city>diff --git a/x b/x\n+line\n</parameter>\n",
            "<parameter=note>  spaced  </parameter>\n<parameter=limit>5\n</parameter>\n",
            "<parameter=extra>x\n</parameter>\n</function>"
        );
        let expected = concat!(
            r#"{"city": "diff --git a/x b/x\n+line\n", "note": "  spaced  ", "limit": 5, "#,
            r#""extra": "x\n"}"#
        );
        let events = finished_direct(&[call]);
        assert_eq!(arguments(&events), expected);
        assert_eq!(bytes(&events), call);
        assert!(malformed(&events).is_empty());
        for cut in 1..call.len() {
            let (events, taken) = run(
                &[&call[..cut], &call[cut..]],
                Placement::Direct,
                Assembler::finish,
            );
            assert_eq!(arguments(&events), expected, "cut at {cut}");
            assert_eq!(bytes(&events), call, "cut at {cut}");
            assert_eq!(taken.iter().sum::<usize>(), call.len(), "cut at {cut}");
            nothing_empty(&events);
        }
        for (value, json) in [
            ("\n", r#""\n""#),
            ("\n\n", r#""\n\n""#),
            ("", r#""""#),
            ("\nlead", r#""\nlead""#),
            ("trail\n", r#""trail\n""#),
            ("a  ", r#""a  ""#),
        ] {
            let direct = format!("<function=f>\n<parameter=city>{value}</parameter>\n</function>");
            assert_eq!(
                arguments(&finished_direct(&[&direct])),
                format!("{{\"city\": {json}}}"),
                "{value:?} between the tags directly"
            );
            let own_line =
                format!("<function=f>\n<parameter=city>\n{value}\n</parameter>\n</function>");
            assert_eq!(
                arguments(&finished(&[&own_line])),
                format!("{{\"city\": {json}}}"),
                "{value:?} on a line of its own"
            );
        }
    }

    fn stopped<'p>(pieces: &[&'p str], placement: Placement) -> Vec<Event<'p>> {
        let declared = declared();
        let mut assembler = Assembler::new(0, ids(), placement);
        let mut out = Events::new();
        for &piece in pieces {
            assembler.feed(piece, &declared, &mut out);
        }
        assembler.stop(false, &mut out);
        out.drain()
    }

    #[test]
    fn the_stop_closes_a_string_a_byte_of_which_went_out_and_leaves_one_without_open() {
        for (placement, output, source) in [
            (
                Placement::OwnLine,
                "<function=f>\n<parameter=city>\nPa\n",
                "\n",
            ),
            (Placement::Direct, "<function=f><parameter=city>Pa", ""),
        ] {
            let events = stopped(&[output], placement);
            assert_eq!(arguments(&events), r#"{"city": "Pa"}"#, "{placement:?}");
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::OpenAtTheStop)],
                "{placement:?}"
            );
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    Event::ToolCallArguments { json, source: s, .. } if json == "\"" && s.text == source
                )),
                "{placement:?}: {events:?}"
            );
            assert_eq!(bytes(&events), output, "{placement:?}");
        }
        for (placement, output) in [
            (Placement::OwnLine, "<function=f>\n<parameter=city>\n"),
            (Placement::OwnLine, "<function=f>\n<parameter=city>"),
            (Placement::Direct, "<function=f><parameter=city>"),
        ] {
            let events = stopped(&[output], placement);
            assert_eq!(
                arguments(&events),
                r#"{"city": ""#,
                "{placement:?} {output:?}"
            );
            assert!(
                malformed(&events)
                    .iter()
                    .all(|(_, why)| *why == MalformedReason::UnterminatedRegion),
                "{placement:?} {output:?}: {events:?}"
            );
            assert!(
                !malformed(&events).is_empty(),
                "{placement:?} {output:?}: the end says the arguments are no whole value"
            );
            assert_eq!(bytes(&events), output, "{placement:?} {output:?}");
        }
    }

    #[test]
    fn a_call_the_syntax_refused_bytes_inside_keeps_its_members_and_gets_no_close() {
        for (placement, call, wrapping) in [
            (
                Placement::OwnLine,
                concat!(
                    "<function=f>\n<parameter=city>\nParis\n</parameter>\njunk\n",
                    "<parameter=limit>\n5\n</parameter>\n</function>"
                ),
                vec!["\n", "\n"],
            ),
            (
                Placement::Direct,
                concat!(
                    "<function=f><parameter=city>Paris</parameter>junk",
                    "<parameter=limit>5</parameter></function>"
                ),
                vec![],
            ),
        ] {
            let mut cuts: Vec<Vec<&str>> = vec![vec![call]];
            cuts.extend(
                (1..call.len())
                    .filter(|&cut| call.is_char_boundary(cut))
                    .map(|cut| vec![&call[..cut], &call[cut..]]),
            );
            for pieces in cuts {
                let (events, _) = run(&pieces, placement, Assembler::finish);
                nothing_empty(&events);
                let written = arguments(&events);
                assert_eq!(
                    written, r#"{"city": "Paris", "limit": 5"#,
                    "{placement:?} {pieces:?}"
                );
                assert!(
                    Prefix::default().feed(&written).is_none(),
                    "{placement:?} {pieces:?}: {written:?} is no prefix the crate's JSON judge takes"
                );
                assert!(
                    serde_json::from_str::<Value>(&written).is_err(),
                    "{placement:?} {pieces:?}: {written:?} reads as a whole value"
                );
                let reported = malformed(&events);
                assert!(
                    !reported.is_empty()
                        && reported.iter().all(|(text, why)| {
                            text.is_empty() && *why == MalformedReason::TextBetweenTags
                        }),
                    "{placement:?} {pieces:?}: {reported:?}"
                );
                assert_eq!(
                    refused(&events).concat(),
                    "junk",
                    "{placement:?} {pieces:?}"
                );
                assert_eq!(shown(&events), "", "{placement:?} {pieces:?}");
                assert_eq!(dropped(&events), wrapping, "{placement:?} {pieces:?}");
                assert_eq!(
                    events.last(),
                    Some(&end("</function>")),
                    "{placement:?} {pieces:?}"
                );
                assert_eq!(bytes(&events), call, "{placement:?} {pieces:?}");
            }
            let clean = call.replace("junk", "");
            let (events, _) = run(&[&clean], placement, Assembler::finish);
            assert_eq!(
                arguments(&events),
                r#"{"city": "Paris", "limit": 5}"#,
                "{placement:?}"
            );
            assert!(malformed(&events).is_empty(), "{placement:?}");
        }
        let block = concat!(
            "<function=f>\njunk\n</function>\n",
            "<function=f>\n<parameter=limit>\n5\n</parameter>\n</function>"
        );
        let events = finished(&[block]);
        assert_eq!(arguments_of(&events, 0), "");
        assert_eq!(arguments_of(&events, 1), r#"{"limit": 5}"#);
        assert_eq!(ends(&events), 2);
        assert_eq!(bytes(&events), block);
    }

    #[test]
    fn the_stop_announces_no_close_for_a_call_the_syntax_refused_bytes_in() {
        for output in [
            "<function=f>\n<parameter=limit>\n5",
            "<function=f>\njunk\n",
            "<function=f>\n<parameter=city>\nParis\n</parameter>\njunk\n",
            "<function=f>\n<parameter=city>\nParis\n</parameter>\n</func",
        ] {
            let events = stopped(&[output], Placement::OwnLine);
            nothing_empty(&events);
            assert!(
                !malformed(&events)
                    .iter()
                    .any(|(_, why)| *why == MalformedReason::OpenAtTheStop),
                "{output:?}: {events:?}"
            );
            assert!(
                serde_json::from_str::<Value>(&arguments(&events)).is_err(),
                "{output:?}: {:?} reads as a whole value",
                arguments(&events)
            );
            assert_eq!(bytes(&events), output, "{output:?}");
        }
        let whole = stopped(
            &["<function=f>\n<parameter=limit>\n5\n</parameter>\n"],
            Placement::OwnLine,
        );
        assert_eq!(arguments(&whole), r#"{"limit": 5}"#);
        assert_eq!(
            malformed(&whole),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
    }
}
