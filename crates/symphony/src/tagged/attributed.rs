//! Parameters named by an attribute: the events of one `<invoke name="NAME">` block whose
//! arguments are `<parameter name="KEY">VALUE</parameter>` tags, typed by the request's tools or,
//! in DeepSeek's DSML and Kimi K3's XTML, by an attribute on the tag; [`Tags`] spells each family.
//!
//! The engine's table owns the block's and the invoke's markers: it enters this assembler at
//! `<invoke name="` (`<function name="`, `<|open|>call tool="`) and leaves it at the invoke's
//! closing tag, whose bytes it hands over as the call's end.

use std::{borrow::Cow, collections::BTreeMap, ops::Range};

use super::object::{Mode, Object};
use crate::{
    engine::part,
    event::{runs, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    json::named_arguments,
    markers::{Piece, Scanner},
    tagged::{
        end_cut_call, held_text,
        value::{cut as cut_json, json, Kind},
        TaggedAssembler,
    },
    Declared,
};

const CDATA_OPEN: &str = "<![CDATA[";
const CDATA_CLOSE: &str = "]]>";

const OPEN: usize = 0;
const CLOSE: usize = 1;
const END: usize = 2;
const STRING_TRUE: &str = " string=\"true\"";
const STRING_FALSE: &str = " string=\"false\"";
const TYPES: [&str; 6] = ["string", "number", "boolean", "null", "array", "object"];

/// Where a value's type comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Typing {
    Declared,
    StringAttribute,
    TypeAttribute,
}

/// What ends a call tag's or a parameter tag's tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagEnd {
    Angle,
    Marker(&'static str),
}

impl TagEnd {
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::Angle => ">",
            Self::Marker(marker) => marker,
        }
    }
}

/// How a family spells the syntax: its parameter and invoke tags, where a value's type comes from,
/// and how the template frames the tags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tags {
    pub parameter_open: &'static str,
    pub parameter_close: &'static str,
    /// The one terminal the call's end carries; the next invoke's opening and a block's close end a
    /// call too, but they belong to the region and the engine drops them.
    pub invoke_close: &'static str,
    pub cdata: bool,
    pub value_on_its_own_line: bool,
    pub tags_on_their_own_lines: bool,
    pub block_per_call: bool,
    pub typing: Typing,
    pub before_block: &'static str,
    pub tag_end: TagEnd,
    pub indexed_calls: bool,
    /// A tail held at the call's end that begins with one of these tokens is a tag the end cut
    /// short, never the model's text, and is dropped.
    pub structural_tokens: &'static [&'static str],
    pub(crate) stuttered_marker: Option<&'static str>,
    /// Whether the arguments may be one JSON object in place of the parameter tags, as one serving
    /// engine's parser for DSML reads an invoke.
    pub json_arguments: bool,
}

impl Tags {
    /// MiniMax M2's: `<parameter name="…">`, `</parameter>` and `</invoke>`, no CDATA.
    pub const MINIMAX_M2: Self = Self {
        parameter_open: "<parameter name=\"",
        parameter_close: "</parameter>",
        invoke_close: "</invoke>",
        cdata: false,
        value_on_its_own_line: false,
        tags_on_their_own_lines: true,
        block_per_call: false,
        typing: Typing::Declared,
        before_block: "\n",
        tag_end: TagEnd::Angle,
        indexed_calls: false,
        structural_tokens: &[],
        stuttered_marker: None,
        json_arguments: false,
    };
    /// Step 3's: `<steptml:parameter name="…">`, `</steptml:parameter>` and
    /// `</steptml:invoke><｜tool_call_end｜>`, nothing before the block; otherwise MiniMax M2's.
    pub const STEPTML: Self = Self {
        parameter_open: "<steptml:parameter name=\"",
        parameter_close: "</steptml:parameter>",
        invoke_close: "</steptml:invoke><｜tool_call_end｜>",
        cdata: false,
        value_on_its_own_line: false,
        tags_on_their_own_lines: false,
        block_per_call: false,
        typing: Typing::Declared,
        before_block: "",
        tag_end: TagEnd::Angle,
        indexed_calls: false,
        structural_tokens: &[],
        stuttered_marker: None,
        json_arguments: false,
    };
    /// dots3's: MiniMax M2's tags, a block around each call, every value on a line of its own.
    pub const DOTS3: Self = Self {
        parameter_open: "<parameter name=\"",
        parameter_close: "</parameter>",
        invoke_close: "</invoke>",
        cdata: false,
        value_on_its_own_line: true,
        tags_on_their_own_lines: true,
        block_per_call: true,
        typing: Typing::Declared,
        before_block: "\n",
        tag_end: TagEnd::Angle,
        indexed_calls: false,
        structural_tokens: &[],
        stuttered_marker: None,
        json_arguments: false,
    };
    /// MiniCPM5's: `<param name="…">`, `</param>` and `</function>`, a value a CDATA section when
    /// it holds `<`, `&` or a newline.
    pub const MINICPM5: Self = Self {
        parameter_open: "<param name=\"",
        parameter_close: "</param>",
        invoke_close: "</function>",
        cdata: true,
        value_on_its_own_line: false,
        tags_on_their_own_lines: false,
        block_per_call: false,
        typing: Typing::Declared,
        before_block: "\n",
        tag_end: TagEnd::Angle,
        indexed_calls: false,
        structural_tokens: &[],
        stuttered_marker: None,
        json_arguments: false,
    };
    /// DeepSeek's DSML: `<｜DSML｜ parameter name="…" string="…">` tags each on a line of its own,
    /// the value typed by its `string` attribute, or the arguments as one JSON object.
    pub const DSML: Self = Self {
        parameter_open: "<｜DSML｜ parameter name=\"",
        parameter_close: "</｜DSML｜ parameter>",
        invoke_close: "</｜DSML｜ invoke>",
        cdata: false,
        value_on_its_own_line: false,
        tags_on_their_own_lines: true,
        block_per_call: false,
        typing: Typing::StringAttribute,
        before_block: "\n\n",
        tag_end: TagEnd::Angle,
        indexed_calls: false,
        structural_tokens: &[],
        stuttered_marker: None,
        json_arguments: true,
    };
    /// DeepSeek's DSML as V4 spells it, with no space after the sentinel
    /// (`<｜DSML｜parameter name="…" string="…">`); otherwise [`Self::DSML`].
    pub const DSML_V4: Self = Self {
        parameter_open: "<｜DSML｜parameter name=\"",
        parameter_close: "</｜DSML｜parameter>",
        invoke_close: "</｜DSML｜invoke>",
        cdata: false,
        value_on_its_own_line: false,
        tags_on_their_own_lines: true,
        block_per_call: false,
        typing: Typing::StringAttribute,
        before_block: "\n\n",
        tag_end: TagEnd::Angle,
        indexed_calls: false,
        structural_tokens: &[],
        stuttered_marker: None,
        json_arguments: true,
    };
    /// Kimi K3's XTML: `<|open|>argument key="…" type="…"<|sep|>` tags, the value typed by its
    /// `type` attribute, the call tag carrying the model's index.
    pub const XTML: Self = Self {
        parameter_open: "<|open|>argument key=\"",
        parameter_close: "<|close|>argument<|sep|>",
        invoke_close: "<|close|>call<|sep|>",
        cdata: false,
        value_on_its_own_line: false,
        tags_on_their_own_lines: false,
        block_per_call: false,
        typing: Typing::TypeAttribute,
        before_block: "",
        tag_end: TagEnd::Marker("<|sep|>"),
        indexed_calls: true,
        structural_tokens: &["<|open|>", "<|close|>"],
        stuttered_marker: None,
        json_arguments: false,
    };

    fn is_cut_tag(&self, tail: &str) -> bool {
        !tail.is_empty()
            && self
                .structural_tokens
                .iter()
                .any(|token| tail.starts_with(token))
    }

    fn markers(&self) -> Vec<&'static str> {
        let mut markers = vec![self.parameter_open, self.parameter_close];
        if let TagEnd::Marker(marker) = self.tag_end {
            markers.push(marker);
        }
        markers
    }

    fn text(&self, tag: usize) -> &'static str {
        match tag {
            OPEN => self.parameter_open,
            CLOSE => self.parameter_close,
            _ => self.tag_end.text(),
        }
    }
}

/// The events of one invoke, from the bytes after `<invoke name="`.
#[derive(Clone, Debug)]
pub struct Assembler {
    id: String,
    tags: Tags,
    scanner: Scanner,
    object: Object,
    stage: Stage,
    json: Option<Box<named_arguments::Object>>,
    function: Option<Box<str>>,
    released: bool,
    /// A call in which the syntax refused bytes is no whole call, and nothing is made up for its
    /// close; a stuttered marker right before a parameter opener does not refuse it.
    refused: bool,
    marker_held: Option<&'static str>,
    /// A whole JSON object's closing brace, held: it leaves at the call's end, or with bytes the
    /// syntax refuses after the object, so that such a call has no whole arguments.
    close_held: bool,
    done: bool,
    /// The buffer the events of a piece the scanner held fill before they go out owned
    /// (`take_owned`): kept between pieces with its room.
    scratch: Events<'static>,
    provenance: Option<Box<Provenance>>,
}

#[derive(Clone, Debug, Default)]
struct Provenance {
    fed: usize,
    cursor: usize,
    origins: BTreeMap<usize, usize>,
}

#[derive(Clone, Debug)]
enum Stage {
    FunctionName,
    FunctionTail { name: String, start: usize },
    Between,
    ParameterName { start: usize },
    ParameterTail { key: String, start: usize },
    Value(ValueState),
    Json,
    AfterJson,
}

#[derive(Clone, Debug)]
struct ValueState {
    key: String,
    kind: Option<Kind>,
    start: usize,
    /// Where it ends, once a CDATA section closed; `carried` holds the closer after it.
    end: Option<usize>,
    written: bool,
    mode: Mode,
    cdata: Cdata,
    held: String,
    leading_newline_due: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cdata {
    Plain,
    Undecided,
    Inside,
    Done,
}

impl Assembler {
    /// An assembler positioned just after the quote that opens the call's name in its tag.
    pub fn new(index: u32, id: impl Into<String>, tags: Tags) -> Self {
        Self {
            id: id.into(),
            tags,
            scanner: Scanner::new(tags.markers()),
            object: Object::new(index),
            stage: Stage::FunctionName,
            json: None,
            function: None,
            released: false,
            refused: false,
            marker_held: None,
            close_held: false,
            done: false,
            scratch: Events::new(),
            provenance: None,
        }
    }

    fn structural_origin_allows(&self, text: &str) -> bool {
        let Some(provenance) = &self.provenance else {
            return true;
        };
        if !self
            .tags
            .structural_tokens
            .iter()
            .any(|atom| text.starts_with(atom))
        {
            return true;
        }
        provenance
            .origins
            .get(&provenance.cursor)
            .is_some_and(|&atom| text.starts_with(self.tags.structural_tokens[atom]))
    }

    /// Whether a call has started, that is, whether `ToolCallStart` has been pushed.
    pub fn started(&self) -> bool {
        self.function.is_some()
    }

    /// The invoke's closing tag in the family's spelling: the one terminal a started call's end
    /// carries.
    pub fn invoke_close(&self) -> &'static str {
        self.tags.invoke_close
    }

    /// The invoke's end: `terminal` is the closing tag the engine read (its bytes go into
    /// `ToolCallEnd`), or nothing when the block ended another way.
    pub fn close(mut self, terminal: &str, out: &mut Events) {
        if self.done {
            return;
        }
        self.release_held_marker(out);
        if self.json.is_some() {
            self.end_json(terminal, out);
            return;
        }
        let cut_tag = self.close_open_string(MalformedReason::OpenAtTheMarker, out);
        // The value's held bytes (a trailing newline that may be the template's framing) came
        // before the start of a tag the scanner holds: they leave in that order.
        let held = self.take_held();
        self.object.carried.push_str(&held);
        let held = self.scanner.held().to_string();
        self.object.carried.push_str(&held);
        if !self.started() {
            let why = if self.object.carried.is_empty() && terminal.is_empty() {
                None
            } else if matches!(self.stage, Stage::FunctionName) && self.object.carried.is_empty() {
                Some(MalformedReason::EmptyName)
            } else {
                Some(MalformedReason::ClosedBeforeTheName)
            };
            self.object.carried.push_str(terminal);
            if let Some(why) = why {
                self.object.refuse(why, out);
            }
            return;
        }
        match std::mem::replace(&mut self.stage, Stage::Between) {
            Stage::Between => {}
            // A value whose member left at its section's close: the whitespace carried after the
            // text that followed is the close's source, as between tags.
            Stage::Value(ValueState { written: true, .. }) => {}
            _ => {
                self.object.refuse(MalformedReason::TagCutShort, out);
                self.refused = true;
            }
        }
        if self.refused {
            self.object.drop_carried(out);
        } else {
            let source = Text::uncounted(std::mem::take(&mut self.object.carried));
            self.object.close(source, out);
        }
        // The tag the marker cut short came before the marker: it leaves before the call's end,
        // which carries the marker's bytes, so every byte keeps its place.
        if let Some(tail) = cut_tag {
            out.push(Event::Dropped {
                text: Text::uncounted(tail),
                why: DropReason::Wrapper,
            });
        }
        out.push(Event::ToolCallEnd {
            index: self.object.index,
            source: Text::uncounted(terminal.to_owned()),
            ended: CallEnd::Closed,
        });
        self.done = true;
    }

    /// A block that named no call is refused as `UnterminatedRegion`, since a `Malformed` event
    /// with bytes would end the reader's release of a refused output.
    pub fn finish(mut self, out: &mut Events) {
        if self.done {
            return;
        }
        self.release_held_marker(out);
        if self.json.is_some() {
            self.end_json("", out);
            return;
        }
        if !self.started() {
            let held = self.take_held();
            self.object.carried.push_str(&held);
            let held = self.scanner.held().to_string();
            self.object.carried.push_str(&held);
            self.object.refuse(MalformedReason::UnterminatedRegion, out);
            return;
        }
        let cut_tag = if matches!(self.stage, Stage::Value(_)) {
            self.cut_value(out)
        } else {
            let tail = self.scanner.set_aside();
            self.object.carried.push_str(&tail);
            self.object.drop_carried(out);
            None
        };
        end_cut_call(self.object.index, String::new(), "", out);
        if let Some(tail) = cut_tag {
            out.push(Event::Dropped {
                text: Text::uncounted(tail),
                why: DropReason::Wrapper,
            });
        }
        self.done = true;
    }

    fn cut_value(&mut self, out: &mut Events) -> Option<String> {
        let Stage::Value(value) = &mut self.stage else {
            return None;
        };
        if value.cdata == Cdata::Undecided {
            value.cdata = Cdata::Plain;
            let arrived = self.object.carried.split_off(value.start);
            self.section_text(Cow::Owned(arrived), out);
        }
        let Stage::Value(value) = &self.stage else {
            return None;
        };
        let section_closed = value.cdata == Cdata::Done;
        let mut text = self.take_held();
        // A held tail after a closed section, one that begins with a structural token, or, where
        // tags are text, a start of the closing tag is a tag the end cut short; anything else
        // held is the value's text.
        let tail = self.scanner.set_aside();
        let mut cut_tag = None;
        if !tail.is_empty() {
            if section_closed
                || (self.tags.is_cut_tag(&tail) && self.structural_origin_allows(&tail))
                || (self.tags.structural_tokens.is_empty()
                    && self.tags.parameter_close.starts_with(tail.as_str()))
            {
                cut_tag = Some(tail);
            } else {
                text.push_str(&tail);
            }
        }
        if self.tags.value_on_its_own_line && text == "\n" {
            if let Stage::Value(value) = &mut self.stage {
                if matches!(value.mode, Mode::Whole | Mode::Undecided) && value.end.is_none() {
                    value.end = Some(self.object.carried.len());
                }
            }
            self.object.carried.push('\n');
        } else {
            self.value_bytes(Cow::Owned(text), out);
        }
        let Stage::Value(value) = &mut self.stage else {
            return cut_tag;
        };
        if value.written {
            self.object.drop_carried(out);
            return cut_tag;
        }
        let fragment = match value.mode {
            Mode::Streaming { opened: true } => None,
            Mode::Streaming { opened: false } => Some(self.object.member(&value.key, "\"")),
            Mode::Whole | Mode::Undecided => {
                let raw = held_text(&self.object.carried, value.start, value.end);
                let written = if section_closed {
                    json(raw, value.kind)
                } else {
                    cut_json(raw)
                };
                Some(self.object.member(&value.key, &written))
            }
        };
        value.written = true;
        match fragment {
            Some(fragment) => {
                let source = Text::uncounted(std::mem::take(&mut self.object.carried));
                self.object.push_fragment(fragment, source, out);
            }
            None => self.object.drop_carried(out),
        }
        cut_tag
    }

    /// The stream's stop inside the invoke: the model's own end of output, not a cut.
    pub fn stop(mut self, as_marker: bool, out: &mut Events) {
        if self.done {
            return;
        }
        self.release_held_marker(out);
        if self.json.is_some() {
            self.end_json("", out);
            return;
        }
        let string_open = matches!(
            self.stage,
            Stage::Value(ValueState {
                mode: Mode::Streaming { opened: true },
                ..
            })
        );
        let whole = !self.refused
            && matches!(
                self.stage,
                Stage::Between | Stage::Value(ValueState { written: true, .. })
            );
        if !string_open && self.started() && !as_marker && whole {
            super::open_at_the_stop(out);
        }
        let cut_tag = self.close_open_string(MalformedReason::OpenAtTheStop, out);
        self.close("", out);
        if let Some(tail) = cut_tag {
            out.push(Event::Dropped {
                text: Text::uncounted(tail),
                why: DropReason::Wrapper,
            });
        }
    }

    fn close_open_string(&mut self, why: MalformedReason, out: &mut Events) -> Option<String> {
        if !matches!(
            self.stage,
            Stage::Value(ValueState {
                mode: Mode::Streaming { opened: true },
                ..
            })
        ) {
            return None;
        }
        let section_closed = matches!(
            &self.stage,
            Stage::Value(ValueState {
                cdata: Cdata::Done,
                ..
            })
        );
        let mut cut_tag = None;
        let mut text = self.take_held();
        if !section_closed {
            let tail = self.scanner.set_aside();
            if self.tags.is_cut_tag(&tail) && self.structural_origin_allows(&tail) {
                cut_tag = Some(tail);
            } else {
                text.push_str(&tail);
            }
        }
        if self.tags.value_on_its_own_line && text == "\n" {
            self.object.carried.push('\n');
        } else {
            self.value_bytes(Cow::Owned(text), out);
        }
        super::left_open(why, out);
        self.object.close_member("\"".to_string(), "", out);
        self.stage = Stage::Between;
        cut_tag
    }

    fn tag(&mut self, tag: usize, declared: &Declared, out: &mut Events) {
        let bytes = self.tags.text(tag);
        match &self.stage {
            Stage::Between => self.tag_between(tag, out),
            Stage::FunctionTail { .. } | Stage::ParameterTail { .. } if tag == END => {
                self.end_tail(declared, out);
            }
            Stage::Value(_) if tag == CLOSE => self.close_value(bytes, out),
            Stage::Value(_) => self.text(bytes, declared, out),
            Stage::Json => self.json_text(bytes, out),
            Stage::AfterJson => self.release(bytes, MalformedReason::TagOutOfPlace, out),
            _ => {
                self.report(MalformedReason::TagCutShort, out);
                self.stage = Stage::Between;
                if self.started() {
                    self.tag_between(tag, out);
                } else {
                    self.release(bytes, MalformedReason::TagOutOfPlace, out);
                }
            }
        }
    }

    fn tag_between(&mut self, tag: usize, out: &mut Events) {
        let bytes = self.tags.text(tag);
        match self.marker_held.take() {
            Some(marker) if tag == OPEN && Some(marker) == self.tags.stuttered_marker => {
                self.report_between(marker, MalformedReason::TextBetweenTags, out);
            }
            Some(marker) => self.release(marker, MalformedReason::TextBetweenTags, out),
            None => {}
        }
        if tag == OPEN && self.started() {
            self.object.carried.push_str(bytes);
            self.stage = Stage::ParameterName {
                start: self.object.carried.len(),
            };
        } else {
            self.release(bytes, MalformedReason::TagOutOfPlace, out);
        }
    }

    fn text<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) {
        match &self.stage {
            Stage::FunctionName => match text.split_once('"') {
                Some((head, rest)) => {
                    self.object.carried.push_str(head);
                    // The name's bytes stay carried: they are the start's source.
                    let name = self.object.carried.clone();
                    self.object.carried.push('"');
                    if name.is_empty() {
                        self.report(MalformedReason::EmptyName, out);
                        self.stage = Stage::Between;
                    } else {
                        self.stage = Stage::FunctionTail {
                            name,
                            start: self.object.carried.len(),
                        };
                    }
                    self.text(rest, declared, out);
                }
                None => self.object.carried.push_str(text),
            },
            Stage::FunctionTail { .. } | Stage::ParameterTail { .. }
                if matches!(self.tags.tag_end, TagEnd::Marker(_)) =>
            {
                self.object.carried.push_str(text);
            }
            Stage::FunctionTail { .. } | Stage::ParameterTail { .. } => {
                match text.split_once('>') {
                    Some((head, rest)) => {
                        self.object.carried.push_str(head);
                        self.end_tail(declared, out);
                        self.text(rest, declared, out);
                    }
                    None => self.object.carried.push_str(text),
                }
            }
            Stage::Between => self.text_or_object(text, out),
            Stage::AfterJson => self.text_between(text, out),
            Stage::Json => self.json_text(text, out),
            Stage::ParameterName { start } => {
                let start = *start;
                match text.split_once('"') {
                    Some((head, rest)) => {
                        self.object.carried.push_str(head);
                        let key = self.object.carried[start..].to_string();
                        self.object.carried.push('"');
                        if key.is_empty() {
                            self.report(MalformedReason::EmptyName, out);
                            self.stage = Stage::Between;
                        } else {
                            self.stage = Stage::ParameterTail {
                                key,
                                start: self.object.carried.len(),
                            };
                        }
                        self.text(rest, declared, out);
                    }
                    None => self.object.carried.push_str(text),
                }
            }
            Stage::Value(_) => self.value_text(text, out),
        }
    }

    fn end_tail(&mut self, declared: &Declared, out: &mut Events) {
        let marker = self.tags.tag_end.text();
        match std::mem::replace(&mut self.stage, Stage::Between) {
            Stage::FunctionTail { name, start } => {
                let tail = self.object.carried[start..].to_string();
                self.object.carried.push_str(marker);
                self.start_call(name, &tail, out);
            }
            Stage::ParameterTail { key, start } => {
                let tail = self.object.carried[start..].to_string();
                self.object.carried.push_str(marker);
                self.open_value(key, &tail, declared, out);
            }
            other => self.stage = other,
        }
    }

    /// Whether `word`, the first text between a call's tags that is not whitespace, opens the
    /// arguments as one JSON object: the family's tags let them be one
    /// ([`Tags::json_arguments`]), the call is named, nothing was read or refused inside it yet,
    /// and the word begins with `{`. It is asked only where the syntax would refuse the word
    /// ([`Self::text_or_object`]), so the whitespace between two tags pays nothing for it.
    fn opens_json(&self, word: &str) -> bool {
        self.tags.json_arguments
            && self.started()
            && !self.refused
            && !self.released
            && self.marker_held.is_none()
            && self.object.is_empty()
            && word.starts_with('{')
    }

    #[cold]
    #[inline(never)]
    fn open_json<'d>(&mut self, object: &'d str, out: &mut Events<'d>) {
        self.object.drop_carried(out);
        self.json = Some(Box::new(named_arguments::Object::new(self.object.index)));
        self.stage = Stage::Json;
        self.json_text(object, out);
    }

    #[inline(never)]
    fn json_text<'d>(&mut self, text: &'d str, out: &mut Events<'d>) {
        let Some(object) = self.json.as_mut() else {
            return;
        };
        let taken = object.read(text, out);
        if object.closed() {
            let whole = object.whole();
            object.give_back();
            self.close_held = whole && take_back_the_brace(out);
            debug_assert!(
                !whole || self.close_held,
                "a whole object's last event is the fragment that carries its brace"
            );
            self.stage = Stage::AfterJson;
            self.text_between(&text[taken..], out);
        }
    }

    fn json_held(&mut self, out: &mut Events) {
        if !matches!(self.stage, Stage::Json) {
            return;
        }
        let held = self.scanner.set_aside();
        if held.is_empty() {
            return;
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        super::take_owned(&held, &mut scratch, out, |held, out| {
            self.json_text(held, out);
        });
        self.scratch = scratch;
    }

    #[cold]
    #[inline(never)]
    fn end_json(&mut self, terminal: &str, out: &mut Events) {
        self.json_held(out);
        if let Some(object) = self.json.take() {
            object.cut(out);
        }
        if std::mem::take(&mut self.close_held) {
            self.object.push_fragment("}", Text::uncounted("}"), out);
        }
        self.stage = Stage::AfterJson;
        let held = self.scanner.set_aside();
        self.object.carried.push_str(&held);
        self.object.drop_carried(out);
        out.push(Event::ToolCallEnd {
            index: self.object.index,
            source: Text::uncounted(terminal.to_owned()),
            ended: CallEnd::Closed,
        });
        self.done = true;
    }

    fn text_or_object<'d>(&mut self, text: &'d str, out: &mut Events<'d>) {
        let word = text.trim_start_matches(char::is_whitespace);
        if word.is_empty() {
            self.text_between(text, out);
        } else if self.opens_json(word) {
            self.object
                .carried
                .push_str(&text[..text.len() - word.len()]);
            self.open_json(word, out);
        } else {
            self.text_between(text, out);
        }
    }

    fn text_between(&mut self, text: &str, out: &mut Events) {
        for (run, space) in runs(text) {
            if !space && self.hold_marker_prefix(run) {
                continue;
            }
            self.release_held_marker(out);
            if space {
                self.object.carried.push_str(run);
            } else {
                self.release(run, MalformedReason::TextBetweenTags, out);
            }
        }
    }

    fn hold_marker_prefix(&mut self, run: &str) -> bool {
        if !matches!(self.stage, Stage::Between) || !self.started() {
            return false;
        }
        let held = self.marker_held.map_or(0, str::len);
        let Some(prefix) = self.tags.stuttered_marker.and_then(|marker| {
            marker[held..]
                .starts_with(run)
                .then(|| &marker[..held + run.len()])
        }) else {
            return false;
        };
        self.marker_held = Some(prefix);
        true
    }

    fn release_held_marker(&mut self, out: &mut Events) {
        if let Some(marker) = self.marker_held.take() {
            self.release(marker, MalformedReason::TextBetweenTags, out);
        }
    }

    fn release(&mut self, text: &str, why: MalformedReason, out: &mut Events) {
        self.report_between(text, why, out);
        self.refused |= self.started();
    }

    fn report_between(&mut self, text: &str, why: MalformedReason, out: &mut Events) {
        if std::mem::take(&mut self.close_held) {
            self.object.carried.insert(0, '}');
            self.released = true;
        }
        if !self.released {
            self.object.drop_carried(out);
        }
        self.object.carried.push_str(text);
        self.object.refuse(why, out);
        self.released = true;
    }

    fn report(&mut self, why: MalformedReason, out: &mut Events) {
        if self.object.carried.is_empty() {
            return;
        }
        self.object.refuse(why, out);
        self.released = true;
        self.refused |= self.started();
    }

    fn start_call(&mut self, name: String, tail: &str, out: &mut Events) {
        self.function = Some(name.as_str().into());
        // DSML permits whitespace before the tag's closing angle, as the reference invoke regex
        // does; the source bytes stay on the start event.
        let dsml_whitespace = matches!(self.tags.typing, Typing::StringAttribute)
            && matches!(self.tags.tag_end, TagEnd::Angle)
            && tail.trim().is_empty();
        if tail.is_empty() || dsml_whitespace || (self.tags.indexed_calls && is_index(tail)) {
            out.push(Event::ToolCallStart {
                index: self.object.index,
                id: self.id.clone(),
                name,
                source: Text::uncounted(std::mem::take(&mut self.object.carried)),
            });
        } else {
            let end = self.tags.tag_end.text();
            let tag_end = self.object.carried.len() - tail.len() - end.len();
            let mut after = self.object.carried.split_off(tag_end);
            let close = after.split_off(after.len() - end.len());
            out.push(Event::ToolCallStart {
                index: self.object.index,
                id: self.id.clone(),
                name,
                source: Text::uncounted(std::mem::take(&mut self.object.carried)),
            });
            super::refuse(after, MalformedReason::TagTail, out);
            self.refused = true;
            self.object.carried.push_str(&close);
        }
        self.stage = Stage::Between;
        self.released = false;
    }

    fn open_value(&mut self, key: String, tail: &str, declared: &Declared, out: &mut Events) {
        let (kind, mode) = match (self.tags.typing, tail) {
            (Typing::Declared, "") => {
                let function = self.function.as_deref().unwrap_or_default();
                let kind = declared.kind(function, &key);
                let mode = match kind {
                    Some(Kind::String) => Mode::Streaming { opened: false },
                    Some(Kind::NullableString) => Mode::Undecided,
                    Some(Kind::Integer | Kind::Array | Kind::Object) | None => Mode::Whole,
                };
                (kind, mode)
            }
            // The reference DSML parameter grammar accepts whitespace
            // around the string attribute, including before `>`.
            (Typing::StringAttribute, tail)
                if tail.chars().next().is_some_and(char::is_whitespace)
                    && tail.trim() == STRING_TRUE.trim() =>
            {
                (None, Mode::Streaming { opened: false })
            }
            (Typing::StringAttribute, tail)
                if tail.chars().next().is_some_and(char::is_whitespace)
                    && tail.trim() == STRING_FALSE.trim() =>
            {
                (None, Mode::Whole)
            }
            (Typing::TypeAttribute, tail) if typed(tail).is_some_and(|kind| kind == "string") => {
                (None, Mode::Streaming { opened: false })
            }
            (Typing::TypeAttribute, tail) if typed(tail).is_some() => (None, Mode::Whole),
            _ => {
                self.report(MalformedReason::TagTail, out);
                self.stage = Stage::Between;
                return;
            }
        };
        self.stage = Stage::Value(ValueState {
            key,
            kind,
            start: self.object.carried.len(),
            end: None,
            written: false,
            mode,
            cdata: if self.tags.cdata {
                Cdata::Undecided
            } else {
                Cdata::Plain
            },
            held: String::new(),
            leading_newline_due: self.tags.value_on_its_own_line,
        });
        self.released = false;
    }

    fn value_text<'d>(&mut self, text: &'d str, out: &mut Events<'d>) {
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        if text.is_empty() {
            return;
        }
        if value.leading_newline_due {
            value.leading_newline_due = false;
            if let Some(rest) = text.strip_prefix('\n') {
                self.object.carried.push('\n');
                value.start += 1;
                self.value_text(rest, out);
                return;
            }
        }
        match value.cdata {
            Cdata::Undecided => {
                self.object.carried.push_str(text);
                let so_far = &self.object.carried[value.start..];
                if so_far.len() < CDATA_OPEN.len() {
                    if CDATA_OPEN.starts_with(so_far) {
                        return;
                    }
                    value.cdata = Cdata::Plain;
                } else if so_far.starts_with(CDATA_OPEN) {
                    value.cdata = Cdata::Inside;
                    value.start += CDATA_OPEN.len();
                } else {
                    value.cdata = Cdata::Plain;
                }
                let arrived = self.object.carried.split_off(value.start);
                self.section_text(Cow::Owned(arrived), out);
            }
            _ => self.section_text(Cow::Borrowed(text), out),
        }
    }

    fn section_text<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        match value.cdata {
            Cdata::Inside => {
                let pending = joined_to(std::mem::take(&mut value.held), text);
                if let Some(at) = pending.find(CDATA_CLOSE) {
                    let inside = part(&pending, 0..at);
                    let after = part(&pending, at + CDATA_CLOSE.len()..pending.len());
                    self.value_bytes(inside, out);
                    if let Stage::Value(value) = &mut self.stage {
                        value.cdata = Cdata::Done;
                        if matches!(value.mode, Mode::Whole | Mode::Undecided) {
                            value.end = Some(self.object.carried.len());
                        }
                    }
                    self.object.carried.push_str(CDATA_CLOSE);
                    self.section_text(after, out);
                } else {
                    // A trailing `]]` or `]` may be the closer's start: held. Both are ASCII, so
                    // the split falls on a character boundary.
                    let keep = if pending.ends_with("]]") {
                        2
                    } else if pending.ends_with(']') {
                        1
                    } else {
                        0
                    };
                    let give = part(&pending, 0..pending.len() - keep);
                    value.held = pending[pending.len() - keep..].to_string();
                    self.value_bytes(give, out);
                }
            }
            Cdata::Done => self.after_the_section(&text, out),
            Cdata::Plain | Cdata::Undecided if self.tags.value_on_its_own_line => {
                let (give, hold) = match joined_to(std::mem::take(&mut value.held), text) {
                    Cow::Borrowed(text) => match text.strip_suffix('\n') {
                        Some(give) => (Cow::Borrowed(give), true),
                        None => (Cow::Borrowed(text), false),
                    },
                    Cow::Owned(mut text) => {
                        let hold = text.ends_with('\n');
                        if hold {
                            text.pop();
                        }
                        (Cow::Owned(text), hold)
                    }
                };
                if hold {
                    value.held.push('\n');
                }
                self.value_bytes(give, out);
            }
            Cdata::Plain | Cdata::Undecided => self.value_bytes(text, out),
        }
    }

    fn after_the_section(&mut self, text: &str, out: &mut Events) {
        if runs(text).any(|(_, space)| !space) {
            self.write_held_value(out);
        }
        self.text_between(text, out);
    }

    fn write_held_value(&mut self, out: &mut Events) {
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        let Some(end) = value.end else {
            return;
        };
        if value.written || !matches!(value.mode, Mode::Whole | Mode::Undecided) {
            return;
        }
        let closer_end = (end + CDATA_CLOSE.len()).min(self.object.carried.len());
        let after = self.object.carried.split_off(closer_end);
        let written = json(
            held_text(&self.object.carried, value.start, value.end),
            value.kind,
        );
        let fragment = self.object.member(&value.key, &written);
        let source = Text::uncounted(std::mem::take(&mut self.object.carried));
        self.object.push_fragment(fragment, source, out);
        self.object.carried = after;
        value.written = true;
    }

    fn take_held(&mut self) -> String {
        match &mut self.stage {
            Stage::Value(value) => std::mem::take(&mut value.held),
            _ => String::new(),
        }
    }

    fn value_bytes<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        self.object
            .value_bytes(&value.key, value.start, &mut value.mode, text, out);
    }

    fn close_value(&mut self, tag: &str, out: &mut Events) {
        let held = self.take_held();
        if self.tags.value_on_its_own_line && held == "\n" {
            if let Stage::Value(value) = &mut self.stage {
                if matches!(value.mode, Mode::Whole | Mode::Undecided) && value.end.is_none() {
                    value.end = Some(self.object.carried.len());
                }
            }
            self.object.carried.push('\n');
        } else {
            self.value_bytes(Cow::Owned(held), out);
        }
        let Stage::Value(value) = &self.stage else {
            return;
        };
        let fragment = if value.written {
            None
        } else {
            Some(match value.mode {
                Mode::Streaming { opened: true } => "\"".to_string(),
                Mode::Streaming { opened: false } => self.object.member(&value.key, "\"\""),
                Mode::Whole | Mode::Undecided => {
                    let written = json(
                        held_text(&self.object.carried, value.start, value.end),
                        value.kind,
                    );
                    self.object.member(&value.key, &written)
                }
            })
        };
        match fragment {
            Some(fragment) => self.object.close_member(fragment, tag, out),
            None => {
                self.object.carried.push_str(tag);
                self.object.drop_carried(out);
            }
        }
        self.stage = Stage::Between;
        self.released = false;
    }
}

fn joined_to<'d>(mut held: String, text: Cow<'d, str>) -> Cow<'d, str> {
    if held.is_empty() {
        text
    } else {
        held.push_str(&text);
        Cow::Owned(held)
    }
}

fn is_index(tail: &str) -> bool {
    tail.strip_prefix(" index=\"")
        .and_then(|rest| rest.strip_suffix('"'))
        .is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()))
}

fn typed(tail: &str) -> Option<&str> {
    tail.strip_prefix(" type=\"")
        .and_then(|rest| rest.strip_suffix('"'))
        .filter(|kind| TYPES.contains(kind))
}

fn take_back_the_brace(out: &mut Events) -> bool {
    let Some(Event::ToolCallArguments { json, source, .. }) = out.as_mut_slice().last_mut() else {
        return false;
    };
    if !json.ends_with('}') || !source.text.ends_with('}') {
        return false;
    }
    match (json.len(), source.text.len()) {
        (1, 1) => {
            out.pop();
            return true;
        }
        (1, _) | (_, 1) => return false,
        _ => {}
    }
    for text in [json, &mut source.text] {
        match text {
            Cow::Borrowed(borrowed) => {
                let whole = *borrowed;
                *borrowed = &whole[..whole.len() - 1];
            }
            Cow::Owned(owned) => {
                owned.pop();
            }
        }
    }
    true
}

impl TaggedAssembler for Assembler {
    fn done(&self) -> bool {
        self.done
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
    fn note_structural_origins(
        &mut self,
        piece: Range<usize>,
        origins: &BTreeMap<usize, usize>,
        atoms: &[String],
    ) {
        if self.tags.structural_tokens.is_empty() {
            return;
        }
        let provenance = self.provenance.get_or_insert_with(Box::default);
        provenance
            .origins
            .retain(|start, _| *start >= provenance.cursor);
        for (&start, &atom) in origins.range(piece.clone()) {
            if let Some(index) = self
                .tags
                .structural_tokens
                .iter()
                .position(|text| *text == atoms[atom])
            {
                provenance
                    .origins
                    .insert(provenance.fed + (start - piece.start), index);
            }
        }
        provenance.fed += piece.end - piece.start;
    }

    fn feed<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize {
        if self.provenance.is_none() {
            TaggedAssembler::feed(self, text, declared, out);
        } else if !self.done {
            let scanned = self.scanner.feed(text);
            for piece in scanned.pieces_of_delta() {
                let length = match &piece {
                    Piece::Text(text) => text.len(),
                    Piece::Marker(tag) => self.tags.text(*tag).len(),
                };
                let piece = match piece {
                    Piece::Marker(tag) if !self.structural_origin_allows(self.tags.text(tag)) => {
                        Piece::Text(Cow::Borrowed(self.tags.text(tag)))
                    }
                    other => other,
                };
                self.take(piece, declared, out);
                if let Some(provenance) = &mut self.provenance {
                    provenance.cursor += length;
                }
            }
            self.scanner.reclaim(scanned);
        }
        text.len()
    }

    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool {
        if terminal == self.invoke_close() || !self.started() {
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

    fn stop(self: Box<Self>, as_marker: bool, out: &mut Events) {
        (*self).stop(as_marker, out);
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        json::{PartialJson, Prefix},
        tagged::{dropped, nothing_empty, refused, shown},
        testing::{arguments, bytes, malformed},
    };

    fn declared() -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "f".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "s": {"type": "string"},
                    "n": {"type": "integer"},
                    "ns": {"type": ["string", "null"]},
                    "o": {"type": "object"},
                    "b": {"type": "boolean"},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    fn run<'p>(pieces: &[&'p str], cut: bool) -> Vec<Event<'p>> {
        run_with(Tags::MINIMAX_M2, pieces, cut)
    }

    fn run_with<'p>(tags: Tags, pieces: &[&'p str], cut: bool) -> Vec<Event<'p>> {
        let mut assembler = Assembler::new(0, "call_0", tags);
        let mut out = Events::new();
        let declared = declared();
        for &piece in pieces {
            assembler.feed(piece, &declared, &mut out);
        }
        if cut {
            assembler.finish(&mut out);
        } else {
            assembler.close(tags.invoke_close, &mut out);
        }
        out.drain()
    }

    fn stopped<'p>(tags: Tags, pieces: &[&'p str], as_marker: bool) -> Vec<Event<'p>> {
        let mut assembler = Assembler::new(0, "call_0", tags);
        let mut out = Events::new();
        let declared = declared();
        for &piece in pieces {
            assembler.feed(piece, &declared, &mut out);
        }
        assembler.stop(as_marker, &mut out);
        out.drain()
    }

    #[test]
    fn a_stutter_is_enabled_only_by_the_format_table() {
        const CALL: &str = concat!(
            "f\">\n<｜DSML｜parameter name=\"a\" string=\"false\">7</｜DSML｜parameter>\n",
            "｜DSML｜<｜DSML｜parameter name=\"b\" string=\"false\">4</｜DSML｜parameter>\n"
        );
        let opted_in = Tags {
            stuttered_marker: Some("｜DSML｜"),
            ..Tags::DSML_V4
        };
        for (tags, written) in [
            (Tags::DSML_V4, r#"{"a": 7, "b": 4"#),
            (opted_in, r#"{"a": 7, "b": 4}"#),
        ] {
            let events = run_with(tags, &[CALL], false);
            assert_eq!(arguments(&events), written, "{tags:?}");
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::TextBetweenTags)],
                "{tags:?}"
            );
            assert_eq!(refused(&events), ["｜DSML｜"], "{tags:?}");
        }
    }

    #[test]
    fn a_held_marker_prefix_is_refused_when_the_stream_ends() {
        let tags = Tags {
            stuttered_marker: Some("｜DSML｜"),
            ..Tags::DSML_V4
        };
        let events = run_with(
            tags,
            &["f\">\n<｜DSML｜parameter name=\"a\" string=\"false\">7</｜DSML｜parameter>\n｜DSM"],
            true,
        );
        assert_eq!(
            (arguments(&events), shown(&events)),
            (r#"{"a": 7"#.to_string(), String::new())
        );
        assert_eq!(refused(&events), ["｜DSM"]);
    }

    #[test]
    fn a_held_marker_prefix_is_refused_when_the_stream_stops() {
        let tags = Tags {
            stuttered_marker: Some("｜DSML｜"),
            ..Tags::DSML_V4
        };
        let events = stopped(
            tags,
            &["f\">\n<｜DSML｜parameter name=\"a\" string=\"false\">7</｜DSML｜parameter>\n｜DSM"],
            false,
        );
        assert_eq!(
            (arguments(&events), shown(&events)),
            (r#"{"a": 7"#.to_string(), String::new())
        );
        assert_eq!(refused(&events), ["｜DSM"]);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::TextBetweenTags)]
        );
    }

    #[test]
    fn dsml_whitespace_preserves_values_and_source_across_chunk_boundaries() {
        for tags in [Tags::DSML, Tags::DSML_V4] {
            for invoke_space in ["", " ", "\t", "\r\n", "\u{a0}"] {
                for separator in [" ", "  ", "\t", "\n", "\u{a0}"] {
                    for tail in ["", " ", "\t", "\r\n", "\u{a0}"] {
                        let string = "  café\n\t\"kept\"  ";
                        let text = format!(
                            "f\"{invoke_space}>{open}s\"{separator}string=\"true\"{tail}>{string}{close}{open}n\"{separator}string=\"false\"{tail}> 2 {close}",
                            open = tags.parameter_open,
                            close = tags.parameter_close,
                        );
                        for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                            let events = run_with(tags, &[&text[..split], &text[split..]], false);
                            assert_eq!(bytes(&events), format!("{text}{}", tags.invoke_close));
                            assert_eq!(
                                serde_json::from_str::<serde_json::Value>(&arguments(&events))
                                    .expect("whole arguments"),
                                value!({"s": string, "n": 2}),
                                "{invoke_space:?} {separator:?} {tail:?} at {split}",
                            );
                            assert!(!events
                                .iter()
                                .any(|event| matches!(event, Event::Malformed { .. })));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dsml_whitespace_does_not_accept_other_attributes_or_missing_separators() {
        for tags in [Tags::DSML, Tags::DSML_V4] {
            for tail in [
                "string=\"true\"",
                " string=\"true\"junk",
                " other=\"true\"",
                " string =\"true\"",
            ] {
                let text = format!(
                    "f\">{}s\"{tail}>private{}",
                    tags.parameter_open, tags.parameter_close
                );
                for split in text.char_indices().map(|(at, _)| at).chain([text.len()]) {
                    let events = run_with(tags, &[&text[..split], &text[split..]], false);
                    assert_eq!(bytes(&events), format!("{text}{}", tags.invoke_close));
                    assert!(events.iter().any(|event| matches!(
                        event,
                        Event::Malformed {
                            why: MalformedReason::TagTail,
                            ..
                        }
                    )));
                    assert!(
                        serde_json::from_str::<serde_json::Value>(&arguments(&events)).is_err()
                    );
                }
            }
        }
        let events = run_with(Tags::MINIMAX_M2, &["f\" >"], false);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: MalformedReason::TagTail,
                ..
            }
        )));
    }

    #[test]
    fn an_object_value_the_json_reader_does_not_take_is_a_string_whole_and_cut() {
        let past = PartialJson::DEFAULT_MAX_DEPTH;
        let deep = format!("{}1{}", "[".repeat(past), "]".repeat(past));
        let argument = |value: &str| {
            format!(
                "f\" index=\"1\"<|sep|><|open|>argument key=\"o\" type=\"object\"<|sep|>{value}"
            )
        };
        let closed = format!("{}<|close|>argument<|sep|>", argument(&deep));
        assert_eq!(
            arguments(&run_with(Tags::XTML, &[&closed], false)),
            format!("{{\"o\": \"{deep}\"}}")
        );
        for cut in [
            "[".repeat(past),
            "{\"\\u1\"=".to_string(),
            "{\"\\u1\"".to_string(),
            "[\"\\u1\"]".to_string(),
        ] {
            let piece = argument(&cut);
            let events = run_with(Tags::XTML, &[&piece], true);
            let written = arguments(&events);
            assert!(
                written.starts_with("{\"o\": \""),
                "{cut:?}: {written:?} does not open a string"
            );
            assert!(
                Prefix::default().feed(&written).is_none(),
                "{cut:?}: {written:?} is no prefix the crate's JSON judge takes"
            );
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::UnterminatedRegion)],
                "{cut:?}"
            );
        }
    }

    #[test]
    fn a_tag_the_marker_cut_short_leaves_before_the_calls_end() {
        let call = concat!(
            "f\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"b\" type=\"string\"<|sep|>x<|close|>argument"
        );
        let events = run_with(Tags::XTML, &[call], false);
        assert_eq!(arguments(&events), r#"{"b": "x"}"#);
        assert_eq!(dropped(&events), vec!["<|close|>argument".to_string()]);
        assert!(matches!(
            events.last(),
            Some(Event::ToolCallEnd { source, .. }) if source.text == Tags::XTML.invoke_close
        ));
        assert_eq!(bytes(&events), format!("{call}{}", Tags::XTML.invoke_close));
    }

    const XTML_CALL: &str = concat!(
        "get_user_info\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"user_id\" type=\"number\"<|sep|>7890<|close|>argument<|sep|>",
        "<|open|>argument key=\"special\" type=\"string\"<|sep|>black<|close|>argument<|sep|>",
        "<|open|>argument key=\"prefs\" type=\"object\"<|sep|>{\"size\": \"large\"}",
        "<|close|>argument<|sep|>"
    );

    #[test]
    fn an_xtml_call_gives_its_name_its_typed_arguments_and_every_byte_however_it_is_cut() {
        let whole = run_with(Tags::XTML, &[XTML_CALL], false);
        nothing_empty(&whole);
        assert!(matches!(
            &whole[0],
            Event::ToolCallStart { name, id, .. } if name == "get_user_info" && id == "call_0"
        ));
        assert_eq!(
            arguments(&whole),
            r#"{"user_id": 7890, "special": "black", "prefs": {"size": "large"}}"#
        );
        assert!(matches!(whole.last(), Some(Event::ToolCallEnd { .. })));
        let all = format!("{XTML_CALL}{}", Tags::XTML.invoke_close);
        assert_eq!(bytes(&whole), all);
        for cut in (1..XTML_CALL.len()).filter(|&cut| XTML_CALL.is_char_boundary(cut)) {
            let events = run_with(Tags::XTML, &[&XTML_CALL[..cut], &XTML_CALL[cut..]], false);
            nothing_empty(&events);
            assert_eq!(arguments(&events), arguments(&whole), "cut at {cut}");
            assert_eq!(bytes(&events), all, "cut at {cut}");
        }
    }

    #[test]
    fn the_six_xtml_types_are_written_as_the_model_wrote_them_and_a_string_streams() {
        let call = concat!(
            "f\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"s\" type=\"string\"<|sep|>12<|close|>argument<|sep|>",
            "<|open|>argument key=\"n\" type=\"number\"<|sep|>1.5<|close|>argument<|sep|>",
            "<|open|>argument key=\"b\" type=\"boolean\"<|sep|>true<|close|>argument<|sep|>",
            "<|open|>argument key=\"z\" type=\"null\"<|sep|>null<|close|>argument<|sep|>",
            "<|open|>argument key=\"a\" type=\"array\"<|sep|>[1, \"x\"]<|close|>argument<|sep|>",
            "<|open|>argument key=\"o\" type=\"object\"<|sep|>{\"k\": null}<|close|>argument<|sep|>"
        );
        let events = run_with(Tags::XTML, &[call], false);
        assert_eq!(
            arguments(&events),
            r#"{"s": "12", "n": 1.5, "b": true, "z": null, "a": [1, "x"], "o": {"k": null}}"#
        );
        let streamed = run_with(
            Tags::XTML,
            &[
                "f\" index=\"2\"<|sep|><|open|>argument key=\"s\" type=\"string\"<|sep|>he",
                "llo<|close|>argument<|sep|>",
            ],
            false,
        );
        let fragments: Vec<&str> = streamed
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(fragments, [r#"{"s": ""#, "he", "llo", "\"", "}"]);
    }

    #[test]
    fn an_xtml_type_the_syntax_lacks_and_a_tail_that_is_no_index_are_refused() {
        let call = concat!(
            "f\" index=\"x\"<|sep|>",
            "<|open|>argument key=\"a\" type=\"date\"<|sep|>2026<|close|>argument<|sep|>",
            "<|open|>argument key=\"b\" type=\"number\"<|sep|>2<|close|>argument<|sep|>"
        );
        let events = run_with(Tags::XTML, &[call], false);
        assert_eq!(arguments(&events), r#"{"b": 2"#);
        assert!(
            malformed(&events).iter().all(|(text, _)| text.is_empty()),
            "{:?}",
            malformed(&events)
        );
        let refused = refused(&events);
        assert!(refused.contains(&" index=\"x\"".to_string()), "{refused:?}");
        assert!(
            refused.contains(&"<|sep|><|open|>argument key=\"a\" type=\"date\"<|sep|>".to_string()),
            "{refused:?}"
        );
        assert_eq!(bytes(&events), format!("{call}{}", Tags::XTML.invoke_close));
    }

    #[test]
    fn an_xtml_call_tag_without_an_index_is_a_call_all_the_same() {
        let call = concat!(
            "f\"<|sep|>",
            "<|open|>argument key=\"a\" type=\"number\"<|sep|>1<|close|>argument<|sep|>"
        );
        let events = run_with(Tags::XTML, &[call], false);
        assert!(matches!(
            &events[0],
            Event::ToolCallStart { name, source, .. } if name == "f" && source.text == "f\"<|sep|>"
        ));
        assert_eq!(arguments(&events), r#"{"a": 1}"#);
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn an_xtml_value_the_end_or_the_close_cut_leaves_the_arguments_no_whole_value() {
        let cut = run_with(
            Tags::XTML,
            &["f\" index=\"1\"<|sep|><|open|>argument key=\"s\" type=\"string\"<|sep|>par"],
            true,
        );
        assert_eq!(arguments(&cut), r#"{"s": "par"#);
        assert!(
            matches!(
                &cut[cut.len() - 2..],
                [
                    Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                    Event::ToolCallEnd { source, .. }
                ] if text.text.is_empty() && source.text.is_empty()
            ),
            "{cut:?}"
        );
        nothing_empty(&cut[..cut.len() - 2]);

        let mut assembler = Assembler::new(0, "call_0", Tags::XTML);
        let mut out = Events::new();
        assembler.feed(
            "f\" index=\"1\"<|sep|><|open|>argument key=\"n\" type=\"number\"<|sep|>12",
            &declared(),
            &mut out,
        );
        assembler.close("", &mut out);
        let events = out.drain();
        nothing_empty(&events);
        assert_eq!(arguments(&events), "");
        assert!(refused(&events).iter().any(|text| text.ends_with("12")));
    }

    #[test]
    fn an_xtml_separator_split_across_pieces_still_ends_the_tag() {
        let whole = arguments(&run_with(Tags::XTML, &[XTML_CALL], false));
        let at = XTML_CALL.find("<|sep|>").expect("a separator") + 3;
        let events = run_with(Tags::XTML, &[&XTML_CALL[..at], &XTML_CALL[at..]], false);
        assert_eq!(arguments(&events), whole);
    }

    #[test]
    fn a_dsml_invoke_types_its_values_by_the_string_attribute_not_by_the_tool() {
        let pieces = [
            "f\">\n<｜DSML｜ parameter name=\"n\" string=\"true\">Par",
            "is</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"s\" string=\"false\">3",
            "</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"o\" string=\"false\">abc</｜DSML｜ parameter>\n",
        ];
        let events = run_with(Tags::DSML, &pieces, false);
        assert_eq!(bytes(&events), pieces.concat() + Tags::DSML.invoke_close);
        assert_eq!(arguments(&events), r#"{"n": "Paris", "s": 3, "o": "abc"}"#);
        let fragments: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(&fragments[..3], &[r#"{"n": ""#, "Par", "is"]);
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_dsml_parameter_tag_with_another_attribute_or_none_is_no_parameter() {
        for tag in [
            "<｜DSML｜ parameter name=\"n\" kind=\"int\">",
            "<｜DSML｜ parameter name=\"n\">",
        ] {
            let text = format!("f\">\n{tag}1</｜DSML｜ parameter>\n");
            let events = run_with(Tags::DSML, &[&text], false);
            assert_eq!(
                bytes(&events),
                text.clone() + Tags::DSML.invoke_close,
                "{tag}"
            );
            assert_eq!(arguments(&events), "", "{tag}");
            let why: Vec<MalformedReason> =
                malformed(&events).into_iter().map(|(_, why)| why).collect();
            assert_eq!(
                why,
                [
                    MalformedReason::TagTail,
                    MalformedReason::TextBetweenTags,
                    MalformedReason::TagOutOfPlace
                ],
                "{tag}"
            );
        }
    }

    #[test]
    fn text_between_tags_never_reaches_the_client_and_is_refused_whole_in_every_spelling() {
        const M2_CALL: &str = concat!(
            "f\">\n<parameter key=\"s\">Paris</parameter>\n",
            "<parameter key=\"n\">three or four</parameter>\n"
        );
        const M2_LINES: &str = concat!(
            "<parameter key=\"s\">Paris</parameter>\n",
            "<parameter key=\"n\">three or four</parameter>"
        );
        const CPM_CALL: &str =
            "f\"><param key=\"s\">Paris</param><param key=\"n\">three or four</param>";
        const DSML_CALL: &str = concat!(
            "f\">\n<｜DSML｜ parameter key=\"s\" string=\"true\">Paris</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter key=\"n\" string=\"true\">three or four</｜DSML｜ parameter>\n"
        );
        const DSML_V4_CALL: &str = concat!(
            "f\">\n<｜DSML｜parameter key=\"s\" string=\"true\">Paris</｜DSML｜parameter>\n",
            "<｜DSML｜parameter key=\"n\" string=\"true\">three or four</｜DSML｜parameter>\n"
        );
        const XTML_CALL: &str = concat!(
            "f\" index=\"1\"<|sep|>",
            "<|open|>argument name=\"s\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|>",
            "<|open|>argument name=\"n\" type=\"string\"<|sep|>three or four<|close|>argument<|sep|>"
        );
        for (tags, call, lines, wrapping) in [
            (Tags::MINIMAX_M2, M2_CALL, M2_LINES, vec!["\n", "\n"]),
            (Tags::DOTS3, M2_CALL, M2_LINES, vec!["\n", "\n"]),
            (Tags::MINICPM5, CPM_CALL, &CPM_CALL[3..], vec![]),
            (
                Tags::DSML,
                DSML_CALL,
                &DSML_CALL[4..DSML_CALL.len() - 1],
                vec!["\n", "\n"],
            ),
            (
                Tags::DSML_V4,
                DSML_V4_CALL,
                &DSML_V4_CALL[4..DSML_V4_CALL.len() - 1],
                vec!["\n", "\n"],
            ),
            (Tags::XTML, XTML_CALL, &XTML_CALL[19..], vec![]),
        ] {
            let all = format!("{call}{}", tags.invoke_close);
            let whole = run_with(tags, &[call], false);
            assert!(
                matches!(&whole[0], Event::ToolCallStart { name, .. } if name == "f"),
                "{tags:?}: {whole:?}"
            );
            assert_eq!(arguments(&whole), "", "{tags:?}");
            assert_eq!(shown(&whole), "", "{tags:?}");
            assert_eq!(refused(&whole).concat(), lines, "{tags:?}");
            assert_eq!(dropped(&whole), wrapping, "{tags:?}");
            assert_eq!(bytes(&whole), all, "{tags:?}");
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
                let events = run_with(tags, &pieces, false);
                assert_eq!(shown(&events), "", "{tags:?}: {pieces:?}");
                assert_eq!(refused(&events).concat(), lines, "{tags:?}: {pieces:?}");
                assert_eq!(arguments(&events), "", "{tags:?}: {pieces:?}");
                assert_eq!(dropped(&events), wrapping, "{tags:?}: {pieces:?}");
                assert_eq!(bytes(&events), all, "{tags:?}: {pieces:?}");
                nothing_empty(&events);
            }
        }
    }

    #[test]
    fn a_rendered_invoke_gives_its_call_typed_by_the_tool_and_every_byte() {
        let text = concat!(
            "f\">\n<parameter name=\"s\">Paris</parameter>\n<parameter name=\"n\">3</parameter>\n",
            "<parameter name=\"b\">true</parameter>\n",
            "<parameter name=\"o\">{\"a\": [1, 2]}</parameter>\n"
        );
        let events = run(&[text], false);
        assert_eq!(
            bytes(&events),
            format!("{text}{}", Tags::MINIMAX_M2.invoke_close)
        );
        assert!(matches!(
            &events[0],
            Event::ToolCallStart { index: 0, name, source, .. }
                if name == "f" && source.text == "f\">"
        ));
        assert_eq!(
            arguments(&events),
            r#"{"s": "Paris", "n": 3, "b": true, "o": {"a": [1, 2]}}"#
        );
        assert!(matches!(
            events.last(),
            Some(Event::ToolCallEnd { source, .. }) if source.text == Tags::MINIMAX_M2.invoke_close
        ));
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_declared_string_streams_as_it_arrives_and_a_cut_leaves_it_open() {
        let pieces = ["f\">\n<parameter name=\"s\">Par", "is, Fr", "ance"];
        let events = run(&pieces, true);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(arguments(&events), r#"{"s": "Paris, France"#);
        assert!(matches!(
            &events[events.len() - 2..],
            [
                Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                Event::ToolCallEnd { source, .. }
            ] if text.text.is_empty() && source.text.is_empty()
        ));
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::Malformed { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn an_invoke_the_cut_found_unnamed_is_refused_whole() {
        for input in [
            "fo", // codespell:ignore fo
            "f<parameter name=\"s\">x\n",
        ] {
            let events = run(&[input], true);
            assert_eq!(bytes(&events), input, "{input:?}");
            assert_eq!(shown(&events), "", "{input:?}: {events:?}");
            let reported = malformed(&events);
            assert!(
                reported.iter().all(|(text, _)| text.is_empty()),
                "{input:?}: {reported:?}"
            );
            assert_eq!(
                reported.last().map(|(_, why)| *why),
                Some(MalformedReason::UnterminatedRegion),
                "{input:?}: {reported:?}"
            );
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Event::ToolCallStart { .. })),
                "{input:?}"
            );
            let accounted: usize = refused(&events).iter().map(String::len).sum::<usize>()
                + dropped(&events).iter().map(String::len).sum::<usize>();
            assert_eq!(accounted, input.len(), "{input:?}: {events:?}");
        }
    }

    #[test]
    fn a_nullable_string_is_null_or_the_string() {
        let as_null = run(&["f\">\n<parameter name=\"ns\">null</parameter>\n"], false);
        assert_eq!(arguments(&as_null), r#"{"ns": null}"#);
        let as_text = run(
            &[
                "f\">\n<parameter name=\"ns\">nu",
                "ll and void</parameter>\n",
            ],
            false,
        );
        assert_eq!(arguments(&as_text), r#"{"ns": "null and void"}"#);
    }

    #[test]
    fn an_empty_string_and_an_invoke_without_parameters_write_their_objects() {
        let empty = run(&["f\">\n<parameter name=\"s\"></parameter>\n"], false);
        assert_eq!(arguments(&empty), r#"{"s": ""}"#);
        let none = run(&["f\">\n"], false);
        assert_eq!(arguments(&none), "{}");
        assert!(matches!(&none[0], Event::ToolCallStart { name, .. } if name == "f"));
    }

    #[test]
    fn a_parameter_tag_with_a_tail_is_no_parameter_and_the_text_is_refused() {
        let text = "f\">\n<parameter name=\"n\" type=\"int\">1</parameter>\n";
        let events = run(&[text], false);
        assert_eq!(
            bytes(&events),
            format!("{text}{}", Tags::MINIMAX_M2.invoke_close)
        );
        let reported = malformed(&events);
        assert_eq!(
            reported,
            [
                (String::new(), MalformedReason::TagTail),
                (String::new(), MalformedReason::TextBetweenTags),
                (String::new(), MalformedReason::TagOutOfPlace)
            ]
        );
        assert_eq!(
            refused(&events),
            ["\n<parameter name=\"n\" type=\"int\">", "1", "</parameter>"]
        );
        assert_eq!(shown(&events), "");
        assert_eq!(arguments(&events), "");
    }

    #[test]
    fn an_invoke_that_closes_inside_its_name_is_refused_whole_and_starts_no_call() {
        let events = run(&["get_wea"], false);
        assert_eq!(
            bytes(&events),
            format!("get_wea{}", Tags::MINIMAX_M2.invoke_close)
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::ClosedBeforeTheName)]
        );
        assert_eq!(
            refused(&events),
            [format!("get_wea{}", Tags::MINIMAX_M2.invoke_close)]
        );
        assert!(!events
            .iter()
            .any(|e| matches!(e, Event::ToolCallStart { .. })));
        let cut = run(&["f<parameter name=\"s\">x</parameter>"], false);
        assert_eq!(
            bytes(&cut),
            format!(
                "f<parameter name=\"s\">x</parameter>{}",
                Tags::MINIMAX_M2.invoke_close
            )
        );
        assert_eq!(shown(&cut), "");
        assert_eq!(refused(&cut).concat(), bytes(&cut));
        assert!(malformed(&cut).iter().all(|(text, _)| text.is_empty()));
        nothing_empty(&cut);
        assert!(!cut.iter().any(|e| matches!(e, Event::ToolCallStart { .. })));
    }

    #[test]
    fn a_tag_inside_a_value_is_the_values_text_and_a_close_inside_a_value_closes_it() {
        let events = run(
            &["f\">\n<parameter name=\"s\">a <parameter name=\"x\"> b</parameter>\n"],
            false,
        );
        assert_eq!(arguments(&events), r#"{"s": "a <parameter name=\"x\"> b"}"#);
        let cut = run(&["f\">\n<parameter name=\"n\">12"], false);
        assert_eq!(arguments(&cut), "");
        assert_eq!(
            malformed(&cut)[0],
            (String::new(), MalformedReason::TagCutShort)
        );
        assert_eq!(refused(&cut), ["\n<parameter name=\"n\">12"]);
    }

    #[test]
    fn a_close_inside_a_streamed_string_closes_it_there_and_says_so() {
        let invoke_close = Tags::MINIMAX_M2.invoke_close;
        for (tags, pieces, terminal, value) in [
            (
                Tags::MINIMAX_M2,
                &["f\">\n<parameter name=\"s\">Par"][..],
                "",
                "Par",
            ),
            (
                Tags::MINIMAX_M2,
                &["f\">\n<parameter name=\"s\">Pa", "r</par"][..],
                invoke_close,
                "Par</par",
            ),
            (
                Tags::DOTS3,
                &["f\">\n<parameter name=\"s\">\nPar\n"][..],
                "",
                "Par",
            ),
            (
                Tags::XTML,
                &["f\" index=\"1\"<|sep|><|open|>argument key=\"s\" type=\"string\"<|sep|>Par"][..],
                "",
                "Par",
            ),
        ] {
            let mut assembler = Assembler::new(0, "call_0", tags);
            let mut out = Events::new();
            for piece in pieces {
                assembler.feed(piece, &declared(), &mut out);
            }
            assembler.close(terminal, &mut out);
            let events = out.drain();
            assert_eq!(
                arguments(&events),
                format!("{{\"s\": \"{value}\"}}"),
                "{pieces:?}"
            );
            let at = events
                .iter()
                .position(|event| matches!(event, Event::Malformed { .. }))
                .expect("the one word");
            assert!(
                matches!(
                    &events[at..at + 2],
                    [
                        Event::Malformed { text, why: MalformedReason::OpenAtTheMarker },
                        Event::ToolCallArguments { json, .. }
                    ] if text.text.is_empty() && json == "\""
                ),
                "{pieces:?}: {events:?}"
            );
            assert!(
                matches!(
                    events.last(),
                    Some(Event::ToolCallEnd { source, .. }) if source.text == terminal
                ),
                "{pieces:?}: {events:?}"
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, Event::Malformed { .. }))
                    .count(),
                1,
                "{pieces:?}"
            );
            assert_eq!(bytes(&events), format!("{}{terminal}", pieces.concat()));
        }
    }

    const MINICPM5_CALL: &str = concat!(
        "f\">",
        "<param name=\"s\"><![CDATA[café <b> & \"q\"\nligne]]></param>",
        "<param name=\"o\"><![CDATA[{\"k\": \"<v>\"}]]></param>",
        "<param name=\"n\">3</param>"
    );

    #[test]
    fn a_cdata_section_is_the_value_inside_it_for_a_string_and_for_a_whole_value() {
        let events = run_with(Tags::MINICPM5, &[MINICPM5_CALL], false);
        assert_eq!(bytes(&events), format!("{MINICPM5_CALL}</function>"));
        assert_eq!(
            arguments(&events),
            r#"{"s": "café <b> & \"q\"\nligne", "o": {"k": "<v>"}, "n": 3}"#
        );
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_cdata_section_reads_the_same_however_the_bytes_are_cut() {
        let whole = run_with(Tags::MINICPM5, &[MINICPM5_CALL], false);
        let expected = arguments(&whole);
        let boundaries: Vec<usize> = MINICPM5_CALL.char_indices().map(|(at, _)| at).collect();
        for &at in &boundaries[1..] {
            let events = run_with(
                Tags::MINICPM5,
                &[&MINICPM5_CALL[..at], &MINICPM5_CALL[at..]],
                false,
            );
            assert_eq!(
                bytes(&events),
                format!("{MINICPM5_CALL}</function>"),
                "cut at {at}"
            );
            assert_eq!(arguments(&events), expected, "cut at {at}");
            assert!(malformed(&events).is_empty(), "cut at {at}");
        }
        let one_by_one: Vec<&str> = MINICPM5_CALL
            .char_indices()
            .map(|(at, c)| &MINICPM5_CALL[at..at + c.len_utf8()])
            .collect();
        let events = run_with(Tags::MINICPM5, &one_by_one, false);
        assert_eq!(arguments(&events), expected);
    }

    #[test]
    fn a_bracket_inside_a_cdata_value_and_a_short_plain_value_are_read_as_they_are() {
        let call = "f\">\n<param name=\"s\"><![CDATA[a[1]] and b]]></param>";
        let events = run_with(Tags::MINICPM5, &[call], false);
        assert_eq!(arguments(&events), r#"{"s": "a[1]] and b"}"#);
        let short = run_with(
            Tags::MINICPM5,
            &["f\"><param name=\"s\">Rome</param>"],
            false,
        );
        assert_eq!(arguments(&short), r#"{"s": "Rome"}"#);
        let alike = run_with(
            Tags::MINICPM5,
            &["f\"><param name=\"s\"><![CDATB[x]]></param>"],
            false,
        );
        assert_eq!(arguments(&alike), r#"{"s": "<![CDATB[x]]>"}"#);
    }

    #[test]
    fn text_after_a_cdata_closer_is_refused_and_a_cut_section_keeps_its_held_bytes() {
        let events = run_with(
            Tags::MINICPM5,
            &["f\"><param name=\"s\"><![CDATA[x]]>tail</param>"],
            false,
        );
        assert_eq!(arguments(&events), r#"{"s": "x""#);
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::TextBetweenTags)]
        );
        assert_eq!(refused(&events), ["tail"]);
        let cut = run_with(Tags::MINICPM5, &["f\"><param name=\"s\"><![CDATA[x]"], true);
        assert_eq!(bytes(&cut), "f\"><param name=\"s\"><![CDATA[x]");
        assert_eq!(arguments(&cut), r#"{"s": "x]"#);
        assert!(shown(&cut).is_empty(), "{cut:?}");
        for text in [
            "f\"><param name=\"s\"><![CDATA[x]</para",
            "f\"><param name=\"s\"><![CDATA[x]]</para",
        ] {
            let cut = run_with(Tags::MINICPM5, &[text], true);
            assert_eq!(bytes(&cut), text, "{text:?} cut");
            let closed = run_with(Tags::MINICPM5, &[text], false);
            assert_eq!(
                bytes(&closed),
                format!("{text}</function>"),
                "{text:?} closed"
            );
        }
    }

    #[test]
    fn a_whole_value_in_a_cdata_section_followed_by_a_word_is_written_and_the_word_refused() {
        for (call, expected, word) in [
            (
                "f\"><param name=\"o\"><![CDATA[{\"k\": 1}]]>tail</param>",
                r#"{"o": {"k": 1}"#,
                "tail",
            ),
            (
                "f\"><param name=\"n\"><![CDATA[3]]>x</param><param name=\"s\">a</param>",
                r#"{"n": 3, "s": "a""#,
                "x",
            ),
            (
                "f\"><param name=\"ns\"><![CDATA[null]]>x</param>",
                r#"{"ns": null"#,
                "x",
            ),
            (
                "f\"><param name=\"ns\"><![CDATA[nu]]>x</param>",
                r#"{"ns": "nu""#,
                "x",
            ),
            (
                "f\"><param name=\"u\"><![CDATA[[1, 2]]]>東京</param>",
                r#"{"u": [1, 2]"#,
                "東京",
            ),
        ] {
            let all = format!("{call}</function>");
            let whole = run_with(Tags::MINICPM5, &[call], false);
            nothing_empty(&whole);
            assert_eq!(arguments(&whole), expected, "{call}");
            assert_eq!(
                malformed(&whole),
                vec![(String::new(), MalformedReason::TextBetweenTags)],
                "{call}"
            );
            assert_eq!(refused(&whole), [word], "{call}");
            assert!(
                whole.iter().any(|event| matches!(
                    event,
                    Event::Dropped { text, why: DropReason::Wrapper } if text.text == "</param>"
                )),
                "{call}: {whole:?}"
            );
            assert!(matches!(whole.last(), Some(Event::ToolCallEnd { .. })));
            assert_eq!(bytes(&whole), all, "{call}");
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
                let events = run_with(Tags::MINICPM5, &pieces, false);
                nothing_empty(&events);
                assert_eq!(arguments(&events), expected, "{pieces:?}");
                let reported = malformed(&events);
                assert!(
                    reported
                        .iter()
                        .all(|(text, why)| text.is_empty()
                            && *why == MalformedReason::TextBetweenTags),
                    "{pieces:?}: {reported:?}"
                );
                assert_eq!(refused(&events).concat(), word, "{pieces:?}");
                assert_eq!(shown(&events), "", "{pieces:?}");
                assert_eq!(bytes(&events), all, "{pieces:?}");
            }
        }
    }

    #[test]
    fn a_written_member_followed_by_a_word_outlives_whitespace_the_invokes_close_and_the_end() {
        let spaced = run_with(
            Tags::MINICPM5,
            &["f\"><param name=\"o\"><![CDATA[{\"k\": 1}]]> \ntail</param>"],
            false,
        );
        assert_eq!(arguments(&spaced), r#"{"o": {"k": 1}"#);
        assert_eq!(
            malformed(&spaced),
            vec![(String::new(), MalformedReason::TextBetweenTags)]
        );
        assert_eq!(refused(&spaced), ["tail"]);
        assert_eq!(
            bytes(&spaced),
            "f\"><param name=\"o\"><![CDATA[{\"k\": 1}]]> \ntail</param></function>"
        );
        let quiet = run_with(
            Tags::MINICPM5,
            &["f\"><param name=\"o\"><![CDATA[{\"k\": 1}]]> \n</param>"],
            false,
        );
        assert_eq!(arguments(&quiet), r#"{"o": {"k": 1}}"#);
        assert!(malformed(&quiet).is_empty());
        let call = "f\"><param name=\"o\"><![CDATA[{\"k\": 1}]]>tail \n";
        let closed = run_with(Tags::MINICPM5, &[call], false);
        nothing_empty(&closed);
        assert_eq!(arguments(&closed), r#"{"o": {"k": 1}"#);
        assert_eq!(
            malformed(&closed),
            vec![(String::new(), MalformedReason::TextBetweenTags)]
        );
        assert_eq!(refused(&closed), ["tail"]);
        assert_eq!(bytes(&closed), format!("{call}</function>"));
        let cut = run_with(Tags::MINICPM5, &[call], true);
        assert_eq!(arguments(&cut), r#"{"o": {"k": 1}"#);
        assert!(matches!(
            cut.last(),
            Some(Event::ToolCallEnd { source, .. }) if source.text.is_empty()
        ));
        assert_eq!(bytes(&cut), call);
    }

    const DOTS3_CALL: &str = concat!(
        "f\">\n<parameter name=\"s\">\ncafé\nà deux\n</parameter>\n",
        "<parameter name=\"n\">\n3\n</parameter>\n",
        "<parameter name=\"o\">\n{\"k\": [1]}\n</parameter>\n"
    );

    #[test]
    fn a_value_on_its_own_line_sheds_its_framing_newlines_however_the_bytes_are_cut() {
        let whole = run_with(Tags::DOTS3, &[DOTS3_CALL], false);
        assert_eq!(bytes(&whole), format!("{DOTS3_CALL}</invoke>"));
        assert_eq!(
            arguments(&whole),
            r#"{"s": "café\nà deux", "n": 3, "o": {"k": [1]}}"#
        );
        assert!(malformed(&whole).is_empty());
        let boundaries: Vec<usize> = DOTS3_CALL.char_indices().map(|(at, _)| at).collect();
        for &at in &boundaries[1..] {
            let events = run_with(Tags::DOTS3, &[&DOTS3_CALL[..at], &DOTS3_CALL[at..]], false);
            assert_eq!(
                bytes(&events),
                format!("{DOTS3_CALL}</invoke>"),
                "cut at {at}"
            );
            assert_eq!(arguments(&events), arguments(&whole), "cut at {at}");
            assert!(malformed(&events).is_empty(), "cut at {at}");
        }
        let bare = run_with(
            Tags::DOTS3,
            &["f\">\n<parameter name=\"s\">Rome</parameter>\n"],
            false,
        );
        assert_eq!(arguments(&bare), r#"{"s": "Rome"}"#);
        let empty = run_with(
            Tags::DOTS3,
            &["f\">\n<parameter name=\"s\">\n\n</parameter>\n"],
            false,
        );
        assert_eq!(arguments(&empty), r#"{"s": ""}"#);
    }

    #[test]
    fn a_value_the_end_cut_leaves_as_the_calls_own_bytes_and_nothing_as_content() {
        let cases: [(Tags, &str, &str, &[&str]); 30] = [
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"s\">Paris</parameter>\n<parameter name=\"o\">{\"size\": \"large\", \"temp",
                r#"{"s": "Paris", "o": {"size": "large", "temp"#,
                &[],
            ),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"n\">12", r#"{"n": 12"#, &[]),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"ns\">nu", r#"{"ns": nu"#, &[]),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"x\">fal", r#"{"x": fal"#, &[]),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"x\">True", r#"{"x": true"#, &[]),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"x\">None", r#"{"x": null"#, &[]),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"x\">hel", r#"{"x": "hel"#, &[]),
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"o\">None]",
                r#"{"o": "None]"#,
                &[],
            ),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"o\">", r#"{"o": "#, &[]),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"s\">", r#"{"s": ""#, &[]),
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"s\">x</parameter>\n<param",
                r#"{"s": "x""#,
                &["\n<param"],
            ),
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"s\">x</parameter>\n",
                r#"{"s": "x""#,
                &["\n"],
            ),
            (
                Tags::DSML,
                "f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">x</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"o\" string=\"false\">{\"a\": [1, 2",
                r#"{"s": "x", "o": {"a": [1, 2"#,
                &[],
            ),
            (
                Tags::DSML,
                "f\">\n<｜DSML｜ parameter name=\"o\" string=\"false\">",
                r#"{"o": "#,
                &[],
            ),
            (
                Tags::XTML,
                "f\" index=\"1\"<|sep|><|open|>argument key=\"o\" type=\"object\"<|sep|>{\"k\": 1",
                r#"{"o": {"k": 1"#,
                &[],
            ),
            (
                Tags::DOTS3,
                "f\">\n<parameter name=\"o\">\n{\"k\": [1",
                r#"{"o": {"k": [1"#,
                &[],
            ),
            (
                Tags::DOTS3,
                "f\">\n<parameter name=\"n\">\n3\n",
                r#"{"n": 3"#,
                &[],
            ),
            (
                Tags::MINICPM5,
                "f\"><param name=\"o\"><![CDATA[{\"k\": [1]",
                r#"{"o": {"k": [1]"#,
                &[],
            ),
            (
                Tags::MINICPM5,
                "f\"><param name=\"o\"><![CDATA[{\"k\": 1}]]>",
                r#"{"o": {"k": 1}"#,
                &[],
            ),
            (
                Tags::DSML,
                "f\">\n<｜DSML｜ parameter name=\"amount\" string=\"false\">2500</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"from_currency\" string=\"true\">KRW</｜DSML｜ parameter",
                r#"{"amount": 2500, "from_currency": "KRW"#,
                &["</｜DSML｜ parameter"],
            ),
            (
                Tags::DSML,
                "f\">\n<｜DSML｜ parameter name=\"origin\" string=\"true\">CDG</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"destination\" string=\"true\">JFK</｜DSML｜",
                r#"{"origin": "CDG", "destination": "JFK"#,
                &["</｜DSML｜"],
            ),
            (
                Tags::DSML,
                "f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\"></｜DSML｜ param",
                r#"{"s": ""#,
                &["</｜DSML｜ param"],
            ),
            (
                Tags::DSML,
                "f\">\n<｜DSML｜ parameter name=\"o\" string=\"false\">{\"a\": 1}</｜DSML｜ parameter",
                r#"{"o": {"a": 1}"#,
                &["</｜DSML｜ parameter"],
            ),
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"s\">Paris</par",
                r#"{"s": "Paris"#,
                &["</par"],
            ),
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"o\">{\"k\": 1}</parameter",
                r#"{"o": {"k": 1}"#,
                &["</parameter"],
            ),
            (Tags::MINIMAX_M2, "f\">\n<parameter name=\"n\">12<", r#"{"n": 12"#, &["<"]),
            (
                Tags::MINIMAX_M2,
                "f\">\n<parameter name=\"s\">see <p",
                r#"{"s": "see <p"#,
                &[],
            ),
            (
                Tags::XTML,
                "f\" index=\"1\"<|sep|><|open|>argument key=\"s\" type=\"string\"<|sep|>x <|",
                r#"{"s": "x <|"#,
                &[],
            ),
            (
                Tags::MINICPM5,
                "f\"><param name=\"s\">x</par",
                r#"{"s": "x"#,
                &["</par"],
            ),
            (
                Tags::DOTS3,
                "f\">\n<parameter name=\"n\">\n3\n</par",
                r#"{"n": 3"#,
                &["</par"],
            ),
        ];
        for (tags, call, expected, wrapping) in cases {
            let characters: Vec<&str> = call
                .char_indices()
                .map(|(at, c)| &call[at..at + c.len_utf8()])
                .collect();
            for (how, pieces) in [("whole", vec![call]), ("by character", characters)] {
                let events = run_with(tags, &pieces, true);
                assert_eq!(bytes(&events), call, "{call:?} {how}");
                assert_eq!(arguments(&events), expected, "{call:?} {how}: {events:?}");
                let strict_prefix = match serde_json::from_str::<serde_json::Value>(expected) {
                    Ok(_) => true,
                    Err(error) => error.is_eof(),
                };
                assert!(
                    strict_prefix,
                    "{call:?}: no JSON value begins with {expected:?}"
                );
                assert!(shown(&events).is_empty(), "{call:?} {how}: {events:?}");
                assert_eq!(
                    malformed(&events),
                    vec![(String::new(), MalformedReason::UnterminatedRegion)],
                    "{call:?} {how}: {events:?}"
                );
                let end_at = events
                    .iter()
                    .position(|event| matches!(event, Event::ToolCallEnd { .. }))
                    .expect("the call's end");
                assert!(
                    matches!(
                        &events[end_at - 1..=end_at],
                        [
                            Event::Malformed { .. },
                            Event::ToolCallEnd { source, .. }
                        ] if source.text.is_empty()
                    ),
                    "{call:?} {how}: {events:?}"
                );
                assert!(
                    events[end_at + 1..].iter().all(|event| matches!(
                        event,
                        Event::Dropped {
                            why: DropReason::Wrapper,
                            ..
                        }
                    )),
                    "{call:?} {how}: {events:?}"
                );
                let dropped_after_the_start: Vec<String> = events
                    .iter()
                    .skip_while(|event| !matches!(event, Event::ToolCallStart { .. }))
                    .filter_map(|event| match event {
                        Event::Dropped { text, .. } => Some(text.text.to_string()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(
                    dropped_after_the_start, wrapping,
                    "{call:?} {how}: {events:?}"
                );
                nothing_empty(&events[..end_at - 1]);
                nothing_empty(&events[end_at + 1..]);
            }
        }
    }

    #[test]
    fn a_cut_tag_behind_a_held_value_leaves_after_the_calls_end() {
        let call = concat!(
            "f\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"n\" type=\"number\"<|sep|>1.5<|close|>"
        );
        let events = run_with(Tags::XTML, &[call], true);
        assert_eq!(bytes(&events), call);
        assert_eq!(arguments(&events), r#"{"n": 1.5"#);
        assert!(shown(&events).is_empty(), "{events:?}");
        assert!(
            matches!(
                &events[events.len() - 3..],
                [
                    Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                    Event::ToolCallEnd { source, .. },
                    Event::Dropped { text: tag, why: DropReason::Wrapper },
                ] if text.text.is_empty() && source.text.is_empty() && tag.text == "<|close|>"
            ),
            "{events:?}"
        );
    }

    #[test]
    fn a_call_the_syntax_refused_bytes_inside_keeps_its_pairs_and_gets_no_close() {
        const CALL: &str = concat!(
            "f\">\n<｜DSML｜parameter name=\"s\" string=\"true\">Paris</｜DSML｜parameter>\n",
            "junk\n",
            "<｜DSML｜parameter name=\"n\" string=\"false\">3</｜DSML｜parameter>\n"
        );
        let all = format!("{CALL}{}", Tags::DSML_V4.invoke_close);
        let mut cuts: Vec<Vec<&str>> = vec![vec![CALL]];
        cuts.extend(
            (1..CALL.len())
                .filter(|&cut| CALL.is_char_boundary(cut))
                .map(|cut| vec![&CALL[..cut], &CALL[cut..]]),
        );
        for pieces in cuts {
            let events = run_with(Tags::DSML_V4, &pieces, false);
            nothing_empty(&events);
            let written = arguments(&events);
            assert_eq!(written, r#"{"s": "Paris", "n": 3"#, "{pieces:?}");
            assert!(
                Prefix::default().feed(&written).is_none(),
                "{pieces:?}: {written:?} is no prefix the crate's JSON judge takes"
            );
            assert!(
                serde_json::from_str::<serde_json::Value>(&written).is_err(),
                "{pieces:?}: {written:?} reads as a whole value"
            );
            let reported = malformed(&events);
            assert!(
                !reported.is_empty()
                    && reported.iter().all(|(text, why)| {
                        text.is_empty() && *why == MalformedReason::TextBetweenTags
                    }),
                "{pieces:?}: {reported:?}"
            );
            assert_eq!(refused(&events).concat(), "junk", "{pieces:?}");
            assert_eq!(shown(&events), "", "{pieces:?}");
            assert!(
                matches!(
                    events.last(),
                    Some(Event::ToolCallEnd { source, .. }) if source.text == Tags::DSML_V4.invoke_close
                ),
                "{pieces:?}: {events:?}"
            );
            assert_eq!(bytes(&events), all, "{pieces:?}");
        }
        let clean = CALL.replace("junk\n", "");
        let events = run_with(Tags::DSML_V4, &[&clean], false);
        assert_eq!(arguments(&events), r#"{"s": "Paris", "n": 3}"#);
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn arguments_written_as_one_json_object_are_the_objects_bytes_where_the_tags_allow_one() {
        for tags in [Tags::DSML, Tags::DSML_V4] {
            let object = format!(
                "{{\"s\": \"a {} b <｜DSML｜\", \"n\": [1, {{\"k\": null}}]}}",
                tags.parameter_close
            );
            let call = format!("f\">\n{object}\n");
            let all = format!("{call}{}", tags.invoke_close);
            let whole = run_with(tags, &[&call], false);
            assert!(
                matches!(&whole[0], Event::ToolCallStart { name, .. } if name == "f"),
                "{tags:?}: {whole:?}"
            );
            assert!(
                matches!(whole.last(), Some(Event::ToolCallEnd { source, .. })
                    if source.text == tags.invoke_close),
                "{tags:?}: {whole:?}"
            );
            assert!(malformed(&whole).is_empty(), "{tags:?}: {whole:?}");
            assert_eq!(dropped(&whole), vec!["\n", "\n"], "{tags:?}");
            nothing_empty(&whole);
            let mut cuts: Vec<Vec<&str>> = (1..call.len())
                .filter(|&cut| call.is_char_boundary(cut))
                .map(|cut| vec![&call[..cut], &call[cut..]])
                .collect();
            cuts.push(vec![&call]);
            cuts.push(
                call.char_indices()
                    .map(|(at, c)| &call[at..at + c.len_utf8()])
                    .collect(),
            );
            for pieces in cuts {
                let events = run_with(tags, &pieces, false);
                assert_eq!(arguments(&events), object, "{tags:?}: {pieces:?}");
                assert_eq!(bytes(&events), all, "{tags:?}: {pieces:?}");
                assert_eq!(shown(&events), "", "{tags:?}: {pieces:?}");
                assert!(refused(&events).is_empty(), "{tags:?}: {pieces:?}");
                assert!(malformed(&events).is_empty(), "{tags:?}: {pieces:?}");
            }
        }
        for (tags, call) in [
            (Tags::MINIMAX_M2, "f\">\n{\"s\": \"x\"}\n"),
            (Tags::MINICPM5, "f\">{\"s\": \"x\"}"),
            (Tags::XTML, "f\" index=\"1\"<|sep|>{\"s\": \"x\"}"),
        ] {
            let events = run_with(tags, &[call], false);
            assert_eq!(arguments(&events), "", "{tags:?}");
            assert_eq!(refused(&events).concat(), "{\"s\": \"x\"}", "{tags:?}");
            assert_eq!(shown(&events), "", "{tags:?}");
        }
    }

    #[test]
    fn around_a_json_object_the_syntax_refuses_what_it_refuses_and_a_cut_object_says_so() {
        let tags = Tags::DSML;
        let after_a_parameter = concat!(
            "f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">x</｜DSML｜ parameter>\n",
            "{\"n\": 3}\n"
        );
        let events = run_with(tags, &[after_a_parameter], false);
        assert_eq!(arguments(&events), "{\"s\": \"x\"");
        assert_eq!(refused(&events).concat(), "{\"n\": 3}");
        assert_eq!(shown(&events), "");
        for tags in [Tags::DSML, Tags::DSML_V4] {
            let parameter = format!(
                "{}s\" string=\"true\">x{}",
                tags.parameter_open, tags.parameter_close
            );
            for (after, refused_bytes) in [
                (" and more\n".to_string(), "} and more".to_string()),
                (format!("\n{parameter}\n"), format!("}}\n{parameter}")),
                (
                    tags.parameter_close.to_string(),
                    format!("}}{}", tags.parameter_close),
                ),
            ] {
                let call = format!("f\">\n{{\"n\": 3}}{after}");
                let mut cuts: Vec<Vec<&str>> = (1..call.len())
                    .filter(|&cut| call.is_char_boundary(cut))
                    .map(|cut| vec![&call[..cut], &call[cut..]])
                    .collect();
                cuts.push(vec![&call]);
                cuts.push(
                    call.char_indices()
                        .map(|(at, c)| &call[at..at + c.len_utf8()])
                        .collect(),
                );
                let closed = format!("{call}{}", tags.invoke_close);
                for pieces in cuts {
                    for (end, events, read) in [
                        ("the close", run_with(tags, &pieces, false), closed.as_str()),
                        ("the cut", run_with(tags, &pieces, true), call.as_str()),
                        ("the stop", stopped(tags, &pieces, false), call.as_str()),
                        (
                            "the stop as the marker",
                            stopped(tags, &pieces, true),
                            call.as_str(),
                        ),
                    ] {
                        let at = format!("{after:?} at {end}: {pieces:?}");
                        assert_eq!(arguments(&events), "{\"n\": 3", "{at}");
                        assert!(!malformed(&events).is_empty(), "{at}");
                        assert_eq!(refused(&events).concat(), refused_bytes, "{at}");
                        assert_eq!(shown(&events), "", "{at}");
                        assert_eq!(bytes(&events), read, "{at}");
                        if end == "the close" {
                            nothing_empty(&events);
                        }
                    }
                }
            }
        }
        let events = run_with(tags, &["f\">\n{\"n\": 3,}\n"], false);
        assert_eq!(arguments(&events), "{\"n\": 3,}");
        assert!(
            malformed(&events)
                .iter()
                .any(|(_, why)| *why == MalformedReason::InvalidArguments),
            "{events:?}"
        );
        for cut in [false, true] {
            let events = run_with(tags, &["f\">\n{\"n\": 3, \"s\": \"Par"], cut);
            assert_eq!(arguments(&events), "{\"n\": 3, \"s\": \"Par", "{cut}");
            assert_eq!(
                malformed(&events),
                vec![(String::new(), MalformedReason::UnterminatedRegion)],
                "{cut}"
            );
        }
        let events = run_with(tags, &["f\">\n{\"n\": 3}\n"], true);
        assert_eq!(arguments(&events), "{\"n\": 3}");
        assert!(malformed(&events).is_empty(), "{events:?}");
        for tail in ["</｜D", "</｜DSML｜ parame", "<｜DSML｜ par"] {
            let output = format!("f\">\n{{\"n\": 3}}\n{tail}");
            for cut in [false, true] {
                let events = run_with(tags, &[&output], cut);
                let end = if cut { "" } else { tags.invoke_close };
                assert_eq!(bytes(&events), format!("{output}{end}"), "{tail:?} {cut}");
                assert_eq!(arguments(&events), "{\"n\": 3}", "{tail:?} {cut}");
                assert_eq!(shown(&events), "", "{tail:?} {cut}");
            }
            let mut assembler = Assembler::new(0, "call_0", tags);
            let mut out = Events::new();
            assembler.feed(&output, &declared(), &mut out);
            assembler.stop(false, &mut out);
            let events = out.drain();
            assert_eq!(bytes(&events), output, "{tail:?} at the stop");
            assert_eq!(arguments(&events), "{\"n\": 3}", "{tail:?} at the stop");
        }
        for (output, expected, open) in [
            ("f\">\n{\"n\": 3}\n", "{\"n\": 3}", false),
            (
                "f\">\n{\"n\": 3, \"s\": \"Par",
                "{\"n\": 3, \"s\": \"Par",
                true,
            ),
        ] {
            for as_marker in [false, true] {
                let mut assembler = Assembler::new(0, "call_0", tags);
                let mut out = Events::new();
                assembler.feed(output, &declared(), &mut out);
                assembler.stop(as_marker, &mut out);
                let events = out.drain();
                assert_eq!(arguments(&events), expected, "{output:?} {as_marker}");
                assert_eq!(bytes(&events), output, "{output:?} {as_marker}");
                let expected_malformed = if open {
                    vec![(String::new(), MalformedReason::UnterminatedRegion)]
                } else {
                    vec![]
                };
                assert_eq!(
                    malformed(&events),
                    expected_malformed,
                    "{output:?} {as_marker}"
                );
            }
        }
    }

    #[test]
    fn a_closed_object_gives_its_text_back_at_the_brace() {
        for tags in [Tags::DSML, Tags::DSML_V4] {
            for text in [
                "{\"city\": \"Paris\", \"days\": 3",
                "{\"name\": \"Paris\", \"days\": 3",
            ] {
                let opening = format!("f\">\n{text}");
                let mut assembler = Assembler::new(0, "call_0", tags);
                let mut out = Events::new();
                let declared = declared();
                assembler.feed(&opening, &declared, &mut out);
                let open = assembler.json.as_ref().map(|object| object.held());
                assert!(open.is_some_and(|held| held > 0), "{open:?}");
                assembler.feed("}", &declared, &mut out);
                let closed = assembler.json.as_ref();
                let closed = closed.map(|object| (object.held(), object.whole()));
                assert_eq!(closed, Some((0, true)), "{text}: all is given back, whole");
                assembler.close(tags.invoke_close, &mut out);
                assert_eq!(arguments(&out.drain()), format!("{text}}}"));
            }
        }
    }

    #[test]
    fn an_object_the_reader_refused_is_reported_once_at_every_end() {
        for tags in [Tags::DSML, Tags::DSML_V4] {
            let call = "f\">\n{\"n\": ?";
            for (end, events) in [
                ("the close", run_with(tags, &[call], false)),
                ("the cut", run_with(tags, &[call], true)),
                ("the stop", stopped(tags, &[call], false)),
                ("the stop as the marker", stopped(tags, &[call], true)),
            ] {
                assert_eq!(arguments(&events), "{\"n\": ?", "{end}");
                assert_eq!(
                    malformed(&events),
                    [(String::new(), MalformedReason::InvalidArguments)],
                    "{end}: {events:?}"
                );
            }
        }
    }

    #[test]
    fn whitespace_before_a_json_object_is_dropped_and_a_tag_inside_it_is_its_text() {
        for tags in [Tags::DSML, Tags::DSML_V4] {
            let object = "{\"n\": 3}";
            for space in [" ", "  \t", "\r\n", "\u{a0}", "\n\n"] {
                let call = format!("f\">{space}{object}");
                let events = run_with(tags, &[&call], false);
                assert_eq!(arguments(&events), object, "{tags:?} {space:?}");
                assert!(malformed(&events).is_empty(), "{tags:?} {space:?}");
                assert_eq!(dropped(&events), vec![space], "{tags:?} {space:?}");
                assert_eq!(bytes(&events), format!("{call}{}", tags.invoke_close));
            }
            let parameter = format!(
                "{}s\" string=\"true\">x{}",
                tags.parameter_open, tags.parameter_close
            );
            let object = format!("{{\n{parameter}\n}}");
            let call = format!("f\">\n{object}");
            let mut cuts: Vec<Vec<&str>> = (1..call.len())
                .filter(|&cut| call.is_char_boundary(cut))
                .map(|cut| vec![&call[..cut], &call[cut..]])
                .collect();
            cuts.push(vec![&call]);
            for pieces in cuts {
                let events = run_with(tags, &pieces, false);
                assert_eq!(arguments(&events), object, "{tags:?}: {pieces:?}");
                assert_eq!(
                    malformed(&events),
                    vec![(String::new(), MalformedReason::InvalidArguments)],
                    "{tags:?}: {pieces:?}"
                );
                assert!(refused(&events).is_empty(), "{tags:?}: {pieces:?}");
                assert_eq!(
                    bytes(&events),
                    format!("{call}{}", tags.invoke_close),
                    "{tags:?}: {pieces:?}"
                );
            }
        }
    }
}
