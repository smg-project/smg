//! Keyed arguments: the events of one call written as its name and then `<arg_key>` and
//! `<arg_value>` pairs, from its bytes.
//!
//! GLM, Hy4, Hy V3, Ling, IQuest and LongCat write a call as
//!
//! ```text
//! <tool_call>get_weather
//! <arg_key>city</arg_key>
//! <arg_value>Paris</arg_value><arg_key>days</arg_key>
//! <arg_value>3</arg_value>
//! </tool_call>
//! ```
//!
//! each with its own spellings of the four tags ([`Tags`]) and its own newlines around them (Ling
//! writes one after the name, after each `</arg_key>` and before the close, GLM 4.5 and 4.6 one
//! after the name, after each `</arg_key>` and after each `</arg_value>`, K2-Horizon the same under
//! `ifm|`-prefixed tags with the block's own around its calls, LongCat the same under
//! `longcat_`-prefixed tags with no block, Hy V3 K2-Horizon's under the plain tags with
//! `<tool_sep>` after the name ([`Tags::name_end`]), Hy4 and IQuest none; [`Newlines`]). The
//! engine's table
//! owns the call markers: it enters this assembler after the opening marker and leaves it at the
//! closing one, which it hands over as the call's end. Between the two the assembler reads the
//! name and the tags itself.
//!
//! What the assembler cannot read as the call is never content: the block's markers and tags are
//! the format's own tokens, and the text between them where the syntax has no place for text is
//! the model's failed call, which the families' own parsers drop whole. Such bytes are refused
//! ([`refuse`]): a `Malformed` event of no bytes with the reason counts the failure
//! where it stands, the bytes leave as `Dropped { MalformedCall }`, and a call that started keeps
//! the pairs it read and gets no close, since it is no whole call ([`Assembler::close`]); a bare
//! closing tag between pairs (or a doubled `</arg_key>` right after a key's close) is the one
//! refusal that costs the call nothing, since it carries no member the client could lose.
//!
//! Notes on what this module decides, and on what it leaves open: `docs/assemblers.md`.

use std::borrow::Cow;

use super::object::{Mode, Object};
use crate::{
    event::{runs, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    markers::Scanner,
    tagged::{
        end_cut_call, held_text, refuse,
        value::{cut as cut_json, cut_opens_a_string, json, json_prefix, Kind},
        TaggedAssembler,
    },
    Declared,
};

const KEY_OPEN: usize = 0;
const KEY_CLOSE: usize = 1;
const VALUE_OPEN: usize = 2;
const VALUE_CLOSE: usize = 3;

/// Whether `text` can be a function's name: no whitespace, quote, brace, bracket, parenthesis or
/// angle bracket, the delimiters of prose, a string, JSON, a list, a pythonic call and a tag.
fn is_name(text: &str) -> bool {
    !text.chars().any(|c| {
        c.is_whitespace()
            || matches!(
                c,
                '"' | '\'' | '{' | '}' | '[' | ']' | '(' | ')' | '<' | '>'
            )
    })
}

/// The four tags a family spells its keyed arguments with, and where its template writes a newline
/// around them ([`Newlines`]). The assembler reads a call whatever the newlines, as the template's
/// whitespace between tags; the grammar derived from a table spells the ones its template writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tags {
    pub key_open: &'static str,
    pub key_close: &'static str,
    pub value_open: &'static str,
    pub value_close: &'static str,
    /// What the template writes after the call's name, before the newline and the first pair or
    /// the close: Hy V3's `<tool_sep>`; nothing for the other families. The assembler takes it
    /// off the name ([`Assembler`]); the grammar spells it after the name.
    pub name_end: &'static str,
    pub newlines: Newlines,
}

/// Where a template writes a newline around a call's keyed arguments: each field is the text it
/// writes at that place, a newline or nothing. What the recorded calls show, place by place, is
/// in the constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Newlines {
    /// After the call's name.
    pub after_name: &'static str,
    /// Between `</arg_key>` and `<arg_value>`.
    pub after_key: &'static str,
    /// After `</arg_value>`, whether or not a pair follows.
    pub after_value: &'static str,
    /// Before the call's close, whether or not a pair came.
    pub before_close: &'static str,
    /// Inside a block of calls, before each call's opener. The block's two places are the
    /// grammar's alone: the table owns the block's markers, and the assembler never sees the
    /// bytes between them.
    pub block_before_call: &'static str,
    /// Inside a block of calls, before the block's close.
    pub block_before_close: &'static str,
}

impl Newlines {
    /// Nothing anywhere: GLM 4.7 and later, IQuest, Hy4.
    pub const NONE: Self = Self {
        after_name: "",
        after_key: "",
        after_value: "",
        before_close: "",
        block_before_call: "",
        block_before_close: "",
    };

    /// Ling's: after the name, after each `</arg_key>` and before the close, nothing between
    /// pairs, so a call without arguments reads `<tool_call>NAME\n\n</tool_call>` (every one of
    /// the 259 in ling-3.0-flash's recorded parse sets) and two pairs read
    /// `</arg_value><arg_key>`.
    pub const LING: Self = Self {
        after_name: "\n",
        after_key: "\n",
        after_value: "",
        before_close: "\n",
        block_before_call: "",
        block_before_close: "",
    };

    /// GLM 4.5 and 4.6's: after the name, after each `</arg_key>` and after each `</arg_value>`,
    /// nothing of its own before the close, so a call without arguments reads
    /// `<tool_call>NAME\n</tool_call>` (280 of 280 in glm-4.6's recorded parse sets), two pairs
    /// read `</arg_value>\n<arg_key>` (23,167 of 23,167) and the close follows the last pair's
    /// newline (19,254 of 19,254).
    pub const GLM4: Self = Self {
        after_name: "\n",
        after_key: "\n",
        after_value: "\n",
        before_close: "",
        block_before_call: "",
        block_before_close: "",
    };

    /// K2-Horizon's: GLM 4.5 and 4.6's places, and the block's own newline before each call and
    /// before the block's close, so a turn's calls read
    /// `<ifm|tool_calls>\n<ifm|tool_call>NAME\n…</ifm|tool_call>\n</ifm|tool_calls>` (in
    /// k2-horizon-36b's recorded shapes set: 4 of 4 zero-argument calls `NAME\n</ifm|tool_call>`,
    /// 2,667 pairs followed by `\n<ifm|arg_key>`, 1,588 last pairs by `\n</ifm|tool_call>`).
    pub const K2_HORIZON: Self = Self {
        block_before_call: "\n",
        block_before_close: "\n",
        ..Self::GLM4
    };
}

impl Tags {
    /// The plain tags with nothing between them: GLM 4.7 and later, IQuest.
    pub const PLAIN: Self = Self {
        key_open: "<arg_key>",
        key_close: "</arg_key>",
        value_open: "<arg_value>",
        value_close: "</arg_value>",
        name_end: "",
        newlines: Newlines::NONE,
    };

    /// The plain tags with Ling's newlines.
    pub const LING: Self = Self {
        newlines: Newlines::LING,
        ..Self::PLAIN
    };

    /// The plain tags with GLM 4.5 and 4.6's newlines.
    pub const GLM4: Self = Self {
        newlines: Newlines::GLM4,
        ..Self::PLAIN
    };

    /// K2-Horizon's spelling, every tag prefixed `ifm|`, with its newlines.
    pub const K2_HORIZON: Self = Self {
        key_open: "<ifm|arg_key>",
        key_close: "</ifm|arg_key>",
        value_open: "<ifm|arg_value>",
        value_close: "</ifm|arg_value>",
        name_end: "",
        newlines: Newlines::K2_HORIZON,
    };

    /// Hy4's spelling, every tag suffixed `:opensource`, nothing between them.
    pub const HY4: Self = Self {
        key_open: "<arg_key:opensource>",
        key_close: "</arg_key:opensource>",
        value_open: "<arg_value:opensource>",
        value_close: "</arg_value:opensource>",
        name_end: "",
        newlines: Newlines::NONE,
    };

    /// Hy V3's spelling: the plain tags with K2-Horizon's newlines, and `<tool_sep>` after the
    /// name (every one of the 18 calls in hy-memory-30b-a3b's recorded parse sets reads
    /// `<tool_call>NAME<tool_sep>\n`, the one without arguments
    /// `<tool_call>NAME<tool_sep>\n</tool_call>`).
    pub const HY_V3: Self = Self {
        name_end: "<tool_sep>",
        newlines: Newlines::K2_HORIZON,
        ..Self::PLAIN
    };

    /// LongCat's spelling, every tag prefixed `longcat_`, with GLM 4.5 and 4.6's newlines (in
    /// longcat-2.5's recorded parse sets, 18 of 18 calls read `<longcat_tool_call>NAME\n`,
    /// 28 of 28 pairs `</longcat_arg_key>\n<longcat_arg_value>` and `</longcat_arg_value>\n`, the
    /// one without arguments `<longcat_tool_call>NAME\n</longcat_tool_call>`).
    pub const LONGCAT: Self = Self {
        key_open: "<longcat_arg_key>",
        key_close: "</longcat_arg_key>",
        value_open: "<longcat_arg_value>",
        value_close: "</longcat_arg_value>",
        name_end: "",
        newlines: Newlines::GLM4,
    };

    fn text(&self, tag: usize) -> &'static str {
        [
            self.key_open,
            self.key_close,
            self.value_open,
            self.value_close,
        ][tag]
    }
}

/// The events of one keyed call, from the bytes after the call's opening marker.
#[derive(Clone, Debug)]
pub struct Assembler {
    id: String,
    tags: Tags,
    scanner: Scanner,
    /// The arguments object as it is written, with the bytes carried for the next event's source.
    object: Object,
    stage: Stage,
    /// The function's name once `ToolCallStart` was pushed.
    function: Option<String>,
    /// Whether the syntax refused bytes inside the started call (text where it has tags, a tag
    /// out of its place or cut short, an empty key, a key or a value held for its close that the
    /// call's end cut; not a bare closing tag between pairs, [`Self::release_stray_close`], or a
    /// doubled `</arg_key>` immediately after a key's close, [`flush_stray_closes`]): the model's
    /// call had something in it the client will not get, so it is no whole call, and nothing is
    /// made up for its close ([`Self::close`]).
    refused: bool,
    done: bool,
    /// The buffer the events of a piece the scanner held fill before they go out owned
    /// (`take_owned`): kept between pieces with its room.
    scratch: Events<'static>,
}

#[derive(Clone, Debug)]
enum Stage {
    /// Before the first tag: the name is the carried text, less the whitespace around it.
    Name,
    /// After a value, before the next key.
    Between,
    /// Inside `<arg_key>…</arg_key>`: the key is `carried[start..]`.
    Key { start: usize },
    /// After `</arg_key>`, before `<arg_value>`.
    ///
    /// `clean` stays `true` while only whitespace and doubled `</arg_key>` tags have followed the
    /// key's close; any non-whitespace text between tags clears it so a later `</arg_key>` is not
    /// mistaken for a doubled close of this key. Doubled `</arg_key>` tags seen while `clean` are
    /// held in `stray_closes` (each paired with the whitespace after it) until `<arg_value>` opens
    /// the value or the key is abandoned, so the key's own `<arg_key>…</arg_key>` bytes remain in
    /// `carried` and are refused as `TagCutShort` if no value ever arrives.
    Keyed {
        key: String,
        clean: bool,
        stray_closes: Vec<(&'static str, String)>,
    },
    /// Inside a value.
    Value(ValueState),
}

#[derive(Clone, Debug)]
struct ValueState {
    key: String,
    kind: Option<Kind>,
    /// Where the value's text starts in `carried`, while it is held.
    start: usize,
    mode: Mode,
}

impl Assembler {
    /// An assembler for the call at `index` with the id the format minted for it, positioned
    /// just after the call's opening marker.
    pub fn new(index: u32, id: impl Into<String>, tags: Tags) -> Self {
        Self {
            id: id.into(),
            scanner: Scanner::new([
                tags.key_open,
                tags.key_close,
                tags.value_open,
                tags.value_close,
            ]),
            tags,
            object: Object::new(index),
            stage: Stage::Name,
            function: None,
            refused: false,
            done: false,
            scratch: Events::new(),
        }
    }

    /// Whether a call has started, that is, whether `ToolCallStart` has been pushed.
    pub fn started(&self) -> bool {
        self.function.is_some()
    }

    /// The call's end: `terminal` is the closing marker the engine read (its bytes go into
    /// `ToolCallEnd`), or nothing when the block ended another way. A call that has not been
    /// named yet is named from the text so far; after the last value the object is closed, when
    /// the syntax read the call whole; inside a key or a value held for its close what was held
    /// is refused and its member is never written, as is a tag the end cut short between pairs,
    /// the member the model had begun; inside a streamed string the string is closed
    /// first ([`Self::close_open_string`]): the model ended the call, so the value's bytes are the
    /// value whole, and one `Malformed { OpenAtTheMarker }` event of no bytes before the closing
    /// quote says the marker closed it; a block with no name at all has its bytes, the marker's
    /// included, refused. A call inside which the syntax refused bytes, here or earlier
    /// (`refused`), gets no close: the model put something in the call that the client will not
    /// get, so its arguments stay the strict JSON prefix the fragments wrote and no whole value,
    /// which is how a client that reads them as JSON is told, as a cut call tells it. (The
    /// families' own parsers hand such a call out whole with the pairs their reader matched, `{}`
    /// when none; a client read a well-formed call with no word that the model's call had
    /// failed.)
    pub fn close(mut self, terminal: &str, out: &mut Events) {
        if self.done {
            return;
        }
        self.close_open_string(MalformedReason::OpenAtTheMarker, out);
        let held = self.scanner.held().to_string();
        if self.started()
            && ((matches!(self.stage, Stage::Between) && !held.is_empty())
                || matches!(
                    &self.stage,
                    Stage::Keyed { stray_closes, .. }
                        if stray_closes.is_empty() && self.object.carried.trim().is_empty()
                ))
        {
            // A tag the end cut short between pairs (`<arg_k`), or whitespace left in `Keyed`
            // after earlier text between tags already dropped the key's tags: the whitespace is
            // the template's and leaves as wrapping.
            self.object.drop_carried(out);
        }
        let keyed_strays = match &mut self.stage {
            Stage::Keyed { stray_closes, .. } if !stray_closes.is_empty() => {
                std::mem::take(stray_closes)
            }
            _ => Vec::new(),
        };
        if keyed_strays.is_empty() {
            self.object.carried.push_str(&held);
        }
        if matches!(self.stage, Stage::Name) {
            self.name_call(out);
        }
        if !self.started() {
            self.object.carried.push_str(terminal);
            self.object.refuse(MalformedReason::CallWithoutName, out);
            return;
        }
        match std::mem::replace(&mut self.stage, Stage::Between) {
            Stage::Between | Stage::Name if held.is_empty() => {}
            // A key, a value held for its close, or a tag the end cut short, in a pair or between
            // two: its bytes are refused, and its member is never written, since the model had
            // begun one the client will not get. When doubled `</arg_key>` tags were buffered,
            // refuse the key's tags as `TagCutShort`, flush each stray close as `TagOutOfPlace`,
            // then refuse any partial `held` tag in wire order.
            _ => {
                if !keyed_strays.is_empty() {
                    self.refuse_abandoned_key(keyed_strays, out);
                    self.object.carried.push_str(&held);
                }
                self.report(MalformedReason::TagCutShort, out);
                self.refused |= self.started();
            }
        }
        if self.refused {
            // No close for a call the syntax refused bytes in: the fragments stand, a strict JSON
            // prefix and no whole value, and the refusal's own event of no bytes stands inside the
            // call, as the contract asks of a call that ends without whole arguments. The
            // whitespace carried since the last tag is the template's, dropped as its wrapping.
            self.object.drop_carried(out);
        } else {
            let source = Text::uncounted(std::mem::take(&mut self.object.carried));
            self.object.close(source, out);
        }
        out.push(Event::ToolCallEnd {
            index: self.object.index,
            source: Text::uncounted(terminal.to_owned()),
            ended: CallEnd::Closed,
        });
        self.done = true;
    }

    /// The stream was cut: nothing is closed, so arguments cut short never look complete to a
    /// client, and the call's bytes stay the call's. A streamed string's open fragment stays open,
    /// the bytes the scanner held as a start of a tag its text, since no tag followed; a value held
    /// for its close leaves as the call's own fragment, its key and its bytes as the model wrote
    /// them (`, "prefs": {"size": "large", "temp`) where they are a strict prefix of a JSON value
    /// and as the opening of a string holding them where they are not ([`cut_json`]), since a
    /// client reads the prefix as written under `length`, the member is never lost and every
    /// fragment keeps the arguments a strict JSON prefix; a start of a tag held behind the value is
    /// its text too where the two together are still such a prefix (`{"q": "a <`) or where the
    /// value opens as a string anyway (`hel<`), and leaves after the call's end as the syntax's
    /// wrapping where the text alone is a JSON prefix or a complete Python literal (`12</arg_v`,
    /// `True</arg_v`); a string whose key came and no byte of it opens, `{"key": "`; a key whose
    /// two tags came and whose value tag did not opens its member, `"key": `, and a start of the
    /// value tag leaves after the call's end as the syntax's wrapping; a key tag the cut found open
    /// and the template's whitespace between pairs leave as wrapping too ([`DropReason::Wrapper`]).
    /// A call that started still ends, with no bytes of its own, as every assembler ends one, after
    /// the one `Malformed { UnterminatedRegion }` event of no bytes that says that its arguments
    /// are no whole value ([`end_cut_call`]); what a block that named no call held is refused as
    /// `UnterminatedRegion`.
    pub fn finish(mut self, out: &mut Events) {
        if self.done {
            return;
        }
        let tail = self.scanner.set_aside();
        if !self.started() {
            self.object.carried.push_str(&tail);
            self.object.refuse(MalformedReason::UnterminatedRegion, out);
            self.done = true;
            return;
        }
        let cut_tag = match std::mem::replace(&mut self.stage, Stage::Between) {
            Stage::Value(ValueState {
                key,
                start,
                mut mode,
                ..
            }) => {
                match mode {
                    Mode::Streaming { opened: false } if tail.is_empty() => {
                        let opening = self.object.member(&key, "\"");
                        let source = Text::uncounted(std::mem::take(&mut self.object.carried));
                        self.object.push_fragment(opening, source, out);
                    }
                    Mode::Streaming { .. } => {
                        self.object
                            .value_bytes(&key, start, &mut mode, Cow::Owned(tail), out);
                    }
                    Mode::Whole | Mode::Undecided => {
                        let text = held_text(&self.object.carried, start, None);
                        // A start of a tag held behind the value is the value's own text where
                        // the two together are still a strict prefix of a JSON value
                        // (`{"q": "a <`) and where the value opens as a string anyway (`hel<`),
                        // as it is in a streamed string; where the text alone is a JSON prefix
                        // or a complete Python literal (`12</arg_v`, `True</arg_v`) the tail
                        // leaves after the call's end as wrapping.
                        let joined = format!("{text}{tail}");
                        let kept =
                            !tail.is_empty() && (json_prefix(&joined) || cut_opens_a_string(text));
                        let raw = cut_json(if kept { &joined } else { text });
                        let member = self.object.member(&key, &raw);
                        let mut source = std::mem::take(&mut self.object.carried);
                        let tail = if kept {
                            source.push_str(&tail);
                            String::new()
                        } else {
                            tail
                        };
                        self.object
                            .push_fragment(member, Text::uncounted(source), out);
                        return self.end_cut(tail, out);
                    }
                }
                None
            }
            Stage::Keyed {
                key, stray_closes, ..
            } => {
                let member = self.object.member(&key, "");
                let source = Text::uncounted(std::mem::take(&mut self.object.carried));
                self.object.push_fragment(member, source, out);
                flush_stray_closes(stray_closes, false, &mut self.object, out);
                (!tail.is_empty()).then_some(tail)
            }
            Stage::Key { .. } | Stage::Between | Stage::Name => {
                self.object.carried.push_str(&tail);
                self.object.drop_carried(out);
                None
            }
        };
        self.end_cut(cut_tag.unwrap_or_default(), out);
    }

    /// The cut call's end ([`Self::finish`]): the one `Malformed { UnterminatedRegion }` event of
    /// no bytes and `ToolCallEnd`, then `tag`, a start of a tag the cut left short behind a value
    /// or a key, as the syntax's wrapping, so that every byte keeps its place.
    fn end_cut(&mut self, tag: String, out: &mut Events) {
        end_cut_call(self.object.index, String::new(), "", out);
        if !tag.is_empty() {
            out.push(Event::Dropped {
                text: Text::uncounted(tag),
                why: DropReason::Wrapper,
            });
        }
        self.done = true;
    }

    /// The stream's stop inside the call: the model's own end of output, not a cut. The call ends
    /// as its closing marker would end it, with no bytes for the end ([`Self::close`]): a call
    /// not yet named is named from its text, a key or a value held for its close, or a tag between
    /// pairs, that the stop found open is refused and the call gets no close, as any call the
    /// syntax refused bytes in
    /// (`refused`), a block with no name has its bytes refused. A streamed string still open is
    /// closed first ([`Self::close_open_string`]), under the stop's word. One `Malformed {
    /// OpenAtTheStop }` event of no bytes stands before the fragment that closes what was open,
    /// so that the shape is counted ([`open_at_the_stop`](super::open_at_the_stop)): for a string
    /// the stop closed under any table, and for the call itself where the table has no stop row
    /// (`as_marker`), since there the template writes the marker the model skipped, and only for
    /// a call read whole: a call that gets no close has none to announce.
    pub fn stop(mut self, as_marker: bool, out: &mut Events) {
        if self.done {
            return;
        }
        if matches!(self.stage, Stage::Name) {
            let held = self.scanner.set_aside();
            self.object.carried.push_str(&held);
            self.name_call(out);
        }
        // A key or a value held for its close, or a tag between pairs, that the stop found open is
        // refused by the close below, and a call the syntax refused bytes in gets no close:
        // nothing to announce.
        let whole =
            !self.refused && matches!(self.stage, Stage::Between) && self.scanner.held().is_empty();
        let string_closed = self.close_open_string(MalformedReason::OpenAtTheStop, out);
        if !string_closed && self.started() && !as_marker && whole {
            super::open_at_the_stop(out);
        }
        self.close("", out);
    }

    /// A streamed string still open when the call ends, at its closing marker or at the stream's
    /// stop: the model wrote nothing more of the value after the call's end, so its bytes are the
    /// value whole, and the bytes the scanner held as the start of a tag are its text too, since
    /// no tag followed. The string is closed: the one word of no bytes (`why`: the end that closed
    /// it, [`left_open`](super::left_open)), then the closing quote, and the call goes on to close
    /// as after a value's own tag. Says whether a string was open; nothing happens otherwise.
    fn close_open_string(&mut self, why: MalformedReason, out: &mut Events) -> bool {
        if !matches!(
            self.stage,
            Stage::Value(ValueState {
                mode: Mode::Streaming { opened: true },
                ..
            })
        ) {
            return false;
        }
        let held = self.scanner.set_aside();
        self.value_text(Cow::Owned(held), out);
        super::left_open(why, out);
        self.object.close_member("\"".to_string(), "", out);
        self.stage = Stage::Between;
        true
    }

    fn tag(&mut self, tag: usize, declared: &Declared, out: &mut Events) {
        let bytes = self.tags.text(tag);
        match &self.stage {
            Stage::Name => {
                // The first tag ends the name; the call starts here, and the tag is read as
                // between keys.
                self.name_call(out);
                if self.started() {
                    self.tag_between(tag, out);
                } else {
                    self.release(bytes, MalformedReason::TagOutOfPlace, out);
                }
            }
            Stage::Between => self.tag_between(tag, out),
            Stage::Key { start } if tag == KEY_CLOSE => {
                let key = self.object.carried[*start..].to_string();
                self.object.carried.push_str(bytes);
                if key.is_empty() {
                    self.report(MalformedReason::EmptyKey, out);
                    self.stage = Stage::Between;
                } else {
                    self.stage = Stage::Keyed {
                        key,
                        clean: true,
                        stray_closes: Vec::new(),
                    };
                }
            }
            Stage::Keyed { .. } if tag == VALUE_OPEN => {
                if let Stage::Keyed {
                    key, stray_closes, ..
                } = std::mem::replace(&mut self.stage, Stage::Between)
                {
                    if !stray_closes.is_empty() {
                        // Wire order places `<arg_key>…</arg_key>` before the stray `</arg_key>`
                        // tags, and the value's JSON fragment cannot be emitted before its bytes
                        // arrive (e.g. `Mode::Whole` withholds unclosed values), so release the
                        // key tags as wrapping before reporting the stray closes.
                        self.object.drop_carried(out);
                        flush_stray_closes(stray_closes, true, &mut self.object, out);
                    }
                    self.object.carried.push_str(bytes);
                    self.open_value(key, declared);
                }
            }
            // A doubled `</arg_key>` immediately after a key's close (with only whitespace
            // between) carries no member: buffer it until `<arg_value>` opens or the key is
            // abandoned, so it costs nothing if recovered and leaves the key's own tags intact
            // for `TagCutShort` if abandoned.
            Stage::Keyed { clean: true, .. } if tag == KEY_CLOSE => {
                if let Stage::Keyed { stray_closes, .. } = &mut self.stage {
                    stray_closes.push((bytes, String::new()));
                }
            }
            Stage::Value(_) if tag == VALUE_CLOSE => self.close_value(bytes, out),
            // Inside a value, the other tags are the value's text.
            Stage::Value(_) => self.text(bytes, out),
            // A tag cuts a key short, or stands where the syntax has another: the bytes so far
            // are refused, and the tag is read as between keys. If `Keyed` held buffered stray
            // closes, refuse the key's own tags as `TagCutShort` then flush each stray close in
            // wire order; if earlier text between tags already dropped the key's tags, trailing
            // whitespace leaves as wrapping and the abandoned key still costs the call its close.
            _ => {
                let stage = std::mem::replace(&mut self.stage, Stage::Between);
                if let Stage::Keyed { stray_closes, .. } = stage {
                    if !stray_closes.is_empty() {
                        self.refuse_abandoned_key(stray_closes, out);
                    } else if self.object.carried.trim().is_empty() {
                        self.object.drop_carried(out);
                    } else {
                        self.report(MalformedReason::TagCutShort, out);
                    }
                } else {
                    self.report(MalformedReason::TagCutShort, out);
                }
                self.refused |= self.started();
                self.tag_between(tag, out);
            }
        }
    }

    /// A tag between keys: `<arg_key>` opens one, once the call has started; the other three, and
    /// any tag in a block that named no call, have no place here and are refused: `<arg_value>`
    /// opens a value with no key, a member the client will not get, so the call is then no whole
    /// call ([`Self::release`]); a bare closing tag costs it nothing
    /// ([`Self::release_stray_close`]).
    fn tag_between(&mut self, tag: usize, out: &mut Events) {
        let bytes = self.tags.text(tag);
        if tag == KEY_OPEN && self.started() {
            self.object.carried.push_str(bytes);
            self.stage = Stage::Key {
                start: self.object.carried.len(),
            };
        } else if matches!(tag, KEY_CLOSE | VALUE_CLOSE) && self.started() {
            self.release_stray_close(bytes, out);
        } else {
            self.release(bytes, MalformedReason::TagOutOfPlace, out);
        }
    }

    fn text<'d>(&mut self, text: &'d str, out: &mut Events<'d>) {
        match &self.stage {
            Stage::Name | Stage::Key { .. } => self.object.carried.push_str(text),
            Stage::Between | Stage::Keyed { .. } => self.text_between(text, out),
            Stage::Value(_) => self.value_text(Cow::Borrowed(text), out),
        }
    }

    /// Text where the syntax has tags: whitespace is the template's, anything else is refused.
    fn text_between(&mut self, text: &str, out: &mut Events) {
        for (run, space) in runs(text) {
            if space {
                if let Stage::Keyed { stray_closes, .. } = &mut self.stage {
                    if let Some((_, after_ws)) = stray_closes.last_mut() {
                        after_ws.push_str(run);
                        continue;
                    }
                }
                self.object.carried.push_str(run);
            } else {
                if let Stage::Keyed {
                    clean,
                    stray_closes,
                    ..
                } = &mut self.stage
                {
                    *clean = false;
                    let strays = std::mem::take(stray_closes);
                    if !strays.is_empty() {
                        self.object.drop_carried(out);
                        flush_stray_closes(strays, false, &mut self.object, out);
                    }
                }
                self.release(run, MalformedReason::TextBetweenTags, out);
            }
        }
    }

    /// Refuses an abandoned key's tags as `TagCutShort` (releasing any leading or trailing
    /// template whitespace around the key's tags as wrapping), then emits each buffered stray
    /// `</arg_key>` in wire order as `TagOutOfPlace`.
    fn refuse_abandoned_key(&mut self, strays: Vec<(&'static str, String)>, out: &mut Events) {
        let leading_ws = self.object.carried.len() - self.object.carried.trim_start().len();
        if leading_ws > 0 {
            let space: String = self.object.carried.drain(..leading_ws).collect();
            out.push(Event::Dropped {
                text: Text::uncounted(space),
                why: DropReason::Wrapper,
            });
        }
        let trimmed_end = self.object.carried.trim_end().len();
        let trailing_ws = self.object.carried.split_off(trimmed_end);
        self.report(MalformedReason::TagCutShort, out);
        if !trailing_ws.is_empty() {
            self.object.carried = trailing_ws;
            self.object.drop_carried(out);
        }
        flush_stray_closes(strays, false, &mut self.object, out);
    }

    /// `text` the syntax has no place for (a word between tags, a tag out of its place), refused
    /// with `why` ([`refuse`]): the whitespace carried before it is the template's, dropped as
    /// its wrapping, so the refused bytes are the model's text alone. Inside a started call the
    /// call is then no whole call ([`Self::close`]).
    fn release(&mut self, text: &str, why: MalformedReason, out: &mut Events) {
        self.object.drop_carried(out);
        refuse(text.to_string(), why, out);
        self.refused |= self.started();
    }

    /// A bare closing tag between pairs (`</arg_key>` or `</arg_value>` where the syntax has the
    /// next key's tag or the call's close): refused and counted like any tag out of its place
    /// ([`Self::release`]), but the one refusal that costs the call nothing, since the tag carries
    /// no member the client could lose; the call is as whole after it as before (a recorded output
    /// writes the last value's close twice).
    fn release_stray_close(&mut self, bytes: &str, out: &mut Events) {
        self.object.drop_carried(out);
        refuse(bytes.to_string(), MalformedReason::TagOutOfPlace, out);
    }

    /// The carried bytes refused with `why` ([`Object::refuse`]: the counted event of no bytes,
    /// the bytes as `Dropped { MalformedCall }`); nothing when none. Inside a started call the
    /// call is then no whole call ([`Self::close`]).
    fn report(&mut self, why: MalformedReason, out: &mut Events) {
        if self.object.carried.is_empty() {
            return;
        }
        self.object.refuse(why, out);
        self.refused |= self.started();
    }

    /// The text so far is the call's name, less the whitespace around it and the text the
    /// spelling writes after the name ([`Tags::name_end`], Hy V3's `<tool_sep>`): the call
    /// starts, and the whitespace after the name is carried into the next source. Text that is
    /// no name is refused, and no call starts.
    fn name_call(&mut self, out: &mut Events) {
        let text = self.object.carried.trim();
        let name = text
            .strip_suffix(self.tags.name_end)
            .unwrap_or(text)
            .trim_end()
            .to_string();
        if name.is_empty() {
            // The spelling's text after the name with no name before it (`<tool_call><tool_sep>`):
            // no call starts, and the bytes are the nameless call's, refused with what follows
            // them rather than dropped as the template's spacing.
            if !text.is_empty() {
                self.object.refuse(MalformedReason::CallWithoutName, out);
            }
            self.stage = Stage::Between;
            return;
        }
        if !is_name(&name) {
            // Text where the name should be, a JSON call inside a code fence or prose: refused,
            // and no call starts.
            self.object
                .refuse(MalformedReason::TextWhereTheNameShouldBe, out);
            self.stage = Stage::Between;
            return;
        }
        let end = self.object.carried.trim_end().len();
        let after = self.object.carried.split_off(end);
        out.push(Event::ToolCallStart {
            index: self.object.index,
            id: self.id.clone(),
            name: name.clone(),
            source: Text::uncounted(std::mem::take(&mut self.object.carried)),
        });
        self.object.carried = after;
        self.function = Some(name);
        self.stage = Stage::Between;
    }

    /// `<arg_value>` after a key: the value begins, typed by what the tool declares for it.
    fn open_value(&mut self, key: String, declared: &Declared) {
        let function = self.function.as_deref().unwrap_or_default();
        let kind = declared.kind(function, &key);
        let mode = match kind {
            Some(Kind::String) => Mode::Streaming { opened: false },
            Some(Kind::NullableString) => Mode::Undecided,
            Some(Kind::Integer | Kind::Array | Kind::Object) | None => Mode::Whole,
        };
        self.stage = Stage::Value(ValueState {
            key,
            kind,
            start: self.object.carried.len(),
            mode,
        });
    }

    fn value_text<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let Stage::Value(value) = &mut self.stage else {
            return;
        };
        self.object
            .value_bytes(&value.key, value.start, &mut value.mode, text, out);
    }

    /// `</arg_value>`: a streamed string gets its closing quote, any other value is written whole.
    fn close_value(&mut self, tag: &str, out: &mut Events) {
        let Stage::Value(value) = &self.stage else {
            return;
        };
        let fragment = match value.mode {
            Mode::Streaming { opened: true } => "\"".to_string(),
            // An empty string: its opening and closing quotes come together.
            Mode::Streaming { opened: false } => self.object.member(&value.key, "\"\""),
            Mode::Whole | Mode::Undecided => {
                let written = json(
                    held_text(&self.object.carried, value.start, None),
                    value.kind,
                );
                self.object.member(&value.key, &written)
            }
        };
        self.object.close_member(fragment, tag, out);
        self.stage = Stage::Between;
    }
}

/// Emits buffered doubled `</arg_key>` tags in wire order as `TagOutOfPlace`. When `keep_last_ws`
/// is `true`, whitespace after the final stray close stays in `object.carried` so it joins the
/// following `<arg_value>` tag's source; otherwise every non-empty trailing whitespace run leaves
/// as `DropReason::Wrapper`.
fn flush_stray_closes(
    strays: Vec<(&'static str, String)>,
    keep_last_ws: bool,
    object: &mut Object,
    out: &mut Events,
) {
    let last = strays.len().saturating_sub(1);
    for (idx, (tag_bytes, after_ws)) in strays.into_iter().enumerate() {
        refuse(tag_bytes.to_string(), MalformedReason::TagOutOfPlace, out);
        if after_ws.is_empty() {
            continue;
        }
        if keep_last_ws && idx == last {
            object.carried.push_str(&after_ws);
        } else {
            out.push(Event::Dropped {
                text: Text::uncounted(after_ws),
                why: DropReason::Wrapper,
            });
        }
    }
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

    /// The keyed syntax types its values by the key, read at the value's close, not here.
    fn text<'d>(&mut self, text: &'d str, _declared: &Declared, out: &mut Events<'d>) {
        Assembler::text(self, text, out);
    }

    fn tag(&mut self, tag: usize, declared: &Declared, out: &mut Events) {
        Assembler::tag(self, tag, declared, out);
    }
}

impl crate::engine::CallAssembler for Assembler {
    fn feed<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize {
        TaggedAssembler::feed(self, text, declared, out);
        text.len()
    }

    /// The call's closing marker is the call's own: its bytes are the call's end.
    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool {
        (*self).close(terminal, out);
        true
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
        adapt::messages,
        json::{PartialJson, Prefix},
        tagged::{dropped, nothing_empty},
        testing::bytes,
    };

    const CLOSE: &str = "</tool_call>";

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
                }})),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    /// The events of one block fed in `pieces`, closed by the call's marker or cut.
    fn run<'p>(pieces: &[&'p str], cut: bool) -> Vec<Event<'p>> {
        run_with(Tags::PLAIN, pieces, cut)
    }

    /// [`run`] under a family's spelling of the tags.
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
            assembler.close(CLOSE, &mut out);
        }
        out.drain()
    }

    /// The events of one block fed in `pieces`, then the stream's stop under a table with no stop
    /// row.
    fn stopped<'p>(pieces: &[&'p str]) -> Vec<Event<'p>> {
        let mut assembler = Assembler::new(0, "call_0", Tags::PLAIN);
        let mut out = Events::new();
        let declared = declared();
        for &piece in pieces {
            assembler.feed(piece, &declared, &mut out);
        }
        assembler.stop(false, &mut out);
        out.drain()
    }

    fn fragments<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect()
    }

    fn arguments(events: &[Event]) -> String {
        fragments(events).concat()
    }

    fn malformed<'a>(events: &'a [Event<'_>]) -> Vec<(&'a str, MalformedReason)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } => Some((&*text.text, *why)),
                _ => None,
            })
            .collect()
    }

    /// The text of a refused call block, in order: the `Dropped { MalformedCall }` events.
    fn refused<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    /// The malformed events' reasons, each run of one reason once, so that a cut inside a run of
    /// text (two events for one) reads as the whole does.
    fn reasons(events: &[Event]) -> Vec<MalformedReason> {
        let mut reasons: Vec<MalformedReason> = Vec::new();
        for (_, why) in malformed(events) {
            if reasons.last() != Some(&why) {
                reasons.push(why);
            }
        }
        reasons
    }

    fn starts(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|e| matches!(e, Event::ToolCallStart { .. }))
            .count()
    }

    fn ends<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { source, .. } => Some(&*source.text),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_declared_string_streams_and_every_other_value_is_written_at_its_close() {
        let events = run(
            &[
                "f\n<arg_key>s</arg_key>\n<arg_value>Pa",
                "ris</arg_value><arg_key>n</arg_key><arg_value>3</arg_value>",
            ],
            false,
        );
        assert_eq!(starts(&events), 1);
        assert_eq!(
            fragments(&events),
            [r#"{"s": ""#, "Pa", "ris", "\"", r#", "n": 3"#, "}"]
        );
        assert_eq!(ends(&events), [CLOSE]);
        assert_eq!(
            bytes(&events),
            concat!(
                "f\n<arg_key>s</arg_key>\n<arg_value>Paris</arg_value>",
                "<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>"
            )
        );
    }

    /// A value nested past the bound the crate's JSON reader puts on a call's arguments, the
    /// arguments object counted, is a string holding its text, at its closing tag and at a cut
    /// alike, as any text that reader does not take is, so that the fragments stay a prefix it
    /// takes (the fuzz campaign's `json-prefix` class on this syntax); one level shallower reads
    /// as the JSON it is.
    #[test]
    fn a_value_nested_past_the_json_readers_bound_is_a_string_whole_and_cut() {
        let past = PartialJson::DEFAULT_MAX_DEPTH;
        let deep = format!("{}1{}", "[".repeat(past), "]".repeat(past));
        let within = format!("{}1{}", "[".repeat(past - 1), "]".repeat(past - 1));
        let call = |value: &str| format!("f<arg_key>x</arg_key><arg_value>{value}</arg_value>");
        assert_eq!(
            arguments(&run(&[&call(&deep)], false)),
            format!("{{\"x\": \"{deep}\"}}")
        );
        assert_eq!(
            arguments(&run(&[&call(&within)], false)),
            format!("{{\"x\": {within}}}")
        );
        let open = "[".repeat(past);
        let opened = format!("f<arg_key>x</arg_key><arg_value>{open}");
        let cut = run(&[&opened], true);
        assert_eq!(fragments(&cut), [format!("{{\"x\": \"{open}")]);
        assert_eq!(malformed(&cut), [("", MalformedReason::UnterminatedRegion)]);
        // A value cut right after a `\u` escape short of its digits: a strict reader reads four
        // bytes past the text's end rather than refuse the quote, the crate's own judge refuses
        // the escape, and the value opens a string holding its text, which both take.
        let short = "[\"\\u1\"]";
        let shortened = format!("f<arg_key>x</arg_key><arg_value>{short}");
        let cut = run(&[&shortened], true);
        assert_eq!(fragments(&cut), ["{\"x\": \"[\\\"\\\\u1\\\"]".to_string()]);
    }

    #[test]
    fn a_block_that_names_no_call_starts_none_and_has_every_byte_refused() {
        // Two pairs: the second once reached `Stage::Key` and wrote arguments for a call that
        // never started (smg #2842, claude[bot]).
        let output = concat!(
            "<arg_key>a</arg_key><arg_value>1</arg_value>",
            "<arg_key>b</arg_key><arg_value>2</arg_value>"
        );
        let events = run(&[output], false);
        assert_eq!(starts(&events), 0);
        assert!(fragments(&events).is_empty());
        assert!(ends(&events).is_empty());
        assert_eq!(bytes(&events), format!("{output}{CLOSE}"));
        assert!(malformed(&events)
            .iter()
            .any(|(text, why)| text.is_empty() && *why == MalformedReason::TagOutOfPlace));
        // Every byte of the block, the closing marker included, is refused: none of it is an
        // event a client reads as content.
        assert_eq!(refused(&events).concat(), format!("{output}{CLOSE}"));
        assert!(malformed(&events).iter().all(|(text, _)| text.is_empty()));
    }

    #[test]
    fn text_that_is_not_a_name_starts_no_call() {
        // A JSON call quoted in a code fence (bellwether's probe), prose, a pythonic call written
        // where the name goes (whole with a string, a number or nothing, or cut by the first
        // tag), and a subscript.
        for text in [
            "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n",
            "get weather<arg_key>n</arg_key><arg_value>1</arg_value>",
            "f(s=\"x\")",
            "Read(offset=10)",
            "f()",
            "f(s</arg_key><arg_value>x</arg_value>",
            "f[0]<arg_key>n</arg_key><arg_value>1</arg_value>",
        ] {
            let events = run(&[text], false);
            assert_eq!(starts(&events), 0, "{text:?}");
            assert!(fragments(&events).is_empty(), "{text:?}");
            assert!(ends(&events).is_empty(), "{text:?}");
            assert!(
                malformed(&events)
                    .iter()
                    .any(|(_, why)| *why == MalformedReason::TextWhereTheNameShouldBe),
                "{text:?}"
            );
            assert_eq!(bytes(&events), format!("{text}{CLOSE}"));
            // The block is refused whole, the marker that closed it included.
            assert_eq!(
                refused(&events).concat(),
                format!("{text}{CLOSE}"),
                "{text:?}"
            );
            assert!(
                malformed(&events).iter().all(|(text, _)| text.is_empty()),
                "{text:?}"
            );
        }
    }

    #[test]
    fn hy_v3s_separator_ends_the_name_and_is_the_calls_text() {
        // Hy V3 writes `<tool_sep>` after the name: whole, cut inside the separator, and on a
        // call without pairs, the name is the text before it and the separator is in the call's
        // source, not in the name.
        let text = "f<tool_sep>\n<arg_key>s</arg_key>\n<arg_value>x</arg_value>\n";
        for pieces in [
            vec![text],
            vec![
                "f<tool_",
                "sep>\n<arg_key>s</arg_key>\n<arg_value>x</arg_value>\n",
            ],
        ] {
            let events = run_with(Tags::HY_V3, &pieces, false);
            assert_eq!(starts(&events), 1, "{pieces:?}");
            assert!(
                matches!(&events[0], Event::ToolCallStart { name, .. } if name == "f"),
                "{pieces:?}"
            );
            assert_eq!(arguments(&events), r#"{"s": "x"}"#, "{pieces:?}");
            assert_eq!(bytes(&events), format!("{text}{CLOSE}"), "{pieces:?}");
            assert!(malformed(&events).is_empty(), "{pieces:?}");
        }
        let events = run_with(Tags::HY_V3, &["f<tool_sep>\n"], false);
        assert_eq!(starts(&events), 1);
        assert_eq!(arguments(&events), "{}");
        assert!(malformed(&events).is_empty());
        // Text after the separator where the first tag should be is no name: refused, as under
        // every spelling.
        let events = run_with(
            Tags::HY_V3,
            &["f<tool_sep>prose<arg_key>s</arg_key>\n<arg_value>x</arg_value>\n"],
            false,
        );
        assert_eq!(starts(&events), 0);
        assert!(malformed(&events)
            .iter()
            .any(|(_, why)| *why == MalformedReason::TextWhereTheNameShouldBe));
        // The separator with no name before it: no call starts, and every byte of the block is
        // refused with the nameless call, the separator among them (not dropped as the
        // template's spacing).
        let text = "<tool_sep>\n<arg_key>s</arg_key>\n<arg_value>x</arg_value>\n";
        let events = run_with(Tags::HY_V3, &[text], false);
        assert_eq!(starts(&events), 0);
        assert!(fragments(&events).is_empty());
        // The separator leaves refused, first of the block's bytes; what the syntax drops as
        // the template's spacing is whitespace alone.
        assert_eq!(refused(&events).first().copied(), Some("<tool_sep>\n"));
        assert!(events.iter().all(|event| !matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if !text.text.trim().is_empty()
        )));
        assert!(malformed(&events)
            .iter()
            .any(|(_, why)| *why == MalformedReason::CallWithoutName));
        assert!(malformed(&events).iter().all(|(text, _)| text.is_empty()));
        assert_eq!(bytes(&events), format!("{text}{CLOSE}"));
        // The separator alone before the close: the separator refused first, then the close on
        // its own, two nameless calls, every byte in one event, no call started.
        let text = "<tool_sep>\n";
        let events = run_with(Tags::HY_V3, &[text], false);
        assert_eq!(starts(&events), 0);
        assert_eq!(bytes(&events), format!("{text}{CLOSE}"));
        assert!(malformed(&events)
            .iter()
            .all(|(_, why)| *why == MalformedReason::CallWithoutName));
        assert_eq!(malformed(&events).len(), 2);
    }

    #[test]
    fn an_empty_key_is_reported_and_the_next_pair_is_read() {
        let events = run(
            &[concat!(
                "f<arg_key></arg_key><arg_value>x</arg_value>",
                "<arg_key>n</arg_key><arg_value>1</arg_value>"
            )],
            false,
        );
        // The pair the syntax read stands; the call refused the empty pair, so it gets no close.
        assert_eq!(arguments(&events), r#"{"n": 1"#);
        assert!(malformed(&events)
            .iter()
            .any(|(_, why)| *why == MalformedReason::EmptyKey));
        // The empty pair's tags, and the value that followed with no key before it, are refused.
        assert_eq!(
            refused(&events),
            ["<arg_key></arg_key>", "<arg_value>", "x", "</arg_value>"]
        );
    }

    #[test]
    fn a_tag_inside_a_key_cuts_it_short_and_is_read_between_keys() {
        let events = run(
            &["f<arg_key>na<arg_key>n</arg_key><arg_value>1</arg_value>"],
            false,
        );
        // The pair the syntax read stands; the call refused the cut key, so it gets no close.
        assert_eq!(arguments(&events), r#"{"n": 1"#);
        assert!(malformed(&events)
            .iter()
            .any(|(text, why)| text.is_empty() && *why == MalformedReason::TagCutShort));
        assert_eq!(refused(&events), ["<arg_key>na"]);
    }

    #[test]
    fn a_nullable_string_is_null_when_its_text_says_so_and_streams_otherwise() {
        let events = run(
            &["f<arg_key>ns</arg_key><arg_value>nu", "ll</arg_value>"],
            false,
        );
        assert_eq!(arguments(&events), r#"{"ns": null}"#);
        let events = run(
            &[
                "f<arg_key>ns</arg_key><arg_value>nu",
                "mber one</arg_value>",
            ],
            false,
        );
        // The held `nu` and the piece that ruled null out go out together.
        assert_eq!(fragments(&events), [r#"{"ns": ""#, "number one", "\"", "}"]);
        let events = run(&["f<arg_key>ns</arg_key><arg_value></arg_value>"], false);
        assert_eq!(arguments(&events), r#"{"ns": ""}"#);
    }

    #[test]
    fn an_empty_declared_string_is_an_empty_string() {
        let events = run(&["f<arg_key>s</arg_key><arg_value></arg_value>"], false);
        assert_eq!(arguments(&events), r#"{"s": ""}"#);
    }

    #[test]
    fn a_cut_stream_ends_a_started_call_and_closes_nothing() {
        let events = run(&["f<arg_key>s</arg_key><arg_value>Pa"], true);
        assert_eq!(starts(&events), 1);
        assert_eq!(fragments(&events), [r#"{"s": ""#, "Pa"]);
        assert_eq!(ends(&events), [""]);
        // The arguments are no whole value: one `Malformed` event says so before the end, of no
        // bytes since nothing was held at the cut.
        assert_eq!(
            malformed(&events),
            [("", MalformedReason::UnterminatedRegion)]
        );
        assert!(matches!(
            &events[events.len() - 2..],
            [Event::Malformed { .. }, Event::ToolCallEnd { .. }]
        ));
        assert_eq!(bytes(&events), "f<arg_key>s</arg_key><arg_value>Pa");
        // A value held for its close is the call's own fragment, its key and its bytes as
        // written; nothing of the block is refused, and the one event has no bytes.
        let events = run(&["f<arg_key>n</arg_key><arg_value>12"], true);
        assert_eq!(fragments(&events), [r#"{"n": 12"#]);
        assert_eq!(
            malformed(&events),
            [("", MalformedReason::UnterminatedRegion)]
        );
        assert!(refused(&events).is_empty(), "{events:?}");
        assert_eq!(ends(&events), [""]);
        assert_eq!(bytes(&events), "f<arg_key>n</arg_key><arg_value>12");
        // A block with no name at all, cut: the tag before any name and the text after it are
        // refused as they arrive, nothing is held at the cut, and no call started.
        let events = run(&["<arg_key>a"], true);
        assert_eq!(starts(&events), 0);
        assert!(ends(&events).is_empty());
        assert_eq!(
            malformed(&events),
            [
                ("", MalformedReason::TagOutOfPlace),
                ("", MalformedReason::TextBetweenTags)
            ]
        );
        assert_eq!(refused(&events), ["<arg_key>", "a"]);
    }

    /// A call the end of the stream cut inside a value held for its close, inside a streamed
    /// string, after a key's tags, inside a key tag or between pairs: the member leaves as the
    /// call's own fragment, its key and its bytes as written (an object, an integer, a string
    /// that may still be null, an undeclared key's text, the start of a tag held inside the
    /// value included), a string whose key came opens, a key whose value tag never came opens
    /// its member, a key tag cut short and the template's whitespace leave as wrapping, nothing
    /// is refused and nothing reaches a chat client as content, and the one `Malformed` event of
    /// no bytes still says that the arguments are no whole value before the call's end; whole
    /// and one character at a time.
    #[test]
    fn a_value_the_stream_end_cuts_leaves_as_the_calls_own_bytes_and_nothing_is_lost() {
        let cases: [(&str, &str, &[&str]); 21] = [
            // A declared string: streamed as it came, a held start of a tag its text.
            ("f<arg_key>s</arg_key><arg_value>Pa", r#"{"s": "Pa"#, &[]),
            ("f<arg_key>s</arg_key><arg_value>Pa<", r#"{"s": "Pa<"#, &[]),
            (
                "f<arg_key>s</arg_key><arg_value>Pa</arg_v",
                r#"{"s": "Pa</arg_v"#,
                &[],
            ),
            // The key of a string came and no byte of it: the string opens.
            ("f<arg_key>s</arg_key><arg_value>", r#"{"s": ""#, &[]),
            // A value held for its close: as written where that is a JSON prefix, a start of a
            // tag held behind it its text where the two are still one and leaving after the
            // call's end where the text alone is one; a word that is no literal is the opening
            // of the string it would be written as, a held tag start inside it.
            ("f<arg_key>n</arg_key><arg_value>12", r#"{"n": 12"#, &[]),
            (
                "f<arg_key>n</arg_key><arg_value>12</arg_v",
                r#"{"n": 12"#,
                &["</arg_v"],
            ),
            (
                "f<arg_key>x</arg_key><arg_value>[\"a <",
                r#"{"x": ["a <"#,
                &[],
            ),
            (
                "f<arg_key>o</arg_key><arg_value>{\"q\": \"a <",
                r#"{"o": {"q": "a <"#,
                &[],
            ),
            ("f<arg_key>x</arg_key><arg_value>hel", r#"{"x": "hel"#, &[]),
            (
                "f<arg_key>x</arg_key><arg_value>hel<",
                r#"{"x": "hel<"#,
                &[],
            ),
            (
                "f<arg_key>x</arg_key><arg_value>hel</arg_v",
                r#"{"x": "hel</arg_v"#,
                &[],
            ),
            // A complete Python literal reads as the close reads it; the tag start behind it
            // is wrapping, since keeping it would change the value's type.
            (
                "f<arg_key>x</arg_key><arg_value>True</arg_v",
                r#"{"x": true"#,
                &["</arg_v"],
            ),
            ("f<arg_key>n</arg_key><arg_value>", r#"{"n": "#, &[]),
            (
                "f<arg_key>o</arg_key><arg_value>{\"size\": \"large\", \"temp",
                r#"{"o": {"size": "large", "temp"#,
                &[],
            ),
            ("f<arg_key>ns</arg_key><arg_value>nu", r#"{"ns": nu"#, &[]),
            ("f<arg_key>x</arg_key><arg_value>tr", r#"{"x": tr"#, &[]),
            // The key's two tags came and the value tag did not: the member opens; a start of
            // the value tag leaves after the call's end.
            ("f<arg_key>n</arg_key>", r#"{"n": "#, &[]),
            ("f<arg_key>n</arg_key>\n<arg_v", r#"{"n": "#, &["<arg_v"]),
            // Inside a key tag, and between pairs with a start of the next key tag: wrapping.
            ("f<arg_key>n", "", &["<arg_key>n"]),
            (
                "f<arg_key>s</arg_key><arg_value>Paris</arg_value>\n<arg_k",
                r#"{"s": "Paris""#,
                &["\n<arg_k"],
            ),
            (
                "f<arg_key>s</arg_key><arg_value>Paris</arg_value>",
                r#"{"s": "Paris""#,
                &[],
            ),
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
                assert!(refused(&events).is_empty(), "{call:?} {how}: {events:?}");
                assert_eq!(
                    malformed(&events),
                    [("", MalformedReason::UnterminatedRegion)],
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
    }

    /// The call's closing marker inside a streamed string: the model ended the call, so the
    /// value's bytes are the value whole. The string is closed, what was held (`<` could begin
    /// `<arg_key>`, but no tag followed) is its text, and one `Malformed { OpenAtTheMarker }` event
    /// of no bytes stands before the closing quote; the object closes, the marker's bytes are the
    /// call's end, and the arguments read as JSON.
    #[test]
    fn the_calls_end_inside_a_streamed_string_closes_it_there_and_says_so() {
        let events = run(&["f<arg_key>s</arg_key><arg_value>a <"], false);
        assert_eq!(fragments(&events), [r#"{"s": ""#, "a ", "<", "\"", "}"]);
        assert_eq!(arguments(&events), r#"{"s": "a <"}"#);
        assert_eq!(malformed(&events), [("", MalformedReason::OpenAtTheMarker)]);
        assert!(refused(&events).is_empty());
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the one word");
        assert!(
            matches!(&events[at + 1], Event::ToolCallArguments { json, .. } if json == "\""),
            "{events:?}"
        );
        assert_eq!(ends(&events), [CLOSE]);
        assert_eq!(
            bytes(&events),
            format!("f<arg_key>s</arg_key><arg_value>a <{CLOSE}")
        );
        // Nothing held: the value is the text as it came.
        let events = run(&["f<arg_key>s</arg_key><arg_value>Par"], false);
        assert_eq!(arguments(&events), r#"{"s": "Par"}"#);
        assert_eq!(malformed(&events), [("", MalformedReason::OpenAtTheMarker)]);
        assert_eq!(ends(&events), [CLOSE]);
        assert_eq!(
            bytes(&events),
            format!("f<arg_key>s</arg_key><arg_value>Par{CLOSE}")
        );
        // A string its tag closed is whole: no word, however the block ended.
        let events = run(
            &["f<arg_key>s</arg_key><arg_value>Paris</arg_value>"],
            false,
        );
        assert_eq!(arguments(&events), r#"{"s": "Paris"}"#);
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn text_between_tags_is_refused_with_its_whitespace_dropped() {
        let events = run(
            &["f\n<arg_key>n</arg_key>\n junk \n<arg_value>1</arg_value>\n"],
            false,
        );
        // The pair the syntax read stands; the call refused the word, so it gets no close.
        assert_eq!(arguments(&events), r#"{"n": 1"#);
        assert!(malformed(&events)
            .iter()
            .any(|(text, why)| text.is_empty() && *why == MalformedReason::TextBetweenTags));
        assert_eq!(refused(&events), ["junk"]);
        // The whitespace before the text is the template's; the key's tags carried before it go
        // out with it, since nothing before the text can take them.
        assert!(events.iter().any(|e| matches!(
            e,
            Event::Dropped { text, why: DropReason::Wrapper } if text.text.ends_with("\n ")
        )));
    }

    #[test]
    fn keys_and_values_are_escaped() {
        let events = run(
            &["f<arg_key>q\"k</arg_key><arg_value>say \"hi\" \\ then\nnew</arg_value>"],
            false,
        );
        assert_eq!(arguments(&events), r#"{"q\"k": "say \"hi\" \\ then\nnew"}"#);
        let read: serde_json::Value = serde_json::from_str(&arguments(&events)).expect("json");
        assert_eq!(read["q\"k"], "say \"hi\" \\ then\nnew");
    }

    /// Every malformed shape of the module, whole and at every two-way cut: no event the
    /// assembler pushes carries bytes a client reads as content, the bytes are refused behind an
    /// event of no bytes, and a cut changes nothing but where a run of text splits.
    #[test]
    fn what_the_syntax_cannot_read_is_refused_never_carried_by_the_event() {
        for (output, cut) in [
            // The shapes of a live cell's botched blocks: a name with a space, a key tag that
            // never opened, a key a value close cut short, a value close written twice, a call
            // written as Python with tags inside, an empty key; and the cut ones (a value held
            // for its close that the stream's end cuts is the call's own, not a refusal: see the
            // cut tests).
            (
                "probability_dice roll<arg_key>n</arg_key><arg_value>2</arg_value>",
                false,
            ),
            ("f</arg_key><arg_value>1975</arg_value>", false),
            ("f<arg_key>format=2D</arg_value>", false),
            (
                "f<arg_key>s</arg_key><arg_value>x</arg_value></arg_value>",
                false,
            ),
            ("f(base</arg_key>3,exponent</arg_key>5)", false),
            ("f<arg_key></arg_key><arg_value>x</arg_value>", false),
            ("f<arg_key></arg_key><arg_value>x", true),
            ("<arg_key>a", true),
        ] {
            let end = if cut { "" } else { CLOSE };
            let whole = run(&[output], cut);
            assert_eq!(bytes(&whole), format!("{output}{end}"), "{output:?}");
            assert!(!malformed(&whole).is_empty(), "{output:?}");
            assert!(
                malformed(&whole).iter().all(|(text, _)| text.is_empty()),
                "{output:?}: {whole:?}"
            );
            assert!(!refused(&whole).is_empty(), "{output:?}");
            let said = (
                arguments(&whole),
                reasons(&whole),
                refused(&whole).concat(),
                ends(&whole).len(),
            );
            for at in 1..output.len() {
                let events = run(&[&output[..at], &output[at..]], cut);
                assert_eq!(
                    bytes(&events),
                    format!("{output}{end}"),
                    "{output:?} cut at {at}"
                );
                assert_eq!(
                    (
                        arguments(&events),
                        reasons(&events),
                        refused(&events).concat(),
                        ends(&events).len()
                    ),
                    said,
                    "{output:?} cut at {at}"
                );
            }
        }
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let output = concat!(
            "f\n<arg_key>s</arg_key>\n<arg_value>Paris</arg_value>",
            "<arg_key>n</arg_key><arg_value>3</arg_value>\n"
        );
        let whole = run(&[output], false);
        let said = (
            arguments(&whole),
            malformed(&whole).len(),
            ends(&whole).len(),
        );
        for cut in 1..output.len() {
            let events = run(&[&output[..cut], &output[cut..]], false);
            assert_eq!(bytes(&events), format!("{output}{CLOSE}"), "cut at {cut}");
            assert_eq!(
                (
                    arguments(&events),
                    malformed(&events).len(),
                    ends(&events).len()
                ),
                said,
                "cut at {cut}"
            );
        }
    }

    /// A refused run inside a call that read a pair before it and one after it, in four
    /// spellings of the tags: the pairs stand as the call's fragments, and nothing is made up for
    /// the call's close, so the arguments are a strict JSON prefix and no whole value (what the
    /// fragments promise until a call's own end says it is whole: a client that reads them as
    /// JSON is told the call failed, where it read a closed object with the word missing before);
    /// the word is counted and never content; whole and at every cut. A call the syntax read
    /// whole still closes its object.
    #[test]
    fn a_call_the_syntax_refused_bytes_inside_keeps_its_pairs_and_gets_no_close() {
        for tags in [Tags::PLAIN, Tags::K2_HORIZON, Tags::HY4, Tags::LONGCAT] {
            let call = format!(
                "f{key}s{key_close}{value}Paris{value_close}junk{key}n{key_close}{value}3{value_close}",
                key = tags.key_open,
                key_close = tags.key_close,
                value = tags.value_open,
                value_close = tags.value_close
            );
            let all = format!("{call}{CLOSE}");
            let mut cuts: Vec<Vec<&str>> = vec![vec![call.as_str()]];
            cuts.extend(
                (1..call.len())
                    .filter(|&cut| call.is_char_boundary(cut))
                    .map(|cut| vec![&call[..cut], &call[cut..]]),
            );
            for pieces in cuts {
                let events = run_with(tags, &pieces, false);
                nothing_empty(&events);
                let written = arguments(&events);
                assert_eq!(written, r#"{"s": "Paris", "n": 3"#, "{tags:?} {pieces:?}");
                assert!(
                    Prefix::default().feed(&written).is_none(),
                    "{tags:?} {pieces:?}: {written:?} is no prefix the crate's JSON judge takes"
                );
                assert!(
                    serde_json::from_str::<serde_json::Value>(&written).is_err(),
                    "{tags:?} {pieces:?}: {written:?} reads as a whole value"
                );
                // A cut inside the word splits its report in two; every report is of no bytes.
                let reported = malformed(&events);
                assert!(
                    !reported.is_empty()
                        && reported.iter().all(|(text, why)| {
                            text.is_empty() && *why == MalformedReason::TextBetweenTags
                        }),
                    "{tags:?} {pieces:?}: {reported:?}"
                );
                assert_eq!(refused(&events).concat(), "junk", "{tags:?} {pieces:?}");
                assert_eq!(ends(&events), [CLOSE], "{tags:?} {pieces:?}");
                assert_eq!(bytes(&events), all, "{tags:?} {pieces:?}");
            }
            let clean = call.replace("junk", "");
            let events = run_with(tags, &[&clean], false);
            assert_eq!(arguments(&events), r#"{"s": "Paris", "n": 3}"#, "{tags:?}");
            assert!(malformed(&events).is_empty(), "{tags:?}");
        }
    }

    /// A call whose every pair the syntax refused (the values written without their tag, as a
    /// model once wrote both of a call's parameters) is no whole call: no fragment and no close,
    /// where `{}` closed before. The stop makes nothing up for such a call either, nor for a value
    /// it found held for its close, so it announces no close; a call read whole announces its
    /// close as before.
    #[test]
    fn a_call_whose_every_pair_the_syntax_refused_gets_no_close_at_the_marker_or_the_stop() {
        let events = run(
            &["f<arg_key>a</arg_key>17</arg_value><arg_key>b</arg_key>25</arg_value>"],
            false,
        );
        nothing_empty(&events);
        assert_eq!(starts(&events), 1);
        assert_eq!(arguments(&events), "");
        assert!(reasons(&events).contains(&MalformedReason::TextBetweenTags));
        let refused = refused(&events).concat();
        assert!(
            refused.contains("17") && refused.contains("25"),
            "{refused:?}"
        );
        assert_eq!(ends(&events), [CLOSE]);
        for output in [
            "f<arg_key>n</arg_key><arg_value>12",
            "f<arg_key>s</arg_key><arg_value>Paris</arg_value>junk",
            "f<arg_key>a</arg_key>17</arg_value>",
        ] {
            let events = stopped(&[output]);
            nothing_empty(&events);
            assert!(
                !malformed(&events)
                    .iter()
                    .any(|(_, why)| *why == MalformedReason::OpenAtTheStop),
                "{output:?}: {events:?}"
            );
            assert!(
                serde_json::from_str::<serde_json::Value>(&arguments(&events)).is_err(),
                "{output:?}: {:?} reads as a whole value",
                arguments(&events)
            );
            assert_eq!(bytes(&events), output, "{output:?}");
        }
        let whole = stopped(&["f<arg_key>n</arg_key><arg_value>12</arg_value>"]);
        assert_eq!(arguments(&whole), r#"{"n": 12}"#);
        assert_eq!(malformed(&whole), [("", MalformedReason::OpenAtTheStop)]);
    }

    /// A stray closing tag between pairs (`</arg_value>` written twice after the last value, a
    /// recorded shape) is refused and counted but costs the call nothing: it carries no member
    /// the client could lose, so the call closes whole. A tag the block's end cut short between
    /// pairs is a member the model had begun: refused as cut short, the call gets no close, and
    /// the stop announces none for it.
    #[test]
    fn a_stray_close_between_pairs_costs_the_call_nothing_and_a_cut_tag_its_close() {
        for stray in ["</arg_value>", "</arg_key>"] {
            let call = format!("f<arg_key>n</arg_key><arg_value>1</arg_value>\n{stray}\n");
            let events = run(&[&call], false);
            nothing_empty(&events);
            assert_eq!(arguments(&events), r#"{"n": 1}"#, "{stray}");
            assert_eq!(
                malformed(&events),
                [("", MalformedReason::TagOutOfPlace)],
                "{stray}"
            );
            assert_eq!(refused(&events), [stray], "{stray}");
            assert_eq!(dropped(&events), ["\n"], "{stray}");
            assert_eq!(ends(&events), [CLOSE], "{stray}");
            assert_eq!(bytes(&events), format!("{call}{CLOSE}"), "{stray}");
        }
        let call = "f<arg_key>n</arg_key><arg_value>1</arg_value>\n<arg_k";
        let events = run(&[call], false);
        nothing_empty(&events);
        assert_eq!(arguments(&events), r#"{"n": 1"#);
        assert_eq!(malformed(&events), [("", MalformedReason::TagCutShort)]);
        assert_eq!(refused(&events), ["<arg_k"]);
        assert_eq!(dropped(&events), ["\n"]);
        assert_eq!(ends(&events), [CLOSE]);
        assert_eq!(bytes(&events), format!("{call}{CLOSE}"));
        let events = stopped(&[call]);
        nothing_empty(&events);
        assert_eq!(arguments(&events), r#"{"n": 1"#);
        assert_eq!(malformed(&events), [("", MalformedReason::TagCutShort)]);
        assert_eq!(bytes(&events), call);
        // A stray closing tag between pairs followed by the model's stop still closes whole, with
        // `OpenAtTheStop` after the stray close.
        for stray in ["</arg_value>", "</arg_key>"] {
            let call = format!("f<arg_key>n</arg_key><arg_value>1</arg_value>\n{stray}\n");
            let events = stopped(&[&call]);
            assert_eq!(arguments(&events), r#"{"n": 1}"#, "{stray}");
            assert_eq!(
                malformed(&events),
                [
                    ("", MalformedReason::TagOutOfPlace),
                    ("", MalformedReason::OpenAtTheStop),
                ],
                "{stray}"
            );
            assert_eq!(refused(&events), [stray], "{stray}");
            assert_eq!(bytes(&events), call, "{stray}");
        }
    }

    /// A doubled `</arg_key>` right after a key's close (`<arg_key>k</arg_key></arg_key>
    /// <arg_value>v</arg_value>`) carries no member the client could lose: refused and counted
    /// like a stray close between pairs, at no cost to the call, so the pair is read and the call
    /// closes whole (at its closing marker and at the model's stop, across tag spellings, with or
    /// without whitespace around the stray close, whole, character by character and at every
    /// two-way cut). If `<arg_value>` never follows after the doubled close, abandoning the key
    /// still costs the call its close, and trailing whitespace carried since the stray close
    /// leaves as wrapping rather than a refused cut tag.
    #[test]
    fn a_doubled_key_close_before_the_value_costs_nothing_and_an_abandoned_key_still_costs_the_close(
    ) {
        for tags in [
            Tags::PLAIN,
            Tags::K2_HORIZON,
            Tags::HY4,
            Tags::HY_V3,
            Tags::LONGCAT,
        ] {
            let call = format!(
                "f{end}{k}s{kc}{v}Paris{vc}{k}n{kc}\n{kc}\n{v}3{vc}",
                end = tags.name_end,
                k = tags.key_open,
                kc = tags.key_close,
                v = tags.value_open,
                vc = tags.value_close,
            );
            let all = format!("{call}{CLOSE}");
            let mut cuts: Vec<Vec<&str>> = vec![vec![call.as_str()]];
            cuts.push(
                call.char_indices()
                    .map(|(at, c)| &call[at..at + c.len_utf8()])
                    .collect(),
            );
            cuts.extend(
                (1..call.len())
                    .filter(|&cut| call.is_char_boundary(cut))
                    .map(|cut| vec![&call[..cut], &call[cut..]]),
            );
            for pieces in cuts {
                let events = run_with(tags, &pieces, false);
                nothing_empty(&events);
                assert_eq!(
                    arguments(&events),
                    r#"{"s": "Paris", "n": 3}"#,
                    "{tags:?} {pieces:?}"
                );
                assert_eq!(
                    malformed(&events),
                    [("", MalformedReason::TagOutOfPlace)],
                    "{tags:?} {pieces:?}"
                );
                assert_eq!(refused(&events), [tags.key_close], "{tags:?} {pieces:?}");
                assert_eq!(ends(&events), [CLOSE], "{tags:?} {pieces:?}");
                assert_eq!(bytes(&events), all, "{tags:?} {pieces:?}");
            }
            // Stopped cleanly after the pair's value close: still closes whole with `OpenAtTheStop`.
            let mut assembler = Assembler::new(0, "call_0", tags);
            let mut out = Events::new();
            assembler.feed(&call, &declared(), &mut out);
            assembler.stop(false, &mut out);
            let events = out.drain();
            assert_eq!(arguments(&events), r#"{"s": "Paris", "n": 3}"#, "{tags:?}");
            assert_eq!(
                malformed(&events),
                [
                    ("", MalformedReason::TagOutOfPlace),
                    ("", MalformedReason::OpenAtTheStop),
                ],
                "{tags:?}"
            );
            assert_eq!(refused(&events), [tags.key_close], "{tags:?}");
            assert_eq!(bytes(&events), call, "{tags:?}");
        }

        // Direct doubled close without whitespace, and repeated stray closes before `<arg_value>`:
        // each stray close is refused at no cost to the call.
        for (call, count) in [
            (
                "f<arg_key>s</arg_key></arg_key><arg_value>Paris</arg_value>",
                1,
            ),
            (
                "f<arg_key>s</arg_key></arg_key> \n </arg_key> \n <arg_value>Paris</arg_value>",
                2,
            ),
        ] {
            let events = run(&[call], false);
            nothing_empty(&events);
            assert_eq!(arguments(&events), r#"{"s": "Paris"}"#, "{call:?}");
            assert_eq!(
                malformed(&events),
                vec![("", MalformedReason::TagOutOfPlace); count],
                "{call:?}"
            );
            assert_eq!(refused(&events), vec!["</arg_key>"; count], "{call:?}");
            assert_eq!(bytes(&events), format!("{call}{CLOSE}"), "{call:?}");
        }

        // If no `<arg_value>` follows after the doubled `</arg_key>` (end of call, another key,
        // a stray value close, or a cut tag), the abandoned key's own tags are refused as
        // `TagCutShort` before the stray `</arg_key>` (`TagOutOfPlace`) in wire order, and the
        // call's close is withheld.
        for (call, expected_args, expected_reasons, expected_refused) in [
            (
                "f\n<arg_key>n</arg_key></arg_key>",
                "",
                vec![MalformedReason::TagCutShort, MalformedReason::TagOutOfPlace],
                vec!["<arg_key>n</arg_key>", "</arg_key>"],
            ),
            (
                "f<arg_key>s</arg_key><arg_value>Paris</arg_value><arg_key>n</arg_key></arg_key>",
                r#"{"s": "Paris""#,
                vec![MalformedReason::TagCutShort, MalformedReason::TagOutOfPlace],
                vec!["<arg_key>n</arg_key>", "</arg_key>"],
            ),
            (
                "f<arg_key>s</arg_key><arg_value>Paris</arg_value><arg_key>n</arg_key></arg_key>\n",
                r#"{"s": "Paris""#,
                vec![MalformedReason::TagCutShort, MalformedReason::TagOutOfPlace],
                vec!["<arg_key>n</arg_key>", "</arg_key>"],
            ),
            (
                "f<arg_key>s</arg_key><arg_value>Paris</arg_value><arg_key>n</arg_key></arg_key>\n<arg_v",
                r#"{"s": "Paris""#,
                vec![
                    MalformedReason::TagCutShort,
                    MalformedReason::TagOutOfPlace,
                    MalformedReason::TagCutShort,
                ],
                vec!["<arg_key>n</arg_key>", "</arg_key>", "<arg_v"],
            ),
            (
                "f<arg_key>n</arg_key></arg_key>\n<arg_key>s</arg_key><arg_value>Paris</arg_value>",
                r#"{"s": "Paris""#,
                vec![MalformedReason::TagCutShort, MalformedReason::TagOutOfPlace],
                vec!["<arg_key>n</arg_key>", "</arg_key>"],
            ),
            (
                "f<arg_key>s</arg_key><arg_value>Paris</arg_value><arg_key>n</arg_key></arg_key></arg_value>",
                r#"{"s": "Paris""#,
                vec![MalformedReason::TagCutShort, MalformedReason::TagOutOfPlace],
                vec!["<arg_key>n</arg_key>", "</arg_key>", "</arg_value>"],
            ),
        ] {
            for cut_at in (0..call.len()).filter(|&at| call.is_char_boundary(at)) {
                let pieces: Vec<&str> = if cut_at == 0 {
                    vec![call]
                } else {
                    vec![&call[..cut_at], &call[cut_at..]]
                };
                let events = run(&pieces, false);
                nothing_empty(&events);
                assert_eq!(arguments(&events), expected_args, "{call:?} cut {cut_at}");
                assert!(
                    serde_json::from_str::<serde_json::Value>(&arguments(&events)).is_err(),
                    "{call:?} cut {cut_at}: {:?} reads as whole JSON",
                    arguments(&events)
                );
                assert_eq!(reasons(&events), expected_reasons, "{call:?} cut {cut_at}");
                assert_eq!(refused(&events), expected_refused, "{call:?} cut {cut_at}");
                assert_eq!(bytes(&events), format!("{call}{CLOSE}"), "{call:?}");
            }
            // Stopped at end of output: no `OpenAtTheStop`, no closing brace.
            let events = stopped(&[call]);
            nothing_empty(&events);
            assert_eq!(arguments(&events), expected_args, "stopped {call:?}");
            assert!(
                !reasons(&events).contains(&MalformedReason::OpenAtTheStop),
                "stopped {call:?}: {events:?}"
            );
            assert_eq!(bytes(&events), call, "stopped {call:?}");
        }

        // Leading template whitespace before an abandoned key leaves as `Wrapper` before the key's
        // `TagCutShort` refusal, rather than inflating `malformed_bytes`.
        let leading_ws_events = run(&["f\n<arg_key>n</arg_key></arg_key>"], false);
        let ws_pos = leading_ws_events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    Event::Dropped {
                        text,
                        why: DropReason::Wrapper
                    } if text.text == "\n"
                )
            })
            .expect("leading newline dropped as Wrapper");
        let cut_pos = leading_ws_events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    Event::Malformed {
                        why: MalformedReason::TagCutShort,
                        ..
                    }
                )
            })
            .expect("abandoned key refused as TagCutShort");
        let stray_pos = leading_ws_events
            .iter()
            .position(|event| {
                matches!(
                    event,
                    Event::Malformed {
                        why: MalformedReason::TagOutOfPlace,
                        ..
                    }
                )
            })
            .expect("stray key close refused as TagOutOfPlace");
        assert!(
            ws_pos < cut_pos && cut_pos < stray_pos,
            "{leading_ws_events:?}"
        );

        // Non-whitespace text between `</arg_key>` and a later `</arg_key>` invalidates duplicate-
        // close eligibility so a value after that second `</arg_key>` is not attached to the
        // earlier key (neither in Chat fragments nor in the Messages adapter's folded `input`).
        for tags in [
            Tags::PLAIN,
            Tags::K2_HORIZON,
            Tags::HY4,
            Tags::HY_V3,
            Tags::LONGCAT,
        ] {
            for template in [
                "f{end}{k}s{kc}country{kc}{v}Paris{vc}",
                "f{end}{k}s{kc}{kc}country{kc}{v}Paris{vc}",
            ] {
                let call = template
                    .replace("{end}", tags.name_end)
                    .replace("{k}", tags.key_open)
                    .replace("{kc}", tags.key_close)
                    .replace("{v}", tags.value_open)
                    .replace("{vc}", tags.value_close);
                let chars: Vec<&str> = call
                    .char_indices()
                    .map(|(at, c)| &call[at..at + c.len_utf8()])
                    .collect();
                for pieces in [vec![call.as_str()], chars] {
                    let events = run_with(tags, &pieces, false);
                    nothing_empty(&events);
                    assert_eq!(arguments(&events), "", "{tags:?} {call:?}");
                    let folded = messages::output(events.iter());
                    let blocks = serde_json::to_value(&folded.content).expect("blocks");
                    let inputs: Vec<&serde_json::Value> = blocks
                        .as_array()
                        .expect("array")
                        .iter()
                        .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_use"))
                        .map(|b| &b["input"])
                        .collect();
                    assert_eq!(inputs, vec![&value!({})], "{tags:?} {call:?}");
                    assert_eq!(
                        bytes(&events),
                        format!("{call}{CLOSE}"),
                        "{tags:?} {call:?}"
                    );
                }
            }
        }

        // Stream cut (`finish`) right after a doubled `</arg_key>` keeps `<arg_key>n</arg_key>`
        // as the source of the open member prefix, emits `TagOutOfPlace` then `UnterminatedRegion`
        // in wire order, drops any trailing whitespace/partial tag as wrapping, and conserves bytes.
        for (call, expected_dropped) in [
            ("f<arg_key>n</arg_key></arg_key>", vec![]),
            (
                "f<arg_key>n</arg_key></arg_key>\n<arg_v",
                vec!["\n", "<arg_v"],
            ),
        ] {
            let events = run(&[call], true);
            assert_eq!(arguments(&events), r#"{"n": "#, "{call:?}");
            assert_eq!(
                malformed(&events),
                [
                    ("", MalformedReason::TagOutOfPlace),
                    ("", MalformedReason::UnterminatedRegion),
                ],
                "{call:?}"
            );
            assert_eq!(refused(&events), ["</arg_key>"], "{call:?}");
            assert_eq!(dropped(&events), expected_dropped, "{call:?}");
            assert_eq!(ends(&events), [""], "{call:?}");
            assert_eq!(bytes(&events), call, "{call:?}");
        }

        // Text between `</arg_key>` and the call's close followed by whitespace drops the trailing
        // whitespace as wrapping rather than refusing it as a cut tag.
        let call = "f<arg_key>n</arg_key>junk   ";
        let events = run(&[call], false);
        nothing_empty(&events);
        assert_eq!(arguments(&events), "");
        assert_eq!(reasons(&events), [MalformedReason::TextBetweenTags]);
        assert_eq!(refused(&events), ["junk"]);
        assert_eq!(dropped(&events), ["<arg_key>n</arg_key>", "   "]);
        assert_eq!(bytes(&events), format!("{call}{CLOSE}"));
    }
}
