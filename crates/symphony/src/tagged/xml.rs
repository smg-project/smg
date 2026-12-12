//! An XML tree of arguments: the events of one `<invoke name="NAME">` block whose arguments are
//! elements, from its bytes.
//!
//! MiniMax M3 writes a call as
//!
//! ```text
//! <invoke name="change_drink">
//! <drink_id>latte</drink_id>
//! <new_preferences><size>large</size><temperature>hot</temperature></new_preferences>
//! <recipients><item>admin@example.com</item><item>support@example.com</item></recipients>
//! </invoke>
//! ```
//!
//! with its separator token `]<]minimax[>[` before every tag and no newline anywhere (the lines
//! above are for reading). The engine's table owns the invoke markers and the separator
//! ([`formats::minimax_m3`]): it enters this assembler at `<invoke name="`, hands it every
//! separator through [`Assembler::ignored`], and leaves at `</invoke>`, which it hands over as the
//! call's end. Between those the assembler reads the name and the elements itself.
//!
//! Notes on what this module decides, and on what it leaves open: `docs/assemblers.md`.
//!
//! [`formats::minimax_m3`]: crate::formats::minimax_m3()

use std::{borrow::Cow, hash::Hasher};

use rustc_hash::{FxHashSet, FxHasher};

use crate::{
    event::{runs, CallEnd, DropReason, Event, Events, MalformedReason, Text},
    json::{PartialJson, PartialJsonError},
    tagged::{
        assembler::{escaped, push_escaped, push_quoted},
        end_cut_call,
        value::{json, Kind, ITEM, NULL_WORDS},
    },
    Declared,
};

#[cfg(test)]
thread_local! {
    /// The bytes [`substance`] was asked about: what an element's first text costs, for a test
    /// to count.
    pub(crate) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// The bytes of held text [`Assembler::holds_text_alone`] looked at for a `<`: what that
    /// question costs, for a test to count.
    pub(crate) static HELD_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether `text` holds anything but whitespace: what an element's first text is asked, piece by
/// piece. A test counts the bytes asked.
fn substance(text: &str) -> bool {
    #[cfg(test)]
    ASKED.with(|asked| asked.set(asked.get() + text.len()));
    !text.trim().is_empty()
}

/// The nesting the arguments may reach, the arguments object counted: the prefix parser's bound
/// ([`PartialJson::DEFAULT_MAX_DEPTH`]), which the JSON syntax's judge applies, so that the
/// fragments of a call stay a prefix that parser takes, whichever syntax wrote them. An element
/// becomes a container at its first child's tag; the tag that would make the element past the
/// bound a container is refused with the rest of the call ([`Assembler::open_tag`]), and so is
/// a leaf whose own JSON (a list or an object the text spells) would nest past it, or an empty
/// element the tool declares a container at the bound ([`Assembler::close_element`]).
const DEEPEST: usize = PartialJson::DEFAULT_MAX_DEPTH;

/// The keys an object holds that a list is walked for before a set holds them all
/// (`Assembler::wrote_key`).
const LISTED: usize = 64;

/// The keys of the call's open objects the call holds in place, before a list holds the rest:
/// most calls hold a few at a time, so most allocate nothing to keep them.
const NEAR: usize = 4;

/// The keys of the members written to the call's open objects, a stack in the order written:
/// the first [`NEAR`] in place, the rest in a list. A key is the element's own name, moved here
/// at its close, so keeping it copies nothing.
#[derive(Clone, Debug, Default)]
struct Keys {
    near: [String; NEAR],
    far: Vec<String>,
    len: usize,
}

impl Keys {
    fn len(&self) -> usize {
        self.len
    }

    fn push(&mut self, key: String) {
        match self.near.get_mut(self.len) {
            Some(slot) => *slot = key,
            None => self.far.push(key),
        }
        self.len += 1;
    }

    /// Drops the keys from `len` on.
    fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        self.far.truncate(len.saturating_sub(NEAR));
        for slot in self.near.iter_mut().take(self.len).skip(len) {
            *slot = String::new();
        }
        self.len = len;
    }

    /// Whether `key` is among the keys from `from` on.
    fn holds_from(&self, from: usize, key: &str) -> bool {
        let near = self.near.get(from..self.len.min(NEAR)).unwrap_or_default();
        let far = self
            .far
            .get(from.saturating_sub(NEAR)..)
            .unwrap_or_default();
        near.iter().chain(far).any(|written| written == key)
    }

    /// Takes the keys from `from` on.
    fn take_from(&mut self, from: usize) -> Vec<String> {
        let mut taken: Vec<String> = self
            .near
            .iter_mut()
            .take(self.len)
            .skip(from)
            .map(std::mem::take)
            .collect();
        taken.extend(self.far.drain(from.saturating_sub(NEAR)..));
        self.len = from.min(self.len);
        taken
    }
}

/// Two bits of `key`'s hash: an object holds the bits of its keys (`seen`), so a key whose bits
/// are not all there is none of them, decided without walking the keys.
#[inline]
fn key_bits(key: &str) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(key.as_bytes());
    let hash = hasher.finish();
    (1 << (hash >> 58)) | (1 << ((hash >> 52) & 63))
}

/// The invoke's closing tag: the one terminal a started call's end carries. The next invoke's
/// opening and the block's close end a call too, but they belong to the region, and the engine
/// drops them.
pub const INVOKE_CLOSE: &str = "</invoke>";

/// The events of one invoke, from the bytes after `<invoke name="`.
#[derive(Clone, Debug)]
pub struct Assembler {
    index: u32,
    id: String,
    /// Bytes no event has accounted for yet, in order; the next event takes them as its source.
    carried: String,
    /// The name while it is read, then the open leaf's text.
    value: String,
    /// Where the bytes after the name's quote start in `carried`, while the invoke tag is read.
    name_end: usize,
    stage: Stage,
    /// The function's name once `ToolCallStart` was pushed.
    function: Option<String>,
    /// The elements open below the arguments object, outermost first.
    open: Vec<Element>,
    /// Members written to the arguments object so far.
    written: u32,
    /// The keys of the members written to the arguments object and to every object open below
    /// it, outermost first, each object's run from its element's `keys_from`, the arguments
    /// object's from the start: a key written again is known at its tag ([`Self::open_tag`]).
    /// One stack for the call, its runs dropped as their objects close.
    keys: Keys,
    /// The bits of the arguments object's keys ([`key_bits`]); an open object's are its
    /// element's.
    seen: u64,
    /// The keys of an object open at a depth (the arguments object's is 0) once they are more
    /// than [`LISTED`], in a set that finds each in one step, as the shaped syntax finds a
    /// parameter written before (`shape::params`); its run in `keys` is moved there.
    many: Vec<(usize, FxHashSet<String>)>,
    /// The place in `open` of an element whose key its object already holds: the first value
    /// stands, and nothing of this element is written ([`Self::skip_repeated`]).
    skipped: Option<usize>,
    /// A tag being read: the bytes after its `<`, while they still spell a tag.
    tag: Option<String>,
    /// Opening tags the open leaf took as its text right after the template's separator, and
    /// any it took inside one of those, each until a closing tag pairs with it, with or without
    /// the separator (a count, not a match of names): the model is writing tags of its own
    /// inside the value, and their closing tags are the value's text as they are
    /// ([`Self::close_tag`]). An opening tag that never closes (`<br>`, a generic's
    /// `<String>`) holds the count up to the value's own close, so a separator-led close of an
    /// element around it after one is the value's text too: the reading stays the value's,
    /// as it was before closes behind a separator were read at all.
    nested: u32,
    /// Where the open leaf's held text was found to have a `<` ([`Self::holds_text_alone`]): a
    /// hint, trusted only while that byte is still a `<`, so a text cleared and held again
    /// needs no reset.
    angle_at: Option<usize>,
    /// Whether the last bytes taken were the table's ignored terminal: the separator the
    /// template writes before every tag, and never inside a value.
    after_separator: bool,
    /// Whether text where the syntax has tags was refused since the last tag the syntax read (a
    /// word between tags, a tag out of its place, a tag refused with its bytes): the whitespace
    /// carried after it is the model's, between two pieces of its text, and leaves with the next
    /// piece ([`Self::refuse_between`]); before any, the whitespace after a tag is the template's,
    /// dropped before a refusal or carried into the next event's source.
    released: bool,
    /// Whether the arguments would have nested past [`DEEPEST`]: a tag that would have opened a
    /// container past it ([`Self::open_tag`]), a leaf whose own JSON would nest past it, or an
    /// empty element declared a container at the bound ([`Self::close_element`]). The arguments
    /// are no longer read, every byte from the tag of the element that would cross the bound to
    /// the call's end is held and refused at the end as invalid arguments (counted once, the
    /// bytes dropped as a malformed call's), nothing of that element's member is written, and
    /// the call gets no close, as any call the syntax refused bytes in (`refused`).
    too_deep: bool,
    /// Whether the syntax refused bytes inside the started call (a tail after the name's quote, a
    /// word between tags, a tag cut short between elements, an element the
    /// stream's stop found open before its first child or its text's close, a value the call's
    /// end found held with the start of a tag in its text, the nesting past the bound; not a
    /// closing tag that closes nothing open, [`Self::refuse_stray_close`]): the
    /// model's call had something in it the client will not get, so it is no whole call, and
    /// nothing is made up for its close, the containers still open included ([`Self::close`]).
    refused: bool,
    done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// Inside `name="…"`.
    Name,
    /// After the name's quote, before the tag's `>`.
    Tail,
    /// The elements.
    Body,
}

#[derive(Clone, Debug)]
struct Element {
    key: String,
    /// What the tools declare at the element's path, asked once, when its tag opened it
    /// ([`Assembler::ask_kind`]).
    kind: Option<Kind>,
    shape: Shape,
    /// Children written so far, once the element is a container.
    written: u32,
    /// Where the keys of its members start in the call's list of keys, once it is an object.
    keys_from: u32,
    /// The bits of its members' keys ([`key_bits`]), once it is an object.
    seen: u64,
}

/// An open element stands for its key in the path the tools are asked about
/// ([`Declared::kind_at`]).
impl AsRef<str> for Element {
    fn as_ref(&self) -> &str {
        &self.key
    }
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    /// No child yet.
    Open,
    Object,
    List,
    Leaf(Leaf),
}

#[derive(Clone, Copy, Debug)]
struct Leaf {
    kind: Option<Kind>,
    mode: Mode,
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    /// A declared string, its opening fragment out, pushed piece by piece.
    Streaming,
    /// Written at the close with [`json`].
    Whole,
    /// A string that may be null: held until its text rules the null words out.
    Undecided,
}

/// The characters a tag's name is made of: anything but whitespace and the angle brackets, since
/// the template writes any key (BFCL's hold `ñ`, OData's `$filter`, MongoDB's `$gt`); `/` is
/// allowed anywhere here and judged when the tag is whole.
pub(crate) fn is_tag_byte(c: char) -> bool {
    !c.is_whitespace() && !matches!(c, '<' | '>')
}

impl Assembler {
    /// An assembler for the call at `index` with the id the format minted for it, positioned just
    /// after `<invoke name="`.
    pub fn new(index: u32, id: impl Into<String>) -> Self {
        Self {
            index,
            id: id.into(),
            carried: String::new(),
            value: String::new(),
            name_end: 0,
            stage: Stage::Name,
            function: None,
            open: Vec::new(),
            written: 0,
            keys: Keys::default(),
            seen: 0,
            many: Vec::new(),
            skipped: None,
            tag: None,
            nested: 0,
            angle_at: None,
            after_separator: false,
            released: false,
            too_deep: false,
            refused: false,
            done: false,
        }
    }

    /// Whether a call has started, that is, whether `ToolCallStart` has been pushed.
    pub fn started(&self) -> bool {
        self.function.is_some()
    }

    /// Append the next bytes of the call and push the events they complete. Every byte is the
    /// call's until the engine says otherwise, so this takes them all.
    pub fn feed<'d>(&mut self, bytes: &'d str, declared: &Declared, out: &mut Events<'d>) {
        if self.done {
            return;
        }
        let mut rest = bytes;
        while !rest.is_empty() {
            rest = self.take(rest, declared, out);
        }
    }

    /// The table's ignored terminal arrived inside the call: a tag held before it is released, as
    /// the separator ends it, and what follows stands after a separator. Its own bytes are the
    /// engine's to place, in their order among the bytes this assembler holds.
    pub fn ignored(&mut self, declared: &Declared, out: &mut Events) {
        if self.done {
            return;
        }
        self.release_tag(declared, out);
        self.after_separator = true;
    }

    /// The call's end: `terminal` is the closing marker the engine read (its bytes go into
    /// `ToolCallEnd`), or nothing when the block ended another way. Every open container is
    /// closed and the object is closed, when the syntax read the call whole; a tag the end cut
    /// short (the member, or the closing tag, the model had begun) is refused, with the element
    /// it stands in; inside a streamed string the string
    /// is closed first ([`Self::close_open_string`]), since the model ended the call and its
    /// bytes are the value whole, under one `Malformed { OpenAtTheMarker }` event of no bytes,
    /// and the containers above it close as after any leaf; an element held whole for its
    /// close, or one with no child and no text yet, is closed there too with what it holds
    /// ([`Self::close_left_open`]), under one `Malformed { OpenAtTheParentsClose }` event of no
    /// bytes; an invoke whose name never closed,
    /// or that had none, has its bytes refused. After a tag or a value that would have nested
    /// the arguments past [`DEEPEST`], the bytes held from the element that would cross the
    /// bound are refused first ([`refuse`](super::refuse): one counted `Malformed {
    /// InvalidArguments }` of no bytes, the bytes dropped as a malformed call's), and that
    /// element's member is never written. A call inside which the syntax refused bytes, here or
    /// earlier (`refused`), gets no close, the containers still open included: the model put
    /// something in the call that the client will not get, so its arguments stay the strict JSON
    /// prefix the fragments wrote and no whole value, which is how a client that reads them as
    /// JSON is told, as a cut call tells it.
    pub fn close(self, terminal: &str, out: &mut Events) {
        self.end(terminal, false, out);
    }

    /// The call's end, by a marker ([`Self::close`]) or `at_stop` ([`Self::stop`]). The two end
    /// alike but for an element the end finds open holding text, or nothing: a marker is the
    /// model's own end of the call, so the element is closed there with what it holds, as the
    /// closing tag of an element around it closes it ([`Self::close_left_open`]), unless its
    /// text has the start of a tag in it ([`Self::holds_text_alone`]); the stop refuses it,
    /// since output that ends inside a value says nothing of the value's end.
    fn end(mut self, terminal: &str, at_stop: bool, out: &mut Events) {
        if self.done {
            return;
        }
        if self.stage != Stage::Body || !self.started() {
            self.hold_tag();
            self.carried.push_str(terminal);
            self.report(MalformedReason::CallWithoutName, out);
            return;
        }
        self.end_skip(at_stop, out);
        self.close_open_string(MalformedReason::OpenAtTheMarker, out);
        if !self.too_deep && self.between_elements() {
            // A tag the end cut short between elements (`<cou`): the model had begun a member the
            // client will not get. Refused, so the call gets no close; the whitespace before it is
            // the template's and leaves as wrapping. Under an element still open the tag is held
            // with the element's bytes instead and refused with them, below.
            if let Some(tag) = self.tag.take() {
                self.refuse_between(&format!("<{tag}"), MalformedReason::TagCutShort, out);
            }
        }
        // A tag the end cut short inside an element is no text the element's close could
        // take: the element is refused with it, below.
        let whole = !at_stop && !self.refused && !self.too_deep && self.tag.is_none();
        self.hold_tag();
        if self.too_deep {
            self.value.clear();
            self.report(MalformedReason::InvalidArguments, out);
        }
        if whole && !self.between_elements() && self.holds_text_alone() {
            // `end_skip` ended any skip: the element is the model's.
            self.close_left_open(MalformedReason::OpenAtTheParentsClose, true, "", out);
            if self.too_deep {
                // The value would nest past the bound: refused, as at the element's own close.
                self.value.clear();
                self.report(MalformedReason::InvalidArguments, out);
            }
        }
        while let Some(element) = self.open.last() {
            match element.shape {
                // No close is made up for the containers of a call the syntax refused bytes in.
                Shape::Object | Shape::List if self.refused => {}
                Shape::Object => {
                    let source = Text::uncounted(std::mem::take(&mut self.carried));
                    self.push_fragment("}".to_string(), source, out);
                }
                Shape::List => {
                    let source = Text::uncounted(std::mem::take(&mut self.carried));
                    self.push_fragment("]".to_string(), source, out);
                }
                // A value never written, or an element the end cut before its first child: its
                // bytes are refused, its member is never written, and the call is no whole call.
                Shape::Leaf(_) | Shape::Open => {
                    self.value.clear();
                    self.report(MalformedReason::TagCutShort, out);
                }
            }
            self.open.pop();
        }
        if self.refused {
            // No close for a call the syntax refused bytes in: the fragments stand, a strict JSON
            // prefix and no whole value, and the refusal's own event of no bytes stands inside the
            // call, as the contract asks of a call that ends without whole arguments. The
            // whitespace carried since the last tag is the template's, dropped as its wrapping.
            crate::event::drop_carried(std::mem::take(&mut self.carried), out);
        } else {
            let source = Text::uncounted(std::mem::take(&mut self.carried));
            self.close_object(source, out);
        }
        out.push(Event::ToolCallEnd {
            index: self.index,
            source: Text::uncounted(terminal.to_owned()),
            ended: CallEnd::Closed,
        });
        self.done = true;
    }

    /// The stream was cut: nothing is closed, so arguments cut short never look complete to a
    /// client. A streamed string's open fragment stays open; a call that started still ends, with
    /// no bytes of its own, as every assembler ends one, after the one `Malformed {
    /// UnterminatedRegion }` event that carries everything held and says that its arguments are
    /// no whole value ([`end_cut_call`]); what a block that named no call held is refused as
    /// `UnterminatedRegion` too, as the keyed assembler refuses it, so that the reader's release
    /// of a refused output that made no call takes the whole slice.
    pub fn finish(mut self, out: &mut Events) {
        if self.done {
            return;
        }
        self.hold_tag();
        if self.started() {
            end_cut_call(self.index, std::mem::take(&mut self.carried), "", out);
        } else {
            self.report(MalformedReason::UnterminatedRegion, out);
        }
    }

    /// The stream's stop inside the invoke: the model's own end of output, not a cut. The call
    /// ends as its closing tag would end it, with no bytes for the end ([`Self::end`]), but for
    /// what the stop finds open holding text: every
    /// open container and the object are closed, when the syntax read the call whole; a leaf
    /// never written, an element without a child and a tag the stop found open between elements
    /// are refused, and the call then gets no
    /// close, as any call the syntax refused bytes in (`refused`); an invoke whose name never
    /// closed has its bytes refused. A streamed string still open is closed first
    /// ([`Self::close_open_string`]), under the stop's word. One `Malformed { OpenAtTheStop }`
    /// event of no bytes stands before the fragment that closes what was open
    /// ([`open_at_the_stop`](super::open_at_the_stop)): for a string the stop closed under any
    /// table, and for the call itself where the table has no stop row (`as_marker`), since there
    /// the template writes the marker the model skipped, and only for a call read whole: a call
    /// that gets no close has none to announce.
    pub fn stop(mut self, as_marker: bool, out: &mut Events) {
        if self.done {
            return;
        }
        self.end_skip(true, out);
        let string_closed = self.close_open_string(MalformedReason::OpenAtTheStop, out);
        // An element the stop found open before its first child or its text's close, or a tag it
        // found open between elements, is refused by the close below, and a call the syntax
        // refused bytes in gets no close: nothing to announce.
        let whole = self.closes_whole();
        if !string_closed && self.started() && !as_marker && whole {
            super::open_at_the_stop(out);
        }
        self.end("", true, out);
    }

    /// Whether the call's end closes it whole: nothing refused that costs the call (`refused`; a
    /// stray closing tag, which carries no member, costs nothing), no nesting past [`DEEPEST`],
    /// no tag begun, and no element open but containers, which the end closes with brackets of
    /// its own.
    fn closes_whole(&self) -> bool {
        !self.refused
            && !self.too_deep
            && self.tag.is_none()
            && self
                .open
                .iter()
                .all(|element| matches!(element.shape, Shape::Object | Shape::List))
    }

    /// Whether the call is whole but for the invoke's closing tag: a parameter written, every
    /// element the model opened closed by its own tag, and the call's end would close it whole
    /// ([`Self::closes_whole`]). The closing tag carries nothing of the arguments, so a call the
    /// model's stop finds so is one it ended (`CallAssembler::ends_with_the_output`). An invoke
    /// with no parameter yet is not: the model may have stopped before the first.
    fn whole_but_its_close(&self) -> bool {
        self.written > 0 && self.open.is_empty() && self.closes_whole()
    }

    /// Whether the arguments object holds every parameter `declared` lists as `required` for the
    /// call's function ([`Declared::required`]), asked once the call is whole but for its close,
    /// when nothing below the arguments object is open and its keys are the object's own. A
    /// function no tool declares, or whose schema lists nothing required, has nothing to miss.
    fn wrote_required(&self, declared: &Declared) -> bool {
        self.function
            .as_deref()
            .is_none_or(|function| declared.required(function).all(|name| self.holds_key(name)))
    }

    /// A streamed string still open when the call ends, at its closing marker or at the stream's
    /// stop: the model wrote nothing more of the value after the call's end, so its bytes are the
    /// value whole, and the start of a tag held is its text too, since no tag followed. The string
    /// is closed: the one word of no bytes (`why`: the end that closed it,
    /// [`left_open`](super::left_open)), then the closing quote; the containers above it are the
    /// ending's to close. Says whether a string was open; nothing happens otherwise.
    fn close_open_string(&mut self, why: MalformedReason, out: &mut Events) -> bool {
        if !matches!(
            self.open.last(),
            Some(Element {
                shape: Shape::Leaf(Leaf {
                    mode: Mode::Streaming,
                    ..
                }),
                ..
            })
        ) {
            return false;
        }
        // The start of a tag the end found open is the string's text too, since no tag followed.
        self.hold_tag();
        let held = std::mem::take(&mut self.carried);
        if !held.is_empty() {
            self.leaf_text(Cow::Owned(held), out);
        }
        super::left_open(why, out);
        self.open.pop();
        self.value.clear();
        self.push_fragment("\"".to_string(), Text::default(), out);
        true
    }

    /// Reads as much of `text` as one step takes and returns the rest.
    fn take<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> &'d str {
        if self.too_deep {
            // Nesting past the bound: the rest of the call is held for the report at its end.
            self.carried.push_str(text);
            return "";
        }
        match self.stage {
            Stage::Name => match text.find('"') {
                Some(at) => {
                    self.carried.push_str(&text[..=at]);
                    self.value.push_str(&text[..at]);
                    self.name_end = self.carried.len();
                    self.stage = Stage::Tail;
                    &text[at + 1..]
                }
                None => {
                    self.carried.push_str(text);
                    self.value.push_str(text);
                    ""
                }
            },
            Stage::Tail => match text.find('>') {
                Some(at) => {
                    self.carried.push_str(&text[..at]);
                    self.start_call(out);
                    &text[at + 1..]
                }
                None => {
                    self.carried.push_str(text);
                    ""
                }
            },
            Stage::Body => self.body(text, declared, out),
        }
    }

    /// The invoke tag is whole: the call starts with the name's bytes and its quote as the start's
    /// source; a tail between the quote and `>` is refused; the `>` is carried into the next
    /// source. An invoke with no name starts no call, and the tag's bytes are refused.
    fn start_call(&mut self, out: &mut Events) {
        let name = std::mem::take(&mut self.value);
        self.stage = Stage::Body;
        // The tail is every byte after the name's quote, a separator that arrived meanwhile
        // included; `name_end` is a character boundary, so the split never lands inside one.
        let tail_bytes = self.carried.split_off(self.name_end);
        if name.is_empty() {
            self.carried.push_str(&tail_bytes);
            self.carried.push('>');
            self.report(MalformedReason::EmptyName, out);
            return;
        }
        out.push(Event::ToolCallStart {
            index: self.index,
            id: self.id.clone(),
            name: name.clone(),
            source: Text::uncounted(std::mem::take(&mut self.carried)),
        });
        self.function = Some(name);
        self.released = false;
        // A tail the tag has no place for is refused, and the call is then no whole call.
        self.refused = !tail_bytes.is_empty();
        super::refuse(tail_bytes, MalformedReason::TagTail, out);
        self.carried.push('>');
    }

    /// The elements: a tag being read takes its bytes up to `>`, or stops being a tag at the first
    /// byte a name cannot hold; text runs to the next `<`.
    fn body<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> &'d str {
        if let Some(tag) = &mut self.tag {
            let Some((at, byte)) = text.char_indices().find(|(_, c)| !is_tag_byte(*c)) else {
                tag.push_str(text);
                return "";
            };
            tag.push_str(&text[..at]);
            if byte == '>' {
                let tag = self.tag.take().unwrap_or_default();
                self.complete_tag(&tag, declared, out);
                return &text[at + 1..];
            }
            // Not a tag after all: the `<` and what followed it are text, and this byte is read
            // again as text or as the start of a tag.
            self.release_tag(declared, out);
            return &text[at..];
        }
        match text.find('<') {
            Some(at) => {
                if at > 0 {
                    self.text(Cow::Borrowed(&text[..at]), declared, out);
                }
                self.tag = Some(String::new());
                &text[at + 1..]
            }
            None => {
                self.text(Cow::Borrowed(text), declared, out);
                ""
            }
        }
    }

    /// A `<` and the bytes after it were not a tag: they are text where they stand.
    fn release_tag(&mut self, declared: &Declared, out: &mut Events) {
        if let Some(tag) = self.tag.take() {
            self.text(Cow::Owned(format!("<{tag}")), declared, out);
        }
    }

    /// A tag the end cut short: its bytes are held with the rest.
    fn hold_tag(&mut self) {
        if let Some(tag) = self.tag.take() {
            self.carried.push('<');
            self.carried.push_str(&tag);
        }
    }

    /// A whole tag: an opening or a closing one, or text when its name is not one.
    fn complete_tag(&mut self, tag: &str, declared: &Declared, out: &mut Events) {
        let bytes = format!("<{tag}>");
        let (closing, name) = match tag.strip_prefix('/') {
            Some(name) => (true, name),
            None => (false, tag),
        };
        if name.is_empty() || name.contains('/') {
            self.text(Cow::Owned(bytes), declared, out);
            return;
        }
        if !self.started() {
            self.refuse_between(&bytes, MalformedReason::TagOutOfPlace, out);
            return;
        }
        if closing {
            self.close_tag(name, bytes, declared, out);
        } else {
            self.open_tag(name, bytes, declared, out);
        }
        self.after_separator = false;
    }

    /// Whether an opening tag of `key` ends the innermost element where it stands, instead of
    /// being its text: the element is a string the tool declares, its text begun; the
    /// template's separator stands right before the tag, which the template never writes inside
    /// a value; and `key` names a parameter the tool declares beside the string, in the object
    /// around it, other than the string's own. Decided at the tag, so the string's bytes already
    /// streamed stand as they are. A string with no text yet, or under a list, reads the tag as
    /// its text as before.
    fn at_a_siblings_tag(&self, key: &str, declared: &Declared) -> bool {
        let Some((string, around)) = self.open.split_last() else {
            return false;
        };
        let declared_string = matches!(
            string.shape,
            Shape::Leaf(Leaf {
                kind: Some(Kind::String | Kind::NullableString),
                ..
            })
        );
        if !declared_string || !self.after_separator || string.key == key {
            return false;
        }
        self.declares_beside(around, key, declared)
    }

    /// Whether the tools declare `key` in the object `around` stands for (the arguments object
    /// when it is empty), the sibling of the string open below it. A schema walk, asked only of
    /// a separator-led tag inside a declared string, so it stays out of every tag's path.
    #[inline(never)]
    fn declares_beside(&self, around: &[Element], key: &str, declared: &Declared) -> bool {
        if around
            .last()
            .is_some_and(|parent| !matches!(parent.shape, Shape::Object))
        {
            return false;
        }
        let Some(function) = self.function.as_deref() else {
            return false;
        };
        let mut path: Vec<&str> = around.iter().map(|element| element.key.as_str()).collect();
        path.push(key);
        declared.declares_at(function, &path)
    }

    /// An opening tag: inside a leaf it is the leaf's text; under an element with no child yet
    /// it makes that element a container or a leaf, by what the tool declares there, or, with no
    /// declaration, by whether the template's separator came before it (the template writes the
    /// separator before every tag it writes and never inside a value); then it opens an element
    /// of its own. An element that would become the container past [`DEEPEST`] (the arguments
    /// object and the containers open above it counted) is refused instead, with every byte
    /// from its own tag to the call's end ([`Self::close`]): the prefix parser would refuse the
    /// nesting, so the fragments stop where they are still a prefix it takes, as the JSON syntax
    /// stops at the bracket it cannot take; nothing of the element's member is written, so the
    /// containers above it close whole at the end without it. Inside a string the tool declares,
    /// the tag of a parameter declared beside it closes the string first
    /// ([`Self::at_a_siblings_tag`]).
    ///
    /// A tag a leaf takes as its text right after the separator is counted (`nested`), and so
    /// is one it takes while such a tag is open, separator or not: the model is writing tags of
    /// its own inside the value, and the closing tag that pairs with each is the value's text
    /// too ([`Self::close_tag`]).
    fn open_tag(&mut self, key: &str, bytes: String, declared: &Declared, out: &mut Events) {
        if self.at_a_siblings_tag(key, declared) {
            // The model left the string open, and the next parameter's tag closes it: the string
            // closes with no bytes of its own, and the tag opens that parameter as a tag after
            // any close does, its bytes carried with the element, so a parameter the call's end
            // finds begun and empty reads as anywhere: refused at the stop, closed empty by the
            // invoke's close.
            super::left_open(MalformedReason::OpenAtASiblingsTag, out);
            self.close_element("", out);
        }
        match self.open.last().map(|element| element.shape) {
            Some(Shape::Leaf(_)) => {
                self.nested = self
                    .nested
                    .saturating_add(u32::from(self.after_separator || self.nested > 0));
                self.leaf_text(Cow::Owned(bytes), out);
                return;
            }
            Some(Shape::Open) => {
                let leaf = match self.kind_here(declared) {
                    Some(Kind::String | Kind::NullableString | Kind::Integer) => true,
                    Some(Kind::Array | Kind::Object) => false,
                    None => !self.after_separator,
                };
                if leaf {
                    self.become_leaf(declared, out);
                    self.nested = self
                        .nested
                        .saturating_add(u32::from(self.after_separator || self.nested > 0));
                    self.leaf_text(Cow::Owned(bytes), out);
                    return;
                }
                if self.open.len() >= DEEPEST {
                    self.carried.push_str(&bytes);
                    self.value.clear();
                    self.too_deep = true;
                    return;
                }
                self.decide_container(key == ITEM, declared, out);
            }
            Some(Shape::Object | Shape::List) | None => {}
        }
        if self.skipped.is_none() && self.holds_key(key) {
            self.skip_repeated(out);
        }
        self.carried.push_str(&bytes);
        self.value.clear();
        self.nested = 0;
        self.open.push(Element {
            key: key.to_string(),
            kind: None,
            shape: Shape::Open,
            written: 0,
            keys_from: u32::try_from(self.keys.len()).unwrap_or(u32::MAX),
            seen: 0,
        });
        self.released = false;
        self.ask_kind(declared);
    }

    /// Whether the object a tag of `key` opens a member of, the innermost open element or the
    /// arguments object, already holds `key`. A list's items have no keys.
    fn holds_key(&self, key: &str) -> bool {
        let Some((depth, from)) = self.object_here() else {
            return false;
        };
        // The object's bits rule out a key none of its keys share them with, and most keys
        // are ruled out so: the walk below is for the rest.
        let bits = key_bits(key);
        let seen = self.open.last().map_or(self.seen, |element| element.seen);
        if seen & bits != bits {
            return false;
        }
        match self.many.last() {
            Some((at, many)) if *at == depth => many.contains(key),
            _ => self.keys.holds_from(from, key),
        }
    }

    /// The innermost object, the open element or the arguments object when none is open: its
    /// depth and where its keys start. Nothing when the innermost element is no object.
    fn object_here(&self) -> Option<(usize, usize)> {
        match self.open.last() {
            Some(Element {
                shape: Shape::Object,
                keys_from,
                ..
            }) => Some((self.open.len(), *keys_from as usize)),
            Some(_) => None,
            None => Some((0, 0)),
        }
    }

    /// The element whose tag is being read names a key its object already holds: the model
    /// wrote the member again. The first value was streamed and stands, so the second is never
    /// written, which keeps the arguments a JSON object with one value per key, the first, at
    /// the tag that decides it. One `Malformed { KeyWrittenTwice }` event of no bytes says so.
    /// The element is read as any other, so it ends where it would, and everything it would
    /// have written leaves as its bytes, `Dropped { MalformedCall }`, as they arrive
    /// ([`Self::push_fragment`]). Nothing inside it is counted again or makes the call less
    /// whole ([`Self::report`]), but for a nesting past [`DEEPEST`], which refuses every byte
    /// from its tag on, and for an element the call's end finds open that the end refuses
    /// without the repeat, or a tag cut short inside it ([`Self::end_skip`]). A closing tag
    /// that names it or an element around it closes through to that element
    /// ([`Self::close_through`]), ending the skip as its own close would. The whitespace carried
    /// before the tag is the template's.
    #[cold]
    #[inline(never)]
    fn skip_repeated(&mut self, out: &mut Events) {
        if !self.released && !self.carried.is_empty() {
            out.push(Event::Dropped {
                text: Text::uncounted(std::mem::take(&mut self.carried)),
                why: DropReason::Wrapper,
            });
        }
        super::left_open(MalformedReason::KeyWrittenTwice, out);
        self.skipped = Some(self.open.len());
    }

    /// The call ends inside the element of a key written again (`skipped`): its bytes leave as
    /// its own, the start of a tag the end cut short among them, and the elements open inside it
    /// are gone with it, so the end closes the object around it as it would without it. After a
    /// nesting past [`DEEPEST`] its bytes are refused with every byte from that tag on instead.
    /// The element the end finds open, the repeated one or one inside it, is read as the end
    /// reads it without the repeat ([`Self::end`]): one held for its close or with no child yet
    /// is refused at the stop, and at a marker where its text has the start of a tag in it (a
    /// close left out, `<lat>2</loc><units>…` or `<days>4<units>…`, the tags after it read as
    /// its text, may hold members the client would lose), so the call is no whole call; at a
    /// marker with plain text (`<days>3</days><days>4`), and a streamed string anywhere, it
    /// drops quietly, as the end would close it. So is a tag the end cut short between elements
    /// inside it (`<o><x>2</x><uni`): a member begun, refused.
    fn end_skip(&mut self, at_stop: bool, out: &mut Events) {
        let Some(at) = self.skipped.take() else {
            return;
        };
        if self.too_deep {
            return;
        }
        // A tag the end cut short between elements is a member begun, refused as the end
        // refuses one without the repeat; inside a streamed string it is the string's text.
        let tag_cut = self.tag.is_some() && self.between_elements();
        let cut = tag_cut
            || matches!(
                self.open.last().map(|element| element.shape),
                Some(
                    Shape::Leaf(Leaf {
                        mode: Mode::Whole | Mode::Undecided,
                        ..
                    }) | Shape::Open
                )
            ) && (at_stop || self.tag.is_some() || !self.holds_text_alone());
        self.hold_tag();
        self.open.truncate(at);
        self.value.clear();
        if cut {
            if self.carried.is_empty() {
                // The repeated element's bytes have left as they came: the refusal is its word.
                super::left_open(MalformedReason::TagCutShort, out);
                self.refused |= self.started();
            } else {
                self.report(MalformedReason::TagCutShort, out);
            }
        } else {
            super::drop_refused(std::mem::take(&mut self.carried), out);
        }
    }

    /// A closing tag. It closes the innermost element when it names it. Any other closing tag
    /// is read by where it stands.
    ///
    /// Between elements (at the top of the invoke, or under a container after a child of it),
    /// where the syntax has only tags: one that names an open element further out closes it,
    /// and everything opened inside it first ([`Self::close_through`]), since the model left
    /// those closes out and the tag says where it is; one that names nothing open closes
    /// nothing and is refused at no cost to the call ([`Self::refuse_stray_close`]).
    ///
    /// Inside an element that holds text, or nothing yet, a closing tag is the element's text
    /// unless the template's separator stands right before it: the template writes the
    /// separator before every tag it writes and never inside a value, so a tag behind one is
    /// structure the model meant. Such a tag that names an open element further out closes
    /// through to it, as between elements; one that names nothing open stands for the
    /// element's own close, misnamed ([`Self::close_left_open`]). A closing tag that pairs
    /// with an opening tag the value took as its text behind a separator, or inside one of
    /// those, stays text, with or without the separator before it (`nested`, a count): tags the
    /// model is writing inside the value. And a value held for its close that has the start of
    /// a tag in its text is closed by its own closing tag alone ([`Self::holds_text_alone`]).
    ///
    /// Without the separator one closing tag still closes: under an element the tool declares
    /// an array or an object, with no child and nothing but whitespace, the tag that names the
    /// element directly around it. A closing tag is no value of a list or an object, so the
    /// model left the element's own close out, and the element is written empty (`[]` or `{}`)
    /// as the tag closes through it. Where the empty container would nest past [`DEEPEST`],
    /// that tag stays text.
    fn close_tag(&mut self, name: &str, bytes: String, declared: &Declared, out: &mut Events) {
        if self.open.last().is_some_and(|element| element.key == name) {
            self.close_element(&bytes, out);
            return;
        }
        let around = self.open.iter().rposition(|element| element.key == name);
        if !self.between_elements() {
            if self.nested > 0 {
                self.nested -= 1;
                self.text(Cow::Owned(bytes), declared, out);
                return;
            }
            let closes = match around {
                Some(_) if !self.after_separator => self.is_empty_container_under(around),
                _ => self.after_separator && self.holds_text_alone(),
            };
            if !closes {
                self.text(Cow::Owned(bytes), declared, out);
                return;
            }
        }
        match around {
            Some(at) => self.close_through(at, &bytes, out),
            None if self.between_elements() => self.refuse_stray_close(&bytes, out),
            // Under a key written again the innermost element is inside it: not counted.
            None => {
                let counted = self.skipped.is_none();
                self.close_left_open(MalformedReason::MisnamedClosingTag, counted, &bytes, out);
            }
        }
    }

    /// Whether the text the innermost element holds for its close has no start of a tag in it:
    /// a `<` there is a tag the syntax did not read (one cut short, or one that is text by the
    /// separator's rule), so what the model meant after it is not known, and only the
    /// element's own closing tag closes it. A streamed string has no text held: its bytes went
    /// out as its value, whatever they were, and a `<` in a string is the value's own text
    /// (code, markup) as often as not, so there the separator alone decides, and a tag the
    /// string took as its text behind a separator pairs its close by `nested`. The text is
    /// looked at again only when the `<` last found in it is gone (`angle_at`), so a run of
    /// closing tags that stay a long value's text reads in work in proportion to the value.
    fn holds_text_alone(&mut self) -> bool {
        if self
            .angle_at
            .is_some_and(|at| self.value.as_bytes().get(at) == Some(&b'<'))
        {
            return false;
        }
        #[cfg(test)]
        HELD_ASKED.with(|asked| asked.set(asked.get() + self.value.len()));
        self.angle_at = self.value.find('<');
        self.angle_at.is_none()
    }

    /// Whether the innermost element is one the tool declares an array or an object, with no
    /// child yet, directly under the open element at `around`, where an empty container still
    /// fits under [`DEEPEST`]: the one element a closing tag without the separator closes
    /// through ([`Self::close_tag`]).
    fn is_empty_container_under(&self, around: Option<usize>) -> bool {
        self.open.len() < DEEPEST
            && around.is_some_and(|at| at + 2 == self.open.len())
            && matches!(
                self.open.last(),
                Some(Element {
                    shape: Shape::Open,
                    kind: Some(Kind::Array | Kind::Object),
                    ..
                })
            )
    }

    /// A closing tag that names the open element at `at`, further out than the innermost: the
    /// model left out the close of everything it opened inside that element, and the tag says
    /// where the model is, so it closes them all, innermost first, and then the element it
    /// names. An element that holds text, or nothing yet, is written as its own close would
    /// write it ([`Self::close_left_open`]); a container closes with the members it has. One
    /// `Malformed { OpenAtTheParentsClose }` event of no bytes stands before the first
    /// fragment; nothing is refused, every byte the model wrote is in the call, and what
    /// follows the tag is read in the container the model went back to. Inside a key written
    /// again ([`Self::skip_repeated`]) the event stands only when an element the tag closes
    /// through is outside the repeated one: closes left out inside it are not counted. A value
    /// that would nest past [`DEEPEST`] is refused with the tag and the rest of the call, as at
    /// its own close.
    fn close_through(&mut self, at: usize, bytes: &str, out: &mut Events) {
        // The elements left open are those after `at`, the repeated one's are from `skipped` on:
        // one is outside it when the repeated one is not the first after `at`.
        let counted = self.skipped.is_none_or(|skipped| skipped > at + 1);
        // The tag's bytes are the source of the first fragment, the close of what the tag found
        // open: a string's closing quote has the bytes that closed it behind it.
        if self.between_elements() {
            if counted {
                super::left_open(MalformedReason::OpenAtTheParentsClose, out);
            }
            self.close_element(bytes, out);
        } else {
            self.close_left_open(MalformedReason::OpenAtTheParentsClose, counted, bytes, out);
            if self.too_deep {
                return;
            }
        }
        while self.open.len() > at {
            self.close_element("", out);
        }
    }

    /// The innermost element, which holds text or nothing yet, closed where the model wrote no
    /// close of its own for it: by a closing tag that names nothing open (`why` is
    /// `MisnamedClosingTag`, and the tag's `bytes` stand for the element's own close), by the
    /// closing tag of an element around it, its `bytes`, or by the call's closing marker, no
    /// bytes (`OpenAtTheParentsClose`). The element is written as its own closing tag
    /// would write it ([`Self::close_element`]): its text as its value, by its declared type,
    /// or the empty value of that type. Whitespace alone in an element declared a list or an
    /// object is no value of one, and is dropped. One `Malformed` event of no bytes with `why`
    /// stands before the fragment when the close is `counted`; nothing is refused, so the call
    /// stays whole. A value that would nest the arguments past [`DEEPEST`] is refused as at the
    /// element's own close, and then no event says the element was closed.
    fn close_left_open(
        &mut self,
        why: MalformedReason,
        counted: bool,
        bytes: &str,
        out: &mut Events,
    ) {
        let Some(element) = self.open.last() else {
            return;
        };
        let shape = element.shape;
        if matches!(
            (shape, element.kind),
            (Shape::Open, Some(Kind::Array | Kind::Object))
        ) {
            self.value.clear();
        }
        let held = !matches!(
            shape,
            Shape::Leaf(Leaf {
                mode: Mode::Streaming,
                ..
            })
        );
        if counted && !(held && self.past_the_bound(&self.value_at_close(shape))) {
            super::left_open(why, out);
        }
        self.close_element(bytes, out);
    }

    /// The element's first child tag says what it is: a list when the tool declares an array there
    /// or, failing that, when the child is an `<item>`; else an object. Its opening fragment goes
    /// out with the bytes held since its own tag.
    fn decide_container(&mut self, item: bool, declared: &Declared, out: &mut Events) {
        let list = match self.kind_here(declared) {
            Some(Kind::Array) => true,
            Some(Kind::Object) => false,
            _ => item,
        };
        let mut fragment = self.prefix();
        fragment.push(if list { '[' } else { '{' });
        if let Some(element) = self.open.last_mut() {
            element.shape = if list { Shape::List } else { Shape::Object };
        }
        self.value.clear();
        let source = Text::uncounted(std::mem::take(&mut self.carried));
        self.push_fragment(fragment, source, out);
    }

    /// What a member's fragment starts with: the arguments object's `{`, or `, ` after an earlier
    /// member of the same container, and the key unless the container is a list. Counts the member
    /// for its container.
    fn prefix(&mut self) -> String {
        let depth = self.open.len();
        let key = self
            .open
            .last()
            .map(|element| element.key.clone())
            .unwrap_or_default();
        let mut fragment = String::new();
        let list = if depth >= 2 {
            let parent = &mut self.open[depth - 2];
            if parent.written > 0 {
                fragment.push_str(", ");
            }
            parent.written += 1;
            matches!(parent.shape, Shape::List)
        } else {
            fragment.push_str(if self.written == 0 { "{" } else { ", " });
            self.written += 1;
            false
        };
        if !list {
            push_quoted(&mut fragment, &key);
            fragment.push_str(": ");
        }
        fragment
    }

    /// Text where it stands: the delta's (`Cow::Borrowed`, which a streamed leaf's fragment
    /// keeps) or the assembler's own (`Cow::Owned`: a tag that turned out to be text, bytes it
    /// held).
    fn text<'d>(&mut self, text: Cow<'d, str>, declared: &Declared, out: &mut Events<'d>) {
        self.after_separator = false;
        match self.open.last().map(|element| element.shape) {
            Some(Shape::Leaf(_)) => self.leaf_text(text, out),
            Some(Shape::Open) => {
                // The element's first text: whitespace alone is held, since a child tag may still
                // follow; anything else makes the element a leaf, the whitespace part of it. What
                // is held is whitespace alone, so this piece alone says whether substance came.
                self.value.push_str(&text);
                self.carried.push_str(&text);
                if substance(&text) {
                    self.become_leaf(declared, out);
                }
            }
            Some(Shape::Object | Shape::List) | None => self.text_between(&text, out),
        }
    }

    /// Text where the syntax has tags: whitespace is carried, since whose it is depends on what
    /// follows, anything else is refused with the whitespace before it when text was refused
    /// since the last tag the syntax read, after it dropped otherwise ([`Self::refuse_between`]).
    fn text_between(&mut self, text: &str, out: &mut Events) {
        for (run, space) in runs(text) {
            if space {
                self.carried.push_str(run);
            } else {
                self.refuse_between(run, MalformedReason::TextBetweenTags, out);
            }
        }
    }

    /// The element holds text: it is a leaf, typed by what the tool declares at its path.
    fn become_leaf(&mut self, declared: &Declared, out: &mut Events) {
        let kind = self.kind_here(declared);
        let mode = match kind {
            Some(Kind::String) => Mode::Streaming,
            Some(Kind::NullableString) => Mode::Undecided,
            Some(Kind::Integer | Kind::Array | Kind::Object) | None => Mode::Whole,
        };
        if let Some(element) = self.open.last_mut() {
            element.shape = Shape::Leaf(Leaf { kind, mode });
        }
        match mode {
            Mode::Streaming => self.start_streaming(out),
            Mode::Undecided => self.decide_null(out),
            Mode::Whole => {}
        }
    }

    /// The kind the tools declare for the innermost open element: asked once, at its tag
    /// ([`Self::ask_kind`]), and kept with it, since an open element's path does not change.
    fn kind_here(&self, _declared: &Declared) -> Option<Kind> {
        self.open.last().and_then(|element| element.kind)
    }

    /// Asks the tools what they declare at the path of the element just opened, the open
    /// elements read in place, and keeps the kind with it. A schema walk, out of line, so the
    /// code every tag runs stays as small as it was.
    #[inline(never)]
    fn ask_kind(&mut self, declared: &Declared) {
        let kind = self
            .function
            .as_deref()
            .and_then(|function| declared.kind_at(function, &self.open));
        if let Some(element) = self.open.last_mut() {
            element.kind = kind;
        }
    }

    /// A string that may be null is held while its text could still spell a null word; once it
    /// cannot, it is a string after all, and streams.
    fn decide_null(&mut self, out: &mut Events) {
        let so_far = self.value.as_str();
        if !NULL_WORDS.iter().any(|word| word.starts_with(so_far)) {
            self.start_streaming(out);
        }
    }

    /// The opening fragment of a streamed string, with every byte held so far as its source, and
    /// then the text that arrived before the decision, already accounted for.
    fn start_streaming(&mut self, out: &mut Events) {
        let mut opening = self.prefix();
        opening.push('"');
        if let Some(Element {
            shape: Shape::Leaf(leaf),
            ..
        }) = self.open.last_mut()
        {
            leaf.mode = Mode::Streaming;
        }
        let source = Text::uncounted(std::mem::take(&mut self.carried));
        self.push_fragment(opening, source, out);
        let arrived = std::mem::take(&mut self.value);
        if !arrived.is_empty() {
            let mut json = String::with_capacity(arrived.len());
            push_escaped(&mut json, &arrived);
            self.push_fragment(json, Text::default(), out);
        }
    }

    fn leaf_text<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let Some(Element {
            shape: Shape::Leaf(leaf),
            ..
        }) = self.open.last()
        else {
            return;
        };
        match leaf.mode {
            Mode::Whole => {
                self.value.push_str(&text);
                self.carried.push_str(&text);
            }
            Mode::Undecided => {
                self.value.push_str(&text);
                self.carried.push_str(&text);
                self.decide_null(out);
            }
            // A piece of the delta with nothing carried before it reaches its fragment
            // borrowed, text and source alike, as the JSON syntax's fragments do (the text
            // escaped into a copy where a character needs it); one after carried bytes, or
            // the assembler's own, is written with them as its own.
            Mode::Streaming => {
                let (json, source) = match text {
                    Cow::Borrowed(text) if self.carried.is_empty() => {
                        (escaped(text), Text::uncounted(text))
                    }
                    text => {
                        let mut json = String::with_capacity(text.len());
                        push_escaped(&mut json, &text);
                        let mut source = std::mem::take(&mut self.carried);
                        source.push_str(&text);
                        (Cow::Owned(json), Text::uncounted(source))
                    }
                };
                self.push_fragment(json, source, out);
            }
        }
    }

    /// The innermost element's closing tag: a streamed string gets its quote, a held leaf is
    /// written through [`json`], a container closes, an element with no child is empty by its
    /// declared type ([`Self::value_at_close`]). A leaf whose own JSON would nest the arguments
    /// past [`DEEPEST`], and an empty element declared a container at the bound, are refused
    /// instead, with every byte from the element's own tag to the call's end ([`Self::close`]),
    /// as a tag that would nest past the bound is ([`Self::open_tag`]): nothing of the member
    /// is written.
    fn close_element(&mut self, bytes: &str, out: &mut Events) {
        let Some(shape) = self.open.last().map(|element| element.shape) else {
            return;
        };
        let written = self.value_at_close(shape);
        let fragment = match shape {
            Shape::Leaf(Leaf {
                mode: Mode::Streaming,
                ..
            })
            | Shape::Object
            | Shape::List => written,
            Shape::Leaf(_) | Shape::Open => {
                if self.past_the_bound(&written) {
                    self.carried.push_str(bytes);
                    self.value.clear();
                    self.too_deep = true;
                    return;
                }
                let mut fragment = self.prefix();
                fragment.push_str(&written);
                fragment
            }
        };
        let closed = self.open.pop();
        self.value.clear();
        self.nested = 0;
        let mut source = std::mem::take(&mut self.carried);
        source.push_str(bytes);
        self.push_fragment(fragment, Text::uncounted(source), out);
        self.released = false;
        if let Some(closed) = closed {
            self.member_closed(closed);
        }
    }

    /// The keys' side of an element's close: the keys of its members go with it, the element of
    /// a key written again ends the skip, and any other is a member its object now holds.
    fn member_closed(&mut self, closed: Element) {
        self.keys.truncate(closed.keys_from as usize);
        if self
            .many
            .last()
            .is_some_and(|(at, _)| *at > self.open.len())
        {
            self.many.pop();
        }
        match self.skipped {
            // The element of a key written again closed: what follows is written again.
            Some(at) if at == self.open.len() => self.skipped = None,
            Some(_) => {}
            None => self.wrote_key(closed.key),
        }
    }

    /// The member `key` was written to the innermost open element, or to the arguments object
    /// when none is open: an object keeps its key, a list's item has none. The first [`LISTED`]
    /// keys of an object are its run in the list, walked at a tag; past them they move to a set.
    fn wrote_key(&mut self, key: String) {
        let Some((depth, from)) = self.object_here() else {
            return;
        };
        let bits = key_bits(&key);
        match self.open.last_mut() {
            Some(element) => element.seen |= bits,
            None => self.seen |= bits,
        }
        match self.many.last_mut() {
            Some((at, many)) if *at == depth => {
                many.insert(key);
            }
            _ if self.keys.len() - from < LISTED => self.keys.push(key),
            _ => {
                let mut many: FxHashSet<String> = self.keys.take_from(from).into_iter().collect();
                many.insert(key);
                self.many.push((depth, many));
            }
        }
    }

    /// What the close of the innermost element, of `shape`, writes for it: a streamed string's
    /// quote, a held leaf's text through [`json`], a container's bracket, and for an element
    /// with no child the empty value of its declared type. The kind was asked at the element's
    /// tag, so the call's end, which has no declarations to ask, writes it too.
    fn value_at_close(&self, shape: Shape) -> String {
        let declared = self.open.last().and_then(|element| element.kind);
        match shape {
            Shape::Leaf(Leaf {
                mode: Mode::Streaming,
                ..
            }) => "\"".to_string(),
            Shape::Leaf(Leaf { kind, .. }) => json(&self.value, kind),
            Shape::Object => "}".to_string(),
            Shape::List => "]".to_string(),
            // Whitespace alone between the tags: a leaf after all.
            Shape::Open if !self.value.is_empty() => json(&self.value, declared),
            Shape::Open => {
                // The template writes `None` as an empty element only inside a list; a mapping
                // skips a `None` member, so an empty element anywhere else is an empty string.
                let in_list = matches!(
                    self.open.iter().rev().nth(1),
                    Some(Element {
                        shape: Shape::List,
                        ..
                    })
                );
                match declared {
                    Some(Kind::Array) => "[]",
                    Some(Kind::Object) => "{}",
                    Some(_) => "\"\"",
                    None if in_list => "null",
                    None => "\"\"",
                }
                .to_string()
            }
        }
    }

    /// Whether `written`, the value of the innermost element, would nest the arguments past
    /// [`DEEPEST`]: the containers open above the element (the arguments object and the element
    /// containers) leave it the rest, and only a list or an object the value spells can use it
    /// up. The reading is the prefix parser's own, at the depth left, so the two agree exactly.
    fn past_the_bound(&self, written: &str) -> bool {
        if !written.starts_with(['[', '{']) {
            return false;
        }
        let left = DEEPEST.saturating_sub(self.open.len());
        matches!(
            PartialJson::new(left, false).parse(written, false),
            Err(PartialJsonError::TooDeep(_))
        )
    }

    /// Refuses the carried bytes with `why`, whitespace included ([`refuse`](super::refuse)): the
    /// failure counted by a `Malformed` event of no bytes, the bytes dropped as a malformed call's,
    /// never shown; released, so the whitespace after them is the model's; inside a started call
    /// the call is then no whole call ([`Self::close`]).
    fn report(&mut self, why: MalformedReason, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        if self.skipped.is_some() {
            // Inside the element of a key written again, whose bytes leave unwritten anyway:
            // they are its own, counted once at its tag, and cost the call nothing.
            super::drop_refused(std::mem::take(&mut self.carried), out);
            self.released = true;
            return;
        }
        super::refuse(std::mem::take(&mut self.carried), why, out);
        self.released = true;
        self.refused |= self.started();
    }

    /// `text` the syntax has no place for (a word between tags, a tag out of its place), refused
    /// with `why` ([`Self::report`]) under the whitespace rule of text between tags: the whitespace
    /// carried before it is the template's after a tag the syntax read, and is dropped on its own
    /// as the wrapper's, so the refused bytes are the model's text alone; after text refused since
    /// that tag, the whitespace is the model's and leaves with this text.
    fn refuse_between(&mut self, text: &str, why: MalformedReason, out: &mut Events) {
        if !self.released && !self.carried.is_empty() {
            out.push(Event::Dropped {
                text: Text::uncounted(std::mem::take(&mut self.carried)),
                why: DropReason::Wrapper,
            });
        }
        self.carried.push_str(text);
        self.report(why, out);
    }

    /// A closing tag that names nothing open, between elements: ignored. Its bytes are refused
    /// as any bytes the syntax has no place for ([`Self::refuse_between`]), under the one
    /// reason that says the tag carried nothing (`StrayClosingTag`), and it is the one refusal
    /// that costs the call nothing, since such a tag carries no member the client could lose;
    /// the call is as whole after it as before. (One that names an open element further out is
    /// no such tag: the members after it would land in the wrong container,
    /// [`Self::close_tag`].)
    fn refuse_stray_close(&mut self, bytes: &str, out: &mut Events) {
        let whole = !self.refused;
        self.refuse_between(bytes, MalformedReason::StrayClosingTag, out);
        self.refused = !whole;
    }

    /// Whether the syntax has a tag here: at the top of the invoke, or under a container after a
    /// child of it; not under a leaf or an element with no child yet, where text is the element's.
    fn between_elements(&self) -> bool {
        !matches!(
            self.open.last().map(|element| element.shape),
            Some(Shape::Leaf(_) | Shape::Open)
        )
    }

    /// `}` or `{}`, with `source` as its bytes.
    fn close_object<'d>(&mut self, source: Text<'d>, out: &mut Events<'d>) {
        let json = if self.written == 0 { "{}" } else { "}" }.to_string();
        self.push_fragment(json, source, out);
    }

    /// A fragment of the arguments, or, inside the element of a key written again, its bytes
    /// alone, dropped as the element's and never written ([`Self::skip_repeated`]).
    fn push_fragment<'d>(
        &self,
        json: impl Into<Cow<'d, str>>,
        source: Text<'d>,
        out: &mut Events<'d>,
    ) {
        if self.skipped.is_some() {
            if !source.text.is_empty() {
                out.push(Event::Dropped {
                    text: source,
                    why: DropReason::MalformedCall,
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

impl crate::engine::CallAssembler for Assembler {
    fn feed<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize {
        self.feed(text, declared, out);
        text.len()
    }

    fn ignored(&mut self, _text: &str, declared: &Declared, out: &mut Events) {
        self.ignored(declared, out);
    }

    /// Only the invoke's closing tag is a started call's end; the next invoke's opening and the
    /// block's close end the call too, as the region's. An invoke that named no call takes
    /// whichever terminal ended it, so that it is refused the same way however it ended.
    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool {
        if terminal == INVOKE_CLOSE || !self.started() {
            (*self).close(terminal, out);
            true
        } else {
            (*self).close("", out);
            false
        }
    }

    /// The model's own stop is the call's end where the call is whole but for the invoke's
    /// closing tag (`Assembler::whole_but_its_close`) and holds every parameter its function's
    /// schema lists as `required` (`Assembler::wrote_required`): the model wrote every element it
    /// opened to its close and then ended its output, so the call is complete as it stands. A
    /// stop inside an element, after a tag begun or after bytes refused that cost the call still
    /// finds the call open, and so does a stop before a required parameter: the model may have
    /// stopped before it, and a stop that takes no more than optional parameters ends a call no
    /// reader can tell from one that left them out. A cut never ends one. A stop sequence of the
    /// request's is no such stop: a driver hands it over as another finish, which ends the call
    /// as a cut does (the stop row in `format`).
    fn ends_with_the_output(&self, cut: bool, declared: &Declared) -> bool {
        !cut && self.whole_but_its_close() && self.wrote_required(declared)
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        (*self).finish(out);
    }

    fn stop(self: Box<Self>, as_marker: bool, out: &mut Events) {
        (*self).stop(as_marker, out);
    }
}
