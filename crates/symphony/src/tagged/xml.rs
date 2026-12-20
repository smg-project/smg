//! The events of one MiniMax M3 `<invoke name="NAME">` block whose arguments are XML elements; the
//! engine's table owns the invoke markers and the separator.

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

/// The prefix parser's nesting bound, so that the fragments of a call stay a prefix that parser
/// takes, whichever syntax wrote them.
const DEEPEST: usize = PartialJson::DEFAULT_MAX_DEPTH;

const LISTED: usize = 64;

const NEAR: usize = 4;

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

    fn holds_from(&self, from: usize, key: &str) -> bool {
        let near = self.near.get(from..self.len.min(NEAR)).unwrap_or_default();
        let far = self
            .far
            .get(from.saturating_sub(NEAR)..)
            .unwrap_or_default();
        near.iter().chain(far).any(|written| written == key)
    }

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

#[inline]
fn key_bits(key: &str) -> u64 {
    let mut hasher = FxHasher::default();
    hasher.write(key.as_bytes());
    let hash = hasher.finish();
    (1 << (hash >> 58)) | (1 << ((hash >> 52) & 63))
}

/// The one terminal a started call's end carries; the next invoke's opening and the block's close
/// belong to the region, and the engine drops them.
pub const INVOKE_CLOSE: &str = "</invoke>";

/// The events of one invoke, from the bytes after `<invoke name="`.
#[derive(Clone, Debug)]
pub struct Assembler {
    index: u32,
    id: String,
    carried: String,
    value: String,
    name_end: usize,
    stage: Stage,
    function: Option<String>,
    open: Vec<Element>,
    written: u32,
    keys: Keys,
    seen: u64,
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
    released: bool,
    too_deep: bool,
    /// Whether the syntax refused bytes inside the started call (not a closing tag that closes
    /// nothing open, [`Self::refuse_stray_close`]): such a call is no whole call, and nothing is
    /// made up for its close, the containers still open included ([`Self::close`]).
    refused: bool,
    done: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Name,
    Tail,
    Body,
}

#[derive(Clone, Debug)]
struct Element {
    key: String,
    kind: Option<Kind>,
    shape: Shape,
    written: u32,
    keys_from: u32,
    seen: u64,
}

impl AsRef<str> for Element {
    fn as_ref(&self) -> &str {
        &self.key
    }
}

#[derive(Clone, Copy, Debug)]
enum Shape {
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
    Streaming,
    Whole,
    Undecided,
}

/// Anything but whitespace and angle brackets, since the template writes any key (BFCL's `ñ`,
/// OData's `$filter`); `/` is judged when the tag is whole.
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

    /// Every byte is the call's until the engine says otherwise, so this takes them all.
    pub fn feed<'d>(&mut self, bytes: &'d str, declared: &Declared, out: &mut Events<'d>) {
        if self.done {
            return;
        }
        let mut rest = bytes;
        while !rest.is_empty() {
            rest = self.take(rest, declared, out);
        }
    }

    /// The ignored terminal's own bytes are the engine's to place, in their order among the bytes
    /// this assembler holds.
    pub fn ignored(&mut self, declared: &Declared, out: &mut Events) {
        if self.done {
            return;
        }
        self.release_tag(declared, out);
        self.after_separator = true;
    }

    /// `terminal` is the closing marker's bytes, or nothing when the block ended another way. A
    /// call inside which the syntax refused bytes, here or earlier (`refused`), gets no close, the
    /// containers still open included, so its arguments stay a strict JSON prefix.
    pub fn close(self, terminal: &str, out: &mut Events) {
        self.end(terminal, false, out);
    }

    /// The call's end, by a marker ([`Self::close`]) or `at_stop` ([`Self::stop`]). A marker closes
    /// an element it finds open holding text, or nothing, with what it holds, as the closing tag of
    /// an element around it would ([`Self::close_left_open`]), unless the text has the start of a
    /// tag in it ([`Self::holds_text_alone`]); the stop refuses it, since output that ends inside a
    /// value says nothing of the value's end.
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
                Shape::Leaf(_) | Shape::Open => {
                    self.value.clear();
                    self.report(MalformedReason::TagCutShort, out);
                }
            }
            self.open.pop();
        }
        if self.refused {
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
    /// client.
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

    /// The model's own end of output, not a cut: the call ends as its closing tag would, but for an
    /// element it finds open holding text, which it refuses ([`Self::end`]). One
    /// `Malformed { OpenAtTheStop }` of no bytes announces a string the stop closed, or else a call
    /// read whole where the table's stop row does not close it (`!as_marker`).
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

    fn closes_whole(&self) -> bool {
        !self.refused
            && !self.too_deep
            && self.tag.is_none()
            && self
                .open
                .iter()
                .all(|element| matches!(element.shape, Shape::Object | Shape::List))
    }

    fn whole_but_its_close(&self) -> bool {
        self.written > 0 && self.open.is_empty() && self.closes_whole()
    }

    fn wrote_required(&self, declared: &Declared) -> bool {
        self.function
            .as_deref()
            .is_none_or(|function| declared.required(function).all(|name| self.holds_key(name)))
    }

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

    fn take<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> &'d str {
        if self.too_deep {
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

    fn start_call(&mut self, out: &mut Events) {
        let name = std::mem::take(&mut self.value);
        self.stage = Stage::Body;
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
        self.refused = !tail_bytes.is_empty();
        super::refuse(tail_bytes, MalformedReason::TagTail, out);
        self.carried.push('>');
    }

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

    fn release_tag(&mut self, declared: &Declared, out: &mut Events) {
        if let Some(tag) = self.tag.take() {
            self.text(Cow::Owned(format!("<{tag}")), declared, out);
        }
    }

    fn hold_tag(&mut self) {
        if let Some(tag) = self.tag.take() {
            self.carried.push('<');
            self.carried.push_str(&tag);
        }
    }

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

    /// Under an element with no child yet the tag makes it a container or a leaf by the tool's
    /// declaration, else by whether the template's separator came before it (never inside a value).
    /// An element that would nest past [`DEEPEST`] is refused with every byte to the call's end, so
    /// the fragments stay a prefix the prefix parser takes. A tag a leaf takes as its text after
    /// the separator is counted (`nested`), and so is one it takes while such a tag is open: the
    /// closing tag that pairs with each is the value's text too ([`Self::close_tag`]).
    fn open_tag(&mut self, key: &str, bytes: String, declared: &Declared, out: &mut Events) {
        if self.at_a_siblings_tag(key, declared) {
            // The model left the string open and the next parameter's tag closes it; a parameter
            // the call's end finds begun and empty reads as anywhere: refused at the stop, closed
            // empty by the invoke's close.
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

    fn holds_key(&self, key: &str) -> bool {
        let Some((depth, from)) = self.object_here() else {
            return false;
        };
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

    /// The model wrote a key again: the first value stands, so the second is never written and the
    /// arguments keep one value per key. Its bytes leave as `Dropped { MalformedCall }` as they
    /// arrive, and nothing inside it is counted again or costs the call, but for a nesting past
    /// [`DEEPEST`] and what [`Self::end_skip`] refuses. A closing tag that names it or an element
    /// around it closes through to that element ([`Self::close_through`]), ending the skip.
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

    /// The call ends inside the element of a key written again: its bytes leave as its own, and the
    /// end closes the object around it as it would without it. An element in it held for its close
    /// or with no child yet reads as the end reads it without the repeat: refused at the stop, or
    /// at a marker with the start of a tag in its text, where tags read as its text may hold
    /// members, so the call is no whole call; at a marker with plain text, and a streamed string
    /// anywhere, it drops quietly. A tag the end cut short between elements in it is refused too.
    /// After a nesting past [`DEEPEST`] its bytes are refused with every byte from that tag on
    /// instead.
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

    /// A closing tag closes the innermost element when it names it. Between elements, one naming an
    /// element further out closes it and everything inside it ([`Self::close_through`]), and one
    /// naming nothing open is refused at no cost ([`Self::refuse_stray_close`]). Inside an element
    /// holding text, or nothing yet, a closing tag is text unless the template's separator stands
    /// right before it (never inside a value); then it closes through as between elements, or,
    /// naming nothing open, stands for the element's own close, misnamed
    /// ([`Self::close_left_open`]). One that pairs with a tag the value took as its text behind a
    /// separator, or inside one (`nested`), stays text, and a held value with the start of a tag in
    /// its text closes at its own tag alone. Without the separator, an element declared a list or
    /// an object holding only whitespace is written empty as the tag naming the element directly
    /// around it closes through it; where that would nest past [`DEEPEST`] the tag is text.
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

    fn text<'d>(&mut self, text: Cow<'d, str>, declared: &Declared, out: &mut Events<'d>) {
        self.after_separator = false;
        match self.open.last().map(|element| element.shape) {
            Some(Shape::Leaf(_)) => self.leaf_text(text, out),
            Some(Shape::Open) => {
                // What is held is whitespace alone, so this piece alone says whether substance
                // came.
                self.value.push_str(&text);
                self.carried.push_str(&text);
                if substance(&text) {
                    self.become_leaf(declared, out);
                }
            }
            Some(Shape::Object | Shape::List) | None => self.text_between(&text, out),
        }
    }

    fn text_between(&mut self, text: &str, out: &mut Events) {
        for (run, space) in runs(text) {
            if space {
                self.carried.push_str(run);
            } else {
                self.refuse_between(run, MalformedReason::TextBetweenTags, out);
            }
        }
    }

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

    fn kind_here(&self, _declared: &Declared) -> Option<Kind> {
        self.open.last().and_then(|element| element.kind)
    }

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

    fn decide_null(&mut self, out: &mut Events) {
        let so_far = self.value.as_str();
        if !NULL_WORDS.iter().any(|word| word.starts_with(so_far)) {
            self.start_streaming(out);
        }
    }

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

    /// The innermost element's closing tag. A leaf whose JSON would nest the arguments past
    /// [`DEEPEST`], and an empty element declared a container at the bound, are refused with every
    /// byte from the element's own tag to the call's end, as in [`Self::open_tag`].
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

    fn report(&mut self, why: MalformedReason, out: &mut Events) {
        if self.carried.is_empty() {
            return;
        }
        if self.skipped.is_some() {
            super::drop_refused(std::mem::take(&mut self.carried), out);
            self.released = true;
            return;
        }
        super::refuse(std::mem::take(&mut self.carried), why, out);
        self.released = true;
        self.refused |= self.started();
    }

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

    fn refuse_stray_close(&mut self, bytes: &str, out: &mut Events) {
        let whole = !self.refused;
        self.refuse_between(bytes, MalformedReason::StrayClosingTag, out);
        self.refused = !whole;
    }

    fn between_elements(&self) -> bool {
        !matches!(
            self.open.last().map(|element| element.shape),
            Some(Shape::Leaf(_) | Shape::Open)
        )
    }

    fn close_object<'d>(&mut self, source: Text<'d>, out: &mut Events<'d>) {
        let json = if self.written == 0 { "{}" } else { "}" }.to_string();
        self.push_fragment(json, source, out);
    }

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

    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool {
        if terminal == INVOKE_CLOSE || !self.started() {
            (*self).close(terminal, out);
            true
        } else {
            (*self).close("", out);
            false
        }
    }

    /// Only the model's own stop can end the call here; a driver hands a stop sequence of the
    /// request's over as another finish, which ends the call as a cut does.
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
