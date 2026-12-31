//! The engine runs any [`Format`] as one [`Parser`]: the scanner splits text from terminals, the
//! table moves states, and a call syntax's assembler builds each call's events.

use std::{
    borrow::Cow,
    collections::{HashSet, VecDeque},
    ops::Range,
    sync::Arc,
};

use crate::{
    event::{
        release_between, runs_at, CallEnd, DropReason, Event, Events, FinishReason,
        MalformedReason, Text,
    },
    format::{json_calls, CallId, CallSyntax, Emits, Format, Replay},
    gemma,
    ids::CallIds,
    input::{EngineFinish, Input},
    json,
    markers::{Piece, Scanned, Scanner},
    parser::{ParseError, Parser},
    pythonic,
    shape::{self, Values},
    tagged,
    tokens::Ledger,
    Declared,
};

mod stops;

pub use stops::StopStrings;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Closed {
    Marker,
    Stop,
    Cut,
}

/// `repr(C)` keeps the scanner, which [`Parser::feed`] reads at every delta, at the front; the
/// layout is no interface.
#[derive(Debug)]
#[repr(C)]
pub struct Engine {
    scanner: Scanner,
    format: Arc<Format>,
    declared: Declared,
    /// A plain option behind `&mut self`, so the engine stays `Sync`.
    names: Option<Box<[usize]>>,
    state: usize,
    call: Option<Box<dyn CallAssembler>>,
    calls: u32,
    ids: CallIds,
    /// A header that repeats an id this output already gave gives way to the minted id.
    given_ids: HashSet<String>,
    tokens: Ledger,
    reasoning_tokens: u32,
    stage: Stage,
    at_turn_start: bool,
    stay: Stay,
    pending: Option<Pending>,
    /// A header started again behind its terminal ([`Self::give_back`]): it holds the only copy
    /// of the bytes read after that terminal, kept by [`Self::scan_again`] only where the new scan
    /// ends at that terminal, and else handed back as text.
    moved: Option<Pending>,
    region: Region,
    scratch: Events<'static>,
    json_answer: bool,
    json_calls_quoted: bool,
    past_the_end: bool,
    passed_the_stop: bool,
    stop_tail: String,
    quoted: Quoted,
    /// The stay in a state whose JSON call the request's variant hands on
    /// ([`Format::handed_calls`]), made at its first text under `json_answer` alone.
    handed: Option<Box<Handed>>,
    /// The request's stop strings and what is held for them ([`Self::stopping_at`]).
    stops: Option<Box<stops::Stopping>>,
}

/// A stay in a state that hands a JSON call on, under the JSON-answer option: what names the
/// bytes of the call's value there ([`Engine::quote_handed`]).
#[derive(Debug)]
struct Handed {
    call: Box<dyn CallAssembler>,
    held: String,
}

const HELD: usize = 1024;

#[cfg(test)]
thread_local! {
    pub(crate) static PROSE_ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

const HELD_TAG: usize = 128;

#[derive(Clone, Debug, Default)]
struct Region {
    fed: usize,
    out: usize,
    carried: Vec<(usize, String)>,
}

#[derive(Clone, Debug)]
struct Pending {
    terminal: usize,
    from: usize,
    to: usize,
    call: shape::Assembler,
}

#[derive(Clone, Debug, Default)]
struct Stay {
    begun: bool,
    held: Vec<Held>,
    tag: Option<String>,
}

#[derive(Clone, Debug)]
enum Held {
    Space(String),
    Ignored(String),
}

/// The two bytes that move the state are ASCII, so stepping over UTF-8 bytes never misreads part of
/// a multibyte character.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Quoted {
    in_string: bool,
    escaped: bool,
}

impl Quoted {
    pub(crate) fn advance(&mut self, text: &str) {
        for byte in text.bytes() {
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.in_string = false;
                }
            } else if byte == b'"' {
                self.in_string = true;
            }
        }
    }
}

fn longest_stop_prefix_suffix<S: AsRef<str>>(text: &str, stops: &[S]) -> usize {
    let mut best = 0;
    for stop in stops {
        let stop = stop.as_ref();
        let limit = text.len().min(stop.len().saturating_sub(1));
        for len in (best + 1..=limit).rev() {
            if text.as_bytes()[text.len() - len..] == stop.as_bytes()[..len]
                && text.is_char_boundary(text.len() - len)
            {
                best = len;
                break;
            }
        }
    }
    best
}

fn text_event_like<'d>(like: &Event<'_>, text: Cow<'d, str>) -> Event<'d> {
    let text = Text::uncounted(text);
    match like {
        Event::Reasoning(_) => Event::Reasoning(text),
        Event::Dropped { why, .. } => Event::Dropped { text, why: *why },
        Event::Malformed { why, .. } => Event::Malformed { text, why: *why },
        _ => Event::Content(text),
    }
}

fn event_text<'e, 'd>(event: &'e mut Event<'d>) -> Option<&'e mut Text<'d>> {
    match event {
        Event::Content(text) | Event::Reasoning(text) => Some(text),
        Event::Dropped { text, .. } | Event::Malformed { text, .. } => Some(text),
        Event::ToolCallStart { source, .. }
        | Event::ToolCallArguments { source, .. }
        | Event::ToolCallEnd { source, .. } => Some(source),
        Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => None,
    }
}

pub(crate) fn part<'d>(text: &Cow<'d, str>, range: Range<usize>) -> Cow<'d, str> {
    match text {
        Cow::Borrowed(text) => Cow::Borrowed(&text[range]),
        Cow::Owned(text) => Cow::Owned(text[range].to_owned()),
    }
}

/// Whitespace as Python's `str.strip` removes it: Unicode's white space and the information
/// separators U+001C to U+001F, which `str.isspace` takes too.
pub(crate) fn is_strip_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(crate) trait CallAssembler: std::fmt::Debug + Send + Sync + Copied {
    /// Takes the next bytes of the region and pushes the events they complete; the number of bytes
    /// taken. A JSON syntax stops at its object's end and leaves the rest to the engine, which
    /// reports it as text after the object; every other syntax takes every byte. The events may
    /// borrow `text` for the life of `out` (`'d`): a JSON syntax's argument fragment that lies
    /// within the bytes is a slice of them, as a text event is a slice of its delta.
    fn feed<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize;

    /// Steps `quoted`, the JSON-answer option's quote state ([`Engine::reads_json_answer`]), over
    /// the runs of the `taken` bytes of `piece`, the last piece fed, that were the call's JSON
    /// value, in order: all of them for a syntax whose region is its value; for a call named
    /// before its marker, those after the marker alone, since the tool's name is no JSON; for a
    /// list, its objects' bytes and its close, since text between calls, a malformed list's bytes
    /// and the text after the `]` are none either. The state steps over these and no others, so
    /// a quote in a malformed header or around a list moves nothing.
    fn quote_value(&self, taken: usize, piece: &str, quoted: &mut Quoted) {
        quoted.advance(&piece[..taken]);
    }

    /// Records which fed bytes are the call's JSON value, for `quote_value`; the list assembler
    /// records its runs only once this is called.
    fn track_value(&mut self) {}

    fn start_at_name(&mut self) {}

    fn ignored(&mut self, _text: &str, _declared: &Declared, _out: &mut Events) {}

    /// True inside the JSON a request's schema forces, whose string may hold any marker, and inside
    /// the object of a JSON list with no markers around it.
    fn markers_are_text(&self) -> bool {
        false
    }

    fn start(&mut self, _out: &mut Events) -> String {
        String::new()
    }

    fn closes(&mut self, _terminal: &str) -> bool {
        true
    }

    fn trailing_whitespace(&mut self) -> String {
        String::new()
    }

    /// Returns whether the terminal's bytes were taken as the call's end (`ToolCallEnd`'s source);
    /// otherwise the engine drops them as the region's.
    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool;

    /// `cut` says the output's end is a cut and not the model's own stop: a value that more bytes
    /// could have continued (a number) is whole at the stop alone.
    fn ends_with_the_output(&self, _cut: bool, _declared: &Declared) -> bool {
        false
    }

    /// The stream was cut inside the region: nothing is closed for the client, so arguments cut
    /// short never look complete.
    fn finish(self: Box<Self>, out: &mut Events);

    fn stop(self: Box<Self>, as_marker: bool, out: &mut Events) {
        if as_marker {
            self.close("", out);
        } else {
            self.finish(out);
        }
    }
}

/// A copy of an assembler as it stands, for the engine's copy of itself ([`Engine::copied`]).
pub(crate) trait Copied {
    fn copied(&self) -> Box<dyn CallAssembler>;
}

impl<A: CallAssembler + Clone + 'static> Copied for A {
    fn copied(&self) -> Box<dyn CallAssembler> {
        Box::new(self.clone())
    }
}

#[derive(Clone, Debug)]
struct ShapedCall {
    call: shape::Assembler,
    declared: Declared,
}

impl CallAssembler for ShapedCall {
    fn feed<'d>(&mut self, text: &'d str, declared: &Declared, out: &mut Events<'d>) -> usize {
        self.call.feed(text, declared, out);
        text.len()
    }

    fn start(&mut self, out: &mut Events) -> String {
        self.call.start(out)
    }

    fn closes(&mut self, terminal: &str) -> bool {
        self.call.closes(terminal)
    }

    fn close(self: Box<Self>, terminal: &str, out: &mut Events) -> bool {
        let ShapedCall { call, declared } = *self;
        call.close(terminal, &declared, out)
    }

    fn finish(self: Box<Self>, out: &mut Events) {
        let ShapedCall { call, declared } = *self;
        call.finish(&declared, out);
    }
}

fn assembler(
    syntax: Option<CallSyntax>,
    index: u32,
    ids: CallIds,
    framed: bool,
    values: Values,
    declared: &Declared,
) -> Box<dyn CallAssembler> {
    let id = || ids.id(index);
    match syntax {
        // `None` is unreachable: `Format::validate`, run by `Engine::new`, refuses a table with
        // an arguments state and no call syntax. The arm keeps the match total.
        Some(CallSyntax::Json) | None => Box::new(json::Assembler::new(index, id())),
        Some(CallSyntax::Tagged(_, placement)) => {
            Box::new(tagged::Assembler::new(index, ids, placement))
        }
        Some(CallSyntax::Keyed(tags)) => Box::new(tagged::keyed::Assembler::new(index, id(), tags)),
        Some(CallSyntax::Pythonic(dialect)) if framed => {
            Box::new(pythonic::Assembler::new(index, ids, dialect))
        }
        Some(CallSyntax::Pythonic(dialect)) => {
            Box::new(pythonic::Assembler::bare(index, ids, dialect))
        }
        Some(CallSyntax::JsonList) => Box::new(json::list::Assembler::new(
            index,
            ids,
            if framed {
                json::list::Framing::Framed
            } else {
                json::list::Framing::Bare
            },
        )),
        Some(CallSyntax::JsonAlone(opener)) => Box::new(json::list::Assembler::new(
            index,
            ids,
            if framed && opener.is_none() {
                json::list::Framing::FramedObjectOrList
            } else {
                json::list::Framing::ObjectOrList { opener }
            },
        )),
        Some(CallSyntax::PythonDicts(opener)) => {
            Box::new(pythonic::dicts::Assembler::new(index, ids, opener))
        }
        Some(CallSyntax::Xml) => Box::new(tagged::xml::Assembler::new(index, id())),
        Some(CallSyntax::Attributed(tags)) => {
            Box::new(tagged::attributed::Assembler::new(index, id(), tags))
        }
        Some(CallSyntax::NamedJson(marker)) => Box::new(json::named::Assembler::new(
            index,
            id(),
            marker,
            json::named::After::Object,
        )),
        Some(CallSyntax::NamedArguments { marker, .. }) => Box::new(json::named::Assembler::new(
            index,
            id(),
            marker,
            json::named::After::Arguments,
        )),
        Some(CallSyntax::ForcedArguments) => Box::new(json::forced::Assembler::new(index, id())),
        Some(CallSyntax::ForcedList) => Box::new(json::list::Assembler::new(
            index,
            ids,
            json::list::Framing::Forced,
        )),
        Some(CallSyntax::Gemma(spelling)) => Box::new(gemma::Assembler::new(index, id(), spelling)),
        Some(CallSyntax::Shaped(shape)) => Box::new(ShapedCall {
            call: shape::Assembler::new(index, id(), shape, values, None)
                .with_call_id(CallId::Minted),
            declared: declared.clone(),
        }),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Fresh,
    Streaming,
    Ended,
}

impl Engine {
    /// Panics: a table [`Format::validate`] refuses; definitions are written in the crate, so that
    /// is a programming error.
    pub fn new(format: Format, declared: Declared) -> Self {
        Self::shared(Arc::new(format), declared)
    }

    /// [`Self::new`] over a table other engines share, such as the registry's
    /// ([`Table::shared`](crate::formats::Table::shared)), held without a copy.
    pub fn shared(format: Arc<Format>, declared: Declared) -> Self {
        Self::with_call_ids(format, declared, CallIds::fresh())
    }

    /// [`Self::shared`], with the output's call ids counting from `ids` in place of a nonce drawn
    /// now: for a replay that wants them reproducible.
    #[expect(
        clippy::panic,
        reason = "a table the crate wrote that fails its own check is a programming error"
    )]
    pub fn with_call_ids(format: Arc<Format>, declared: Declared, ids: CallIds) -> Self {
        if let Err(why) = format.validate() {
            panic!("{why}");
        }
        let at_turn_start = format.start().is_some() || format.generated_opener.is_some();
        let mut engine = Self {
            scanner: format.scanner(),
            format,
            declared,
            names: None,
            state: 0,
            call: None,
            calls: 0,
            ids,
            given_ids: HashSet::new(),
            tokens: Ledger::new(),
            reasoning_tokens: 0,
            stage: Stage::Fresh,
            at_turn_start,
            stay: Stay::default(),
            pending: None,
            moved: None,
            region: Region::default(),
            scratch: Events::new(),
            json_answer: false,
            json_calls_quoted: false,
            past_the_end: false,
            passed_the_stop: false,
            stop_tail: String::new(),
            quoted: Quoted::default(),
            handed: None,
            stops: None,
        };
        // A table whose output starts inside a call (a bare list of calls, with no marker before
        // it) opens the call here, since no terminal will.
        if engine.emits() == Emits::Arguments {
            engine.open_call();
        }
        engine
    }

    /// The engine for a request whose answer is JSON (a `json_object` or `json_schema` response
    /// format): inside one of the answer's strings the table's markers are the answer's text.
    #[must_use]
    pub fn reads_json_answer(mut self) -> Self {
        self.json_answer = true;
        self.reads_json_calls()
    }

    /// The engine for a request whose JSON calls are constrained by a grammar: inside a call's
    /// JSON strings the table's markers are argument text, while plain content stays unaffected.
    #[must_use]
    pub fn reads_json_calls(mut self) -> Self {
        self.json_calls_quoted = true;
        // A table whose output starts inside a call opened it in `new`: told now.
        if self.json_syntax() {
            if let Some(call) = &mut self.call {
                call.track_value();
            }
        }
        self
    }

    /// Framing text after the first stop is content, not dropped: the output runs on past the
    /// model's stop (`ignore_eos`). The stop is the first text of [`Format::stop_tokens`], whichever
    /// tokens spell it. Only a string of a JSON answer ([`Self::reads_json_answer`]) hides it: a
    /// stop spelled in a call's arguments counts.
    #[must_use]
    pub fn past_the_end(mut self) -> Self {
        self.past_the_end = true;
        self
    }

    /// The engine that starts a JSON call at its name: `ToolCallStart` comes once the name's
    /// closing quote arrives, before the arguments.
    #[must_use]
    pub fn starts_calls_at_name(mut self) -> Self {
        self.declared.start_calls_at_name();
        // A table whose output starts inside a call opened it in `new`: told now.
        if let Some(call) = &mut self.call {
            call.start_at_name();
        }
        self
    }

    fn quoted(&mut self) -> bool {
        if !self.json_answer && !self.json_calls_quoted {
            return false;
        }
        self.quote_handed();
        self.quoted.in_string && self.in_json()
    }

    fn in_json(&self) -> bool {
        match self.emits() {
            Emits::Content => {
                self.json_answer
                    && !self.format.is_framing(self.state)
                    && (!self.format.is_remade(self.state) || self.format.hands_on_json(self.state))
            }
            Emits::Arguments => self.json_calls_quoted && self.json_syntax(),
            Emits::Reasoning | Emits::Wrapper => false,
        }
    }

    /// Every syntax is classed by name: a new one does not compile until it is.
    fn json_syntax(&self) -> bool {
        self.format.json_calls()
    }

    fn emits(&self) -> Emits {
        self.format.emits(self.state)
    }

    fn thinks(&self) -> bool {
        self.format.thinks(self.state)
    }

    /// Reads bytes apart from the rest of their delta, as the stop strings have them read: always
    /// through the scan. Never inlined and without [`Scanner::reads_as_text`]: that test stays
    /// the code of `feed_plain` alone, which a second caller would move out.
    #[inline(never)]
    fn read_apart<'d>(&mut self, text: &'d str, out: &mut Events<'d>) {
        let scanned = self.scanner.feed(text);
        self.run(&scanned, None, out);
        self.scanner.reclaim(scanned);
    }

    /// [`Self::read_apart`] for bytes held back for a stop string, whose events own their text.
    #[inline(never)]
    fn read_kept<'d>(&mut self, text: &str, out: &mut Events<'d>) {
        let scanned = self.scanner.feed(text);
        let mut queue: VecDeque<Piece<'d>> = scanned.pieces().map(Piece::into_owned).collect();
        self.scanner.reclaim(scanned);
        while let Some(piece) = queue.pop_front() {
            if let Some(again) = self.step(piece, None, out) {
                self.scan_again(again, &mut queue, false);
            }
        }
    }

    /// The engine as it stands, without its stop strings.
    fn copied(&self) -> Self {
        Self {
            scanner: self.scanner.clone(),
            format: Arc::clone(&self.format),
            declared: self.declared.clone(),
            names: self.names.clone(),
            state: self.state,
            call: self.call.as_deref().map(Copied::copied),
            calls: self.calls,
            ids: self.ids,
            given_ids: self.given_ids.clone(),
            tokens: self.tokens.clone(),
            reasoning_tokens: self.reasoning_tokens,
            stage: self.stage,
            at_turn_start: self.at_turn_start,
            stay: self.stay.clone(),
            pending: self.pending.clone(),
            moved: self.moved.clone(),
            region: self.region.clone(),
            scratch: Events::new(),
            json_answer: self.json_answer,
            json_calls_quoted: self.json_calls_quoted,
            past_the_end: self.past_the_end,
            passed_the_stop: self.passed_the_stop,
            stop_tail: self.stop_tail.clone(),
            quoted: self.quoted,
            handed: self.handed.as_deref().map(|handed| {
                Box::new(Handed {
                    call: handed.call.copied(),
                    held: handed.held.clone(),
                })
            }),
            stops: None,
        }
    }

    fn run<'d>(&mut self, scanned: &Scanned<'d>, end: Option<Closed>, out: &mut Events<'d>) {
        let mut pieces = scanned.pieces_of_delta();
        let mut queue: VecDeque<Piece<'d>> = VecDeque::new();
        while let Some(piece) = pieces.next() {
            if let Some(again) = self.step(piece, end, out) {
                queue.extend(pieces.by_ref());
                self.scan_again(again, &mut queue, end.is_some());
                break;
            }
        }
        loop {
            while let Some(piece) = queue.pop_front() {
                if let Some(again) = self.step(piece, end, out) {
                    self.scan_again(again, &mut queue, end.is_some());
                }
            }
            if end.is_none() {
                return;
            }
            let Some(again) = self.decide_at_end(out) else {
                return;
            };
            self.scan_again(again, &mut queue, true);
        }
    }

    fn step<'d>(
        &mut self,
        piece: Piece<'d>,
        end: Option<Closed>,
        out: &mut Events<'d>,
    ) -> Option<String> {
        match (piece, end) {
            (Piece::Text(text), Some(closed)) if self.cut_tag(&text) => {
                self.drop_cut_tag(text.into_owned(), closed, out);
                None
            }
            (piece, _) => self.take(piece, out),
        }
    }

    /// Scans `text` afresh, before the pieces in `queue`, and puts what it gives at the queue's
    /// front: the scanner reads it with what it held set aside, as a new scanner would. The
    /// queued pieces follow it, scanned again too while the new scan holds a possible terminal at
    /// their edge: once it holds nothing where the old scan began a piece, both cut what follows
    /// alike, since a scan from a piece's start reads nothing before it, and the scanner takes
    /// what it held back. When the queue runs out first, what was held comes after them, and the
    /// new scan stands; at the end of the stream it is finished.
    fn scan_again(&mut self, mut text: String, queue: &mut VecDeque<Piece<'_>>, at_end: bool) {
        let held = self.scanner.set_aside();
        let mut pieces = owned(&self.scanner.feed(&text));
        if let Some(moved) = self.moved.take() {
            if self.scanner.held().is_empty() && ends_at_terminal(&pieces, moved.terminal) {
                self.moved = Some(moved);
            } else {
                drop(self.scanner.set_aside());
                text.push_str(&moved.call.into_header_bytes());
                pieces = owned(&self.scanner.feed(&text));
            }
        }
        while !self.scanner.held().is_empty() {
            let Some(piece) = queue.pop_front() else {
                break;
            };
            let text = piece_text(&self.format, &piece);
            pieces.extend(owned(&self.scanner.feed(text)));
        }
        if queue.is_empty() {
            pieces.extend(owned(&self.scanner.feed(&held)));
            if at_end {
                pieces.extend(owned(&self.scanner.finish()));
            }
        } else {
            self.scanner.resume(held);
        }
        for piece in pieces.into_iter().rev() {
            queue.push_front(piece);
        }
    }

    fn take<'d>(&mut self, piece: Piece<'d>, out: &mut Events<'d>) -> Option<String> {
        if self.pending.is_some() {
            return match piece {
                Piece::Text(text) => self.read_header(&text, out),
                Piece::Marker(index) => self.read_terminal(index, out),
            };
        }
        let mut moved = match piece {
            Piece::Marker(_) if self.moved.is_some() => self.moved.take(),
            _ => None,
        };
        if matches!(piece, Piece::Marker(_)) && self.quoted() {
            self.place(piece, out);
            return header_bytes(moved);
        }
        if let Piece::Marker(index) = piece {
            let leaves = self.format.next(self.state, index).is_some();
            if leaves && self.emits() == Emits::Arguments {
                let terminal = self.format.terminal_text(index).to_string();
                if !self.call_closes(&terminal) {
                    self.text(Cow::Owned(terminal), out);
                    return header_bytes(moved);
                }
            }
            if let Some(pending) = self.pending_call(index, &mut moved) {
                self.pending = Some(pending);
                return self.read_header("", out);
            }
        }
        self.place(piece, out);
        header_bytes(moved)
    }

    fn place<'d>(&mut self, piece: Piece<'d>, out: &mut Events<'d>) {
        match piece {
            Piece::Text(text) => self.place_text(text, out),
            Piece::Marker(on) if self.at_turn_start && self.format.generated_opener == Some(on) => {
                self.at_turn_start = false;
                self.take_row(on, self.state, None, out);
            }
            Piece::Marker(on) => {
                self.open_turn(&piece, out);
                self.terminal(on, out);
            }
        }
    }

    /// Takes a delta that is text whole ([`Scanner::reads_as_text`]) where [`Self::place`] would
    /// take it as one text piece, without the piece: the common delta of a content or reasoning
    /// stay, and of a call's arguments, is one. A content or reasoning delta's events borrow the
    /// delta, which comes borrowed; an arguments delta's go to the assembler, whose events own
    /// their text; a scan's one piece comes as the scan gives it.
    fn place_text<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        self.open_turn(&Piece::Text("".into()), out);
        self.text(text, out);
    }

    /// The turn's first piece decides where the turn starts, for a table with a start row.
    fn open_turn(&mut self, piece: &Piece<'_>, out: &mut Events) {
        if self.at_turn_start {
            if let Some(state) = self.format.opening(self.state, piece) {
                self.at_turn_start = false;
                if state != self.state {
                    self.enter(state, out);
                }
            }
        }
    }

    fn call_closes(&mut self, terminal: &str) -> bool {
        self.call.as_mut().is_none_or(|call| call.closes(terminal))
    }

    fn call_holds_markers(&self) -> bool {
        self.emits() == Emits::Arguments
            && self
                .call
                .as_ref()
                .is_some_and(|call| call.markers_are_text())
    }

    fn pending_call(&self, index: usize, moved: &mut Option<Pending>) -> Option<Pending> {
        let Some(&CallSyntax::Shaped(shape)) = self.format.call_syntax() else {
            return None;
        };
        let from = if self.at_turn_start {
            self.format.opening(self.state, &Piece::Marker(index))?
        } else {
            self.state
        };
        let to = self.format.next(from, index)?;
        if self.format.emits(to) != Emits::Arguments {
            return None;
        }
        let call = match moved.take() {
            Some(moved) => moved.call,
            None => {
                let terminal = self.format.terminal_text(index);
                let id = self.ids.id(self.calls);
                let values = self.format.value_reader();
                shape::Assembler::new(self.calls, id, shape, values, terminal.chars().next_back())
                    .with_call_id(self.format.call_id_source())
            }
        };
        Some(Pending {
            terminal: index,
            from,
            to,
            call,
        })
    }

    fn read_header(&mut self, bytes: &str, out: &mut Events) -> Option<String> {
        let pending = self.pending.as_mut()?;
        let header = pending.call.header(bytes);
        self.header_decided(header, out)
    }

    fn read_terminal(&mut self, index: usize, out: &mut Events) -> Option<String> {
        let format = Arc::clone(&self.format);
        let bytes = format.terminal_text(index);
        let pending = self.pending.as_mut()?;
        let header = if index == pending.terminal {
            pending.call.header_opener(bytes)
        } else {
            pending.call.header(bytes)
        };
        self.header_decided(header, out)
    }

    fn header_decided(&mut self, header: shape::Header, out: &mut Events) -> Option<String> {
        match header {
            shape::Header::Pending => None,
            shape::Header::Matched => Some(self.open_shaped(out)),
            shape::Header::Failed => Some(self.give_back(out)),
        }
    }

    fn decide_at_end(&mut self, out: &mut Events) -> Option<String> {
        let pending = self.pending.as_mut()?;
        match pending.call.header_end() {
            shape::Header::Pending => None,
            shape::Header::Matched => Some(self.open_shaped(out)),
            shape::Header::Failed => Some(self.give_back(out)),
        }
    }

    fn open_shaped(&mut self, out: &mut Events) -> String {
        let Some(Pending {
            terminal,
            from,
            to,
            call,
        }) = self.pending.take()
        else {
            return String::new();
        };
        if self.at_turn_start {
            self.at_turn_start = false;
            if from != self.state {
                self.enter(from, out);
            }
        }
        let call = Box::new(ShapedCall {
            call,
            declared: self.declared.clone(),
        });
        self.take_row(terminal, to, Some(call), out);
        let mut started: Events<'static> = std::mem::take(&mut self.scratch);
        let again = self
            .call
            .as_mut()
            .map_or_else(String::new, |call| call.start(&mut started));
        self.push_call_events(started.consume(), out);
        self.scratch = started.recycle();
        // The header's bytes went to the shape, not through `feed`: the start's events carried
        // them out, so the region counts them as taken too.
        self.region.fed = self.region.fed.max(self.region.out);
        again
    }

    /// None of the bytes was emitted, so the tokens are still counted in the output's order.
    fn give_back(&mut self, out: &mut Events) -> String {
        let Some(mut pending) = self.pending.take() else {
            return String::new();
        };
        let mut first = self.format.terminal_text(pending.terminal).to_string();
        match pending.call.restart_header() {
            Some(before) => {
                first.push_str(&before);
                self.moved = Some(pending);
            }
            None => first.push_str(&pending.call.into_header_bytes()),
        }
        let at = first.chars().next().map_or(0, char::len_utf8);
        let again = first.split_off(at);
        self.place(Piece::Text(first.into()), out);
        again
    }

    fn text<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let track_json = self.json_answer && self.emits() == Emits::Content && self.in_json();
        let quoted_before =
            (track_json && !self.format.hands_on_json(self.state)).then_some(self.quoted);
        if track_json {
            if self.format.hands_on_json(self.state) {
                self.hold_handed(&text);
            } else {
                self.quoted.advance(&text);
            }
        }
        if self.format.is_framing(self.state) {
            self.end_stay(out);
            if self.passed_the_stop {
                out.push_content(self.tokens.text(text));
            } else if self.past_the_end {
                if let Some(end) = self.scan_extra_stop(&text) {
                    out.push(Event::Dropped {
                        text: self.tokens.text(part(&text, 0..end)),
                        why: DropReason::Wrapper,
                    });
                    if end < text.len() {
                        out.push_content(self.tokens.text(part(&text, end..text.len())));
                    }
                } else {
                    out.push(Event::Dropped {
                        text: self.tokens.text(text),
                        why: DropReason::Wrapper,
                    });
                }
            } else {
                out.push(Event::Dropped {
                    text: self.tokens.text(text),
                    why: DropReason::Wrapper,
                });
            }
            return;
        }
        if self.past_the_end && !self.passed_the_stop && !self.format.extra_stop_tokens().is_empty()
        {
            if let Some(quoted) = quoted_before {
                self.scan_extra_stop_unquoted(&text, quoted);
            } else if !(self.json_answer && self.quoted()) {
                let _ = self.scan_extra_stop(&text);
            }
        }
        match self.emits() {
            Emits::Content | Emits::Reasoning if self.format.is_trimmed(self.state) => {
                if !self.stay.begun {
                    self.end_stay(out);
                }
                self.trimmed(text, out);
            }
            Emits::Content if !self.stay.begun && !self.format.is_kept(self.state) => {
                self.lead(text, out);
            }
            Emits::Content | Emits::Reasoning => {
                if !self.stay.begun {
                    self.stay.begun = !text.chars().all(is_strip_space);
                }
                self.release_stay(out);
                self.show(text, out);
            }
            Emits::Arguments => {
                let in_json = self.json_calls_quoted && self.json_syntax();
                let Some(call) = &mut self.call else {
                    // An arguments state always has a call open; kept as content, not lost.
                    out.push_content(self.tokens.text(text));
                    return;
                };
                // The assembler's events of this piece fill the engine's own buffer, then go out
                // counted and placed. A piece the delta carries, whole or cut from it, is fed as the
                // delta's bytes, so a fragment within it borrows them; one the engine held or merged is its own,
                // and the events that borrow it are taken owned.
                let taken = match &text {
                    Cow::Borrowed(piece) => {
                        let mut assembled: Events<'d> = std::mem::take(&mut self.scratch);
                        let taken = call.feed(piece, &self.declared, &mut assembled);
                        if in_json {
                            call.quote_value(taken, piece, &mut self.quoted);
                        }
                        self.push_call_events(assembled.consume(), out);
                        self.scratch = assembled.recycle();
                        taken
                    }
                    Cow::Owned(piece) => {
                        let mut assembled: Events<'_> = std::mem::take(&mut self.scratch);
                        let taken = call.feed(piece, &self.declared, &mut assembled);
                        if in_json {
                            call.quote_value(taken, piece, &mut self.quoted);
                        }
                        let owned = assembled
                            .consume()
                            .map(|event| -> Event<'d> { event.into_owned() });
                        self.push_call_events(owned, out);
                        self.scratch = assembled.recycle();
                        taken
                    }
                };
                self.region.fed += taken;
                if taken < text.len() {
                    let rest = part(&text, taken..text.len());
                    self.wrapping(rest, MalformedReason::TextAfterTheArguments, out);
                }
            }
            Emits::Wrapper if self.reads_tags_between_calls() => self.wrapping_tags(text, out),
            Emits::Wrapper => self.wrapping(text, MalformedReason::TextBetweenCalls, out),
        }
    }

    fn hold_handed(&mut self, text: &str) {
        if self.handed.is_none() {
            let framed = self
                .format
                .transitions()
                .any(|(_, _, to)| self.format.hands_on_json(to));
            let call = self.assemble(self.format.handed_calls(), framed);
            self.handed = Some(Box::new(Handed {
                call,
                held: String::new(),
            }));
        }
        let Some(handed) = &mut self.handed else {
            return;
        };
        handed.held.push_str(text);
        if handed.held.len() >= HELD {
            self.quote_handed();
        }
    }

    fn quote_handed(&mut self) {
        let Some(handed) = &mut self.handed else {
            return;
        };
        if handed.held.is_empty() {
            return;
        }
        let mut dropped: Events<'_> = std::mem::take(&mut self.scratch);
        let taken = handed.call.feed(&handed.held, &self.declared, &mut dropped);
        handed
            .call
            .quote_value(taken, &handed.held, &mut self.quoted);
        dropped.consume().for_each(drop);
        self.scratch = dropped.recycle();
        handed.held.clear();
    }

    fn reads_tags_between_calls(&self) -> bool {
        matches!(self.format.call_syntax(), Some(CallSyntax::Xml))
    }

    fn wrapping_tags<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let why = MalformedReason::TextBetweenCalls;
        let mut plain = 0;
        let mut began: Option<usize> = None;
        let mut prose = false;
        for (at, c) in text.char_indices() {
            let spells = match self.stay.tag.as_mut() {
                None => {
                    if c == '<' {
                        self.stay.tag = Some(String::new());
                        began = Some(at);
                    }
                    continue;
                }
                Some(tag) => {
                    let spells = if tag.is_empty() {
                        c == '/'
                    } else {
                        tagged::xml::is_tag_byte(c)
                    };
                    if spells {
                        tag.push(c);
                    }
                    spells
                }
            };
            if spells {
                if self
                    .stay
                    .tag
                    .as_ref()
                    .is_some_and(|tag| tag.len() > HELD_TAG)
                {
                    let tag = self.stay.tag.take().unwrap_or_default();
                    if began.take().is_none() {
                        self.wrapping(Cow::Owned(format!("<{tag}")), why, out);
                        plain = at + c.len_utf8();
                    }
                }
                continue;
            }
            let tag = self.stay.tag.take().unwrap_or_default();
            let here = began.take();
            let name = tag.strip_prefix('/').unwrap_or_default();
            if c == '>' && !name.is_empty() && !name.contains('/') {
                let before = here.unwrap_or(plain);
                if !self.stay.begun && !prose && plain < before {
                    #[cfg(test)]
                    PROSE_ASKED.with(|asked| asked.set(asked.get() + before - plain));
                    prose = text[plain..before].contains(|c: char| !c.is_whitespace());
                }
                let in_prose = self.stay.begun || prose;
                if in_prose {
                    if here.is_none() {
                        self.wrapping(Cow::Owned(format!("<{tag}>")), why, out);
                        plain = at + c.len_utf8();
                    }
                    continue;
                }
                if plain < before {
                    self.wrapping(part(&text, plain..before), why, out);
                }
                self.stray_close(format!("<{tag}>"), out);
                plain = at + c.len_utf8();
                continue;
            }
            if here.is_none() {
                self.wrapping(Cow::Owned(format!("<{tag}")), why, out);
                plain = at;
            }
            if c == '<' {
                self.stay.tag = Some(String::new());
                began = Some(at);
            }
        }
        let end = match (&self.stay.tag, began) {
            (Some(_), Some(began)) => began,
            (Some(_), None) => plain,
            (None, _) => text.len(),
        };
        if plain < end {
            self.wrapping(part(&text, plain..end), why, out);
        }
    }

    fn stray_close(&mut self, tag: String, out: &mut Events) {
        self.end_stay(out);
        out.push(Event::Malformed {
            text: self.tokens.text(""),
            why: MalformedReason::StrayClosingTag,
        });
        out.push(Event::Dropped {
            text: self.tokens.text(tag),
            why: DropReason::MalformedCall,
        });
    }

    fn release_held_tag(&mut self, out: &mut Events) {
        if let Some(tag) = self.stay.tag.take() {
            self.wrapping(
                Cow::Owned(format!("<{tag}")),
                MalformedReason::TextBetweenCalls,
                out,
            );
        }
    }

    fn show<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let counted = self.tokens.text(text);
        if self.emits() == Emits::Reasoning {
            self.reasoning_tokens += counted.tokens.unwrap_or(0);
            out.push_reasoning(counted);
        } else {
            out.push_content(counted);
        }
    }

    fn trimmed<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let mut from = 0;
        if !self.stay.begun {
            let body = text.trim_start_matches(is_strip_space);
            let lead = text.len() - body.len();
            if lead > 0 {
                out.push(Event::Dropped {
                    text: self.tokens.text(part(&text, 0..lead)),
                    why: DropReason::Whitespace,
                });
            }
            if body.is_empty() {
                return;
            }
            self.stay.begun = true;
            from = lead;
        }
        let rest = &text[from..];
        let body = rest.trim_end_matches(is_strip_space).len();
        if body > 0 {
            self.release_stay(out);
            self.show(part(&text, from..from + body), out);
        }
        self.hold(&text[from + body..]);
    }

    fn lead<'d>(&mut self, text: Cow<'d, str>, out: &mut Events<'d>) {
        let body = text.trim_start_matches(is_strip_space);
        let lead = text.len() - body.len();
        self.hold(&text[..lead]);
        if body.is_empty() {
            return;
        }
        self.stay.begun = true;
        self.release_stay(out);
        self.show(part(&text, lead..text.len()), out);
    }

    fn hold(&mut self, space: &str) {
        if space.is_empty() {
            return;
        }
        match self.stay.held.last_mut() {
            Some(Held::Space(held)) => held.push_str(space),
            _ => self.stay.held.push(Held::Space(space.to_string())),
        }
    }

    fn release_stay(&mut self, out: &mut Events) {
        if self.stay.tag.is_some() {
            self.release_held_tag(out);
        }
        if self.stay.held.is_empty() {
            return;
        }
        for held in std::mem::take(&mut self.stay.held) {
            match held {
                Held::Space(space) => self.show(Cow::Owned(space), out),
                Held::Ignored(terminal) => out.push(Event::Dropped {
                    text: self.tokens.text(terminal),
                    why: DropReason::Wrapper,
                }),
            }
        }
    }

    fn end_stay(&mut self, out: &mut Events) {
        if self.stay.tag.is_some() {
            self.release_held_tag(out);
        }
        let spacing = match self.emits() {
            Emits::Content | Emits::Reasoning => DropReason::Whitespace,
            Emits::Arguments | Emits::Wrapper => DropReason::Wrapper,
        };
        for held in std::mem::take(&mut self.stay.held) {
            let (text, why) = match held {
                Held::Space(space) => (space, spacing),
                Held::Ignored(terminal) => (terminal, DropReason::Wrapper),
            };
            out.push(Event::Dropped {
                text: self.tokens.text(text),
                why,
            });
        }
    }

    fn wrapping<'d>(&mut self, surplus: Cow<'d, str>, why: MalformedReason, out: &mut Events<'d>) {
        for (range, space) in runs_at(&surplus) {
            if space {
                if self.stay.begun {
                    self.hold(&surplus[range]);
                } else {
                    out.push(Event::Dropped {
                        text: self.tokens.text(part(&surplus, range)),
                        why: DropReason::Wrapper,
                    });
                }
                continue;
            }
            let mut before = self.held_before_text(why, out);
            self.release_wrapping(&mut before, part(&surplus, range), why, out);
        }
    }

    fn held_before_text(&mut self, why: MalformedReason, out: &mut Events) -> String {
        let mut before = String::new();
        for held in std::mem::take(&mut self.stay.held) {
            match held {
                Held::Space(space) => before.push_str(&space),
                Held::Ignored(terminal) => {
                    self.release_wrapping(&mut before, Cow::Borrowed(""), why, out);
                    out.push(Event::Dropped {
                        text: self.tokens.text(terminal),
                        why: DropReason::Wrapper,
                    });
                }
            }
        }
        before
    }

    fn release_wrapping<'d>(
        &mut self,
        before: &mut String,
        text: Cow<'d, str>,
        why: MalformedReason,
        out: &mut Events<'d>,
    ) {
        let mut released = self.stay.begun;
        let mut events: Events<'d> = std::mem::take(&mut self.scratch);
        release_between(before, &mut released, text, why, &mut events);
        for event in events.consume() {
            out.push(self.tokens.relabel(event));
        }
        self.scratch = events.recycle();
        self.stay.begun = released;
    }

    fn terminal(&mut self, index: usize, out: &mut Events) {
        if self.quoted() {
            let text = self.format.terminal_text(index).to_string();
            self.text(Cow::Owned(text), out);
            return;
        }
        if self.format.ignored(index) {
            if self.stay.tag.is_some() {
                self.release_held_tag(out);
            }
            let text = self.format.terminal_text(index).to_string();
            if self.call_holds_markers() {
                self.text(Cow::Owned(text), out);
                return;
            }
            let emits = self.emits();
            if emits == Emits::Arguments {
                if let Some(call) = &mut self.call {
                    let mut events: Events<'static> = std::mem::take(&mut self.scratch);
                    call.ignored(&text, &self.declared, &mut events);
                    self.push_call_events(events.consume(), out);
                    self.scratch = events.recycle();
                    if self.region.out < self.region.fed {
                        self.region.carried.push((self.region.fed, text));
                        return;
                    }
                }
            }
            if self.stay.held.is_empty() {
                if emits == Emits::Content
                    && self.format.closer_guard() == Some(index)
                    && !self.format.is_framing(self.state)
                    && !self.format.is_remade(self.state)
                {
                    self.stay.held.push(Held::Ignored(text));
                    return;
                }
            } else {
                if emits == Emits::Content && self.format.closer_guard() == Some(index) {
                    self.drop_held_terminals(out);
                }
                self.stay.held.push(Held::Ignored(text));
                return;
            }
            out.push(Event::Dropped {
                text: self.tokens.text(text),
                why: DropReason::Wrapper,
            });
            return;
        }
        let is_stop = self.past_the_end && self.format.holds_a_stop(index);
        self.terminal_step(index, out);
        if is_stop {
            self.passed_the_stop = true;
            self.stop_tail.clear();
        }
    }

    fn terminal_step(&mut self, index: usize, out: &mut Events) {
        let Some(next) = self
            .format
            .next_after_text(self.state, index, self.stay.begun)
        else {
            let text = self.format.terminal_text(index).to_string();
            if self.emits() == Emits::Content
                && !self.format.is_framing(self.state)
                && !self.format.is_remade(self.state)
            {
                if self.behind_the_guard(index) {
                    if self.stay.held.len() == 1 {
                        self.end_stay(out);
                        out.push(Event::Dropped {
                            text: self.tokens.text(text),
                            why: DropReason::Wrapper,
                        });
                    } else {
                        self.stay.held.push(Held::Ignored(text));
                    }
                    return;
                }
                self.release_stay(out);
                out.push(Event::Malformed {
                    text: self.tokens.text(""),
                    why: MalformedReason::MarkerOutOfPlace,
                });
            }
            self.text(Cow::Owned(text), out);
            return;
        };
        if self.format.leading_next(self.state, index).is_some() {
            // A boundary closer joins the held run instead of ending the stay, so later text or a
            // call decides who owns the held whitespace.
            if self.format.closer_guard().is_some() {
                self.drop_held_terminals(out);
            }
            self.stay
                .held
                .push(Held::Ignored(self.format.terminal_text(index).to_string()));
            self.state = next;
            return;
        }
        self.take_row(index, next, None, out);
    }

    fn scan_extra_stop_unquoted(&mut self, text: &str, mut quoted: Quoted) {
        let mut run_start = (!quoted.in_string).then_some(0);
        for (i, &byte) in text.as_bytes().iter().enumerate() {
            if quoted.in_string {
                if quoted.escaped {
                    quoted.escaped = false;
                } else if byte == b'\\' {
                    quoted.escaped = true;
                } else if byte == b'"' {
                    quoted.in_string = false;
                    run_start = Some(i + 1);
                }
            } else if byte == b'"' {
                if let Some(start) = run_start.take() {
                    if start < i && self.scan_extra_stop(&text[start..i]).is_some() {
                        return;
                    }
                }
                self.stop_tail.clear();
                quoted.in_string = true;
            }
        }
        if let Some(start) = run_start {
            if start < text.len() {
                let _ = self.scan_extra_stop(&text[start..]);
            }
        }
    }

    fn scan_extra_stop(&mut self, text: &str) -> Option<usize> {
        let stops = self.format.extra_stop_tokens();
        if stops.is_empty() || text.is_empty() {
            return None;
        }
        if self.stop_tail.is_empty() {
            if let Some(end) = stops
                .iter()
                .filter_map(|stop| Some(text.find(stop.as_str())? + stop.len()))
                .min()
            {
                self.passed_the_stop = true;
                return Some(end);
            }
            let keep = longest_stop_prefix_suffix(text, stops);
            if keep > 0 {
                self.stop_tail.push_str(&text[text.len() - keep..]);
            }
            return None;
        }
        let before = self.stop_tail.len();
        self.stop_tail.push_str(text);
        if let Some(end) = stops
            .iter()
            .filter_map(|stop| Some(self.stop_tail.find(stop.as_str())? + stop.len()))
            .min()
        {
            self.passed_the_stop = true;
            self.stop_tail.clear();
            return Some(end - before);
        }
        let keep = longest_stop_prefix_suffix(&self.stop_tail, stops);
        let cut = self.stop_tail.len() - keep;
        self.stop_tail.drain(..cut);
        None
    }

    #[inline(never)]
    fn behind_the_guard(&self, index: usize) -> bool {
        self.format.dropped_behind_guard(index)
            && !self.format.shown(index)
            && self.format.closer_guard().is_some_and(|guard| {
                matches!(
                    self.stay.held.last(),
                    Some(Held::Ignored(held)) if held == self.format.terminal_text(guard)
                )
            })
    }

    #[cold]
    #[inline(never)]
    fn drop_held_terminals(&mut self, out: &mut Events) {
        if matches!(self.stay.held.as_slice(), [Held::Ignored(_)]) {
            self.end_stay(out);
        }
    }

    fn take_row(
        &mut self,
        index: usize,
        next: usize,
        call: Option<Box<dyn CallAssembler>>,
        out: &mut Events,
    ) {
        let terminal = self.format.terminal_text(index).to_string();
        let shows = self.format.shown(index)
            && !(self.format.frames_messages(index)
                && self.emits() == Emits::Reasoning
                && self.format.emits(next) == Emits::Reasoning);
        if shows && !self.format.is_trimmed(self.state) {
            self.release_stay(out);
        } else {
            self.end_stay(out);
        }
        let taken =
            self.emits() == Emits::Arguments && self.close_call(Closed::Marker, &terminal, out);
        let shown = !taken && shows;
        if !taken {
            let text = self.tokens.text(terminal);
            if shown {
                out.push_content(text);
            } else {
                out.push(Event::Dropped {
                    text,
                    why: DropReason::Wrapper,
                });
            }
        }
        self.stop_tail.clear();
        self.enter_with(next, call, out);
        if shown && !self.format.is_trimmed(next) {
            self.stay.begun = true;
        }
    }

    fn enter(&mut self, next: usize, out: &mut Events) {
        self.enter_with(next, None, out);
    }

    fn enter_with(&mut self, next: usize, call: Option<Box<dyn CallAssembler>>, out: &mut Events) {
        let (from, to) = (self.emits(), self.format.emits(next));
        if from == Emits::Reasoning && to != Emits::Reasoning {
            out.push(Event::ReasoningEnd);
        }
        if to == Emits::Reasoning && from != Emits::Reasoning {
            out.push(Event::ReasoningStart);
        }
        if to == Emits::Arguments {
            self.region = Region::default();
            self.call = Some(call.unwrap_or_else(|| self.new_call()));
        }
        if to == Emits::Content || (to == Emits::Arguments && self.json_syntax()) {
            self.quoted = Quoted::default();
        }
        self.handed = None;
        self.state = next;
        self.stay = Stay::default();
    }

    /// The next call takes the next free index; the index is spent only when a call starts, so a
    /// `<tool_call>` block that held no call does not count and does not leave a gap.
    fn open_call(&mut self) {
        self.region = Region::default();
        self.call = Some(self.new_call());
    }

    fn new_call(&self) -> Box<dyn CallAssembler> {
        let framed = self
            .format
            .transitions()
            .any(|(_, _, to)| self.format.emits(to) == Emits::Arguments);
        self.assemble(self.format.call_syntax().copied(), framed)
    }

    fn assemble(&self, syntax: Option<CallSyntax>, framed: bool) -> Box<dyn CallAssembler> {
        let mut call = assembler(
            syntax,
            self.calls,
            self.ids,
            framed,
            self.format.value_reader(),
            &self.declared,
        );
        if self.json_calls_quoted && json_calls(syntax.as_ref()) {
            call.track_value();
        }
        if self.declared.calls_start_at_name() {
            call.start_at_name();
        }
        call
    }

    fn close_call(&mut self, closed: Closed, terminal: &str, out: &mut Events) -> bool {
        let Some(mut call) = self.call.take() else {
            return false;
        };
        let trailing = call.trailing_whitespace();
        if !trailing.is_empty() {
            let dropped = Event::Dropped {
                text: Text::uncounted(trailing),
                why: DropReason::Wrapper,
            };
            self.push_carried_out(dropped, out);
        }
        let mut finished: Events<'static> = std::mem::take(&mut self.scratch);
        let mut as_marker = closed == Closed::Marker;
        let own_end = closed != Closed::Marker
            && call.ends_with_the_output(closed == Closed::Cut, &self.declared);
        let taken = match closed {
            Closed::Marker => call.close(terminal, &mut finished),
            Closed::Stop => {
                // The stop token that closes the call is hidden, so the call's end has no bytes.
                as_marker = self.format.stop_closes(self.state) && call.closes("");
                call.stop(as_marker, &mut finished);
                false
            }
            Closed::Cut => {
                call.finish(&mut finished);
                false
            }
        };
        if taken {
            self.region.fed += terminal.len();
        }
        let ended = match closed {
            Closed::Marker => CallEnd::Closed,
            Closed::Stop | Closed::Cut if own_end => CallEnd::Closed,
            Closed::Stop if as_marker => CallEnd::Closed,
            Closed::Stop => CallEnd::Stop,
            Closed::Cut => CallEnd::Cut,
        };
        let closed_by_marker = |mut event: Event<'static>| {
            match &mut event {
                Event::Malformed { why, .. }
                    if as_marker && *why == MalformedReason::UnterminatedRegion =>
                {
                    *why = MalformedReason::BlockWithoutACompleteCall;
                }
                Event::ToolCallEnd { ended: how, .. } => *how = ended,
                _ => {}
            }
            event
        };
        self.push_call_events(finished.consume().map(closed_by_marker), out);
        self.scratch = finished.recycle();
        for (_, marker) in std::mem::take(&mut self.region.carried) {
            out.push(Event::Dropped {
                text: self.tokens.text(marker),
                why: DropReason::Wrapper,
            });
        }
        self.region = Region::default();
        taken
    }

    const NAMES_SEARCHED_DIRECTLY: usize = 16;

    fn declares(&mut self, name: &str) -> bool {
        let tools = self.declared.tools();
        if tools.len() <= Self::NAMES_SEARCHED_DIRECTLY {
            return self.declared.declares(name);
        }
        let by_name = self.names.get_or_insert_with(|| {
            let mut positions: Vec<usize> = (0..tools.len()).collect();
            positions
                .sort_unstable_by(|a, b| tools[*a].function.name.cmp(&tools[*b].function.name));
            positions.into_boxed_slice()
        });
        by_name
            .binary_search_by(|at| tools[*at].function.name.as_str().cmp(name))
            .is_ok()
    }

    fn push_call_events<'d>(
        &mut self,
        events: impl IntoIterator<Item = Event<'d>>,
        out: &mut Events<'d>,
    ) {
        for mut event in events {
            if let Event::ToolCallStart {
                index, id, name, ..
            } = &mut event
            {
                if self.format.call_id_source() == CallId::Header
                    && !self.given_ids.insert(id.clone())
                {
                    *id = self.ids.id(*index);
                    self.given_ids.insert(id.clone());
                }
                self.calls += 1;
                if !self.declared.tools().is_empty() && !self.declares(name) {
                    let unknown = Event::Malformed {
                        text: self.tokens.text(""),
                        why: MalformedReason::UnknownTool,
                    };
                    self.push_carried_out(unknown, out);
                }
            }
            self.push_carried_out(event, out);
        }
    }

    fn push_carried_out<'d>(&mut self, mut event: Event<'d>, out: &mut Events<'d>) {
        let Some(text) = event_text(&mut event) else {
            out.push(event);
            return;
        };
        if text.text.is_empty() {
            self.tokens.count(text);
            out.push(event);
            return;
        }
        let from = self.region.out;
        let to = from + text.text.len();
        self.region.out = to;
        if self.region.carried.is_empty() {
            self.tokens.count(text);
            out.push(event);
            return;
        }
        let (within, after): (Vec<_>, Vec<_>) = std::mem::take(&mut self.region.carried)
            .into_iter()
            .partition(|(at, _)| *at <= to);
        self.region.carried = after;
        if within.is_empty() {
            self.tokens.count(text);
            out.push(event);
            return;
        }
        let bytes = std::mem::take(&mut text.text);
        let mut cuts = Vec::with_capacity(within.len());
        let mut done = 0;
        for (at, marker) in within {
            let mut cut = at.saturating_sub(from).clamp(done, bytes.len());
            while !bytes.is_char_boundary(cut) {
                cut -= 1;
            }
            cuts.push((cut, marker));
            done = cut;
        }
        let is_call = matches!(
            event,
            Event::ToolCallStart { .. }
                | Event::ToolCallArguments { .. }
                | Event::ToolCallEnd { .. }
        );
        if is_call {
            let mut spliced = String::with_capacity(bytes.len());
            let mut done = 0;
            for (cut, marker) in cuts {
                spliced.push_str(&bytes[done..cut]);
                spliced.push_str(&marker);
                done = cut;
            }
            spliced.push_str(&bytes[done..]);
            if let Some(text) = event_text(&mut event) {
                text.text = Cow::Owned(spliced);
            }
            out.push(self.tokens.relabel(event));
            return;
        }
        let mut done = 0;
        for (cut, marker) in cuts {
            if cut > done {
                let piece = text_event_like(&event, part(&bytes, done..cut));
                out.push(self.tokens.relabel(piece));
            }
            out.push(Event::Dropped {
                text: self.tokens.text(marker),
                why: DropReason::Wrapper,
            });
            done = cut;
        }
        if done < bytes.len() {
            let piece = text_event_like(&event, part(&bytes, done..bytes.len()));
            out.push(self.tokens.relabel(piece));
        }
    }

    fn seed(&mut self, prompt: &str, out: &mut Events) {
        let Replay {
            state,
            at_turn_start,
            begun,
        } = self.format.replayed(prompt);
        self.at_turn_start =
            at_turn_start || (prompt.is_empty() && self.format.generated_opener.is_some());
        if state != self.state {
            self.enter(state, out);
        }
        self.stay.begun = begun;
    }

    fn cut_tag(&mut self, text: &str) -> bool {
        self.pending.is_none()
            && !self.call_holds_markers()
            && !self.quoted()
            && self.format.is_cut_tag(self.state, text, self.stay.begun)
    }

    fn drop_cut_tag(&mut self, text: String, closed: Closed, out: &mut Events) {
        self.end_stay(out);
        if self.emits() == Emits::Arguments {
            self.close_call(closed, "", out);
        }
        out.push(Event::Dropped {
            text: self.tokens.text(text),
            why: DropReason::Wrapper,
        });
    }

    fn end(&mut self, finish: EngineFinish, out: &mut Events) {
        let closed = if matches!(finish, EngineFinish::Stop) {
            Closed::Stop
        } else {
            Closed::Cut
        };
        let scanned = self.scanner.finish();
        self.run(&scanned, Some(closed), out);
        self.scanner.reclaim(scanned);
        self.end_stay(out);
        match self.emits() {
            Emits::Reasoning => out.push(Event::ReasoningEnd),
            Emits::Arguments => {
                self.close_call(closed, "", out);
            }
            Emits::Content | Emits::Wrapper => {}
        }
        self.state = 0;
        self.tokens.finish(out);
        let reason = match finish {
            EngineFinish::Stop => FinishReason::Stop,
            EngineFinish::Length => FinishReason::Length,
            EngineFinish::Abort => FinishReason::Abort,
            EngineFinish::Other(other) => FinishReason::Other(other),
        };
        out.push(Event::Finish {
            reason,
            tool_calls: self.calls,
            reasoning_tokens: if self.tokens.counting() {
                self.reasoning_tokens
            } else {
                0
            },
        });
    }
}

fn piece_text<'p>(format: &'p Format, piece: &'p Piece<'_>) -> &'p str {
    match piece {
        Piece::Text(text) => text,
        Piece::Marker(index) => format.terminal_text(*index),
    }
}

fn owned(scanned: &Scanned<'_>) -> Vec<Piece<'static>> {
    scanned.pieces().map(Piece::into_owned).collect()
}

fn ends_at_terminal(pieces: &[Piece<'_>], index: usize) -> bool {
    matches!(
        pieces.split_last(),
        Some((Piece::Marker(last), before))
            if *last == index && before.iter().all(|piece| matches!(piece, Piece::Text(_)))
    )
}

fn header_bytes(moved: Option<Pending>) -> Option<String> {
    moved.map(|moved| moved.call.into_header_bytes())
}

impl Engine {
    /// [`Parser::feed`] as an engine given no stop string reads: its one body, which the stop
    /// strings' own feed calls for what reads as without them, so its helpers keep one caller.
    #[inline(never)]
    fn feed_plain<'d>(&mut self, input: Input<'d>, out: &mut Events<'d>) -> Result<(), ParseError> {
        match input {
            Input::Prompt { text, .. } => {
                if self.stage != Stage::Fresh {
                    return Err(ParseError::Lifecycle(
                        "prompt after output began".to_string(),
                    ));
                }
                self.stage = Stage::Streaming;
                self.seed(text, out);
                Ok(())
            }
            Input::Delta { text, spans, .. } => {
                if self.stage == Stage::Ended {
                    return Err(ParseError::Lifecycle("delta after end".to_string()));
                }
                self.stage = Stage::Streaming;
                self.tokens.note(text, spans);
                // A delta that is text whole, with no header pending, is taken as the one piece
                // the scan would make of it, without the scan and the piece.
                if self.pending.is_none() && self.scanner.reads_as_text(text) {
                    if !text.is_empty() {
                        self.place_text(Cow::Borrowed(text), out);
                    }
                    return Ok(());
                }
                let scanned = self.scanner.feed(text);
                // One piece of text (after a held byte, or before one held now) is taken as
                // [`Self::place`] would take it, without the piece, like a delta read as text.
                match scanned.whole_text() {
                    Some(whole) if self.pending.is_none() => self.place_text(whole, out),
                    _ => self.run(&scanned, None, out),
                }
                self.scanner.reclaim(scanned);
                Ok(())
            }
            Input::End { finish } => {
                if self.stage == Stage::Ended {
                    return Err(ParseError::Lifecycle("end after end".to_string()));
                }
                self.stage = Stage::Ended;
                self.end(finish, out);
                Ok(())
            }
        }
    }
}

impl Parser for Engine {
    #[inline]
    fn feed<'d>(&mut self, input: Input<'d>, out: &mut Events<'d>) -> Result<(), ParseError> {
        if self.stops.is_some() {
            return self.feed_for_stops(input, out);
        }
        self.feed_plain(input, out)
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        formats::{glm, inkling, llama4, mistral, qwen3, xlam},
        input::TokenSpan,
        tagged::{Placement, Spelling},
        testing::{arguments_of, bytes, endings, malformed, weather_declared},
    };

    /// GLM's last call, its closing marker not written: the stop token that would end it is
    /// hidden by the stop decoder.
    const LAST_CALL: &str = concat!(
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
        "<arg_key>days</arg_key><arg_value>3</arg_value>"
    );

    fn ids() -> CallIds {
        CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex")
    }

    fn run(format: Format, output: &str, finish: EngineFinish) -> Vec<Event<'static>> {
        let mut engine = Engine::with_call_ids(Arc::new(format), weather_declared(), ids());
        let mut out = Events::new();
        for input in [
            Input::Delta {
                token_ids: &[],
                text: output,
                spans: &[],
            },
            Input::End { finish },
        ] {
            engine.feed(input, &mut out).expect("in order");
        }
        out.into_owned().drain()
    }

    fn run_after(format: Format, prompt: &str, output: &str) -> Vec<Event<'static>> {
        let mut engine = Engine::with_call_ids(Arc::new(format), weather_declared(), ids());
        let mut out = Events::new();
        for input in [
            Input::Prompt {
                token_ids: &[],
                text: prompt,
            },
            Input::Delta {
                token_ids: &[],
                text: output,
                spans: &[],
            },
            Input::End {
                finish: EngineFinish::Stop,
            },
        ] {
            engine.feed(input, &mut out).expect("in order");
        }
        out.into_owned().drain()
    }

    fn read_with(
        format: &Arc<Format>,
        declared: Declared,
        prompt: &str,
        pieces: &[&str],
    ) -> Vec<Event<'static>> {
        let mut engine = Engine::with_call_ids(Arc::clone(format), declared, ids());
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("the prompt");
        for piece in pieces {
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: piece,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("a delta");
        }
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("the end");
        out.into_owned().drain()
    }

    fn unknown_tool_at(events: &[Event]) -> Vec<usize> {
        events
            .iter()
            .enumerate()
            .filter_map(|(at, event)| {
                matches!(
                    event,
                    Event::Malformed {
                        why: MalformedReason::UnknownTool,
                        ..
                    }
                )
                .then_some(at)
            })
            .collect()
    }

    #[test]
    fn a_call_to_a_function_the_request_did_not_declare_is_announced_before_its_start_on_every_syntax(
    ) {
        type Written = fn(&str) -> String;
        let cases: [(&str, Format, &str, Written); 4] = [
            ("glm", glm(), "<|assistant|><think>", |name| {
                format!(
                    "</think>Sure.<tool_call>{name}<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
                )
            }),
            (
                "qwen3",
                qwen3(CallSyntax::Json),
                "<|im_start|>assistant\n",
                |name| {
                    format!(
                        "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{\"city\": \"Paris\"}}}}\n</tool_call>"
                    )
                },
            ),
            (
                "llama4",
                llama4(),
                "<|header_start|>assistant<|header_end|>\n\n",
                |name| format!("[{name}(city=\"Paris\")]"),
            ),
            ("mistral", mistral(), "[/INST]", |name| {
                format!(
                    "[TOOL_CALLS] [{{\"name\": \"{name}\", \"arguments\": {{\"city\": \"Paris\"}}, \"id\": \"call00000\"}}]"
                )
            }),
        ];
        for (table, format, prompt, written) in cases {
            let format = Arc::new(format);
            let declared_arguments = {
                let events = read_with(
                    &format,
                    weather_declared(),
                    prompt,
                    &[&written("get_weather")],
                );
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, Event::Malformed { .. })),
                    "{table}: a declared name: {events:?}"
                );
                arguments_of(&events, 0)
            };
            for name in ["fetch_weather", "get_wether"] {
                let output = written(name);
                let characters: Vec<&str> = output
                    .char_indices()
                    .map(|(at, character)| &output[at..at + character.len_utf8()])
                    .collect();
                let mut plans: Vec<Vec<&str>> = vec![vec![&output], characters];
                plans.extend(
                    (1..output.len())
                        .filter(|cut| output.is_char_boundary(*cut))
                        .map(|cut| vec![&output[..cut], &output[cut..]]),
                );
                for pieces in plans {
                    let events = read_with(&format, weather_declared(), prompt, &pieces);
                    let place = || format!("{table} {name} in {} pieces: {events:?}", pieces.len());
                    assert_eq!(bytes(&events), output, "{}", place());
                    let unknown = unknown_tool_at(&events);
                    let start = events
                        .iter()
                        .position(|event| {
                            matches!(event, Event::ToolCallStart { name: called, .. } if called == name)
                        })
                        .unwrap_or_else(|| panic!("{}", place()));
                    assert_eq!(unknown, [start - 1], "{}", place());
                    assert!(
                        matches!(&events[start - 1], Event::Malformed { text, .. } if text.text.is_empty()),
                        "{}",
                        place()
                    );
                    assert_eq!(
                        events
                            .iter()
                            .filter(|event| matches!(event, Event::Malformed { .. }))
                            .count(),
                        1,
                        "{}",
                        place()
                    );
                    assert_eq!(arguments_of(&events, 0), declared_arguments, "{}", place());
                    assert!(
                        matches!(events.last(), Some(Event::Finish { tool_calls: 1, .. })),
                        "{}",
                        place()
                    );
                }
            }
            let events = read_with(
                &format,
                Declared::of(&[]),
                prompt,
                &[&written("fetch_weather")],
            );
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, Event::Malformed { .. })),
                "{table}: no tools declared, nothing to announce: {events:?}"
            );
            assert!(matches!(
                events.last(),
                Some(Event::Finish { tool_calls: 1, .. })
            ));
        }
    }

    #[test]
    fn a_request_with_many_tools_has_them_indexed_once_and_every_name_found_by_the_index() {
        let count = Engine::NAMES_SEARCHED_DIRECTLY + 4;
        let tools: Vec<Tool> = (0..count)
            .rev()
            .map(|k| Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: format!("tool_{k:02}"),
                    description: None,
                    parameters: Some(
                        value!({"type": "object", "properties": {"city": {"type": "string"}}}),
                    ),
                    strict: None,
                    extra: Default::default(),
                },
            })
            .collect();
        let format = Arc::new(glm());
        let prompt = "<|assistant|><think>";
        let written = |name: &str| {
            format!(
                "</think>Sure.<tool_call>{name}<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
            )
        };
        for k in 0..count {
            let name = format!("tool_{k:02}");
            let events = read_with(&format, Declared::of(&tools), prompt, &[&written(&name)]);
            assert!(unknown_tool_at(&events).is_empty(), "{name}: {events:?}");
            assert!(matches!(
                events.last(),
                Some(Event::Finish { tool_calls: 1, .. })
            ));
        }
        for name in ["tool_1", "tool_015", "tool_99", "tool", "tool_000"] {
            let events = read_with(&format, Declared::of(&tools), prompt, &[&written(name)]);
            let start = events
                .iter()
                .position(|event| matches!(event, Event::ToolCallStart { .. }))
                .unwrap_or_else(|| panic!("{name:?}: the call starts: {events:?}"));
            assert_eq!(
                unknown_tool_at(&events),
                [start - 1],
                "{name:?}: {events:?}"
            );
        }
        let output = format!(
            "{}<tool_call>tool_19<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>",
            written("tool_03")
        );
        let events = read_with(&format, Declared::of(&tools), prompt, &[&output]);
        assert!(unknown_tool_at(&events).is_empty(), "{events:?}");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    fn calls(events: &[Event]) -> Vec<(String, Option<String>)> {
        let mut calls: Vec<(String, Option<String>)> = Vec::new();
        for event in events {
            match event {
                Event::ToolCallStart { .. } => calls.push((String::new(), None)),
                Event::ToolCallArguments { json, .. } => {
                    if let Some((arguments, _)) = calls.last_mut() {
                        arguments.push_str(json);
                    }
                }
                Event::ToolCallEnd { source, .. } => {
                    if let Some((_, end)) = calls.last_mut() {
                        *end = Some(source.text.to_string());
                    }
                }
                _ => {}
            }
        }
        calls
    }

    #[test]
    fn a_stop_closes_the_call_where_the_table_says_and_a_cut_stays_cut() {
        let closed = calls(&run(
            glm().closes_at_stop("call"),
            LAST_CALL,
            EngineFinish::Stop,
        ));
        assert_eq!(
            closed,
            [(
                r#"{"city": "Paris", "days": 3}"#.to_string(),
                Some(String::new())
            )]
        );
        for finish in [EngineFinish::Length, EngineFinish::Abort] {
            let events = run(glm().closes_at_stop("call"), LAST_CALL, finish);
            assert_eq!(
                calls(&events),
                [(
                    r#"{"city": "Paris", "days": 3"#.to_string(),
                    Some(String::new())
                )]
            );
            assert_eq!(bytes(&events), LAST_CALL);
        }
    }

    #[test]
    fn without_the_row_a_stop_ends_the_call_as_the_marker_would_and_says_so() {
        let events = run(glm(), LAST_CALL, EngineFinish::Stop);
        assert_eq!(
            calls(&events),
            [(
                r#"{"city": "Paris", "days": 3}"#.to_string(),
                Some(String::new())
            )]
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the one word");
        assert!(
            matches!(&events[at + 1], Event::ToolCallArguments { json, .. } if json == "}"),
            "{events:?}"
        );
        assert_eq!(bytes(&events), LAST_CALL);
        for finish in [EngineFinish::Length, EngineFinish::Abort] {
            let events = run(glm(), LAST_CALL, finish);
            assert_eq!(
                calls(&events),
                [(
                    r#"{"city": "Paris", "days": 3"#.to_string(),
                    Some(String::new())
                )]
            );
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::UnterminatedRegion)]
            );
        }
    }

    #[test]
    fn a_calls_end_says_who_ended_it() {
        let whole = format!("{LAST_CALL}</tool_call>");
        for finish in [EngineFinish::Stop, EngineFinish::Length] {
            let events = run(glm(), &whole, finish);
            assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        }
        let with_row = run(glm().closes_at_stop("call"), LAST_CALL, EngineFinish::Stop);
        assert_eq!(endings(&with_row), [(0, CallEnd::Closed)]);
        let stopped = run(glm(), LAST_CALL, EngineFinish::Stop);
        assert_eq!(endings(&stopped), [(0, CallEnd::Stop)]);
        assert_eq!(
            malformed(&stopped),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        for finish in [
            EngineFinish::Length,
            EngineFinish::Abort,
            EngineFinish::Other("content_filter".to_string()),
        ] {
            for format in [glm(), glm().closes_at_stop("call")] {
                let events = run(format, LAST_CALL, finish.clone());
                assert_eq!(endings(&events), [(0, CallEnd::Cut)], "{finish:?}");
            }
        }
        let two = format!("{whole}{LAST_CALL}");
        let events = run(glm(), &two, EngineFinish::Length);
        assert_eq!(endings(&events), [(0, CallEnd::Closed), (1, CallEnd::Cut)]);
        let events = run(glm(), &two, EngineFinish::Stop);
        assert_eq!(endings(&events), [(0, CallEnd::Closed), (1, CallEnd::Stop)]);
    }

    #[test]
    fn a_closing_marker_the_model_wrote_ends_the_call_with_or_without_the_row() {
        let output = format!("{LAST_CALL}</tool_call><tool_call>get_weather</tool_call>");
        let with_row = run(glm().closes_at_stop("call"), &output, EngineFinish::Stop);
        assert_eq!(with_row, run(glm(), &output, EngineFinish::Stop));
        assert_eq!(
            calls(&with_row),
            [
                (
                    r#"{"city": "Paris", "days": 3}"#.to_string(),
                    Some("</tool_call>".to_string())
                ),
                ("{}".to_string(), Some("</tool_call>".to_string())),
            ]
        );
        assert_eq!(bytes(&with_row), output);
    }

    #[test]
    fn a_stop_closes_the_call_as_its_closing_marker_would_wherever_it_stands() {
        for output in [
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
             <arg_key>days</arg_key><arg_value>2",
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
            "<tool_call>get_weather<arg_key>ci",
        ] {
            let stopped = run(glm().closes_at_stop("call"), output, EngineFinish::Stop);
            let marked = run(glm(), &format!("{output}</tool_call>"), EngineFinish::Stop);
            let without_end_bytes = |events: &[Event<'static>]| -> Vec<Event<'static>> {
                events
                    .iter()
                    .filter(|event| !matches!(event, Event::Dropped { .. }))
                    .map(|event| match event {
                        Event::ToolCallEnd { index, .. } => Event::ToolCallEnd {
                            index: *index,
                            source: Text::uncounted(""),
                            ended: CallEnd::Closed,
                        },
                        event => event.clone(),
                    })
                    .collect()
            };
            assert_eq!(
                without_end_bytes(&stopped),
                without_end_bytes(&marked),
                "{output:?}"
            );
            assert_eq!(bytes(&stopped), output);
        }
        let output = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Par";
        for format in [glm().closes_at_stop("call"), glm()] {
            let events = run(format, output, EngineFinish::Stop);
            assert_eq!(
                calls(&events),
                [(r#"{"city": "Par"}"#.to_string(), Some(String::new()))]
            );
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::OpenAtTheStop)]
            );
            assert_eq!(bytes(&events), output);
        }
        let marked = run(glm(), &format!("{output}</tool_call>"), EngineFinish::Stop);
        assert_eq!(
            calls(&marked),
            [(
                r#"{"city": "Par"}"#.to_string(),
                Some("</tool_call>".to_string())
            )]
        );
        assert_eq!(
            malformed(&marked),
            [(String::new(), MalformedReason::OpenAtTheMarker)]
        );
    }

    #[test]
    fn under_the_row_any_finish_but_stop_leaves_the_call_cut() {
        // A driver hands a stop sequence that matched inside the call over as `Other`: the row
        // does not take it for the stop token, and the call keeps what arrived, open.
        for finish in [
            EngineFinish::Other("stop".to_string()),
            EngineFinish::Length,
            EngineFinish::Abort,
        ] {
            let events = run(glm().closes_at_stop("call"), LAST_CALL, finish);
            assert_eq!(
                calls(&events),
                [(
                    r#"{"city": "Paris", "days": 3"#.to_string(),
                    Some(String::new())
                )]
            );
        }
    }

    fn muse(framing: bool) -> Format {
        let format = Format::new("muse")
            .terminal("thought", "to=self<|message|>")
            .terminal("answer", "to=user<|message|>")
            .terminal("eot", "<|eot|>")
            .terminal("eom", "<|eom|>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .transition("outside", "thought", "reasoning")
            .transition("outside", "answer", "content")
            .transition("reasoning", "eom", "outside")
            .transition("content", "eot", "outside")
            .transition("content", "eom", "outside");
        if framing {
            format.framing("outside")
        } else {
            format
        }
    }

    #[test]
    fn past_the_end_a_close_marker_that_holds_the_stop_ends_the_turn() {
        // A response template's close with the stop after it is one marker of its table.
        let read = |past_the_end: bool| {
            let format = Format::new("answer")
                .terminal("open", "<answer>")
                .terminal("close", "</answer><eos>")
                .state("outside", Emits::Content)
                .state("answer", Emits::Content)
                .transition("outside", "open", "answer")
                .transition("answer", "close", "outside")
                .framing("outside")
                .stop_tokens(["<eos>"]);
            let mut engine = Engine::with_call_ids(Arc::new(format), weather_declared(), ids());
            if past_the_end {
                engine = engine.past_the_end();
            }
            let mut out = Events::new();
            for input in [
                Input::Delta {
                    token_ids: &[],
                    text: "<answer>OK</answer><eos>tail",
                    spans: &[],
                },
                Input::End {
                    finish: EngineFinish::Length,
                },
            ] {
                engine.feed(input, &mut out).expect("in order");
            }
            let [content, ..] = kinds(&out.into_owned().drain());
            content
        };
        assert_eq!(read(false), "OK");
        assert_eq!(read(true), "OKtail");
    }

    fn kinds(events: &[Event]) -> [String; 4] {
        let mut kinds: [String; 4] = Default::default();
        for event in events {
            let (kind, text) = match event {
                Event::Content(text) => (0, text),
                Event::Reasoning(text) => (1, text),
                Event::Dropped {
                    text,
                    why: DropReason::Wrapper,
                } => (2, text),
                Event::Malformed { text, .. } => (3, text),
                _ => continue,
            };
            kinds[kind].push_str(&text.text);
        }
        kinds
    }

    #[test]
    fn a_framing_state_drops_its_text_and_its_rows_still_move_the_engine() {
        let output = " junk <|eom|>to=self<|message|>Plan.<|eom|><|start|>assistant \
                      to=user<|message|>It is sunny.<|eot|> after";
        for finish in [
            EngineFinish::Stop,
            EngineFinish::Length,
            EngineFinish::Abort,
        ] {
            let events = run(muse(true), output, finish.clone());
            let [content, reasoning, dropped, malformed] = kinds(&events);
            assert_eq!(content, "It is sunny.", "{finish:?}");
            assert_eq!(reasoning, "Plan.", "{finish:?}");
            assert_eq!(
                dropped,
                " junk <|eom|>to=self<|message|><|eom|><|start|>assistant to=user<|message|>\
                 <|eot|> after",
                "{finish:?}: the text outside, a terminal with no row there and the markers"
            );
            assert_eq!(malformed, "", "{finish:?}");
            assert_eq!(bytes(&events), output);
            let [content, ..] = kinds(&run(muse(false), output, finish.clone()));
            assert_eq!(
                content, " junk <|eom|><|start|>assistant It is sunny. after",
                "{finish:?}"
            );
        }
    }

    #[test]
    fn a_quote_in_framing_text_moves_no_json_answer_state() {
        let output = "junk \"to=user<|message|>{\"ok\":true}<|eot|>";
        for cut in 0..=output.len() {
            let mut engine = Engine::new(muse(true), weather_declared()).reads_json_answer();
            let mut out = Events::new();
            for piece in [&output[..cut], &output[cut..]] {
                if piece.is_empty() {
                    continue;
                }
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: piece,
                            spans: &[],
                        },
                        &mut out,
                    )
                    .expect("delta");
            }
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
            let events = out.into_owned().drain();
            let [content, reasoning, dropped, malformed] = kinds(&events);
            assert_eq!(content, "{\"ok\":true}", "cut at {cut}");
            assert_eq!(dropped, "junk \"to=user<|message|><|eot|>", "cut at {cut}");
            assert_eq!(
                [reasoning.as_str(), malformed.as_str()],
                ["", ""],
                "cut at {cut}"
            );
            assert_eq!(bytes(&events), output, "cut at {cut}");
        }
    }

    #[test]
    fn what_the_scanner_held_in_a_framing_state_is_dropped_at_every_finish() {
        for (output, held) in [
            (
                "to=self<|message|>Plan.<|eom|><|start|>assistant to=us",
                "to=us",
            ),
            ("to=user<|message|>Hi<|eot|>to=", "to="),
        ] {
            for finish in [
                EngineFinish::Stop,
                EngineFinish::Length,
                EngineFinish::Abort,
                EngineFinish::Other("stop_sequence".to_string()),
            ] {
                let events = run(muse(true), output, finish.clone());
                let [_, _, dropped, malformed] = kinds(&events);
                assert!(
                    dropped.ends_with(held),
                    "{output:?} {finish:?}: {dropped:?}"
                );
                assert_eq!(malformed, "", "{output:?} {finish:?}");
                assert_eq!(bytes(&events), output);
            }
        }
    }

    #[test]
    fn prose_between_two_calls_keeps_the_models_whitespace_between_its_words() {
        let format = Format::new("block")
            .terminal("calls_open", "<calls>")
            .terminal("calls_close", "</calls>")
            .terminal("call_open", "<call>")
            .terminal("call_close", "</call>")
            .state("content", Emits::Content)
            .state("calls", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .transition("content", "calls_open", "calls")
            .transition("calls", "call_open", "call")
            .transition("call", "call_close", "calls")
            .transition("calls", "calls_close", "content")
            .calls(CallSyntax::Json);
        let call = |city: &str| {
            format!(
                "<call>{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"{city}\"}}}}</call>"
            )
        };
        let output = format!(
            "<calls>\n{}\n and also this one \n{}\n</calls>",
            call("Paris"),
            call("Rome")
        );
        let [content, _, dropped, malformed] = same_at_every_cut(&format, "", &output);
        assert_eq!(
            [content.as_str(), malformed.as_str()],
            ["", "and also this one"]
        );
        assert_eq!(
            dropped,
            "<calls>\n<call></call>\n  \n<call></call>\n</calls>"
        );
        let events = run(format, &output, EngineFinish::Stop);
        assert_eq!(
            wrapping_words(&events, MalformedReason::TextBetweenCalls),
            ["and", " also", " this", " one"]
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::ToolCallStart { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn text_after_a_calls_object_keeps_the_models_whitespace_between_its_words() {
        let format = qwen3(CallSyntax::Json);
        let object = "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}";
        let output = format!("<tool_call>\n{object}\nplease note this and that\n</tool_call>");
        let [content, _, dropped, malformed] = same_at_every_cut(&format, "", &output);
        assert_eq!(
            [content.as_str(), malformed.as_str()],
            ["", "please note this and that"]
        );
        assert_eq!(dropped, "<tool_call>\n\n</tool_call>");
        let events = run(format.clone(), &output, EngineFinish::Stop);
        assert_eq!(
            wrapping_words(&events, MalformedReason::TextAfterTheArguments),
            ["please", " note", " this", " and", " that"]
        );
        let separated = format.clone().ignores("sep", "|");
        let output = format!("<tool_call>\n{object}\nplease | note |\n</tool_call>");
        let [_, _, dropped, malformed] = same_at_every_cut(&separated, "", &output);
        assert_eq!(
            [dropped.as_str(), malformed.as_str()],
            ["<tool_call>\n| |\n</tool_call>", "please  note"]
        );
        let events = run(separated, &output, EngineFinish::Stop);
        let end = events
            .iter()
            .position(|event| matches!(event, Event::ToolCallEnd { .. }))
            .expect("the call's end");
        let after_the_call: Vec<(bool, &str)> = events[end + 1..]
            .iter()
            .filter_map(|event| match event {
                Event::Dropped { text, .. } => Some((false, &*text.text)),
                Event::Malformed { text, .. } => Some((true, &*text.text)),
                _ => None,
            })
            .collect();
        assert_eq!(
            after_the_call,
            [
                (false, "\n"),
                (true, "please"),
                (true, " "),
                (false, "|"),
                (true, " note"),
                (false, " "),
                (false, "|"),
                (false, "\n"),
                (false, "</tool_call>"),
            ]
        );
        let events = run(
            format,
            &format!("<tool_call>\n{object}\nplease note "),
            EngineFinish::Length,
        );
        assert_eq!(
            wrapping_words(&events, MalformedReason::TextAfterTheArguments),
            ["please", " note"]
        );
        let [_, _, dropped, _] = kinds(&events);
        assert_eq!(dropped, "<tool_call>\n ");
    }

    fn wrapping_words(events: &[Event], why: MalformedReason) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why: reason } if *reason == why => {
                    Some(text.text.to_string())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_framing_wrapper_state_drops_what_it_would_report() {
        let wrapped = |framing: bool| {
            let format = Format::new("wrapped")
                .terminal("open", "<a>")
                .terminal("close", "</a>")
                .state("between", Emits::Wrapper)
                .state("inside", Emits::Content)
                .transition("between", "open", "inside")
                .transition("inside", "close", "between");
            if framing {
                format.framing("between")
            } else {
                format
            }
        };
        let output = "x <a>kept</a> y";
        let [content, _, dropped, malformed] =
            kinds(&run(wrapped(true), output, EngineFinish::Stop));
        assert_eq!(
            [content, dropped, malformed],
            ["kept".to_string(), "x <a></a> y".to_string(), String::new()]
        );
        let [_, _, _, malformed] = kinds(&run(wrapped(false), output, EngineFinish::Stop));
        assert_eq!(
            malformed, "xy",
            "without the row the wrapping's text is reported"
        );
    }

    fn gemma_turn() -> Format {
        Format::new("gemma turn")
            .terminal("think_open", "<|channel>thought\n")
            .terminal("think_close", "<channel|>")
            .terminal("call_open", "<|tool_call>")
            .terminal("call_close", "<tool_call|>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "call")
            .transition("call", "call_close", "content")
            .calls(CallSyntax::Gemma(gemma::Spelling::GEMMA4))
            .turn_anchor("<|turn>model\n")
            .turn_anchor("<tool_response|>")
    }

    #[test]
    fn the_turn_starts_after_the_last_anchor() {
        let prompt = "<|turn>user\nWeather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{\
                      city:<|\"|>Paris<|\"|>}<tool_call|><|tool_response>response:get_weather{\
                      temp:20}<tool_response|><|channel>thought\n";
        let events = run_after(gemma_turn(), prompt, "It is warm.<channel|>20 degrees.");
        assert_eq!(events.first(), Some(&Event::ReasoningStart));
        let [content, reasoning, ..] = kinds(&events);
        assert_eq!([content, reasoning], ["20 degrees.", "It is warm."]);
        let later = "<|turn>model\n<|channel>thought\nPlan<turn|>\n<|turn>user\nAgain<turn|>\n\
                     <|turn>model\n";
        let [content, reasoning, ..] = kinds(&run_after(gemma_turn(), later, "Hello."));
        assert_eq!([content, reasoning], ["Hello.", ""]);
    }

    #[test]
    fn a_prompt_without_an_anchor_replays_nothing() {
        // The prompt opens a thought but holds no anchor: the output starts in the first state.
        let [content, reasoning, ..] =
            kinds(&run_after(gemma_turn(), "<|channel>thought\n", "Hello."));
        assert_eq!([content, reasoning], ["Hello.", ""]);
    }

    #[test]
    fn the_output_starts_in_the_state_its_anchor_names() {
        let distill = || {
            Format::new("r1 distill")
                .terminal("think_close", "</think>")
                .state("content", Emits::Content)
                .state("reasoning", Emits::Reasoning)
                .transition("reasoning", "think_close", "content")
                .turn_anchor_starting_in("<\u{ff5c}Assistant\u{ff5c}><think>\n", "reasoning")
        };
        let prompt = "<\u{ff5c}User\u{ff5c}>2+2?<\u{ff5c}Assistant\u{ff5c}><think>\n";
        let events = run_after(distill(), prompt, "Four.</think>\n\n4");
        assert_eq!(events.first(), Some(&Event::ReasoningStart));
        let [content, reasoning, ..] = kinds(&events);
        assert_eq!([content, reasoning], ["\n\n4", "Four."]);
    }

    fn ernie() -> Format {
        Format::new("ernie")
            .terminal("think_open", "<think>")
            .terminal("think_close", "</think>")
            .terminal("answer_open", "<response>\n")
            .terminal("answer_close", "</response>")
            .terminal("call_open", "<tool_call>")
            .terminal("call_close", "</tool_call>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "think_open", "reasoning")
            .transition("reasoning", "think_close", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "answer_close", "outside")
            .transition("outside", "call_open", "call")
            .transition("call", "call_close", "outside")
            .calls(CallSyntax::Json)
            .framing("outside")
            .turn_anchor("Assistant:")
            .starts_in("reasoning")
    }

    #[test]
    fn a_turn_that_starts_with_text_starts_in_the_start_rows_state() {
        let events = run_after(
            ernie(),
            "User: Weather?\nAssistant:",
            "Let me think.\n</think>\n<response>\nIt is sunny.\n</response>",
        );
        assert_eq!(events.first(), Some(&Event::ReasoningStart));
        let [content, reasoning, ..] = kinds(&events);
        assert_eq!([content, reasoning], ["It is sunny.\n", "Let me think.\n"]);
    }

    #[test]
    fn a_terminal_into_another_state_wins_at_the_first_byte() {
        let [content, reasoning, ..] = kinds(&run_after(
            ernie(),
            "Assistant:",
            "<response>\nHello!\n</response>",
        ));
        assert_eq!([content, reasoning], ["Hello!\n", ""]);
        let events = run_after(
            ernie(),
            "Assistant:",
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>",
        );
        assert!(!events
            .iter()
            .any(|event| matches!(event, Event::ReasoningStart)));
        assert_eq!(calls(&events).len(), 1);
    }

    #[test]
    fn a_terminal_into_the_start_state_is_its_text_at_the_first_byte() {
        let [_, reasoning, ..] = kinds(&run_after(
            ernie(),
            "Assistant:",
            "<think>\nPlan.\n</think>\n<response>\nHi\n</response>",
        ));
        assert_eq!(reasoning, "<think>\nPlan.\n");
        let events = run_after(
            ernie(),
            "Assistant:",
            "</think>\n<response>\nHi\n</response>",
        );
        assert_eq!(
            events[..3],
            [
                Event::ReasoningStart,
                Event::Dropped {
                    text: Text::uncounted("</think>"),
                    why: DropReason::Wrapper,
                },
                Event::ReasoningEnd,
            ]
        );
        let [content, reasoning, ..] = kinds(&run_after(
            ernie(),
            "Assistant:",
            "<response>\nHi\n</response><think>More.</think>",
        ));
        assert_eq!([content, reasoning], ["Hi\n", "More."]);
    }

    #[test]
    fn a_terminal_with_no_row_is_the_states_text_and_content_says_so() {
        let events = run_after(
            ernie(),
            "Assistant:",
            "<think>Plan <think>more</think>\n<response>\nHi<response>\nthere</response></response>",
        );
        let [content, reasoning, dropped, malformed] = kinds(&events);
        assert_eq!(content, "Hi<response>\nthere");
        assert_eq!(reasoning, "<think>Plan <think>more");
        assert_eq!(dropped, "</think>\n<response>\n</response></response>");
        assert_eq!(malformed, "");
        let said: Vec<usize> = events
            .iter()
            .enumerate()
            .filter_map(|(at, event)| match event {
                Event::Malformed { text, why } => {
                    assert_eq!(*why, MalformedReason::MarkerOutOfPlace, "{event:?}");
                    assert!(text.text.is_empty(), "{event:?}");
                    Some(at)
                }
                _ => None,
            })
            .collect();
        let [at] = said[..] else {
            panic!("one event of no bytes, not {said:?}: {events:?}");
        };
        assert!(
            matches!(&events[at + 1], Event::Content(text) if text.text.starts_with("<response>\n")),
            "{events:?}"
        );
        let variant = run_after(
            ernie().without_reasoning(),
            "Assistant:",
            "<think>Plan <think>more</think>\n<response>\nHi<response>\nthere</response></response>",
        );
        assert_eq!(
            variant
                .iter()
                .filter(|event| matches!(event, Event::Malformed { .. }))
                .count(),
            1,
            "{variant:?}"
        );
        let variant = run_after(
            ernie().without_reasoning(),
            "Assistant:",
            "<think>\nPlan.\n</think>\n<response>\nHi\n</response>",
        );
        assert!(
            !variant
                .iter()
                .any(|event| matches!(event, Event::Malformed { .. })),
            "{variant:?}"
        );
    }

    #[test]
    fn the_run_a_trimmed_stay_holds_comes_out_before_the_event_for_a_marker_with_no_row() {
        let events = run_after(gemma_trimmed(), "<|turn>model\n", "Hi \n<channel|>there");
        let [content, reasoning, dropped, malformed] = kinds(&events);
        assert_eq!(content, "Hi \n<channel|>there");
        assert_eq!([reasoning, dropped, malformed], ["", "", ""]);
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the event of no bytes");
        assert!(
            matches!(&events[at - 1], Event::Content(text) if text.text.ends_with(" \n")),
            "{events:?}"
        );
        assert!(
            matches!(&events[at + 1], Event::Content(text) if text.text.starts_with("<channel|>")),
            "{events:?}"
        );
    }

    #[test]
    fn the_prompt_decides_the_start_when_it_writes_the_turns_first_byte() {
        // The generation prompt ends with a space after the anchor: the thought starts there, so
        // the answer's marker in the output is the thought's text.
        let [content, reasoning, ..] = kinds(&run_after(
            ernie(),
            "Assistant: ",
            "<response>\nHi\n</response>",
        ));
        assert_eq!([content, reasoning], ["", "<response>\nHi\n</response>"]);
        let named = || {
            ernie()
                .terminal("thought_anchor", "Thinking:")
                .turn_anchor_starting_in("Answer:", "content")
        };
        let [content, reasoning, ..] = kinds(&run_after(named(), "Answer:", "Hi"));
        assert_eq!([content, reasoning], ["Hi", ""]);
    }

    #[test]
    fn a_held_first_piece_decides_once_it_is_known() {
        for (pieces, expected) in [
            (["<resp", "onse>\nHi"], ["Hi", ""]),
            (["<resp", "ite"], ["", "<respite"]),
        ] {
            let mut engine = Engine::new(ernie(), weather_declared());
            let mut out = Events::new();
            for piece in pieces {
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: piece,
                            spans: &[],
                        },
                        &mut out,
                    )
                    .expect("delta");
            }
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
            let [content, reasoning, ..] = kinds(&out.drain());
            assert_eq!([content, reasoning], expected, "{pieces:?}");
        }
    }

    fn gemma_trimmed() -> Format {
        gemma_turn()
            .terminal("response_open", "<|tool_response>")
            .transition("content", "response_open", "content")
            .trims("content")
            .trims("reasoning")
    }

    fn trimmed_space(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::Whitespace,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn same_at_every_cut(format: &Format, prompt: &str, output: &str) -> [String; 4] {
        let replay = |cuts: &[usize]| {
            let mut engine = Engine::new(format.clone(), weather_declared());
            let mut out = Events::new();
            engine
                .feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: prompt,
                    },
                    &mut out,
                )
                .expect("prompt");
            let mut from = 0;
            for &cut in cuts.iter().chain(std::iter::once(&output.len())) {
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: &output[from..cut],
                            spans: &[],
                        },
                        &mut out,
                    )
                    .expect("delta");
                from = cut;
            }
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
            let events = out.into_owned().drain();
            assert_eq!(bytes(&events), output, "{cuts:?}");
            (kinds(&events), trimmed_space(&events), bytes(&events))
        };
        let whole = replay(&[]);
        let starts: Vec<usize> = output.char_indices().map(|(at, _)| at).skip(1).collect();
        for cut in &starts {
            assert_eq!(replay(&[*cut]), whole, "{output:?} cut at {cut}");
        }
        assert_eq!(replay(&starts), whole, "{output:?} character by character");
        whole.0
    }

    #[test]
    fn a_trimmed_stay_drops_the_whitespace_at_its_edges_and_keeps_the_rest() {
        let format = gemma_trimmed();
        let [content, reasoning, ..] = same_at_every_cut(
            &format,
            "<|turn>model\n",
            "<|channel>thought\n The user\n wants  the weather. \n<channel|>\n\nIt is\n\nsunny. ",
        );
        assert_eq!(
            [content, reasoning],
            ["It is\n\nsunny.", "The user\n wants  the weather."]
        );
        let events = run_after(format, "<|turn>model\n", "\n\nIt is sunny.\n\n");
        assert_eq!(trimmed_space(&events), "\n\n\n\n");
    }

    #[test]
    fn whitespace_is_what_pythons_strip_removes() {
        let [content, ..] = same_at_every_cut(
            &gemma_trimmed(),
            "",
            "\u{a0}\u{1c}Hi\u{2003}there\u{2003}\u{1f}",
        );
        assert_eq!(content, "Hi\u{2003}there");
        let [content, ..] = kinds(&run(
            gemma_trimmed(),
            "\u{200b}Hi\u{200b}",
            EngineFinish::Stop,
        ));
        assert_eq!(content, "\u{200b}Hi\u{200b}");
        // Python's whitespace, recorded from Python 3.12: the code points `str.isspace` takes.
        let python: Vec<u32> = [
            0x09..=0x0d,
            0x1c..=0x20,
            0x85..=0x85,
            0xa0..=0xa0,
            0x1680..=0x1680,
            0x2000..=0x200a,
            0x2028..=0x2029,
            0x202f..=0x202f,
            0x205f..=0x205f,
            0x3000..=0x3000,
        ]
        .into_iter()
        .flatten()
        .collect();
        let ours: Vec<u32> = (0..=0x10ffff)
            .filter_map(char::from_u32)
            .filter(|&c| is_strip_space(c))
            .map(u32::from)
            .collect();
        assert_eq!(ours, python);
    }

    #[test]
    fn each_stay_is_trimmed_on_its_own() {
        let [content, ..] = same_at_every_cut(
            &gemma_trimmed(),
            "<|turn>model\n",
            "Hi <|tool_response> there\n",
        );
        assert_eq!(content, "Hithere");
        let events = run(
            gemma_trimmed(),
            "Let me check.\n<|tool_call>call:get_weather{\
             city:<|\"|>Paris<|\"|>}<tool_call|>\n Done. ",
            EngineFinish::Stop,
        );
        let [content, ..] = kinds(&events);
        assert_eq!(content, "Let me check.Done.");
        assert_eq!(trimmed_space(&events), "\n\n  ");
    }

    #[test]
    fn a_stay_the_prompt_began_keeps_its_leading_whitespace() {
        let prompt = "<|turn>model\n<|channel>thought\nI think";
        let [_, reasoning, ..] = same_at_every_cut(&gemma_trimmed(), prompt, " more. <channel|>");
        assert_eq!(reasoning, " more.");
        let blank = "<|turn>model\n<|channel>thought\n  ";
        let [_, reasoning, ..] = same_at_every_cut(&gemma_trimmed(), blank, " more. <channel|>");
        assert_eq!(reasoning, "more.");
    }

    #[test]
    fn an_ignored_terminal_keeps_its_place_in_a_held_run() {
        let format = || {
            Format::new("separated")
                .terminal("open", "<a>")
                .ignores("separator", "|")
                .state("content", Emits::Content)
                .trims("content")
        };
        for (output, content, dropped) in [
            ("Hi | there |", "Hi  there", "||"),
            ("Hi |", "Hi", "|"),
            ("| Hi", "Hi", "|"),
        ] {
            let events = run(format(), output, EngineFinish::Stop);
            let [shown, _, wrapping, _] = kinds(&events);
            assert_eq!(
                [shown.as_str(), wrapping.as_str()],
                [content, dropped],
                "{output:?}"
            );
            assert_eq!(bytes(&events), output);
        }
    }

    #[test]
    fn a_content_stays_lead_is_content_before_text_and_the_templates_spacing_otherwise() {
        let format = qwen3(CallSyntax::Json);
        let call = |city: &str| {
            format!(
                "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"{city}\"}}}}\n\
                 </tool_call>"
            )
        };
        let output = format!(
            "<think>\nplan\n</think>\n\n{}\n{}",
            call("Paris"),
            call("Rome")
        );
        let [content, reasoning, ..] = same_at_every_cut(&format, "", &output);
        assert_eq!([content.as_str(), reasoning.as_str()], ["", "\nplan\n"]);
        assert_eq!(
            trimmed_space(&run(format.clone(), &output, EngineFinish::Stop)),
            "\n\n\n"
        );
        let output = format!(
            "<think>\nplan\n</think>\n\nSure.\n{}\n Done.",
            call("Paris")
        );
        let [content, ..] = same_at_every_cut(&format, "", &output);
        assert_eq!(content, "\n\nSure.\n\n Done.");
        assert_eq!(
            trimmed_space(&run(format.clone(), &output, EngineFinish::Stop)),
            ""
        );
        let output = "<think>\nplan\n</think>\n\n";
        let [content, ..] = same_at_every_cut(&format, "", output);
        assert_eq!(content, "");
        assert_eq!(
            trimmed_space(&run(format.clone(), output, EngineFinish::Stop)),
            "\n\n"
        );
        let output = "<think>\na\n</think>\n\n<think>\nb\n</think>\n";
        let [content, reasoning, ..] = same_at_every_cut(&format, "", output);
        assert_eq!([content.as_str(), reasoning.as_str()], ["", "\na\n\nb\n"]);
        assert_eq!(
            trimmed_space(&run(format.clone(), output, EngineFinish::Stop)),
            "\n\n\n"
        );
        let output = format!("\n{}", call("Paris"));
        let [content, ..] = same_at_every_cut(&format, "<|im_start|>assistant\n", &output);
        assert_eq!(content, "");
        let [content, ..] = same_at_every_cut(&format, "<|im_start|>assistant\nSure,", &output);
        assert_eq!(content, "\n");
    }

    #[test]
    fn a_kept_content_state_shows_whitespace_alone_as_written() {
        let output = "<think>\nplan\n</think>\n\n";
        let kept = qwen3(CallSyntax::Json).keeps("content");
        let [content, reasoning, ..] = same_at_every_cut(&kept, "", output);
        assert_eq!([content.as_str(), reasoning.as_str()], ["\n\n", "\nplan\n"]);
        assert_eq!(trimmed_space(&run(kept, output, EngineFinish::Stop)), "");
        let [content, ..] = same_at_every_cut(&qwen3(CallSyntax::Json), "", output);
        assert_eq!(content, "");
    }

    #[test]
    fn a_held_lead_leaves_no_content_delta_before_a_call_and_leaves_with_the_text_after_it() {
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>";
        let deltas = |pieces: &[&str]| -> Vec<String> {
            let mut engine = Engine::new(qwen3(CallSyntax::Json), weather_declared());
            let mut out = Events::new();
            let mut deltas = Vec::new();
            for piece in pieces {
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: piece,
                            spans: &[],
                        },
                        &mut out,
                    )
                    .expect("delta");
                let [content, ..] = kinds(&out.drain());
                deltas.push(content);
            }
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
            let [content, ..] = kinds(&out.drain());
            deltas.push(content);
            deltas.retain(|delta| !delta.is_empty());
            deltas
        };
        assert_eq!(
            deltas(&["<think>", "\nplan\n", "</think>", "\n", "\n", call, "\n", call]),
            Vec::<String>::new()
        );
        assert_eq!(
            deltas(&[
                "<think>", "\nplan\n", "</think>", "\n\n", "Sure", ".\n", call, "\n", "Done."
            ]),
            ["\n\nSure", ".\n", "\nDone."]
        );
        assert_eq!(
            deltas(&["<think>", "\nplan\n", "</think>", "\n\n"]),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_shown_marker_is_text_the_lead_before_it_and_the_whitespace_after_it_belong_to() {
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>";
        let output = format!("<think>\nplan\n</think>\n\n{call}");
        let format = qwen3(CallSyntax::Json).without_reasoning();
        let [content, reasoning, ..] = same_at_every_cut(&format, "", &output);
        assert_eq!(
            [content.as_str(), reasoning.as_str()],
            ["<think>\nplan\n</think>\n\n", ""]
        );
        assert_eq!(trimmed_space(&run(format, &output, EngineFinish::Stop)), "");
        let format = qwen3(CallSyntax::Json).without_calls();
        let [content, reasoning, ..] = same_at_every_cut(&format, "", &output);
        assert_eq!(
            [content.as_str(), reasoning.as_str()],
            [format!("\n\n{call}").as_str(), "\nplan\n"]
        );
        assert_eq!(trimmed_space(&run(format, &output, EngineFinish::Stop)), "");
    }

    #[test]
    fn an_ignored_terminal_in_a_held_lead_keeps_its_place_and_the_leads_tokens_are_counted() {
        let format = || {
            Format::new("led")
                .terminal("open", "<a>")
                .terminal("close", "</a>")
                .ignores("separator", "|")
                .state("content", Emits::Content)
                .state("call", Emits::Arguments)
                .transition("content", "open", "call")
                .transition("call", "close", "content")
                .calls(CallSyntax::Json)
        };
        let call = "<a>{\"name\": \"get_weather\", \"arguments\": {}}</a>";
        for (output, content, dropped) in [
            (format!("\n|\n{call}"), "", "|<a></a>"),
            (format!("\n|\nHi{call}"), "\n\nHi", "|<a></a>"),
        ] {
            let events = run(format(), &output, EngineFinish::Stop);
            let [shown, _, wrapping, _] = kinds(&events);
            assert_eq!(
                [shown.as_str(), wrapping.as_str()],
                [content, dropped],
                "{output:?}"
            );
            assert_eq!(bytes(&events), output, "{output:?}");
        }
        let tokens = [
            "\n",
            "|",
            "\n",
            "<a>",
            "{\"name\": \"get_weather\", ",
            "\"arguments\": {}}",
            "</a>",
        ];
        let text: String = tokens.concat();
        let mut at = 0;
        let spans: Vec<TokenSpan> = tokens
            .iter()
            .map(|token| {
                let span = TokenSpan {
                    token_id: 0,
                    start: at,
                    end: at + token.len(),
                    continued: false,
                };
                at += token.len();
                span
            })
            .collect();
        let mut engine = Engine::new(format(), weather_declared());
        let mut out = Events::new();
        engine
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: &text,
                    spans: &spans,
                },
                &mut out,
            )
            .expect("delta");
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("end");
        let events = out.drain();
        let lead: Vec<(String, Option<u32>)> = events
            .iter()
            .take(3)
            .filter_map(|event| match event {
                Event::Dropped { text, .. } => Some((text.text.to_string(), text.tokens)),
                _ => None,
            })
            .collect();
        assert_eq!(
            lead,
            [
                ("\n".to_string(), Some(1)),
                ("|".to_string(), Some(1)),
                ("\n".to_string(), Some(1)),
            ]
        );
        let counted: u32 = events
            .iter()
            .filter_map(|event| match event {
                Event::Content(text) | Event::Reasoning(text) => text.tokens,
                Event::Dropped { text, .. } | Event::Malformed { text, .. } => text.tokens,
                Event::ToolCallStart { source, .. }
                | Event::ToolCallArguments { source, .. }
                | Event::ToolCallEnd { source, .. } => source.tokens,
                Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => None,
            })
            .sum();
        assert_eq!(counted, tokens.len() as u32, "{events:?}");
    }

    #[test]
    fn an_ignored_terminal_inside_a_held_call_keeps_its_place() {
        let prompt = "<|message_model|>";
        let held = concat!(
            "get_<|content_model_end_sampling|>weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
        );
        let whole = run_after(inkling(), prompt, held);
        assert_eq!(bytes(&whole), held);
        assert_eq!(
            calls(&whole),
            [(r#"{"city":"Paris"}"#.to_string(), Some("}".to_string()))]
        );
        let [_, _, wrapping, malformed] = kinds(&whole);
        assert!(
            wrapping.contains("<|content_model_end_sampling|>"),
            "{whole:?}"
        );
        assert_eq!(malformed, "");
        for cut in (1..held.len()).filter(|&cut| held.is_char_boundary(cut)) {
            let mut engine = Engine::new(inkling(), weather_declared());
            let mut out = Events::new();
            for input in [
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                Input::Delta {
                    token_ids: &[],
                    text: &held[..cut],
                    spans: &[],
                },
                Input::Delta {
                    token_ids: &[],
                    text: &held[cut..],
                    spans: &[],
                },
                Input::End {
                    finish: EngineFinish::Stop,
                },
            ] {
                engine.feed(input, &mut out).expect("in order");
            }
            let events = out.drain();
            assert_eq!(bytes(&events), held, "cut at {cut}");
            assert_eq!(calls(&events), calls(&whole), "cut at {cut}");
        }
        let unheld = "<|content_text|>Hi<|content_model_end_sampling|> there<|end_message|>";
        let events = run_after(inkling(), prompt, unheld);
        assert_eq!(bytes(&events), unheld);
        let [content, _, wrapping, _] = kinds(&events);
        assert_eq!(content, "Hi there");
        assert_eq!(
            wrapping,
            "<|content_text|><|content_model_end_sampling|><|end_message|>"
        );
        let list = xlam().ignores("sep", "|");
        let events = run(list, "[|Sure, done", EngineFinish::Stop);
        assert_eq!(bytes(&events), "[|Sure, done");
        let [content, _, wrapping, _] = kinds(&events);
        assert_eq!(content, "[Sure, done");
        assert_eq!(wrapping, "|");
        assert!(
            events.iter().any(|event| matches!(
                event,
                Event::Dropped { text, why: DropReason::Wrapper } if text.text == "|"
            )),
            "{events:?}"
        );
    }

    #[test]
    fn the_whitespace_after_a_regions_last_call_keeps_its_place_among_ignored_terminals_and_counts_once(
    ) {
        let output = "<tool_call>\n<function=f>\n</function>\n|\n</tool_call>after";
        let format =
            || qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine)).ignores("sep", "|");
        let char_spans = |text: &str| -> Vec<TokenSpan> {
            text.char_indices()
                .map(|(at, c)| TokenSpan {
                    token_id: 0,
                    start: at,
                    end: at + c.len_utf8(),
                    continued: false,
                })
                .collect()
        };
        let read = |pieces: &[&str]| -> Vec<Event<'static>> {
            let spans: Vec<Vec<TokenSpan>> = pieces.iter().map(|piece| char_spans(piece)).collect();
            let mut engine = Engine::new(format(), weather_declared());
            let mut out = Events::new();
            for (piece, spans) in pieces.iter().zip(&spans) {
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: piece,
                            spans,
                        },
                        &mut out,
                    )
                    .expect("delta");
            }
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("end");
            out.into_owned().drain()
        };
        let after_the_call = |events: &[Event]| -> (Vec<(String, Option<u32>)>, String) {
            let end = events
                .iter()
                .position(|event| matches!(event, Event::ToolCallEnd { .. }))
                .expect("the call's end");
            let mut dropped = Vec::new();
            let mut content = String::new();
            for event in &events[end + 1..] {
                match event {
                    Event::Dropped { text, .. } => {
                        dropped.push((text.text.to_string(), text.tokens));
                    }
                    Event::Content(text) => content.push_str(&text.text),
                    Event::Finish { .. } => {}
                    other => panic!("after the call: {other:?}"),
                }
            }
            (dropped, content)
        };
        let counted = |events: &[Event]| -> u32 {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Content(text) | Event::Reasoning(text) => text.tokens,
                    Event::Dropped { text, .. } | Event::Malformed { text, .. } => text.tokens,
                    Event::ToolCallStart { source, .. }
                    | Event::ToolCallArguments { source, .. }
                    | Event::ToolCallEnd { source, .. } => source.tokens,
                    Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => None,
                })
                .sum()
        };
        let whole = read(&[output]);
        assert_eq!(bytes(&whole), output);
        assert_eq!(
            after_the_call(&whole),
            (
                vec![
                    ("\n".to_string(), Some(1)),
                    ("|".to_string(), Some(1)),
                    ("\n".to_string(), Some(1)),
                    ("</tool_call>".to_string(), Some(12)),
                ],
                "after".to_string()
            )
        );
        assert_eq!(counted(&whole), output.chars().count() as u32, "{whole:?}");
        for cut in 1..output.len() {
            let events = read(&[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            let (dropped, content) = after_the_call(&events);
            let texts: Vec<&str> = dropped.iter().map(|(text, _)| text.as_str()).collect();
            assert_eq!(texts, ["\n", "|", "\n", "</tool_call>"], "cut at {cut}");
            assert_eq!(content, "after", "cut at {cut}");
            assert_eq!(
                counted(&events),
                output.chars().count() as u32,
                "cut at {cut}: {events:?}"
            );
        }
    }

    #[test]
    fn a_stop_closes_a_call_of_another_syntax_the_same_way_with_or_without_the_row() {
        let tagged = || qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine));
        let output = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n";
        let closed = run(tagged().closes_at_stop("calls"), output, EngineFinish::Stop);
        assert_eq!(
            calls(&closed),
            [(r#"{"city": "Paris"}"#.to_string(), Some(String::new()))]
        );
        assert!(malformed(&closed).is_empty());
        assert_eq!(bytes(&closed), output);
        let stopped = run(tagged(), output, EngineFinish::Stop);
        assert_eq!(
            calls(&stopped),
            [(r#"{"city": "Paris"}"#.to_string(), Some(String::new()))]
        );
        assert_eq!(
            malformed(&stopped),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        assert_eq!(bytes(&stopped), output);
        for format in [tagged().closes_at_stop("calls"), tagged()] {
            let cut = run(format, output, EngineFinish::Length);
            assert_eq!(
                calls(&cut),
                [(r#"{"city": "Paris""#.to_string(), Some(String::new()))]
            );
        }
    }

    const TWO_CALLS: &str = concat!(
        "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n",
        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"CET\"}}\n</tool_call>"
    );

    fn ids_of(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { id, .. } => Some(id.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn two_turns_are_two_engines_whose_call_ids_never_meet() {
        let turn = || {
            let mut engine = Engine::new(qwen3(CallSyntax::Json), weather_declared());
            let mut out = Events::new();
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: TWO_CALLS,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("a delta");
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("the end");
            ids_of(&out.drain())
        };
        let first = turn();
        let second = turn();
        assert_eq!(first.len(), 2, "{first:?}");
        assert_eq!(second.len(), 2, "{second:?}");
        let mut all: Vec<&String> = first.iter().chain(&second).collect();
        all.sort();
        all.dedup();
        assert_eq!(all.len(), 4, "{first:?} {second:?}");
        for id in all {
            assert!(crate::ids::is_minted(id), "{id}");
        }
    }

    #[test]
    fn one_nonce_gives_an_output_the_same_ids_whole_or_cut_character_by_character() {
        let replay = |pieces: Vec<&str>| {
            let mut engine =
                Engine::with_call_ids(Arc::new(qwen3(CallSyntax::Json)), weather_declared(), ids());
            let mut out = Events::new();
            for piece in pieces {
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &[],
                            text: piece,
                            spans: &[],
                        },
                        &mut out,
                    )
                    .expect("a delta");
            }
            engine
                .feed(
                    Input::End {
                        finish: EngineFinish::Stop,
                    },
                    &mut out,
                )
                .expect("the end");
            ids_of(&out.drain())
        };
        let whole = replay(vec![TWO_CALLS]);
        assert_eq!(
            whole,
            [
                "call_0123456789abcdef00000000",
                "call_0123456789abcdef00000001"
            ]
        );
        let characters: Vec<&str> = TWO_CALLS
            .char_indices()
            .map(|(at, c)| &TWO_CALLS[at..at + c.len_utf8()])
            .collect();
        assert_eq!(replay(characters), whole);
    }

    #[test]
    fn an_engine_that_starts_calls_at_the_name_says_the_start_before_the_arguments_come() {
        let started = |mut engine: Engine, text: &str| {
            let mut out = Events::new();
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("in order");
            out.as_slice().iter().any(
                |event| matches!(event, Event::ToolCallStart { name, .. } if name == "get_weather"),
            )
        };
        let after_a_marker = "<tool_call>\n{\"name\": \"get_weather\"";
        let engine = || Engine::new(qwen3(CallSyntax::Json), weather_declared());
        assert!(
            started(engine().starts_calls_at_name(), after_a_marker),
            "the name is whole"
        );
        assert!(
            !started(engine(), after_a_marker),
            "by default the start waits for the arguments"
        );
        let in_a_bare_list = "[{\"name\": \"get_weather\"";
        let engine = || Engine::new(xlam(), weather_declared());
        assert!(
            started(engine().starts_calls_at_name(), in_a_bare_list),
            "the call that stood open when the option was set is told"
        );
        assert!(
            !started(engine(), in_a_bare_list),
            "by default the start waits for the arguments"
        );
    }

    #[test]
    fn a_json_call_handed_on_reads_as_its_table_in_every_syntax_family() {
        use crate::{
            formats::{command, llama_nemotron},
            testing::{drive, said, the_same_at_every_cut},
        };
        fn read(format: Format, pieces: &[&str]) -> Vec<Event<'static>> {
            let prompt = format.unprompted(&pieces.concat());
            let mut engine = Engine::new(format, Declared::default()).reads_json_answer();
            drive(&mut engine, &prompt, pieces)
        }
        let call = |city: &str| {
            format!("{{\"name\":\"get_weather\",\"arguments\":{{\"city\":\"{city}\"}}}}")
        };
        type Family = (fn() -> Format, [&'static str; 4], bool);
        let tables: [Family; 3] = [
            (
                || qwen3(CallSyntax::Json),
                ["<tool_call>", "</tool_call>", "<think>", "</think>"],
                false,
            ),
            (
                llama_nemotron,
                ["<TOOLCALL>", "</TOOLCALL>", "<think>", "</think>"],
                true,
            ),
            (
                command,
                [
                    "<|START_ACTION|>",
                    "<|END_ACTION|>",
                    "<|START_THINKING|>",
                    "<|END_THINKING|>",
                ],
                false,
            ),
        ];
        for (table, [open, close, think, thought], list) in tables {
            let value = |city: &str| {
                if list {
                    format!("[{}]", call(city))
                } else {
                    call(city)
                }
            };
            let after = format!("{think}Hm.{thought}after");
            let quoted = value(&format!("{close}Rome"));
            let mut outputs = vec![
                format!("{open}{quoted}{close}{after}"),
                format!("{open}{}{close}{after}", value(&format!("{think}Paris"))),
                format!(
                    "{open}{}{close}{open}{quoted}{close}{after}",
                    value("Paris")
                ),
                format!("{open}say \"hi {}{close}{after}", value("Paris")),
                format!("{open}{} x\"y{close}{after}", value("Paris")),
            ];
            if list {
                outputs.push(format!(
                    "{open}[{},{}]{close}{after}",
                    call("Paris"),
                    call(&format!("{close}Rome"))
                ));
            }
            let once = table().without_calls_as_written();
            let firsts = [once.clone().without_calls_as_written(), once];
            let second = |handed: &str| said(&read(table().without_reasoning(), &[handed]));
            for output in outputs {
                let alone = the_same_at_every_cut(|pieces| read(table(), pieces), &output);
                for first in &firsts {
                    let handed =
                        the_same_at_every_cut(|pieces| read(first.clone(), pieces), &output);
                    assert_eq!(handed.reasoning, alone.reasoning, "{output}");
                    let told = second(&handed.content);
                    assert_eq!(
                        (&told.content, &told.calls),
                        (&alone.content, &alone.calls),
                        "{output}"
                    );
                }
            }
            let long = format!("{}{close}Paris", "x".repeat(2048));
            let output = format!("{open}{}{close}{after}", value(&long));
            let pieces: Vec<&str> = (0..output.len())
                .step_by(100)
                .map(|at| &output[at..output.len().min(at + 100)])
                .collect();
            let alone = said(&read(table(), &[&output]));
            assert_eq!(alone.reasoning, "Hm.", "{open}");
            for first in &firsts {
                let handed = said(&read(first.clone(), &pieces));
                assert_eq!(handed.reasoning, alone.reasoning, "{open}");
                let told = second(&handed.content);
                assert_eq!(
                    (&told.content, &told.calls),
                    (&alone.content, &alone.calls),
                    "{open}"
                );
            }
        }
        let bare = format!("[{}]", call("Pa\\\"ris"));
        let handed = the_same_at_every_cut(
            |pieces| read(xlam().without_calls_as_written(), pieces),
            &bare,
        );
        assert_eq!(handed.content, bare);
        assert_eq!(
            said(&read(xlam().without_reasoning(), &[&handed.content])).calls,
            said(&read(xlam(), &[&bare])).calls
        );
    }

    #[test]
    fn a_quoted_close_in_json_call_arguments_is_their_text_while_quotes_in_prose_move_nothing() {
        use crate::{
            formats::qwen3,
            testing::{drive, the_same_at_every_cut},
            CallSyntax,
        };

        let output = concat!(
            "say \"unclosed",
            "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a</tool_call>b\"}}</tool_call>"
        );
        let read = |pieces: &[&str]| {
            let mut engine =
                Engine::new(qwen3(CallSyntax::Json), Declared::default()).reads_json_calls();
            drive(&mut engine, "", pieces)
        };
        let got = the_same_at_every_cut(read, output);
        assert_eq!(
            got.content, "say \"unclosed",
            "an unmatched quote in prose must not hide the call opener"
        );
        assert_eq!(
            got.calls,
            [(
                "lookup".to_string(),
                "{\"q\":\"a</tool_call>b\"}".to_string()
            )],
            "a quoted closing marker inside JSON call arguments stays argument text"
        );
    }

    #[test]
    fn a_copied_engine_keeps_reading_json_calls() {
        use crate::{
            formats::inkling,
            testing::{drive, said},
        };

        let base = Engine::new(inkling(), Declared::default()).reads_json_calls();
        let mut cloned = base.copied();
        let output = concat!(
            "<|message_model|>lookup<|content_invoke_tool_json|>",
            "{\"name\":\"lookup\",\"args\":{\"q\":\"a<|end_message|>b\"}}<|end_message|>"
        );
        let got = said(&drive(&mut cloned, "", &[output]));
        assert_eq!(
            got.calls,
            [(
                "lookup".to_string(),
                "{\"q\":\"a<|end_message|>b\"}".to_string()
            )],
            "a copied engine must preserve json_calls quote tracking"
        );
    }

    #[test]
    fn a_quoted_close_in_a_listed_calls_arguments_is_their_text() {
        use crate::{
            formats::command,
            testing::{drive, said},
        };

        let mut engine = Engine::new(command(), Declared::default()).reads_json_calls();
        let output = "<|START_ACTION|>[{\"tool_name\":\"lookup\",\"parameters\":{\"q\":\"a<|END_ACTION|>b\"}}]<|END_ACTION|>";
        let got = said(&drive(&mut engine, "", &[output]));
        assert_eq!(
            got.calls,
            [(
                "lookup".to_string(),
                "{\"q\":\"a<|END_ACTION|>b\"}".to_string()
            )],
            "JsonList assemblers must track value quotes when reads_json_calls is enabled"
        );
    }

    #[test]
    fn a_quoted_opener_in_json_call_arguments_opens_no_thought_so_an_overlapping_stop_counts() {
        use crate::{CallSyntax, StopStrings};

        let table = Format::new("json_call_with_think")
            .terminal("think_open", "<think>")
            .terminal("think_close", "</think>")
            .terminal("call_open", "<call>")
            .terminal("call_close", "</call>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("calls", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "calls")
            .transition("calls", "call_close", "content")
            .transition("calls", "think_open", "reasoning")
            .calls(CallSyntax::Json);
        let stops = StopStrings::new(&table, &["x<th".to_string()], &[]);
        assert!(
            stops.rest_in_thoughts(),
            "the stop rule rests inside a real thought so only a non-opening quote matches"
        );
        let mut stopping = Engine::new(table, Declared::default())
            .reads_json_calls()
            .stopping_at(&stops);
        let mut events = Events::new();
        for piece in [
            "<call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a",
            "x<think>b\"}}</call>",
        ] {
            stopping
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: piece,
                        spans: &[],
                    },
                    &mut events,
                )
                .expect("feed");
        }
        stopping
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut events,
            )
            .expect("end");
        assert_eq!(
            stopping.stopped_at(),
            Some("x<th"),
            "quoted thought opener inside JSON call arguments does not suppress overlapping stops"
        );
    }

    #[test]
    fn an_extra_stop_quoted_in_json_call_arguments_still_passes_the_end() {
        use crate::{
            formats::qwen3,
            testing::{drive, said},
            CallSyntax,
        };

        let with_extra = qwen3(CallSyntax::Json)
            .terminal("to_frame", "<|frame|>")
            .state("frame", Emits::Content)
            .framing("frame")
            .transition("calls", "to_frame", "frame")
            .stop_tokens(["<|endoftext|>"]);
        let mut past = Engine::new(with_extra, Declared::default())
            .reads_json_calls()
            .past_the_end();
        let got = said(&drive(
            &mut past,
            "",
            &[
                "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a",
                "<|endoftext|>b\"}}<|frame|>after",
            ],
        ));
        assert_eq!(
            got.calls,
            [(
                "lookup".to_string(),
                "{\"q\":\"a<|endoftext|>b\"}".to_string()
            )],
            "the call keeps its full JSON arguments containing the extra stop"
        );
        assert_eq!(
            got.content, "after",
            "an extra stop inside call arguments must still trip past_the_end: {got:?}"
        );
    }
}
