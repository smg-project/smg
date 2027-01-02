//! A format is data: the terminals a model writes between its text, the states that text falls
//! into, the transitions the terminals make between them, and the syntax of a call. The [`Engine`]
//! runs one; a family's definition is a function under [`formats`] today and a TOML file later.
//!
//! The table is the design's section 4. What it says:
//!
//! - A **terminal** is a spelling the model writes, `<think>` or `</tool_call>`, named so that a
//!   transition can speak of it. Token ids come in a later step; today a terminal is its text.
//! - A **state** says what the text inside it is: content, reasoning, a call's arguments, or the
//!   template's wrapping between calls. Text in a content state is `Content`; in a reasoning
//!   state `Reasoning`; in an arguments state it is fed to the call syntax's assembler and becomes
//!   the call's events; in a wrapper state whitespace is dropped and anything else is malformed.
//! - A **transition** `from + terminal = to` moves the engine between states when the terminal
//!   arrives in `from`. A terminal with no transition from the current state is text, where the
//!   model put it: `</think>` in content is content. Entering a reasoning state pushes
//!   `ReasoningStart` and leaving one `ReasoningEnd`; entering an arguments state opens a call and
//!   leaving one ends it, so `calls + call_open = calls` ends the call that was open and starts
//!   the next. The terminal itself is `Dropped { Wrapper }` on a transition.
//! - The **call syntax** says how the model writes a call inside an arguments state, and the
//!   assembler for it: a family's, or a call given as data ([`CallSyntax::Shaped`]), whose
//!   terminal opens a call only when the header after it matches. A format with no arguments
//!   state has none.
//! - An **ignored terminal** is a spelling the engine drops wherever it stands, a call's arguments
//!   included, without moving: the separator token MiniMax M3's template writes before every tag.
//!   No transition can name it.
//! - A **stop row** names an arguments state whose call the stream's stop closes. A family whose
//!   last call ends with a stop token writes no other marker after it, and the stop decoder hides
//!   that token, so without the row the call would read as cut short. With it, a stream that
//!   stops in that state ends the call as its closing marker would, with no bytes; a stream cut
//!   for length, or aborted, is still cut, and so is one that ended with any finish but `Stop`.
//!   `EngineFinish::Stop` also covers a stop sequence of the request's, which the row would take
//!   for the stop token and close the call on, with whatever arguments had arrived; a driver that
//!   knows a stop sequence ended the stream hands the end over as another finish
//!   (`EngineFinish::Other`), and the call stays cut, since a stop sequence never completes a
//!   call. A table read from a response template may name it for any call, since the template's
//!   reader closes a region at the end of its text whatever the region's closing pattern: a call
//!   given as data closes there as [`CallSyntax::Shaped`] says.
//! - A **framing row** names a content or wrapper state whose text the template discards: the
//!   space around a response template's fields, which Hugging Face's parser drops (its null sink),
//!   or a field the API has no place for. Every byte of text there, a terminal with no row from
//!   the state included, is `Dropped { Wrapper }`, and so is what the scanner still held there
//!   when the stream ended, at every finish: neither the client nor `Malformed` sees it. The
//!   state's rows move the engine as before.
//! - A **trim row** names a content or reasoning state whose text is trimmed stay by stay, as
//!   Hugging Face's `text` parser strips a field's value (`strip`, on unless a template turns it
//!   off). A stay is the text between the row that enters the state and the row that leaves it,
//!   a row back into the same state ending one stay and starting the next. Whitespace before the
//!   stay's first other character is `Dropped { Whitespace }`; a run of it after the last one is
//!   held until more text in the stay shows it was inside the text, or the stay ends and drops it.
//!   Whitespace is what Python's `str.strip` removes: Unicode's white space and the separators
//!   U+001C to U+001F.
//! - A **kept row** names a content state whose text stands as written, as Hugging Face's `text`
//!   parser keeps a field's value under `strip: false`: whitespace alone in a stay is content. A
//!   content state with neither a trim row nor a kept row holds the whitespace a stay begins with
//!   until text follows it in the stay, which makes it content, and drops it as
//!   `Dropped { Whitespace }` when the stay ends without any: a family's template writes that
//!   spacing (after a thought's close, between two calls), and the whole answer's message shows no
//!   content for whitespace alone.
//! - The **stop tokens** are the terminals that are tokens the engine stops on (Harmony's
//!   `<|call|>`): the stop decoder hides them, so the engine never reads one, and a constraint
//!   derived from the table can end a region one of them closes with no text of its own, since
//!   the model's stop ends the region there ([`Format::is_stop_token`]).
//! - A table **thinks first** when its template writes the thought before every call and answer
//!   it renders, which the template and its rendering tell, not the call syntax: the structural
//!   tags then write the thought before the call or the answer when the prompt has not opened it.
//!   A template whose thought the model may leave out (gpt-oss's analysis channel) does not.
//!
//! The first state in the table is where an output starts, unless the prompt moved the engine
//! before the output began: the engine replays the prompt's terminals over the same table, from
//! the last **turn opener** the table names (`<|im_start|>assistant` for Qwen's ChatML), so that
//! a marker quoted in an earlier turn moves nothing. Where the opener is one of the table's
//! terminals, which the model writes at every message (Inkling's `<|message_model|>`), the last
//! one may stand inside a body the prompt left open and open nothing there: the replay starts at
//! the first opener after the last message close before it. A table that names no opener is
//! replayed from the prompt's start.
//!
//! A table read from a response template names its **turn anchors** instead, as Hugging Face's
//! `start_anchor` does: one literal or several (Gemma 4's template starts a turn after
//! `<|turn>model\n` or after `<tool_response|>`). The anchors are found as a regular expression's
//! `finditer` finds an alternation of them: from the prompt's start, the earliest match, of the
//! anchors that match there the first in the table's order, then on from that match's end, so
//! that matches never overlap; the last match is the turn's. The replay starts after its end, in
//! the state the anchor names: the first state, or one the anchor already entered (a template
//! whose anchor ends with the thought's opener). A prompt that holds no anchor replays nothing,
//! and the output starts in the first state. A table names a turn opener or turn anchors, not
//! both.
//!
//! A **start row** names the state a turn starts in when it does not start with a terminal: a
//! response template's open with a `^` alternative (`(?:^|<think>\s*)`), which matches with no
//! text at the turn's first byte. Hugging Face's parser takes the longest delimiter at a place,
//! and a regular expression the first alternative that matches: so at the turn's first byte a
//! terminal whose row leads into another state wins, being longer than the empty match, while a
//! terminal whose row leads into the start state is text there, the `^` having matched first
//! (`<think>` at the first byte is the thought's text). Any other first piece starts the turn in
//! the start state and is read there. The turn's first byte is where the replay starts, after the
//! anchor; when the prompt leaves nothing to replay, it is the output's. A turn an anchor started
//! in a state of its own has no start to choose.
//!
//! An **unopened row** names the state a turn starts in when the prompt opens no turn for the
//! model. A template that writes the turn opener after some messages only (DeepSeek's: not after
//! a system message a latest reminder follows; the checkpoint's own encoder file, after user and
//! developer turns only) leaves the turn unopened when the conversation ends there, and the
//! model starts its turn as its default has it: DeepSeek inside its thought. The prompt opens no
//! turn when it holds no turn opener, or when the turn's end the row names (`<｜end▁of▁sentence｜>`)
//! follows the last one: the turn it opened is over, and nothing opened the next. Nothing of such
//! a prompt is replayed: what it holds is other roles' text, whose markers move nothing, as a
//! marker quoted in an earlier turn moves nothing. An empty prompt is no prompt, and leaves the
//! output in the first state.
//!
//! The table holds what is static about a format. What belongs to one request, the tools that
//! type a tagged call's values, reaches the [`Engine`] with the request, not the table.
//!
//! [`Engine`]: crate::Engine
//! [`formats`]: crate::formats

use std::sync::Arc;

use crate::{
    engine::is_strip_space,
    gemma,
    markers::{Piece, Scanner},
    pythonic,
    shape::{CallShape, Layout, NameSource, ValueRead, Values},
    tagged::{self, attributed::TagEnd, keyed},
};

/// How the model writes a call between the call markers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallSyntax {
    Json,
    Tagged(tagged::Spelling, tagged::Placement),
    Keyed(keyed::Tags),
    /// Python calls, `name(key=value, ...)`, one or several, in the family's dialect: framed as
    /// its template frames them (one per line: Olmo 3; a Python list: LFM2.5, Llama 3.2's
    /// pythonic template), the values as it writes them (Python's words and quotes: LFM2.5; JSON,
    /// through `tojson`: Olmo 3). The region's markers are the terminals; each call ends at its
    /// own `)`, and the region's closing marker is wrapping. The assembler reads either framing
    /// and both spellings; the grammar derived from the table writes the dialect named.
    Pythonic(pythonic::Dialect),
    JsonList,
    JsonAlone(Option<&'static str>),
    PythonDicts(Option<&'static str>),
    Xml,
    Attributed(tagged::attributed::Tags),
    NamedJson(&'static str),
    /// `between_calls` is what the template writes between two calls of a block (V3's newline;
    /// nothing for V3.1 and Mistral).
    NamedArguments {
        marker: &'static str,
        between_calls: &'static str,
    },
    ForcedArguments,
    ForcedList,
    Gemma(gemma::Spelling),
    /// The stream's stop closes one JSON value or object where the trailer ends with the stream,
    /// and tagged parameters wherever the trailer stands.
    Shaped(&'static CallShape),
}

pub(crate) fn json_calls(syntax: Option<&CallSyntax>) -> bool {
    match syntax {
        None
        | Some(
            CallSyntax::Json
            | CallSyntax::NamedJson(_)
            | CallSyntax::NamedArguments { .. }
            | CallSyntax::JsonList
            | CallSyntax::JsonAlone(_)
            | CallSyntax::ForcedArguments
            | CallSyntax::ForcedList,
        ) => true,
        Some(
            CallSyntax::Tagged(..)
            | CallSyntax::Keyed(_)
            | CallSyntax::Pythonic(_)
            | CallSyntax::PythonDicts(_)
            | CallSyntax::Xml
            | CallSyntax::Attributed(_)
            | CallSyntax::Gemma(_)
            | CallSyntax::Shaped(_),
        ) => false,
    }
}

impl CallSyntax {
    /// The tags the syntax writes inside a call besides the table's terminals, which a client that
    /// shows a call as text has to strip.
    pub fn tag_texts(&self) -> Vec<&'static str> {
        match self {
            Self::Tagged(..) => tagged::assembler::TAGS.to_vec(),
            Self::Keyed(tags) => vec![
                tags.key_open,
                tags.key_close,
                tags.value_open,
                tags.value_close,
            ],
            Self::Attributed(tags) => match tags.tag_end {
                TagEnd::Marker(marker) => vec![tags.parameter_open, tags.parameter_close, marker],
                TagEnd::Angle => vec![tags.parameter_open, tags.parameter_close],
            },
            Self::NamedJson(marker) | Self::NamedArguments { marker, .. } => vec![*marker],
            Self::Gemma(spelling) => vec![spelling.string],
            Self::Shaped(shape) => shape.tag_texts(),
            Self::Json
            | Self::Pythonic(_)
            | Self::PythonDicts(_)
            | Self::JsonList
            | Self::JsonAlone(_)
            | Self::ForcedArguments
            | Self::ForcedList
            | Self::Xml => Vec::new(),
        }
    }
}

/// What the text inside a state is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emits {
    Content,
    Reasoning,
    Arguments,
    Wrapper,
}

/// How much whitespace a JSON answer may hold between its tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Whitespace {
    #[default]
    Free,
    /// Runs of at most so many characters: xgrammar's `max_whitespace_cnt` on the answer's schema
    /// node, which it enforces from 0.2.7 on and an older xgrammar ignores.
    Bounded(u32),
}

/// How the JSON of a forced call is written under the gateway's JSON-schema constraint
/// ([`Format::with_forced_call`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ForcedCall {
    Arguments,
    List,
}

/// Where a call's id comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CallId {
    #[default]
    Minted,
    /// A header whose id repeats one already given in the response takes the minted id instead, so
    /// a response's ids stay distinct.
    Header,
}

#[derive(Clone, Debug)]
struct TurnOpener {
    text: String,
    finder: memchr::memmem::FinderRev<'static>,
}

impl TurnOpener {
    fn new(text: &str) -> Self {
        Self {
            text: text.to_string(),
            finder: memchr::memmem::FinderRev::new(text).into_owned(),
        }
    }

    fn rfind(&self, prompt: &str) -> Option<usize> {
        self.finder.rfind(prompt.as_bytes())
    }
}

impl PartialEq for TurnOpener {
    fn eq(&self, other: &Self) -> bool {
        self.text == other.text
    }
}

impl Eq for TurnOpener {}

/// The first state added is the initial one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Format {
    name: String,
    terminals: Vec<Terminal>,
    scanner_markers: Arc<[String]>,
    states: Vec<State>,
    transitions: Vec<Transition>,
    /// Parser-only boundary tolerance; grammars retain the canonical transitions.
    leading_transitions: Vec<Transition>,
    recovery_transitions: Vec<Transition>,
    closer_guard: Option<usize>,
    dropped_behind_guard: u64,
    calls: Option<CallSyntax>,
    call_id: CallId,
    turn_opener: Option<TurnOpener>,
    pub(crate) generated_opener: Option<usize>,
    anchors: Vec<Anchor>,
    start: Option<usize>,
    unopened: Option<Unopened>,
    structural_tokens: Vec<String>,
    stop_tokens: Vec<String>,
    extra_stop_tokens: Vec<String>,
    engine_stops: Vec<(String, u32)>,
    values: Values,
    thinks_first: bool,
    admits_thought_before_calls: bool,
    addressed_messages: bool,
    close_ends_every_message: bool,
    reads_undeclared_calls: bool,
    thought_key_beside_calls: Option<&'static str>,
    needs_tool_descriptions: bool,
    one_call_a_message: bool,
    keeps_exits_out_of_json: bool,
    thought_close_joins_after: bool,
    json_call_closes_after_newline: bool,
    marker_tokens: Vec<String>,
    layout: Option<Box<Layout>>,
    answer_whitespace: Whitespace,
    handed_calls: Option<CallSyntax>,
    /// The states [`Self::without_reasoning`] shows as content, one bit a state.
    shown_thoughts: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Terminal {
    name: String,
    text: String,
    ignored: bool,
    shown: bool,
    /// Set by [`Format::without_calls`] and [`Format::without_calls_as_written`], so that a variant
    /// made after it keeps the framing dropped, or shows all of it where the frame is written.
    frames_messages: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    name: String,
    emits: Emits,
    framing: bool,
    trimmed: bool,
    kept: bool,
    closes_at_stop: bool,
    remade: bool,
    json_handed: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Replay {
    /// The state the walk ends in; where the prompt left a call open, the state the turn started
    /// in.
    pub(crate) state: usize,
    pub(crate) at_turn_start: bool,
    pub(crate) begun: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Anchor {
    text: String,
    state: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Unopened {
    state: usize,
    end: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Transition {
    from: usize,
    on: usize,
    to: usize,
}

#[expect(
    clippy::panic,
    reason = "a definition that names a row it never added is a programming error in the crate"
)]
fn unknown(kind: &str, name: &str, format: &str) -> ! {
    panic!("format {format}: no {kind} named {name:?}")
}

impl Format {
    /// An empty table with a name; add terminals, states and transitions to it.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            terminals: Vec::new(),
            scanner_markers: Arc::from([]),
            states: Vec::new(),
            transitions: Vec::new(),
            leading_transitions: Vec::new(),
            closer_guard: None,
            dropped_behind_guard: 0,
            recovery_transitions: Vec::new(),
            calls: None,
            call_id: CallId::Minted,
            turn_opener: None,
            generated_opener: None,
            anchors: Vec::new(),
            start: None,
            unopened: None,
            structural_tokens: Vec::new(),
            stop_tokens: Vec::new(),
            extra_stop_tokens: Vec::new(),
            engine_stops: Vec::new(),
            values: Values::Inferred,
            thinks_first: false,
            admits_thought_before_calls: false,
            addressed_messages: false,
            close_ends_every_message: false,
            reads_undeclared_calls: false,
            thought_key_beside_calls: None,
            needs_tool_descriptions: false,
            one_call_a_message: false,
            keeps_exits_out_of_json: false,
            thought_close_joins_after: false,
            json_call_closes_after_newline: true,
            marker_tokens: Vec::new(),
            layout: None,
            answer_whitespace: Whitespace::Free,
            handed_calls: None,
            shown_thoughts: 0,
        }
    }

    /// Adds a terminal `name` that the model writes as `text`.
    #[must_use]
    pub fn terminal(mut self, name: &str, text: &str) -> Self {
        self.terminals.push(Terminal {
            name: name.to_string(),
            text: text.to_string(),
            ignored: false,
            shown: false,
            frames_messages: false,
        });
        self.rebuild_scanner_markers();
        self
    }

    /// A terminal the engine drops wherever it stands, inside a call's arguments too, without
    /// moving: a template's separator token. No transition can name it.
    #[must_use]
    pub fn ignores(mut self, name: &str, text: &str) -> Self {
        self.terminals.push(Terminal {
            name: name.to_string(),
            text: text.to_string(),
            ignored: true,
            shown: false,
            frames_messages: false,
        });
        self.rebuild_scanner_markers();
        self
    }

    fn rebuild_scanner_markers(&mut self) {
        self.scanner_markers = self.terminal_texts().map(str::to_owned).collect();
    }

    pub(crate) fn scanner(&self) -> Scanner {
        Scanner::sharing(Arc::clone(&self.scanner_markers))
    }

    /// A token reaches the engine whole or not at all, so a tail at the output's end that begins
    /// with one and starts a terminal the state has a row for is a cut tag and is dropped.
    #[must_use]
    pub fn structural_token(mut self, text: &str) -> Self {
        self.structural_tokens.push(text.to_string());
        self
    }

    /// Adds a state whose text is `emits`; the first state added is the initial one.
    #[must_use]
    pub fn state(mut self, name: &str, emits: Emits) -> Self {
        self.states.push(State {
            name: name.to_string(),
            emits,
            framing: false,
            trimmed: false,
            kept: false,
            closes_at_stop: false,
            remade: false,
            json_handed: false,
        });
        self
    }

    /// Both states and the terminal must already be in the table.
    #[must_use]
    pub fn transition(mut self, from: &str, on: &str, to: &str) -> Self {
        let transition = Transition {
            from: self.state_named(from),
            on: self.terminal_named(on),
            to: self.state_named(to),
        };
        assert!(
            !self
                .recovery_transitions
                .iter()
                .any(|row| row.from == transition.from && row.on == transition.on),
            "{}: a recovery row already reads {on} in {from}",
            self.name
        );
        self.transitions.push(transition);
        self
    }

    pub(crate) fn leading_transition(mut self, from: &str, on: &str, to: &str) -> Self {
        let row = Transition {
            from: self.state_named(from),
            on: self.terminal_named(on),
            to: self.state_named(to),
        };
        assert_eq!(self.emits(row.from), Emits::Content);
        assert_eq!(self.emits(row.to), Emits::Content);
        self.leading_transitions.push(row);
        self
    }

    /// The terminals named `closers` are the template's own markup where its ignored terminal
    /// `separator` stands right before them in a content state that no row leads out of on
    /// them: dropped in their place with the separator, as wrapping, where they would otherwise
    /// be kept as the state's text under `Malformed { MarkerOutOfPlace }`. Without the separator
    /// right before it a closer stays text, and a closer a row reads is read as before. For
    /// MiniMax M3, whose template writes its separator before every tag of its own and never
    /// inside the model's text, so a closer behind it outside a call block is a tag the model
    /// left there and no text it meant. The parser alone reads this; a grammar derived from the
    /// table never asks for such a closer.
    pub(crate) fn drops_closers_behind(mut self, separator: &str, closers: &[&str]) -> Self {
        let guard = self
            .terminals
            .iter()
            .position(|terminal| terminal.name == separator && terminal.ignored)
            .unwrap_or_else(|| unknown("ignored terminal", separator, &self.name));
        self.closer_guard = Some(guard);
        for closer in closers {
            let closer = self.terminal_named(closer);
            assert!(
                closer < 64,
                "{}: a closer past the 64th terminal",
                self.name
            );
            self.dropped_behind_guard |= 1 << closer;
        }
        self
    }

    /// `from + on = to` for the parser alone: a terminal the model writes where the canonical
    /// rows have none, read as the row says, after text as well (Kimi K3's answer closer inside
    /// its thought). A grammar derived from the table keeps the canonical rows, so it never asks
    /// the model for the shape.
    pub(crate) fn recovery_transition(mut self, from: &str, on: &str, to: &str) -> Self {
        let row = Transition {
            from: self.state_named(from),
            on: self.terminal_named(on),
            to: self.state_named(to),
        };
        assert!(
            self.next(row.from, row.on).is_none(),
            "{}: a canonical row already reads {on} in {from}",
            self.name
        );
        let is_args = |state| self.emits(state) == Emits::Arguments;
        assert!(
            row.from == row.to || (!is_args(row.from) && !is_args(row.to)),
            "{}: a recovery row may only touch an arguments state to reopen it ({from} + {on} = \
             {to})",
            self.name
        );
        self.recovery_transitions.push(row);
        self
    }

    /// Sets the syntax of a call inside an arguments state.
    #[must_use]
    pub fn calls(mut self, syntax: CallSyntax) -> Self {
        self.calls = Some(syntax);
        self
    }

    /// Where a call's id comes from: the engine's nonce, or the call's header as the model wrote it
    /// ([`CallId::Header`]).
    #[must_use]
    pub fn call_id(mut self, source: CallId) -> Self {
        self.call_id = source;
        self
    }

    /// A stream cut for length, aborted, or ended with any finish but `Stop` is still cut.
    #[must_use]
    pub fn closes_at_stop(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].closes_at_stop = true;
        self
    }

    /// Marks `state`, a content or wrapper state, as text the template discards: every byte of it,
    /// held bytes included, is `Dropped { Wrapper }` at every finish, except after a stop token
    /// under [`Engine::past_the_end`](crate::Engine::past_the_end).
    #[must_use]
    pub fn framing(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].framing = true;
        self
    }

    #[must_use]
    pub(crate) fn addressed_messages(mut self) -> Self {
        self.addressed_messages = true;
        self
    }

    /// The text of `state`, a content or reasoning state, is trimmed stay by stay: whitespace at a
    /// stay's edges is `Dropped { Whitespace }` (see the trim row in [`crate::format`]).
    #[must_use]
    pub fn trims(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].trimmed = true;
        self
    }

    /// The text of `state`, a content state, stands as written: whitespace alone in a stay is
    /// content (see the kept row in [`crate::format`]).
    #[must_use]
    pub fn keeps(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].kept = true;
        self
    }

    /// Records `stops` (the model's end-of-sequence and stop tokens), each once in the order
    /// given. Those that are terminals of the table feed [`Self::is_stop_token`], which tells a
    /// constraint derived from the table which closing terminals the model's stop writes. Parsing
    /// does not change, since the stop decoder hides these tokens, except that each of them,
    /// terminal or not, ends the turn under [`Engine::past_the_end`](crate::Engine::past_the_end).
    #[must_use]
    pub fn stop_tokens<'t>(mut self, stops: impl IntoIterator<Item = &'t str>) -> Self {
        for stop in stops {
            if stop.is_empty() {
                continue;
            }
            let terminal = self.terminals.iter().any(|terminal| terminal.text == stop);
            if terminal {
                if !self.stop_tokens.iter().any(|known| known == stop) {
                    self.stop_tokens.push(stop.to_string());
                }
            } else if !self.extra_stop_tokens.iter().any(|known| known == stop) {
                self.extra_stop_tokens.push(stop.to_string());
            }
        }
        self
    }

    /// Whether `text` is a terminal the engine stops on ([`Self::stop_tokens`]), so a constraint
    /// can end the region it closes with no text of its own.
    pub fn is_stop_token(&self, text: &str) -> bool {
        self.stop_tokens.iter().any(|stop| stop == text)
    }

    pub(crate) fn stop_token_texts(&self) -> &[String] {
        &self.stop_tokens
    }

    pub(crate) fn extra_stop_tokens(&self) -> &[String] {
        &self.extra_stop_tokens
    }

    /// Whether the terminal's text holds one of [`Self::stop_tokens`]: the stop itself, or a
    /// close marker that a template writes with the stop after it.
    pub(crate) fn holds_a_stop(&self, index: usize) -> bool {
        let text = self.terminals[index].text.as_str();
        let mut stops = self.stop_tokens.iter().chain(&self.extra_stop_tokens);
        stops.any(|stop| text.contains(stop.as_str()))
    }

    /// The stops that [`Engine::past_the_end`](crate::Engine::past_the_end) finds in the text of
    /// a table with a state marked [`Self::framing`]: those that are no terminals. A caller that
    /// decodes for such an engine must not let the decoder hide them.
    pub fn stops_found_in_text(&self) -> &[String] {
        if self.states.iter().any(|state| state.framing) {
            &self.extra_stop_tokens
        } else {
            &[]
        }
    }

    #[must_use]
    pub(crate) fn stops_the_engine_at<'t>(
        mut self,
        stops: impl IntoIterator<Item = (&'t str, u32)>,
    ) -> Self {
        self.engine_stops = stops
            .into_iter()
            .map(|(text, id)| (text.to_string(), id))
            .collect();
        self
    }

    /// A caller sends the id the tokenizer its worker serves holds the text under; the id given
    /// here may be another token of a different model's vocabulary.
    pub fn engine_stops(&self) -> &[(String, u32)] {
        &self.engine_stops
    }

    /// Makes the table's shaped calls read and type their values with `reader`.
    #[must_use]
    pub fn reads_values_with(mut self, reader: Arc<dyn ValueRead>) -> Self {
        self.values = Values::Reader(reader);
        self
    }

    pub(crate) fn value_reader(&self) -> Values {
        self.values.clone()
    }

    /// Sets the text that opens the model's turn (`<|im_start|>assistant` for ChatML), where the
    /// prompt's replay starts.
    #[must_use]
    pub fn opens_turn(mut self, text: &str) -> Self {
        self.turn_opener = Some(TurnOpener::new(text));
        self
    }

    pub(crate) fn accepts_written_opener(mut self, terminal: &str) -> Self {
        self.generated_opener = Some(self.terminal_named(terminal));
        self
    }

    /// Anchors added earlier are preferred where several match at one place.
    #[must_use]
    pub fn turn_anchor(mut self, text: &str) -> Self {
        self.anchors.push(Anchor {
            text: text.to_string(),
            state: 0,
        });
        self
    }

    /// A turn anchor after which the output starts in `state`: an anchor that already opened the
    /// thought, or closed it.
    #[must_use]
    pub fn turn_anchor_starting_in(mut self, text: &str, state: &str) -> Self {
        let state = self.state_named(state);
        self.anchors.push(Anchor {
            text: text.to_string(),
            state,
        });
        self
    }

    /// Sets the state a turn starts in when its first piece is not a terminal whose row leads into
    /// another state.
    #[must_use]
    pub fn starts_in(mut self, state: &str) -> Self {
        self.start = Some(self.state_named(state));
        self
    }

    pub(crate) fn start(&self) -> Option<usize> {
        self.start
    }

    pub(crate) fn unopened_start(&self) -> Option<usize> {
        self.unopened.as_ref().map(|unopened| unopened.state)
    }

    /// DeepSeek's template writes no turn opener after a system message a latest reminder follows,
    /// so the model starts inside its thought. The table must name a turn opener.
    #[must_use]
    pub fn unopened_turn_starts_in(mut self, state: &str, turn_end: &str) -> Self {
        let state = self.state_named(state);
        self.unopened = Some(Unopened {
            state,
            end: turn_end.to_string(),
        });
        self
    }

    /// Marks that the template writes the thought before every call and answer it renders.
    #[must_use]
    pub fn thinks_first(mut self) -> Self {
        self.thinks_first = true;
        self
    }

    pub(crate) fn writes_thought_first(&self) -> bool {
        self.thinks_first
    }

    #[must_use]
    pub(crate) fn admits_thought_before_calls(mut self) -> Self {
        self.admits_thought_before_calls = true;
        self
    }

    pub(crate) fn may_think_before_calls(&self) -> bool {
        self.admits_thought_before_calls
    }

    #[must_use]
    pub(crate) fn close_ends_every_message(mut self) -> Self {
        self.close_ends_every_message = true;
        self
    }

    #[must_use]
    pub(crate) fn reads_undeclared_calls(mut self) -> Self {
        self.reads_undeclared_calls = true;
        self
    }

    #[must_use]
    pub(crate) fn reads_thought_beside_calls_under(mut self, key: &'static str) -> Self {
        self.thought_key_beside_calls = Some(key);
        self
    }

    #[must_use]
    pub(crate) fn joins_every_tool_description(mut self) -> Self {
        self.needs_tool_descriptions = true;
        self
    }

    #[must_use]
    pub(crate) fn writes_the_first_call_alone(mut self) -> Self {
        self.one_call_a_message = true;
        self
    }

    #[must_use]
    pub(crate) fn keeps_exits_out_of_json(mut self) -> Self {
        self.keeps_exits_out_of_json = true;
        self
    }

    pub(crate) fn json_holds_no_exit(&self) -> bool {
        self.keeps_exits_out_of_json
    }

    #[must_use]
    pub(crate) fn thought_close_joins_after(mut self) -> Self {
        self.thought_close_joins_after = true;
        self
    }

    pub(crate) fn joins_thought_close_with_after(&self) -> bool {
        self.thought_close_joins_after
    }

    /// Limits the answer's JSON to runs of at most `run` whitespace characters between its tokens,
    /// a bound the answer grammar writes into the answer's schema node.
    #[must_use]
    pub fn bounds_answer_whitespace(mut self, run: u32) -> Self {
        self.answer_whitespace = Whitespace::Bounded(run);
        self
    }

    pub(crate) fn answer_whitespace(&self) -> Whitespace {
        self.answer_whitespace
    }

    /// It reads the markers the table has when it is called, so it comes after the rows, and called
    /// again it replaces the set.
    #[must_use]
    pub fn marker_tokens<T: AsRef<str>>(mut self, tokens: impl IntoIterator<Item = T>) -> Self {
        let mut markers: Vec<&str> = self
            .terminals
            .iter()
            .map(|terminal| &*terminal.text)
            .chain(self.structural_tokens.iter().map(String::as_str))
            .collect();
        let tags = self
            .calls
            .map(|syntax| syntax.tag_texts())
            .unwrap_or_default();
        markers.extend(tags);
        let mut kept: Vec<String> = tokens
            .into_iter()
            .map(|token| token.as_ref().to_string())
            .filter(|token| {
                !token.is_empty() && markers.iter().any(|marker| marker.contains(token.as_str()))
            })
            .collect();
        // The longest first, so a token inside a longer one is never taken for part of it.
        kept.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        kept.dedup();
        self.marker_tokens = kept;
        self
    }

    pub(crate) fn marker_token_texts(&self) -> &[String] {
        &self.marker_tokens
    }

    /// The text of a call's header is the giver's to get right: nothing reads it back.
    #[must_use]
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.json_call_closes_after_newline = layout
            .json_call("")
            .is_none_or(|(_, trailer)| trailer.ends_with('\n'));
        self.layout = Some(Box::new(layout));
        self
    }

    /// Replaces the text the layout writes after the thought's close with `after`; a table whose
    /// layout has no thought is unchanged.
    #[must_use]
    pub fn with_thought_after(mut self, after: &str) -> Self {
        if let Some(thought) = self
            .layout
            .as_mut()
            .and_then(|layout| layout.thought.as_mut())
        {
            thought.after = after.into();
        }
        self
    }

    pub fn layout(&self) -> Option<&Layout> {
        self.layout.as_deref()
    }

    /// Whether a JSON call closes after a line break; kept across [`Self::without_reasoning`],
    /// which drops the layout, and off when the variant reads no `CallSyntax::Json` calls.
    pub(crate) fn json_call_closes_after_newline(&self) -> bool {
        self.calls == Some(CallSyntax::Json) && self.json_call_closes_after_newline
    }

    /// The table for a request with `separate_reasoning: false`: the thought and every marker that
    /// is not a call's stay in the content as the model wrote them.
    #[must_use]
    pub fn without_reasoning(mut self) -> Self {
        let calls = self.terminals_of_calls();
        let framing = self.message_framing();
        let wrapped = self
            .states
            .first()
            .is_some_and(|state| state.emits == Emits::Wrapper);
        let mut frame = self.terminals.iter();
        let written = frame.any(|terminal| terminal.frames_messages && terminal.shown);
        let framed = !written
            && self.addressed_messages
            && self.states.first().is_some_and(|state| state.framing);
        let answers: Vec<usize> = self
            .transitions
            .iter()
            .filter(|row| {
                let answer = |state: usize| self.emits(state) == Emits::Content;
                let stays = |on: usize| {
                    self.transitions
                        .iter()
                        .filter(|other| other.on == on)
                        .all(|other| other.from == other.to && answer(other.to))
                };
                (wrapped
                    && ((row.from == 0 && answer(row.to)) || (row.to == 0 && answer(row.from))))
                    || (framed && (row.from == 0 || row.to == 0))
                    || stays(row.on)
            })
            .map(|row| row.on)
            .collect();
        for (index, terminal) in self.terminals.iter_mut().enumerate() {
            if !terminal.ignored
                && !calls.contains(&index)
                && !framing.contains(&index)
                && !answers.contains(&index)
                && (written || !terminal.frames_messages)
            {
                terminal.shown = true;
            }
        }
        for (index, state) in self.states.iter_mut().enumerate() {
            if state.emits == Emits::Reasoning {
                state.emits = Emits::Content;
                state.remade = true;
                if index < 64 {
                    self.shown_thoughts |= 1 << index;
                }
            }
        }
        self.thinks_first = false;
        self.thought_close_joins_after = false;
        self.admits_thought_before_calls = false;
        self.layout = None;
        self
    }

    /// The table for a request that declares no tools or whose `tool_choice` is `none`: a call's
    /// states and markers become content, so its bytes stay as the model wrote them.
    #[must_use]
    pub fn without_calls(mut self) -> Self {
        self.reads_undeclared_calls = false;
        let frame = self.message_frame();
        let framing = self.message_framing();
        let demoted: Vec<bool> = self
            .calls_regions()
            .iter()
            .zip(&self.states)
            .zip(&frame)
            .map(|((&region, state), &frame)| region && !(frame && state.emits == Emits::Wrapper))
            .collect();
        let calls = self.terminals_of_calls();
        let opens_thought: Vec<usize> = self
            .transitions
            .iter()
            .filter(|row| self.states[row.to].emits == Emits::Reasoning)
            .map(|row| row.on)
            .collect();
        for (index, terminal) in self.terminals.iter_mut().enumerate() {
            if framing.contains(&index) {
                terminal.frames_messages = true;
            }
            if calls.contains(&index)
                && !opens_thought.contains(&index)
                && !terminal.frames_messages
            {
                terminal.shown = true;
            }
        }
        for (index, state) in self.states.iter_mut().enumerate() {
            if demoted[index] {
                state.emits = Emits::Content;
                state.closes_at_stop = false;
                state.remade = true;
            }
        }
        self.calls = None;
        self.thought_close_joins_after = false;
        self.layout = None;
        self
    }

    /// Like [`Self::without_calls`], but also shows the message frame's markers that open no
    /// thought, for a reader that hands the text after the thought on to a reader of calls.
    #[must_use]
    pub fn without_calls_as_written(self) -> Self {
        let reasons = |state: usize| self.emits(state) == Emits::Reasoning;
        let thinks = |on: usize| {
            let mut rows = self.transitions.iter();
            rows.any(|row| row.on == on && !reasons(row.from) && reasons(row.to))
        };
        let addressed =
            self.addressed_messages && self.states.first().is_some_and(|state| state.framing);
        let frame: Vec<usize> = self
            .transitions
            .iter()
            .filter(|row| addressed && (row.from == 0 || row.to == 0))
            .map(|row| row.on)
            .chain(self.message_framing())
            .filter(|&on| !thinks(on))
            .collect();
        let json = self
            .calls
            .filter(|_| self.json_calls() && !self.terminals.is_empty())
            .or(self.handed_calls);
        let handed: Vec<bool> = self
            .states
            .iter()
            .map(|state| state.json_handed || (json.is_some() && state.emits == Emits::Arguments))
            .collect();
        let mut kept = self.without_calls();
        for on in frame {
            kept.terminals[on].shown = true;
            kept.terminals[on].frames_messages = true;
        }
        for (state, handed) in kept.states.iter_mut().zip(handed) {
            state.json_handed = handed;
        }
        kept.handed_calls = json;
        kept
    }

    /// The table for a request whose call a JSON-schema constraint forces: the thought, then the
    /// call's JSON alone, written as `written` says, with no marker and no answer.
    #[must_use]
    pub fn with_forced_call(mut self, written: ForcedCall) -> Self {
        let mut states = vec![State {
            name: "forced".to_string(),
            emits: Emits::Arguments,
            framing: false,
            trimmed: false,
            kept: false,
            closes_at_stop: false,
            remade: false,
            json_handed: false,
        }];
        let moved: Vec<usize> = self
            .states
            .iter()
            .map(|state| {
                if state.emits == Emits::Reasoning {
                    states.push(state.clone());
                    states.len() - 1
                } else {
                    0
                }
            })
            .collect();
        // The rows in the table's order, so the first one listed for a state and a marker is the
        // one a lookup finds ([`Self::next`]).
        let rows: Vec<Transition> = self
            .transitions
            .iter()
            .chain(&self.leading_transitions)
            .chain(&self.recovery_transitions)
            .map(|row| Transition {
                from: moved[row.from],
                on: row.on,
                to: moved[row.to],
            })
            .collect();
        for anchor in &mut self.anchors {
            anchor.state = moved[anchor.state];
        }
        self.unopened = self
            .unopened
            .take()
            .map(|row| Unopened {
                state: moved[row.state],
                end: row.end,
            })
            .filter(|row| row.state != 0);
        self.start = None;
        self.states = states;
        // A thought shown as content is no state of the forced call's table.
        self.shown_thoughts = 0;
        self.transitions = rows;
        self.leading_transitions = Vec::new();
        self.recovery_transitions = Vec::new();
        self.calls = Some(match written {
            ForcedCall::Arguments => CallSyntax::ForcedArguments,
            ForcedCall::List => CallSyntax::ForcedList,
        });
        self.call_id = CallId::Minted;
        self.thought_close_joins_after = false;
        self.layout = None;
        self
    }

    pub(crate) fn message_frame(&self) -> Vec<bool> {
        let mut frame = vec![false; self.states.len()];
        let header = self
            .states
            .first()
            .is_some_and(|state| state.emits == Emits::Arguments)
            && self.transitions.iter().any(|row| row.to == 0);
        if !header {
            return frame;
        }
        frame[0] = true;
        loop {
            let joined = (1..self.states.len()).find(|&index| {
                let mut rows = self.transitions.iter().filter(|row| row.from == index);
                !frame[index]
                    && self.states[index].emits == Emits::Wrapper
                    && rows.clone().next().is_some()
                    && rows.all(|row| frame[row.to])
            });
            match joined {
                Some(index) => frame[index] = true,
                None => return frame,
            }
        }
    }

    fn message_framing(&self) -> Vec<usize> {
        let frame = self.message_frame();
        self.transitions
            .iter()
            .filter(|row| frame[row.from] || frame[row.to])
            .map(|row| row.on)
            .collect()
    }

    /// Which states are a call's region: the arguments states, and the wrapper states other than
    /// the first, since a table that starts in a wrapper (Kimi K3's message) starts in the turn's
    /// frame.
    fn calls_regions(&self) -> Vec<bool> {
        self.states
            .iter()
            .enumerate()
            .map(|(index, state)| match state.emits {
                Emits::Arguments => true,
                Emits::Wrapper => index != 0,
                Emits::Content | Emits::Reasoning => false,
            })
            .collect()
    }

    fn terminals_of_calls(&self) -> Vec<usize> {
        let regions = self.calls_regions();
        (0..self.terminals.len())
            .filter(|&on| {
                let mut rows = self.transitions.iter().filter(|row| row.on == on);
                let mut any = false;
                let all = rows.all(|row| {
                    any = true;
                    regions[row.from] || regions[row.to]
                });
                any && all
            })
            .collect()
    }

    /// The turn opener, if the table names one: what the template writes before the model's turn.
    pub fn turn_opener(&self) -> Option<&str> {
        self.turn_opener.as_ref().map(|opener| opener.text.as_str())
    }

    pub(crate) fn turn_texts(&self) -> Vec<&str> {
        match self.turn_opener() {
            Some(opener) => vec![opener],
            None => self.anchors.iter().map(|anchor| &*anchor.text).collect(),
        }
    }

    fn turn_opens_at(&self, prompt: &str) -> Option<usize> {
        let opener = self.turn_opener.as_ref()?;
        let last = opener.rfind(prompt)?;
        let Some(on) = self
            .terminals
            .iter()
            .position(|terminal| !terminal.ignored && terminal.text == opener.text)
        else {
            return Some(last);
        };
        let before = &prompt[..last];
        let mut closes = self
            .transitions
            .iter()
            .filter(|opens| opens.on == on && opens.to == 0)
            .flat_map(|opens| {
                self.transitions.iter().filter(move |close| {
                    close.to == opens.from && close.from != opens.from && close.on != on
                })
            })
            .map(|close| self.terminals[close.on].text.as_str())
            .peekable();
        if closes.peek().is_none() || closes.clone().any(|close| before.ends_with(close)) {
            return Some(last);
        }
        let mut searched = "";
        let closed = closes
            .filter(|&close| std::mem::replace(&mut searched, close) != close)
            .filter_map(|close| before.rfind(close).map(|at| at + close.len()))
            .max()
            .unwrap_or(0);
        let first = before[closed..].find(opener.text.as_str());
        Some(first.map_or(last, |at| closed + at))
    }

    pub(crate) fn turn_start<'p>(&self, prompt: &'p str) -> Option<(usize, &'p str, usize)> {
        if !self.anchors.is_empty() {
            let (at, anchor) = self.last_anchor(prompt)?;
            return Some((at, &prompt[at + anchor.text.len()..], anchor.state));
        }
        let opener = self.turn_opener.as_ref()?;
        let at = self.turn_opens_at(prompt)?;
        Some((at, &prompt[at + opener.text.len()..], 0))
    }

    /// A caller that keeps the prompt for a later `Input::Prompt` need keep only this: replayed
    /// again, it gives itself.
    pub fn replay<'p>(&self, prompt: &'p str) -> &'p str {
        if !self.anchors.is_empty() {
            let from = self.last_anchor(prompt).map_or(prompt.len(), |(at, _)| at);
            return &prompt[from..];
        }
        if let Some(unopened) = self.ends_unopened(prompt) {
            return &prompt[prompt.len() - unopened.end.len()..];
        }
        match self.turn_opens_at(prompt) {
            Some(at) => &prompt[at..],
            None => prompt,
        }
    }

    fn piece_len(&self, piece: &Piece<'_>) -> usize {
        match piece {
            Piece::Text(text) => text.len(),
            Piece::Marker(index) => self.terminal_text(*index).len(),
        }
    }

    pub(crate) fn turn<'p>(&self, prompt: &'p str) -> (&'p str, usize) {
        if self.anchors.is_empty() {
            return (self.replay(prompt), 0);
        }
        match self.last_anchor(prompt) {
            Some((at, anchor)) => (&prompt[at + anchor.text.len()..], anchor.state),
            None => ("", 0),
        }
    }

    fn last_anchor(&self, prompt: &str) -> Option<(usize, &Anchor)> {
        let bytes = prompt.as_bytes();
        let anchors = || self.anchors.iter().filter(|anchor| !anchor.text.is_empty());
        let longest = anchors().map(|anchor| anchor.text.len()).max()?;
        let first = anchors().next()?.text.as_bytes()[0];
        let mixed = anchors().any(|anchor| anchor.text.as_bytes()[0] != first);
        let taken =
            |at: usize| anchors().find(|anchor| bytes[at..].starts_with(anchor.text.as_bytes()));
        let last_in = |anchor: &Anchor, low: usize, high: usize| {
            let text = anchor.text.as_bytes();
            memchr::memrchr_iter(text[0], &bytes[low..high])
                .map(|at| low + at)
                .find(|&at| bytes[at..].starts_with(text))
        };
        let last = 'last: {
            if mixed {
                let tail = bytes.len().saturating_sub(4 * longest);
                let in_tail = anchors()
                    .filter_map(|anchor| last_in(anchor, tail, bytes.len()))
                    .max();
                if in_tail.is_none() && tail == 0 {
                    return None;
                }
                break 'last in_tail;
            }
            // A place that starts no anchor costs about as much as 384 bytes of one anchor's pass
            // from the start; the walk yields to the passes once its places cost what they would.
            let yields = bytes.len() * self.anchors.len() / 384;
            for (passed, at) in memchr::memrchr_iter(first, bytes).enumerate() {
                if taken(at).is_some() {
                    break 'last Some(at);
                }
                if passed > yields {
                    break 'last None;
                }
            }
            return None;
        };
        if let Some(last) = last {
            let mut from = last;
            if mixed {
                while let Some(crossing) = anchors()
                    .filter_map(|anchor| {
                        last_in(anchor, from.saturating_sub(anchor.text.len() - 1), from)
                    })
                    .min()
                {
                    from = crossing;
                }
            } else {
                while let Some(crossing) = (from.saturating_sub(longest - 1)..from).find(|&at| {
                    bytes[at] == first
                        && taken(at).is_some_and(|anchor| at + anchor.text.len() > from)
                }) {
                    from = crossing;
                }
            }
            let mut found = None;
            while from <= last {
                match taken(from) {
                    Some(anchor) => {
                        found = Some((from, anchor));
                        from += anchor.text.len();
                    }
                    None => from += 1,
                }
            }
            return found;
        }
        let find = |anchor: &Anchor, from: usize| {
            if anchor.text.is_empty() {
                return None;
            }
            prompt[from..].find(&*anchor.text).map(|at| from + at)
        };
        let mut next: Vec<Option<usize>> =
            self.anchors.iter().map(|anchor| find(anchor, 0)).collect();
        let mut from = 0;
        let mut last = None;
        loop {
            for (anchor, at) in self.anchors.iter().zip(next.iter_mut()) {
                if at.is_some_and(|at| at < from) {
                    *at = find(anchor, from);
                }
            }
            let Some((at, index)) = next
                .iter()
                .enumerate()
                .filter_map(|(index, at)| at.map(|at| (at, index)))
                .min()
            else {
                return last;
            };
            let anchor = &self.anchors[index];
            last = Some((at, anchor));
            from = at + anchor.text.len();
        }
    }

    /// Without a start row the turn starts where it stands; with one, a terminal the table ignores
    /// decides nothing, and gives `None`.
    pub(crate) fn opening(&self, state: usize, piece: &Piece<'_>) -> Option<usize> {
        let Some(start) = self.start else {
            return Some(state);
        };
        match *piece {
            Piece::Marker(index) if self.ignored(index) => None,
            Piece::Marker(index) if self.next(state, index).is_some_and(|to| to != start) => {
                Some(state)
            }
            _ => Some(start),
        }
    }

    pub(crate) fn replayed(&self, prompt: &str) -> Replay {
        if let Some(state) = self.unopened_turn(prompt) {
            return Replay {
                state,
                at_turn_start: false,
                begun: false,
            };
        }
        let (turn, start) = self.turn(prompt);
        let framing = self
            .turn_opener()
            .filter(|opener| self.anchors.is_empty() && turn.starts_with(opener))
            .map_or(0, str::len);
        let mut scanner = self.scanner();
        let (mut state, mut rest) = (start, start);
        let mut begun = false;
        let mut at = 0;
        let mut at_turn_start = self.start.is_some() && start == 0;
        let fed = scanner.feed(turn);
        let end = scanner.finish();
        for piece in fed.pieces().chain(end.pieces()) {
            if at_turn_start {
                if let Some(opened) = self.opening(state, &piece) {
                    at_turn_start = false;
                    if opened != state {
                        begun = false;
                    }
                    (state, rest) = (opened, opened);
                }
            }
            let from = at;
            at += self.piece_len(&piece);
            match piece {
                Piece::Marker(index) if self.ignored(index) => {}
                Piece::Marker(index) => {
                    if let Some(to) = self.next_after_text(state, index, begun) {
                        (state, begun) = (to, false);
                    }
                }
                Piece::Text(text) => {
                    let written = &text[framing.saturating_sub(from).min(text.len())..];
                    begun |= !written.chars().all(is_strip_space);
                }
            }
        }
        if self.emits(state) == Emits::Arguments {
            // A call the prompt left open is not entered. The first state reached from another one
            // the turn started in is where the output starts, not a call left open.
            if state != 0 || rest == 0 {
                state = rest;
            }
            begun = false;
        }
        Replay {
            state,
            at_turn_start,
            begun,
        }
    }

    fn unopened_turn(&self, prompt: &str) -> Option<usize> {
        let unopened = self.unopened.as_ref()?;
        if prompt.is_empty() {
            return None;
        }
        if self.ends_unopened(prompt).is_some() {
            return Some(unopened.state);
        }
        let opener = self.turn_opener.as_ref()?;
        let opened = opener
            .rfind(prompt)
            .is_some_and(|at| !prompt[at + opener.text.len()..].contains(unopened.end.as_str()));
        (!opened).then_some(unopened.state)
    }

    fn ends_unopened(&self, prompt: &str) -> Option<&Unopened> {
        let unopened = self.unopened.as_ref().filter(|row| !row.end.is_empty())?;
        let opener = self.turn_opener.as_ref()?;
        let before = prompt.strip_suffix(unopened.end.as_str())?;
        let late = before
            .len()
            .saturating_sub(opener.text.len().saturating_sub(1));
        opener
            .finder
            .rfind(&prompt.as_bytes()[late..])
            .is_none()
            .then_some(unopened)
    }

    pub(crate) fn prompt_state(&self, prompt: &str) -> usize {
        self.replayed(prompt).state
    }

    /// Whether `prompt` leaves the model inside its thought: its terminals replayed over the table
    /// from the turn's opener or its last anchor, as the engine replays them before the output.
    pub fn reasoning_open(&self, prompt: &str) -> bool {
        self.emits(self.prompt_state(prompt)) == Emits::Reasoning
    }

    /// The answer is a guess from the text alone; a caller that has the prompt replays the prompt.
    pub fn unprompted(&self, text: &str) -> String {
        if self
            .generated_opener
            .is_some_and(|on| text.starts_with(self.terminal_text(on)))
        {
            return String::new();
        }
        let opener = self.turn_opener().unwrap_or_default();
        if let Some(unopened) = &self.unopened {
            let read = |row: &Transition| {
                row.from == unopened.state && self.terminal_text(row.on) == opener
            };
            if self.transitions.iter().any(read) && text.trim_start().starts_with(opener) {
                return unopened.end.clone();
            }
        }
        let start = self.prompt_state(opener);
        let thinks = |state: usize| self.emits(state) == Emits::Reasoning;
        let mut scanner = self.scanner();
        let mut rest = text;
        loop {
            let (part, behind) = rest.split_at(rest.floor_char_boundary(4096));
            let scanned = if part.is_empty() {
                scanner.finish()
            } else {
                scanner.feed(part)
            };
            for piece in scanned.pieces() {
                let Piece::Marker(on) = piece else { continue };
                let rows = || {
                    let recovery = self.recovery_transitions.iter();
                    self.transitions
                        .iter()
                        .chain(recovery.filter(move |_| !self.shown(on)))
                        .filter(move |row| row.on == on)
                };
                let own = || self.transitions.iter().filter(move |row| row.on == on);
                let answer = own().next().map(|row| row.from).filter(|&answer| {
                    self.emits(start) == Emits::Wrapper
                        && self.emits(answer) == Emits::Content
                        && !self.is_remade(answer)
                        && own().all(|row| row.from == answer && row.to != answer)
                });
                if let Some(prompt) = answer.and_then(|answer| self.replay_into(answer)) {
                    return prompt;
                }
                if !rows().any(|row| row.from == start || thinks(row.from) || thinks(row.to)) {
                    continue;
                }
                let thought = rows().next().map_or(start, |row| row.from);
                if !thinks(thought) || !rows().all(|row| row.from == thought && !thinks(row.to)) {
                    return opener.to_string();
                }
                let inside = self.replay_into(thought);
                return inside.unwrap_or_else(|| opener.to_string());
            }
            if part.is_empty() {
                return opener.to_string();
            }
            scanner.reclaim(scanned);
            rest = behind;
        }
    }

    fn replay_into(&self, region: usize) -> Option<String> {
        let turns = self.turn_texts();
        turns
            .iter()
            .copied()
            .chain(turns.is_empty().then_some(""))
            .find_map(|turn| {
                let from = self.prompt_state(turn);
                let prompt = if from == region {
                    turn.to_string()
                } else {
                    let mut rows = self.transitions.iter();
                    let opens = rows.find(|row| row.from == from && row.to == region)?;
                    format!("{turn}{}", self.terminal_text(opens.on))
                };
                (self.prompt_state(&prompt) == region).then_some(prompt)
            })
    }

    /// Whether `prompt` itself closed the thought and wrote what the template writes after the
    /// close, as a request with thinking switched off does.
    pub fn thought_closed(&self, prompt: &str) -> bool {
        match self.layout().and_then(|layout| layout.thought.as_ref()) {
            Some(thought) if !thought.after.is_empty() => {
                !self.close_ends_every_message
                    && thought.close.as_deref().is_some_and(|close| {
                        prompt
                            .strip_suffix(&*thought.after)
                            .is_some_and(|before| before.ends_with(close))
                    })
            }
            _ => self.ends_with_the_close_left_to_the_model(prompt),
        }
    }

    /// A caller that reads calls only where the request declares a tool keeps the table's calls
    /// where this answers `true`; the variant without calls answers `false`.
    pub fn reads_calls_without_tools(&self) -> bool {
        self.reads_undeclared_calls
    }

    /// A caller writes the thought of a call-holding turn with no content under this key, or the
    /// prompt loses the thought.
    pub fn thought_key_beside_calls(&self) -> Option<&'static str> {
        self.thought_key_beside_calls
    }

    /// A caller hands a tool declared without a description with an empty one, which the template
    /// writes as an empty comment.
    pub fn needs_tool_descriptions(&self) -> bool {
        self.needs_tool_descriptions
    }

    /// A caller hands a turn of several calls as one message a call, each followed by its results,
    /// or the prompt loses every call but the first.
    pub fn one_call_a_message(&self) -> bool {
        self.one_call_a_message
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the output starts in an arguments state no row enters; such a table reads a bare
    /// JSON answer as a call.
    pub fn starts_in_calls(&self) -> bool {
        let starts_in_arguments = self
            .states
            .first()
            .is_some_and(|state| state.emits == Emits::Arguments);
        starts_in_arguments
            && !self
                .transitions
                .iter()
                .any(|row| self.states[row.to].emits == Emits::Arguments)
    }

    fn state_named(&self, name: &str) -> usize {
        self.states
            .iter()
            .position(|state| state.name == name)
            .unwrap_or_else(|| unknown("state", name, &self.name))
    }

    fn terminal_named(&self, name: &str) -> usize {
        self.terminals
            .iter()
            .position(|terminal| terminal.name == name && !terminal.ignored)
            .unwrap_or_else(|| unknown("terminal", name, &self.name))
    }

    /// The terminals' texts, in the order the engine's scanner numbers them.
    pub fn terminal_texts(&self) -> impl Iterator<Item = &str> {
        self.terminals.iter().map(|terminal| &*terminal.text)
    }

    /// Whether `tail`, at the end of the output in `state`, is a tag the end cut short: it begins
    /// with a whole structural token and is the beginning of a terminal that, whole, would move
    /// the engine out of `state` or be dropped where it stands. The beginning of a terminal the
    /// state has no row for is text, as the whole terminal would be.
    pub(crate) fn is_cut_tag(&self, state: usize, tail: &str, begun: bool) -> bool {
        self.structural_tokens
            .iter()
            .any(|token| tail.starts_with(token.as_str()))
            && self.terminals.iter().enumerate().any(|(index, terminal)| {
                terminal.text.len() > tail.len()
                    && terminal.text.starts_with(tail)
                    && (terminal.ignored || self.next_after_text(state, index, begun).is_some())
            })
    }

    pub(crate) fn terminal_text(&self, index: usize) -> &str {
        &self.terminals[index].text
    }

    pub(crate) fn ignored(&self, index: usize) -> bool {
        self.terminals[index].ignored
    }

    pub(crate) fn closer_guard(&self) -> Option<usize> {
        self.closer_guard
    }

    pub(crate) fn dropped_behind_guard(&self, index: usize) -> bool {
        index < 64 && self.dropped_behind_guard & (1 << index) != 0
    }

    pub(crate) fn shown(&self, index: usize) -> bool {
        self.terminals[index].shown
    }

    pub(crate) fn frames_messages(&self, index: usize) -> bool {
        self.terminals[index].frames_messages
    }

    pub(crate) fn emits(&self, index: usize) -> Emits {
        self.states[index].emits
    }

    /// The terminal that opens a thought as `opener` spells it, and the states it opens one from,
    /// one bit a state. `None` unless where the engine stands says alone what the opener would do:
    /// every row for it is plain, none leaves a call's arguments, the turn starts with no row of
    /// its own, and no other terminal ends as the opener begins.
    pub(crate) fn thought_opens_from(&self, opener: &str) -> Option<(usize, u64)> {
        let on = self
            .terminals
            .iter()
            .position(|terminal| terminal.text == opener)?;
        let rows = self.leading_transitions.iter();
        let own_rows = rows
            .chain(&self.recovery_transitions)
            .any(|row| row.on == on);
        if own_rows || self.start.is_some() || self.generated_opener == Some(on) {
            return None;
        }
        // Another terminal that ends as the opener begins could take the opener's first bytes.
        let taken = self.terminals.iter().enumerate().any(|(other, terminal)| {
            other != on
                && (1..opener.len()).any(|len| {
                    opener.is_char_boundary(len) && terminal.text.ends_with(&opener[..len])
                })
        });
        if taken {
            return None;
        }
        let mut from = 0;
        for state in 0..self.states.len() {
            let opens = self
                .next(state, on)
                .is_some_and(|to| self.thinks(to) && !self.thinks(state));
            if !opens {
                continue;
            }
            if state >= 64 || self.states[state].emits == Emits::Arguments {
                return None;
            }
            from |= 1 << state;
        }
        Some((on, from))
    }

    /// Whether the model thinks in this state, as reasoning or shown as content.
    pub(crate) fn thinks(&self, index: usize) -> bool {
        self.states[index].emits == Emits::Reasoning
            || (index < 64 && self.shown_thoughts & (1 << index) != 0)
    }

    pub(crate) fn states(&self) -> usize {
        self.states.len()
    }

    pub(crate) fn next(&self, from: usize, on: usize) -> Option<usize> {
        self.transitions
            .iter()
            .find(|transition| transition.from == from && transition.on == on)
            .map(|transition| transition.to)
    }

    pub(crate) fn next_after_text(&self, from: usize, on: usize, begun: bool) -> Option<usize> {
        if let Some(to) = self.leading_next(from, on) {
            return (!begun).then_some(to);
        }
        self.next(from, on).or_else(|| self.recovery_next(from, on))
    }

    pub(crate) fn recovery_next(&self, from: usize, on: usize) -> Option<usize> {
        if self.recovery_transitions.is_empty() || self.shown(on) {
            return None;
        }
        self.recovery_transitions
            .iter()
            .find(|row| row.from == from && row.on == on)
            .map(|row| row.to)
    }

    pub(crate) fn leading_next(&self, from: usize, on: usize) -> Option<usize> {
        if self.leading_transitions.is_empty() || self.shown(on) {
            return None;
        }
        self.leading_transitions
            .iter()
            .find(|row| row.from == from && row.on == on)
            .map(|row| row.to)
    }

    pub(crate) fn transitions(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.transitions
            .iter()
            .map(|transition| (transition.from, transition.on, transition.to))
    }

    /// The call syntax, for a format with an arguments state: how the model writes a call there.
    pub fn call_syntax(&self) -> Option<&CallSyntax> {
        self.calls.as_ref()
    }

    /// Where a call's id comes from.
    pub fn call_id_source(&self) -> CallId {
        self.call_id
    }

    pub(crate) fn stop_closes(&self, index: usize) -> bool {
        self.states[index].closes_at_stop
    }

    pub(crate) fn is_framing(&self, index: usize) -> bool {
        self.states[index].framing
    }

    pub(crate) fn is_trimmed(&self, index: usize) -> bool {
        self.states[index].trimmed
    }

    pub(crate) fn is_kept(&self, index: usize) -> bool {
        self.states[index].kept
    }

    pub(crate) fn is_remade(&self, index: usize) -> bool {
        self.states[index].remade
    }

    pub(crate) fn hands_on_json(&self, index: usize) -> bool {
        self.states[index].json_handed
    }

    pub(crate) fn handed_calls(&self) -> Option<CallSyntax> {
        self.handed_calls
    }

    pub(crate) fn json_calls(&self) -> bool {
        json_calls(self.calls.as_ref())
    }

    /// Checks that the table holds what an engine needs to run it; the error describes the first
    /// rule the table breaks.
    pub fn validate(&self) -> Result<(), String> {
        let Some(first) = self.states.first() else {
            return Err(format!("format {}: a table with no state", self.name));
        };
        if first.emits == Emits::Reasoning {
            return Err(format!(
                "format {}: the first state {:?} emits reasoning; a thought the output starts \
                 inside is entered by the prompt",
                self.name, first.name
            ));
        }
        if self
            .states
            .iter()
            .any(|state| state.emits == Emits::Arguments)
            && self.calls.is_none()
        {
            return Err(format!(
                "format {}: an arguments state with no call syntax",
                self.name
            ));
        }
        if matches!(
            &self.calls,
            Some(CallSyntax::PythonDicts(Some(marker)))
                if marker.trim_start().chars().nth(1).is_none()
        ) {
            return Err(format!(
                "format {}: a dict call marker of fewer than two characters behind its leading \
                 whitespace",
                self.name
            ));
        }
        if let Some(terminal) = self
            .terminals
            .iter()
            .find(|terminal| terminal.text.is_empty())
        {
            return Err(format!(
                "format {}: terminal {:?} has no text",
                self.name, terminal.name
            ));
        }
        if self.turn_opener() == Some("") {
            return Err(format!("format {}: an empty turn opener", self.name));
        }
        if self.anchors.iter().any(|anchor| anchor.text.is_empty()) {
            return Err(format!("format {}: an empty turn anchor", self.name));
        }
        if self.turn_opener.is_some() && !self.anchors.is_empty() {
            return Err(format!(
                "format {}: a turn opener and turn anchors; a table names one",
                self.name
            ));
        }
        if self.start.is_some() {
            if first.emits == Emits::Arguments {
                return Err(format!(
                    "format {}: a start row, but the first state {:?} holds a call",
                    self.name, first.name
                ));
            }
            if self.turn_opener.is_some() {
                return Err(format!(
                    "format {}: a start row needs the turn's start, which a turn opener replays",
                    self.name
                ));
            }
            if self.closer_guard.is_some() {
                return Err(format!(
                    "format {}: a start row enters its first state afresh, which would lose a \
                     separator held for the closers dropped behind it",
                    self.name
                ));
            }
        }
        if let Some(unopened) = &self.unopened {
            if self.turn_opener.is_none() {
                return Err(format!(
                    "format {}: an unopened row needs a turn opener, whose absence leaves the \
                     turn unopened",
                    self.name
                ));
            }
            if unopened.end.is_empty() {
                return Err(format!(
                    "format {}: an unopened row with an empty turn end",
                    self.name
                ));
            }
            if self.states[unopened.state].emits == Emits::Arguments {
                return Err(format!(
                    "format {}: an unopened turn starts in {:?}, which holds a call",
                    self.name, self.states[unopened.state].name
                ));
            }
        }
        if let Some(state) = self
            .states
            .iter()
            .find(|state| state.closes_at_stop && state.emits != Emits::Arguments)
        {
            return Err(format!(
                "format {}: a stop closes state {:?}, which holds no call",
                self.name, state.name
            ));
        }
        if let Some(state) = self.states.iter().find(|state| {
            state.framing && matches!(state.emits, Emits::Reasoning | Emits::Arguments)
        }) {
            return Err(format!(
                "format {}: state {:?} is framing, but it emits {:?}",
                self.name, state.name, state.emits
            ));
        }
        let misfit = self
            .states
            .iter()
            .filter(|state| state.trimmed)
            .find_map(|state| {
                if matches!(state.emits, Emits::Arguments | Emits::Wrapper) {
                    Some(format!(
                        "format {}: state {:?} is trimmed, but it emits {:?}",
                        self.name, state.name, state.emits
                    ))
                } else if state.framing {
                    Some(format!(
                        "format {}: state {:?} is trimmed, but its text is framing",
                        self.name, state.name
                    ))
                } else {
                    None
                }
            });
        if let Some(why) = misfit {
            return Err(why);
        }
        let misfit = self
            .states
            .iter()
            .filter(|state| state.kept)
            .find_map(|state| {
                if state.emits != Emits::Content {
                    Some(format!(
                        "format {}: state {:?} is kept, but it emits {:?}",
                        self.name, state.name, state.emits
                    ))
                } else if state.framing {
                    Some(format!(
                        "format {}: state {:?} is kept, but its text is framing",
                        self.name, state.name
                    ))
                } else if state.trimmed {
                    Some(format!(
                        "format {}: state {:?} is kept, but it is trimmed",
                        self.name, state.name
                    ))
                } else {
                    None
                }
            });
        if let Some(why) = misfit {
            return Err(why);
        }
        if self.thinks_first
            && !self
                .states
                .iter()
                .any(|state| state.emits == Emits::Reasoning)
        {
            return Err(format!(
                "format {}: a table that thinks first has no thought",
                self.name
            ));
        }
        if self.call_id == CallId::Header
            && self
                .calls
                .as_ref()
                .is_some_and(|syntax| !matches!(syntax, CallSyntax::Shaped(_)))
        {
            return Err(format!(
                "format {}: the call's id comes from its header, which only a call given as data \
                 has",
                self.name
            ));
        }
        if let Some(CallSyntax::Shaped(shape)) = self.calls {
            self.validate_shaped(shape)?;
        }
        Ok(())
    }

    fn validate_shaped(&self, shape: &CallShape) -> Result<(), String> {
        if let Err(why) = shape.check() {
            return Err(format!("format {}: the call's shape: {why}", self.name));
        }
        if self.call_id == CallId::Header
            && (shape.header.0.is_empty() || shape.name != NameSource::Header)
        {
            return Err(format!(
                "format {}: the call's id comes from its header, but the header names no call",
                self.name
            ));
        }
        let calls = |index: usize| self.states[index].emits == Emits::Arguments;
        let anchored = self.anchors.iter().any(|anchor| calls(anchor.state));
        if calls(0) || self.start.is_some_and(calls) || anchored {
            return Err(format!(
                "format {}: a shaped call opens through its terminal, but the turn may start in \
                 one",
                self.name
            ));
        }
        if let Some(terminal) = self.terminals.iter().find(|terminal| terminal.ignored) {
            return Err(format!(
                "format {}: terminal {:?} is ignored, which a shaped call cannot keep in place",
                self.name, terminal.name
            ));
        }
        if shape.header.0.is_empty() {
            return Ok(());
        }
        match self
            .transitions
            .iter()
            .find(|row| calls(row.from) && calls(row.to))
        {
            Some(row) => Err(format!(
                "format {}: a row from {:?} into {:?}, both holding calls, but the call's header \
                 may not match, and then its terminal is the text of a state that holds none",
                self.name, self.states[row.from].name, self.states[row.to].name
            )),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_states() -> Format {
        Format::new("t")
            .terminal("open", "<a>")
            .terminal("close", "</a>")
            .state("content", Emits::Content)
            .state("inside", Emits::Reasoning)
            .transition("content", "open", "inside")
            .transition("inside", "close", "content")
    }

    #[test]
    fn rows_are_looked_up_by_the_names_they_were_added_under() {
        let format = two_states();
        assert_eq!(format.name(), "t");
        assert_eq!(format.terminal_texts().collect::<Vec<_>>(), ["<a>", "</a>"]);
        assert_eq!(format.terminal_text(1), "</a>");
        assert_eq!(format.emits(0), Emits::Content);
        assert_eq!(format.emits(1), Emits::Reasoning);
        assert_eq!(format.next(0, 0), Some(1));
        assert_eq!(format.next(1, 1), Some(0));
        assert_eq!(format.next(0, 1), None, "a closer in content has no row");
        assert_eq!(format.next(1, 0), None, "an opener inside has no row");
        assert!(format.call_syntax().is_none());
        assert!(format.validate().is_ok());
        assert_eq!(
            Format::new("empty").validate(),
            Err("format empty: a table with no state".to_string())
        );
        assert_eq!(
            Format::new("calls")
                .state("calls", Emits::Arguments)
                .validate(),
            Err("format calls: an arguments state with no call syntax".to_string())
        );
        assert_eq!(
            Format::new("blank")
                .terminal("t", "")
                .state("c", Emits::Content)
                .validate(),
            Err("format blank: terminal \"t\" has no text".to_string())
        );
        assert_eq!(
            Format::new("opener")
                .state("c", Emits::Content)
                .opens_turn("")
                .validate(),
            Err("format opener: an empty turn opener".to_string())
        );
        assert_eq!(
            Format::new("first")
                .state("c", Emits::Content)
                .thinks_first()
                .validate(),
            Err("format first: a table that thinks first has no thought".to_string())
        );
        assert!(two_states().thinks_first().validate().is_ok());
        assert_eq!(
            Format::new("thought")
                .state("r", Emits::Reasoning)
                .validate(),
            Err(
                "format thought: the first state \"r\" emits reasoning; a thought the output \
                 starts inside is entered by the prompt"
                    .to_string()
            )
        );
    }

    #[test]
    fn a_dict_marker_holds_two_characters_at_least() {
        let dicts = |marker| {
            Format::new("dicts")
                .state("calls", Emits::Arguments)
                .calls(CallSyntax::PythonDicts(marker))
                .validate()
        };
        assert_eq!(
            dicts(Some("|")),
            Err(
                "format dicts: a dict call marker of fewer than two characters behind its leading \
                 whitespace"
                    .to_string()
            )
        );
        assert_eq!(dicts(Some("")), dicts(Some("|")));
        assert_eq!(dicts(Some("|>")), Ok(()));
        assert_eq!(dicts(None), Ok(()));
        assert_eq!(dicts(Some("\n|")), dicts(Some("|")));
        assert_eq!(dicts(Some("\n|>")), Ok(()));
        assert_eq!(dicts(Some(" \n")), dicts(Some("|")));
    }

    fn with_calls() -> Format {
        Format::new("q")
            .terminal("think_open", "<think>")
            .terminal("think_close", "</think>")
            .terminal("call_open", "<tool_call>")
            .terminal("call_close", "</tool_call>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("calls", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "calls")
            .transition("calls", "call_close", "content")
            .transition("reasoning", "call_open", "calls")
            .calls(CallSyntax::Json)
            .opens_turn("<|im_start|>assistant")
    }

    fn events(format: Format, prompt: &str, output: &str) -> Vec<crate::event::Event<'static>> {
        use crate::{
            engine::Engine,
            event::Events,
            input::{EngineFinish, Input},
            parser::Parser,
            Declared,
        };
        let mut parser = Engine::new(format, Declared::default());
        let mut out = Events::new();
        parser
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");
        parser
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: output,
                    spans: &[],
                },
                &mut out,
            )
            .expect("delta");
        parser
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("end");
        out.into_owned().drain()
    }

    fn said(events: &[crate::event::Event]) -> (String, String, usize) {
        use crate::event::Event;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls = 0;
        for event in events {
            match event {
                Event::Content(text) => content.push_str(&text.text),
                Event::Reasoning(text) => reasoning.push_str(&text.text),
                Event::ToolCallStart { .. } => calls += 1,
                _ => {}
            }
        }
        (content, reasoning, calls)
    }

    #[test]
    fn without_reasoning_shows_the_thoughts_markers_and_reads_the_calls() {
        let format = with_calls().without_reasoning();
        assert!(format.validate().is_ok());
        assert_eq!(
            format.emits(1),
            Emits::Content,
            "the thought is content now"
        );
        assert_eq!(
            format.next(0, 0),
            Some(1),
            "its opener still moves the engine"
        );
        assert!(
            format.shown(0) && format.shown(1),
            "and is shown, as its closer is"
        );
        assert!(
            !format.shown(2) && !format.shown(3),
            "the call's markers are not"
        );
        let output = "<think>a thought</think>an answer<tool_call>\n{\"name\": \"f\", \
                      \"arguments\": {}}\n</tool_call>";
        let (content, reasoning, calls) = said(&events(format.clone(), "", output));
        assert_eq!(content, "<think>a thought</think>an answer");
        assert_eq!(reasoning, "");
        assert_eq!(calls, 1);
        let (content, reasoning, calls) = said(&events(
            format,
            "<|im_start|>assistant\n<think>\n",
            "still a thought</think><tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n\
             </tool_call>",
        ));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("still a thought</think>", "", 1)
        );
        let plain = Format::new("p").state("c", Emits::Content);
        assert_eq!(plain.clone().without_reasoning(), plain);
    }

    #[test]
    fn without_calls_shows_the_calls_markers_and_reads_the_thought() {
        let format = with_calls().without_calls();
        assert!(format.validate().is_ok());
        assert_eq!(
            format.emits(2),
            Emits::Content,
            "the calls state is content now"
        );
        assert_eq!(format.call_syntax(), None);
        assert!(
            format.shown(2) && format.shown(3),
            "the call's markers are shown"
        );
        assert!(
            !format.shown(0) && !format.shown(1),
            "the thought's are not"
        );
        let output = "<think>a thought</think><tool_call>\n{\"name\": \"f\", \
                      \"arguments\": {}}\n</tool_call>";
        let (content, reasoning, calls) = said(&events(format, "", output));
        assert_eq!(
            content,
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>"
        );
        assert_eq!(reasoning, "a thought");
        assert_eq!(calls, 0);
        let trimmed = with_calls().trims("content").without_calls();
        let (content, _, _) = said(&events(
            trimmed,
            "",
            "an answer \n<tool_call>\n{}\n</tool_call>",
        ));
        assert_eq!(content, "an answer<tool_call>\n{}\n</tool_call>");
        let stopped = with_calls().closes_at_stop("calls").without_calls();
        assert!(stopped.validate().is_ok());
        assert!(!stopped.stop_closes(2));
        let alone = Format::new("j")
            .state("calls", Emits::Arguments)
            .calls(CallSyntax::JsonList)
            .opens_turn("<|a|>")
            .without_calls();
        assert!(alone.validate().is_ok());
        assert_eq!(alone.turn_opener(), Some("<|a|>"));
        assert_eq!(alone.emits(0), Emits::Content);
        let (content, _, calls) =
            said(&events(alone, "", "[{\"name\": \"f\", \"arguments\": {}}]"));
        assert_eq!(content, "[{\"name\": \"f\", \"arguments\": {}}]");
        assert_eq!(calls, 0);
    }

    const KIMI_TURN: &str = concat!(
        "<|open|>think<|sep|>a thought<|close|>think<|sep|>",
        "<|open|>response<|sep|>an answer<|close|>response<|sep|>",
        "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"q\" type=\"string\"<|sep|>x<|close|>argument<|sep|>",
        "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"
    );
    const KIMI_OPENER: &str = "<|open|>message role=\"assistant\"<|sep|>";

    #[test]
    fn without_reasoning_shows_kimi_k3s_think_tags_alone_and_still_reads_its_call() {
        let format = crate::formats::kimi_k3().without_reasoning();
        assert!(format.validate().is_ok());
        let (content, reasoning, calls) = said(&events(format, KIMI_OPENER, KIMI_TURN));
        assert_eq!(
            content,
            "<|open|>think<|sep|>a thought<|close|>think<|sep|>an answer"
        );
        assert_eq!(reasoning, "");
        assert_eq!(calls, 1);
        let both = crate::formats::kimi_k3()
            .without_calls()
            .without_reasoning();
        let (content, _, calls) = said(&events(both, KIMI_OPENER, KIMI_TURN));
        assert_eq!(
            content,
            concat!(
                "<|open|>think<|sep|>a thought<|close|>think<|sep|>an answer",
                "<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>",
                "<|open|>argument key=\"q\" type=\"string\"<|sep|>x<|close|>argument<|sep|>",
                "<|close|>call<|sep|><|close|>tools<|sep|>"
            )
        );
        assert_eq!(calls, 0);
        let joined = "<|open|>think<|sep|>a plan<|open|>response<|sep|>an answer";
        let out = events(
            crate::formats::kimi_k3().without_reasoning(),
            KIMI_OPENER,
            joined,
        );
        assert_eq!(said(&out).0, "<|open|>think<|sep|>a planan answer");
        let cut = "<|open|>response<|sep|>an answer<|close|>response";
        let out = events(
            crate::formats::kimi_k3().without_reasoning(),
            KIMI_OPENER,
            cut,
        );
        assert_eq!(said(&out).0, "an answer");
        let dropped = out.iter().rev().nth(1);
        assert!(
            matches!(dropped, Some(crate::event::Event::Dropped { text, .. })
                if text.text == "<|close|>response"),
            "{out:?}"
        );
    }

    #[test]
    fn without_calls_keeps_kimi_k3s_frame_and_reads_its_thought_and_answer() {
        let format = crate::formats::kimi_k3().without_calls();
        assert!(format.validate().is_ok());
        assert_eq!(
            format.emits(0),
            Emits::Wrapper,
            "the message is the turn's frame"
        );
        let out = events(format, KIMI_OPENER, KIMI_TURN);
        let (content, reasoning, calls) = said(&out);
        assert_eq!(reasoning, "a thought");
        assert_eq!(
            content,
            "an answer<|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|>\
             <|open|>argument key=\"q\" type=\"string\"<|sep|>x<|close|>argument<|sep|>\
             <|close|>call<|sep|><|close|>tools<|sep|>"
        );
        assert_eq!(calls, 0);
        assert!(
            !out.iter()
                .any(|e| matches!(e, crate::event::Event::Malformed { .. })),
            "{out:?}"
        );
    }

    const INKLING_TURN: &str = concat!(
        "<|content_thinking|>check sources<|end_message|>",
        "<|message_model|><|content_text|>Here is the answer.<|end_message|>",
        "<|message_model|>search<|content_invoke_tool_json|>",
        "{\"name\": \"search\", \"args\": {\"q\": \"rust\"}}<|end_message|>",
        "<|content_model_end_sampling|>"
    );

    #[test]
    fn without_calls_keeps_inklings_framing_dropped_and_reads_its_call_message_as_text() {
        let format = crate::formats::inkling().without_calls();
        assert!(format.validate().is_ok());
        assert!(
            (0..4).all(|terminal| !format.shown(terminal)),
            "no marker of the message framing is shown"
        );
        assert_eq!(format.emits(0), Emits::Content, "the header is content");
        assert_eq!(
            format.emits(3),
            Emits::Wrapper,
            "the ended message is the frame between two messages, not a call's wrapper"
        );
        let out = events(format, "<|message_model|>", INKLING_TURN);
        let (content, reasoning, calls) = said(&out);
        assert_eq!(reasoning, "check sources");
        assert_eq!(calls, 0);
        assert_eq!(
            content,
            "Here is the answer.search<|content_invoke_tool_json|>{\"name\": \"search\", \
             \"args\": {\"q\": \"rust\"}}"
        );
        assert!(
            !out.iter()
                .any(|e| matches!(e, crate::event::Event::Malformed { .. })),
            "{out:?}"
        );
    }

    #[test]
    fn the_gpt_oss_table_alone_reads_a_call_without_tools() {
        let own = crate::formats::gpt_oss();
        assert!(own.reads_calls_without_tools());
        let mut read = 0;
        for table in crate::formats::Table::ALL {
            if table.name() == own.name() {
                continue;
            }
            assert!(
                !table.format().reads_calls_without_tools(),
                "{} reads a call without tools",
                table.name()
            );
            read += 1;
        }
        assert!(read > 0, "the registry lists no other table");
    }

    #[test]
    fn the_variant_without_calls_reads_no_call_without_tools() {
        let own = crate::formats::gpt_oss();
        assert!(own.reads_calls_without_tools());
        assert!(!own.without_calls().reads_calls_without_tools());
    }

    #[test]
    fn the_gpt_oss_table_alone_names_a_key_for_a_thought_beside_calls() {
        let own = crate::formats::gpt_oss();
        assert_eq!(own.thought_key_beside_calls(), Some("thinking"));
        assert_eq!(
            own.clone().without_calls().thought_key_beside_calls(),
            Some("thinking")
        );
        assert_eq!(
            own.clone().without_reasoning().thought_key_beside_calls(),
            Some("thinking")
        );
        let mut read = 0;
        for table in crate::formats::Table::ALL {
            if table.name() == own.name() {
                continue;
            }
            assert_eq!(
                table.format().thought_key_beside_calls(),
                None,
                "{} names a key for a thought beside calls",
                table.name()
            );
            read += 1;
        }
        assert!(read > 0, "the registry lists no other table");
    }

    #[test]
    fn the_gpt_oss_table_alone_needs_a_description_of_every_tool() {
        let own = crate::formats::gpt_oss();
        assert!(own.needs_tool_descriptions());
        assert!(own.clone().without_calls().needs_tool_descriptions());
        assert!(own.clone().without_reasoning().needs_tool_descriptions());
        let mut read = 0;
        for table in crate::formats::Table::ALL {
            if table.name() == own.name() {
                continue;
            }
            assert!(
                !table.format().needs_tool_descriptions(),
                "{} needs a description of every tool",
                table.name()
            );
            read += 1;
        }
        assert!(
            read > 0,
            "the registry lists no other table that takes a tool as declared"
        );
    }

    #[test]
    fn the_gpt_oss_table_alone_names_engine_stops() {
        let own = crate::formats::gpt_oss();
        assert_eq!(
            own.engine_stops(),
            [
                ("<|call|>".to_string(), 200_012),
                ("<|return|>".to_string(), 200_002)
            ]
        );
        assert_eq!(
            own.clone().without_calls().engine_stops(),
            own.engine_stops()
        );
        assert_eq!(
            own.clone().without_reasoning().engine_stops(),
            own.engine_stops()
        );
        let mut read = 0;
        for table in crate::formats::Table::ALL {
            if table.name() == own.name() {
                continue;
            }
            assert!(
                table.format().engine_stops().is_empty(),
                "{} names engine stops",
                table.name()
            );
            read += 1;
        }
        assert!(read > 0, "no other table was read");
    }

    #[test]
    fn the_gpt_oss_table_alone_takes_one_call_a_message() {
        let own = crate::formats::gpt_oss();
        assert!(own.one_call_a_message());
        assert!(own.clone().without_calls().one_call_a_message());
        assert!(own.clone().without_reasoning().one_call_a_message());
        let mut read = 0;
        for table in crate::formats::Table::ALL {
            if table.name() == own.name() {
                continue;
            }
            assert!(
                !table.format().one_call_a_message(),
                "{} takes one call a message",
                table.name()
            );
            read += 1;
        }
        assert!(
            read > 0,
            "the registry lists no other table that takes every call of a message"
        );
    }

    #[test]
    fn without_calls_inklings_space_between_messages_is_the_templates_with_or_without_tools() {
        let output = "<|content_text|>Hi<|end_message|>\n<|message_model|><|content_text|>there\
                      <|end_message|>\n";
        for format in [
            crate::formats::inkling(),
            crate::formats::inkling().without_calls(),
        ] {
            let out = events(format, "<|message_model|>", output);
            let (content, reasoning, calls) = said(&out);
            assert_eq!(
                (content.as_str(), reasoning.as_str(), calls),
                ("Hithere", "", 0)
            );
            assert!(
                !out.iter()
                    .any(|e| matches!(e, crate::event::Event::Malformed { .. })),
                "{out:?}"
            );
        }
    }

    #[test]
    fn inklings_message_framing_reads_alike_in_the_variants_composed_in_either_order() {
        for format in [
            crate::formats::inkling()
                .without_calls()
                .without_reasoning(),
            crate::formats::inkling()
                .without_reasoning()
                .without_calls(),
        ] {
            assert!(format.validate().is_ok());
            assert!(
                (0..4).all(|terminal| !format.shown(terminal)),
                "no marker of the message framing is shown"
            );
            let (content, reasoning, calls) =
                said(&events(format, "<|message_model|>", INKLING_TURN));
            assert_eq!(
                content,
                "check sourcesHere is the answer.search<|content_invoke_tool_json|>{\"name\": \
                 \"search\", \"args\": {\"q\": \"rust\"}}"
            );
            assert_eq!((reasoning.as_str(), calls), ("", 0));
        }
        for table in [crate::formats::inkling, crate::formats::inkling2] {
            for format in [
                table().without_calls_as_written().without_reasoning(),
                table().without_reasoning().without_calls_as_written(),
            ] {
                assert!(format.validate().is_ok());
                assert!(
                    (0..4).all(|terminal| format.shown(terminal)),
                    "every marker of the message framing is shown"
                );
                let (content, reasoning, calls) =
                    said(&events(format, "<|message_model|>", INKLING_TURN));
                let messages = INKLING_TURN.strip_suffix("<|content_model_end_sampling|>");
                assert_eq!(Some(content.as_str()), messages);
                assert_eq!((reasoning.as_str(), calls), ("", 0));
            }
        }
        let (content, reasoning, calls) = said(&events(
            crate::formats::inkling().without_reasoning(),
            "<|message_model|>",
            INKLING_TURN,
        ));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("check sourcesHere is the answer.", "", 1)
        );
    }

    #[test]
    fn without_reasoning_reads_inklings_call_after_a_thinking_message() {
        let format = crate::formats::inkling().without_reasoning();
        assert!(format.validate().is_ok());
        let (content, reasoning, calls) = said(&events(format, "<|message_model|>", INKLING_TURN));
        assert_eq!(reasoning, "");
        assert_eq!(calls, 1);
        assert_eq!(content, "check sourcesHere is the answer.");
    }

    #[test]
    fn without_reasoning_drops_the_message_frame_of_addressed_messages() {
        let format = crate::formats::muse_spark().without_reasoning();
        let no_tools = crate::formats::muse_spark()
            .without_calls()
            .without_reasoning();
        assert!(format.validate().is_ok() && no_tools.validate().is_ok());
        let prompt = "<|start|>user<|message|>Hi<|eot|><|start|>assistant";
        for (output, bare, read, written) in [
            (" to=user<|message|>Checking.", "Checking.", 0, ""),
            (
                " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>Checking.",
                "Hm.Checking.",
                0,
                "",
            ),
            (
                " to=commentary<|message|>One moment.<|eom|><|start|>assistant \
                 to=user<|message|>Checking.<|eot|>",
                "One moment.Checking.",
                0,
                "",
            ),
            (
                " to=self<|message|>Hm.<|eom|><|start|>assistant to=search<|message|>\
                 <atem:function_calls>\n<atem:invoke name=\"search\">\n\
                 <atem:parameter name=\"q\">rust</atem:parameter>\n</atem:invoke>\n\
                 </atem:function_calls><|eot|>",
                "Hm.",
                1,
                "<atem:invoke name=\"search\">\n<atem:parameter name=\"q\">rust</atem:parameter>\n\
                 </atem:invoke>",
            ),
        ] {
            let (content, reasoning, calls) = said(&events(format.clone(), prompt, output));
            assert_eq!(
                (content.as_str(), reasoning.as_str(), calls),
                (bare, "", read)
            );
            let (content, reasoning, calls) = said(&events(no_tools.clone(), prompt, output));
            assert_eq!(
                (content, reasoning.as_str(), calls),
                (format!("{bare}{written}"), "", 0)
            );
        }
    }

    #[test]
    fn without_reasoning_keeps_both_of_minimax_m3s_thought_markers() {
        let format = crate::formats::minimax_m3().without_reasoning();
        let output = "<mm:think>a thought</mm:think>an answer";
        let (content, reasoning, calls) = said(&events(format, "]~b]ai\n", output));
        assert_eq!(content, output);
        assert_eq!((reasoning.as_str(), calls), ("", 0));
    }

    #[test]
    fn without_reasoning_reads_a_call_after_a_thought_the_turn_starts_in() {
        let format = Format::new("e")
            .terminal("think_close", "</think>")
            .terminal("call_open", "<tool_call>")
            .terminal("call_close", "</tool_call>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("reasoning", "think_close", "outside")
            .transition("outside", "call_open", "call")
            .transition("call", "call_close", "outside")
            .calls(CallSyntax::Json)
            .turn_anchor("Assistant:")
            .starts_in("reasoning")
            .without_reasoning();
        assert!(format.validate().is_ok());
        let output =
            "a thought</think>\n<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>";
        let (content, reasoning, calls) = said(&events(format, "User: hi\nAssistant:", output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("a thought</think>\n", "", 1)
        );
    }

    #[test]
    fn without_reasoning_drops_the_thought_first_mark_with_the_thought() {
        let format = with_calls().thinks_first();
        assert!(format.validate().is_ok());
        assert!(format.without_reasoning().validate().is_ok());
    }

    #[test]
    fn without_reasoning_shows_a_close_the_thought_and_the_answer_share() {
        let shared = two_states().transition("content", "close", "content");
        let (content, reasoning, _) = said(&events(shared.without_reasoning(), "", "<a>Hm.</a>OK"));
        assert_eq!((content.as_str(), reasoning.as_str()), ("<a>Hm.</a>OK", ""));
    }

    #[test]
    fn a_stop_row_names_an_arguments_state() {
        let format = Format::new("stop")
            .terminal("open", "<call>")
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("content", "open", "call")
            .calls(CallSyntax::Json)
            .closes_at_stop("call");
        assert!(format.stop_closes(1));
        assert!(!format.stop_closes(0));
        assert!(format.validate().is_ok());
        assert_eq!(
            format.closes_at_stop("content").validate(),
            Err("format stop: a stop closes state \"content\", which holds no call".to_string())
        );
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"call\"")]
    fn a_stop_row_for_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().closes_at_stop("call");
    }

    fn gemma_anchors() -> Format {
        Format::new("anchors")
            .terminal("think_open", "<|channel>thought\n")
            .terminal("think_close", "<channel|>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .turn_anchor("<|turn>model\n")
            .turn_anchor("<tool_response|>")
    }

    #[test]
    fn the_last_anchor_of_either_kind_starts_the_turn_after_its_end() {
        let format = gemma_anchors();
        let turn = "<|turn>user\nWeather?<turn|>\n<|turn>model\n";
        assert_eq!(format.replay(turn), "<|turn>model\n");
        assert_eq!(format.turn(turn), ("", 0));
        let after_a_tool = "<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>\
                            response:f{}<tool_response|><|channel>thought\n";
        assert_eq!(
            format.replay(after_a_tool),
            "<tool_response|><|channel>thought\n"
        );
        assert_eq!(format.turn(after_a_tool), ("<|channel>thought\n", 0));
        let later_turn = "<|turn>model\n<tool_response|>Done.<turn|>\n<|turn>user\nThanks<turn|>\n\
                          <|turn>model\n";
        assert_eq!(format.turn(later_turn), ("", 0));
    }

    #[test]
    fn anchors_are_found_as_finditer_finds_them() {
        let doubled = Format::new("doubled")
            .state("content", Emits::Content)
            .turn_anchor("aa");
        // `finditer` takes `aa` at 0 and goes on from 2: the turn starts after the first two.
        assert_eq!(doubled.turn("aaa"), ("a", 0));
        assert_eq!(doubled.turn("aaaa"), ("", 0));
        let longest_first = Format::new("longest first")
            .state("content", Emits::Content)
            .turn_anchor("ab")
            .turn_anchor("a");
        assert_eq!(longest_first.turn("xab"), ("", 0));
        let shortest_first = Format::new("shortest first")
            .state("content", Emits::Content)
            .turn_anchor("a")
            .turn_anchor("ab");
        assert_eq!(shortest_first.turn("xab"), ("b", 0));
        let overlapping = Format::new("overlapping")
            .state("content", Emits::Content)
            .turn_anchor("<a><b>")
            .turn_anchor("<b>c");
        assert_eq!(overlapping.turn("<a><b>c"), ("c", 0));
        assert_eq!(overlapping.turn("<b>c<a><b>c"), ("c", 0));
    }

    #[test]
    fn the_last_anchor_is_the_last_match_of_a_scan_from_the_prompts_start() {
        fn scanned<'f>(format: &'f Format, prompt: &str) -> Option<(usize, &'f str)> {
            let mut last = None;
            let mut at = 0;
            while at < prompt.len() {
                let here = format
                    .anchors
                    .iter()
                    .find(|anchor| prompt.as_bytes()[at..].starts_with(anchor.text.as_bytes()));
                match here {
                    Some(anchor) => {
                        last = Some((at, anchor.text.as_str()));
                        at += anchor.text.len();
                    }
                    None => at += 1,
                }
            }
            last
        }
        let tables: [&[&str]; 12] = [
            &["aa"],
            &["ab", "a"],
            &["a", "ab"],
            &["aaa", "aa"],
            &["aa", "aaa"],
            &["aba", "bab"],
            &["ab", "ba", "b"],
            &["abc", "bca", "cab"],
            &["abab", "bc", "c"],
            &["aba", "ab"],
            &["abab", "a"],
            &["aab", "aba", "a"],
        ];
        let long = "-".repeat(1536);
        let frames = [
            ("", ""),
            ("", "-----"),
            ("--", "-------------"),
            ("｜", "｜｜｜｜"),
            ("", "｜｜｜｜｜｜｜｜｜｜｜"),
            ("a-", "-a-a-a-a-a-a-a-a-"),
            (long.as_str(), "-a-a-a-"),
            (long.as_str(), "-a-a-a-a-a-a-a-a-a-a-a-a-a-a-"),
        ];
        for anchors in tables {
            let format = anchors.iter().fold(
                Format::new("t").state("content", Emits::Content),
                |format, anchor| format.turn_anchor(anchor),
            );
            for length in 0..=6_u32 {
                for code in 0..3_usize.pow(length) {
                    let text: String = (0..length)
                        .map(|place| ['a', 'b', 'c'][code / 3_usize.pow(place) % 3])
                        .collect();
                    for (head, tail) in frames {
                        let prompt = format!("{head}{text}{tail}");
                        let found = format
                            .last_anchor(&prompt)
                            .map(|(at, anchor)| (at, anchor.text.as_str()));
                        assert_eq!(found, scanned(&format, &prompt), "{anchors:?} {prompt:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_prompt_without_an_anchor_replays_nothing_and_a_replay_gives_itself() {
        let format = gemma_anchors();
        assert_eq!(format.replay("hello "), "");
        assert_eq!(format.turn("hello "), ("", 0));
        assert_eq!(format.turn(""), ("", 0));
        for prompt in [
            "<|turn>model\n",
            "<|turn>model\n<|channel>thought\nPlan",
            "a<tool_response|>b<|turn>model\nc<tool_response|>d",
            "no anchor at all",
        ] {
            let kept = format.replay(prompt);
            assert_eq!(format.replay(kept), kept, "{prompt:?}");
            assert_eq!(format.turn(kept), format.turn(prompt), "{prompt:?}");
        }
    }

    #[test]
    fn an_anchor_names_the_state_the_output_starts_in() {
        let format = Format::new("nemotron 3")
            .terminal("think_close", "</think>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .transition("reasoning", "think_close", "content")
            .turn_anchor_starting_in("<|im_start|>assistant\n<think>\n", "reasoning")
            .turn_anchor_starting_in("<|im_start|>assistant\n<think></think>", "content")
            .turn_anchor_starting_in("<|im_start|>assistant\n<think>", "reasoning");
        assert!(format.validate().is_ok());
        assert_eq!(
            format.turn("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n"),
            ("", 1)
        );
        assert_eq!(
            format.turn("<|im_start|>assistant\n<think></think>"),
            ("", 0)
        );
        assert_eq!(format.turn("<|im_start|>assistant\n<think>"), ("", 1));
        assert_eq!(format.turn("<|im_start|>assistant\n<think>x"), ("x", 1));
    }

    fn opened_after_a_user_only() -> Format {
        two_states()
            .opens_turn("<|assistant|>")
            .unopened_turn_starts_in("inside", "<|end|>")
    }

    #[test]
    fn a_prompt_that_opens_no_turn_starts_the_output_where_the_unopened_row_says() {
        let format = opened_after_a_user_only();
        assert!(format.validate().is_ok());
        let unopened = Replay {
            state: 1,
            at_turn_start: false,
            begun: false,
        };
        assert_eq!(format.replayed("User: hi\nSystem: notes"), unopened);
        assert_eq!(format.replayed("User: why </a> there?"), unopened);
        assert_eq!(
            format.replayed("<|assistant|><a>t</a>answer<|end|>User: more</a>"),
            unopened
        );
        assert!(format.reasoning_open("User: hi"));
        let opened = |state, begun| Replay {
            state,
            at_turn_start: false,
            begun,
        };
        assert_eq!(format.replayed("User: hi<|assistant|>"), opened(0, false));
        assert_eq!(
            format.replayed("User: hi<|assistant|><a>"),
            opened(1, false)
        );
        assert_eq!(
            format.replayed("User: hi<|assistant|><a></a>"),
            opened(0, false)
        );
        assert_eq!(
            format.replayed("<|assistant|><a></a>Sure,"),
            opened(0, true)
        );
        assert_eq!(format.replayed(""), opened(0, false));
        assert_eq!(
            two_states()
                .opens_turn("<|assistant|>")
                .replayed("User: hi"),
            opened(0, true)
        );
    }

    #[test]
    fn an_opener_said_again_inside_an_open_message_opens_nothing() {
        let format = Format::new("messages")
            .terminal("message", "<m>")
            .terminal("thinking", "<t>")
            .terminal("end", "</m>")
            .state("header", Emits::Content)
            .state("thought", Emits::Reasoning)
            .state("ended", Emits::Wrapper)
            .transition("header", "thinking", "thought")
            .transition("header", "end", "ended")
            .transition("thought", "end", "ended")
            .transition("ended", "message", "header")
            .opens_turn("<m>");
        let inside = "hi</m><m><t>Par<m>is.";
        assert_eq!(format.replay(inside), "<m><t>Par<m>is.");
        assert_eq!(format.turn_start(inside), Some((6, "<t>Par<m>is.", 0)));
        assert_eq!(format.prompt_state(inside), 1);
        assert_eq!(format.replay("hi</m><m><t>Plan.</m><m>"), "<m>");
        assert_eq!(
            format.replay("</m><m><t>Plan.</m><m><t>Par<m>is."),
            "<m><t>Par<m>is."
        );
        assert_eq!(format.replay("<m><t>Par<m>is."), "<m><t>Par<m>is.");
        for prompt in [inside, "hi</m><m>", "<m><t>Par<m>is.", "no opener"] {
            let kept = format.replay(prompt);
            assert_eq!(format.replay(kept), kept, "{prompt:?}");
            assert_eq!(format.replayed(kept), format.replayed(prompt), "{prompt:?}");
        }
        let unclosed = Format::new("unclosed")
            .terminal("message", "<m>")
            .state("content", Emits::Content)
            .opens_turn("<m>");
        assert_eq!(unclosed.replay("<m>a<m>b"), "<m>b");
        let forced = format.with_forced_call(ForcedCall::Arguments);
        assert_eq!(forced.replay(inside), "<m><t>Par<m>is.");
        assert_eq!(forced.prompt_state(inside), 1);
    }

    #[test]
    fn an_unopened_turn_starts_in_the_thought_and_the_close_leaves_it() {
        let format = opened_after_a_user_only();
        let output = "a thought</a>an answer";
        for prompt in [
            "User: hi\nSystem: notes",
            "User: a</a>b<|assistant|><a>t</a>x<|end|>User: more\nSystem: notes",
        ] {
            let events = events(format.clone(), prompt, output);
            assert_eq!(events[0], crate::event::Event::ReasoningStart, "{prompt:?}");
            assert_eq!(
                said(&events),
                ("an answer".to_string(), "a thought".to_string(), 0),
                "{prompt:?}"
            );
        }
        for prompt in [
            "User: hi",
            "<|assistant|><a>t</a>x<|end|>User: more",
            "<|assistant|><a>",
        ] {
            let kept = format.replay(prompt);
            assert_eq!(format.replayed(kept), format.replayed(prompt), "{prompt:?}");
        }
        let shown = events(format.without_reasoning(), "User: hi", output);
        assert_eq!(
            said(&shown),
            ("a thought</a>an answer".to_string(), String::new(), 0)
        );
    }

    #[test]
    fn a_text_with_no_prompt_begins_inside_the_thought_whose_close_stands_first() {
        use crate::formats::{
            deepseek_v3_2, hy4, inkling2, kimi_k3::kimi_k3, minimax_m3, qwen3::qwen3,
        };
        let qwen3 = || qwen3(CallSyntax::Json);
        let straddling = format!("{}</think:opensource>a", "r".repeat(4094));
        for (format, text, prompt) in [
            (
                hy4(),
                "r</think:opensource>a",
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
            ),
            (
                deepseek_v3_2(),
                "r</think>a",
                "<｜Assistant｜><think>",
            ),
            (
                kimi_k3(),
                "r<|close|>response<|sep|><|close|>think<|sep|>",
                "<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>",
            ),
            (
                kimi_k3().without_reasoning(),
                "Hello!<|close|>response<|sep|>",
                "<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>",
            ),
            (
                qwen3(),
                "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": \"</think>\"}}\n</tool_call>",
                "<|im_start|>assistant",
            ),
            (
                inkling2(),
                "\n<|message_model|><|content_text|>ok<|end_message|>",
                "<|end_message|>",
            ),
            (
                hy4(),
                straddling.as_str(),
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
            ),
            (
                hy4(),
                "just an answer",
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
            ),
            (minimax_m3(), "r</mm:think>a", "]~b]ai\n"),
        ] {
            assert_eq!(format.unprompted(text), prompt, "{text:?}");
        }
    }

    #[test]
    fn a_prompt_that_ends_with_the_turns_end_keeps_the_end_alone() {
        let format = Format::new("ends")
            .terminal("open", "<a>")
            .terminal("close", "</a>")
            .state("content", Emits::Content)
            .state("inside", Emits::Reasoning)
            .transition("content", "open", "inside")
            .transition("inside", "close", "content")
            .opens_turn("<|assistant|>")
            .unopened_turn_starts_in("inside", "<|end|>");
        for prompt in [
            "User: hi<|end|>",
            "<|assistant|><a>t</a>answer<|end|>User: more<|end|>",
            "<|end|>",
        ] {
            let kept = format.replay(prompt);
            assert_eq!(kept, "<|end|>", "{prompt:?}");
            assert_eq!(format.replay(kept), kept, "{prompt:?}");
            assert_eq!(format.replayed(kept), format.replayed(prompt), "{prompt:?}");
            assert_eq!(format.prompt_state(prompt), 1, "{prompt:?}");
        }
        assert_eq!(
            format.replay("User: hi<|end|><|assistant|><a>"),
            "<|assistant|><a>"
        );
        assert_eq!(format.replay("User: hi<|end|>\n"), "User: hi<|end|>\n");
        assert_eq!(format.prompt_state("User: hi<|end|>\n"), 1);
        let crossing = Format::new("crossing")
            .state("content", Emits::Content)
            .state("inside", Emits::Reasoning)
            .opens_turn("ab")
            .unopened_turn_starts_in("inside", "bc");
        assert_eq!(crossing.replay("xabc"), "abc");
        assert_eq!(crossing.prompt_state("xabc"), 0);
        assert_eq!(crossing.replay("xab_bc"), "bc");
        assert_eq!(crossing.prompt_state("xab_bc"), 1);
    }

    #[test]
    fn an_unopened_row_needs_a_turn_opener_a_turn_end_and_a_state_without_a_call() {
        assert_eq!(
            two_states()
                .unopened_turn_starts_in("inside", "<|end|>")
                .validate(),
            Err(
                "format t: an unopened row needs a turn opener, whose absence leaves the turn \
                 unopened"
                    .to_string()
            )
        );
        assert_eq!(
            two_states()
                .opens_turn("<|assistant|>")
                .unopened_turn_starts_in("inside", "")
                .validate(),
            Err("format t: an unopened row with an empty turn end".to_string())
        );
        assert_eq!(
            Format::new("list")
                .terminal("open", "<call>")
                .state("content", Emits::Content)
                .state("call", Emits::Arguments)
                .transition("content", "open", "call")
                .calls(CallSyntax::Json)
                .opens_turn("<|assistant|>")
                .unopened_turn_starts_in("call", "<|end|>")
                .validate(),
            Err("format list: an unopened turn starts in \"call\", which holds a call".to_string())
        );
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"thought\"")]
    fn an_unopened_row_for_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states()
            .opens_turn("<|assistant|>")
            .unopened_turn_starts_in("thought", "<|end|>");
    }

    #[test]
    fn an_anchor_is_not_empty_and_a_table_names_an_opener_or_anchors() {
        assert_eq!(
            Format::new("empty")
                .state("c", Emits::Content)
                .turn_anchor("")
                .validate(),
            Err("format empty: an empty turn anchor".to_string())
        );
        assert_eq!(
            Format::new("both")
                .state("c", Emits::Content)
                .opens_turn("<|assistant|>")
                .turn_anchor("<|assistant|>")
                .validate(),
            Err("format both: a turn opener and turn anchors; a table names one".to_string())
        );
        let unchecked = Format::new("unchecked")
            .state("c", Emits::Content)
            .turn_anchor("")
            .turn_anchor("x");
        assert_eq!(unchecked.turn("axb"), ("b", 0));
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"thought\"")]
    fn an_anchor_starting_in_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().turn_anchor_starting_in("<turn>", "thought");
    }

    #[test]
    fn a_start_row_needs_a_first_state_without_a_call_and_no_opener() {
        let format = two_states().starts_in("inside");
        assert_eq!(format.start(), Some(1));
        assert!(format.validate().is_ok());
        assert_eq!(two_states().start(), None);
        assert_eq!(
            Format::new("list")
                .state("calls", Emits::Arguments)
                .state("content", Emits::Content)
                .calls(CallSyntax::JsonList)
                .starts_in("content")
                .validate(),
            Err("format list: a start row, but the first state \"calls\" holds a call".to_string())
        );
        assert_eq!(
            format.opens_turn("<turn>").validate(),
            Err(
                "format t: a start row needs the turn's start, which a turn opener replays"
                    .to_string()
            )
        );
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"thought\"")]
    fn a_start_row_for_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().starts_in("thought");
    }

    #[test]
    fn a_framing_row_names_a_state_of_content_or_wrapping() {
        let format = Format::new("framing")
            .terminal("open", "<call>")
            .state("outside", Emits::Content)
            .state("between", Emits::Wrapper)
            .state("thought", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("outside", "open", "call")
            .calls(CallSyntax::Json)
            .framing("outside")
            .framing("between")
            .framing("outside");
        let framed: Vec<usize> = (0..format.states())
            .filter(|&s| format.is_framing(s))
            .collect();
        assert_eq!(framed, [0, 1], "a state named twice is kept once");
        assert!(format.is_framing(0));
        assert!(format.is_framing(1));
        assert!(!format.is_framing(2));
        assert!(!format.is_framing(3));
        assert!(format.validate().is_ok());
        assert_eq!(
            format.clone().framing("thought").validate(),
            Err("format framing: state \"thought\" is framing, but it emits Reasoning".to_string())
        );
        assert_eq!(
            format.framing("call").validate(),
            Err("format framing: state \"call\" is framing, but it emits Arguments".to_string())
        );
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"outside\"")]
    fn a_framing_row_for_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().framing("outside");
    }

    #[test]
    fn a_trim_row_names_a_state_of_content_or_reasoning_that_is_not_framing() {
        let format = Format::new("trimmed")
            .terminal("open", "<call>")
            .state("content", Emits::Content)
            .state("thought", Emits::Reasoning)
            .state("between", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .state("outside", Emits::Content)
            .transition("content", "open", "call")
            .calls(CallSyntax::Json)
            .framing("outside")
            .trims("content")
            .trims("thought")
            .trims("content");
        let trimmed: Vec<usize> = (0..format.states())
            .filter(|&s| format.is_trimmed(s))
            .collect();
        assert_eq!(trimmed, [0, 1], "a state named twice is kept once");
        assert!(format.is_trimmed(0) && format.is_trimmed(1) && !format.is_trimmed(2));
        assert!(format.validate().is_ok());
        assert_eq!(
            format.clone().trims("between").validate(),
            Err("format trimmed: state \"between\" is trimmed, but it emits Wrapper".to_string())
        );
        assert_eq!(
            format.clone().trims("call").validate(),
            Err("format trimmed: state \"call\" is trimmed, but it emits Arguments".to_string())
        );
        assert_eq!(
            format.trims("outside").validate(),
            Err(
                "format trimmed: state \"outside\" is trimmed, but its text is framing".to_string()
            )
        );
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"answer\"")]
    fn a_trim_row_for_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().trims("answer");
    }

    #[test]
    fn a_kept_row_names_a_content_state_that_is_neither_framing_nor_trimmed() {
        let format = Format::new("kept")
            .terminal("open", "<c>")
            .state("content", Emits::Content)
            .state("thought", Emits::Reasoning)
            .state("between", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .state("outside", Emits::Content)
            .state("trimmed", Emits::Content)
            .transition("content", "open", "call")
            .calls(CallSyntax::Json)
            .framing("outside")
            .trims("trimmed")
            .keeps("content");
        assert!(format.is_kept(0) && !format.is_kept(5));
        assert!(format.validate().is_ok());
        for (state, why) in [
            ("thought", "it emits Reasoning"),
            ("between", "it emits Wrapper"),
            ("call", "it emits Arguments"),
            ("outside", "its text is framing"),
            ("trimmed", "it is trimmed"),
        ] {
            assert_eq!(
                format.clone().keeps(state).validate(),
                Err(format!("format kept: state {state:?} is kept, but {why}"))
            );
        }
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"answer\"")]
    fn a_kept_row_for_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().keeps("answer");
    }

    #[test]
    fn the_stop_tokens_kept_are_the_terminals_among_the_stops_each_once() {
        let format = two_states().terminal("call", "<|call|>").stop_tokens([
            "<|return|>",
            "<|call|>",
            "</a>",
            "<|call|>",
        ]);
        assert!(format.is_stop_token("<|call|>"));
        assert!(format.is_stop_token("</a>"));
        assert!(
            !format.is_stop_token("<|return|>"),
            "a stop the table has no terminal for is not kept"
        );
        assert!(!format.is_stop_token("<a>"));
        assert_eq!(format.stop_tokens, ["<|call|>", "</a>"]);
        assert!(
            !two_states()
                .stop_tokens(["<|call|>"])
                .is_stop_token("<|call|>"),
            "a stop named before its terminal is not one yet"
        );
        assert!(format.validate().is_ok());
    }

    fn shape(header: bool) -> CallShape {
        use crate::shape::{Arguments, Atom, Class, Dialect, NameSource, Pattern, Slot};
        let word = Class::new([('a', 'z')], false);
        let (header, name) = if header {
            let atoms = [
                Atom::Lit("<n=".into()),
                Atom::Run {
                    class: word.clone(),
                    min: 1,
                    max: None,
                    greedy: true,
                    capture: Some(Slot::Name),
                },
                Atom::Lit(">".into()),
            ];
            (Pattern(atoms.into()), NameSource::Header)
        } else {
            (Pattern::default(), NameSource::Literal("f".into()))
        };
        CallShape {
            header,
            name,
            arguments: Arguments::Json(Dialect::default()),
            trailer: Pattern::default(),
            word,
            hold_cap: 64,
        }
    }

    fn shaped(header: bool) -> CallSyntax {
        CallSyntax::Shaped(crate::shape::intern(shape(header)))
    }

    #[test]
    fn a_shaped_call_opens_from_a_state_that_holds_none() {
        let table = |syntax: CallSyntax| {
            Format::new("shaped")
                .terminal("open", "<c>")
                .terminal("close", "</c>")
                .state("content", Emits::Content)
                .state("call", Emits::Arguments)
                .transition("content", "open", "call")
                .transition("call", "close", "content")
                .calls(syntax)
        };
        assert!(table(shaped(true)).validate().is_ok());
        assert_eq!(
            table(shaped(true))
                .transition("call", "open", "call")
                .validate(),
            Err(
                "format shaped: a row from \"call\" into \"call\", both holding calls, but the \
                 call's header may not match, and then its terminal is the text of a state that \
                 holds none"
                    .to_string()
            )
        );
        assert!(
            table(shaped(false))
                .transition("call", "open", "call")
                .validate()
                .is_ok(),
            "a call with no header always opens at its terminal"
        );
        assert_eq!(
            table(shaped(true)).ignores("sep", "|").validate(),
            Err(
                "format shaped: terminal \"sep\" is ignored, which a shaped call cannot keep in \
                 place"
                    .to_string()
            )
        );
        for starts_in_a_call in [
            table(shaped(true)).starts_in("call"),
            table(shaped(true)).turn_anchor_starting_in("<turn>", "call"),
        ] {
            assert_eq!(
                starts_in_a_call.validate(),
                Err(
                    "format shaped: a shaped call opens through its terminal, but the turn may \
                     start in one"
                        .to_string()
                )
            );
        }
        let unnamed = CallSyntax::Shaped(crate::shape::intern(CallShape {
            name: NameSource::Body,
            ..shape(true)
        }));
        assert_eq!(
            table(unnamed).validate(),
            Err(
                "format shaped: the call's shape: the name comes from the arguments, which are \
                 no envelope"
                    .to_string()
            )
        );
    }

    #[test]
    fn the_prompts_replay_walks_the_rows_from_the_last_opener() {
        let format = two_states().opens_turn("<turn>");
        assert_eq!(format.prompt_state("<turn>"), 0);
        assert_eq!(format.prompt_state("<turn><a>"), 1);
        assert!(format.reasoning_open("<turn><a>"));
        assert!(!format.reasoning_open("<a><turn>"));
        assert!(!format.reasoning_open("<turn><a>x</a>"));
        assert!(
            format.reasoning_open("<turn></a><a>"),
            "a close in content is text"
        );
        assert!(
            format.reasoning_open("<turn><a></a"),
            "a cut close moves nothing"
        );
        assert!(format.reasoning_open("<a>"), "no opener: the whole prompt");
    }

    #[test]
    fn an_ignored_terminal_is_scanned_for_and_cannot_be_named_in_a_row() {
        let format = two_states().ignores("sep", "|");
        assert_eq!(
            format.terminal_texts().collect::<Vec<_>>(),
            ["<a>", "</a>", "|"]
        );
        assert!(format.ignored(2));
        assert!(!format.ignored(0));
    }

    #[test]
    #[should_panic(expected = "format t: no terminal named \"sep\"")]
    fn a_transition_on_an_ignored_terminal_is_a_programming_error() {
        let _ = two_states()
            .ignores("sep", "|")
            .transition("content", "sep", "inside");
    }

    #[test]
    #[should_panic(expected = "format t: no ignored terminal named \"close\"")]
    fn closers_dropped_behind_a_terminal_the_table_does_not_ignore_is_a_programming_error() {
        let _ = two_states().drops_closers_behind("close", &["close"]);
    }

    #[test]
    fn closers_dropped_behind_a_separator_need_a_table_without_a_start_row() {
        let format = two_states()
            .ignores("sep", "|")
            .drops_closers_behind("sep", &["close"]);
        assert!(format.validate().is_ok());
        assert_eq!(
            format.starts_in("inside").validate(),
            Err(
                "format t: a start row enters its first state afresh, which would lose a \
                 separator held for the closers dropped behind it"
                    .to_string()
            )
        );
    }

    #[test]
    #[should_panic(expected = "format t: no terminal named \"missing\"")]
    fn a_transition_on_a_terminal_the_table_lacks_is_a_programming_error() {
        let _ = two_states().transition("content", "missing", "inside");
    }

    #[test]
    #[should_panic(expected = "format t: no state named \"nowhere\"")]
    fn a_transition_to_a_state_the_table_lacks_is_a_programming_error() {
        let _ = two_states().transition("content", "open", "nowhere");
    }

    #[test]
    #[should_panic(expected = "a recovery row may only touch an arguments state to reopen it")]
    fn a_recovery_row_may_not_enter_an_arguments_state_from_content() {
        let _ = Format::new("t")
            .terminal("open", "<call>")
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .recovery_transition("content", "open", "call");
    }

    #[test]
    #[should_panic(expected = "a recovery row may only touch an arguments state to reopen it")]
    fn a_recovery_row_may_not_leave_an_arguments_state_to_content() {
        let _ = Format::new("t")
            .terminal("close", "</call>")
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .recovery_transition("call", "close", "content");
    }

    #[test]
    #[should_panic(expected = "a recovery row may only touch an arguments state to reopen it")]
    fn a_recovery_row_may_not_move_between_two_arguments_states() {
        let _ = Format::new("t")
            .terminal("open", "<call>")
            .state("content", Emits::Content)
            .state("call1", Emits::Arguments)
            .state("call2", Emits::Arguments)
            .recovery_transition("call1", "open", "call2");
    }
}
