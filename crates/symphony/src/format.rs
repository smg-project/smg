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
    /// One JSON object, `{"name": …, "arguments": {…}}`: Qwen3.
    Json,
    /// `<function=NAME>` and then `<parameter=KEY>` around each value's text, typed by the
    /// request's tools, which reach the engine with the request, with the family's spelling of a
    /// value that is not a string and where its template puts a value between the tags: Qwen 3.5
    /// and later and Qwen3-Coder (on a line of its own), Seed-OSS and MiMo (between the tags
    /// directly).
    Tagged(tagged::Spelling, tagged::Placement),
    /// The call's name as text, then `<arg_key>` and `<arg_value>` pairs, in the family's spelling
    /// of the four tags, typed by the request's tools: GLM, Hy4, Ling, IQuest. The terminals that
    /// enter and leave the state are the call's own markers, and the call's end carries the
    /// closing one.
    Keyed(keyed::Tags),
    /// Python calls, `name(key=value, ...)`, one or several, in the family's dialect: framed as
    /// its template frames them (one per line: Olmo 3; a Python list: LFM2.5, Llama 3.2's
    /// pythonic template), the values as it writes them (Python's words and quotes: LFM2.5; JSON,
    /// through `tojson`: Olmo 3). The region's markers are the terminals; each call ends at its
    /// own `)`, and the region's closing marker is wrapping. The assembler reads either framing
    /// and both spellings; the grammar derived from the table writes the dialect named.
    Pythonic(pythonic::Dialect),
    /// A JSON list of calls with no markers around it, or content: xLAM. The table's one state is
    /// an arguments state entered at the output's start, and the assembler decides at the first
    /// byte that is not whitespace.
    JsonList,
    /// One JSON call object, or several with `;` or whitespace between them, or a list of them,
    /// alone in the turn, after the family's call marker where the model writes one, or content:
    /// Llama 3.1's format, which the gateway's older `json` parser reads. The table's one state is
    /// an arguments state entered at the output's start, and the assembler decides at the first
    /// byte that is not whitespace: `{` is one call, and every further object after it, behind a
    /// `;` or behind whitespace alone, another; `[` a list, anything else content. The marker is
    /// the one the family's model writes before its first call, when the table names one
    /// (`<|python_tag|>`, the token Llama 3.1's template reserves for a call): read at the output's
    /// start only and dropped as the template's wrapping, so that an output with it and one without
    /// read the same. A table with a row into its arguments state and no call marker (Command)
    /// reads the same between its markers, where text in place of the calls is malformed. The
    /// engine picks that reading for the table as a whole, as it picks the framed list for
    /// [`Self::JsonList`]: every call of such a table reads so, one the turn starts in included.
    JsonAlone(Option<&'static str>),
    /// Python dict literals, `{'name': 'NAME', 'arguments': {…}}`, in one Python list or one
    /// alone, with no markers around them, or content: Sarashina. The table's one state is an
    /// arguments state entered at the output's start, and the assembler decides at the first
    /// byte that is not whitespace: `[` with a `{` behind it is the list, `{` one call,
    /// anything else content. Each dict is read whole as the Python literal it is (either
    /// quote, `True`, `False`, `None`, nested lists and dicts) and its call leaves whole. The
    /// marker is the one the family's model writes before its calls, when the table names
    /// one (`<|tool_calls|>`): read once, at the output's start or after the turn's text,
    /// which is content, and dropped as the template's wrapping. [`Self::JsonAlone`] reads
    /// its marker at the output's start alone.
    PythonDicts(Option<&'static str>),
    /// An XML tree of arguments: `<invoke name="…">`, then one element per argument, `<key>` to
    /// `</key>`, nested for an object and with `<item>` elements for a list, typed by the request's
    /// tools at every depth: MiniMax M3. The terminal that enters the state is the invoke tag's
    /// opening, and the one that leaves it is `</invoke>`, which the call's end carries.
    Xml,
    /// Parameters named by an attribute: the arguments state is one `<invoke name="…">` block
    /// whose `<parameter name="…">` tags carry the key in the attribute, typed by the request's
    /// tools or by an attribute of the tag, in the family's spelling of the tags: MiniMax M2,
    /// dots3, MiniCPM5, DeepSeek's DSML, Kimi K3's XTML. The terminal that enters the state is the
    /// invoke tag's opening, and the one that leaves it is the invoke's closing tag, which the
    /// call's end carries.
    Attributed(tagged::attributed::Tags),
    /// The tool's name as text, then this marker, then one JSON object `{"name": …, "args": …}`:
    /// Inkling, whose every message starts the arguments state and says what it is only after
    /// its opener (`<|content_thinking|>`, `<|content_text|>`, or the name and the marker). The
    /// terminals that leave the state are the message's own; the object's close is the call's end,
    /// and the message's closing terminal is the region's.
    NamedJson(&'static str),
    /// The tool's name as text, then `marker`, then the arguments object alone: Mistral's
    /// `[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}`, where the terminal that enters the state
    /// is the call's opener, which also opens the next call, the object's close is the call's end,
    /// and the region ends at the next call's opener or the end of the turn, since the template
    /// writes no closing marker; or DeepSeek V3.1's and V3's calls in a block, each with a close
    /// of its own. `between_calls` is what the template writes between two calls of a block (V3's
    /// newline; nothing for V3.1 and Mistral), wrapping the table drops and the structural tag
    /// writes.
    NamedArguments {
        marker: &'static str,
        between_calls: &'static str,
    },
    /// The arguments object alone, named by the function the request forces
    /// (`Declared::forced`): what the engine writes under the JSON-schema constraint the gateway
    /// builds when `tool_choice` names a function, the one shape known from the request rather
    /// than from the model. The table's one state is an arguments state entered at the output's
    /// start; the object's close ends the call, and what follows is wrapping or malformed.
    ForcedArguments,
    /// The list of `{"name": …, "parameters": …}` objects alone: what the engine writes under the
    /// JSON-schema constraint the gateway builds for a required call. Read as
    /// [`Self::JsonAlone`] reads a list with no marker, but for what the end of the stream leaves
    /// of an open one: the engine held the output to the list, so its separators, an object cut
    /// before its arguments began and what a started call's object held behind its arguments are
    /// refused, never content.
    ForcedList,
    /// Gemma's `call:NAME{key:value,…}`: keys bare, a string between two tokens, numbers and
    /// words bare, lists and objects nested the same way, the keys sorted by the template, in the
    /// family's spelling of the string token and the null word (Gemma 4: `<|"|>` and `null`;
    /// FunctionGemma: `<escape>` and `None`). The terminals that enter and leave the state are the
    /// call's own markers, and the call's end carries the closing one.
    Gemma(gemma::Spelling),
    /// A call given as data, as a response template writes one: what follows the region's
    /// terminal (the header, which may capture the tool's name), how the arguments are written,
    /// and what comes after them before the region's closing terminal (see
    /// [`CallShape`]). The terminal that enters the state opens a call only when the header after
    /// it matches; otherwise it is the text of the state it came in. A closing terminal closes the
    /// region only where the trailer ends right before it, and is the call's end; otherwise it is
    /// the call's text. The stream's stop, where [`Format::closes_at_stop`] names the state, closes
    /// one JSON value or object where the trailer ends with the stream, and tagged parameters
    /// wherever the trailer stands. The shape is [`intern`](crate::shape::intern)ed, so the syntax
    /// stays `Copy`.
    Shaped(&'static CallShape),
}

/// Whether calls of `syntax` are one JSON value each (the object is the call), so that a quoted
/// spelling inside their arguments is a string's text under the JSON-answer option; the tagged,
/// keyed, XML, pythonic, Gemma and shaped syntaxes carry their values otherwise. Every syntax is
/// classed by name: a new one does not compile until it is. One classing for the table's own
/// calls ([`Format::json_calls`]) and for the syntax an engine builds an assembler of.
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
    /// The tags the syntax writes inside a call besides the table's terminals: the markers a
    /// grammar writes inside a call's region, which free text before a call may not write (the
    /// named-arguments marker excepted: it stands only after the call's opener, a terminal the
    /// text cannot write, and in one table it is ordinary text a thought may hold, so the
    /// grammar's `excluded_but` leaves it writable), and which a client that shows a call as
    /// text has to strip. JSON, Python and xLAM's list have
    /// none, their calls being their own text, and neither has MiniMax M3's XML tree, whose
    /// element tags are the arguments' keys. A call given as data has its parameters' (see
    /// [`CallShape::tag_texts`]).
    pub fn tag_texts(&self) -> Vec<&'static str> {
        match self {
            Self::Tagged(..) => tagged::assembler::TAGS.to_vec(),
            Self::Keyed(tags) => vec![
                tags.key_open,
                tags.key_close,
                tags.value_open,
                tags.value_close,
            ],
            // XTML's `<|sep|>` ends a tag's tail and is a marker of its own.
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
    /// A call's arguments, assembled by the format's call syntax.
    Arguments,
    /// The template's wrapping between calls: whitespace is `Dropped { Wrapper }`, anything else
    /// `Malformed`, the whitespace between two runs of it the model's (`Engine::wrapping`).
    Wrapper,
}

/// How much whitespace a JSON answer may hold between its tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Whitespace {
    /// As much as JSON allows, which is without end.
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
    /// The arguments object alone, of the function the request names
    /// ([`CallSyntax::ForcedArguments`]).
    Arguments,
    /// A list of `{"name": …, "parameters": …}` objects, as a required call writes them
    /// ([`CallSyntax::ForcedList`]).
    List,
}

/// How the output begins under a table that reads a thought in the place of a reader that
/// took no prompt ([`Format::thought_starts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ThoughtStart {
    /// Where the replay of the prompt leaves the turn: every table as it is defined.
    #[default]
    ByPrompt,
    /// Inside the thought, whatever the prompt holds and whatever the request's thinking
    /// switch says.
    Inside,
    /// Outside the thought, unless the request's thinking switch says the output begins
    /// inside it; the prompt's text decides nothing.
    BySwitch,
}

/// Where a call's id comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CallId {
    /// The engine's: the request's nonce the call's index steps on (`ids.rs`), the shape the
    /// gateway's older parsers mint.
    #[default]
    Minted,
    /// The call's header as the model wrote it, its surrounding whitespace and the literal that
    /// ends the header left out (`functions.get_weather:0` for the Kimi K2 line): a family whose
    /// templates render a turn's ids back into the prompt keeps the id the model will see again,
    /// and a tool result pairs with its call by the id the model gave. A header whose id repeats
    /// one already given in the response takes the minted id instead, so a response's ids stay
    /// distinct. Only a call given as data whose header names the call has one.
    Header,
}

/// The text that opens the model's turn, with its reverse finder built once with the table:
/// the turn's start is found from the opener's last occurrence, and a request searches for it
/// two or three times (the replay, the turn, an unopened turn), so the searcher's preprocessing
/// of the needle is paid here, not on every search.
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

    /// The byte offset where the opener last occurs in `prompt`, as `str::rfind` finds it.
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

/// One format's table. Built with [`Format::new`] and the methods that add a row each; the
/// first state added is the initial one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Format {
    name: String,
    terminals: Vec<Terminal>,
    /// The terminals' texts as the engine's scanner takes them ([`Self::terminal_texts`]), built
    /// once here and shared by every scanner the format makes, so that a request copies nothing.
    scanner_markers: Arc<[String]>,
    states: Vec<State>,
    transitions: Vec<Transition>,
    /// Parser-only boundary tolerance; grammars retain the canonical transitions.
    leading_transitions: Vec<Transition>,
    /// Parser-only recovery rows, followed after text as well, for a terminal the model writes
    /// where the canonical rows have none; grammars retain the canonical transitions.
    recovery_transitions: Vec<Transition>,
    /// The ignored terminal that closers are dropped behind, and those closers, a bit per
    /// terminal ([`Self::drops_closers_behind`]); parser-only, as the recovery rows.
    closer_guard: Option<usize>,
    dropped_behind_guard: u64,
    calls: Option<CallSyntax>,
    /// Where a call's id comes from.
    call_id: CallId,
    turn_opener: Option<TurnOpener>,
    /// The turn anchors, in the order a match at one place prefers them.
    anchors: Vec<Anchor>,
    /// The state a turn starts in when it does not start with a terminal.
    start: Option<usize>,
    /// The state a turn starts in when the prompt opens no turn for the model, and the text that
    /// ends a turn the model wrote in the prompt.
    unopened: Option<Unopened>,
    structural_tokens: Vec<String>,
    /// The texts of the tokens the engine stops on that are terminals.
    stop_tokens: Vec<String>,
    /// The stop tokens a request under the table sends the engine: each text with the id the
    /// format's own encoding holds it under.
    engine_stops: Vec<(String, u32)>,
    /// How a shaped call's values read.
    values: Values,
    thinks_first: bool,
    /// Whether the prompt alone says that the thought is open
    /// ([`Self::thought_is_by_prompt_alone`]).
    prompt_alone: bool,
    /// How the output begins where the table reads no prompt text ([`Self::thought_starts`]).
    thought_start: ThoughtStart,
    /// The text of the table's own that leaves the turn inside its thought, kept with
    /// [`Self::thought_starts`]: what [`Self::seed`] hands a reader that begins there.
    thought_seed: String,
    /// The opener of a thought laid on this table beside an opener of its own, both standing
    /// as turn anchors ([`Self::with_thought_of`]): what [`Self::unprompted`] writes for the
    /// turn's opener of such a pair.
    paired_opener: Option<String>,
    /// The turn is a run of addressed messages ([`Format::addressed_messages`]).
    addressed_messages: bool,
    /// Whether the thought's close ends every message of the conversation alike, so that a
    /// prompt's end says nothing of the thought.
    close_ends_every_message: bool,
    /// Whether the table reads a call where the request declares no tool
    /// ([`Self::reads_calls_without_tools`]).
    reads_undeclared_calls: bool,
    /// The key under which the model's chat template reads the thought of an assistant turn
    /// that holds calls ([`Self::thought_key_beside_calls`]).
    thought_key_beside_calls: Option<&'static str>,
    /// Whether the model's chat template joins the description of every declared tool to a
    /// text ([`Self::needs_tool_descriptions`]).
    needs_tool_descriptions: bool,
    /// Whether the model's chat template writes the first call of an assistant message and no
    /// other ([`Self::one_call_a_message`]).
    one_call_a_message: bool,
    /// Whether the JSON of a call's arguments, as the layout writes it, holds none of the
    /// terminals that leave the call ([`Self::keeps_exits_out_of_json`]).
    keeps_exits_out_of_json: bool,
    marker_tokens: Vec<String>,
    /// How the model's chat template writes a turn, where the table holds one.
    layout: Option<Box<Layout>>,
    /// How much whitespace the answer's JSON may hold between its tokens.
    answer_whitespace: Whitespace,
    /// The syntax of the calls a reader of calls takes after this table
    /// ([`Self::without_calls_as_written`]), where each is one JSON value: under the
    /// JSON-answer option the engine names the bytes of a handed call's value with its
    /// assembler.
    handed_calls: Option<CallSyntax>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Terminal {
    name: String,
    text: String,
    /// Dropped wherever it stands, never a move.
    ignored: bool,
    /// Read as content text where it moves the engine, in place of being dropped: a table's
    /// variant shows the markers of the channel a request does not separate.
    shown: bool,
    /// Frames the turn's messages where the table starts in a message header
    /// ([`Format::message_framing`]): the template's protocol in every variant, shown by
    /// [`Format::without_calls_as_written`] alone.
    /// Set by [`Format::without_calls`], which reads the header before it becomes content, so
    /// that a variant made after it keeps the framing dropped, or shows all of it where the
    /// frame is handed on as written.
    frames_messages: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    name: String,
    emits: Emits,
    /// The template discards the state's text (the framing row).
    framing: bool,
    /// The state's text is trimmed stay by stay (the trim row).
    trimmed: bool,
    /// The state's text stands as written, whitespace alone included (the kept row).
    kept: bool,
    /// The stream's stop closes the call open in the state (the stop row).
    closes_at_stop: bool,
    /// A request's variant made the state content ([`Format::without_reasoning`],
    /// [`Format::without_calls`]): a marker with no row out of it is its text and adds no
    /// malformed run of its own, as the table the variant was made of added none there (a
    /// thought's marker is the thought's text; a call's header is the call's to judge).
    remade: bool,
    /// The state held a call of one JSON value that the variant hands on to a reader of calls
    /// ([`Format::without_calls_as_written`]).
    json_handed: bool,
    /// The state was the thought of a table that reads the thought of another in its place
    /// ([`Format::with_thought_of`], which alone sets it): its text is content where the
    /// model wrote it and no answer is written in it ([`Format::is_replaced`]).
    replaced: bool,
}

/// What the replay of a prompt leaves ([`Format::replayed`]): the state the output starts in,
/// whether the turn's first piece is still to come, and the stay the output continues.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Replay {
    /// The state the walk ends in; where the prompt left a call open, the state the turn started
    /// in.
    pub(crate) state: usize,
    /// Whether the turn's first piece is still to come, for a table with a start row.
    pub(crate) at_turn_start: bool,
    /// Whether the prompt wrote text other than whitespace in the stay the output continues: a
    /// prefill the output goes on with. The turn opener and the table's markers are the
    /// template's framing, not the stay's text.
    pub(crate) begun: bool,
}

/// A literal that starts the model's turn in the prompt, and the state the output starts in after
/// it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Anchor {
    text: String,
    state: usize,
}

/// The unopened row: the state the output starts in when the prompt opens no turn for the model,
/// and the text that ends a turn the model wrote in the prompt, after which the turn opener would
/// have to be written again.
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

/// A row that names a state or terminal the table does not have. Definitions are written in the
/// crate, so this is a programming error, and the builder panics with the name.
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
            anchors: Vec::new(),
            start: None,
            unopened: None,
            structural_tokens: Vec::new(),
            stop_tokens: Vec::new(),
            engine_stops: Vec::new(),
            values: Values::Inferred,
            thinks_first: false,
            prompt_alone: false,
            thought_start: ThoughtStart::ByPrompt,
            thought_seed: String::new(),
            paired_opener: None,
            addressed_messages: false,
            close_ends_every_message: false,
            reads_undeclared_calls: false,
            thought_key_beside_calls: None,
            needs_tool_descriptions: false,
            one_call_a_message: false,
            keeps_exits_out_of_json: false,
            marker_tokens: Vec::new(),
            layout: None,
            answer_whitespace: Whitespace::Free,
            handed_calls: None,
        }
    }

    /// A terminal and its text spelling.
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

    /// The shared marker list follows the terminals: rebuilt when one is added (at build time,
    /// a handful of times per format), never per request.
    fn rebuild_scanner_markers(&mut self) {
        self.scanner_markers = self.terminal_texts().map(str::to_owned).collect();
    }

    /// A scanner over the format's terminals, numbered as [`Self::terminal_texts`] lists them:
    /// what [`Scanner::new`] over those texts would be, sharing the format's list.
    pub(crate) fn scanner(&self) -> Scanner {
        Scanner::sharing(Arc::clone(&self.scanner_markers))
    }

    /// A token of the model's vocabulary that the format's tags begin with (`<|open|>`,
    /// `<|close|>`). It reaches the engine whole or not at all, so a tail at the end of the output
    /// that begins with one and is the beginning of a terminal the state has a row for is a tag
    /// the end cut short, never the model's text: the engine drops it as it drops the whole tag,
    /// instead of releasing it as content. A tail shorter than the token stays text, as every
    /// parser keeps a partial marker at the end of the output; so does the beginning of a
    /// terminal the state keeps as text when whole.
    #[must_use]
    pub fn structural_token(mut self, text: &str) -> Self {
        self.structural_tokens.push(text.to_string());
        self
    }

    /// A state and what its text is; the first one added is where an output starts.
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
            replaced: false,
        });
        self
    }

    /// `from + on = to`: the terminal `on`, arriving in state `from`, moves the engine to `to`.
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

    /// Override a terminal's row only before substantive text in a stay. Once text begins,
    /// the terminal is literal. Used for M3's boundary closers, not its generated grammar.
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
        assert!(
            self.emits(row.from) != Emits::Arguments && self.emits(row.to) != Emits::Arguments,
            "{}: a recovery row may not touch an arguments state ({from} + {on} = {to}); the \
             engine reads a call's rows from the canonical table alone",
            self.name
        );
        self.recovery_transitions.push(row);
        self
    }

    /// The syntax of a call inside an arguments state.
    #[must_use]
    pub fn calls(mut self, syntax: CallSyntax) -> Self {
        self.calls = Some(syntax);
        self
    }

    /// Where a call's id comes from: the engine's nonce, or the call's header as the model wrote
    /// it ([`CallId::Header`]).
    #[must_use]
    pub fn call_id(mut self, source: CallId) -> Self {
        self.call_id = source;
        self
    }

    /// The arguments state `state` closes its call when the stream stops in it: the family ends
    /// its last call with a stop token, which the stop decoder hides, or a response template's
    /// reader closes the call's region at the end of its text. A stream cut for length,
    /// aborted, or ended with any finish but `Stop` is still cut; a driver hands a stop sequence of
    /// the request's over as such a finish (see the stop row in [`crate::format`]). The state must
    /// already be in the table.
    #[must_use]
    pub fn closes_at_stop(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].closes_at_stop = true;
        self
    }

    /// The template discards the text in `state`, a content or wrapper state: every byte of it is
    /// `Dropped { Wrapper }`, held bytes included, at every finish (see the framing row in
    /// [`crate::format`]). The state must already be in the table.
    #[must_use]
    pub fn framing(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].framing = true;
        self
    }

    /// The turn is a run of addressed messages: the framing state it starts in is the text
    /// between two messages, and every marker with a row into or out of that state that is not a
    /// call's is the header or the end of a message, the thought's as much as the answer's
    /// ([`Self::without_reasoning`] keeps that frame dropped). A table that starts in a framing
    /// state for another reason (a response template whose every field has an open) does not say
    /// it, and its thought keeps the tags the model wrote.
    #[must_use]
    pub(crate) fn addressed_messages(mut self) -> Self {
        self.addressed_messages = true;
        self
    }

    /// The text of `state`, a content or reasoning state, is trimmed stay by stay: whitespace at
    /// a stay's edges is `Dropped { Whitespace }` (see the trim row in [`crate::format`]). The
    /// state must already be in the table.
    #[must_use]
    pub fn trims(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].trimmed = true;
        self
    }

    /// The text of `state`, a content state, stands as written: whitespace alone in a stay is
    /// content (see the kept row in [`crate::format`]). The state must already be in the table.
    #[must_use]
    pub fn keeps(mut self, state: &str) -> Self {
        let state = self.state_named(state);
        self.states[state].kept = true;
        self
    }

    /// The texts among `stops` (the model's end-of-sequence and stop tokens) that are terminals of
    /// the table, each kept once in the order given; other texts are not kept. The terminals must
    /// already be in the table. Parsing does not change, since the stop decoder hides these
    /// tokens; [`Self::is_stop_token`] tells a constraint derived from the table which closing
    /// terminals the model's stop writes.
    #[must_use]
    pub fn stop_tokens<'t>(mut self, stops: impl IntoIterator<Item = &'t str>) -> Self {
        for stop in stops {
            let terminal = self.terminals.iter().any(|terminal| terminal.text == stop);
            if terminal && !self.stop_tokens.iter().any(|known| known == stop) {
                self.stop_tokens.push(stop.to_string());
            }
        }
        self
    }

    /// Whether `text` is a terminal of the table that is a token the engine stops on
    /// ([`Self::stop_tokens`]): a region it closes ends at the model's stop, so a constraint can
    /// end that region with no text of its own.
    pub fn is_stop_token(&self, text: &str) -> bool {
        self.stop_tokens.iter().any(|stop| stop == text)
    }

    /// The stop tokens the table keeps ([`Self::stop_tokens`]), in the order given.
    pub(crate) fn stop_token_texts(&self) -> &[String] {
        &self.stop_tokens
    }

    /// The stop tokens a request under the table sends the engine as stop token ids, in the
    /// order given ([`Self::engine_stops`]), each with the id the format's own encoding holds
    /// it under: the engine ends a turn at them whatever end ids the checkpoint's own files
    /// list.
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

    /// The stop tokens a request under the table sends the engine as stop token ids, in the
    /// order the table gives them; empty where the table names none. Each is its text and the
    /// id the format's own encoding holds it under: a caller sends the id the tokenizer its
    /// worker serves holds the text under. Where that tokenizer holds the text as no single
    /// token, the id given here stands in only for a model that marks the table itself (by its
    /// cards, or by its name in the registry where no parser name decides); any other model
    /// the table reads is sent no id for that stop, since the id given here may be some other
    /// token of its vocabulary.
    pub fn engine_stops(&self) -> &[(String, u32)] {
        &self.engine_stops
    }

    /// The table's shaped calls read their values with `reader`: a tagged value's text by the
    /// shape's parser, typed by the parameter's schema; a member of JSON arguments held and typed
    /// where the reader says; a key written twice as it says. Without the row they read as the
    /// tagged tables read theirs ([`Inferred`](crate::shape::Inferred)). No other call syntax
    /// reads it.
    #[must_use]
    pub fn reads_values_with(mut self, reader: Arc<dyn ValueRead>) -> Self {
        self.values = Values::Reader(reader);
        self
    }

    /// The reader a shaped call's values read with.
    pub(crate) fn value_reader(&self) -> Values {
        self.values.clone()
    }

    /// The text that opens the turn the model writes, `<|im_start|>assistant` for ChatML: the
    /// prompt's replay starts at its last occurrence, or, where the text is one of the table's
    /// terminals, at the opener of the message the prompt left open.
    #[must_use]
    pub fn opens_turn(mut self, text: &str) -> Self {
        self.turn_opener = Some(TurnOpener::new(text));
        self
    }

    /// A literal that starts the model's turn in the prompt, as a response template's
    /// `start_anchor`: the prompt's replay starts after the end of the last anchor found (see the
    /// turn anchors in [`crate::format`]), in the first state. Anchors added earlier are preferred
    /// where several match at one place.
    #[must_use]
    pub fn turn_anchor(mut self, text: &str) -> Self {
        self.anchors.push(Anchor {
            text: text.to_string(),
            state: 0,
        });
        self
    }

    /// A turn anchor after which the output starts in `state`: an anchor that already opened the
    /// thought, or closed it. The state must already be in the table.
    #[must_use]
    pub fn turn_anchor_starting_in(mut self, text: &str, state: &str) -> Self {
        let state = self.state_named(state);
        self.anchors.push(Anchor {
            text: text.to_string(),
            state,
        });
        self
    }

    /// The state a turn starts in when its first piece is not a terminal whose row leads into
    /// another state, as a response template's `^` alternative of the state's open (see the start
    /// row in [`crate::format`]). The state must already be in the table.
    #[must_use]
    pub fn starts_in(mut self, state: &str) -> Self {
        self.start = Some(self.state_named(state));
        self
    }

    /// The state the start row names, if the table has one.
    pub(crate) fn start(&self) -> Option<usize> {
        self.start
    }

    /// The state the unopened row names, if the table has one: where a turn starts when the
    /// prompt opens no turn for the model ([`Self::unopened_turn_starts_in`]).
    pub(crate) fn unopened_start(&self) -> Option<usize> {
        self.unopened.as_ref().map(|unopened| unopened.state)
    }

    /// The state a turn starts in when the prompt opens no turn for the model (see the unopened
    /// row in [`crate::format`]): the prompt holds no turn opener, or `turn_end`, the text that
    /// ends a turn the model wrote in the prompt (`<｜end▁of▁sentence｜>`), follows the last one.
    /// DeepSeek's template writes no turn opener after a system message a latest reminder
    /// follows (the checkpoint's own encoder file, after no system message at all), so such a
    /// conversation leaves the turn unopened, and the model, which thinks unless told not to,
    /// starts inside its thought. Nothing of such a prompt is
    /// replayed. The state must already be in the table; the table must name a turn opener, or
    /// turn anchors, the last of which found in the prompt then stands for the last opener.
    #[must_use]
    pub fn unopened_turn_starts_in(mut self, state: &str, turn_end: &str) -> Self {
        let state = self.state_named(state);
        self.unopened = Some(Unopened {
            state,
            end: turn_end.to_string(),
        });
        self
    }

    /// The template writes the thought before every call and answer it renders: a property of the
    /// template and its rendering, not of the call syntax. The structural tags write the thought
    /// first where the prompt has not opened it ([`Format::grammar`], [`Format::answer_grammar`]);
    /// parsing does not change. The table must have a thought; the tags write it where it opens
    /// from the turn's own state and closes back there, and give `None` otherwise.
    #[must_use]
    pub fn thinks_first(mut self) -> Self {
        self.thinks_first = true;
        self
    }

    /// Whether the template writes the thought before every call and answer.
    pub(crate) fn writes_thought_first(&self) -> bool {
        self.thinks_first
    }

    /// The thought's close ends every message of the conversation alike, a user's and a tool's
    /// too (gpt-oss's `<|end|>`), so every generation prompt ends with it and with the text the
    /// layout writes after it, whatever the request says of thinking: such a prompt has closed
    /// no thought, and [`Self::thought_closed`] reads `false` for the table.
    #[must_use]
    pub(crate) fn close_ends_every_message(mut self) -> Self {
        self.close_ends_every_message = true;
        self
    }

    /// The model writes a call whatever the request declares, so the table reads one where the
    /// request declares no tool too ([`Self::reads_calls_without_tools`]).
    #[must_use]
    pub(crate) fn reads_undeclared_calls(mut self) -> Self {
        self.reads_undeclared_calls = true;
        self
    }

    /// The model's chat template reads the thought of an assistant turn that holds calls under
    /// `key`, and under no key a caller writes for every template
    /// ([`Self::thought_key_beside_calls`]).
    #[must_use]
    pub(crate) fn reads_thought_beside_calls_under(mut self, key: &'static str) -> Self {
        self.thought_key_beside_calls = Some(key);
        self
    }

    /// The model's chat template joins the description of every declared tool to a text, and
    /// renders no tool that holds none ([`Self::needs_tool_descriptions`]).
    #[must_use]
    pub(crate) fn joins_every_tool_description(mut self) -> Self {
        self.needs_tool_descriptions = true;
        self
    }

    /// The model's chat template writes the first call of an assistant message and no other,
    /// so a turn of several calls reaches it as one message a call
    /// ([`Self::one_call_a_message`]).
    #[must_use]
    pub(crate) fn writes_the_first_call_alone(mut self) -> Self {
        self.one_call_a_message = true;
        self
    }

    /// The reader ends a call at the first terminal that leaves it, wherever the JSON of its
    /// arguments stands, so a string of that JSON that spelled such a terminal would cut the
    /// call there: the tag the layout writes keeps those terminals out of the JSON
    /// ([`Self::json_holds_no_exit`]).
    #[must_use]
    pub(crate) fn keeps_exits_out_of_json(mut self) -> Self {
        self.keeps_exits_out_of_json = true;
        self
    }

    /// Whether the tag keeps the terminals that leave a call out of the JSON of its arguments.
    pub(crate) fn json_holds_no_exit(&self) -> bool {
        self.keeps_exits_out_of_json
    }

    /// The answer's JSON holds runs of whitespace of at most `run` characters between its tokens
    /// ([`Whitespace::Bounded`]): the structural tags write the bound into the answer's schema
    /// node ([`Format::answer_grammar`], the whole turn's grammar), where JSON otherwise admits
    /// whitespace without end. For a model that, held to its answer's JSON after a long thought by
    /// an engine starting the grammar at the first token, drifts into runs of tabs and newlines
    /// until the budget ends; its arrays and strings stay the schema's, and the calls' values are
    /// not bounded. Parsing does not change.
    #[must_use]
    pub fn bounds_answer_whitespace(mut self, run: u32) -> Self {
        self.answer_whitespace = Whitespace::Bounded(run);
        self
    }

    /// How much whitespace the answer's JSON may hold between its tokens.
    pub(crate) fn answer_whitespace(&self) -> Whitespace {
        self.answer_whitespace
    }

    /// The texts among `tokens` (the model's vocabulary's added tokens, by their text) that the
    /// table's markers are made of: a terminal, a structural token or one of the call syntax's
    /// tags that is one token, or a token inside one (`<|open|>` in Kimi K3's tags). The
    /// structural tags write each as that token wherever they write it inside a tag or between
    /// tags, so the model cannot spell it in ordinary tokens there; a tag's own begin and end and
    /// its triggers stay text. Parsing does not change. It reads the markers the table has when
    /// it is called, so it comes after the rows, and called again it replaces the set.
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

    /// The marker texts that are one token each, the longest first.
    pub(crate) fn marker_token_texts(&self) -> &[String] {
        &self.marker_tokens
    }

    /// How the model's chat template writes a turn of this table where the response template's
    /// patterns leave the text open ([`Layout`]), as whoever compiled the table learned it from a
    /// rendering. Parsing does not read it. The structural tags of a shaped call are written from
    /// it, a call under the JSON syntax takes its header and its trailer from it where the call
    /// it writes fits (the family's spelling otherwise), and every table's tags write a thought
    /// and an answer as it does ([`Format::grammar_for`], [`Format::answer_grammar`]).
    /// [`Layout::check`] says whether it fits the table; a shaped call whose layout does not fit
    /// has no tag, and a call under the JSON syntax is not shaped by one whose call does not
    /// fit. The text of that call's header is the giver's to get right: nothing reads it back.
    /// Given again, it replaces the one before.
    #[must_use]
    pub fn with_layout(mut self, layout: Layout) -> Self {
        self.layout = Some(Box::new(layout));
        self
    }

    /// The layout's text after the thought's close replaced by `after`, the close kept: a
    /// checkpoint group whose template writes other text there than its table's (the registry's
    /// `after`: the NVIDIA Nemotron 3 groups and Step 3.5 Flash write one newline before a call
    /// where the Qwen 3.5 template writes two). A table without a thought layout is left as it is.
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

    /// The table's layout, if it has one.
    pub fn layout(&self) -> Option<&Layout> {
        self.layout.as_deref()
    }

    /// The table for a request that does not separate reasoning (`separate_reasoning: false`), as
    /// the legacy path runs no reasoning parser then: the thought's text is content, and every
    /// marker that is not a call's is shown, read as content text where it moves the engine, so
    /// the bytes stay in the content as the model wrote them. The rows stay, so a call inside or
    /// after the thought reads as before, from wherever a start row, an anchor or the prompt's
    /// replay puts the turn. A call's markers are the terminals on the rows into or out of an
    /// arguments state or a calls wrapper, and the message frame's are the terminals with a row
    /// into or out of the frame (`Self::message_framing`): a table whose thought is framed by
    /// them alone (Inkling's, whose kind markers also move between the bodies) shows none, and
    /// neither does the variant [`Self::without_calls`] made of it. Where the turn starts in its
    /// own wrapper (Kimi K3's message), the markers with a row between that wrapper and the
    /// answer (the response tags, the message close) frame the answer, not the thought, and stay
    /// dropped on every row they move: the think tags the model wrote stay and the answer comes
    /// back bare, and a thought that the response tag itself ends runs straight into the answer.
    /// Where the table says its turn is a run of addressed messages
    /// (`Self::addressed_messages`: Muse Spark's, which starts in the text between two
    /// messages), every marker with a row into or out of that first state that is not a call's
    /// is the frame of a message, the thought's as much as the answer's, and stays dropped: the
    /// thought, an update and the answer come back as their bodies in the order the model wrote
    /// them, and a plain answer comes back bare. A call's marker reads as a call, or stays shown
    /// where [`Self::without_calls`] showed it: a call written with no tools declared comes back
    /// behind those bodies as the invoke the model wrote. Where
    /// [`Self::without_calls_as_written`] showed that frame, the thought's header is shown with
    /// it. A table that starts in a framing state
    /// without that word (one compiled from a response template whose every field has an open)
    /// shows the tags of its thought as every other table does.
    /// A marker whose every row stays in a content state (Command's response tags) frames the
    /// answer inside that state and is not shown here: it stays dropped, or stays shown where
    /// [`Self::without_calls`] showed it (a call's marker on a row inside its own region). A
    /// marker that also moves the engine (a template's one close for its answer and its thought)
    /// is shown as before. A state's own text rows stay with it: a trimmed stay is still
    /// trimmed, a framing state's text still dropped; and a tag the end cut short is still
    /// dropped, as the legacy parsers drop it on both their paths.
    /// A table without a thought changes only in what it shows; the thought-first mark and the
    /// layout, which serve the tags alone, go. A marker with no row out of the thought's state is
    /// its text and counts no malformed run, as in the table (`Self::is_remade`), so an output
    /// counts the same whether the request separates reasoning or not.
    #[must_use]
    pub fn without_reasoning(mut self) -> Self {
        let calls = self.terminals_of_calls();
        let framing = self.message_framing();
        let wrapped = self
            .states
            .first()
            .is_some_and(|state| state.emits == Emits::Wrapper);
        // Where the message frame is handed on as written, the thought's opener is too: nothing
        // is taken out of the text.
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
        for state in &mut self.states {
            if state.emits == Emits::Reasoning {
                state.emits = Emits::Content;
                state.remade = true;
            }
        }
        self.thinks_first = false;
        self.layout = None;
        self
    }

    /// The template opens the thought in some turns alone (behind a tool response), so a
    /// request's thinking switch says nothing about where a new turn starts: the replay of
    /// the prompt alone tells whether the model is inside its thought
    /// ([`Self::thought_is_by_prompt_alone`]). A fact of the thought: a pair takes it with
    /// the thought it lays ([`Self::with_thought_of`]). Parsing does not change.
    #[must_use]
    pub fn thought_by_prompt_alone(mut self) -> Self {
        self.prompt_alone = true;
        self
    }

    /// Whether the replay of the prompt alone tells that the model is inside its thought,
    /// without the request's thinking switch ([`Self::thought_by_prompt_alone`]). So it is
    /// for a table whose output begins inside its thought whatever the request says
    /// ([`ThoughtStart::Inside`]).
    pub fn thought_is_by_prompt_alone(&self) -> bool {
        self.prompt_alone || self.thought_start == ThoughtStart::Inside
    }

    /// The table read in the place of a reader of thoughts that took no prompt: `start` says
    /// how the output begins, and no text of a prompt decides it. [`Self::replay`] keeps
    /// nothing of a prompt; [`Self::reasoning_open`] answers `start` itself (inside the
    /// thought: yes; by the switch: no, which leaves the request's thinking switch to
    /// decide); and no prompt closed the thought or opened the answer
    /// ([`Self::thought_closed`], `Self::answer_opened`). A reader takes its start from
    /// [`Self::seed`]. The thought's opener read inside the thought is dropped, by a row of
    /// the parser alone where the table has none of its own there: an output that begins
    /// inside its thought and writes the opener all the same keeps none of it in the
    /// thought. [`ThoughtStart::ByPrompt`], a table without a thought and one that knows no
    /// text that leaves the turn inside its thought stay as they are.
    #[must_use]
    pub fn thought_starts(mut self, start: ThoughtStart) -> Self {
        let thinks = |state: &State| state.emits == Emits::Reasoning;
        let thought = self.states.iter().position(thinks);
        let Some(thought) = thought.filter(|_| start != ThoughtStart::ByPrompt) else {
            return self;
        };
        // Asked while the table still reads a prompt: the walk of its own text.
        let Some(seed) = self.replay_into(thought) else {
            return self;
        };
        self.thought_seed = seed;
        self.thought_start = start;
        let mut openers: Vec<usize> = self
            .transitions
            .iter()
            .filter(|row| row.to == thought && !thinks(&self.states[row.from]))
            .map(|row| row.on)
            .collect();
        openers.dedup();
        for on in openers {
            let read = |row: &Transition| row.from == thought && row.on == on;
            let rows = self.transitions.iter().chain(&self.leading_transitions);
            if !rows.chain(&self.recovery_transitions).any(read) {
                self.recovery_transitions.push(Transition {
                    from: thought,
                    on,
                    to: thought,
                });
            }
        }
        self
    }

    /// The text a reader of the response replays ahead of the output: the part of `prompt`
    /// the engine replays ([`Self::replay`]); for a table that reads no prompt text
    /// ([`Self::thought_starts`]), the table's own text that leaves the turn inside its
    /// thought where the output begins there (always, or where `thinking`, the request's
    /// decision on the thought, says so) and nothing where it begins outside. `thinking` is
    /// asked for [`ThoughtStart::BySwitch`] alone.
    pub fn seed<'a>(&'a self, prompt: &'a str, thinking: impl FnOnce() -> bool) -> &'a str {
        match self.thought_start {
            ThoughtStart::ByPrompt => self.replay(prompt),
            ThoughtStart::Inside => &self.thought_seed,
            ThoughtStart::BySwitch if thinking() => &self.thought_seed,
            ThoughtStart::BySwitch => "",
        }
    }

    /// Whether no text of a prompt decides where the output begins ([`Self::thought_starts`]).
    pub(crate) fn reads_no_prompt(&self) -> bool {
        self.thought_start != ThoughtStart::ByPrompt
    }

    /// The table for a pair of names, one that picks the reading of the calls and one that picks
    /// the reading of the thought: this table's calls with the thought of `other`'s table. This
    /// table keeps its calls and every row of them; its own thought becomes content as written
    /// ([`Self::without_reasoning`]); and the thought side of `other` is laid on the state the
    /// turn starts in, the first one. That side is data of `other`'s table alone: its reasoning
    /// states with their text rows; every row on a marker of the thought (a terminal with a row
    /// into or out of a reasoning state) whose two ends are each a reasoning state or a state
    /// outside `other`'s calls, the latter standing for this table's first state; and where a
    /// turn begins (the turn opener or the anchors, the unopened row, whether the thought's
    /// close ends every message), which this table takes in place of its own where `other`
    /// names an opener or an anchor and this table has no start row. A row of `other` into its
    /// calls is not laid, so a call's marker inside the thought is the thought's text, as a
    /// reader of thoughts alone leaves it. A marker of this table's own calls stays a call's:
    /// no row of the thought is laid on it. A marker both tables write is one terminal, dropped
    /// as the thought's: this table's rows on it go where a row of the thought takes their
    /// place or where they enter or leave its own former thought. Two tables whose thought
    /// sides are equal, and two with none, give this table unchanged, with the rows between
    /// its thought and its calls. The laid rows are the parser's alone (a boundary row stays
    /// one, every other row is a recovery row), so the grammar of the result is this table's
    /// without its thought, and a table that reads its calls from the output's first byte
    /// reads them so behind the thought too. The variants of a request
    /// ([`Self::without_reasoning`], [`Self::without_calls`]) are made of the result as of any
    /// table: where the request does not separate the thought, its markers are content as
    /// written and move nothing.
    ///
    /// Two rules keep the pair on the turn of the model. A row that leaves the thought for the
    /// space between two messages (the frame of a table that starts in a message header) is
    /// laid as one into this table's first state, so the marker that ends the thought's
    /// message closes the thought here too. And where both tables name a turn opener both
    /// start a turn, as turn anchors into the first state, the thought's first: the prompt of
    /// the model the calls are named for and the prompt of the thought's model are each
    /// replayed from the last turn, so a marker of the thought that an earlier message quotes
    /// opens none, and a prompt that holds neither opener is not replayed
    /// ([`Self::unprompted`] writes the thought's opener for such a pair). An unopened row
    /// the thought brings stays beside the two and is told by them: a prompt that holds
    /// neither, or whose last one is followed by the row's turn end, starts in the row's
    /// state.
    /// The pair takes the thought's word on the prompt as well
    /// ([`Self::thought_is_by_prompt_alone`]).
    #[must_use]
    pub fn with_thought_of(self, other: &Format) -> Self {
        let side = other.thought_side();
        if self.thought_side() == side {
            return self;
        }
        let thinks = |state: &State| state.emits == Emits::Reasoning;
        let own: Vec<bool> = self.states.iter().map(thinks).collect();
        let mut bare = self.without_reasoning();
        if side.is_none() {
            // A table that reads no thought lays none: this table without its own.
            return bare;
        }
        // The thought of `other` stands in the place of this table's own, whose former states
        // are content where the model wrote them: no answer is written in one.
        for (state, was_thought) in bare.states.iter_mut().zip(own) {
            state.replaced = was_thought;
        }
        bare.laid_with(other)
    }

    /// The table's thought side as [`Self::with_thought_of`] lays it, on a table of one content
    /// state: two tables read a thought alike where these are equal. `None` for a table without
    /// a reasoning state.
    fn thought_side(&self) -> Option<Format> {
        let thinks = |state: &State| state.emits == Emits::Reasoning;
        self.states.iter().any(thinks).then(|| {
            Format::new("")
                .state("answer", Emits::Content)
                .laid_with(self)
        })
    }

    /// This table with the thought side of `other` on its first state
    /// ([`Self::with_thought_of`]).
    fn laid_with(mut self, other: &Format) -> Self {
        let own_calls = self.terminals_of_calls();
        let regions = other.calls_regions();
        // Where a state of `other` stands here: a reasoning state behind this table's own, any
        // other state outside a call on the first state.
        let mut places: Vec<Option<usize>> = Vec::with_capacity(other.states.len());
        for (state, region) in other.states.iter().zip(&regions) {
            if state.emits == Emits::Reasoning {
                places.push(Some(self.states.len()));
                self.states.push(State {
                    name: format!("thought:{}", self.states.len()),
                    ..state.clone()
                });
            } else {
                places.push((!region).then_some(0));
            }
        }
        let thinks = |state: usize| other.emits(state) == Emits::Reasoning;
        // Out of a thought into the space between two messages (a state of the frame where
        // `other` starts in a message header): the marker ends the thought's message, and the
        // thought with it, so the row stands as one into this table's first state.
        let frame = other.message_frame();
        let leaves = |row: &Transition| thinks(row.from) && frame[row.to];
        let lists = [
            &other.leading_transitions,
            &other.transitions,
            &other.recovery_transitions,
        ];
        let markers: Vec<usize> = lists
            .iter()
            .flat_map(|rows| rows.iter())
            .filter(|row| thinks(row.from) || thinks(row.to))
            .map(|row| row.on)
            .collect();
        // The rows are laid for the parser alone: a boundary row as one, every other row as a
        // recovery row. So no canonical row enters this table's first state, whose calls read
        // as before where it holds them from the output's first byte, and the grammar of the
        // result is this table's.
        let mut laid: [Vec<Transition>; 2] = Default::default();
        for (list, rows) in lists.into_iter().enumerate() {
            let laid = &mut laid[list.min(1)];
            for row in rows.iter().filter(|row| markers.contains(&row.on)) {
                let to = places[row.to].or_else(|| leaves(row).then_some(0));
                let (Some(from), Some(to)) = (places[row.from], to) else {
                    continue;
                };
                let Some(on) = self.thought_terminal(&other.terminals[row.on], &own_calls) else {
                    continue;
                };
                if !laid.iter().any(|have| have.from == from && have.on == on) {
                    laid.push(Transition { from, on, to });
                }
            }
        }
        // This table's rows on a marker of the thought: one a laid row replaces, and one into
        // or out of its own former thought, which the marker no longer opens or closes.
        let on_thought = |on: usize| laid.iter().flatten().any(|row| row.on == on);
        let replaced = |row: &Transition| {
            let taken = |have: &Transition| have.from == row.from && have.on == row.on;
            on_thought(row.on)
                && (laid.iter().flatten().any(taken)
                    || self.states[row.from].remade
                    || self.states[row.to].remade)
        };
        let kept = |rows: &[Transition]| -> Vec<Transition> {
            rows.iter().filter(|row| !replaced(row)).copied().collect()
        };
        let own = [
            kept(&self.transitions),
            kept(&self.leading_transitions),
            kept(&self.recovery_transitions),
        ];
        let [canonical, mut leading, mut recovery] = own;
        let [laid_leading, laid_recovery] = laid;
        leading.extend(laid_leading);
        recovery.extend(laid_recovery);
        self.transitions = canonical;
        self.leading_transitions = leading;
        self.recovery_transitions = recovery;
        // Where a turn begins is the thought's to say: the prompt opens it or closes it.
        let begins = other.turn_opener.is_some() || !other.anchors.is_empty();
        if begins && self.start.is_none() {
            let own = self.turn_opener.take();
            self.paired_opener = None;
            self.turn_opener.clone_from(&other.turn_opener);
            self.anchors = other
                .anchors
                .iter()
                .filter_map(|anchor| {
                    Some(Anchor {
                        text: anchor.text.clone(),
                        state: places[anchor.state]?,
                    })
                })
                .collect();
            // Where both tables name an opener the prompt may be of either model: both start
            // a turn, as anchors into the first state (a table names an opener or anchors),
            // the thought's first, and the replay starts behind the last one found. An
            // unopened row the thought brings is told by the two as by one opener: a prompt
            // of the thought's own model opens its turn by the thought's opener.
            if let Some(own) = own {
                if let Some(thought) = self.turn_opener.take_if(|thought| thought.text != own.text)
                {
                    self.paired_opener = Some(thought.text.clone());
                    self.anchors = [thought.text, own.text]
                        .into_iter()
                        .map(|text| Anchor { text, state: 0 })
                        .collect();
                }
            }
            let holds_a_call = |state: usize| self.emits(state) == Emits::Arguments;
            self.unopened = other.unopened.as_ref().and_then(|row| {
                let state = places[row.state].filter(|&state| !holds_a_call(state))?;
                Some(Unopened {
                    state,
                    end: row.end.clone(),
                })
            });
            self.close_ends_every_message = other.close_ends_every_message;
        }
        self.prompt_alone = other.prompt_alone;
        self.rebuild_scanner_markers();
        self
    }

    /// The terminal of this table that reads `marker`, a marker of a thought laid on it
    /// ([`Self::with_thought_of`]): the one of the same text, dropped where it moves the
    /// engine, or a new one. `None` where that text is a marker of this table's calls
    /// (`calls`), which stays a call's.
    fn thought_terminal(&mut self, marker: &Terminal, calls: &[usize]) -> Option<usize> {
        let found = self
            .terminals
            .iter()
            .position(|terminal| terminal.text == marker.text);
        match found {
            Some(index) if calls.contains(&index) => None,
            Some(index) => {
                let terminal = &mut self.terminals[index];
                terminal.ignored = false;
                terminal.shown = false;
                terminal.frames_messages = false;
                Some(index)
            }
            None => {
                self.terminals.push(Terminal {
                    name: format!("thought:{}", marker.text),
                    text: marker.text.clone(),
                    ignored: false,
                    shown: false,
                    frames_messages: false,
                });
                Some(self.terminals.len() - 1)
            }
        }
    }

    /// The table for a request that declares no tools or whose `tool_choice` is `none`, as the
    /// legacy path runs no tool parser then: the arguments states and the calls wrappers are
    /// content, with no call syntax to read them, and a call's markers are shown, read as content
    /// text where they move the engine, so a call's bytes stay in the content as the model wrote
    /// them. The markers that frame the thought and the answer are not shown: a marker that also
    /// opens the thought, and, where the turn starts in a message header
    /// (`Self::message_framing`: Inkling's arguments state, which the message opener returns
    /// to and the thought and the answer open from), every marker of the message frame, which
    /// stays dropped in a variant made of this one too, but in [`Self::without_calls_as_written`],
    /// which shows those that open no thought; so the thought and the answer read as
    /// before, their markers dropped, and a call the model writes anyway is content between
    /// dropped framing, as the legacy reasoning parser leaves it. The turn's own wrapper, where
    /// a table starts in one (Kimi K3's message), is the turn's frame, not a calls region: it
    /// and its markers stay; so does the space between two messages of a message header's table
    /// (Inkling's ended message), whose whitespace is the template's with or without tools. A
    /// table whose output starts in its calls (`json`, `xlam`, `forced`) becomes content from
    /// its first byte. A state's own text rows stay with it, as in [`Self::without_reasoning`].
    /// A stop that closed a call closes nothing; the layout goes. A marker with no row out of a
    /// state made content here is its text and adds no malformed run of its own
    /// (`Self::is_remade`): in the table the call's syntax reads it and says what it is.
    #[must_use]
    pub fn without_calls(mut self) -> Self {
        // The variant reads no call, whatever its table says of a request that declares no tool.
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
        self.layout = None;
        self
    }

    /// [`Self::without_calls`] for a reader that takes the thought out of a whole text and hands
    /// the rest on to a reader of calls: where the turn starts in a message header
    /// (`Self::message_framing`: Inkling's), the markers of the message frame that open no
    /// thought are shown too, read as content text where they move the engine, so the text
    /// handed on keeps the frame of each message as the model wrote it, and the table reads its
    /// answer and each of its calls apart. A marker opens a thought where a row on it enters one
    /// from a state that is none: it stays dropped with the thought. A marker with rows that
    /// only stay inside a thought (Inkling 2's message opener, said again there) opens none and
    /// is shown where it frames a message; said inside the thought it is framing of the
    /// thought, and the engine drops it with the thought, so the text handed on holds no
    /// opener the reader of calls would take for a name. The space between two messages stays
    /// the template's. With [`Self::without_reasoning`], whichever is made first, the thought's
    /// opener is shown with the rest of the frame and every byte of the messages is content.
    /// Where the turn is a run of addressed messages (`Self::addressed_messages`: Muse Spark's,
    /// which starts in the text between two messages), the markers with a row into or out of
    /// that first state are the frame the same way, all but the thought's header: the header of
    /// an answer and of an update, a call's invoke and its close, and the end of every message
    /// but a call's closed whole (the thought's too, and the end that cuts a call) are shown, so
    /// the reader of calls finds the answer, an update and each call apart; the text between the
    /// messages, a call's ` to=NAME<|message|>` header and what follows its close in it, stays
    /// the template's, dropped. A
    /// table without the frame is its [`Self::without_calls`] but for one thing: under the
    /// JSON-answer option ([`Engine::reads_json_answer`](crate::Engine::reads_json_answer)) the
    /// engine reads the quote state in a call of one JSON value this variant hands on, over the
    /// bytes the table's own assembler names as the value: a spelling quoted inside its
    /// arguments is the arguments' text and the call is handed on whole, and a quote in its
    /// header, between calls or behind the value moves nothing, as in the table. Made of a
    /// [`Self::without_calls`] variant, which keeps no word of the calls' syntax, it flags no
    /// state: a marker quoted inside a call's arguments moves it as it moves that variant.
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
        // No marker, nothing that reads the quote state: such a table flags no state. A variant
        // this one is made of has no calls left and keeps what it flagged.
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

    /// The table for a request whose call the gateway's JSON-schema constraint forces, where the
    /// engine holds the output to the schema only once the model's thought is over: the output
    /// is the thought, as the table reads it, and then the JSON alone, with no call marker, no
    /// name outside the JSON and no answer. The thought's states stay, with every row into, out
    /// of and between them; every other state is one arguments state, the first, which reads
    /// the JSON as `written` says: the arguments of the function the request names
    /// ([`Declared::forcing`](crate::Declared::forcing)), or the list a required call writes
    /// ([`CallSyntax::ForcedList`]: what the end of the stream leaves of an open list is refused,
    /// never content).
    /// So the output starts in the call unless the prompt's replay, an anchor or the unopened
    /// row leaves it inside the thought, and the thought's close, wherever the table's own row
    /// led, opens the call.
    ///
    /// A row out of the arguments state is taken only before the JSON's first byte, where a
    /// marker is the template's framing: the thought's opener enters the thought, and any other
    /// marker with a row from a state that is now this one (an answer's opener) is dropped as
    /// wrapping. From the first byte on every marker is the call's text, which a JSON string
    /// may hold: the assemblers of the two syntaxes close at no terminal once their value began.
    /// A marker the table ignores is the call's text inside the value too, and wrapping the
    /// engine drops before the value and after it, as everywhere. The rows the parser alone
    /// reads (the leading and the recovery rows) are rows like the others here; where two
    /// states that are now one read a marker differently, the row the table lists first
    /// stands. An anchor that named a state other than a thought's names the arguments state.
    /// An unopened row that named one goes, since the row cannot name a state that holds a
    /// call ([`Self::validate`]), and so does a start row, the turn's first byte being the
    /// call's. The layout goes, and the call's id is the engine's. The table keeps its name:
    /// the model's table reads the output.
    ///
    /// A table without a thought becomes the arguments state alone, its markers dropped before
    /// the JSON: what [`forced`](crate::formats::forced()) and [`json`](crate::formats::json())
    /// read, for an output that is the JSON from its first byte. The variant
    /// [`Self::without_reasoning`] makes of this one reads the thought as content and keeps its
    /// markers dropped, which here are the rows into and out of the call.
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
            replaced: false,
        }];
        // Where each state of the table stands in the variant: a thought's state after the
        // arguments state, in the table's order, every other state at the arguments state.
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
        self.transitions = rows;
        self.leading_transitions = Vec::new();
        self.recovery_transitions = Vec::new();
        self.calls = Some(match written {
            ForcedCall::Arguments => CallSyntax::ForcedArguments,
            ForcedCall::List => CallSyntax::ForcedList,
        });
        self.call_id = CallId::Minted;
        self.layout = None;
        self
    }

    /// The states of the turn's frame where the table starts in a message header: an arguments
    /// state a row returns to (Inkling's, where the call's name follows the message's opener, so
    /// the state reads the call, and the thought and the answer open from it too), and the
    /// wrappers whose every row leads back into the frame (the space between two messages, where
    /// the thought, the answer and a call all close). All false for a table that starts anywhere
    /// else, or in its calls, which no row enters (`json`, `xlam`, `forced`).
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

    /// The terminals that frame the turn's messages ([`Self::message_frame`]): those with a row
    /// into or out of a state of the frame, which frame the thought and the answer as much as a
    /// call, and no variant shows but [`Self::without_calls_as_written`]. Empty for a table
    /// without the frame.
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

    /// The terminals that are a call's markers: those whose every row enters or leaves a call's
    /// region ([`Self::calls_regions`]). A terminal with a row between two other states as well
    /// (Kimi K3's message close) frames the turn, not a call.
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
    /// The corpus replay feeds it before a generation prompt's tail, since a table may key the
    /// turn's start on it ([`Self::unopened_turn_starts_in`]).
    pub fn turn_opener(&self) -> Option<&str> {
        self.turn_opener.as_ref().map(|opener| opener.text.as_str())
    }

    /// The texts that start the model's turn: the turn opener, or the turn anchors in the table's
    /// order; none for a table that names neither.
    pub(crate) fn turn_texts(&self) -> Vec<&str> {
        match self.turn_opener() {
            Some(opener) => vec![opener],
            None => self.anchors.iter().map(|anchor| &*anchor.text).collect(),
        }
    }

    /// Where the turn opener that opens the model's turn stands in `prompt`: the last one. Where
    /// the opener is one of the table's terminals, the model writes it at every message, and the
    /// last one may stand inside a body the prompt left open, where no row reads it as an
    /// opener: the turn then opens at the first opener after the last close before it, a close
    /// being another terminal that leads into a state from which the opener leads to the first
    /// state. A table whose rows name no close keeps the last opener.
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
        // No close in the rows, or the common prompt, whose last opener follows a close directly:
        // the last opener opens the turn, and no search is owed.
        if closes.peek().is_none() || closes.clone().any(|close| before.ends_with(close)) {
            return Some(last);
        }
        // Rows that name one close one after another (Inkling's three into `ended`): its search
        // is not repeated for the next of them.
        let mut searched = "";
        let closed = closes
            .filter(|&close| std::mem::replace(&mut searched, close) != close)
            .filter_map(|close| before.rfind(close).map(|at| at + close.len()))
            .max()
            .unwrap_or(0);
        let first = before[closed..].find(opener.text.as_str());
        Some(first.map_or(last, |at| closed + at))
    }

    /// Where the model's turn starts in `prompt`: where the last turn anchor found
    /// ([`Self::last_anchor`]), or else the turn's opener ([`Self::turn_opens_at`]), starts, the
    /// text after it, and the state the output starts in after it. `None` when the prompt holds
    /// neither.
    pub(crate) fn turn_start<'p>(&self, prompt: &'p str) -> Option<(usize, &'p str, usize)> {
        if !self.anchors.is_empty() {
            let (at, anchor) = self.last_anchor(prompt)?;
            return Some((at, &prompt[at + anchor.text.len()..], anchor.state));
        }
        let opener = self.turn_opener.as_ref()?;
        let at = self.turn_opens_at(prompt)?;
        Some((at, &prompt[at + opener.text.len()..], 0))
    }

    /// The part of `prompt` the engine replays to find the state the generation starts in: from
    /// the turn opener that opens the model's turn (the last one, or the open message's own
    /// where the opener is a terminal the model writes at every message), or the whole prompt
    /// when the table names none or the prompt does not hold it; for a table with turn anchors,
    /// from the start of the last anchor found, or nothing when the prompt holds none (the whole
    /// prompt where the table has an unopened row, which a prompt without an anchor starts
    /// in). A prompt that ends with the turn's end and opens no turn
    /// ([`Self::unopened_turn_starts_in`]) is not replayed: that end alone stands for it. A
    /// caller that keeps the prompt for a later `Input::Prompt` need keep only this: replayed
    /// again, it gives itself.
    pub fn replay<'p>(&self, prompt: &'p str) -> &'p str {
        if self.thought_start != ThoughtStart::ByPrompt {
            // No text of a prompt decides where the output begins ([`Self::thought_starts`]).
            return &prompt[prompt.len()..];
        }
        self.replayed_part(prompt)
    }

    /// [`Self::replay`]'s part of a text by the table's rows alone, as the walk of a text
    /// takes it ([`Self::turn`]): the table's own seed is walked so too ([`Self::seed`]),
    /// where the table keeps nothing of a request's prompt.
    fn replayed_part<'p>(&self, prompt: &'p str) -> &'p str {
        if let Some(unopened) = self.ends_unopened(prompt) {
            return &prompt[prompt.len() - unopened.end.len()..];
        }
        if !self.anchors.is_empty() {
            return match self.last_anchor(prompt) {
                Some((at, _)) => &prompt[at..],
                None if self.unopened.is_some() => prompt,
                None => &prompt[prompt.len()..],
            };
        }
        match self.turn_opens_at(prompt) {
            Some(at) => &prompt[at..],
            None => prompt,
        }
    }

    /// The bytes a piece of the replay stands for.
    fn piece_len(&self, piece: &Piece<'_>) -> usize {
        match piece {
            Piece::Text(text) => text.len(),
            Piece::Marker(index) => self.terminal_text(*index).len(),
        }
    }

    /// The text of `prompt` the engine replays, and the state the replay starts in: after the
    /// last turn anchor, in the state it names; otherwise [`Self::replay`]'s part, from the first
    /// state.
    pub(crate) fn turn<'p>(&self, prompt: &'p str) -> (&'p str, usize) {
        if self.anchors.is_empty() {
            return (self.replayed_part(prompt), 0);
        }
        match self.last_anchor(prompt) {
            Some((at, anchor)) => (&prompt[at + anchor.text.len()..], anchor.state),
            None => ("", 0),
        }
    }

    /// The last turn anchor in `prompt` and where it starts, found as `finditer` finds the
    /// alternation of the anchors: the earliest match, the first anchor in the table's order
    /// where several match there, then on from that match's end. Where the anchors start with
    /// one byte, the last place an anchor starts at is found by that byte from the prompt's end;
    /// where they start with different bytes, by each anchor's first byte in the prompt's tail
    /// alone, where a generation prompt holds its anchor. No match crosses a place that no
    /// anchor the scan would take crosses, so the scan starts at such a place at or before the
    /// one found and its matches are the whole scan's. A prompt whose last anchor stands behind
    /// more places of the anchors' one byte than the passes from its start would cost is scanned
    /// from its start, as is one whose tail holds none of the anchors that start with different
    /// bytes: each anchor's next occurrence is searched for again only once the matches have
    /// passed it, so the prompt costs one pass per anchor. An anchor with no text never matches.
    fn last_anchor(&self, prompt: &str) -> Option<(usize, &Anchor)> {
        let bytes = prompt.as_bytes();
        let anchors = || self.anchors.iter().filter(|anchor| !anchor.text.is_empty());
        let longest = anchors().map(|anchor| anchor.text.len()).max()?;
        let first = anchors().next()?.text.as_bytes()[0];
        let mixed = anchors().any(|anchor| anchor.text.as_bytes()[0] != first);
        // The anchor the scan takes where it stands at `at`.
        let taken =
            |at: usize| anchors().find(|anchor| bytes[at..].starts_with(anchor.text.as_bytes()));
        // The last place in `low..high` that `anchor` starts at, read back by its first byte.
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
            // A place that starts no anchor costs about as much as 384 bytes of one anchor's
            // pass from the start, and the passes read the whole prompt wherever its last
            // anchor stands: the walk yields to them once the places read so far cost what
            // they would. It then costs at most twice the passes, and a prompt that ends some
            // places behind its last anchor (a message the prompt left open) pays those places.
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
            // An anchor that crosses `from` starts within its own length before it.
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

    /// The state the turn starts in once its first piece decides it, for a table with a start row:
    /// the start row's state, unless the piece is a terminal whose row from `state` leads into
    /// another one, which wins as the longer match; then `state`. A terminal the table ignores
    /// decides nothing, and gives `None`. A table without a start row starts where it stands.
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

    /// Where `prompt` leaves the table: [`Self::turn`]'s text replayed over the rows from the state
    /// the turn starts in, the turn's first piece deciding its start where the table has a start
    /// row ([`Self::opening`]), a terminal the table ignores, or one with no row from where the
    /// walk stands, moving nothing; and the stay the output continues. A call the prompt left
    /// open is not entered: the walk rests where the turn started. The first state is no such
    /// call where the turn started elsewhere and a row led the walk back to it (a thought the
    /// prompt opened and closed, in a table whose first state holds the call, as a forced
    /// call's variant has it): the output starts there. A prompt that opens no turn
    /// for the model, where the table has an unopened row ([`Self::unopened_turn`]), is not
    /// replayed: the output starts in the row's state, with nothing begun. The engine starts the
    /// output where this leaves it, and [`Self::reasoning_open`] reads the same walk.
    pub(crate) fn replayed(&self, prompt: &str) -> Replay {
        if let Some(state) = self.unopened_turn(prompt) {
            return Replay {
                state,
                at_turn_start: false,
                begun: false,
            };
        }
        let (turn, start) = self.turn(prompt);
        // The turn opener's own bytes, where the replay begins with them: the template's framing,
        // not text of the stay.
        let framing = self
            .turn_opener()
            .filter(|opener| self.anchors.is_empty() && turn.starts_with(opener))
            .map_or(0, str::len);
        let mut scanner = self.scanner();
        let (mut state, mut rest) = (start, start);
        // Whether the prompt wrote text other than whitespace in the stay the output continues;
        // a marker is the template's, whether or not a row reads it here.
        let mut begun = false;
        let mut at = 0;
        // An anchor that names its own state leaves no start to choose.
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

    /// The state the unopened row names where `prompt` opens no turn for the model: the prompt is
    /// not empty and holds no turn opener, or the turn's end follows its last opener. `None` for a
    /// table without the row, and for a prompt that opens the turn, whose last opener is followed
    /// by the template's framing or the model's own text and no turn end. Where the table names
    /// turn anchors in the opener's place (a pair of two tables' openers,
    /// [`Self::with_thought_of`]), the last anchor found is that last opener.
    fn unopened_turn(&self, prompt: &str) -> Option<usize> {
        let unopened = self.unopened.as_ref()?;
        if prompt.is_empty() {
            return None;
        }
        if self.ends_unopened(prompt).is_some() {
            return Some(unopened.state);
        }
        let behind = match &self.turn_opener {
            Some(opener) => opener.rfind(prompt).map(|at| at + opener.text.len()),
            None if self.anchors.is_empty() => return None,
            None => self
                .last_anchor(prompt)
                .map(|(at, anchor)| at + anchor.text.len()),
        };
        let opened = behind.is_some_and(|at| !prompt[at..].contains(unopened.end.as_str()));
        (!opened).then_some(unopened.state)
    }

    /// The unopened row, where `prompt` ends with the turn's end and no turn opener starts so
    /// late that it runs into that end: such a prompt opens no turn wherever its last opener
    /// stands, so the answer takes a suffix compare and a search of the last few bytes, not of
    /// the prompt. A template that writes no opener ends every generation prompt so. Turn
    /// anchors in the opener's place are each searched for in those last bytes.
    fn ends_unopened(&self, prompt: &str) -> Option<&Unopened> {
        let unopened = self.unopened.as_ref().filter(|row| !row.end.is_empty())?;
        let Some(opener) = self.turn_opener.as_ref() else {
            return self.ends_unopened_by_anchors(prompt, unopened);
        };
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

    /// [`Self::ends_unopened`] for a table that names turn anchors and no opener: no anchor
    /// starts so late that it runs into the turn's end `prompt` ends with. `None` for a table
    /// without anchors, which tells no turn's start.
    fn ends_unopened_by_anchors<'a>(
        &self,
        prompt: &str,
        unopened: &'a Unopened,
    ) -> Option<&'a Unopened> {
        let mut anchors = self
            .anchors
            .iter()
            .filter(|anchor| !anchor.text.is_empty())
            .peekable();
        anchors.peek()?;
        let before = prompt.strip_suffix(unopened.end.as_str())?.len();
        let bytes = prompt.as_bytes();
        anchors
            .all(|anchor| {
                let late = before.saturating_sub(anchor.text.len().saturating_sub(1));
                memchr::memmem::find(&bytes[late..], anchor.text.as_bytes()).is_none()
            })
            .then_some(unopened)
    }

    /// The state `prompt` leaves the table in ([`Self::replayed`]): where the engine starts the
    /// output.
    pub(crate) fn prompt_state(&self, prompt: &str) -> usize {
        self.replayed(prompt).state
    }

    /// Whether `prompt` leaves the model inside its thought: its terminals replayed over the table
    /// from the turn's opener or its last anchor, as the engine replays them before the output.
    /// The value the structural tags take as `reasoning_open` ([`Format::grammar`],
    /// [`Format::answer_grammar`]), read where the prompt ends, whatever it writes after the
    /// opener: Qwen 3.5's and DeepSeek's templates open the thought there, and a template with
    /// thinking turned off opens and closes it there.
    pub fn reasoning_open(&self, prompt: &str) -> bool {
        let thinks = |prompt: &str| self.emits(self.prompt_state(prompt)) == Emits::Reasoning;
        match self.thought_start {
            ThoughtStart::ByPrompt => thinks(prompt),
            // Where the reader's seed leaves the turn ([`Self::seed`]): inside the thought,
            // while the table reads one.
            ThoughtStart::Inside => thinks(&self.thought_seed),
            ThoughtStart::BySwitch => false,
        }
    }

    /// The prompt to replay in the place of the one a caller does not have, for a whole `text`
    /// read with no prompt, as a route that parses a text by a parser's name reads it. Where
    /// `text` began inside a thought its prompt opened: the turn's opener and behind it the
    /// marker that opens the thought, or the turn anchor that starts in the thought (Hy4's
    /// prompt opens the thought, so its output holds `</think:opensource>` and nothing that
    /// opens a thought before it). The first marker of `text` that the turn's start or a thought
    /// has a row for tells it: the text began inside when that marker's rows all leave one
    /// thought, and a prompt the table knows replays into that thought. Where the turn starts in
    /// a wrapper and the prompt opens the answer by a marker of its own (Kimi K3's message and
    /// its response), the text began inside that answer when the own rows of a marker read up
    /// to that first one all leave it, a recovery row being the parser's alone, and a marker
    /// ahead that tells nothing (a call's own) being passed: the turn's opener and behind it the
    /// marker that opens the answer. Any other text starts
    /// where the turn does, with the turn's opener: one that opens its thought or a call first,
    /// one whose table reads the close from the turn's start too (MiniMax M3's), and one with no
    /// such marker. A text that opens its turn itself, where the table reads the opener from an
    /// unopened turn's start (Inkling 2's), replays the turn's end, which opens none. The answer
    /// is a guess from the text alone: a close the model wrote as plain text ahead of every such
    /// marker (in its answer, in a string of a JSON answer or of a call no marker opens) reads as
    /// the end of a thought; a reply written into the thought the prompt opened and ended by the
    /// answer's close (Kimi K3's, which its recovery row reads as the thought's end where the
    /// prompt is replayed) reads as that answer; and a text that began inside an answer the
    /// prompt opened by a marker of its own where the turn starts in a framing state (a table
    /// compiled from a response template) starts where the turn does, outside that answer, which
    /// is lost there as it is with no prompt at all. A caller that has the prompt replays the
    /// prompt.
    pub fn unprompted(&self, text: &str) -> String {
        let opener = self
            .turn_opener()
            .or(self.paired_opener.as_deref())
            .unwrap_or_default();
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
        // In bounded parts, so that the first marker that decides ends the read.
        loop {
            let (part, behind) = rest.split_at(rest.floor_char_boundary(4096));
            let scanned = if part.is_empty() {
                scanner.finish()
            } else {
                scanner.feed(part)
            };
            for piece in scanned.pieces() {
                let Piece::Marker(on) = piece else { continue };
                // The rows the parser reads the marker by, its recovery rows among them.
                let rows = || {
                    let recovery = self.recovery_transitions.iter();
                    self.transitions
                        .iter()
                        .chain(recovery.filter(move |_| !self.shown(on)))
                        .filter(move |row| row.on == on)
                };
                // The table's own rows: the answer a wrapper's turn opens closes by these alone.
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

    /// The prompt the table knows that leaves the turn in `region`, a thought or an answer: a
    /// text that starts the turn there, or one and behind it the marker that opens the region.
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

    /// Whether `prompt` closed the thought itself and wrote what the template writes after the
    /// close (a request with thinking switched off: Qwen3's `<think>\n\n</think>\n\n`), so the
    /// structural tags owe none of it before their first text
    /// ([`Options::thought_closed`](crate::grammar::Options::thought_closed)). Where the template
    /// leaves the thought to the model and writes nothing after the close, the table saying so
    /// with a row on the thought's opener and a row on its close from the turn's own state
    /// (MiniMax M3), a prompt that ends with that close has closed the thought in the model's
    /// place, and a call the request forces is written at once. `false` for a prompt that leaves
    /// the thought open or to the model, for any other table whose layout writes nothing after
    /// the close, for a prompt that ends with the bare close where the layout writes text after
    /// it (GLM 4.6's `<think></think>`, whose newline the tag still writes), and for every prompt
    /// of a table that says its close ends every message of the conversation alike (gpt-oss,
    /// whose every generation prompt ends with the close of the message before the turn and the
    /// turn's opener).
    pub fn thought_closed(&self, prompt: &str) -> bool {
        if self.thought_start != ThoughtStart::ByPrompt {
            // No prompt closed the thought of a table that reads no prompt text.
            return false;
        }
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

    /// Whether the table reads a call where the request declares no tool: its model writes one
    /// whatever the request declares. A caller that reads a response for calls only where the
    /// request declares a tool reads this beside the declaration, and keeps the table's calls
    /// where it answers `true` ([`Self::without_calls`] is not asked for). The variant without
    /// calls answers `false`.
    pub fn reads_calls_without_tools(&self) -> bool {
        self.reads_undeclared_calls
    }

    /// The key under which the model's chat template reads the thought of an assistant turn
    /// that holds calls, where the template reads it under a key of its own. A caller that
    /// renders a conversation for the template writes the thought of such a turn under this
    /// key where the turn holds no content, or the prompt loses the thought the model called
    /// on. `None` for a table whose template takes the key the caller writes for every model.
    /// The variants answer as their table: the key is a fact of the prompt, whatever a request
    /// asks of the response's channels.
    pub fn thought_key_beside_calls(&self) -> Option<&'static str> {
        self.thought_key_beside_calls
    }

    /// Whether the model's chat template joins the description of every declared tool to a
    /// text, so that it renders no tool declared without one. A caller that renders a
    /// conversation for the template hands such a tool with an empty description, which the
    /// template writes as an empty comment. `false` for a table whose template takes a tool
    /// as it is declared. The variants answer as their table: the fact is one of the prompt.
    pub fn needs_tool_descriptions(&self) -> bool {
        self.needs_tool_descriptions
    }

    /// Whether the model's chat template writes the first call of an assistant message and no
    /// other. A caller that renders a conversation for the template hands a turn that holds
    /// several calls as one message a call, in the order of the calls, each followed by the
    /// results of its call, or the prompt loses every call but the first and their results
    /// follow no call. `false` for a table whose template writes every call of a message. The
    /// variants answer as their table: the fact is one of the prompt.
    pub fn one_call_a_message(&self) -> bool {
        self.one_call_a_message
    }

    /// The format's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the table reads calls from the output's first byte, with no marker before them:
    /// the output starts in an arguments state that no row enters, as xLAM's list and the `json`
    /// table do. Such a table reads a bare JSON answer as a call. Inkling starts in an arguments
    /// state too, but a row enters it, and its call has a marker after the tool's name; Llama
    /// Nemotron writes xLAM's list, but between markers: neither reads a bare answer as a call.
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

    /// The terminals' texts, in the order the engine's scanner numbers them: the markers the
    /// table's rows move on, and those it ignores. Whoever learns the table's [`Layout`] from a
    /// rendering reads them to tell a marker from the text the layout writes around it.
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

    /// The text of terminal `index`.
    pub(crate) fn terminal_text(&self, index: usize) -> &str {
        &self.terminals[index].text
    }

    /// Whether terminal `index` is one the engine drops wherever it stands.
    pub(crate) fn ignored(&self, index: usize) -> bool {
        self.terminals[index].ignored
    }

    /// The ignored terminal that closers are dropped behind ([`Self::drops_closers_behind`]).
    pub(crate) fn closer_guard(&self) -> Option<usize> {
        self.closer_guard
    }

    /// Whether terminal `index` is a closer dropped behind the guard where no row reads it in a
    /// content state ([`Self::drops_closers_behind`]).
    pub(crate) fn dropped_behind_guard(&self, index: usize) -> bool {
        index < 64 && self.dropped_behind_guard & (1 << index) != 0
    }

    /// Whether terminal `index` is read as content text where it moves the engine.
    pub(crate) fn shown(&self, index: usize) -> bool {
        self.terminals[index].shown
    }

    /// Whether terminal `index` frames the turn's messages ([`Self::message_framing`]): shown,
    /// it is still dropped where its row stays inside a thought.
    pub(crate) fn frames_messages(&self, index: usize) -> bool {
        self.terminals[index].frames_messages
    }

    /// What the text in state `index` is.
    pub(crate) fn emits(&self, index: usize) -> Emits {
        self.states[index].emits
    }

    /// How many states the table has; the first is the one the turn opener leaves the engine in.
    pub(crate) fn states(&self) -> usize {
        self.states.len()
    }

    /// Where terminal `on` takes the engine from state `from`, if the table says.
    pub(crate) fn next(&self, from: usize, on: usize) -> Option<usize> {
        self.transitions
            .iter()
            .find(|transition| transition.from == from && transition.on == on)
            .map(|transition| transition.to)
    }

    /// The parser's row, including boundary tolerance; shown markers retain their original
    /// rows so requests without reasoning separation preserve every marker.
    pub(crate) fn next_after_text(&self, from: usize, on: usize, begun: bool) -> Option<usize> {
        if let Some(to) = self.leading_next(from, on) {
            return (!begun).then_some(to);
        }
        self.next(from, on).or_else(|| self.recovery_next(from, on))
    }

    /// A parser-only recovery row, unless the request shows the marker as text.
    pub(crate) fn recovery_next(&self, from: usize, on: usize) -> Option<usize> {
        if self.recovery_transitions.is_empty() || self.shown(on) {
            return None;
        }
        self.recovery_transitions
            .iter()
            .find(|row| row.from == from && row.on == on)
            .map(|row| row.to)
    }

    /// Find a parser-only boundary row unless the request preserves reasoning markers.
    pub(crate) fn leading_next(&self, from: usize, on: usize) -> Option<usize> {
        if self.leading_transitions.is_empty() || self.shown(on) {
            return None;
        }
        self.leading_transitions
            .iter()
            .find(|row| row.from == from && row.on == on)
            .map(|row| row.to)
    }

    /// Every row of the table as `(from, on, to)`, in the order the rows were added.
    pub(crate) fn transitions(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.transitions
            .iter()
            .map(|transition| (transition.from, transition.on, transition.to))
    }

    /// The call syntax, for a format with an arguments state: how the model writes a call there.
    /// For a call given as data it is the shape's patterns, which whoever compiled the table reads
    /// again to learn the table's [`Layout`] from a rendering of the model's chat template.
    pub fn call_syntax(&self) -> Option<&CallSyntax> {
        self.calls.as_ref()
    }

    /// Where a call's id comes from.
    pub fn call_id_source(&self) -> CallId {
        self.call_id
    }

    /// Whether the stream's stop closes the call in state `index`.
    pub(crate) fn stop_closes(&self, index: usize) -> bool {
        self.states[index].closes_at_stop
    }

    /// Whether the template discards the text in state `index`.
    pub(crate) fn is_framing(&self, index: usize) -> bool {
        self.states[index].framing
    }

    /// Whether the text of state `index` is trimmed stay by stay.
    pub(crate) fn is_trimmed(&self, index: usize) -> bool {
        self.states[index].trimmed
    }

    /// Whether the text of state `index` stands as written, whitespace alone included.
    pub(crate) fn is_kept(&self, index: usize) -> bool {
        self.states[index].kept
    }

    /// Whether a request's variant made state `index` content: the thought of a request that
    /// does not separate reasoning ([`Self::without_reasoning`]), the calls of one without tools
    /// ([`Self::without_calls`]). The engine counts no marker out of place there, as the table
    /// counted none: a thought's marker is the thought's text, a call's header the call's.
    pub(crate) fn is_remade(&self, index: usize) -> bool {
        self.states[index].remade
    }

    /// Whether state `index` was the thought of a table that reads the thought of another in
    /// its place ([`Self::with_thought_of`]): content as written, and not where the pair's
    /// answer is written, which is where the table alone writes it.
    pub(crate) fn is_replaced(&self, index: usize) -> bool {
        self.states[index].replaced
    }

    /// Whether state `index` held a call of one JSON value that the variant hands on
    /// ([`Self::without_calls_as_written`]): under the JSON-answer option the engine reads the
    /// quote state there, as it does in the table's call.
    pub(crate) fn hands_on_json(&self, index: usize) -> bool {
        self.states[index].json_handed
    }

    /// The syntax of the JSON calls the variant hands on
    /// ([`Self::without_calls_as_written`]), if it hands any on.
    pub(crate) fn handed_calls(&self) -> Option<CallSyntax> {
        self.handed_calls
    }

    /// Whether the table's calls are one JSON value each ([`json_calls`]).
    pub(crate) fn json_calls(&self) -> bool {
        json_calls(self.calls.as_ref())
    }

    /// What every table must hold before an engine runs it: a state to start in, which does not
    /// emit reasoning (a thought the output starts inside is entered by the prompt's replay or by
    /// the start row, either of which pushes `ReasoningStart`; an arguments state at the start has
    /// its call opened by the engine), a call syntax when a state emits arguments, a text for
    /// every terminal, a turn opener and turn anchors that are not empty and not both named, a
    /// start row only where a turn's first byte is read from the first state and no opener replays
    /// it, an unopened row only with a turn opener or turn anchors, a turn end that is not empty
    /// and a state that
    /// holds no call, a stop row only for an arguments state, a framing row only for a state of
    /// content or wrapping, a trim row only for a state of content or reasoning that is not
    /// framing, a kept row only for a content state that is neither framing nor trimmed, a thought
    /// when the table thinks first, and, for a shaped call, a shape a stream can run,
    /// opened only through its terminal (the turn does not start in its state), no terminal the
    /// table ignores, and, when its header is not empty, no row into its state from a state that
    /// holds a call; and a marker of the dict syntax of two characters at least behind its
    /// leading whitespace, since its grammar keeps the marker out of the prose by what follows
    /// the first of them. The builder keeps a row from naming what the table lacks; this checks
    /// the rest.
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
            if self.turn_opener.is_none() && self.anchors.is_empty() {
                return Err(format!(
                    "format {}: an unopened row needs a turn opener or turn anchors, whose \
                     absence leaves the turn unopened",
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

    /// What a table with a shaped call must hold besides: a shape a stream can run, every call
    /// opened by a terminal (a shaped call opens through its terminal and its header, so the
    /// output does not start in one, nor does a start row lead into one), no terminal the table
    /// ignores (a shaped call has no place to keep one among the bytes it holds), and, when the
    /// header is not empty, no row from a state that holds a call into one: a terminal whose
    /// header does not match is the text of the state it came in, which a closed call cannot take.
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
        // The dicts' grammar keeps the marker out of the prose by what follows the marker's
        // first character: under a marker of one character the prose could hold it anywhere.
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
        // The prose's regex takes the whitespace before its first character too, so the
        // marker's leading whitespace counts for nothing, and whitespace alone is no marker.
        assert_eq!(dicts(Some("\n|")), dicts(Some("|")));
        assert_eq!(dicts(Some("\n|>")), Ok(()));
        assert_eq!(dicts(Some(" \n")), dicts(Some("|")));
    }

    /// A thought and calls, the calls' opener read inside the thought too, as Gemma 4 and dots3
    /// have it.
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
        // A prompt that opened the thought leaves the output in it: its text and its closer are
        // content, and the call after it reads.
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
        // A table without a thought or a marker is itself.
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
        // A trimmed stay is still trimmed up to the shown marker; the call's own text is not.
        let trimmed = with_calls().trims("content").without_calls();
        let (content, _, _) = said(&events(
            trimmed,
            "",
            "an answer \n<tool_call>\n{}\n</tool_call>",
        ));
        assert_eq!(content, "an answer<tool_call>\n{}\n</tool_call>");
        // A stop that closed the call closes nothing once the call is content.
        let stopped = with_calls().closes_at_stop("calls").without_calls();
        assert!(stopped.validate().is_ok());
        assert!(!stopped.stop_closes(2));
        // A table whose output starts in its calls is content from its first byte.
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

    /// Kimi K3's turn after its opener: a thought, an answer and one call.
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
        // The think tags are the thought's and stay as text; the response tags and the message
        // close frame the answer, which the legacy tool parser unwraps too, and the call reads.
        let format = crate::formats::kimi_k3().without_reasoning();
        assert!(format.validate().is_ok());
        let (content, reasoning, calls) = said(&events(format, KIMI_OPENER, KIMI_TURN));
        assert_eq!(
            content,
            "<|open|>think<|sep|>a thought<|close|>think<|sep|>an answer"
        );
        assert_eq!(reasoning, "");
        assert_eq!(calls, 1);
        // A request without tools reads by the table without its calls first: the call's
        // markers are text there, and the answer's frame is dropped the same way.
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
        // The flag is the marker's, not the row's: a response tag that itself ends the thought
        // is dropped too, and the thought runs straight into the answer.
        let joined = "<|open|>think<|sep|>a plan<|open|>response<|sep|>an answer";
        let out = events(
            crate::formats::kimi_k3().without_reasoning(),
            KIMI_OPENER,
            joined,
        );
        assert_eq!(said(&out).0, "<|open|>think<|sep|>a planan answer");
        // A tag the end cut short is dropped, shown or not: the legacy parsers drop it on both
        // paths, so a response the length cut inside its closing tag ends the same way.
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

    /// Inkling's turn after its opener: a thought, an answer and one call, then the sampling end.
    const INKLING_TURN: &str = concat!(
        "<|content_thinking|>check sources<|end_message|>",
        "<|message_model|><|content_text|>Here is the answer.<|end_message|>",
        "<|message_model|>search<|content_invoke_tool_json|>",
        "{\"name\": \"search\", \"args\": {\"q\": \"rust\"}}<|end_message|>",
        "<|content_model_end_sampling|>"
    );

    #[test]
    fn without_calls_keeps_inklings_framing_dropped_and_reads_its_call_message_as_text() {
        // The message header is Inkling's arguments state, which every message opens from: its
        // markers frame the thought and the answer as much as a call, so none is shown, as the
        // legacy reasoning parser removes them; the thought reads, the answer is bare, the call's
        // message is text between dropped framing, and the ignored terminal is still dropped.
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
        // Its model writes a call whatever the request declares, so the table says it, and a
        // caller's rule keeps its calls for a request that declares no tool. No other table
        // of the registry says so: the walk passes that table by its name, so it holds where
        // the registry lists the table, and it counts the tables it read.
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
        // A caller that took the variant without calls reads no call by it, so the variant
        // answers `false` where its table answers `true`: the word is the word of the table
        // as it is handed out.
        let own = crate::formats::gpt_oss();
        assert!(own.reads_calls_without_tools());
        assert!(!own.without_calls().reads_calls_without_tools());
    }

    #[test]
    fn the_gpt_oss_table_alone_names_a_key_for_a_thought_beside_calls() {
        // Its model's chat template reads the thought of an assistant turn with calls under a
        // key of its own, so the table names it, and a caller that renders such a turn writes
        // the thought there. No other table of the registry names a key, and the variants
        // answer as the table: the key is a fact of the prompt, whatever a request asks of
        // the channels.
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
        // Its model's chat template joins the description of every declared tool to a text
        // and renders no tool that holds none, so the table says so, and a caller hands such
        // a tool with an empty description. No other table of the registry says it, and the
        // variants answer as the table.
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
        // A request under the table carries the two stop tokens of the format, so a turn ends
        // at a call whatever end ids the checkpoint's files list. The variants answer as the
        // table; no other table of the registry names any, so no other model's request
        // gains a stop id.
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
        // Its model's chat template writes the first call of an assistant message and no
        // other, so the table says so, and a caller hands a turn of several calls as one
        // message a call. No other table of the registry says it, and the variants answer as
        // the table.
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
        // Whitespace after a message's close and before the next opener, or after the last close,
        // is dropped by the full table; the variant keeps the ended message a wrapper, so it
        // drops it too, and the content reads the same.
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
        // A request that declares no tools and keeps the reasoning in the content reads with
        // both variants; the framing is the template's in that reading too, as it is for the
        // same request with tools, whichever variant is made first.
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
        // Where the frame is handed on as written and the reasoning stays in the content, every
        // marker of the frame is shown, the thought's opener too, whichever variant is made
        // first: every byte of the messages is content.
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
                // All but the end of sampling, which the table ignores wherever it stands.
                let messages = INKLING_TURN.strip_suffix("<|content_model_end_sampling|>");
                assert_eq!(Some(content.as_str()), messages);
                assert_eq!((reasoning.as_str(), calls), ("", 0));
            }
        }
        // With tools and the reasoning kept, the same bytes read the same way, the call apart.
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
        // Muse Spark's turn is a run of addressed messages and starts in the text between two of
        // them, which the template drops: a header and a message end frame the thought, an
        // update and the answer alike, with the calls read or, as a request that declares no
        // tools asks, without them.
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
            // With no tools declared a written call is no call: its invoke stays in the content
            // as the model wrote it, behind the bodies.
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
        // ERNIE-style: the turn starts inside the thought, with no opener to read.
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

    /// A table that thinks between two tags and reads no call.
    fn thinks(open: &str, close: &str, opener: &str) -> Format {
        Format::new("t")
            .terminal("think_open", open)
            .terminal("think_close", close)
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .opens_turn(opener)
    }

    const A_CALL: &str = "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>";

    #[test]
    fn with_thought_of_lays_the_other_tables_thought_and_keeps_the_calls() {
        let laid = with_calls().with_thought_of(&thinks("[THINK]", "[/THINK]", "<|turn|>"));
        assert_eq!(laid.validate(), Ok(()));
        // The other table's thought is read, the receiver's own tags are content as written,
        // and its call reads behind them.
        let output = format!("[THINK]a thought[/THINK]<think>mine</think>an answer{A_CALL}");
        let (content, reasoning, calls) = said(&events(laid.clone(), "", &output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("<think>mine</think>an answer", "a thought", 1)
        );
        // A call's marker inside the laid thought is the thought's text: no row of the other
        // table's calls is laid, and the receiver had none from that thought.
        let output = format!("[THINK]a thought{A_CALL}");
        let (content, reasoning, calls) = said(&events(laid.clone(), "", &output));
        assert_eq!((content.as_str(), calls), ("", 0));
        assert_eq!(reasoning, format!("a thought{A_CALL}"));
        // Where a turn begins is the thought's to say: a prompt that opens the thought behind
        // the other table's opener leaves the output inside it.
        let output = format!("inside[/THINK]out{A_CALL}");
        let (content, reasoning, calls) = said(&events(laid.clone(), "<|turn|>[THINK]", &output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("out", "inside", 1)
        );
        assert!(laid.reasoning_open("<|turn|>[THINK]"));
        assert!(!laid.reasoning_open("<|turn|>"));
        // The variants of a request are made of it as of any table.
        let output = format!("[THINK]a thought[/THINK]an answer{A_CALL}");
        let shown = laid.clone().without_reasoning();
        assert_eq!(shown.validate(), Ok(()));
        let (content, reasoning, calls) = said(&events(shown, "", &output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("[THINK]a thought[/THINK]an answer", "", 1)
        );
        let read = laid.without_calls();
        assert_eq!(read.validate(), Ok(()));
        let (content, reasoning, calls) = said(&events(read, "", &output));
        assert_eq!(reasoning, "a thought");
        assert_eq!((content, calls), (format!("an answer{A_CALL}"), 0));
    }

    #[test]
    fn with_thought_of_closes_the_thought_where_its_message_ends() {
        // Inkling ends the thought's message by the marker that ends every message: the row
        // leads into the space between two messages, which stands for the receiver's first
        // state, so the thought closes there and the call behind it is read.
        let laid = with_calls().with_thought_of(&crate::formats::inkling());
        assert_eq!(laid.validate(), Ok(()));
        let output = format!("<|content_thinking|>plan<|end_message|>{A_CALL}");
        let (content, reasoning, calls) = said(&events(laid, "", &output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("", "plan", 1)
        );
    }

    #[test]
    fn with_thought_of_keeps_the_receivers_opener_as_a_start_of_a_turn() {
        // The prompt is of the model the calls table is named for: its last turn is found by
        // the receiver's own opener, so a marker of the laid thought that an earlier message
        // quotes unmatched opens no thought and the answer is content.
        let laid = with_calls().with_thought_of(&thinks("[THINK]", "[/THINK]", "<|turn|>"));
        assert_eq!(laid.validate(), Ok(()));
        let prompt = "<|im_start|>user\nwhat is [THINK]?<|im_end|>\n<|im_start|>assistant\n";
        assert!(!laid.reasoning_open(prompt));
        let (content, reasoning, calls) = said(&events(laid.clone(), prompt, "a plain answer"));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("a plain answer", "", 0)
        );
        // A thought the template opens behind that opener is open.
        assert!(laid.reasoning_open("<|im_start|>assistant\n[THINK]"));
    }

    #[test]
    fn with_thought_of_starts_a_turn_at_the_thoughts_opener_too() {
        // The mirrored prompt, of the model the thought is named for: its last turn is found by
        // the thought's opener. Both openers stand as turn anchors, the thought's first, so a
        // marker quoted before that turn opens no thought there either.
        let laid = with_calls().with_thought_of(&thinks("[THINK]", "[/THINK]", "<|turn|>"));
        assert_eq!(laid.validate(), Ok(()));
        assert_eq!(laid.turn_opener(), None);
        assert_eq!(laid.turn_texts(), ["<|turn|>", "<|im_start|>assistant"]);
        let prompt = "<|user|>what is [THINK]?<|turn|>";
        assert!(!laid.reasoning_open(prompt));
        let (content, reasoning, calls) = said(&events(laid.clone(), prompt, "a plain answer"));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("a plain answer", "", 0)
        );
        assert!(laid.reasoning_open("<|user|>what is [THINK]?<|turn|>[THINK]"));
        // A prompt that holds neither opener is not replayed.
        assert!(!laid.reasoning_open("what is [THINK]?"));
        // With no prompt the thought's opener stands for the turn's, as where it stood alone.
        assert_eq!(laid.unprompted("a plain answer"), "<|turn|>");
        assert_eq!(laid.unprompted("a plan[/THINK]an answer"), "<|turn|>");
        // An opener both tables name stays the one opener.
        let same =
            with_calls().with_thought_of(&thinks("[THINK]", "[/THINK]", "<|im_start|>assistant"));
        assert_eq!(same.validate(), Ok(()));
        assert_eq!(same.turn_opener(), Some("<|im_start|>assistant"));
        // A thought that brings an unopened row keeps both openers as well, the row beside
        // them.
        let rowed =
            thinks("[THINK]", "[/THINK]", "<|turn|>").unopened_turn_starts_in("content", "<|end|>");
        let kept = with_calls().with_thought_of(&rowed);
        assert_eq!(kept.validate(), Ok(()));
        assert_eq!(kept.turn_opener(), None);
        assert_eq!(kept.turn_texts(), ["<|turn|>", "<|im_start|>assistant"]);
        assert!(!kept.reasoning_open("<|user|>what is [THINK]?<|turn|>"));
    }

    #[test]
    fn with_thought_of_reads_a_turn_the_thoughts_opener_opens_beside_an_unopened_row() {
        // The thought brings an unopened row. A prompt of the thought's own model that opens
        // the turn is replayed from that opener: where the template closed the thought the
        // answer is content, where it opened the thought the answer starts in it. The
        // receiver's own prompt reads as before.
        let laid = with_calls().with_thought_of(&crate::formats::deepseek_v4());
        assert_eq!(laid.validate(), Ok(()));
        let closed = "<｜User｜>hi<｜Assistant｜></think>";
        assert!(!laid.reasoning_open(closed));
        let (content, reasoning, calls) = said(&events(laid.clone(), closed, "a plain answer"));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("a plain answer", "", 0)
        );
        assert!(laid.reasoning_open("<｜User｜>hi<｜Assistant｜><think>"));
        let own = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
        assert!(!laid.reasoning_open(own));
    }

    #[test]
    fn with_thought_of_tells_the_thoughts_unopened_row_by_both_openers() {
        // The row's state is the thought. A prompt opens no turn where it holds neither
        // opener or the row's turn end follows the last one found, whichever table's that
        // is; a turn either opener opens is replayed from it. Each replay, replayed again,
        // gives itself.
        let rowed = thinks("[THINK]", "[/THINK]", "<|turn|>")
            .unopened_turn_starts_in("reasoning", "<|end|>");
        let laid = with_calls().with_thought_of(&rowed);
        assert_eq!(laid.validate(), Ok(()));
        let own = "<|im_start|>assistant\nan answer<|end|><|user|>hi";
        let rows = [
            // The prompt, its replay, and whether the turn is unopened.
            ("<|user|>hi", "<|user|>hi", true),
            ("<|user|>hi<|turn|>an answer<|end|>", "<|end|>", true),
            (
                "<|user|>hi<|turn|>an answer<|end|>\n",
                "<|turn|>an answer<|end|>\n",
                true,
            ),
            (own, own, true),
            ("<|user|>hi<|turn|>", "<|turn|>", false),
            (
                "<|user|>hi<|turn|>an answer<|end|><|user|>more<|turn|>",
                "<|turn|>",
                false,
            ),
            (
                "<|user|>hi<|end|><|im_start|>assistant\n",
                "<|im_start|>assistant\n",
                false,
            ),
        ];
        for (prompt, replay, unopened) in rows {
            assert_eq!(laid.replay(prompt), replay, "{prompt:?}");
            assert_eq!(laid.reasoning_open(prompt), unopened, "{prompt:?}");
            assert_eq!(laid.replay(replay), replay, "{prompt:?}");
            assert_eq!(
                laid.prompt_state(replay),
                laid.prompt_state(prompt),
                "{prompt:?}"
            );
        }
        assert!(laid.reasoning_open("<|user|>hi<|turn|>[THINK]"));
    }

    #[test]
    fn an_unopened_row_told_by_one_opener_reads_as_it_did_before_anchors_told_one() {
        // A table with the row and one opener: what each prompt replays to, where the output
        // starts and what the output reads are what they were before a row could stand
        // beside turn anchors.
        let table = thinks("[THINK]", "[/THINK]", "<|turn|>")
            .unopened_turn_starts_in("reasoning", "<|end|>");
        assert_eq!(table.validate(), Ok(()));
        let rows = [
            // The prompt, its replay, and whether the output starts in the thought.
            ("<|user|>hi<|turn|>", "<|turn|>", false),
            ("<|user|>hi<|turn|>[THINK]", "<|turn|>[THINK]", true),
            ("<|user|>hi", "<|user|>hi", true),
            ("<|user|>hi<|turn|>an answer<|end|>", "<|end|>", true),
            (
                "<|user|>hi<|turn|>an answer<|end|>\n",
                "<|turn|>an answer<|end|>\n",
                true,
            ),
        ];
        for (prompt, replay, open) in rows {
            assert_eq!(table.replay(prompt), replay, "{prompt:?}");
            assert_eq!(table.reasoning_open(prompt), open, "{prompt:?}");
            assert_eq!(table.replay(replay), replay, "{prompt:?}");
            assert_eq!(
                table.prompt_state(replay),
                table.prompt_state(prompt),
                "{prompt:?}"
            );
        }
        let opened = events(table.clone(), "<|user|>hi<|turn|>", "a plain answer");
        let (content, reasoning, _) = said(&opened);
        assert_eq!(
            (content.as_str(), reasoning.as_str()),
            ("a plain answer", "")
        );
        let unopened = events(table, "<|user|>hi", "a plan[/THINK]an answer");
        let (content, reasoning, _) = said(&unopened);
        assert_eq!(
            (content.as_str(), reasoning.as_str()),
            ("an answer", "a plan")
        );
    }

    #[test]
    fn thought_starts_takes_the_start_from_the_table_and_no_text_of_a_prompt() {
        // A table read in the place of a reader of thoughts that took no prompt: where the
        // output begins is the table's word, inside the thought or by the request's switch,
        // whatever the prompt holds. A table as built begins where its prompt leaves it.
        let table = || thinks("[THINK]", "[/THINK]", "<|turn|>");
        let opened = "<|user|>hi<|turn|>[THINK]";
        let unopened = "<|user|>hi<|turn|>";
        let built = table();
        assert!(built.reasoning_open(opened) && !built.reasoning_open(unopened));
        assert_eq!(built.left_inside(opened), Some(Emits::Reasoning));
        assert_eq!(built.left_inside(unopened), None);
        assert_eq!(built.seed(opened, || false), built.replay(opened));
        assert_eq!(built.clone().thought_starts(ThoughtStart::ByPrompt), built);
        for (start, inside) in [
            (ThoughtStart::Inside, true),
            (ThoughtStart::BySwitch, false),
        ] {
            let alone = table().thought_starts(start);
            assert_eq!(alone.validate(), Ok(()), "{start:?}");
            assert_eq!(alone.thought_is_by_prompt_alone(), inside, "{start:?}");
            for prompt in [opened, unopened] {
                assert_eq!(alone.replay(prompt), "", "{start:?}");
                assert_eq!(alone.reasoning_open(prompt), inside, "{start:?}");
                assert_eq!(
                    alone.left_inside(prompt),
                    inside.then_some(Emits::Reasoning),
                    "{start:?}"
                );
                assert!(!alone.answer_opened(prompt), "{start:?}");
                assert!(!alone.thought_closed(prompt), "{start:?}");
                // The reader's start: the table's own text that leaves the turn inside its
                // thought where the output begins there, by the table or by the switch.
                for thinking in [false, true] {
                    let seed = alone.seed(prompt, || thinking).to_owned();
                    assert_eq!(seed.is_empty(), !(inside || thinking), "{start:?}");
                    let read = |output: &str| {
                        let (content, reasoning, _) = said(&events(alone.clone(), &seed, output));
                        (reasoning, content)
                    };
                    let (plan, answer) = ("plan".to_string(), "answer".to_string());
                    if inside || thinking {
                        // An opener the output writes inside its thought is not kept in it.
                        for output in ["plan[/THINK]answer", "[THINK]plan[/THINK]answer"] {
                            assert_eq!(read(output), (plan.clone(), answer.clone()), "{start:?}");
                        }
                    } else {
                        assert_eq!(read("answer"), (String::new(), answer.clone()), "{start:?}");
                        assert_eq!(
                            read("[THINK]plan[/THINK]answer"),
                            (plan.clone(), answer.clone()),
                            "{start:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn with_thought_of_takes_the_prompt_alone_rule_with_the_thought() {
        let thought = || thinks("[THINK]", "[/THINK]", "<|turn|>");
        let alone = with_calls().with_thought_of(&thought().thought_by_prompt_alone());
        assert!(alone.thought_is_by_prompt_alone());
        let heard = with_calls()
            .thought_by_prompt_alone()
            .with_thought_of(&thought());
        assert!(!heard.thought_is_by_prompt_alone());
    }

    #[test]
    fn with_thought_of_tells_an_opened_answer_as_the_receiver_alone_does() {
        // Laying another table's thought moves no answer: a prompt that opened the receiver's
        // answer, one that opened its thought and one that opened neither read as they do
        // under the receiver alone.
        let alone = crate::formats::kimi_k3();
        let pair = crate::formats::kimi_k3().with_thought_of(&crate::formats::deepseek_v3());
        let opener = "<|open|>message role=\"assistant\"<|sep|>";
        let wrong: Vec<&str> = ["<|open|>response<|sep|>", "<|open|>think<|sep|>", ""]
            .into_iter()
            .filter(|tail| {
                let prompt = format!("{opener}{tail}");
                pair.answer_opened(&prompt) != alone.answer_opened(&prompt)
            })
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    #[test]
    fn with_thought_of_keeps_the_stop_tokens_and_marker_tokens_of_the_receiver_alone() {
        // The graft names neither list: the laid table tells the receiver's two lists as they
        // stood and nothing of the other table's, though its markers are terminals of the pair.
        let receiver = with_calls()
            .stop_tokens(["</tool_call>"])
            .marker_tokens(["<tool_call>", "</tool_call>"]);
        let other = thinks("[THINK]", "[/THINK]", "<|turn|>")
            .stop_tokens(["[/THINK]"])
            .marker_tokens(["[THINK]", "[/THINK]"]);
        assert!(other.is_stop_token("[/THINK]"));
        assert_eq!(other.marker_token_texts(), ["[/THINK]", "[THINK]"]);
        let laid = receiver.with_thought_of(&other);
        assert_eq!(laid.validate(), Ok(()));
        assert!(laid.terminal_texts().any(|text| text == "[/THINK]"));
        assert!(laid.is_stop_token("</tool_call>"));
        assert!(!laid.is_stop_token("[/THINK]"));
        assert_eq!(laid.marker_token_texts(), ["</tool_call>", "<tool_call>"]);
    }

    #[test]
    fn with_thought_of_takes_a_marker_both_tables_write_for_the_thought() {
        // The same tags behind another opener: the sides differ, so the thought is laid, on
        // the receiver's own terminals.
        let laid = with_calls().with_thought_of(&thinks("<think>", "</think>", "<|turn|>"));
        assert_eq!(laid.validate(), Ok(()));
        assert_eq!(
            laid.terminal_texts().count(),
            with_calls().terminal_texts().count(),
            "no terminal is written twice"
        );
        assert!(!laid.shown(0) && !laid.shown(1), "the tags are dropped");
        let output = format!("<think>a thought</think>an answer{A_CALL}");
        let (content, reasoning, calls) = said(&events(laid.clone(), "", &output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("an answer", "a thought", 1)
        );
        // The receiver's row from its thought into the call went with its thought: the table
        // itself reads this call, the pair reads a thought that never closed.
        let output = format!("<think>a thought{A_CALL}");
        assert_eq!(said(&events(with_calls(), "", &output)).2, 1);
        let (content, reasoning, calls) = said(&events(laid, "", &output));
        assert_eq!((content.as_str(), calls), ("", 0));
        assert_eq!(reasoning, format!("a thought{A_CALL}"));
    }

    #[test]
    fn with_thought_of_leaves_a_table_whose_thought_side_is_equal_and_bares_one_for_none() {
        let own = with_calls();
        let same = thinks("<think>", "</think>", "<|im_start|>assistant");
        assert_eq!(
            own.clone().with_thought_of(&same),
            own,
            "equal sides: the table as it is, with its row from the thought into the call"
        );
        assert_eq!(own.clone().with_thought_of(&own), own);
        let plain = Format::new("p").state("c", Emits::Content);
        assert_eq!(
            own.clone().with_thought_of(&plain),
            own.without_reasoning(),
            "a table that reads no thought lays none"
        );
        assert_eq!(plain.clone().with_thought_of(&plain), plain);
    }

    #[test]
    fn with_thought_of_lays_a_thought_on_a_table_whose_one_state_holds_the_call() {
        use crate::formats::registry::Table;
        let laid = Table::Llama4
            .format()
            .with_thought_of(&Table::Qwen3.shared());
        assert_eq!(laid.validate(), Ok(()));
        let (content, reasoning, calls) = said(&events(
            laid.clone(),
            "",
            "<think>a thought</think>an answer",
        ));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("an answer", "a thought", 0)
        );
        // The call reads from the first byte behind the thought, as from the output's first.
        let (content, reasoning, calls) = said(&events(
            laid.clone(),
            "",
            "<think>a thought</think>[f(x=1)]",
        ));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("", "a thought", 1)
        );
        assert_eq!(said(&events(laid.clone(), "", "[f(x=1)]")).2, 1);
        let prompt = "<|im_start|>assistant\n<think>\n";
        assert!(laid.reasoning_open(prompt));
        let (content, reasoning, calls) = said(&events(laid, prompt, "a thought</think>an answer"));
        assert_eq!(
            (content.as_str(), reasoning.trim(), calls),
            ("an answer", "a thought", 0)
        );
    }

    #[test]
    fn with_thought_of_lays_a_thought_on_the_table_of_dict_calls() {
        use crate::formats::{registry::Table, sarashina};
        let laid = sarashina().with_thought_of(&Table::Qwen3.shared());
        assert_eq!(laid.validate(), Ok(()));
        let call = "<|tool_calls|>[{'name': 'ping', 'arguments': {}}]";
        // With no thought in the text the pair reads as the table alone.
        for output in [call, "Let me check.<|tool_calls|>[]", "an answer"] {
            assert_eq!(
                said(&events(laid.clone(), "", output)),
                said(&events(sarashina(), "", output)),
                "{output}"
            );
        }
        let output = format!("<think>a thought</think>Let me check.{call}");
        let (content, reasoning, calls) = said(&events(laid.clone(), "", &output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("Let me check.", "a thought", 1)
        );
        let output = "<think>a thought</think>an answer";
        let (content, reasoning, calls) = said(&events(laid, "", output));
        assert_eq!(
            (content.as_str(), reasoning.as_str(), calls),
            ("an answer", "a thought", 0)
        );
    }

    /// Every table of the registry takes the thought of every table, and the result and the
    /// variants a request makes of it are tables the engine accepts.
    #[test]
    fn every_table_takes_every_tables_thought_and_stays_valid() {
        use crate::formats::registry::Table;
        for receiver in Table::ALL {
            for other in Table::ALL {
                let laid = receiver.format().with_thought_of(&other.shared());
                let pair = format!("{receiver:?} with the thought of {other:?}");
                assert_eq!(laid.validate(), Ok(()), "{pair}");
                assert_eq!(
                    laid.clone().without_reasoning().validate(),
                    Ok(()),
                    "{pair}"
                );
                assert_eq!(laid.clone().without_calls().validate(), Ok(()), "{pair}");
                let thinks = |format: &Format| {
                    let reasons = |state: &&State| state.emits == Emits::Reasoning;
                    format.states.iter().filter(reasons).count()
                };
                let other = other.shared();
                if other.thought_side().is_some() {
                    assert_eq!(thinks(&laid), thinks(&other), "{pair}: its thought states");
                }
            }
        }
    }

    /// Every table of the registry that tells where a turn the prompt leaves unopened starts
    /// (DeepSeek V4: in its thought; Inkling 2: where a message ended), laid as the thought on
    /// every table: the pair and the variants a request makes of it, the forced ones too, are
    /// tables the engine accepts; a prompt that ends on either table's opener opens the turn
    /// and is replayed from that opener; and every replay, replayed again, gives itself and
    /// the state the prompt gave.
    #[test]
    fn every_table_takes_the_thought_of_a_table_that_tells_an_unopened_turn() {
        use crate::formats::registry::Table;
        let rowed: Vec<Table> = Table::ALL
            .into_iter()
            .filter(|table| table.shared().unopened_start().is_some())
            .collect();
        assert_eq!(
            rowed.iter().map(|table| table.name()).collect::<Vec<_>>(),
            ["deepseek_v4", "inkling2"]
        );
        let mut wrong = Vec::new();
        for receiver in Table::ALL {
            for other in &rowed {
                let other = other.shared();
                let laid = receiver.format().with_thought_of(&other);
                let pair = format!("{} with the thought of {}", receiver.name(), other.name());
                assert_eq!(laid.validate(), Ok(()), "{pair}");
                for written in [ForcedCall::Arguments, ForcedCall::List] {
                    assert_eq!(
                        laid.clone().with_forced_call(written).validate(),
                        Ok(()),
                        "{pair}, forced"
                    );
                }
                let openers: Vec<String> = [receiver.shared().turn_opener(), other.turn_opener()]
                    .into_iter()
                    .flatten()
                    .map(str::to_owned)
                    .collect();
                for opener in &openers {
                    let prompt = format!("a question{opener}");
                    if laid.replay(&prompt) != opener.as_str() {
                        wrong.push(format!(
                            "{pair}: {prompt:?} is replayed as {:?}",
                            laid.replay(&prompt)
                        ));
                    }
                }
                let closed = format!("a question{}", openers.concat());
                for prompt in openers
                    .iter()
                    .map(String::as_str)
                    .chain(["a question", closed.as_str()])
                {
                    let replay = laid.replay(prompt);
                    if laid.replay(replay) != replay
                        || laid.prompt_state(replay) != laid.prompt_state(prompt)
                    {
                        wrong.push(format!("{pair}: the replay of {prompt:?} moves"));
                    }
                }
            }
        }
        wrong.truncate(12);
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn without_reasoning_shows_a_close_the_thought_and_the_answer_share() {
        // A template's one close for its answer and its thought: its row out of the thought moves
        // the engine, so it stays shown though its other row stays in the content.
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

    /// Gemma 4's two anchors, spelled from the response template of `google/gemma-4-31B-it` (its
    /// `tokenizer_config.json`), around a thought and the content.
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
        // A later anchor that starts inside the last match is not one.
        let overlapping = Format::new("overlapping")
            .state("content", Emits::Content)
            .turn_anchor("<a><b>")
            .turn_anchor("<b>c");
        assert_eq!(overlapping.turn("<a><b>c"), ("c", 0));
        assert_eq!(overlapping.turn("<b>c<a><b>c"), ("c", 0));
    }

    #[test]
    fn the_last_anchor_is_the_last_match_of_a_scan_from_the_prompts_start() {
        // `finditer` over the alternation, a place at a time.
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
        // Anchors that overlap themselves and each other, in both orders.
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
        // Frames that hold no anchor, some of characters of several bytes, and one dense in the
        // letter most anchors start with. Behind the long head the walk from the prompt's end
        // reads several places of that letter before it yields: it passes the three of the one
        // tail and finds the anchor in the text, and yields among the fourteen of the other.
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
        // TRL's Nemotron 3 template: the anchor pattern `<\|im_start\|>assistant\n<think>(?:\n|
        // </think>)?` is three literals, the longer ones first as the greedy `?` tries them.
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

    /// A table whose template writes the turn opener after a user message only: the thought is
    /// where an unopened turn starts, and `<|end|>` ends a turn the model wrote.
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
        // No turn opener at all: the row's state, nothing replayed, a marker in the text included.
        assert_eq!(format.replayed("User: hi\nSystem: notes"), unopened);
        assert_eq!(format.replayed("User: why </a> there?"), unopened);
        // The last opener's turn ended and other roles' text followed: the same.
        assert_eq!(
            format.replayed("<|assistant|><a>t</a>answer<|end|>User: more</a>"),
            unopened
        );
        assert!(format.reasoning_open("User: hi"));
        // An opener last opens the turn: the template's framing after it is replayed as before.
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
        // A turn continued without its end is the model's own text: a prefill, as before.
        assert_eq!(
            format.replayed("<|assistant|><a></a>Sure,"),
            opened(0, true)
        );
        // An empty prompt is no prompt.
        assert_eq!(format.replayed(""), opened(0, false));
        // Without the row, a prompt without an opener replays whole, as before.
        assert_eq!(
            two_states()
                .opens_turn("<|assistant|>")
                .replayed("User: hi"),
            opened(0, true)
        );
    }

    #[test]
    fn an_opener_said_again_inside_an_open_message_opens_nothing() {
        // Messages each opened by `<m>`, which opens the model's turn too, as Inkling's does:
        // `<t>` makes a message the thought and `</m>` closes it.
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
        // The last opener stands inside the thought the prompt left open: the replay starts at
        // the message's own opener and ends inside the thought.
        let inside = "hi</m><m><t>Par<m>is.";
        assert_eq!(format.replay(inside), "<m><t>Par<m>is.");
        assert_eq!(format.turn_start(inside), Some((6, "<t>Par<m>is.", 0)));
        assert_eq!(format.prompt_state(inside), 1);
        // An opener after a close opens its message: the last one.
        assert_eq!(format.replay("hi</m><m><t>Plan.</m><m>"), "<m>");
        assert_eq!(
            format.replay("</m><m><t>Plan.</m><m><t>Par<m>is."),
            "<m><t>Par<m>is."
        );
        // No close before the last opener: the prompt's first opener is the message's.
        assert_eq!(format.replay("<m><t>Par<m>is."), "<m><t>Par<m>is.");
        for prompt in [inside, "hi</m><m>", "<m><t>Par<m>is.", "no opener"] {
            let kept = format.replay(prompt);
            assert_eq!(format.replay(kept), kept, "{prompt:?}");
            assert_eq!(format.replayed(kept), format.replayed(prompt), "{prompt:?}");
        }
        // A table whose rows name no close keeps the last opener.
        let unclosed = Format::new("unclosed")
            .terminal("message", "<m>")
            .state("content", Emits::Content)
            .opens_turn("<m>");
        assert_eq!(unclosed.replay("<m>a<m>b"), "<m>b");
        // Under a forced call the states around the thought are one, the first: the opener's row
        // stays in it and the thought's close leads into it, so a continued thought replays alike.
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
        // The replay a caller keeps gives itself.
        for prompt in [
            "User: hi",
            "<|assistant|><a>t</a>x<|end|>User: more",
            "<|assistant|><a>",
        ] {
            let kept = format.replay(prompt);
            assert_eq!(format.replayed(kept), format.replayed(prompt), "{prompt:?}");
        }
        // Without its thought, as a request that keeps the reasoning in the content asks, the row
        // stays and the thought's close is content.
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
            // The prompt had opened the thought: its close stands first.
            (
                hy4(),
                "r</think:opensource>a",
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
            ),
            // The same, where a turn anchor starts in the thought.
            (
                deepseek_v3_2(),
                "r</think>a",
                "<｜Assistant｜><think>",
            ),
            // The answer's close stands first, where the turn starts in a wrapper: the text
            // began inside the answer, and neither the recovery row that reads the close inside
            // a thought nor the thought's close behind it tells anything.
            (
                kimi_k3(),
                "r<|close|>response<|sep|><|close|>think<|sep|>",
                "<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>",
            ),
            // The same in the variant a reader of calls alone takes, which has no thought.
            (
                kimi_k3().without_reasoning(),
                "Hello!<|close|>response<|sep|>",
                "<|open|>message role=\"assistant\"<|sep|><|open|>response<|sep|>",
            ),
            // A call stands first: the close inside its argument is the argument's text.
            (
                qwen3(),
                "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": \"</think>\"}}\n</tool_call>",
                "<|im_start|>assistant",
            ),
            // The text opens its turn itself, behind whitespace the table drops.
            (
                inkling2(),
                "\n<|message_model|><|content_text|>ok<|end_message|>",
                "<|end_message|>",
            ),
            // The thought's close cut in two by the end of the first part the function reads.
            (
                hy4(),
                straddling.as_str(),
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>",
            ),
            // No marker that decides, to the end of the text: the turn's opener.
            (
                hy4(),
                "just an answer",
                "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>",
            ),
            // A close the table also reads from the turn's start tells nothing.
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
        // No opener at all, and an opener the end follows: the end alone is kept, and the output
        // starts from it where it starts from the whole prompt.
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
        // A prompt that ends elsewhere is searched as before: an opened turn replays from its
        // opener, and one that opens none is kept whole.
        assert_eq!(
            format.replay("User: hi<|end|><|assistant|><a>"),
            "<|assistant|><a>"
        );
        assert_eq!(format.replay("User: hi<|end|>\n"), "User: hi<|end|>\n");
        assert_eq!(format.prompt_state("User: hi<|end|>\n"), 1);
        // An opener that runs into the end is followed by no whole end: the turn is opened.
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
                "format t: an unopened row needs a turn opener or turn anchors, whose absence \
                 leaves the turn unopened"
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
        // An empty anchor never matches, even in a table nobody validated.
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

    /// A shape on abstract tags, its header `<n=NAME>` when `header`, empty otherwise.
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
        // Terminals before the last opener move nothing; after it, each moves the walk where its
        // row says, a terminal with no row from where the walk stands moving nothing; a terminal
        // the prompt cut short is text.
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

    /// A start row enters the turn's first state afresh, which would lose the separator held
    /// before it: a table drops closers behind a separator or starts the turn in a state.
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
}
