//! The structural tag a table yields: the constraint an engine takes for a forced or required
//! tool call, built from the same terminals and call syntax the parser reads, so the constrained
//! output is exactly what the format parses.
//!
//! [`Grammar`] is Symphony's own tree, in the shape the engines' structural-tag format takes
//! (xgrammar's, which the serving engines accept): a `triggered_tags` of per-tool `tag`s, each a
//! `begin`, a content grammar and an `end` (one text, or any of several texts); `sequence`, `or`,
//! `star`, `plus` and `optional` to compose; `const_string`, `any_text`, `regex`, `json_schema`
//! (whose strings may leave words out), an EBNF `grammar` and `token` as leaves.
//! [`Grammar::to_json`] writes it as the engine reads it, [`Grammar::payload`] wraps it as the
//! request carries it, and [`Grammar::payload_text`] writes that as text.
//!
//! [`Format::grammar`] derives the tree from the table's rows and the request's tools, one spelling
//! per call syntax. Notes on how, and on what it leaves open: `docs/grammar.md`.

use std::{collections::VecDeque, sync::Arc};

use openai_protocol::common::Tool;
use serde::{ser::SerializeMap, Serialize, Serializer};
use serde_json::{json, Value};

pub use self::{
    output::{Output, OutputAnswer, OutputChoice, OutputPosition, OutputSpelling, Turn},
    spelling::{AddedTokens, GrammarBackend, Inexpressible, Lark, Spelling, Unspelled},
};
use crate::{
    format::{CallSyntax, Emits, Format, Whitespace},
    shape::{Layout, Message},
    tagged::{attributed::Typing, keyed::Tags as KeyedTags},
};

mod attributed;
mod calls;
mod gemma;
mod json;
mod keyed;
mod older;
mod output;
mod pythonic;
mod schema;
mod shaped;
mod spelling;
mod tagged;
mod xml;
mod xtml;

/// A structural-tag grammar, as the engines take it.
#[derive(Clone, Debug, PartialEq)]
pub enum Grammar {
    /// Exactly this text.
    ConstString(String),
    /// Any text that contains none of `excludes`.
    AnyText { excludes: Vec<String> },
    /// Text the regular expression accepts.
    Regex(String),
    /// A JSON value the schema accepts, written in the engine's `style` when one is named
    /// (`glm_xml` writes it as `<arg_key>`/`<arg_value>` pairs). Its strings and keys hold none of
    /// `excludes`, a list xgrammar enforces from 0.2.8 on and an older xgrammar ignores; an empty
    /// list is not written. Its `whitespace` between tokens is free, as JSON has it, or bounded to
    /// runs of so many characters ([`Whitespace`]); only a bound is written. The schema is shared,
    /// not copied: an answer's tag keeps one for every worker start and retry, and each node it
    /// builds reads the tag's.
    JsonSchema {
        schema: Arc<Value>,
        style: Option<String>,
        excludes: Vec<String>,
        whitespace: Whitespace,
    },
    /// Text an EBNF grammar in xgrammar's own syntax (`root ::= ...`) accepts.
    Ebnf(String),
    /// The elements one after another.
    Sequence(Vec<Grammar>),
    /// One of the elements.
    Or(Vec<Grammar>),
    /// The content or nothing.
    Optional(Box<Grammar>),
    /// The content any number of times, none included.
    Star(Box<Grammar>),
    /// The content one or more times.
    Plus(Box<Grammar>),
    /// `begin`, the content, `end`.
    Tag(Tag),
    /// One token of the model's vocabulary, by its text: a marker written as that token, never
    /// spelled in others ([`Format::marker_tokens`]).
    Token(String),
    /// Free text until one of `triggers` opens a tag; with `at_least_one`, at least one tag, the
    /// first at once; with `stop_after_first`, nothing after the first tag.
    TriggeredTags {
        triggers: Vec<String>,
        tags: Vec<Tag>,
        at_least_one: bool,
        stop_after_first: bool,
    },
    /// Tags one after another with `separator` between them; with `at_least_one`, at least one;
    /// with `stop_after_first`, at most one.
    TagsWithSeparator {
        tags: Vec<Tag>,
        separator: String,
        at_least_one: bool,
        stop_after_first: bool,
    },
}

/// A tagged region: `begin`, what the content may be, `end`.
#[derive(Clone, Debug, PartialEq)]
pub struct Tag {
    pub begin: String,
    pub content: Box<Grammar>,
    pub end: Bound,
}

/// Where a tag ends: a text, or whichever of several texts comes first.
#[derive(Clone, Debug, PartialEq)]
pub enum Bound {
    Text(String),
    Texts(Vec<String>),
}

impl Bound {
    /// The bound with `f` applied to each of its texts.
    fn map(self, f: impl Fn(String) -> String) -> Self {
        match self {
            Self::Text(text) => Self::Text(f(text)),
            Self::Texts(texts) => Self::Texts(texts.into_iter().map(f).collect()),
        }
    }
}

impl Serialize for Bound {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Text(text) => serializer.serialize_str(text),
            Self::Texts(texts) => texts.serialize(serializer),
        }
    }
}

impl Tag {
    fn new(begin: impl Into<String>, content: Grammar, end: impl Into<String>) -> Self {
        Self::bounded(begin, content, Bound::Text(end.into()))
    }

    fn bounded(begin: impl Into<String>, content: Grammar, end: Bound) -> Self {
        Self {
            begin: begin.into(),
            content: Box::new(content),
            end,
        }
    }

    /// The tag's keys, written into `map`.
    fn entries<M: SerializeMap>(&self, map: &mut M) -> Result<(), M::Error> {
        map.serialize_entry("type", "tag")?;
        map.serialize_entry("begin", &self.begin)?;
        map.serialize_entry("content", &self.content)?;
        map.serialize_entry("end", &self.end)
    }
}

impl Serialize for Tag {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(4))?;
        self.entries(&mut map)?;
        map.end()
    }
}

impl Grammar {
    /// The grammar as the engine reads it.
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// The grammar as a request carries it to the engine: under `format`.
    pub fn payload(&self) -> Value {
        json!({"format": self.to_json()})
    }

    /// [`Grammar::payload`] as the text a request carries, written straight from the tree: the
    /// same bytes as `payload().to_string()`, without building the JSON tree first.
    pub fn payload_text(&self) -> String {
        serde_json::to_string(&Payload { format: self }).unwrap_or_default()
    }

    /// The length of [`Grammar::payload_text`], counted without writing it.
    pub fn payload_len(&self) -> usize {
        json_len(&Payload { format: self })
    }

    /// The nodes in the tree, this one included: its size, for a derivation that bounds it. A
    /// JSON schema leaf counts by the size of its schema (a node per four of the schema's own, a
    /// long string weighing its length), since the definitions attached to it are copied with it.
    pub(crate) fn nodes(&self) -> usize {
        1 + match self {
            Self::ConstString(_)
            | Self::AnyText { .. }
            | Self::Regex(_)
            | Self::Ebnf(_)
            | Self::Token(_) => 0,
            Self::JsonSchema { schema, .. } => json_nodes(schema) / 4,
            Self::Sequence(elements) | Self::Or(elements) => elements.iter().map(Self::nodes).sum(),
            Self::Optional(content) | Self::Star(content) | Self::Plus(content) => content.nodes(),
            Self::Tag(tag) => tag.content.nodes(),
            Self::TriggeredTags { tags, .. } | Self::TagsWithSeparator { tags, .. } => {
                tags.iter().map(|tag| tag.content.nodes()).sum()
            }
        }
    }

    /// The rule the engines' structural-tag parsers hold a tag to before they compile it: a tag
    /// whose content may grow without bound (`Self::unbounded`) ends with a text, since nothing
    /// else tells the parser where the tag stops and the free text or the next tag begins
    /// (xgrammar's analyzer: "When the content is unlimited, at least one end string must be
    /// non-empty"). The tests hold every registry table's forced, `auto` and answer grammar to it
    /// (`tests/parser/forced_tag.rs`) and the tags of the layouts learned from the recorded templates (the
    /// template tests), so a tag the engines would refuse fails there and not at a request; the
    /// request path sends the grammar as derived. `Err` names the tag's begin.
    pub fn check(&self) -> Result<(), String> {
        match self {
            Self::ConstString(_)
            | Self::AnyText { .. }
            | Self::Regex(_)
            | Self::JsonSchema { .. }
            | Self::Ebnf(_)
            | Self::Token(_) => Ok(()),
            Self::Sequence(elements) | Self::Or(elements) => {
                elements.iter().try_for_each(Self::check)
            }
            Self::Optional(content) | Self::Star(content) | Self::Plus(content) => content.check(),
            Self::Tag(tag) => tag.check(),
            Self::TriggeredTags { tags, .. } | Self::TagsWithSeparator { tags, .. } => {
                tags.iter().try_for_each(Tag::check)
            }
        }
    }

    /// Whether the grammar may match text of any length, as the engines' parsers count it: free
    /// text without excluded strings (with them, the parsers take it as held by them), a
    /// repetition, tags with free text between or around them; a sequence or a choice with such
    /// an element; not a JSON value, a regular expression or an EBNF grammar, which the parsers
    /// take as bounded whatever they accept.
    fn unbounded(&self) -> bool {
        match self {
            Self::AnyText { excludes } => excludes.is_empty(),
            Self::Star(_)
            | Self::Plus(_)
            | Self::TriggeredTags { .. }
            | Self::TagsWithSeparator { .. } => true,
            Self::Sequence(elements) | Self::Or(elements) => elements.iter().any(Self::unbounded),
            Self::Optional(content) => content.unbounded(),
            Self::ConstString(_)
            | Self::Regex(_)
            | Self::JsonSchema { .. }
            | Self::Ebnf(_)
            | Self::Token(_)
            | Self::Tag(_) => false,
        }
    }
}

impl Tag {
    /// [`Grammar::check`] for one tag: its content checked, and an end with a text when the
    /// content is unbounded.
    fn check(&self) -> Result<(), String> {
        self.content.check()?;
        let ended = match &self.end {
            Bound::Text(text) => !text.is_empty(),
            Bound::Texts(texts) => texts.iter().any(|text| !text.is_empty()),
        };
        if self.content.unbounded() && !ended {
            return Err(format!(
                "the tag that begins with {:?} has a content of any length and no end to stop it",
                self.begin
            ));
        }
        Ok(())
    }
}

/// A grammar under `format`, as a request carries it.
#[derive(Serialize)]
struct Payload<'a> {
    format: &'a Grammar,
}

/// The engine's keys of each node, in the order it writes them; `excludes` of a JSON schema only
/// when there are words to leave out, `style` only when one is named, `max_whitespace_cnt` only
/// when the whitespace is bounded, and `stop_after_first` only when the tags stop after the first
/// (the engines' default otherwise, so a tag that asks for any number of calls is written as it
/// was before the key existed).
impl Serialize for Grammar {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        match self {
            Self::ConstString(value) => {
                map.serialize_entry("type", "const_string")?;
                map.serialize_entry("value", value)?;
            }
            Self::AnyText { excludes } => {
                map.serialize_entry("type", "any_text")?;
                map.serialize_entry("excludes", excludes)?;
            }
            Self::Regex(pattern) => {
                map.serialize_entry("type", "regex")?;
                map.serialize_entry("pattern", pattern)?;
            }
            Self::JsonSchema {
                schema,
                style,
                excludes,
                whitespace,
            } => {
                map.serialize_entry("type", "json_schema")?;
                map.serialize_entry("json_schema", schema.as_ref())?;
                if let Some(style) = style {
                    map.serialize_entry("style", style)?;
                }
                if !excludes.is_empty() {
                    map.serialize_entry("excludes", excludes)?;
                }
                if let Whitespace::Bounded(run) = whitespace {
                    map.serialize_entry("max_whitespace_cnt", run)?;
                }
            }
            Self::Ebnf(grammar) => {
                map.serialize_entry("type", "grammar")?;
                map.serialize_entry("grammar", grammar)?;
            }
            Self::Sequence(elements) => {
                map.serialize_entry("type", "sequence")?;
                map.serialize_entry("elements", elements)?;
            }
            Self::Or(elements) => {
                map.serialize_entry("type", "or")?;
                map.serialize_entry("elements", elements)?;
            }
            Self::Optional(content) => {
                map.serialize_entry("type", "optional")?;
                map.serialize_entry("content", content)?;
            }
            Self::Star(content) => {
                map.serialize_entry("type", "star")?;
                map.serialize_entry("content", content)?;
            }
            Self::Plus(content) => {
                map.serialize_entry("type", "plus")?;
                map.serialize_entry("content", content)?;
            }
            Self::Tag(tag) => tag.entries(&mut map)?,
            Self::Token(token) => {
                map.serialize_entry("type", "token")?;
                map.serialize_entry("token", token)?;
            }
            Self::TriggeredTags {
                triggers,
                tags,
                at_least_one,
                stop_after_first,
            } => {
                map.serialize_entry("type", "triggered_tags")?;
                map.serialize_entry("triggers", triggers)?;
                map.serialize_entry("tags", tags)?;
                map.serialize_entry("at_least_one", at_least_one)?;
                if *stop_after_first {
                    map.serialize_entry("stop_after_first", &true)?;
                }
            }
            Self::TagsWithSeparator {
                tags,
                separator,
                at_least_one,
                stop_after_first,
            } => {
                map.serialize_entry("type", "tags_with_separator")?;
                map.serialize_entry("tags", tags)?;
                map.serialize_entry("separator", separator)?;
                map.serialize_entry("at_least_one", at_least_one)?;
                if *stop_after_first {
                    map.serialize_entry("stop_after_first", &true)?;
                }
            }
        }
        map.end()
    }
}

/// The length of `value` as JSON text, counted as it is written out.
pub(super) fn json_len<T: Serialize + ?Sized>(value: &T) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self.0.saturating_add(bytes.len());
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    match serde_json::to_writer(&mut count, value) {
        Ok(()) => count.0,
        Err(_) => usize::MAX,
    }
}

/// `grammar` with each of `tokens`, marker texts the longest first, written as a token element
/// where it stands in a constant string; a tag keeps its begin and end, and a tag list its
/// separator.
fn bound(grammar: Grammar, tokens: &[String]) -> Grammar {
    let in_tag = |tag: Tag| Tag {
        content: Box::new(bound(*tag.content, tokens)),
        ..tag
    };
    let all = |elements: Vec<Grammar>| -> Vec<Grammar> {
        elements
            .into_iter()
            .map(|element| bound(element, tokens))
            .collect()
    };
    match grammar {
        Grammar::ConstString(text) => split_tokens(text, tokens),
        Grammar::Sequence(elements) => Grammar::Sequence(all(elements)),
        Grammar::Or(elements) => Grammar::Or(all(elements)),
        Grammar::Optional(content) => Grammar::Optional(Box::new(bound(*content, tokens))),
        Grammar::Star(content) => Grammar::Star(Box::new(bound(*content, tokens))),
        Grammar::Plus(content) => Grammar::Plus(Box::new(bound(*content, tokens))),
        Grammar::Tag(tag) => Grammar::Tag(in_tag(tag)),
        Grammar::TriggeredTags {
            triggers,
            tags,
            at_least_one,
            stop_after_first,
        } => Grammar::TriggeredTags {
            triggers,
            tags: tags.into_iter().map(in_tag).collect(),
            at_least_one,
            stop_after_first,
        },
        Grammar::TagsWithSeparator {
            tags,
            separator,
            at_least_one,
            stop_after_first,
        } => Grammar::TagsWithSeparator {
            tags: tags.into_iter().map(in_tag).collect(),
            separator,
            at_least_one,
            stop_after_first,
        },
        leaf @ (Grammar::AnyText { .. }
        | Grammar::Regex(_)
        | Grammar::JsonSchema { .. }
        | Grammar::Ebnf(_)
        | Grammar::Token(_)) => leaf,
    }
}

/// `text` as constant strings and tokens: each of `tokens` where it stands, leftmost first and of
/// two at one place the longer; `text` as it is when it holds none.
fn split_tokens(text: String, tokens: &[String]) -> Grammar {
    if !tokens.iter().any(|token| text.contains(token.as_str())) {
        return Grammar::ConstString(text);
    }
    let mut pieces: Vec<Grammar> = Vec::new();
    let mut plain = String::new();
    let mut rest = text.as_str();
    while let Some(first) = rest.chars().next() {
        if let Some(token) = tokens.iter().find(|token| rest.starts_with(token.as_str())) {
            if !plain.is_empty() {
                pieces.push(Grammar::ConstString(std::mem::take(&mut plain)));
            }
            pieces.push(Grammar::Token(token.clone()));
            rest = &rest[token.len()..];
        } else {
            plain.push(first);
            rest = &rest[first.len_utf8()..];
        }
    }
    if !plain.is_empty() {
        pieces.push(Grammar::ConstString(plain));
    }
    if pieces.len() == 1 {
        if let Some(piece) = pieces.pop() {
            return piece;
        }
    }
    Grammar::Sequence(pieces)
}

/// The nodes of a JSON value: one per scalar, one per object or array and one per member, and
/// one more per sixty-four bytes of a string, so a long `description` weighs what it costs.
fn json_nodes(value: &Value) -> usize {
    match value {
        Value::Object(map) => {
            1 + map
                .values()
                .map(|member| 1 + json_nodes(member))
                .sum::<usize>()
        }
        Value::Array(items) => 1 + items.iter().map(json_nodes).sum::<usize>(),
        Value::String(text) => 1 + text.len() / 64,
        _ => 1,
    }
}

/// The markers a table's rows give a call: the terminals into and out of the arguments state, and
/// the block's own when the calls sit in a block.
struct CallMarkers<'a> {
    block: Option<Block<'a>>,
    call_open: &'a str,
    call_close: &'a str,
    /// The terminals the table has a row for out of the arguments state, in the order of the
    /// rows, each once: what the engine takes wherever it stands inside a call, a value included.
    call_exits: Vec<&'a str>,
}

/// A block of calls: its wrapper state, and the terminals into and out of it.
struct Block<'a> {
    state: usize,
    open: &'a str,
    close: &'a str,
}

/// One way into a block of calls, from a state with a path into it: from a region with a close of
/// its own (a thought, an answer) whose close leaves the engine where a path into the block
/// starts, that close first, then the path, so the model closes what the prompt left open and
/// goes on from where that leaves it; from any other state (the turn's own, one with no close,
/// one whose close leads nowhere into the block), its own path. A path is the rows from one state
/// to the block through framing states alone, the shortest there is: one row where a state has a
/// row into the block, and more where the template frames its messages (the close of a thought,
/// the row that starts the next message, the row into the block). Every way in is a path the
/// table has.
struct WayIn<'a> {
    close: Option<&'a str>,
    rows: Vec<&'a str>,
}

impl WayIn<'_> {
    /// What the model writes to enter the block this way.
    fn begin(&self) -> String {
        let mut begin = self.close.unwrap_or("").to_string();
        begin.extend(self.rows.iter().copied());
        begin
    }

    /// The text that triggers this way in: the close when there is one, else the first row's.
    fn trigger(&self) -> &str {
        self.close
            .or_else(|| self.rows.first().copied())
            .unwrap_or("")
    }
}

/// A block of calls as the engine takes it: one tag per way in, each `content` between the way's
/// text and the block's close, triggered by each way's first text, the same trigger once. Where
/// the tag is blocks back to back (several calls the request owes, in a table whose layout says
/// the text between two calls), a close opens the first block alone: the close of a block leaves
/// the model in no thought or answer, so a close written behind it closes nothing and is read
/// as text beside the calls.
///
/// Where no call is owed (`!count.at_least_one`), free text before the block already admits any
/// region's close (`way.close`) and framing rows ahead of the block's opener, so only the terminal
/// that enters the block (`way.rows.last()`) begins and triggers each tag, deduplicated by `begin`
/// and trigger. Keeping `way.close` or an intermediate framing row in `triggers` would leave it
/// outside free text and force a block when a turn closes a thought, closes an answer, or writes
/// that framing text.
fn block_of(ways_in: &[WayIn<'_>], content: Grammar, close: &str, count: Count<'_>) -> Grammar {
    let tag = |begin: String| Tag::new(begin, content.clone(), close);
    let push_trigger = |triggers: &mut Vec<String>, trigger: &str| {
        if !triggers.iter().any(|known| known == trigger) {
            triggers.push(trigger.to_string());
        }
    };
    // The text between two calls is written inside the block: none stands between two blocks.
    let count = Count {
        between: count.between.map(|_| ""),
        ..count
    };
    let back_to_back = count.at_least_one && !count.one && count.between.is_some();
    // The ways in are parted for blocks back to back alone: every other tag takes them as they
    // stand.
    let (closing, plain): (Vec<&WayIn<'_>>, Vec<&WayIn<'_>>) = if back_to_back {
        ways_in.iter().partition(|way| way.close.is_some())
    } else {
        (Vec::new(), Vec::new())
    };
    match plain.as_slice() {
        // Every way in with a close is that close and then the one way in with none: the close
        // may stand once, before the first block.
        [way] if !closing.is_empty() && closing.iter().all(|closed| closed.rows == way.rows) => {
            let mut triggers: Vec<String> = Vec::new();
            for trigger in ways_in.iter().map(WayIn::trigger) {
                push_trigger(&mut triggers, trigger);
            }
            let closes: Vec<&str> = closing.iter().filter_map(|closed| closed.close).collect();
            // One close is the constant itself, as the lead writes its own.
            let close = match closes.as_slice() {
                [close] => Grammar::ConstString((*close).to_string()),
                closes => words(closes),
            };
            Grammar::Sequence(vec![
                Grammar::Optional(Box::new(close)),
                count.triggered(triggers, vec![tag(way.begin())]),
            ])
        }
        _ => {
            let mut tags: Vec<Tag> = Vec::with_capacity(ways_in.len());
            let mut triggers: Vec<String> = Vec::new();
            for way in ways_in {
                let (begin, trigger) = match (count.at_least_one, way.rows.last()) {
                    (false, Some(&enter)) => (enter.to_string(), enter),
                    _ => (way.begin(), way.trigger()),
                };
                if !tags.iter().any(|known| known.begin == begin) {
                    tags.push(tag(begin));
                }
                push_trigger(&mut triggers, trigger);
            }
            count.triggered(triggers, tags)
        }
    }
}

/// What a structural tag is asked for: how many calls the request lets the model make, and where
/// its prompt left the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    /// At least one call: `tool_choice` `required`, a named function, or an allowed-tools list in
    /// `required` mode.
    pub at_least_one: bool,
    /// The prompt left the model inside its thought.
    pub reasoning_open: bool,
    /// The prompt closed the thought itself and wrote what the template writes after the close (a
    /// request with thinking switched off): the tag owes nothing before its first text, and a
    /// thought the model writes anyway carries its own ([`Format::thought_closed`]). Where the
    /// template leaves the thought to the model (MiniMax M3) the prompt ends with the close, and
    /// calls the request owes ([`Self::at_least_one`]) are then written at once: the tag holds
    /// no thought and no second close.
    pub thought_closed: bool,
    /// At most one call: a named function, or `parallel_tool_calls: false`. The tag stops after
    /// the first call, and the call's end carries what the template writes after the last call to
    /// end the turn, so nothing else can follow.
    pub one_call: bool,
    /// Where the engine starts the grammar when the prompt left the model inside its thought.
    pub start: GrammarStart,
}

/// Where an engine starts a request's grammar on a prompt that leaves the model inside its
/// thought: at the first generated token, so the grammar must admit the thought and its close
/// before what it asks for; or once the engine's own reasoning parser has seen the thought's
/// close, so the grammar starts where the answer or the calls do and nothing may precede them.
/// An engine that does not say gets a prefix of free text with nothing owed at its end where a
/// trigger opens what follows (a block of calls), which fits either kind; where none does (an
/// answer's schema) it gets the schema alone, the engine's own constraint applied where that
/// engine starts, since free text before a schema constrains nothing
/// ([`Format::answer_grammar_for`]). Engines of either kind, one starting at the first token
/// beside one that does not among those a request may run on, keep the prefix for the answer too,
/// loosely, since no other tag fits both. Where the
/// prompt opens no thought, the start is read by the answer tag of a table whose thought is a
/// message of its own alone, and only where it names the first token
/// ([`Format::answer_grammar`]): an engine that starts after its parser may gate on it whatever
/// the prompt or only when the request asks for reasoning, which the start does not say, so the
/// tag fits both and the table reads what the model writes at the gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrammarStart {
    /// The engine does not say where it starts.
    #[default]
    Unknown,
    /// The request may run on an engine of either kind: one of the engines that may take it
    /// starts at the first token and another does not, so the tag takes what fits either.
    Either,
    /// The engine starts the grammar once its reasoning parser has seen the thought's close.
    AfterReasoning,
    /// The engine starts the grammar at the first generated token.
    FirstToken,
}

/// How many calls a syntax's tag holds, and what follows the last: the request's two bounds and
/// the table's end of the turn, which the tag writes after its one call.
#[derive(Clone, Copy)]
struct Count<'a> {
    at_least_one: bool,
    one: bool,
    /// What the table's layout says its template writes between two calls, where it says.
    between: Option<&'a str>,
    /// The terminal that ends the turn wherever the model stands (Kimi K3's message close), or
    /// nothing for a table whose turn a stop token ends.
    last: &'a str,
}

impl Count<'_> {
    /// `end`, followed by the end of the turn when the tag holds one call: nothing may follow it.
    fn end(&self, end: impl Into<String>) -> String {
        let mut end = end.into();
        if self.one {
            end.push_str(self.last);
        }
        end
    }

    /// The calls a region holds: `call` once when the tag holds one, else one or more of it.
    fn calls(&self, call: Grammar) -> Grammar {
        if self.one {
            call
        } else {
            Grammar::Plus(Box::new(call))
        }
    }

    /// The calls a block holds, `between` before every call after the first: [`Count::calls`]
    /// when the tag holds one call or nothing stands between them, else [`repeated`].
    fn calls_between(&self, call: Grammar, between: &str) -> Grammar {
        if self.one || between.is_empty() {
            self.calls(call)
        } else {
            repeated(call, between)
        }
    }

    /// Tags `triggers` open in free text, as many as the count lets the model write; with one
    /// call, each tag's end carries the end of the turn.
    fn triggered(&self, triggers: Vec<String>, tags: Vec<Tag>) -> Grammar {
        // Free text after a required call is read as content beside it, so several required
        // calls take none; only a table that says what its template writes between calls.
        if let (true, false, Some(between)) = (self.at_least_one, self.one, self.between) {
            let calls = if between.is_empty() {
                self.separated(tags)
            } else {
                // That text may follow each call, once or twice (a group's own template may
                // write it twice where the table's writes it once): between two calls and before
                // the turn ends.
                let spacing =
                    Grammar::Optional(Box::new(Grammar::ConstString(between.to_string())));
                Grammar::Plus(Box::new(Grammar::Sequence(vec![
                    Grammar::Or(tags.into_iter().map(Grammar::Tag).collect()),
                    spacing.clone(),
                    spacing,
                ])))
            };
            return if self.last.is_empty() {
                calls
            } else {
                Grammar::Sequence(vec![calls, Grammar::ConstString(self.last.to_string())])
            };
        }
        let tags = tags
            .into_iter()
            .map(|tag| Tag {
                end: tag.end.map(|end| self.end(end)),
                ..tag
            })
            .collect();
        Grammar::TriggeredTags {
            triggers,
            tags,
            at_least_one: self.at_least_one,
            stop_after_first: self.one,
        }
    }

    /// Tags one after another with nothing between them, as many as the count lets the model
    /// write; the end of the turn is the caller's to write, after what closes them.
    fn separated(&self, tags: Vec<Tag>) -> Grammar {
        Grammar::TagsWithSeparator {
            tags,
            separator: String::new(),
            at_least_one: self.at_least_one,
            stop_after_first: self.one,
        }
    }
}

/// One of the words.
fn words(words: &[&str]) -> Grammar {
    Grammar::Or(
        words
            .iter()
            .map(|word| Grammar::ConstString(word.to_string()))
            .collect(),
    )
}

/// `item` once or more, `separator` before every repeat: the one shape of a separated list, for
/// the calls of a block and the members of a value alike.
fn repeated(item: Grammar, separator: &str) -> Grammar {
    Grammar::Sequence(vec![
        item.clone(),
        Grammar::Star(Box::new(Grammar::Sequence(vec![
            Grammar::ConstString(separator.to_string()),
            item,
        ]))),
    ])
}

/// A region's two markers, the terminal of the row into its state and of the row back out, and
/// the state the row back out returns to.
struct Region<'a> {
    open: &'a str,
    close: &'a str,
    home: usize,
}

/// `body` after `after`, what the template writes after the thought's close ([`Format::led`]):
/// `body` as it is when there is none.
fn after_the_close(after: &str, body: Grammar) -> Grammar {
    if after.is_empty() {
        body
    } else {
        Grammar::Sequence(after_the_close_then(after, body))
    }
}

/// The elements of [`after_the_close`], for a sequence that has more before them.
fn after_the_close_then(after: &str, body: Grammar) -> Vec<Grammar> {
    if after.is_empty() {
        vec![body]
    } else {
        vec![Grammar::ConstString(after.to_string()), body]
    }
}

/// `first` and then `after`, where there is one.
fn after_then(first: Grammar, after: &str) -> Vec<Grammar> {
    if after.is_empty() {
        vec![first]
    } else {
        vec![first, Grammar::ConstString(after.to_string())]
    }
}

impl Format {
    /// The structural tag for a forced or required call to one of `tools`, or `None` when the
    /// table has no calls or no tool has a name. `at_least_one` asks for at least one call
    /// (`tool_choice` `required`, a named function, or an allowed-tools list in `required` mode).
    /// With `reasoning_open`, the prompt left the model inside its thought, and the tag follows a
    /// prefix of free text without the call markers, nothing owed at its end (the thought and its
    /// close, or nothing, by where the engine starts the grammar); a table without a thought has
    /// no prefix, and the tag comes back as it is; a table whose thought closes only into the
    /// block has no prefix, its close being its own way in, and gives `None`; one whose thought
    /// closes into the text after it (MiniMax M3's) takes the prefix. Kimi K3's tag has a way in per state
    /// its block is entered from, the state's close first when it has one, so it is the same
    /// either way; so is xLAM's list, whose table has no thought. With the thought left to the
    /// model (the turn's own state opens it and closes an empty one: MiniMax M3), the tag admits
    /// the thought, or the bare close, or nothing, before the calls, since a forced call is
    /// written at once (`Self::led`). Where the template opens no turn (Inkling 2's), the opener
    /// the model writes itself leads a call owed at once: owed where the engine starts the
    /// grammar at the first token, optional otherwise. The tag for any number of calls:
    /// [`Self::grammar_for`] with these two and [`Options::one_call`] unset.
    pub fn grammar(
        &self,
        tools: &[Tool],
        at_least_one: bool,
        reasoning_open: bool,
    ) -> Option<Grammar> {
        self.grammar_for(
            tools,
            Options {
                at_least_one,
                reasoning_open,
                thought_closed: false,
                one_call: false,
                start: GrammarStart::Unknown,
            },
        )
    }

    /// The structural tag for a call to one of `tools` as `options` ask: [`Self::grammar`]'s tag,
    /// and with [`Options::one_call`] the same tag holding one call. A tag of one call stops after
    /// it (`stop_after_first`): a region that holds calls (a block, a list, Python's calls)
    /// holds that one, and the call's end carries the terminal that ends the turn wherever the
    /// model stands, when the table has one (Kimi K3's message close), since nothing may follow;
    /// a table whose turn ends at a stop token writes nothing after the call. `None` as for
    /// [`Self::grammar`].
    pub fn grammar_for(&self, tools: &[Tool], options: Options) -> Option<Grammar> {
        self.calls_from(tools, options, None)
    }

    /// The structural tag of a call the request owes on a prompt that opened the answer itself
    /// ([`Self::answer_opened`]), the mirror of [`Self::opened_answer_grammar`]: the model stands
    /// inside the answer and is past its thought, so the tag leads with the way from the answer
    /// to the calls and holds no thought and no free text, from the first token whatever the
    /// engine. A table of the XTML syntax, whose calls sit in a block, takes the block's way in
    /// from the answer: for one call that way in alone; for several calls the answer's close
    /// once and then the ways in that close nothing, so a later block is held as the first.
    /// A table whose calls start in the turn's own state takes the answer's close, then the rows
    /// back to that state or, where the close lands there and no row is left to write, the
    /// turn's text, which a template writes between two messages. `None` for a table whose
    /// answer is no region of its own, which no prompt opens, for every other table whose calls
    /// sit in a block, and wherever [`Self::grammar_for`] derives no tag.
    pub fn opened_call_grammar(&self, tools: &[Tool], one_call: bool) -> Option<Grammar> {
        let answer = self.answer_state().filter(|&state| state != 0)?;
        self.calls_from(
            tools,
            Options {
                at_least_one: true,
                one_call,
                ..Options::default()
            },
            Some(answer),
        )
    }

    /// [`Self::grammar_for`]'s tag from where the prompt left the model: the turn's own state or
    /// its thought, or, with `opened`, inside the answer the prompt opened (the answer's state).
    fn calls_from(
        &self,
        tools: &[Tool],
        options: Options,
        opened: Option<usize>,
    ) -> Option<Grammar> {
        let named: Vec<&Tool> = tools
            .iter()
            .filter(|tool| !tool.function.name.is_empty())
            .collect();
        if named.is_empty() {
            return None;
        }
        let count = Count {
            at_least_one: options.at_least_one,
            one: options.one_call,
            between: self
                .layout()
                .and_then(|layout| layout.between_calls.as_deref()),
            last: self.turn_end(),
        };
        // The markers are the syntaxes' with a region of calls; xLAM's list has none.
        let markers = self.call_markers();
        let markers = markers.as_ref();
        // Whether the tag takes the prefix when the prompt left the thought open: the syntaxes
        // whose tag enters the calls from the thought on its own way in (Kimi K3's, Inkling's)
        // and xLAM's list, whose table has no thought, take none. MiniMax M3's takes it: its
        // block opens from the text its thought closes into, and a forced block, written at
        // once, leaves no free text for the thought's close before the trigger.
        let (calls, prefixed) = match self.call_syntax()? {
            // xLAM's list stands alone in the turn, no marker before or after it, and its table
            // has no thought: the list is the same either way; a call alone (`json`) is forced as
            // the list, as the gateway's older `json` parser forces it. Between markers (Llama
            // Nemotron) the list is one tag's content, and the thought takes the prefix; behind
            // one marker the turn ends (the Mistral list) it is one tag its own `]` ends.
            CallSyntax::JsonList | CallSyntax::JsonAlone(_) => match markers {
                None => match self.opened_list_markers() {
                    Some(opened) => (json::list_tag(&opened, &named, count), true),
                    None => (json::list_calls(&named, count), false),
                },
                Some(markers) => (json::list_tag(markers, &named, count), true),
            },
            CallSyntax::Json => (json::calls(markers?, self.layout(), &named, count), true),
            CallSyntax::Keyed(tags) if *tags == KeyedTags::PLAIN => {
                (keyed::compact_calls(markers?, &named, count), true)
            }
            // XTML's grammar is its own: the block's ways in come from the table.
            CallSyntax::Attributed(tags) if tags.typing == Typing::TypeAttribute => {
                let markers = markers?;
                let block = markers.block.as_ref()?.state;
                let ways_in = match opened {
                    // One call ends the turn behind its block: the answer's way in is the tag.
                    Some(answer) if count.one => vec![self.way_in(answer, block)?],
                    // Several calls: a block's close leaves the model in no answer, so a later
                    // block opens by a way in that closes nothing. Those ways stay, and the
                    // answer's close stands once ahead of them (below).
                    Some(answer) => {
                        let from_answer = self.way_in(answer, block)?;
                        let mut ways_in = self.ways_into(block);
                        ways_in.retain(|way| way.close.is_none() && way.rows == from_answer.rows);
                        if ways_in.is_empty() {
                            return None;
                        }
                        ways_in
                    }
                    None => self.ways_into(block),
                };
                (xtml::calls(markers, &ways_in, tags, &named, count)?, false)
            }
            CallSyntax::Attributed(tags) => {
                (attributed::calls(markers?, tags, &named, count)?, true)
            }
            CallSyntax::Keyed(tags) => {
                let markers = markers?;
                let ways_in = self.ways_into_block(markers, options);
                (keyed::calls(markers, &ways_in, tags, &named, count), true)
            }
            CallSyntax::Tagged(spelling, _) => {
                let markers = markers?;
                let ways_in = self.ways_into_block(markers, options);
                (
                    tagged::calls(markers, &ways_in, *spelling, &named, count),
                    true,
                )
            }
            // Llama 4's list stands alone in the turn, as xLAM's does, and its table has no
            // thought; Olmo 3's and LFM2.5's are one tag between their markers.
            CallSyntax::Pythonic(dialect) => match markers {
                None => (pythonic::list_alone(*dialect, &named, count), false),
                Some(markers) => (pythonic::calls(markers, *dialect, &named, count), true),
            },
            // Sarashina's list of dicts stands alone in the turn, as Llama 4's list does. Its
            // prose holds no call marker: the reader would take the calls behind one.
            CallSyntax::PythonDicts(marker) => {
                (pythonic::dicts_alone(&named, count, *marker), false)
            }
            // The named-arguments calls sit in a block (DeepSeek V3.1's, V3's) or stand each from
            // its own opener (Mistral's): in a block, between the block's ways in and its close.
            CallSyntax::NamedArguments {
                marker,
                between_calls,
            } => {
                let ways_in = markers.map(|markers| self.ways_into_block(markers, options));
                (
                    json::named_arguments_calls(
                        self,
                        json::NamedArguments {
                            marker,
                            between_calls,
                        },
                        markers,
                        ways_in.as_deref().unwrap_or_default(),
                        &named,
                        count,
                    )?,
                    true,
                )
            }
            CallSyntax::Xml => (xml::calls(markers?, self.separator(), &named, count)?, true),
            CallSyntax::Gemma(spelling) => (gemma::calls(markers?, *spelling, &named, count), true),
            CallSyntax::NamedJson(marker) => {
                (json::named_calls(self, marker, &named, count)?, false)
            }
            // A template's patterns do not say which text a run of whitespace or a skipped
            // attribute stands for, and a tag writes only what the template renders: a shaped
            // call's tag is written from the layout its chat template renders, and a table
            // without one has none; where the calls sit in a block (Kimi K2's), between the
            // block's ways in and its close. With no call owed, the tag takes no prefix: its own
            // free text writes the thought, where a prefix before it would let an engine end the
            // prefix inside the call's terminal and write the rest as free text, a call no tag
            // constrains.
            CallSyntax::Shaped(shape) => {
                let ways_in = markers.map(|markers| self.ways_into_block(markers, options));
                (
                    shaped::calls(
                        self,
                        shape,
                        self.layout()?,
                        markers,
                        ways_in.as_deref().unwrap_or_default(),
                        &named,
                        count,
                    )?,
                    options.at_least_one,
                )
            }
            // The forced call's constraint is the request's own schema, which the gateway writes
            // for the function `tool_choice` names or for a required call's list; the format
            // derives nothing of its own.
            CallSyntax::ForcedArguments | CallSyntax::ForcedList => return None,
        };
        // Inside the answer the prompt opened, the model is past its thought. XTML's block closes
        // the answer on its way in for one call; for several calls the answer's close stands once
        // ahead of the ways in that close nothing. A tag that starts in the turn's own state
        // follows the answer's close: the rows back to that state, or, where the close lands
        // there, the turn's text, which a template writes between two messages.
        if let Some(answer) = opened {
            let block = markers.is_some_and(|markers| markers.block.is_some());
            let tag = match self.call_syntax()? {
                CallSyntax::Attributed(tags) if tags.typing == Typing::TypeAttribute => {
                    if options.one_call {
                        calls
                    } else {
                        // The answer's close once: every block then opens by a way in that
                        // closes nothing, the first as each later one.
                        let state = markers?.block.as_ref()?.state;
                        let close = self.way_in(answer, state)?.close?;
                        Grammar::Sequence(vec![Grammar::ConstString(close.to_string()), calls])
                    }
                }
                _ if !block => {
                    let (close, landing) = self.close_of(answer)?;
                    let mut lead = close.to_string();
                    if landing == 0 {
                        lead.push_str(self.turn_texts().first().copied().unwrap_or_default());
                    } else {
                        lead.extend(self.path(landing, 0)?);
                    }
                    Grammar::Sequence(vec![Grammar::ConstString(lead), calls])
                }
                _ => return None,
            };
            return Some(self.bounded(tag));
        }
        // The calls' tag takes what the template writes after the thought's close where it starts
        // there; an answer's keeps the schema alone, the engine's own constraint
        // ([`Self::answer_grammar_for`]).
        let after = self.around(|layout| layout.thought.as_ref()).1;
        let tag = self.led(
            calls,
            options.reasoning_open,
            options.thought_closed,
            options.at_least_one,
            prefixed,
            options.start,
            after,
        )?;
        // Where the template opens no turn (Inkling 2's), a call owed at once starts between
        // the messages: the opener the model writes itself leads it, as in the answer's tag.
        let lead = (options.at_least_one && !options.reasoning_open)
            .then(|| self.unopened_lead())
            .flatten()
            .map(Grammar::ConstString);
        let tag = match (lead, options.start) {
            (Some(lead), GrammarStart::FirstToken) => Grammar::Sequence(vec![lead, tag]),
            (Some(lead), _) => Grammar::Sequence(vec![Grammar::Optional(Box::new(lead)), tag]),
            (None, _) => tag,
        };
        Some(self.bounded(tag))
    }

    /// The structural tag for an answer that is JSON `schema` accepts (`response_format`
    /// `json_schema`, or `json_object` with an object's schema): the rows into the state the
    /// answer is written in, the JSON, and the answer's close with what ends the turn after it.
    /// Where the output starts in that state (the content of ChatML's tables, of Gemma 4's,
    /// MiniMax's, DeepSeek's), the tag is the schema alone, with the prompt's open thought left
    /// to the engine where it does not say where it starts the grammar
    /// ([`Self::answer_grammar_for`]); a table whose turn ends at a
    /// stop token writes nothing after it. Otherwise the model starts in the turn's own state, or
    /// in its thought when the prompt opened it, and the tag is one `tag`: the way into the answer
    /// from there, the thought's close first as a call's way in has it, the schema, then the
    /// answer's close and the end of the turn (Kimi K3's response region, Inkling's text message);
    /// an answer a stop token may close ends at the model's stop, with nothing after the schema.
    /// The answer's state is the first content state whose text the template keeps: a framing
    /// state, whose text a response template drops, holds no answer. `None` for a table with no
    /// such state (xLAM, whose answer is anything but a list), with no way into it from where the
    /// model starts, or, with the thought open, a thought that closes only into the block, as for
    /// [`Self::grammar`]; a thought the model may write first leads the answer as it leads a call.
    /// Where the thought is a message of its own before an answer that is another (Inkling's) and
    /// the prompt opens no thought, the tag admits the thought first, closed and the next message
    /// opened, with the way into the answer owed after it, and leaves the way in optional without
    /// the thought unless the engine starts the grammar at the first token
    /// (`Self::thought_message`). A table whose template opens no turn for the model (Inkling 2's)
    /// writes the rows from where the unopened turn starts to the turn's own state before the
    /// thought and the marker ([`Format::unopened_turn_starts_in`]): owed outright where the
    /// engine starts at the first token, inside the optional way in otherwise.
    pub fn answer_grammar(&self, schema: &Arc<Value>, reasoning_open: bool) -> Option<Grammar> {
        self.answer_grammar_for(schema, reasoning_open, GrammarStart::Unknown)
    }

    /// [`Self::answer_grammar`] for an engine whose grammar starts at `start`: an engine that
    /// starts after its reasoning parser has seen the thought's close gets the schema alone, as
    /// the answer begins where its grammar does; one that starts at the first token gets the
    /// thought, closed, before the schema (`Self::led`); one that does not say gets the schema
    /// alone as well, its own constraint applied where it starts, and engines of either kind
    /// ([`GrammarStart::Either`]) keep the prefix a forced call takes, loosely, since no one tag
    /// fits both. The node shares `schema` with its keeper instead of copying it: a tag that keeps
    /// the schema builds its grammar at every worker start and retry at no copy.
    pub fn answer_grammar_for(
        &self,
        schema: &Arc<Value>,
        reasoning_open: bool,
        start: GrammarStart,
    ) -> Option<Grammar> {
        let answer = Grammar::JsonSchema {
            schema: Arc::clone(schema),
            style: None,
            excludes: Vec::new(),
            whitespace: self.answer_whitespace(),
        };
        let content = self.answer_state()?;
        let (before, after) = self.around(|layout| layout.answer.as_ref());
        if content == 0 {
            let mut parts = vec![answer];
            if !before.is_empty() {
                parts.insert(0, Grammar::ConstString(before.to_string()));
            }
            let end = format!("{after}{}", self.turn_end());
            if !end.is_empty() {
                parts.push(Grammar::ConstString(end));
            }
            let answer = match parts.len() {
                1 => parts.remove(0),
                _ => Grammar::Sequence(parts),
            };
            // A prefix of free text cannot lead an answer. It leads a forced call because the
            // call's marker is excluded from it, so the marker the model writes can only open
            // the tag; an answer has no marker, nothing in the prefix says where the schema
            // begins, and the model writes what it likes before and after its JSON (a fence, a
            // note), with the end of the turn masked, once its text has left the schema, until
            // a whole JSON follows: the answer runs to the token budget unconstrained. So where
            // the engine does not say where it starts, the answer's tag is the one an engine
            // that gates the grammar behind its reasoning parser gets, the schema alone: that
            // engine applies it where the answer begins, and one that starts at the first
            // token applies it there, as its own server does with the request's schema; the
            // closed thought leads the schema only where the engine says it starts there. Where
            // the engines that may take the request are of either kind, no one tag fits both,
            // and the prefix stays, loosely, as before.
            let start = match start {
                GrammarStart::Unknown if reasoning_open => GrammarStart::AfterReasoning,
                start => start,
            };
            return self
                .led(answer, reasoning_open, false, false, true, start, "")
                .map(|grammar| self.bounded(grammar));
        }
        // The model starts in its thought when the prompt opened it, and otherwise in the turn's
        // own state, which a thought written first also closes back to.
        let from = match self.state_emitting(Emits::Reasoning) {
            Some(reasoning) if reasoning_open => reasoning,
            _ => 0,
        };
        let way = self.way_in(from, content)?;
        // The thought's close and what the layout writes after a thought, then the rows into the
        // answer, what the layout writes before an answer standing right before the last of them,
        // the terminal that opens it. An engine that starts the grammar after its reasoning
        // parser has seen the close has consumed it, and so has the closed thought that leads the
        // tag for an engine starting at the first token ([`Self::led`]): the tag starts with what
        // follows, else the model would be made to write the close again, spelled into its answer.
        let consumed = reasoning_open
            && matches!(
                start,
                GrammarStart::AfterReasoning | GrammarStart::FirstToken
            );
        let mut begin = match way.close {
            Some(close) if !consumed => close.to_string(),
            _ => String::new(),
        };
        if way.close.is_some() {
            begin.push_str(self.around(|layout| layout.thought.as_ref()).1);
        }
        match way.rows.split_last() {
            Some((opener, rows)) => {
                begin.extend(rows.iter().copied());
                begin.push_str(before);
                begin.push_str(opener);
            }
            None => begin.push_str(before),
        }
        let end = self.answer_end(content, after);
        // A thought that is a message of its own before an answer that is another, the prompt
        // opening no thought: an engine that starts the grammar after its reasoning parser hands
        // over at the answer's opener, since the thought's close ends every message alike, and so
        // has consumed the way in when the grammar starts; one that starts at the first token
        // writes it. On a prompt that opens no thought the start says which only when it names
        // the first token: an engine that says it starts after its parser may gate on that parser
        // whatever the prompt or only when the request asks for reasoning, and the tag fits
        // both, the way in optional without the thought. After the thought, closed and the next
        // message opened, the way in is owed whatever the engine: the message needs its kind,
        // and nothing has consumed it, at the gate included, where the tag's thought is open to
        // the model once more past its own marker (the table reads the kind said again there as
        // the kind). The thought comes first either way, so an engine that starts before it does
        // not force the answer into the model's first message. Where the table's template opens
        // no turn for the model (Inkling 2's), the turn starts between the messages, and the rows
        // from there to the turn's own state lead the tag: owed before the thought where the
        // engine starts at the first token, and inside the optional way in otherwise, since an
        // engine that gates on its reasoning parser has consumed them with the kind's marker
        // (`Self::unopened_lead`).
        if !reasoning_open {
            if let Some(thought) = self.thought_message() {
                let opener = (!begin.is_empty()).then(|| Grammar::ConstString(begin));
                let lead = self.unopened_lead().map(Grammar::ConstString);
                let mut parts = Vec::new();
                if self.writes_thought_first() {
                    parts.extend(lead);
                    parts.push(thought);
                    parts.extend(opener);
                } else {
                    match (opener, start) {
                        (Some(opener), GrammarStart::FirstToken) => {
                            parts.extend(lead);
                            parts.push(Grammar::Optional(Box::new(thought)));
                            parts.push(opener);
                        }
                        (
                            Some(opener),
                            GrammarStart::AfterReasoning
                            | GrammarStart::Unknown
                            | GrammarStart::Either,
                        ) => {
                            let way = Grammar::Or(vec![
                                Grammar::Sequence(vec![thought, opener.clone()]),
                                opener,
                            ]);
                            let way = match lead {
                                Some(lead) => Grammar::Sequence(vec![lead, way]),
                                None => way,
                            };
                            parts.push(Grammar::Optional(Box::new(way)));
                        }
                        (None, _) => {
                            parts.extend(lead);
                            parts.push(Grammar::Optional(Box::new(thought)));
                        }
                    }
                }
                parts.push(answer);
                if !end.is_empty() {
                    parts.push(Grammar::ConstString(end));
                }
                return Some(self.bounded(Grammar::Sequence(parts)));
            }
        }
        self.led(
            Grammar::Tag(Tag::new(begin, answer, end)),
            reasoning_open,
            false,
            false,
            false,
            start,
            "",
        )
        .map(|grammar| self.bounded(grammar))
    }

    /// What ends an answer written in the region `content` is, `after` being what the layout
    /// writes after an answer: the region's close, `after` and the end of the turn. An answer the
    /// stop ends, as the layout writes it or where a stop token may close it, ends at the model's
    /// stop, which writes nothing: no close then.
    fn answer_end(&self, content: usize, after: &str) -> String {
        let stops = self
            .layout()
            .and_then(|layout| layout.answer.as_ref())
            .map_or_else(|| self.stopped(content), |message| message.stops);
        let mut end = match self.close_of(content) {
            Some((close, _)) if !stops => close.to_string(),
            _ => String::new(),
        };
        end.push_str(after);
        end.push_str(self.turn_end());
        end
    }

    /// Whether `prompt` opened the answer itself and leaves the model inside it: the table writes
    /// the answer in a region of its own (not the turn's own state), and the prompt's replay ends
    /// there, as where a template writes the region's opener for a request with thinking off
    /// (Kimi K3's response). The model then writes neither a thought nor the way in, so a JSON
    /// answer takes [`Self::opened_answer_grammar`] in the place of [`Self::answer_grammar`], from
    /// the first token whatever the engine. `false` for every prompt of a table whose answer is
    /// written in the turn's own state or that has no answer state.
    pub fn answer_opened(&self, prompt: &str) -> bool {
        self.answer_state()
            .is_some_and(|answer| answer != 0 && self.prompt_state(prompt) == answer)
    }

    /// What `prompt` leaves the model inside, by one replay of it: `Some(Emits::Reasoning)` its
    /// thought ([`Self::reasoning_open`]), `Some(Emits::Content)` an answer the prompt opened
    /// itself ([`Self::answer_opened`]), `None` neither. The prompt ends in one state, so the
    /// two questions rest on one walk: a caller that asks both asks this and replays the prompt
    /// once.
    pub fn left_inside(&self, prompt: &str) -> Option<Emits> {
        let state = self.prompt_state(prompt);
        if self.emits(state) == Emits::Reasoning {
            Some(Emits::Reasoning)
        } else if state != 0 && self.answer_state() == Some(state) {
            Some(Emits::Content)
        } else {
            None
        }
    }

    /// The grammar of a JSON answer following `schema` on a prompt that opened the answer itself
    /// ([`Self::answer_opened`]): the schema, then the answer's close and the end of the turn as
    /// [`Self::answer_grammar`] ends it, with no way in, which the prompt wrote, and no thought,
    /// which the model is past; the schema alone where the answer ends at the model's stop and
    /// the layout writes nothing after it. `None` for a table whose answer is no region of its
    /// own, which no prompt opens.
    pub fn opened_answer_grammar(&self, schema: &Arc<Value>) -> Option<Grammar> {
        let content = self.answer_state().filter(|&state| state != 0)?;
        let answer = Grammar::JsonSchema {
            schema: Arc::clone(schema),
            style: None,
            excludes: Vec::new(),
            whitespace: self.answer_whitespace(),
        };
        let after = self.around(|layout| layout.answer.as_ref()).1;
        let end = self.answer_end(content, after);
        Some(self.bounded(if end.is_empty() {
            answer
        } else {
            Grammar::Sequence(vec![answer, Grammar::ConstString(end)])
        }))
    }

    /// `body` after what the model writes before it. With the prompt's thought open, the prefix
    /// for a tag that takes one (`prefixed`, [`Self::after_the_thought`]), and nothing for a tag
    /// whose ways in close the thought themselves, when the engine does not say where it starts
    /// the grammar (the prefix of a call the request owes, `owed`, takes the thought's close
    /// behind its text, once or not at all, and no text after it); nothing either way for one
    /// that starts after its reasoning parser, and the
    /// thought closed by its own marker either way for one that starts at the first token
    /// ([`Self::after_the_closed_thought`]). With the thought not open, the thought itself
    /// where the table writes one before every call and answer ([`Format::thinks_first`]): the
    /// thought's opener, its text, which writes none of the table's terminals nor the call
    /// syntax's inner tags, and its close; `None` when the thought does not open from the turn's
    /// own state, where the output starts, and close back there. A table that leaves the thought
    /// to the model, the turn's own state opening it and closing an empty one, admits it first,
    /// but for a call the request forces (`owed`) on a prompt that closed the thought itself,
    /// which starts at once ([`Self::thought_the_model_may_write_first`]); one that does neither
    /// has nothing before `body` but, where the grammar starts after the thought's close, `after`.
    ///
    /// `after` is what the template writes after the thought's close, before what comes next
    /// ([`Message::after`]), where the tag writes the close or starts right after it: after the
    /// gate of an engine's reasoning parser, after the prompt's closed thought, and after the
    /// thought a free-text prefix or a tag of the thought wrote. The tag then begins as the
    /// template does there (Seed-OSS's newline before a call), and its first text is not the
    /// call's marker: an engine that holds the grammar back until the thought ends, and takes a
    /// call marker the model writes inside its thought as that end, cannot start the forced call
    /// there when the tag cannot start with the marker. Empty where the table has no layout, or
    /// the caller writes `after` itself (an answer's tag). Where the prompt closed the thought
    /// itself and wrote `after` (`thought_closed`: a request with thinking switched off), the tag
    /// owes it on no start ([`Self::thought_the_model_may_write_first`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the body, whether the request owes it, and where the prompt and the engine \
                  leave the model"
    )]
    fn led(
        &self,
        body: Grammar,
        reasoning_open: bool,
        thought_closed: bool,
        owed: bool,
        prefixed: bool,
        start: GrammarStart,
        after: &str,
    ) -> Option<Grammar> {
        if reasoning_open {
            return match start {
                // The engine starts the grammar where the thought's close left it: nothing of
                // the thought precedes `body` but what the template writes after the close, as
                // at the engine's own server.
                GrammarStart::AfterReasoning => Some(after_the_close(after, body)),
                // The engine runs the grammar from the first token, the model inside its thought:
                // the thought, closed by its own marker, comes first whether or not the tag takes
                // a prefix, else the engine would force the tag's first text (a way in restating
                // the close, or the body itself) before the model has thought.
                GrammarStart::FirstToken => self.after_the_closed_thought(body, after),
                // The engine does not say, or the engines that may take the request are of
                // either kind: the prefix that fits both where the tag takes one. Before a call
                // the request owes, nothing stands between a close the model writes and the call.
                GrammarStart::Unknown | GrammarStart::Either if prefixed => {
                    self.after_the_thought(body, after, owed)
                }
                GrammarStart::Unknown | GrammarStart::Either => Some(body),
            };
        }
        if !self.writes_thought_first() {
            return Some(self.thought_the_model_may_write_first(
                body,
                start,
                after,
                thought_closed,
                owed,
            ));
        }
        let reasoning = self.state_emitting(Emits::Reasoning)?;
        let written = self.written_close(reasoning);
        let thought = self.region(reasoning, |state| self.is_call_state(state), written)?;
        if thought.home != 0 {
            return None;
        }
        let text = Grammar::AnyText {
            excludes: self.excluded_but(&[]),
        };
        let (before, after) = self.around(|layout| layout.thought.as_ref());
        Some(Grammar::Sequence(vec![
            Grammar::Tag(Tag::new(
                format!("{before}{}", thought.open),
                text,
                format!("{}{after}", thought.close),
            )),
            body,
        ]))
    }

    /// What the table's layout writes before a region's opener and after its close, for the
    /// region `which` picks (a thought or an answer); nothing for a table without one.
    fn around(&self, which: impl Fn(&Layout) -> Option<&Message>) -> (&str, &str) {
        self.layout()
            .and_then(which)
            .map_or(("", ""), |message| (&*message.before, &*message.after))
    }

    /// `body` after the prefix a prompt's open thought takes: free text that can write none of the
    /// table's terminals but the thought's own, nor the call syntax's inner tags, with nothing
    /// owed at its end, then `after` ([`Self::led`]). Before a call the request owes (`owed`),
    /// the text cannot write the thought's close: the close follows the text once or not at
    /// all, and `after` and `body` follow at once, a block's way in that would restate the
    /// close starting behind it ([`Self::ways_into_block`]). So an engine that starts at the
    /// first token gets no prose between the close the model writes and the call, and one that
    /// starts after its reasoning parser, which has consumed the close, reads the text it read
    /// before. A table without a thought has no prefix,
    /// and gives `body` as it is; a thought that closes only into the block has no prefix, its
    /// close being its own way in, and gives `None`; one that closes into the text after it takes
    /// the prefix with that close as its own ([`Self::thought_markers`]).
    fn after_the_thought(&self, body: Grammar, after: &str, owed: bool) -> Option<Grammar> {
        let Some(reasoning) = self.state_emitting(Emits::Reasoning) else {
            return Some(body);
        };
        // The thought's own markers stay writable, its closes only where no call is owed (before
        // an owed call they leave the text, below): the model closes its thought inside the
        // prefix where the engine applies the grammar from the first token, and an engine that
        // runs a reasoning parser has consumed them before the grammar starts. They are its
        // opener and every close the model writes for it, since the model writes the one its
        // chat template renders, whichever the tags would write.
        let (open, closes) = self.thought_markers(reasoning)?;
        let own: Vec<&str> = std::iter::once(open)
            .chain(closes.iter().copied())
            .collect();
        let mut excludes = self.excluded_but(&own);
        let mut elements = Vec::with_capacity(4);
        if owed {
            // The close leaves the text and stands behind it, written or not.
            excludes.extend(closes.iter().map(|close| (*close).to_string()));
            let close = match closes.as_slice() {
                [close] => Grammar::ConstString((*close).to_string()),
                closes => Grammar::Or(
                    closes
                        .iter()
                        .map(|close| Grammar::ConstString((*close).to_string()))
                        .collect(),
                ),
            };
            elements.push(Grammar::AnyText { excludes });
            elements.push(Grammar::Optional(Box::new(close)));
        } else {
            elements.push(Grammar::AnyText { excludes });
        }
        elements.extend(after_the_close_then(after, body));
        Some(Grammar::Sequence(elements))
    }

    /// `body` after the prompt's open thought, for an engine that starts the grammar at the
    /// first token: the thought's text, which writes none of the table's terminals, ends at one
    /// of the thought's closes, and `after` and `body` follow at once ([`Self::led`]), so the
    /// engine neither forces `body` into the thought nor lets free text run on after the close.
    /// A table without a thought has no prefix, and gives `body` as it is; a thought that closes
    /// only into the block has no prefix, its close being its own way in, and gives `None`
    /// ([`Self::thought_markers`]).
    fn after_the_closed_thought(&self, body: Grammar, after: &str) -> Option<Grammar> {
        let Some(reasoning) = self.state_emitting(Emits::Reasoning) else {
            return Some(body);
        };
        let (_, closes) = self.thought_markers(reasoning)?;
        let end = match closes.as_slice() {
            [close] => Bound::Text((*close).to_string()),
            closes => Bound::Texts(closes.iter().map(|close| (*close).to_string()).collect()),
        };
        let text = Grammar::AnyText {
            excludes: self.excluded_but(&[]),
        };
        let thought = Grammar::Tag(Tag::bounded("", text, end));
        let mut elements = vec![thought];
        elements.extend(after_the_close_then(after, body));
        Some(Grammar::Sequence(elements))
    }

    /// The thought's opener and the closes the model writes for it. Where the thought closes
    /// back to where it opened, the region's opener and every row back there (other than the
    /// turn's end and a stop); where it closes into a state outside the calls instead, as
    /// MiniMax M3's closes into the text after it, the opener of the row into it from the turn's
    /// own state and those closes, the one the table's layout names first. `None` for a thought
    /// that closes only into the block: its close is its own way in, not a marker the text before
    /// the calls could write. A row that says another body's kind inside the thought
    /// ([`Self::is_kind_switch`]: Inkling's answer marker inside its thought) is no close: the
    /// thought's message closes where it did, and the tags keep that close.
    fn thought_markers(&self, reasoning: usize) -> Option<(&str, Vec<&str>)> {
        let turn_close = self.turn_close();
        let closes_to = |within: &dyn Fn(usize) -> bool| -> Vec<&str> {
            let mut closes: Vec<&str> = Vec::new();
            for (source, on, target) in self.transitions() {
                let text = self.terminal_text(on);
                if source == reasoning
                    && within(target)
                    && Some(on) != turn_close
                    && !self.stops(on)
                    && !self.is_kind_switch(source, on, target)
                    && !closes.contains(&text)
                {
                    closes.push(text);
                }
            }
            closes
        };
        let written = self.written_close(reasoning);
        if let Some(thought) = self.region(reasoning, |state| self.is_call_state(state), written) {
            let home = thought.home;
            let closes = closes_to(&|target| target == home);
            return Some((thought.open, closes));
        }
        let (_, open, _) = self
            .transitions()
            .find(|&(source, _, target)| source == 0 && target == reasoning)?;
        let mut closes = closes_to(&|target| !self.is_call_state(target) && target != reasoning);
        if closes.is_empty() {
            return None;
        }
        if let Some(named) = written {
            if let Some(at) = closes.iter().position(|close| *close == named) {
                closes.swap(0, at);
            }
        }
        Some((self.terminal_text(open), closes))
    }

    /// `body` after what the model writes first when the template leaves the thought to it, which
    /// the table says with two rows from the turn's own state, where the output starts: one on the
    /// thought's opener and one on its close, the model writing the thought or closing an empty
    /// one (MiniMax M3). The tag then admits the thought (its opener, its text free of the table's
    /// terminals and the call syntax's inner tags, and its close), or the bare close, or nothing
    /// at all, before `body`, `after` following the thought or the close ([`Self::led`]), and
    /// once before `body` after the gate of the engine's reasoning parser, which has read one of
    /// the two: a forced call is written at once, and without this the tag would take the thought
    /// away. A table
    /// whose prompt opens the thought has only the opener's row there, if that, and adds nothing.
    /// A prompt with no marker is the template's adaptive default: the tag admits the thought
    /// there, before a forced call and an answer too. A prompt that ends with the thought's
    /// close is a request with thinking switched off, the template closing the thought in the
    /// model's place (`thought_closed`, [`Format::thought_closed`]): a call the request forces
    /// (`owed`) then starts at once, the tag holding no thought and no second close, since a
    /// model offered the thought again may never leave it, and then spends its tokens there and
    /// never writes the call. The `auto` tag admits the thought, or a second close, there too,
    /// and an answer that writes one with thinking off reads back as content, as the legacy
    /// parser's tag has it. A JSON answer's grammar takes no closed reading
    /// (`Format::answer_grammar_for`): asked as on a prompt with no marker its tag admits them
    /// too, and a caller that read the prompt closed asks it as after the thought
    /// (`reasoning_open` with `GrammarStart::AfterReasoning`) and gets the schema alone.
    ///
    /// A table with the opener's row alone (Seed-OSS, whose template writes no empty thought)
    /// leaves the thought to the model too, and where its grammar starts is the engine's: after
    /// the gate of the engine's reasoning parser, which has read the thought the model wrote, or
    /// after the thought the prompt closed, `after` and then `body`, as the template writes them
    /// after the close; at the first token, and where the engine does not say (the grammar may
    /// then start at the turn's own start, where nothing stands after a close), `body` at once,
    /// as before.
    ///
    /// Where the prompt closed the thought itself and wrote `after` (`thought_closed`: a request
    /// with thinking switched off, whose generation prompt ends with the close and the template's
    /// text after it), nothing is owed before `body` on any start, or the tag would write that
    /// text a second time; a thought or a close the model writes anyway carries its own `after`,
    /// as where the engine does not say. A prompt that ends with the bare close (GLM 4.6's
    /// `<think></think>`) has not written it, and the tag still does.
    fn thought_the_model_may_write_first(
        &self,
        body: Grammar,
        start: GrammarStart,
        after: &str,
        thought_closed: bool,
        owed: bool,
    ) -> Grammar {
        let Some((open, close)) = self.thought_from_the_turn_start() else {
            return body;
        };
        if !self.closes_from_the_turn_start(close) {
            return if start == GrammarStart::AfterReasoning && !thought_closed {
                after_the_close(after, body)
            } else {
                body
            };
        }
        // The prompt closed the thought in the model's place: a call the request forces starts
        // at once, since a model offered the thought again may never leave it.
        if owed && thought_closed {
            return body;
        }
        let text = Grammar::AnyText {
            excludes: self.excluded_but(&[]),
        };
        let thought = Grammar::Tag(Tag::new(open, text, close));
        let bare = Grammar::ConstString(close.to_string());
        // After the gate of the engine's reasoning parser, which has read the thought or the bare
        // close, `after` is owed once before `body`, whichever of the two the engine read; the
        // thought or the close the tag still admits there would be a second one. Elsewhere, and
        // where the prompt wrote `after` after the thought it closed, each of the two carries
        // `after`, and nothing is owed where the model writes neither.
        let gated = start == GrammarStart::AfterReasoning && !thought_closed;
        let first = if after.is_empty() || gated {
            Grammar::Or(vec![thought, bare])
        } else {
            Grammar::Or(vec![
                Grammar::Sequence(after_then(thought, after)),
                Grammar::Sequence(after_then(bare, after)),
            ])
        };
        let mut elements = vec![Grammar::Optional(Box::new(first))];
        if gated {
            elements.extend(after_the_close_then(after, body));
        } else {
            elements.push(body);
        }
        Grammar::Sequence(elements)
    }

    /// The thought's opener and its close, where a row leads from the turn's own state, where the
    /// output starts, into the thought: the model may open the thought itself.
    fn thought_from_the_turn_start(&self) -> Option<(&str, &str)> {
        let reasoning = self.state_emitting(Emits::Reasoning)?;
        let opens_from_start = self
            .transitions()
            .any(|(source, _, target)| source == 0 && target == reasoning);
        let (open, closes) = opens_from_start
            .then(|| self.thought_markers(reasoning))
            .flatten()?;
        Some((open, *closes.first()?))
    }

    /// The thought's close where the template leaves the thought to the model, which the table
    /// says with two rows from the turn's own state, where the output starts: one on the
    /// thought's opener and one on its close, the model writing the thought or closing an empty
    /// one (MiniMax M3). A prompt that ends with it closed the thought in the model's place
    /// ([`Format::thought_closed`]). `None` for a table that writes the thought before every
    /// call and answer ([`Format::thinks_first`]), one whose turn start has the opener's row
    /// alone, and one without a thought.
    pub(crate) fn close_left_to_the_model(&self) -> Option<&str> {
        if self.writes_thought_first() {
            return None;
        }
        let (_, close) = self.thought_from_the_turn_start()?;
        self.closes_from_the_turn_start(close).then_some(close)
    }

    /// Whether a row from the turn's own state, where the output starts, stands on `close`, the
    /// thought's close: the model may close an empty thought itself.
    fn closes_from_the_turn_start(&self, close: &str) -> bool {
        self.transitions()
            .any(|(source, on, _)| source == 0 && self.terminal_text(on) == close)
    }

    /// Whether `prompt` ends with the close of a thought the template leaves to the model
    /// ([`Self::close_left_to_the_model`]). The prompt's end is held against the rows of the
    /// turn's own state first, which allocates nothing and finds no row for nearly every prompt:
    /// only a prompt that ends with a terminal of such a row pays the walk of the thought's rows
    /// that says whether that terminal is the thought's close.
    pub(crate) fn ends_with_the_close_left_to_the_model(&self, prompt: &str) -> bool {
        self.transitions()
            .any(|(source, on, _)| source == 0 && prompt.ends_with(self.terminal_text(on)))
            && self
                .close_left_to_the_model()
                .is_some_and(|close| prompt.ends_with(close))
    }

    /// The thought where it is a message of its own, as Inkling's: it opens from the turn's own
    /// state, and its close leaves the engine between the template's messages instead of back
    /// where it opened ([`Self::close_of`]'s second case), from where rows lead back to the turn's
    /// own state, where the next message says what it is. The grammar of that thought written
    /// first and closed, the next message opened: the thought's opener, text that writes none of
    /// the table's terminals nor the call syntax's tags, its close with what the layout writes
    /// after a thought, and the rows back. `None` for every other table: a thought that closes
    /// back where it opened (ChatML's), into the text after it (MiniMax M3's), or no thought.
    fn thought_message(&self) -> Option<Grammar> {
        let reasoning = self.state_emitting(Emits::Reasoning)?;
        let written = self.written_close(reasoning);
        if self
            .region(reasoning, |state| self.is_call_state(state), written)
            .is_some()
        {
            return None;
        }
        let (_, open, _) = self
            .transitions()
            .find(|&(source, _, target)| source == 0 && target == reasoning)?;
        let (close, landing) = self.close_of(reasoning)?;
        let back = self.path(landing, 0)?;
        if back.is_empty() {
            return None;
        }
        let (before, after) = self.around(|layout| layout.thought.as_ref());
        let text = Grammar::AnyText {
            excludes: self.excluded_but(&[]),
        };
        let mut end = format!("{close}{after}");
        end.extend(back.iter().copied());
        Some(Grammar::Tag(Tag::new(
            format!("{before}{}", self.terminal_text(open)),
            text,
            end,
        )))
    }

    /// What free text before a tag may not write: the table's terminals, but `kept` and those
    /// written inside one of them (a kept close `<e></t>` holds the terminal `<e>`, and free text
    /// that excluded `<e>` could never write the close), and the call syntax's inner tags. The
    /// named-arguments marker is not among them: it stands only after the call's opener, a
    /// terminal the text cannot write, and in one table it is ordinary text (DeepSeek V3's fence),
    /// which a thought may well hold.
    fn excluded_but(&self, kept: &[&str]) -> Vec<String> {
        let mut excludes: Vec<String> = self
            .terminal_texts()
            .filter(|text| !kept.iter().any(|kept| kept.contains(text)))
            .map(str::to_string)
            .collect();
        let inner = match self.call_syntax() {
            Some(CallSyntax::NamedArguments { .. }) | None => Vec::new(),
            Some(syntax) => syntax.tag_texts(),
        };
        excludes.extend(inner.iter().map(|tag| tag.to_string()));
        excludes
    }

    /// `grammar` with every marker that is one token ([`Format::marker_tokens`]) written as that
    /// token where it stands in a constant string: inside a tag's content and between tags. A
    /// tag's begin and end, its triggers, a separator and the texts free text excludes stay
    /// strings, as the engines take them. Without such markers, `grammar` as it is.
    fn bounded(&self, grammar: Grammar) -> Grammar {
        let tokens = self.marker_token_texts();
        if tokens.is_empty() {
            return grammar;
        }
        bound(grammar, tokens)
    }

    /// The text the table drops wherever it stands, which the template writes before every tag
    /// (MiniMax M3's separator), or nothing for a table without one.
    fn separator(&self) -> &str {
        (0..self.terminal_texts().count())
            .find(|&index| self.ignored(index))
            .map_or("", |index| self.terminal_text(index))
    }

    /// The call markers the rows give: the region of the arguments state, and of the wrapper state
    /// with a row into it when the calls sit in a block.
    fn call_markers(&self) -> Option<CallMarkers<'_>> {
        let arguments = self.state_emitting(Emits::Arguments)?;
        let is_arguments = |state: usize| self.emits(state) == Emits::Arguments;
        let call = self.region(arguments, |_| false, None)?;
        let block = self
            .transitions()
            .find(|&(source, _, target)| {
                target == arguments && self.emits(source) == Emits::Wrapper
            })
            .map(|(source, _, _)| source);
        let block = match block {
            Some(state) => {
                let Region { open, close, .. } = self.region(state, is_arguments, None)?;
                Some(Block { state, open, close })
            }
            None => None,
        };
        Some(CallMarkers {
            block,
            call_open: call.open,
            call_close: call.close,
            call_exits: self.call_exits(arguments),
        })
    }

    /// The markers of a list a marker opens and the turn ends, the Mistral list behind
    /// `[TOOL_CALLS]`: no row closes the arguments state, so [`Self::region`] names no region, the
    /// close is empty, and the list's own `]` ends the tag ([`json::list_tag`]). `None` for a list
    /// that stands alone in the turn (xLAM's, `json`'s), which no row enters: a tag for it would
    /// write a marker the table never reads.
    fn opened_list_markers(&self) -> Option<CallMarkers<'_>> {
        let arguments = self.state_emitting(Emits::Arguments)?;
        let (_, open, _) = self
            .transitions()
            .find(|&(source, _, target)| target == arguments && source != arguments)?;
        Some(CallMarkers {
            block: None,
            call_open: self.terminal_text(open),
            call_close: "",
            call_exits: self.call_exits(arguments),
        })
    }

    /// The terminals the table has a row for out of the arguments state `arguments`, in the order
    /// of the rows, each once: what the engine takes wherever it stands inside a call, a value
    /// included.
    fn call_exits(&self, arguments: usize) -> Vec<&str> {
        let mut exits: Vec<&str> = Vec::new();
        for (_, on, _) in self
            .transitions()
            .filter(|&(source, _, _)| source == arguments)
        {
            let text = self.terminal_text(on);
            if !exits.contains(&text) {
                exits.push(text);
            }
        }
        exits
    }

    /// The ways into the block the calls sit in, or none when they sit in no block. Where the
    /// tag's lead writes the thought's close itself ([`Self::closes_the_lead_writes`]), a way in
    /// that restates that close is its path alone, the same way in once: the close stands in
    /// the lead, and the block opens from where it leaves the engine.
    fn ways_into_block(&self, markers: &CallMarkers<'_>, options: Options) -> Vec<WayIn<'_>> {
        let ways = markers
            .block
            .as_ref()
            .map(|block| self.ways_into(block.state))
            .unwrap_or_default();
        let closes = self.closes_the_lead_writes(options);
        if closes.is_empty() {
            return ways;
        }
        let mut behind: Vec<WayIn<'_>> = Vec::with_capacity(ways.len());
        for mut way in ways {
            if way.close.is_some_and(|close| closes.contains(&close)) {
                way.close = None;
            }
            if !behind.iter().any(|known| known.begin() == way.begin()) {
                behind.push(way);
            }
        }
        behind
    }

    /// The closes of the thought the lead of the calls' tag writes itself, behind its text:
    /// Those of a call the request owes on a prompt that left the thought open, where the
    /// engine runs the grammar from the first token ([`Self::after_the_closed_thought`]) or does
    /// not say where it starts it ([`Self::after_the_thought`]). None on any other request (a
    /// turn that owes no call leaves only the row entering the block in `block_of`), nor for a
    /// table without a thought or one whose thought closes only into the block.
    fn closes_the_lead_writes(&self, options: Options) -> Vec<&str> {
        let led = options.at_least_one
            && options.reasoning_open
            && matches!(
                options.start,
                GrammarStart::FirstToken | GrammarStart::Unknown | GrammarStart::Either
            );
        if !led {
            return Vec::new();
        }
        self.state_emitting(Emits::Reasoning)
            .and_then(|reasoning| self.thought_markers(reasoning))
            .map(|(_, closes)| closes)
            .unwrap_or_default()
    }

    /// The first state emitting `emits`.
    fn state_emitting(&self, emits: Emits) -> Option<usize> {
        (0..self.states()).find(|&state| self.emits(state) == emits)
    }

    /// The state an answer is written in: the first content state whose text the template keeps,
    /// a framing row's state (the text outside a response template's fields) being none.
    fn answer_state(&self) -> Option<usize> {
        (0..self.states())
            .find(|&state| self.emits(state) == Emits::Content && !self.is_framing(state))
    }

    /// Whether a stop token closes the region `state` is: a row out of it on one, which the
    /// model's stop takes.
    fn stopped(&self, state: usize) -> bool {
        self.transitions()
            .any(|(source, on, target)| source == state && target != state && self.stops(on))
    }

    /// The states with a row into `state`, other than itself and the states `within` it, in the
    /// order of the states: the states the region is entered from. A body's kind said again
    /// inside another body ([`Self::is_kind_switch`]) enters no region: the engine moves between
    /// the bodies of one message, which closes where it did.
    fn entered_from(&self, state: usize, within: impl Fn(usize) -> bool) -> Vec<usize> {
        let mut from: Vec<usize> = self
            .transitions()
            .filter(|&(source, on, target)| {
                target == state
                    && source != state
                    && !within(source)
                    && !self.is_kind_switch(source, on, target)
            })
            .map(|(source, _, _)| source)
            .collect();
        from.sort_unstable();
        from.dedup();
        from
    }

    /// The markers of the region `state` is: its close is the terminal of the row from `state`
    /// back to a state it is entered from, other than the end of the turn and a stop token (the
    /// model's stop ends the region there, with no text a tag could write), and its opener the
    /// terminal of that state's row into `state`; that state is its home. The states name the
    /// markers, not the order of the rows. Where the template closes the region more than one way,
    /// the close is the one the table's layout names for a thought or an answer, the one its chat
    /// template renders, and otherwise the first such row. The turn's own state, where the opener
    /// leaves the engine, is no region: the rows back into it close the regions it holds. A kind
    /// said again inside a body ([`Self::is_kind_switch`]) neither enters nor closes one.
    /// `written` is the close the layout names ([`Self::written_close`]); a region of the calls
    /// hands none, as a layout names the close of a thought or an answer alone.
    fn region(
        &self,
        state: usize,
        within: impl Fn(usize) -> bool + Copy,
        written: Option<&str>,
    ) -> Option<Region<'_>> {
        if state == 0 {
            return None;
        }
        let from = self.entered_from(state, within);
        let turn_close = self.turn_close();
        let closes = || {
            self.transitions().filter(|&(source, on, target)| {
                source == state
                    && from.contains(&target)
                    && Some(on) != turn_close
                    && !self.stops(on)
                    && !self.is_kind_switch(source, on, target)
            })
        };
        let (_, close, home) = written
            .and_then(|text| closes().find(|&(_, on, _)| self.terminal_text(on) == text))
            .or_else(|| closes().next())?;
        let (_, open, _) = self
            .transitions()
            .find(|&(source, _, target)| source == home && target == state)?;
        Some(Region {
            open: self.terminal_text(open),
            close: self.terminal_text(close),
            home,
        })
    }

    /// The close the table's layout names for the region `state` is, the thought or the answer:
    /// the terminal its chat template renders there.
    fn written_close(&self, state: usize) -> Option<&str> {
        let layout = self.layout()?;
        // A layout that says the text between two calls alone names no close: no state is sought.
        if layout.thought.is_none() && layout.answer.is_none() {
            return None;
        }
        let message = if Some(state) == self.state_emitting(Emits::Reasoning) {
            layout.thought.as_ref()
        } else if Some(state) == self.answer_state() {
            layout.answer.as_ref()
        } else {
            None
        };
        message?.close.as_deref()
    }

    /// The ways into the block `state` is, one per state with a path into it (a row into it, or
    /// rows through framing states), in the order of the states, the same way in once: from a
    /// region with a close that leaves the engine where a path into the block starts, the close
    /// and then that path; from any other state, its own path.
    fn ways_into(&self, state: usize) -> Vec<WayIn<'_>> {
        let mut ways: Vec<WayIn<'_>> = Vec::new();
        let reaching = (0..self.states()).filter(|&from| {
            from != state && !self.is_arguments(from) && self.path(from, state).is_some()
        });
        for from in reaching {
            let Some(way) = self.way_in(from, state) else {
                continue;
            };
            if !ways.iter().any(|known| known.begin() == way.begin()) {
                ways.push(way);
            }
        }
        ways
    }

    /// The way into `state` from `from`: the close of the region `from` is, when it has one and a
    /// path into `state` starts where the close leaves the engine, then that path; else the path
    /// from `from` itself.
    fn way_in(&self, from: usize, state: usize) -> Option<WayIn<'_>> {
        let through_close = self.close_of(from).and_then(|(close, landing)| {
            Some(WayIn {
                close: Some(close),
                rows: self.path(landing, state)?,
            })
        });
        through_close.or_else(|| {
            Some(WayIn {
                close: None,
                rows: self.path(from, state)?,
            })
        })
    }

    /// The close of the region `state` is, and the state it leaves the engine in: the row back to
    /// the state the region opened from, its home ([`Self::region`]); for a region with no such
    /// row, its row into a framing state, as a thought closes into the wrapping between the
    /// template's messages (Inkling's message close). Neither is the end of the turn, a stop token
    /// or a row into the calls' block, nor a kind said again inside a body
    /// ([`Self::is_kind_switch`]), which leads into a body, not between the messages; the turn's
    /// own state is no region and has no close.
    fn close_of(&self, state: usize) -> Option<(&str, usize)> {
        let written = self.written_close(state);
        if let Some(Region { close, home, .. }) =
            self.region(state, |state| self.is_call_state(state), written)
        {
            return Some((close, home));
        }
        if state == 0 {
            return None;
        }
        let turn_close = self.turn_close();
        let block = self
            .call_markers()
            .and_then(|markers| markers.block)
            .map(|block| block.state);
        self.transitions()
            .find(|&(source, on, target)| {
                source == state
                    && target != state
                    && Some(on) != turn_close
                    && !self.stops(on)
                    && self.between_messages(target)
                    && Some(target) != block
            })
            .map(|(_, on, target)| (self.terminal_text(on), target))
    }

    /// The shortest path of rows from `from` to `to` through framing states alone, the terminals
    /// in the order the model writes them; `None` when there is none. One row where `from` has a
    /// row into `to`. The end of the turn is no step of a path, nor is a stop token: a way in that
    /// wrote either would end the turn before the calls. Nor is a kind said again inside a body
    /// ([`Self::is_kind_switch`]): the tags write what the template renders between the
    /// messages, and a body reaches the next message through its close. Rows are tried in the
    /// table's order, so of two paths of one length the one whose rows come first is taken: the
    /// first row into `to` when there are two.
    fn path(&self, from: usize, to: usize) -> Option<Vec<&str>> {
        if from == to {
            return Some(Vec::new());
        }
        let turn_close = self.turn_close();
        let mut reached_by: Vec<Option<(usize, usize)>> = vec![None; self.states()];
        let mut seen = vec![false; self.states()];
        seen[from] = true;
        let mut frontier = VecDeque::from([from]);
        while let Some(state) = frontier.pop_front() {
            for (source, on, target) in self.transitions() {
                if source != state
                    || seen[target]
                    || Some(on) == turn_close
                    || self.stops(on)
                    || self.is_kind_switch(source, on, target)
                {
                    continue;
                }
                seen[target] = true;
                reached_by[target] = Some((state, on));
                if target == to {
                    let mut rows = Vec::new();
                    let mut at = to;
                    while let Some((before, on)) = reached_by[at] {
                        rows.push(self.terminal_text(on));
                        at = before;
                    }
                    rows.reverse();
                    return Some(rows);
                }
                if self.between_messages(target) {
                    frontier.push_back(target);
                }
            }
        }
        None
    }

    /// The rows from the state an unopened turn starts in to the turn's own state, for a table
    /// whose unopened row names a state between the template's messages (Inkling 2's: the
    /// template opens no turn for the model, so every generation prompt leaves the turn
    /// unopened and the model writes the message's opener itself). The answer's tag leads with
    /// them, and so does the tag of a call the request owes at once. `None` for a table without
    /// the row, with no rows from its state to the turn's own,
    /// or whose unopened turn starts in a body (DeepSeek V4's thought, which `reasoning_open`
    /// carries).
    fn unopened_lead(&self) -> Option<String> {
        let state = self.unopened_start()?;
        if !self.between_messages(state) {
            return None;
        }
        let rows = self.path(state, 0)?;
        (!rows.is_empty()).then(|| rows.concat())
    }

    /// Whether `state` lies between the template's messages: its wrapping (a wrapper state), or
    /// text the template discards (a framing row: the text outside a response template's
    /// fields). The model writes only the markers around its messages and calls there, so a way
    /// in may pass through it.
    fn between_messages(&self, state: usize) -> bool {
        self.emits(state) == Emits::Wrapper || self.is_framing(state)
    }

    /// Whether the row `(source, on, target)` says a body's kind again inside another body rather
    /// than close the body it stands in. In a table whose turn starts in the frame between its
    /// messages (a message header or wrapper: Inkling's, Kimi K3's), the rows from the turn's own
    /// state into the bodies carry the kinds' markers, and the family reads the kinds as
    /// self-describing wherever they stand: the same marker on a row from a body into the body it
    /// names moves the engine there, the message still closes where it did, and no tag writes
    /// the marker inside a body ([`Self::region`], [`Self::thought_markers`]). Never in a table
    /// whose turn starts in a body: there a row from the thought into the text is its close
    /// (ChatML's, back where it opened; MiniMax M3's, into the text after it, which the turn's
    /// own state closes an empty thought into as well).
    fn is_kind_switch(&self, source: usize, on: usize, target: usize) -> bool {
        let body = |state: usize| matches!(self.emits(state), Emits::Content | Emits::Reasoning);
        source != 0
            && body(source)
            && body(target)
            && !body(0)
            && self
                .transitions()
                .any(|(from, marker, to)| from == 0 && marker == on && to == target)
    }

    /// Whether terminal `on` is a token the model stops on ([`Format::is_stop_token`]): the stop
    /// decoder hides it, so a tag cannot write it, and the region it closes ends at the model's
    /// stop.
    fn stops(&self, on: usize) -> bool {
        self.is_stop_token(self.terminal_text(on))
    }

    /// Whether `state` emits a call's arguments.
    fn is_arguments(&self, state: usize) -> bool {
        self.emits(state) == Emits::Arguments
    }

    /// Whether `state` is one of the calls': a call's arguments, or the block the calls sit in,
    /// the wrapper state with a row into an arguments state. A thought or an answer is a region
    /// outside them, so a row into the calls is no close of its own.
    fn is_call_state(&self, state: usize) -> bool {
        self.is_arguments(state)
            || self.emits(state) == Emits::Wrapper
                && self
                    .transitions()
                    .any(|(source, _, target)| source == state && self.is_arguments(target))
    }

    /// The terminal that every state has a row for, each back to the turn's own state: the end of
    /// the turn, which ends whatever is open and closes no region of its own.
    fn turn_close(&self) -> Option<usize> {
        let terminals = self.terminal_texts().count();
        (0..terminals).find(|&on| {
            (0..self.states()).all(|state| {
                self.transitions()
                    .any(|(source, t, target)| source == state && t == on && target == 0)
            })
        })
    }

    /// What the model writes to end its turn wherever it stands: the end of the turn's terminal,
    /// or nothing for a table without one, whose turn a stop token ends.
    fn turn_end(&self) -> &str {
        self.turn_close()
            .map_or("", |close| self.terminal_text(close))
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::Function;
    use serde_json::json as value;

    use super::*;
    use crate::{formats, tagged::attributed::Tags as AttributedTags};

    fn tool(name: &str, strict: Option<bool>, parameters: Value) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict,
                extra: Default::default(),
            },
        }
    }

    fn weather_tools() -> Vec<Tool> {
        let schema = value!({"type": "object", "properties": {"city": {"type": "string"}}});
        vec![
            tool("get_weather", None, schema.clone()),
            tool("lookup", Some(false), schema.clone()),
            tool("ping", None, value!({})),
            tool("", None, schema),
        ]
    }

    #[test]
    fn glm_derives_the_gateways_tag_with_the_call_markers_out_of_its_values() {
        // The old crate's `Glm4MoeParser::build_structural_tag`, which mirrors xgrammar's built-in
        // `glm_4_7` tag: one trigger, a `glm_xml`-styled schema per named tool as written (a
        // no-argument tool's `{}` included), `at_least_one` as asked. Its values exclude the two
        // markers the table ends a call on inside a value too, which the old tag left writable.
        let schema = value!({"type": "object", "properties": {"city": {"type": "string"}}});
        let grammar = formats::glm()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar");
        let per_tool = |name: &str, schema: &Value| {
            value!({
                "type": "tag",
                "begin": format!("<tool_call>{name}"),
                "content": {
                    "type": "json_schema",
                    "json_schema": schema,
                    "style": "glm_xml",
                    "excludes": ["</tool_call>", "<tool_call>"],
                },
                "end": "</tool_call>",
            })
        };
        // The table says its template writes nothing between two calls: required calls stand back
        // to back.
        assert_eq!(
            grammar.payload(),
            value!({"format": {
                "type": "tags_with_separator",
                "tags": [
                    per_tool("get_weather", &schema),
                    per_tool("lookup", &schema),
                    per_tool("ping", &value!({})),
                ],
                "separator": "",
                "at_least_one": true,
            }})
        );
        let optional = formats::glm()
            .grammar(&weather_tools(), false, false)
            .expect("a grammar");
        assert_eq!(optional.payload()["format"]["at_least_one"], false);
    }

    #[test]
    fn the_reasoning_prefix_of_an_owed_call_departs_from_the_gateways_wrap_at_the_close() {
        // Before a call the request owes, the prefix departs from the gateway's
        // `wrap_in_reasoning_prefix(tag, Glm4MoeParser::reasoning_prefix(..))` at the close. That
        // wrap is a sequence of free text that writes none of the call markers, with nothing owed
        // at its end (an engine that runs a reasoning parser applies the grammar only after the
        // model's own `</think>`, so a prefix closed by `</think>` would be owed a second time),
        // then the tag. Here the text cannot write `</think>` either: the close follows it, once
        // or not at all, so the tag follows a close the model writes at once.
        let grammar = formats::glm()
            .grammar(&weather_tools(), true, true)
            .expect("a grammar");
        let payload = grammar.payload();
        assert_eq!(payload["format"]["type"], "sequence");
        let elements = payload["format"]["elements"]
            .as_array()
            .expect("three elements");
        assert_eq!(
            elements[0],
            value!({
                "type": "any_text",
                "excludes": [
                    "<tool_call>", "</tool_call>",
                    "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>",
                    "</think>",
                ],
            })
        );
        assert_eq!(
            elements[1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        assert_eq!(elements[2]["type"], "tags_with_separator");
    }

    #[test]
    fn iquest_takes_the_compact_tag_under_its_own_markers() {
        let tools = weather_tools();
        let payload = formats::iquest()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        // Nothing stands between two calls of the template, the table says: required calls stand
        // back to back.
        assert_eq!(payload["format"]["type"], "tags_with_separator");
        assert_eq!(payload["format"]["separator"], "");
        assert_eq!(
            payload["format"]["tags"][0]["begin"],
            "<iquest_tool_call>get_weather"
        );
        assert_eq!(payload["format"]["tags"][0]["content"]["style"], "glm_xml");
        assert_eq!(payload["format"]["tags"][0]["end"], "</iquest_tool_call>");
        // Ling writes the template's newlines between the tags, which the compact style does not,
        // so its table says so and its tag is written from its own tags (the `keyed` module).
        assert_eq!(KeyedTags::LING.newlines.after_name, "\n");
    }

    #[test]
    fn the_prefix_excludes_each_tables_own_terminals_and_inner_tags() {
        // No old builder wraps these two, so the derived shape is pinned here: the prefix is free
        // text whose excludes are the table's terminals in order, the thought's own two left out,
        // and the syntax's inner tags; nothing is owed at its end. The call is owed, so the
        // thought's close is excluded behind them and follows the text, once or not at all: the
        // model may close its thought where the engine runs the grammar from the first token,
        // and the calls follow that close at once. The last element is the tag as derived
        // without the prefix.
        let tools = weather_tools();
        for (format, excludes) in [
            (
                // The opener spelled with the template's blank line is a terminal of the table,
                // so it is listed with the rest; it excludes nothing the bare opener does not.
                formats::deepseek_v4_1(),
                value!([
                    "<｜DSML｜ calls>",
                    "\n\n<｜DSML｜ calls>",
                    "</｜DSML｜ calls>",
                    "<｜DSML｜ invoke name=\"",
                    "</｜DSML｜ invoke>",
                    "<｜DSML｜ parameter name=\"",
                    "</｜DSML｜ parameter>",
                    "</think>",
                ]),
            ),
            (
                formats::deepseek_v4(),
                value!([
                    "<｜DSML｜tool_calls>",
                    "\n\n<｜DSML｜tool_calls>",
                    "</｜DSML｜tool_calls>",
                    "<｜DSML｜invoke name=\"",
                    "</｜DSML｜invoke>",
                    "<｜DSML｜parameter name=\"",
                    "</｜DSML｜parameter>",
                    "</think>",
                ]),
            ),
            (
                formats::qwen3(CallSyntax::Json),
                value!(["<tool_call>", "</tool_call>", "</think>"]),
            ),
        ] {
            let wrapped = format
                .grammar(&tools, true, true)
                .expect("a grammar")
                .to_json();
            let bare = format
                .grammar(&tools, true, false)
                .expect("a grammar")
                .to_json();
            assert_eq!(wrapped["type"], "sequence", "{}", format.name());
            assert_eq!(
                wrapped["elements"][0],
                value!({"type": "any_text", "excludes": excludes}),
                "{}",
                format.name()
            );
            assert_eq!(
                wrapped["elements"][1],
                value!({"type": "optional", "content": {
                    "type": "const_string",
                    "value": "</think>",
                }}),
                "{}",
                format.name()
            );
            // The calls come last: a table whose layout writes text after the thought's close
            // (Qwen3's two newlines) puts it between the close and them.
            let last = wrapped["elements"]
                .as_array()
                .and_then(|elements| elements.last())
                .expect("elements");
            assert_eq!(*last, bare, "{}", format.name());
        }
    }

    #[test]
    fn a_table_without_a_thought_has_no_prefix_to_wrap() {
        // Qwen 2.5 has no reasoning state: a prompt cannot leave the model inside a thought, and
        // the tag comes back as it is, as the old registry's does when a parser has no prefix.
        let tools = weather_tools();
        let bare = formats::qwen2_5().grammar(&tools, true, false);
        assert!(bare.is_some());
        assert_eq!(formats::qwen2_5().grammar(&tools, true, true), bare);
    }

    #[test]
    fn a_thought_that_closes_into_the_block_has_no_prefix_but_its_own_door() {
        // A thought that closes into the calls block and nowhere else has no close of its own, so
        // with the reasoning open the prefix path gives `None` rather than a tag the model could
        // write inside its thought; without it the tag derives, and under XTML the thought's way
        // in is its own row into the block, `</think>`, since that is a path the table has.
        let into_the_block = |syntax: CallSyntax| {
            Format::new("into_the_block")
                .terminal("think_open", "<think>")
                .terminal("think_close", "</think>")
                .terminal("calls_open", "<calls>")
                .terminal("calls_close", "</calls>")
                .terminal("call_open", "<tool_call>")
                .terminal("call_close", "</tool_call>")
                .state("content", Emits::Content)
                .state("reasoning", Emits::Reasoning)
                .state("calls", Emits::Wrapper)
                .state("call", Emits::Arguments)
                .transition("content", "think_open", "reasoning")
                .transition("reasoning", "think_close", "calls")
                .transition("content", "calls_open", "calls")
                .transition("calls", "call_open", "call")
                .transition("call", "call_close", "calls")
                .transition("calls", "calls_close", "content")
                .calls(syntax)
        };
        let tools = weather_tools();
        assert!(into_the_block(CallSyntax::Json)
            .grammar(&tools, true, false)
            .is_some());
        assert!(into_the_block(CallSyntax::Json)
            .grammar(&tools, true, true)
            .is_none());
        let as_xtml = into_the_block(CallSyntax::Attributed(AttributedTags::XTML))
            .grammar(&tools, true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(
            as_xtml["format"]["triggers"],
            value!(["<calls>", "</think>"])
        );
        assert_eq!(begins(&as_xtml), ["<calls>", "</think>"]);
        let auto_xtml = into_the_block(CallSyntax::Attributed(AttributedTags::XTML))
            .grammar(&tools, false, false)
            .expect("an auto grammar")
            .payload();
        assert_eq!(
            auto_xtml["format"]["triggers"],
            value!(["<calls>", "</think>"])
        );
        assert_eq!(begins(&auto_xtml), ["<calls>", "</think>"]);
    }

    #[test]
    fn a_thought_whose_home_has_no_row_into_the_block_enters_by_its_own_row() {
        // The block is reachable from inside the thought alone and closes back into it, the shape
        // of a model that calls tools mid-thought. The thought has a close, but content, where the
        // close returns, has no row into the block, so `</think><calls>` would be no path the
        // table has: the way in is the thought's own row, `<calls>`, with the thought left open.
        let mid_thought = Format::new("mid_thought")
            .terminal("think_open", "<think>")
            .terminal("think_close", "</think>")
            .terminal("calls_open", "<calls>")
            .terminal("calls_close", "</calls>")
            .terminal("call_open", "<tool_call>")
            .terminal("call_close", "</tool_call>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("calls", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("reasoning", "calls_open", "calls")
            .transition("calls", "call_open", "call")
            .transition("call", "call_close", "calls")
            .transition("calls", "calls_close", "reasoning")
            .calls(CallSyntax::Attributed(AttributedTags::XTML));
        let payload = mid_thought
            .grammar(&weather_tools(), true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(payload["format"]["triggers"], value!(["<calls>"]));
        assert_eq!(begins(&payload), ["<calls>"]);
        assert_eq!(payload["format"]["tags"][0]["end"], "</calls>");
    }

    #[test]
    fn a_state_the_calls_return_to_enters_the_block_by_its_own_row() {
        // MiniMax M3's table under XTML: the block is entered from the turn's start, from the
        // thought and from the text after it, which the block's close returns to. None of the
        // three is a region with a close of its own (the text's row into the block is no close,
        // the block being one of the calls' states), so each enters by its own row, and the one
        // row they share makes one way in.
        let tools = weather_tools();
        let as_xtml = formats::minimax_m3()
            .calls(CallSyntax::Attributed(AttributedTags::XTML))
            .grammar(&tools, true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(as_xtml["format"]["triggers"], value!(["<tool_call>"]));
        assert_eq!(begins(&as_xtml), ["<tool_call>"]);
        assert_eq!(as_xtml["format"]["tags"][0]["end"], "</tool_call>");
    }

    #[test]
    fn a_way_in_follows_the_framing_between_messages() {
        // A turn of messages: `<|start|>` opens one from the wrapping between them, its kind
        // follows, and `<|end|>` closes a thought back into the wrapping. The block is entered
        // from a message's header alone, so the turn's start goes in by starting a message, and
        // the thought by closing, starting the next message and entering the block: a close, a
        // row between messages and the block's opener. The header, with its own row, keeps it.
        let messages = Format::new("messages")
            .terminal("start", "<|start|>")
            .terminal("think", "<|think|>")
            .terminal("end", "<|end|>")
            .terminal("calls_open", "<|calls|>")
            .terminal("calls_close", "<|/calls|>")
            .terminal("call_open", "<|call|>")
            .terminal("call_close", "<|/call|>")
            .state("between", Emits::Wrapper)
            .state("header", Emits::Wrapper)
            .state("reasoning", Emits::Reasoning)
            .state("calls", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .transition("between", "start", "header")
            .transition("header", "think", "reasoning")
            .transition("reasoning", "end", "between")
            .transition("header", "calls_open", "calls")
            .transition("calls", "call_open", "call")
            .transition("call", "call_close", "calls")
            .transition("calls", "calls_close", "header")
            .calls(CallSyntax::Attributed(AttributedTags::XTML));
        let tools = weather_tools();
        let payload = messages
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(
            begins(&payload),
            [
                "<|start|><|calls|>",
                "<|calls|>",
                "<|end|><|start|><|calls|>"
            ]
        );
        assert_eq!(
            payload["format"]["triggers"],
            value!(["<|start|>", "<|calls|>", "<|end|>"])
        );
        assert_eq!(payload["format"]["tags"][0]["end"], "<|/calls|>");
        // The open thought changes nothing: the tag closes it on its own way in.
        assert_eq!(
            messages.grammar(&tools, true, true),
            messages.grammar(&tools, true, false)
        );
        // The end of the turn is no step of a way in. Here the answer closes into an aside, and
        // the aside's rows back to the turn's state are the end of the turn, the first of them,
        // and `<|next|>`: the answer's way in closes it and goes on by `<|next|>`, as the aside's
        // own does, never by ending the turn.
        let aside = Format::new("aside")
            .terminal("response_open", "<|response|>")
            .terminal("response_close", "<|/response|>")
            .terminal("next", "<|next|>")
            .terminal("calls_open", "<|calls|>")
            .terminal("calls_close", "<|/calls|>")
            .terminal("call_open", "<|call|>")
            .terminal("call_close", "<|/call|>")
            .terminal("turn_end", "<|turn_end|>")
            .state("turn", Emits::Wrapper)
            .state("content", Emits::Content)
            .state("aside", Emits::Wrapper)
            .state("calls", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .transition("turn", "response_open", "content")
            .transition("content", "response_close", "aside")
            .transition("aside", "turn_end", "turn")
            .transition("aside", "next", "turn")
            .transition("turn", "calls_open", "calls")
            .transition("calls", "call_open", "call")
            .transition("call", "call_close", "calls")
            .transition("calls", "calls_close", "turn")
            .transition("turn", "turn_end", "turn")
            .transition("content", "turn_end", "turn")
            .transition("calls", "turn_end", "turn")
            .transition("call", "turn_end", "turn")
            .calls(CallSyntax::Attributed(AttributedTags::XTML));
        let payload = aside
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(
            begins(&payload),
            [
                "<|calls|>",
                "<|/response|><|next|><|calls|>",
                "<|next|><|calls|>"
            ]
        );
    }

    #[test]
    fn a_thought_that_closes_into_its_answer_has_no_way_of_its_own() {
        // Hy4's shape: the block is entered from content alone, and the thought closes into
        // content, which is text, not framing; the thought has no path of its own, and the open
        // thought takes the prefix instead, as before.
        let payload = formats::hy4()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(begins(&payload), ["<tool_calls:opensource>"]);
    }

    /// The `begin` of each way into a block, from a `triggered_tags` payload.
    fn begins(payload: &Value) -> Vec<String> {
        payload["format"]["tags"]
            .as_array()
            .expect("tags")
            .iter()
            .map(|tag| tag["begin"].as_str().expect("a begin").to_string())
            .collect()
    }

    #[test]
    fn a_blocks_opener_is_the_row_from_the_state_its_close_returns_to() {
        // The block is entered by two terminals, `<calls-from-thought>` from the thought (the
        // first row in) and `<calls>` from content; its close returns to content, so `<calls>` is
        // its opener, whichever row comes first, and DSML writes it as the block's opening. The
        // way in from the thought closes it, which leaves the engine in content, so it goes on
        // through content's door, `<calls>`, not the thought's own row.
        let two_doors = |syntax: CallSyntax| {
            Format::new("two_doors")
                .terminal("think_open", "<think>")
                .terminal("think_close", "</think>")
                .terminal("from_thought", "<calls-from-thought>")
                .terminal("calls_open", "<calls>")
                .terminal("calls_close", "</calls>")
                .terminal("call_open", "<tool_call>")
                .terminal("call_close", "</tool_call>")
                .state("content", Emits::Content)
                .state("reasoning", Emits::Reasoning)
                .state("calls", Emits::Wrapper)
                .state("call", Emits::Arguments)
                .transition("content", "think_open", "reasoning")
                .transition("reasoning", "think_close", "content")
                .transition("reasoning", "from_thought", "calls")
                .transition("content", "calls_open", "calls")
                .transition("calls", "call_open", "call")
                .transition("call", "call_close", "calls")
                .transition("calls", "calls_close", "content")
                .calls(syntax)
        };
        let tools = weather_tools();
        let as_dsml = two_doors(CallSyntax::Attributed(AttributedTags::DSML))
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(as_dsml["format"]["elements"][0]["value"], "\n\n<calls>\n");
        let as_xtml = two_doors(CallSyntax::Attributed(AttributedTags::XTML))
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(
            as_xtml["format"]["triggers"],
            value!(["<calls>", "</think>"])
        );
        assert_eq!(begins(&as_xtml), ["<calls>", "</think><calls>"]);
    }

    #[test]
    fn kimi_k3_derives_the_same_tag_whatever_the_order_of_its_rows() {
        // Kimi K3's rows in reverse: the end of the turn is still the terminal every state's row
        // sends back to the turn's state, the block's close is still the tools tag and not that
        // end, and the three ways in keep the order of the states.
        let rows = [
            ("message", "think_open", "reasoning"),
            ("reasoning", "think_close", "message"),
            ("reasoning", "response_open", "content"),
            ("reasoning", "tools_open", "tools"),
            ("reasoning", "message_close", "message"),
            ("message", "response_open", "content"),
            ("content", "response_close", "message"),
            ("content", "message_close", "message"),
            ("content", "tools_open", "tools"),
            ("message", "tools_open", "tools"),
            ("tools", "call_open", "call"),
            ("call", "call_close", "tools"),
            ("call", "call_open", "call"),
            ("call", "tools_close", "message"),
            ("call", "message_close", "message"),
            ("tools", "tools_close", "message"),
            ("tools", "message_close", "message"),
            ("message", "message_close", "message"),
        ];
        let mut reversed = Format::new("kimi_k3_reversed")
            .terminal("think_open", "<|open|>think<|sep|>")
            .terminal("think_close", "<|close|>think<|sep|>")
            .terminal("response_open", "<|open|>response<|sep|>")
            .terminal("response_close", "<|close|>response<|sep|>")
            .terminal("tools_open", "<|open|>tools<|sep|>")
            .terminal("tools_close", "<|close|>tools<|sep|>")
            .terminal("call_open", "<|open|>call tool=\"")
            .terminal("call_close", "<|close|>call<|sep|>")
            .terminal("message_close", "<|close|>message<|sep|>")
            .state("message", Emits::Wrapper)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .state("tools", Emits::Wrapper)
            .state("call", Emits::Arguments);
        for (from, on, to) in rows.iter().rev() {
            reversed = reversed.transition(from, on, to);
        }
        let reversed = reversed.calls(CallSyntax::Attributed(AttributedTags::XTML));
        let tools = weather_tools();
        assert_eq!(
            reversed.grammar(&tools, true, true),
            formats::kimi_k3().grammar(&tools, true, true)
        );
    }

    #[test]
    fn the_markers_come_from_the_states_not_from_the_order_of_the_rows() {
        // DeepSeek V4.1's rows with the reasoning state's two exits swapped and the invoke's two
        // exits swapped: the thought still closes back to content, and the call still closes back
        // to the block.
        let swapped = Format::new("swapped")
            .terminal("think_open", "<think>")
            .terminal("think_close", "</think>")
            .terminal("calls_open", "<｜DSML｜ calls>")
            .terminal("separated_calls_open", "\n\n<｜DSML｜ calls>")
            .terminal("calls_close", "</｜DSML｜ calls>")
            .terminal("invoke_open", "<｜DSML｜ invoke name=\"")
            .terminal("invoke_close", AttributedTags::DSML.invoke_close)
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("calls", Emits::Wrapper)
            .state("invoke", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "calls_open", "calls")
            .transition("reasoning", "think_close", "content")
            .transition("content", "calls_open", "calls")
            .transition("reasoning", "separated_calls_open", "calls")
            .transition("content", "separated_calls_open", "calls")
            .transition("calls", "invoke_open", "invoke")
            .transition("invoke", "calls_close", "content")
            .transition("invoke", "invoke_close", "calls")
            .transition("invoke", "invoke_open", "invoke")
            .transition("calls", "calls_close", "content")
            .calls(CallSyntax::Attributed(AttributedTags::DSML));
        let tools = weather_tools();
        assert_eq!(
            swapped.grammar(&tools, true, true),
            formats::deepseek_v4_1().grammar(&tools, true, true)
        );
    }

    #[test]
    fn dsml_derives_the_v41_tag_the_gateway_hand_writes_today() {
        // The old crate's `DeepSeekDsmlParser::build_v41_structural_tag`: the template's two
        // newlines, the calls block, one invoke tag per named tool holding any number of parameter
        // tags, each typed by its `string` attribute, every tag closed with the template's newline.
        let tools = vec![tool(
            "get_weather",
            None,
            value!({"type": "object", "properties": {"city": {"type": "string"}}}),
        )];
        let grammar = formats::deepseek_v4_1()
            .grammar(&tools, true, false)
            .expect("a grammar");
        let parameter = value!({
            "type": "tag",
            "begin": "<｜DSML｜ parameter name=\"",
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "regex", "pattern": "[^\"]+"},
                    {"type": "const_string", "value": "\" string=\""},
                    {"type": "or", "elements": [
                        {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "true\">"},
                            {"type": "any_text", "excludes": [
                                "</｜DSML｜ parameter>",
                                "</｜DSML｜ invoke>",
                                "</｜DSML｜ calls>",
                            ]},
                        ]},
                        {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "false\">"},
                            {"type": "json_schema", "json_schema": true},
                        ]},
                    ]},
                ],
            },
            "end": "</｜DSML｜ parameter>\n",
        });
        assert_eq!(
            grammar.payload(),
            value!({"format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "\n\n<｜DSML｜ calls>\n"},
                    {
                        "type": "tags_with_separator",
                        "tags": [{
                            "type": "tag",
                            "begin": "<｜DSML｜ invoke name=\"get_weather\">\n",
                            "content": {"type": "star", "content": parameter},
                            "end": "</｜DSML｜ invoke>\n",
                        }],
                        "separator": "",
                        "at_least_one": true,
                    },
                    {"type": "const_string", "value": "</｜DSML｜ calls>"},
                ],
            }})
        );
    }

    #[test]
    fn dsml_derives_the_v4_tag_with_the_unspaced_tags() {
        // The spelling before V4.1's, for the fixture the gateway's older `deepseek_v4` parser
        // reads: the same shape as the V4.1 tag, every tag without the space after the sentinel
        // and the block named `tool_calls`.
        let tools = vec![tool(
            "get_weather",
            None,
            value!({"type": "object", "properties": {"location": {"type": "string"}}}),
        )];
        let grammar = formats::deepseek_v4()
            .grammar(&tools, true, false)
            .expect("a grammar");
        let parameter = value!({
            "type": "tag",
            "begin": "<｜DSML｜parameter name=\"",
            "content": {
                "type": "sequence",
                "elements": [
                    {"type": "regex", "pattern": "[^\"]+"},
                    {"type": "const_string", "value": "\" string=\""},
                    {"type": "or", "elements": [
                        {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "true\">"},
                            {"type": "any_text", "excludes": [
                                "</｜DSML｜parameter>",
                                "</｜DSML｜invoke>",
                                "</｜DSML｜tool_calls>",
                            ]},
                        ]},
                        {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "false\">"},
                            {"type": "json_schema", "json_schema": true},
                        ]},
                    ]},
                ],
            },
            "end": "</｜DSML｜parameter>\n",
        });
        assert_eq!(
            grammar.payload(),
            value!({"format": {
                "type": "sequence",
                "elements": [
                    {"type": "const_string", "value": "\n\n<｜DSML｜tool_calls>\n"},
                    {
                        "type": "tags_with_separator",
                        "tags": [{
                            "type": "tag",
                            "begin": "<｜DSML｜invoke name=\"get_weather\">\n",
                            "content": {"type": "star", "content": parameter},
                            "end": "</｜DSML｜invoke>\n",
                        }],
                        "separator": "",
                        "at_least_one": true,
                    },
                    {"type": "const_string", "value": "</｜DSML｜tool_calls>"},
                ],
            }})
        );
        // With the thought open, the lead is free text, then the thought's close once or not at
        // all (the call is owed, so the text cannot write the close), then the same block.
        let open = formats::deepseek_v4()
            .grammar(&tools, true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(
            open["format"]["elements"][0],
            value!({"type": "any_text", "excludes": [
                "<｜DSML｜tool_calls>",
                "\n\n<｜DSML｜tool_calls>",
                "</｜DSML｜tool_calls>",
                "<｜DSML｜invoke name=\"",
                "</｜DSML｜invoke>",
                "<｜DSML｜parameter name=\"",
                "</｜DSML｜parameter>",
                "</think>",
            ]})
        );
        assert_eq!(
            open["format"]["elements"][1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        assert_eq!(
            open["format"]["elements"][2]["elements"],
            grammar.payload()["format"]["elements"]
        );
    }

    #[test]
    fn the_json_family_wraps_each_tools_schema_in_the_call_markers() {
        let tools = weather_tools();
        for format in [formats::qwen3(CallSyntax::Json), formats::qwen2_5()] {
            let grammar = format.grammar(&tools, true, false).expect("a grammar");
            let payload = grammar.payload();
            // Both tables say the newline between calls: their calls repeat, the newline allowed
            // after each.
            assert_eq!(payload["format"]["type"], "plus");
            let tags = &payload["format"]["content"]["elements"][0]["elements"];
            let tags = tags.as_array().expect("tags");
            assert_eq!(tags.len(), 3, "a nameless tool has no tag");
            assert_eq!(
                tags[0]["begin"],
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "
            );
            assert_eq!(tags[0]["end"], "}\n</tool_call>");
            assert_eq!(tags[0]["content"]["type"], "json_schema");
            assert!(tags[0]["content"].get("style").is_none());
            assert_eq!(tags[2]["content"]["json_schema"], value!({}));
        }
    }

    #[test]
    fn sarashina_writes_the_list_of_dicts_alone_each_call_named_in_single_quotes() {
        let tools = weather_tools();
        let payload = |required: bool| {
            formats::sarashina()
                .grammar(&tools, required, false)
                .expect("a grammar")
                .payload()
                .to_string()
        };
        // A required call is the list itself; with none required, prose that opens with
        // neither bracket stands beside it.
        let (list, free) = (payload(true), payload(false));
        for tool in tools.iter().filter(|tool| !tool.function.name.is_empty()) {
            // A tool without properties takes a JSON object there, which opens its own brace.
            let opening = format!("{{'name': '{}', 'arguments': ", tool.function.name);
            assert!(list.contains(&opening), "{list}");
            assert!(free.contains(&opening), "{free}");
        }
        assert!(list.contains(r#""value":"}}""#), "{list}");
        assert!(!list.contains(r"[^\\s\\[{]"), "{list}");
        assert!(free.contains(r"[^\\s\\[{]"), "{free}");
    }

    #[test]
    fn xlam_writes_the_list_alone_each_call_named_and_its_arguments_by_the_schema() {
        // The recorded outputs: `[` first, `{"name": "NAME", "arguments": {...}}` with a space
        // after each colon and comma, `, ` between calls, `]` last and nothing after it. The table
        // has no thought, so the thought's state changes nothing.
        let tools = weather_tools();
        let payload = formats::xlam()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let call = |name: &str, parameters: Value| {
            value!({"type": "sequence", "elements": [
                {
                    "type": "const_string",
                    "value": format!("{{\"name\": \"{name}\", \"arguments\": "),
                },
                {"type": "json_schema", "json_schema": parameters},
                {"type": "const_string", "value": "}"},
            ]})
        };
        let one_call = value!({"type": "or", "elements": tools
            .iter()
            .filter(|tool| !tool.function.name.is_empty())
            .map(|tool| call(&tool.function.name, tool.function.parameters_schema().clone()))
            .collect::<Vec<_>>()});
        assert_eq!(
            payload,
            value!({"format": {"type": "sequence", "elements": [
                {"type": "const_string", "value": "["},
                one_call,
                {"type": "star", "content": {"type": "sequence", "elements": [
                    {"type": "const_string", "value": ", "},
                    one_call,
                ]}},
                {"type": "const_string", "value": "]"},
            ]}})
        );
        assert_eq!(
            formats::xlam()
                .grammar(&tools, true, true)
                .expect("a grammar")
                .payload(),
            payload
        );
    }

    #[test]
    fn xlam_without_a_required_call_writes_the_list_or_prose_without_a_bracket() {
        let tools = weather_tools();
        let list = formats::xlam()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .to_json();
        let either = formats::xlam()
            .grammar(&tools, false, false)
            .expect("a grammar")
            .to_json();
        assert_eq!(
            either,
            value!({"type": "or", "elements": [
                {"type": "sequence", "elements": [
                    {"type": "regex", "pattern": "\\s*[^\\s\\[]"},
                    {"type": "any_text", "excludes": []},
                ]},
                list,
            ]})
        );
    }

    #[test]
    fn inkling_derives_the_tag_the_gateway_hand_writes_today() {
        // The old crate's `InklingParser::build_structural_tag`: one trigger, the call marker; per
        // named tool a tag from the marker and `{"name":"NAME","args":` to `}<|end_message|>`
        // around the tool's schema; `at_least_one` as asked. The messages before the call (a
        // thought, the template's empty answer, the tool's name before the marker) are free text,
        // so the recorded thinking turn stays writable, and a call in the first message is
        // constrained too. The same tag with the thought open.
        let tools = weather_tools();
        let payload = formats::inkling()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let schema = value!({"type": "object", "properties": {"city": {"type": "string"}}});
        let per_tool = |name: &str, schema: &Value| {
            value!({
                "type": "tag",
                "begin": format!("<|content_invoke_tool_json|>{{\"name\":\"{name}\",\"args\":"),
                "content": {"type": "json_schema", "json_schema": schema},
                "end": "}<|end_message|>",
            })
        };
        assert_eq!(
            payload,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<|content_invoke_tool_json|>"],
                "tags": [
                    per_tool("get_weather", &schema),
                    per_tool("lookup", &schema),
                    per_tool("ping", &value!({})),
                ],
                "at_least_one": true,
            }})
        );
        assert_eq!(
            formats::inkling()
                .grammar(&tools, false, true)
                .expect("a grammar")
                .payload()["format"]["at_least_one"],
            false
        );
        assert_eq!(
            formats::inkling().grammar(&tools, true, true),
            formats::inkling().grammar(&tools, true, false)
        );
    }

    #[test]
    fn a_kind_said_again_inside_a_body_is_no_close_of_the_thought() {
        // A table whose turn starts in the frame between its messages: the thought and the
        // answer open from the frame on their kinds' markers and close into the space between
        // the messages, from where the next message opens. The family reads a kind said again
        // inside a body as the kind, so the table has the rows between the bodies too; to the
        // derivation they are no close and no way in: the thought's markers, its close and its
        // message are the same with the rows and without them. A thought that closes into the
        // text after it, in a table whose turn starts in that text, keeps that close.
        let frame = |name: &str| {
            Format::new(name)
                .terminal("thinking", "<t>")
                .terminal("text", "<a>")
                .terminal("end", "<e>")
                .terminal("next", "<n>")
                .state("frame", Emits::Wrapper)
                .state("thought", Emits::Reasoning)
                .state("answer", Emits::Content)
                .state("ended", Emits::Wrapper)
                .transition("frame", "thinking", "thought")
                .transition("frame", "text", "answer")
                .transition("thought", "end", "ended")
                .transition("answer", "end", "ended")
                .transition("ended", "next", "frame")
        };
        let plain = frame("messages");
        let restated = frame("messages, kinds said again")
            .transition("thought", "text", "answer")
            .transition("thought", "thinking", "thought")
            .transition("answer", "thinking", "thought")
            .transition("answer", "text", "answer");
        for format in [&plain, &restated] {
            format.validate().expect("a sound table");
            assert_eq!(format.thought_markers(1), Some(("<t>", vec!["<e>"])));
            assert_eq!(format.close_of(1), Some(("<e>", 3)));
            assert_eq!(format.close_of(2), Some(("<e>", 3)));
            assert_eq!(
                format.thought_message().map(|thought| thought.to_json()),
                Some(value!({
                    "type": "tag",
                    "begin": "<t>",
                    "content": {"type": "any_text", "excludes": ["<t>", "<a>", "<e>", "<n>"]},
                    "end": "<e><n>",
                }))
            );
        }
        assert!(
            restated.is_kind_switch(1, 1, 2),
            "the answer's marker inside the thought"
        );
        assert!(
            restated.is_kind_switch(2, 0, 1),
            "the thought's opener inside the answer"
        );
        assert!(!restated.is_kind_switch(1, 2, 3), "the message's close");
        for format in [&plain, &restated] {
            assert_eq!(
                format.path(1, 2),
                Some(vec!["<e>", "<n>", "<a>"]),
                "the way from the thought into the answer is through the message's close"
            );
        }
        assert!(
            !restated.is_kind_switch(0, 1, 2),
            "the kind said where the message starts"
        );
        let after = Format::new("text after the thought")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .state("start", Emits::Content)
            .state("thought", Emits::Reasoning)
            .state("text", Emits::Content)
            .transition("start", "think_open", "thought")
            .transition("start", "think_close", "text")
            .transition("thought", "think_close", "text");
        assert!(!after.is_kind_switch(1, 1, 2), "the thought's close");
        assert_eq!(after.thought_markers(1), Some(("<t>", vec!["</t>"])));
    }

    #[test]
    fn llama_nemotron_derives_one_tag_around_the_list_of_calls() {
        // No hand-written tag to pin to: the gateway's older parsers have none for this syntax.
        // One tag: `<TOOLCALL>` begins it, xLAM's list of the tools' calls is its content and
        // `</TOOLCALL>` ends it. With the thought open, the tag follows a prefix of free text
        // without the call's markers, the thought's own still writable.
        let tools = weather_tools();
        let payload = formats::llama_nemotron()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let list = formats::xlam()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .to_json();
        assert_eq!(
            payload,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<TOOLCALL>"],
                "tags": [{
                    "type": "tag",
                    "begin": "<TOOLCALL>",
                    "content": list,
                    "end": "</TOOLCALL>",
                }],
                "at_least_one": true,
            }})
        );
        let open = formats::llama_nemotron()
            .grammar(&tools, true, true)
            .expect("a grammar");
        // The call is owed: the thought's close leaves the text and follows it, once or not at
        // all.
        let close = Grammar::Optional(Box::new(Grammar::ConstString("</think>".to_string())));
        assert!(matches!(
            &open,
            Grammar::Sequence(parts)
                if parts.len() == 3
                    && matches!(&parts[0], Grammar::AnyText { excludes }
                        if excludes.contains(&"<TOOLCALL>".to_string())
                            && excludes.contains(&"</TOOLCALL>".to_string())
                            && !excludes.contains(&"<think>".to_string())
                            && excludes.last().is_some_and(|last| last == "</think>"))
                    && parts[1] == close
        ));
    }

    #[test]
    fn mistral_list_derives_one_tag_behind_the_marker_that_its_own_bracket_ends() {
        // The Mistral list: `[TOOL_CALLS]` opens the region and the turn ends it, so the tag is
        // the marker, xLAM's list of the tools' calls, and the list's own `]` as the end: the
        // further calls make the content unbounded, and the engines refuse an unbounded content
        // behind an empty end (`Grammar::check`). A bare list would be content to this table,
        // which starts in content.
        let tools = weather_tools();
        let grammar = formats::mistral()
            .grammar(&tools, true, false)
            .expect("a grammar");
        grammar.check().expect("a tag the engines take");
        let mut list = formats::xlam()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .to_json();
        let bracket = list["elements"]
            .as_array_mut()
            .expect("the list's elements")
            .pop()
            .expect("the list's close");
        assert_eq!(bracket, value!({"type": "const_string", "value": "]"}));
        assert_eq!(
            grammar.payload(),
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["[TOOL_CALLS]"],
                "tags": [{
                    "type": "tag",
                    "begin": "[TOOL_CALLS]",
                    "content": list,
                    "end": "]",
                }],
                "at_least_one": true,
            }})
        );
        // One call: no further calls, so the content is bounded, and the `]` still ends the tag.
        let one = formats::mistral()
            .grammar_for(
                &tools,
                Options {
                    at_least_one: true,
                    one_call: true,
                    ..Options::default()
                },
            )
            .expect("a grammar");
        one.check().expect("a tag the engines take");
        assert_eq!(one.payload()["format"]["tags"][0]["end"], value!("]"));
        assert_eq!(one.payload()["format"]["stop_after_first"], value!(true));
    }

    #[test]
    fn a_tag_whose_content_may_grow_without_bound_needs_an_end() {
        // The engines' rule: an unbounded content (a repetition, free text, tags) behind an empty
        // end is refused; a bounded one (a JSON value, the v13 table's tags) may end with nothing.
        let object = Grammar::JsonSchema {
            schema: Arc::new(value!({"type": "object"})),
            style: None,
            excludes: Vec::new(),
            whitespace: Whitespace::Free,
        };
        let grows = Grammar::Sequence(vec![
            Grammar::ConstString("[".to_string()),
            Grammar::Star(Box::new(object.clone())),
        ]);
        let tagged = |content: Grammar, end: Bound| Grammar::TriggeredTags {
            triggers: vec!["<c>".to_string()],
            tags: vec![Tag::bounded("<c>", content, end)],
            at_least_one: true,
            stop_after_first: false,
        };
        assert_eq!(
            tagged(grows.clone(), Bound::Text(String::new())).check(),
            Err("the tag that begins with \"<c>\" has a content of any length and no end to stop it"
                .to_string())
        );
        assert_eq!(
            tagged(grows.clone(), Bound::Texts(vec![String::new(), String::new()])).check(),
            Err("the tag that begins with \"<c>\" has a content of any length and no end to stop it"
                .to_string())
        );
        assert_eq!(
            tagged(grows.clone(), Bound::Text("]".to_string())).check(),
            Ok(())
        );
        assert_eq!(
            tagged(grows, Bound::Texts(vec![String::new(), "]".to_string()])).check(),
            Ok(())
        );
        assert_eq!(tagged(object, Bound::Text(String::new())).check(), Ok(()));
        // The rule reaches a tag inside another's content.
        let inner = Grammar::Tag(Tag::new(
            "<i>",
            Grammar::AnyText {
                excludes: Vec::new(),
            },
            "",
        ));
        assert!(Grammar::Tag(Tag::new("<o>", inner, "</o>"))
            .check()
            .is_err());
    }

    #[test]
    fn mistral_derives_a_tag_per_tool_from_the_opener_to_the_arguments_object() {
        // No hand-written tag to pin to: the gateway's older `mistral` parser reads Mistral 7B
        // v0.3's `[TOOL_CALLS][{…}]` list, another syntax. Per named tool, `[TOOL_CALLS]`, the
        // name and `[ARGS]` begin the tag, the tool's schema is its content, and nothing ends it:
        // the template writes no closing marker, so the object ends the tag and the next opener
        // or the end of the turn follows. Mistral's prompt never leaves the thought open, and the
        // tag with it open is the same tag after a prefix of free text.
        let tools = weather_tools();
        let payload = formats::mistral_v13()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let schema = value!({"type": "object", "properties": {"city": {"type": "string"}}});
        let per_tool = |name: &str, schema: &Value| {
            value!({
                "type": "tag",
                "begin": format!("[TOOL_CALLS]{name}[ARGS]"),
                "content": {"type": "json_schema", "json_schema": schema},
                "end": "",
            })
        };
        // The table says its template writes nothing between two calls: required calls stand back
        // to back.
        assert_eq!(
            payload,
            value!({"format": {
                "type": "tags_with_separator",
                "tags": [
                    per_tool("get_weather", &schema),
                    per_tool("lookup", &schema),
                    per_tool("ping", &value!({})),
                ],
                "separator": "",
                "at_least_one": true,
            }})
        );
        // The free text keeps the thought's opener, and the arguments marker too: `[ARGS]`
        // opens no call without `[TOOL_CALLS]` before it, which the text cannot write. The call
        // is owed: the thought's close leaves the text and follows it, once or not at all.
        let open = formats::mistral_v13()
            .grammar(&tools, true, true)
            .expect("a grammar");
        let close = Grammar::Optional(Box::new(Grammar::ConstString("[/THINK]".to_string())));
        assert!(matches!(
            &open,
            Grammar::Sequence(parts)
                if parts.len() == 3
                    && matches!(&parts[0], Grammar::AnyText { excludes }
                        if excludes.contains(&"[TOOL_CALLS]".to_string())
                            && !excludes.contains(&"[ARGS]".to_string())
                            && !excludes.contains(&"[THINK]".to_string())
                            && excludes.last().is_some_and(|last| last == "[/THINK]"))
                    && parts[1] == close
        ));
    }

    #[test]
    fn no_named_tool_and_no_calls_give_none() {
        let tools = weather_tools();
        assert!(formats::glm().grammar(&[], true, false).is_none());
        assert!(formats::glm()
            .grammar(&[tool("", None, value!({}))], true, false)
            .is_none());
        assert!(formats::plain().grammar(&tools, true, false).is_none());
    }

    #[test]
    fn kimi_k3_derives_the_tag_the_gateway_hand_writes_today() {
        // The old crate's `KimiK3Parser::build_structural_tag`: one tag per way into the block
        // of calls (from the turn itself, after the thought's close, after the answer's close),
        // each the same `plus` of an `or` of the tools' calls, closed by the block's close, with
        // the opener and the two closes as triggers.
        let tools = weather_tools();
        let payload = formats::kimi_k3()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let format = &payload["format"];
        assert_eq!(format["type"], "triggered_tags");
        assert_eq!(
            format["triggers"],
            value!([
                "<|open|>tools<|sep|>",
                "<|close|>think<|sep|>",
                "<|close|>response<|sep|>"
            ])
        );
        assert_eq!(format["at_least_one"], true);
        let tags = format["tags"].as_array().expect("three ways in");
        assert_eq!(
            tags.iter().map(|tag| &tag["begin"]).collect::<Vec<_>>(),
            [
                "<|open|>tools<|sep|>",
                "<|close|>think<|sep|><|open|>tools<|sep|>",
                "<|close|>response<|sep|><|open|>tools<|sep|>",
            ]
        );
        for tag in tags {
            assert_eq!(tag["end"], "<|close|>tools<|sep|>");
            assert_eq!(tag["content"], tags[0]["content"]);
        }
        assert_eq!(tags[0]["content"]["type"], "plus");
        let calls = tags[0]["content"]["content"]["elements"]
            .as_array()
            .expect("one call per named tool");
        assert_eq!(calls.len(), 3, "a nameless tool has no call");
        assert_eq!(
            calls[0]["elements"][0]["value"],
            "<|open|>call tool=\"get_weather\" index=\""
        );
        // In `auto` (`at_least_one: false`), free text already admits `<|close|>think<|sep|>` and
        // `<|close|>response<|sep|>`; only `<|open|>tools<|sep|>` triggers the grammar so a normal
        // response can end without being forced into a tool call block.
        assert_eq!(
            formats::kimi_k3().grammar(&tools, false, true),
            formats::kimi_k3().grammar(&tools, false, false)
        );
        for one_call in [false, true] {
            let auto_payload = formats::kimi_k3()
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: false,
                        reasoning_open: false,
                        thought_closed: false,
                        one_call,
                        start: GrammarStart::Unknown,
                    },
                )
                .expect("a grammar")
                .payload();
            let auto_format = &auto_payload["format"];
            assert_eq!(auto_format["at_least_one"], false);
            assert_eq!(
                auto_format["stop_after_first"],
                if one_call { value!(true) } else { Value::Null }
            );
            assert_eq!(auto_format["triggers"], value!(["<|open|>tools<|sep|>"]));
            let auto_tags = auto_format["tags"].as_array().expect("one auto tag");
            assert_eq!(auto_tags.len(), 1);
            assert_eq!(auto_tags[0]["begin"], "<|open|>tools<|sep|>");
            assert_eq!(
                auto_tags[0]["end"],
                if one_call {
                    "<|close|>tools<|sep|><|close|>message<|sep|>"
                } else {
                    "<|close|>tools<|sep|>"
                }
            );
        }
    }

    /// The tag for one call to one of `tools`.
    fn one_call(
        format: &Format,
        tools: &[Tool],
        at_least_one: bool,
        reasoning_open: bool,
    ) -> Value {
        format
            .grammar_for(
                tools,
                Options {
                    at_least_one,
                    reasoning_open,
                    thought_closed: false,
                    one_call: true,
                    start: GrammarStart::Unknown,
                },
            )
            .expect("a grammar")
            .payload()
    }

    /// `payload` with `stop_after_first` set on the node at `pointer`.
    fn stopping_at(mut payload: Value, pointer: &str) -> Value {
        payload.pointer_mut(pointer).expect("the node")["stop_after_first"] = Value::Bool(true);
        payload
    }

    /// `payload` with the call owed, or not, on the node at `pointer`.
    fn owed_at(mut payload: Value, pointer: &str, owed: bool) -> Value {
        payload.pointer_mut(pointer).expect("the node")["at_least_one"] = Value::Bool(owed);
        payload
    }

    #[test]
    fn one_call_is_the_qwen3_tag_stopping_after_the_first() {
        // A named function, or `parallel_tool_calls: false`: one tag per named tool, as for any
        // number of calls, and the tags stop after the first. A stop token ends the turn, so
        // nothing follows the call's close.
        let schema = value!({"type": "object", "properties": {"city": {"type": "string"}}});
        let per_tool = |name: &str, schema: &Value| {
            value!({
                "type": "tag",
                "begin": format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": "),
                "content": {"type": "json_schema", "json_schema": schema},
                "end": "}\n</tool_call>",
            })
        };
        assert_eq!(
            one_call(
                &formats::qwen3(CallSyntax::Json),
                &weather_tools(),
                true,
                false
            ),
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<tool_call>"],
                "tags": [
                    per_tool("get_weather", &schema),
                    per_tool("lookup", &schema),
                    per_tool("ping", &value!({})),
                ],
                "at_least_one": true,
                "stop_after_first": true,
            }})
        );
    }

    #[test]
    fn one_call_stops_glm_and_gemma4_after_the_first_and_changes_nothing_else() {
        // Each call is a tag of its own and a stop token ends the turn: the tags of a free choice,
        // stopping after the first, with the call optional or owed and with the thought open or
        // not (the prefix is the same). Several required calls, pinned above and in `gemma`, are
        // not those tags: these tables say what their templates write between two calls, so
        // those stand back to back.
        let tools = weather_tools();
        for format in [formats::glm(), formats::gemma4(), formats::iquest()] {
            for at_least_one in [true, false] {
                let many = format
                    .grammar(&tools, false, false)
                    .expect("a grammar")
                    .payload();
                assert_eq!(
                    one_call(&format, &tools, at_least_one, false),
                    stopping_at(owed_at(many, "/format", at_least_one), "/format"),
                    "{}",
                    format.name()
                );
                let open = format
                    .grammar(&tools, false, true)
                    .expect("a grammar")
                    .payload();
                let calls = "/format/elements/1";
                let stopping = stopping_at(owed_at(open, calls, at_least_one), calls);
                // Before a call the request owes, the thought's close stands between the prefix
                // and the tags, once or not at all: the prefix and the close of several owed
                // calls, then those tags.
                let expected = if at_least_one {
                    let mut owed = format
                        .grammar(&tools, true, true)
                        .expect("a grammar")
                        .payload();
                    owed["format"]["elements"][2] = stopping["format"]["elements"][1].clone();
                    owed
                } else {
                    stopping
                };
                assert_eq!(
                    one_call(&format, &tools, at_least_one, true),
                    expected,
                    "{}",
                    format.name()
                );
            }
        }
    }

    #[test]
    fn one_call_in_a_block_of_invokes_is_one_invoke_then_the_blocks_close() {
        // MiniMax M2's one block around the turn's calls and DeepSeek V4.1's: the block opens as
        // before, holds one invoke, and closes; the invokes are tags with nothing between them,
        // which stop after the first.
        let tools = weather_tools();
        for (format, block) in [(formats::minimax_m2(), 1), (formats::deepseek_v4_1(), 1)] {
            let many = format
                .grammar(&tools, true, false)
                .expect("a grammar")
                .payload();
            assert_eq!(
                one_call(&format, &tools, true, false),
                stopping_at(many, &format!("/format/elements/{block}")),
                "{}",
                format.name()
            );
        }
        let one = one_call(&formats::minimax_m2(), &tools, true, false);
        assert_eq!(
            one["format"]["elements"][0]["value"],
            "\n<minimax:tool_call>\n"
        );
        assert_eq!(
            one["format"]["elements"][1]["tags"][0]["begin"],
            "<invoke name=\"get_weather\">\n"
        );
        assert_eq!(
            one["format"]["elements"][2]["value"],
            "</minimax:tool_call>"
        );
        // dots3's block around each call: a tag per tool, stopping after the first. Several
        // required calls repeat with the template's newline after each, so the tags to stop are a
        // free choice's, the call owed.
        let dots3 = formats::dots3()
            .grammar(&tools, false, false)
            .expect("a grammar")
            .payload();
        assert_eq!(
            one_call(&formats::dots3(), &tools, true, false),
            stopping_at(owed_at(dots3, "/format", true), "/format")
        );
    }

    #[test]
    fn one_call_in_kimi_k3s_block_holds_one_call_and_ends_the_turn() {
        // Kimi K3 writes its turn's close after the block, and a tag of one call has nothing after
        // it: each way in holds one call, not one or more, and the block's close is followed by
        // the end of the turn.
        let tools = weather_tools();
        let many = formats::kimi_k3()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let one = one_call(&formats::kimi_k3(), &tools, true, false);
        assert_eq!(one["format"]["stop_after_first"], true);
        assert_eq!(one["format"]["triggers"], many["format"]["triggers"]);
        assert_eq!(begins(&one), begins(&many));
        for (tag, before) in one["format"]["tags"]
            .as_array()
            .expect("tags")
            .iter()
            .zip(many["format"]["tags"].as_array().expect("tags"))
        {
            assert_eq!(tag["end"], "<|close|>tools<|sep|><|close|>message<|sep|>");
            assert_eq!(
                tag["content"], before["content"]["content"],
                "one call, no plus"
            );
        }
    }

    #[test]
    fn one_call_is_one_item_of_a_list_and_one_python_call() {
        // xLAM's list holds one call between its brackets, and so do LFM2.5's list and Olmo 3's
        // lines; Hy4's block and MiniMax M3's hold one call each.
        let tools = weather_tools();
        let xlam = one_call(&formats::xlam(), &tools, true, false);
        let elements = xlam["format"]["elements"].as_array().expect("the list");
        assert_eq!(elements.len(), 3, "`[`, one call, `]`");
        assert_eq!(elements[0]["value"], "[");
        assert_eq!(elements[1]["type"], "or");
        assert_eq!(elements[2]["value"], "]");
        assert!(xlam["format"].get("stop_after_first").is_none());
        for format in [formats::lfm2_5(), formats::olmo3()] {
            let one = one_call(&format, &tools, true, false);
            assert_eq!(one["format"]["stop_after_first"], true, "{}", format.name());
            assert_eq!(
                one["format"]["tags"][0]["content"]["type"],
                "or",
                "{}: one call of one of the tools",
                format.name()
            );
        }
        let hy4 = one_call(&formats::hy4(), &tools, true, false);
        assert_eq!(hy4["format"]["stop_after_first"], true);
        assert_ne!(hy4["format"]["tags"][0]["content"]["type"], "plus");
        let m3 = one_call(&formats::minimax_m3(), &tools, true, false);
        let block = &m3["format"]["elements"][1]["elements"][1];
        assert_eq!(
            block["stop_after_first"], true,
            "the block after the thought the tag admits"
        );
        let invokes = &block["tags"][0]["content"];
        assert_eq!(invokes["type"], "tags_with_separator");
        assert_eq!(invokes["at_least_one"], true);
        assert_eq!(invokes["stop_after_first"], true);
    }

    #[test]
    fn without_one_call_every_tag_is_the_one_grammar_gives() {
        let tools = weather_tools();
        for table in [
            formats::Table::Qwen3,
            formats::Table::Qwen3Tagged,
            formats::Table::DeepSeekV4_1,
            formats::Table::DeepSeekV4,
            formats::Table::Hy4,
            formats::Table::HyV3,
            formats::Table::Xlam,
            formats::Table::MinimaxM3,
            formats::Table::KimiK3,
            formats::Table::Inkling,
            formats::Table::Gemma4,
        ] {
            let format = table.format();
            for (at_least_one, reasoning_open) in
                [(true, false), (true, true), (false, false), (false, true)]
            {
                assert_eq!(
                    format.grammar_for(
                        &tools,
                        Options {
                            at_least_one,
                            reasoning_open,
                            thought_closed: false,
                            one_call: false,
                            start: GrammarStart::Unknown,
                        },
                    ),
                    format.grammar(&tools, at_least_one, reasoning_open),
                    "{}",
                    format.name()
                );
            }
        }
    }

    /// The message `output` reads as under `format` after `prompt`, typed by `tools`.
    fn read(format: &Format, tools: &[Tool], prompt: &str, output: &str) -> Value {
        use crate::{
            adapt,
            engine::Engine,
            event::Events,
            input::{EngineFinish, Input},
            parser::Parser as _,
            Declared,
        };
        let mut engine = Engine::new(format.clone(), Declared::of(tools));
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
        engine
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: output,
                    spans: &[],
                },
                &mut out,
            )
            .expect("the output");
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("the end");
        let events = out.into_owned().drain();
        let message = adapt::chat::message(0, &events).message;
        let calls: Vec<Value> = message
            .tool_calls
            .unwrap_or_default()
            .iter()
            .map(|call| {
                let arguments = call.function.arguments.as_deref().unwrap_or("{}");
                value!({
                    "name": call.function.name,
                    "arguments": serde_json::from_str::<Value>(arguments).expect("JSON"),
                })
            })
            .collect();
        value!({
            "content": message.content,
            "reasoning": message.reasoning_content,
            "calls": calls,
        })
    }

    #[test]
    fn a_one_call_tags_sample_reads_back_as_that_call() {
        // Each table's one-call tag written out for a call to `get_weather` (the samples an engine
        // checks against the tags): the table reads it back as that call and nothing else.
        let tools = weather_tools();
        let call = value!({
            "content": null,
            "reasoning": null,
            "calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
        });
        for (format, sample) in [
            (
                formats::qwen3(CallSyntax::Json),
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n\
                 </tool_call>",
            ),
            (
                formats::glm(),
                "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>\
                 </tool_call>",
            ),
            (
                formats::gemma4(),
                "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
            ),
            (
                formats::minimax_m2(),
                "\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter \
                 name=\"city\">Paris</parameter>\n</invoke>\n</minimax:tool_call>",
            ),
        ] {
            assert_eq!(read(&format, &tools, "", sample), call, "{}", format.name());
        }
    }

    /// A JSON answer's schema.
    fn answer_schema() -> Value {
        value!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    }

    /// [`answer_schema`] as a tag keeps it.
    fn shared_schema() -> Arc<Value> {
        Arc::new(answer_schema())
    }

    /// The JSON answer's tag for `format`, as a payload.
    fn answer(format: &Format, reasoning_open: bool) -> Option<Value> {
        format
            .answer_grammar(&shared_schema(), reasoning_open)
            .map(|grammar| grammar.payload())
    }

    /// The answer's node holds the schema its keeper gave it, not a copy: a tag builds its grammar
    /// at every worker start and retry.
    #[test]
    fn an_answer_grammar_shares_the_schema_it_is_given() {
        fn holds(grammar: &Grammar, schema: &Arc<Value>) -> bool {
            match grammar {
                Grammar::JsonSchema { schema: held, .. } => Arc::ptr_eq(held, schema),
                Grammar::Sequence(parts) | Grammar::Or(parts) => {
                    parts.iter().any(|part| holds(part, schema))
                }
                Grammar::Optional(content) | Grammar::Star(content) | Grammar::Plus(content) => {
                    holds(content, schema)
                }
                Grammar::Tag(tag) => holds(&tag.content, schema),
                Grammar::TriggeredTags { tags, .. } | Grammar::TagsWithSeparator { tags, .. } => {
                    tags.iter().any(|tag| holds(&tag.content, schema))
                }
                _ => false,
            }
        }
        let schema = shared_schema();
        for format in [formats::qwen3(CallSyntax::Json), formats::deepseek_v4_1()] {
            let grammar = format
                .answer_grammar(&schema, false)
                .expect("an answer tag");
            assert!(holds(&grammar, &schema), "{}", format.name());
        }
    }

    #[test]
    fn a_json_answer_where_the_output_starts_in_content_is_the_schema_alone() {
        // Qwen3, GLM, Gemma 4 and MiniMax M2 start their output in content and end their turn at
        // a stop token: the answer is the schema and nothing else, the constraint the gateway
        // gives a `json_schema` response today.
        let alone = value!({"format": {"type": "json_schema", "json_schema": answer_schema()}});
        for format in [
            formats::qwen3(CallSyntax::Json),
            formats::glm(),
            formats::gemma4(),
            formats::minimax_m2(),
            formats::deepseek_v4_1(),
            formats::plain(),
        ] {
            assert_eq!(
                answer(&format, false),
                Some(alone.clone()),
                "{}",
                format.name()
            );
        }
    }

    #[test]
    fn with_the_thought_open_and_the_engine_silent_the_answer_is_the_schema_alone() {
        // A forced call takes a prefix of free text with its markers excluded, so the marker the
        // model writes can only open the tag; an answer has no marker, and free text before the
        // schema would let the model write a fence, a note, anything, with the end of the turn
        // masked until a whole JSON follows. So where the engine does not say where it starts
        // the grammar, the answer is the schema alone, as after the reasoning parser's gate,
        // while the forced call keeps its prefix.
        let alone = value!({"format": {"type": "json_schema", "json_schema": answer_schema()}});
        let tools = weather_tools();
        for format in [
            formats::qwen3(CallSyntax::Json),
            formats::glm(),
            formats::gemma4(),
            formats::minimax_m2(),
            formats::deepseek_v4_1(),
        ] {
            assert_eq!(
                answer(&format, true),
                Some(alone.clone()),
                "{}",
                format.name()
            );
            assert_eq!(
                answer(&format, true),
                format
                    .answer_grammar_for(&shared_schema(), true, GrammarStart::AfterReasoning)
                    .map(|grammar| grammar.payload()),
                "{}: as after the gate",
                format.name()
            );
            let call = format
                .grammar(&tools, true, true)
                .expect("a grammar")
                .payload();
            assert_eq!(
                call["format"]["elements"][0]["type"],
                "any_text",
                "{}: the forced call keeps its prefix",
                format.name()
            );
        }
        // A table without a thought has no prefix.
        assert_eq!(
            answer(&formats::plain(), true),
            answer(&formats::plain(), false)
        );
    }

    #[test]
    fn with_the_thought_open_and_engines_of_either_kind_the_answer_keeps_the_prefix() {
        // The engines a request may run on name different starts: one would force the schema
        // from the first token, inside the open thought, the other applies it after its gate,
        // and no one tag fits both. The answer keeps the prefix a call the request does not owe
        // takes, the thought's own markers writable so the model closes it, loosely, as before
        // (the prefix of an owed call cannot write the close, which follows it).
        let schema = value!({"type": "json_schema", "json_schema": answer_schema()});
        let tools = weather_tools();
        for format in [
            formats::qwen3(CallSyntax::Json),
            formats::glm(),
            formats::gemma4(),
            formats::minimax_m2(),
            formats::deepseek_v4_1(),
        ] {
            let call = format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: false,
                        reasoning_open: true,
                        thought_closed: false,
                        one_call: false,
                        start: GrammarStart::Either,
                    },
                )
                .expect("a grammar")
                .payload();
            assert_eq!(
                format
                    .answer_grammar_for(&shared_schema(), true, GrammarStart::Either)
                    .map(|grammar| grammar.payload()),
                Some(value!({"format": {"type": "sequence", "elements": [
                    call["format"]["elements"][0].clone(),
                    schema,
                ]}})),
                "{}",
                format.name()
            );
            assert_eq!(
                call["format"]["elements"][0]["type"],
                "any_text",
                "{}: the prefix of a call that is not owed",
                format.name()
            );
        }
    }

    #[test]
    fn no_answer_tag_begins_with_free_text() {
        // Free text before a schema constrains nothing (the test above): whatever the table,
        // whether the prompt left the thought open, and wherever the engine starts the grammar,
        // an answer's tag never begins with it. Engines of either kind are the one exception,
        // pinned above: the prefix that fits both, loosely, where no other tag does.
        use crate::formats::registry::Table;
        let first = |payload: &Value| -> Value {
            let format = &payload["format"];
            match format["type"].as_str() {
                Some("sequence") => format["elements"][0]["type"].clone(),
                _ => format["type"].clone(),
            }
        };
        for table in Table::ALL {
            let format = table.format();
            for reasoning_open in [false, true] {
                for start in [
                    GrammarStart::Unknown,
                    GrammarStart::AfterReasoning,
                    GrammarStart::FirstToken,
                ] {
                    let Some(grammar) =
                        format.answer_grammar_for(&shared_schema(), reasoning_open, start)
                    else {
                        continue;
                    };
                    assert_ne!(
                        first(&grammar.payload()),
                        "any_text",
                        "{}: thought open {reasoning_open}, start {start:?}",
                        table.name()
                    );
                }
            }
        }
    }

    #[test]
    fn kimi_k3s_answer_is_its_response_region_then_the_end_of_the_turn() {
        // The turn is regions: the answer opens the response region from the turn's own state,
        // and closes it and the turn. The prompt opens the thought, so the answer's way in closes
        // it first, as the block of calls' does.
        let closed = value!({"format": {
            "type": "tag",
            "begin": "<|open|>response<|sep|>",
            "content": {"type": "json_schema", "json_schema": answer_schema()},
            "end": "<|close|>response<|sep|><|close|>message<|sep|>",
        }});
        assert_eq!(answer(&formats::kimi_k3(), false), Some(closed.clone()));
        let mut open = closed;
        open["format"]["begin"] = Value::from("<|close|>think<|sep|><|open|>response<|sep|>");
        assert_eq!(answer(&formats::kimi_k3(), true), Some(open));
    }

    #[test]
    fn inklings_answer_is_a_text_message() {
        // The output starts after the message's opener, where the text marker makes the message
        // the answer, and the message's close ends it. The thought is a message of its own, so
        // the tag admits it first, closed and the next message opened, with the text marker owed
        // after it (the message needs its kind), and leaves the marker to the engine without the
        // thought: one that starts the grammar after its reasoning parser has consumed the
        // model's own marker (the parser hands over there, not at the thought's close, which ends
        // every message), one that starts before the thought writes it. The generation prompt
        // opens no thought; a thought a prompt left open reaches a text message only through the
        // next message's header, which reads calls and is no framing, so it has no answer tag.
        let thought = value!({
            "type": "tag",
            "begin": "<|content_thinking|>",
            "content": {"type": "any_text", "excludes": [
                "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
                "<|message_model|>", "<|content_model_end_sampling|>",
                "<|content_invoke_tool_json|>",
            ]},
            "end": "<|end_message|><|message_model|>",
        });
        let opener = value!({"type": "const_string", "value": "<|content_text|>"});
        assert_eq!(
            answer(&formats::inkling(), false),
            Some(value!({"format": {"type": "sequence", "elements": [
                {"type": "optional", "content": {"type": "or", "elements": [
                    {"type": "sequence", "elements": [thought, opener]},
                    opener,
                ]}},
                {"type": "json_schema", "json_schema": answer_schema()},
                {"type": "const_string", "value": "<|end_message|>"},
            ]}}))
        );
        assert_eq!(answer(&formats::inkling(), true), None);
    }

    #[test]
    fn inklings_answer_writes_the_text_marker_outright_only_from_the_first_token() {
        // Where the engine says it starts the grammar at the first token, the model writes the
        // marker under the grammar, so the tag owes it with or without the thought; after a
        // reasoning parser's gate, or where the engine does not say, the model's own marker may
        // have been consumed before the grammar started, and the tag fits both: the marker owed
        // after the thought, optional on its own.
        let answer_for = |start| {
            formats::inkling()
                .answer_grammar_for(&shared_schema(), false, start)
                .expect("an answer")
                .payload()
        };
        let unknown = answer_for(GrammarStart::Unknown);
        assert_eq!(answer_for(GrammarStart::AfterReasoning), unknown);
        let first = answer_for(GrammarStart::FirstToken);
        let elements = |payload: &Value| payload["format"]["elements"].as_array().cloned();
        let (first, unknown) = (
            elements(&first).expect("a sequence"),
            elements(&unknown).expect("a sequence"),
        );
        assert_eq!(first.len(), 4);
        assert_eq!(unknown.len(), 3);
        let opener = value!({"type": "const_string", "value": "<|content_text|>"});
        assert_eq!(
            first[0]["type"], "optional",
            "the thought the model may write first"
        );
        assert_eq!(first[1], opener, "owed outright from the first token");
        assert_eq!(
            unknown[0],
            value!({"type": "optional", "content": {"type": "or", "elements": [
                {"type": "sequence", "elements": [first[0]["content"].clone(), opener.clone()]},
                opener,
            ]}}),
            "owed after the thought, the engine's to have consumed without it"
        );
        assert_eq!(
            first[2..],
            unknown[1..],
            "the schema and the message's close"
        );
    }

    #[test]
    fn a_table_without_content_has_no_answer_tag_and_a_thought_closing_into_its_own_content_leads_it(
    ) {
        // xLAM's one state reads calls, and its answer is whatever is not a list. MiniMax M3's
        // thought closes into a content state of its own, not where it opened: as for a forced
        // call, the answer admits the thought the model may write first; with the thought open
        // and the engine silent on where it starts, the answer is the schema alone, as for every
        // answer written in the turn's own state.
        assert_eq!(answer(&formats::xlam(), false), None);
        let closed = answer(&formats::minimax_m3(), false).expect("an answer tag");
        assert_eq!(closed["format"]["type"], "sequence");
        assert_eq!(closed["format"]["elements"][0]["type"], "optional");
        assert_eq!(
            closed["format"]["elements"][0]["content"]["elements"][1],
            value!({"type": "const_string", "value": "</mm:think>"})
        );
        assert_eq!(closed["format"]["elements"][1]["type"], "json_schema");
        let open = answer(&formats::minimax_m3(), true).expect("an answer tag");
        assert_eq!(open["format"]["type"], "json_schema", "{open}");
    }

    #[test]
    fn a_json_answers_sample_reads_back_as_that_content_and_no_call() {
        let json = "{\"city\": \"Paris\"}";
        for (format, prompt, sample) in [
            (formats::qwen3(CallSyntax::Json), "", json.to_string()),
            (
                formats::qwen3(CallSyntax::Json),
                "<|im_start|>assistant\n<think>\n",
                format!("Paris, then.\n</think>\n\n{json}"),
            ),
            (formats::gemma4(), "", json.to_string()),
            (
                formats::kimi_k3(),
                "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>",
                format!(
                    "<|close|>think<|sep|><|open|>response<|sep|>{json}<|close|>response<|sep|>\
                     <|close|>message<|sep|>"
                ),
            ),
            (
                formats::inkling(),
                "<|message_model|>",
                format!("<|content_text|>{json}<|end_message|>"),
            ),
        ] {
            let message = read(&format, &[], prompt, &sample);
            assert_eq!(
                message["content"].as_str().map(str::trim),
                Some(json),
                "{}",
                format.name()
            );
            assert_eq!(message["calls"], value!([]), "{}", format.name());
        }
    }

    /// A ChatML turn up to the assistant's opener, the user asking for the weather.
    const CHATML_TURN: &str =
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n";

    #[test]
    fn the_prompts_replay_says_whether_the_thought_is_open_wherever_the_prompt_ends() {
        // Read where the prompt ends, not by whether it ends at the opener: Qwen 3.5's generation
        // prompt opens the thought after the opener, and with thinking off opens and closes it
        // there, as Nemotron 3's does without the newlines; Qwen3 writes its own `<think>`.
        let qwen3_5 = formats::Table::Qwen3Tagged.format();
        assert!(qwen3_5.reasoning_open(&format!("{CHATML_TURN}<think>\n")));
        assert!(!qwen3_5.reasoning_open(&format!("{CHATML_TURN}<think>\n\n</think>\n\n")));
        assert!(!qwen3_5.reasoning_open(&format!("{CHATML_TURN}<think></think>")));
        assert!(!formats::qwen3(CallSyntax::Json).reasoning_open(CHATML_TURN));
        // A thought quoted in an earlier turn moves nothing: the replay starts at the last opener.
        assert!(!qwen3_5.reasoning_open(
            "<|im_start|>user\nWhat is <think>?<|im_end|>\n<|im_start|>assistant\n"
        ));
        // DeepSeek's templates open the thought after `<｜Assistant｜>`, R1's distills with a
        // newline after it; Kimi K3's after its message tag.
        let deepseek = formats::deepseek_v4_1();
        assert!(deepseek.reasoning_open("<｜User｜>Weather in Paris?<｜Assistant｜><think>"));
        assert!(deepseek.reasoning_open("<｜User｜>Weather in Paris?<｜Assistant｜><think>\n"));
        assert!(!deepseek.reasoning_open("<｜User｜>Hi<｜Assistant｜><think>\n\n</think>\n\n"));
        assert!(formats::kimi_k3()
            .reasoning_open("<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>"));
        // A table without a thought never has one open.
        assert!(!formats::qwen2_5().reasoning_open(&format!("{CHATML_TURN}<think>\n")));
    }

    #[test]
    fn a_prompt_left_inside_the_thought_gets_the_prefixed_tag_not_a_refusal() {
        // Where the replay leaves the model in its thought, the forced call follows the prefix,
        // so the model finishes its thought first, and the JSON answer is the schema alone, the
        // engine's own constraint; neither is refused.
        let tools = weather_tools();
        let prompt = format!("{CHATML_TURN}<think>\n");
        for table in [formats::Table::Qwen3Tagged, formats::Table::Qwen3] {
            let format = table.format();
            let reasoning_open = format.reasoning_open(&prompt);
            assert!(reasoning_open, "{table:?}");
            for one_call in [false, true] {
                let call = format
                    .grammar_for(
                        &tools,
                        Options {
                            at_least_one: true,
                            reasoning_open,
                            thought_closed: false,
                            one_call,
                            start: GrammarStart::Unknown,
                        },
                    )
                    .expect("a tag")
                    .payload();
                assert_eq!(call["format"]["type"], "sequence", "{table:?}");
                assert_eq!(call["format"]["elements"][0]["type"], "any_text");
            }
            let answer = answer(&format, reasoning_open).expect("an answer");
            assert_eq!(answer["format"]["type"], "json_schema", "{table:?}");
        }
        let deepseek = formats::deepseek_v4_1();
        let reasoning_open = deepseek.reasoning_open("<｜User｜>q<｜Assistant｜><think>\n");
        let call = deepseek
            .grammar(&tools, true, reasoning_open)
            .expect("a tag")
            .payload();
        assert_eq!(call["format"]["elements"][0]["type"], "any_text");
    }

    #[test]
    fn where_the_engine_starts_the_grammar_decides_what_precedes_the_answer_and_the_calls() {
        // DeepSeek V4's template leaves the model inside its thought. An engine that does not say
        // where it starts gets the prefix of free text, the thought's own markers writable and
        // nothing owed at its end; one that starts after its reasoning parser has seen the close
        // gets the schema alone and the bare block of calls, as its own server forces them; one
        // that starts at the first token gets the thought as a tag closed by `</think>` and then
        // the schema or the calls, so free text cannot run on after the close.
        let format = formats::deepseek_v4();
        let reasoning_open =
            format.reasoning_open("<｜User｜>Weather in Paris?<｜Assistant｜><think>");
        assert!(reasoning_open);
        let tools = weather_tools();
        let schema = value!({"type": "json_schema", "json_schema": answer_schema()});
        let answer_for = |start| {
            format
                .answer_grammar_for(&shared_schema(), reasoning_open, start)
                .expect("an answer")
                .payload()
        };
        let calls_for = |start| {
            format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open,
                        thought_closed: false,
                        one_call: false,
                        start,
                    },
                )
                .expect("a tag")
                .payload()
        };
        // Where the engine does not say where it starts, the answer is the schema alone, as
        // after the gate: a free-text prefix would let the answer run on unconstrained, where a
        // forced call's prefix still takes it, its markers excluded from the free text.
        assert_eq!(
            answer_for(GrammarStart::Unknown),
            value!({"format": schema}),
            "the schema alone where the engine does not say"
        );
        assert_eq!(
            calls_for(GrammarStart::Unknown)["format"]["elements"][0]["type"],
            "any_text"
        );
        assert_eq!(
            answer_for(GrammarStart::AfterReasoning),
            value!({"format": schema}),
            "after the reasoning parser's gate the schema stands alone"
        );
        // The bare block at the gate: its opener first, no free text before it.
        let bare = calls_for(GrammarStart::AfterReasoning);
        assert_eq!(
            bare["format"]["elements"][0]["type"], "const_string",
            "{bare}"
        );
        assert!(
            bare["format"]["elements"][0]["value"]
                .as_str()
                .is_some_and(|opener| opener.contains("tool_calls")),
            "{bare}"
        );
        let first = answer_for(GrammarStart::FirstToken);
        assert_eq!(first["format"]["type"], "sequence");
        let thought = &first["format"]["elements"][0];
        assert_eq!(thought["type"], "tag");
        assert_eq!(thought["begin"], "");
        assert_eq!(thought["end"], "</think>");
        assert_eq!(thought["content"]["type"], "any_text");
        let excludes = thought["content"]["excludes"]
            .as_array()
            .expect("excludes")
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert!(excludes.contains(&"</think>"), "{excludes:?}");
        assert!(excludes.contains(&"<think>"), "{excludes:?}");
        assert_eq!(first["format"]["elements"][1], schema);
        let first_calls = calls_for(GrammarStart::FirstToken);
        assert_eq!(first_calls["format"]["elements"][0], *thought);
        assert_eq!(
            first_calls["format"]["elements"][1], bare["format"],
            "the calls after the closed thought are the bare block"
        );
        // A table whose answer is a region of its own (Kimi K3's response) enters it from the
        // thought with the thought's close first; after the gate the engine has consumed that
        // close, and the tag starts with the way into the answer, so the model is not made to
        // spell the close into its answer.
        let kimi = formats::kimi_k3();
        let prompt = "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>";
        assert!(kimi.reasoning_open(prompt));
        let close = "<|close|>think<|sep|>";
        let unknown = kimi
            .answer_grammar_for(&shared_schema(), true, GrammarStart::Unknown)
            .expect("an answer")
            .payload();
        let begin = unknown["format"]["begin"].as_str().expect("a tag");
        assert!(begin.starts_with(close), "{begin}");
        let gated = kimi
            .answer_grammar_for(&shared_schema(), true, GrammarStart::AfterReasoning)
            .expect("an answer")
            .payload();
        let gated_begin = gated["format"]["begin"].as_str().expect("a tag");
        assert_eq!(gated_begin, &begin[close.len()..]);
        assert_eq!(gated["format"]["content"], unknown["format"]["content"]);
        assert_eq!(gated["format"]["end"], unknown["format"]["end"]);
        // From the first token the engine runs the grammar with the model inside its thought:
        // the thought, closed by its own marker, comes first, and the answer's tag follows as it
        // does after the gate, the close consumed, so the model thinks before it answers and is
        // not made to spell the close.
        let first = kimi
            .answer_grammar_for(&shared_schema(), true, GrammarStart::FirstToken)
            .expect("an answer")
            .payload();
        assert_eq!(first["format"]["type"], "sequence", "{first}");
        assert_eq!(first["format"]["elements"][0]["type"], "tag");
        assert_eq!(first["format"]["elements"][0]["begin"], "");
        assert_eq!(first["format"]["elements"][0]["end"], close);
        assert_eq!(first["format"]["elements"][1], gated["format"]);
        // The forced calls the same way: Kimi K3's block has its own ways in, so the tag takes no
        // prefix when the engine does not say or starts after the gate, and the closed thought
        // still leads it from the first token.
        let calls_for = |start| {
            kimi.grammar_for(
                &tools,
                Options {
                    at_least_one: true,
                    reasoning_open: true,
                    thought_closed: false,
                    one_call: false,
                    start,
                },
            )
            .expect("a tag")
            .payload()
        };
        let unknown_calls = calls_for(GrammarStart::Unknown);
        assert_eq!(calls_for(GrammarStart::AfterReasoning), unknown_calls);
        let first_calls = calls_for(GrammarStart::FirstToken);
        assert_eq!(first_calls["format"]["type"], "sequence", "{first_calls}");
        assert_eq!(
            first_calls["format"]["elements"][0],
            first["format"]["elements"][0]
        );
        assert_eq!(
            first_calls["format"]["elements"][1],
            unknown_calls["format"]
        );
        // A table whose turn closes the thought itself takes no prefix, whatever the start.
        let closed = formats::minimax_m3();
        assert!(!closed.reasoning_open("]~b]ai\n"));
        for start in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::FirstToken,
        ] {
            assert_eq!(
                closed.answer_grammar_for(&shared_schema(), false, start),
                closed.answer_grammar(&shared_schema(), false),
                "{start:?}"
            );
        }
    }

    #[test]
    fn the_replay_agrees_with_where_the_engine_starts_the_output() {
        // The engine replays the same walk: the output is reasoning exactly where the replay says
        // the thought is open.
        for (format, prompt) in [
            (
                formats::Table::Qwen3Tagged.format(),
                format!("{CHATML_TURN}<think>\n"),
            ),
            (
                formats::Table::Qwen3Tagged.format(),
                format!("{CHATML_TURN}<think>\n\n</think>\n\n"),
            ),
            (formats::qwen3(CallSyntax::Json), CHATML_TURN.to_string()),
            (
                formats::deepseek_v4_1(),
                "<｜User｜>q<｜Assistant｜><think>".to_string(),
            ),
            (
                formats::kimi_k3(),
                "<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>".to_string(),
            ),
            (formats::inkling(), "<|message_model|>".to_string()),
        ] {
            let read = read(&format, &[], &prompt, "Paris.");
            assert_eq!(
                read["reasoning"].is_string(),
                format.reasoning_open(&prompt),
                "{}: {prompt:?}",
                format.name()
            );
        }
    }

    /// A table whose template writes a thought before every call and answer: `<think>` blocks
    /// and `<tool_call>` blocks of JSON calls, everything else content, the turn's thought first.
    fn thinking_first() -> Format {
        qwen3_rows().thinks_first()
    }

    /// Qwen3's rows alone: neither the property nor the registry table's layout (whose newlines
    /// after the thought's close would stand before the calls), as a control.
    fn qwen3_rows() -> Format {
        Format::new("qwen3_rows")
            .terminal("think_open", "<think>")
            .terminal("think_close", "</think>")
            .terminal("call_open", "<tool_call>")
            .terminal("call_close", "</tool_call>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("call", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "call_open", "call")
            .transition("call", "call_close", "content")
            .calls(CallSyntax::Json)
    }

    /// The thought a table that thinks first writes before a tag, as a payload node.
    fn thought_node(excludes: Value) -> Value {
        value!({
            "type": "tag",
            "begin": "<think>",
            "content": {"type": "any_text", "excludes": excludes},
            "end": "</think>",
        })
    }

    #[test]
    fn a_table_that_thinks_first_writes_the_thought_before_the_call() {
        // The template writes a thought before every call, so the forced call's tag does too
        // when the prompt has not opened it: the thought's opener, text that writes no marker, its
        // close, then the call the table's syntax writes. With the thought open, the prefix as for
        // any table; nothing is owed there, as an engine that runs a reasoning parser has read the
        // thought's close before the grammar starts.
        let tools = weather_tools();
        let format = thinking_first();
        let excludes = value!(["<think>", "</think>", "<tool_call>", "</tool_call>"]);
        let plain = qwen3_rows();
        for one_call in [false, true] {
            let options = Options {
                at_least_one: true,
                reasoning_open: false,
                thought_closed: false,
                one_call,
                start: GrammarStart::Unknown,
            };
            let calls = plain
                .grammar_for(&tools, options)
                .expect("a grammar")
                .to_json();
            assert_eq!(
                format
                    .grammar_for(&tools, options)
                    .expect("a grammar")
                    .payload(),
                value!({"format": {"type": "sequence", "elements": [
                    thought_node(excludes.clone()),
                    calls,
                ]}})
            );
        }
        assert_eq!(
            format.grammar(&tools, true, true),
            plain.grammar(&tools, true, true)
        );
        // The same rows without the property give the tag alone.
        assert_eq!(
            plain
                .grammar(&tools, true, false)
                .expect("a grammar")
                .payload()["format"]["type"],
            "triggered_tags"
        );
    }

    #[test]
    fn a_table_that_thinks_first_writes_the_thought_before_the_answer() {
        // The answer where the output starts in content: the thought, then the schema. With the
        // thought open, the prefix and the schema, as for any table.
        let format = thinking_first();
        let schema = value!({"type": "json_schema", "json_schema": answer_schema()});
        assert_eq!(
            answer(&format, false),
            Some(value!({"format": {"type": "sequence", "elements": [
                thought_node(value!(["<think>", "</think>", "<tool_call>", "</tool_call>"])),
                schema,
            ]}}))
        );
        assert_eq!(
            answer(&format, true),
            answer(&formats::qwen3(CallSyntax::Json), true)
        );
    }

    #[test]
    fn a_turn_of_regions_that_thinks_first_closes_the_thought_then_goes_in() {
        // Kimi K3's regions, thinking first: the thought is written whole, and the block of
        // calls and the answer are entered from where its close leaves the engine, the turn's
        // own state, as Kimi K3's prompt does not open the thought here.
        let tools = weather_tools();
        let format = formats::kimi_k3().thinks_first();
        let calls = format
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(calls["format"]["type"], "sequence");
        assert_eq!(
            calls["format"]["elements"][0]["begin"],
            "<|open|>think<|sep|>"
        );
        assert_eq!(
            calls["format"]["elements"][0]["end"],
            "<|close|>think<|sep|>"
        );
        assert_eq!(
            calls["format"]["elements"][1],
            formats::kimi_k3()
                .grammar(&tools, true, false)
                .expect("a grammar")
                .to_json()
        );
        let answer = answer(&format, false).expect("an answer");
        assert_eq!(
            answer["format"]["elements"][1]["begin"],
            "<|open|>response<|sep|>"
        );
        // With the prompt's thought open, Kimi K3's tags as they are.
        assert_eq!(
            format.grammar(&tools, true, true),
            formats::kimi_k3().grammar(&tools, true, true)
        );
    }

    #[test]
    fn a_thought_written_first_opens_where_the_output_starts() {
        // The thought opens from a message's header, not from the turn's own state where the
        // output starts: no lead the table has writes it first there, so the tags give `None`
        // rather than a thought the model could not open.
        let tools = weather_tools();
        let headed = Format::new("headed")
            .terminal("start", "<|start|>")
            .terminal("think", "<|think|>")
            .terminal("end", "<|end|>")
            .terminal("calls_open", "<|calls|>")
            .terminal("calls_close", "<|/calls|>")
            .terminal("call_open", "<|call|>")
            .terminal("call_close", "<|/call|>")
            .state("between", Emits::Wrapper)
            .state("header", Emits::Wrapper)
            .state("reasoning", Emits::Reasoning)
            .state("calls", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .transition("between", "start", "header")
            .transition("header", "think", "reasoning")
            .transition("reasoning", "end", "header")
            .transition("header", "calls_open", "calls")
            .transition("calls", "call_open", "call")
            .transition("call", "call_close", "calls")
            .transition("calls", "calls_close", "header")
            .calls(CallSyntax::Attributed(AttributedTags::XTML));
        assert!(headed.grammar(&tools, true, false).is_some());
        assert!(headed
            .clone()
            .thinks_first()
            .grammar(&tools, true, false)
            .is_none());
        assert_eq!(
            headed.clone().thinks_first().grammar(&tools, true, true),
            headed.grammar(&tools, true, true)
        );
    }

    #[test]
    fn a_forced_call_after_the_thoughts_close_begins_with_what_the_template_writes_there() {
        // Seed-OSS's template writes a newline after the thought's close before every call, and
        // its table carries that part of its layout. Where the grammar starts after the close
        // (after the gate of the engine's reasoning parser, with the prompt's thought closed or
        // open; after the thought a free-text prefix or a tag of the thought wrote), the calls'
        // tag begins with it, so the call's marker is not the grammar's first text: an engine
        // that takes a marker the model rehearses inside its thought for the thought's end cannot
        // start the forced call there once the marker cannot start the grammar (smg-lab #845).
        // With the thought closed, at the first token or where the engine does not say (the
        // grammar may then start at the turn's own start), the calls at once, as before; an
        // answer's tag keeps the schema alone; a table without a layout is as it was.
        let tools = weather_tools();
        let format = formats::seed_oss();
        let calls_for = |reasoning_open, start| {
            format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open,
                        thought_closed: false,
                        one_call: true,
                        start,
                    },
                )
                .expect("a tag")
                .payload()
        };
        let newline = value!({"type": "const_string", "value": "\n"});
        let gated = calls_for(false, GrammarStart::AfterReasoning);
        assert_eq!(gated["format"]["type"], "sequence", "{gated}");
        assert_eq!(gated["format"]["elements"][0], newline);
        let calls = &gated["format"]["elements"][1];
        assert_eq!(calls["type"], "triggered_tags");
        assert_eq!(calls["at_least_one"], true);
        assert_eq!(calls["stop_after_first"], true);
        assert_eq!(
            calls["tags"][0]["begin"],
            "<seed:tool_call>\n<function=get_weather>\n"
        );
        for start in [GrammarStart::FirstToken, GrammarStart::Unknown] {
            assert_eq!(
                calls_for(false, start)["format"],
                *calls,
                "{start:?}: the calls at once, as before"
            );
        }
        assert_eq!(calls_for(true, GrammarStart::AfterReasoning), gated);
        let closed = calls_for(true, GrammarStart::FirstToken);
        assert_eq!(closed["format"]["elements"][0]["type"], "tag");
        assert_eq!(closed["format"]["elements"][0]["end"], "</seed:think>");
        assert_eq!(closed["format"]["elements"][1], newline);
        assert_eq!(closed["format"]["elements"][2], *calls);
        let unknown = calls_for(true, GrammarStart::Unknown);
        assert_eq!(unknown["format"]["elements"][0]["type"], "any_text");
        assert_eq!(
            unknown["format"]["elements"][1],
            value!({"type": "optional", "content": {
                "type": "const_string",
                "value": "</seed:think>",
            }})
        );
        assert_eq!(unknown["format"]["elements"][2], newline);
        assert_eq!(unknown["format"]["elements"][3], *calls);
        // The tag for any number of calls the same way, and the `auto` tag (no call owed). Several
        // required calls repeat with the newline the table says between two, and no other text.
        for (at_least_one, one_call, calls) in [
            (true, false, "plus"),
            (false, false, "triggered_tags"),
            (false, true, "triggered_tags"),
        ] {
            let tag = format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one,
                        reasoning_open: false,
                        thought_closed: false,
                        one_call,
                        start: GrammarStart::AfterReasoning,
                    },
                )
                .expect("a tag")
                .payload();
            assert_eq!(tag["format"]["elements"][0], newline, "{tag}");
            assert_eq!(tag["format"]["elements"][1]["type"], calls);
        }
        // The answer: the schema alone after the gate, the engine's own constraint.
        for start in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::FirstToken,
        ] {
            let answer = format
                .answer_grammar_for(&shared_schema(), false, start)
                .expect("an answer")
                .payload();
            assert_eq!(
                answer["format"]["type"], "json_schema",
                "{start:?}: {answer}"
            );
        }
        // A table that leaves the thought to the model with a bare-close row (MiniMax M3's rows)
        // and a layout: the thought or the bare close carry the after-text where the model writes
        // them, and after the gate, which has read one of the two, the after-text stands once
        // before the calls.
        let left = formats::minimax_m3().with_layout(Layout {
            thought: Some(Message {
                before: "".into(),
                after: "\n".into(),
                stops: false,
                close: Some("</mm:think>".into()),
            }),
            ..Layout::default()
        });
        let left_for = |start| {
            left.grammar_for(
                &tools,
                Options {
                    at_least_one: true,
                    reasoning_open: false,
                    thought_closed: false,
                    one_call: true,
                    start,
                },
            )
            .expect("a tag")
            .payload()
        };
        let unknown = left_for(GrammarStart::Unknown);
        let choices = &unknown["format"]["elements"][0]["content"]["elements"];
        assert_eq!(choices[0]["type"], "sequence", "{unknown}");
        assert_eq!(choices[0]["elements"][0]["begin"], "<mm:think>");
        assert_eq!(choices[0]["elements"][1], newline);
        assert_eq!(
            choices[1]["elements"],
            value!([{"type": "const_string", "value": "</mm:think>"}, newline])
        );
        assert_eq!(
            unknown["format"]["elements"].as_array().map(Vec::len),
            Some(2)
        );
        assert_eq!(left_for(GrammarStart::FirstToken), unknown);
        let gated = left_for(GrammarStart::AfterReasoning);
        let choices = &gated["format"]["elements"][0]["content"]["elements"];
        assert_eq!(choices[0]["begin"], "<mm:think>", "{gated}");
        assert_eq!(
            choices[1],
            value!({"type": "const_string", "value": "</mm:think>"})
        );
        assert_eq!(gated["format"]["elements"][1], newline);
        assert_eq!(
            gated["format"]["elements"][2],
            unknown["format"]["elements"][1]
        );
        // Without a layout the shape is the one it was, whatever the start.
        for start in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::FirstToken,
        ] {
            assert_eq!(
                formats::minimax_m3().grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open: false,
                        thought_closed: false,
                        one_call: false,
                        start,
                    },
                ),
                formats::minimax_m3().grammar(&tools, true, false),
                "{start:?}"
            );
        }
        // A table without a layout: the calls at once at every start, as before.
        let plain = qwen3_rows();
        for start in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::FirstToken,
        ] {
            let tag = plain
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open: false,
                        thought_closed: false,
                        one_call: true,
                        start,
                    },
                )
                .expect("a tag")
                .payload();
            assert_eq!(tag["format"]["type"], "triggered_tags", "{start:?}");
        }
    }

    #[test]
    fn a_thought_the_model_may_write_first_is_admitted_before_a_forced_call() {
        // MiniMax M3 leaves the thought to the model: a row from the turn's start opens it and
        // another closes an empty one. A forced call, written at once, would take the thought
        // away, so the tag admits the thought, or the bare close, or nothing, before the block.
        // A table whose prompt opens the thought (GLM) adds nothing; neither does the open thought,
        // whose prefix the tag takes instead.
        let tools = weather_tools();
        let closed = formats::minimax_m3()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let first = &closed["format"]["elements"][0];
        assert_eq!(first["type"], "optional");
        assert_eq!(first["content"]["type"], "or");
        let choices = first["content"]["elements"]
            .as_array()
            .expect("two choices");
        assert_eq!(choices[0]["type"], "tag");
        assert_eq!(choices[0]["begin"], "<mm:think>");
        assert_eq!(choices[0]["end"], "</mm:think>");
        assert_eq!(
            choices[1],
            value!({"type": "const_string", "value": "</mm:think>"})
        );
        assert_eq!(
            closed["format"]["elements"][1]["elements"][1]["at_least_one"],
            true
        );
        let open = formats::minimax_m3()
            .grammar(&tools, true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(open["format"]["elements"][0]["type"], "any_text");
        assert_eq!(
            open["format"]["elements"][1],
            value!({"type": "optional", "content": {
                "type": "const_string",
                "value": "</mm:think>",
            }})
        );
        assert_eq!(
            open["format"]["elements"][2],
            closed["format"]["elements"][1]
        );
        let glm = formats::glm()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(glm["format"]["type"], "tags_with_separator");
    }

    /// The four places an engine may start a grammar at.
    const STARTS: [GrammarStart; 4] = [
        GrammarStart::Unknown,
        GrammarStart::Either,
        GrammarStart::AfterReasoning,
        GrammarStart::FirstToken,
    ];

    /// What MiniMax M3's tags admit first where the thought is the model's: the thought, or the
    /// bare close of an empty one, or nothing.
    fn the_thought_the_model_may_write() -> Value {
        value!({
            "type": "optional",
            "content": {"type": "or", "elements": [
                {
                    "type": "tag",
                    "begin": "<mm:think>",
                    "content": {"type": "any_text", "excludes": [
                        "<mm:think>", "</mm:think>", "<tool_call>", "</tool_call>",
                        "<invoke name=\"", "</invoke>", "]<]minimax[>["
                    ]},
                    "end": "</mm:think>"
                },
                {"type": "const_string", "value": "</mm:think>"}
            ]}
        })
    }

    #[test]
    fn a_prompt_that_ends_with_the_close_reads_closed_where_the_thought_is_the_models() {
        // MiniMax M3's template leaves the thought to the model and writes nothing after the
        // close: a generation prompt that ends with the close (thinking switched off) closed the
        // thought in the model's place. One with no marker did not, nor did one that opened it.
        let format = formats::minimax_m3();
        let turn = "]~b]user\nhi[e~[\n]~b]ai\n";
        let closed = format!("{turn}</mm:think>");
        assert!(format.thought_closed(&closed));
        assert!(!format.reasoning_open(&closed));
        assert!(!format.thought_closed(turn));
        assert!(!format.reasoning_open(turn));
        let open = format!("{turn}<mm:think>");
        assert!(!format.thought_closed(&open));
        assert!(format.reasoning_open(&open));
    }

    #[test]
    fn a_forced_call_starts_at_once_on_a_prompt_that_closed_the_thought() {
        // The prompt closed the thought in the model's place: a forced call, named or required,
        // is the block alone on every start, with no thought and no second close before it. A
        // tag that offered the thought again could hold the model there until its tokens ran out.
        let tools = weather_tools();
        let format = formats::minimax_m3();
        for start in STARTS {
            for one_call in [true, false] {
                let tag = |thought_closed: bool| {
                    format
                        .grammar_for(
                            &tools,
                            Options {
                                at_least_one: true,
                                reasoning_open: false,
                                thought_closed,
                                one_call,
                                start,
                            },
                        )
                        .expect("a grammar")
                        .payload()
                };
                let (closed, unmarked) = (tag(true), tag(false));
                assert_eq!(
                    unmarked["format"]["elements"][0],
                    the_thought_the_model_may_write(),
                    "{start:?} {one_call}"
                );
                assert_eq!(
                    closed["format"], unmarked["format"]["elements"][1],
                    "{start:?} {one_call}"
                );
            }
        }
    }

    #[test]
    fn a_forced_call_starts_at_once_where_the_closed_prompt_wrote_the_text_after_the_close() {
        // The two rows of MiniMax M3 under a layout that writes a newline after the close, a
        // table outside the registry: the rule reads the rows. The prompt that closed the
        // thought wrote the newline too, and a forced call is the block alone on every start:
        // the tag writes no thought, no second close and no second newline.
        let tools = weather_tools();
        let format = formats::minimax_m3().with_layout(Layout {
            thought: Some(Message {
                before: "".into(),
                after: "\n".into(),
                stops: false,
                close: Some("</mm:think>".into()),
            }),
            ..Layout::default()
        });
        let turn = "]~b]user\nhi[e~[\n]~b]ai\n";
        assert!(format.thought_closed(&format!("{turn}</mm:think>\n")));
        assert!(!format.thought_closed(&format!("{turn}</mm:think>")));
        let tag = |thought_closed: bool, start: GrammarStart| {
            format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open: false,
                        thought_closed,
                        one_call: true,
                        start,
                    },
                )
                .expect("a grammar")
                .payload()
        };
        // With no marker the thought or the bare close come first, each with its newline, and
        // the block follows.
        let unmarked = tag(false, GrammarStart::Unknown);
        assert_eq!(unmarked["format"]["elements"][0]["type"], "optional");
        assert_eq!(
            unmarked["format"]["elements"].as_array().map(Vec::len),
            Some(2)
        );
        for start in STARTS {
            assert_eq!(
                tag(true, start)["format"],
                unmarked["format"]["elements"][1],
                "{start:?}"
            );
        }
    }

    #[test]
    fn a_prompt_with_no_marker_and_the_auto_tag_keep_the_thought_the_model_may_write() {
        // The bound of the rule above. A prompt with no marker (the template's adaptive default)
        // admits the thought before a forced call, a required one and a JSON answer, on every
        // start. Under `auto` no call is forced, so the tag is the same whether or not the prompt
        // closed the thought. A JSON answer's tag takes no closed reading at all: it admits the
        // thought on a prompt that closed it as on one with no marker.
        let tools = weather_tools();
        let format = formats::minimax_m3();
        let schema = Arc::new(value!({"type": "object"}));
        let lead = the_thought_the_model_may_write();
        for start in STARTS {
            let tag = |at_least_one: bool, one_call: bool, thought_closed: bool| {
                format
                    .grammar_for(
                        &tools,
                        Options {
                            at_least_one,
                            reasoning_open: false,
                            thought_closed,
                            one_call,
                            start,
                        },
                    )
                    .expect("a grammar")
                    .payload()
            };
            for (at_least_one, one_call) in
                [(true, true), (true, false), (false, true), (false, false)]
            {
                let unmarked = tag(at_least_one, one_call, false);
                assert_eq!(unmarked["format"]["type"], "sequence", "{start:?}");
                assert_eq!(
                    unmarked["format"]["elements"][0], lead,
                    "{start:?} {at_least_one} {one_call}"
                );
                if !at_least_one {
                    assert_eq!(tag(false, one_call, true), unmarked, "{start:?} {one_call}");
                }
            }
            let answer = format
                .answer_grammar_for(&schema, false, start)
                .expect("a grammar")
                .payload();
            assert_eq!(answer["format"]["elements"][0], lead, "{start:?}");
            assert_eq!(
                answer["format"]["elements"][1]["type"], "json_schema",
                "{start:?}"
            );
        }
    }

    /// The reach of the rule over the whole registry: which tables leave the thought to the
    /// model, which prompts read closed that the layout's text after the close did not say so
    /// of, and which tags the closed reading changes. The rule is by rows; the table is named
    /// here as a gate on purpose: a table registered with the two rows changes its forced call
    /// with them, and whoever adds it names it here.
    #[test]
    fn only_a_forced_call_of_a_table_that_leaves_the_thought_to_the_model_starts_at_once() {
        use crate::formats::registry::Table;
        let tools = weather_tools();
        let turn = "the turn the prompt opened\n";
        let (mut leaves, mut reads_closed) = (Vec::new(), Vec::new());
        for table in Table::ALL {
            let (name, format) = (table.name(), table.format());
            let thought = format.layout().and_then(|layout| layout.thought.as_ref());
            // What the template writes after the thought's close, and the reading that text
            // alone gives: closed where the prompt ends with the close and the text.
            let after = format.around(|layout| layout.thought.as_ref()).1;
            // The close of gpt-oss and of Beam ends every message of the conversation, so the
            // close and the text after it at a prompt's end say nothing of the thought: the table
            // reads no prompt closed (`docs/tables.md`).
            let ends_every_message = matches!(name, "gpt_oss" | "beam");
            let by_the_layout = |prompt: &str| {
                let close = thought.and_then(|thought| thought.close.as_deref());
                !ends_every_message
                    && !after.is_empty()
                    && close.is_some_and(|close| {
                        prompt
                            .strip_suffix(after)
                            .is_some_and(|before| before.ends_with(close))
                    })
            };
            let left = format.close_left_to_the_model();
            if left.is_some() {
                leaves.push(name);
            }
            // A prompt with no marker, one that opened the thought, and one that ends with each
            // of the thought's closes, bare and with the layout's text after it.
            let mut prompts = vec![turn.to_string()];
            let markers = format
                .state_emitting(Emits::Reasoning)
                .and_then(|reasoning| format.thought_markers(reasoning));
            if let Some((open, closes)) = markers {
                prompts.push(format!("{turn}{open}"));
                for close in closes {
                    prompts.push(format!("{turn}{close}"));
                    prompts.push(format!("{turn}{close}{after}"));
                }
            }
            for prompt in &prompts {
                if format.thought_closed(prompt) == by_the_layout(prompt) {
                    continue;
                }
                // The one reading the rows of a table add: the bare close of a table that
                // leaves the thought to the model and writes nothing after it.
                assert!(format.thought_closed(prompt), "{name}: {prompt:?}");
                assert!(after.is_empty(), "{name}: {prompt:?}");
                assert!(
                    left.is_some_and(|close| prompt.ends_with(close)),
                    "{name}: {prompt:?}"
                );
                if !reads_closed.contains(&name) {
                    reads_closed.push(name);
                }
            }
            for start in STARTS {
                for (at_least_one, one_call) in
                    [(true, true), (true, false), (false, true), (false, false)]
                {
                    let tag = |thought_closed: bool| {
                        format
                            .grammar_for(
                                &tools,
                                Options {
                                    at_least_one,
                                    reasoning_open: false,
                                    thought_closed,
                                    one_call,
                                    start,
                                },
                            )
                            .map(|grammar| grammar.payload())
                    };
                    let (closed, unmarked) = (tag(true), tag(false));
                    let cell = format!("{name}, {start:?}, forced {at_least_one}, {one_call}");
                    if left.is_some() && at_least_one {
                        // The forced call of a prompt read closed is what follows the thought
                        // the tag of a prompt with no marker admits first: the block alone.
                        let (closed, unmarked) = (closed.expect(&cell), unmarked.expect(&cell));
                        assert_eq!(
                            unmarked["format"]["elements"][0]["type"], "optional",
                            "{cell}"
                        );
                        assert_eq!(
                            closed["format"], unmarked["format"]["elements"][1],
                            "{cell}"
                        );
                    } else if after.is_empty() {
                        // Nothing else reads the closed prompt where the template writes
                        // nothing after the close: the `auto` tag of a table that leaves the
                        // thought to the model, and every tag of a table that does not.
                        assert_eq!(closed, unmarked, "{cell}");
                    }
                }
            }
        }
        assert_eq!(leaves, ["minimax_m3"]);
        assert_eq!(reads_closed, leaves);
    }

    #[test]
    fn minimax_m3_forced_call_samples_read_back_with_the_thought() {
        // What the tag admits is what the table reads: the thought, the bare close of an empty
        // one, or nothing, then the block with the separator before every tag.
        let tools = weather_tools();
        let block = "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\
                     ]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n\
                     ]<]minimax[>[</tool_call>";
        // The block without the separator before its opener, as the grammar forced it until now.
        let bare = &block["]<]minimax[>[".len()..];
        for (before, block, reasoning) in [
            (
                "<mm:think>Paris it is.</mm:think>",
                block,
                value!("Paris it is."),
            ),
            ("</mm:think>", block, Value::Null),
            ("", block, Value::Null),
            (
                "<mm:think>Paris it is.</mm:think>",
                bare,
                value!("Paris it is."),
            ),
            ("", bare, Value::Null),
        ] {
            let read_back = read(
                &formats::minimax_m3(),
                &tools,
                "",
                &format!("{before}{block}"),
            );
            assert_eq!(read_back["reasoning"], reasoning, "{before:?}");
            assert_eq!(
                read_back["calls"],
                value!([{"name": "get_weather", "arguments": {"city": "Paris"}}]),
                "{before:?}"
            );
        }
    }

    #[test]
    fn a_thought_first_samples_read_back_as_the_thought_and_the_call() {
        let tools = weather_tools();
        let sample = "<think>Paris it is.</think><tool_call>\n{\"name\": \"get_weather\", \
                      \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        assert_eq!(
            read(&thinking_first(), &tools, "", sample),
            value!({
                "content": null,
                "reasoning": "Paris it is.",
                "calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
            })
        );
    }

    /// A table spelled as a response template's fields read, on abstract tags: the text outside
    /// every field is framing; a thought between `<t>` and `</t>`; an answer after `<a>` that
    /// `</a>` closes, or the stop token `<s>`, whose row comes first; and calls of JSON between
    /// `<c>` and `</c>`.
    fn framed() -> Format {
        Format::new("framed")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .terminal("answer_open", "<a>")
            .terminal("answer_close", "</a>")
            .terminal("stop", "<s>")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "think_open", "reasoning")
            .transition("reasoning", "think_close", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "stop", "outside")
            .transition("content", "answer_close", "outside")
            .transition("outside", "call_open", "call")
            .transition("call", "call_close", "outside")
            .calls(CallSyntax::Json)
            .framing("outside")
            .stop_tokens(["<s>"])
    }

    #[test]
    fn a_framing_state_holds_no_answer_and_a_stop_token_ends_one() {
        // The answer is the first content state the template keeps, not the framing the turn
        // starts in; a stop token closes it, so the tag ends at the model's stop.
        let schema = answer_schema();
        let json_schema = value!({"type": "json_schema", "json_schema": schema});
        let format = framed();
        assert_eq!(
            answer(&format, false),
            Some(value!({"format": {
                "type": "tag",
                "begin": "<a>",
                "content": json_schema,
                "end": "",
            }}))
        );
        // With the thought open, the way in is its close, then the row into the answer.
        assert_eq!(
            answer(&format, true).map(|payload| payload["format"]["begin"].clone()),
            Some(value!("</t><a>"))
        );
        // Without the stop token, the answer's own close ends it.
        let format = Format::new("framed")
            .terminal("answer_open", "<a>")
            .terminal("answer_close", "</a>")
            .state("outside", Emits::Content)
            .state("content", Emits::Content)
            .transition("outside", "answer_open", "content")
            .transition("content", "answer_close", "outside")
            .framing("outside");
        assert_eq!(
            answer(&format, false).map(|payload| payload["format"]["end"].clone()),
            Some(value!("</a>"))
        );
        let json = "{\"city\": \"Paris\"}";
        let message = read(&framed(), &[], "", &format!("<a>{json}"));
        assert_eq!(message["content"], value!(json));
        assert_eq!(message["calls"], value!([]));
    }

    #[test]
    fn a_regions_close_and_a_ways_step_are_never_a_stop_token() {
        // The stop row out of the answer comes first in the table, but a tag cannot write the
        // stop token: the region's close is the answer's own, and no path steps on the token.
        let format = framed();
        let content = format.answer_state().expect("an answer state");
        let written = format.written_close(content);
        let region = format
            .region(content, |state| format.is_call_state(state), written)
            .expect("the answer's region");
        assert_eq!((region.open, region.close), ("<a>", "</a>"));
        assert_eq!(format.close_of(content), Some(("</a>", 0)));
        assert_eq!(
            format.path(content, 3),
            Some(vec!["</a>", "<c>"]),
            "out through the answer's close and the framing, not the stop token"
        );
        assert!(format.stopped(content));
        assert!(!format.stopped(1));
    }

    /// Several calls owed on a prompt that opened the answer, in a table whose calls sit in a
    /// block: the block's close leaves the model in no answer, so the answer's close stands once
    /// ahead and the opener of a block is the tag's one trigger, which holds a later block as
    /// the first. With the answer's close as the one trigger, a later block was free text to
    /// the tag and calls to the table. One call ends the turn behind its block: its tag keeps
    /// the answer's close as its trigger.
    #[test]
    fn a_later_block_of_calls_owed_from_inside_the_answer_is_held_by_the_tag() {
        use crate::formats::registry::Table;
        fn triggered(node: &Value) -> Option<&Value> {
            match node {
                Value::Object(map) if map.get("type") == Some(&Value::from("triggered_tags")) => {
                    Some(node)
                }
                Value::Object(map) => map.values().find_map(triggered),
                Value::Array(nodes) => nodes.iter().find_map(triggered),
                _ => None,
            }
        }
        let tools = weather_tools();
        let mut reached = Vec::new();
        for table in Table::ALL {
            let (name, format) = (table.name(), table.format());
            let markers = format.call_markers();
            let block = markers.as_ref().and_then(|markers| markers.block.as_ref());
            let answer = format.answer_state().filter(|&state| state != 0);
            let (Some(answer), Some(block)) = (answer, block) else {
                continue;
            };
            let Some(way) = format.way_in(answer, block.state) else {
                continue;
            };
            if format.opened_call_grammar(&tools, false).is_none() {
                continue;
            }
            let (close, opener) = (way.close.expect("the answer's close"), way.rows[0]);
            for (one_call, trigger) in [(true, close), (false, opener)] {
                let tag = format
                    .opened_call_grammar(&tools, one_call)
                    .unwrap_or_else(|| panic!("{name}: no opened tag"));
                assert!(tag.check().is_ok(), "{name}");
                let payload = tag.payload();
                let node = triggered(&payload["format"])
                    .unwrap_or_else(|| panic!("{name}: no triggered tag"));
                assert_eq!(
                    node["triggers"],
                    Value::from(vec![trigger]),
                    "{name}: {one_call}"
                );
                let begin = node["tags"][0]["begin"].as_str().unwrap_or_default();
                assert!(begin.starts_with(trigger), "{name}: {one_call}: {begin:?}");
            }
            reached.push(name);
        }
        assert_eq!(reached, ["kimi_k3"]);
    }

    /// A call the request owes on a prompt that opened the answer, over the whole registry. A
    /// table with no answer region has no opened tag. Each table with one knows a turn that
    /// replays into the answer; there its opened tag passes its own check, for one call and for
    /// several, and the reader, from inside the answer, reads a text the tag admits as the owed
    /// call with no answer text.
    #[test]
    fn a_call_owed_on_a_prompt_that_opened_the_answer_is_read_from_inside_it() {
        use crate::{engine::Engine, formats::registry::Table, testing};
        // One text a tag admits: the first choice at every node.
        fn sample(node: &Value) -> String {
            let text = |key: &str| node[key].as_str().unwrap_or_default().to_string();
            let each = |key: &str| -> Vec<String> {
                let nodes = node[key].as_array().map(Vec::as_slice).unwrap_or_default();
                nodes.iter().map(sample).collect()
            };
            match node["type"].as_str().unwrap_or_default() {
                "sequence" => each("elements").concat(),
                "or" => each("elements").swap_remove(0),
                "triggered_tags" | "tags_with_separator" => each("tags").swap_remove(0),
                "tag" => {
                    let end = match &node["end"] {
                        Value::Array(ends) => ends[0].as_str().unwrap_or_default().to_string(),
                        end => end.as_str().unwrap_or_default().to_string(),
                    };
                    format!("{}{}{end}", text("begin"), sample(&node["content"]))
                }
                "const_string" => text("value"),
                "json_schema" => "{\"city\":\"Paris\"}".to_string(),
                "any_text" | "optional" | "star" => String::new(),
                "plus" => sample(&node["content"]),
                // The patterns a call tag of these tables holds: a call's index, a parameter's name.
                "regex" => match text("pattern").as_str() {
                    "[1-9][0-9]*" => "1".to_string(),
                    "[^\"]+" => "city".to_string(),
                    other => panic!("a pattern this sample does not know: {other}"),
                },
                other => panic!("a node this sample does not know: {other}"),
            }
        }
        let tools = weather_tools();
        let mut reached = Vec::new();
        for table in Table::ALL {
            let (name, format) = (table.name(), table.format());
            let Some(content) = format.answer_state().filter(|&state| state != 0) else {
                assert!(format.opened_call_grammar(&tools, true).is_none(), "{name}");
                continue;
            };
            let way = format.way_in(0, content).expect("a way into the answer");
            let (opener, before_it) = way.rows.split_last().expect("an opener");
            let before = format.around(|layout| layout.answer.as_ref()).0;
            let way = format!("{}{before}{opener}", before_it.concat());
            let turns = match format.turn_texts() {
                turns if turns.is_empty() => vec![""],
                turns => turns,
            };
            let prompt = turns
                .iter()
                .map(|turn| format!("{turn}{way}"))
                .find(|prompt| format.answer_opened(prompt))
                .unwrap_or_else(|| panic!("{name}: no turn replays into the answer"));
            for one_call in [true, false] {
                let tag = format
                    .opened_call_grammar(&tools, one_call)
                    .unwrap_or_else(|| panic!("{name}: no opened tag"));
                assert!(tag.check().is_ok(), "{name}");
                let text = sample(&tag.payload()["format"]);
                let mut engine = Engine::new(format.clone(), testing::weather_declared());
                let said = testing::said(&testing::drive(&mut engine, &prompt, &[text.as_str()]));
                let called: Vec<String> =
                    said.calls.iter().map(|call| call.0.to_string()).collect();
                assert_eq!(called, ["get_weather"], "{name}: {text:?}");
                assert_eq!(said.content, "", "{name}: {text:?}");
            }
            reached.push(name);
        }
        assert_eq!(
            reached,
            [
                "kimi_k3",
                "inkling",
                "inkling2",
                "muse_spark",
                "gpt_oss",
                "beam"
            ]
        );
    }

    /// The reach of a prompt that opened the answer, over the whole registry. The tables that
    /// write the answer in a region of its own are named here as a gate on purpose: a table
    /// registered with such a region changes the JSON answer of a prompt that ends inside it,
    /// and whoever adds it names it here. Each knows a turn that replays into the answer with
    /// the way in behind it. For each, the opened grammar is the schema first and then what
    /// ends the answer, where the grammar of a prompt that opened no answer writes the way in
    /// again whatever the engine's start. The other side: the turn alone is not inside the
    /// answer, and a table with no such region says no of its turns and has no opened grammar.
    #[test]
    fn a_prompt_that_opened_the_answer_owes_the_schema_and_its_end_alone() {
        use crate::formats::registry::Table;
        let schema = shared_schema();
        let (mut regions, mut alone) = (Vec::new(), Vec::new());
        for table in Table::ALL {
            let (name, format) = (table.name(), table.format());
            let turns = match format.turn_texts() {
                turns if turns.is_empty() => vec![""],
                turns => turns,
            };
            for turn in &turns {
                assert!(!format.answer_opened(turn), "{name}: the turn alone");
            }
            let Some(content) = format.answer_state().filter(|&state| state != 0) else {
                assert!(format.opened_answer_grammar(&schema).is_none(), "{name}");
                continue;
            };
            regions.push(name);
            // The way in as the grammar of a prompt that opened no answer begins.
            let way = format.way_in(0, content).expect("a way into the answer");
            let (opener, rows) = way.rows.split_last().expect("an opener");
            let before = format.around(|layout| layout.answer.as_ref()).0;
            let way = format!("{}{before}{opener}", rows.concat());
            assert!(
                turns
                    .iter()
                    .any(|turn| format.answer_opened(&format!("{turn}{way}"))),
                "{name}: no turn the table knows replays into the answer with the way in"
            );
            for start in [
                GrammarStart::FirstToken,
                GrammarStart::AfterReasoning,
                GrammarStart::Unknown,
                GrammarStart::Either,
            ] {
                let unopened = format
                    .answer_grammar_for(&schema, false, start)
                    .expect("a grammar");
                assert!(unopened.payload_text().contains(&way), "{name} {start:?}");
            }
            let grammar = format
                .opened_answer_grammar(&schema)
                .expect("an opened grammar");
            assert!(!grammar.payload_text().contains(&way), "{name}");
            match &grammar {
                Grammar::JsonSchema { .. } => alone.push(name),
                Grammar::Sequence(parts) => assert!(
                    matches!(
                        parts.as_slice(),
                        [Grammar::JsonSchema { .. }, Grammar::ConstString(_)]
                    ),
                    "{name}: {}",
                    grammar.payload_text()
                ),
                other => panic!("{name}: {}", other.payload_text()),
            }
        }
        assert_eq!(
            regions,
            [
                "kimi_k3",
                "inkling",
                "inkling2",
                "muse_spark",
                "gpt_oss",
                "beam"
            ]
        );
        // An answer that ends at the model's stop with nothing after it: the schema alone.
        assert_eq!(alone, ["muse_spark"]);
        let kimi = formats::kimi_k3().opened_answer_grammar(&schema);
        assert_eq!(
            kimi.map(|grammar| grammar.payload()),
            Some(value!({"format": {"type": "sequence", "elements": [
                {"type": "json_schema", "json_schema": *schema},
                {"type": "const_string",
                 "value": "<|close|>response<|sep|><|close|>message<|sep|>"},
            ]}}))
        );
    }

    /// One replay says what the prompt leaves the model inside as the two questions say it
    /// apart, over the whole registry: each turn a table knows, alone, with the thought's opener
    /// behind it and with the way into an answer's region behind it. All three answers are met:
    /// a thought, an answer on each table that writes it in a region of its own, and neither.
    #[test]
    fn one_replay_says_the_thought_and_the_opened_answer_as_the_two_questions_do() {
        use crate::formats::registry::Table;
        let (mut thoughts, mut answers, mut neither) = (0, Vec::new(), 0);
        for table in Table::ALL {
            let (name, format) = (table.name(), table.format());
            let mut written = vec![String::new()];
            let thought = format.state_emitting(Emits::Reasoning);
            if let Some((open, _)) = thought.and_then(|state| format.thought_markers(state)) {
                written.push(open.to_string());
            }
            if let Some(content) = format.answer_state().filter(|&state| state != 0) {
                let way = format.way_in(0, content).expect("a way into the answer");
                let (opener, rows) = way.rows.split_last().expect("an opener");
                let before = format.around(|layout| layout.answer.as_ref()).0;
                written.push(format!("{}{before}{opener}", rows.concat()));
            }
            let turns = match format.turn_texts() {
                turns if turns.is_empty() => vec![""],
                turns => turns,
            };
            for turn in &turns {
                for written in &written {
                    let prompt = format!("{turn}{written}");
                    let apart = (
                        format.reasoning_open(&prompt),
                        format.answer_opened(&prompt),
                    );
                    let said = match apart {
                        (true, false) => Some(Emits::Reasoning),
                        (false, true) => Some(Emits::Content),
                        (false, false) => None,
                        (true, true) => panic!("{name}: two states for {prompt:?}"),
                    };
                    assert_eq!(format.left_inside(&prompt), said, "{name}: {prompt:?}");
                    match said {
                        Some(Emits::Content) if answers.last() != Some(&name) => {
                            answers.push(name);
                        }
                        Some(Emits::Content) => {}
                        Some(_) => thoughts += 1,
                        None => neither += 1,
                    }
                }
            }
        }
        assert!(thoughts > 0 && neither > 0, "{thoughts} {neither}");
        assert_eq!(
            answers,
            [
                "kimi_k3",
                "inkling",
                "inkling2",
                "muse_spark",
                "gpt_oss",
                "beam"
            ]
        );
    }

    /// A thought that closes into framing of its own, a second marker `<n>` that leads on into
    /// the framing the turn starts in, and the answer between `<a>` and `</a>`: the way in from
    /// the thought is all three.
    fn two_markers() -> Format {
        Format::new("two markers")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .terminal("next", "<n>")
            .terminal("answer_open", "<a>")
            .terminal("answer_close", "</a>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("gap", Emits::Content)
            .state("content", Emits::Content)
            .transition("outside", "think_open", "reasoning")
            .transition("reasoning", "think_close", "gap")
            .transition("gap", "next", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "answer_close", "outside")
            .framing("outside")
            .framing("gap")
    }

    #[test]
    fn a_way_in_passes_through_the_framing_between_two_markers() {
        // The thought closes into framing of its own, and a second marker leads on into the
        // framing the turn starts in, from where the answer opens: the way in is all three.
        let format = two_markers();
        assert_eq!(format.validate(), Ok(()));
        assert_eq!(format.path(2, 3), Some(vec!["<n>", "<a>"]));
        assert_eq!(
            answer(&format, true).map(|payload| payload["format"]["begin"].clone()),
            Some(value!("</t><n><a>"))
        );
        let json = "{\"city\": \"Paris\"}";
        let message = read(&format, &[], "<t>", &format!("plan</t><n><a>{json}</a>"));
        assert_eq!(message["content"], value!(json));
        assert_eq!(message["reasoning"], value!("plan"));
    }

    #[test]
    fn a_layouts_text_before_an_answer_stands_before_the_terminal_that_opens_it() {
        // The way in from the open thought is its close and two rows, `<n>` and the answer's
        // opener `<a>`: the layout's text after a thought follows the close, and its text before
        // an answer comes right before `<a>`, not before the first row. With the thought not
        // open, the thought is a message of its own (it closes into the framing between the
        // messages, and `<n>` leads back): the tag admits it first, closed and followed by `<n>`
        // and then the way into the answer, the layout's text and `<a>`, which is owed after the
        // thought and optional on its own.
        let format = two_markers().with_layout(Layout {
            thought: Some(Message {
                after: "\n".into(),
                ..Message::default()
            }),
            answer: Some(Message {
                before: " ".into(),
                ..Message::default()
            }),
            ..Layout::default()
        });
        assert_eq!(
            answer(&format, true).map(|payload| payload["format"]["begin"].clone()),
            Some(value!("</t>\n<n> <a>"))
        );
        let closed = answer(&format, false).expect("an answer tag");
        assert_eq!(closed["format"]["type"], "sequence");
        let first = &closed["format"]["elements"][0];
        assert_eq!(first["type"], "optional");
        let ways = first["content"]["elements"]
            .as_array()
            .expect("the two ways in");
        assert_eq!(ways[0]["elements"][0]["end"], value!("</t>\n<n>"));
        let opener = value!({"type": "const_string", "value": " <a>"});
        assert_eq!(ways[0]["elements"][1], opener, "owed after the thought");
        assert_eq!(ways[1], opener, "optional on its own");
        assert_eq!(closed["format"]["elements"][1]["type"], "json_schema");
    }

    /// A thought the template closes two ways, `<u>` or `<e></t>`, the row on `<u>` first in the
    /// table; `<e>` alone closes the answer; calls of JSON between `<c>` and `</c>`. The template
    /// writes the thought before every call and answer.
    fn closed_two_ways() -> Format {
        Format::new("closed two ways")
            .terminal("think_open", "<t>")
            .terminal("think_close", "<u>")
            .terminal("think_end", "<e></t>")
            .terminal("answer_open", "<a>")
            .terminal("answer_close", "<e>")
            .terminal("call_open", "<c>")
            .terminal("call_close", "</c>")
            .state("outside", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "think_open", "reasoning")
            .transition("reasoning", "think_close", "outside")
            .transition("reasoning", "think_end", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "answer_close", "outside")
            .transition("outside", "call_open", "call")
            .transition("call", "call_close", "outside")
            .calls(CallSyntax::Json)
            .framing("outside")
            .thinks_first()
    }

    #[test]
    fn a_thought_closed_more_than_one_way_is_closed_as_its_layout_says_the_template_writes_it() {
        let format = closed_two_ways();
        assert_eq!(format.validate(), Ok(()));
        let thought_end = |format: &Format| {
            answer(format, false).map(|payload| payload["format"]["elements"][0]["end"].clone())
        };
        // Without a layout that names one, the tags write the first row out of the thought.
        assert_eq!(thought_end(&format), Some(value!("<u>")));
        // The layout names the close the chat template renders: the thought written first ends
        // with it, and with the thought open the way into the answer starts with it.
        let format = format.with_layout(Layout {
            thought: Some(Message {
                close: Some("<e></t>".into()),
                ..Message::default()
            }),
            ..Layout::default()
        });
        assert_eq!(thought_end(&format), Some(value!("<e></t>")));
        assert_eq!(
            answer(&format, true).map(|payload| payload["format"]["begin"].clone()),
            Some(value!("<e></t><a>"))
        );
        // With the thought open, the prefix a forced call takes can write neither of the
        // thought's closes: one of them follows it, or none. `<e>`, which stands inside the one
        // the template renders, stays writable, and no other marker.
        let wrapped = format
            .grammar(&weather_tools(), true, true)
            .expect("a grammar")
            .to_json();
        assert_eq!(
            wrapped["elements"][0],
            value!({"type": "any_text", "excludes": ["<a>", "<c>", "</c>", "<u>", "<e></t>"]})
        );
        assert_eq!(
            wrapped["elements"][1],
            value!({"type": "optional", "content": {"type": "or", "elements": [
                {"type": "const_string", "value": "<u>"},
                {"type": "const_string", "value": "<e></t>"},
            ]}})
        );
        // Either close ends the thought, and `<e>` alone is the thought's text.
        let json = "{\"city\": \"Paris\"}";
        let message = read(&format, &[], "<t>", &format!("plan<e></t><a>{json}<e>"));
        assert_eq!(message["reasoning"], value!("plan"));
        assert_eq!(message["content"], value!(json));
        let message = read(&format, &[], "<t>", "plan<e>more<u><a>x<e>");
        assert_eq!(message["reasoning"], value!("plan<e>more"));
        assert_eq!(message["content"], value!("x"));
    }

    #[test]
    fn an_answer_closed_more_than_one_way_ends_as_its_layout_says_the_template_writes_it() {
        // `closed_two_ways` with its answer closed by `</a>` as well, the row on `<e>` first.
        let format = closed_two_ways().terminal("answer_end", "</a>");
        let format = format.transition("content", "answer_end", "outside");
        assert_eq!(format.validate(), Ok(()));
        let answer_end = |format: &Format| {
            answer(format, false).map(|payload| payload["format"]["elements"][1]["end"].clone())
        };
        // Without a layout that names one, the answer ends with the first row out of it.
        assert_eq!(answer_end(&format), Some(value!("<e>")));
        // The layout names the close the chat template renders, and the answer ends with it.
        let format = format.with_layout(Layout {
            answer: Some(Message {
                close: Some("</a>".into()),
                ..Message::default()
            }),
            ..Layout::default()
        });
        assert_eq!(answer_end(&format), Some(value!("</a>")));
    }

    /// Every node of `payload` of `kind`, depth first.
    fn nodes_of<'v>(payload: &'v Value, kind: &str, out: &mut Vec<&'v Value>) {
        match payload {
            Value::Object(map) => {
                if map.get("type").and_then(Value::as_str) == Some(kind) {
                    out.push(payload);
                }
                for member in map.values() {
                    nodes_of(member, kind, out);
                }
            }
            Value::Array(items) => {
                for item in items {
                    nodes_of(item, kind, out);
                }
            }
            _ => {}
        }
    }

    /// `grammar` with every token written back as its text: each constant string a marker
    /// token cut apart joined again, so a bounded tag compares with the tag without tokens.
    fn unbound(grammar: Grammar) -> Grammar {
        let in_tag = |tag: Tag| Tag {
            content: Box::new(unbound(*tag.content)),
            ..tag
        };
        match grammar {
            Grammar::Token(text) => Grammar::ConstString(text),
            Grammar::Sequence(elements) => {
                let cut = elements.iter().any(|e| matches!(e, Grammar::Token(_)))
                    && elements
                        .iter()
                        .all(|e| matches!(e, Grammar::Token(_) | Grammar::ConstString(_)));
                if cut {
                    let mut text = String::new();
                    for element in elements {
                        if let Grammar::Token(piece) | Grammar::ConstString(piece) = element {
                            text.push_str(&piece);
                        }
                    }
                    return Grammar::ConstString(text);
                }
                Grammar::Sequence(elements.into_iter().map(unbound).collect())
            }
            Grammar::Or(elements) => Grammar::Or(elements.into_iter().map(unbound).collect()),
            Grammar::Optional(content) => Grammar::Optional(Box::new(unbound(*content))),
            Grammar::Star(content) => Grammar::Star(Box::new(unbound(*content))),
            Grammar::Plus(content) => Grammar::Plus(Box::new(unbound(*content))),
            Grammar::Tag(tag) => Grammar::Tag(in_tag(tag)),
            Grammar::TriggeredTags {
                triggers,
                tags,
                at_least_one,
                stop_after_first,
            } => Grammar::TriggeredTags {
                triggers,
                tags: tags.into_iter().map(in_tag).collect(),
                at_least_one,
                stop_after_first,
            },
            Grammar::TagsWithSeparator {
                tags,
                separator,
                at_least_one,
                stop_after_first,
            } => Grammar::TagsWithSeparator {
                tags: tags.into_iter().map(in_tag).collect(),
                separator,
                at_least_one,
                stop_after_first,
            },
            other => other,
        }
    }

    #[test]
    fn a_marker_that_is_one_token_is_written_as_that_token_inside_a_tag() {
        // Gemma 4's string delimiter is one token of its vocabulary: inside each call's tag,
        // every string stands between that token, not its spelling in other tokens; the tag's
        // begin and end, the trigger and the prefix's excludes stay text, as the engines take
        // them. Written back as text, the tag is the one without tokens.
        let tools = weather_tools();
        let plain = formats::gemma4();
        let bounded = formats::gemma4().marker_tokens(["<|\"|>", "<|tool_call>", "<tool_call|>"]);
        // Several required calls stand back to back (the table says its template writes nothing
        // between two calls), so only the tag of a free choice has a trigger.
        for (at_least_one, reasoning_open, one_call, triggers) in [
            (true, false, false, Value::Null),
            (true, true, false, Value::Null),
            (false, false, true, value!(["<|tool_call>"])),
        ] {
            let options = Options {
                at_least_one,
                reasoning_open,
                thought_closed: false,
                one_call,
                start: GrammarStart::Unknown,
            };
            let before = plain.grammar_for(&tools, options).expect("a grammar");
            let after = bounded.grammar_for(&tools, options).expect("a grammar");
            assert_eq!(unbound(after.clone()), before);
            let payload = after.payload();
            let (mut tokens, mut strings) = (Vec::new(), Vec::new());
            nodes_of(&payload, "token", &mut tokens);
            nodes_of(&payload, "const_string", &mut strings);
            assert!(!tokens.is_empty());
            assert!(tokens.iter().all(|token| token["token"] == "<|\"|>"));
            assert!(strings
                .iter()
                .all(|string| !string["value"].as_str().unwrap_or("").contains("<|\"|>")));
            // The case with the thought open owes its call: the prefix, the thought's close,
            // the tags.
            let tags = if reasoning_open {
                &payload["format"]["elements"][2]
            } else {
                &payload["format"]
            };
            assert_eq!(tags["triggers"], triggers);
            assert_eq!(tags["tags"][0]["begin"], "<|tool_call>call:get_weather{");
        }
        // The answer holds no marker, and is the same.
        assert_eq!(answer(&bounded, true), answer(&plain, true));
    }

    #[test]
    fn a_token_inside_a_longer_marker_is_cut_out_of_it() {
        // DeepSeek V4.1's block opener begins with one token, `<｜DSML｜`: the opener, written
        // before the invokes, takes that token and the rest as text; the close, which does not
        // hold it, stays text, and the invokes' tags keep their begins and ends.
        let tools = weather_tools();
        let plain = formats::deepseek_v4_1();
        let bounded = formats::deepseek_v4_1().marker_tokens(["<｜DSML｜"]);
        let grammar = bounded.grammar(&tools, true, false).expect("a grammar");
        assert_eq!(
            Some(unbound(grammar.clone())),
            plain.grammar(&tools, true, false)
        );
        let payload = grammar.payload();
        assert_eq!(
            payload["format"]["elements"][0],
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "\n\n"},
                {"type": "token", "token": "<｜DSML｜"},
                {"type": "const_string", "value": " calls>\n"},
            ]})
        );
        assert_eq!(
            payload["format"]["elements"][2],
            value!({"type": "const_string", "value": "</｜DSML｜ calls>"})
        );
        assert_eq!(
            payload["format"]["elements"][1]["tags"][0]["begin"],
            "<｜DSML｜ invoke name=\"get_weather\">\n"
        );
        // Kimi K3's tags are made of its structural tokens: every argument tag inside a call
        // writes them as tokens, and the block's ways in stay text.
        let kimi = formats::kimi_k3().marker_tokens(["<|open|>", "<|close|>", "<|sep|>"]);
        let grammar = kimi.grammar(&tools, true, true).expect("a grammar");
        assert_eq!(
            Some(unbound(grammar.clone())),
            formats::kimi_k3().grammar(&tools, true, true)
        );
        let payload = grammar.payload();
        let mut tokens = Vec::new();
        nodes_of(&payload, "token", &mut tokens);
        assert!(tokens.iter().any(|token| token["token"] == "<|sep|>"));
        assert_eq!(
            payload["format"]["triggers"],
            value!([
                "<|open|>tools<|sep|>",
                "<|close|>think<|sep|>",
                "<|close|>response<|sep|>"
            ])
        );
    }

    #[test]
    fn the_marker_tokens_are_the_tables_own_the_longest_first() {
        // A token no marker holds is no marker's; the empty text is none; of two, the longer is
        // tried first, so a token inside a longer one never cuts it.
        let format = formats::kimi_k3().marker_tokens([
            "<|sep|>",
            "hello",
            "",
            "<|open|>",
            "<|close|>message<|sep|>",
            "<|sep|>",
        ]);
        assert_eq!(
            format.marker_token_texts(),
            ["<|close|>message<|sep|>", "<|open|>", "<|sep|>"]
        );
        assert!(formats::kimi_k3().marker_token_texts().is_empty());
        // The syntax's own tags count: Gemma 4's string delimiter is no terminal.
        assert_eq!(
            formats::gemma4()
                .marker_tokens(["<|\"|>"])
                .marker_token_texts(),
            ["<|\"|>"]
        );
    }

    #[test]
    fn every_syntax_says_its_inner_tags() {
        use crate::{pythonic::Dialect, tagged::attributed::Tags as AttributedTags};
        assert_eq!(
            CallSyntax::Tagged(
                crate::tagged::Spelling::Json,
                crate::tagged::Placement::OwnLine
            )
            .tag_texts(),
            ["<function=", "<parameter=", "</parameter>", "</function>"]
        );
        assert_eq!(
            CallSyntax::Keyed(KeyedTags::PLAIN).tag_texts(),
            ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]
        );
        assert_eq!(
            CallSyntax::Attributed(AttributedTags::DSML).tag_texts(),
            [
                AttributedTags::DSML.parameter_open,
                AttributedTags::DSML.parameter_close
            ]
        );
        assert_eq!(
            CallSyntax::Attributed(AttributedTags::MINIMAX_M2).tag_texts(),
            ["<parameter name=\"", "</parameter>"]
        );
        assert_eq!(
            CallSyntax::Attributed(AttributedTags::XTML).tag_texts(),
            [
                "<|open|>argument key=\"",
                "<|close|>argument<|sep|>",
                "<|sep|>"
            ]
        );
        assert_eq!(
            CallSyntax::Gemma(crate::gemma::Spelling::GEMMA4).tag_texts(),
            ["<|\"|>"]
        );
        assert_eq!(
            CallSyntax::NamedJson("<|content_invoke_tool_json|>").tag_texts(),
            ["<|content_invoke_tool_json|>"]
        );
        for syntax in [
            CallSyntax::Json,
            CallSyntax::JsonList,
            CallSyntax::Xml,
            CallSyntax::Pythonic(Dialect::OLMO3),
        ] {
            assert!(syntax.tag_texts().is_empty(), "{syntax:?}");
        }
    }

    #[test]
    fn every_grammar_node_writes_the_engines_keys() {
        let leaf = Grammar::Sequence(vec![
            Grammar::ConstString("a".to_string()),
            Grammar::AnyText {
                excludes: vec!["<".to_string()],
            },
            Grammar::Regex("[0-9]+".to_string()),
            Grammar::Or(vec![
                Grammar::Optional(Box::new(Grammar::ConstString("b".to_string()))),
                Grammar::Star(Box::new(Grammar::ConstString("c".to_string()))),
                Grammar::Plus(Box::new(Grammar::ConstString("d".to_string()))),
            ]),
        ]);
        assert_eq!(
            leaf.to_json(),
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "a"},
                {"type": "any_text", "excludes": ["<"]},
                {"type": "regex", "pattern": "[0-9]+"},
                {"type": "or", "elements": [
                    {"type": "optional", "content": {"type": "const_string", "value": "b"}},
                    {"type": "star", "content": {"type": "const_string", "value": "c"}},
                    {"type": "plus", "content": {"type": "const_string", "value": "d"}},
                ]},
            ]})
        );
    }

    #[test]
    fn an_end_list_json_excludes_and_ebnf_write_the_engines_keys() {
        // A tag that ends at whichever of several texts comes first, JSON whose strings leave
        // words out (written only when there are words to leave out), JSON whose whitespace is
        // bounded (written only when it is), and an EBNF grammar.
        let excluding = |excludes: &[&str]| Grammar::JsonSchema {
            schema: Arc::new(value!({"type": "string"})),
            style: None,
            excludes: excludes.iter().map(|word| word.to_string()).collect(),
            whitespace: Whitespace::Free,
        };
        let grammar = Grammar::Sequence(vec![
            Grammar::Tag(Tag {
                begin: "<a>".to_string(),
                content: Box::new(excluding(&["</a>"])),
                end: Bound::Texts(vec!["</a>".to_string(), "</b>".to_string()]),
            }),
            excluding(&[]),
            Grammar::JsonSchema {
                schema: Arc::new(value!({"type": "object"})),
                style: None,
                excludes: Vec::new(),
                whitespace: Whitespace::Bounded(16),
            },
            Grammar::Ebnf("root ::= \"yes\"".to_string()),
        ]);
        assert_eq!(
            grammar.to_json(),
            value!({"type": "sequence", "elements": [
                {"type": "tag", "begin": "<a>",
                 "content": {"type": "json_schema", "json_schema": {"type": "string"},
                             "excludes": ["</a>"]},
                 "end": ["</a>", "</b>"]},
                {"type": "json_schema", "json_schema": {"type": "string"}},
                {"type": "json_schema", "json_schema": {"type": "object"},
                 "max_whitespace_cnt": 16},
                {"type": "grammar", "grammar": "root ::= \"yes\""},
            ]})
        );
    }

    /// The JSON schema node of a tag, wherever it stands: the answer's, under the thought or the
    /// rows that lead to it.
    fn json_schema_node(format: &Value) -> Option<&Value> {
        if format["type"] == "json_schema" {
            return Some(format);
        }
        ["elements", "tags"]
            .iter()
            .filter_map(|key| format[*key].as_array())
            .flatten()
            .chain(format.get("content"))
            .find_map(json_schema_node)
    }

    #[test]
    fn a_table_that_bounds_the_answers_whitespace_writes_the_bound_on_its_schema_alone() {
        // LFM2.5's table and MiniMax M3's bound the runs of whitespace in a JSON answer, written on
        // the answer's schema node, for every start and whether or not the prompt left the thought
        // open, for a schema and for `json_object`'s bare object alike, and nowhere else: the
        // calls' values are the schema's, and a table that does not bound keeps the node as it was.
        let schema =
            Arc::new(value!({"type": "object", "properties": {"city": {"type": "string"}}}));
        for table in [formats::lfm2_5(), formats::minimax_m3()] {
            for reasoning_open in [false, true] {
                for start in [
                    GrammarStart::Unknown,
                    GrammarStart::AfterReasoning,
                    GrammarStart::FirstToken,
                ] {
                    for schema in [&schema, &Arc::new(value!({"type": "object"}))] {
                        let answer = table
                            .answer_grammar_for(schema, reasoning_open, start)
                            .expect("an answer")
                            .payload();
                        let node = json_schema_node(&answer["format"]).expect("the schema node");
                        assert_eq!(node["json_schema"], **schema, "{answer}");
                        assert_eq!(
                            node["max_whitespace_cnt"], 32,
                            "reasoning_open={reasoning_open} {start:?}: {answer}"
                        );
                    }
                }
                let calls = table
                    .grammar_for(
                        &weather_tools(),
                        Options {
                            at_least_one: true,
                            reasoning_open,
                            thought_closed: false,
                            one_call: false,
                            start: GrammarStart::Unknown,
                        },
                    )
                    .expect("a tag")
                    .payload_text();
                assert!(!calls.contains("max_whitespace_cnt"), "{calls}");
            }
        }
        let qwen = formats::qwen3(CallSyntax::Json)
            .answer_grammar_for(&schema, false, GrammarStart::Unknown)
            .expect("an answer")
            .payload_text();
        assert!(!qwen.contains("max_whitespace_cnt"), "{qwen}");
    }

    #[test]
    fn the_payload_text_is_the_payloads_json_written_straight() {
        // Every node, both kinds of bound, a schema with a style and with words to leave out, tags
        // that stop after the first and tags that do not: the text written from the tree is the
        // JSON tree's, and its length is counted alike.
        let tag = |end: Bound| {
            Tag::bounded(
                "<t\"\n>",
                Grammar::Plus(Box::new(Grammar::Token("<|u|>".to_string()))),
                end,
            )
        };
        let grammar = Grammar::Sequence(vec![
            Grammar::TriggeredTags {
                triggers: vec!["<a\"\n>".to_string()],
                tags: vec![tag(Bound::Text("</a>".to_string()))],
                at_least_one: true,
                stop_after_first: false,
            },
            Grammar::TriggeredTags {
                triggers: vec!["<b>".to_string()],
                tags: vec![tag(Bound::Text("</b>".to_string()))],
                at_least_one: false,
                stop_after_first: true,
            },
            Grammar::TagsWithSeparator {
                tags: vec![tag(Bound::Texts(vec!["x".to_string(), "y".to_string()]))],
                separator: "\u{1}\u{e9}".to_string(),
                at_least_one: false,
                stop_after_first: false,
            },
            Grammar::TagsWithSeparator {
                tags: vec![tag(Bound::Text("z".to_string()))],
                separator: ",".to_string(),
                at_least_one: true,
                stop_after_first: true,
            },
            Grammar::Tag(tag(Bound::Text("<|e|>".to_string()))),
            Grammar::JsonSchema {
                schema: Arc::new(value!({"z": [1, 2.5, null], "a": {"b": "\t"}})),
                style: Some("glm_xml".to_string()),
                excludes: vec!["<|e|>".to_string()],
                whitespace: Whitespace::Bounded(8),
            },
            Grammar::Ebnf("root ::= \"yes\"".to_string()),
            Grammar::Or(vec![
                Grammar::Optional(Box::new(Grammar::Regex("[0-9]+".to_string()))),
                Grammar::Star(Box::new(Grammar::AnyText {
                    excludes: Vec::new(),
                })),
                Grammar::ConstString("c".to_string()),
            ]),
        ]);
        let text = grammar.payload_text();
        assert_eq!(text, grammar.payload().to_string());
        assert_eq!(grammar.payload_len(), text.len());
    }

    /// Blocks back to back take the close once, before the first, only where every way in with a
    /// close is that close and then the one way in with none: one close as the constant itself,
    /// several as one of them. A close with rows of its own behind it, or a second way in with
    /// no close, keeps one tag a way in.
    #[test]
    fn blocks_back_to_back_take_the_close_once_only_before_the_one_way_in_with_none() {
        let call = Grammar::ConstString("call".to_string());
        let way = |close, rows: &[&'static str]| WayIn {
            close,
            rows: rows.to_vec(),
        };
        let blocks = |begins: &[&str]| Grammar::TagsWithSeparator {
            tags: begins
                .iter()
                .map(|begin| Tag::new(*begin, call.clone(), "<end>"))
                .collect(),
            separator: String::new(),
            at_least_one: true,
            stop_after_first: false,
        };
        let once = |close: Grammar| {
            Grammar::Sequence(vec![
                Grammar::Optional(Box::new(close)),
                blocks(&["<open>"]),
            ])
        };
        for (what, ways_in, expected) in [
            (
                "one close, then the one way in with none",
                vec![way(None, &["<open>"]), way(Some("</think>"), &["<open>"])],
                once(Grammar::ConstString("</think>".to_string())),
            ),
            (
                "two closes, each then the one way in with none",
                vec![
                    way(None, &["<open>"]),
                    way(Some("</think>"), &["<open>"]),
                    way(Some("</answer>"), &["<open>"]),
                ],
                once(words(&["</think>", "</answer>"])),
            ),
            (
                "a close with rows of its own behind it",
                vec![
                    way(None, &["<open>"]),
                    way(Some("</think>"), &["\n", "<open>"]),
                ],
                blocks(&["<open>", "</think>\n<open>"]),
            ),
            (
                "two ways in with no close",
                vec![
                    way(None, &["<open>"]),
                    way(None, &["<again>"]),
                    way(Some("</think>"), &["<open>"]),
                ],
                blocks(&["<open>", "<again>", "</think><open>"]),
            ),
        ] {
            let count = Count {
                at_least_one: true,
                one: false,
                between: Some("\n"),
                last: "",
            };
            assert_eq!(
                block_of(&ways_in, call.clone(), "<end>", count),
                expected,
                "{what}"
            );
        }
    }

    #[test]
    fn block_of_strips_region_closes_and_deduplicates_when_not_at_least_one() {
        let call = Grammar::ConstString("call".to_string());
        let way = |close, rows: &[&'static str]| WayIn {
            close,
            rows: rows.to_vec(),
        };
        let triggered = |triggers: &[&str], begins: &[&str], at_least_one, stop_after_first| {
            Grammar::TriggeredTags {
                triggers: triggers.iter().map(|s| (*s).to_string()).collect(),
                tags: begins
                    .iter()
                    .map(|begin| Tag::new(*begin, call.clone(), "<end>"))
                    .collect(),
                at_least_one,
                stop_after_first,
            }
        };

        for stop_after_first in [false, true] {
            let auto = Count {
                at_least_one: false,
                one: stop_after_first,
                between: Some("\n"),
                last: "",
            };
            for (what, ways_in, expected) in [
                (
                    "plain way plus closed way deduplicates to the opener alone",
                    vec![way(None, &["<open>"]), way(Some("</think>"), &["<open>"])],
                    triggered(&["<open>"], &["<open>"], false, stop_after_first),
                ),
                (
                    "multiple region closes before plain way deduplicate cleanly",
                    vec![
                        way(Some("</think>"), &["<open>"]),
                        way(Some("</answer>"), &["<open>"]),
                        way(None, &["<open>"]),
                    ],
                    triggered(&["<open>"], &["<open>"], false, stop_after_first),
                ),
                (
                    "multi-row close path starts the tag at the terminal entering the block",
                    vec![
                        way(None, &["<open>"]),
                        way(Some("</think>"), &["\n", "<open>"]),
                        way(None, &["\n", "<open>"]),
                    ],
                    triggered(&["<open>"], &["<open>"], false, stop_after_first),
                ),
                (
                    "direct close-into-block row without a prefix close is kept as the block opener",
                    vec![way(None, &["<open>"]), way(None, &["</think>"])],
                    triggered(
                        &["<open>", "</think>"],
                        &["<open>", "</think>"],
                        false,
                        stop_after_first,
                    ),
                ),
                (
                    "close with empty rows keeps its close instead of producing an empty trigger",
                    vec![way(Some("</think>"), &[])],
                    triggered(&["</think>"], &["</think>"], false, stop_after_first),
                ),
            ] {
                assert_eq!(
                    block_of(&ways_in, call.clone(), "<end>", auto),
                    expected,
                    "{what} (stop_after_first={stop_after_first})"
                );
            }
        }

        // Forced (`at_least_one: true`) keeps closing triggers untouched.
        let forced = Count {
            at_least_one: true,
            one: true,
            between: Some("\n"),
            last: "",
        };
        assert_eq!(
            block_of(
                &[way(None, &["<open>"]), way(Some("</think>"), &["<open>"])],
                call.clone(),
                "<end>",
                forced,
            ),
            triggered(
                &["<open>", "</think>"],
                &["<open>", "</think><open>"],
                true,
                true,
            )
        );
    }
}
