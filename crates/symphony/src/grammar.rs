//! The structural tag a table yields: the constraint an engine takes for a forced or required tool
//! call, built from the terminals and call syntax the parser reads.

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
    shape::{Arguments, Layout, Message},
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
mod thought;
mod values;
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
    /// `excludes` is enforced by xgrammar from 0.2.8 on and ignored by an older xgrammar; an empty
    /// list is not written.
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
    /// Tags that open from free text at a trigger; that text contains none of `excludes`, which
    /// is not written when empty.
    TriggeredTags {
        triggers: Vec<String>,
        excludes: Vec<String>,
        tags: Vec<Tag>,
        at_least_one: bool,
        stop_after_first: bool,
    },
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

    /// The text a request carries for the grammar, the bytes of `payload().to_string()`, written
    /// without building the JSON tree first.
    pub fn payload_text(&self) -> String {
        serde_json::to_string(&Payload { format: self }).unwrap_or_default()
    }

    /// The length of [`Grammar::payload_text`], counted without writing it.
    pub fn payload_len(&self) -> usize {
        json_len(&Payload { format: self })
    }

    /// A JSON schema leaf counts a node per four of its schema's, since the definitions attached to
    /// it are copied with it.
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

    /// Engines refuse a tag whose content may grow without bound unless its end has a non-empty
    /// text (xgrammar's analyzer). `Err` names the tag's begin.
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

    /// Counted as the engines' parsers count it: JSON, regex and EBNF are taken as bounded whatever
    /// they accept, and free text with excludes as held by them.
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

#[derive(Serialize)]
struct Payload<'a> {
    format: &'a Grammar,
}

/// `stop_after_first` is written only when true, the engines' default otherwise.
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
                excludes,
                tags,
                at_least_one,
                stop_after_first,
            } => {
                map.serialize_entry("type", "triggered_tags")?;
                map.serialize_entry("triggers", triggers)?;
                if !excludes.is_empty() {
                    map.serialize_entry("excludes", excludes)?;
                }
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

/// `tokens` are the marker texts, the longest first.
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
            excludes,
            tags,
            at_least_one,
            stop_after_first,
        } => Grammar::TriggeredTags {
            triggers,
            excludes,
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

struct CallMarkers<'a> {
    block: Option<Block<'a>>,
    call_open: &'a str,
    call_close: &'a str,
    call_exits: Vec<&'a str>,
}

struct Block<'a> {
    state: usize,
    open: &'a str,
    close: &'a str,
}

struct WayIn<'a> {
    close: Option<&'a str>,
    rows: Vec<&'a str>,
}

impl WayIn<'_> {
    fn begin(&self) -> String {
        let mut begin = self.close.unwrap_or("").to_string();
        begin.extend(self.rows.iter().copied());
        begin
    }

    fn trigger(&self) -> &str {
        self.close
            .or_else(|| self.rows.first().copied())
            .unwrap_or("")
    }
}

/// Where the tag is blocks back to back (several calls the request owes, in a table whose layout
/// says the text between two calls), a close opens the first block alone: the close of a block
/// leaves the model in no thought or answer, so a close written behind it is read as text.
fn block_of(ways_in: &[WayIn<'_>], content: Grammar, close: &str, count: Count<'_>) -> Grammar {
    let tag = |way: &WayIn<'_>| Tag::new(way.begin(), content.clone(), close);
    let mut triggers: Vec<String> = Vec::new();
    for trigger in ways_in.iter().map(WayIn::trigger) {
        if !triggers.iter().any(|known| known == trigger) {
            triggers.push(trigger.to_string());
        }
    }
    // The text between two calls is written inside the block: none stands between two blocks.
    let count = Count {
        between: count.between.map(|_| ""),
        ..count
    };
    let back_to_back = count.at_least_one && !count.one && count.between.is_some();
    let (closing, plain): (Vec<&WayIn<'_>>, Vec<&WayIn<'_>>) = if back_to_back {
        ways_in.iter().partition(|way| way.close.is_some())
    } else {
        (Vec::new(), Vec::new())
    };
    match plain.as_slice() {
        // Every way in with a close is that close and then the one way in with none: the close
        // may stand once, before the first block.
        [way] if !closing.is_empty() && closing.iter().all(|closed| closed.rows == way.rows) => {
            let closes: Vec<&str> = closing.iter().filter_map(|closed| closed.close).collect();
            // One close is the constant itself, as the lead writes its own.
            let close = match closes.as_slice() {
                [close] => Grammar::ConstString((*close).to_string()),
                closes => words(closes),
            };
            Grammar::Sequence(vec![
                Grammar::Optional(Box::new(close)),
                count.triggered_calls(triggers, vec![tag(way)], false),
            ])
        }
        _ => count.triggered_calls(triggers, ways_in.iter().map(tag).collect(), false),
    }
}

/// What a structural tag is asked for: how many calls the request lets the model make, and where
/// its prompt left the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub at_least_one: bool,
    pub reasoning_open: bool,
    pub thought_closed: bool,
    pub one_call: bool,
    pub start: GrammarStart,
}

/// Where an engine starts a request's grammar on a prompt that leaves the model inside its thought:
/// at the first generated token, after its reasoning parser sees the thought's close, or unknown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GrammarStart {
    #[default]
    Unknown,
    Either,
    AfterReasoning,
    FirstToken,
}

#[derive(Clone, Copy)]
struct Count<'a> {
    at_least_one: bool,
    one: bool,
    between: Option<&'a str>,
    last: &'a str,
}

impl Count<'_> {
    /// One outer block when a call is owed: several calls go inside the block, and the turn ends
    /// when that block closes (`stop_after_first`).
    fn one_block(self) -> Self {
        Self {
            one: self.one || self.at_least_one,
            ..self
        }
    }

    fn end(&self, end: impl Into<String>) -> String {
        let mut end = end.into();
        if self.one {
            end.push_str(self.last);
        }
        end
    }

    fn calls(&self, call: Grammar) -> Grammar {
        if self.one {
            call
        } else {
            Grammar::Plus(Box::new(call))
        }
    }

    fn calls_between(&self, call: Grammar, between: &str) -> Grammar {
        if self.one || between.is_empty() {
            self.calls(call)
        } else {
            repeated(call, between)
        }
    }

    fn triggered(&self, triggers: Vec<String>, tags: Vec<Tag>) -> Grammar {
        self.triggered_calls(triggers, tags, true)
    }

    fn triggered_calls(
        &self,
        triggers: Vec<String>,
        tags: Vec<Tag>,
        may_end_in_words: bool,
    ) -> Grammar {
        // Closed one-call-a-block tables may end in trigger-free words (curbing repeat loops);
        // one-block tables (here via `block_of`, or via `one_block` which sets `self.one`) and
        // markerless `mistral_v13` (which flags text after `}` malformed) take no trailing words.
        if let (true, false, Some(between)) = (self.at_least_one, self.one, self.between) {
            let calls = if between.is_empty() {
                self.separated(tags)
            } else {
                // That text may follow each call once or twice, since a group's own template may
                // write it twice where the table's writes it once.
                let spacing =
                    Grammar::Optional(Box::new(Grammar::ConstString(between.to_string())));
                Grammar::Plus(Box::new(Grammar::Sequence(vec![
                    Grammar::Or(tags.into_iter().map(Grammar::Tag).collect()),
                    spacing.clone(),
                    spacing,
                ])))
            };
            if !may_end_in_words && self.last.is_empty() {
                return calls;
            }
            let mut elements = vec![calls];
            if may_end_in_words {
                let mut excludes = triggers;
                if !self.last.is_empty() {
                    excludes.push(self.last.to_string());
                }
                elements.push(Grammar::Optional(Box::new(Grammar::AnyText { excludes })));
            }
            if !self.last.is_empty() {
                elements.push(Grammar::ConstString(self.last.to_string()));
            }
            return Grammar::Sequence(elements);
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
            excludes: Vec::new(),
            tags,
            at_least_one: self.at_least_one,
            stop_after_first: self.one,
        }
    }

    /// At least one call whether or not the request asks for one: an empty block is no answer.
    fn separated(&self, tags: Vec<Tag>) -> Grammar {
        Grammar::TagsWithSeparator {
            tags,
            separator: String::new(),
            at_least_one: true,
            stop_after_first: self.one,
        }
    }
}

fn words(words: &[&str]) -> Grammar {
    Grammar::Or(
        words
            .iter()
            .map(|word| Grammar::ConstString(word.to_string()))
            .collect(),
    )
}

fn repeated(item: Grammar, separator: &str) -> Grammar {
    Grammar::Sequence(vec![
        item.clone(),
        Grammar::Star(Box::new(Grammar::Sequence(vec![
            Grammar::ConstString(separator.to_string()),
            item,
        ]))),
    ])
}

struct Region<'a> {
    open: &'a str,
    close: &'a str,
    home: usize,
}

fn after_then(first: Grammar, after: &str) -> Vec<Grammar> {
    if after.is_empty() {
        vec![first]
    } else {
        vec![first, Grammar::ConstString(after.to_string())]
    }
}

impl Format {
    /// The structural tag for calls to `tools`, at least one when `at_least_one`; `None` when the
    /// table has no calls or no tool has a name.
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

    /// With [`Options::one_call`] the tag stops after one call (`stop_after_first`), and the
    /// call's end carries the terminal that ends the turn wherever the model stands, when the
    /// table has one (Kimi K3's message close), since nothing may follow.
    pub fn grammar_for(&self, tools: &[Tool], options: Options) -> Option<Grammar> {
        self.calls_from(tools, options, None, false)
    }

    /// Whether a model held to `tag`, which owes no call, can write any answer it could write
    /// without one. It cannot where the tag starts a call at text the table reads as none there (a
    /// thought's close, a marker that counts in a message's header alone), where an answer that
    /// opens like the list of calls must be one, or behind other fixed text.
    pub fn leaves_the_answer_free(&self, tag: &Grammar) -> bool {
        match tag {
            Grammar::Sequence(elements) => {
                elements.iter().all(|tag| self.leaves_the_answer_free(tag))
            }
            Grammar::TriggeredTags { triggers, .. } => triggers.iter().all(|trigger| {
                self.transitions().any(|(source, on, target)| {
                    Some(source) == self.answer_state()
                        && self.is_call_state(target)
                        && self.terminal_text(on) == trigger
                })
            }),
            Grammar::ConstString(text) => text.trim().is_empty(),
            Grammar::AnyText { .. } | Grammar::Optional(_) | Grammar::Tag(_) => true,
            _ => false,
        }
    }

    /// Whether the tag takes every value a tool's schema allows, save a string holding the word that
    /// opens another parameter (`<parameter`, `<param`, `<arg_key` and the like). A Python call's
    /// value of no single type ends at its first `)`, and Gemma's untyped values hold no array or
    /// object.
    pub fn takes_every_value(&self) -> bool {
        !matches!(
            self.call_syntax(),
            Some(CallSyntax::Pythonic(_) | CallSyntax::Gemma(_))
        )
    }

    /// Whether the tag of a tool without `properties` takes any arguments the model can write: a
    /// value of a `<function=`, attributed or keyed call whose tags the grammar writes holds no word
    /// that opens another parameter, and a shaped call may take one parameter alone.
    pub fn frees_arguments(&self) -> bool {
        match self.call_syntax() {
            Some(CallSyntax::Tagged(..)) => false,
            Some(CallSyntax::Attributed(tags)) if tags.typing != Typing::TypeAttribute => false,
            Some(CallSyntax::Keyed(tags)) if *tags != KeyedTags::PLAIN => false,
            Some(CallSyntax::Shaped(shape)) => !matches!(shape.arguments, Arguments::Params { .. }),
            _ => self.takes_every_value(),
        }
    }

    /// [`Self::grammar_for`]'s tag where the thinking switch opened the thought but the prompt
    /// wrote no opener: from the first token the tag writes the opener, since the reader starts
    /// outside the thought. Elsewhere it is [`Self::grammar_for`]'s with the thought open.
    pub fn grammar_opening_the_thought(&self, tools: &[Tool], options: Options) -> Option<Grammar> {
        let options = Options {
            reasoning_open: true,
            ..options
        };
        self.calls_from(tools, options, None, true)
    }

    /// The structural tag of a call the request owes on a prompt that opened the answer itself
    /// ([`Self::answer_opened`]): the way from the answer to the calls, with no thought.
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
            false,
        )
    }

    /// [`Self::grammar_for`]'s tag from where the prompt left the model: the turn's own state or
    /// its thought, or, with `opened`, inside the answer the prompt opened (the answer's state).
    fn calls_from(
        &self,
        tools: &[Tool],
        options: Options,
        opened: Option<usize>,
        model_opens: bool,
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
        let markers = self.call_markers();
        let markers = markers.as_ref();
        let mut block_ways: Option<Vec<WayIn<'_>>> = None;
        let (calls, prefixed) = match self.call_syntax()? {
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
            CallSyntax::Attributed(tags) if tags.typing == Typing::TypeAttribute => {
                let markers = markers?;
                let block = markers.block.as_ref()?.state;
                let ways_in = match opened {
                    Some(answer) if count.one => vec![self.way_in(answer, block)?],
                    // Several calls: a block's close leaves the model in no answer, so a later
                    // block opens by a way in that closes nothing.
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
            // With no call owed this tag and a `Shaped` one take no prefix: an engine could end it
            // inside the call's terminal and write the rest as free text, a call no tag constrains.
            CallSyntax::Attributed(tags) => {
                let unknown = matches!(options.start, GrammarStart::Unknown | GrammarStart::Either);
                let in_thought = options.reasoning_open && unknown;
                (
                    attributed::calls(markers?, tags, &named, count, in_thought)?,
                    options.at_least_one,
                )
            }
            CallSyntax::Keyed(tags) => {
                let markers = markers?;
                let ways_in = block_ways.insert(self.ways_into_block(markers, options));
                (keyed::calls(markers, ways_in, tags, &named, count), true)
            }
            CallSyntax::Tagged(spelling, placement) => {
                let markers = markers?;
                let ways_in = block_ways.insert(self.ways_into_block(markers, options));
                (
                    tagged::calls(markers, ways_in, *spelling, *placement, &named, count),
                    true,
                )
            }
            CallSyntax::Pythonic(dialect) => match markers {
                None => (pythonic::list_alone(*dialect, &named, count), false),
                Some(markers) => (pythonic::calls(markers, *dialect, &named, count), true),
            },
            CallSyntax::PythonDicts(marker) => {
                (pythonic::dicts_alone(&named, count, *marker), false)
            }
            CallSyntax::NamedArguments {
                marker,
                between_calls,
            } => {
                block_ways = markers.map(|markers| self.ways_into_block(markers, options));
                (
                    json::named_arguments_calls(
                        self,
                        json::NamedArguments {
                            marker,
                            between_calls,
                        },
                        markers,
                        block_ways.as_deref().unwrap_or_default(),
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
            // The forced call's constraint is the request's own schema, which the gateway writes;
            // the format derives nothing of its own.
            CallSyntax::ForcedArguments | CallSyntax::ForcedList => return None,
        };
        if let Some(answer) = opened {
            let block = markers.is_some_and(|markers| markers.block.is_some());
            let tag = match self.call_syntax()? {
                CallSyntax::Attributed(tags) if tags.typing == Typing::TypeAttribute => {
                    if options.one_call {
                        calls
                    } else {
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
        let after = self.around(|layout| layout.thought.as_ref()).1;
        // Under `auto` a bare triggered tag already takes free text before its trigger; an empty or
        // optional (joined-close) separator lets a call's opener split across an `AnyText` prefix
        // and escape its schema. A required separator or a close into the block keeps the prefix.
        let prefixed = if prefixed
            && !options.at_least_one
            && options.reasoning_open
            && matches!(options.start, GrammarStart::Unknown | GrammarStart::Either)
            && (after.is_empty() || self.joins_thought_close_with_after())
        {
            let closes = |ways: &[WayIn<'_>]| ways.iter().any(|way| way.close.is_some());
            match block_ways.as_deref() {
                Some(ways) => closes(ways),
                None => markers
                    .and_then(|markers| markers.block.as_ref())
                    .is_some_and(|block| closes(&self.ways_into(block.state))),
            }
        } else {
            prefixed
        };
        let tag = self.led(
            calls,
            options.reasoning_open,
            options.thought_closed,
            options.at_least_one,
            prefixed,
            options.start,
            after,
            model_opens,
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

    /// The structural tag for an answer that is JSON `schema` accepts: the way into the answer, the
    /// JSON, and the answer's close with what ends the turn after it.
    pub fn answer_grammar(&self, schema: &Arc<Value>, reasoning_open: bool) -> Option<Grammar> {
        self.answer_grammar_for(schema, reasoning_open, GrammarStart::Unknown)
    }

    /// The structural tag for an answer that is JSON `schema` accepts, for an engine whose grammar
    /// starts at `start`, which decides what of the thought the tag holds before the schema.
    pub fn answer_grammar_for(
        &self,
        schema: &Arc<Value>,
        reasoning_open: bool,
        start: GrammarStart,
    ) -> Option<Grammar> {
        self.answer_grammar_from(schema, reasoning_open, start, false)
    }

    /// [`Self::grammar_opening_the_thought`] for an answer's tag.
    pub fn answer_grammar_opening_the_thought(
        &self,
        schema: &Arc<Value>,
        start: GrammarStart,
    ) -> Option<Grammar> {
        self.answer_grammar_from(schema, true, start, true)
    }

    fn answer_grammar_from(
        &self,
        schema: &Arc<Value>,
        reasoning_open: bool,
        start: GrammarStart,
        model_opens: bool,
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
            // A free-text prefix cannot lead an answer: with no marker, the model writes anything
            // around its JSON and runs to the token budget unconstrained, so an engine that does
            // not say gets the schema alone.
            let start = match start {
                GrammarStart::Unknown if reasoning_open => GrammarStart::AfterReasoning,
                start => start,
            };
            return self
                .led(
                    answer,
                    reasoning_open,
                    false,
                    false,
                    true,
                    start,
                    "",
                    model_opens,
                )
                .map(|grammar| self.bounded(grammar));
        }
        let from = match self.state_emitting(Emits::Reasoning) {
            Some(reasoning) if reasoning_open => reasoning,
            _ => 0,
        };
        let way = self.way_in(from, content)?;
        // An engine starting after its reasoning parser, or after the closed thought that leads the
        // tag, has consumed the close; else the model would write the close again into its answer.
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
            model_opens,
        )
        .map(|grammar| self.bounded(grammar))
    }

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

    /// Whether `prompt` opened the answer itself and leaves the model inside it, in an answer
    /// region other than the turn's own state.
    pub fn answer_opened(&self, prompt: &str) -> bool {
        self.answer_state()
            .is_some_and(|answer| answer != 0 && self.prompt_state(prompt) == answer)
    }

    /// What `prompt` leaves the model inside: `Some(Emits::Reasoning)` its thought,
    /// `Some(Emits::Content)` an answer the prompt opened itself, `None` neither.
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
    /// ([`Self::answer_opened`]): the schema, then the answer's close and the turn's end.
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

    /// `after` is what the template writes after the thought's close ([`Message::after`]), which
    /// the tag writes wherever it writes the close or starts right after it, so it begins as the
    /// template does there. Empty where the table has no layout or the caller writes it itself (an
    /// answer's tag); owed on no start where the prompt closed the thought and wrote it; optional
    /// after a thought the tag lets the model open before an owed call (`may_think_before_calls`).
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
        model_opens: bool,
    ) -> Option<Grammar> {
        if reasoning_open {
            return match start {
                GrammarStart::AfterReasoning => Some(self.after_the_close(after, body)),
                // The thought, closed by its own marker, comes first whether or not the tag takes
                // a prefix, else the engine would force the tag's first text (a way in restating
                // the close, or the body itself) before the model has thought.
                GrammarStart::FirstToken => self.after_the_closed_thought(body, after, model_opens),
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

    fn around(&self, which: impl Fn(&Layout) -> Option<&Message>) -> (&str, &str) {
        self.layout()
            .and_then(which)
            .map_or(("", ""), |message| (&*message.before, &*message.after))
    }

    fn after_the_thought(&self, body: Grammar, after: &str, owed: bool) -> Option<Grammar> {
        let Some(reasoning) = self.state_emitting(Emits::Reasoning) else {
            return Some(body);
        };
        let (open, closes) = self.thought_markers(reasoning)?;
        let own: Vec<&str> = std::iter::once(open)
            .chain(closes.iter().copied())
            .collect();
        let mut excludes = self.excluded_but(&own);
        let mut elements = Vec::with_capacity(4);
        if owed {
            // Before an owed call the text cannot write the close: it follows once or not at all,
            // so no prose stands between the close the model writes and the call.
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
        elements.extend(self.after_the_close_then(after, body));
        Some(Grammar::Sequence(elements))
    }

    fn after_the_close(&self, after: &str, body: Grammar) -> Grammar {
        if after.is_empty() {
            body
        } else {
            Grammar::Sequence(self.after_the_close_then(after, body))
        }
    }

    /// Optional where the tokenizer joins the thought's close to `after` (`>\n\n`), so a grammar
    /// starting behind a reasoning parser may see `after` already consumed.
    fn after_the_close_then(&self, after: &str, body: Grammar) -> Vec<Grammar> {
        if after.is_empty() {
            return vec![body];
        }
        let text = Grammar::ConstString(after.to_string());
        let lead = if self.joins_thought_close_with_after() {
            Grammar::Optional(Box::new(text))
        } else {
            text
        };
        vec![lead, body]
    }

    /// For an engine that starts the grammar at the first token: the thought ends at one of its
    /// closes and `after` and `body` follow at once, so the engine neither forces `body` into the
    /// thought nor lets free text run on after the close; with `model_opens` it writes the opener.
    fn after_the_closed_thought(
        &self,
        body: Grammar,
        after: &str,
        model_opens: bool,
    ) -> Option<Grammar> {
        let Some(reasoning) = self.state_emitting(Emits::Reasoning) else {
            return Some(body);
        };
        let (_, closes) = self.thought_markers(reasoning)?;
        let begin = match model_opens
            .then(|| self.thought_from_the_turn_start())
            .flatten()
        {
            Some((open, _)) => {
                let before = self.around(|layout| layout.thought.as_ref()).0;
                format!("{before}{open}")
            }
            None => String::new(),
        };
        let end = match closes.as_slice() {
            [close] => Bound::Text((*close).to_string()),
            closes => Bound::Texts(closes.iter().map(|close| (*close).to_string()).collect()),
        };
        let text = Grammar::AnyText {
            excludes: self.excluded_but(&[]),
        };
        let thought = Grammar::Tag(Tag::bounded(begin, text, end));
        let mut elements = after_then(thought, after);
        elements.push(body);
        Some(Grammar::Sequence(elements))
    }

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
            if start == GrammarStart::AfterReasoning && !thought_closed {
                return self.after_the_close(after, body);
            }
            if owed && !thought_closed && self.may_think_before_calls() {
                // Only the thought's markers are excluded so the model may rehearse calls inside it.
                let text = Grammar::AnyText {
                    excludes: vec![open.to_string(), close.to_string()],
                };
                let thought = Grammar::Tag(Tag::new(open, text, close));
                let mut elements = vec![Grammar::Optional(Box::new(thought))];
                if !after.is_empty() {
                    elements.push(Grammar::Optional(Box::new(Grammar::ConstString(
                        after.to_string(),
                    ))));
                }
                elements.push(body);
                return Grammar::Sequence(elements);
            }
            return body;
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
            elements.extend(self.after_the_close_then(after, body));
        } else {
            elements.push(body);
        }
        Grammar::Sequence(elements)
    }

    pub(crate) fn close_left_to_the_model(&self) -> Option<&str> {
        if self.writes_thought_first() {
            return None;
        }
        let (_, close) = self.thought_from_the_turn_start()?;
        self.closes_from_the_turn_start(close).then_some(close)
    }

    fn closes_from_the_turn_start(&self, close: &str) -> bool {
        self.transitions()
            .any(|(source, on, _)| source == 0 && self.terminal_text(on) == close)
    }

    pub(crate) fn ends_with_the_close_left_to_the_model(&self, prompt: &str) -> bool {
        self.transitions()
            .any(|(source, on, _)| source == 0 && prompt.ends_with(self.terminal_text(on)))
            && self
                .close_left_to_the_model()
                .is_some_and(|close| prompt.ends_with(close))
    }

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

    /// A terminal inside a kept text stays writable: free text excluding the terminal `<e>` could
    /// never write a kept `<e></t>`. The named-arguments marker is not excluded: it stands only
    /// after the call's opener, and in DeepSeek V3 it is ordinary text a thought may hold.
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

    fn bounded(&self, grammar: Grammar) -> Grammar {
        let tokens = self.marker_token_texts();
        if tokens.is_empty() {
            return grammar;
        }
        bound(grammar, tokens)
    }

    fn separator(&self) -> &str {
        (0..self.terminal_texts().count())
            .find(|&index| self.ignored(index))
            .map_or("", |index| self.terminal_text(index))
    }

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

    fn ways_into_block(&self, markers: &CallMarkers<'_>, options: Options) -> Vec<WayIn<'_>> {
        let ways = markers
            .block
            .as_ref()
            .map(|block| self.ways_into(block.state))
            .unwrap_or_default();
        let closes = self.closes_no_way_in_writes(options);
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

    /// The closes of the thought no way into the block writes before a call the request owes: on a
    /// prompt that left the thought open, the lead writes them itself, behind its text, unless the
    /// engine starts after its reasoning parser; on one that left none open, no thought stands
    /// open there: the tag offers none, or its lead writes the close. A turn that owes no call
    /// keeps the close among the triggers of its tags.
    fn closes_no_way_in_writes(&self, options: Options) -> Vec<&str> {
        let gated = options.reasoning_open && options.start == GrammarStart::AfterReasoning;
        if !options.at_least_one || gated {
            return Vec::new();
        }
        self.state_emitting(Emits::Reasoning)
            .and_then(|reasoning| self.thought_markers(reasoning))
            .map(|(_, closes)| closes)
            .unwrap_or_default()
    }

    fn state_emitting(&self, emits: Emits) -> Option<usize> {
        (0..self.states()).find(|&state| self.emits(state) == emits)
    }

    fn answer_state(&self) -> Option<usize> {
        (0..self.states())
            .find(|&state| self.emits(state) == Emits::Content && !self.is_framing(state))
    }

    fn stopped(&self, state: usize) -> bool {
        self.transitions()
            .any(|(source, on, target)| source == state && target != state && self.stops(on))
    }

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

    fn written_close(&self, state: usize) -> Option<&str> {
        let layout = self.layout()?;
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

    /// Rows are tried in the table's order, so of two paths of one length the one whose rows come
    /// first is taken.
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

    fn unopened_lead(&self) -> Option<String> {
        let state = self.unopened_start()?;
        if !self.between_messages(state) {
            return None;
        }
        let rows = self.path(state, 0)?;
        (!rows.is_empty()).then(|| rows.concat())
    }

    fn between_messages(&self, state: usize) -> bool {
        self.emits(state) == Emits::Wrapper || self.is_framing(state)
    }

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

    /// The stop decoder hides a stop token, so a tag cannot write it.
    fn stops(&self, on: usize) -> bool {
        self.is_stop_token(self.terminal_text(on))
    }

    fn is_arguments(&self, state: usize) -> bool {
        self.emits(state) == Emits::Arguments
    }

    fn is_call_state(&self, state: usize) -> bool {
        self.is_arguments(state)
            || self.emits(state) == Emits::Wrapper
                && self
                    .transitions()
                    .any(|(source, _, target)| source == state && self.is_arguments(target))
    }

    fn turn_close(&self) -> Option<usize> {
        let terminals = self.terminal_texts().count();
        (0..terminals).find(|&on| {
            (0..self.states()).all(|state| {
                self.transitions()
                    .any(|(source, t, target)| source == state && t == on && target == 0)
            })
        })
    }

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
        assert_eq!(
            grammar.payload(),
            value!({"format": {"type": "sequence", "elements": [
                {
                    "type": "tags_with_separator",
                    "tags": [
                        per_tool("get_weather", &schema),
                        per_tool("lookup", &schema),
                        per_tool("ping", &value!({})),
                    ],
                    "separator": "",
                    "at_least_one": true,
                },
                {"type": "optional", "content": {"type": "any_text", "excludes": ["<tool_call>"]}},
            ]}})
        );
        let optional = formats::glm()
            .grammar(&weather_tools(), false, false)
            .expect("a grammar");
        assert_eq!(optional.payload()["format"]["at_least_one"], false);
    }

    #[test]
    fn the_reasoning_prefix_of_an_owed_call_departs_from_the_gateways_wrap_at_the_close() {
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
        assert_eq!(elements[2]["elements"][0]["type"], "tags_with_separator");
    }

    #[test]
    fn iquest_takes_the_compact_tag_under_its_own_markers() {
        let tools = weather_tools();
        let payload = formats::iquest()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let calls = &payload["format"]["elements"][0];
        assert_eq!(calls["type"], "tags_with_separator");
        assert_eq!(calls["separator"], "");
        assert_eq!(calls["tags"][0]["begin"], "<iquest_tool_call>get_weather");
        assert_eq!(calls["tags"][0]["content"]["style"], "glm_xml");
        assert_eq!(calls["tags"][0]["end"], "</iquest_tool_call>");
        assert_eq!(KeyedTags::LING.newlines.after_name, "\n");
    }

    #[test]
    fn the_prefix_excludes_each_tables_own_terminals_and_inner_tags() {
        let tools = weather_tools();
        for (format, excludes) in [
            (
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
            let last = wrapped["elements"]
                .as_array()
                .and_then(|elements| elements.last())
                .expect("elements");
            assert_eq!(*last, bare, "{}", format.name());
        }
    }

    #[test]
    fn a_table_without_a_thought_has_no_prefix_to_wrap() {
        let tools = weather_tools();
        let bare = formats::qwen2_5().grammar(&tools, true, false);
        assert!(bare.is_some());
        assert_eq!(formats::qwen2_5().grammar(&tools, true, true), bare);
    }

    #[test]
    fn a_thought_that_closes_into_the_block_has_no_prefix_but_its_own_door() {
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
    }

    #[test]
    fn a_thought_whose_home_has_no_row_into_the_block_enters_by_its_own_row() {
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
        assert_eq!(
            messages.grammar(&tools, true, true),
            messages.grammar(&tools, true, false)
        );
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
        let payload = formats::hy4()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(begins(&payload), ["<tool_calls:opensource>"]);
    }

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
                                "<｜DSML｜",
                                "</｜DSML｜ invoke>",
                                "<｜DSML｜ invoke name=\"",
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
                            "content": {"type": "sequence", "elements": [
                                {"type": "optional", "content": {"type": "const_string", "value": "\n"}},
                                {"type": "star", "content": parameter},
                            ]},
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
                                "<｜DSML｜",
                                "</｜DSML｜invoke>",
                                "<｜DSML｜invoke name=\"",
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
                            "content": {"type": "sequence", "elements": [
                                {"type": "optional", "content": {"type": "const_string", "value": "\n"}},
                                {"type": "star", "content": parameter},
                            ]},
                            "end": "</｜DSML｜invoke>\n",
                        }],
                        "separator": "",
                        "at_least_one": true,
                    },
                    {"type": "const_string", "value": "</｜DSML｜tool_calls>"},
                ],
            }})
        );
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
    fn the_tables_whose_strict_tools_take_no_grammar_under_auto() {
        let tools = weather_tools();
        let names = |which: &dyn Fn(&Format) -> bool| -> Vec<&str> {
            formats::Table::ALL
                .iter()
                .filter(|table| which(&table.format()))
                .map(|table| table.name())
                .collect()
        };
        for (start, reasoning_open, one_call) in [
            (GrammarStart::Unknown, false, false),
            (GrammarStart::Unknown, false, true),
            (GrammarStart::Unknown, true, false),
            (GrammarStart::Unknown, true, true),
            (GrammarStart::Either, true, true),
            (GrammarStart::FirstToken, false, true),
            (GrammarStart::FirstToken, true, false),
            (GrammarStart::FirstToken, true, true),
            (GrammarStart::AfterReasoning, false, true),
            (GrammarStart::AfterReasoning, true, false),
        ] {
            let options = Options {
                reasoning_open,
                one_call,
                start,
                ..Options::default()
            };
            let mut without_a_tag = names(&|format| {
                format
                    .grammar_for(&tools, options)
                    .is_none_or(|tag| !format.leaves_the_answer_free(&tag))
            });
            without_a_tag.sort_unstable();
            assert_eq!(
                without_a_tag,
                [
                    "beam",
                    "deepseek_v3",
                    "deepseek_v3.1",
                    "gpt_oss",
                    "inkling",
                    "inkling2",
                    "json",
                    "kimi",
                    "kimi_k2",
                    "kimi_k3",
                    "llama4",
                    "muse_spark",
                    "plain",
                    "sarashina",
                    "xlam",
                ],
                "{start:?} {reasoning_open} {one_call}"
            );
            if reasoning_open && matches!(start, GrammarStart::Unknown | GrammarStart::Either) {
                let starts_free = |format: &Format| match format.grammar_for(&tools, options) {
                    Some(Grammar::Sequence(elements)) => {
                        matches!(elements.first(), Some(Grammar::AnyText { .. }))
                    }
                    _ => false,
                };
                // A close into the block or a required post-thought separator keeps the prefix.
                let mut kept = names(&starts_free);
                kept.sort_unstable();
                assert_eq!(
                    kept,
                    [
                        "deepseek_v3",
                        "deepseek_v3.1",
                        "glm4",
                        "longcat",
                        "qwen3",
                        "qwen3_tagged",
                        "seed_oss",
                        "zaya",
                    ],
                    "{start:?}"
                );
                assert!(
                    !starts_free(&formats::Table::Qwen3Tagged.format().with_thought_after("")),
                    "{start:?}: empty-separator override drops the prefix"
                );
            }
        }
        assert_eq!(
            names(&|format| !format.takes_every_value()),
            [
                "olmo3",
                "lfm2.5",
                "lfm2.5_quoted",
                "lfm2.5_single_quoted",
                "gemma4",
                "function_gemma",
                "llama4",
            ]
        );
        assert_eq!(
            names(&|format| format.takes_every_value() && !format.frees_arguments()),
            [
                "qwen3_tagged",
                "qwen3_tagged_direct",
                "deepseek_v4",
                "deepseek_v4.1",
                "seed_oss",
                "hy4",
                "hy_v3",
                "ling",
                "minimax_m2",
                "steptml",
                "minicpm5",
                "dots3",
                "glm4",
                "k2_horizon",
                "longcat",
                "muse_spark",
                "deepseek_v3.2",
                "zaya",
                "step5",
                "beam",
            ]
        );
    }

    #[test]
    fn the_json_family_wraps_each_tools_schema_in_the_call_markers() {
        let tools = weather_tools();
        for format in [formats::qwen3(CallSyntax::Json), formats::qwen2_5()] {
            let grammar = format.grammar(&tools, true, false).expect("a grammar");
            let payload = grammar.payload();
            let calls = &payload["format"]["elements"][0];
            assert_eq!(calls["type"], "plus");
            let tags = &calls["content"]["elements"][0]["elements"];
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
        let (list, free) = (payload(true), payload(false));
        for tool in tools.iter().filter(|tool| !tool.function.name.is_empty()) {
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
                "stop_after_first": true,
            }})
        );
        let open = formats::llama_nemotron()
            .grammar(&tools, true, true)
            .expect("a grammar");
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
                "stop_after_first": true,
            }})
        );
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
            excludes: Vec::new(),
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
        // The prompt's open thought changes nothing: the tag closes it on its own way in.
        assert_eq!(
            formats::kimi_k3().grammar(&tools, false, true),
            formats::kimi_k3().grammar(&tools, false, false)
        );
        assert_eq!(
            formats::kimi_k3()
                .grammar(&tools, false, false)
                .expect("a grammar")
                .payload()["format"]["at_least_one"],
            false
        );
    }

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

    fn stopping_at(mut payload: Value, pointer: &str) -> Value {
        payload.pointer_mut(pointer).expect("the node")["stop_after_first"] = Value::Bool(true);
        payload
    }

    fn owed_at(mut payload: Value, pointer: &str, owed: bool) -> Value {
        payload.pointer_mut(pointer).expect("the node")["at_least_one"] = Value::Bool(owed);
        payload
    }

    #[test]
    fn one_call_is_the_qwen3_tag_stopping_after_the_first() {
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
                let stopping = stopping_at(owed_at(open, "/format", at_least_one), "/format");
                let expected = if at_least_one {
                    let mut owed = format
                        .grammar(&tools, true, true)
                        .expect("a grammar")
                        .payload();
                    owed["format"]["elements"][2] = stopping["format"].clone();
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

    fn answer_schema() -> Value {
        value!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    }

    fn shared_schema() -> Arc<Value> {
        Arc::new(answer_schema())
    }

    fn answer(format: &Format, reasoning_open: bool) -> Option<Value> {
        format
            .answer_grammar(&shared_schema(), reasoning_open)
            .map(|grammar| grammar.payload())
    }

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
        assert_eq!(
            answer(&formats::plain(), true),
            answer(&formats::plain(), false)
        );
    }

    #[test]
    fn with_the_thought_open_and_engines_of_either_kind_the_answer_keeps_the_prefix() {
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
                        at_least_one: true,
                        reasoning_open: true,
                        thought_closed: false,
                        one_call: false,
                        start: GrammarStart::Either,
                    },
                )
                .expect("a grammar")
                .payload();
            // An owed call's prefix also excludes the thought's close, as its last entry.
            let mut prefix = call["format"]["elements"][0].clone();
            prefix["excludes"].as_array_mut().expect("excludes").pop();
            assert_eq!(
                format
                    .answer_grammar_for(&shared_schema(), true, GrammarStart::Either)
                    .map(|grammar| grammar.payload()),
                Some(value!({"format": {"type": "sequence", "elements": [
                    prefix,
                    schema,
                ]}})),
                "{}",
                format.name()
            );
        }
    }

    #[test]
    fn no_answer_tag_begins_with_free_text() {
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

    const CHATML_TURN: &str =
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n";

    #[test]
    fn the_prompts_replay_says_whether_the_thought_is_open_wherever_the_prompt_ends() {
        let qwen3_5 = formats::Table::Qwen3Tagged.format();
        assert!(qwen3_5.reasoning_open(&format!("{CHATML_TURN}<think>\n")));
        assert!(!qwen3_5.reasoning_open(&format!("{CHATML_TURN}<think>\n\n</think>\n\n")));
        assert!(!qwen3_5.reasoning_open(&format!("{CHATML_TURN}<think></think>")));
        assert!(!formats::qwen3(CallSyntax::Json).reasoning_open(CHATML_TURN));
        assert!(!qwen3_5.reasoning_open(
            "<|im_start|>user\nWhat is <think>?<|im_end|>\n<|im_start|>assistant\n"
        ));
        let deepseek = formats::deepseek_v4_1();
        assert!(deepseek.reasoning_open("<｜User｜>Weather in Paris?<｜Assistant｜><think>"));
        assert!(deepseek.reasoning_open("<｜User｜>Weather in Paris?<｜Assistant｜><think>\n"));
        assert!(!deepseek.reasoning_open("<｜User｜>Hi<｜Assistant｜><think>\n\n</think>\n\n"));
        assert!(formats::kimi_k3()
            .reasoning_open("<|open|>message role=\"assistant\"<|sep|><|open|>think<|sep|>"));
        assert!(!formats::qwen2_5().reasoning_open(&format!("{CHATML_TURN}<think>\n")));
    }

    #[test]
    fn a_prompt_left_inside_the_thought_gets_the_prefixed_tag_not_a_refusal() {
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
        let first = kimi
            .answer_grammar_for(&shared_schema(), true, GrammarStart::FirstToken)
            .expect("an answer")
            .payload();
        assert_eq!(first["format"]["type"], "sequence", "{first}");
        assert_eq!(first["format"]["elements"][0]["type"], "tag");
        assert_eq!(first["format"]["elements"][0]["begin"], "");
        assert_eq!(first["format"]["elements"][0]["end"], close);
        assert_eq!(first["format"]["elements"][1], gated["format"]);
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

    fn thinking_first() -> Format {
        qwen3_rows().thinks_first()
    }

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
        assert_eq!(
            format.grammar(&tools, true, true),
            formats::kimi_k3().grammar(&tools, true, true)
        );
    }

    #[test]
    fn a_thought_written_first_opens_where_the_output_starts() {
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
        let seed_thought = value!({"type": "optional", "content": {
            "type": "tag",
            "begin": "<seed:think>",
            "content": {"type": "any_text", "excludes": ["<seed:think>", "</seed:think>"]},
            "end": "</seed:think>",
        }});
        for start in [
            GrammarStart::FirstToken,
            GrammarStart::Unknown,
            GrammarStart::Either,
        ] {
            assert_eq!(
                calls_for(false, start)["format"],
                value!({"type": "sequence", "elements": [
                    seed_thought,
                    {"type": "optional", "content": newline},
                    calls,
                ]}),
                "{start:?}: Seed-OSS admits the thought the model opens"
            );
        }
        assert_eq!(
            formats::glm4()
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open: false,
                        thought_closed: false,
                        one_call: true,
                        start: GrammarStart::FirstToken,
                    },
                )
                .expect("a tag")
                .payload()["format"]["type"],
            "triggered_tags",
            "other tables keep the calls at once"
        );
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
        for (at_least_one, one_call, calls) in [
            (true, false, "sequence"),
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
        let joined_gated = left
            .clone()
            .thought_close_joins_after()
            .grammar_for(
                &tools,
                Options {
                    at_least_one: true,
                    reasoning_open: false,
                    thought_closed: false,
                    one_call: true,
                    start: GrammarStart::AfterReasoning,
                },
            )
            .expect("a tag")
            .payload();
        assert_eq!(
            joined_gated["format"]["elements"][1],
            value!({"type": "optional", "content": newline})
        );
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
    fn a_forced_call_on_seed_oss_admits_the_thought_the_model_opens() {
        let tools = weather_tools();
        let format = formats::seed_oss();
        let tag = |format: &Format, at_least_one, thought_closed| {
            format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one,
                        reasoning_open: false,
                        thought_closed,
                        one_call: false,
                        start: GrammarStart::FirstToken,
                    },
                )
                .expect("a tag")
                .payload()
        };
        let required = tag(&format, true, false);
        assert_eq!(
            required["format"]["elements"][0]["content"]["begin"],
            "<seed:think>"
        );
        assert_eq!(
            required["format"]["elements"][1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}})
        );
        assert_eq!(
            required["format"]["elements"][2]["elements"][0]["type"],
            "plus"
        );
        assert_eq!(
            tag(&format, true, true)["format"],
            required["format"]["elements"][2]
        );
        let direct = tag(&format.clone().with_thought_after(""), true, false);
        assert_eq!(
            direct["format"]["elements"].as_array().map(Vec::len),
            Some(2)
        );
        assert_eq!(
            direct["format"]["elements"][1],
            required["format"]["elements"][2]
        );
        let without = format.clone().without_reasoning();
        assert!(!without.may_think_before_calls());
        assert_eq!(
            tag(&without, true, false)["format"]["type"],
            "triggered_tags"
        );
        assert_eq!(
            tag(&format, false, false)["format"]["type"],
            "triggered_tags"
        );
    }

    #[test]
    fn a_thought_the_model_may_write_first_is_admitted_before_a_forced_call() {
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
        assert_eq!(glm["format"]["elements"][0]["type"], "tags_with_separator");
    }

    const STARTS: [GrammarStart; 4] = [
        GrammarStart::Unknown,
        GrammarStart::Either,
        GrammarStart::AfterReasoning,
        GrammarStart::FirstToken,
    ];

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

    #[test]
    fn only_a_forced_call_of_a_table_that_leaves_the_thought_to_the_model_starts_at_once() {
        use crate::formats::registry::Table;
        let tools = weather_tools();
        let turn = "the turn the prompt opened\n";
        let (mut leaves, mut reads_closed) = (Vec::new(), Vec::new());
        for table in Table::ALL {
            let (name, format) = (table.name(), table.format());
            let thought = format.layout().and_then(|layout| layout.thought.as_ref());
            let after = format.around(|layout| layout.thought.as_ref()).1;
            // The close of gpt-oss and of Beam ends every message, so a prompt ending with it says
            // nothing of the thought.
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
        let tools = weather_tools();
        let block = "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\
                     ]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n\
                     ]<]minimax[>[</tool_call>";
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
        assert_eq!(
            answer(&format, true).map(|payload| payload["format"]["begin"].clone()),
            Some(value!("</t><a>"))
        );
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

    #[test]
    fn a_call_owed_on_a_prompt_that_opened_the_answer_is_read_from_inside_it() {
        use crate::{engine::Engine, formats::registry::Table, testing};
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
        assert_eq!(thought_end(&format), Some(value!("<u>")));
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
        let format = closed_two_ways().terminal("answer_end", "</a>");
        let format = format.transition("content", "answer_end", "outside");
        assert_eq!(format.validate(), Ok(()));
        let answer_end = |format: &Format| {
            answer(format, false).map(|payload| payload["format"]["elements"][1]["end"].clone())
        };
        assert_eq!(answer_end(&format), Some(value!("<e>")));
        let format = format.with_layout(Layout {
            answer: Some(Message {
                close: Some("</a>".into()),
                ..Message::default()
            }),
            ..Layout::default()
        });
        assert_eq!(answer_end(&format), Some(value!("</a>")));
    }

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
                excludes,
                tags,
                at_least_one,
                stop_after_first,
            } => Grammar::TriggeredTags {
                triggers,
                excludes,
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
        let tools = weather_tools();
        let plain = formats::gemma4();
        let bounded = formats::gemma4().marker_tokens(["<|\"|>", "<|tool_call>", "<tool_call|>"]);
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
            let tags = if reasoning_open {
                &payload["format"]["elements"][2]
            } else {
                &payload["format"]
            };
            let tags = if one_call { tags } else { &tags["elements"][0] };
            assert_eq!(tags["triggers"], triggers);
            assert_eq!(tags["tags"][0]["begin"], "<|tool_call>call:get_weather{");
        }
        assert_eq!(answer(&bounded, true), answer(&plain, true));
    }

    #[test]
    fn a_token_inside_a_longer_marker_is_cut_out_of_it() {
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
                excludes: vec!["<x>".to_string()],
                tags: vec![tag(Bound::Text("</a>".to_string()))],
                at_least_one: true,
                stop_after_first: false,
            },
            Grammar::TriggeredTags {
                triggers: vec!["<b>".to_string()],
                excludes: Vec::new(),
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

    #[test]
    fn several_required_calls_take_words_after_them_and_then_the_turns_end() {
        let tag = Tag::new("<c>", Grammar::ConstString("1".to_string()), "</c>");
        let count = Count {
            at_least_one: true,
            one: false,
            between: Some(""),
            last: "<end>",
        };
        assert_eq!(
            count.triggered(vec!["<c>".to_string()], vec![tag.clone()]),
            Grammar::Sequence(vec![
                count.separated(vec![tag.clone()]),
                Grammar::Optional(Box::new(Grammar::AnyText {
                    excludes: vec!["<c>".to_string(), "<end>".to_string()],
                })),
                Grammar::ConstString("<end>".to_string()),
            ])
        );
        assert_eq!(
            count.triggered_calls(vec!["<c>".to_string()], vec![tag.clone()], false),
            Grammar::Sequence(vec![
                count.separated(vec![tag.clone()]),
                Grammar::ConstString("<end>".to_string()),
            ])
        );
        let open = Count { last: "", ..count };
        assert_eq!(
            open.triggered_calls(vec!["<c>".to_string()], vec![tag.clone()], false),
            open.separated(vec![tag])
        );
    }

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
}
