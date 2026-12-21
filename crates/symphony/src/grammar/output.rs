//! The output grammar for a whole assistant turn of a table whose calls are addressed to a tool
//! ([`CallSyntax::Shaped`]): its thought, then either an answer or its calls.

mod build;
mod strict;
mod values;

use openai_protocol::common::Tool;
use serde_json::{Map, Value};

use self::{
    build::{Build, Json, Length, Tree},
    values::{Kind, Root, Source, ValueOption},
};
#[cfg(test)]
use super::schema::REQUIRED_COMPARED;
use super::{json_len, schema::Required, Bound, Grammar};
use crate::{
    format::{CallSyntax, Emits, Format, Whitespace},
    markers::Piece,
    shape::{Arguments, Atom, CallShape, Class, End, NameSource, Slot, ValueParser},
};

const BETWEEN_PARAMETERS: &str = "\n";

/// The keys a schema that declares none takes, as xgrammar's XML styles write them.
const FREE_KEY: &str = "[a-zA-Z_][a-zA-Z0-9_]*";

/// The characters a call's name never holds: `<` and the whitespace of xgrammar's regex `\s`,
/// spelled in its EBNF escapes, whose character classes take no `\s`.
const NAME_STOPS: &str = r"\f\n\r\t\v\u0020\u00a0<";

/// The texts of a turn that the table's rows declare.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputSpelling {
    thought: Option<Thought>,
    answer: Option<Answer>,
    call_lead: String,
    header_close: String,
    key_open: String,
    key_close: String,
    value_close: String,
    next_key_closes: bool,
    separator: String,
    call_end: String,
    call_terminators: Vec<String>,
    stops: Vec<String>,
    delimiters: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Thought {
    open: String,
    ends: Vec<String>,
    first: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Answer {
    open: String,
    closes: Vec<String>,
    end: Option<String>,
    whitespace: Whitespace,
}

/// Where the prompt leaves the model's turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputPosition {
    Start,
    InThought,
    AfterThought,
    InAnswer,
    InCall,
    Elsewhere,
}

/// How the request's tool choice shapes the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputChoice {
    Auto,
    Required,
    One,
}

/// The request's own constraint on the answer.
#[derive(Clone, Copy, Debug)]
pub enum OutputAnswer<'a> {
    Json(&'a Value),
    Regex(&'a str),
    /// An EBNF grammar; only xgrammar's own syntax (`::=`) composes into a turn.
    Ebnf(&'a str),
}

impl OutputAnswer<'_> {
    /// Whether the output grammar can hold it: not an EBNF grammar in Lark's syntax (`rule:`).
    pub fn composes(&self) -> bool {
        match self {
            Self::Ebnf(grammar) => grammar.contains("::="),
            Self::Json(_) | Self::Regex(_) => true,
        }
    }
}

/// What one request asks of an output grammar.
#[derive(Clone, Copy, Debug)]
pub struct Output<'a> {
    pub position: OutputPosition,
    pub declared: &'a [Tool],
    pub callable: &'a [Tool],
    pub choice: OutputChoice,
    pub parallel: bool,
    pub answer: Option<OutputAnswer<'a>>,
}

/// What one request asks of a whole turn's grammar ([`Format::turn_grammar`]).
#[derive(Clone, Copy, Debug)]
pub struct Turn<'a> {
    pub prompt: &'a str,
    pub continued: bool,
    pub declared: &'a [Tool],
    pub callable: &'a [Tool],
    pub choice: OutputChoice,
    pub parallel: bool,
    pub answer: Option<OutputAnswer<'a>>,
}

impl Format {
    /// `Ok(None)` where no grammar starts, or the tools pass the parameter limits or the grammar
    /// [`OutputSpelling::MAX_TAG_BYTES`], those two before any check; `Err` refuses what no grammar
    /// holds.
    pub fn turn_grammar(&self, turn: &Turn<'_>) -> Result<Option<Grammar>, String> {
        let Ok(spelling) = self.output_spelling() else {
            return Ok(None);
        };
        let forced = turn.choice != OutputChoice::Auto;
        let position = self.output_position(turn.prompt, turn.continued);
        if position == OutputPosition::InAnswer && forced {
            return Ok(None);
        }
        if OutputSpelling::check_parameter_counts(turn.callable).is_err() {
            return Ok(None);
        }
        let output = Output {
            position,
            declared: turn.declared,
            callable: turn.callable,
            choice: turn.choice,
            parallel: turn.parallel,
            answer: turn.answer.filter(|_| !forced),
        };
        // The grammar's length comes before the grammar: one over the bound is never built.
        let bound = OutputSpelling::MAX_TAG_BYTES;
        if spelling
            .measure(&Length::up_to(bound), &output)
            .is_none_or(|len| len > bound)
        {
            return Ok(None);
        }
        spelling.check_names(turn.declared)?;
        let own_grammar = matches!(
            output.answer,
            Some(OutputAnswer::Regex(_) | OutputAnswer::Ebnf(_))
        );
        let strict = turn
            .callable
            .iter()
            .any(|tool| tool.function.strict == Some(true));
        if own_grammar && !turn.callable.is_empty() && (strict || !turn.parallel) {
            return Err(
                "a strict tool, or parallel_tool_calls: false, cannot be held under tool_choice \
                 auto together with the request's own regex or ebnf"
                    .to_string(),
            );
        }
        if output.answer.is_some_and(|answer| !answer.composes()) {
            return Err(
                "the ebnf is in Lark's syntax, which this model's turn grammar cannot hold; \
                 write it in xgrammar's (root ::= ...)"
                    .to_string(),
            );
        }
        if let Some(why) = spelling.unenforced(&output) {
            return Err(why);
        }
        Ok(spelling.grammar(&output))
    }
}

struct Addressed<'s> {
    header_close: &'s str,
    key_open: &'s str,
    key_close: &'s str,
    value_close: &'s str,
    next_key_closes: bool,
}

impl<'s> Addressed<'s> {
    fn of(shape: &'s CallShape) -> Result<Self, String> {
        let not = |what: &str| format!("the table's calls are not addressed to a tool: {what}");
        let [Atom::Run {
            class: name,
            min: name_min,
            capture: Some(Slot::Name),
            ..
        }, Atom::Lit(header_close)] = &*shape.header.0
        else {
            return Err(not("the header is not a name and a literal"));
        };
        if shape.name != NameSource::Header || *name_min == 0 || !reads_names(name) {
            return Err(not(
                "the header does not read the name up to whitespace or <",
            ));
        }
        if !shape.trailer.0.is_empty() {
            return Err(not("a trailer before the call's close"));
        }
        let Arguments::Params { tag, ends, values } = &shape.arguments else {
            return Err(not("the arguments are not tagged parameters"));
        };
        if !matches!(
            values,
            ValueParser::Raw | ValueParser::Text { strip: false }
        ) {
            return Err(not("a value that is not read as raw text"));
        }
        let [Atom::Lit(key_open), Atom::Run {
            class: key,
            min: key_min,
            capture: Some(Slot::Key),
            ..
        }, Atom::Lit(after_key), Atom::Run {
            class: value,
            min: 0,
            max: None,
            greedy: false,
            capture: Some(Slot::Value),
        }] = &*tag.0
        else {
            return Err(not("a parameter that is not a key's tag and a value"));
        };
        let Some(key_close) = after_key
            .strip_suffix('\n')
            .filter(|close| !close.is_empty())
        else {
            return Err(not("a key's tag not followed by a newline"));
        };
        let key_stop = key_close.chars().next().unwrap_or('\n');
        if *key_min == 0 || key.contains(key_stop) || *value != Class::any() {
            return Err(not("a key or a value read otherwise"));
        }
        let closed = |end: &'s End| match (&*end.consume.0, &*end.ahead.0) {
            ([Atom::Lit(close)], []) => close.strip_prefix('\n').filter(|close| !close.is_empty()),
            _ => None,
        };
        let next_key = |end: &End| {
            matches!((&*end.consume.0, &*end.ahead.0),
                ([Atom::Lit(newline)], [Atom::Lit(next)]) if &**newline == "\n" && next == key_open)
        };
        let (value_close, next_key_closes) = match &**ends {
            [close] => (closed(close), false),
            [close, next] if next_key(next) => (closed(close), true),
            _ => (None, false),
        };
        let Some(value_close) = value_close else {
            return Err(not("a value's close that is not a newline and a literal"));
        };
        Ok(Self {
            header_close,
            key_open,
            key_close,
            value_close,
            next_key_closes,
        })
    }
}

fn reads_names(class: &Class) -> bool {
    let stops = [' ', '\t', '\n', '\r', '<'];
    let names = [
        'a', 'Z', '0', '_', '-', '.', ':', '/', '"', '>', '=', '\u{e9}',
    ];
    !stops.iter().any(|&c| class.contains(c)) && names.iter().all(|&c| class.contains(c))
}

impl Format {
    /// The texts of this table's turns, or an error naming what its rows miss to give them.
    pub fn output_spelling(&self) -> Result<OutputSpelling, String> {
        let Some(CallSyntax::Shaped(shape)) = self.call_syntax() else {
            return Err("the table's calls are not given as data".to_string());
        };
        let spelling = Addressed::of(shape)?;
        let openers = self.turn_texts();
        if openers.is_empty() {
            return Err("the table names no turn opener or anchor".to_string());
        }
        let arguments = (0..self.states())
            .find(|&state| self.emits(state) == Emits::Arguments)
            .ok_or("the table has no arguments state")?;
        let exits = |state: usize| -> Vec<(&str, usize)> {
            let mut exits: Vec<(&str, usize)> = Vec::new();
            for (_, on, target) in self.transitions().filter(|&(from, _, _)| from == state) {
                let text = self.terminal_text(on);
                if !exits.iter().any(|(known, _)| *known == text) {
                    exits.push((text, target));
                }
            }
            exits
        };

        let start = 0;
        let reasoning = (0..self.states()).find(|&state| {
            self.emits(state) == Emits::Reasoning && self.path(start, state).is_some()
        });
        let (thought, home) = match reasoning {
            Some(reasoning) => {
                let open = self.path(start, reasoning).unwrap_or_default().concat();
                let closes: Vec<(&str, usize)> = exits(reasoning)
                    .into_iter()
                    .filter(|(text, _)| !self.is_stop_token(text))
                    .collect();
                let Some(&(_, home)) = closes.first() else {
                    return Err("the thought has no close".to_string());
                };
                if closes.iter().any(|&(_, target)| target != home) {
                    return Err("the thought's closes lead to different states".to_string());
                }
                let mut ends: Vec<String> =
                    closes.iter().map(|(text, _)| text.to_string()).collect();
                ends.sort_by_key(|end| std::cmp::Reverse(end.len()));
                let mut leads: Vec<char> =
                    ends.iter().filter_map(|end| end.chars().next()).collect();
                leads.sort_unstable();
                leads.dedup();
                let first = format!(
                    "[^{}]",
                    leads.iter().map(|&c| class_char(c)).collect::<String>()
                );
                (Some(Thought { open, ends, first }), home)
            }
            None => (None, start),
        };

        let call_stops: Vec<&str> = exits(arguments)
            .into_iter()
            .filter(|(text, _)| self.is_stop_token(text))
            .map(|(text, _)| text)
            .collect();
        let call_end = call_stops
            .first()
            .ok_or("no row out of a call is on a stop token")?
            .to_string();
        let call_lead = self
            .path(home, arguments)
            .ok_or("no markers lead from the turn to a call")?
            .concat();
        let joiner = exits(arguments)
            .into_iter()
            .filter(|(text, _)| !self.is_stop_token(text))
            .find_map(|(text, target)| {
                Some(format!("{text}{}", self.path(target, arguments)?.concat()))
            })
            .ok_or("no row out of a call leads to another call")?;
        let separator = joiner
            .strip_suffix(call_lead.as_str())
            .ok_or_else(|| {
                format!(
                    "the markers between two calls ({joiner:?}) do not end with a call's own \
                     ({call_lead:?})"
                )
            })?
            .to_string();
        let mut call_terminators: Vec<String> = Vec::new();
        for (text, _) in exits(arguments) {
            let terminator = openers
                .iter()
                .find_map(|opener| text.strip_suffix(opener).filter(|rest| !rest.is_empty()))
                .unwrap_or(text)
                .to_string();
            if !call_terminators.contains(&terminator) {
                call_terminators.push(terminator);
            }
        }

        let answer = (0..self.states()).find_map(|state| {
            let answers = self.emits(state) == Emits::Content && !self.is_framing(state);
            let open = answers.then(|| self.path(home, state)).flatten()?.concat();
            let texts: Vec<&str> = exits(state).into_iter().map(|(text, _)| text).collect();
            let closes: Vec<String> = texts
                .iter()
                .filter(|text| {
                    !call_stops.contains(text)
                        && !texts
                            .iter()
                            .any(|other| other.len() < text.len() && text.contains(other))
                })
                .map(|text| text.to_string())
                .collect();
            let end = texts
                .iter()
                .find(|text| self.is_stop_token(text) && !call_stops.contains(text))
                .map(|text| text.to_string());
            Some(Answer {
                open,
                closes,
                end,
                whitespace: self.answer_whitespace(),
            })
        });

        let tokens = self.marker_token_texts();
        let holds_token = |text: &str| tokens.iter().any(|token| text.contains(token.as_str()));
        let mut delimiters = vec![spelling.value_close.to_string()];
        delimiters.extend(tokens.iter().cloned());
        for (text, _) in exits(arguments) {
            if !holds_token(text) && !delimiters.iter().any(|known| known == text) {
                delimiters.push(text.to_string());
            }
        }

        Ok(OutputSpelling {
            thought,
            answer,
            call_lead,
            header_close: spelling.header_close.to_string(),
            key_open: spelling.key_open.to_string(),
            key_close: spelling.key_close.to_string(),
            value_close: spelling.value_close.to_string(),
            next_key_closes: spelling.next_key_closes,
            separator,
            call_end,
            call_terminators,
            stops: self.stop_token_texts().to_vec(),
            delimiters,
        })
    }

    /// Where `prompt`, the rendered prompt, leaves the model's turn, by replaying its markers past
    /// the turn's opener or last anchor.
    pub fn output_position(&self, prompt: &str, continued: bool) -> OutputPosition {
        let Some((at, tail, from)) = self.turn_start(prompt) else {
            return OutputPosition::Elsewhere;
        };
        if tail.is_empty() && from == 0 {
            let thought_before = continued
                && self
                    .turn_start(&prompt[..at])
                    .is_some_and(|(_, before, from)| {
                        self.walk(before, from)
                            .iter()
                            .any(|&state| self.emits(state) == Emits::Reasoning)
                    });
            return if thought_before {
                OutputPosition::AfterThought
            } else {
                OutputPosition::Start
            };
        }
        let state = self.walk(tail, from).last().copied().unwrap_or(from);
        match self.emits(state) {
            Emits::Reasoning => OutputPosition::InThought,
            Emits::Content if !self.is_framing(state) && state != 0 => OutputPosition::InAnswer,
            Emits::Arguments => OutputPosition::InCall,
            _ => OutputPosition::Elsewhere,
        }
    }

    fn walk(&self, text: &str, from: usize) -> Vec<usize> {
        let mut scanner = self.scanner();
        let mut states = vec![from];
        let fed = scanner.feed(text);
        let end = scanner.finish();
        for piece in fed.pieces().chain(end.pieces()) {
            if let Piece::Marker(index) = piece {
                let state = *states.last().unwrap_or(&from);
                if let Some(to) = self.next(state, index) {
                    states.push(to);
                }
            }
        }
        states
    }
}

impl OutputSpelling {
    /// Each JSON value carries the definitions it refers to, as a structural tag cannot refer to a
    /// schema written elsewhere.
    pub const MAX_TAG_BYTES: usize = 4 << 20;

    /// A tool's body compiles in a time that grows with the square of its parameters.
    pub const MAX_TOOL_PARAMETERS: usize = 1024;

    /// The most parameters the tools of one turn may declare together
    /// ([`Self::check_parameter_counts`]).
    pub const MAX_TOTAL_PARAMETERS: usize = 4096;

    /// Refuses a tool that declares more than [`Self::MAX_TOOL_PARAMETERS`] parameters, naming it
    /// and the limit, then tools that declare more than [`Self::MAX_TOTAL_PARAMETERS`] together.
    pub fn check_parameter_counts(tools: &[Tool]) -> Result<(), String> {
        let mut total: usize = 0;
        for tool in tools {
            let count = tool
                .function
                .parameters_schema()
                .get("properties")
                .and_then(Value::as_object)
                .map_or(0, Map::len);
            if count > Self::MAX_TOOL_PARAMETERS {
                return Err(format!(
                    "tool '{}' declares {count} parameters, over this model's limit of {} \
                     parameters per tool",
                    tool.function.name,
                    Self::MAX_TOOL_PARAMETERS
                ));
            }
            total = total.saturating_add(count);
        }
        if total > Self::MAX_TOTAL_PARAMETERS {
            return Err(format!(
                "the tools declare {total} parameters together, over this model's limit of {} \
                 parameters per request",
                Self::MAX_TOTAL_PARAMETERS
            ));
        }
        Ok(())
    }

    /// Refuses tools whose calls the grammar cannot write so that the table reads them back, such
    /// as a name the call's header cannot read whole or a parameters schema that is not an object.
    pub fn check_tools(&self, tools: &[Tool]) -> Result<(), String> {
        for tool in tools {
            let name = &tool.function.name;
            self.check_name(name)?;
            let parameters = tool.function.parameters_schema();
            let object = parameters.as_object().filter(|schema| {
                schema
                    .get("type")
                    .is_none_or(|kind| kind.as_str() == Some("object"))
            });
            let Some(object) = object else {
                return Err(format!(
                    "tool '{name}': this model's call format takes an object parameters schema"
                ));
            };
            let declared = object.get("properties").and_then(Value::as_object);
            let required = object.get("required").and_then(Value::as_array);
            for key in required.into_iter().flatten() {
                if !key
                    .as_str()
                    .is_some_and(|key| declared.is_some_and(|d| d.contains_key(key)))
                {
                    return Err(format!(
                        "tool '{name}': required parameter {key} is not among its properties"
                    ));
                }
            }
            for (key, schema) in declared.into_iter().flatten() {
                if schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
                {
                    return Err(format!(
                        "tool '{name}': parameter '{key}' has an empty enum"
                    ));
                }
                self.check_key(name, key)?;
                if string_enum(schema)
                    .is_some_and(|values| values.iter().any(|v| self.holds_delimiter(v)))
                {
                    return Err(format!(
                        "tool '{name}': a value of parameter '{key}' holds a delimiter of \
                         this model's call format"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Refuses a tool whose name the table cannot read back, or a parameter a call cannot name, for
    /// every tool the request declares.
    pub fn check_names(&self, tools: &[Tool]) -> Result<(), String> {
        for tool in tools {
            let name = &tool.function.name;
            self.check_name(name)?;
            if let Some(object) = tool.function.parameters_schema().as_object() {
                for key in object
                    .get("properties")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .map(|(key, _)| key)
                {
                    self.check_key(name, key)?;
                }
            }
        }
        Ok(())
    }

    fn check_name(&self, name: &str) -> Result<(), String> {
        if self.readable_name(name) {
            return Ok(());
        }
        Err(format!(
            "tool name '{name}' cannot be read back from this model's call format (it must be \
             non-empty, without whitespace or '<')"
        ))
    }

    fn check_key(&self, name: &str, key: &str) -> Result<(), String> {
        let key_stop = self.key_close.chars().next();
        if key.is_empty()
            || key_stop.is_some_and(|stop| key.contains(stop))
            || self.holds_delimiter(key)
        {
            return Err(format!(
                "tool '{name}': parameter name '{key}' cannot be written in this model's call \
                 format"
            ));
        }
        Ok(())
    }

    fn readable_name(&self, name: &str) -> bool {
        !name.is_empty()
            && !name.chars().any(|c| c == '<' || c.is_whitespace())
            && !name.contains(self.header_close.as_str())
            && !self.holds_delimiter(name)
    }

    fn holds_delimiter(&self, text: &str) -> bool {
        self.delimiters
            .iter()
            .any(|delimiter| text.contains(delimiter.as_str()))
    }
}

fn string_enum(schema: &Value) -> Option<Vec<&String>> {
    if let Some(Value::String(value)) = schema.get("const") {
        return Some(vec![value]);
    }
    let values: Vec<&String> = schema
        .get("enum")?
        .as_array()?
        .iter()
        .map(|v| match v {
            Value::String(s) => Some(s),
            _ => None,
        })
        .collect::<Option<_>>()?;
    (!values.is_empty()).then_some(values)
}

fn class_char(c: char) -> String {
    if r"\]^-[".contains(c) {
        format!("\\{c}")
    } else {
        c.to_string()
    }
}

impl OutputSpelling {
    /// The output grammar `request` asks for, or `None` where none starts, as at
    /// [`OutputPosition::Elsewhere`] or where a call is asked for and none is callable.
    pub fn grammar(&self, request: &Output<'_>) -> Option<Grammar> {
        self.build(&Tree::default(), request)
    }

    /// The length of the text [`Grammar::payload_text`] writes for [`OutputSpelling::grammar`], or
    /// `None` where that is `None`, worked out without building the grammar.
    pub fn payload_len(&self, request: &Output<'_>) -> Option<usize> {
        self.measure(&Length::new(), request)
    }

    fn measure(&self, length: &Length, request: &Output<'_>) -> Option<usize> {
        let format = self.build(length, request)?;
        let payload = json_len(&serde_json::json!({"format": null})) - json_len(&Value::Null);
        Some(payload.saturating_add(format))
    }

    fn build<B: Build>(&self, b: &B, request: &Output<'_>) -> Option<B::Node> {
        let thought = match request.position {
            OutputPosition::Start => self.thought.as_ref().map(|thought| {
                b.tag(
                    thought.open.clone(),
                    b.sequence(vec![
                        b.leaf(Grammar::Regex(thought.first.clone())),
                        b.leaf(self.thought_text()),
                    ]),
                    Bound::Texts(thought.ends.clone()),
                )
            }),
            OutputPosition::InThought => {
                let thought = self.thought.as_ref()?;
                Some(b.tag(
                    String::new(),
                    b.leaf(self.thought_text()),
                    Bound::Texts(thought.ends.clone()),
                ))
            }
            OutputPosition::AfterThought => None,
            OutputPosition::InAnswer => {
                if request.answer.is_some() {
                    return None;
                }
                return Some(sequence(b, self.answer_rest(b, None)?));
            }
            OutputPosition::InCall => return Some(self.rest_of_call(b, request)),
            OutputPosition::Elsewhere => return None,
        };
        let output = self.output(b, request)?;
        Some(sequence(b, thought.into_iter().chain([output]).collect()))
    }

    fn thought_text(&self) -> Grammar {
        Grammar::AnyText {
            excludes: self.stops.clone(),
        }
    }

    fn output<B: Build>(&self, b: &B, request: &Output<'_>) -> Option<B::Node> {
        let answer = || self.answer(b, request.answer);
        let Some(call) = self.call(b, request) else {
            return match request.choice {
                OutputChoice::Auto => answer(),
                OutputChoice::Required | OutputChoice::One => None,
            };
        };
        let mut run = vec![call.clone()];
        if request.parallel && request.choice != OutputChoice::One {
            run.push(self.more_calls(b, call));
        }
        run.push(self.call_end(b));
        let calls = b.sequence(run);
        match (request.choice, answer()) {
            (OutputChoice::Auto, Some(answer)) => Some(b.or(vec![calls, answer])),
            _ => Some(calls),
        }
    }

    fn rest_of_call<B: Build>(&self, b: &B, request: &Output<'_>) -> B::Node {
        let mut rest = vec![b.leaf(Grammar::AnyText {
            excludes: vec![self.separator.clone()],
        })];
        if request.parallel && request.choice != OutputChoice::One {
            rest.extend(self.call(b, request).map(|call| self.more_calls(b, call)));
        }
        rest.push(self.call_end(b));
        b.sequence(rest)
    }

    fn more_calls<B: Build>(&self, b: &B, call: B::Node) -> B::Node {
        b.star(b.sequence(vec![
            b.leaf(Grammar::ConstString(self.separator.clone())),
            call,
        ]))
    }

    /// An engine whose matcher stops on its token takes it as the grammar's end, not as its text.
    fn call_end<B: Build>(&self, b: &B) -> B::Node {
        b.optional(b.leaf(Grammar::ConstString(self.call_end.clone())))
    }

    fn call<B: Build>(&self, b: &B, request: &Output<'_>) -> Option<B::Node> {
        if request.callable.is_empty() {
            return None;
        }
        let mut calls: Vec<B::Node> = request
            .callable
            .iter()
            .map(|tool| {
                let name = &tool.function.name;
                let header = format!("{}{name}{}", self.call_lead, self.header_close);
                b.sequence(vec![
                    b.leaf(Grammar::ConstString(header)),
                    self.arguments_in(b, tool.function.parameters_schema()),
                ])
            })
            .collect();
        if request.choice == OutputChoice::Auto {
            let names: Vec<&str> = request
                .declared
                .iter()
                .map(|tool| tool.function.name.as_str())
                .collect();
            let header = b.sequence(vec![
                b.leaf(Grammar::ConstString(self.call_lead.clone())),
                b.leaf(Grammar::Ebnf(other_names(&names, &self.header_close))),
            ]);
            calls.push(b.sequence(vec![header, self.arguments_in(b, &Value::Bool(true))]));
        }
        Some(one_of(b, calls))
    }

    fn answer<B: Build>(&self, b: &B, format: Option<OutputAnswer<'_>>) -> Option<B::Node> {
        let open = b.leaf(Grammar::ConstString(self.answer.as_ref()?.open.clone()));
        let rest = self.answer_rest(b, format)?;
        Some(b.sequence([vec![open], rest].concat()))
    }

    fn answer_rest<B: Build>(
        &self,
        b: &B,
        format: Option<OutputAnswer<'_>>,
    ) -> Option<Vec<B::Node>> {
        let answer = self.answer.as_ref()?;
        let body = match format {
            None => b.leaf(Grammar::AnyText {
                excludes: answer.closes.clone(),
            }),
            Some(OutputAnswer::Json(schema)) => b.schema(schema, answer.whitespace),
            Some(OutputAnswer::Regex(pattern)) => b.leaf(Grammar::Regex(pattern.to_string())),
            Some(OutputAnswer::Ebnf(grammar)) => b.leaf(Grammar::Ebnf(grammar.to_string())),
        };
        let mut rest = vec![body];
        rest.extend(
            answer
                .end
                .as_ref()
                .map(|end| b.optional(b.leaf(Grammar::ConstString(end.clone())))),
        );
        Some(rest)
    }

    #[cfg(test)]
    fn arguments(&self, schema: &Value) -> Grammar {
        self.arguments_in(&Tree::default(), schema)
    }

    fn arguments_in<B: Build>(&self, b: &B, schema: &Value) -> B::Node {
        if self.next_key_closes {
            let joined = self.parameters_in(b, schema, Syntax::Joined);
            let last = self.parameters_in(b, schema, Syntax::Last);
            lenient(b, joined, last, &self.key_open)
        } else {
            closed(b, self.parameters_in(b, schema, Syntax::Closed))
        }
    }

    fn raw_excludes(&self, syntax: Syntax) -> Vec<String> {
        let mut excludes = self.call_terminators.clone();
        excludes.push(self.value_close.clone());
        if syntax != Syntax::Closed {
            excludes.push(format!("{BETWEEN_PARAMETERS}{}", self.key_open));
        }
        excludes
    }

    #[cfg(test)]
    fn parameters(&self, schema: &Value, syntax: Syntax) -> Parameters<Grammar> {
        self.parameters_in(&Tree::default(), schema, syntax)
    }

    fn parameters_in<B: Build>(
        &self,
        b: &B,
        schema: &Value,
        syntax: Syntax,
    ) -> Parameters<B::Node> {
        let root = Root(schema);
        let raw = self.raw_excludes(syntax);
        let parameter = |key: Key<'_>, schema: &Value| {
            let values: Vec<B::Node> = root
                .options(schema)
                .iter()
                .filter_map(|option| self.value(b, root, option, &raw))
                .collect();
            (!values.is_empty()).then(|| self.parameter(b, key, one_of(b, values), syntax))
        };
        match root.resolved() {
            Value::Object(object) => {
                let additional = match object.get("additionalProperties") {
                    Some(Value::Bool(false)) => None,
                    Some(additional) => parameter(Key::Free, additional),
                    None if object.contains_key("properties") => None,
                    None => parameter(Key::Free, &values::ANY),
                };
                let required: Vec<&str> = object
                    .get("required")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .collect();
                let required = Required::from(required);
                let declared = object
                    .get("properties")
                    .and_then(Value::as_object)
                    .into_iter()
                    .flatten()
                    .filter_map(|(key, schema)| {
                        Some(Parameter {
                            key: key.clone(),
                            grammar: parameter(Key::Declared(key), schema)?,
                            required: required.holds(key),
                        })
                    })
                    .collect();
                Parameters {
                    declared,
                    additional,
                }
            }
            Value::Bool(false) => Parameters {
                declared: Vec::new(),
                additional: None,
            },
            _ => Parameters {
                declared: Vec::new(),
                additional: parameter(Key::Free, &values::ANY),
            },
        }
    }

    fn parameter<B: Build>(&self, b: &B, key: Key<'_>, value: B::Node, syntax: Syntax) -> B::Node {
        let key_close = format!("{}{BETWEEN_PARAMETERS}", self.key_close);
        let close = format!("{BETWEEN_PARAMETERS}{}", self.value_close);
        match syntax {
            Syntax::Closed => b.sequence(vec![
                separator(b),
                key.tag(b, &self.key_open, &key_close, value, Bound::Text(close)),
            ]),
            Syntax::Joined => {
                let next = &self.key_open;
                let ends = vec![
                    format!("{close}{next}"),
                    format!("{close}{BETWEEN_PARAMETERS}{next}"),
                    format!("{BETWEEN_PARAMETERS}{next}"),
                ];
                key.tag(b, "", &key_close, value, Bound::Texts(ends))
            }
            Syntax::Last => key.tag(b, "", &key_close, value, Bound::Text(close)),
        }
    }

    fn value<B: Build>(
        &self,
        b: &B,
        root: Root<'_>,
        option: &ValueOption<'_>,
        raw: &[String],
    ) -> Option<B::Node> {
        if option.kind == Kind::String {
            let text = || {
                b.leaf(Grammar::AnyText {
                    excludes: raw.to_vec(),
                })
            };
            return Some(match &option.source {
                Source::Literal(value) => {
                    let value = value.as_str()?;
                    if raw.iter().any(|word| value.contains(word.as_str())) {
                        return None;
                    }
                    b.leaf(Grammar::ConstString(value.to_string()))
                }
                Source::Schema(schema) => match schema.get("pattern").and_then(Value::as_str) {
                    Some(pattern) if values::compiles(pattern) => {
                        b.leaf(Grammar::Regex(pattern.to_string()))
                    }
                    _ => text(),
                },
                Source::Any => text(),
            });
        }
        let json = match &option.source {
            Source::Schema(schema) => Json::Schema(schema, option.kind),
            Source::Literal(value) => Json::Literal(value),
            Source::Any => Json::Any(option.kind),
        };
        Some(b.value(json, root, &self.call_terminators))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Syntax {
    Closed,
    Joined,
    Last,
}

#[derive(Clone, Copy, Debug)]
enum Key<'a> {
    Declared(&'a str),
    Free,
}

impl Key<'_> {
    fn tag<B: Build>(
        &self,
        b: &B,
        prefix: &str,
        suffix: &str,
        content: B::Node,
        end: Bound,
    ) -> B::Node {
        match self {
            Self::Declared(key) => b.tag(format!("{prefix}{key}{suffix}"), content, end),
            Self::Free => b.sequence(vec![
                b.leaf(Grammar::ConstString(prefix.to_string())),
                b.leaf(Grammar::Regex(FREE_KEY.to_string())),
                b.leaf(Grammar::ConstString(suffix.to_string())),
                content,
                match end {
                    Bound::Text(text) => b.leaf(Grammar::ConstString(text)),
                    Bound::Texts(texts) => one_of(
                        b,
                        texts
                            .into_iter()
                            .map(|text| b.leaf(Grammar::ConstString(text)))
                            .collect(),
                    ),
                },
            ]),
        }
    }
}

struct Parameters<N> {
    declared: Vec<Parameter<N>>,
    additional: Option<N>,
}

struct Parameter<N> {
    key: String,
    grammar: N,
    required: bool,
}

fn closed<B: Build>(
    b: &B,
    Parameters {
        declared,
        additional,
    }: Parameters<B::Node>,
) -> B::Node {
    let additional = additional.map(|parameter| b.star(parameter));
    let lists: Vec<B::Node> = orders(&declared, |parameter| &parameter.key)
        .into_iter()
        .map(|order| {
            order
                .into_iter()
                .map(|parameter| listed(b, parameter.grammar.clone(), parameter.required))
                .chain(additional.clone())
                .collect::<Vec<_>>()
        })
        .filter(|list| !list.is_empty())
        .map(|list| b.sequence(list))
        .collect();
    if lists.is_empty() {
        b.leaf(Grammar::ConstString(String::new()))
    } else {
        one_of(b, lists)
    }
}

struct Lenient<N> {
    key: String,
    joined: N,
    last: N,
    required: bool,
}

impl<N: Clone> Lenient<N> {
    fn joined<B: Build<Node = N>>(&self, b: &B) -> N {
        listed(b, self.joined.clone(), self.required)
    }
}

fn lenient<B: Build>(
    b: &B,
    joined: Parameters<B::Node>,
    last: Parameters<B::Node>,
    key_open: &str,
) -> B::Node {
    let declared: Vec<Lenient<B::Node>> = joined
        .declared
        .into_iter()
        .zip(last.declared)
        .map(|(joined, last)| Lenient {
            key: joined.key,
            joined: joined.grammar,
            last: last.grammar,
            required: joined.required,
        })
        .collect();
    let additional = joined.additional.zip(last.additional);
    let mut lists = Vec::new();
    for order in orders(&declared, |parameter| &parameter.key) {
        if !order.is_empty() {
            let first = order
                .iter()
                .rposition(|parameter| parameter.required)
                .unwrap_or(0);
            let mut list: Vec<B::Node> = order[..first].iter().map(|p| p.joined(b)).collect();
            list.push(last_present(b, &order[first..]));
            lists.push(b.sequence(list));
        }
        if let Some((joined, last)) = &additional {
            let mut list: Vec<B::Node> = order.iter().map(|p| p.joined(b)).collect();
            list.extend([b.star(joined.clone()), last.clone()]);
            lists.push(b.sequence(list));
        }
    }
    if lists.is_empty() {
        return b.leaf(Grammar::ConstString(String::new()));
    }
    let arguments = b.sequence(vec![
        separator(b),
        b.leaf(Grammar::ConstString(key_open.to_string())),
        one_of(b, lists),
    ]);
    if declared.iter().any(|parameter| parameter.required) {
        arguments
    } else {
        b.optional(arguments)
    }
}

fn last_present<B: Build>(b: &B, parameters: &[&Lenient<B::Node>]) -> B::Node {
    if let [only] = parameters {
        return only.last.clone();
    }
    let (head, tail) = parameters.split_at(parameters.len() / 2);
    let mut after_head: Vec<B::Node> = head.iter().map(|parameter| parameter.joined(b)).collect();
    after_head.push(last_present(b, tail));
    b.or(vec![last_present(b, head), b.sequence(after_head)])
}

/// The model writes them in the schema's order or sorted by key.
fn orders<P>(parameters: &[P], key: impl Fn(&P) -> &str) -> Vec<Vec<&P>> {
    let declared: Vec<&P> = parameters.iter().collect();
    let mut sorted = declared.clone();
    sorted.sort_by_key(|parameter| key(parameter));
    if sorted
        .iter()
        .map(|parameter| key(parameter))
        .eq(declared.iter().map(|parameter| key(parameter)))
    {
        vec![declared]
    } else {
        vec![declared, sorted]
    }
}

fn listed<B: Build>(b: &B, parameter: B::Node, required: bool) -> B::Node {
    if required {
        parameter
    } else {
        b.optional(parameter)
    }
}

fn separator<B: Build>(b: &B) -> B::Node {
    b.optional(b.leaf(Grammar::ConstString(BETWEEN_PARAMETERS.to_string())))
}

fn sequence<B: Build>(b: &B, mut elements: Vec<B::Node>) -> B::Node {
    if elements.len() == 1 {
        return elements.remove(0);
    }
    b.sequence(elements)
}

fn one_of<B: Build>(b: &B, mut elements: Vec<B::Node>) -> B::Node {
    if elements.len() == 1 {
        return elements.remove(0);
    }
    b.or(elements)
}

/// The close inside the name's own rules lets the engine tell a token that ends the name and opens
/// the close without looking past the grammar.
fn other_names(names: &[&str], close: &str) -> String {
    #[derive(Default)]
    struct Node {
        children: Vec<(char, usize)>,
        end: bool,
    }

    fn escaped(c: char, meta: &str) -> String {
        if c.is_control() || meta.contains(c) {
            format!("\\U{:08x}", u32::from(c))
        } else {
            c.to_string()
        }
    }

    fn string(text: &str) -> String {
        let text: String = text.chars().map(|c| escaped(c, "\"\\")).collect();
        format!("\"{text}\"")
    }

    // Taken in order, each name parts from the one before it at a character greater than the last
    // child of the node, so the trie is in rule order and a name follows only last children.
    let mut sorted = names.to_vec();
    sorted.sort_unstable();
    let mut trie = vec![Node::default()];
    for name in sorted {
        let mut at = 0;
        for c in name.chars() {
            at = match trie[at].children.last() {
                Some(&(last, child)) if last == c => child,
                _ => {
                    let child = trie.len();
                    trie[at].children.push((c, child));
                    trie.push(Node::default());
                    child
                }
            };
        }
        trie[at].end = true;
    }
    let close = string(close);
    let mut out = vec![
        "root ::= n0".to_string(),
        format!("t ::= [^{NAME_STOPS}]* {close}"),
    ];
    // The rule of each node; the root's has no close, as a name has not started there.
    for (at, node) in trie.iter().enumerate() {
        let others: String = node
            .children
            .iter()
            .map(|&(c, _)| escaped(c, r"\]^-["))
            .collect();
        let mut branches = vec![format!("[^{NAME_STOPS}{others}] t")];
        for &(c, child) in &node.children {
            branches.push(format!("{} n{child}", string(&c.to_string())));
        }
        if at > 0 && !node.end {
            branches.push(close.clone());
        }
        out.push(format!("n{at} ::= {}", branches.join(" | ")));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests;
