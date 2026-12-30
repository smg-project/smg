//! The structural tag of a call given as data (`CallSyntax::Shaped`), written as the table's
//! [`Layout`] says the model's chat template writes one.

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    calls, json,
    schema::{self, shape as typed, Definitions, Required},
    CallMarkers, Count, Grammar, Tag, WayIn,
};
use crate::{
    format::{Emits, Format},
    shape::{Arguments, Atom, CallShape, End, Layout, Nested, Segment, Slot, Spellings, Words},
};

const INDEX: &str = "[0-9]+";

#[derive(Clone)]
struct Call {
    lead: String,
    begin: String,
    arguments: Grammar,
}

/// `None` when the layout does not fit the table, a value's end holds no text, or no tool can be
/// called through the header.
pub(super) fn calls(
    format: &Format,
    shape: &CallShape,
    layout: &Layout,
    markers: Option<&CallMarkers<'_>>,
    ways_in: &[WayIn<'_>],
    tools: &[&Tool],
    count: Count<'_>,
) -> Option<Grammar> {
    layout.check(format).ok()?;
    let state = (0..format.states()).find(|&state| format.emits(state) == Emits::Arguments)?;
    let terminals = rows(format, |from, to| from != state && to == state);
    let exits = rows(format, |from, to| from == state && to != state);
    let writing = Writing::of(format, shape, layout, &exits)?;
    let call = &layout.call;
    let tail = format!(
        "{}{}{}",
        writing.closing(),
        call.trailer,
        call.close.as_deref().unwrap_or("")
    );
    let one = count.one || layout.between_calls.is_none();
    // Where the stop closes the last call, no call is owed and more than one is allowed, there is
    // no tag: free text after it would be the call's own (see the module documentation).
    if call.close.is_none() && !one && !count.at_least_one {
        return None;
    }
    let in_a_row = (call.close.is_none() || count.at_least_one) && !one;
    let end = match (in_a_row, one) {
        (false, true) => format!("{tail}{}", layout.after_calls),
        _ => tail.clone(),
    };
    let limited = end.is_empty();
    let mut written: Vec<Call> = Vec::new();
    for tool in tools {
        let name = &tool.function.name;
        let Some(arguments) = writing.of_tool(shape, layout, tool, limited) else {
            continue;
        };
        let (lead, _) = call.lead.around_the_value(name, "");
        for terminal in &terminals {
            if layout.header_for(shape, terminal, name).is_none() {
                continue;
            }
            let (begin, numbered) = call.header.around_the_index(name);
            let (begin, arguments) = match numbered {
                None => (
                    format!("{terminal}{begin}{}", call.before),
                    arguments.clone(),
                ),
                Some(rest) => (
                    format!("{terminal}{begin}"),
                    sequence(vec![
                        Grammar::Regex(INDEX.to_string()),
                        text(&format!("{rest}{}", call.before)),
                        arguments.clone(),
                    ]),
                ),
            };
            written.push(Call {
                lead: lead.clone(),
                begin,
                arguments,
            });
        }
    }
    if written.is_empty() {
        return None;
    }
    // A block's calls are closed by a terminal, never by the stop.
    if let Some(markers) = markers.filter(|markers| markers.block.is_some()) {
        call.close.as_ref()?;
        let count = Count { one, ..count };
        let calls = written
            .iter()
            .map(|call| {
                let begin = format!("{}{}", call.lead, call.begin);
                (begin, call.arguments.clone(), tail.clone())
            })
            .collect();
        return Some(calls::in_block(
            markers,
            ways_in,
            calls,
            count,
            |one_call| count.calls(one_call),
        ));
    }
    if in_a_row {
        let tags = written
            .iter()
            .map(|call| {
                let begin = format!("{}{}", call.lead, call.begin);
                Tag::new(begin, call.arguments.clone(), end.clone())
            })
            .collect();
        let calls = Grammar::TagsWithSeparator {
            tags,
            separator: layout.between_calls.as_deref().unwrap_or("").to_string(),
            at_least_one: true,
            stop_after_first: false,
        };
        return Some(sequence(vec![calls, text(&layout.after_calls)]));
    }
    let tags = written
        .iter()
        .map(|call| Tag::new(call.begin.clone(), call.arguments.clone(), end.clone()))
        .collect();
    let triggered = Grammar::TriggeredTags {
        triggers: terminals
            .iter()
            .map(|terminal| terminal.to_string())
            .collect(),
        excludes: Vec::new(),
        tags,
        at_least_one: count.at_least_one,
        stop_after_first: one,
    };
    match lead(&written) {
        Some(lead) if count.at_least_one => Some(Grammar::Sequence(vec![lead, triggered])),
        _ => Some(triggered),
    }
}

fn rows(format: &Format, which: impl Fn(usize, usize) -> bool) -> Vec<&str> {
    let mut texts: Vec<&str> = Vec::new();
    for (from, on, to) in format.transitions() {
        let text = format.terminal_text(on);
        if which(from, to) && !texts.contains(&text) {
            texts.push(text);
        }
    }
    texts
}

fn lead(calls: &[Call]) -> Option<Grammar> {
    let mut leads: Vec<&str> = Vec::new();
    for call in calls {
        if !call.lead.is_empty() && !leads.contains(&call.lead.as_str()) {
            leads.push(&call.lead);
        }
    }
    match leads.as_slice() {
        [] => None,
        [only] => Some(text(only)),
        many => Some(Grammar::Or(many.iter().map(|lead| text(lead)).collect())),
    }
}

enum Writing<'l> {
    Parameters {
        parameters: Parameters<'l>,
        values: Values,
    },
    /// The texts no string or key of the value may hold: the exits, for a table that keeps them
    /// out of its JSON ([`Format::json_holds_no_exit`]), and nothing for any other.
    Json { excludes: Vec<String> },
}

impl<'l> Writing<'l> {
    fn of(format: &Format, shape: &CallShape, layout: &'l Layout, exits: &[&str]) -> Option<Self> {
        match &shape.arguments {
            Arguments::Params { ends, .. } => Some(Self::Parameters {
                parameters: Parameters::of(layout),
                values: Values {
                    excludes: excludes(ends, exits)?,
                    spellings: layout.values,
                },
            }),
            Arguments::Json(_) => Some(Self::Json {
                excludes: if format.json_holds_no_exit() {
                    exits.iter().map(|exit| (*exit).to_string()).collect()
                } else {
                    Vec::new()
                },
            }),
            Arguments::Envelope { .. } => None,
        }
    }

    fn closing(&self) -> &str {
        match self {
            Self::Parameters { parameters, .. } => parameters.closing,
            Self::Json { .. } => "",
        }
    }

    fn of_tool(
        &self,
        shape: &CallShape,
        layout: &Layout,
        tool: &Tool,
        limited: bool,
    ) -> Option<Grammar> {
        match self {
            Self::Parameters { parameters, values } => {
                parameters.of_tool(shape, layout, values, tool, limited)
            }
            Self::Json { excludes } => Some(json::arguments_without(tool, excludes)),
        }
    }
}

struct Parameters<'l> {
    terminator: &'l str,
    separator: &'l str,
    closing: &'l str,
}

impl<'l> Parameters<'l> {
    fn of(layout: &'l Layout) -> Self {
        let (between, after) = (&*layout.call.between, &*layout.call.after);
        let common = between
            .char_indices()
            .zip(after.chars())
            .find(|&((_, a), b)| a != b)
            .map_or_else(|| between.len().min(after.len()), |((at, _), _)| at);
        Self {
            terminator: &between[..common],
            separator: &between[common..],
            closing: &after[common..],
        }
    }

    /// A tag the stop ends (`limited`) holds no repetition, which an engine cannot end, so a schema
    /// without properties takes at most one parameter there and its pairs stay joined.
    fn of_tool(
        &self,
        shape: &CallShape,
        layout: &Layout,
        values: &Values,
        tool: &Tool,
        limited: bool,
    ) -> Option<Grammar> {
        let parameters = tool.function.parameters_schema();
        let properties = parameters
            .get("properties")
            .and_then(Value::as_object)
            .filter(|properties| !properties.is_empty());
        let Some(properties) = properties else {
            return if schema::is_closed_empty_root(parameters, Definitions::of(parameters)) {
                Some(text(""))
            } else {
                self.any(layout, values, limited)
            };
        };
        let required: Vec<&str> = parameters
            .get("required")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let required = Required::from(required);
        let definitions = Definitions::of(parameters);
        let mut pairs: Vec<(Grammar, bool)> = Vec::new();
        for (key, property) in properties {
            let required = required.holds(key);
            let Some((before, after)) = layout.parameter_for(shape, key) else {
                if required {
                    return None;
                }
                continue;
            };
            let after = format!("{after}{}", self.terminator);
            if limited && after.is_empty() {
                return None;
            }
            let value = values.of(property, definitions);
            pairs.push((sequence(vec![text(&before), value, text(&after)]), required));
        }
        if !self.separator.is_empty() && !limited {
            let weights: Vec<(usize, bool)> = pairs
                .iter()
                .map(|(pair, required)| (pair.nodes(), *required))
                .collect();
            if schema::takes_alternatives(&weights) {
                return Some(schema::alternatives(&pairs, self.separator));
            }
        }
        Some(self.joined(pairs))
    }

    /// Any parameters, as the layout writes them: at most one in a tag the stop ends (`limited`).
    fn any(&self, layout: &Layout, values: &Values, limited: bool) -> Option<Grammar> {
        let any = sequence(vec![any_parameter(layout, values)?, text(self.terminator)]);
        if limited {
            return Some(Grammar::Optional(Box::new(any)));
        }
        let more = Grammar::Star(Box::new(sequence(vec![text(self.separator), any.clone()])));
        Some(Grammar::Optional(Box::new(sequence(vec![any, more]))))
    }

    fn joined(&self, pairs: Vec<(Grammar, bool)>) -> Grammar {
        if pairs.is_empty() {
            return text("");
        }
        if !self.separator.is_empty() {
            return schema::joined(&pairs, self.separator);
        }
        sequence(
            pairs
                .into_iter()
                .map(|(pair, required)| {
                    if required {
                        pair
                    } else {
                        Grammar::Optional(Box::new(pair))
                    }
                })
                .collect(),
        )
    }
}

/// The key holds none of the texts a value may not hold either, since a terminal there would take
/// the call out of its region.
fn any_parameter(layout: &Layout, values: &Values) -> Option<Grammar> {
    let segments = &layout.call.parameter.0;
    let mut parts: Vec<Grammar> = Vec::new();
    for (at, segment) in segments.iter().enumerate() {
        parts.push(match segment {
            Segment::Lit(lit) => text(lit),
            Segment::Slot(Slot::Key) => {
                let next = segments.get(at + 1).and_then(|next| match next {
                    Segment::Lit(lit) => lit.chars().next(),
                    Segment::Slot(_) | Segment::Index => None,
                })?;
                let mut excludes = vec![next.to_string()];
                excludes.extend(values.excludes.iter().cloned());
                Grammar::AnyText { excludes }
            }
            Segment::Slot(Slot::Value) => values.text(),
            Segment::Slot(Slot::Name) | Segment::Index => return None,
        });
    }
    Some(sequence(parts))
}

struct Values {
    excludes: Vec<String>,
    spellings: Spellings,
}

impl Values {
    fn text(&self) -> Grammar {
        Grammar::AnyText {
            excludes: self.excludes.clone(),
        }
    }

    fn of(&self, property: &Value, definitions: Definitions<'_>) -> Grammar {
        let python = self.spellings.words == Words::Python;
        let words = |json: &[&str], spelled: &[&str]| {
            let words = if python { spelled } else { json };
            match words {
                [one] => text(one),
                many => Grammar::Or(many.iter().map(|word| text(word)).collect()),
            }
        };
        match typed(property, definitions, || self.text()) {
            Some(("string", value)) => value,
            Some(("boolean", _)) => words(&["true", "false"], &["True", "False"]),
            Some(("null", _)) => words(&["null"], &["None"]),
            Some(("object", value)) => match self.spellings.nested {
                Nested::Json => value,
                Nested::Text if schema::is_closed_empty(property, definitions) => text("{}"),
                Nested::Text => self.text(),
            },
            Some(("array", value)) => match self.spellings.nested {
                Nested::Json => value,
                Nested::Text => self.text(),
            },
            Some((_, value)) => value,
            None => self.text(),
        }
    }
}

/// `None` when an end holds no literal, so that any text could end the value.
fn excludes(ends: &[End], exits: &[&str]) -> Option<Vec<String>> {
    let mut excludes: Vec<String> = Vec::new();
    for end in ends {
        let core = core(end)?;
        if !excludes.contains(&core) {
            excludes.push(core);
        }
    }
    for exit in exits {
        if !excludes.iter().any(|known| known == exit) {
            excludes.push((*exit).to_string());
        }
    }
    Some(excludes)
}

fn core(end: &End) -> Option<String> {
    let mut core = String::new();
    for atom in end.consume.0.iter().chain(end.ahead.0.iter()) {
        match atom {
            Atom::Lit(lit) => core.push_str(lit),
            _ if core.is_empty() => {}
            _ => break,
        }
    }
    (!core.is_empty()).then_some(core)
}

fn text(text: &str) -> Grammar {
    Grammar::ConstString(text.to_string())
}

fn sequence(parts: Vec<Grammar>) -> Grammar {
    let mut parts: Vec<Grammar> = parts
        .into_iter()
        .filter(|part| !matches!(part, Grammar::ConstString(text) if text.is_empty()))
        .collect();
    match parts.len() {
        0 => text(""),
        1 => parts.pop().unwrap_or_else(|| text("")),
        _ => Grammar::Sequence(parts),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json as value;

    use super::*;
    use crate::{
        adapt,
        engine::Engine,
        event::Events,
        grammar::{GrammarStart, Options},
        input::{EngineFinish, Input},
        parser::Parser as _,
        shape::{intern, CallLayout, Class, Message, NameSource, Pattern, ValueParser, Written},
        testing::tool,
        CallSyntax, Declared,
    };

    fn lookup() -> Tool {
        tool(
            "lookup",
            value!({
                "type": "object",
                "properties": {
                    "q": {"type": "string"},
                    "n": {"type": "integer"},
                    "on": {"type": "boolean"},
                },
                "required": ["q", "on"],
            }),
        )
    }

    fn none_of(chars: &str) -> Class {
        Class::new(chars.chars().map(|c| (c, c)), true)
    }

    fn word() -> Class {
        Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false)
    }

    fn run(class: Class, min: u16, greedy: bool, capture: Option<Slot>) -> Atom {
        Atom::Run {
            class,
            min,
            max: None,
            greedy,
            capture,
        }
    }

    fn lit(text: &str) -> Atom {
        Atom::Lit(text.into())
    }

    fn written(segments: impl IntoIterator<Item = Segment>) -> Written {
        Written(segments.into_iter().collect())
    }

    fn piece(text: &str) -> Segment {
        Segment::Lit(text.into())
    }

    fn named() -> Format {
        let shape = intern(CallShape {
            header: Pattern(
                [
                    Atom::Boundary,
                    run(none_of(">"), 0, false, None),
                    Atom::Boundary,
                    lit("n=\""),
                    run(none_of("\""), 1, true, Some(Slot::Name)),
                    lit("\">"),
                ]
                .into(),
            ),
            name: NameSource::Header,
            arguments: Arguments::Params {
                tag: Pattern(
                    [
                        lit("<p "),
                        run(none_of(">"), 1, true, Some(Slot::Key)),
                        lit(">"),
                        run(Class::any(), 0, false, Some(Slot::Value)),
                    ]
                    .into(),
                ),
                ends: [End {
                    consume: Pattern([lit("</p>")].into()),
                    ahead: Pattern::default(),
                }]
                .into(),
                values: ValueParser::Raw,
            },
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 8192,
        });
        Format::new("named")
            .terminal("open", "<c")
            .terminal("close", "</c>")
            .terminal("answer_open", "<a>")
            .terminal("answer_close", "</a>")
            .state("outside", Emits::Content)
            .state("content", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "open", "call")
            .transition("call", "close", "outside")
            .transition("outside", "answer_open", "content")
            .transition("content", "answer_close", "outside")
            .calls(CallSyntax::Shaped(shape))
            .framing("outside")
    }

    fn named_layout() -> Layout {
        Layout {
            call: CallLayout {
                lead: written([piece("@"), Segment::Slot(Slot::Name), piece("\n")]),
                header: written([piece(" n=\""), Segment::Slot(Slot::Name), piece("\">")]),
                before: "\n".into(),
                parameter: written([
                    piece("<p "),
                    Segment::Slot(Slot::Key),
                    piece(">"),
                    Segment::Slot(Slot::Value),
                    piece("</p>"),
                ]),
                between: "\n".into(),
                after: "\n".into(),
                trailer: "".into(),
                close: Some("</c>".into()),
            },
            between_calls: Some("\n\n".into()),
            after_calls: "\n".into(),
            values: Spellings::default(),
            thought: None,
            answer: Some(Message {
                before: " ".into(),
                after: "".into(),
                stops: false,
                close: None,
            }),
        }
    }

    fn options(at_least_one: bool, one_call: bool) -> Options {
        Options {
            at_least_one,
            reasoning_open: false,
            thought_closed: false,
            one_call,
            start: GrammarStart::Unknown,
        }
    }

    fn payload(format: &Format, tools: &[Tool], options: Options) -> Option<Value> {
        format
            .grammar_for(tools, options)
            .map(|grammar| grammar.payload())
    }

    fn lookup_parameters(boolean: Value) -> Value {
        let parameter = |key: &str, value: Value| {
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": format!("<p {key}>")},
                value,
                {"type": "const_string", "value": "</p>\n"},
            ]})
        };
        let q = parameter(
            "q",
            value!({"type": "any_text", "excludes": ["</p>", "</c>"]}),
        );
        let n = parameter(
            "n",
            value!({"type": "json_schema", "json_schema": {"type": "integer"}}),
        );
        let on = parameter("on", boolean);
        value!({"type": "sequence", "elements": [
            q,
            {"type": "optional", "content": n},
            on,
        ]})
    }

    fn json_words() -> Value {
        value!({"type": "or", "elements": [
            {"type": "const_string", "value": "true"},
            {"type": "const_string", "value": "false"},
        ]})
    }

    #[test]
    fn a_call_is_its_terminal_its_header_and_each_parameter_as_the_layout_writes_them() {
        let format = named().with_layout(named_layout());
        let tag = value!({
            "type": "tag",
            "begin": "<c n=\"lookup\">\n",
            "content": lookup_parameters(json_words()),
            "end": "</c>",
        });
        let led = value!({
            "type": "tag",
            "begin": "@lookup\n<c n=\"lookup\">\n",
            "content": lookup_parameters(json_words()),
            "end": "</c>",
        });
        assert_eq!(
            payload(&format, &[lookup()], options(true, false)),
            Some(value!({"format": {"type": "sequence", "elements": [
                {
                    "type": "tags_with_separator",
                    "tags": [led],
                    "separator": "\n\n",
                    "at_least_one": true,
                },
                {"type": "const_string", "value": "\n"},
            ]}}))
        );
        assert_eq!(
            payload(&format, &[lookup()], options(false, false)),
            Some(value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<c"],
                "tags": [tag],
                "at_least_one": false,
            }}))
        );
    }

    #[test]
    fn one_call_ends_with_what_the_layout_writes_after_the_last() {
        let format = named().with_layout(named_layout());
        let got = payload(&format, &[lookup()], options(true, true)).expect("a tag");
        let triggered = &got["format"]["elements"][1];
        assert_eq!(triggered["stop_after_first"], true);
        assert_eq!(triggered["tags"][0]["end"], "</c>\n");
        let mut single = named_layout();
        single.between_calls = None;
        let format = named().with_layout(single);
        let got = payload(&format, &[lookup()], options(true, false)).expect("a tag");
        assert_eq!(got["format"]["elements"][1]["stop_after_first"], true);
    }

    #[test]
    fn values_are_spelled_as_the_layout_says_and_a_lead_names_each_tool() {
        let mut python = named_layout();
        python.values = Spellings {
            words: Words::Python,
            nested: Nested::Text,
        };
        let format = named().with_layout(python);
        let tools = [
            lookup(),
            tool(
                "other",
                value!({
                    "type": "object",
                    "properties": {"o": {"type": "object"}, "z": {"type": "null"}},
                }),
            ),
        ];
        let one = payload(&format, &tools, options(true, true)).expect("a tag");
        assert_eq!(
            one["format"]["elements"][0],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "@lookup\n"},
                {"type": "const_string", "value": "@other\n"},
            ]})
        );
        let got = payload(&format, &tools, options(true, false)).expect("a tag");
        let tags = &got["format"]["elements"][0]["tags"];
        assert_eq!(tags[0]["begin"], "@lookup\n<c n=\"lookup\">\n");
        assert_eq!(tags[1]["begin"], "@other\n<c n=\"other\">\n");
        assert_eq!(
            tags[0]["content"],
            lookup_parameters(value!({"type": "or", "elements": [
                {"type": "const_string", "value": "True"},
                {"type": "const_string", "value": "False"},
            ]}))
        );
        let other = tags[1]["content"].to_string();
        assert!(
            other.contains("{\"type\":\"const_string\",\"value\":\"None\"}"),
            "{other}"
        );
        assert!(
            !other.contains("json_schema"),
            "an object written as text: {other}"
        );
        let closed_nested = tool(
            "empty",
            value!({"type": "object", "properties": {
                "e": {"type": "object", "properties": {}, "additionalProperties": false},
                "a": {"type": "object", "additionalProperties": false},
                "o": {"type": "object", "properties": {"k": {"type": "integer"}}, "additionalProperties": false},
            }}),
        );
        let nested = payload(&format, &[closed_nested], options(true, false)).expect("a tag");
        let slots = nested["format"]["elements"][0]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("three slots");
        assert!(
            slots[0].to_string().contains("\"value\":\"{}\""),
            "{slots:?}"
        );
        assert!(
            slots[1].to_string().contains("\"value\":\"{}\""),
            "{slots:?}"
        );
        assert!(
            !slots[2].to_string().contains("\"value\":\"{}\""),
            "{slots:?}"
        );
    }

    fn numbered_in_a_block() -> Format {
        let shape = intern(CallShape {
            header: Pattern(
                [
                    lit("f."),
                    run(none_of(":"), 1, true, Some(Slot::Name)),
                    lit(":"),
                    run(Class::new([('0', '9')], false), 1, true, None),
                    lit(">"),
                ]
                .into(),
            ),
            name: NameSource::Header,
            arguments: Arguments::Json(Default::default()),
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 8192,
        });
        Format::new("numbered")
            .terminal("think_open", "<t>")
            .terminal("think_close", "</t>")
            .terminal("block_open", "<b")
            .terminal("block_close", "</b>")
            .terminal("open", "<c")
            .terminal("close", "</c>")
            .state("content", Emits::Content)
            .state("reasoning", Emits::Reasoning)
            .state("block", Emits::Wrapper)
            .state("call", Emits::Arguments)
            .transition("content", "think_open", "reasoning")
            .transition("reasoning", "think_close", "content")
            .transition("content", "block_open", "block")
            .transition("reasoning", "block_open", "block")
            .transition("block", "open", "call")
            .transition("call", "close", "block")
            .transition("block", "block_close", "content")
            .calls(CallSyntax::Shaped(shape))
            .with_layout(Layout {
                call: CallLayout {
                    lead: Written::default(),
                    header: written([
                        piece("f."),
                        Segment::Slot(Slot::Name),
                        piece(":"),
                        Segment::Index,
                        piece(">"),
                    ]),
                    before: "".into(),
                    parameter: Written::default(),
                    between: "".into(),
                    after: "".into(),
                    trailer: "".into(),
                    close: Some("</c>".into()),
                },
                between_calls: Some("".into()),
                after_calls: "".into(),
                values: Spellings::default(),
                thought: Some(Message {
                    close: Some("</t>".into()),
                    ..Message::default()
                }),
                answer: None,
            })
    }

    #[test]
    fn json_arguments_in_a_block_are_the_schema_after_the_numbered_header_between_the_ways_in() {
        let format = numbered_in_a_block();
        let call = |tool: &Tool| {
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": format!("<cf.{}:", tool.function.name)},
                {"type": "sequence", "elements": [
                    {"type": "regex", "pattern": "[0-9]+"},
                    {"type": "const_string", "value": ">"},
                    {"type": "json_schema", "json_schema": tool.function.parameters_schema()},
                ]},
                {"type": "const_string", "value": "</c>"},
            ]})
        };
        let ping = tool("ping", value!({"type": "object", "properties": {}}));
        let got = payload(&format, &[lookup(), ping.clone()], options(true, true)).expect("a tag");
        let one = value!({"type": "or", "elements": [call(&lookup()), call(&ping)]});
        assert_eq!(
            got,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<b", "</t>"],
                "tags": [
                    {"type": "tag", "begin": "<b", "content": one, "end": "</b>"},
                    {"type": "tag", "begin": "</t><b", "content": one, "end": "</b>"},
                ],
                "at_least_one": true,
                "stop_after_first": true,
            }})
        );
        let many = payload(&format, &[lookup()], options(true, false)).expect("a tag");
        let blocks = &many["format"]["elements"][1];
        assert_eq!(
            blocks["tags"][0]["content"],
            value!({"type": "plus", "content": {"type": "or", "elements": [call(&lookup())]}})
        );
        assert_eq!(blocks["stop_after_first"], Value::Null);
        let mut single = format.layout().cloned().expect("a layout");
        single.between_calls = None;
        let single = numbered_in_a_block().with_layout(single);
        let got = payload(&single, &[lookup()], options(true, false)).expect("a tag");
        assert_eq!(got["format"]["stop_after_first"], true);
        assert_eq!(got["format"]["tags"][0]["content"]["type"], "or");
        let mut led = format.layout().cloned().expect("a layout");
        led.call.lead = written([piece("@"), Segment::Slot(Slot::Name), piece("\n")]);
        let got = payload(
            &numbered_in_a_block().with_layout(led),
            &[lookup(), ping.clone()],
            options(true, false),
        )
        .expect("a tag");
        let blocks = &got["format"]["elements"][1];
        assert_eq!(blocks["type"], "tags_with_separator");
        let calls = &blocks["tags"][0]["content"]["content"]["elements"];
        assert_eq!(calls[0]["elements"][0]["value"], "@lookup\n<cf.lookup:");
        assert_eq!(calls[1]["elements"][0]["value"], "@ping\n<cf.ping:");
        let mut tagged = format.layout().cloned().expect("a layout");
        tagged.call.parameter = written([
            piece("<p "),
            Segment::Slot(Slot::Key),
            piece(">"),
            Segment::Slot(Slot::Value),
            piece("</p>"),
        ]);
        assert_eq!(
            payload(
                &numbered_in_a_block().with_layout(tagged),
                &[lookup()],
                options(true, true)
            ),
            None
        );
    }

    #[test]
    fn a_name_or_a_key_the_patterns_do_not_read_back_has_no_tag() {
        let format = named().with_layout(named_layout());
        let quoted = tool("we\"ird", value!({"type": "object"}));
        let keyed = |required: bool| {
            tool(
                "keyed",
                value!({
                    "type": "object",
                    "properties": {"a>b": {"type": "string"}, "q": {"type": "string"}},
                    "required": if required { value!(["a>b"]) } else { value!([]) },
                }),
            )
        };
        assert_eq!(
            payload(&format, std::slice::from_ref(&quoted), options(true, false)),
            None
        );
        assert_eq!(payload(&format, &[keyed(true)], options(true, false)), None);
        let got = payload(&format, &[quoted, keyed(false)], options(true, false))
            .expect("the readable tool");
        let tags = got["format"]["elements"][0]["tags"]
            .as_array()
            .expect("tags");
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0]["begin"], "@keyed\n<c n=\"keyed\">\n");
        assert!(!tags[0]["content"].to_string().contains("a>b"));
    }

    #[test]
    fn a_table_without_a_layout_that_fits_has_no_tag() {
        assert_eq!(payload(&named(), &[lookup()], options(true, false)), None);
        let mut unread = named_layout();
        unread.call.header = written([piece(" m=\""), Segment::Slot(Slot::Name), piece("\">")]);
        let format = named().with_layout(unread);
        assert_eq!(payload(&format, &[lookup()], options(true, false)), None);
    }

    #[test]
    fn a_key_no_property_names_holds_no_terminal_that_leaves_the_call() {
        let format = named().with_layout(named_layout());
        let bare = tool("bare", value!({"type": "object"}));
        let got = payload(&format, &[bare], options(true, true))
            .expect("a tag")
            .to_string();
        let key = value!({"type": "any_text", "excludes": [">", "</p>", "</c>"]}).to_string();
        assert!(got.contains(&key), "{got}");
    }

    fn stopped() -> Format {
        let shape = intern(CallShape {
            header: Pattern::default(),
            name: NameSource::Literal("f".into()),
            arguments: Arguments::Params {
                tag: Pattern(
                    [
                        lit("<k "),
                        run(word(), 1, true, Some(Slot::Key)),
                        lit(">"),
                        run(Class::any(), 0, false, Some(Slot::Value)),
                    ]
                    .into(),
                ),
                ends: [
                    End {
                        consume: Pattern([lit("</k>")].into()),
                        ahead: Pattern::default(),
                    },
                    End {
                        consume: Pattern::default(),
                        ahead: Pattern([lit("<k ")].into()),
                    },
                ]
                .into(),
                values: ValueParser::Raw,
            },
            trailer: Pattern::default(),
            word: word(),
            hold_cap: 8192,
        });
        Format::new("stopped")
            .terminal("open", "[c]")
            .terminal("next", "[e]")
            .terminal("stop", "[s]")
            .state("outside", Emits::Content)
            .state("call", Emits::Arguments)
            .transition("outside", "open", "call")
            .transition("call", "next", "outside")
            .transition("call", "stop", "outside")
            .calls(CallSyntax::Shaped(shape))
            .framing("outside")
            .closes_at_stop("call")
            .stop_tokens(["[s]"])
    }

    fn stopped_layout() -> Layout {
        Layout {
            call: CallLayout {
                lead: Written::default(),
                header: Written::default(),
                before: "".into(),
                parameter: written([
                    piece("<k "),
                    Segment::Slot(Slot::Key),
                    piece(">"),
                    Segment::Slot(Slot::Value),
                    piece("</k>"),
                ]),
                between: " ".into(),
                after: "".into(),
                trailer: "".into(),
                close: None,
            },
            between_calls: Some("[e]".into()),
            after_calls: "".into(),
            values: Spellings::default(),
            thought: None,
            answer: None,
        }
    }

    fn f() -> Tool {
        tool(
            "f",
            value!({
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            }),
        )
    }

    #[test]
    fn where_the_stop_closes_the_last_call_the_calls_are_written_in_a_row() {
        let format = stopped().with_layout(stopped_layout());
        let text = value!({"type": "any_text", "excludes": ["</k>", "<k ", "[e]", "[s]"]});
        let parameters = value!({"type": "sequence", "elements": [
            {"type": "sequence", "elements": [
                {"type": "const_string", "value": "<k a>"},
                text,
                {"type": "const_string", "value": "</k>"},
            ]},
            {"type": "sequence", "elements": [
                {"type": "const_string", "value": " "},
                {"type": "sequence", "elements": [
                    {"type": "const_string", "value": "<k b>"},
                    {"type": "json_schema", "json_schema": {"type": "integer"}},
                    {"type": "const_string", "value": "</k>"},
                ]},
            ]},
        ]});
        let tag = value!({"type": "tag", "begin": "[c]", "content": parameters, "end": ""});
        assert_eq!(
            payload(&format, &[f()], options(true, false)),
            Some(value!({"format": {
                "type": "tags_with_separator",
                "tags": [tag],
                "separator": "[e]",
                "at_least_one": true,
            }}))
        );
        let one = payload(&format, &[f()], options(true, true)).expect("a tag");
        assert_eq!(one["format"]["type"], "triggered_tags");
        assert_eq!(one["format"]["stop_after_first"], true);
        assert_eq!(one["format"]["tags"][0]["end"], "");
        let free = payload(&format, &[f()], options(false, true)).expect("a tag");
        assert_eq!(free["format"]["type"], "triggered_tags");
        assert_eq!(free["format"]["at_least_one"], false);
        assert_eq!(free["format"]["stop_after_first"], true);
        assert_eq!(
            payload(
                &format,
                &[tool("g", value!({"type": "object"}))],
                options(true, false)
            ),
            None
        );
        let bare = payload(
            &format,
            &[tool("f", value!({"type": "object"}))],
            options(true, true),
        )
        .expect("a tag");
        assert_eq!(bare["format"]["tags"][0]["content"]["type"], "optional");
    }

    #[test]
    fn an_optional_call_the_stop_closes_has_no_tag_where_more_than_one_may_come() {
        let format = stopped().with_layout(stopped_layout());
        assert_eq!(
            read(
                &format,
                &[f()],
                "",
                "[c]<k a>x</k> <k b>1</k> <k b>oops</k> <k z>extra</k>[s]",
            ),
            value!({"content": null, "calls": [
                {"name": "f", "arguments": {"a": "x", "b": "oops", "z": "extra"}},
            ]})
        );
        assert_eq!(payload(&format, &[f()], options(false, false)), None);
    }

    #[test]
    fn parameters_past_the_node_bound_take_their_own_alternatives() {
        let format = stopped().with_layout(stopped_layout());
        let strings = |count: usize| {
            let properties: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("p{at}"), value!({"type": "string"})))
                .collect();
            value!({"type": "object", "properties": properties})
        };
        let string = Grammar::AnyText {
            excludes: ["</k>", "<k ", "[e]", "[s]"].map(String::from).into(),
        };
        let own = |parameters: &Value| {
            parameters["properties"]
                .as_object()
                .expect("properties")
                .keys()
                .map(|key| {
                    let pair = sequence(vec![
                        text(&format!("<k {key}>")),
                        string.clone(),
                        text("</k>"),
                    ]);
                    (pair, false)
                })
                .collect::<Vec<(Grammar, bool)>>()
        };
        let exact = |parameters: &Value| schema::joined(&own(parameters), " ");
        let past = (1..)
            .find(|&count| exact(&strings(count)).nodes() > schema::NODES)
            .expect("a count past the bound");
        assert_eq!(past, 34);
        let one_call = options(true, true);
        let under = payload(&format, &[tool("f", strings(past - 1))], one_call).expect("a tag");
        assert_eq!(
            under["format"]["tags"][0]["content"],
            exact(&strings(past - 1)).to_json()
        );
        let past_tools = [tool("f", strings(past))];
        let stopped_past = format.grammar_for(&past_tools, one_call).expect("a tag");
        stopped_past.check().expect("a tag the engines take");
        assert_eq!(
            stopped_past.payload()["format"]["tags"][0]["content"],
            exact(&strings(past)).to_json()
        );
        let closed = stopped().with_layout(Layout {
            after_calls: "[z]".into(),
            ..stopped_layout()
        });
        let closed_past = closed.grammar_for(&past_tools, one_call).expect("a tag");
        closed_past.check().expect("a tag the engines take");
        let closed_payload = closed_past.payload();
        let closed_tag = &closed_payload["format"]["tags"][0];
        assert_eq!(closed_tag["end"], "[z]");
        assert_eq!(
            closed_tag["content"],
            schema::alternatives(&own(&strings(past)), " ").to_json()
        );
    }

    #[test]
    fn one_heavy_required_parameter_past_the_node_bound_stays_joined() {
        // One required string of 4,200 words passes the node bound alone, and as alternatives it
        // would stand twice, so it stays joined.
        let words: Vec<String> = (0..4_200).map(|at| format!("w{at}")).collect();
        let tools = [tool(
            "f",
            value!({
                "type": "object",
                "properties": {"code": {"type": "string", "enum": words}},
                "required": ["code"],
            }),
        )];
        let one_call = options(true, true);
        let stopped_tag = stopped()
            .with_layout(stopped_layout())
            .grammar_for(&tools, one_call)
            .expect("a tag");
        let closed = stopped().with_layout(Layout {
            after_calls: "[z]".into(),
            ..stopped_layout()
        });
        let closed_tag = closed.grammar_for(&tools, one_call).expect("a tag");
        closed_tag.check().expect("a tag the engines take");
        assert!(closed_tag.nodes() > schema::NODES, "past the bound");
        assert_eq!(
            closed_tag.payload()["format"]["tags"][0]["content"],
            stopped_tag.payload()["format"]["tags"][0]["content"]
        );
    }

    #[test]
    fn a_shaped_calls_tags_are_its_parameters_tag_and_its_values_ends() {
        let Some(CallSyntax::Shaped(shape)) = stopped().call_syntax().copied() else {
            panic!("a shaped call");
        };
        assert_eq!(shape.tag_texts(), vec!["<k ", "</k>"]);
        let Some(CallSyntax::Shaped(shape)) = named().call_syntax().copied() else {
            panic!("a shaped call");
        };
        assert_eq!(
            CallSyntax::Shaped(shape).tag_texts(),
            vec!["<p ", "</p>"],
            "the header's `n=\"` is the template's text"
        );
    }

    fn read(format: &Format, tools: &[Tool], prompt: &str, output: &str) -> Value {
        let mut engine = Engine::new(format.clone(), Declared::of(tools));
        let mut out = Events::new();
        let inputs = [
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
        ];
        for input in inputs {
            engine.feed(input, &mut out).expect("a parse");
        }
        let message = adapt::chat::message(0, &out.into_owned().drain()).message;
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
        value!({"content": message.content, "calls": calls})
    }

    #[test]
    fn the_samples_of_the_tags_read_back_as_their_calls() {
        let tools = [lookup()];
        let call = value!({"name": "lookup", "arguments": {"q": "Paris", "n": 3, "on": true}});
        let named = named().with_layout(named_layout());
        let sample =
            "@lookup\n<c n=\"lookup\">\n<p q>Paris</p>\n<p n>3</p>\n<p on>true</p>\n</c>\n";
        assert_eq!(
            read(&named, &tools, "", sample),
            value!({"content": null, "calls": [call]})
        );
        let two = format!("{sample}\n{sample}");
        assert_eq!(
            read(&named, &tools, "", &two),
            value!({"content": null, "calls": [call, call]})
        );
        let answer = named
            .answer_grammar(&Arc::new(value!({"type": "object"})), false)
            .expect("an answer");
        assert_eq!(
            answer.payload(),
            value!({"format": {
                "type": "tag",
                "begin": " <a>",
                "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                "end": "</a>",
            }})
        );
        assert_eq!(
            read(&named, &[], "", " <a>{\"x\": 1}</a>"),
            value!({"content": "{\"x\": 1}", "calls": []})
        );
        let stopped = stopped().with_layout(stopped_layout());
        let f = value!({"name": "f", "arguments": {"a": "x y", "b": 2}});
        assert_eq!(
            read(
                &stopped,
                &[self::f()],
                "",
                "[c]<k a>x y</k> <k b>2</k>[e][c]<k a>x y</k> <k b>2</k>"
            ),
            value!({"content": null, "calls": [f, f]})
        );
    }

    #[test]
    fn a_repeated_required_name_is_compared_once_a_property() {
        let format = named().with_layout(named_layout());
        let tools = |required: Vec<&str>| {
            [tool(
                "lookup",
                value!({"type": "object", "properties": {
                    "q": {"type": "string"}, "n": {"type": "integer"}, "on": {"type": "boolean"},
                }, "required": required}),
            )]
        };
        let comparisons = || schema::REQUIRED_COMPARED.with(|compared| compared.replace(0));

        comparisons();
        let repeated = payload(&format, &tools(vec!["q"; 64]), options(true, true)).expect("a tag");
        let compared = comparisons();
        let once = payload(&format, &tools(vec!["q"]), options(true, true)).expect("a tag");
        assert!(compared >= 3, "every property is looked up");
        assert_eq!(compared, comparisons(), "one comparison a property");
        assert_eq!(repeated, once);
    }
}
