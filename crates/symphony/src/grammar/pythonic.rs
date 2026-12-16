//! Python calls written from the table's markers: Olmo 3's, one call per line between
//! `<function_calls>` and `</function_calls>`, and LFM2.5's, a Python list between
//! `<|tool_call_start|>` and `<|tool_call_end|>`; and Llama 4's list alone in the turn, with no
//! marker around it, written as the bare JSON list is.
//!
//! A call is the tool's name, `(`, its arguments and `)`. The arguments are `key=value` pairs in
//! the schema's order, joined by `, `, each present when the schema requires it and otherwise
//! optional, the comma between two present pairs only (the `schema` module's `joined`), or, where
//! those would pass its node bound and the same pairs as alternatives, any number of them (its
//! `alternatives`), take fewer nodes (its `takes_alternatives`), those alternatives. A value
//! follows the property's type in the dialect's spelling of a value,
//! which is
//! the template's: LFM2.5 writes Python, a string in either quote (`"Paris"`, `'Paris'`), a
//! string `enum` as one of its values quoted the same way, a boolean as `True` or `False`, `null`
//! as `None`; Olmo 3 writes every value through `tojson`, so JSON, a string in double quotes, an
//! `enum` value the same, `true`, `false` and `null`; Llama 4's template quotes every value, and
//! its tags write Python's, the spelling its model card gives the model. A number, an object or
//! an array is the JSON the property's schema accepts under every dialect, which the templates
//! write with `tojson` and the assembler reads as it reads a Python literal. An `enum` behind a `$ref` is the target's, as
//! every keyword is. A property that pins no type, or a schema without properties, takes any text
//! up to the call's `)`.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    schema::{alternatives, joined, keyword, shape, takes_alternatives, Definitions, Required},
    words, CallMarkers, Count, Grammar, Tag,
};
use crate::{
    format::Whitespace,
    pythonic::{Dialect, Framing, Values},
};

/// The calls for `tools` in the region the table's markers frame: one tag, opened by the region's
/// opener (and the list's `[`), holding one call or more in the dialect's framing (one, when
/// `count` asks for one), each value in its spelling, closed by the list's `]` and the region's
/// close.
pub(super) fn calls(
    markers: &CallMarkers<'_>,
    dialect: Dialect,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let (open, between, close) = framing(dialect.framing);
    count.triggered(
        vec![markers.call_open.to_string()],
        vec![Tag::new(
            format!("{}{open}", markers.call_open),
            calls_joined(dialect, tools, count, between),
            format!("{close}{}", markers.call_close),
        )],
    )
}

/// The calls for `tools` as a list alone in the turn, no marker before or after it (Llama 4):
/// the list, closed with the end of the turn, or, when no call is required, prose that does not
/// start with a bracket, as xLAM's bare list has it.
pub(super) fn list_alone(dialect: Dialect, tools: &[&Tool], count: Count<'_>) -> Grammar {
    let (open, between, close) = framing(dialect.framing);
    let list = Grammar::Sequence(vec![
        Grammar::ConstString(open.to_string()),
        calls_joined(dialect, tools, count, between),
        Grammar::ConstString(count.end(close)),
    ]);
    or_prose(list, count, r"\s*[^\s\[]", None)
}

/// The calls for `tools` as Python dict literals in a list alone in the turn (Sarashina):
/// `[{'name': 'NAME', 'arguments': {'key': value, …}}, …]`, the keys in the schema's order and
/// each value in Python's spelling, closed with the end of the turn, or, when no call is
/// required, prose that starts with neither bracket, since a dict alone reads as a call, and
/// that holds no `marker`, since the reader takes the calls behind one wherever it stands. The
/// arguments of a tool whose schema has no properties are the objects that schema accepts
/// ([`open_json`] over its keywords under the type `object`, whether the schema names that
/// type, lists it among others or names none), or any JSON object where it types no object.
pub(super) fn dicts_alone(tools: &[&Tool], count: Count<'_>, marker: Option<&str>) -> Grammar {
    let one_call = Grammar::Or(
        tools
            .iter()
            .map(|tool| {
                let head = format!(
                    "{{'name': '{}', 'arguments': ",
                    escape(&tool.function.name, '\'')
                );
                match pairs(
                    tool.function.parameters_schema(),
                    Values::Python,
                    Keys::Dict,
                ) {
                    Some(pairs) => Grammar::Sequence(vec![
                        Grammar::ConstString(head + "{"),
                        pairs,
                        Grammar::ConstString("}}".to_string()),
                    ]),
                    None => {
                        // A dict's arguments are an object, so the schema is narrowed to the
                        // objects it accepts: its own keywords under the type `object`.
                        let schema = tool.function.parameters_schema();
                        let takes_an_object = match schema.get("type") {
                            None => true,
                            Some(Value::Array(types)) => types.iter().any(|one| one == "object"),
                            Some(one) => one == "object",
                        };
                        let mut narrowed = json!({"type": "object"});
                        if let (true, Some(keywords)) = (takes_an_object, schema.as_object()) {
                            narrowed = Value::Object(keywords.clone());
                            narrowed["type"] = json!("object");
                        }
                        Grammar::Sequence(vec![
                            Grammar::ConstString(head),
                            open_json(narrowed),
                            Grammar::ConstString("}".to_string()),
                        ])
                    }
                }
            })
            .collect(),
    );
    let list = Grammar::Sequence(vec![
        Grammar::ConstString("[".to_string()),
        count.calls_between(one_call, ", "),
        Grammar::ConstString(count.end("]")),
    ]);
    or_prose(list, count, r"\s*[^\s\[{]", marker)
}

/// `list` alone in the turn, or, when no call is required, prose that begins as `first` says,
/// with no byte that opens the calls, and that holds no `marker`. The regex takes the prose's
/// leading whitespace and its first character, which may be the marker's own, so the text after
/// them excludes what follows the first character behind the marker's leading whitespace, which
/// every text that holds the marker holds.
fn or_prose(list: Grammar, count: Count<'_>, first: &str, marker: Option<&str>) -> Grammar {
    if count.at_least_one {
        list
    } else {
        let rest = marker
            .map(str::trim_start)
            .and_then(|marker| Some(&marker[marker.char_indices().nth(1)?.0..]));
        Grammar::Or(vec![
            Grammar::Sequence(vec![
                Grammar::Regex(first.to_string()),
                Grammar::AnyText {
                    excludes: rest.map(str::to_string).into_iter().collect(),
                },
            ]),
            list,
        ])
    }
}

/// How a syntax writes an argument's key: `key=` between a call's parentheses, `'key': ` in a
/// dict literal.
#[derive(Clone, Copy)]
enum Keys {
    Keyword,
    Dict,
}

/// What the framing writes around the calls and between them.
fn framing(framing: Framing) -> (&'static str, &'static str, &'static str) {
    match framing {
        Framing::OnePerLine => ("", "\n", ""),
        Framing::List => ("[", ", ", "]"),
    }
}

/// One call of `tools`, or more joined by `between`, as many as `count` lets the model write.
fn calls_joined(dialect: Dialect, tools: &[&Tool], count: Count<'_>, between: &str) -> Grammar {
    let one_call = Grammar::Or(
        tools
            .iter()
            .map(|tool| {
                call(
                    &tool.function.name,
                    tool.function.parameters_schema(),
                    dialect.values,
                )
            })
            .collect(),
    );
    count.calls_between(one_call, between)
}

/// One call: the name and `(`, the arguments, `)`.
fn call(name: &str, parameters: &Value, values: Values) -> Grammar {
    Grammar::Sequence(vec![
        Grammar::ConstString(format!("{name}(")),
        arguments(parameters, values),
        Grammar::ConstString(")".to_string()),
    ])
}

/// The arguments between a call's parentheses: the pairs the tool's schema asks for
/// ([`pairs`]), or any text up to the `)` where the schema has no properties.
fn arguments(parameters: &Value, values: Values) -> Grammar {
    pairs(parameters, values, Keys::Keyword).unwrap_or_else(any_arguments)
}

/// The pairs the tool's schema asks for, joined by `, `: every pair the schema requires, and
/// each other pair optional, the comma between two present pairs only ([`joined`]). Where the
/// joined pairs would pass the node bound and the same pairs as alternatives, any number of
/// them ([`alternatives`]), take fewer ([`takes_alternatives`] counts both first), the
/// alternatives. None where the schema has no properties: the call then takes the open form.
fn pairs(parameters: &Value, values: Values, keys: Keys) -> Option<Grammar> {
    let properties = parameters
        .get("properties")
        .and_then(Value::as_object)
        .filter(|properties| !properties.is_empty())?;
    let required: Vec<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|names| names.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let required = Required::from(required);
    let definitions = Definitions::of(parameters);
    let pairs: Vec<(Grammar, bool)> = properties
        .iter()
        .map(|(key, schema)| {
            (
                argument(key, schema, definitions, values, keys),
                required.holds(key),
            )
        })
        .collect();
    let weights: Vec<(usize, bool)> = pairs
        .iter()
        .map(|(pair, required)| (pair.nodes(), *required))
        .collect();
    Some(if takes_alternatives(&weights) {
        alternatives(&pairs, ", ")
    } else {
        joined(&pairs, ", ")
    })
}

/// One pair: the key as the syntax writes it, and the value the property's schema pins. Where
/// the schema pins nothing, a call takes any text up to its `)` and a dict the JSON the
/// property's schema accepts ([`open_json`]), which ends where its JSON does: a list of types
/// or an `anyOf` is held to, a schema with no keyword is any JSON value, and so is one whose
/// pointer names nothing, since no grammar compiles such a pointer.
fn argument(
    key: &str,
    schema: &Value,
    definitions: Definitions<'_>,
    values: Values,
    keys: Keys,
) -> Grammar {
    let (key, value) = match keys {
        Keys::Keyword => (format!("{key}="), value(schema, definitions, values)),
        Keys::Dict => (
            format!("'{}': ", escape(key, '\'')),
            pinned(schema, definitions, values).unwrap_or_else(|| {
                open_json(if definitions.pointers_resolve(schema) {
                    definitions.attached_to(schema)
                } else {
                    json!({})
                })
            }),
        ),
    };
    Grammar::Sequence(vec![Grammar::ConstString(key), value])
}

/// A value between a call's parentheses: what the schema pins ([`pinned`]), or any text up to
/// the call's `)` where it pins nothing.
fn value(schema: &Value, definitions: Definitions<'_>, values: Values) -> Grammar {
    pinned(schema, definitions, values).unwrap_or_else(any_value)
}

/// A value as the dialect writes one: a string `enum` as one of its values quoted the dialect's
/// way, a string, a boolean and `null` in the dialect's spelling, the rest as the JSON the schema
/// accepts; none where the schema pins nothing. The `enum` is read
/// through the property's `$ref`, as [`shape`] reads every keyword, so that a reference to a
/// definition holding one (an `Enum` field in Pydantic's schemas) is quoted as the template
/// quotes it and not written bare.
fn pinned(schema: &Value, definitions: Definitions<'_>, values: Values) -> Option<Grammar> {
    let target = definitions.target_of(schema);
    if let Some(options) = keyword(schema, target, "enum").and_then(Value::as_array) {
        if !options.is_empty() && options.iter().all(Value::is_string) {
            return Some(Grammar::Or(
                options
                    .iter()
                    .filter_map(Value::as_str)
                    .flat_map(|option| quoted(option, values))
                    .collect(),
            ));
        }
    }
    let string = move || match values {
        Values::Python => python_string(),
        Values::Quoted => quoted_string('"'),
        Values::QuotedStrings { quote } => quoted_string(quote),
        Values::Json => json_string(),
    };
    Some(match shape(schema, definitions, string)? {
        ("boolean", _) => match values {
            Values::Python | Values::Quoted | Values::QuotedStrings { .. } => {
                words(&["True", "False"])
            }
            Values::Json => words(&["true", "false"]),
        },
        ("null", _) => Grammar::ConstString(
            match values {
                Values::Python | Values::Quoted | Values::QuotedStrings { .. } => "None",
                Values::Json => "null",
            }
            .to_string(),
        ),
        (_, value) => value,
    })
}

/// An `enum` value as the dialect quotes it: in either quote under Python, each with its own
/// escaping; under the quoted dialects the form in the template's quote is the option as
/// written ([`as_written_or_python`]); as the one JSON string under JSON.
fn quoted(option: &str, values: Values) -> Vec<Grammar> {
    match values {
        Values::Python => vec![
            Grammar::ConstString(format!("\"{}\"", escape(option, '"'))),
            Grammar::ConstString(format!("'{}'", escape(option, '\''))),
        ],
        Values::Quoted => as_written_or_python(option, '"'),
        Values::QuotedStrings { quote } => as_written_or_python(option, quote),
        Values::Json => vec![Grammar::ConstString(
            Value::String(option.to_string()).to_string(),
        )],
    }
}

/// An `enum` value under a quoted dialect whose template writes a string between `quote`: the
/// option as written between that quote, since the reader keeps the text there as it stands and
/// decodes no escape (a backslash is a character of the option, wherever it stands), offered
/// only when the option holds no such quote; and the option as a Python literal in the other
/// quote, escapes decoded, standing for every option.
fn as_written_or_python(option: &str, quote: char) -> Vec<Grammar> {
    let other = other_quote(quote);
    let mut forms = Vec::with_capacity(2);
    if !option.contains(quote) {
        forms.push(Grammar::ConstString(format!("{quote}{option}{quote}")));
    }
    forms.push(Grammar::ConstString(format!(
        "{other}{}{other}",
        escape(option, other)
    )));
    forms
}

/// The quote of Python's two that is not `quote`.
fn other_quote(quote: char) -> char {
    if quote == '"' {
        '\''
    } else {
        '"'
    }
}

/// A Python string in either quote: the quote, any text with its quotes and backslashes escaped,
/// the same quote.
fn python_string() -> Grammar {
    Grammar::Regex(r#""([^"\\]|\\.)*"|'([^'\\]|\\.)*'"#.to_string())
}

/// A string under the quoted dialects: between the template's `quote` any text but that quote,
/// as the reader takes it (no escape is decoded there, so none is written, and a backslash
/// stands anywhere, right before the closing quote included); or a Python string in the other
/// quote, which the reader decodes.
fn quoted_string(quote: char) -> Grammar {
    let other = other_quote(quote);
    Grammar::Regex(format!(
        r"{quote}[^{quote}]*{quote}|{other}([^{other}\\]|\\.)*{other}"
    ))
}

/// A JSON string, as `tojson` writes one.
fn json_string() -> Grammar {
    Grammar::JsonSchema {
        schema: Arc::new(json!({"type": "string"})),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    }
}

/// A value the schema does not type: any text that holds no `)`.
fn any_value() -> Grammar {
    Grammar::AnyText {
        excludes: vec![")".to_string()],
    }
}

/// The arguments of a tool whose schema has no properties: any text that holds no `)`.
fn any_arguments() -> Grammar {
    any_value()
}

/// What a dict's schema leaves open, as the JSON `schema` accepts. The reader takes JSON's words
/// and double-quoted strings as JSON has them, a nested value and a bracket or a parenthesis
/// inside a string included, and nothing is written past the value's end. A double-quoted
/// string that is a JSON string it reads by the strict JSON read first, so JSON's escapes are
/// JSON's there: a character written as two escaped halves is that one character, and an
/// escaped slash is the slash.
fn open_json(schema: Value) -> Grammar {
    Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    }
}

/// `value` with the backslashes and the `quote` it will stand in escaped.
fn escape(value: &str, quote: char) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        if c == '\\' || c == quote {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{
        formats,
        grammar::schema::NODES,
        testing::{tool, weather_tools},
    };

    #[test]
    fn pairs_past_the_node_bound_take_their_own_alternatives() {
        // `count` optional strings and no required one: the joined pairs fit the bound up to a
        // count and take the same pairs as alternatives from the next one on, in a call and in a
        // dict alike.
        let schema = |count: usize| {
            let properties: serde_json::Map<String, Value> = (0..count)
                .map(|at| (format!("p{at}"), value!({"type": "string"})))
                .collect();
            value!({"type": "object", "properties": properties})
        };
        let own = |schema: &Value, keys: Keys| {
            let definitions = Definitions::of(schema);
            schema["properties"]
                .as_object()
                .expect("properties")
                .iter()
                .map(|(key, property)| {
                    let pair = argument(key, property, definitions, Values::Python, keys);
                    (pair, false)
                })
                .collect::<Vec<(Grammar, bool)>>()
        };
        let exact = |schema: &Value| joined(&own(schema, Keys::Keyword), ", ");
        let past = (1..)
            .find(|&count| exact(&schema(count)).nodes() > NODES)
            .expect("a count past the bound");
        assert_eq!(past, 37);
        let under = schema(past - 1);
        assert_eq!(
            arguments(&under, Values::Python).to_json(),
            exact(&under).to_json()
        );
        assert!(pairs(&under, Values::Python, Keys::Dict).is_some());
        // Past the bound: every property stays callable, its value typed as under the bound, so
        // a `)` inside a quoted string is the string's and does not end the call.
        let grammar = arguments(&schema(past), Values::Python);
        assert!(grammar.nodes() <= NODES, "{} nodes", grammar.nodes());
        assert_eq!(
            grammar.to_json(),
            alternatives(&own(&schema(past), Keys::Keyword), ", ").to_json()
        );
        assert_ne!(grammar.to_json(), any_arguments().to_json());
        assert_eq!(
            pairs(&schema(past), Values::Python, Keys::Dict).map(|pairs| pairs.to_json()),
            Some(alternatives(&own(&schema(past), Keys::Dict), ", ").to_json())
        );
    }

    #[test]
    fn one_heavy_required_pair_past_the_node_bound_stays_joined() {
        // One required string of 2,100 words: joined, the pair passes the bound alone, and as
        // alternatives it would stand twice, so it stays joined, in a call and in a dict alike,
        // and a call still writes it, once.
        let words: Vec<String> = (0..2_100).map(|at| format!("w{at}")).collect();
        let schema = value!({
            "type": "object",
            "properties": {"code": {"type": "string", "enum": words}},
            "required": ["code"],
        });
        let own = |keys: Keys| {
            let definitions = Definitions::of(&schema);
            let pair = argument(
                "code",
                &schema["properties"]["code"],
                definitions,
                Values::Python,
                keys,
            );
            vec![(pair, true)]
        };
        let keyword = own(Keys::Keyword);
        assert_eq!(joined(&keyword, ", ").nodes(), 4_204, "past the bound");
        assert_eq!(alternatives(&keyword, ", ").nodes(), 8_413);
        assert_eq!(
            arguments(&schema, Values::Python).to_json(),
            joined(&keyword, ", ").to_json()
        );
        assert_eq!(
            pairs(&schema, Values::Python, Keys::Dict).map(|pairs| pairs.to_json()),
            Some(joined(&own(Keys::Dict), ", ").to_json())
        );
    }

    #[test]
    fn a_pointer_that_names_nothing_past_the_node_bound_is_not_handed_on() {
        let mut properties: serde_json::Map<String, Value> = (0..36)
            .map(|at| (format!("p{at}"), value!({"type": "string"})))
            .collect();
        properties.insert("gone".to_string(), value!({"$ref": "#/$defs/Gone"}));
        let schema = value!({"type": "object", "properties": properties});
        let dict = pairs(&schema, Values::Python, Keys::Dict).expect("pairs");
        // Past the bound: the pairs as alternatives, the pointer's value replaced as for every
        // pair.
        let definitions = Definitions::of(&schema);
        let own: Vec<(Grammar, bool)> = schema["properties"]
            .as_object()
            .expect("properties")
            .iter()
            .map(|(key, property)| {
                let pair = argument(key, property, definitions, Values::Python, Keys::Dict);
                (pair, false)
            })
            .collect();
        assert!(joined(&own, ", ").nodes() > NODES, "past the bound");
        assert_eq!(dict.to_json(), alternatives(&own, ", ").to_json());
        let written = dict.to_json().to_string();
        assert!(written.contains("'gone': "), "{written}");
        assert!(!written.contains("#/$defs/Gone"), "{written}");
    }

    fn python_string_json() -> Value {
        value!({"type": "regex", "pattern": r#""([^"\\]|\\.)*"|'([^'\\]|\\.)*'"#})
    }

    fn json_string_json() -> Value {
        value!({"type": "json_schema", "json_schema": {"type": "string"}})
    }

    #[test]
    fn olmo3_frames_one_call_per_line_and_types_each_argument() {
        // Olmo 3's template: `<function_calls>`, one call per line, `</function_calls>`; a call is
        // the name, `(`, `key=value` pairs joined by `, `, `)`, every value through `tojson`: a
        // string and an enum value as JSON strings, a number as JSON.
        let payload = formats::olmo3()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        let weather = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "get_weather("},
            {"type": "sequence", "elements": [
                {"type": "sequence", "elements": [
                    {"type": "const_string", "value": "city="},
                    json_string_json(),
                ]},
                {"type": "sequence", "elements": [
                    {"type": "const_string", "value": ", "},
                    {"type": "sequence", "elements": [
                        {"type": "const_string", "value": "days="},
                        days,
                    ]},
                ]},
                {"type": "optional", "content": {"type": "sequence", "elements": [
                    {"type": "const_string", "value": ", "},
                    {"type": "sequence", "elements": [
                        {"type": "const_string", "value": "units="},
                        {"type": "or", "elements": [
                            {"type": "const_string", "value": "\"c\""},
                            {"type": "const_string", "value": "\"f\""},
                        ]},
                    ]},
                ]}},
            ]},
            {"type": "const_string", "value": ")"},
        ]});
        let ping = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "ping("},
            {"type": "any_text", "excludes": [")"]},
            {"type": "const_string", "value": ")"},
        ]});
        let one_call = value!({"type": "or", "elements": [weather, ping]});
        assert_eq!(
            payload,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<function_calls>"],
                "tags": [{
                    "type": "tag",
                    "begin": "<function_calls>",
                    "content": {"type": "sequence", "elements": [
                        one_call,
                        {"type": "star", "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "\n"},
                            one_call,
                        ]}},
                    ]},
                    "end": "</function_calls>",
                }],
                "at_least_one": true,
            }})
        );
    }

    #[test]
    fn lfm2_5_frames_the_calls_as_a_list_between_its_markers() {
        let payload = formats::lfm2_5()
            .grammar(&weather_tools(), false, false)
            .expect("a grammar")
            .payload();
        let tag = &payload["format"]["tags"][0];
        assert_eq!(tag["begin"], "<|tool_call_start|>[");
        assert_eq!(tag["end"], "]<|tool_call_end|>");
        assert_eq!(
            payload["format"]["triggers"],
            value!(["<|tool_call_start|>"])
        );
        assert_eq!(payload["format"]["at_least_one"], false);
        let between = &tag["content"]["elements"][1]["content"]["elements"][0];
        assert_eq!(between, &value!({"type": "const_string", "value": ", "}));
        // LFM2.5's values are Python's: a string in either quote, an enum value quoted both ways.
        let weather = &tag["content"]["elements"][0]["elements"][0]["elements"][1];
        assert_eq!(weather["elements"][0]["elements"][1], python_string_json());
        assert_eq!(
            weather["elements"][2]["content"]["elements"][1]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "'c'"},
                {"type": "const_string", "value": "\"f\""},
                {"type": "const_string", "value": "'f'"},
            ]})
        );
    }

    #[test]
    fn olmo3_writes_a_boolean_and_a_null_as_json_and_lfm2_5_as_python() {
        // Olmo 3's template writes `key=value | tojson`: every recorded boolean is `true` or
        // `false` and every null `null`; LFM2.5's writes Python's `True`, `False` and `None`.
        let tools = vec![tool(
            "connect",
            value!({"type": "object", "properties": {
                "use_ssl": {"type": "boolean"},
                "proxy": {"type": "null"},
            }, "required": ["use_ssl", "proxy"]}),
        )];
        let olmo3 = formats::olmo3()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let olmo3 =
            &olmo3["format"]["tags"][0]["content"]["elements"][0]["elements"][0]["elements"][1];
        assert_eq!(
            olmo3["elements"][0]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "true"},
                {"type": "const_string", "value": "false"},
            ]})
        );
        assert_eq!(
            olmo3["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "const_string", "value": "null"})
        );
        let lfm2_5 = formats::lfm2_5()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let lfm2_5 =
            &lfm2_5["format"]["tags"][0]["content"]["elements"][0]["elements"][0]["elements"][1];
        assert_eq!(
            lfm2_5["elements"][0]["elements"][1],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "True"},
                {"type": "const_string", "value": "False"},
            ]})
        );
        assert_eq!(
            lfm2_5["elements"][1]["elements"][1]["elements"][1],
            value!({"type": "const_string", "value": "None"})
        );
    }

    #[test]
    fn a_string_enum_behind_a_reference_is_quoted_as_the_dialect_quotes_it() {
        // Pydantic writes an `Enum` field as a `$ref` to a definition holding the `enum`.
        let root = value!({
            "type": "object",
            "properties": {"units": {"$ref": "#/$defs/Unit"}},
            "$defs": {"Unit": {"type": "string", "enum": ["c", "f"]}},
        });
        let definitions = Definitions::of(&root);
        let units = &root["properties"]["units"];
        assert_eq!(
            value(units, definitions, Values::Json).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "\"f\""},
            ]})
        );
        assert_eq!(
            value(units, definitions, Values::Python).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"c\""},
                {"type": "const_string", "value": "'c'"},
                {"type": "const_string", "value": "\"f\""},
                {"type": "const_string", "value": "'f'"},
            ]})
        );
    }

    #[test]
    fn optional_arguments_put_the_comma_between_present_pairs_only() {
        // Two optional pairs and no required one: a alone, a then b, b alone, or no pair at all.
        let schema = value!({"type": "object", "properties": {
            "a": {"type": "integer"},
            "b": {"type": "boolean"},
        }});
        let grammar = arguments(&schema, Values::Python);
        let a = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "a="},
            {"type": "json_schema", "json_schema": {"type": "integer"}},
        ]});
        let b = value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "b="},
            {"type": "or", "elements": [
                {"type": "const_string", "value": "True"},
                {"type": "const_string", "value": "False"},
            ]},
        ]});
        assert_eq!(
            grammar.to_json(),
            value!({"type": "optional", "content": {"type": "or", "elements": [
                {"type": "sequence", "elements": [
                    a,
                    {"type": "optional", "content": {"type": "sequence", "elements": [
                        {"type": "const_string", "value": ", "},
                        b,
                    ]}},
                ]},
                {"type": "sequence", "elements": [b]},
            ]}})
        );
        // A required pair after an optional one: the optional may start, or the required does.
        let schema = value!({"type": "object", "properties": {
            "a": {"type": "integer"},
            "b": {"type": "boolean"},
        }, "required": ["b"]});
        let json = arguments(&schema, Values::Python).to_json();
        assert_eq!(json["type"], "or");
        assert_eq!(json["elements"].as_array().expect("two starts").len(), 2);
    }

    /// Sarashina's grammar for `tools` as the engine gets it, a call required or not.
    fn dicts_payload(tools: &[Tool], required: bool) -> String {
        formats::sarashina()
            .grammar(tools, required, false)
            .expect("a grammar")
            .payload()
            .to_string()
    }

    #[test]
    fn a_dicts_prose_holds_no_call_marker_at_its_start_or_after_it() {
        // The reader takes the marker wherever the prose writes it, and the calls behind it,
        // which no tag of the grammar held. The prose's first byte may be the marker's `<`, so
        // the text after it excludes the rest of the marker.
        let payload = dicts_payload(&weather_tools(), false);
        assert!(
            payload.contains(r#""excludes":["|tool_calls|>"]"#),
            "{payload}"
        );
        // The regex takes the whitespace before the prose's first byte too, so a marker that
        // whitespace leads is excluded as the marker behind that whitespace is.
        let tools = weather_tools();
        let tools: Vec<&Tool> = tools.iter().collect();
        let count = Count {
            at_least_one: false,
            one: false,
            between: None,
            last: "",
        };
        assert_eq!(
            dicts_alone(&tools, count, Some("\n<|x|>")),
            dicts_alone(&tools, count, Some("<|x|>"))
        );
    }

    #[test]
    fn a_dict_without_declared_properties_takes_any_json_object_as_its_arguments() {
        // Free text up to a `}` wrote no nested dict and no brace inside a string, and it let
        // an opener stand that the call's own close then left unbalanced.
        let payload = dicts_payload(&[tool("now", value!({"type": "object"}))], true);
        assert!(
            payload.contains(r#""value":"{'name': 'now', 'arguments': "}"#),
            "{payload}"
        );
        assert!(
            payload.contains(r#""json_schema":{"type":"object"}"#),
            "{payload}"
        );
        assert!(!payload.contains("any_text"), "{payload}");
    }

    #[test]
    fn a_dict_without_declared_properties_takes_what_its_own_schema_accepts() {
        // An open object in place of the tool's schema dropped its other keywords: a tool that
        // takes no arguments could be written with some where a call is required.
        let schema = value!({"type": "object", "properties": {}, "additionalProperties": false});
        let payload = dicts_payload(&[tool("now", schema)], true);
        assert!(
            payload.contains(r#""additionalProperties":false"#),
            "{payload}"
        );
    }

    #[test]
    fn a_dict_of_a_tool_sent_with_no_parameters_takes_any_json_object() {
        // Such a tool reads as the empty schema, which accepts any JSON value, a string or a
        // number too: the arguments of this syntax are an object, so the open object stays.
        let mut bare = tool("now", value!({}));
        bare.function.parameters = None;
        let payload = dicts_payload(&[bare], true);
        assert!(
            payload.contains(r#""json_schema":{"type":"object"}"#),
            "{payload}"
        );
    }

    #[test]
    fn a_dict_without_declared_properties_takes_the_objects_its_schema_accepts() {
        // The schema's keywords bound the arguments only where its type was the one word
        // `object`: a type that lists `object` among others, and a schema that names no type,
        // wrote the open object, which admits the members such a schema forbids.
        for (schema, narrowed) in [
            (
                value!({"type": ["object", "null"], "additionalProperties": false}),
                value!({"type": "object", "additionalProperties": false}),
            ),
            (
                value!({"additionalProperties": {"type": "integer"}}),
                value!({"additionalProperties": {"type": "integer"}, "type": "object"}),
            ),
            // No object passes such a schema, and this syntax writes nothing else: the open
            // object stays.
            (
                value!({"type": ["string", "null"], "maxLength": 3}),
                value!({"type": "object"}),
            ),
        ] {
            let payload = dicts_payload(&[tool("now", schema)], true);
            assert!(
                payload.contains(&format!(r#""json_schema":{narrowed}"#)),
                "{payload}"
            );
        }
    }

    #[test]
    fn a_dicts_value_that_no_type_pins_is_any_json_value() {
        // The text a call's parentheses take there stops at a `)`, which closes no dict: in a
        // dict it could run past the arguments' end, and it wrote no value that holds a `)`.
        let schema = value!({"type": "object", "properties": {"q": {}}});
        let payload = dicts_payload(&[tool("ask", schema)], true);
        assert!(
            payload.contains(r#""value":"'q': "},{"type":"json_schema","json_schema":{}}"#),
            "{payload}"
        );
        assert!(!payload.contains("any_text"), "{payload}");
    }

    /// A dict's value whose schema names no one type the dialect spells, a list of types or an
    /// `anyOf`, is the JSON that schema accepts, with the definitions it reaches. One whose
    /// pointer names nothing stays any JSON value: no grammar compiles such a pointer.
    #[test]
    fn a_dicts_value_typed_by_a_list_or_by_any_of_is_the_json_its_schema_accepts() {
        let schema = value!({
            "type": "object",
            "properties": {
                "city": {"type": ["string", "null"]},
                "unit": {"anyOf": [{"$ref": "#/$defs/Unit"}, {"type": "null"}]},
                "lost": {"anyOf": [{"$ref": "#/$defs/Gone"}, {"type": "null"}]},
            },
            "$defs": {"Unit": {"type": "integer"}},
        });
        let payload = dicts_payload(&[tool("ask", schema)], true);
        for (key, accepted) in [
            ("city", r#"{"type":["string","null"]}"#),
            (
                "unit",
                r##"{"anyOf":[{"$ref":"#/$defs/Unit"},{"type":"null"}],"$defs":{"Unit":{"type":"integer"}}}"##,
            ),
            ("lost", "{}"),
        ] {
            let pair = format!(
                r#""value":"'{key}': "}},{{"type":"json_schema","json_schema":{accepted}}}"#
            );
            assert!(payload.contains(&pair), "{key}: {payload}");
        }
    }

    #[test]
    fn the_quoted_strings_spelling_writes_a_value_as_the_quoted_one_does() {
        // A string between double quotes as written, the other quote as Python's, and the
        // words of a boolean and of null as Python's: what the template writes.
        let root = value!({});
        let definitions = Definitions::of(&root);
        for schema in [
            value!({"type": "string"}),
            value!({"enum": ["C:\\tmp", "say \"hi\""]}),
            value!({"type": "boolean"}),
            value!({"type": "null"}),
        ] {
            assert_eq!(
                value(&schema, definitions, Values::QuotedStrings { quote: '"' }).to_json(),
                value(&schema, definitions, Values::Quoted).to_json(),
                "{schema}"
            );
        }
        assert_eq!(
            value(
                &value!({"type": "null"}),
                definitions,
                Values::QuotedStrings { quote: '"' }
            )
            .to_json(),
            value!({"type": "const_string", "value": "None"})
        );
    }

    /// The single-quoted spelling writes what its reader reads, the quoted dialect's rule with the
    /// quotes the other way round: between single quotes the text as it stands, and an option
    /// that holds a single quote only as a Python string between double quotes.
    #[test]
    fn the_single_quoted_spelling_writes_strings_as_its_reader_reads_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        let single = Values::QuotedStrings { quote: '\'' };
        assert_eq!(
            value(&value!({"enum": ["C:\\tmp"]}), definitions, single).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "'C:\\tmp'"},
                {"type": "const_string", "value": "\"C:\\\\tmp\""},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), definitions, single).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
            ]})
        );
        assert_eq!(
            value(&value!({"type": "string"}), definitions, single).to_json(),
            value!({"type": "regex", "pattern": r#"'[^']*'|"([^"\\]|\\.)*""#})
        );
    }

    #[test]
    fn a_null_and_a_quoted_enum_value_are_spelled_as_the_dialect_writes_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        assert_eq!(
            value(&value!({"type": "null"}), definitions, Values::Python).to_json(),
            value!({"type": "const_string", "value": "None"})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), definitions, Values::Python).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
                {"type": "const_string", "value": "'it\\'s'"},
            ]})
        );
        // JSON: one string, escaped as `tojson` escapes it.
        assert_eq!(
            value(&value!({"enum": ["say \"hi\""]}), definitions, Values::Json).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"say \\\"hi\\\"\""},
            ]})
        );
        for values in [Values::Python, Values::Json] {
            assert_eq!(
                value(&value!({}), definitions, values).to_json(),
                value!({"type": "any_text", "excludes": [")"]})
            );
        }
    }

    /// The quoted dialect writes what its reader reads: between double quotes the text as it
    /// stands (the reader decodes no escape there), so an option with a backslash is written raw,
    /// one with a double quote only in the single-quoted form, and a free string allows any text
    /// but a double quote between double quotes, a backslash before the closing quote included.
    #[test]
    fn the_quoted_dialect_writes_strings_as_its_reader_reads_them() {
        let root = value!({});
        let definitions = Definitions::of(&root);
        assert_eq!(
            value(&value!({"enum": ["C:\\tmp"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\tmp\""},
                {"type": "const_string", "value": "'C:\\\\tmp'"},
            ]})
        );
        assert_eq!(
            value(
                &value!({"enum": ["say \"hi\""]}),
                definitions,
                Values::Quoted
            )
            .to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "'say \"hi\"'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["it's"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"it's\""},
                {"type": "const_string", "value": "'it\\'s'"},
            ]})
        );
        assert_eq!(
            value(&value!({"type": "string"}), definitions, Values::Quoted).to_json(),
            value!({"type": "regex", "pattern": r#""[^"]*"|'([^'\\]|\\.)*'"#})
        );
        // An option ending in a backslash, one or two: raw between double quotes, where the reader
        // takes a backslash before the closing quote as the value's last character.
        assert_eq!(
            value(&value!({"enum": ["C:\\"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\\""},
                {"type": "const_string", "value": "'C:\\\\'"},
            ]})
        );
        assert_eq!(
            value(&value!({"enum": ["C:\\\\"]}), definitions, Values::Quoted).to_json(),
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "\"C:\\\\\""},
                {"type": "const_string", "value": "'C:\\\\\\\\'"},
            ]})
        );
    }

    #[test]
    fn a_repeated_required_name_is_compared_once_a_property() {
        let tools = |required: Vec<&str>| {
            [tool(
                "f",
                value!({"type": "object", "properties": {
                    "a": {"type": "integer"}, "b": {"type": "integer"}, "c": {"type": "integer"},
                }, "required": required}),
            )]
        };
        let grammar = |tools: &[Tool]| {
            formats::olmo3()
                .grammar(tools, true, false)
                .expect("a grammar")
                .payload()
        };
        let comparisons =
            || super::super::schema::REQUIRED_COMPARED.with(|compared| compared.replace(0));

        comparisons();
        let repeated = grammar(&tools(vec!["a"; 64]));
        let compared = comparisons();
        let once = grammar(&tools(vec!["a"]));
        assert!(compared >= 3, "every property is looked up");
        assert_eq!(compared, comparisons(), "one comparison a property");
        assert_eq!(repeated, once);
    }
}
