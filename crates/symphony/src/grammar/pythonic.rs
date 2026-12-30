//! Python calls written from the table's markers: Olmo 3's one call per line, LFM2.5's Python list,
//! and Llama 4's list alone in the turn with no marker around it.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    repeated,
    schema::{
        alternatives, joined, keyword, kind, shape, takes_alternatives, Definitions, Required,
    },
    words, CallMarkers, Count, Grammar, Tag,
};
use crate::{
    format::Whitespace,
    pythonic::{Dialect, Framing, Values},
};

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

pub(super) fn list_alone(dialect: Dialect, tools: &[&Tool], count: Count<'_>) -> Grammar {
    let (open, between, close) = framing(dialect.framing);
    let list = Grammar::Sequence(vec![
        Grammar::ConstString(open.to_string()),
        calls_joined(dialect, tools, count, between),
        Grammar::ConstString(count.end(close)),
    ]);
    or_prose(list, count, r"\s*[^\s\[]", None)
}

/// Prose must start with neither bracket, since a dict alone reads as a call, and hold no `marker`,
/// since the reader takes the calls behind one wherever it stands.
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

/// The regex takes the prose's leading whitespace and first character, which may be the marker's
/// own, so the rest excludes the marker after its first character.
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

#[derive(Clone, Copy)]
enum Keys {
    Keyword,
    Dict,
}

fn framing(framing: Framing) -> (&'static str, &'static str, &'static str) {
    match framing {
        Framing::OnePerLine => ("", "\n", ""),
        Framing::List => ("[", ", ", "]"),
    }
}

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

fn call(name: &str, parameters: &Value, values: Values) -> Grammar {
    Grammar::Sequence(vec![
        Grammar::ConstString(format!("{name}(")),
        arguments(parameters, values),
        Grammar::ConstString(")".to_string()),
    ])
}

fn arguments(parameters: &Value, values: Values) -> Grammar {
    pairs(parameters, values, Keys::Keyword).unwrap_or_else(any_arguments)
}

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
    Some(members(properties, &required, |key, schema| {
        argument(key, schema, definitions, values, keys)
    }))
}

fn members(
    properties: &serde_json::Map<String, Value>,
    required: &Required,
    pair: impl Fn(&str, &Value) -> Grammar,
) -> Grammar {
    let pairs: Vec<(Grammar, bool)> = properties
        .iter()
        .map(|(key, schema)| (pair(key, schema), required.holds(key)))
        .collect();
    let weights: Vec<(usize, bool)> = pairs
        .iter()
        .map(|(pair, required)| (pair.nodes(), *required))
        .collect();
    if takes_alternatives(&weights) {
        alternatives(&pairs, ", ")
    } else {
        joined(&pairs, ", ")
    }
}

/// In a dict, a value whose pointer names nothing is any JSON value, since no grammar compiles
/// such a pointer.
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
            dict_value(schema, definitions, values, NESTED),
        ),
    };
    Grammar::Sequence(vec![Grammar::ConstString(key), value])
}

/// How many levels of a dict's objects and lists are written in Python's form; deeper, as JSON.
const NESTED: usize = 4;

/// An object with declared properties and a list with declared items are written as the
/// template's `str()` of the arguments writes them, in Python's form like the rest of the dict.
fn dict_value(
    schema: &Value,
    definitions: Definitions<'_>,
    values: Values,
    depth: usize,
) -> Grammar {
    let target = definitions.target_of(schema);
    let python = depth
        .checked_sub(1)
        .and_then(|depth| match kind(schema, definitions)? {
            "object" => {
                let properties = keyword(schema, target, "properties")
                    .and_then(Value::as_object)
                    .filter(|properties| !properties.is_empty())?;
                let required: Vec<&str> = keyword(schema, target, "required")
                    .and_then(Value::as_array)
                    .map(|names| names.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let pairs = members(properties, &Required::from(required), |key, schema| {
                    Grammar::Sequence(vec![
                        Grammar::ConstString(format!("'{}': ", escape(key, '\''))),
                        dict_value(schema, definitions, values, depth),
                    ])
                });
                Some(Grammar::Sequence(vec![
                    Grammar::ConstString("{".to_string()),
                    pairs,
                    Grammar::ConstString("}".to_string()),
                ]))
            }
            "array" => {
                let items = keyword(schema, target, "items").filter(|items| items.is_object())?;
                let item = dict_value(items, definitions, values, depth);
                Some(Grammar::Sequence(vec![
                    Grammar::ConstString("[".to_string()),
                    Grammar::Optional(Box::new(repeated(item, ", "))),
                    Grammar::ConstString("]".to_string()),
                ]))
            }
            _ => None,
        });
    python
        .or_else(|| pinned(schema, definitions, values))
        .unwrap_or_else(|| {
            open_json(if definitions.pointers_resolve(schema) {
                definitions.attached_to(schema)
            } else {
                json!({})
            })
        })
}

fn value(schema: &Value, definitions: Definitions<'_>, values: Values) -> Grammar {
    pinned(schema, definitions, values).unwrap_or_else(any_value)
}

/// The `enum` is read through the property's `$ref`, so a reference to a definition holding one
/// (Pydantic's `Enum` field) is quoted as the template quotes it.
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

/// The reader keeps the text between `quote` as it stands and decodes no escape, so the as-written
/// form is offered only when the option holds no such quote.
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

fn other_quote(quote: char) -> char {
    if quote == '"' {
        '\''
    } else {
        '"'
    }
}

fn python_string() -> Grammar {
    Grammar::Regex(r#""([^"\\]|\\.)*"|'([^'\\]|\\.)*'"#.to_string())
}

/// Between the template's `quote` the reader decodes no escape, so none is written and a backslash
/// may stand anywhere, right before the closing quote included.
fn quoted_string(quote: char) -> Grammar {
    let other = other_quote(quote);
    Grammar::Regex(format!(
        r"{quote}[^{quote}]*{quote}|{other}([^{other}\\]|\\.)*{other}"
    ))
}

/// A JSON string as a regex rather than `json_schema`: xgrammar's built-in string rule looks ahead
/// for a JSON delimiter and refuses tokens that join the closing quote to `)` (such as `")`).
/// Written as runs of plain characters between escapes, which keeps xgrammar's token mask fast.
fn json_string() -> Grammar {
    Grammar::Regex(
        r#""[^"\\\x00-\x1f]*(\\(["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\\x00-\x1f]*)*""#.to_string(),
    )
}

fn any_value() -> Grammar {
    Grammar::AnyText {
        excludes: vec![")".to_string()],
    }
}

fn any_arguments() -> Grammar {
    any_value()
}

/// A double-quoted string that is a JSON string is read by the strict JSON read first, so JSON's
/// escapes apply there.
fn open_json(schema: Value) -> Grammar {
    Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    }
}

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
        // Up to `past` optional strings the joined pairs fit the bound; from the next count on they
        // take the same pairs as alternatives.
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
        // alternatives it would stand twice, so it stays joined.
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
        value!({"type": "regex", "pattern": r#""[^"\\\x00-\x1f]*(\\(["\\/bfnrt]|u[0-9a-fA-F]{4})[^"\\\x00-\x1f]*)*""#})
    }

    #[test]
    fn olmo3_string_regex_matches_rfc8259_json_strings_only() {
        let val = json_string().to_json();
        let pat = val["pattern"].as_str().expect("regex");
        let re = regex::Regex::new(&format!(r"\A(?:{pat})\z")).expect("re");
        for s in [r#""""#, "\"日🚀\x7f\"", r#""\"\\\/\b\f\n\r\t\u00aB\uFf00""#] {
            assert!(re.is_match(s), "{s:?}");
        }
        for s in [
            "\"\n\"",
            "\"\x00\"",
            "\"\x1f\"",
            "\"\\a\"",
            "\"\\u123g\"",
            "'x'",
            "\"a\"b\"",
            "\"abc",
            "\"abc\\\"",
            "\"\\n\"b\"",
            "\"\\n\\a\"",
            "\"\\n\x1f\"",
        ] {
            assert!(!re.is_match(s), "{s:?}");
        }
    }

    #[test]
    fn olmo3_frames_one_call_per_line_and_types_each_argument() {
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
        let schema = value!({"type": "object", "properties": {
            "a": {"type": "integer"},
            "b": {"type": "boolean"},
        }, "required": ["b"]});
        let json = arguments(&schema, Values::Python).to_json();
        assert_eq!(json["type"], "or");
        assert_eq!(json["elements"].as_array().expect("two starts").len(), 2);
    }

    fn dicts_payload(tools: &[Tool], required: bool) -> String {
        formats::sarashina()
            .grammar(tools, required, false)
            .expect("a grammar")
            .payload()
            .to_string()
    }

    #[test]
    fn a_dicts_prose_holds_no_call_marker_at_its_start_or_after_it() {
        let payload = dicts_payload(&weather_tools(), false);
        assert!(
            payload.contains(r#""excludes":["|tool_calls|>"]"#),
            "{payload}"
        );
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
        let schema = value!({"type": "object", "properties": {}, "additionalProperties": false});
        let payload = dicts_payload(&[tool("now", schema)], true);
        assert!(
            payload.contains(r#""additionalProperties":false"#),
            "{payload}"
        );
    }

    #[test]
    fn a_dict_of_a_tool_sent_with_no_parameters_takes_any_json_object() {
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
        for (schema, narrowed) in [
            (
                value!({"type": ["object", "null"], "additionalProperties": false}),
                value!({"type": "object", "additionalProperties": false}),
            ),
            (
                value!({"additionalProperties": {"type": "integer"}}),
                value!({"additionalProperties": {"type": "integer"}, "type": "object"}),
            ),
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
        let schema = value!({"type": "object", "properties": {"q": {}}});
        let payload = dicts_payload(&[tool("ask", schema)], true);
        assert!(
            payload.contains(r#""value":"'q': "},{"type":"json_schema","json_schema":{}}"#),
            "{payload}"
        );
        assert!(!payload.contains("any_text"), "{payload}");
    }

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
    fn a_dicts_nested_object_and_list_are_written_as_python_writes_them() {
        let schema = value!({
            "type": "object",
            "properties": {
                "env": {"type": "array", "items": {"type": "string"}},
                "config": {
                    "type": "object",
                    "properties": {"tls": {"type": "boolean"}},
                    "required": ["tls"],
                },
            },
            "required": ["env", "config"],
        });
        let payload = dicts_payload(&[tool("deploy", schema)], true);
        assert!(payload.contains(r#""value":"'tls': "#), "{payload}");
        assert!(!payload.contains("json_schema"), "{payload}");
    }

    #[test]
    fn the_quoted_strings_spelling_writes_a_value_as_the_quoted_one_does() {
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
