//! Templates compiled into symphony tables, checked against pinned fixtures, transformers' value
//! reading, and random outputs read as the template's reader does.

#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test: a bad fixture or table should panic"
)]

mod common;
mod replay;

use std::{collections::BTreeMap, fmt::Write as _};

use common::{fixtures_dir, read_json, read_jsonl, untag};
use openai_protocol::common::Tool;
use replay::{check_contract, compiled, compiled_dir, pinned, plans, rows, run, Said};
use serde_json::{json, Value};
use smg_response_template::{
    load_response_template, read_response_template,
    to_symphony::{compile, Compiled, Construct, Refusals, TRANSFORMERS},
    Event as RegionEvent, ResponseParser, ResponseTemplate,
};
use symphony::{
    shape::{Dialect, Duplicates, Schema, ValueParser},
    Declared, EngineFinish, ValueRead,
};

fn outcome(id: &str, result: Option<&Result<Compiled, Refusals>>) -> String {
    match result {
        None => format!("{id}\tnot read\n"),
        Some(Ok(compiled)) => format!("{id}\ttable\t{}\n", compiled.summary),
        Some(Err(refusals)) => {
            let mut line = format!("{id}\trefused");
            for (at, refusal) in refusals.refusals().iter().enumerate() {
                let sep = if at == 0 { '\t' } else { ' ' };
                let _ = write!(
                    line,
                    "{sep}{} ({}: {})",
                    refusal.construct, refusal.scope, refusal.detail
                );
            }
            line + "\n"
        }
    }
}

#[test]
fn the_public_templates_compile_or_are_refused_as_pinned() {
    let mut seen = String::new();
    for row in rows(&compiled_dir()) {
        seen.push_str(&outcome(&row.id, compiled(&row).as_ref()));
    }
    pinned("corpus.tsv", &seen);
}

#[test]
fn the_fixture_templates_compile_or_are_refused_as_pinned() {
    let mut seen = String::new();
    for row in rows(&fixtures_dir()) {
        let result = compiled(&row);
        if result.is_some() {
            seen.push_str(&outcome(&row.id, result.as_ref()));
        }
    }
    pinned("to_symphony.tsv", &seen);
}

#[test]
fn a_compiled_table_keeps_the_tags_of_a_thought_the_request_does_not_separate() {
    // Every field has an open, so the table starts in a framing state as a registry table does; the
    // thought stays in the content with its tags.
    let row = rows(&fixtures_dir())
        .into_iter()
        .find(|row| row.id == "hf-tests/qwen3_template");
    let Some(Some(Ok(table))) = row.as_ref().map(compiled) else {
        panic!("the template compiles");
    };
    let kept = table.format.without_reasoning();
    let events = run(
        &kept,
        &Declared::default(),
        "",
        "<think>Hm.</think>",
        &[],
        &EngineFinish::Stop,
    );
    let said = Said::of(&events);
    assert_eq!(
        (said.content.as_str(), said.reasoning.concat().as_str()),
        ("<think>Hm.</think>", "")
    );
}

#[test]
fn a_refusal_is_displayed_as_the_first_and_lists_every_construct() {
    let template = read_response_template(&json!({
        "start_anchor_pattern": "<a>\\s*",
        "fields": {
            "content": {"open": "<c>", "close": "</c>", "repeats": true},
            "tool_calls": {
                "open": "<t>", "close": "</t>", "content": "kv-lines",
                "transform": {"function": {"name": "{name}", "arguments": "{content}"}}
            }
        }
    }))
    .unwrap();
    let refused = compile(&template, &[]).unwrap_err();
    assert_eq!(
        refused.constructs(),
        [
            Construct::AnchorNotFinite,
            Construct::RepeatedTextField,
            Construct::NonRepeatingCalls,
            Construct::KeyValueLines,
            Construct::HeaderName,
        ]
    );
    assert_eq!(
        refused.to_string(),
        "response_template: AnchorNotFinite: a start anchor pattern that is not literal text"
    );
}

#[test]
fn each_construct_no_table_reads_is_refused_by_name() {
    let call = |field: Value| json!({"start_anchor": "<a>", "fields": {"tool_calls": field}});
    let named = json!({"function": {"name": "{name}", "arguments": "{content}"}});
    let text = |fields: Value| json!({"start_anchor": "<a>", "fields": fields});
    let cases = [
        (
            Construct::ImplicitField,
            text(json!({"thinking": {"close": "</t>"}})),
        ),
        (
            Construct::SharedField,
            text(json!({
                "thinking": {"open": "<t>", "close": "</t>"},
                "reasoning_content": {"open": "<r>", "close": "</r>"},
            })),
        ),
        (
            Construct::TextFieldContent,
            text(json!({"content": {"open": "<c>", "close": "</c>", "content": "json"}})),
        ),
        (
            Construct::TextFieldTransform,
            text(
                json!({"content": {"open": "<c>", "close": "</c>", "transform": {"text": "{content}"}}}),
            ),
        ),
        (
            Construct::RepeatedTextField,
            text(json!({
                "content": {"open": "<c>", "close": "</c>", "repeats": true, "join": "\n"}
            })),
        ),
        (
            Construct::Default,
            json!({
                "start_anchor": "<a>",
                "defaults": {"content": "hi"},
                "fields": {"content": {"open": "<c>", "close": "</c>"}},
            }),
        ),
        (
            // transformers' message holds the default whether or not a field writes it.
            Construct::Default,
            json!({
                "start_anchor": "<a>",
                "defaults": {"thinking": "hi"},
                "fields": {"content": {"open": "<c>", "close": "</c>"}},
            }),
        ),
        (
            Construct::TextFieldDelimiter,
            text(json!({"thinking": {"open_pattern": "<t>\\w+", "close": "</t>"}})),
        ),
        (
            Construct::UntrimmedSlack,
            text(json!({"content": {
                "open_pattern": "<c>\\s*", "close": "</c>", "content_args": {"strip": false},
            }})),
        ),
        (
            Construct::SlackBeforeMarker,
            text(json!({
                "thinking": {"open": "<t>", "close_pattern": "</t>\\s*"},
                "content": {"open": " <c>", "close": "</c>"},
            })),
        ),
        (
            // The pattern's match starts in the whitespace before `</t>`, ahead of the newline
            // the table would read first.
            Construct::SlackBeforeMarker,
            text(json!({"thinking": {"open": "<t>", "close_pattern": "(?:\\s*</t>|\\n)"}})),
        ),
        (
            Construct::SlackBeforeMarker,
            text(json!({
                "content": {"close_pattern": "\\s*<e>"},
                "notes": {"open": "\n", "close": "</n>"},
            })),
        ),
        (
            Construct::AlternativeOrder,
            text(json!({"thinking": {"open_pattern": "(?:<t>|<t>x)", "close": "</t>"}})),
        ),
        (
            Construct::NoLiteral,
            text(json!({"thinking": {"open_pattern": "[^<]*<t>", "close": "</t>"}})),
        ),
        (
            Construct::ZeroWidthOpen,
            text(json!({"thinking": {"open_pattern": "(?=[\\s\\S]*?</t>)", "close": "</t>"}})),
        ),
        (
            Construct::SharedOpenMarker,
            text(json!({
                "thinking": {"open": "<x>", "close": "</t>"},
                "notes": {"open": "<x>", "close": "</n>"},
            })),
        ),
        (
            Construct::MarkerInsideMarker,
            text(json!({
                "thinking": {"open": "<t>", "close": "</t>"},
                "content": {"open": "<c>", "close": "z</t>"},
            })),
        ),
        (
            Construct::NonRepeatingCalls,
            call(json!({"open": "<c>", "close": "</c>", "content": "json", "transform": named})),
        ),
        (
            Construct::TransformEach,
            call(json!({
                "open": "<c>", "close": "</c>", "repeats": true, "content": "json",
                "transform": named, "transform_each": true,
            })),
        ),
        (
            Construct::CallTransform,
            call(
                json!({"open": "<c>", "close": "</c>", "repeats": true, "transform": {"function": 5}}),
            ),
        ),
        (
            Construct::DottedPath,
            call(json!({
                "open": "<c>", "close": "</c>", "repeats": true, "content": "json",
                "transform": {"function": {"name": "{content.name}", "arguments": "{content.args}"}},
            })),
        ),
        (
            Construct::CallContent,
            call(
                json!({"open": "<c>", "close": "</c>", "repeats": true, "content": "int", "transform": named}),
            ),
        ),
        (
            Construct::JsonArguments,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "json", "transform": named,
            })),
        ),
        (
            Construct::JsonEnvelope,
            call(json!({
                "open": "<c>", "close": "</c>", "repeats": true, "content": "json",
                "content_args": {"allow_non_json": true}, "transform": {"function": "{content}"},
            })),
        ),
        (
            Construct::JsonDialect,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "json", "content_args": {"unquoted_keys": true}, "transform": named,
            })),
        ),
        (
            Construct::TaggedParameters,
            call(json!({
                "open": "<c>", "close": "</c>", "repeats": true, "content": "xml-inline",
                "content_args": {"tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)</k>"},
                "transform": {"function": "{content}"},
            })),
        ),
        (
            Construct::TagPattern,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {"tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)(?<=x)</k>"},
                "transform": named,
            })),
        ),
        (
            Construct::TagPattern,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {"tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)"},
                "transform": named,
            })),
        ),
        (
            Construct::TagPattern,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {"tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*)</k>"},
                "transform": named,
            })),
        ),
        (
            Construct::TagPattern,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {"tag_pattern": "(?P<key>\\w+)=(?P<value>.*?);"},
                "transform": named,
            })),
        ),
        (
            Construct::EndBeforeTrailer,
            call(json!({
                "open": "<c>", "close_pattern": "</f>\\s*</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {"tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)(?:</k>|(?=<k=))"},
                "transform": {"function": {"name": "f", "arguments": "{content}"}},
            })),
        ),
        (
            Construct::NestedValueParser,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {
                    "tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)</k>",
                    "value_parser": {"name": "kv-lines"},
                },
                "transform": named,
            })),
        ),
        (
            Construct::CallAlternatives,
            call(json!({
                "open_pattern": "(?:<c>(?P<name>\\w+)>|<d>)", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {"tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)</k>"},
                "transform": named,
            })),
        ),
        (
            Construct::KeyValueLines,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "kv-lines", "transform": named,
            })),
        ),
        (
            Construct::MergeDuplicates,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)>", "close": "</c>", "repeats": true,
                "content": "xml-inline",
                "content_args": {
                    "tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)</k>",
                    "merge_duplicates": true,
                },
                "transform": named,
            })),
        ),
        (
            Construct::HeaderName,
            call(
                json!({"open": "<c>", "close": "</c>", "repeats": true, "content": "json", "transform": named}),
            ),
        ),
        (
            Construct::UnboundedHeaderRun,
            call(json!({
                "open_pattern": "<c>(?P<name>\\w+)[\\s\\S]*<m>", "close": "</c>", "repeats": true,
                "content": "json", "transform": named,
            })),
        ),
    ];
    for (construct, spec) in cases {
        let template = read_response_template(&spec).unwrap_or_else(|e| panic!("{construct}: {e}"));
        let refused = compile(&template, &[]).expect_err(construct.code());
        assert!(
            refused.constructs().contains(&construct),
            "{construct}: {:?}",
            refused.refusals()
        );
    }
}

fn value_parser(spec: &Value) -> ValueParser {
    if spec.is_null() {
        return ValueParser::Raw;
    }
    let args = &spec["args"];
    let flag = |key: &str, default: bool| args.get(key).and_then(Value::as_bool).unwrap_or(default);
    match spec["name"].as_str().unwrap_or("text") {
        "text" => ValueParser::Text {
            strip: flag("strip", true),
        },
        "json" => ValueParser::Json {
            dialect: Dialect {
                bare_keys: flag("unquoted_keys", false),
                string_delims: args["string_delims"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|pair| {
                        (
                            pair[0].as_str().unwrap().into(),
                            pair[1].as_str().unwrap().into(),
                        )
                    })
                    .collect(),
            },
            allow_non_json: flag("allow_non_json", false),
            strip: flag("strip", true),
        },
        "int" => ValueParser::Int,
        "float" => ValueParser::Float,
        "bool" => ValueParser::Bool {
            strip: flag("strip", true),
        },
        other => panic!("no value parser {other}"),
    }
}

fn json_of(written: &str) -> Value {
    serde_json::from_str(written).unwrap_or_else(|e| panic!("{written:?} is no JSON: {e}"))
}

fn recorded(row: &Value) -> Value {
    match row.get("output") {
        Some(output) => untag(output),
        None => row["text"].clone(),
    }
}

#[test]
fn values_are_typed_as_transformers_types_them() {
    let dir = compiled_dir();
    let manifest = read_json(&dir, "manifest.json");
    let schemas = untag(&manifest["value_schemas"]);
    let tools = untag(&manifest["value_tools"]);
    let root = &tools[0]["function"]["parameters"];
    let api: Vec<Tool> = serde_json::from_value(tools.clone()).unwrap();
    let declared = Declared::of(&api);
    let mut casts: BTreeMap<String, bool> = BTreeMap::new();
    let mut counted = BTreeMap::new();
    for row in read_jsonl(&dir, "values") {
        let kind = row["kind"].as_str().unwrap();
        *counted.entry(kind.to_owned()).or_insert(0) += 1;
        match kind {
            "coerce" => {
                let key = row["schema"].as_str().unwrap();
                let text = row["text"].as_str().unwrap();
                let schema = Schema {
                    root,
                    property: &schemas[key],
                };
                let expected = recorded(&row);
                let read = TRANSFORMERS.read(&ValueParser::Raw, text, Some(schema));
                assert_eq!(json_of(&read), expected, "{key} {text:?}");
                let kept = expected == Value::String(text.to_owned());
                let member =
                    TRANSFORMERS.member(&Value::String(text.to_owned()).to_string(), Some(schema));
                assert_eq!(
                    member.as_deref().map(json_of),
                    (!kept).then_some(expected),
                    "{key} {text:?} as a member"
                );
                *casts.entry(key.to_owned()).or_default() |= !kept && row.get("error").is_none();
            }
            "sub_parse" => {
                let parser = value_parser(&row["value_parser"]);
                let text = row["text"].as_str().unwrap();
                let read = TRANSFORMERS.read(&parser, text, None);
                assert_eq!(json_of(&read), recorded(&row), "{parser:?} {text:?}");
            }
            "coerce_tool_calls" => {
                let call = untag(&row["value"]);
                let name = call["function"]["name"].as_str().unwrap();
                let output = untag(&row["output"]);
                let expected = &output["function"]["arguments"];
                for (key, value) in call["function"]["arguments"].as_object().unwrap() {
                    let schema = declared
                        .parameter(name, key)
                        .map(|(root, property)| Schema { root, property });
                    let read = TRANSFORMERS.read(&ValueParser::json(), &value.to_string(), schema);
                    assert_eq!(json_of(&read), expected[key], "{call} {key} as a value");
                    if value.is_string() {
                        let member = TRANSFORMERS
                            .member(&value.to_string(), schema)
                            .map_or_else(|| value.clone(), |typed| json_of(&typed));
                        assert_eq!(member, expected[key], "{call} {key} as a member");
                    }
                }
            }
            other => panic!("no kind {other}"),
        }
    }
    for (key, cast) in &casts {
        let schema = Schema {
            root,
            property: &schemas[key.as_str()],
        };
        assert_eq!(
            TRANSFORMERS.streams(&ValueParser::json(), Some(schema)),
            !cast,
            "{key}"
        );
    }
    assert!(TRANSFORMERS.streams(&ValueParser::json(), None));
    assert_eq!(TRANSFORMERS.duplicates(), Duplicates::Last);
    assert_eq!(
        counted,
        BTreeMap::from([
            ("coerce".to_owned(), 810),
            ("coerce_tool_calls".to_owned(), 9),
            ("sub_parse".to_owned(), 588),
        ])
    );
}

fn synthetic() -> Vec<(&'static str, Value, Vec<&'static str>)> {
    let filler = ["hi", " ", "\n", "x<", "<e", "turn", "é", "\u{a0}", "\u{1c}"];
    let with = |pieces: &[&'static str]| -> Vec<&'static str> {
        pieces
            .iter()
            .chain(pieces)
            .chain(pieces)
            .chain(filler.iter())
            .copied()
            .collect()
    };
    vec![
        (
            "framing",
            json!({
                "start_anchor": "<turn>",
                "fields": {
                    "thinking": {"open": "<t>", "close": "<e><turn>"},
                    "content": {"open": "<c>", "close": ["<r>", "<e>"]},
                },
            }),
            with(&["<t>", "<e><turn>", "<e>", "<c>", "<turn>"]),
        ),
        (
            "slack",
            json!({
                "start_anchor": ["<turn>", "<turn2>"],
                "fields": {
                    "reasoning_content": {"open_pattern": "<t>\\s*", "close_pattern": "\\s*</t>\\s*"},
                    "content": {"close_pattern": "\\s*(?:<end>|<stop>)"},
                },
            }),
            with(&["<t>", "</t>", "<end>", "<turn>", "  ", "\n\n"]),
        ),
        (
            "kept",
            json!({
                "start_anchor_pattern": "<a>(?:<b>|<c>)?",
                "defaults": {"role": "assistant", "note": "x"},
                "fields": {
                    "notes": {"open": "<n>", "close": "</n>"},
                    "content": {"open": "<c>", "close": "</c>", "content_args": {"strip": false}},
                },
            }),
            with(&["<n>", "</n>", "<c>", "</c>", "<a>", "<b>"]),
        ),
        (
            "outside-field",
            json!({
                "start_anchor": "<s>",
                "fields": {
                    "log": {"close": "<x>"},
                    "thinking": {"open": "<x>", "close": "</x>"},
                },
            }),
            with(&["<x>", "</x>", "<s>"]),
        ),
    ]
}

fn read_joined(template: &ResponseTemplate, output: &str) -> Option<(String, String)> {
    let mut parser = ResponseParser::new(template, "", &[]).ok()?;
    let mut events = parser.feed(output).ok()?;
    events.extend(parser.finalize().ok()?.1);
    let (mut reasoning, mut content) = (String::new(), String::new());
    for event in events {
        if let RegionEvent::RegionClose { field, value } = event {
            match (field.as_str(), value.as_str()) {
                ("thinking" | "reasoning_content", Some(text)) => reasoning.push_str(text),
                ("content", Some(text)) => content.push_str(text),
                _ => {}
            }
        }
    }
    Some((reasoning, content))
}

#[test]
fn compiled_tables_read_random_outputs_as_the_template_reader_does() {
    for (name, spec, pieces) in synthetic() {
        let template = load_response_template(&spec).unwrap();
        let format = compile(&template, &["<stop>", "<r>"])
            .unwrap_or_else(|why| panic!("{name}: {why}"))
            .format;
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ name.len() as u64;
        let mut next = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        for _ in 0..600 {
            let count = next(16);
            let output: String = (0..count).map(|_| pieces[next(pieces.len())]).collect();
            let Some((reasoning, content)) = read_joined(&template, &output) else {
                continue;
            };
            for (plan, cuts) in plans(&output, &pieces, 64).into_iter().take(40) {
                let place = format!("{name}: {output:?} ({plan})");
                let events = run(
                    &format,
                    &Declared::default(),
                    "",
                    &output,
                    &cuts,
                    &EngineFinish::Stop,
                );
                check_contract(&place, &output, &events);
                let said = Said::of(&events);
                assert_eq!(said.reasoning.concat(), reasoning, "{place}: reasoning");
                assert_eq!(said.content, content, "{place}: content");
            }
        }
    }
}

type Read = (String, String, Vec<(String, Value)>);

fn read_message(template: &ResponseTemplate, output: &str, tools: &[Value]) -> Option<Read> {
    let mut parser = ResponseParser::new(template, "", tools).ok()?;
    let mut events = parser.feed(output).ok()?;
    events.extend(parser.finalize().ok()?.1);
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for event in events {
        if let RegionEvent::RegionClose { field, value } = event {
            match (field.as_str(), value.as_str()) {
                ("thinking" | "reasoning_content", Some(text)) => reasoning.push_str(text),
                ("content", Some(text)) => content.push_str(text),
                ("tool_calls", None) => {
                    let function = &value["function"];
                    let name = function["name"].as_str().unwrap_or_default().to_owned();
                    calls.push((name, function["arguments"].clone()));
                }
                _ => {}
            }
        }
    }
    Some((reasoning, content, calls))
}

fn said_message(said: &Said, cut: bool) -> Read {
    let calls = said
        .calls
        .iter()
        .map(|(index, _, name)| {
            let arguments = said
                .arguments
                .iter()
                .find(|(at, _)| at == index)
                .map(|(_, json)| json.as_str())
                .unwrap_or_default();
            let value = serde_json::from_str(arguments)
                .or_else(|error| match arguments {
                    "" if cut => serde_json::from_str("{}"),
                    open if cut => serde_json::from_str(&format!("{open}}}")),
                    _ => Err(error),
                })
                .unwrap_or_else(|e| panic!("{arguments:?}: {e}"));
            (name.clone(), value)
        })
        .collect();
    (said.reasoning.concat(), said.content.clone(), calls)
}

fn call_tools() -> Vec<Value> {
    let tools = json!([
        {"type": "function", "function": {"name": "f", "parameters": {
            "type": "object",
            "properties": {
                "n": {"type": "integer"},
                "b": {"type": "boolean"},
                "s": {"type": "string"},
                "o": {"type": "object"},
            },
        }}},
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        }}},
    ]);
    tools.as_array().cloned().unwrap()
}

fn call_templates() -> Vec<(String, Value, Vec<String>, Vec<&'static str>)> {
    let filler = ["hi", " ", "\n", "x<", "é", "\u{a0}"];
    let with = |pieces: &[&'static str]| -> Vec<&'static str> {
        pieces
            .iter()
            .chain(pieces)
            .chain(filler.iter())
            .copied()
            .collect()
    };
    let named =
        json!({"type": "function", "function": {"name": "{name}", "arguments": "{content}"}});
    let mut templates = vec![
        (
            "abstract/calls-ahead".to_owned(),
            json!({
                "start_anchor": "<turn>",
                "fields": {
                    "thinking": {"open": "<t>", "close": "</t>"},
                    "tool_calls": {
                        "open_pattern": "<c (?P<name>\\w+)",
                        "close": ["</c>", "<stop>"],
                        "repeats": true,
                        "content": "xml-inline",
                        "content_args": {
                            "tag_pattern": "<k=(?P<key>\\w+)>(?P<value>.*?)(?:</k>|(?=<k=))",
                            "value_parser": {"name": "json", "args": {"allow_non_json": true}},
                        },
                        "transform": named,
                    },
                },
            }),
            vec!["<stop>".to_owned()],
            with(&[
                "<t>",
                "</t>",
                "<c f",
                "<c g",
                "<c ",
                "<k=n>",
                "<k=b>",
                "<k=s>",
                "<k=o>",
                "5",
                "true",
                "\"7\"",
                "{\"a\": 1}",
                "</k>",
                "</c>",
                "<turn>",
                "<k=n>5</k>",
                "<k=b>true",
                "<k=s>\"7\" ",
                "<k=o>{\"a\": [1]}</k>",
                "<c f<k=n>06</k></c>",
            ]),
        ),
        (
            "abstract/calls-text".to_owned(),
            json!({
                "start_anchor": "<turn>",
                "fields": {
                    "content": {"close": "<end>"},
                    "tool_calls": {
                        "open": "<call>",
                        "close_pattern": "</args>\\s*</call>",
                        "repeats": true,
                        "content": "xml-inline",
                        "content_args": {
                            "tag_pattern": "<v (?P<key>\\w+)>(?P<value>.*?)</v>",
                            "value_parser": {"name": "text", "args": {"strip": false}},
                        },
                        "transform": {"function": {"name": "f", "arguments": "{content}"}},
                    },
                },
            }),
            Vec::new(),
            with(&[
                "<call>",
                "<v n>",
                "<v s>",
                "<v b>",
                " 5 ",
                "1",
                "a b",
                "</v>",
                "</args>",
                "</call>",
                "</args></call>",
                "<end>",
                "<turn>",
                "<v n>7</v>",
                "<v s> x </v>",
                "<v b>1</v>\n",
                "</args>\n</call>",
                "<call><v s>y</v></args></call>",
            ]),
        ),
    ];
    let public: [(&str, &[&'static str]); 5] = [
        (
            "hub/muse-glimmer",
            &[
                "to=self<|message|>",
                "to=user<|message|>",
                "<|eom|>",
                "<atem:invoke",
                " name=\"get_weather\">",
                " x=\"1\" name=\"f\">",
                "<atem:parameter",
                " name=\"city\">",
                " name=\"days\" y>",
                "Paris",
                "\"Paris\"",
                "3",
                "</atem:parameter>",
                "</atem:invoke>",
                "<|start|>assistant",
                "<atem:invoke name=\"get_weather\">",
                "<atem:parameter name=\"city\">Paris</atem:parameter>",
                "<atem:parameter name=\"days\">3</atem:parameter> ",
            ],
        ),
        (
            "serve/qwen3_5",
            &[
                "<think>",
                "</think>",
                "<tool_call>",
                "<function=get_weather>",
                "<function=f>",
                "<parameter=city>",
                "<parameter=days>",
                "Paris",
                "3",
                "</parameter>",
                "</function>",
                "</tool_call>",
                "<|im_start|>assistant\n",
                "<tool_call>\n<function=get_weather>\n",
                "<parameter=city>\nParis\n</parameter>\n",
                "<parameter=days>\n3\n</parameter>\n",
                "</function>\n</tool_call>",
            ],
        ),
        (
            "trl/qwen3_5",
            &[
                "<think>",
                "</think>",
                "<tool_call>",
                "<function=get_weather>",
                "<function=f>",
                "<parameter=city>",
                "<parameter=days>",
                "Paris",
                "3",
                "[1]",
                "</parameter>",
                "</function>",
                "</tool_call>",
                "<|im_start|>assistant\n",
                "<tool_call>\n<function=get_weather>\n",
                "<parameter=city>\nParis\n</parameter>\n",
                "<parameter=days>\n3\n</parameter>\n",
                "</function>\n</tool_call>\n",
            ],
        ),
        (
            "hf-tests/qwen3_template",
            &[
                "<think>",
                "</think>",
                "<tool_call>",
                "<function=get_weather>",
                "<function=f>",
                "<parameter=city>",
                "<parameter=days>",
                "Paris",
                "3",
                "\"3\"",
                "</parameter>",
                "</tool_call>",
                "<|im_start|>assistant\n",
                "<tool_call>\n<function=get_weather>\n",
                "<parameter=city>\nParis\n</parameter>\n",
                "<parameter=days>\n3\n</parameter>\n",
            ],
        ),
        (
            "hf-tests/_XML_STRING_ARGS_TEMPLATE",
            &[
                "<tool_call>",
                "<function=get_weather>",
                "<parameter=city>",
                "<parameter=days>",
                "Paris",
                "3",
                "</parameter>",
                "</tool_call>",
                "<|im_start|>assistant\n",
                "<tool_call>\n<function=get_weather>\n",
                "<parameter=city>\nParis\n</parameter>\n",
                "<parameter=days>\n3\n</parameter>\n",
            ],
        ),
    ];
    let rows = rows(&compiled_dir());
    for (id, pieces) in public {
        let row = rows.iter().find(|row| row.id == id).unwrap();
        templates.push((
            id.to_owned(),
            row.spec.clone(),
            row.stops.clone(),
            with(pieces),
        ));
    }
    templates
}

#[test]
fn compiled_calls_read_random_outputs_as_the_template_reader_does() {
    let tools = call_tools();
    let api: Vec<Tool> = serde_json::from_value(Value::Array(tools.clone())).unwrap();
    let declared = Declared::of(&api);
    let mut read = 0;
    for (name, spec, stops, pieces) in call_templates() {
        let template = load_response_template(&spec).unwrap();
        let stops: Vec<&str> = stops.iter().map(String::as_str).collect();
        let format = compile(&template, &stops)
            .unwrap_or_else(|why| panic!("{name}: {why}"))
            .format;
        let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ name.len() as u64;
        let mut next = |below: usize| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize % below
        };
        for _ in 0..600 {
            let count = next(16);
            let output: String = (0..count).map(|_| pieces[next(pieces.len())]).collect();
            let Some(expected) = read_message(&template, &output, &tools) else {
                continue;
            };
            read += 1;
            for (plan, cuts) in plans(&output, &pieces, 64).into_iter().take(40) {
                for (finish, cut) in [(EngineFinish::Stop, false), (EngineFinish::Length, true)] {
                    let place = format!("{name}: {output:?} ({plan}, {finish:?})");
                    let events = run(&format, &declared, "", &output, &cuts, &finish);
                    check_contract(&place, &output, &events);
                    assert_eq!(said_message(&Said::of(&events), cut), expected, "{place}");
                }
            }
        }
    }
    assert!(read > 3000, "{read} outputs read");
}

#[test]
fn joined_content_and_calls_that_name_themselves_compile_and_read_a_turn() {
    const OPEN: &str = "u<end>\n<turn><t>";
    const CLOSED: &str = "u<end>\n<turn><t></t>";
    const PARIS: &str = r#"<c>{"name": "get_weather", "arguments": {"city": "Paris"}}</c>"#;
    const ROME: &str = r#"<c>{"name": "get_weather", "arguments": {"city": "Rome"}}</c>"#;
    const BARE: &str = r#"<c>{"name": "get_time"}</c>"#;
    const COMPACT: &str = r#"<c>{"name":"get_weather","arguments":{"city":"Paris"}}</c>"#;
    const OTHER_KEYS: &str = r#"<c>{"tool_name": "get_time", "parameters": {"city": "Rome"}, "name": "get_weather", "arguments": {"city": "Paris"}}</c>"#;
    const KEYS_FIRST: &str = r#"<c>{"name": "get_weather", "arguments": {"city": "Paris"}, "tool_name": "get_time", "parameters": {"city": "Rome"}}</c>"#;
    // A key written twice: the first is read.
    const NAME_TWICE: &str =
        r#"<c>{"name": "get_weather", "name": "get_time", "arguments": {"city": "Paris"}}</c>"#;
    let template = load_response_template(&json!({
        "start_anchor": "<turn>",
        "fields": {
            "reasoning_content": {
                "open": "<t>", "close": "</t>", "content_args": {"strip": false},
            },
            "tool_calls": {
                "open": "<c>", "close": "</c>", "repeats": true, "content": "json",
                "transform": {"type": "function", "function": "{content}"},
            },
            "content": {
                "close": ["<end>", "<stop>"], "repeats": true, "join": "",
                "content_args": {"strip": false},
            },
        },
    }))
    .unwrap();
    let format = compile(&template, &["<stop>"])
        .unwrap_or_else(|why| panic!("{why}"))
        .format;
    let paris = ("get_weather", r#"{"city": "Paris"}"#);
    let rome = ("get_weather", r#"{"city": "Rome"}"#);
    let compact = ("get_weather", r#"{"city":"Paris"}"#);
    let rows = [
        (
            OPEN,
            "I think.</t>The answer.".to_owned(),
            "I think.",
            "The answer.",
            vec![],
        ),
        (OPEN, format!("t</t>{PARIS}"), "t", "", vec![paris]),
        (OPEN, format!("t</t>{COMPACT}"), "t", "", vec![compact]),
        (OPEN, format!("t</t>{OTHER_KEYS}"), "t", "", vec![paris]),
        (OPEN, format!("t</t>{KEYS_FIRST}"), "t", "", vec![paris]),
        (OPEN, format!("t</t>{NAME_TWICE}"), "t", "", vec![paris]),
        (
            OPEN,
            format!("t</t>{PARIS}{ROME}"),
            "t",
            "",
            vec![paris, rome],
        ),
        (
            OPEN,
            format!("t</t>{BARE}"),
            "t",
            "",
            vec![("get_time", "{}")],
        ),
        (CLOSED, "The answer.".to_owned(), "", "The answer.", vec![]),
        (
            OPEN,
            "</t>The answer.".to_owned(),
            "",
            "The answer.",
            vec![],
        ),
        (
            OPEN,
            format!("t</t>{PARIS}After."),
            "t",
            "After.",
            vec![paris],
        ),
        (
            OPEN,
            format!("t</t>Before.{PARIS}"),
            "t",
            "Before.",
            vec![paris],
        ),
        (
            "",
            "t</t>The answer.".to_owned(),
            "",
            "t</t>The answer.",
            vec![],
        ),
    ];
    let mut wrong = Vec::new();
    for (prompt, output, thought, content, calls) in &rows {
        for cut in 0..output.len() {
            let cuts = if cut == 0 { vec![] } else { vec![cut] };
            let events = run(
                &format,
                &Declared::default(),
                prompt,
                output,
                &cuts,
                &EngineFinish::Stop,
            );
            check_contract(output, output, &events);
            let said = Said::of(&events);
            let read: Vec<(&str, &str)> = said
                .calls
                .iter()
                .map(|(index, _, name)| {
                    let arguments = said
                        .arguments
                        .iter()
                        .find(|(at, _)| at == index)
                        .map_or("", |(_, json)| json.as_str());
                    (name.as_str(), arguments)
                })
                .collect();
            if said.reasoning.concat() != *thought || said.content != *content || read != *calls {
                wrong.push(format!(
                    "{output:?} cut at {cut}: {:?}, {:?}, {read:?}",
                    said.reasoning, said.content
                ));
                break;
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
