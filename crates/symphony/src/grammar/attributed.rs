//! Parameters named by an attribute, written from the table's own tags in the family's spelling
//! ([`Tags`]): MiniMax M2's, MiniCPM5's, dots3's and DSML's.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    calls,
    schema::{self, Definitions},
    values::{drop_uncompiled_patterns, narrowed, Kind, Root, Source, ValueOption},
    CallMarkers, Count, Grammar, Tag,
};
use crate::{
    format::Whitespace,
    tagged::attributed::{Tags, Typing},
};

/// `None` for a syntax that needs a block the table has not.
pub(super) fn calls(
    markers: &CallMarkers<'_>,
    tags: &Tags,
    tools: &[&Tool],
    count: Count<'_>,
) -> Option<Grammar> {
    if tags.typing == Typing::StringAttribute {
        return string_attribute_calls(markers, tags, tools, count);
    }
    let ends = Ends {
        parameter_close: tags.parameter_close,
        call_exits: &markers.call_exits,
    };
    let line = if tags.tags_on_their_own_lines {
        "\n"
    } else {
        ""
    };
    let invoke = |tool: &Tool, before: &str, after: &str| {
        Tag::new(
            format!(
                "{before}{}{}\">{line}",
                markers.call_open, tool.function.name
            ),
            arguments(tags, &ends, tool.function.parameters_schema()),
            format!("{}{line}{after}", markers.call_close),
        )
    };
    let Some(block) = markers.block.as_ref() else {
        return Some(count.triggered(
            vec![markers.call_open.to_string()],
            tools.iter().map(|tool| invoke(tool, "", "")).collect(),
        ));
    };
    if tags.block_per_call {
        let before = format!("{}\n", block.open);
        return Some(
            count.triggered(
                vec![block.open.to_string()],
                tools
                    .iter()
                    .map(|tool| invoke(tool, &before, block.close))
                    .collect(),
            ),
        );
    }
    Some(Grammar::Sequence(vec![
        Grammar::ConstString(format!("{}{}\n", tags.before_block, block.open)),
        count.separated(tools.iter().map(|tool| invoke(tool, "", "")).collect()),
        Grammar::ConstString(count.end(block.close)),
    ]))
}

fn string_attribute_calls(
    markers: &CallMarkers<'_>,
    tags: &Tags,
    tools: &[&Tool],
    count: Count<'_>,
) -> Option<Grammar> {
    let block = markers.block.as_ref()?;
    let text = || Grammar::AnyText {
        excludes: vec![
            tags.parameter_close.to_string(),
            markers.call_close.to_string(),
            block.close.to_string(),
        ],
    };
    let parameter = |begin: String, content: Grammar| {
        Grammar::Tag(Tag::new(
            begin,
            content,
            format!("{}\n", tags.parameter_close),
        ))
    };
    let any = || {
        Grammar::Star(Box::new(parameter(
            tags.parameter_open.to_string(),
            Grammar::Sequence(vec![
                Grammar::Regex("[^\"]+".to_string()),
                Grammar::ConstString("\" string=\"".to_string()),
                any_value(text()),
            ]),
        )))
    };
    let ends = Ends {
        parameter_close: tags.parameter_close,
        call_exits: &markers.call_exits,
    };
    let invokes = tools
        .iter()
        .map(|tool| {
            let parameters = tool.function.parameters_schema();
            let arguments = if tool.function.strict == Some(true) {
                let held = |key: &str, property: &Value, definitions: Definitions<'_>| {
                    parameter(
                        format!("{}{key}\" string=\"", tags.parameter_open),
                        held_value(Root(parameters), property, definitions, || ends.text()),
                    )
                };
                schema::arguments(parameters, held, || {
                    match parameters.get("additionalProperties") {
                        Some(Value::Bool(false)) => Grammar::ConstString(String::new()),
                        _ => any(),
                    }
                })
            } else {
                any()
            };
            Tag::new(
                format!("{}{}\">\n", markers.call_open, tool.function.name),
                arguments,
                format!("{}\n", markers.call_close),
            )
        })
        .collect();
    Some(Grammar::Sequence(vec![
        Grammar::ConstString(format!("{}{}\n", tags.before_block, block.open)),
        count.separated(invokes),
        Grammar::ConstString(count.end(block.close)),
    ]))
}

fn typed(string: bool, value: Grammar) -> Grammar {
    Grammar::Sequence(vec![Grammar::ConstString(format!("{string}\">")), value])
}

fn any_value(text: Grammar) -> Grammar {
    Grammar::Or(vec![
        typed(true, text),
        typed(false, json(Value::Bool(true))),
    ])
}

fn json(schema: Value) -> Grammar {
    Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    }
}

/// A strict tool's value: a tag spelling per type or constant its schema allows, a string's as text
/// and any other's as JSON. JSON whose `$ref`s the engine would not find is held to its type alone.
fn held_value(
    root: Root<'_>,
    property: &Value,
    definitions: Definitions<'_>,
    text: impl Fn() -> Grammar,
) -> Grammar {
    let way = |option: ValueOption<'_>| {
        let value = match (option.kind, option.source) {
            (Kind::String, Source::Literal(Value::String(word))) => {
                Grammar::ConstString(word.clone())
            }
            (Kind::String, _) => text(),
            (_, Source::Literal(value)) => json(json!({"const": value})),
            (kind, Source::Schema(schema)) => {
                let schema = Value::Object(narrowed(schema, kind).into_owned());
                if definitions.pointers_resolve(&schema) {
                    let mut schema = definitions.attached_to(&schema);
                    drop_uncompiled_patterns(&mut schema);
                    json(schema)
                } else {
                    json(kind.any_schema())
                }
            }
            (kind, Source::Any) => json(kind.any_schema()),
        };
        typed(option.kind == Kind::String, value)
    };
    let mut ways: Vec<Grammar> = root.options(property).into_iter().map(way).collect();
    match ways.len() {
        0 => any_value(text()),
        1 => ways.swap_remove(0),
        _ => Grammar::Or(ways),
    }
}

/// What ends a value: its own closing tag, and the terminals the table has a row for out of the
/// arguments state, which the engine takes wherever they stand inside a call.
struct Ends<'a> {
    parameter_close: &'a str,
    call_exits: &'a [&'a str],
}

impl Ends<'_> {
    fn text(&self) -> Grammar {
        let mut excludes = vec![self.parameter_close.to_string()];
        excludes.extend(self.call_exits.iter().map(|exit| exit.to_string()));
        Grammar::AnyText { excludes }
    }
}

fn arguments(tags: &Tags, ends: &Ends<'_>, parameters: &Value) -> Grammar {
    calls::arguments(
        parameters,
        || ends.text(),
        |key, value| argument(tags, key, value),
        || any_argument(tags, ends),
    )
}

fn argument(tags: &Tags, key: Grammar, value: Grammar) -> Grammar {
    let frame = if tags.value_on_its_own_line { "\n" } else { "" };
    let line = if tags.tags_on_their_own_lines {
        "\n"
    } else {
        ""
    };
    Grammar::Sequence(vec![
        Grammar::ConstString(tags.parameter_open.to_string()),
        key,
        Grammar::ConstString(format!("\">{frame}")),
        value,
        Grammar::ConstString(format!("{frame}{}{line}", tags.parameter_close)),
    ])
}

fn any_argument(tags: &Tags, ends: &Ends<'_>) -> Grammar {
    let key = Grammar::AnyText {
        excludes: vec!["\"".to_string()],
    };
    argument(tags, key, ends.text())
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::Tool;
    use serde_json::{json as value, Value};

    use crate::{format::Format, formats, testing::tool};

    fn strict_tool(name: &str, parameters: Value) -> Tool {
        let mut tool = tool(name, parameters);
        tool.function.strict = Some(true);
        tool
    }

    fn invokes(format: &Format, tools: &[Tool]) -> Value {
        let grammar = format.grammar(tools, true, false).expect("a grammar");
        grammar.payload()["format"]["elements"][1]["tags"].take()
    }

    #[test]
    fn dsml_holds_only_a_strict_tool_to_its_schema() {
        let schema = value!({"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
        }, "required": ["city"], "additionalProperties": false});
        for (format, dsml, block) in [
            (formats::deepseek_v3_2(), "｜DSML｜", "function_calls"),
            (formats::deepseek_v4(), "｜DSML｜", "tool_calls"),
            (formats::deepseek_v4_1(), "｜DSML｜ ", "calls"),
        ] {
            let close = format!("</{dsml}parameter>");
            let parameter = |key: &str, string: &str, content: Value| {
                value!({
                    "type": "tag",
                    "begin": format!("<{dsml}parameter name=\"{key}\" string=\""),
                    "content": {"type": "sequence", "elements": [
                        {"type": "const_string", "value": format!("{string}\">")},
                        content,
                    ]},
                    "end": format!("{close}\n"),
                })
            };
            let text = value!({
                "type": "any_text",
                "excludes": [
                    close,
                    format!("</{dsml}invoke>"),
                    format!("<{dsml}invoke name=\""),
                    format!("</{dsml}{block}>"),
                ],
            });
            let days = value!({"type": "json_schema", "json_schema": {"type": "integer"}});
            let mut expected = invokes(
                &format,
                &[tool("a", schema.clone()), tool("b", schema.clone())],
            );
            expected[0]["content"] = value!({"type": "sequence", "elements": [
                parameter("city", "true", text),
                {"type": "optional", "content": parameter("days", "false", days)},
            ]});
            let tools = [strict_tool("a", schema.clone()), tool("b", schema.clone())];
            assert_eq!(invokes(&format, &tools), expected, "{}", format.name());
        }
    }

    #[test]
    fn a_strict_dsml_value_has_a_spelling_for_each_type_and_constant_its_schema_allows() {
        let text = "true\">any_text";
        let json = |schema: Value| format!("false\">{schema}");
        let (int, null) = (
            json(value!({"type": "integer"})),
            json(value!({"type": "null"})),
        );
        let any_object = json(value!({"type": "object", "additionalProperties": true}));
        let is = |value: Value| json(value!({"const": value}));
        let word = |word: &str| format!("true\">{word}");
        for (property, spellings) in [
            (value!({"type": "string"}), vec![text.to_string()]),
            (value!({"$ref": "#/properties/id"}), vec![int.clone()]),
            (value!({"$ref": "#"}), vec![any_object]),
            (
                value!({"type": "array", "items": {"type": "string", "pattern": r"^\p{L}+$"}}),
                vec![json(value!({"type": "array", "items": {"type": "string"}}))],
            ),
            (value!({"type": "string", "const": "c"}), vec![word("c")]),
            (
                value!({"type": "boolean", "enum": [true]}),
                vec![is(value!(true))],
            ),
            (
                value!({"enum": ["c", null]}),
                vec![word("c"), is(Value::Null)],
            ),
            (
                value!({"anyOf": [{"$ref": "#/$defs/Unit"}, {"type": "null"}]}),
                vec![word("c"), word("f"), null.clone()],
            ),
            (
                value!({"anyOf": [{"type": ["integer", "null"]}, {"enum": [1]}]}),
                vec![int, null, is(value!(1))],
            ),
        ] {
            let parameters = value!({
                "type": "object",
                "properties": {"id": {"type": "integer"}, "x": property},
                "$defs": {"Unit": {"enum": ["c", "f"]}},
            });
            let tags = invokes(&formats::deepseek_v4_1(), &[strict_tool("a", parameters)]);
            let value = &tags[0]["content"]["elements"][1]["content"]["content"];
            let ways = match value["type"].as_str() {
                Some("or") => value["elements"].as_array().cloned().unwrap_or_default(),
                _ => vec![value.clone()],
            };
            let written: Vec<String> = ways
                .iter()
                .map(|way| {
                    let (open, content) = (&way["elements"][0]["value"], &way["elements"][1]);
                    let content = match content["type"].as_str() {
                        Some("const_string") => content["value"].as_str().map(str::to_string),
                        Some("json_schema") => Some(content["json_schema"].to_string()),
                        kind => kind.map(str::to_string),
                    };
                    format!(
                        "{}{}",
                        open.as_str().unwrap_or_default(),
                        content.unwrap_or_default()
                    )
                })
                .collect();
            assert_eq!(written, spellings, "{property}");
        }
    }

    #[test]
    fn a_strict_dsml_tool_that_takes_nothing_is_called_with_nothing() {
        let closed = value!({"type": "object", "properties": {}, "additionalProperties": false});
        let tags = invokes(&formats::deepseek_v4_1(), &[strict_tool("ping", closed)]);
        assert_eq!(
            tags[0]["content"],
            value!({"type": "const_string", "value": ""})
        );
    }

    #[test]
    fn minimax_m2_writes_its_block_each_invoke_and_each_pair_on_its_own_line() {
        let tools = [
            tool(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer", "minimum": 1},
                }, "required": ["city"]}),
            ),
            tool("ping", value!({"type": "object"})),
        ];
        let payload = formats::minimax_m2()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let text = value!({
            "type": "any_text",
            "excludes": ["</parameter>", "</invoke>", "<invoke name=\"", "</minimax:tool_call>"],
        });
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        assert_eq!(
            payload,
            value!({"format": {"type": "sequence", "elements": [
                {"type": "const_string", "value": "\n<minimax:tool_call>\n"},
                {
                    "type": "tags_with_separator",
                    "tags": [
                        {
                            "type": "tag",
                            "begin": "<invoke name=\"get_weather\">\n",
                            "content": {"type": "sequence", "elements": [
                                {"type": "sequence", "elements": [
                                    {"type": "const_string", "value": "<parameter name=\""},
                                    {"type": "const_string", "value": "city"},
                                    {"type": "const_string", "value": "\">"},
                                    text,
                                    {"type": "const_string", "value": "</parameter>\n"},
                                ]},
                                {"type": "optional", "content": {"type": "sequence", "elements": [
                                    {"type": "const_string", "value": "<parameter name=\""},
                                    {"type": "const_string", "value": "days"},
                                    {"type": "const_string", "value": "\">"},
                                    days,
                                    {"type": "const_string", "value": "</parameter>\n"},
                                ]}},
                            ]},
                            "end": "</invoke>\n",
                        },
                        {
                            "type": "tag",
                            "begin": "<invoke name=\"ping\">\n",
                            "content": {"type": "star", "content": {
                                "type": "sequence",
                                "elements": [
                                    {"type": "const_string", "value": "<parameter name=\""},
                                    {"type": "any_text", "excludes": ["\""]},
                                    {"type": "const_string", "value": "\">"},
                                    text,
                                    {"type": "const_string", "value": "</parameter>\n"},
                                ],
                            }},
                            "end": "</invoke>\n",
                        },
                    ],
                    "separator": "",
                    "at_least_one": true,
                },
                {"type": "const_string", "value": "</minimax:tool_call>"},
            ]}})
        );
    }

    #[test]
    fn minicpm5_writes_each_call_as_a_tag_with_nothing_between_its_tags_and_a_newline_after_it() {
        let tools = [tool(
            "play",
            value!({"type": "object", "properties": {
                "artist": {"type": "string"},
                "n": {"type": "integer"},
            }, "required": ["artist"]}),
        )];
        let payload = formats::minicpm5()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        let text = value!({
            "type": "any_text",
            "excludes": ["</param>", "</function>"],
        });
        let newline =
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
        assert_eq!(
            payload,
            value!({"format": {
                "type": "plus",
                "content": {"type": "sequence", "elements": [{"type": "or", "elements": [{
                    "type": "tag",
                    "begin": "<function name=\"play\">",
                    "content": {"type": "sequence", "elements": [
                        {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "<param name=\""},
                            {"type": "const_string", "value": "artist"},
                            {"type": "const_string", "value": "\">"},
                            text,
                            {"type": "const_string", "value": "</param>"},
                        ]},
                        {"type": "optional", "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "<param name=\""},
                            {"type": "const_string", "value": "n"},
                            {"type": "const_string", "value": "\">"},
                            {"type": "json_schema", "json_schema": {"type": "integer"}},
                            {"type": "const_string", "value": "</param>"},
                        ]}},
                    ]},
                    "end": "</function>",
                }]}, newline, newline]},
            }})
        );
    }

    #[test]
    fn dots3_writes_a_block_around_each_call_and_frames_each_value_with_newlines() {
        let tools = [tool(
            "play",
            value!({"type": "object", "properties": {
                "artist": {"type": "string"},
            }, "required": ["artist"]}),
        )];
        let payload = formats::dots3()
            .grammar(&tools, false, false)
            .expect("a grammar")
            .payload();
        let text = value!({
            "type": "any_text",
            "excludes": ["</parameter>", "</invoke>", "</dots_function_call>"],
        });
        assert_eq!(
            payload,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<dots_function_call>"],
                "tags": [{
                    "type": "tag",
                    "begin": "<dots_function_call>\n<invoke name=\"play\">\n",
                    "content": {"type": "sequence", "elements": [
                        {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "<parameter name=\""},
                            {"type": "const_string", "value": "artist"},
                            {"type": "const_string", "value": "\">\n"},
                            text,
                            {"type": "const_string", "value": "\n</parameter>\n"},
                        ]},
                    ]},
                    "end": "</invoke>\n</dots_function_call>",
                }],
                "at_least_one": false,
            }})
        );
    }

    #[test]
    fn with_the_thought_open_the_block_follows_a_prefix_that_excludes_its_tags() {
        let payload = formats::minimax_m2()
            .grammar(&[tool("ping", value!({"type": "object"}))], true, true)
            .expect("a grammar")
            .payload();
        let parts = payload["format"]["elements"]
            .as_array()
            .expect("the prefix, the thought's close, then the block");
        let excludes = parts[0]["excludes"].as_array().expect("the excluded tags");
        for tag in [
            "<minimax:tool_call>",
            "</minimax:tool_call>",
            "<invoke name=\"",
            "</invoke>",
            "<parameter name=\"",
            "</parameter>",
        ] {
            assert!(
                excludes.contains(&value!(tag)),
                "{tag} is excluded from the prefix"
            );
        }
        // The call is owed: the thought's close leaves the text and follows it, once or not at
        // all, so nothing stands between a close the model writes and the block.
        assert_eq!(
            excludes.last(),
            Some(&value!("</think>")),
            "the thought's own close follows the prefix"
        );
        assert_eq!(
            parts[1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        assert_eq!(parts[2]["elements"][0]["value"], "\n<minimax:tool_call>\n");
    }
}
