//! Parameters named by an attribute, written from the table's own tags in the family's spelling
//! ([`Tags`]): MiniMax M2's, MiniCPM5's, dots3's and DSML's.

use std::{collections::HashSet, sync::Arc};

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    calls::{self, Ends},
    schema::{self, kind, string_const, Definitions},
    values::{Kind, Root, Source},
    Block, CallMarkers, Count, Grammar, Tag,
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
    in_thought: bool,
) -> Option<Grammar> {
    if tags.typing == Typing::StringAttribute {
        return string_attribute_calls(markers, tags, tools, count, in_thought);
    }
    let ends = Ends {
        close: tags.parameter_close,
        next_open: parameter_word(tags.parameter_open),
        call_exits: &markers.call_exits,
        cdata: tags.cdata,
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
    let invokes = tools.iter().map(|tool| invoke(tool, "", "")).collect();
    Some(block_of_invokes(tags, block, None, false, invokes, count))
}

/// An owed call's block is written at once; any other opens from free text, as does an invoke the
/// table reads outside a block (`bare`, its opener). Text that may be the thought's (`in_thought`)
/// cannot write that opener, thought text before the thought's close and a call after it.
fn block_of_invokes(
    tags: &Tags,
    block: &Block<'_>,
    bare: Option<&str>,
    in_thought: bool,
    invokes: Vec<Tag>,
    count: Count<'_>,
) -> Grammar {
    let open = format!("{}\n", block.open);
    if count.at_least_one {
        Grammar::Sequence(vec![
            Grammar::ConstString(format!("{}{open}", tags.before_block)),
            count.separated(invokes),
            Grammar::ConstString(count.end(block.close)),
        ])
    } else {
        let trigger = bare.filter(|_| !in_thought);
        let excluded = bare.filter(|_| in_thought);
        let mut outside = trigger.map_or_else(Vec::new, |_| invokes.clone());
        outside.push(Tag::new(open, count.separated(invokes), block.close));
        let triggers = [Some(block.open), trigger].into_iter().flatten();
        let mut grammar = count.triggered(triggers.map(str::to_string).collect(), outside);
        if let Grammar::TriggeredTags { excludes, .. } = &mut grammar {
            excludes.extend(excluded.map(str::to_string));
        }
        grammar
    }
}

fn string_attribute_calls(
    markers: &CallMarkers<'_>,
    tags: &Tags,
    tools: &[&Tool],
    count: Count<'_>,
    in_thought: bool,
) -> Option<Grammar> {
    let block = markers.block.as_ref()?;
    let text = || Grammar::AnyText {
        excludes: vec![
            tags.parameter_close.to_string(),
            parameter_word(tags.parameter_open).to_string(),
            markers.call_close.to_string(),
            markers.call_open.to_string(),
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
        close: tags.parameter_close,
        next_open: parameter_word(tags.parameter_open),
        call_exits: &markers.call_exits,
        cdata: tags.cdata,
    };
    let nothing = || Grammar::ConstString(String::new());
    let invokes = tools
        .iter()
        .map(|tool| {
            let parameters = tool.function.parameters_schema();
            let arguments = if tool.function.strict == Some(true) {
                let mut budget = calls::LITERAL_BYTES;
                let held = |key: &str, property: &Value, definitions: Definitions<'_>| {
                    let value =
                        held_value(Root(parameters), property, definitions, &ends, &mut budget);
                    value.map_or_else(nothing, |value| {
                        parameter(format!("{}{key}\" string=\"", tags.parameter_open), value)
                    })
                };
                schema::arguments(parameters, held, || {
                    match parameters.get("additionalProperties") {
                        Some(Value::Bool(false)) => nothing(),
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
    let bare = Some(markers.call_open);
    Some(block_of_invokes(
        tags, block, bare, in_thought, invokes, count,
    ))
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

/// A strict tool's value: a string as text, and any other type as JSON held to the property's schema,
/// or to its type alone where a `$ref` in it leads outside the definitions. `None` if none is allowed.
fn held_value(
    root: Root<'_>,
    property: &Value,
    definitions: Definitions<'_>,
    ends: &Ends<'_>,
    budget: &mut usize,
) -> Option<Grammar> {
    if let Some(literal) =
        string_const(property, definitions).and_then(|value| ends.literal(value, budget))
    {
        return Some(typed(true, Grammar::ConstString(literal)));
    }
    let declared = kind(property, definitions);
    let resolves = definitions.pointers_resolve(property);
    let whole = || json(definitions.attached_to(property));
    let (options, loose) = root.options_loosely(property);
    if let (Some(kind), Some(_)) = (declared, loose) {
        let string = kind == "string";
        let value = typed(string, if string { ends.text() } else { whole() });
        let nullable = property.get("nullable") == Some(&Value::Bool(true));
        let null = nullable.then(|| typed(false, json(Kind::Null.any_schema())));
        return one_of([Some(value), null].into_iter().flatten().collect());
    }
    let mut strings = Vec::new();
    let mut values = Vec::new();
    let mut held = HashSet::new();
    for option in options {
        match (option.kind, option.source) {
            (Kind::String, _) if declared.is_some_and(|kind| kind != "string") => {}
            (Kind::String, Source::Literal(Value::String(word))) => {
                match ends.literal(word, budget) {
                    Some(literal) => strings.push(Grammar::ConstString(literal)),
                    None => strings.push(ends.text()),
                }
            }
            (Kind::String, _) => strings.push(ends.text()),
            (kind, source) => {
                let alone = !resolves || kind == Kind::Null || matches!(source, Source::Any);
                let alone = alone.then_some(kind);
                if held.insert(alone) {
                    values.push(alone.map_or_else(whole, |kind| json(kind.any_schema())));
                }
            }
        }
    }
    let written = |string, ways| Some(typed(string, one_of(ways)?));
    let ways = [written(true, strings), written(false, values)];
    one_of(ways.into_iter().flatten().collect())
}

fn one_of(mut ways: Vec<Grammar>) -> Option<Grammar> {
    if ways.len() > 1 {
        Some(Grammar::Or(ways))
    } else {
        ways.pop()
    }
}

/// The opener's word before its `name` attribute, or the DSML sentinel `<｜DSML｜` itself so the
/// mask stops before the sentinel enters the value and holds out both DSML spellings.
fn parameter_word(open: &str) -> &str {
    let word = open.trim_end_matches(" name=\"");
    word.rfind('｜')
        .map_or(word, |at| &word[..at + '｜'.len_utf8()])
}

fn arguments(tags: &Tags, ends: &Ends<'_>, parameters: &Value) -> Grammar {
    calls::arguments(
        parameters,
        ends,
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

/// The reader takes a tag of the syntax in a name as cutting it short, and the engine a call exit
/// as ending the call; trimming a trailing quote keeps the closing `">` from completing one.
fn any_argument(tags: &Tags, ends: &Ends<'_>) -> Grammar {
    let key = ends.until_before('"', &["\"", tags.parameter_open, tags.parameter_close]);
    argument(tags, key, ends.text())
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::Tool;
    use serde_json::{json as value, Value};

    use crate::{
        format::Format,
        formats,
        grammar::{
            Grammar,
            GrammarStart::{AfterReasoning, Either, Unknown},
            Options,
        },
        testing::tool,
    };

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
    fn a_block_or_a_bare_invoke_opens_from_free_text_where_no_call_is_owed() {
        let tools = [tool("ping", value!({"type": "object"}))];
        for (format, bare) in [
            (formats::minimax_m2(), None),
            (formats::steptml(), None),
            (formats::deepseek_v3_2(), Some("<｜DSML｜invoke name=\"")),
            (formats::deepseek_v4(), Some("<｜DSML｜invoke name=\"")),
            (formats::deepseek_v4_1(), Some("<｜DSML｜ invoke name=\"")),
        ] {
            for one_call in [false, true] {
                let payload = |at_least_one, reasoning_open, start| {
                    let options = Options {
                        at_least_one,
                        reasoning_open,
                        one_call,
                        start,
                        ..Options::default()
                    };
                    let grammar = format.grammar_for(&tools, options).expect("a grammar");
                    grammar.payload()["format"].take()
                };
                let owed = &payload(true, false, Unknown)["elements"];
                let begin = owed[0]["value"].as_str().expect("the opener").trim_start();
                let block = value!({"type": "tag", "begin": begin, "content": owed[1], "end": owed[2]["value"]});
                let mut triggers = vec![begin.trim_end()];
                let mut tags = Vec::new();
                if let Some(bare) = bare {
                    triggers.push(bare);
                    tags.push(owed[1]["tags"][0].clone());
                }
                tags.push(block.clone());
                let mut expected = value!({
                    "type": "triggered_tags",
                    "triggers": triggers,
                    "tags": tags,
                    "at_least_one": false,
                });
                if one_call {
                    expected["stop_after_first"] = Value::Bool(true);
                }
                for answer in [
                    payload(false, false, Unknown),
                    payload(false, true, AfterReasoning),
                ] {
                    assert_eq!(answer, expected, "{}", format.name());
                }
                if let Some(bare) = bare {
                    expected["triggers"] = value!([begin.trim_end()]);
                    expected["tags"] = value!([block]);
                    expected["excludes"] = value!([bare]);
                }
                for start in [Unknown, Either] {
                    assert_eq!(payload(false, true, start), expected, "{}", format.name());
                }
            }
        }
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
                    "<｜DSML｜",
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
    fn a_strict_dsml_value_is_text_for_a_string_and_json_held_to_its_schema_for_the_rest() {
        let typed = |string: bool, value: Value| {
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": format!("{string}\">")},
                value,
            ]})
        };
        let word = |word: &str| value!({"type": "const_string", "value": word});
        let json = |schema: Value| {
            typed(
                false,
                value!({"type": "json_schema", "json_schema": schema}),
            )
        };
        let or = |ways: &[Value]| value!({"type": "or", "elements": ways});
        let unit = value!({"enum": ["c", "f"]});
        let nullable = value!({"anyOf": [{"$ref": "#/$defs/Unit"}, {"type": "null"}]});
        let units = value!({"type": "array", "items": {"$ref": "#/$defs/Unit"}});
        let mut with_unit = units.clone();
        with_unit["$defs"] = value!({"Unit": unit});
        let either =
            value!({"type": "object", "oneOf": [{"required": ["a"]}, {"required": ["b"]}]});
        let mixed = value!({"enum": ["c", 1]});
        let boolean = value!({"type": "boolean", "enum": [true]});
        let integer =
            value!({"type": "integer", "anyOf": [{"type": "integer"}, {"type": "string"}]});
        let date = value!({"type": "string", "nullable": true,
            "anyOf": [{"format": "date"}, {"format": "date-time"}]});
        let text = value!({"type": "any_text", "excludes": [
            "</｜DSML｜ parameter>",
            "<｜DSML｜",
            "</｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"",
            "</｜DSML｜ calls>",
        ]});
        for (property, expected) in [
            (
                value!({"type": "string", "const": "c"}),
                typed(true, word("c")),
            ),
            (
                nullable,
                or(&[
                    typed(true, or(&[word("c"), word("f")])),
                    json(value!({"type": "null"})),
                ]),
            ),
            (units, json(with_unit)),
            (mixed.clone(), or(&[typed(true, word("c")), json(mixed)])),
            (boolean.clone(), json(boolean)),
            (integer.clone(), json(integer)),
            (
                date,
                or(&[typed(true, text), json(value!({"type": "null"}))]),
            ),
            (either.clone(), json(either)),
            (
                value!({"$ref": "#/properties/id"}),
                json(value!({"type": "integer"})),
            ),
            (
                value!({"$ref": "#"}),
                json(value!({"type": "object", "additionalProperties": true})),
            ),
        ] {
            let parameters = value!({
                "type": "object",
                "properties": {"id": {"type": "integer"}, "x": property, "never": false},
                "$defs": {"Unit": unit},
            });
            let tags = invokes(&formats::deepseek_v4_1(), &[strict_tool("a", parameters)]);
            let written = &tags[0]["content"]["elements"];
            assert_eq!(written[1]["content"]["content"], expected, "{property}");
            assert_eq!(written[2]["content"], word(""));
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
            "excludes": [
                "</parameter>",
                "<parameter",
                "</invoke>",
                "<invoke name=\"",
                "</minimax:tool_call>",
            ],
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
                                    {"type": "any_text", "excludes": [
                                        "\"",
                                        "<parameter name=",
                                        "</parameter>",
                                        "</invoke>",
                                        "<invoke name=",
                                        "</minimax:tool_call>",
                                    ]},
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
            "excludes": ["</param>", "<param", "</function>"],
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
            "excludes": ["</parameter>", "<parameter", "</invoke>", "</dots_function_call>"],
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

    fn free_argument_excludes(grammar: &Grammar) -> (&[String], &[String]) {
        fn find(grammar: &Grammar) -> Option<(&[String], &[String])> {
            match grammar {
                Grammar::Star(inner) => match inner.as_ref() {
                    Grammar::Sequence(elements) => match elements.as_slice() {
                        [_, Grammar::AnyText { excludes: key }, _, Grammar::AnyText { excludes: value }, _] => {
                            Some((key, value))
                        }
                        _ => None,
                    },
                    _ => None,
                },
                Grammar::Sequence(elements) | Grammar::Or(elements) => {
                    elements.iter().find_map(find)
                }
                Grammar::Optional(inner) | Grammar::Plus(inner) => find(inner),
                Grammar::Tag(tag) => find(&tag.content),
                Grammar::TriggeredTags { tags, .. } | Grammar::TagsWithSeparator { tags, .. } => {
                    tags.iter().find_map(|tag| find(&tag.content))
                }
                Grammar::ConstString(_)
                | Grammar::AnyText { .. }
                | Grammar::Regex(_)
                | Grammar::JsonSchema { .. }
                | Grammar::Ebnf(_)
                | Grammar::Token(_) => None,
            }
        }
        find(grammar).expect("a free argument's key and value texts")
    }

    #[test]
    fn a_free_parameters_name_excludes_every_tag_its_closing_quote_would_complete() {
        let tools = [tool("ping", value!({"type": "object"}))];
        for (format, key_excludes, value_excludes) in [
            (
                formats::minimax_m2(),
                &[
                    "\"",
                    "<parameter name=",
                    "</parameter>",
                    "</invoke>",
                    "<invoke name=",
                    "</minimax:tool_call>",
                ][..],
                &[
                    "</parameter>",
                    "<parameter",
                    "</invoke>",
                    "<invoke name=\"",
                    "</minimax:tool_call>",
                ][..],
            ),
            (
                formats::steptml(),
                &[
                    "\"",
                    "<steptml:parameter name=",
                    "</steptml:parameter>",
                    "</steptml:invoke><｜tool_call_end｜>",
                    "<｜tool_call_begin｜>\nfunction<｜tool_sep｜><steptml:invoke name=",
                    "<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=",
                    "<｜tool_calls_end｜>",
                ][..],
                &[
                    "</steptml:parameter>",
                    "<steptml:parameter",
                    "</steptml:invoke><｜tool_call_end｜>",
                    "<｜tool_call_begin｜>\nfunction<｜tool_sep｜><steptml:invoke name=\"",
                    "<｜tool_call_begin｜>function<｜tool_sep｜><steptml:invoke name=\"",
                    "<｜tool_calls_end｜>",
                ][..],
            ),
            (
                formats::dots3(),
                &[
                    "\"",
                    "<parameter name=",
                    "</parameter>",
                    "</invoke>",
                    "</dots_function_call>",
                ][..],
                &[
                    "</parameter>",
                    "<parameter",
                    "</invoke>",
                    "</dots_function_call>",
                ][..],
            ),
            (
                formats::minicpm5(),
                &["\"", "<param name=", "</param>", "</function>"][..],
                &["</param>", "<param", "</function>"][..],
            ),
        ] {
            let grammar = format.grammar(&tools, true, false).expect("a grammar");
            let (key, value) = free_argument_excludes(&grammar);
            assert_eq!(key, key_excludes, "{}", format.name());
            assert_eq!(value, value_excludes, "{}", format.name());
        }
    }

    #[test]
    fn a_string_const_holding_the_opening_word_is_written_as_a_literal() {
        let tools = [strict_tool(
            "check",
            value!({
                "type": "object",
                "properties": {
                    "expr": {"type": "string", "const": "i<parameter_count"},
                    "unsafe_close": {"type": "string", "const": "a</parameter>b"},
                    "unsafe_exit": {"type": "string", "const": "a</invoke>b"},
                    "wrong_type": {"type": "integer", "const": "bad"},
                },
                "required": ["expr", "unsafe_close", "unsafe_exit", "wrong_type"],
                "additionalProperties": false,
            }),
        )];
        let tags = invokes(&formats::minimax_m2(), &tools);
        let params = tags[0]["content"]["elements"]
            .as_array()
            .expect("four parameters");
        assert_eq!(
            params[0]["elements"][3],
            value!({"type": "const_string", "value": "i<parameter_count"})
        );
        assert_eq!(params[1]["elements"][3]["type"], "any_text");
        assert_eq!(params[2]["elements"][3]["type"], "any_text");
        assert_eq!(params[3]["elements"][3]["type"], "json_schema");
    }

    fn read_single_call(format: &Format, tools: &[Tool], output: &str) -> Value {
        use crate::{Declared, Engine, EngineFinish, Event, Events, Input, Parser};

        let mut engine = Engine::new(format.clone(), Declared::of(tools));
        let mut events = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: format.turn_opener().unwrap_or(""),
                },
                &mut events,
            )
            .expect("prompt");
        engine
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: output,
                    spans: &[],
                },
                &mut events,
            )
            .expect("delta");
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut events,
            )
            .expect("end");
        let mut args = String::new();
        let mut malformed = Vec::new();
        for event in &events {
            match event {
                Event::ToolCallArguments { json, .. } => args.push_str(json),
                Event::Malformed { why, text } => malformed.push(format!("{why:?}:{}", text.text)),
                _ => {}
            }
        }
        assert!(malformed.is_empty(), "{}: {malformed:?}", format.name());
        serde_json::from_str(&args).expect("JSON arguments")
    }

    #[test]
    fn minicpm5_string_consts_that_look_like_cdata_round_trip_through_the_reader() {
        let format = formats::minicpm5();
        for (constant, expected_literal) in [
            ("<", "<![CDATA[<]]>"),
            ("<![", concat!("<![CDATA[<![", "]]>")),
            ("<![CDATA", "<![CDATA[<![CDATA]]>"),
            ("<![CDATA[", "<![CDATA[<![CDATA[]]>"),
            ("<![CDATA[x", "<![CDATA[<![CDATA[x]]>"),
            ("<![CDATA[x]", "<![CDATA[<![CDATA[x]]]>"),
            ("i<param_count", "i<param_count"),
            ("<param name=\"x\"/>", "<param name=\"x\"/>"),
            ("", ""),
        ] {
            let tools = [strict_tool(
                "check",
                value!({
                    "type": "object",
                    "properties": {"s": {"type": "string", "const": constant}},
                    "required": ["s"],
                    "additionalProperties": false,
                }),
            )];
            let payload = format
                .grammar(&tools, true, false)
                .expect("a grammar")
                .payload();
            let param = &payload["format"]["content"]["elements"][0]["elements"][0]["content"]
                ["elements"][0]["elements"];
            assert_eq!(
                param[3],
                value!({"type": "const_string", "value": expected_literal}),
                "const {constant:?}"
            );
            let written = format!(
                "<function name=\"check\"><param name=\"s\">{expected_literal}</param></function>"
            );
            assert_eq!(
                read_single_call(&format, &tools, &written),
                value!({"s": constant}),
                "round trip for {constant:?}"
            );
        }
        let unwrappable = [strict_tool(
            "check",
            value!({
                "type": "object",
                "properties": {"s": {"type": "string", "const": "<![CDATA[x]]>"}},
                "required": ["s"],
                "additionalProperties": false,
            }),
        )];
        let payload = format
            .grammar(&unwrappable, true, false)
            .expect("a grammar")
            .payload();
        let param = &payload["format"]["content"]["elements"][0]["elements"][0]["content"]
            ["elements"][0]["elements"];
        assert_eq!(param[3]["type"], "any_text");
    }

    #[test]
    fn dsml_writes_a_sibling_string_const_beside_a_ref_as_a_literal() {
        for (format, open_block, open_invoke, open_param, close_param, close_invoke, close_block) in [
            (
                formats::deepseek_v4_1(),
                "\n\n<｜DSML｜ calls>\n",
                "<｜DSML｜ invoke name=\"check\">\n",
                "<｜DSML｜ parameter name=\"note\" string=\"true\">",
                "</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>\n",
                "</｜DSML｜ calls>",
            ),
            (
                formats::deepseek_v4(),
                "\n\n<｜DSML｜tool_calls>\n",
                "<｜DSML｜invoke name=\"check\">\n",
                "<｜DSML｜parameter name=\"note\" string=\"true\">",
                "</｜DSML｜parameter>\n",
                "</｜DSML｜invoke>\n",
                "</｜DSML｜tool_calls>",
            ),
        ] {
            let tools = [strict_tool(
                "check",
                value!({
                    "type": "object",
                    "$defs": {
                        "S": {"type": "string"},
                        "N": {"type": "integer"},
                    },
                    "properties": {
                        "note": {"$ref": "#/$defs/S", "const": "<｜DSML｜note>"},
                        "unsafe_close": {"$ref": "#/$defs/S", "const": format!("a{close_param}b")},
                        "wrong_type": {"$ref": "#/$defs/N", "const": "<｜DSML｜note>"},
                    },
                    "required": ["note"],
                    "additionalProperties": false,
                }),
            )];
            let tags = invokes(&format, &tools);
            let params = tags[0]["content"]["elements"]
                .as_array()
                .expect("three parameters");
            assert_eq!(
                params[0]["content"]["elements"][1],
                value!({"type": "const_string", "value": "<｜DSML｜note>"}),
                "{}",
                format.name()
            );
            assert_eq!(
                params[1]["content"]["content"]["elements"][1]["type"],
                "any_text",
                "{}",
                format.name()
            );
            assert_eq!(
                params[2]["content"]["content"]["elements"][1]["type"],
                "json_schema",
                "{}",
                format.name()
            );
            let written = format!(
                "{open_block}{open_invoke}{open_param}<｜DSML｜note>{close_param}{close_invoke}{close_block}"
            );
            assert_eq!(
                read_single_call(&format, &tools, &written),
                value!({"note": "<｜DSML｜note>"}),
                "{}",
                format.name()
            );
        }
    }

    #[test]
    fn a_string_const_reused_through_references_stops_at_the_byte_budget() {
        let big = "a".repeat(64 * 1024);
        let properties: serde_json::Map<String, Value> = (0..1024)
            .map(|i| (format!("p{i:04}"), value!({"$ref": "#/$defs/Big"})))
            .collect();
        let schema = value!({
            "type": "object",
            "$defs": {"Big": {"type": "string", "const": big}},
            "properties": properties,
            "additionalProperties": false,
        });
        for (format, is_dsml) in [
            (formats::minimax_m2(), false),
            (formats::deepseek_v4_1(), true),
        ] {
            let tools = [strict_tool("wide", schema.clone())];
            let grammar = format.grammar(&tools, true, false).expect("a grammar");
            let payload_text = grammar.payload_text();
            assert!(
                payload_text.len() < 1024 * 1024,
                "{}: {} bytes",
                format.name(),
                payload_text.len()
            );
            let tags = invokes(&format, &tools);
            let elements = tags[0]["content"]["elements"]
                .as_array()
                .expect("1024 optional properties");
            let value_node = |idx: usize| -> &Value {
                if is_dsml {
                    &elements[idx]["content"]["content"]["elements"][1]
                } else {
                    &elements[idx]["content"]["elements"][3]
                }
            };
            for idx in 0..4 {
                assert_eq!(
                    value_node(idx)["type"],
                    "const_string",
                    "{}[{idx}]",
                    format.name()
                );
            }
            assert_eq!(value_node(4)["type"], "any_text", "{}[4]", format.name());
            assert_eq!(
                value_node(1023)["type"],
                "any_text",
                "{}[1023]",
                format.name()
            );
        }
        // Keyed path shares the same literal budget.
        let mut glm_tool = tool("wide", schema);
        glm_tool.function.strict = Some(true);
        let glm_grammar = formats::glm4()
            .grammar(&[glm_tool], true, false)
            .expect("a grammar");
        assert!(
            glm_grammar.payload_text().len() < 1024 * 1024,
            "glm4: {} bytes",
            glm_grammar.payload_text().len()
        );
    }
}
