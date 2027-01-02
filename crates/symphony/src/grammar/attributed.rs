//! Parameters named by an attribute, written from the table's own tags in the family's spelling
//! ([`Tags`]): MiniMax M2's, MiniCPM5's, dots3's and DSML's.

use std::{collections::HashSet, sync::Arc};

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    calls::{self, Ends},
    schema::{self, kind, Definitions, WordHolders},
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
    };
    let nothing = || Grammar::ConstString(String::new());
    let invokes = tools
        .iter()
        .map(|tool| {
            let parameters = tool.function.parameters_schema();
            let arguments = if tool.function.strict == Some(true) {
                let holders = WordHolders::of(parameters, ends.next_open);
                let held = |key: &str, property: &Value, definitions: Definitions<'_>| {
                    let text = ends.value_text(property, &holders);
                    let value =
                        held_value(Root(parameters), property, definitions, || text.clone());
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
                allow_blank_line(arguments),
                format!("{}\n", markers.call_close),
            )
        })
        .collect();
    let bare = Some(markers.call_open);
    Some(block_of_invokes(
        tags, block, bare, in_thought, invokes, count,
    ))
}

/// DSML encoders write a blank line inside an empty invoke (`">\n\n</...invoke>`), which the
/// checkpoints' tokenizers merge into a single `">\n\n` token. A sequence, not an `or` beside the
/// arguments: xgrammar 0.1.33 refuses an `or` that mixes limited and unlimited arms.
fn allow_blank_line(arguments: Grammar) -> Grammar {
    let newline = || Grammar::Optional(Box::new(Grammar::ConstString("\n".to_string())));
    match arguments {
        Grammar::ConstString(ref text) if text.is_empty() => newline(),
        arguments if may_be_empty(&arguments) => Grammar::Sequence(vec![newline(), arguments]),
        arguments => arguments,
    }
}

fn may_be_empty(grammar: &Grammar) -> bool {
    match grammar {
        Grammar::ConstString(text) => text.is_empty(),
        Grammar::Optional(_) | Grammar::Star(_) => true,
        Grammar::Sequence(elements) => elements.iter().all(may_be_empty),
        _ => false,
    }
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
    text: impl Fn() -> Grammar,
) -> Option<Grammar> {
    let declared = kind(property, definitions);
    let resolves = definitions.pointers_resolve(property);
    let whole = || json(definitions.attached_to(property));
    let (options, loose) = root.options_loosely(property);
    if let (Some(kind), Some(_)) = (declared, loose) {
        let string = kind == "string";
        let value = typed(string, if string { text() } else { whole() });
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
                strings.push(Grammar::ConstString(word.clone()));
            }
            (Kind::String, _) => strings.push(text()),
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
            let written = &tags[0]["content"]["elements"][1]["elements"];
            assert_eq!(written[1]["content"]["content"], expected, "{property}");
            assert_eq!(written[2]["content"], word(""));
        }
    }

    #[test]
    fn a_strict_dsml_tool_that_takes_nothing_is_called_with_nothing() {
        let format = formats::deepseek_v4_1();
        let newline =
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
        for schema in [
            value!({"type": "object", "properties": {}, "additionalProperties": false}),
            value!({"type": "object", "additionalProperties": false, "nullable": true}),
            value!({
                "$ref": "#/$defs/E",
                "$defs": {"E": {"type": "object", "properties": {}, "additionalProperties": false}},
            }),
            value!({
                "type": "object",
                "patternProperties": {"^cost\\$": {"type": "integer"}, "^a.*$": {"type": "string"}},
                "additionalProperties": false,
            }),
        ] {
            let tags = invokes(&format, &[strict_tool("ping", schema)]);
            assert_eq!(tags[0]["content"], newline);
        }
        let open = invokes(
            &format,
            &[tool(
                "ping",
                value!({"type": "object", "additionalProperties": false}),
            )],
        );
        assert_eq!(open[0]["content"]["type"], "sequence");
        assert_eq!(open[0]["content"]["elements"][0], newline);
        assert_eq!(open[0]["content"]["elements"][1]["type"], "star");
    }

    #[test]
    fn dsml_invokes_that_may_be_empty_allow_a_blank_line_and_required_ones_do_not() {
        let closed = value!({"type": "object", "properties": {}, "additionalProperties": false});
        let all_opt = value!({"type": "object", "properties": {"a": {"type": "string"}}});
        let required = value!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        });
        let impossible = value!({
            "type": "object",
            "properties": {"a": {"type": "string", "enum": []}},
            "required": ["a"],
            "additionalProperties": false,
        });
        for format in [
            formats::deepseek_v3_2(),
            formats::deepseek_v4(),
            formats::deepseek_v4_1(),
        ] {
            let name = format.name();
            let tags = invokes(
                &format,
                &[
                    strict_tool("ping", closed.clone()),
                    strict_tool("opt", all_opt.clone()),
                    strict_tool("req", required.clone()),
                    tool("free", all_opt.clone()),
                    strict_tool("imp", impossible.clone()),
                ],
            );
            let newline =
                value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
            assert_eq!(tags[0]["content"], newline, "{name}");
            assert_eq!(tags[1]["content"]["type"], "sequence", "{name}");
            assert_eq!(tags[1]["content"]["elements"][0], newline, "{name}");
            assert_eq!(
                tags[1]["content"]["elements"][1]["type"], "sequence",
                "{name}"
            );
            assert_eq!(tags[2]["content"]["type"], "sequence", "{name}");
            assert_ne!(tags[2]["content"]["elements"][0], newline, "{name}");
            assert_eq!(tags[3]["content"]["type"], "sequence", "{name}");
            assert_eq!(tags[3]["content"]["elements"][0], newline, "{name}");
            assert_eq!(tags[3]["content"]["elements"][1]["type"], "star", "{name}");
            assert_eq!(tags[4]["content"]["type"], "sequence", "{name}");
            assert_eq!(tags[4]["content"]["elements"][0], newline, "{name}");
            assert_eq!(
                tags[4]["content"]["elements"][1],
                value!({"type": "sequence", "elements": [{"type": "const_string", "value": ""}]}),
                "{name}"
            );
        }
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
            value!({"format": {"type": "sequence", "elements": [{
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
            }, {"type": "optional", "content": {
                "type": "any_text",
                "excludes": ["<function name=\""],
            }}]}})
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
    fn attributed_properties_naming_the_word_omit_it_while_siblings_still_exclude_it() {
        let mut defs = serde_json::Map::new();
        defs.insert("Any".to_string(), value!({}));
        defs.insert("Plain".to_string(), value!({"type": "string"}));
        defs.insert(
            "Big".to_string(),
            value!({"type": "string", "const": format!("<parameter{}", "a".repeat(64 * 1024))}),
        );
        defs.insert(
            "Hop0".to_string(),
            value!({"type": "string", "const": "i<parameter_count"}),
        );
        for i in 1..=17 {
            defs.insert(
                format!("Hop{i}"),
                value!({"$ref": format!("#/$defs/Hop{}", i - 1)}),
            );
        }
        let mut props = serde_json::Map::new();
        props.insert("city".to_string(), value!({"type": "string"}));
        props.insert(
            "forbid_runon".to_string(),
            value!({"type": "string", "not": {"const": "London<parameter name=\"days\">3"}}),
        );
        props.insert(
            "expr".to_string(),
            value!({"type": "string", "const": "i<parameter_count"}),
        );
        props.insert(
            "double_not".to_string(),
            value!({"type": "string", "not": {"not": {"const": "i<parameter_count"}}}),
        );
        props.insert(
            "any_const".to_string(),
            value!({"$ref": "#/$defs/Any", "const": "[\"<parameter\"]"}),
        );
        props.insert(
            "nullable_ref".to_string(),
            value!({"$ref": "#/$defs/Plain", "const": "i<parameter_count", "nullable": true}),
        );
        props.insert("deep_ref".to_string(), value!({"$ref": "#/$defs/Hop17"}));
        for i in 0..1024 {
            props.insert(format!("r{i}"), value!({"$ref": "#/$defs/Big"}));
        }
        let check = strict_tool(
            "check",
            value!({
                "type": "object",
                "$defs": defs,
                "properties": props,
                "required": [
                    "city",
                    "forbid_runon",
                    "expr",
                    "double_not",
                    "any_const",
                    "nullable_ref",
                    "deep_ref",
                ],
                "additionalProperties": false,
            }),
        );
        let payload = formats::minimax_m2()
            .grammar(&[check], true, false)
            .expect("a grammar")
            .payload();
        let serialized = serde_json::to_string(&payload).expect("json");
        assert!(
            serialized.len() < 1024 * 1024,
            "1,024 refs to a 64 KiB const stay under 1 MiB, got {} bytes",
            serialized.len()
        );
        let elements = payload["format"]["elements"][1]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("properties");
        let excludes_of = |i: usize| -> Vec<&str> {
            let pair = if elements[i]["type"] == "optional" {
                &elements[i]["content"]["elements"]
            } else {
                &elements[i]["elements"]
            };
            pair[3]["excludes"]
                .as_array()
                .expect("any_text excludes")
                .iter()
                .filter_map(Value::as_str)
                .collect()
        };
        assert!(
            excludes_of(0).contains(&"<parameter"),
            "plain sibling excludes"
        );
        assert!(
            excludes_of(1).contains(&"<parameter"),
            "single not keeps <parameter excluded"
        );
        for (idx, name) in [
            (2, "expr"),
            (3, "double_not"),
            (4, "any_const"),
            (5, "nullable_ref"),
            (6, "deep_ref"),
            (7, "r0"),
        ] {
            let ex = excludes_of(idx);
            assert!(!ex.contains(&"<parameter"), "{name} omits <parameter");
            assert!(ex.contains(&"</parameter>"), "{name} still excludes close");
        }
    }

    #[test]
    fn dsml_properties_naming_the_sentinel_omit_it_without_affecting_siblings() {
        let schema = value!({
            "type": "object",
            "$defs": {
                "S": {"type": "string"},
                "AllOf": {"type": "string", "allOf": [{"minLength": 1}, {"maxLength": 32}]},
            },
            "properties": {
                "city": {"type": "string"},
                "ref_const": {"$ref": "#/$defs/S", "const": "<｜DSML｜note>"},
                "allof_const": {"$ref": "#/$defs/AllOf", "const": "<｜DSML｜note>"},
                "allof_mixed": {"$ref": "#/$defs/AllOf", "enum": ["<｜DSML｜note>", 42]},
                "copy": {"$ref": "#/properties/ref_const"},
            },
            "required": ["city", "ref_const", "allof_const", "allof_mixed", "copy"],
            "additionalProperties": false,
        });
        for format in [
            formats::deepseek_v3_2(),
            formats::deepseek_v4(),
            formats::deepseek_v4_1(),
        ] {
            let tags = invokes(&format, &[strict_tool("check", schema.clone())]);
            let elements = tags[0]["content"]["elements"]
                .as_array()
                .expect("five params");
            let excludes_of = |i: usize| -> Vec<&str> {
                elements[i]["content"]["elements"][1]["excludes"]
                    .as_array()
                    .expect("any_text excludes")
                    .iter()
                    .filter_map(Value::as_str)
                    .collect()
            };
            assert!(
                excludes_of(0).contains(&"<｜DSML｜"),
                "{} city",
                format.name()
            );
            for (idx, name) in [
                (1, "ref_const"),
                (2, "allof_const"),
                (3, "allof_mixed"),
                (4, "copy"),
            ] {
                let ex = excludes_of(idx);
                assert!(!ex.contains(&"<｜DSML｜"), "{} {name}", format.name());
                assert!(
                    ex.iter().any(|w| w.contains("parameter>")),
                    "{} {name} close",
                    format.name()
                );
            }
        }
    }

    #[test]
    fn wide_plain_unions_and_deep_chains_stay_linear_and_keep_exclusions() {
        let branches: Vec<Value> = (0..4_096).map(|_| value!({"type": "string"})).collect();
        let wide_schema = value!({
            "type": "object",
            "properties": {"p": {"anyOf": branches}},
            "required": ["p"],
            "additionalProperties": false,
        });

        super::schema::WORD_VISITS.with(|v| v.set(0));
        let mm_payload = formats::minimax_m2()
            .grammar(&[strict_tool("wide", wide_schema.clone())], true, false)
            .expect("minimax grammar")
            .payload();
        let mm_visits = super::schema::WORD_VISITS.with(|v| v.get());
        assert!(mm_visits <= 4_200, "minimax wide union visits: {mm_visits}");
        let mm_excludes: Vec<&str> = mm_payload["format"]["elements"][1]["tags"][0]["content"]
            ["elements"][0]["elements"][3]["excludes"]
            .as_array()
            .expect("any_text excludes")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            mm_excludes.contains(&"<parameter"),
            "4,096 plain branches on minimax_m2 must still exclude <parameter"
        );

        super::schema::WORD_VISITS.with(|v| v.set(0));
        let dsml_tags = invokes(
            &formats::deepseek_v4_1(),
            &[strict_tool("wide", wide_schema)],
        );
        let dsml_visits = super::schema::WORD_VISITS.with(|v| v.get());
        assert!(
            dsml_visits <= 4_200,
            "strict DSML 4,096-branch union must stay linear: {dsml_visits}"
        );
        let dsml_excludes: Vec<&str> = dsml_tags[0]["content"]["elements"][0]["content"]
            ["elements"][1]["elements"][0]["excludes"]
            .as_array()
            .expect("any_text excludes")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            dsml_excludes.contains(&"<｜DSML｜"),
            "4,096 plain branches on strict DSML must still exclude <｜DSML｜"
        );

        let mut chain_defs = serde_json::Map::new();
        for i in 0..=4_097 {
            let next = if i == 4_097 {
                value!({"type": "string"})
            } else {
                value!({"$ref": format!("#/$defs/N{}", i + 1)})
            };
            chain_defs.insert(format!("N{i}"), next);
        }
        let mut chain_props = serde_json::Map::new();
        for i in 0..2_000 {
            chain_props.insert(format!("p{i}"), value!({"$ref": "#/$defs/N0"}));
        }
        let chain_tool = strict_tool(
            "chain",
            value!({"type": "object", "$defs": chain_defs, "properties": chain_props}),
        );
        super::schema::WORD_VISITS.with(|v| v.set(0));
        let chain_payload = formats::minimax_m2()
            .grammar(&[chain_tool], true, false)
            .expect("chain grammar")
            .payload();
        let chain_visits = super::schema::WORD_VISITS.with(|v| v.get());
        assert!(chain_visits <= 7_000, "D1 visits: {chain_visits}");
        let chain_excludes: Vec<&str> = chain_payload["format"]["elements"][1]["tags"][0]
            ["content"]["elements"][0]["content"]["elements"][3]["excludes"]
            .as_array()
            .expect("any_text excludes")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            chain_excludes.contains(&"<parameter"),
            "D1 plain ref chain must still exclude <parameter"
        );

        let mut dead_defs = serde_json::Map::new();
        dead_defs.insert("Word".to_string(), value!({"const": "i<parameter_count"}));
        for i in 0..=3_000 {
            let next = if i == 3_000 {
                value!({"type": "string"})
            } else {
                value!({"$ref": format!("#/$defs/D{}", i + 1)})
            };
            dead_defs.insert(format!("D{i}"), next);
        }
        let mut dead_props = serde_json::Map::new();
        dead_props.insert("sibling".to_string(), value!({"type": "string"}));
        for i in 0..2_000 {
            dead_props.insert(
                format!("p{i}"),
                value!({"anyOf": [{"$ref": "#/$defs/Word"}, {"$ref": "#/$defs/D0"}]}),
            );
        }
        let dead_tool = strict_tool(
            "dead",
            value!({"type": "object", "$defs": dead_defs, "properties": dead_props}),
        );
        super::schema::WORD_VISITS.with(|v| v.set(0));
        let dead_payload = formats::minimax_m2()
            .grammar(&[dead_tool], true, false)
            .expect("D2 grammar")
            .payload();
        let dead_visits = super::schema::WORD_VISITS.with(|v| v.get());
        assert!(dead_visits <= 28_000, "D2 visits: {dead_visits}");
        let dead_elems = dead_payload["format"]["elements"][1]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("D2 params");
        let dead_ex = |i: usize| -> Vec<&str> {
            dead_elems[i]["content"]["elements"][3]["excludes"]
                .as_array()
                .expect("any_text excludes")
                .iter()
                .filter_map(Value::as_str)
                .collect()
        };
        assert!(dead_ex(0).contains(&"<parameter"), "D2 sibling excludes");
        assert!(!dead_ex(1).contains(&"<parameter"), "D2 p0 omits");
    }

    #[test]
    fn if_oneof_and_not_polarity_match_on_minimax_and_dsml() {
        let make_schema = |word: &str| {
            value!({
                "type": "object",
                "properties": {
                    "if_not": {"type": "string", "if": {"not": {"const": word}}, "then": false},
                    "one_of_true": {"type": "string", "oneOf": [true, {"not": {"const": word}}]},
                    "one_of_str": {"type": "string", "oneOf": [{"not": {"const": word}}, {"type": "string"}]},
                    "not_one_of": {"type": "string", "not": {"oneOf": [{"const": word}, {"type": "string"}]}},
                    "single_not": {"type": "string", "not": {"const": word}},
                },
                "required": ["if_not", "one_of_true", "one_of_str", "not_one_of", "single_not"],
                "additionalProperties": false,
            })
        };

        let mm_payload = formats::minimax_m2()
            .grammar(
                &[strict_tool("pol", make_schema("i<parameter_count"))],
                true,
                false,
            )
            .expect("minimax grammar")
            .payload();
        let mm_elems = mm_payload["format"]["elements"][1]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("five minimax params");
        let mm_ex = |i: usize| -> Vec<&str> {
            mm_elems[i]["elements"][3]["excludes"]
                .as_array()
                .expect("any_text excludes")
                .iter()
                .filter_map(Value::as_str)
                .collect()
        };
        for (idx, name) in [
            (0, "if_not"),
            (1, "one_of_true"),
            (2, "one_of_str"),
            (3, "not_one_of"),
        ] {
            let ex = mm_ex(idx);
            assert!(!ex.contains(&"<parameter"), "minimax {name} omits word");
            assert!(ex.contains(&"</parameter>"), "minimax {name} keeps close");
        }
        assert!(
            mm_ex(4).contains(&"<parameter"),
            "minimax single_not keeps word excluded"
        );

        let dsml_tags = invokes(
            &formats::deepseek_v4_1(),
            &[strict_tool("pol", make_schema("<｜DSML｜note>"))],
        );
        let dsml_elems = dsml_tags[0]["content"]["elements"]
            .as_array()
            .expect("five dsml params");
        let dsml_ex = |i: usize| -> Vec<&str> {
            dsml_elems[i]["content"]["elements"][1]["excludes"]
                .as_array()
                .expect("any_text excludes")
                .iter()
                .filter_map(Value::as_str)
                .collect()
        };
        for (idx, name) in [
            (0, "if_not"),
            (1, "one_of_true"),
            (2, "one_of_str"),
            (3, "not_one_of"),
        ] {
            let ex = dsml_ex(idx);
            assert!(!ex.contains(&"<｜DSML｜"), "dsml {name} omits sentinel");
            assert!(
                ex.iter().any(|w| w.contains("parameter>")),
                "dsml {name} keeps close"
            );
        }
        assert!(
            dsml_ex(4).contains(&"<｜DSML｜"),
            "dsml single_not keeps sentinel excluded"
        );
    }

    #[test]
    fn minicpm5_cdata_and_bare_less_than_const_stay_writable() {
        let check = strict_tool(
            "check",
            value!({
                "type": "object",
                "properties": {
                    "lt": {"type": "string", "const": "<"},
                    "cdata_param": {"type": "string", "const": "<![CDATA[<param name=\"x\"/>]]>"},
                    "plain": {"type": "string"},
                },
                "required": ["lt", "cdata_param", "plain"],
                "additionalProperties": false,
            }),
        );
        let payload = formats::minicpm5()
            .grammar(&[check], true, false)
            .expect("a grammar")
            .payload();
        let elements = payload["format"]["content"]["elements"][0]["elements"][0]["content"]
            ["elements"]
            .as_array()
            .expect("three params");
        let excludes_of = |i: usize| -> Vec<&str> {
            elements[i]["elements"][3]["excludes"]
                .as_array()
                .expect("any_text excludes")
                .iter()
                .filter_map(Value::as_str)
                .collect()
        };
        assert_eq!(excludes_of(0), ["</param>", "<param", "</function>"]);
        assert_eq!(excludes_of(1), ["</param>", "</function>"]);
        assert_eq!(excludes_of(2), ["</param>", "<param", "</function>"]);
    }
}
