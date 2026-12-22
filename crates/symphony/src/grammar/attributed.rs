//! Parameters named by an attribute, written from the table's own tags in the family's spelling
//! ([`Tags`]): MiniMax M2's, MiniCPM5's, dots3's and DSML's. A strict DSML tool's arguments are its
//! schema in xgrammar's DeepSeek style.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{calls, CallMarkers, Count, Grammar, Tag};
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
    let parameter = Grammar::Tag(Tag::new(
        tags.parameter_open,
        Grammar::Sequence(vec![
            Grammar::Regex("[^\"]+".to_string()),
            Grammar::ConstString("\" string=\"".to_string()),
            Grammar::Or(vec![
                Grammar::Sequence(vec![
                    Grammar::ConstString("true\">".to_string()),
                    Grammar::AnyText {
                        excludes: vec![
                            tags.parameter_close.to_string(),
                            markers.call_close.to_string(),
                            block.close.to_string(),
                        ],
                    },
                ]),
                Grammar::Sequence(vec![
                    Grammar::ConstString("false\">".to_string()),
                    Grammar::JsonSchema {
                        schema: Arc::new(Value::Bool(true)),
                        style: None,
                        excludes: Vec::new(),
                        whitespace: Whitespace::Free,
                    },
                ]),
            ]),
        ]),
        format!("{}\n", tags.parameter_close),
    ));
    let invokes = tools
        .iter()
        .map(|tool| {
            let arguments = if tool.function.strict == Some(true) {
                markers.arguments_in_style(tool, schema_style(tags))
            } else {
                Grammar::Star(Box::new(parameter.clone()))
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

/// The xgrammar style that writes a schema's properties in `tags`: DeepSeek V4.1 puts a space after
/// the DSML token, V4 and V3.2 do not.
fn schema_style(tags: &Tags) -> &'static str {
    if tags.parameter_open == Tags::DSML.parameter_open {
        "deepseek_v4_1_xml"
    } else {
        "deepseek_xml"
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
    use serde_json::json as value;

    use crate::{formats, testing::tool};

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
