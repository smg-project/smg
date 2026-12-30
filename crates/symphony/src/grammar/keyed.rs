//! Keyed arguments written from the table's own tags, for the spellings the engines' `glm_xml`
//! style does not write; GLM 4.7's and IQuest's compact spelling keeps that style.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{
    calls::{self, Ends},
    CallMarkers, Count, Grammar, Tag, WayIn,
};
use crate::{format::Whitespace, tagged::keyed::Tags};

pub(super) fn calls(
    markers: &CallMarkers<'_>,
    ways_in: &[WayIn<'_>],
    tags: &Tags,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let ends = Ends {
        close: tags.value_close,
        next_open: tags.key_open.trim_end_matches('>'),
        call_exits: &markers.call_exits,
        cdata: false,
    };
    let calls = tools.iter().map(|tool| {
        call(
            markers,
            tags,
            &ends,
            &tool.function.name,
            tool.function.parameters_schema(),
        )
    });
    let newlines = &tags.newlines;
    calls::in_block(markers, ways_in, calls.collect(), count, |one_call| {
        let each = match newlines.block_before_call {
            "" => one_call,
            before => Grammar::Sequence(vec![Grammar::ConstString(before.to_string()), one_call]),
        };
        let all = count.calls(each);
        match newlines.block_before_close {
            "" => all,
            before => Grammar::Sequence(vec![all, Grammar::ConstString(before.to_string())]),
        }
    })
}

/// The `glm_xml` style ends a value at `</arg_value>` alone, so the schema excludes the call exits,
/// which the engine takes wherever they stand inside a call.
pub(super) fn compact_calls(
    markers: &CallMarkers<'_>,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let excludes: Vec<String> = markers
        .call_exits
        .iter()
        .map(|exit| exit.to_string())
        .collect();
    let tags = tools
        .iter()
        .map(|tool| {
            Tag::new(
                format!("{}{}", markers.call_open, tool.function.name),
                Grammar::JsonSchema {
                    schema: Arc::new(tool.function.parameters_schema().clone()),
                    style: Some("glm_xml".to_string()),
                    excludes: excludes.clone(),
                    whitespace: Whitespace::Free,
                },
                markers.call_close,
            )
        })
        .collect();
    count.triggered(vec![markers.call_open.to_string()], tags)
}

fn call(
    markers: &CallMarkers<'_>,
    tags: &Tags,
    ends: &Ends<'_>,
    name: &str,
    parameters: &Value,
) -> (String, Grammar, String) {
    (
        format!(
            "{}{name}{}{}",
            markers.call_open, tags.name_end, tags.newlines.after_name
        ),
        arguments(tags, ends, parameters),
        format!("{}{}", tags.newlines.before_close, markers.call_close),
    )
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
    let newlines = &tags.newlines;
    Grammar::Sequence(vec![
        Grammar::ConstString(tags.key_open.to_string()),
        key,
        Grammar::ConstString(format!(
            "{}{}{}",
            tags.key_close, newlines.after_key, tags.value_open
        )),
        value,
        Grammar::ConstString(format!("{}{}", tags.value_close, newlines.after_value)),
    ])
}

/// The reader takes any other tag of the syntax in a key as cutting it short, and the engine a call
/// exit as ending the call.
fn any_argument(tags: &Tags, ends: &Ends<'_>) -> Grammar {
    let key = ends.until(&[
        tags.key_close,
        tags.key_open,
        tags.value_open,
        tags.value_close,
    ]);
    argument(tags, key, ends.text())
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use crate::{
        formats,
        testing::{tool, weather_tools},
    };

    fn required_calls(payload: &serde_json::Value) -> &[serde_json::Value] {
        payload["format"]["content"]["elements"][0]["elements"]
            .as_array()
            .expect("the calls' tags")
    }

    #[test]
    fn ling_writes_each_call_with_the_templates_newlines() {
        let payload = formats::ling()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let text = value!({
            "type": "any_text",
            "excludes": ["</arg_value>", "<arg_key", "</tool_call>", "<tool_call>"],
        });
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        let newline =
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
        assert_eq!(
            payload,
            value!({"format": {
                "type": "plus",
                "content": {"type": "sequence", "elements": [{"type": "or", "elements": [
                    {
                        "type": "tag",
                        "begin": "<tool_call>get_weather\n",
                        "content": {"type": "sequence", "elements": [
                            {"type": "sequence", "elements": [
                                {"type": "const_string", "value": "<arg_key>"},
                                {"type": "const_string", "value": "city"},
                                {"type": "const_string", "value": "</arg_key>\n<arg_value>"},
                                text,
                                {"type": "const_string", "value": "</arg_value>"},
                            ]},
                            {"type": "sequence", "elements": [
                                {"type": "const_string", "value": "<arg_key>"},
                                {"type": "const_string", "value": "days"},
                                {"type": "const_string", "value": "</arg_key>\n<arg_value>"},
                                days,
                                {"type": "const_string", "value": "</arg_value>"},
                            ]},
                            {"type": "optional", "content": {"type": "sequence", "elements": [
                                {"type": "const_string", "value": "<arg_key>"},
                                {"type": "const_string", "value": "units"},
                                {"type": "const_string", "value": "</arg_key>\n<arg_value>"},
                                {"type": "or", "elements": [
                                    {"type": "const_string", "value": "c"},
                                    {"type": "const_string", "value": "f"},
                                ]},
                                {"type": "const_string", "value": "</arg_value>"},
                            ]}},
                        ]},
                        "end": "\n</tool_call>",
                    },
                    {
                        "type": "tag",
                        "begin": "<tool_call>ping\n",
                        "content": {"type": "star", "content": {"type": "sequence", "elements": [
                            {"type": "const_string", "value": "<arg_key>"},
                            {"type": "any_text", "excludes": [
                                "</arg_key>",
                                "<arg_key>",
                                "<arg_value>",
                                "</arg_value>",
                                "</tool_call>",
                                "<tool_call>",
                            ]},
                            {"type": "const_string", "value": "</arg_key>\n<arg_value>"},
                            text,
                            {"type": "const_string", "value": "</arg_value>"},
                        ]}},
                        "end": "\n</tool_call>",
                    },
                ]}, newline, newline]},
            }})
        );
    }

    #[test]
    fn a_ling_call_without_arguments_writes_both_newlines() {
        let payload = formats::ling()
            .grammar(&[tool("ping", value!({"type": "object"}))], true, false)
            .expect("a grammar")
            .payload();
        let tag = &required_calls(&payload)[0];
        let written = format!(
            "{}{}",
            tag["begin"].as_str().expect("begin"),
            tag["end"].as_str().expect("end")
        );
        assert_eq!(written, "<tool_call>ping\n\n</tool_call>");
    }

    #[test]
    fn glm4_ends_each_pair_with_its_newline_and_closes_right_after() {
        let payload = formats::glm4()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let tags = required_calls(&payload);
        assert_eq!(tags[0]["begin"], "<tool_call>get_weather\n");
        assert_eq!(tags[0]["end"], "</tool_call>");
        let pairs = tags[0]["content"]["elements"]
            .as_array()
            .expect("three pairs");
        let city = pairs[0]["elements"].as_array().expect("a pair's parts");
        assert_eq!(city[2]["value"], "</arg_key>\n<arg_value>");
        assert_eq!(city[4]["value"], "</arg_value>\n");
        let units = pairs[2]["content"]["elements"]
            .as_array()
            .expect("the optional pair's parts");
        assert_eq!(units[4]["value"], "</arg_value>\n");
        let written = format!(
            "{}{}",
            tags[1]["begin"].as_str().expect("begin"),
            tags[1]["end"].as_str().expect("end")
        );
        assert_eq!(written, "<tool_call>ping\n</tool_call>");
    }

    #[test]
    fn longcat_writes_glm4s_newlines_under_its_prefixed_tags_with_no_block() {
        let payload = formats::longcat()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let tags = required_calls(&payload);
        assert_eq!(tags[0]["begin"], "<longcat_tool_call>get_weather\n");
        assert_eq!(tags[0]["end"], "</longcat_tool_call>");
        let pairs = tags[0]["content"]["elements"]
            .as_array()
            .expect("three pairs");
        let city = pairs[0]["elements"].as_array().expect("a pair's parts");
        assert_eq!(city[2]["value"], "</longcat_arg_key>\n<longcat_arg_value>");
        assert_eq!(city[4]["value"], "</longcat_arg_value>\n");
        let written = format!(
            "{}{}",
            tags[1]["begin"].as_str().expect("begin"),
            tags[1]["end"].as_str().expect("end")
        );
        assert_eq!(written, "<longcat_tool_call>ping\n</longcat_tool_call>");
    }

    #[test]
    fn k2_horizon_writes_its_block_with_a_newline_before_each_call_and_before_the_close() {
        let payload = formats::k2_horizon()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        assert_eq!(payload["format"]["type"], "tags_with_separator");
        assert_eq!(payload["format"]["separator"], "");
        let block = &payload["format"]["tags"][0];
        assert_eq!(block["begin"], "<ifm|tool_calls>");
        assert_eq!(block["end"], "</ifm|tool_calls>");
        let inside = block["content"]["elements"]
            .as_array()
            .expect("calls, then the newline");
        assert_eq!(inside[1], value!({"type": "const_string", "value": "\n"}));
        assert_eq!(inside[0]["type"], "plus");
        let each = inside[0]["content"]["elements"]
            .as_array()
            .expect("the newline, then one of the calls");
        assert_eq!(each[0], value!({"type": "const_string", "value": "\n"}));
        let calls = each[1]["elements"].as_array().expect("two tools");
        let weather = calls[0]["elements"].as_array().expect("a call's parts");
        assert_eq!(weather[0]["value"], "<ifm|tool_call>get_weather\n");
        assert_eq!(weather[2]["value"], "</ifm|tool_call>");
        let city = weather[1]["elements"][0]["elements"]
            .as_array()
            .expect("the first pair's parts");
        assert_eq!(city[2]["value"], "</ifm|arg_key>\n<ifm|arg_value>");
        assert_eq!(city[4]["value"], "</ifm|arg_value>\n");
        let ping = calls[1]["elements"]
            .as_array()
            .expect("the zero-argument call's parts");
        assert_eq!(ping[0]["value"], "<ifm|tool_call>ping\n");
        assert_eq!(ping[1]["type"], "star");
        assert_eq!(ping[2]["value"], "</ifm|tool_call>");
    }

    #[test]
    fn k2_horizon_with_the_reasoning_open_takes_the_prefix_and_its_blocks_alone() {
        let with_prefix = formats::k2_horizon()
            .grammar(&weather_tools(), true, true)
            .expect("a grammar")
            .payload();
        let parts = with_prefix["format"]["elements"]
            .as_array()
            .expect("prefix, the thought's close, then the block");
        let excludes = parts[0]["excludes"].as_array().expect("the excluded tags");
        for tag in [
            "<ifm|tool_calls>",
            "</ifm|tool_calls>",
            "<ifm|tool_call>",
            "</ifm|tool_call>",
            "<ifm|arg_key>",
            "</ifm|arg_key>",
            "<ifm|arg_value>",
            "</ifm|arg_value>",
        ] {
            assert!(
                excludes.contains(&value!(tag)),
                "{tag} is excluded from the prefix"
            );
        }
        assert_eq!(excludes.last(), Some(&value!("</ifm|think>")));
        assert_eq!(
            parts[1],
            value!({"type": "optional", "content": {
                "type": "const_string",
                "value": "</ifm|think>",
            }})
        );
        assert_eq!(parts[2]["type"], "tags_with_separator");
        assert_eq!(parts[2]["separator"], "");
        assert_eq!(parts[2]["tags"][0]["begin"], "<ifm|tool_calls>");
    }

    #[test]
    fn hy4_with_the_reasoning_open_takes_the_prefix_and_its_one_way_in() {
        let payload = formats::hy4()
            .grammar(&weather_tools(), true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(payload["format"]["type"], "sequence");
        let prefix = &payload["format"]["elements"][0];
        assert_eq!(prefix["type"], "any_text");
        assert!(
            prefix.get("end").is_none(),
            "nothing owed at the prefix's end: {prefix}"
        );
        assert_eq!(
            prefix["excludes"],
            value!([
                "<tool_calls:opensource>",
                "</tool_calls:opensource>",
                "<tool_call:opensource>",
                "</tool_call:opensource>",
                "<arg_key:opensource>",
                "</arg_key:opensource>",
                "<arg_value:opensource>",
                "</arg_value:opensource>",
                "</think:opensource>",
            ])
        );
        assert_eq!(
            payload["format"]["elements"][1],
            value!({"type": "optional", "content": {
                "type": "const_string",
                "value": "</think:opensource>",
            }})
        );
        let block = &payload["format"]["elements"][2];
        assert_eq!(block["type"], "tags_with_separator");
        assert_eq!(block["separator"], "");
        assert_eq!(block["tags"][0]["begin"], "<tool_calls:opensource>");
        assert_eq!(block["at_least_one"], true);
    }

    #[test]
    fn hy_v3_writes_the_separator_after_the_name_and_k2_horizons_newlines() {
        let payload = formats::hy_v3()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let block = &payload["format"]["tags"][0];
        assert_eq!(block["begin"], "<tool_calls>");
        assert_eq!(block["end"], "</tool_calls>");
        let inside = block["content"]["elements"]
            .as_array()
            .expect("calls, then the newline");
        assert_eq!(inside[1], value!({"type": "const_string", "value": "\n"}));
        let each = inside[0]["content"]["elements"]
            .as_array()
            .expect("the newline, then one of the calls");
        assert_eq!(each[0], value!({"type": "const_string", "value": "\n"}));
        let calls = each[1]["elements"].as_array().expect("two tools");
        let weather = calls[0]["elements"].as_array().expect("a call's parts");
        assert_eq!(weather[0]["value"], "<tool_call>get_weather<tool_sep>\n");
        assert_eq!(weather[2]["value"], "</tool_call>");
        let city = weather[1]["elements"][0]["elements"]
            .as_array()
            .expect("the first pair's parts");
        assert_eq!(city[2]["value"], "</arg_key>\n<arg_value>");
        assert_eq!(city[4]["value"], "</arg_value>\n");
        let ping = calls[1]["elements"]
            .as_array()
            .expect("the zero-argument call's parts");
        assert_eq!(ping[0]["value"], "<tool_call>ping<tool_sep>\n");
        assert_eq!(ping[1]["type"], "star");
        assert_eq!(ping[2]["value"], "</tool_call>");
        let with_prefix = formats::hy_v3()
            .grammar(&weather_tools(), true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(
            with_prefix["format"]["elements"][0]["excludes"],
            value!([
                "<tool_calls>",
                "</tool_calls>",
                "<tool_call>",
                "</tool_call>",
                "<arg_key>",
                "</arg_key>",
                "<arg_value>",
                "</arg_value>",
                "</think>",
            ])
        );
    }

    #[test]
    fn ling_with_the_reasoning_open_takes_the_prefix_as_glm_does() {
        let payload = formats::ling()
            .grammar(&weather_tools(), true, true)
            .expect("a grammar")
            .payload();
        assert_eq!(payload["format"]["type"], "sequence");
        assert_eq!(payload["format"]["elements"][0]["type"], "any_text");
        assert_eq!(
            payload["format"]["elements"][0]["excludes"],
            value!([
                "<tool_call>",
                "</tool_call>",
                "<arg_key>",
                "</arg_key>",
                "<arg_value>",
                "</arg_value>",
                "</think>",
            ])
        );
        let auto = formats::ling()
            .grammar(&weather_tools(), false, true)
            .expect("a grammar")
            .payload();
        assert_eq!(auto["format"]["type"], "triggered_tags");
    }

    #[test]
    fn hy4_writes_its_block_and_its_suffixed_tags_with_nothing_between() {
        let payload = formats::hy4()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let format = &payload["format"];
        assert_eq!(format["type"], "tags_with_separator");
        assert_eq!(format["separator"], "");
        let tags = format["tags"].as_array().expect("one way in");
        assert_eq!(tags.len(), 1);
        assert_eq!(tags[0]["begin"], "<tool_calls:opensource>");
        assert_eq!(tags[0]["end"], "</tool_calls:opensource>");
        assert_eq!(tags[0]["content"]["type"], "plus");
        let calls = tags[0]["content"]["content"]["elements"]
            .as_array()
            .expect("one call per tool");
        assert_eq!(calls.len(), 2);
        let weather = calls[0]["elements"].as_array().expect("three parts");
        assert_eq!(weather[0]["value"], "<tool_call:opensource>get_weather");
        assert_eq!(weather[2]["value"], "</tool_call:opensource>");
        let city = &weather[1]["elements"][0]["elements"];
        assert_eq!(city[0]["value"], "<arg_key:opensource>");
        assert_eq!(city[1]["value"], "city");
        assert_eq!(
            city[2]["value"],
            "</arg_key:opensource><arg_value:opensource>"
        );
        assert_eq!(
            city[3],
            value!({"type": "any_text", "excludes": [
                "</arg_value:opensource>",
                "<arg_key:opensource",
                "</tool_call:opensource>",
            ]})
        );
        assert_eq!(city[4]["value"], "</arg_value:opensource>");
        assert_eq!(calls[1]["elements"][1]["type"], "star");
    }

    #[test]
    fn glm_and_iquest_keep_the_engines_compact_style() {
        let tools = weather_tools();
        for format in [formats::glm(), formats::iquest()] {
            let payload = format
                .grammar(&tools, true, false)
                .expect("a grammar")
                .payload();
            assert_eq!(
                payload["format"]["tags"][0]["content"]["style"],
                "glm_xml",
                "{}",
                format.name()
            );
        }
    }

    #[test]
    fn a_string_const_holding_the_opening_word_is_written_as_a_literal() {
        let mut check = tool(
            "check",
            value!({
                "type": "object",
                "$defs": {
                    "A": {"$ref": "#/$defs/B"},
                    "B": {"type": "string", "const": "i<arg_key_count"},
                    "Plain": {"type": "string"},
                    "NullStr": {"type": "string", "nullable": true},
                    "Big": {"type": "string", "const": format!("<arg_key{}", "a".repeat(64 * 1024 - 8))},
                    "BigPlain": {"type": "string", "const": "a".repeat(64 * 1024)},
                },
                "properties": {
                    "a0": {"$ref": "#/$defs/Big"},
                    "a1": {"$ref": "#/$defs/Big"},
                    "a2": {"$ref": "#/$defs/Big"},
                    "a3": {"$ref": "#/$defs/Big"},
                    "p0": {"$ref": "#/$defs/BigPlain"},
                    "p1": {"$ref": "#/$defs/BigPlain"},
                    "p2": {"$ref": "#/$defs/BigPlain"},
                    "p3": {"$ref": "#/$defs/BigPlain"},
                    "expr": {"type": "string", "const": "i<arg_key_count"},
                    "unsafe_close": {"type": "string", "const": "a<arg_key</arg_value>b"},
                    "unsafe_exit": {"type": "string", "const": "a<arg_key<tool_call>b"},
                    "plain_const": {"type": "string", "const": "<"},
                    "nullable_direct": {"type": "string", "const": "i<arg_key_count", "nullable": true},
                    "nullable_ref_target": {"$ref": "#/$defs/NullStr", "const": "i<arg_key_count"},
                    "nullable_ref_sibling": {"$ref": "#/$defs/Plain", "const": "i<arg_key_count", "nullable": true},
                    "array_null": {"type": ["string", "null"], "const": "i<arg_key_count"},
                    "two_hop": {"$ref": "#/$defs/A"},
                },
                "required": [
                    "p0", "p1", "p2", "p3",
                    "expr", "unsafe_close", "unsafe_exit", "plain_const",
                    "nullable_direct", "nullable_ref_target", "nullable_ref_sibling",
                    "array_null", "two_hop",
                ],
                "additionalProperties": false,
            }),
        );
        check.function.strict = Some(true);
        let payload = formats::glm4()
            .grammar(&[check], true, false)
            .expect("a grammar")
            .payload();
        let pairs = required_calls(&payload)[0]["content"]["elements"]
            .as_array()
            .expect("seventeen pairs");
        assert_eq!(
            pairs[3]["content"]["elements"][3]["type"], "any_text",
            "optional a3 past the budget the required literals drew first"
        );
        assert_eq!(
            pairs[4]["elements"][3]["type"], "any_text",
            "a const without the word"
        );
        assert_eq!(
            pairs[8]["elements"][3],
            value!({"type": "const_string", "value": "i<arg_key_count"})
        );
        assert_eq!(pairs[9]["elements"][3]["type"], "any_text");
        assert_eq!(pairs[10]["elements"][3]["type"], "any_text");
        assert_eq!(pairs[11]["elements"][3]["type"], "any_text");
        let lit_or_null = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "i<arg_key_count"},
            {"type": "const_string", "value": "null"},
        ]});
        assert_eq!(pairs[12]["elements"][3], lit_or_null);
        assert_eq!(pairs[13]["elements"][3], lit_or_null);
        assert_eq!(
            pairs[14]["elements"][3],
            value!({"type": "const_string", "value": "i<arg_key_count"}),
            "nullable beside the $ref"
        );
        assert_eq!(
            pairs[15]["elements"][3],
            value!({"type": "const_string", "value": "i<arg_key_count"})
        );
        assert_eq!(
            pairs[16]["elements"][3],
            value!({"type": "const_string", "value": "i<arg_key_count"})
        );
    }

    #[test]
    fn a_compact_value_holds_nothing_that_ends_the_call() {
        let tools = weather_tools();
        for (format, exits) in [
            (formats::glm(), ["</tool_call>", "<tool_call>"]),
            (
                formats::iquest(),
                ["</iquest_tool_call>", "<iquest_tool_call>"],
            ),
        ] {
            let payload = format
                .grammar(&tools, true, false)
                .expect("a grammar")
                .payload();
            let tags = payload["format"]["tags"].as_array().expect("the tags");
            assert!(!tags.is_empty(), "{}", format.name());
            for tag in tags {
                assert_eq!(
                    tag["content"]["excludes"],
                    value!(exits),
                    "{}",
                    format.name()
                );
            }
        }
    }
}
