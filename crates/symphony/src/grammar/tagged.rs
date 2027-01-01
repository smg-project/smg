//! The engines' `qwen_xml_parameter` style writes only Qwen's spelling of the parameters, so the
//! tags are written here.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    calls,
    schema::{self, shape, Definitions},
    CallMarkers, Count, Grammar, Tag, WayIn,
};
use crate::{
    format::Whitespace,
    tagged::{assembler::TAGS, Placement, Spelling},
};

const FUNCTION_OPEN: &str = TAGS[0];
const PARAMETER_OPEN: &str = TAGS[1];
const PARAMETER_CLOSE: &str = TAGS[2];
const FUNCTION_CLOSE: &str = TAGS[3];

pub(super) fn calls(
    markers: &CallMarkers<'_>,
    ways_in: &[WayIn<'_>],
    spelling: Spelling,
    placement: Placement,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let values = Values {
        spelling,
        placement,
        call_exits: &markers.call_exits,
    };
    let calls = if values.framing_optional() {
        let mut functions: Vec<Grammar> = tools
            .iter()
            .map(|tool| {
                Grammar::Tag(Tag::new(
                    format!("{FUNCTION_OPEN}{}>", tool.function.name),
                    Grammar::Sequence(vec![
                        optional_newline(),
                        arguments(&values, tool.function.parameters_schema()),
                    ]),
                    FUNCTION_CLOSE,
                ))
            })
            .collect();
        let body = match functions.len() {
            1 => functions.swap_remove(0),
            _ => Grammar::Or(functions),
        };
        vec![(
            markers.call_open.to_string(),
            Grammar::Sequence(vec![optional_newline(), body, optional_newline()]),
            markers.call_close.to_string(),
        )]
    } else {
        tools
            .iter()
            .map(|tool| {
                call(
                    markers,
                    &values,
                    &tool.function.name,
                    tool.function.parameters_schema(),
                )
            })
            .collect()
    };
    calls::in_block(markers, ways_in, calls, count, |one_call| {
        count.calls(one_call)
    })
}

/// The engine takes the table's out-of-arguments terminals wherever they stand inside a call.
struct Values<'a> {
    spelling: Spelling,
    placement: Placement,
    call_exits: &'a [&'a str],
}

struct Slot {
    value: Grammar,
    newlines: bool,
}

impl Values<'_> {
    /// `qwen3_tagged_direct` reads MiMo V2.5, which writes a newline after each framing tag, and
    /// the V2.6 line, which writes none, so its tag takes either.
    fn framing_optional(&self) -> bool {
        self.spelling == Spelling::Json && self.placement == Placement::Direct
    }

    /// A parameter's opener ends the value at its word, before its `=`: a model that runs on writes
    /// the word first, and a stop at the `=` would leave the word in the value.
    fn text(&self) -> Slot {
        let mut excludes = vec![
            PARAMETER_CLOSE.to_string(),
            PARAMETER_OPEN.trim_end_matches('=').to_string(),
        ];
        excludes.extend(self.call_exits.iter().map(|exit| exit.to_string()));
        Slot {
            value: Grammar::AnyText { excludes },
            newlines: false,
        }
    }

    fn of(&self, property: &Value, definitions: Definitions<'_>) -> Slot {
        let pinned = |value| Slot {
            value,
            newlines: true,
        };
        match shape(property, definitions, || self.text().value) {
            Some(("string", Grammar::AnyText { .. })) => self.text(),
            // Direct placement keeps every byte between the tags, so a string enum takes no
            // framing newlines.
            Some(("string", value)) => Slot {
                value,
                newlines: self.placement == Placement::OwnLine,
            },
            Some(("boolean", _)) => pinned(words(json!({"type": "boolean"}), ["True", "False"])),
            Some(("null", _)) => pinned(words_only(["null", "None"])),
            Some(("object", value)) => match self.spelling {
                Spelling::Json => pinned(value),
                Spelling::Python if schema::is_closed_empty(property, definitions) => {
                    pinned(Grammar::ConstString("{}".to_string()))
                }
                Spelling::Python => self.text(),
            },
            Some(("array", value)) => match self.spelling {
                Spelling::Json => pinned(value),
                Spelling::Python => self.text(),
            },
            Some((_, value)) => pinned(value),
            None => self.text(),
        }
    }
}

fn words<const N: usize>(schema: Value, python: [&str; N]) -> Grammar {
    let mut options = vec![Grammar::JsonSchema {
        schema: Arc::new(schema),
        style: None,
        excludes: Vec::new(),
        whitespace: Whitespace::Free,
    }];
    options.extend(
        python
            .iter()
            .map(|word| Grammar::ConstString(word.to_string())),
    );
    Grammar::Or(options)
}

fn words_only<const N: usize>(spellings: [&str; N]) -> Grammar {
    Grammar::Or(
        spellings
            .iter()
            .map(|word| Grammar::ConstString(word.to_string()))
            .collect(),
    )
}

fn call(
    markers: &CallMarkers<'_>,
    values: &Values<'_>,
    name: &str,
    parameters: &Value,
) -> (String, Grammar, String) {
    (
        format!("{}\n{FUNCTION_OPEN}{name}>\n", markers.call_open),
        arguments(values, parameters),
        format!("{FUNCTION_CLOSE}\n{}", markers.call_close),
    )
}

fn arguments(values: &Values<'_>, parameters: &Value) -> Grammar {
    let framing_optional = values.framing_optional();
    let parameter = |key: &str, property: &Value, definitions: Definitions<'_>| {
        argument(
            Grammar::ConstString(key.to_string()),
            values.of(property, definitions),
            framing_optional,
        )
    };
    schema::arguments(parameters, parameter, || {
        Grammar::Star(Box::new(any_argument(values)))
    })
}

fn optional_newline() -> Grammar {
    Grammar::Optional(Box::new(Grammar::ConstString("\n".to_string())))
}

fn argument(key: Grammar, slot: Slot, framing_optional: bool) -> Grammar {
    let free_text = matches!(slot.value, Grammar::AnyText { .. });
    let mut body = vec![key, Grammar::ConstString(">".to_string())];
    if slot.newlines {
        body.extend([optional_newline(), slot.value, optional_newline()]);
    } else {
        body.push(slot.value);
    }
    if framing_optional && free_text {
        // Free text stops at the nearest enclosing tag's end, so it gets its own tag ending at
        // `</parameter>` rather than stopping at `</function>`. A JSON value ignores enclosing
        // tags and stays flat, which keeps deep schemas within `serde_json`'s nesting limit.
        let parameter = Tag::new(PARAMETER_OPEN, Grammar::Sequence(body), PARAMETER_CLOSE);
        return Grammar::Sequence(vec![Grammar::Tag(parameter), optional_newline()]);
    }
    let mut elements = vec![Grammar::ConstString(PARAMETER_OPEN.to_string())];
    elements.extend(body);
    if framing_optional {
        elements.push(Grammar::ConstString(PARAMETER_CLOSE.to_string()));
        elements.push(optional_newline());
    } else {
        elements.push(Grammar::ConstString(format!("{PARAMETER_CLOSE}\n")));
    }
    Grammar::Sequence(elements)
}

fn any_argument(values: &Values<'_>) -> Grammar {
    let key = Grammar::AnyText {
        excludes: vec![">".to_string()],
    };
    argument(key, values.text(), values.framing_optional())
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use super::*;
    use crate::{format::CallSyntax, formats, testing::tool};

    fn weather_tools() -> Vec<Tool> {
        vec![
            tool(
                "get_weather",
                value!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer", "minimum": 1},
                        "metric": {"type": "boolean"},
                        "where": {"type": "object", "properties": {"lat": {"type": "number"}}},
                        "units": {"type": "string", "enum": ["c", "f"]},
                    },
                    "required": ["city", "days", "metric"],
                }),
            ),
            tool("ping", value!({"type": "object"})),
        ]
    }

    fn slot(key: &str, value: Value) -> Value {
        let newline =
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<parameter="},
            {"type": "const_string", "value": key},
            {"type": "const_string", "value": ">"},
            newline,
            value,
            newline,
            {"type": "const_string", "value": "</parameter>\n"},
        ]})
    }

    #[test]
    fn qwen_3_5_writes_each_parameter_with_a_newline_allowed_on_either_side_of_the_value() {
        let payload = formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let text = value!({
            "type": "any_text",
            "excludes": ["</parameter>", "<parameter", "</tool_call>", "<tool_call>"],
        });
        let city = value!({"type": "const_string", "value": "city"});
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        let metric = value!({"type": "or", "elements": [
            {"type": "json_schema", "json_schema": {"type": "boolean"}},
            {"type": "const_string", "value": "True"},
            {"type": "const_string", "value": "False"},
        ]});
        let place = value!({"type": "json_schema", "json_schema": {
            "type": "object", "properties": {"lat": {"type": "number"}},
        }});
        let units = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "c"},
            {"type": "const_string", "value": "f"},
        ]});
        assert_eq!(
            payload,
            value!({"format": {"type": "sequence", "elements": [{"type": "plus", "content": {"type": "sequence", "elements": [
                {"type": "or", "elements": [
                    {
                        "type": "tag",
                        "begin": "<tool_call>\n<function=get_weather>\n",
                        "content": {"type": "sequence", "elements": [
                            text_slot(city, text.clone()),
                            slot("days", days),
                            slot("metric", metric),
                            {"type": "optional", "content": slot("where", place)},
                            {"type": "optional", "content": slot("units", units)},
                        ]},
                        "end": "</function>\n</tool_call>",
                    },
                    {
                        "type": "tag",
                        "begin": "<tool_call>\n<function=ping>\n",
                        "content": {"type": "star", "content": text_slot(
                            value!({"type": "any_text", "excludes": [">"]}),
                            text
                        )},
                        "end": "</function>\n</tool_call>",
                    },
                ]},
                {"type": "optional", "content": {"type": "const_string", "value": "\n"}},
                {"type": "optional", "content": {"type": "const_string", "value": "\n"}},
            ]}}, {"type": "optional", "content": {"type": "any_text", "excludes": ["<tool_call>"]}}]}})
        );
    }

    fn text_slot(key: Value, text: Value) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "<parameter="},
            key,
            {"type": "const_string", "value": ">"},
            text,
            {"type": "const_string", "value": "</parameter>\n"},
        ]})
    }

    #[test]
    fn seed_oss_writes_objects_as_pythons_text_under_its_own_markers() {
        let payload = formats::seed_oss()
            .grammar(&weather_tools(), false, false)
            .expect("a grammar")
            .payload();
        let format = &payload["format"];
        assert_eq!(format["triggers"], value!(["<seed:tool_call>"]));
        assert_eq!(format["at_least_one"], false);
        let weather = &format["tags"][0];
        assert_eq!(
            weather["begin"],
            "<seed:tool_call>\n<function=get_weather>\n"
        );
        assert_eq!(weather["end"], "</function>\n</seed:tool_call>");
        let text = value!({
            "type": "any_text",
            "excludes": [
                "</parameter>", "<parameter", "</seed:tool_call>", "<seed:tool_call>",
            ],
        });
        let slots = weather["content"]["elements"]
            .as_array()
            .expect("five slots");
        assert_eq!(
            slots[0]["elements"][3], text,
            "a string, no newline of its own"
        );
        assert_eq!(
            slots[2]["elements"][4]["type"], "or",
            "a boolean, newlines allowed"
        );
        assert_eq!(
            slots[3]["content"]["elements"][3], text,
            "an object as Python's text"
        );
    }

    #[test]
    fn direct_placement_leaves_string_enums_without_framing_newlines() {
        let units = value!({"type": "or", "elements": [
            {"type": "const_string", "value": "c"},
            {"type": "const_string", "value": "f"},
        ]});
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        let key = value!({"type": "const_string", "value": "units"});
        let newline =
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});

        let seed = formats::seed_oss()
            .grammar(&weather_tools(), false, false)
            .expect("a grammar")
            .payload();
        let seed_slots = seed["format"]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("five slots");
        assert_eq!(
            seed_slots[4]["content"],
            text_slot(key.clone(), units.clone())
        );
        assert_eq!(seed_slots[1], slot("days", days.clone()));

        let direct = formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::Direct))
            .grammar(&weather_tools(), false, false)
            .expect("a grammar")
            .payload();
        let slots = direct["format"]["tags"][0]["content"]["elements"][1]["elements"][0]["content"]
            ["elements"][1]["elements"]
            .as_array()
            .expect("five slots");
        assert_eq!(
            slots[4]["content"],
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "<parameter="},
                key,
                {"type": "const_string", "value": ">"},
                units,
                {"type": "const_string", "value": "</parameter>"},
                newline,
            ]})
        );
        assert_eq!(
            slots[1],
            value!({"type": "sequence", "elements": [
                {"type": "const_string", "value": "<parameter="},
                {"type": "const_string", "value": "days"},
                {"type": "const_string", "value": ">"},
                newline,
                days,
                newline,
                {"type": "const_string", "value": "</parameter>"},
                newline,
            ]})
        );
    }

    #[test]
    fn direct_json_placement_leaves_the_framing_newlines_optional() {
        fn has_excluded_function_close(node: &Value) -> bool {
            match node {
                Value::Object(map) => {
                    if map.get("type").and_then(Value::as_str) == Some("any_text")
                        && map
                            .get("excludes")
                            .and_then(Value::as_array)
                            .is_some_and(|list| list.iter().any(|item| item == "</function>"))
                    {
                        return true;
                    }
                    map.values().any(has_excluded_function_close)
                }
                Value::Array(items) => items.iter().any(has_excluded_function_close),
                _ => false,
            }
        }

        let newline =
            value!({"type": "optional", "content": {"type": "const_string", "value": "\n"}});
        let direct = formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::Direct));
        let grammar = direct
            .grammar(&weather_tools(), false, false)
            .expect("a grammar");
        let payload = grammar.payload();
        let tag = &payload["format"]["tags"][0];
        assert_eq!(tag["begin"], "<tool_call>");
        assert_eq!(tag["end"], "</tool_call>");
        assert_eq!(tag["content"]["elements"][0], newline);
        assert_eq!(tag["content"]["elements"][2], newline);
        let choice = &tag["content"]["elements"][1];
        assert_eq!(choice["type"], "or");
        let fns = choice["elements"].as_array().expect("two tools");
        assert_eq!(fns[0]["type"], "tag");
        assert_eq!(fns[0]["begin"], "<function=get_weather>");
        assert_eq!(fns[0]["end"], "</function>");
        assert_eq!(fns[0]["content"]["elements"][0], newline);
        assert_eq!(
            fns[0]["content"]["elements"][1]["elements"][0]["elements"][0]["type"],
            "tag"
        );
        assert_eq!(
            fns[0]["content"]["elements"][1]["elements"][0]["elements"][0]["end"],
            "</parameter>"
        );
        assert_eq!(fns[1]["type"], "tag");
        assert_eq!(fns[1]["begin"], "<function=ping>");
        assert_eq!(fns[1]["end"], "</function>");
        assert_eq!(
            fns[1]["content"]["elements"][1]["content"]["elements"][0]["type"],
            "tag"
        );
        assert_eq!(
            fns[1]["content"]["elements"][1]["content"]["elements"][0]["end"],
            "</parameter>"
        );
        assert_eq!(
            fns[1]["content"]["elements"][1]["content"]["elements"][1],
            newline
        );
        // No `any_text` node in either vocabulary excludes `</function>`.
        let older = grammar.in_older_vocabulary();
        assert!(older.check().is_ok());
        assert!(!has_excluded_function_close(&payload));
        assert!(!has_excluded_function_close(&older.payload()));
        let one = direct
            .grammar(&weather_tools()[..1], true, false)
            .expect("a grammar")
            .payload();
        let single = &one["format"]["elements"][0]["tags"][0]["content"]["elements"][1];
        assert_eq!(single["type"], "tag");
        assert_eq!(single["begin"], "<function=get_weather>");
        // Typed slots stay flat so a 110-nested-array schema parses within serde_json's depth cap.
        let mut deep = value!({"type": "integer", "multipleOf": 2});
        for _ in 0..110 {
            deep = value!({"type": "array", "items": deep});
        }
        let deep_tool = tool(
            "forecast",
            value!({"type": "object", "properties": {"x": deep}, "required": ["x"]}),
        );
        let spelled = direct
            .grammar(&[deep_tool], true, false)
            .expect("a grammar")
            .payload()
            .to_string();
        let parsed: Value =
            serde_json::from_str(&spelled).expect("110-nested schema stays below serde_json cap");
        assert_eq!(
            parsed["format"]["elements"][0]["tags"][0]["content"]["elements"][1]["begin"],
            "<function=forecast>"
        );
    }

    #[test]
    fn null_takes_jsons_word_or_pythons() {
        let payload = formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
            .grammar(
                &[tool(
                    "t",
                    value!({"type": "object", "properties": {"nothing": {"type": "null"}}}),
                )],
                false,
                false,
            )
            .expect("a grammar")
            .payload();
        let slot = &payload["format"]["tags"][0]["content"]["elements"][0]["content"];
        assert_eq!(
            slot["elements"][4],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": "null"},
                {"type": "const_string", "value": "None"},
            ]})
        );
    }

    #[test]
    fn with_the_reasoning_open_the_prefix_excludes_the_four_tags_too() {
        let payload = formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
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
                "<tool_call>",
                "</tool_call>",
                "<function=",
                "<parameter=",
                "</parameter>",
                "</function>",
                "</think>",
            ])
        );
        assert_eq!(
            payload["format"]["elements"][1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        assert_eq!(
            payload["format"]["elements"][2],
            value!({"type": "const_string", "value": "\n\n"})
        );
        assert_eq!(
            payload["format"]["elements"][3]["elements"][0]["type"],
            "plus"
        );
    }
}
