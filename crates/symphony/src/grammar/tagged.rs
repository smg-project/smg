//! The engines' `qwen_xml_parameter` style writes only Qwen's spelling of the parameters, so the
//! tags are written here.

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::{json, Value};

use super::{
    calls,
    pythonic::{self, PythonWalk},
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

    fn text_excludes(&self) -> Vec<String> {
        let mut excludes = vec![
            PARAMETER_CLOSE.to_string(),
            PARAMETER_OPEN.trim_end_matches('=').to_string(),
        ];
        excludes.extend(self.call_exits.iter().map(|exit| exit.to_string()));
        excludes
    }

    /// A parameter's opener ends the value at its word, before its `=`: a model that runs on writes
    /// the word first, and a stop at the `=` would leave the word in the value.
    fn text(&self) -> Slot {
        Slot {
            value: Grammar::AnyText {
                excludes: self.text_excludes(),
            },
            newlines: false,
        }
    }

    fn of<'a>(
        &self,
        property: &'a Value,
        definitions: &Definitions<'a>,
        walk: &mut PythonWalk<'a>,
    ) -> Slot {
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
            Some(("object" | "array", value)) => match self.spelling {
                Spelling::Json => pinned(value),
                Spelling::Python => {
                    pythonic::python_container(property, definitions, &self.text_excludes(), walk)
                        .map_or_else(|| self.text(), pinned)
                }
            },
            Some((_, value)) => pinned(value),
            None if self.spelling == Spelling::Python
                && pythonic::is_python_container_ref(property, definitions) =>
            {
                pythonic::python_container(property, definitions, &self.text_excludes(), walk)
                    .map_or_else(|| self.text(), pinned)
            }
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

fn arguments<'a>(values: &Values<'_>, parameters: &'a Value) -> Grammar {
    let framing_optional = values.framing_optional();
    let mut walk = PythonWalk::with_budget(schema::NODES);
    let parameter = |key: &str, property: &'a Value, definitions: &Definitions<'a>| {
        argument(
            Grammar::ConstString(key.to_string()),
            values.of(property, definitions, &mut walk),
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
            value!({"format": {"type": "plus", "content": {"type": "sequence", "elements": [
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
            ]}}})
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
    fn seed_oss_writes_objects_as_python_under_its_own_markers() {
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
        let place = value!({
            "type": "tag",
            "begin": "{",
            "content": {"type": "optional", "content": {"type": "sequence", "elements": [
                {"type": "sequence", "elements": [
                    {"type": "const_string", "value": "'lat': "},
                    {"type": "json_schema", "json_schema": {"type": "number"}},
                ]},
            ]}},
            "end": "}",
        });
        assert_eq!(
            slots[3]["content"],
            slot("where", place),
            "an object in Python's form, newlines allowed"
        );
    }

    #[test]
    fn seed_oss_keeps_markers_out_of_nested_values_and_bounds_expansion() {
        let save = formats::seed_oss()
            .grammar(
                &[tool(
                    "save",
                    value!({
                        "type": "object",
                        "properties": {
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "meta": {"type": "object"},
                            "open_obj": {"type": "object", "properties": {}, "additionalProperties": true},
                            "open_arr": {"type": "array", "items": true, "minItems": 0},
                            "open_ref": {"$ref": "#/$defs/Open"},
                            "closed_empty": {"type": "object", "properties": {}, "additionalProperties": false},
                            "non_empty_arr": {"type": "array", "minItems": 1},
                            "min_props": {"type": "object", "minProperties": 1},
                            "bad_ref": {"$ref": "#/$defs/Open", "minProperties": 1},
                            "with_id": {"type": "object", "$id": "https://example.com/a", "properties": {"x": {"type": "string"}}},
                            "with_local_defs": {
                                "type": "object",
                                "$defs": {"S": {"type": "string"}},
                                "properties": {"x": {"$ref": "#/$defs/S"}},
                            },
                            "marker_key": {"type": "object", "properties": {"</parameter>": {"type": "string"}}},
                            "marker_const": {"type": "array", "items": {"type": "string", "const": "a</parameter>b"}},
                        },
                        "required": ["tags"],
                        "$defs": {"Open": {"type": "object"}},
                    }),
                )],
                false,
                false,
            )
            .expect("a grammar");
        assert!(save.check().is_ok());
        assert!(save.clone().in_older_vocabulary().check().is_ok());
        let slots = save.payload()["format"]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("thirteen slots")
            .clone();
        let tags_str = slots[0].to_string();
        assert!(
            tags_str.contains(
                r#""excludes":["\n","\r","</parameter>","<parameter","</seed:tool_call>","<seed:tool_call>"]"#
            ),
            "tags must exclude line breaks and call markers: {tags_str}"
        );
        let esc_pattern = slots[0]["elements"][4]["content"]["content"]["elements"][0]["elements"]
            [0]["content"]["tags"][0]["content"]["pattern"]
            .as_str()
            .expect("escape regex pattern");
        let esc_re = regex::Regex::new(&format!("^(?:{esc_pattern})$")).expect("valid regex");
        for valid in [
            "n",
            "t",
            "x41",
            "u0041",
            "uD7FF",
            r"uD83D\uDE00",
            "U00000041",
            "U0000D7FF",
            "U000f0000",
            "U0010ffff",
        ] {
            assert!(esc_re.is_match(valid), "should match escape \\{valid}");
        }
        for invalid in ["xZZ", "uD800", "uDC00", "U00110000", "U0000D800", "<"] {
            assert!(
                !esc_re.is_match(invalid),
                "should refuse escape \\{invalid}"
            );
        }
        for (at, slot) in slots[1..=4].iter().enumerate() {
            assert_eq!(
                slot["content"]["elements"][3]["type"],
                "any_text",
                "open container slot {} stays any_text",
                at + 1
            );
        }
        for (at, slot) in slots[5..=8].iter().enumerate() {
            assert_eq!(
                slot["content"]["elements"][4]["type"],
                "json_schema",
                "constrained container slot {} uses json_schema",
                at + 5
            );
            assert_eq!(
                slot["content"]["elements"][4]["excludes"],
                value!([
                    "</parameter>",
                    "<parameter",
                    "</seed:tool_call>",
                    "<seed:tool_call>"
                ]),
                "slot {} excludes markers",
                at + 5
            );
        }
        assert_eq!(
            slots[6]["content"]["elements"][4]["json_schema"]["items"],
            value!(true),
            "minItems > 0 without items gets items: true"
        );
        assert_eq!(
            slots[7]["content"]["elements"][4]["json_schema"]["additionalProperties"],
            value!(true),
            "minProperties > declared properties without additionalProperties gets additionalProperties: true"
        );
        assert_eq!(
            slots[8]["content"]["elements"][4]["json_schema"],
            value!({"type": "object", "minProperties": 1, "additionalProperties": true}),
            "bad_ref merges sibling minProperties with resolved $ref target"
        );
        assert_eq!(
            slots[9]["content"]["elements"][3]["type"], "any_text",
            "$id resource schema stays any_text"
        );
        assert_eq!(
            slots[10]["content"]["elements"][3]["type"], "any_text",
            "local $defs + local $ref stays any_text"
        );
        assert_eq!(
            slots[11]["content"]["elements"][3]["type"], "any_text",
            "marker in object key falls back to marker-safe any_text"
        );
        assert_eq!(
            slots[12]["content"]["elements"][3]["type"], "any_text",
            "marker in nested const falls back to marker-safe any_text"
        );

        let cured = formats::seed_oss()
            .grammar(
                &[tool(
                    "check",
                    value!({
                        "type": "object",
                        "properties": {
                            "empty_items": {"type": "array", "items": {}},
                            "empty_addl": {"type": "object", "additionalProperties": {}},
                            "zero_min_props": {"type": "object", "minProperties": 0},
                            "uneval_arr": {"type": "array", "minItems": 1, "unevaluatedItems": {"type": "integer"}},
                            "uneval_obj": {"type": "object", "minProperties": 1, "unevaluatedProperties": {"type": "integer"}},
                            "unique_arr": {"type": "array", "uniqueItems": true},
                            "nullable_obj": {"type": "object", "nullable": true},
                            "records": {"type": "array", "items": {"type": "object"}},
                            "request": {
                                "type": "object",
                                "properties": {
                                    "url": {"type": "string"},
                                    "headers": {"type": "object"},
                                    "ref_open": {"$ref": "#/$defs/Open"},
                                },
                                "required": ["url"],
                            },
                            "alias2": {"$ref": "#/$defs/A1"},
                            "alias3": {"$ref": "#/$defs/B1"},
                            "ref_nonempty_arr": {"$ref": "#/$defs/NonEmptyArr"},
                            "ref_nonempty_obj": {"$ref": "#/$defs/NonEmptyObj"},
                            "tuple_min": {"type": "array", "prefixItems": [{"type": "string"}], "minItems": 2},
                            "ctrl_key": {"type": "object", "properties": {"a\nb": {"type": "string"}}},
                        },
                        "$defs": {
                            "Open": {"type": "object"},
                            "A1": {"$ref": "#/$defs/A2"},
                            "A2": {"type": "array", "items": {"type": "integer"}},
                            "B1": {"$ref": "#/$defs/B2"},
                            "B2": {"$ref": "#/$defs/B3"},
                            "B3": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]},
                            "NonEmptyArr": {"type": "array", "minItems": 1},
                            "NonEmptyObj": {"type": "object", "minProperties": 1},
                        },
                    }),
                )],
                false,
                false,
            )
            .expect("a grammar");
        assert!(cured.check().is_ok());
        assert!(cured.clone().in_older_vocabulary().check().is_ok());
        let cslots = cured.payload()["format"]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("fifteen slots")
            .clone();
        for (idx, name) in [(0, "empty_items"), (1, "empty_addl"), (2, "zero_min_props")] {
            assert_eq!(
                cslots[idx]["content"]["elements"][3]["type"], "any_text",
                "{name} stays open any_text"
            );
        }
        assert!(
            cslots[3]["content"]["elements"][4]["json_schema"]
                .get("items")
                .is_none(),
            "unevaluatedItems suppresses items: true"
        );
        assert!(
            cslots[4]["content"]["elements"][4]["json_schema"]
                .get("additionalProperties")
                .is_none(),
            "unevaluatedProperties suppresses additionalProperties: true"
        );
        assert_eq!(
            cslots[5]["content"]["elements"][4]["json_schema"]["items"],
            value!(true),
            "uniqueItems array gets items: true"
        );
        assert_eq!(
            cslots[6]["content"]["elements"][4]["json_schema"]["additionalProperties"],
            value!(true),
            "nullable object gets additionalProperties: true"
        );
        assert_eq!(
            cslots[7]["content"]["elements"][4]["content"]["content"]["elements"][0]["type"], "tag",
            "records items uses Python open object tag"
        );
        assert_eq!(
            cslots[7]["content"]["elements"][4]["content"]["content"]["elements"][0]["begin"], "{",
            "records items opens with {{"
        );
        assert!(
            cslots[7]
                .to_string()
                .contains(r#""additionalProperties":true"#),
            "nested open object keeps hybrid nested JSON branch"
        );
        let req_str = cslots[8].to_string();
        assert!(
            req_str.contains("'headers': ") && req_str.contains("'ref_open': "),
            "request keeps nested open headers and ref_open: {req_str}"
        );
        assert!(
            !req_str.contains(r#""json_schema":{"type":"object"}"#),
            "nested open objects must not emit closed json_schema: {req_str}"
        );
        assert_eq!(
            cslots[9]["content"]["elements"][4]["type"], "tag",
            "2-hop $ref array resolves to Python array tag"
        );
        assert_eq!(
            cslots[9]["content"]["elements"][4]["begin"], "[",
            "2-hop $ref array starts with ["
        );
        assert_eq!(
            cslots[10]["content"]["elements"][4]["type"], "tag",
            "3-hop $ref object resolves to Python object tag"
        );
        assert_eq!(
            cslots[10]["content"]["elements"][4]["begin"], "{",
            "3-hop $ref object starts with {{"
        );
        assert_eq!(
            cslots[11]["content"]["elements"][4]["json_schema"]["$defs"]["NonEmptyArr"]["items"],
            value!(true),
            "$ref NonEmptyArr normalized recursively"
        );
        assert_eq!(
            cslots[12]["content"]["elements"][4]["json_schema"]["$defs"]["NonEmptyObj"]
                ["additionalProperties"],
            value!(true),
            "$ref NonEmptyObj normalized recursively"
        );
        assert_eq!(
            cslots[13]["content"]["elements"][4]["json_schema"]["items"],
            value!(true),
            "prefixItems with minItems > len gets items: true"
        );
        assert_eq!(
            cslots[14]["content"]["elements"][3]["type"], "any_text",
            "control char in object key falls back to any_text"
        );

        let edge = formats::seed_oss()
            .grammar(
                &[tool(
                    "edge",
                    value!({
                        "type": "object",
                        "properties": {
                            "nested_open_arr": {
                                "type": "object",
                                "properties": {"xs": {"type": "array"}},
                                "required": ["xs"],
                            },
                            "merged_ref": {
                                "$ref": "#/$defs/BaseObj",
                                "required": ["b"],
                                "minProperties": 3,
                                "maxProperties": 4,
                                "additionalProperties": false,
                                "properties": {"b": {"type": "string"}},
                            },
                            "conflict_ref": {"$ref": "#/$defs/BaseObj", "type": "array"},
                            "cyclic_sib": {"$ref": "#/$defs/CycSib", "minProperties": 1},
                            "dangling_hop": {"$ref": "#/$defs/Dangling"},
                            "tuple_ok": {"type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "minItems": 1},
                            "obj_min2": {"type": "object", "properties": {"a": {"type": "string"}}, "minProperties": 2},
                            "nested_min": {
                                "type": "object",
                                "properties": {"a": {"type": "array", "minItems": 1}},
                                "additionalProperties": {"type": "string"},
                            },
                            "marker_enum": {"type": "array", "items": {"type": "string", "enum": ["ok", "x<parameter=y"]}},
                            "marker_pat": {"type": "object", "properties": {"s": {"type": "string", "pattern": "a</parameter>b"}}},
                            "ctrl_const": {"type": "array", "items": {"type": "string", "const": "a\tb"}},
                        },
                        "$defs": {
                            "BaseObj": {
                                "type": "object",
                                "properties": {"a": {"type": "string"}},
                                "required": ["a"],
                                "minProperties": 1,
                                "maxProperties": 6,
                                "additionalProperties": true,
                            },
                            "CycSib": {
                                "type": "object",
                                "properties": {"next": {"$ref": "#/$defs/CycSib", "minProperties": 1}},
                            },
                            "Dangling": {"type": "array", "items": {"$ref": "#/$defs/Missing"}},
                        },
                    }),
                )],
                false,
                false,
            )
            .expect("edge grammar");
        assert!(edge.check().is_ok());
        assert!(edge.clone().in_older_vocabulary().check().is_ok());
        let eslots = edge.payload()["format"]["tags"][0]["content"]["elements"]
            .as_array()
            .expect("eleven edge slots")
            .clone();
        assert_eq!(
            eslots[0]["content"]["elements"][4]["content"]["elements"][0]["elements"][1]["begin"],
            "[",
            "nested open array uses Python list tag"
        );
        let merged = &eslots[1]["content"]["elements"][4]["json_schema"];
        assert_eq!(merged["required"], value!(["a", "b"]));
        assert_eq!(merged["minProperties"], value!(3));
        assert_eq!(merged["maxProperties"], value!(4));
        assert_eq!(merged["additionalProperties"], value!(false));
        assert!(merged["properties"].get("a").is_some() && merged["properties"].get("b").is_some());
        assert_eq!(eslots[2]["content"]["elements"][3]["type"], "any_text");
        assert_eq!(eslots[3]["content"]["elements"][3]["type"], "any_text");
        assert_eq!(eslots[4]["content"]["elements"][3]["type"], "any_text");
        assert!(
            eslots[5]["content"]["elements"][4]["json_schema"]
                .get("items")
                .is_none(),
            "prefixItems with minItems <= len does not insert items: true"
        );
        assert_eq!(
            eslots[6]["content"]["elements"][4]["json_schema"]["additionalProperties"],
            value!(true)
        );
        assert_eq!(
            eslots[7]["content"]["elements"][4]["json_schema"]["properties"]["a"]["items"],
            value!(true)
        );
        assert_eq!(eslots[8]["content"]["elements"][3]["type"], "any_text");
        assert_eq!(eslots[9]["content"]["elements"][3]["type"], "any_text");
        assert_eq!(eslots[10]["content"]["elements"][3]["type"], "any_text");

        let hop_tool = tool(
            "hop",
            value!({
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/H1"}},
                "$defs": {"H1": {"$ref": "#/$defs/H2"}, "H2": {"type": "array", "items": {"type": "integer"}}},
            }),
        );
        let qwen_hop = formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
            .grammar(&[hop_tool], false, false)
            .expect("qwen hop")
            .payload();
        assert_eq!(
            qwen_hop["format"]["tags"][0]["content"]["elements"][0]["content"]["elements"][3]
                ["type"],
            "any_text",
            "Spelling::Json multi-hop $ref behavior stays unchanged"
        );

        let mut deep110 = value!({"type": "integer", "multipleOf": 2});
        for _ in 0..110 {
            deep110 = value!({"type": "array", "items": deep110});
        }
        let deep_tool = tool(
            "forecast",
            value!({"type": "object", "properties": {"x": deep110}, "required": ["x"]}),
        );
        for reasoning_open in [false, true] {
            let deep_g = formats::seed_oss()
                .grammar(std::slice::from_ref(&deep_tool), true, reasoning_open)
                .expect("a grammar");
            for text in [
                deep_g.payload_text(),
                deep_g.in_older_vocabulary().payload_text(),
            ] {
                let parsed: Value = serde_json::from_str(&text)
                    .expect("110-nested Seed-OSS payload stays within serde_json 128 depth limit");
                assert!(
                    parsed.to_string().contains(r#""multipleOf":2"#),
                    "flat JSON fallback preserves multipleOf for refusal checks"
                );
            }
        }
        let mut deep125 = value!({"type": "integer"});
        for _ in 0..125 {
            deep125 = value!({"type": "array", "items": deep125});
        }
        let deep125_g = formats::seed_oss()
            .grammar(
                &[tool(
                    "deep125",
                    value!({"type": "object", "properties": {"x": deep125}, "required": ["x"]}),
                )],
                true,
                false,
            )
            .expect("deep125 grammar");
        let parsed125: Value = serde_json::from_str(&deep125_g.payload_text())
            .expect("125-nested Seed-OSS payload falls back to any_text under serde_json cap");
        let parsed125_str = parsed125.to_string();
        assert!(
            parsed125_str.contains(r#""type":"any_text""#)
                && !parsed125_str.contains(r#""type":"json_schema""#),
            "125-nested Seed-OSS payload falls back to any_text: {parsed125_str}"
        );

        let mut cyc_props = serde_json::Map::new();
        cyc_props.insert("val".to_string(), value!({"type": "string"}));
        for at in 0..4 {
            cyc_props.insert(format!("b{at}"), value!({"$ref": "#/$defs/Node"}));
        }
        let cyclic = value!({
            "type": "object",
            "$defs": {"Node": {"type": "object", "properties": cyc_props}},
            "properties": {"root": {"$ref": "#/$defs/Node"}},
            "required": ["root"],
        });
        let fan_level = |next: Option<&str>| {
            let mut props = serde_json::Map::new();
            for at in 0..12 {
                props.insert(
                    format!("k{at}"),
                    next.map_or_else(
                        || value!({"type": "string"}),
                        |target| value!({"$ref": format!("#/$defs/{target}")}),
                    ),
                );
            }
            value!({"type": "object", "properties": props})
        };
        let fan12 = value!({
            "type": "object",
            "$defs": {
                "L1": fan_level(Some("L2")),
                "L2": fan_level(Some("L3")),
                "L3": fan_level(Some("L4")),
                "L4": fan_level(None),
            },
            "properties": {"a": {"$ref": "#/$defs/L1"}},
            "required": ["a"],
        });
        let mut req37_props = serde_json::Map::new();
        for at in 0..36 {
            req37_props.insert(format!("o{at}"), value!({"type": "string"}));
        }
        req37_props.insert("must".to_string(), value!({"type": "string"}));
        let req37 = value!({
            "type": "object",
            "properties": {"box": {
                "type": "object",
                "properties": req37_props,
                "required": ["must"],
                "additionalProperties": false,
            }},
            "required": ["box"],
        });
        let mut wide_tool_props = serde_json::Map::new();
        let big_str = "x".repeat(20 * 1024);
        for at in 0..8 {
            wide_tool_props.insert(
                format!("p{at}"),
                value!({"type": "object", "properties": {"s": {"type": "string", "const": big_str}}}),
            );
        }
        let shared_budget = value!({"type": "object", "properties": wide_tool_props});
        for (name, schema, max_bytes) in [
            ("cyclic_4", cyclic, 512 * 1024),
            ("fan_12", fan12, 512 * 1024),
            ("req37", req37, 512 * 1024),
            ("shared_budget", shared_budget, 128 * 1024),
        ] {
            let grammar = formats::seed_oss()
                .grammar(&[tool("f", schema)], true, false)
                .expect("a grammar");
            assert!(grammar.check().is_ok(), "{name}");
            assert!(
                grammar.clone().in_older_vocabulary().check().is_ok(),
                "{name}"
            );
            assert!(
                grammar.nodes() <= 3 * schema::NODES,
                "{name}: {} nodes",
                grammar.nodes()
            );
            assert!(
                grammar.payload_len() < max_bytes,
                "{name}: {} bytes >= {max_bytes}",
                grammar.payload_len()
            );
        }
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
        let single = &one["format"]["tags"][0]["content"]["elements"][1];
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
            parsed["format"]["tags"][0]["content"]["elements"][1]["begin"],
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
        assert_eq!(payload["format"]["elements"][3]["type"], "plus");
    }
}
