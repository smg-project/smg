//! Keyed arguments written from the table's own tags, for the spellings the engines' `glm_xml`
//! style does not write: Ling's, with the template's newline after the call's name, after each
//! `</arg_key>` and before `</tool_call>`; GLM 4.5 and 4.6's, with it after the name, after each
//! `</arg_key>` and after each `</arg_value>`; K2-Horizon's, the same under `ifm|`-prefixed tags
//! with the block's newline before each call and before its close; LongCat's, the same under
//! `longcat_`-prefixed tags with no block; Hy4's, every tag suffixed `:opensource` and the calls
//! in a block; and Hy V3's, K2-Horizon's newlines under the plain tags with `<tool_sep>` after
//! the name. GLM 4.7's and IQuest's compact spelling keeps the `glm_xml` style, the shape the
//! gateway writes for it today.
//!
//! A call is the call's opener and the tool's name, then one `<arg_key>` and `<arg_value>` pair per
//! property of the tool's schema, in the schema's order, each optional unless the schema requires
//! it, then the call's close, with the spelling's newline where the template writes one. The key
//! is the property's name; the value follows the property's type as the templates write it (a
//! string as it is, everything else as JSON, which [`shape`] pins); a property without a type, or
//! a schema without properties, takes any text up to the value's close. When the calls sit in a
//! block, the block's ways in frame one or more calls, as Kimi K3's do.
//!
//! [`shape`]: crate::shape

use std::sync::Arc;

use openai_protocol::common::Tool;
use serde_json::Value;

use super::{calls, CallMarkers, Count, Grammar, Tag, WayIn};
use crate::{format::Whitespace, tagged::keyed::Tags};

/// The calls for `tools`: in a block, the block's ways in around one or more calls (one, when
/// `count` asks for one); without one, one tag per tool, triggered by the call's opener.
pub(super) fn calls(
    markers: &CallMarkers<'_>,
    ways_in: &[WayIn<'_>],
    tags: &Tags,
    tools: &[&Tool],
    count: Count<'_>,
) -> Grammar {
    let ends = Ends {
        value_close: tags.value_close,
        call_exits: &markers.call_exits,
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
    // The block's own newlines, where the template writes them: before each call and before the
    // block's close (K2-Horizon); Hy4's block writes none.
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

/// Keyed arguments in the compact spelling (GLM 4.7 and later, IQuest): each call is the call
/// opener and the tool's name, the schema written in the engines' `glm_xml` style (`<arg_key>`
/// and `<arg_value>` pairs with nothing between them), and the call's close; the shape
/// xgrammar's built-in GLM tag has and the gateway's older parser writes. The style ends a value
/// at `</arg_value>` alone, so the schema excludes what else ends one ([`Ends`]): the terminals
/// the table has a row for out of the arguments state, which the engine takes inside a value too.
/// Without them a value the tag let hold `</tool_call>` was read as a call cut there, and a quoted
/// `<tool_call>` after it as a call the tag never allowed. Ling's and Hy4's spellings are not this
/// one, and are written from their own tags instead ([`calls()`]).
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

/// What ends a value: its own closing tag, and the terminals the table has a row for out of the
/// arguments state, which the engine takes wherever they stand inside a call: the call's close,
/// its opener where a new call ends the one open (Ling), the block's close where it ends a call
/// (DSML's does, Hy4's does not).
struct Ends<'a> {
    value_close: &'a str,
    call_exits: &'a [&'a str],
}

impl Ends<'_> {
    /// A value written as it is: any text up to one of the ends.
    fn text(&self) -> Grammar {
        let mut excludes = vec![self.value_close.to_string()];
        excludes.extend(self.call_exits.iter().map(|exit| exit.to_string()));
        Grammar::AnyText { excludes }
    }
}

/// One call as its three parts: the opener with the name, the text the spelling writes after the
/// name (Hy V3's `<tool_sep>`) and its newline, the arguments, and the newline the spelling writes
/// before the close with the close.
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

/// The arguments the tool's schema asks for: one pair per property, in the schema's order, each
/// optional unless required; any pairs at all for a schema without properties.
fn arguments(tags: &Tags, ends: &Ends<'_>, parameters: &Value) -> Grammar {
    calls::arguments(
        parameters,
        || ends.text(),
        |key, value| argument(tags, key, value),
        || any_argument(tags, ends),
    )
}

/// One pair: the key between its tags, the newline the spelling writes after the key, the value
/// between its tags, and the newline the spelling writes after the value.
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

/// A pair with any key and any value.
fn any_argument(tags: &Tags, ends: &Ends<'_>) -> Grammar {
    let key = Grammar::AnyText {
        excludes: vec![tags.key_close.to_string()],
    };
    argument(tags, key, ends.text())
}

#[cfg(test)]
mod tests {
    use serde_json::json as value;

    use crate::{
        formats,
        testing::{tool, weather_tools},
    };

    /// The tags of the calls of a required turn on a table that says the text its template writes
    /// between two calls: the calls repeat, that text allowed after each.
    fn required_calls(payload: &serde_json::Value) -> &[serde_json::Value] {
        payload["format"]["content"]["elements"][0]["elements"]
            .as_array()
            .expect("the calls' tags")
    }

    #[test]
    fn ling_writes_each_call_with_the_templates_newlines() {
        // Ling's template: `<tool_call>` and the name, a newline, then per argument `<arg_key>`,
        // the key, `</arg_key>`, a newline, `<arg_value>`, the value, `</arg_value>`, and after the
        // last a newline and `</tool_call>`; a string as it is, the rest as JSON.
        let payload = formats::ling()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        // What ends a value is what the table's rows leave the call on: its close, and a new call's
        // opener, which ends the one open.
        let text = value!({
            "type": "any_text",
            "excludes": ["</arg_value>", "</tool_call>", "<tool_call>"],
        });
        let days =
            value!({"type": "json_schema", "json_schema": {"type": "integer", "minimum": 1}});
        // The table says the newline its template writes between two calls: required calls repeat
        // with that newline allowed after each, and no other text.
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
                            {"type": "any_text", "excludes": ["</arg_key>"]},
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
        // The template writes the newline after the name and the one before `</tool_call>`
        // whether or not an argument comes between, and nothing between two pairs: every one of
        // the 259 zero-argument calls in ling-3.0-flash's recorded parse sets reads
        // `<tool_call>NAME\n\n</tool_call>`, and its pairs read `</arg_value><arg_key>`.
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
        // GLM 4.6's template writes the newline after each `</arg_value>` and none of its own
        // before `</tool_call>`: in glm-4.6's recorded parse sets, 280 of 280 zero-argument calls
        // read `<tool_call>NAME\n</tool_call>`, 23,167 of 23,167 pairs are followed by
        // `\n<arg_key>`, and 19,254 of 19,254 last pairs by `\n</tool_call>`.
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
        // A call without arguments: the name's newline, then the close.
        let written = format!(
            "{}{}",
            tags[1]["begin"].as_str().expect("begin"),
            tags[1]["end"].as_str().expect("end")
        );
        assert_eq!(written, "<tool_call>ping\n</tool_call>");
    }

    #[test]
    fn longcat_writes_glm4s_newlines_under_its_prefixed_tags_with_no_block() {
        // LongCat's template writes GLM 4.6's newlines under `longcat_`-prefixed tags, each call
        // bare: in longcat-2.5's recorded parse sets, 18 of 18 calls read
        // `<longcat_tool_call>NAME\n`, 28 of 28 pairs `</longcat_arg_key>\n<longcat_arg_value>`
        // and `</longcat_arg_value>\n`, and the one without arguments
        // `<longcat_tool_call>NAME\n</longcat_tool_call>`.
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
        // A call without arguments: the name's newline, then the close; no block around it.
        let written = format!(
            "{}{}",
            tags[1]["begin"].as_str().expect("begin"),
            tags[1]["end"].as_str().expect("end")
        );
        assert_eq!(written, "<longcat_tool_call>ping\n</longcat_tool_call>");
    }

    #[test]
    fn k2_horizon_writes_its_block_with_a_newline_before_each_call_and_before_the_close() {
        // K2-Horizon's template writes `<ifm|tool_calls>`, then each call after a newline, then a
        // newline and `</ifm|tool_calls>`; every one of the recorded sets' 1,935 block openings,
        // 1,250 call-to-call joins and 1,935 block closings reads so. The block holds one call or
        // more, each GLM 4.6's pair spelling under the `ifm|` tags, and a zero-argument call is its
        // name and a newline.
        let payload = formats::k2_horizon()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        // Its layout says the text between two calls, so a required turn takes the blocks alone,
        // back to back: the tag has no trigger, and no words stand after a block.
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
        // With the thought open, the block of a required turn follows a prefix that excludes the
        // call tags and, the call being owed, the thought's close, which stands behind it once or
        // not at all.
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
        // The layout says the text between two calls, so behind the close too the blocks stand
        // back to back, with no trigger and no free text between them.
        assert_eq!(parts[2]["type"], "tags_with_separator");
        assert_eq!(parts[2]["separator"], "");
        assert_eq!(parts[2]["tags"][0]["begin"], "<ifm|tool_calls>");
    }

    #[test]
    fn hy4_with_the_reasoning_open_takes_the_prefix_and_its_one_way_in() {
        // Hy4's prompt opens the thought, so this is the path it takes most: the prefix is free
        // text that can write none of the four call terminals nor the four suffixed tags, the
        // thought's opener allowed, and nothing owed at its end; the call being owed, the
        // thought's close leaves the text and follows it once or not at all, so the model may
        // close it where the engine runs the grammar from the first token and the block follows
        // that close at once; the block has its one way in, from content, with no close of its
        // own before the opener.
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
        // The layout says the text between two calls, so the blocks stand back to back with no
        // trigger and no free text between them.
        let block = &payload["format"]["elements"][2];
        assert_eq!(block["type"], "tags_with_separator");
        assert_eq!(block["separator"], "");
        assert_eq!(block["tags"][0]["begin"], "<tool_calls:opensource>");
        assert_eq!(block["at_least_one"], true);
    }

    #[test]
    fn hy_v3_writes_the_separator_after_the_name_and_k2_horizons_newlines() {
        // Hy V3's template writes `<tool_calls>`, each call after a newline as `<tool_call>`, the
        // name, `<tool_sep>` and a newline, GLM 4.6's pairs and `</tool_call>`, then a newline and
        // `</tool_calls>` (every call of hy-memory-30b-a3b's recorded parse sets); a zero-argument
        // call is its name, the separator and the newline.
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
        // The separator is no tag: the prefix before the block excludes the block's markers, the
        // four tags and, the call being owed, the thought's close behind them, and nothing else.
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
            .grammar(&weather_tools(), false, true)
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
            ])
        );
        assert_eq!(payload["format"]["elements"][1]["at_least_one"], false);
    }

    #[test]
    fn hy4_writes_its_block_and_its_suffixed_tags_with_nothing_between() {
        // Hy4's template writes the block, each call and each pair back to back, every tag
        // suffixed; the block is entered from content alone, so it has one way in. Its layout
        // says the text between two calls, so a required turn takes the blocks alone, back to
        // back: the tag has no trigger, and no words stand after a block.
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
        // Hy4's table leaves a call on its close alone (no row from the call on the next call's
        // opener or the block's close), so nothing else ends a value.
        assert_eq!(
            city[3],
            value!({"type": "any_text", "excludes": [
                "</arg_value:opensource>",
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
    fn a_compact_value_holds_nothing_that_ends_the_call() {
        // The engine ends a call at the table's call terminals wherever they stand, a value
        // included (`docs/engine.md`), so every value's text excludes them, as the tags written
        // from the table's own tags exclude them (`Ends`): the call's close, and its opener, which
        // ends the call open and starts the next. A value the tag let hold `</tool_call>` was read
        // as the call cut there, and a quoted `<tool_call>` after it as a second call.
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
