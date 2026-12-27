//! DeepSeek V4.1: reasoning between `<think>` and `</think>`, the calls of one turn between
//! `<｜DSML｜ calls>` and `</｜DSML｜ calls>`, each call between `<｜DSML｜ invoke name="…">` and
//! `</｜DSML｜ invoke>`, an invoke written outside a block a call too, as the serving engines' own
//! parsers read it, everything else content. The design's section 4 example, as recorded for
//! `deepseek-ai/DeepSeek-V4.1-Flash`.
//!
//! The block's opener is spelled as the family's reference parser spells it: the blank line the
//! template writes before the block and the tag, `\n\n<｜DSML｜ calls>`, so the blank line
//! leaves with the tag wherever the block opens, after a text preamble, after the thought's
//! close, or at the turn's start, and the content ends where the model's text does. The tag alone
//! opens the block too, for a block the model writes without the blank line.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::attributed::Tags,
};

/// The DeepSeek V4.1 table.
pub fn deepseek_v4_1() -> Format {
    Format::new("deepseek_v4.1")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("calls_open", "<｜DSML｜ calls>")
        // The opener with the blank line the template writes before the block (the syntax's
        // `before_block`), the spelling the reference parser looks for: the scanner takes the
        // longer marker where the blank line stands, and holds a newline that may begin it, so a
        // stream reads as the whole does. Its rows come after the bare opener's, which the
        // structural tags derive the block's opener from.
        .terminal("separated_calls_open", "\n\n<｜DSML｜ calls>")
        .terminal("calls_close", "</｜DSML｜ calls>")
        .terminal("invoke_open", "<｜DSML｜ invoke name=\"")
        .terminal("invoke_close", Tags::DSML.invoke_close)
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Wrapper)
        .state("invoke", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "calls_open", "calls")
        .transition("reasoning", "calls_open", "calls")
        .transition("content", "separated_calls_open", "calls")
        .transition("reasoning", "separated_calls_open", "calls")
        .transition("calls", "invoke_open", "invoke")
        // An invoke the model writes outside a block is the call, as the serving engines' own
        // parsers for the family read it (their machines start a call at the invoke's opener from
        // the content as from the block); before this row the table kept such an invoke as
        // content, its two tags counted as markers out of place, and the call was lost. The
        // close leads into the block's wrapping state, as a block's invoke's does, so a second
        // bare invoke is the next call and prose after a bare call is text between calls; a
        // block opener met there is wrapping, as it is to the engines' machines, so a call the
        // model writes bare and then again inside a block is two calls and no markup.
        .transition("content", "invoke_open", "invoke")
        .transition("calls", "calls_open", "calls")
        .transition("calls", "separated_calls_open", "calls")
        .transition("invoke", "invoke_close", "calls")
        .transition("invoke", "invoke_open", "invoke")
        .transition("invoke", "calls_close", "content")
        .transition("calls", "calls_close", "content")
        .calls(CallSyntax::Attributed(Tags::DSML))
        .opens_turn("<｜Assistant｜>")
        // The model writes a tag it quotes in ordinary tokens: `<`, `think`, `>`.
        .reads_markers_by_token(&["<think>", "</think>", "｜DSML｜"])
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        ids::CallIds,
        testing::{
            a_call_terminal_ends_an_invoke_whose_arguments_are_json,
            an_invoke_outside_a_block_reads_as_the_engines_do,
            an_invoke_whose_arguments_are_json_reads_as_the_engines_do, arguments_of, bytes, calls,
            content, dropped, malformed, reasoning, weather_tools,
        },
    };

    fn ids() -> CallIds {
        CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex")
    }
    use crate::{
        engine::Engine,
        event::{DropReason, Event, Events, Text},
        input::{EngineFinish, Input, TokenSpan},
        parser::Parser,
        Declared,
    };

    /// A recorded output, qwen-style spacing and all: an empty thought, two invokes, a string and
    /// a JSON value.
    const OUTPUT: &str = concat!(
        "</think>\n\n<｜DSML｜ calls>\n",
        "<｜DSML｜ invoke name=\"ChaDri_change_drink\">\n",
        "<｜DSML｜ parameter name=\"drink_id\" string=\"true\">latte</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"new_preferences\" string=\"false\">",
        "{\"size\": \"large\", \"temperature\": \"hot\"}</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n",
        "<｜DSML｜ invoke name=\"get_stock_price\">\n\n</｜DSML｜ invoke>\n",
        "</｜DSML｜ calls>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        let mut parser =
            Engine::with_call_ids(Arc::new(deepseek_v4_1()), Declared::default(), ids());
        let mut out = Events::new();
        parser
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");
        for piece in pieces {
            parser
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: piece,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("delta");
        }
        parser
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("end");
        out.into_owned().drain()
    }

    #[test]
    fn dsml_tag_whitespace_keeps_valid_arguments_and_all_source_bytes() {
        for invoke_space in ["", " ", "  ", "\t", "\n"] {
            for attribute_space in ["", " ", "  ", "\t", "\n"] {
                let text = format!(
                    "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\"{invoke_space}>\n<｜DSML｜ parameter name=\"message\" string=\"true\"{attribute_space}>fixture</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"count\"  string=\"false\"{attribute_space}>2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
                );
                let cuts: Vec<usize> = text
                    .char_indices()
                    .map(|(i, _)| i)
                    .chain([text.len()])
                    .collect();
                for split in cuts {
                    let events = run("<｜Assistant｜><think>", &[&text[..split], &text[split..]]);
                    assert_eq!(bytes(&events), text);
                    assert_eq!(
                        arguments_of(&events, 0),
                        r#"{"message": "fixture", "count": 2}"#
                    );
                    assert!(
                        !events.iter().any(|e| matches!(e, Event::Malformed { .. })),
                        "{invoke_space:?} {attribute_space:?} {split}: {events:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn dsml_non_whitespace_tag_tails_still_refuse_the_call() {
        let text = "</think><｜DSML｜ calls><｜DSML｜ invoke name=\"f\"xx><｜DSML｜ parameter name=\"value\" string=\"true\">fixture</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let events = run("<｜Assistant｜><think>", &[text]);
        assert_eq!(bytes(&events), text);
        assert!(events.iter().any(|e| matches!(
            e,
            Event::Malformed {
                why: crate::MalformedReason::TagTail,
                ..
            }
        )));
        assert!(serde_json::from_str::<serde_json::Value>(&arguments_of(&events, 0)).is_err());
        let missing_separator = "</think><｜DSML｜ calls><｜DSML｜ invoke name=\"f\"><｜DSML｜ parameter name=\"value\"string=\"true\">fixture</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        let events = run("<｜Assistant｜><think>", &[missing_separator]);
        assert_eq!(bytes(&events), missing_separator);
        assert!(events.iter().any(|e| matches!(
            e,
            Event::Malformed {
                why: crate::MalformedReason::TagTail,
                ..
            }
        )));
        assert!(serde_json::from_str::<serde_json::Value>(&arguments_of(&events, 0)).is_err());
    }

    #[test]
    fn a_recorded_output_gives_its_two_calls_with_their_types_and_every_byte() {
        let events = run("<｜Assistant｜><think>", &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                dropped("</think>"),
                Event::ReasoningEnd,
                // The template's blank line before the block is the opener's: one marker.
                dropped("\n\n<｜DSML｜ calls>"),
            ]
        );
        assert_eq!(
            events[4],
            dropped("\n"),
            "the wrapping before the first invoke"
        );
        assert_eq!(events[5], dropped("<｜DSML｜ invoke name=\""));
        assert_eq!(
            events[6],
            Event::ToolCallStart {
                index: 0,
                id: ids().id(0),
                name: "ChaDri_change_drink".into(),
                source: Text::uncounted("ChaDri_change_drink\">"),
            }
        );
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temperature": "hot"}}"#
        );
        assert_eq!(arguments_of(&events, 1), "{}");
        let ends: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { source, .. } => Some(&*source.text),
                _ => None,
            })
            .collect();
        assert_eq!(ends, ["</｜DSML｜ invoke>", "</｜DSML｜ invoke>"]);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    #[test]
    fn a_string_value_streams_as_it_arrives_and_a_json_value_is_written_at_its_close() {
        let pieces = [
            "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Par",
            "is</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">1",
            "2</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
        ];
        let events = run("<think>", &pieces);
        let fragments: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(
            fragments,
            ["{\"city\": \"", "Par", "is", "\"", ", \"n\": 12", "}"]
        );
        assert_eq!(bytes(&events), pieces.concat());
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let whole = run("<think>", &[OUTPUT]);
        let whole_arguments = (arguments_of(&whole, 0), arguments_of(&whole, 1));
        for cut in 1..OUTPUT.len() {
            if !OUTPUT.is_char_boundary(cut) {
                continue;
            }
            let events = run("<think>", &[&OUTPUT[..cut], &OUTPUT[cut..]]);
            assert_eq!(bytes(&events), OUTPUT, "cut at {cut}");
            assert_eq!(
                (arguments_of(&events, 0), arguments_of(&events, 1)),
                whole_arguments,
                "cut at {cut}"
            );
            assert!(
                matches!(events.last(), Some(Event::Finish { tool_calls: 2, .. })),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn a_stream_cut_inside_an_invoke_ends_the_call_with_its_arguments_cut() {
        let output = concat!(
            "</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
            "<｜DSML｜ parameter name=\"x\" string=\"false\">1"
        );
        // The model's own end of output there ends the call as its closing tag would: the value
        // held for its close is refused, and no close is made up for a call the syntax refused
        // bytes in, so no word says the stop closed it.
        let stopped = run("<think>", &[output]);
        assert_eq!(arguments_of(&stopped, 0), "");
        assert!(!stopped.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: crate::event::MalformedReason::OpenAtTheStop,
                ..
            }
        )));
        // Cut by the token limit, nothing closes.
        let events = crate::testing::drive_to(
            &mut Engine::with_call_ids(Arc::new(deepseek_v4_1()), Declared::default(), ids()),
            "<think>",
            &[output],
            EngineFinish::Length,
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: crate::event::MalformedReason::UnterminatedRegion,
                ..
            }
        )));
        // The call ends, with no bytes of its own, as every assembler ends a started call at the
        // end of the stream; its arguments stay cut, the value as written, `{` without its `}`.
        assert_eq!(arguments_of(&events, 0), r#"{"x": 1"#);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { index: 0, source, .. } if source.text.is_empty()
        )));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    /// A call the token limit cut, the shape of a tool request whose `max_tokens` is below the
    /// call's length: inside a `string="true"` value and inside a `string="false"` object. The
    /// call's arguments are the prefix as the model wrote it, the cut member's key and bytes
    /// included; nothing of the call reaches a chat client as content (no `Malformed` text, the
    /// tag the cut member came in is the fragment's source); the one word before the call's end
    /// says the arguments are no whole value; and the finish is the engine's `length`, whole, a
    /// character at a time and at every two-way cut.
    #[test]
    fn a_call_the_token_limit_cut_keeps_its_bytes_as_its_arguments_and_nothing_as_content() {
        use crate::{
            event::{FinishReason, MalformedReason},
            testing::{drive_to, the_same_at_every_cut},
        };
        let invoke = concat!(
            "</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ChaDri_change_drink\">\n",
            "<｜DSML｜ parameter name=\"drink_id\" string=\"true\">latte</｜DSML｜ parameter>\n"
        );
        for (tail, arguments) in [
            (
                "<｜DSML｜ parameter name=\"size\" string=\"true\">lar",
                r#"{"drink_id": "latte", "size": "lar"#,
            ),
            (
                "<｜DSML｜ parameter name=\"new_preferences\" string=\"false\">{\"size\": \"large\", \"temp",
                r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temp"#,
            ),
        ] {
            let output = format!("{invoke}{tail}");
            let read = |pieces: &[&str]| {
                drive_to(
                    &mut Engine::with_call_ids(
                        Arc::new(deepseek_v4_1()),
                        Declared::default(),
                        ids(),
                    ),
                    "<think>",
                    pieces,
                    EngineFinish::Length,
                )
            };
            let said = the_same_at_every_cut(read, &output);
            assert_eq!(
                said.calls,
                vec![("ChaDri_change_drink".to_string(), arguments.to_string())],
                "{tail:?}"
            );
            assert_eq!(said.finish, Some((FinishReason::Length, 1)), "{tail:?}");
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{tail:?}");
            let shown: String = events
                .iter()
                .filter_map(|event| match event {
                    Event::Content(text) | Event::Malformed { text, .. } => Some(&*text.text),
                    _ => None,
                })
                .collect();
            assert_eq!(shown, "", "nothing of the call is content: {events:?}");
            assert!(
                matches!(
                    &events[events.len() - 3..],
                    [
                        Event::Malformed { text, why: MalformedReason::UnterminatedRegion },
                        Event::ToolCallEnd { source, .. },
                        Event::Finish { .. },
                    ] if text.text.is_empty() && source.text.is_empty()
                ),
                "{tail:?}: {events:?}"
            );
        }
    }

    /// A call the token limit cut inside a string value's closing tag, the shapes one tool
    /// request recorded with `max_tokens` below the call's length as the cut walked through the
    /// tag: the arguments are the prefix as the model wrote it, up to the value's last byte and
    /// nothing of the tag (`"KRW`, `"JFK`; the tag's start leaves as wrapping after the call's
    /// end), the preamble is the content and nothing of the call is, the finish is the engine's
    /// `length`, and the shapes recorded around it (a cut inside the value, after a complete
    /// member inside the next parameter's tag) read as before; whole, a character at a time and
    /// at every two-way cut. Before this the tag's bytes rode inside the value,
    /// `"from_currency": "KRW</｜DSML｜ parameter`.
    #[test]
    fn a_call_the_token_limit_cut_inside_a_string_values_closing_tag_keeps_the_value_not_the_tag() {
        use crate::{
            event::{DropReason, FinishReason, MalformedReason},
            testing::{drive_to, the_same_at_every_cut},
        };
        let currency = (
            "I'll convert 2,500 South Korean Won to Vietnamese Dong for you.",
            concat!(
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"convert_currency\">\n",
                "<｜DSML｜ parameter name=\"amount\" string=\"false\">2500</｜DSML｜ parameter>\n",
                "<｜DSML｜ parameter name=\"from_currency\" string=\"true\">KRW"
            ),
            "convert_currency",
        );
        let flights = (
            "I'll search for flights from CDG to JFK on that date for 3 passengers.",
            concat!(
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search_flights\">\n",
                "<｜DSML｜ parameter name=\"origin\" string=\"true\">CDG</｜DSML｜ parameter>\n",
                "<｜DSML｜ parameter name=\"destination\" string=\"true\">JFK"
            ),
            "search_flights",
        );
        // A recorded request's preamble and call up to the value, its function's name; the tail
        // after the value; the arguments; the wrapping dropped after the call started.
        type Case<'a> = (
            &'a (&'a str, &'a str, &'a str),
            &'a str,
            &'a str,
            &'a [&'a str],
        );
        let cases: [Case; 5] = [
            // Inside the closing tag: after its word, and right after its sentinel.
            (
                &currency,
                "</｜DSML｜ parameter",
                r#"{"amount": 2500, "from_currency": "KRW"#,
                &["</｜DSML｜ parameter"],
            ),
            (
                &flights,
                "</｜DSML｜",
                r#"{"origin": "CDG", "destination": "JFK"#,
                &["</｜DSML｜"],
            ),
            // Inside the value.
            (
                &flights,
                "",
                r#"{"origin": "CDG", "destination": "JFK"#,
                &[],
            ),
            // After the closing tag, inside the next parameter's tag: the member whole, the tag
            // the end cut short and the newline before it as wrapping, before the call's end.
            (
                &currency,
                "</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"to_",
                r#"{"amount": 2500, "from_currency": "KRW""#,
                &["\n<｜DSML｜ parameter name=\"to_"],
            ),
            (
                &flights,
                "</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"stops\" string=\"false\"",
                r#"{"origin": "CDG", "destination": "JFK""#,
                &["\n<｜DSML｜ parameter name=\"stops\" string=\"false\""],
            ),
        ];
        for ((preamble, call, name), tail, arguments, wrapping) in cases {
            let output = format!("</think>{preamble}\n\n{call}{tail}");
            let read = |pieces: &[&str]| {
                drive_to(
                    &mut Engine::with_call_ids(
                        Arc::new(deepseek_v4_1()),
                        Declared::default(),
                        ids(),
                    ),
                    "<think>",
                    pieces,
                    EngineFinish::Length,
                )
            };
            let said = the_same_at_every_cut(read, &output);
            assert_eq!(
                said.calls,
                vec![(name.to_string(), arguments.to_string())],
                "{tail:?}"
            );
            assert_eq!(said.finish, Some((FinishReason::Length, 1)), "{tail:?}");
            assert_eq!(said.content, *preamble, "{tail:?}");
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{tail:?}");
            let shown: String = events
                .iter()
                .filter_map(|event| match event {
                    Event::Content(text) | Event::Malformed { text, .. } => Some(&*text.text),
                    _ => None,
                })
                .collect();
            assert_eq!(
                shown, *preamble,
                "nothing of the call is content: {events:?}"
            );
            let wrapping_after_the_start: Vec<&str> = events
                .iter()
                .skip_while(|event| !matches!(event, Event::ToolCallStart { .. }))
                .filter_map(|event| match event {
                    Event::Dropped {
                        text,
                        why: DropReason::Wrapper,
                    } => Some(&*text.text),
                    _ => None,
                })
                .collect();
            assert_eq!(wrapping_after_the_start, wrapping, "{tail:?}: {events:?}");
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    Event::Malformed { text, why: MalformedReason::UnterminatedRegion }
                        if text.text.is_empty()
                )),
                "{tail:?}: {events:?}"
            );
        }
    }

    #[test]
    fn a_calls_block_inside_the_thought_ends_it_and_a_second_invoke_ends_the_first() {
        let output = concat!(
            "Let me call.<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
            "<｜DSML｜ parameter name=\"a\" string=\"true\">x</｜DSML｜ parameter>\n",
            "<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let events = run("<think>", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("Let me call.")),
                dropped("<｜DSML｜ calls>"),
                Event::ReasoningEnd,
            ]
        );
        assert_eq!(arguments_of(&events, 0), r#"{"a": "x"}"#);
        assert_eq!(arguments_of(&events, 1), "{}");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    #[test]
    fn the_blocks_close_ends_an_invoke_left_open_and_the_prose_after_it_stays() {
        let output = concat!(
            "</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
            "<｜DSML｜ parameter name=\"a\" string=\"true\">x</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>\nThe weather is sunny."
        );
        let events = run("<think>", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(arguments_of(&events, 0), r#"{"a": "x"}"#);
        let content: String = events
            .iter()
            .filter_map(|event| match event {
                Event::Content(text) => Some(&*text.text),
                _ => None,
            })
            .collect();
        // The newline after `</think>` is the template's spacing before the block, dropped; the
        // one after the block comes before text, so it is the text's.
        assert_eq!(content, "\nThe weather is sunny.");
    }

    #[test]
    fn a_missing_quote_on_the_name_starts_no_call_and_the_next_invoke_takes_index_zero() {
        // Two parameters: the first arrives while the name is still open and cuts it short, the
        // second arrives between tags with no call started, which is the guard this test holds.
        let output = concat!(
            "</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f>\n",
            "<｜DSML｜ parameter name=\"a\" string=\"true\">x</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"b\" string=\"true\">y</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let events = run("<think>", &[output]);
        assert_eq!(bytes(&events), output);
        let starts: Vec<(u32, &str)> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { index, name, .. } => Some((*index, name.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(starts, [(0, "g")]);
        // No fragment before the start: everything of the unnamed invoke is reported.
        let first_start = events
            .iter()
            .position(|event| matches!(event, Event::ToolCallStart { .. }))
            .expect("g starts");
        assert!(!events[..first_start]
            .iter()
            .any(|event| matches!(event, Event::ToolCallArguments { .. })));
        assert_eq!(arguments_of(&events, 0), "{}");
    }

    #[test]
    fn a_marker_quoted_in_an_earlier_turn_moves_nothing() {
        let prompt = concat!(
            "<｜User｜>Why did you write <｜DSML｜ calls> and <｜DSML｜ invoke name=\" there?",
            "<｜Assistant｜><think>"
        );
        let events = run(
            prompt,
            &["The user asks about the tag.</think>\n\nIt opens a calls block."],
        );
        assert_eq!(events[0], Event::ReasoningStart);
        assert_eq!(
            events[1],
            Event::Reasoning(Text::uncounted("The user asks about the tag."))
        );
    }

    #[test]
    fn only_the_invokes_closing_tag_is_a_calls_end() {
        // Three ways an invoke ends: its own closing tag, which the end carries; the next invoke's
        // opening and the block's close, which the engine drops as the region's, so the end
        // carries nothing.
        let output = concat!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n",
            "<｜DSML｜ invoke name=\"g\">\n<｜DSML｜ invoke name=\"h\">\n</｜DSML｜ calls>"
        );
        let events = run("<think>\n\n</think>\n\n", &[output]);
        assert_eq!(bytes(&events), output);
        let ends: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { source, .. } => Some(&*source.text),
                _ => None,
            })
            .collect();
        assert_eq!(ends, ["</｜DSML｜ invoke>", "", ""]);
        // All three openers are dropped: `f`'s and `g`'s by the `calls + invoke_open` row, `h`'s by
        // the `invoke + invoke_open` row, which this test pins.
        assert_eq!(
            events
                .iter()
                .filter(|event| **event == dropped("<｜DSML｜ invoke name=\""))
                .count(),
            3
        );
        assert!(events.contains(&dropped("</｜DSML｜ calls>")));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 3, .. })
        ));
    }

    #[test]
    fn an_invoke_that_named_nothing_is_refused_whole_however_it_ended() {
        // The invoke tag cut short before its name, ended by the block's close, by the next
        // invoke's opening, or by its own closing tag: each ending's bytes are refused (counted
        // by an event of no bytes, dropped as the model's failed call, never content), and no
        // call is counted for it.
        for (output, ending) in [
            (
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"</｜DSML｜ calls>",
                "</｜DSML｜ calls>",
            ),
            (
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"<｜DSML｜ invoke name=\"g\">\n\
                 </｜DSML｜ invoke>\n</｜DSML｜ calls>",
                "<｜DSML｜ invoke name=\"",
            ),
            (
                "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                "</｜DSML｜ invoke>",
            ),
        ] {
            let events = run("<think>\n\n</think>\n\n", &[output]);
            assert_eq!(bytes(&events), output, "{ending}");
            // Refused whole: the counted event of no bytes, the bytes dropped, never content.
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    Event::Dropped { text, why: DropReason::MalformedCall } if text.text.ends_with(ending)
                )),
                "{ending}: {events:?}"
            );
            assert!(
                !events.iter().any(|event| matches!(
                    event,
                    Event::Malformed { text, .. } if !text.text.is_empty()
                )),
                "{ending}: {events:?}"
            );
        }
        let events = run(
            "<think>\n\n</think>\n\n",
            &["<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"</｜DSML｜ calls>"],
        );
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn a_tag_the_invokes_close_cut_short_inside_a_string_is_the_values_text() {
        let output = concat!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
            "<｜DSML｜ parameter name=\"a\" string=\"true\">x</｜DSML｜ par</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>"
        );
        let events = run("<think>\n\n</think>\n\n", &[output]);
        assert_eq!(bytes(&events), output);
        // The invoke's close inside the string ends the call: the string is closed with every
        // byte the model wrote between the tag and the close, the start of a tag held there
        // included, since no tag followed, and the one word of no bytes before the closing quote
        // says the marker closed it.
        assert_eq!(arguments_of(&events, 0), r#"{"a": "x</｜DSML｜ par"}"#);
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the one word");
        assert!(matches!(
            &events[at..at + 2],
            [
                Event::Malformed { text, why: crate::event::MalformedReason::OpenAtTheMarker },
                Event::ToolCallArguments { json, .. }
            ] if text.text.is_empty() && json == "\""
        ));
    }

    #[test]
    fn thinking_off_starts_in_content() {
        let events = run("<think>\n\n</think>\n\n", &["Hello"]);
        assert_eq!(events[0], Event::Content(Text::uncounted("Hello")));
    }

    #[test]
    fn a_calls_block_in_an_earlier_turn_of_the_prompt_is_not_entered() {
        // The replay starts at the last `<｜Assistant｜>`, so the earlier turn's block, closed or
        // not, moves nothing; the thought the prompt opens is where the output starts.
        for earlier in [
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
        ] {
            let prompt = format!(
                "<｜User｜>q<｜Assistant｜></think>{earlier}<｜end▁of▁sentence｜>\
                 <｜User｜>r<｜Assistant｜><think>"
            );
            let events = run(&prompt, &["A thought.</think>\n\nAn answer."]);
            assert_eq!(events[0], Event::ReasoningStart, "{earlier:?}");
            assert_eq!(
                events[1],
                Event::Reasoning(Text::uncounted("A thought.")),
                "{earlier:?}"
            );
        }
    }

    #[test]
    fn a_parameter_tag_with_another_attribute_is_no_parameter() {
        let output = concat!(
            "</think>\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n",
            "<｜DSML｜ parameter name=\"x\" kind=\"y\">v</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"a\" string=\"true\">1</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let events = run("<think>", &[output]);
        assert_eq!(bytes(&events), output);
        // The pair the syntax read stands; the call refused a tag, so it gets no close.
        assert_eq!(arguments_of(&events, 0), r#"{"a": "1""#);
        // The tag with its tail is refused: its bytes dropped as the model's failed call, never
        // content, behind the counted event of no bytes.
        let refused: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert!(
            refused
                .iter()
                .any(|text| text.ends_with("<｜DSML｜ parameter name=\"x\" kind=\"y\">")),
            "{refused:?}"
        );
    }

    /// A recorded answer: a thought, a text preamble, the template's blank line, one call.
    const PREAMBLE_AND_CALL: &str = concat!(
        "The user wants detailed information about Apple Inc. stock. Let me call the tool.",
        "</think>I'll retrieve detailed stock information for Apple Inc.\n\n",
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_stock_info\">\n",
        "<｜DSML｜ parameter name=\"company_name\" string=\"true\">Apple Inc.</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"detail_level\" string=\"true\">detailed</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );

    /// A recorded answer: a preamble, then two calls in one block.
    const PREAMBLE_AND_PARALLEL_CALLS: &str = concat!(
        "We need to call get_exchange_rate for both pairs. Independent calls, so make both in ",
        "same block.</think>I'll fetch both exchange rates for you.\n\n",
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_exchange_rate\">\n",
        "<｜DSML｜ parameter name=\"base_currency\" string=\"true\">USD</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"target_currency\" string=\"true\">AUD</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_exchange_rate\">\n",
        "<｜DSML｜ parameter name=\"base_currency\" string=\"true\">USD</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"target_currency\" string=\"true\">CAD</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );

    /// A recorded answer with no preamble: the blank line after the thought's close, one call
    /// with a string, a number and a list.
    const CALL_WITHOUT_PREAMBLE: &str = concat!(
        "We need to call the weather tool.</think>\n\n",
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"detailed_weather_forecast\">\n",
        "<｜DSML｜ parameter name=\"location\" string=\"true\">London, United Kingdom",
        "</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
        "<｜DSML｜ parameter name=\"details\" string=\"false\">",
        "[\"high_low_temperature\", \"humidity\", \"precipitation\"]</｜DSML｜ parameter>\n",
        "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
    );

    /// A block with one call and no arguments.
    const BARE_BLOCK: &str =
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// The content, the reasoning and the calls of `events`.
    fn said(events: &[Event]) -> (String, String, Vec<(String, String)>) {
        (content(events), reasoning(events), calls(events))
    }

    /// Reads `output` after `prompt` whole, a character at a time and at every two-way cut:
    /// each reading accounts for every byte and says what the whole does. What the whole says.
    fn however_cut(prompt: &str, output: &str) -> (String, String, Vec<(String, String)>) {
        let whole = run(prompt, &[output]);
        assert_eq!(bytes(&whole), output);
        let expected = said(&whole);
        let characters: Vec<&str> = output
            .char_indices()
            .map(|(at, c)| &output[at..at + c.len_utf8()])
            .collect();
        let by_character = run(prompt, &characters);
        assert_eq!(bytes(&by_character), output, "a character at a time");
        assert_eq!(said(&by_character), expected, "a character at a time");
        for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
            let events = run(prompt, &[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            assert_eq!(said(&events), expected, "cut at {cut}");
        }
        expected
    }

    /// The content deltas a client of the stream receives when `pieces` arrive one by one after
    /// `prompt`: the content of each feed's events, the end's included, empty ones left out.
    fn content_deltas(prompt: &str, pieces: &[&str]) -> Vec<String> {
        let mut engine =
            Engine::with_call_ids(Arc::new(deepseek_v4_1()), Declared::default(), ids());
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");
        let mut deltas = Vec::new();
        for piece in pieces {
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[],
                        text: piece,
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("delta");
            deltas.push(content(&out.drain()));
        }
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("end");
        deltas.push(content(&out.drain()));
        deltas.retain(|delta| !delta.is_empty());
        deltas
    }

    #[test]
    fn a_preamble_ends_where_the_templates_blank_line_before_the_block_begins() {
        // The recorded answers with a preamble: the blank line between the text and the block is
        // the template's, read as the opener's, so the content is the preamble alone, whole, a
        // character at a time and at every cut; the calls read as before.
        let (content, reasoning, calls) = however_cut("<｜Assistant｜><think>", PREAMBLE_AND_CALL);
        assert_eq!(
            content,
            "I'll retrieve detailed stock information for Apple Inc."
        );
        assert_eq!(
            reasoning,
            "The user wants detailed information about Apple Inc. stock. Let me call the tool."
        );
        assert_eq!(
            calls,
            [(
                "get_stock_info".to_string(),
                r#"{"company_name": "Apple Inc.", "detail_level": "detailed"}"#.to_string()
            )]
        );
        let (content, _, calls) =
            however_cut("<｜Assistant｜><think>", PREAMBLE_AND_PARALLEL_CALLS);
        assert_eq!(content, "I'll fetch both exchange rates for you.");
        let rate = |target: &str| {
            (
                "get_exchange_rate".to_string(),
                format!(r#"{{"base_currency": "USD", "target_currency": "{target}"}}"#),
            )
        };
        assert_eq!(calls, [rate("AUD"), rate("CAD")]);
        // A blank line inside the preamble is the text's; the one before the block alone goes.
        let output = concat!(
            "</think>I'll work through this step by step.\n\n**Step 1: Total energy**\n\n",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"biological_calc_energy\">\n",
            "<｜DSML｜ parameter name=\"mols\" string=\"false\">5</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let (content, _, calls) = however_cut("<｜Assistant｜><think>", output);
        assert_eq!(
            content,
            "I'll work through this step by step.\n\n**Step 1: Total energy**"
        );
        assert_eq!(
            calls,
            [(
                "biological_calc_energy".to_string(),
                r#"{"mols": 5}"#.to_string()
            )]
        );
    }

    #[test]
    fn a_call_without_a_preamble_has_no_content_and_its_values_their_types() {
        let (content, reasoning, calls) =
            however_cut("<｜Assistant｜><think>", CALL_WITHOUT_PREAMBLE);
        assert_eq!(content, "");
        assert_eq!(reasoning, "We need to call the weather tool.");
        assert_eq!(
            calls,
            [(
                "detailed_weather_forecast".to_string(),
                concat!(
                    r#"{"location": "London, United Kingdom", "days": 3, "#,
                    r#""details": ["high_low_temperature", "humidity", "precipitation"]}"#
                )
                .to_string()
            )]
        );
    }

    #[test]
    fn exactly_the_blank_line_before_the_block_is_the_openers() {
        // As the reference parser reads it: a third newline before the blank line is content,
        // and so is a space before it; a block opened without the blank line, or after one
        // newline, is still the block, the newline content.
        for (between, content) in [
            ("\n\n", "Sure."),
            ("\n\n\n", "Sure.\n"),
            (" \n\n", "Sure. "),
            ("", "Sure."),
            ("\n", "Sure.\n"),
        ] {
            let output = format!("</think>Sure.{between}{BARE_BLOCK}");
            let (said, _, calls) = however_cut("<think>", &output);
            assert_eq!(said, content, "{between:?}");
            assert_eq!(calls, [("f".to_string(), "{}".to_string())], "{between:?}");
        }
    }

    #[test]
    fn the_blank_line_before_the_block_leaves_no_content_delta() {
        // The recorded stream: the preamble's last token carries the blank line and the block's
        // opener comes next. The content deltas carry the preamble and nothing after it, so the
        // stream shows the content the whole answer has.
        let pieces = [
            "The user wants detailed information about Apple Inc. stock. Let me call the tool.",
            "</think>",
            "I",
            "'ll",
            " retrieve",
            " detailed",
            " stock",
            " information",
            " for",
            " Apple",
            " Inc",
            ".\n\n",
            "<｜DSML｜ calls>",
            "\n",
            "<｜DSML｜ invoke name=\"",
            "get_stock_info",
            "\">\n",
            "<｜DSML｜ parameter name=\"company_name\" string=\"true\">Apple Inc.</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"detail_level\" string=\"true\">detailed</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        ];
        assert_eq!(pieces.concat(), PREAMBLE_AND_CALL);
        let deltas = content_deltas("<｜Assistant｜><think>", &pieces);
        assert_eq!(
            deltas.concat(),
            "I'll retrieve detailed stock information for Apple Inc."
        );
        assert_eq!(deltas.last().map(String::as_str), Some("."));
        // The blank line alone in a delta, then the opener: no content at all.
        let deltas = content_deltas(
            "<think>",
            &["</think>", "\n\n", "<｜DSML｜ calls>", "\n", BARE_BLOCK],
        );
        assert_eq!(deltas, Vec::<String>::new());
    }

    #[test]
    fn the_turn_after_a_tool_result_reads_the_opener_as_the_turns_start_does() {
        // The template renders a tool result as a user turn and opens the model's turn after it,
        // `<｜Assistant｜>` with the thought opened (thinking) or closed (chat), so the output
        // starts in a stay of its own; and the blank line before a block is the opener's whether
        // or not text came before it in the stay, so neither mode shows it as content.
        let result = concat!(
            "<｜User｜>Weather in Paris?<｜Assistant｜><think>Need the weather.</think>\n\n",
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>",
            "<｜User｜><tool_result>{\"temperature\": 22}</tool_result>"
        );
        let thinking = format!("{result}<｜Assistant｜><think>");
        let chat = format!("{result}<｜Assistant｜></think>");
        for (prompt, output, expected) in [
            (
                &thinking,
                format!("Check again.</think>\n\n{BARE_BLOCK}"),
                ("", "Check again."),
            ),
            (
                &thinking,
                format!("Check again.</think>It is 22 degrees; checking again.\n\n{BARE_BLOCK}"),
                ("It is 22 degrees; checking again.", "Check again."),
            ),
            (&chat, format!("\n\n{BARE_BLOCK}"), ("", "")),
            (
                &chat,
                format!("Checking again.\n\n{BARE_BLOCK}"),
                ("Checking again.", ""),
            ),
        ] {
            let (content, reasoning, calls) = however_cut(prompt, &output);
            assert_eq!(
                (content.as_str(), reasoning.as_str()),
                expected,
                "{output:?}"
            );
            assert_eq!(calls, [("f".to_string(), "{}".to_string())], "{output:?}");
        }
        // The same at a turn's start in chat mode, with no result before it.
        let (content, reasoning, calls) = however_cut(
            "<｜User｜>Weather in Paris?<｜Assistant｜></think>",
            &format!("\n\n{BARE_BLOCK}"),
        );
        assert_eq!((content.as_str(), reasoning.as_str()), ("", ""));
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn a_block_the_thought_opens_after_a_blank_line_takes_the_blank_line_with_it() {
        let output = format!("Let me call.\n\n{BARE_BLOCK}");
        let (content, reasoning, calls) = however_cut("<think>", &output);
        assert_eq!((content.as_str(), reasoning.as_str()), ("", "Let me call."));
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn the_opener_with_its_blank_line_is_spelled_as_the_tags_write_it() {
        // The reading and the writing agree on what the template puts before the block.
        let spelled = format!("{}<｜DSML｜ calls>", Tags::DSML.before_block);
        assert!(deepseek_v4_1().terminal_texts().any(|text| text == spelled));
    }

    /// Every shape of an invoke written outside a block (the shared
    /// [`an_invoke_outside_a_block_reads_as_the_engines_do`] lists them) reads as the serving
    /// engines' own parsers read it; the V4 table's notes say why.
    #[test]
    fn every_shape_of_an_invoke_written_outside_a_block_reads_as_the_engines_own_parsers_read_it() {
        an_invoke_outside_a_block_reads_as_the_engines_do(
            run,
            concat!(
                "<｜DSML｜ invoke name=\"add_integers\">\n",
                "<｜DSML｜ parameter name=\"a\" string=\"false\">6</｜DSML｜ parameter>\n",
                "<｜DSML｜ parameter name=\"b\" string=\"false\">8</｜DSML｜ parameter>\n",
                "</｜DSML｜ invoke>"
            ),
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜Assistant｜></think>",
            "<｜Assistant｜><think>",
        );
    }

    /// An invoke whose arguments the model wrote as one JSON object in place of the parameter
    /// tags (the shared [`an_invoke_whose_arguments_are_json_reads_as_the_engines_do`] lists the
    /// shapes) gives the object as the call's arguments, as one serving engine's own parser for
    /// the family reads it; the V4 table's notes say why.
    #[test]
    fn an_invoke_whose_arguments_are_one_json_object_reads_as_the_engines_own_parsers_read_it() {
        an_invoke_whose_arguments_are_json_reads_as_the_engines_do(
            run,
            "<｜DSML｜ invoke name=\"",
            "</｜DSML｜ invoke>",
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜Assistant｜></think>",
        );
    }

    /// The invoke's close, the next invoke's opening or the block's close inside a string of an
    /// invoke's JSON object ends the call there, as it does inside a parameter's value: the shared
    /// [`a_call_terminal_ends_an_invoke_whose_arguments_are_json`] says what is read.
    #[test]
    fn a_call_terminal_inside_a_string_of_an_invokes_json_object_ends_the_call_there() {
        a_call_terminal_ends_an_invoke_whose_arguments_are_json(
            run,
            "<｜DSML｜ invoke name=\"",
            "</｜DSML｜ invoke>",
            "<｜DSML｜ calls>",
            "</｜DSML｜ calls>",
            "<｜Assistant｜></think>",
        );
    }

    /// The rows from the content into an invoke change no forced-call tag: the grammar takes the
    /// block from the wrapping state's row alone, so a forced call is still written as the block,
    /// the block's opener with the template's blank line first, the invoke inside it, the block's
    /// close last.
    #[test]
    fn a_forced_call_is_still_written_as_the_block() {
        let payload = deepseek_v4_1()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload();
        let elements = &payload["format"]["elements"];
        assert_eq!(
            elements[0],
            serde_json::json!({"type": "const_string", "value": "\n\n<｜DSML｜ calls>\n"}),
            "{payload}"
        );
        assert_eq!(
            elements[1]["tags"][0]["begin"], "<｜DSML｜ invoke name=\"get_weather\">\n",
            "{payload}"
        );
        assert_eq!(
            elements[2],
            serde_json::json!({"type": "const_string", "value": "</｜DSML｜ calls>"}),
            "{payload}"
        );
    }

    const TAGS: &[&str] = &["<think>", "</think>", "｜DSML｜"];

    /// A tag written as one token has an id of its own, any other token the id 0.
    fn delta(tokens: &[&str]) -> (String, Vec<TokenSpan>) {
        let mut text = String::new();
        let spans = tokens
            .iter()
            .map(|token| {
                let start = text.len();
                text.push_str(token);
                TokenSpan {
                    token_id: token_id(token),
                    start,
                    end: text.len(),
                    continued: false,
                }
            })
            .collect();
        (text, spans)
    }

    fn token_id(text: &str) -> u32 {
        let tag = TAGS.iter().position(|tag| *tag == text);
        tag.map_or(0, |at| at as u32 + 1)
    }

    /// Reads `deltas` in the thought the prompt opened, with the ids of the tags in `known`.
    fn read_deltas(known: &[&str], deltas: &[(String, Vec<TokenSpan>)]) -> Vec<Event<'static>> {
        let mut engine =
            Engine::with_call_ids(Arc::new(deepseek_v4_1()), Declared::default(), ids());
        engine.read_markers_by_token(|tag| known.contains(&tag).then(|| token_id(tag)));
        let mut out = Events::new();
        let prompt = Input::Prompt {
            token_ids: &[],
            text: "<｜Assistant｜><think>",
        };
        engine.feed(prompt, &mut out).expect("prompt");
        for (text, spans) in deltas {
            let delta = Input::Delta {
                token_ids: &[],
                text,
                spans,
            };
            engine.feed(delta, &mut out).expect("delta");
        }
        let finish = EngineFinish::Stop;
        engine.feed(Input::End { finish }, &mut out).expect("end");
        out.into_owned().drain()
    }

    fn read_tokens(tokens: &[&str], whole: bool, known: &[&str]) -> Vec<Event<'static>> {
        let size = if whole { tokens.len() } else { 1 };
        let deltas: Vec<_> = tokens.chunks(size).map(delta).collect();
        read_deltas(known, &deltas)
    }

    const QUOTED: [&str; 19] = [
        "Remove", " `<", "think", ">`", " and", " `</", "think", ">`.", "</think>", "Use", " `<",
        "think", ">.*?</", "think", ">`", " with", " re", ".sub", ".",
    ];

    #[test]
    fn a_think_tag_the_model_quotes_is_text_in_the_thought_and_in_the_answer() {
        for whole in [false, true] {
            let events = read_tokens(&QUOTED, whole, TAGS);
            assert_eq!(
                reasoning(&events),
                "Remove `<think>` and `</think>`.",
                "whole: {whole}"
            );
            assert_eq!(
                content(&events),
                "Use `<think>.*?</think>` with re.sub.",
                "whole: {whole}"
            );
            assert!(malformed(&events).is_empty(), "whole: {whole}: {events:?}");
        }
    }

    #[test]
    fn without_the_token_ids_the_spelling_decides_as_before() {
        for whole in [false, true] {
            let events = read_tokens(&QUOTED, whole, &[]);
            assert_eq!(reasoning(&events), "Remove `<think>` and `.*?");
            assert!(
                content(&events).starts_with("`.</think>Use `"),
                "{}",
                content(&events)
            );
        }
    }

    #[test]
    fn a_delta_without_spans_leaves_the_tags_after_it_to_their_spelling() {
        let unspanned = ("</think>done".to_string(), Vec::new());
        let events = read_deltas(TAGS, &[delta(&["quote </", "think", "> "]), unspanned]);
        assert_eq!(reasoning(&events), "quote </think> ");
        assert_eq!(content(&events), "done");
    }

    #[test]
    fn a_tag_without_an_id_leaves_every_tag_to_its_spelling() {
        for whole in [false, true] {
            let by_spelling = read_tokens(&QUOTED, whole, &[]);
            for known in [&TAGS[1..], &TAGS[..1], &TAGS[..2]] {
                let events = read_tokens(&QUOTED, whole, known);
                assert_eq!(said(&events), said(&by_spelling), "known: {known:?}");
            }
        }
    }

    #[test]
    fn a_second_closing_token_is_still_a_marker_out_of_place() {
        let events = read_tokens(
            &["a", " </", "think", ">", "</think>", "b", "</think>", "c"],
            true,
            TAGS,
        );
        assert_eq!(reasoning(&events), "a </think>");
        assert_eq!(content(&events), "b</think>c");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: crate::event::MalformedReason::MarkerOutOfPlace,
                ..
            }
        )));
    }

    /// Reads `text` with each tag as its own token, but as several between `«` and `»`.
    fn read_as_written(text: &str) -> Vec<Event<'static>> {
        let mut tokens = Vec::new();
        for (index, part) in text.split(['«', '»']).enumerate() {
            if index % 2 == 1 {
                tokens.extend(part.split_inclusive(['｜', '<', ' ', '\n']));
                continue;
            }
            let mut rest = part;
            while let Some((at, tag)) = TAGS
                .iter()
                .filter_map(|tag| Some((rest.find(tag)?, *tag)))
                .min()
            {
                tokens.extend(rest[..at].split_inclusive([' ', '<', '\n']));
                tokens.push(tag);
                rest = &rest[at + tag.len()..];
            }
            tokens.extend(rest.split_inclusive([' ', '<', '\n']));
        }
        let [whole, streamed] = [true, false].map(|whole| read_tokens(&tokens, whole, TAGS));
        assert_eq!(said(&whole), said(&streamed));
        for events in [&whole, &streamed] {
            assert!(malformed(events).is_empty(), "{events:?}");
        }
        whole
    }

    #[test]
    fn a_dsml_tag_the_model_quotes_is_text() {
        let events = read_as_written(
            "The block starts with `«<｜DSML｜ calls>»` and then an invoke.</think>Done.",
        );
        assert_eq!(
            reasoning(&events),
            "The block starts with `<｜DSML｜ calls>` and then an invoke."
        );
        assert_eq!(content(&events), "Done.");

        const BLOCK: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n\
            <｜DSML｜ parameter name=\"a\" string=\"true\">1</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let events = read_as_written(&format!("It writes:«{BLOCK}»</think>So:«{BLOCK}» is one."));
        assert_eq!(reasoning(&events), format!("It writes:{BLOCK}"));
        assert_eq!(content(&events), format!("So:{BLOCK} is one."));
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn a_call_beside_quoted_dsml_tags_is_read() {
        let events = read_as_written(
            "The tag `«<｜DSML｜ calls>»` opens it.\n\n<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"write\">\n\
             <｜DSML｜ parameter name=\"text\" string=\"true\">a «</｜DSML｜ invoke>» b\
             </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls> Then «<｜DSML｜ calls>».",
        );
        assert_eq!(
            reasoning(&events),
            "The tag `<｜DSML｜ calls>` opens it.",
            "a real block ends a thought the model left open"
        );
        assert_eq!(
            calls(&events),
            [(
                "write".to_string(),
                r#"{"text": "a </｜DSML｜ invoke> b"}"#.to_string()
            )]
        );
        assert_eq!(content(&events), " Then <｜DSML｜ calls>.");
    }

    /// As from a decoder that holds a token's text back and releases it with a later one's.
    #[test]
    fn a_closing_token_whose_text_comes_late_still_closes_the_thought() {
        for early in ["", "</thin"] {
            let mut held = delta(&["</think>"]);
            held.0 = early.to_string();
            held.1[0].end = early.len();
            let mut released = delta(&[&"</think>"[early.len()..], "</", "think", ">", "done"]);
            released.1[0].token_id = token_id("</think>");
            released.1[0].continued = true;
            let events = read_deltas(TAGS, &[delta(&["quote </think> "]), held, released]);
            assert_eq!(reasoning(&events), "quote </think> ", "early: {early}");
            assert_eq!(content(&events), "</think>done", "early: {early}");
            assert!(malformed(&events).is_empty(), "early: {early}: {events:?}");
        }
    }

    #[test]
    fn a_closing_token_without_text_leaves_the_tag_quoted_around_it_as_text() {
        let mut hidden = delta(&["</think>"]);
        hidden.0.clear();
        hidden.1[0].end = 0;
        let rest = ["</", "think", ">", "b", "</think>", "c"];
        for before in [0, 1] {
            let (early, late) = rest.split_at(before);
            let deltas = [delta(&["a"]), delta(early), hidden.clone(), delta(late)];
            let events = read_deltas(TAGS, &deltas);
            assert_eq!(reasoning(&events), "a</think>b", "before: {before}");
            assert_eq!(content(&events), "c", "before: {before}");
        }
    }

    #[test]
    fn a_quoted_tag_released_under_the_real_ones_token_is_text() {
        let released = |text| {
            let mut released = delta(&[text]);
            released.1[0].token_id = token_id("</think>");
            released
        };
        let whole = [
            delta(&["a"]),
            released("</think>\u{FFFD}</think>"),
            delta(&["c"]),
        ];
        let events = read_deltas(TAGS, &whole);
        assert_eq!(reasoning(&events), "a</think>\u{FFFD}");
        assert_eq!(content(&events), "c");
        let its_end = [delta(&["a", "</thin"]), released("k>")];
        assert_eq!(reasoning(&read_deltas(TAGS, &its_end)), "a</think>");
    }

    #[test]
    fn a_tag_quoted_right_after_another_tags_token_is_text() {
        let tokens = ["a", "｜DSML｜", "</", "think", ">", "b", "</think>", "c"];
        for whole in [false, true] {
            let events = read_tokens(&tokens, whole, TAGS);
            assert_eq!(reasoning(&events), "a｜DSML｜</think>b", "whole: {whole}");
            assert_eq!(content(&events), "c", "whole: {whole}");
        }
    }
}
