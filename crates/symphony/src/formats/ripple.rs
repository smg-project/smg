//! Ripple: Qwen3's JSON-syntax markers, but a call's marker inside an open thought ends the thought
//! and opens the call, and a second `<think>` inside the thought is dropped.

use crate::format::{CallSyntax, Emits, Format};

pub fn ripple() -> Format {
    Format::new("ripple")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("call_open", "<tool_call>")
        .terminal("call_close", "</tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("reasoning", "call_open", "calls")
        .transition("content", "call_open", "calls")
        .transition("calls", "call_close", "content")
        .transition("calls", "call_open", "calls")
        .calls(CallSyntax::Json)
        .opens_turn("<|im_start|>assistant")
        .with_layout(super::thought_layout("</think>", "\n\n", "\n"))
        .thought_close_joins_after()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::{Event, Events},
        input::{EngineFinish, Input},
        parser::Parser,
        testing::bytes,
        Declared,
    };

    fn run_pieces(pieces: &[&str]) -> Vec<Event<'static>> {
        let mut parser = Engine::new(ripple(), Declared::default());
        let mut out = Events::new();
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
    fn the_turn_and_its_markers_out_of_place_read_as_the_family_reads_them() {
        const CALL: &str = concat!(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
            "\n</tool_call>"
        );
        let paris = Some(r#"{"city": "Paris"}"#);
        let rows = [
            (
                format!("<think>\nThe user asks about Paris.\n</think>\nLet me check.\n{CALL}"),
                Some("The user asks about Paris."),
                Some("Let me check."),
                paris,
            ),
            (
                format!("<think>\nI ask the tool.\n{CALL}"),
                Some("I ask the tool."),
                None,
                paris,
            ),
            (
                "<think>\none <think>two\n</think>\nthree </think>four".to_string(),
                Some("one two"),
                Some("three </think>four"),
                None,
            ),
            (
                "<tool_call>\n{\"name\": \"ping\"}\n</tool_call>".to_string(),
                None,
                None,
                Some("{}"),
            ),
            (
                "Paris is sunny.".to_string(),
                None,
                Some("Paris is sunny."),
                None,
            ),
        ];
        let mut wrong = Vec::new();
        for (output, thought, content, arguments) in &rows {
            for cut in 0..output.len() {
                let events = if cut == 0 {
                    run_pieces(&[output])
                } else {
                    run_pieces(&[&output[..cut], &output[cut..]])
                };
                let message = chat::message(0, &events).message;
                let calls = message.tool_calls.unwrap_or_default();
                let read = (
                    message.reasoning_content.as_deref().map(str::trim),
                    message.content.as_deref().map(str::trim),
                    calls
                        .first()
                        .and_then(|call| call.function.arguments.as_deref()),
                );
                if bytes(&events) != *output
                    || read != (*thought, *content, *arguments)
                    || calls.len() != usize::from(arguments.is_some())
                {
                    wrong.push(format!(
                        "{output:?} cut at {cut}: {read:?}, {} calls",
                        calls.len()
                    ));
                    break;
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn the_layout_is_the_one_qwen3_gives_the_checkpoint() {
        assert_eq!(
            ripple().layout(),
            crate::formats::qwen3(CallSyntax::Json).layout()
        );
    }

    #[test]
    fn a_call_tag_behind_the_thoughts_close_makes_its_blank_line_optional() {
        use serde_json::json;

        use crate::{
            grammar::{GrammarStart, Options},
            testing::{the_same_at_every_cut, weather_tools},
        };
        let (format, tools) = (ripple(), weather_tools());
        let blank = json!({"type": "const_string", "value": "\n\n"});
        let opt = json!({"type": "optional", "content": blank});
        for (at_least_one, one_call, passed) in [
            (false, false, &tools[..]),
            (false, true, &tools[..]),
            (true, false, &tools[..]),
            (true, true, &tools[..1]),
        ] {
            let tag = |reasoning_open, thought_closed, start, opening| {
                let opts = Options {
                    at_least_one,
                    reasoning_open,
                    thought_closed,
                    one_call,
                    start,
                };
                let g = if opening {
                    format.grammar_opening_the_thought(passed, opts)
                } else {
                    format.grammar_for(passed, opts)
                }
                .expect("a tag");
                assert_eq!(g.check(), Ok(()));
                assert_eq!(g.clone().in_older_vocabulary().check(), Ok(()));
                g.payload()["format"].clone()
            };
            let calls = tag(false, false, GrammarStart::Unknown, false);
            let gated = tag(false, false, GrammarStart::AfterReasoning, false);
            assert_eq!(gated, json!({"type": "sequence", "elements": [opt, calls]}));
            assert_eq!(tag(true, false, GrammarStart::AfterReasoning, false), gated);
            for start in [GrammarStart::Unknown, GrammarStart::Either] {
                for opening in [false, true] {
                    let prefix = tag(true, false, start, opening);
                    if at_least_one {
                        let elems = prefix["elements"].as_array().expect("sequence");
                        assert_eq!(&elems[elems.len() - 2..], &[opt.clone(), calls.clone()]);
                    } else {
                        assert_eq!(prefix, calls, "{start:?}");
                    }
                }
            }
            for opening in [false, true] {
                let first = tag(true, false, GrammarStart::FirstToken, opening);
                assert_eq!(
                    &first["elements"].as_array().expect("seq")[1..],
                    &[blank.clone(), calls.clone()]
                );
            }
            assert_eq!(tag(false, true, GrammarStart::AfterReasoning, false), calls);
        }
        assert!(!format
            .clone()
            .without_reasoning()
            .joins_thought_close_with_after());
        assert!(!format
            .clone()
            .without_calls()
            .joins_thought_close_with_after());
        assert!(!format
            .clone()
            .without_calls_as_written()
            .joins_thought_close_with_after());
        assert!(!format
            .clone()
            .with_forced_call(crate::ForcedCall::Arguments)
            .joins_thought_close_with_after());
        let call = concat!(
            "<tool_call>\n",
            r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#,
            "\n</tool_call>"
        );
        for sep in ["", "\n\n", "\n\n\n\n"] {
            let said =
                the_same_at_every_cut(run_pieces, &format!("<think>\nplan\n</think>{sep}{call}"));
            assert_eq!(said.reasoning, "\nplan\n");
            assert!(said.content.is_empty());
            assert_eq!(
                said.calls,
                [("get_weather".into(), r#"{"city": "Paris"}"#.into())]
            );
        }
    }
}
