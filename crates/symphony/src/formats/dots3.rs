//! dots3: reasoning in `<think>`, each call in its own `<dots_function_call>` block of MiniMax M2's
//! attributed syntax; the template writes `</think>\n\n`, which a forced call started after the
//! close begins with.
use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::attributed,
};

pub fn dots3() -> Format {
    Format::new("dots3")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("call_open", "<dots_function_call>")
        .terminal("call_close", "</dots_function_call>")
        .terminal("invoke_open", "<invoke name=\"")
        .terminal("invoke_close", attributed::Tags::DOTS3.invoke_close)
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("call", Emits::Wrapper)
        .state("invoke", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "call")
        .transition("reasoning", "call_open", "call")
        .transition("call", "invoke_open", "invoke")
        .transition("invoke", "invoke_close", "call")
        .transition("invoke", "call_close", "content")
        .transition("call", "call_close", "content")
        .calls(CallSyntax::Attributed(attributed::Tags::DOTS3))
        .opens_turn("<|assistant|>")
        .with_layout(super::thought_layout("</think>", "\n\n", "\n"))
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        engine::Engine,
        event::{Event, Events, FinishReason},
        input::{EngineFinish, Input},
        parser::Parser,
        testing::{
            a_forced_tag_begins_with_the_templates_text, arguments_of, bytes, content, drive,
            reasoning, the_same_at_every_cut, Said,
        },
        Declared,
    };

    fn tools() -> Vec<Tool> {
        let tool = |name: &str, parameters: serde_json::Value| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        };
        vec![
            tool(
                "spotify_play",
                value!({"type": "object", "properties": {
                    "artist": {"type": "string"},
                    "duration": {"type": "integer"},
                    "shuffle": {"type": "boolean"},
                    "tags": {"type": "array"},
                }}),
            ),
            tool("ping", value!({"type": "object", "properties": {}})),
        ]
    }

    fn declared() -> Declared {
        Declared::of(&tools()[..1])
    }

    const PROMPT: &str = "<|assistant|>";

    const OUTPUT: &str = concat!(
        "<think>\nThe user wants two songs.\n</think>\n\nTwo songs, then.\n",
        "<dots_function_call>\n<invoke name=\"spotify_play\">\n",
        "<parameter name=\"artist\">\nTaylor Swift\n</parameter>\n",
        "<parameter name=\"duration\">\n20\n</parameter>\n</invoke>\n</dots_function_call>\n",
        "<dots_function_call>\n<invoke name=\"spotify_play\">\n",
        "<parameter name=\"artist\">\nMaroon 5\n</parameter>\n</invoke>\n</dots_function_call>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut Engine::new(dots3(), declared()), prompt, pieces)
    }

    fn malformed(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, .. } => Some(text.text.to_string()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_stream_cut_inside_a_closing_tag_keeps_the_values_newline_in_its_place() {
        for output in [
            "<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\nv\n</parame",
            "<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\nv\n</",
            concat!(
                "<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\nv\n",
                "</parameter>\n</inv"
            ),
            concat!(
                "<dots_function_call>\n<invoke name=\"f\">\n<parameter name=\"a\">\nv\n",
                "</parame</invoke>\n</dots_function_call>"
            ),
        ] {
            let events = run(PROMPT, &[output]);
            assert_eq!(bytes(&events), output, "{output:?} whole");
            let per_char: Vec<&str> = output
                .char_indices()
                .map(|(i, c)| &output[i..i + c.len_utf8()])
                .collect();
            let events = run(PROMPT, &per_char);
            assert_eq!(bytes(&events), output, "{output:?} per character");
        }
    }

    #[test]
    fn a_rendered_turn_gives_its_thought_its_content_and_two_calls_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(reasoning(&events), "\nThe user wants two songs.\n");
        assert_eq!(content(&events), "\n\nTwo songs, then.\n");
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"artist": "Taylor Swift", "duration": 20}"#
        );
        assert_eq!(arguments_of(&events, 1), r#"{"artist": "Maroon 5"}"#);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { index: 1, source, .. } if source.text == "</invoke>"
        )));
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_boolean_and_a_list_are_the_json_the_template_writes() {
        let call = concat!(
            "<dots_function_call>\n<invoke name=\"spotify_play\">\n",
            "<parameter name=\"shuffle\">\ntrue\n</parameter>\n",
            "<parameter name=\"tags\">\n[\"pop\", \"live\"]\n</parameter>\n",
            "</invoke>\n</dots_function_call>"
        );
        let events = run(PROMPT, &[call]);
        assert_eq!(bytes(&events), call);
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"shuffle": true, "tags": ["pop", "live"]}"#
        );
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_string_streams_as_it_arrives_and_its_framing_newlines_are_not_its_text() {
        let pieces = [
            "<think>\n\n</think>\n\n<dots_function_call>\n<invoke name=\"spotify_play\">\n",
            "<parameter name=\"artist\">\n",
            "Tay",
            "lor Swift\n",
            "</parameter>\n</invoke>\n</dots_function_call>",
        ];
        let events = run(PROMPT, &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(arguments_of(&events, 0), r#"{"artist": "Taylor Swift"}"#);
        let fragments: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(
            fragments,
            ["{\"artist\": \"", "Tay", "lor Swift", "\"", "}"]
        );
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_newline_inside_a_string_stays_and_an_empty_string_is_empty() {
        let call = concat!(
            "<dots_function_call>\n<invoke name=\"spotify_play\">\n",
            "<parameter name=\"artist\">\nTwo\nlines\n</parameter>\n",
            "<parameter name=\"tags\">\n[]\n</parameter>\n</invoke>\n</dots_function_call>"
        );
        let events = run(PROMPT, &[call]);
        assert_eq!(bytes(&events), call);
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"artist": "Two\nlines", "tags": []}"#
        );
        let empty = concat!(
            "<dots_function_call>\n<invoke name=\"spotify_play\">\n",
            "<parameter name=\"artist\">\n\n</parameter>\n</invoke>\n</dots_function_call>"
        );
        let events = run(PROMPT, &[empty]);
        assert_eq!(arguments_of(&events, 0), r#"{"artist": ""}"#);
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_stream_cut_inside_an_invoke_closes_nothing_and_still_ends_the_call() {
        let mut parser = Engine::new(dots3(), declared());
        let mut out = Events::new();
        parser
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: PROMPT,
                },
                &mut out,
            )
            .expect("prompt");
        parser
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: concat!(
                        "<dots_function_call>\n<invoke name=\"spotify_play\">\n",
                        "<parameter name=\"artist\">\nTay"
                    ),
                    spans: &[],
                },
                &mut out,
            )
            .expect("delta");
        parser
            .feed(
                Input::End {
                    finish: EngineFinish::Length,
                },
                &mut out,
            )
            .expect("end");
        let events = out.drain();
        assert_eq!(arguments_of(&events, 0), "{\"artist\": \"Tay");
        assert!(events.iter().any(
            |event| matches!(event, Event::ToolCallEnd { source, .. } if source.text.is_empty())
        ));
    }

    #[test]
    fn the_table_validates() {
        dots3().validate().expect("a valid table");
    }

    const FORCED_CALL: &str = "<dots_function_call>\n<invoke name=\"spotify_play\">\n\
                               <parameter name=\"artist\">\nTaylor Swift\n</parameter>\n\
                               </invoke>\n</dots_function_call>";

    #[test]
    fn a_prompt_with_thinking_off_has_written_the_templates_two_newlines_itself() {
        use crate::testing::a_forced_tag_after_a_prompt_that_wrote_the_templates_text;
        a_forced_tag_after_a_prompt_that_wrote_the_templates_text(
            &dots3(),
            &tools(),
            "<|assistant|><think>\n\n</think>\n\n",
            PROMPT,
            "<dots_function_call>",
        );
    }

    #[test]
    fn a_forced_call_after_the_thoughts_close_begins_with_the_templates_two_newlines() {
        a_forced_tag_begins_with_the_templates_text(
            &dots3(),
            &tools(),
            "</think>",
            "\n\n",
            "<dots_function_call>",
        );
    }

    #[test]
    fn a_forced_call_written_after_the_thoughts_close_reads_as_the_call_after_the_thought() {
        let thought = "\nThe user wants a song; the call follows.\n";
        for output in [
            format!("<think>{thought}</think>\n\n{FORCED_CALL}"),
            format!("<think>{thought}</think>\n\n\n{FORCED_CALL}"),
        ] {
            assert_eq!(
                the_same_at_every_cut(|pieces| run(PROMPT, pieces), &output),
                Said {
                    calls: vec![(
                        "spotify_play".to_string(),
                        r#"{"artist": "Taylor Swift"}"#.to_string()
                    )],
                    finish: Some((FinishReason::Stop, 1)),
                    content: String::new(),
                    reasoning: thought.to_string(),
                },
                "{output:?}"
            );
        }
    }

    #[test]
    fn a_block_opener_inside_the_thought_opens_the_block() {
        let thought = "\nThe user wants a song: ";
        let output = format!("<think>{thought}{FORCED_CALL}");
        assert_eq!(
            the_same_at_every_cut(|pieces| run(PROMPT, pieces), &output),
            Said {
                calls: vec![(
                    "spotify_play".to_string(),
                    r#"{"artist": "Taylor Swift"}"#.to_string()
                )],
                finish: Some((FinishReason::Stop, 1)),
                content: String::new(),
                reasoning: thought.to_string(),
            }
        );
    }
}
