//! GLM 4.5 and 4.6: the model writes its own `<think>`, as the template puts `\n<think></think>`
//! into the prompt only when thinking is off; the template writes a newline after `</think>`.
use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::keyed,
};

pub fn glm4() -> Format {
    Format::new("glm4")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("call_open", "<tool_call>")
        .terminal("call_close", "</tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "call")
        .transition("call", "call_close", "content")
        .transition("call", "call_open", "call")
        .calls(CallSyntax::Keyed(keyed::Tags::GLM4))
        .opens_turn("<|assistant|>")
        .with_layout(super::thought_layout("</think>", "\n", "\n"))
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, FinishReason, MalformedReason, Text},
        testing::{
            a_forced_tag_begins_with_the_templates_text, arguments_of, bytes, content, drive,
            drive_to, dropped, malformed, reasoning, said, the_same_at_every_cut, Said,
        },
        Declared, EngineFinish,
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
                "ChaDri_change_drink",
                value!({"type": "object", "properties": {
                    "drink_id": {"type": "string"},
                    "new_preferences": {"type": "object"},
                }}),
            ),
            tool("ping", value!({"type": "object", "properties": {}})),
        ]
    }

    fn declared() -> Declared {
        Declared::of(&tools()[..1])
    }

    const PROMPT: &str = "<|assistant|>";

    const PROMPT_THINKING_OFF: &str = "<|assistant|>\n<think></think>";

    const OUTPUT: &str = concat!(
        "\n<think>The user wants a latte, large and hot.</think>\n<tool_call>ChaDri_change_drink\n",
        "<arg_key>drink_id</arg_key>\n<arg_value>latte</arg_value>\n",
        "<arg_key>new_preferences</arg_key>\n",
        "<arg_value>{\"size\": \"large\", \"temperature\": \"hot\"}</arg_value>\n</tool_call>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut Engine::new(glm4(), declared()), prompt, pieces)
    }

    #[test]
    fn a_rendered_turn_gives_its_thought_and_its_call_typed_by_the_tools_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(
            events[..3],
            [
                Event::Dropped {
                    text: Text::uncounted("\n"),
                    why: DropReason::Whitespace,
                },
                dropped("<think>"),
                Event::ReasoningStart,
            ]
        );
        assert_eq!(
            events[3..8],
            [
                Event::Reasoning(Text::uncounted("The user wants a latte, large and hot.")),
                dropped("</think>"),
                Event::ReasoningEnd,
                Event::Dropped {
                    text: Text::uncounted("\n"),
                    why: DropReason::Whitespace,
                },
                dropped("<tool_call>"),
            ]
        );
        assert!(matches!(
            &events[8],
            Event::ToolCallStart { index: 0, name, .. } if name == "ChaDri_change_drink"
        ));
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temperature": "hot"}}"#
        );
        assert_eq!(content(&events), "");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn thinking_off_starts_in_content_after_the_thought_the_prompt_closed() {
        let events = run(PROMPT_THINKING_OFF, &["\nHello!"]);
        assert_eq!(
            events[..1],
            [Event::Content(Text::uncounted("\nHello!"))],
            "the prompt's closed thought is read, not reported"
        );
        assert_eq!(reasoning(&events), "");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn content_sits_between_the_thought_and_two_calls_each_on_its_own_lines() {
        let output = concat!(
            "\n<think></think>\nTwo drinks.\n<tool_call>ChaDri_change_drink\n",
            "<arg_key>drink_id</arg_key>\n<arg_value>123</arg_value>\n</tool_call>\n",
            "<tool_call>ChaDri_change_drink\n",
            "<arg_key>drink_id</arg_key>\n<arg_value>tea</arg_value>\n</tool_call>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        // The template's newlines around the words ride in the content stream; the newline before
        // the thought and the one between the calls are the template's spacing, dropped.
        assert_eq!(content(&events), "\nTwo drinks.\n");
        // A declared string keeps the digits as text.
        assert_eq!(arguments_of(&events, 0), r#"{"drink_id": "123"}"#);
        assert_eq!(arguments_of(&events, 1), r#"{"drink_id": "tea"}"#);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    #[test]
    fn a_call_cut_between_its_tags_streams_the_string_and_closes_the_object_at_the_end() {
        let pieces = [
            "\n<think></think>\n<tool_call>ChaDri_",
            "change_drink\n<arg_key>drink_",
            "id</arg_key>\n<arg_value>lat",
            "te</arg_value>\n</tool_call>",
        ];
        let events = run(PROMPT, &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(arguments_of(&events, 0), r#"{"drink_id": "latte"}"#);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn the_table_validates() {
        glm4().validate().expect("a sound table");
    }

    fn answer_tool() -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "answer_string".to_string(),
                description: None,
                parameters: Some(
                    value!({"type": "object", "required": ["answer"], "properties": {
                        "answer": {"type": "string"},
                    }}),
                ),
                strict: None,
                extra: Default::default(),
            },
            extra: Default::default(),
        }]
    }

    const OPEN_AT_THE_STOP: &str = concat!(
        "\n<think></think>\n<tool_call>answer_string\n<arg_key>answer</arg_key>\n",
        "<arg_value>Logistic regression is a statistical method for a binary outcome.",
        "<|end_of_box|>\n"
    );

    const ANSWER: &str =
        "Logistic regression is a statistical method for a binary outcome.<|end_of_box|>\n";

    #[test]
    fn a_string_value_the_model_leaves_open_at_its_own_end_is_closed_there_and_said() {
        let run = |pieces: &[&str]| {
            drive(
                &mut Engine::new(glm4(), Declared::of(&answer_tool())),
                PROMPT,
                pieces,
            )
        };
        let arguments = format!(
            "{{\"answer\": {}}}",
            serde_json::to_string(ANSWER).expect("json")
        );
        assert_eq!(
            the_same_at_every_cut(run, OPEN_AT_THE_STOP),
            Said {
                calls: vec![("answer_string".to_string(), arguments.clone())],
                finish: Some((FinishReason::Stop, 1)),
                content: String::new(),
                reasoning: String::new(),
            }
        );
        let events = run(&[OPEN_AT_THE_STOP]);
        let read: serde_json::Value =
            serde_json::from_str(&arguments_of(&events, 0)).expect("whole JSON");
        assert_eq!(read["answer"], ANSWER);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the one word");
        assert!(
            matches!(&events[at + 1], Event::ToolCallArguments { json, .. } if json == "\""),
            "{events:?}"
        );
        assert_eq!(bytes(&events), OPEN_AT_THE_STOP);
    }

    const OPEN_AT_THE_MARKER: &str = concat!(
        "\n<think></think>\n<tool_call>answer_string\n<arg_key>answer</arg_key>\n",
        "<arg_value>Logistic regression is a statistical method for a binary outcome.",
        "<|end_of_box|>\n</tool_call>"
    );

    #[test]
    fn a_string_value_the_model_leaves_open_at_the_calls_closing_marker_is_closed_there_and_said() {
        let run = |pieces: &[&str]| {
            drive(
                &mut Engine::new(glm4(), Declared::of(&answer_tool())),
                PROMPT,
                pieces,
            )
        };
        let arguments = format!(
            "{{\"answer\": {}}}",
            serde_json::to_string(ANSWER).expect("json")
        );
        let expected = Said {
            calls: vec![("answer_string".to_string(), arguments.clone())],
            finish: Some((FinishReason::Stop, 1)),
            content: String::new(),
            reasoning: String::new(),
        };
        assert_eq!(the_same_at_every_cut(run, OPEN_AT_THE_MARKER), expected);
        let as_streamed = [
            "\n<think></think>\n<tool_call>answer_string\n<arg_key>answer</arg_key>\n<arg_value>",
            "Logistic regression is a statistical method for a binary outcome",
            ".",
            "<|end_of_box|>",
            "\n",
            "</tool_call>",
        ];
        let events = run(&as_streamed);
        assert_eq!(said(&events), expected);
        let read: serde_json::Value =
            serde_json::from_str(&arguments_of(&events, 0)).expect("whole JSON");
        assert_eq!(read["answer"], ANSWER);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheMarker)]
        );
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the one word");
        assert!(
            matches!(&events[at + 1], Event::ToolCallArguments { json, .. } if json == "\""),
            "{events:?}"
        );
        assert!(
            events.iter().any(|event| matches!(
                event,
                Event::ToolCallEnd { source, .. } if source.text == "</tool_call>"
            )),
            "{events:?}"
        );
        assert_eq!(bytes(&events), as_streamed.concat());
        let cut = drive_to(
            &mut Engine::new(glm4(), Declared::of(&answer_tool())),
            PROMPT,
            &[OPEN_AT_THE_MARKER],
            EngineFinish::Length,
        );
        assert_eq!(arguments_of(&cut, 0), arguments);
        assert_eq!(
            malformed(&cut),
            [(String::new(), MalformedReason::OpenAtTheMarker)]
        );
        assert_eq!(said(&cut).finish, Some((FinishReason::Length, 1)));
    }

    #[test]
    fn the_same_value_cut_by_the_token_limit_stays_open_and_says_so() {
        let run = |pieces: &[&str]| {
            drive_to(
                &mut Engine::new(glm4(), Declared::of(&answer_tool())),
                PROMPT,
                pieces,
                EngineFinish::Length,
            )
        };
        let said = the_same_at_every_cut(run, OPEN_AT_THE_STOP);
        let mut prefix = format!(
            "{{\"answer\": {}}}",
            serde_json::to_string(ANSWER).expect("json")
        );
        prefix.truncate(prefix.len() - 2);
        assert_eq!(said.calls, vec![("answer_string".to_string(), prefix)]);
        assert_eq!(said.finish, Some((FinishReason::Length, 1)));
        assert!(serde_json::from_str::<serde_json::Value>(&said.calls[0].1).is_err());
        assert_eq!(
            malformed(&run(&[OPEN_AT_THE_STOP])),
            [(String::new(), MalformedReason::UnterminatedRegion)]
        );
    }

    #[test]
    fn a_call_the_token_limit_cut_inside_an_object_keeps_it_in_its_arguments() {
        let output = concat!(
            "\n<think></think>\n<tool_call>ChaDri_change_drink\n",
            "<arg_key>drink_id</arg_key>\n<arg_value>latte</arg_value>\n",
            "<arg_key>new_preferences</arg_key>\n<arg_value>{\"size\": \"large\", \"temp"
        );
        let run = |pieces: &[&str]| {
            drive_to(
                &mut Engine::new(glm4(), declared()),
                PROMPT,
                pieces,
                EngineFinish::Length,
            )
        };
        let said = the_same_at_every_cut(run, output);
        assert_eq!(
            said.calls,
            vec![(
                "ChaDri_change_drink".to_string(),
                r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temp"#.to_string()
            )]
        );
        assert_eq!(said.finish, Some((FinishReason::Length, 1)));
        assert_eq!(said.content, "");
        assert!(serde_json::from_str::<serde_json::Value>(&said.calls[0].1).is_err());
        let events = run(&[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::UnterminatedRegion)]
        );
        assert!(
            !events.iter().any(|event| matches!(
                event,
                Event::Dropped {
                    why: DropReason::MalformedCall,
                    ..
                }
            )),
            "nothing of the call is a failed call's bytes: {events:?}"
        );
    }

    #[test]
    fn a_call_the_model_leaves_open_between_its_pairs_at_its_own_end_is_closed_there_and_said() {
        let output = concat!(
            "\n<think></think>\n<tool_call>ChaDri_change_drink\n",
            "<arg_key>drink_id</arg_key>\n<arg_value>latte</arg_value>\n</tool_call>\n",
            "<tool_call>ChaDri_change_drink\n",
            "<arg_key>drink_id</arg_key>\n<arg_value>tea</arg_value>\n"
        );
        assert_eq!(
            the_same_at_every_cut(|pieces| run(PROMPT, pieces), output),
            Said {
                calls: vec![
                    (
                        "ChaDri_change_drink".to_string(),
                        r#"{"drink_id": "latte"}"#.to_string()
                    ),
                    (
                        "ChaDri_change_drink".to_string(),
                        r#"{"drink_id": "tea"}"#.to_string()
                    ),
                ],
                finish: Some((FinishReason::Stop, 2)),
                content: String::new(),
                reasoning: String::new(),
            }
        );
        assert_eq!(
            malformed(&run(PROMPT, &[output])),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        let cut = drive_to(
            &mut Engine::new(glm4(), declared()),
            PROMPT,
            &[output],
            EngineFinish::Length,
        );
        assert_eq!(arguments_of(&cut, 1), r#"{"drink_id": "tea""#);
        assert_eq!(
            malformed(&cut),
            [(String::new(), MalformedReason::UnterminatedRegion)]
        );
    }

    const FORCED_CALL: &str = "<tool_call>ChaDri_change_drink\n<arg_key>drink_id</arg_key>\n\
                               <arg_value>latte</arg_value>\n</tool_call>";

    #[test]
    fn a_prompt_with_thinking_off_ends_with_the_bare_close_and_the_newline_stays_the_tags() {
        // The thinking-off prompt closes the empty thought without the newline the template writes
        // after the close, so a forced call still begins with it.
        use crate::grammar::{GrammarStart, Options};
        let format = glm4();
        assert!(!format.thought_closed(PROMPT_THINKING_OFF));
        assert!(!format.thought_closed(PROMPT));
        assert!(!format.reasoning_open(PROMPT_THINKING_OFF));
        let tag = format
            .grammar_for(
                &tools(),
                Options {
                    at_least_one: true,
                    reasoning_open: format.reasoning_open(PROMPT_THINKING_OFF),
                    thought_closed: format.thought_closed(PROMPT_THINKING_OFF),
                    one_call: false,
                    start: GrammarStart::AfterReasoning,
                },
            )
            .expect("a tag")
            .payload();
        assert_eq!(tag["format"]["type"], "sequence");
        assert_eq!(tag["format"]["elements"][0]["type"], "const_string");
        assert_eq!(tag["format"]["elements"][0]["value"], "\n");
    }

    #[test]
    fn a_forced_call_after_the_thoughts_close_begins_with_the_templates_newline() {
        a_forced_tag_begins_with_the_templates_text(
            &glm4(),
            &tools(),
            "</think>",
            "\n",
            "<tool_call>",
        );
    }

    #[test]
    fn a_forced_call_written_after_the_thoughts_close_reads_as_the_call_with_the_rehearsal_as_thought(
    ) {
        let rehearsed = format!("The user wants a latte. The format is {FORCED_CALL}. So:");
        let output = format!("<think>{rehearsed}</think>\n{FORCED_CALL}");
        assert_eq!(
            the_same_at_every_cut(|pieces| run(PROMPT, pieces), &output),
            Said {
                calls: vec![(
                    "ChaDri_change_drink".to_string(),
                    r#"{"drink_id": "latte"}"#.to_string()
                )],
                finish: Some((FinishReason::Stop, 1)),
                content: String::new(),
                reasoning: rehearsed,
            }
        );
    }

    #[test]
    fn a_call_marker_inside_the_thought_stays_thought_text() {
        let thought = format!("The user wants a latte. The format is {FORCED_CALL}");
        let output = format!("<think>{thought}");
        assert_eq!(
            the_same_at_every_cut(|pieces| run(PROMPT, pieces), &output),
            Said {
                calls: Vec::new(),
                finish: Some((FinishReason::Stop, 0)),
                content: String::new(),
                reasoning: thought,
            }
        );
    }
}
