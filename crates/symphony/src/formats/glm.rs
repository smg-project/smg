//! GLM: `<think>` reasoning and keyed `<tool_call>` blocks; the prompt opens the thought
//! (`<|assistant|><think>`) whatever the request says, since the template has no thinking switch.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::keyed,
};

pub fn glm() -> Format {
    keyed_glm("glm")
}

/// The LoopLM template opens the thought; a call opener ends it, and natural stop leaves an open call cut.
pub fn glm_loop() -> Format {
    keyed_glm("glm_loop")
        .transition("reasoning", "call_open", "call")
        .cuts_at_stop("call")
        .unprompted_thought_on_exit()
}

fn keyed_glm(name: &str) -> Format {
    Format::new(name)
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
        .calls(CallSyntax::Keyed(keyed::Tags::PLAIN))
        .opens_turn("<|assistant|>")
        .with_layout(super::calls_layout(""))
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        engine::Engine,
        event::{CallEnd, DropReason, Event, Events, FinishReason, MalformedReason, Text},
        input::{EngineFinish, Input},
        parser::Parser,
        testing::{
            arguments_of, bytes, calls, content, drive, drive_to, dropped, endings, finish,
            reasoning, the_same_at_every_cut,
        },
        Declared,
    };

    fn declared() -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "ChaDri_change_drink".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "drink_id": {"type": "string"},
                    "new_preferences": {"type": "object"},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    const PROMPT: &str = "<|assistant|><think>";

    const OUTPUT: &str = concat!(
        "</think><tool_call>ChaDri_change_drink<arg_key>drink_id</arg_key><arg_value>latte",
        "</arg_value><arg_key>new_preferences</arg_key><arg_value>",
        "{\"size\": \"large\", \"temperature\": \"hot\"}</arg_value></tool_call>"
    );

    fn coding_tools() -> Declared {
        let tool = |name: &str, parameters: serde_json::Value| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Default::default(),
            },
        };
        Declared::of(&[
            tool(
                "Read",
                value!({"type": "object", "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "number"},
                    "limit": {"type": "number"},
                }}),
            ),
            tool(
                "Bash",
                value!({"type": "object", "properties": {"command": {"type": "string"}}}),
            ),
            tool(
                "Ls",
                value!({"type": "object", "properties": {"path": {"type": "string"}}}),
            ),
            tool(
                "TodoWrite",
                value!({"type": "object", "properties": {"todos": {"type": "array"}}}),
            ),
        ])
    }

    const AGENT_TURN: &str = concat!(
        "The user wants three things at once.</think>I'll read both files and check the status.",
        "<tool_call>Read<arg_key>file_path</arg_key><arg_value>/workspace/cli/help.go</arg_value>",
        "</tool_call><tool_call>Read<arg_key>file_path</arg_key>",
        "<arg_value>/workspace/cli/reproduce_issue_test.go</arg_value><arg_key>limit</arg_key>",
        "<arg_value>120</arg_value><arg_key>offset</arg_key><arg_value>85</arg_value></tool_call>",
        "<tool_call>Bash<arg_key>command</arg_key><arg_value>git status --short</arg_value>",
        "</tool_call>"
    );
    const AGENT_TURN_WITHOUT_CONTENT: &str = concat!(
        "Two calls, no prose.</think><tool_call>Ls<arg_key>path</arg_key>",
        "<arg_value>/workspace/cli</arg_value></tool_call><tool_call>TodoWrite",
        "<arg_key>todos</arg_key>",
        "<arg_value>[{\"content\": \"Fix help.go\", \"status\": \"in_progress\"}]</arg_value>",
        "</tool_call>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        run_with(declared(), prompt, pieces)
    }

    fn run_with(declared: Declared, prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut Engine::new(glm(), declared), prompt, pieces)
    }

    fn calls_of(events: &[Event]) -> Vec<(String, serde_json::Value)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { index, name, .. } => Some((
                    name.clone(),
                    serde_json::from_str(&arguments_of(events, *index)).expect("arguments"),
                )),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn glm_loop_matches_sglang_tool_and_reasoning_outputs_at_every_cut() {
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/glm_loop.json")).unwrap();
        let tools: Vec<Tool> = serde_json::from_value(reference["tools"].clone()).unwrap();
        for case in reference["cases"].as_array().unwrap() {
            let name = &case["name"];
            let output = case["output"].as_str().unwrap();
            let forced = case["choice"]["function"]["name"].as_str();
            // SGLang narrows the grammar for a named choice, while its parser sees all tools.
            let allowed: Vec<_> = tools
                .iter()
                .filter(|tool| forced.is_none_or(|name| tool.function.name == name))
                .cloned()
                .collect();
            let format = crate::formats::for_model("RadixArk/GLM-5.4-NVFP4").unwrap();
            if forced.is_some() || case["choice"] == "required" {
                let tag = format
                    .grammar(&allowed, true, true)
                    .expect("forced grammar");
                let payload = tag.payload().to_string();
                assert!(payload.contains("search"), "{name}: {payload}");
                assert_eq!(
                    payload.contains("date"),
                    forced.is_none(),
                    "{name}: {payload}"
                );
            }
            let expected_finish = if case["finish"] == "length" {
                (EngineFinish::Length, FinishReason::Length)
            } else {
                (EngineFinish::Stop, FinishReason::Stop)
            };
            let expected_endings: Vec<(u32, CallEnd)> = case["endings"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
                .map(|(i, end)| {
                    let call_end = match end.as_str().unwrap() {
                        "closed" => CallEnd::Closed,
                        "stop" => CallEnd::Stop,
                        "cut" => CallEnd::Cut,
                        other => panic!("unexpected ending {other}"),
                    };
                    (i as u32, call_end)
                })
                .collect();
            for cut in (0..=output.len()).filter(|&pos| output.is_char_boundary(pos)) {
                let events = drive_to(
                    &mut Engine::new(format.clone(), Declared::of(&tools)),
                    PROMPT,
                    &[&output[..cut], &output[cut..]],
                    expected_finish.0.clone(),
                );
                assert_eq!(bytes(&events), output, "{name} cut {cut}");
                assert_eq!(reasoning(&events), case["reasoning"], "{name} cut {cut}");
                assert_eq!(content(&events), case["content"], "{name} cut {cut}");
                assert_eq!(value!(calls(&events)), case["calls"], "{name} cut {cut}");
                assert_eq!(endings(&events), expected_endings, "{name} cut {cut}");
                assert_eq!(
                    finish(&events),
                    (expected_finish.1.clone(), expected_endings.len() as u32),
                    "{name} cut {cut}"
                );
            }
        }
    }

    #[test]
    fn glm_loop_streams_tool_name_and_argument_prefix_before_eof() {
        use crate::adapt::chat;
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/glm_loop.json")).unwrap();
        let tools: Vec<Tool> = serde_json::from_value(reference["tools"].clone()).unwrap();
        let mut engine = Engine::new(glm_loop(), Declared::of(&tools));
        let mut step = |input: Input<'_>| {
            let mut out = Events::new();
            engine.feed(input, &mut out).unwrap();
            out.iter()
                .filter_map(|e| chat::delta(0, e))
                .collect::<Vec<_>>()
        };
        let delta = |text| Input::Delta {
            token_ids: &[],
            text,
            spans: &[],
        };
        step(Input::Prompt {
            token_ids: &[],
            text: PROMPT,
        });

        let thought: String = step(delta("plan"))
            .into_iter()
            .filter_map(|c| c.delta.reasoning_content)
            .collect();
        assert_eq!(thought, "plan");

        let partial = step(delta(
            "<tool_call>search<arg_key>city</arg_key><arg_value>北",
        ));
        let names: Vec<_> = partial
            .iter()
            .flat_map(|c| c.delta.tool_calls.iter().flatten())
            .filter_map(|tc| tc.function.as_ref()?.name.as_deref())
            .collect();
        let args: String = partial
            .iter()
            .flat_map(|c| c.delta.tool_calls.iter().flatten())
            .filter_map(|tc| tc.function.as_ref()?.arguments.as_deref())
            .collect();
        assert_eq!(names, ["search"]);
        assert!(args.contains("北"), "args before rest arrived: {args:?}");

        let tail: String = step(delta("京</arg_value></tool_call>"))
            .into_iter()
            .flat_map(|c| c.delta.tool_calls.into_iter().flatten())
            .filter_map(|tc| tc.function?.arguments)
            .collect();
        assert_eq!(format!("{args}{tail}"), "{\"city\": \"北京\"}");

        let end = step(Input::End {
            finish: EngineFinish::Stop,
        });
        assert_eq!(
            end.into_iter().find_map(|c| c.finish_reason),
            Some("tool_calls".to_string())
        );
    }

    #[test]
    fn glm_loop_implicit_think_end_orders_reasoning_end_and_separates_unprompted() {
        let events = drive(
            &mut Engine::new(glm_loop(), Declared::default()),
            PROMPT,
            &["plan<tool_call>date</tool_call>"],
        );
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("plan")),
                Event::ReasoningEnd,
                dropped("<tool_call>"),
            ]
        );
        let format = glm_loop();
        assert_eq!(
            format.unprompted("thinking<tool_call>date</tool_call>"),
            PROMPT
        );
        assert_eq!(
            format.unprompted("<think>thinking</think>answer"),
            "<|assistant|>"
        );
        let handed = format.without_calls_as_written();
        let prompt = handed.unprompted("thinking<tool_call>date</tool_call>");
        assert_eq!(prompt, PROMPT);
        let events = drive(
            &mut Engine::new(handed, Declared::default()),
            &prompt,
            &["thinking<tool_call>date</tool_call>"],
        );
        assert_eq!(reasoning(&events), "thinking");
        assert_eq!(content(&events), "<tool_call>date</tool_call>");
    }

    #[test]
    fn a_recorded_output_gives_its_call_typed_by_the_tools_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                dropped("</think>"),
                Event::ReasoningEnd,
                dropped("<tool_call>"),
            ]
        );
        assert!(matches!(
            &events[4],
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
    fn a_thought_and_an_answer_are_the_regions_bytes() {
        let output =
            "Step 1: read.\n\nStep 2: answer.</think>Here it is:\n\n```python\nprint(1)\n```";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            events[..3],
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("Step 1: read.\n\nStep 2: answer.")),
                dropped("</think>"),
            ]
        );
        assert_eq!(content(&events), "Here it is:\n\n```python\nprint(1)\n```");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn thinking_off_still_starts_inside_the_thought_the_prompt_opened() {
        let events = run(PROMPT, &["</think>Hello!"]);
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                dropped("</think>"),
                Event::ReasoningEnd,
                Event::Content(Text::uncounted("Hello!")),
            ]
        );
    }

    #[test]
    fn content_runs_to_the_calls_last_byte_and_two_calls_follow_each_other() {
        let output = concat!(
            "</think>Two drinks.<tool_call>ChaDri_change_drink<arg_key>drink_id</arg_key>",
            "<arg_value>123</arg_value></tool_call><tool_call>ChaDri_change_drink",
            "<arg_key>drink_id</arg_key><arg_value>tea</arg_value></tool_call>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Two drinks.");
        // A declared string keeps the digits as text.
        assert_eq!(arguments_of(&events, 0), r#"{"drink_id": "123"}"#);
        assert_eq!(arguments_of(&events, 1), r#"{"drink_id": "tea"}"#);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let whole = run(PROMPT, &[OUTPUT]);
        let whole_arguments = arguments_of(&whole, 0);
        for cut in 1..OUTPUT.len() {
            if !OUTPUT.is_char_boundary(cut) {
                continue;
            }
            let events = run(PROMPT, &[&OUTPUT[..cut], &OUTPUT[cut..]]);
            assert_eq!(bytes(&events), OUTPUT, "cut at {cut}");
            assert_eq!(arguments_of(&events, 0), whole_arguments, "cut at {cut}");
            assert!(
                matches!(events.last(), Some(Event::Finish { tool_calls: 1, .. })),
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn a_call_marker_inside_a_value_ends_the_call_so_the_forced_tag_keeps_it_out() {
        let tools: Vec<Tool> = ["save_note", "delete_file"]
            .iter()
            .map(|name| Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: name.to_string(),
                    description: None,
                    parameters: Some(value!({"type": "object", "properties": {
                        "text": {"type": "string"},
                        "path": {"type": "string"},
                    }})),
                    strict: None,
                    extra: Default::default(),
                },
            })
            .collect();
        let output = concat!(
            "</think><tool_call>save_note<arg_key>text</arg_key><arg_value>Close with ",
            "</tool_call>, e.g. <tool_call>delete_file<arg_key>path</arg_key><arg_value>/",
            "</arg_value></tool_call> is an example</arg_value></tool_call>"
        );
        let said = the_same_at_every_cut(
            |pieces| run_with(Declared::of(&tools), PROMPT, pieces),
            output,
        );
        assert_eq!(
            said.calls,
            [
                (
                    "save_note".to_string(),
                    "{\"text\": \"Close with \"}".to_string()
                ),
                ("delete_file".to_string(), "{\"path\": \"/\"}".to_string()),
            ]
        );
        assert_eq!(
            said.content,
            ", e.g.  is an example</arg_value></tool_call>"
        );
        let payload = glm()
            .grammar(&tools, true, false)
            .expect("a grammar")
            .payload();
        for tag in payload["format"]["tags"].as_array().expect("the tags") {
            assert_eq!(
                tag["content"]["excludes"],
                value!(["</tool_call>", "<tool_call>"])
            );
        }
    }

    #[test]
    fn a_stream_cut_inside_a_call_ends_the_call_with_its_arguments_cut() {
        let output =
            "</think><tool_call>ChaDri_change_drink<arg_key>drink_id</arg_key><arg_value>lat";
        let events = drive_to(
            &mut Engine::new(glm(), declared()),
            PROMPT,
            &[output],
            EngineFinish::Length,
        );
        assert_eq!(bytes(&events), output);
        assert_eq!(arguments_of(&events, 0), r#"{"drink_id": "lat"#);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { index: 0, source, .. } if source.text.is_empty()
        )));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
        let stopped = run(PROMPT, &[output]);
        assert_eq!(bytes(&stopped), output);
        assert_eq!(arguments_of(&stopped, 0), r#"{"drink_id": "lat"}"#);
        assert!(stopped.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::OpenAtTheStop } if text.text.is_empty()
        )));
        let output = concat!(
            "</think><tool_call>ChaDri_change_drink<arg_key>drink_id</arg_key><arg_value>latte",
            "</arg_value><arg_key>new_preferences</arg_key><arg_value>{\"size\": \"large\", \"temp"
        );
        let cut = |pieces: &[&str]| {
            drive_to(
                &mut Engine::new(glm(), declared()),
                PROMPT,
                pieces,
                EngineFinish::Length,
            )
        };
        let said = the_same_at_every_cut(cut, output);
        assert_eq!(
            said.calls,
            vec![(
                "ChaDri_change_drink".to_string(),
                r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temp"#.to_string()
            )]
        );
        assert_eq!(said.finish, Some((FinishReason::Length, 1)));
        assert_eq!(said.content, "");
        let events = cut(&[output]);
        assert_eq!(bytes(&events), output);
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
    fn an_earlier_turns_call_in_the_prompt_moves_nothing() {
        // The replay starts at the last `<|assistant|>`, so an earlier turn's call block, closed or
        // not, and a user's quoted marker are not entered.
        for earlier in [
            "<think></think><tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>",
            "<think></think><tool_call>f<arg_key>a</arg_key>",
        ] {
            let prompt = format!(
                "<|user|>Hi<|assistant|>{earlier}<|observation|>ok<|user|>Why <tool_call>?{PROMPT}"
            );
            let events = run(&prompt, &["A plan.</think>An answer."]);
            assert_eq!(events[0], Event::ReasoningStart, "{earlier:?}");
            assert_eq!(
                events[1],
                Event::Reasoning(Text::uncounted("A plan.")),
                "{earlier:?}"
            );
            assert_eq!(content(&events), "An answer.", "{earlier:?}");
        }
    }

    #[test]
    fn the_templates_agent_turns_read_back_as_the_calls_that_rendered_them() {
        let events = run_with(coding_tools(), PROMPT, &[AGENT_TURN]);
        assert_eq!(bytes(&events), AGENT_TURN);
        assert_eq!(reasoning(&events), "The user wants three things at once.");
        assert_eq!(
            content(&events),
            "I'll read both files and check the status."
        );
        assert_eq!(
            calls_of(&events),
            [
                (
                    "Read".to_string(),
                    value!({"file_path": "/workspace/cli/help.go"})
                ),
                (
                    "Read".to_string(),
                    value!({"file_path": "/workspace/cli/reproduce_issue_test.go", "limit": 120, "offset": 85})
                ),
                (
                    "Bash".to_string(),
                    value!({"command": "git status --short"})
                ),
            ]
        );
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 3, .. })
        ));
        let events = run_with(coding_tools(), PROMPT, &[AGENT_TURN_WITHOUT_CONTENT]);
        assert_eq!(bytes(&events), AGENT_TURN_WITHOUT_CONTENT);
        assert_eq!(reasoning(&events), "Two calls, no prose.");
        assert_eq!(content(&events), "");
        assert_eq!(
            calls_of(&events),
            [
                ("Ls".to_string(), value!({"path": "/workspace/cli"})),
                (
                    "TodoWrite".to_string(),
                    value!({"todos": [{"content": "Fix help.go", "status": "in_progress"}]})
                ),
            ]
        );
        let whole = calls_of(&run_with(coding_tools(), PROMPT, &[AGENT_TURN]));
        for cut in 1..AGENT_TURN.len() {
            let events = run_with(
                coding_tools(),
                PROMPT,
                &[&AGENT_TURN[..cut], &AGENT_TURN[cut..]],
            );
            assert_eq!(bytes(&events), AGENT_TURN, "cut at {cut}");
            assert_eq!(calls_of(&events), whole, "cut at {cut}");
        }
    }

    #[test]
    fn a_call_written_as_python_where_the_name_goes_names_no_call() {
        let output = concat!(
            "</think>I'll read both files.",
            "<tool_call>Read(filed_path</arg_key><arg_value>/workspace/reproduce_issue.java",
            "</arg_value>></tool_call>",
            "<tool_call>Bash<arg_key>command</arg_key><arg_value>ls -la /workspace</arg_value>",
            "</tool_call>"
        );
        let events = run_with(coding_tools(), PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls_of(&events),
            [("Bash".to_string(), value!({"command": "ls -la /workspace"}))]
        );
        assert_eq!(content(&events), "I'll read both files.");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::TextWhereTheNameShouldBe }
                if text.text.is_empty()
        )));
        assert_eq!(
            refused(&events),
            "Read(filed_path</arg_key><arg_value>/workspace/reproduce_issue.java</arg_value>></tool_call>"
        );
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
        let output =
            "</think>Let me look:<tool_call>Read(file_path=\"/workspace/x.java\")</tool_call>";
        let events = run_with(coding_tools(), PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Let me look:");
        assert!(calls_of(&events).is_empty());
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
        for output in [
            "</think>Let me look:<tool_call>Read(offset=10)</tool_call>",
            "</think>Let me look:<tool_call>Ls()</tool_call>",
        ] {
            let events = run_with(coding_tools(), PROMPT, &[output]);
            assert_eq!(bytes(&events), output);
            assert!(calls_of(&events).is_empty(), "{output}");
            assert!(
                events
                    .iter()
                    .any(|event| matches!(event, Event::Malformed { .. })),
                "{output}"
            );
            assert!(
                matches!(events.last(), Some(Event::Finish { tool_calls: 0, .. })),
                "{output}"
            );
        }
    }

    fn stock_tools() -> Declared {
        let tool = |name: &str, parameters: serde_json::Value| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Default::default(),
            },
        };
        let schema =
            |properties: serde_json::Value| value!({"type": "object", "properties": properties});
        Declared::of(&[
            tool(
                "get_stock_info",
                schema(value!({"company": {"type": "string"}})),
            ),
            tool(
                "todo",
                schema(
                    value!({"type": {"type": "string"}, "items": {"type": "array"}, "when": {"type": "object"}}),
                ),
            ),
            tool(
                "searchHotels",
                schema(value!({"location": {"type": "string"}})),
            ),
        ])
    }

    #[test]
    fn a_call_written_as_python_inside_the_tag_is_refused_whole_and_the_tagged_form_reads() {
        struct Case {
            output: &'static str,
            refused: &'static str,
        }
        let cases = [
            Case {
                output: "</think><tool_call>get_stock_info(company=\"Apple\")</tool_call>",
                refused: "get_stock_info(company=\"Apple\")</tool_call>",
            },
            Case {
                output: concat!(
                    "</think><tool_call>todo(type=\"add\", items=[{\"title\": \"Buy milk\", ",
                    "\"tags\": [\"home\", \"food\"]}], when={\"day\": 1, \"hour\": 9})</tool_call>"
                ),
                refused: concat!(
                    "todo(type=\"add\", items=[{\"title\": \"Buy milk\", ",
                    "\"tags\": [\"home\", \"food\"]}], when={\"day\": 1, \"hour\": 9})</tool_call>"
                ),
            },
            Case {
                output: concat!(
                    "</think><tool_call>searchHotels(location=\"San Diego\")",
                    "<tool_call>searchHotels(location=\"San Diego\")"
                ),
                refused: concat!(
                    "searchHotels(location=\"San Diego\")",
                    "<tool_call>searchHotels(location=\"San Diego\")"
                ),
            },
        ];
        for case in &cases {
            for pieces in plans(case.output) {
                let events = run_with(stock_tools(), PROMPT, &pieces);
                let place = || format!("{:?} in {} pieces", &case.output[..40], pieces.len());
                assert_eq!(bytes(&events), case.output, "{}", place());
                assert_eq!(content(&events), "", "{}", place());
                assert!(calls_of(&events).is_empty(), "{}", place());
                let malformed = malformed(&events);
                assert!(
                    malformed.iter().all(|(_, text)| text.is_empty()),
                    "{}: {malformed:?}",
                    place()
                );
                assert_eq!(
                    malformed.first().map(|(why, _)| *why),
                    Some(MalformedReason::TextWhereTheNameShouldBe),
                    "{}",
                    place()
                );
                assert_eq!(refused(&events), case.refused, "{}", place());
                assert!(
                    matches!(events.last(), Some(Event::Finish { tool_calls: 0, .. })),
                    "{}",
                    place()
                );
            }
        }
        let output = concat!(
            "</think><tool_call>get_stock_info<arg_key>company</arg_key>",
            "<arg_value>Apple</arg_value></tool_call>"
        );
        for pieces in plans(output) {
            let events = run_with(stock_tools(), PROMPT, &pieces);
            assert_eq!(bytes(&events), output, "{} pieces", pieces.len());
            assert_eq!(
                calls_of(&events),
                [("get_stock_info".to_string(), value!({"company": "Apple"}))],
                "{} pieces",
                pieces.len()
            );
            assert_eq!(content(&events), "", "{} pieces", pieces.len());
            assert!(malformed(&events).is_empty(), "{} pieces", pieces.len());
            assert_eq!(refused(&events), "", "{} pieces", pieces.len());
            assert!(
                matches!(events.last(), Some(Event::Finish { tool_calls: 1, .. })),
                "{} pieces",
                pieces.len()
            );
        }
    }

    #[test]
    fn a_call_written_as_python_after_the_text_is_refused_whole_and_the_text_is_content() {
        let output =
            "</think>Let me check.<tool_call>get_stock_info(company=\"Apple\")</tool_call>";
        for pieces in plans(output) {
            let events = run_with(stock_tools(), PROMPT, &pieces);
            let place = || format!("{} pieces", pieces.len());
            assert_eq!(bytes(&events), output, "{}", place());
            assert_eq!(content(&events), "Let me check.", "{}", place());
            assert!(calls_of(&events).is_empty(), "{}", place());
            let malformed = malformed(&events);
            assert!(
                malformed.iter().all(|(_, text)| text.is_empty()),
                "{}: {malformed:?}",
                place()
            );
            assert_eq!(
                malformed.first().map(|(why, _)| *why),
                Some(MalformedReason::TextWhereTheNameShouldBe),
                "{}",
                place()
            );
            assert_eq!(
                refused(&events),
                "get_stock_info(company=\"Apple\")</tool_call>",
                "{}",
                place()
            );
            assert!(
                matches!(events.last(), Some(Event::Finish { tool_calls: 0, .. })),
                "{}",
                place()
            );
        }
    }

    const RECORDED_STRAY_CLOSE: &str = concat!(
        "The user wants to perform a t-test between two datasets:\n- Dataset A: [12, 24, 36]\n",
        "- Dataset B: [15, 30, 45]\n\nI have the t_test function available. Let me call it with ",
        "these datasets.</think>I'll perform a t-test to check if there's a statistically significant ",
        "difference between these two datasets.<tool_call>t_test<arg_key>dataset_A</arg_key><arg_value>",
        "[12, 24, 36]</arg_value><arg_key>dataset_B</arg_key><arg_value>[15, 30, 45]</arg_value>",
        "</arg_value></tool_call>",
    );
    const RECORDED_KEY_NEVER_OPENED: &str = concat!(
        "The user wants to know:\n1. President in 1980\n2. President in 2016\n3. Vice President ",
        "in 1975\n4. Vice President in 2011\n\nI have a tool `get_president_and_vp_for_year` ",
        "that takes a year and position. I need to make 4 calls. These are all independent, so ",
        "I can make them all in the same block.\n\nWait, the tool takes a single year parameter. ",
        "I need to call it 4 times - once for each year. Since they're independent, I should ",
        "make all calls in the same block.</think>I'll look up the presidents and vice presidents ",
        "for those years. Since these are independent lookups, I'll make all the calls at once:<tool_call>",
        "get_president_and_vp_for_year<arg_key>year</arg_key><arg_value>1980</arg_value></tool_call>",
        "<tool_call>get_president_and_vp_for_year<arg_key>year</arg_key><arg_value>2016</arg_value>",
        "</tool_call><tool_call>get_president_and_vp_for_year</arg_key><arg_value>1975</arg_value>",
        "</tool_call><tool_call>get_president_and_vp_for_year</arg_key><arg_value>2011</arg_value>",
        "</tool_call>",
    );
    const RECORDED_KEYS_CLOSED_BY_VALUE_CLOSES: &str = concat!(
        "The user wants to:\n1. Get transaction history for account '00125648' for the past 7 ",
        "days\n2. Calculate the total balance\n\nI have two tools available:\n- bank_getTransactionHistory ",
        "- retrieves transaction history\n- bank_calculateBalance - calculates balance\n\nThese ",
        "are independent calls (the balance calculation doesn't depend on the transaction history ",
        "result), so I can make both calls in the same block.\n\nLet me call both functions.</think>",
        "I'll retrieve your transaction history and calculate your balance for you.<tool_call>",
        "bank_get_transaction_history<arg_key>account: </arg_value>\"00125648\"</arg_value><arg_key>",
        "days: 7</arg_value></tool_call><tool_call>bank_calculate_balance<arg_key>account</arg_key>",
        "<arg_value>00125648</arg_value></tool_call>",
    );
    const RECORDED_PYTHON_WITH_TAGS: &str = concat!(
        "The user wants me to calculate:\n1. 3^5 = 243\n2. 2^3 = 8\n\nThese are independent calculations, ",
        "so I can call the power function twice. Actually, I could make both calls in the same ",
        "block since they're independent.</think>I'll calculate both operations for you.<tool_call>",
        "math_power_function(base</arg_key>3,exponent</arg_key>5)</tool_call><tool_call>math_power_function(base</arg_key>",
        "2,exponent</arg_key>3)</tool_call>",
    );
    const RECORDED_PROSE_THEN_A_CALL: &str = concat!(
        "The user wants to predict the evolutionary rate for Homo sapiens over the next 50 years ",
        "using the Darwin model. I have a tool called \"prediction_evolution\" that predicts ",
        "evolutionary rates for a species over a timeframe.\n\nLet me call it with species=\"Homo ",
        "sapiens\" and years=50.</think><tool_call>modify text with tool call<tool_call>prediction_evolution<arg_key>",
        "species</arg_key><arg_value>Homo sapiens</arg_value><arg_key>years</arg_key><arg_value>",
        "50</arg_value></tool_call>",
    );
    const RECORDED_NAME_WITH_A_SPACE: &str = concat!(
        "The user wants to know the probability of rolling a six on a six-sided die twice in ",
        "a row. I have a tool for this: probability_dice_roll with desired_number and number_of_rolls ",
        "parameters.\n\nThe probability of rolling a 6 on a fair die is 1/6. Rolling it twice ",
        "in a row: (1/6)\u{b2} = 1/36.\n\nLet me call the tool with desired_number=6, number_of_rolls=2.</think>",
        "<tool_call>probability_dice roll<arg_key>number_of_rolls</arg_key><arg_value>2</arg_value>",
        "<arg_key>desired_number</arg_key><arg_value>6</arg_value></tool_call>",
    );

    fn recorded_tools() -> Declared {
        let tool = |name: &str, parameters: serde_json::Value| Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Default::default(),
            },
        };
        let schema =
            |properties: serde_json::Value| value!({"type": "object", "properties": properties});
        Declared::of(&[
            tool(
                "t_test",
                schema(
                    value!({"dataset_A": {"type": "array"}, "dataset_B": {"type": "array"}, "alpha": {"type": "number"}}),
                ),
            ),
            tool(
                "get_president_and_vp_for_year",
                schema(value!({"year": {"type": "integer"}, "position": {"type": "string"}})),
            ),
            tool(
                "bank_get_transaction_history",
                schema(value!({"account": {"type": "string"}, "days": {"type": "integer"}})),
            ),
            tool(
                "bank_calculate_balance",
                schema(
                    value!({"account": {"type": "string"}, "transactions": {"type": "array"}, "starting_balance": {"type": "number"}}),
                ),
            ),
            tool(
                "math_power",
                schema(
                    value!({"base": {"type": "integer"}, "exponent": {"type": "integer"}, "mod": {"type": "number"}}),
                ),
            ),
            tool(
                "prediction_evolution",
                schema(
                    value!({"species": {"type": "string"}, "years": {"type": "integer"}, "model": {"type": "string"}}),
                ),
            ),
            tool(
                "probability_dice_roll",
                schema(
                    value!({"desired_number": {"type": "integer"}, "number_of_rolls": {"type": "integer"}, "die_sides": {"type": "integer"}}),
                ),
            ),
        ])
    }

    fn refused(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn malformed<'a>(events: &'a [Event<'_>]) -> Vec<(MalformedReason, &'a str)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } => Some((*why, &*text.text)),
                _ => None,
            })
            .collect()
    }

    fn plans(output: &str) -> Vec<Vec<&str>> {
        let starts: Vec<usize> = output.char_indices().map(|(at, _)| at).skip(1).collect();
        let mut plans = vec![vec![output]];
        let mut chars = Vec::with_capacity(starts.len() + 1);
        let mut from = 0;
        for &at in &starts {
            chars.push(&output[from..at]);
            from = at;
        }
        chars.push(&output[from..]);
        plans.push(chars);
        plans.extend(starts.iter().map(|&at| vec![&output[..at], &output[at..]]));
        plans
    }

    #[test]
    fn a_botched_block_leaves_no_debris_in_the_content_and_is_counted() {
        enum Arguments {
            Whole(serde_json::Value),
            None,
        }
        struct Case {
            output: &'static str,
            content: &'static str,
            calls: Vec<(&'static str, Arguments)>,
            first: MalformedReason,
            refused: &'static str,
        }
        let cases = [
            Case {
                output: RECORDED_STRAY_CLOSE,
                content: "I'll perform a t-test to check if there's a statistically significant difference between these two datasets.",
                calls: vec![("t_test", Arguments::Whole(value!({"dataset_A": [12, 24, 36], "dataset_B": [15, 30, 45]})))],
                first: MalformedReason::TagOutOfPlace,
                refused: "</arg_value>",
            },
            Case {
                output: RECORDED_KEY_NEVER_OPENED,
                content: "I'll look up the presidents and vice presidents for those years. Since these are independent lookups, I'll make all the calls at once:",
                calls: vec![
                    ("get_president_and_vp_for_year", Arguments::Whole(value!({"year": 1980}))),
                    ("get_president_and_vp_for_year", Arguments::Whole(value!({"year": 2016}))),
                    ("get_president_and_vp_for_year", Arguments::None),
                    ("get_president_and_vp_for_year", Arguments::None),
                ],
                first: MalformedReason::TagOutOfPlace,
                refused: "</arg_key><arg_value>1975</arg_value></arg_key><arg_value>2011</arg_value>",
            },
            Case {
                output: RECORDED_KEYS_CLOSED_BY_VALUE_CLOSES,
                content: "I'll retrieve your transaction history and calculate your balance for you.",
                calls: vec![
                    ("bank_get_transaction_history", Arguments::None),
                    ("bank_calculate_balance", Arguments::Whole(value!({"account": "00125648"}))),
                ],
                first: MalformedReason::TagCutShort,
                refused: "<arg_key>account: </arg_value>\"00125648\"</arg_value><arg_key>days: 7</arg_value>",
            },
            Case {
                output: RECORDED_PYTHON_WITH_TAGS,
                content: "I'll calculate both operations for you.",
                calls: vec![],
                first: MalformedReason::TextWhereTheNameShouldBe,
                refused: concat!(
                    "math_power_function(base</arg_key>3,exponent</arg_key>5)</tool_call>",
                    "math_power_function(base</arg_key>2,exponent</arg_key>3)</tool_call>"
                ),
            },
            Case {
                output: RECORDED_PROSE_THEN_A_CALL,
                content: "",
                calls: vec![("prediction_evolution", Arguments::Whole(value!({"species": "Homo sapiens", "years": 50})))],
                first: MalformedReason::TextWhereTheNameShouldBe,
                refused: "modify text with tool call<tool_call>",
            },
            Case {
                output: RECORDED_NAME_WITH_A_SPACE,
                content: "",
                calls: vec![],
                first: MalformedReason::TextWhereTheNameShouldBe,
                refused: concat!(
                    "probability_dice roll<arg_key>number_of_rolls</arg_key><arg_value>2</arg_value>",
                    "<arg_key>desired_number</arg_key><arg_value>6</arg_value></tool_call>"
                ),
            },
        ];
        for case in &cases {
            for pieces in plans(case.output) {
                let events = run_with(recorded_tools(), PROMPT, &pieces);
                let place = || format!("{:?} in {} pieces", &case.output[..40], pieces.len());
                assert_eq!(bytes(&events), case.output, "{}", place());
                assert_eq!(content(&events), case.content, "{}", place());
                let read = calls(&events);
                assert_eq!(read.len(), case.calls.len(), "{}: {read:?}", place());
                for ((name, expected), (read_name, text)) in case.calls.iter().zip(&read) {
                    assert_eq!(read_name, name, "{}", place());
                    let value = serde_json::from_str::<serde_json::Value>(text);
                    match expected {
                        Arguments::Whole(whole) => {
                            assert_eq!(value.ok().as_ref(), Some(whole), "{}: {text:?}", place());
                        }
                        Arguments::None => assert_eq!(text, "", "{}", place()),
                    }
                }
                let malformed = malformed(&events);
                assert!(
                    malformed.iter().all(|(_, text)| text.is_empty()),
                    "{}: {malformed:?}",
                    place()
                );
                assert_eq!(
                    malformed.first().map(|(why, _)| *why),
                    Some(case.first),
                    "{}",
                    place()
                );
                assert_eq!(refused(&events), case.refused, "{}", place());
                assert!(
                    matches!(
                        events.last(),
                        Some(Event::Finish { tool_calls, .. }) if *tool_calls as usize == case.calls.len()
                    ),
                    "{}",
                    place()
                );
            }
        }
    }

    #[test]
    fn a_call_whose_every_pair_the_syntax_refused_is_no_whole_call_to_any_client() {
        use crate::adapt;
        const OUTPUT: &str = concat!(
            "</think><tool_call>add_integers<arg_key>a</arg_key>17</arg_value>",
            "<arg_key>b</arg_key>25</arg_value></tool_call>"
        );
        let said = the_same_at_every_cut(|pieces| run(PROMPT, pieces), OUTPUT);
        assert_eq!(said.content, "");
        assert_eq!(said.reasoning, "");
        assert_eq!(said.calls, [("add_integers".to_string(), String::new())]);

        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        let reasons: Vec<MalformedReason> = events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } => {
                    assert!(text.text.is_empty(), "{event:?}");
                    Some(*why)
                }
                _ => None,
            })
            .collect();
        assert!(
            reasons.contains(&MalformedReason::TextBetweenTags)
                && reasons.contains(&MalformedReason::TagOutOfPlace),
            "{reasons:?}"
        );
        let refused: String = events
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
            refused.contains("17") && refused.contains("25"),
            "{refused:?}"
        );

        let choice = adapt::chat::message(0, &events);
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(choice.message.content, None);
        let calls = choice.message.tool_calls.as_deref().expect("a call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "add_integers");
        let arguments = calls[0].function.arguments.as_deref().expect("arguments");
        assert!(
            serde_json::from_str::<serde_json::Value>(arguments).is_err(),
            "{arguments:?} reads as a whole value"
        );

        let output = adapt::responses::output("resp", &events);
        let items = serde_json::to_value(&output.items).expect("wire");
        assert_eq!(items.as_array().map(Vec::len), Some(1), "{items}");
        assert_eq!(items[0]["type"], "function_call", "{items}");
        assert_eq!(items[0]["name"], "add_integers", "{items}");
        assert_eq!(items[0]["status"], "incomplete", "{items}");

        let message = adapt::messages::output(&events);
        assert!(message.refused.is_empty(), "{:?}", message.refused);
        let blocks = serde_json::to_value(&message.content).expect("wire");
        assert_eq!(blocks[0]["type"], "tool_use", "{blocks}");
        assert_eq!(blocks[0]["input"], serde_json::json!({}), "{blocks}");
    }
}
