//! MiniCPM5: reasoning between `<think>` and `</think>`, each call between `<function name="…">`
//! and `</function>` as `<param name="…">` tags, no block around the calls.
use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::attributed,
};

/// The MiniCPM5 table.
pub fn minicpm5() -> Format {
    Format::new("minicpm5")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("function_open", "<function name=\"")
        .terminal("function_close", attributed::Tags::MINICPM5.invoke_close)
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("function", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "function_open", "function")
        .transition("reasoning", "function_open", "function")
        .transition("function", "function_close", "content")
        .recovery_transition("function", "function_open", "function")
        .calls(CallSyntax::Attributed(attributed::Tags::MINICPM5))
        .opens_turn("<|im_start|>assistant")
        .with_layout(super::thought_layout("</think>", "\n\n", "\n"))
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        adapt,
        engine::Engine,
        event::{CallEnd, DropReason, Event, Events, FinishReason},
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
            tool(
                "submit_patch",
                value!({"type": "object", "properties": {
                    "patch": {"type": "string"},
                }}),
            ),
        ]
    }

    fn declared() -> Declared {
        Declared::of(&tools())
    }

    const PROMPT: &str = "<|im_start|>assistant\n";

    const OUTPUT: &str = concat!(
        "<think>\nThe user wants two songs.\n</think>\n\nTwo songs, then.\n",
        "<function name=\"spotify_play\"><param name=\"artist\">Taylor Swift</param>",
        "<param name=\"duration\">20</param></function>\n",
        "<function name=\"spotify_play\"><param name=\"artist\">Maroon 5</param>",
        "<param name=\"duration\">15</param></function>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut Engine::new(minicpm5(), declared()), prompt, pieces)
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
    fn a_rendered_turn_gives_its_thought_its_content_and_two_calls_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(reasoning(&events), "\nThe user wants two songs.\n");
        // The newlines around the thought and the one after the content are the model's; the
        // one between the calls is the template's spacing, dropped.
        assert_eq!(content(&events), "\n\nTwo songs, then.\n");
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"artist": "Taylor Swift", "duration": 20}"#
        );
        assert_eq!(
            arguments_of(&events, 1),
            r#"{"artist": "Maroon 5", "duration": 15}"#
        );
        let names: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { name, .. } => Some(name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names, ["spotify_play", "spotify_play"]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { index: 1, source, .. } if source.text == "</function>"
        )));
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_cdata_value_is_the_text_inside_the_section_however_it_is_cut() {
        let call = concat!(
            "<function name=\"submit_patch\"><param name=\"patch\"><![CDATA[--- a/x\n+++ b/x\n",
            "+if a < b && c:]]></param></function>"
        );
        let whole = run(PROMPT, &[call]);
        assert_eq!(bytes(&whole), call);
        assert_eq!(
            arguments_of(&whole, 0),
            r#"{"patch": "--- a/x\n+++ b/x\n+if a < b && c:"}"#
        );
        assert!(malformed(&whole).is_empty());
        let pieces: Vec<&str> = {
            let a = call.find("CDATA").expect("opener");
            let b = call.find("+++").expect("text");
            let c = call.find("]]>").expect("closer") + 1;
            vec![&call[..a], &call[a..b], &call[b..c], &call[c..]]
        };
        let cut = run(PROMPT, &pieces);
        assert_eq!(bytes(&cut), call);
        assert_eq!(arguments_of(&cut, 0), arguments_of(&whole, 0));
        assert!(malformed(&cut).is_empty());
    }

    #[test]
    fn a_whole_value_in_a_cdata_section_followed_by_a_word_is_the_sections_text() {
        let call = concat!(
            "<function name=\"spotify_play\"><param name=\"tags\"><![CDATA[['pop', 'live']]]>tail",
            "</param><param name=\"duration\">15</param></function>"
        );
        let said = the_same_at_every_cut(|pieces| run(PROMPT, pieces), call);
        assert_eq!(
            said.calls,
            vec![(
                "spotify_play".to_string(),
                r#"{"tags": ["pop", "live"], "duration": 15"#.to_string()
            )]
        );
        let events = run(PROMPT, &[call]);
        assert_eq!(bytes(&events), call);
        assert_eq!(malformed(&events), vec![""]);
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
        assert_eq!(refused, ["tail"]);
        assert_eq!(
            adapt::chat::message(0, &events)
                .message
                .content
                .as_deref()
                .unwrap_or(""),
            ""
        );
    }

    #[test]
    fn a_boolean_and_a_list_are_typed_by_the_tool_as_python_prints_them() {
        let call = concat!(
            "<function name=\"spotify_play\"><param name=\"shuffle\">True</param>",
            "<param name=\"tags\">['pop', 'live']</param></function>"
        );
        let events = run(PROMPT, &[call]);
        assert_eq!(bytes(&events), call);
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"shuffle": true, "tags": ["pop", "live"]}"#
        );
    }

    #[test]
    fn a_call_right_after_the_thought_and_a_string_cut_across_pieces_stream() {
        let pieces = [
            "<think>\n\n</think>\n\n<function name=\"spotify_pl",
            "ay\"><param name=\"artist\">Tay",
            "lor Swift</param></function>",
        ];
        let events = run(PROMPT, &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        // An empty thought is the newline after `<think>` and the one before `</think>`; the two
        // between the thought and the call are the template's spacing, not content.
        assert_eq!(reasoning(&events), "\n\n");
        assert_eq!(content(&events), "");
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
    }

    #[test]
    fn a_stream_cut_inside_a_call_closes_nothing_and_still_ends_the_call() {
        let mut parser = Engine::new(minicpm5(), declared());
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
                    text: "<function name=\"spotify_play\"><param name=\"artist\">Tay",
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
    fn text_between_two_calls_is_content_and_both_calls_are_read() {
        let output = concat!(
            "The first song.\n",
            "<function name=\"spotify_play\"><param name=\"artist\">Taylor Swift</param>",
            "<param name=\"duration\">20</param></function>\n",
            "Then the second.\n",
            "<function name=\"spotify_play\"><param name=\"artist\">Maroon 5</param>",
            "<param name=\"duration\">15</param></function>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "The first song.\n\nThen the second.\n");
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"artist": "Taylor Swift", "duration": 20}"#
        );
        assert_eq!(
            arguments_of(&events, 1),
            r#"{"artist": "Maroon 5", "duration": 15}"#
        );
        assert!(malformed(&events).is_empty());
    }

    #[test]
    fn a_call_left_unclosed_ends_at_the_next_opener_after_its_end() {
        let missing_close = "<function name=\"spotify_play\"><param name=\"artist\">a</param>\
            <function name=\"spotify_play\"><param name=\"artist\">b</param></function>";
        let events = run(PROMPT, &[missing_close]);
        assert_eq!(bytes(&events), missing_close);
        assert!(malformed(&events).is_empty());
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd {
                index: 0,
                ended: CallEnd::Closed,
                source,
            } if source.text.is_empty()
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd {
                index: 1,
                ended: CallEnd::Closed,
                source,
            } if source.text == "</function>"
        )));
        let dropped: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::Wrapper,
                } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(dropped, ["<function name=\"", "<function name=\""]);
        let s = the_same_at_every_cut(|p| run(PROMPT, p), missing_close);
        assert_eq!(s.calls.len(), 2);
        assert_eq!(s.calls[1].1, r#"{"artist": "b"}"#);
        let cdata_injection = "<function name=\"spotify_play\"><param name=\"artist\">\
            <![CDATA[x</param><function name=\"spotify_play\"><param name=\"artist\">b]]>\
            </param></function>";
        assert_eq!(bytes(&run(PROMPT, &[cdata_injection])), cdata_injection);
        let s = the_same_at_every_cut(|p| run(PROMPT, p), cdata_injection);
        assert_eq!((s.calls.len(), s.calls[0].0.as_str()), (1, "spotify_play"));
        let cdata_double = "<function name=\"spotify_play\"><param name=\"artist\">\
            <![CDATA[x</param><function name=\"a\"><param name=\"p\">1</param>\
            <function name=\"b\"><param name=\"q\">2]]></param></function>";
        assert_eq!(bytes(&run(PROMPT, &[cdata_double])), cdata_double);
        let s = the_same_at_every_cut(|p| run(PROMPT, p), cdata_double);
        assert_eq!((s.calls.len(), s.calls[0].0.as_str()), (1, "spotify_play"));
        let mistyped_cdata_close = "<function name=\"spotify_play\"><param name=\"artist\">\
            <![CDATA[<div>x</div>>]</param><param name=\"duration\">20</param></function>";
        let mistyped = run(PROMPT, &[mistyped_cdata_close]);
        assert_eq!(bytes(&mistyped), mistyped_cdata_close);
        assert!(malformed(&mistyped).is_empty());
        assert_eq!(
            arguments_of(&mistyped, 0),
            r#"{"artist": "<div>x</div>>]", "duration": 20}"#
        );
        let closed_cdata_then_recovery = "<function name=\"spotify_play\"><param name=\"artist\">\
            <![CDATA[a]]></param><function name=\"spotify_play\"><param name=\"artist\">b\
            </param></function>";
        let s = the_same_at_every_cut(|p| run(PROMPT, p), closed_cdata_then_recovery);
        assert_eq!(s.calls.len(), 2);
        assert_eq!(s.calls[0].1, r#"{"artist": "a"}"#);
        assert_eq!(s.calls[1].1, r#"{"artist": "b"}"#);
        let s = the_same_at_every_cut(
            |p| run(PROMPT, p),
            "<function name=\"spotify_play\"><param name=\"artist\"><![CDATA[a <function name=\"x\"> b]]></param></function>",
        );
        assert_eq!(s.calls[0].1, r#"{"artist": "a <function name=\"x\"> b"}"#);
        let s = the_same_at_every_cut(
            |p| run(PROMPT, p),
            "<function name=\"spotify_play\"><param name=\"artist\">a <function name=\"x\"> b</param></function>",
        );
        assert_eq!(s.calls[0].1, r#"{"artist": "a <function name=\"x\"> b"}"#);
        for one_call in [
            "<function name=\"spotify_play\" <function name=\"x\"><param name=\"artist\">b</param></function>",
            "<function name=\"spotify_play\"><param name=\"a<function name=\"x\">b</param></function>",
            "<function name=\"spotify_play\"><param name=\"artist\" <function name=\"x\">b</param></function>",
            "<function name=\"spotify_play\"><param name=\"artist\">a</param> Note: <function name=\"x\"> opens a call.</function>",
            "<function name=\"spotify_play\"><param name=\"artist\">a</param> <param<function name=\"x\"><param name=\"artist\">b</param></function>",
        ] {
            let s = the_same_at_every_cut(|p| run(PROMPT, p), one_call);
            assert_eq!((s.calls.len(), s.calls[0].0.as_str()), (1, "spotify_play"));
        }
        let s = the_same_at_every_cut(
            |p| run(PROMPT, p),
            "<function name=\"<function name=\"x\"><param name=\"artist\">b</param></function>",
        );
        assert_eq!(
            (s.calls.len(), s.calls[0].0.as_str()),
            (1, "<function name=")
        );
        let s = the_same_at_every_cut(
            |p| run(PROMPT, p),
            "<function name=\"spotify_play\"><param name=\"artist\">a</param>\n<function name=\"spotify_play\"><param name=\"artist\">b</param></function>",
        );
        assert_eq!(s.calls.len(), 2);
    }

    #[test]
    fn the_table_validates() {
        minicpm5().validate().expect("a valid table");
    }

    const FORCED_CALL: &str =
        "<function name=\"spotify_play\"><param name=\"artist\">Taylor Swift</param></function>";

    #[test]
    fn a_prompt_with_thinking_off_has_written_the_templates_two_newlines_itself() {
        use crate::testing::a_forced_tag_after_a_prompt_that_wrote_the_templates_text;
        a_forced_tag_after_a_prompt_that_wrote_the_templates_text(
            &minicpm5(),
            &tools(),
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            PROMPT,
            "<function name=\"",
        );
    }

    #[test]
    fn a_forced_call_after_the_thoughts_close_begins_with_the_templates_two_newlines() {
        a_forced_tag_begins_with_the_templates_text(
            &minicpm5(),
            &tools(),
            "</think>",
            "\n\n",
            "<function name=\"",
        );
    }

    #[test]
    fn a_forced_call_written_after_the_thoughts_close_reads_as_the_call_after_the_thought() {
        let thought = "\nThe user wants a song; the call follows.\n";
        let output = format!("<think>{thought}</think>\n\n{FORCED_CALL}");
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

    #[test]
    fn a_call_opener_inside_the_thought_opens_the_call() {
        // The tag lets no engine start a call inside the thought; this pins the reading
        // for an engine whose reasoning gate took the opener for the thought's end.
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
