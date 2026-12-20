//! MiniMax M3: reasoning in `<mm:think>`, calls as `<invoke>` XML trees in `<tool_call>`, and the
//! separator `]<]minimax[>[` before every tag, dropped wherever it stands.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::xml,
};

/// The separator token the template writes before every tag, dropped wherever it stands.
pub const SEPARATOR: &str = "]<]minimax[>[";

/// Closers after text or calls stay literal, except `</invoke>` and `</tool_call>` with the
/// separator right before them: template markup, dropped with the separator.
pub fn minimax_m3() -> Format {
    Format::new("minimax_m3")
        .terminal("think_open", "<mm:think>")
        .terminal("think_close", "</mm:think>")
        .terminal("calls_open", "<tool_call>")
        .terminal("calls_close", "</tool_call>")
        .terminal("invoke_open", "<invoke name=\"")
        .terminal("invoke_close", xml::INVOKE_CLOSE)
        .ignores("separator", SEPARATOR)
        .state("start", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        // A completed call must not reopen the boundary-closer tolerance.
        .state("after_calls", Emits::Content)
        .state("calls", Emits::Wrapper)
        .state("invoke", Emits::Arguments)
        .transition("start", "think_open", "reasoning")
        .transition("start", "think_close", "content")
        .transition("reasoning", "think_close", "content")
        .leading_transition("start", "think_close", "content")
        .leading_transition("content", "think_close", "content")
        .transition("start", "calls_open", "calls")
        .transition("reasoning", "calls_open", "calls")
        .transition("content", "calls_open", "calls")
        .transition("after_calls", "calls_open", "calls")
        .transition("calls", "invoke_open", "invoke")
        .transition("invoke", "invoke_close", "calls")
        .transition("invoke", "invoke_open", "invoke")
        .transition("invoke", "calls_close", "after_calls")
        .transition("calls", "calls_close", "after_calls")
        .drops_closers_behind("separator", &["invoke_close", "calls_close"])
        .calls(CallSyntax::Xml)
        .opens_turn("]~b]ai\n")
        .bounds_answer_whitespace(32)
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::{CallEnd, DropReason, Event, MalformedReason},
        input::EngineFinish,
        testing::{
            arguments_of, bytes, content, drive, drive_to, dropped, endings, names, reasoning,
        },
        Declared,
    };

    const OUTPUT: &str = concat!(
        "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"ChaDri_change_drink\">",
        "]<]minimax[>[<drink_id>latte]<]minimax[>[</drink_id>]<]minimax[>[<new_preferences>",
        "]<]minimax[>[<size>large]<]minimax[>[</size>]<]minimax[>[<temperature>hot",
        "]<]minimax[>[</temperature>]<]minimax[>[</new_preferences>]<]minimax[>[</invoke>\n",
        "]<]minimax[>[</tool_call>"
    );

    fn tools() -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "alert".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "name": {"type": "string"},
                    "threshold": {"type": "number"},
                    "count": {"type": "integer"},
                    "enabled": {"type": "boolean"},
                    "recipients": {"type": "array", "items": {"type": "string"}},
                    "points": {"type": "array", "items": {"type": "object", "properties": {
                        "x": {"type": "integer"}, "label": {"type": "string"}}}},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "options": {"type": "object", "properties": {"id": {"type": "string"}}},
                    "orders": {"type": "array", "items": {"type": "object", "properties": {
                        "item": {"type": "string"}, "quantity": {"type": "integer"}}}},
                    "sep": {"type": "string"},
                    "meta": {"type": "object"},
                    "año": {"type": "integer"},
                    "cart": {"type": "object", "properties": {"item": {"type": "string"}}},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    fn run_with(declared: Declared, prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut Engine::new(minimax_m3(), declared), prompt, pieces)
    }

    fn declared(name: &str, parameters: serde_json::Value) -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    fn arguments(events: &[Event]) -> serde_json::Value {
        serde_json::from_str(&arguments_of(events, 0)).expect("the arguments are JSON")
    }

    fn separated(body: &str) -> String {
        body.replace('<', "]<]minimax[>[<")
    }

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        run_with(Declared::default(), prompt, pieces)
    }

    fn fragments_of<'a>(events: &'a [Event<'_>], call: u32) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { index, json, .. } if *index == call => {
                    Some(json.as_ref())
                }
                _ => None,
            })
            .collect()
    }

    fn ends(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|event| matches!(event, Event::ToolCallEnd { .. }))
            .count()
    }

    fn get_weather() -> Declared {
        declared(
            "get_weather",
            value!({"type": "object", "properties": {"city": {"type": "string"}}}),
        )
    }

    fn shown(events: &[Event]) -> Option<String> {
        chat::message(0, events).message.content
    }

    fn streamed(events: &[Event]) -> String {
        chat::deltas(0, events)
            .into_iter()
            .filter_map(|choice| choice.delta.content)
            .collect()
    }

    fn malformed(events: &[Event]) -> Vec<(String, MalformedReason)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } => Some((text.text.to_string(), *why)),
                _ => None,
            })
            .collect()
    }

    fn wrapped(inner: serde_json::Value, times: usize) -> serde_json::Value {
        (0..times).fold(inner, |value, _| value!({ "d": value }))
    }

    #[test]
    fn text_where_the_syntax_has_tags_keeps_the_models_whitespace_between_its_words() {
        let prose = "please note this and that";
        let dropped = |events: &[Event]| -> Vec<String> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Dropped {
                        text,
                        why: DropReason::Wrapper,
                    } => Some(text.text.to_string()),
                    _ => None,
                })
                .collect()
        };
        let refused = |events: &[Event]| -> Vec<String> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Dropped {
                        text,
                        why: DropReason::MalformedCall,
                    } => Some(text.text.to_string()),
                    _ => None,
                })
                .collect()
        };
        for output in [
            "<tool_call>\n<invoke name=\"get_weather\">\nplease note this and that\n<city>Paris</city>\n</invoke>\n</tool_call>",
            "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\nplease note this and that\n</invoke>\n</tool_call>",
        ] {
            let whole = run_with(get_weather(), "", &[output]);
            assert_eq!(bytes(&whole), output);
            assert_eq!(arguments_of(&whole, 0), r#"{"city": "Paris""#, "{output:?}");
            assert_eq!(
                malformed(&whole),
                vec![(String::new(), MalformedReason::TextBetweenTags); 5],
                "{output:?}"
            );
            assert_eq!(
                refused(&whole),
                ["please", " note", " this", " and", " that"],
                "{output:?}"
            );
            assert!(!dropped(&whole).contains(&" ".to_string()), "{output:?}");
            assert_eq!(shown(&whole), None, "{output:?}");
            assert_eq!(streamed(&whole), "", "{output:?}");
            let joined = |events: &[Event]| -> String {
                for (word, why) in malformed(events) {
                    assert_eq!(why, MalformedReason::TextBetweenTags);
                    assert_eq!(word, "");
                }
                refused(events).concat()
            };
            for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
                let events = run_with(get_weather(), "", &[&output[..cut], &output[cut..]]);
                assert_eq!(bytes(&events), output, "cut at {cut}");
                assert_eq!(joined(&events), prose, "cut at {cut}");
                assert_eq!(shown(&events), None, "cut at {cut}");
                assert_eq!(streamed(&events), "", "cut at {cut}");
            }
            let pieces: Vec<&str> = output
                .char_indices()
                .map(|(at, c)| &output[at..at + c.len_utf8()])
                .collect();
            let events = run_with(get_weather(), "", &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(joined(&events), prose);
            assert_eq!(streamed(&events), "");
        }
        let output = "<tool_call><invoke name=\"get_weather\">please ]<]minimax[>[note this<city>Paris</city></invoke></tool_call>";
        let events = run_with(get_weather(), "", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(shown(&events), None);
        assert_eq!(refused(&events).concat(), "please note this");
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris""#);
    }

    #[test]
    fn prose_between_two_invokes_reaches_the_client_as_the_model_wrote_it() {
        let output = concat!(
            "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n</invoke>\n",
            "and also this one\n",
            "<invoke name=\"get_weather\">\n<city>Rome</city>\n</invoke>\n</tool_call>"
        );
        let prose = "and also this one";
        let whole = run_with(get_weather(), "", &[output]);
        assert_eq!(bytes(&whole), output);
        assert_eq!(names(&whole), ["get_weather", "get_weather"]);
        assert_eq!(arguments_of(&whole, 0), r#"{"city": "Paris"}"#);
        assert_eq!(arguments_of(&whole, 1), r#"{"city": "Rome"}"#);
        let expected: Vec<(String, MalformedReason)> = ["and", " also", " this", " one"]
            .into_iter()
            .map(|word| (word.to_string(), MalformedReason::TextBetweenCalls))
            .collect();
        assert_eq!(malformed(&whole), expected);
        assert_eq!(shown(&whole).as_deref(), Some(prose));
        assert_eq!(streamed(&whole), prose);
        for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
            let events = run_with(get_weather(), "", &[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            assert_eq!(
                names(&events),
                ["get_weather", "get_weather"],
                "cut at {cut}"
            );
            assert_eq!(shown(&events).as_deref(), Some(prose), "cut at {cut}");
            assert_eq!(streamed(&events), prose, "cut at {cut}");
        }
        let pieces: Vec<&str> = output
            .char_indices()
            .map(|(at, c)| &output[at..at + c.len_utf8()])
            .collect();
        let events = run_with(get_weather(), "", &pieces);
        assert_eq!(bytes(&events), output);
        assert_eq!(shown(&events).as_deref(), Some(prose));
        assert_eq!(streamed(&events), prose);
    }

    #[test]
    fn a_recorded_output_gives_its_call_with_its_nested_object_and_every_byte() {
        let events = run("", &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(names(&events), ["ChaDri_change_drink"]);
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temperature": "hot"}}"#
        );
        assert_eq!(ends(&events), 1);
        assert_eq!(content(&events), "");
        assert!(!events.iter().any(|e| matches!(e, Event::ReasoningStart)));
        assert!(events.contains(&dropped(SEPARATOR)));
        let held = format!("<drink_id>latte{SEPARATOR}</drink_id>");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallArguments { source, .. } if source.text.ends_with(&held)
        )));
    }

    #[test]
    fn leaves_are_typed_by_the_tools_at_every_depth_and_lists_come_from_items() {
        let body = concat!(
            "<name>12</name><threshold>5.0",
            "</threshold><count>007</count><enabled>true</enabled><recipients><item>a@x</item>",
            "<item>b@x</item></recipients><points><item><x>1</x><label>7</label></item></points>",
            "<tags></tags><options></options><extra>12</extra>",
            "<orders><item><item>burgers</item><quantity>5</quantity></item></orders>",
            "<sep> </sep><año>2024</año><meta><deep><item>1</item><item></item></deep></meta>",
        );
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated(body)
        );
        let output = output.as_str();
        let events = run_with(tools(), "", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            arguments_of(&events, 0),
            concat!(
                r#"{"name": "12", "threshold": 5.0, "count": 7, "enabled": true, "#,
                r#""recipients": ["a@x", "b@x"], "points": [{"x": 1, "label": "7"}], "#,
                r#""tags": [], "options": {}, "extra": 12, "#,
                r#""orders": [{"item": "burgers", "quantity": 5}], "sep": " ", "año": 2024, "#,
                r#""meta": {"deep": [1, null]}}"#
            )
        );
        let events = run("", &[output]);
        assert_eq!(
            arguments_of(&events, 0),
            concat!(
                r#"{"name": 12, "threshold": 5.0, "count": "007", "enabled": true, "#,
                r#""recipients": ["a@x", "b@x"], "points": [{"x": 1, "label": 7}], "#,
                r#""tags": "", "options": "", "extra": 12, "#,
                r#""orders": [["burgers", 5]], "sep": " ", "año": 2024, "#,
                r#""meta": {"deep": [1, null]}}"#
            )
        );
    }

    #[test]
    fn a_declared_string_streams_as_it_arrives_and_a_separator_inside_keeps_its_place() {
        let pieces = [
            "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Pa",
            "ris",
            SEPARATOR,
            "</name></invoke>\n</tool_call>",
        ];
        let events = run_with(tools(), "", &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(
            fragments_of(&events, 0),
            [r#"{"name": ""#, "Pa", "ris", "\"", "}"]
        );
        assert!(events.contains(&dropped(SEPARATOR)));
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let whole = run("", &[OUTPUT]);
        let said = (arguments_of(&whole, 0), names(&whole).len(), ends(&whole));
        for cut in 1..OUTPUT.len() {
            if !OUTPUT.is_char_boundary(cut) {
                continue;
            }
            let events = run("", &[&OUTPUT[..cut], &OUTPUT[cut..]]);
            assert_eq!(bytes(&events), OUTPUT, "cut at {cut}");
            assert_eq!(
                (
                    arguments_of(&events, 0),
                    names(&events).len(),
                    ends(&events)
                ),
                said,
                "cut at {cut}"
            );
        }
    }

    #[test]
    fn each_piece_of_an_elements_first_text_is_asked_once_whether_substance_came() {
        use crate::tagged::xml::ASKED;

        let asked: Vec<usize> = [250, 2_000, 16_000]
            .into_iter()
            .map(|deltas| {
                let mut pieces = vec!["</mm:think><tool_call>\n<invoke name=\"alert\"><note>"];
                pieces.resize(1 + deltas, "\n");
                pieces.extend(["x", "</note></invoke>\n</tool_call>"]);
                let whole = pieces.concat();
                let said = arguments_of(&run("", &[whole.as_str()]), 0);
                ASKED.with(|asked| asked.set(0));
                let events = run("", &pieces);
                assert_eq!(arguments_of(&events, 0), said, "{deltas} deltas");
                ASKED.with(|asked| asked.get())
            })
            .collect();
        assert_eq!(
            asked,
            [251, 2_001, 16_001],
            "whitespace a byte a delta, then x"
        );
    }

    #[test]
    fn each_elements_declared_kind_is_asked_once() {
        use crate::declared::KINDS_ASKED;

        let output = format!(
            "</mm:think>{}",
            separated(concat!(
                "<tool_call>\n<invoke name=\"alert\"><name>disk</name><points>",
                "<item><x>1</x><label>a</label></item><item><x>2</x><label>b</label></item>",
                "</points><options><id>7</id></options><tags></tags></invoke>\n</tool_call>",
            ))
        );
        let characters: Vec<&str> = output.split_inclusive(|_| true).collect();
        for pieces in [vec![output.as_str()], characters] {
            KINDS_ASKED.with(|asked| asked.set(0));
            let events = run_with(tools(), "", &pieces);
            assert_eq!(
                arguments(&events),
                value!({
                    "name": "disk",
                    "points": [{"x": 1, "label": "a"}, {"x": 2, "label": "b"}],
                    "options": {"id": "7"},
                    "tags": [],
                })
            );
            assert_eq!(
                KINDS_ASKED.with(|asked| asked.get()),
                11,
                "one ask an element: name, points, two items of x and label, options, id, tags \
                 ({} pieces)",
                pieces.len()
            );
        }
    }

    #[test]
    fn the_thought_is_the_models_to_write_or_to_close_empty() {
        let events = run("", &["<mm:think>A plan.</mm:think>Hello."]);
        assert_eq!(reasoning(&events), "A plan.");
        assert_eq!(content(&events), "Hello.");
        assert!(events.contains(&dropped("<mm:think>")));

        let events = run("", &["</mm:think>Hello!"]);
        assert_eq!(content(&events), "Hello!");
        assert!(events.contains(&dropped("</mm:think>")));
        assert!(!events.iter().any(|e| matches!(e, Event::ReasoningStart)));

        let events = run(
            "",
            &["</mm:think>Say <mm:think>x</mm:think>", SEPARATOR, " done"],
        );
        assert_eq!(content(&events), "Say <mm:think>x</mm:think> done");
        assert!(events.contains(&dropped(SEPARATOR)));

        let events = run("", &["Hello."]);
        assert_eq!(content(&events), "Hello.");
    }

    #[test]
    fn repeated_boundary_closers_preserve_content_at_every_chunk_boundary() {
        for (prompt, output, thought, answer) in [
            ("", "</mm:think></mm:think>答案", "", "答案"),
            ("", " \n</mm:think>\t</mm:think> 答案", "", " \n\t 答案"),
            (
                "",
                "<mm:think>思考</mm:think> </mm:think>\n答案",
                "思考",
                " \n答案",
            ),
            ("", "正文</mm:think>后续", "", "正文</mm:think>后续"),
            ("", "</mm:think></mm:thi", "", "</mm:thi"),
            (
                "",
                "<mm:think>思考</mm:think>正文</mm:think>后续",
                "思考",
                "正文</mm:think>后续",
            ),
            (
                "",
                "</mm:think>Say <mm:think>x</mm:think>",
                "",
                "Say <mm:think>x</mm:think>",
            ),
            (
                "]~b]ai\n<mm:think>",
                "思考</mm:think></mm:think>答案",
                "思考",
                "答案",
            ),
            ("]~b]ai\n</mm:think>", "</mm:think>答案", "", "答案"),
            (
                "]~b]ai\n</mm:think>正文",
                "</mm:think>后续",
                "",
                "</mm:think>后续",
            ),
            ("", "</mm:think> \n</mm:think>\t", "", ""),
        ] {
            let check = |pieces: &[&str]| {
                let events = run(prompt, pieces);
                assert_eq!(bytes(&events), output);
                assert_eq!(reasoning(&events), thought, "{prompt:?}: {pieces:?}");
                assert_eq!(content(&events), answer, "{prompt:?}: {pieces:?}");
                assert_eq!(
                    shown(&events).as_deref(),
                    (!answer.trim().is_empty()).then_some(answer)
                );
                assert_eq!(streamed(&events), answer);
            };
            check(&[output]);
            for (cut, _) in output.char_indices().skip(1) {
                check(&[&output[..cut], &output[cut..]]);
            }
            let chars: Vec<_> = output
                .char_indices()
                .map(|(at, ch)| &output[at..at + ch.len_utf8()])
                .collect();
            check(&chars);
        }
    }

    #[test]
    fn boundary_closers_do_not_strip_markers_after_calls_or_without_reasoning() {
        let output = concat!(
            "</mm:think></mm:think><tool_call><invoke name=\"f\"></invoke></tool_call>",
            "</mm:think>正文"
        );
        let events = run("", &[output]);
        assert_eq!(names(&events), ["f"]);
        assert_eq!(content(&events), "</mm:think>正文");
        assert_eq!(bytes(&events), output);

        let output = "</mm:think> <mm:think>思考</mm:think></mm:think>答案";
        let events = drive(
            &mut Engine::new(minimax_m3().without_reasoning(), Declared::default()),
            "",
            &[output],
        );
        assert_eq!(content(&events), output);
        assert_eq!(reasoning(&events), "");
    }

    #[test]
    fn boundary_closers_respect_content_policies_and_structural_tails() {
        for (format, output, answer) in [
            (minimax_m3().framing("content"), " </mm:think> hello", ""),
            (
                minimax_m3().keeps("content"),
                " </mm:think>hello</mm:think>",
                " hello</mm:think>",
            ),
            (minimax_m3().trims("content"), " </mm:think> hello", "hello"),
            (
                minimax_m3().structural_token("</mm:th"),
                "answer</mm:th",
                "answer</mm:th",
            ),
            (minimax_m3().structural_token("</mm:th"), "</mm:th", ""),
            (
                minimax_m3().structural_token("</mm:th"),
                "</mm:think></mm:th",
                "",
            ),
        ] {
            for cut in 0..=output.len() {
                let events = drive(
                    &mut Engine::new(format.clone(), Declared::default()),
                    "",
                    &[&output[..cut], &output[cut..]],
                );
                assert_eq!(bytes(&events), output, "{output:?}: {cut}");
                assert_eq!(content(&events), answer, "{output:?}: {cut}");
            }
        }
    }

    #[test]
    fn the_prompt_decides_where_the_output_starts_from_the_last_turn_opener() {
        let events = run("]~b]ai\n</mm:think>", &["Hello."]);
        assert_eq!(content(&events), "Hello.");
        assert!(!events.iter().any(|e| matches!(e, Event::ReasoningStart)));

        let events = run("]~b]ai\n<mm:think>", &["A plan.</mm:think>Hello."]);
        assert_eq!(events[0], Event::ReasoningStart);
        assert_eq!(reasoning(&events), "A plan.");
        assert_eq!(content(&events), "Hello.");

        // A calls block quoted in the user's turn moves nothing: the replay starts at the last
        // `]~b]ai\n`.
        let prompt = "]~b]user\nWhat does <tool_call>\n<invoke name=\"f\"> mean?[e~[\n]~b]ai\n";
        let events = run(prompt, &["</mm:think>It opens a call."]);
        assert_eq!(content(&events), "It opens a call.");
    }

    #[test]
    fn a_calls_block_inside_the_thought_ends_it_and_a_second_invoke_ends_the_first() {
        let output = concat!(
            "<mm:think>Plan.<tool_call>\n<invoke name=\"f\"><a>x</a><invoke name=\"g\"><b>y</b>",
            "</invoke>\n</tool_call>Done."
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reasoning(&events), "Plan.");
        assert_eq!(names(&events), ["f", "g"]);
        assert_eq!(arguments_of(&events, 0), r#"{"a": "x"}"#);
        assert_eq!(arguments_of(&events, 1), r#"{"b": "y"}"#);
        assert_eq!(ends(&events), 2);
        assert_eq!(content(&events), "Done.");
    }

    #[test]
    fn the_blocks_close_ends_an_invoke_left_open_and_the_prose_after_it_stays() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"f\">]<]minimax[>[<opts>]<]minimax[>[<a>1",
            "]<]minimax[>[</a><b>tex</tool_call>The weather is sunny."
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["f"]);
        // The block's close is the model's own end of the call: the leaf it found open is
        // written with its text, the object around it and the arguments close, and nothing is
        // refused.
        assert_eq!(arguments(&events), value!({"opts": {"a": 1, "b": "tex"}}));
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheParentsClose)]
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(content(&events), "The weather is sunny.");
        assert!(refused_bytes(&events).is_empty(), "{events:#?}");
    }

    #[test]
    fn a_stream_cut_inside_an_invoke_ends_the_call_with_its_arguments_cut() {
        let output = "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par";
        let stopped = run_with(tools(), "", &[output]);
        assert_eq!(bytes(&stopped), output);
        assert_eq!(
            fragments_of(&stopped, 0),
            [r#"{"name": ""#, "Par", "\"", "}"]
        );
        assert!(stopped.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::OpenAtTheStop } if text.text.is_empty()
        )));
        let events = drive_to(
            &mut Engine::new(minimax_m3(), tools()),
            "",
            &[output],
            EngineFinish::Length,
        );
        assert_eq!(bytes(&events), output);
        assert_eq!(fragments_of(&events, 0), [r#"{"name": ""#, "Par"]);
        assert_eq!(ends(&events), 1);
        let ended = events
            .iter()
            .position(|event| matches!(event, Event::ToolCallEnd { .. }))
            .expect("the call ends");
        assert!(
            matches!(
                &events[ended - 1],
                Event::Malformed { text, why: MalformedReason::UnterminatedRegion }
                    if text.text.is_empty()
            ),
            "{events:#?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::Malformed { .. }))
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { source, .. } if source.text.is_empty()
        )));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn a_closer_behind_the_separator_outside_a_block_is_dropped_and_the_text_kept() {
        let sep = SEPARATOR;
        let read = |pieces: &[&str]| run_with(get_weather(), "", pieces);
        let call = format!(
            "{sep}<tool_call>\n{sep}<invoke name=\"get_weather\">{sep}<city>Seattle{sep}</city>\
             {sep}</invoke>\n{sep}</tool_call>"
        );
        let seattle = vec![(
            "get_weather".to_string(),
            r#"{"city": "Seattle"}"#.to_string(),
        )];
        for (before, stray, after, said_content, calls) in [
            (
                "</mm:think>Hello ".to_string(),
                "</invoke>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            (
                "</mm:think>Hello ".to_string(),
                "</tool_call>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            (
                format!("</mm:think>{sep}</mm:think>{sep}{sep}"),
                "</invoke>",
                "world".to_string(),
                "world",
                vec![],
            ),
            (
                format!("</mm:think>Hello {sep}</invoke>{sep}{sep}"),
                "</invoke>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            (
                format!("</mm:think>Hello {sep}{sep}"),
                "</invoke>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            (
                "</mm:think>Hi ".to_string(),
                "</invoke>",
                call.clone(),
                "Hi ",
                seattle.clone(),
            ),
            (
                format!("</mm:think>{call}"),
                "</invoke>",
                String::new(),
                "",
                seattle.clone(),
            ),
            (
                format!("</mm:think>{call}"),
                "</invoke>",
                format!("{sep}</tool_call> Done."),
                " Done.",
                seattle.clone(),
            ),
        ] {
            let output = format!("{before}{sep}{stray}{after}");
            let said = crate::testing::the_same_at_every_cut(read, &output);
            assert_eq!(said.content, said_content, "{output:?}");
            assert_eq!(said.calls, calls, "{output:?}");
            let events = read(&[&output]);
            assert_eq!(
                bytes(&events),
                output,
                "{output:?}: every byte in one event"
            );
            assert_eq!(malformed(&events), [], "{output:?}: nothing counted");
            let wrapped = |events: &[Event]| {
                events
                    .iter()
                    .filter(|event| {
                        matches!(
                            event,
                            Event::Dropped { text, why: DropReason::Wrapper } if text.text == stray
                        )
                    })
                    .count()
            };
            assert_eq!(
                wrapped(&events),
                wrapped(&read(&[&format!("{before}{sep}{after}")])) + 1,
                "{output:?}: the closer leaves as wrapping"
            );
        }
        let said =
            crate::testing::the_same_at_every_cut(read, &format!("Hello {sep}</invoke>world"));
        assert_eq!(said.content, "Hello world");
        for (format, output, said_content) in [
            (
                minimax_m3().without_calls(),
                format!("</mm:think>Hello {sep}</invoke>world"),
                "Hello </invoke>world",
            ),
            (
                minimax_m3().without_reasoning(),
                format!("<mm:think>Plan {sep}</invoke> more</mm:think>Answer"),
                "<mm:think>Plan </invoke> more</mm:think>Answer",
            ),
        ] {
            let read = |pieces: &[&str]| {
                drive(&mut Engine::new(format.clone(), get_weather()), "", pieces)
            };
            let said = crate::testing::the_same_at_every_cut(read, &output);
            assert_eq!(said.content, said_content, "{output:?}");
            assert_eq!(bytes(&read(&[&output])), output, "{output:?}");
        }
        for (output, said_content) in [
            (
                "</mm:think>Hello </invoke>world".to_string(),
                "Hello </invoke>world",
            ),
            (
                format!("</mm:think>Hello {sep} </invoke>world"),
                "Hello  </invoke>world",
            ),
            (
                format!("</mm:think>Hello {sep}</mm:think>world"),
                "Hello </mm:think>world",
            ),
        ] {
            let said = crate::testing::the_same_at_every_cut(read, &output);
            assert_eq!(said.content, said_content, "{output:?}");
            let events = read(&[&output]);
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::MarkerOutOfPlace)],
                "{output:?}"
            );
        }
        let thought = format!("<mm:think>Plan {sep}</invoke> more</mm:think>Answer");
        let said = crate::testing::the_same_at_every_cut(read, &thought);
        assert_eq!(said.reasoning, "Plan </invoke> more");
        assert_eq!(said.content, "Answer");
    }

    fn refused_bytes(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(text.text.to_string()),
                _ => None,
            })
            .collect()
    }

    const WHOLE: &str = concat!(
        "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n</invoke>\n",
        "</tool_call>"
    );
    const OPEN: &str = "<tool_call>\n<invoke name=\"get_weather\">\n<city>Par";

    #[test]
    fn an_invokes_end_says_who_ended_it() {
        let read = |output: &str, finish: EngineFinish| {
            drive_to(
                &mut Engine::new(minimax_m3(), get_weather()),
                "",
                &[output],
                finish,
            )
        };
        for finish in [EngineFinish::Stop, EngineFinish::Length] {
            let events = read(WHOLE, finish);
            assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        }
        let events = read(
            concat!(
                "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</city>",
                "<invoke name=\"get_weather\"><city>Rome</city></tool_call>"
            ),
            EngineFinish::Stop,
        );
        assert_eq!(
            endings(&events),
            [(0, CallEnd::Closed), (1, CallEnd::Closed)]
        );
        let stopped = read(OPEN, EngineFinish::Stop);
        assert_eq!(endings(&stopped), [(0, CallEnd::Stop)]);
        assert_eq!(arguments_of(&stopped, 0), r#"{"city": "Par"}"#);
        assert_eq!(
            malformed(&stopped),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        let between = read(
            "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&between), [(0, CallEnd::Closed)]);
        assert_eq!(arguments_of(&between, 0), r#"{"city": "Paris"}"#);
        for finish in [EngineFinish::Length, EngineFinish::Abort] {
            let cut = read(OPEN, finish);
            assert_eq!(endings(&cut), [(0, CallEnd::Cut)]);
            assert_eq!(arguments_of(&cut, 0), r#"{"city": "Par"#);
        }
        let two = format!(
            "{}\n<invoke name=\"get_weather\">\n<city>Ro",
            WHOLE.trim_end_matches("</tool_call>").trim_end()
        );
        let events = read(&two, EngineFinish::Length);
        assert_eq!(endings(&events), [(0, CallEnd::Closed), (1, CallEnd::Cut)]);
    }

    #[test]
    fn the_models_stop_after_every_parameter_closed_ends_the_call() {
        let sep = SEPARATOR;
        let declared = || {
            declared(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "options": {"type": "object", "properties": {"units": {"type": "string"}}},
                }}),
            )
        };
        let read = |pieces: &[&str], finish: EngineFinish| {
            drive_to(
                &mut Engine::new(minimax_m3(), declared()),
                "",
                pieces,
                finish,
            )
        };
        let block = format!("</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"get_weather\">");
        let whole = format!("{block}{sep}<city>Seattle{sep}</city>{sep}<days>3{sep}</days>");
        for (output, finish, ended, arguments) in [
            (block.clone(), EngineFinish::Stop, CallEnd::Stop, "{}"),
            (
                whole.clone(),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                format!("{whole}\n"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                format!("{whole}{sep}"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                format!("{block}{sep}<options>{sep}<units>metric{sep}</units>{sep}</options>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"options": {"units": "metric"}}"#,
            ),
            (
                format!("{whole}{sep}</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                format!("{whole}]<]mini"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle", "days": 3"#,
            ),
            (
                format!("{block}{sep}<options>{sep}<units>metric{sep}</units>"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"options": {"units": "metric"}}"#,
            ),
            (
                format!("{block}{sep}<city>Seattle"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle"}"#,
            ),
            (
                format!("{whole}{sep}<un"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle", "days": 3"#,
            ),
            (
                format!("{whole} and"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle", "days": 3"#,
            ),
            (
                whole.clone(),
                EngineFinish::Length,
                CallEnd::Cut,
                r#"{"city": "Seattle", "days": 3"#,
            ),
        ] {
            let events = read(&[&output], finish.clone());
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(endings(&events), [(0, ended)], "{output:?} {finish:?}");
            assert_eq!(arguments_of(&events, 0), arguments, "{output:?} {finish:?}");
            let characters: Vec<&str> = output
                .char_indices()
                .map(|(at, character)| &output[at..at + character.len_utf8()])
                .collect();
            let streamed = read(&characters, finish.clone());
            assert_eq!(
                (
                    endings(&streamed),
                    arguments_of(&streamed, 0),
                    crate::testing::said(&streamed)
                ),
                (
                    endings(&events),
                    arguments_of(&events, 0),
                    crate::testing::said(&events)
                ),
                "{output:?} {finish:?}: one character at a time reads as whole"
            );
        }
        let events = read(&[&whole], EngineFinish::Stop);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        let choice = chat::message(0, &events);
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
        let calls = choice.message.tool_calls.as_deref().expect("the call");
        assert_eq!(
            calls[0].function.arguments.as_deref(),
            Some(r#"{"city": "Seattle", "days": 3}"#)
        );
    }

    #[test]
    fn the_models_stop_ends_a_call_only_with_every_required_parameter_written() {
        let sep = SEPARATOR;
        let parameters = |required: Option<serde_json::Value>| {
            let mut schema = value!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "units": {"type": "string"},
                "options": {"type": "object", "properties": {"city": {"type": "string"}}},
            }});
            if let Some(required) = required {
                schema["required"] = required;
            }
            declared("get_weather", schema)
        };
        let required = || parameters(Some(value!(["city", "days"])));
        let read = |declared: Declared, pieces: &[&str]| {
            drive_to(
                &mut Engine::new(minimax_m3(), declared),
                "",
                pieces,
                EngineFinish::Stop,
            )
        };
        let invoke = |name: &str, body: &str| {
            format!("</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"{name}\">{body}")
        };
        let city = format!("{sep}<city>Seattle{sep}</city>");
        let days = format!("{sep}<days>3{sep}</days>");
        let units = format!("{sep}<units>metric{sep}</units>");
        let nested = format!("{sep}<options>{sep}<city>Seattle{sep}</city>{sep}</options>");
        for (declared, output, ended, arguments) in [
            (
                required(),
                invoke("get_weather", &format!("{city}{days}")),
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                required(),
                invoke("get_weather", &format!("{days}{units}{city}{sep}")),
                CallEnd::Closed,
                r#"{"days": 3, "units": "metric", "city": "Seattle"}"#,
            ),
            (
                required(),
                invoke("get_weather", &city),
                CallEnd::Stop,
                r#"{"city": "Seattle"}"#,
            ),
            (
                required(),
                invoke("get_weather", &format!("{days}{units}{sep}")),
                CallEnd::Stop,
                r#"{"days": 3, "units": "metric"}"#,
            ),
            (
                required(),
                invoke("get_weather", &format!("{days}{nested}")),
                CallEnd::Stop,
                r#"{"days": 3, "options": {"city": "Seattle"}}"#,
            ),
            (
                parameters(None),
                invoke("get_weather", &city),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
            (
                parameters(Some(value!([]))),
                invoke("get_weather", &city),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
            (
                required(),
                invoke("get_time", &city),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
            (
                required().forcing("get_weather"),
                invoke("get_weather", &city),
                CallEnd::Stop,
                r#"{"city": "Seattle"}"#,
            ),
            (
                required().forcing("get_weather"),
                invoke("get_weather", &format!("{city}{days}")),
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                required(),
                invoke("get_weather", &format!("{city}{sep}</invoke>")),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
        ] {
            let events = read(declared.clone(), &[&output]);
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(endings(&events), [(0, ended)], "{output:?}");
            assert_eq!(arguments_of(&events, 0), arguments, "{output:?}");
            let characters: Vec<&str> = output
                .char_indices()
                .map(|(at, character)| &output[at..at + character.len_utf8()])
                .collect();
            let streamed = read(declared, &characters);
            assert_eq!(
                (
                    endings(&streamed),
                    arguments_of(&streamed, 0),
                    crate::testing::said(&streamed)
                ),
                (
                    endings(&events),
                    arguments_of(&events, 0),
                    crate::testing::said(&events)
                ),
                "{output:?}: one character at a time reads as whole"
            );
        }
        let missing = read(required(), &[&invoke("get_weather", &city)]);
        let unlisted = read(parameters(None), &[&invoke("get_weather", &city)]);
        let without_end = |events: &[Event]| -> Vec<String> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::ToolCallEnd { .. } => None,
                    Event::ToolCallStart {
                        index,
                        name,
                        source,
                        ..
                    } => Some(format!("start {index} {name} {source:?}")),
                    other => Some(format!("{other:?}")),
                })
                .collect()
        };
        assert_eq!(without_end(&missing), without_end(&unlisted));
        assert_eq!(endings(&missing), [(0, CallEnd::Stop)]);
        assert_eq!(endings(&unlisted), [(0, CallEnd::Closed)]);
    }

    #[test]
    fn a_block_the_syntax_could_not_read_ends_only_the_calls_it_started() {
        let read = |output: &str, finish: EngineFinish| {
            drive_to(
                &mut Engine::new(minimax_m3(), get_weather()),
                "",
                &[output],
                finish,
            )
        };
        let events = read(
            "<tool_call>\n<invoke name=\"get_weather\">\nParis\n</invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(refused_bytes(&events), ["Paris"]);
        assert_eq!(arguments_of(&events, 0), "");
        let events = read(
            "<tool_call>\n<invoke name=\"\"><city>Paris</city></invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), []);
        assert_eq!(names(&events), [] as [&str; 0]);
        assert!(!refused_bytes(&events).is_empty());
        let cut = read("<tool_call>\n<invoke name=\"get_wea", EngineFinish::Length);
        assert_eq!(endings(&cut), []);
        assert_eq!(refused_bytes(&cut), ["get_wea"]);
        let stopped = read("<tool_call>\n<invoke name=\"get_wea", EngineFinish::Stop);
        assert_eq!(endings(&stopped), []);
        assert_eq!(refused_bytes(&stopped), ["get_wea"]);
        let events = read(
            "<tool_call>\nget_weather Paris\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), []);
        let events = read(
            "<tool_call>\n<invoke name=\"other\"><city>Paris</city></invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::UnknownTool)]
        );
        let events = read(
            "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris"}"#);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheMarker)]
        );
    }

    #[test]
    fn text_that_is_not_a_tag_is_a_values_text_and_text_between_tags_is_refused() {
        let output = concat!(
            "<tool_call>\n<invoke name=\"f\"><expr>a < b and c > d</expr>junk<n>1</n>",
            "<q>a <b> c</q></invoke>\n</tool_call>"
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"expr": "a < b and c > d", "n": 1, "q": "a <b> c""#
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::MalformedCall } if text.text == "junk"
        )));
        assert!(!content(&events).contains("junk"));
    }

    #[test]
    fn a_property_named_item_keeps_its_type_below_an_object() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"alert\"><cart><item>123</item></cart>",
            "</invoke>\n</tool_call>"
        );
        let events = run_with(tools(), "", &[output]);
        assert_eq!(arguments_of(&events, 0), r#"{"cart": {"item": "123"}}"#);
    }

    #[test]
    fn a_separator_inside_the_invoke_tag_is_carried_and_never_splits_a_character() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"add\" ñ]<]minimax[>[x><a>1</a></invoke>\n",
            "</tool_call>"
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["add"]);
        assert_eq!(arguments_of(&events, 0), r#"{"a": 1"#);
        let malformed_bytes: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(malformed_bytes, [""]);
        let refused_bytes: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(refused_bytes, [" ñ", "x"]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, .. } if text.text == "]<]minimax[>["
        )));
    }

    #[test]
    fn only_the_invokes_closing_tag_is_a_started_calls_end() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"f\"><a>1</a></invoke>\n",
            "<invoke name=\"g\"><b>2</b><invoke name=\"h\"><c>3</c></tool_call>Done."
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        let ends: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { source, .. } => Some(&*source.text),
                _ => None,
            })
            .collect();
        assert_eq!(ends, ["</invoke>", "", ""]);
        assert_eq!(
            events
                .iter()
                .filter(|event| **event == dropped("<invoke name=\""))
                .count(),
            3
        );
        assert!(events.contains(&dropped("</tool_call>")));
        assert_eq!(content(&events), "Done.");
        let output = "<tool_call>\n<invoke name=\"</tool_call>";
        let events = run("", &[output]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::MalformedCall } if text.text.ends_with("</tool_call>")
        )));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn the_invokes_close_inside_a_string_closes_it_there_and_says_so() {
        for (output, value) in [
            (
                "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par</na</invoke>\n</tool_call>",
                "Par</na",
            ),
            ("</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par</tool_call>", "Par"),
            (
                "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par<invoke name=\"alert\">\
                 </invoke>\n</tool_call>",
                "Par",
            ),
        ] {
            let events = run_with(tools(), "", &[output]);
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(
                arguments_of(&events, 0),
                format!("{{\"name\": \"{value}\"}}"),
                "{output:?}"
            );
            let at = events
                .iter()
                .position(|event| matches!(event, Event::Malformed { .. }))
                .expect("the one word");
            assert!(
                matches!(
                    &events[at..at + 2],
                    [
                        Event::Malformed { text, why: MalformedReason::OpenAtTheMarker },
                        Event::ToolCallArguments { index: 0, json, .. }
                    ] if text.text.is_empty() && json == "\""
                ),
                "{output:?}: {events:#?}"
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, Event::Malformed { .. }))
                    .count(),
                1,
                "{output:?}"
            );
        }
    }

    #[test]
    fn an_invoke_with_no_name_starts_no_call_and_the_next_one_takes_index_zero() {
        let output = concat!(
            "<tool_call>\n<invoke name=\"\"><a>1</a></invoke>\n",
            "<invoke name=\"g\"></invoke>\n</tool_call>"
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["g"]);
        assert_eq!(arguments_of(&events, 0), "{}");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn a_declared_string_that_starts_with_a_tag_is_its_text() {
        let vue = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"write_file\">",
            "]<]minimax[>[<path>App.vue]<]minimax[>[</path>]<]minimax[>[<content><template>\n",
            "  <div>{{ msg }}</div>\n</template>\n]<]minimax[>[</content>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}});
        let events = run_with(declared("write_file", tools), "", &[vue]);
        assert_eq!(bytes(&events), vue);
        let content = "<template>\n  <div>{{ msg }}</div>\n</template>\n";
        assert_eq!(
            arguments(&events),
            value!({"path": "App.vue", "content": content})
        );
        let html = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"send_email\">",
            "]<]minimax[>[<to>a@b.c]<]minimax[>[</to>]<]minimax[>[<body><p>Hello</p><p>Bye</p>",
            "]<]minimax[>[</body>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "to": {"type": "string"}, "body": {"type": "string"}}});
        let events = run_with(declared("send_email", tools), "", &[html]);
        assert_eq!(
            arguments(&events),
            value!({"to": "a@b.c", "body": "<p>Hello</p><p>Bye</p>"})
        );
    }

    #[test]
    fn without_a_declaration_a_tag_opens_a_child_only_after_the_separator() {
        // The template writes its separator before every tag it writes and never inside a
        // value, so a tag that follows no separator is the value's text.
        let text = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<body><p>Hi</p>]<]minimax[>[</body>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let events = run("", &[text]);
        assert_eq!(arguments(&events), value!({"body": "<p>Hi</p>"}));
        let child = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<body>]<]minimax[>[<p>Hi]<]minimax[>[</p>]<]minimax[>[</body>",
            "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let events = run("", &[child]);
        assert_eq!(arguments(&events), value!({"body": {"p": "Hi"}}));
    }

    #[test]
    fn a_key_is_any_run_of_characters_without_whitespace_or_angle_brackets() {
        let odata = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"list_users\">",
            "]<]minimax[>[<$filter>startswith(name, 'A')]<]minimax[>[</$filter>",
            "]<]minimax[>[<$top>5]<]minimax[>[</$top>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "$filter": {"type": "string"}, "$top": {"type": "integer"}}});
        let events = run_with(declared("list_users", tools), "", &[odata]);
        assert_eq!(bytes(&events), odata);
        assert_eq!(
            arguments(&events),
            value!({"$filter": "startswith(name, 'A')", "$top": 5})
        );
        let mongo = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"find\">",
            "]<]minimax[>[<collection>users]<]minimax[>[</collection>]<]minimax[>[<filter>",
            "]<]minimax[>[<age>]<]minimax[>[<$gt>30]<]minimax[>[</$gt>]<]minimax[>[</age>",
            "]<]minimax[>[</filter>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "collection": {"type": "string"}, "filter": {"type": "object"}}});
        let events = run_with(declared("find", tools), "", &[mongo]);
        assert_eq!(
            arguments(&events),
            value!({"collection": "users", "filter": {"age": {"$gt": 30}}})
        );
    }

    #[test]
    fn an_empty_member_of_an_undeclared_object_is_an_empty_string_and_an_empty_item_null() {
        // The template skips a mapping's `None` member, so an empty element under an object
        // is an empty string; only a list writes `None` as an empty element.
        let member = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<opts>]<]minimax[>[<unit>]<]minimax[>[</unit>]<]minimax[>[<note>x",
            "]<]minimax[>[</note>]<]minimax[>[</opts>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {"opts": {"type": "object"}}});
        let events = run_with(declared("f", tools), "", &[member]);
        assert_eq!(
            arguments(&events),
            value!({"opts": {"unit": "", "note": "x"}})
        );
        let item = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<tags>]<]minimax[>[<item>]<]minimax[>[</item>]<]minimax[>[</tags>",
            "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let events = run("", &[item]);
        assert_eq!(arguments(&events), value!({"tags": [null]}));
    }

    #[test]
    fn a_leaf_below_a_nullable_list_or_object_keeps_its_declared_type() {
        // Pydantic writes `Optional[List[str]]` as an `anyOf` around the inline array and
        // `Optional[Model]` as an `anyOf` around a `$ref` into `$defs`.
        let output = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<tags>]<]minimax[>[<item>1234]<]minimax[>[</item>]<]minimax[>[</tags>",
            "]<]minimax[>[<meta>]<]minimax[>[<id>7]<]minimax[>[</id>]<]minimax[>[<flag>true",
            "]<]minimax[>[</flag>]<]minimax[>[</meta>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
        "tags": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        "meta": {"anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]}},
        "$defs": {"Meta": {"type": "object", "properties": {
            "id": {"type": "integer"}, "flag": {"type": "string"}}}}});
        let events = run_with(declared("f", tools), "", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            arguments(&events),
            value!({"tags": ["1234"], "meta": {"id": 7, "flag": "true"}})
        );
    }

    #[test]
    fn nesting_past_the_json_readers_bound_is_refused_from_the_element_that_crosses_it() {
        use crate::{json::PartialJson, testing::the_same_at_every_cut};
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let chain = |tag: &str, levels: usize| {
            let body = format!(
                "{}1{}",
                format!("<{tag}>").repeat(levels),
                format!("</{tag}>").repeat(levels)
            );
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(&body)
            )
        };
        let wrapped = |tag: &str, inner: serde_json::Value, times: usize| {
            (0..times).fold(inner, |value, _| {
                if tag == "item" {
                    value!([value])
                } else {
                    value!({ tag: value })
                }
            })
        };
        for tag in ["d", "item"] {
            // A chain of `deepest` elements makes `deepest - 1` containers below the arguments
            // object: as many as the reader takes, nothing refused.
            let within = chain(tag, deepest);
            let events = run("", &[&within]);
            assert_eq!(bytes(&events), within, "{tag}");
            assert_eq!(names(&events), ["alert"], "{tag}");
            let json = arguments_of(&events, 0);
            assert!(
                PartialJson::default().parse(&json, false).is_ok(),
                "{tag}: {json}"
            );
            assert_eq!(
                arguments(&events),
                value!({ tag: wrapped(tag, value!(1), deepest - 1) }),
                "{tag}"
            );
            assert!(malformed(&events).is_empty(), "{tag}: {events:?}");

            let past = chain(tag, deepest + 1);
            let events = run("", &[&past]);
            assert_eq!(bytes(&events), past, "{tag}");
            assert_eq!(names(&events), ["alert"], "{tag}");
            let json = arguments_of(&events, 0);
            assert!(
                PartialJson::default().parse(&json, false).is_ok(),
                "{tag}: a prefix the parser takes: {json}"
            );
            let open = if tag == "item" {
                format!("{{\"item\": [{}", "[".repeat(deepest - 2))
            } else {
                format!("{{{}", "\"d\": {".repeat(deepest - 1))
            };
            assert_eq!(
                json, open,
                "{tag}: the containers read stand open, the member that crossed the bound is not written"
            );
            assert!(
                serde_json::from_str::<serde_json::Value>(&json).is_err(),
                "{tag}: {json} reads as a whole value"
            );
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::InvalidArguments)],
                "{tag}"
            );
            let tail = format!(
                "{}1{}",
                format!("<{tag}>").repeat(2),
                format!("</{tag}>").repeat(deepest + 1)
            );
            assert_eq!(refused(&events), tail, "{tag}");
            assert_eq!(content(&events), "", "{tag}");
            assert_eq!(ends(&events), 1, "{tag}");
            the_same_at_every_cut(|pieces| run("", pieces), &past);
        }
    }

    #[test]
    fn a_leafs_own_nesting_counts_toward_the_bound() {
        use crate::{json::PartialJson, testing::the_same_at_every_cut};
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let chain = |levels: usize, leaf: &str| {
            let body = format!("{}{leaf}{}", "<d>".repeat(levels), "</d>".repeat(levels));
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(&body)
            )
        };
        let within = chain(deepest - 1, "[1]");
        let events = run("", &[&within]);
        assert_eq!(bytes(&events), within);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!([1]), deepest - 2) })
        );
        assert!(malformed(&events).is_empty(), "{events:?}");

        let past = chain(deepest, "[1]");
        let events = run("", &[&past]);
        assert_eq!(bytes(&events), past);
        assert_eq!(names(&events), ["alert"]);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            json,
            format!("{{{}", "\"d\": {".repeat(deepest - 1)),
            "the containers read stand open, the leaf that crossed the bound is not written"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&json).is_err(),
            "{json} reads as a whole value"
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::InvalidArguments)]
        );
        assert_eq!(
            refused(&events),
            format!("<d>[1]{}", "</d>".repeat(deepest))
        );
        assert_eq!(content(&events), "");
        assert_eq!(ends(&events), 1);
        the_same_at_every_cut(|pieces| run("", pieces), &past);

        let scalar = chain(deepest, "1");
        let events = run("", &[&scalar]);
        assert!(malformed(&events).is_empty(), "{events:?}");
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!(1), deepest - 1) })
        );
    }

    #[test]
    fn an_empty_element_declared_a_container_at_the_bound_is_refused() {
        use crate::json::PartialJson;
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let output = |levels: usize| {
            let body = format!("{}{}", "<d>".repeat(levels), "</d>".repeat(levels));
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(&body)
            )
        };
        let schema = |levels: usize| {
            let innermost = value!({"type": "array", "items": {"type": "integer"}});
            let nested = (1..levels).fold(
                innermost,
                |schema, _| value!({"type": "object", "properties": {"d": schema}}),
            );
            declared(
                "alert",
                value!({"type": "object", "properties": {"d": nested}}),
            )
        };
        let within = output(deepest - 1);
        let events = run_with(schema(deepest - 1), "", &[&within]);
        assert_eq!(bytes(&events), within);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!([]), deepest - 2) })
        );
        assert!(malformed(&events).is_empty(), "{events:?}");

        let past = output(deepest);
        let events = run_with(schema(deepest), "", &[&past]);
        assert_eq!(bytes(&events), past);
        assert_eq!(names(&events), ["alert"]);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            json,
            format!("{{{}", "\"d\": {".repeat(deepest - 1)),
            "the containers read stand open, the element that crossed the bound is not written"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&json).is_err(),
            "{json} reads as a whole value"
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::InvalidArguments)]
        );
        assert_eq!(refused(&events), format!("<d>{}", "</d>".repeat(deepest)));
        assert_eq!(content(&events), "");
        assert_eq!(ends(&events), 1);
    }

    #[test]
    fn a_call_the_syntax_refused_bytes_inside_keeps_its_members_and_gets_no_close() {
        use crate::{json::Prefix, testing::the_same_at_every_cut};
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated("<name>x</name>junk<count>3</count>")
        );
        let read = |pieces: &[&str]| run_with(tools(), "", pieces);
        let said = the_same_at_every_cut(|pieces| read(pieces), &output);
        assert_eq!(
            said.calls,
            [(
                "alert".to_string(),
                r#"{"name": "x", "count": 3"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&output]);
        assert_eq!(bytes(&events), output);
        let written = arguments_of(&events, 0);
        assert!(
            Prefix::default().feed(&written).is_none(),
            "{written:?} is no prefix the crate's JSON judge takes"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&written).is_err(),
            "{written:?} reads as a whole value"
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::TextBetweenTags)]
        );
        assert_eq!(refused(&events), "junk");
        assert_eq!(ends(&events), 1);
        let clean = output.replace("junk", "");
        let events = read(&[&clean]);
        assert_eq!(arguments(&events), value!({"name": "x", "count": 3}));

        for output in [
            "</mm:think><tool_call>\n<invoke name=\"alert\"><count>3",
            "</mm:think><tool_call>\n<invoke name=\"alert\"><name>x</name>junk",
        ] {
            let stopped = run_with(tools(), "", &[output]);
            assert_eq!(bytes(&stopped), output);
            assert!(
                !stopped.iter().any(|event| matches!(
                    event,
                    Event::Malformed {
                        why: MalformedReason::OpenAtTheStop,
                        ..
                    }
                )),
                "{output:?}: {stopped:?}"
            );
            let written = arguments_of(&stopped, 0);
            assert!(
                serde_json::from_str::<serde_json::Value>(&written).is_err(),
                "{output:?}: {written:?} reads as a whole value"
            );
        }
        let whole = run_with(
            tools(),
            "",
            &["</mm:think><tool_call>\n<invoke name=\"alert\"><count>3</count>"],
        );
        assert_eq!(arguments(&whole), value!({"count": 3}));
        assert!(whole.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: MalformedReason::OpenAtTheStop,
                ..
            }
        )));
    }

    fn reported(events: &[Event]) -> Vec<MalformedReason> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } if text.text.is_empty() => Some(*why),
                _ => None,
            })
            .collect()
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

    #[test]
    fn a_stray_close_between_elements_costs_the_call_nothing_and_a_cut_tag_its_close() {
        use crate::testing::the_same_at_every_cut;
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated("<name>x</name></count><count>3</count>")
        );
        let read = |pieces: &[&str]| run_with(tools(), "", pieces);
        let said = the_same_at_every_cut(|pieces| read(pieces), &output);
        assert_eq!(
            said.calls,
            [(
                "alert".to_string(),
                r#"{"name": "x", "count": 3}"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(arguments(&events), value!({"name": "x", "count": 3}));
        assert_eq!(reported(&events), [MalformedReason::StrayClosingTag]);
        assert_eq!(refused(&events), "</count>");
        assert_eq!(ends(&events), 1);

        let cut = "</mm:think><tool_call>\n<invoke name=\"alert\"><name>x</name>\n<cou</invoke>\n</tool_call>";
        let events = read(&[cut]);
        assert_eq!(bytes(&events), cut);
        assert_eq!(arguments_of(&events, 0), r#"{"name": "x""#);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
        assert_eq!(refused(&events), "<cou");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if &*text.text == "\n"
        )));
        assert_eq!(ends(&events), 1);
        let at_the_stop = "</mm:think><tool_call>\n<invoke name=\"alert\"><name>x</name>\n<cou";
        let events = read(&[at_the_stop]);
        assert_eq!(bytes(&events), at_the_stop);
        assert_eq!(arguments_of(&events, 0), r#"{"name": "x""#);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
        assert_eq!(refused(&events), "<cou");
    }

    /// The tag of a parameter the tool declares beside a string the model left open ends that
    /// string, when the template's separator stands right before it: the template never writes the
    /// separator inside a value, so the tag is the next parameter's, and its closing tag never came
    /// for the string. Decided at the tag: the string's bytes already streamed stand, the string
    /// closes with no bytes of its own, and the tag opens the next parameter, its bytes carried
    /// with it, so the value is kept where it was lost. One `Malformed { OpenAtASiblingsTag }`
    /// event of no bytes says so, and the call is whole. The same holds in an object nested in the
    /// arguments, in an object that is a list's item, and for a nullable string. A tag that names
    /// nothing declared there, a tag with no separator before it, a string with no text yet and a
    /// string that is a list's item keep the tag as the string's text, as before. A sibling the
    /// call's end finds begun and empty reads as after a string the model closed: refused at the
    /// stop, closed empty by the invoke's close. Read whole, one character at a time and at every
    /// two-way cut, each output says the same.
    #[test]
    fn a_declared_parameters_tag_ends_a_string_left_open_before_it() {
        let sep = SEPARATOR;
        let declared = || {
            declared(
                "write_file",
                value!({"type": "object", "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "o": {"type": "object", "properties": {
                        "k": {"type": "string"}, "q": {"type": "integer"}}},
                    "note": {"type": ["string", "null"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "days": {"type": "array", "items": {"type": "object", "properties": {
                        "name": {"type": "string"}, "count": {"type": "integer"}}}},
                }}),
            )
        };
        let read = |pieces: &[&str]| run_with(declared(), "", pieces);
        let call = |body: &str| {
            format!(
                "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"write_file\">{body}{sep}</invoke>\n\
                 {sep}</tool_call>"
            )
        };
        for (body, expected, ended_at_a_sibling) in [
            (
                format!("{sep}<path>a.txt{sep}<content>hi{sep}</content>"),
                value!({"path": "a.txt", "content": "hi"}),
                true,
            ),
            (
                format!("{sep}<o>{sep}<k>v{sep}<q>3{sep}</q>{sep}</o>"),
                value!({"o": {"k": "v", "q": 3}}),
                true,
            ),
            (
                format!(
                    "{sep}<days>{sep}<item>{sep}<name>Mon{sep}<count>3{sep}</count>{sep}</item>\
                     {sep}</days>"
                ),
                value!({"days": [{"name": "Mon", "count": 3}]}),
                true,
            ),
            (
                format!("{sep}<note>nu{sep}<path>p{sep}</path>"),
                value!({"note": "nu", "path": "p"}),
                true,
            ),
            (
                format!("{sep}<note>null{sep}<path>p{sep}</path>"),
                value!({"note": null, "path": "p"}),
                true,
            ),
            (
                format!("{sep}<tags>{sep}<item>a{sep}<b>c{sep}</item>{sep}</tags>"),
                value!({"tags": ["a<b>c"]}),
                false,
            ),
            (
                format!("{sep}<path>a {sep}<br> b{sep}</path>"),
                value!({"path": "a <br> b"}),
                false,
            ),
            (
                format!("{sep}<path>a<content>hi</content>{sep}</path>"),
                value!({"path": "a<content>hi</content>"}),
                false,
            ),
            (
                format!("{sep}<path>{sep}<content>hi{sep}</content>{sep}</path>"),
                value!({"path": "<content>hi</content>"}),
                false,
            ),
        ] {
            let output = call(&body);
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{body}: every byte in one event");
            assert_eq!(
                said.calls,
                [("write_file".to_string(), arguments_of(&events, 0))],
                "{body}"
            );
            assert_eq!(arguments(&events), expected, "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
            let read_at_a_sibling =
                malformed(&events) == [(String::new(), MalformedReason::OpenAtASiblingsTag)];
            assert_eq!(read_at_a_sibling, ended_at_a_sibling, "{body}: {events:?}");
        }
        // A sibling's tag the call's end finds with nothing after it reads as it does where the
        // model closed the string itself: at the stop the begun parameter is refused as a tag
        // cut short and the call gets no close; at the invoke's close the parameter is closed
        // empty, as the parent's close closes any element left open.
        let head = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"write_file\">{sep}<path>a.txt"
        );
        for (end, arguments) in [
            (String::new(), r#"{"path": "a.txt""#),
            (
                format!("{sep}</invoke>\n{sep}</tool_call>"),
                r#"{"path": "a.txt", "content": ""}"#,
            ),
        ] {
            let output = format!("{head}{sep}<content>{end}");
            let closed = format!("{head}{sep}</path>{sep}<content>{end}");
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{output}: every byte in one event");
            assert_eq!(
                said.calls,
                [("write_file".to_string(), arguments.to_string())],
                "{output}"
            );
            let reasons = |events: &[Event]| {
                malformed(events)
                    .into_iter()
                    .map(|(_, why)| why)
                    .filter(|why| *why != MalformedReason::OpenAtASiblingsTag)
                    .collect::<Vec<_>>()
            };
            let as_closed = read(&[&closed]);
            assert_eq!(arguments_of(&as_closed, 0), arguments, "{closed}");
            assert_eq!(reasons(&events), reasons(&as_closed), "{output}");
            assert_eq!(endings(&events), endings(&as_closed), "{output}");
        }
        // The path's bytes streamed as they came; the content's tag added its close after them.
        let events = read(&[&call(&format!(
            "{sep}<path>a.txt{sep}<content>hi{sep}</content>"
        ))]);
        assert_eq!(
            fragments_of(&events, 0),
            [
                r#"{"path": ""#,
                "a.txt",
                "\"",
                r#", "content": ""#,
                "hi",
                "\"",
                "}"
            ]
        );
    }

    fn plan() -> Declared {
        declared(
            "plan",
            value!({"type": "object", "properties": {
                "days": {"type": "array", "items": {"type": "object", "properties": {
                    "day": {"type": "string"},
                    "minutes": {"type": "integer"},
                    "blocks": {"type": "array", "items": {"type": "object", "properties": {
                        "marks": {"type": "array", "items": {"type": "string"}}}}},
                    "notes": {"type": "object"},
                }}},
                "tags": {"type": "array", "items": {"type": "string"}},
            }}),
        )
    }

    fn plan_call(body: &str) -> String {
        format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"plan\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated(body)
        )
    }

    fn an_empty_list_under(levels: usize) -> Vec<Event<'static>> {
        let innermost = value!({"type": "object", "properties": {"e": {"type": "array"}}});
        let schema = (1..levels).fold(
            innermost,
            |schema, _| value!({"type": "object", "properties": {"d": schema}}),
        );
        let body = format!("{}<e>{}", "<d>".repeat(levels), "</d>".repeat(levels));
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated(&body)
        );
        run_with(
            declared(
                "alert",
                value!({"type": "object", "properties": {"d": schema}}),
            ),
            "",
            &[&output],
        )
    }

    /// A parameter the tool declares a list or an object, opened, left empty and never closed:
    /// the closing tag of the element directly around it follows. A closing tag is no value of
    /// a list or an object, so the element is written empty, as its own close would write it;
    /// one `Malformed { OpenAtTheParentsClose }` event of no bytes stands before its fragment,
    /// nothing is
    /// refused and the call closes whole: at every cut, for an object, with whitespace held in
    /// the element, and in the deepest element the reader takes an empty list in.
    #[test]
    fn a_declared_list_or_object_the_close_around_it_cut_short_is_written_empty() {
        use crate::{json::PartialJson, testing::the_same_at_every_cut};
        let read = |pieces: &[&str]| run_with(plan(), "", pieces);
        let output =
            plan_call("<days><item><day>Sun</day><minutes>0</minutes><blocks></item></days>");
        let said = the_same_at_every_cut(|pieces| read(pieces), &output);
        assert_eq!(
            said.calls,
            [(
                "plan".to_string(),
                r#"{"days": [{"day": "Sun", "minutes": 0, "blocks": []}]}"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(refused(&events), "");
        assert_eq!(ends(&events), 1);
        let counted = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the slip is counted");
        let after: Vec<&str> = events[counted..]
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(after, [r#", "blocks": []"#, "}", "]", "}"]);

        for (body, written) in [
            (
                "<days><item><notes></item></days>",
                value!({"days": [{"notes": {}}]}),
            ),
            (
                "<days><item><blocks>\n </item></days>",
                value!({"days": [{"blocks": []}]}),
            ),
        ] {
            let output = plan_call(body);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{body}");
            assert_eq!(arguments(&events), written, "{body}");
            assert_eq!(
                reported(&events),
                [MalformedReason::OpenAtTheParentsClose],
                "{body}"
            );
            assert_eq!(refused(&events), "", "{body}");
        }

        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let events = an_empty_list_under(deepest - 2);
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!({"e": []}), deepest - 3) })
        );
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(refused(&events), "");
    }

    /// The closing tag of an element around an open one, behind the template's separator,
    /// closes the open one with what it holds, then every element up to the one it names: a
    /// declared string with nothing in it is the empty string, a declared integer and an
    /// element the tool does not declare likewise, a declared list that holds text is written
    /// as its own close would write it, and a tag that names an element further out than the
    /// one directly around closes through all of them. One `Malformed { OpenAtTheParentsClose }`
    /// event of no bytes counts each slip; nothing is refused, and every call closes whole. The
    /// call's own closing tag closes an element left open the same way. One element deeper
    /// than the reader takes an empty list in, the element is refused as at its own close.
    #[test]
    fn the_close_around_an_open_element_closes_it_with_what_it_holds() {
        use crate::json::PartialJson;
        let read = |body: &str| run_with(plan(), "", &[&plan_call(body)]);

        for (body, written) in [
            (
                "<days><item><day></item></days>",
                value!({"days": [{"day": ""}]}),
            ),
            (
                "<days><item><day>Sun</item></days>",
                value!({"days": [{"day": "Sun"}]}),
            ),
            (
                "<days><item><minutes></item></days>",
                value!({"days": [{"minutes": ""}]}),
            ),
            (
                "<days><item><minutes>5</item></days>",
                value!({"days": [{"minutes": 5}]}),
            ),
            (
                "<days><item><extra></item></days>",
                value!({"days": [{"extra": ""}]}),
            ),
            (
                "<days><item><blocks>x</item></days>",
                value!({"days": [{"blocks": "x"}]}),
            ),
            (
                "<days><item><blocks><item><marks></blocks></item></days>",
                value!({"days": [{"blocks": [{"marks": []}]}]}),
            ),
            (
                "<days><item><day>Sun</days>",
                value!({"days": [{"day": "Sun"}]}),
            ),
            ("<tags>", value!({"tags": []})),
            ("<days><item><minutes>5", value!({"days": [{"minutes": 5}]})),
        ] {
            let events = read(body);
            assert_eq!(bytes(&events), plan_call(body), "{body}");
            assert_eq!(arguments(&events), written, "{body}");
            assert_eq!(
                reported(&events),
                [MalformedReason::OpenAtTheParentsClose],
                "{body}"
            );
            assert_eq!(refused(&events), "", "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
        }

        // The tag's bytes stand behind the first fragment it causes, a streamed string's
        // closing quote: no quote is written with nothing of the output behind it.
        let events = read("<days><item><day>Sun</item></days>");
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the slip is counted");
        assert!(
            matches!(
                &events[at..at + 3],
                [
                    Event::Malformed { text, why: MalformedReason::OpenAtTheParentsClose },
                    Event::ToolCallArguments { json: quote, source, .. },
                    Event::ToolCallArguments { json: brace, .. },
                ] if text.text.is_empty() && quote == "\"" && source.text == "</item>" && brace == "}"
            ),
            "{events:#?}"
        );

        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let events = an_empty_list_under(deepest - 1);
        assert_eq!(
            arguments_of(&events, 0),
            format!("{{{}", "\"d\": {".repeat(deepest - 1))
        );
        assert_eq!(reported(&events), [MalformedReason::InvalidArguments]);
        assert_eq!(
            refused(&events),
            format!("<e>{}", "</d>".repeat(deepest - 1))
        );
    }

    /// Without the separator a closing tag inside an element that holds text, or nothing yet,
    /// is that element's text: the template writes the separator before every tag it writes
    /// and never inside a value. A string streams it, and the invoke's close closes the
    /// string; a value held for its close takes it, and with the start of a tag in its text
    /// only its own closing tag closes it, so the call's end refuses it. And a closing tag
    /// behind a separator stays the value's text when it pairs with an opening tag the value
    /// took as its text behind one: tags the model writes inside the value.
    #[test]
    fn without_the_separator_a_closing_tag_inside_an_element_is_its_text() {
        let unseparated = |body: &str| {
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"plan\">{body}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
            )
        };
        let events = run_with(
            plan(),
            "",
            &[&unseparated("<days><item><day></item></days>")],
        );
        assert_eq!(
            arguments(&events),
            value!({"days": [{"day": "</item></days>"}]})
        );
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheMarker]);

        let events = run_with(
            plan(),
            "",
            &[&unseparated("<days><item><minutes>5</item></days>")],
        );
        assert_eq!(arguments_of(&events, 0), r#"{"days": [{"#);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
        assert_eq!(refused(&events), "<minutes>5</item></days>");

        let nested = plan_call("<days><item><day><b>Sun</b> or <i>Mon</i></day></item></days>");
        let events = run_with(plan(), "", &[&nested]);
        assert_eq!(
            arguments(&events),
            value!({"days": [{"day": "<b>Sun</b> or <i>Mon</i>"}]})
        );
        assert!(reported(&events).is_empty(), "{events:#?}");
    }

    /// Two functions for the tests of what the table reads past a slip: `get_weather` with a
    /// string and an integer, and `typed` with an object, a list and scalars.
    fn weather_and_typed() -> Declared {
        use crate::testing::tool;
        Declared::of(&[
            tool(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"}, "days": {"type": "integer"}}}),
            ),
            tool(
                "typed",
                value!({"type": "object", "properties": {
                    "i": {"type": "integer"}, "n": {"type": "number"},
                    "b": {"type": "boolean"},
                    "o": {"type": "object", "properties": {
                        "k": {"type": "string"}, "q": {"type": "integer"}}},
                    "list": {"type": "array", "items": {"type": "string"}}}}),
            ),
        ])
    }

    /// One block with one invoke of `function` whose elements are `body`, the separator before
    /// every tag.
    fn block_of(function: &str, body: &str) -> String {
        separated(&format!(
            "<tool_call>\n<invoke name=\"{function}\">{body}</invoke>\n</tool_call>"
        ))
    }

    /// What the table said of `output`, the same at every cut of it: the events of the output
    /// in one piece, every byte accounted for.
    fn read_past_a_slip(output: &str) -> Vec<Event<'static>> {
        use crate::testing::the_same_at_every_cut;
        let read = |pieces: &[&str]| run_with(weather_and_typed(), "", pieces);
        the_same_at_every_cut(|pieces| read(pieces), output);
        let events = read(&[output]);
        assert_eq!(bytes(&events), output);
        events
    }

    /// The end of an invoke closes what the model left open in it, whichever end it is: the
    /// invoke's closing tag, the block's, or the next invoke's opening. A streamed string is
    /// closed where it stands (`OpenAtTheMarker`); a value held for its close is written with
    /// its text, an element with nothing in it as the empty value of its type, and the
    /// elements around them close with the members they have (`OpenAtTheParentsClose`). Nothing
    /// is refused, and every call closes whole.
    #[test]
    fn the_end_of_an_invoke_closes_what_the_model_left_open_in_it() {
        let open_string = MalformedReason::OpenAtTheMarker;
        let open_element = MalformedReason::OpenAtTheParentsClose;
        let invoke = "<invoke name=\"get_weather\">";
        let next = "<invoke name=\"get_weather\"><city>NYC</city></invoke>";
        for (output, written, slips) in [
            // The invoke's closing tag.
            (
                block_of("get_weather", "<city>Paris"),
                vec![value!({"city": "Paris"})],
                vec![open_string],
            ),
            (
                block_of("get_weather", "<days>3"),
                vec![value!({"days": 3})],
                vec![open_element],
            ),
            (
                block_of("get_weather", "<meta><text>7</text><flag>on"),
                vec![value!({"meta": {"text": 7, "flag": "on"}})],
                vec![open_element],
            ),
            (
                block_of("get_weather", "<meta><text>7</text><flag>"),
                vec![value!({"meta": {"text": 7, "flag": ""}})],
                vec![open_element],
            ),
            (
                block_of("get_weather", "<meta><text>7</text><flag></meta>"),
                vec![value!({"meta": {"text": 7, "flag": ""}})],
                vec![open_element],
            ),
            (
                block_of("typed", "<i>5</x><b>true</b><n>2.5"),
                vec![value!({"i": 5, "b": true, "n": 2.5})],
                vec![MalformedReason::MisnamedClosingTag, open_element],
            ),
            // The block's closing tag.
            (
                separated(&format!(
                    "<tool_call>\n{invoke}<city>Seattle</city></tool_call>"
                )),
                vec![value!({"city": "Seattle"})],
                vec![],
            ),
            (
                separated(&format!("<tool_call>\n{invoke}<city>Seattle</tool_call>")),
                vec![value!({"city": "Seattle"})],
                vec![open_string],
            ),
            (
                separated(&format!("<tool_call>\n{invoke}<days>5</tool_call>")),
                vec![value!({"days": 5})],
                vec![open_element],
            ),
            // The next invoke's opening.
            (
                separated(&format!(
                    "<tool_call>\n{invoke}<city>Seattle</city>\n{next}\n</tool_call>"
                )),
                vec![value!({"city": "Seattle"}), value!({"city": "NYC"})],
                vec![],
            ),
            (
                separated(&format!(
                    "<tool_call>\n{invoke}<city>Seattle{next}\n</tool_call>"
                )),
                vec![value!({"city": "Seattle"}), value!({"city": "NYC"})],
                vec![open_string],
            ),
            (
                separated(&format!("<tool_call>\n{invoke}<days>5{next}\n</tool_call>")),
                vec![value!({"days": 5}), value!({"city": "NYC"})],
                vec![open_element],
            ),
        ] {
            let events = read_past_a_slip(&output);
            let read: Vec<serde_json::Value> = (0..written.len() as u32)
                .map(|call| {
                    serde_json::from_str(&arguments_of(&events, call)).expect("whole arguments")
                })
                .collect();
            assert_eq!(read, written, "{output}");
            assert_eq!(reported(&events), slips, "{output}");
            assert_eq!(refused(&events), "", "{output}");
            assert!(
                endings(&events)
                    .iter()
                    .all(|(_, ended)| *ended == CallEnd::Closed),
                "{output}"
            );
        }
    }

    /// The end of the output closes nothing the model left open. An invoke the output ends
    /// inside, with an element open in it, the start of a tag, or no parameter yet, is a call
    /// the model did not end: its end says so (`stop` at the model's stop, `cut` at a cut),
    /// where the same bytes before the invoke's closing tag are a whole call. And what the
    /// syntax has no reading for still costs the call its close: text between elements, the
    /// start of a tag the separator cut short there, and a value held for its close with the
    /// start of a tag in its text, which only its own closing tag closes.
    #[test]
    fn the_end_of_the_output_closes_nothing_the_model_left_open() {
        let invoke = "<tool_call>\n<invoke name=\"get_weather\">";
        for body in [
            "",
            "<city>Seattle",
            "<city>Seattle</ci",
            "<days>5",
            "<meta><text>7</text>",
        ] {
            let open = separated(&format!("{invoke}{body}"));
            for (finish, ended) in [
                (EngineFinish::Stop, CallEnd::Stop),
                (EngineFinish::Length, CallEnd::Cut),
            ] {
                let events = drive_to(
                    &mut Engine::new(minimax_m3(), weather_and_typed()),
                    "",
                    &[&open],
                    finish,
                );
                assert_eq!(bytes(&events), open, "{body}");
                assert_eq!(endings(&events), [(0, ended)], "{body}");
            }
        }
        for (body, lost) in [
            (
                "<city>Seattle</city> and <days>5</days>",
                MalformedReason::TextBetweenTags,
            ),
            ("<city>Seattle</city><da", MalformedReason::TextBetweenTags),
            ("<days>5</da", MalformedReason::TagCutShort),
            ("<days>5<b</day>", MalformedReason::TagCutShort),
        ] {
            let events = run_with(weather_and_typed(), "", &[&block_of("get_weather", body)]);
            assert_eq!(reported(&events), [lost], "{body}");
            assert!(
                serde_json::from_str::<serde_json::Value>(&arguments_of(&events, 0)).is_err(),
                "{body}: no close for the call"
            );
        }
    }

    /// A pair of tags the model writes inside a declared string, the separator before the
    /// opening tag alone: the closing tag pairs with it all the same, so the separator-led
    /// close of the element around the string closes through, and the next parameter stands.
    /// Tags inside such a pair count too, separator or not, so markup nested in the value
    /// pairs tag for tag and the separator-led close of the pair stays the value's text.
    #[test]
    fn a_tag_inside_a_string_pairs_with_its_close_with_or_without_the_separator() {
        let sep = SEPARATOR;
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<k>{sep}<b>x</b>\
             {sep}</o>{sep}<i>5{sep}</i>{sep}</invoke>\n{sep}</tool_call>"
        );
        let events = read_past_a_slip(&output);
        assert_eq!(arguments(&events), value!({"o": {"k": "<b>x</b>"}, "i": 5}));
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);

        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<k>{sep}<o><b>x</b>\
             {sep}</o>{sep}</k>{sep}<q>1{sep}</q>{sep}</o>{sep}</invoke>\n{sep}</tool_call>"
        );
        let events = read_past_a_slip(&output);
        assert_eq!(
            arguments(&events),
            value!({"o": {"k": "<o><b>x</b></o>", "q": 1}})
        );
        assert!(reported(&events).is_empty(), "{:?}", reported(&events));
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);

        // The count is no match of names: an opening tag inside the markup that never closes
        // (a generic's `<String>`) holds it up, so the separator-led close of the element
        // around the string after it is the string's text, as every such close was before
        // closes behind a separator were read; the invoke's close then ends the string.
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<k>{sep}<pre>\
             Vec<String>{sep}</pre>{sep}</o>{sep}<i>5{sep}</i>{sep}</invoke>\n{sep}</tool_call>"
        );
        let events = read_past_a_slip(&output);
        assert_eq!(
            arguments(&events),
            value!({"o": {"k": "<pre>Vec<String></pre></o><i>5</i>"}})
        );
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheMarker]);
    }

    /// Whether a held value's text has the start of a tag in it is asked of each byte once: a
    /// long value with a `<` in it, then as many separator-led closing tags of the element
    /// around it (each the value's text, since the `<` leaves what the model meant unknown),
    /// reads in work in proportion to its length, where asking the text before each tag would
    /// cost the square of it. The call's end refuses the value, as any with a tag cut short.
    #[test]
    fn a_held_values_text_is_looked_at_for_a_tag_once() {
        let n = 2_000;
        let sep = SEPARATOR;
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<q>{}<b{}\
             {sep}</invoke>\n{sep}</tool_call>",
            "1".repeat(n),
            format!("{sep}</o>").repeat(n)
        );
        xml::HELD_ASKED.with(|asked| asked.set(0));
        let events = run_with(weather_and_typed(), "", &[&output]);
        let asked = xml::HELD_ASKED.with(|asked| asked.get());
        assert!(
            asked <= 2 * output.len(),
            "{asked} bytes asked of a {}-byte output",
            output.len()
        );
        assert_eq!(bytes(&events), output);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
    }

    /// A closing tag behind the separator that names nothing open, inside an element that
    /// holds text: the table reads it as the element's own close under another name, and the
    /// value is the text before it, typed as the tool declares it
    /// (`Malformed { MisnamedClosingTag }`, of no bytes). The element's own close after it,
    /// and any closing tag that names nothing open between elements, is ignored
    /// (`Malformed { StrayClosingTag }`, its bytes refused). Nothing else is refused, and the
    /// call closes whole.
    #[test]
    fn a_closing_tag_that_names_nothing_open_closes_a_value_and_is_ignored_between_elements() {
        let misnamed = MalformedReason::MisnamedClosingTag;
        let stray = MalformedReason::StrayClosingTag;
        for (function, body, written, slips, ignored) in [
            (
                "get_weather",
                "<city>Paris</town>",
                value!({"city": "Paris"}),
                vec![misnamed],
                "",
            ),
            (
                "get_weather",
                "<city>Paris</town></city>",
                value!({"city": "Paris"}),
                vec![misnamed, stray],
                "</city>",
            ),
            (
                "get_weather",
                "<city>Paris</city></town>",
                value!({"city": "Paris"}),
                vec![stray],
                "</town>",
            ),
            (
                "get_weather",
                "<days>3</day>",
                value!({"days": 3}),
                vec![misnamed],
                "",
            ),
            (
                "get_weather",
                "<days>3</day></days>",
                value!({"days": 3}),
                vec![misnamed, stray],
                "</days>",
            ),
            (
                "get_weather",
                "<days>3</days></day>",
                value!({"days": 3}),
                vec![stray],
                "</day>",
            ),
            (
                "typed",
                "<o><k>v</key><q>7</q></o>",
                value!({"o": {"k": "v", "q": 7}}),
                vec![misnamed],
                "",
            ),
            (
                "typed",
                "<o><k>v</k></k></o>",
                value!({"o": {"k": "v"}}),
                vec![stray],
                "</k>",
            ),
            (
                "typed",
                "<list><item>x</item></item><item>y</item></list>",
                value!({"list": ["x", "y"]}),
                vec![stray],
                "</item>",
            ),
            (
                "get_weather",
                "<city>Paris</city></call>\n",
                value!({"city": "Paris"}),
                vec![stray],
                "</call>",
            ),
        ] {
            let events = read_past_a_slip(&block_of(function, body));
            assert_eq!(arguments(&events), written, "{body}");
            assert_eq!(reported(&events), slips, "{body}");
            assert_eq!(refused(&events), ignored, "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
        }
        // The value's close, misnamed, closes a streamed string where it stands: the closing
        // quote goes out with the tag as its source, behind the one event.
        let events = read_past_a_slip(&block_of("get_weather", "<city>Paris</town>"));
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the slip is counted");
        assert!(
            matches!(
                &events[at..at + 2],
                [
                    Event::Malformed { text, why: MalformedReason::MisnamedClosingTag },
                    Event::ToolCallArguments { json, source, .. }
                ] if text.text.is_empty() && json == "\"" && source.text == "</town>"
            ),
            "{events:#?}"
        );
    }

    /// The reading has a cost, written down here. The table takes a closing tag behind the
    /// separator for structure, because the template writes the separator before every tag it
    /// writes and never inside a value. A model that writes the separator before a closing tag
    /// inside a value, as the value's own text, has the value end there. Where text follows,
    /// it is text between elements: refused, and the call gets no close, so its arguments are
    /// no whole value. Where only closing tags follow, they are ignored and the call
    /// closes whole with the shorter value, under `MisnamedClosingTag` alone: the one shape
    /// this reading delivers changed. Without the separator the same tags are the value's
    /// text, and so is a pair of tags the value opened and closed behind separators. A tag a
    /// string took as its text without the separator does not keep a separator-led close from
    /// this reading, as the start of a tag in a held value does: a string's text streamed as it
    /// came, and a `<` in it is as often the value's own (code, markup) as a tag left open.
    #[test]
    fn a_closing_tag_behind_the_separator_inside_a_value_ends_the_value_there() {
        let edit = || {
            declared(
                "edit",
                value!({"type": "object", "properties": {
                    "content": {"type": "string"}, "old_string": {"type": "string"}}}),
            )
        };
        let call = |body: &str| {
            format!(
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"edit\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                body.replace('^', SEPARATOR)
            )
        };
        let read = |body: &str| run_with(edit(), "", &[&call(body)]);

        // Text after the tag: the value ends at the tag, the text is refused, no close.
        let events = read("^<content>line one^</p>line two^</content>");
        assert_eq!(
            bytes(&events),
            call("^<content>line one^</p>line two^</content>")
        );
        assert_eq!(arguments_of(&events, 0), r#"{"content": "line one""#);
        assert_eq!(
            reported(&events),
            [
                MalformedReason::MisnamedClosingTag,
                MalformedReason::TextBetweenTags,
                MalformedReason::TextBetweenTags,
                MalformedReason::StrayClosingTag,
            ]
        );
        assert_eq!(refused(&events), "line two</content>");

        // Only closing tags after it: the call closes whole, with the value cut to nothing.
        let events = read("^<old_string>^</ul>\n^</nav>^</old_string>");
        assert_eq!(arguments(&events), value!({"old_string": ""}));
        assert_eq!(
            reported(&events),
            [
                MalformedReason::MisnamedClosingTag,
                MalformedReason::StrayClosingTag,
                MalformedReason::StrayClosingTag,
            ]
        );
        assert_eq!(refused(&events), "</nav></old_string>");
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);

        // A string's own `<b>`, without the separator, leaves the separator-led `</b>` the
        // misnamed close of the string all the same.
        let events = read("^<content>a <b>x^</b> y^</content>");
        assert_eq!(arguments_of(&events, 0), r#"{"content": "a <b>x""#);
        assert_eq!(
            reported(&events),
            [
                MalformedReason::MisnamedClosingTag,
                MalformedReason::TextBetweenTags,
                MalformedReason::StrayClosingTag,
            ]
        );

        // The same bytes without the separator before the inner tags are the value, whole.
        let events = read("^<old_string></ul>\n</nav>^</old_string>");
        assert_eq!(arguments(&events), value!({"old_string": "</ul>\n</nav>"}));
        assert!(reported(&events).is_empty(), "{events:#?}");
        let events = read("^<content>line one</p>line two^</content>");
        assert_eq!(
            arguments(&events),
            value!({"content": "line one</p>line two"})
        );
        // And a pair the value opened and closed behind separators is its text too.
        let events = read("^<content>^<p>line one^</p>line two^</content>");
        assert_eq!(
            arguments(&events),
            value!({"content": "<p>line one</p>line two"})
        );
        assert!(reported(&events).is_empty(), "{events:#?}");
    }

    /// A closing tag that names an open element further out, an inner close left out (`</range>`
    /// missing), closes the elements inside it first and then the one it names: the tag says
    /// where the model is, so the members after it land where the model wrote them (`limit` at
    /// the top, not inside `range`), and the call closes whole behind one
    /// `Malformed { OpenAtTheParentsClose }` event of no bytes. A closing tag that names
    /// nothing open costs the call nothing, inside a container as at the top.
    #[test]
    fn a_close_that_skips_an_inner_one_closes_through_it_and_one_that_names_nothing_open_is_free() {
        use crate::testing::the_same_at_every_cut;
        let search = || {
            declared(
                "search",
                value!({"type": "object", "properties": {
                    "filter": {"type": "object", "properties": {
                        "range": {"type": "object", "properties": {"gte": {"type": "integer"}}},
                    }},
                    "limit": {"type": "integer"},
                }}),
            )
        };
        let invoke = |body: &str| {
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"search\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(body)
            )
        };
        let read = |pieces: &[&str]| run_with(search(), "", pieces);
        let misnested = invoke("<filter><range><gte>5</gte></filter><limit>10</limit>");
        let said = the_same_at_every_cut(|pieces| read(pieces), &misnested);
        assert_eq!(
            said.calls,
            [(
                "search".to_string(),
                r#"{"filter": {"range": {"gte": 5}}, "limit": 10}"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&misnested]);
        assert_eq!(bytes(&events), misnested);
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(refused(&events), "");
        assert_eq!(ends(&events), 1);

        let stray = invoke("<filter><range><gte>5</gte></range></bogus></filter><limit>10</limit>");
        let said = the_same_at_every_cut(|pieces| read(pieces), &stray);
        assert_eq!(
            said.calls,
            [(
                "search".to_string(),
                r#"{"filter": {"range": {"gte": 5}}, "limit": 10}"#.to_string()
            )]
        );
        let events = read(&[&stray]);
        assert_eq!(bytes(&events), stray);
        assert_eq!(
            arguments(&events),
            value!({"filter": {"range": {"gte": 5}}, "limit": 10})
        );
        assert_eq!(reported(&events), [MalformedReason::StrayClosingTag]);
        assert_eq!(refused(&events), "</bogus>");
        assert_eq!(ends(&events), 1);
    }

    #[test]
    fn a_closing_tag_between_a_blocks_invokes_is_ignored() {
        use crate::testing::the_same_at_every_cut;
        let call = "<invoke name=\"get_weather\"><city>Seattle</city></invoke>";
        let next = "<invoke name=\"get_weather\"><city>NYC</city></invoke>";
        let read = |pieces: &[&str]| run_with(get_weather(), "", pieces);
        for (output, calls, ignored) in [
            (format!("<tool_call>\n{call}\n</invoke>"), 1, "</invoke>"),
            (
                format!("<tool_call>\n{call}\n</invoke></tool_call>"),
                1,
                "</invoke>",
            ),
            (
                format!("<tool_call>\n{call}</city>\n</tool_call>"),
                1,
                "</city>",
            ),
            (
                format!("<tool_call>\n{call}\n</invoke>\n{next}\n</tool_call>"),
                2,
                "</invoke>",
            ),
        ] {
            let output = separated(&output);
            the_same_at_every_cut(|pieces| read(pieces), &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output);
            assert_eq!(names(&events).len(), calls, "{output}");
            assert_eq!(arguments(&events), value!({"city": "Seattle"}), "{output}");
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::StrayClosingTag)],
                "{output}"
            );
            assert_eq!(refused(&events), ignored, "{output}");
            assert_eq!(content(&events), "", "{output}");
            assert!(
                endings(&events)
                    .iter()
                    .all(|(_, ended)| *ended == CallEnd::Closed),
                "{output}"
            );
        }
        let prose = separated(&format!("<tool_call>\n{call}\nand then\n</tool_call>"));
        let events = read(&[&prose]);
        let reasons: Vec<MalformedReason> =
            malformed(&events).into_iter().map(|(_, why)| why).collect();
        assert!(
            !reasons.is_empty()
                && reasons
                    .iter()
                    .all(|why| *why == MalformedReason::TextBetweenCalls),
            "{reasons:?}"
        );
    }

    #[test]
    fn a_closing_tag_in_prose_between_a_blocks_invokes_stays_in_the_prose() {
        let call = "<invoke name=\"get_weather\"><city>Seattle</city></invoke>";
        let next = "<invoke name=\"get_weather\"><city>NYC</city></invoke>";
        for (output, prose, calls) in [
            (
                format!("<tool_call>\n{call}\nNow <code>g</code> next\n{next}\n</tool_call>"),
                "Now <code>g</code> next",
                2,
            ),
            (
                "<tool_call>\nI would call </tool> here\n</tool_call>".to_string(),
                "I would call </tool> here",
                0,
            ),
            (
                format!("<tool_call>\n{call}\nsee</invoke>\n</tool_call>"),
                "see</invoke>",
                1,
            ),
            (
                format!("<tool_call>\n{call}\nsee ]<]minimax[>[</city> there\n</tool_call>"),
                "see </city> there",
                1,
            ),
        ] {
            let read = |pieces: &[&str]| run_with(get_weather(), "", pieces);
            let whole = read(&[&output]);
            assert_eq!(bytes(&whole), output);
            assert_eq!(names(&whole).len(), calls, "{output}");
            assert_eq!(shown(&whole).as_deref(), Some(prose), "{output}");
            assert_eq!(streamed(&whole), prose, "{output}");
            assert!(reported(&whole).is_empty(), "{output}: {whole:#?}");
            assert_eq!(refused(&whole), "", "{output}");
            let reasons: Vec<MalformedReason> =
                malformed(&whole).into_iter().map(|(_, why)| why).collect();
            assert!(
                !reasons.is_empty()
                    && reasons
                        .iter()
                        .all(|why| *why == MalformedReason::TextBetweenCalls),
                "{output}: {reasons:?}"
            );
            for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
                let events = read(&[&output[..cut], &output[cut..]]);
                assert_eq!(bytes(&events), output, "cut at {cut}");
                assert_eq!(shown(&events).as_deref(), Some(prose), "cut at {cut}");
                assert_eq!(streamed(&events), prose, "cut at {cut}");
            }
            let pieces: Vec<&str> = output
                .char_indices()
                .map(|(at, c)| &output[at..at + c.len_utf8()])
                .collect();
            let events = read(&pieces);
            assert_eq!(shown(&events).as_deref(), Some(prose), "{output}");
        }
    }

    #[test]
    fn prose_before_the_tags_between_invokes_is_asked_of_each_byte_once() {
        let n = 2_000;
        let piece = format!("{}x{}", " ".repeat(n), "</a>".repeat(n));
        let output = format!("</mm:think><tool_call>\n{piece}\n</tool_call>");
        crate::engine::PROSE_ASKED.with(|asked| asked.set(0));
        let events = run_with(get_weather(), "", &[&output]);
        let asked = crate::engine::PROSE_ASKED.with(|asked| asked.get());
        assert!(
            asked <= piece.len(),
            "{asked} bytes asked of a {}-byte piece",
            piece.len()
        );
        assert_eq!(bytes(&events), output);
        assert!(reported(&events).is_empty(), "{:?}", reported(&events));
        assert_eq!(shown(&events).as_deref(), Some(piece.trim_start()));
    }

    #[test]
    fn a_tag_read_between_a_blocks_invokes_is_held_within_a_bound() {
        let call = "<invoke name=\"get_weather\"><city>Seattle</city></invoke>";
        for tail in [
            format!("</{}", "x".repeat(20_000)),
            format!("</{}>\n</tool_call>", "x".repeat(300)),
            format!("</{}>\n</tool_call>", "x".repeat(120)),
        ] {
            let output = format!("<tool_call>\n{call}\n{tail}");
            let mut engine = Engine::new(minimax_m3(), get_weather());
            let mut events = Vec::new();
            let mut accounted = 0;
            let mut most = 0;
            for (fed, c) in output.char_indices() {
                let mut out = crate::Events::new();
                crate::Parser::feed(
                    &mut engine,
                    crate::Input::Delta {
                        token_ids: &[],
                        text: &output[fed..fed + c.len_utf8()],
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("a delta");
                accounted += out.text().len();
                most = most.max(fed + c.len_utf8() - accounted);
                events.extend(out.into_owned().drain());
            }
            let mut out = crate::Events::new();
            crate::Parser::feed(
                &mut engine,
                crate::Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("the end");
            events.extend(out.into_owned().drain());
            assert!(most <= 128 + SEPARATOR.len(), "{most} bytes held");
            assert_eq!(bytes(&events), output);
            let whole = run_with(get_weather(), "", &[&output]);
            assert_eq!(crate::testing::said(&events), crate::testing::said(&whole));
            let ignored = reported(&whole) == [MalformedReason::StrayClosingTag];
            assert_eq!(ignored, tail.len() < 200 && tail.ends_with("</tool_call>"));
        }
    }

    #[test]
    fn a_call_whose_every_argument_the_syntax_refused_is_no_whole_call_to_any_client() {
        use crate::{adapt, testing::the_same_at_every_cut};
        const OUTPUT: &str = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"add_integers\">",
            "a: 17, b: 25]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let read = |pieces: &[&str]| run_with(tools(), "", pieces);
        let said = the_same_at_every_cut(|pieces| read(pieces), OUTPUT);
        assert_eq!(said.content, "");
        assert_eq!(said.reasoning, "");
        assert_eq!(said.calls, [("add_integers".to_string(), String::new())]);

        let events = read(&[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::TextBetweenTags } if text.text.is_empty()
        )));
        let refused = refused(&events);
        assert!(
            refused.contains("17") && refused.contains("25"),
            "{refused:?}"
        );

        let choice = chat::message(0, &events);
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

    #[test]
    fn a_parameter_written_again_keeps_its_first_value() {
        let sep = SEPARATOR;
        let declared = || {
            declared(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "o": {"type": "object", "properties": {"k": {"type": "string"}}},
                    "list": {"type": "array", "items": {"type": "string"}},
                }}),
            )
        };
        let read = |pieces: &[&str]| run_with(declared(), "", pieces);
        let call = |body: &str| {
            format!(
                "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"get_weather\">{}{sep}</invoke>\n\
                 {sep}</tool_call>",
                body.replace('<', &format!("{sep}<"))
            )
        };
        for (body, expected, repeats) in [
            (
                "<city>Seattle</city><city>NYC</city>",
                value!({"city": "Seattle"}),
                1,
            ),
            (
                "<city>A</city><city>B</city><days>3</days><city>C</city>",
                value!({"city": "A", "days": 3}),
                2,
            ),
            ("<o><k>a</k><k>b</k></o>", value!({"o": {"k": "a"}}), 1),
            (
                "<o><k>a</k></o><o><k>b</k></o>",
                value!({"o": {"k": "a"}}),
                1,
            ),
            (
                "<list><item>x</item><item>y</item></list>",
                value!({"list": ["x", "y"]}),
                0,
            ),
            (
                "<city>A</city><o><city>B</city><k>x</k><city>C</city></o><k>y</k>",
                value!({"city": "A", "o": {"city": "B", "k": "x"}, "k": "y"}),
                1,
            ),
            ("<city>A</city><city>B", value!({"city": "A"}), 1),
        ] {
            let output = call(body);
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{body}: every byte in one event");
            assert_eq!(
                said.calls,
                [("get_weather".to_string(), arguments_of(&events, 0))],
                "{body}"
            );
            assert_eq!(arguments(&events), expected, "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
            assert_eq!(
                malformed(&events),
                vec![(String::new(), MalformedReason::KeyWrittenTwice); repeats],
                "{body}: only the repeat is counted"
            );
            let characters: Vec<&str> = output
                .char_indices()
                .map(|(at, character)| &output[at..at + character.len_utf8()])
                .collect();
            assert_eq!(
                malformed(&read(&characters)),
                malformed(&events),
                "{body}: one character at a time"
            );
        }
        let events = read(&[&call("<city>Seattle</city><city>NYC</city>")]);
        assert_eq!(
            fragments_of(&events, 0),
            [r#"{"city": ""#, "Seattle", "\"", "}"]
        );
    }

    #[test]
    fn a_key_written_again_is_found_in_an_object_of_many_members() {
        let sep = SEPARATOR;
        let mut body: String = (0..70).map(|at| format!("<k{at}>{at}</k{at}>")).collect();
        body.push_str("<k0>again</k0><o><a>1</a><a>2</a><b>3</b></o><k69>again</k69><z>last</z>");
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"f\">{}{sep}</invoke>\n{sep}</tool_call>",
            body.replace('<', &format!("{sep}<"))
        );
        let events = run_with(Declared::default(), "", &[&output]);
        assert_eq!(bytes(&events), output);
        let mut expected: serde_json::Map<String, serde_json::Value> =
            (0..70).map(|at| (format!("k{at}"), value!(at))).collect();
        expected.insert("o".to_string(), value!({"a": 1, "b": 3}));
        expected.insert("z".to_string(), value!("last"));
        assert_eq!(arguments(&events), serde_json::Value::Object(expected));
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::KeyWrittenTwice); 3]
        );
        let written = arguments_of(&events, 0);
        assert_eq!(written.matches("\"k0\"").count(), 1, "{written}");
        assert_eq!(written.matches("\"a\"").count(), 1, "{written}");
        // Four keys are kept in place before a set; a nested object moves its own run to a set at
        // its 65th key and leaves the parent's run as it was.
        for lead in [2, 5] {
            let mut body: String = (0..lead).map(|at| format!("<t{at}>{at}</t{at}>")).collect();
            body.push_str("<o>");
            body.extend((0..66).map(|at| format!("<k{at}>{at}</k{at}>")));
            body.push_str("<k3>again</k3><t0>inner</t0><t0>again</t0></o><t1>again</t1><z>1</z>");
            let output = format!(
                "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"f\">{}{sep}</invoke>\n\
                 {sep}</tool_call>",
                body.replace('<', &format!("{sep}<"))
            );
            let events = run_with(Declared::default(), "", &[&output]);
            assert_eq!(bytes(&events), output);
            let mut inner: serde_json::Map<String, serde_json::Value> =
                (0..66).map(|at| (format!("k{at}"), value!(at))).collect();
            inner.insert("t0".to_string(), value!("inner"));
            let mut expected: serde_json::Map<String, serde_json::Value> =
                (0..lead).map(|at| (format!("t{at}"), value!(at))).collect();
            expected.insert("o".to_string(), serde_json::Value::Object(inner));
            expected.insert("z".to_string(), value!(1));
            assert_eq!(
                arguments(&events),
                serde_json::Value::Object(expected),
                "{lead}"
            );
            assert_eq!(
                malformed(&events),
                vec![(String::new(), MalformedReason::KeyWrittenTwice); 3],
                "{lead}"
            );
        }
    }

    /// Where the reading of a key written again meets the call's end or a close out of its place.
    /// Each reads as the same bytes do without the repeat: the stop refuses a value held for its
    /// close that it finds open, the invoke's close drops one with plain text and refuses one
    /// whose text has a tag in it, and the cut cuts; a nesting past the bound inside it refuses
    /// the rest of the call. A close that names the second value or an element around it, with
    /// an inner close left out, closes through to that element, so the skip ends there and the
    /// members after it are written.
    #[test]
    fn the_end_or_a_close_left_out_inside_a_key_written_again() {
        let sep = SEPARATOR;
        let separated = |body: &str| body.replace('<', &format!("{sep}<"));
        let head = format!("</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"f\">");
        let closed =
            |body: &str| format!("{head}{}{sep}</invoke>\n{sep}</tool_call>", separated(body));
        let deep = format!("<o>1</o><o>{}1", "<d>".repeat(34));
        for (output, finish, ended, written, reasons) in [
            (
                format!("{head}{}", separated("<city>A</city><city>B")),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "A""#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            // At the invoke's close the repeated value with plain text drops; with the tags after
            // it read as its text, it is refused, as without the repeat.
            (
                closed("<days>3</days><days>4"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            (
                closed("<days>3</days><days>4<units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"days": 3"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            (
                format!("{head}{}", separated("<city>A</city><city>B")),
                EngineFinish::Length,
                CallEnd::Cut,
                r#"{"city": "A""#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("<city>B", MalformedReason::UnterminatedRegion),
                ],
            ),
            (
                closed(&deep),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": 1"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::InvalidArguments),
                ],
            ),
            // `</o>` closes the second `<k>`, `<x>` closed, and `<o>` around it: `days` stands.
            (
                closed("<o><k>a</k><k><x>1</x></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"k": "a"}, "days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</o>` names the second `<o>` itself, with `<p>` left open in it.
            (
                closed("<o><p><q>1</q></p></o><o><p><q>2</q></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"p": {"q": 1}}, "days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</loc>` behind the separator inside the second value's `<lat>` closes through it,
            // so the skip ends and `units` stands.
            (
                closed("<loc><lat>1</lat></loc><loc><lat>2</loc><units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"loc": {"lat": 1}, "units": "metric"}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // Without the separator the tags are the leaf's text, and the end finds the leaf
            // open: refused, as without the repeat, so `units` is not silently lost.
            (
                format!(
                    "{head}{}2</loc><units>metric</units>{sep}</invoke>\n{sep}</tool_call>",
                    separated("<loc><lat>1</lat></loc><loc><lat>")
                ),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"loc": {"lat": 1}"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            // A tag the stop cut short between elements inside the second value: refused, as
            // without the repeat.
            (
                format!("{head}{}", separated("<o>1</o><o><x>2</x><uni")),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"o": 1"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            // A misnamed close behind the separator ends the repeated value, and a close naming
            // the object around a repeat nested in it closes through: `units` stands.
            (
                closed("<city>A</city><city>B</city2><units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "A", "units": "metric"}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            (
                closed("<loc><lat>1</lat><lat>2</loc><units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"loc": {"lat": 1}, "units": "metric"}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</a>` closes `<b>` through inside the second value, and `<days>` stands inside it,
            // as without the repeat: dropped with it, at no cost.
            (
                closed("<o>1</o><o><a><b><c>1</c></a><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": 1}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // A close out of place under the second value (`</a>` with `<b>` open) closes
            // through, and the closes after it name nothing open: all its own, at no cost.
            (
                closed("<o><a>1</a></o><o><a><b><c>1</c></a></b></a></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"a": 1}, "days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</o>` closes through the second `<a>` and `<p>` around it: `<p>` stands outside
            // the repeat, and its close left out is counted as without it, after a value or a
            // child.
            (
                closed("<o><p><a>1</a><a>2</o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"p": {"a": 1}}, "days": 3}"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::OpenAtTheParentsClose),
                ],
            ),
            (
                closed("<o><p><a>1</a><a><x>2</x></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"p": {"a": 1}}, "days": 3}"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::OpenAtTheParentsClose),
                ],
            ),
        ] {
            let read = |pieces: &[&str]| {
                drive_to(
                    &mut Engine::new(minimax_m3(), Declared::default()),
                    "",
                    pieces,
                    finish.clone(),
                )
            };
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{output}: every byte in one event");
            assert_eq!(
                said.calls,
                [("f".to_string(), written.to_string())],
                "{output}"
            );
            assert_eq!(endings(&events), [(0, ended)], "{output}");
            let reasons: Vec<_> = reasons
                .into_iter()
                .map(|(text, why)| (text.to_string(), why))
                .collect();
            assert_eq!(malformed(&events), reasons, "{output}");
        }
        let tools = declared(
            "f",
            value!({"type": "object", "properties": {"city": {"type": "string"}}}),
        );
        let output = format!("{head}{}", separated("<city>A</city><city>B"));
        let read = |pieces: &[&str]| {
            drive_to(
                &mut Engine::new(minimax_m3(), tools.clone()),
                "",
                pieces,
                EngineFinish::Stop,
            )
        };
        crate::testing::the_same_at_every_cut(read, &output);
        let events = read(&[&output]);
        assert_eq!(arguments_of(&events, 0), r#"{"city": "A"}"#);
        assert_eq!(endings(&events), [(0, CallEnd::Stop)]);
        assert_eq!(
            malformed(&events),
            [
                (String::new(), MalformedReason::KeyWrittenTwice),
                (String::new(), MalformedReason::OpenAtTheStop),
            ]
        );
    }

    #[test]
    fn a_tool_whose_parameters_are_a_list_keeps_every_item_as_text() {
        let sep = SEPARATOR;
        let read = |pieces: &[&str]| {
            run_with(
                declared(
                    "search_recipes",
                    value!({"type": "array", "items": {"type": "string"}}),
                ),
                "",
                pieces,
            )
        };
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"search_recipes\">{sep}<ingredients>\
             {sep}<item>chicken{sep}</item>{sep}<item>bell peppers{sep}</item>{sep}<item>onions\
             {sep}</item>{sep}<item>tomatoes{sep}</item>{sep}</ingredients>{sep}</invoke>\n\
             {sep}</tool_call>"
        );
        let said = crate::testing::the_same_at_every_cut(read, &output);
        let events = read(&[&output]);
        assert_eq!(
            said.calls,
            [("search_recipes".to_string(), arguments_of(&events, 0))]
        );
        assert_eq!(
            arguments(&events),
            value!({
                "ingredients": "<item>chicken</item><item>bell peppers</item><item>onions</item>\
                                <item>tomatoes</item>"
            })
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
    }
}
