//! Muse Spark: a turn of messages, each written as ` to=RECIPIENT<|message|>`, its body, and
//! `<|eom|>` or `<|eot|>`; the text between the messages is framing the template drops.

use crate::{
    format::{CallSyntax, Emits, Format},
    shape::{
        self, Arguments, Atom, CallLayout, CallShape, Class, Dialect, End, Layout, Message,
        NameSource, Pattern, Segment, Slot, Spellings, ValueParser, Written,
    },
};

/// The most bytes a call's header holds undecided, the matcher's own default.
const HOLD_CAP_BYTES: u32 = 8192;

pub fn muse_spark() -> Format {
    Format::new("muse_spark")
        .terminal("thought", "to=self<|message|>")
        .terminal("answer", "to=user<|message|>")
        .terminal("commentary", "to=commentary<|message|>")
        .terminal("eom", "<|eom|>")
        .terminal("eot", "<|eot|>")
        .terminal("call_open", "<atem:invoke")
        .terminal("call_close", "</atem:invoke>")
        .state("message", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .transition("message", "thought", "reasoning")
        .transition("message", "answer", "content")
        .transition("message", "commentary", "content")
        .transition("reasoning", "eom", "message")
        .transition("reasoning", "eot", "message")
        .transition("content", "eom", "message")
        .transition("content", "eot", "message")
        .transition("message", "call_open", "call")
        .transition("call", "call_close", "message")
        .transition("call", "eom", "message")
        .transition("call", "eot", "message")
        .calls(CallSyntax::Shaped(shape::intern(call_shape())))
        .framing("message")
        .addressed_messages()
        .closes_at_stop("call")
        .turn_anchor("<|start|>assistant")
        .stop_tokens(["<|end_of_text|>", "<|eot|>"])
        .with_layout(layout())
}

/// Mirrors the template's reader: the header captures `\b[^>]*?\bname="(?P<name>[^"]+)">`, and a
/// value the tool does not type is read as JSON where it is JSON and as text otherwise.
fn call_shape() -> CallShape {
    let not_gt = || none_of(">");
    CallShape {
        header: Pattern(
            [
                Atom::Boundary,
                run(not_gt(), 0, false, None),
                Atom::Boundary,
                Atom::Lit("name=\"".into()),
                run(none_of("\""), 1, true, Some(Slot::Name)),
                Atom::Lit("\">".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    Atom::Lit("<atem:parameter".into()),
                    Atom::Boundary,
                    run(not_gt(), 0, false, None),
                    Atom::Boundary,
                    Atom::Lit("name=\"".into()),
                    run(none_of("\""), 1, true, Some(Slot::Key)),
                    Atom::Lit("\"".into()),
                    run(not_gt(), 0, false, None),
                    Atom::Lit(">".into()),
                    run(Class::any(), 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [End {
                consume: Pattern([Atom::Lit("</atem:parameter>".into())].into()),
                ahead: Pattern::default(),
            }]
            .into(),
            values: ValueParser::Json {
                dialect: Dialect::default(),
                allow_non_json: true,
                strip: true,
            },
        },
        trailer: Pattern::default(),
        word: word(),
        hold_cap: HOLD_CAP_BYTES,
    }
}

fn layout() -> Layout {
    let written = |segments: &[Segment]| Written(segments.into());
    let piece = |text: &str| Segment::Lit(text.into());
    Layout {
        call: CallLayout {
            lead: written(&[
                piece(" to="),
                Segment::Slot(Slot::Name),
                piece("<|message|><atem:function_calls>\n"),
            ]),
            header: written(&[piece(" name=\""), Segment::Slot(Slot::Name), piece("\">")]),
            before: "\n".into(),
            parameter: written(&[
                piece("<atem:parameter name=\""),
                Segment::Slot(Slot::Key),
                piece("\">"),
                Segment::Slot(Slot::Value),
                piece("</atem:parameter>"),
            ]),
            between: "\n".into(),
            after: "\n".into(),
            trailer: "".into(),
            close: Some("</atem:invoke>".into()),
        },
        between_calls: Some("\n</atem:function_calls><|eom|><|start|>assistant".into()),
        after_calls: "\n</atem:function_calls>".into(),
        values: Spellings::default(),
        thought: Some(Message {
            before: " ".into(),
            after: "<|start|>assistant".into(),
            stops: false,
            close: Some("<|eom|>".into()),
        }),
        answer: Some(Message {
            before: " ".into(),
            after: "".into(),
            stops: true,
            close: None,
        }),
    }
}

fn run(class: Class, min: u16, greedy: bool, capture: Option<Slot>) -> Atom {
    Atom::Run {
        class,
        min,
        max: None,
        greedy,
        capture,
    }
}

fn none_of(chars: &str) -> Class {
    Class::new(chars.chars().map(|c| (c, c)), true)
}

/// The ASCII word characters, which is what `\b` reads as a word's in the header and the parameter
/// tags.
fn word() -> Class {
    Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use openai_protocol::common::Tool;
    use serde_json::{json as value, Value};

    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, Text},
        grammar::{GrammarStart, Options},
        input::EngineFinish,
        testing::{bytes, content, drive_to, malformed_texts, reasoning, tool},
        Declared,
    };

    fn tools() -> Vec<Tool> {
        vec![
            tool(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"},
                    "options": {"type": "object"},
                }, "required": ["city"]}),
            ),
            tool(
                "lookup",
                value!({"type": "object", "properties": {
                    "q": {"type": "string"},
                    "ids": {"type": "array", "items": {"type": "integer"}},
                }}),
            ),
        ]
    }

    fn declared() -> Declared {
        Declared::of(&tools())
    }

    const PROMPT: &str = "<|start|>user<|message|>Weather in Paris?<|eot|><|start|>assistant";

    /// The last message is ended by the stop the decoder hides.
    const OUTPUT: &str = concat!(
        " to=self<|message|>The user asks about Paris.<|eom|>",
        "<|start|>assistant to=commentary<|message|>Checking.<|eom|>",
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"get_weather\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
        "<atem:parameter name=\"days\">3</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls><|eom|>",
        "<|start|>assistant to=lookup<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"lookup\">\n",
        "<atem:parameter name=\"q\">Paris</atem:parameter>\n",
        "<atem:parameter name=\"ids\">[1, 2]</atem:parameter>\n",
        "</atem:invoke>\n</atem:function_calls>"
    );

    fn run_with(prompt: &str, pieces: &[&str], finish: EngineFinish) -> Vec<Event<'static>> {
        drive_to(
            &mut Engine::new(muse_spark(), declared()),
            prompt,
            pieces,
            finish,
        )
    }

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        run_with(prompt, pieces, EngineFinish::Stop)
    }

    fn calls(events: &[Event]) -> Vec<(String, Value)> {
        let mut found: Vec<(String, String)> = Vec::new();
        for event in events {
            match event {
                Event::ToolCallStart { index, name, .. } => {
                    assert_eq!(*index as usize, found.len(), "{events:?}");
                    found.push((name.clone(), String::new()));
                }
                Event::ToolCallArguments { index, json, .. } => {
                    found[*index as usize].1.push_str(json);
                }
                _ => {}
            }
        }
        found
            .into_iter()
            .map(|(name, arguments)| {
                let value = serde_json::from_str(&arguments)
                    .unwrap_or_else(|e| panic!("{name}: arguments {arguments:?}: {e}"));
                (name, value)
            })
            .collect()
    }

    fn dropped_bytes(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::Wrapper,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn tool_calls_finished(events: &[Event]) -> u32 {
        match events.last() {
            Some(Event::Finish { tool_calls, .. }) => *tool_calls,
            other => panic!("no finish: {other:?}"),
        }
    }

    #[test]
    fn a_rendered_turn_gives_its_thought_its_update_and_its_calls_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(reasoning(&events), "The user asks about Paris.");
        assert_eq!(content(&events), "Checking.");
        assert_eq!(
            calls(&events),
            [
                (
                    "get_weather".to_string(),
                    value!({"city": "Paris", "days": 3})
                ),
                ("lookup".to_string(), value!({"q": "Paris", "ids": [1, 2]})),
            ]
        );
        assert_eq!(tool_calls_finished(&events), 2);
        assert_eq!(malformed_texts(&events), Vec::<&str>::new());
        let framing = dropped_bytes(&events);
        for piece in [
            " to=self<|message|>",
            "<|eom|>",
            "<|start|>assistant to=commentary<|message|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "\n</atem:function_calls>",
        ] {
            assert!(framing.contains(piece), "{piece:?} in {framing:?}");
        }
        assert_eq!(
            events[..4],
            [
                Event::Dropped {
                    text: Text::uncounted(" "),
                    why: DropReason::Wrapper
                },
                Event::Dropped {
                    text: Text::uncounted("to=self<|message|>"),
                    why: DropReason::Wrapper
                },
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("The user asks about Paris.")),
            ]
        );
    }

    #[test]
    fn a_thought_and_an_answer_are_the_messages_bytes_exactly() {
        let output = concat!(
            " to=self<|message|>Plan: 16 - 3 - 4 = 9 eggs.\nShe makes $18.<|eom|>",
            "<|start|>assistant to=user<|message|>She makes $18 a day."
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            reasoning(&events),
            "Plan: 16 - 3 - 4 = 9 eggs.\nShe makes $18."
        );
        assert_eq!(content(&events), "She makes $18 a day.");
        assert_eq!(tool_calls_finished(&events), 0);
        assert!(events.contains(&Event::ReasoningEnd));
    }

    #[test]
    fn an_update_and_the_answer_are_both_content_in_order() {
        let output = concat!(
            " to=self<|message|>private<|eom|>",
            "<|start|>assistant to=commentary<|message|>working<|eom|>",
            "<|start|>assistant to=user<|message|>final answer<|eot|>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reasoning(&events), "private");
        assert_eq!(content(&events), "workingfinal answer");
        assert_eq!(tool_calls_finished(&events), 0);
    }

    #[test]
    fn call_markup_quoted_in_the_answer_or_the_thought_is_text() {
        let quoted = concat!(
            "Example: <atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n",
            "</atem:function_calls>"
        );
        let answer = format!(" to=user<|message|>{quoted}");
        let events = run(PROMPT, &[&answer]);
        assert_eq!(bytes(&events), answer);
        assert_eq!(content(&events), quoted);
        assert_eq!(tool_calls_finished(&events), 0);

        let thought =
            format!(" to=self<|message|>{quoted}<|eom|><|start|>assistant to=user<|message|>No.");
        let events = run(PROMPT, &[&thought]);
        assert_eq!(bytes(&events), thought);
        assert_eq!(reasoning(&events), quoted);
        assert_eq!(content(&events), "No.");
        assert_eq!(tool_calls_finished(&events), 0);
    }

    #[test]
    fn values_are_typed_by_the_tool_and_read_as_json_otherwise() {
        let output = concat!(
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">42</atem:parameter>\n",
            "<atem:parameter name=\"days\">3</atem:parameter>\n",
            "<atem:parameter name=\"metric\">true</atem:parameter>\n",
            "<atem:parameter name=\"options\">{\"a\": 1}</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                value!({"city": "42", "days": 3, "metric": true, "options": {"a": 1}})
            )]
        );
        let output = concat!(
            " to=other<|message|><atem:function_calls>\n<atem:invoke name=\"other\">\n",
            "<atem:parameter name=\"p\">plain words</atem:parameter>\n",
            "<atem:parameter name=\"l\">[1, 2]</atem:parameter>\n",
            "<atem:parameter name=\"z\">null</atem:parameter>\n",
            "<atem:parameter name=\"n\">2.5</atem:parameter>\n",
            "<atem:parameter name=\"s\">\"quoted\"</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [(
                "other".to_string(),
                value!({"p": "plain words", "l": [1, 2], "z": null, "n": 2.5, "s": "quoted"})
            )]
        );
    }

    #[test]
    fn a_header_with_other_attributes_names_the_tool_and_one_without_a_name_opens_no_call() {
        let output = concat!(
            " to=lookup<|message|><atem:function_calls>\n",
            "<atem:invoke id=\"1\" name=\"lookup\">\n",
            "<atem:parameter type=\"string\" name=\"q\">x y</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [("lookup".to_string(), value!({"q": "x y"}))]
        );

        let output = "<atem:invoke id=\"1\">text</atem:invoke> to=user<|message|>Hi";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Hi");
        assert_eq!(tool_calls_finished(&events), 0);
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let whole = run(PROMPT, &[OUTPUT]);
        let whole_calls = calls(&whole);
        for cut in 1..OUTPUT.len() {
            if !OUTPUT.is_char_boundary(cut) {
                continue;
            }
            let events = run(PROMPT, &[&OUTPUT[..cut], &OUTPUT[cut..]]);
            assert_eq!(bytes(&events), OUTPUT, "cut at {cut}");
            assert_eq!(
                reasoning(&events),
                "The user asks about Paris.",
                "cut at {cut}"
            );
            assert_eq!(content(&events), "Checking.", "cut at {cut}");
            assert_eq!(calls(&events), whole_calls, "cut at {cut}");
            assert_eq!(tool_calls_finished(&events), 2, "cut at {cut}");
        }
    }

    #[test]
    fn openers_written_again_before_a_header_read_alike_in_every_chunking() {
        const OPENER: &str = "<atem:invoke";
        const BLOCK: &str = " to=get_weather<|message|><atem:function_calls>\n";
        const CLOSE: &str = "</atem:invoke>\n</atem:function_calls>";
        // Of 700 openers the header of the nineteenth holds the cap's 8,192 bytes up to the
        // bracket that ends it, and the headers of the eighteen before it more.
        for (openers, decided_by_the_cap) in [(3_usize, 0_usize), (700, 18)] {
            let output = [
                BLOCK,
                &OPENER.repeat(openers),
                " name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n",
                CLOSE,
            ]
            .concat();
            let (head, rest) = output.split_at(output.find(OPENER).expect("an opener"));
            let (repeated, tail) = rest.split_at(openers * OPENER.len());
            let by_opener: Vec<&str> = std::iter::once(head)
                .chain((0..openers).map(|at| &repeated[at * OPENER.len()..][..OPENER.len()]))
                .chain([tail])
                .collect();
            let by_byte: Vec<&str> = (0..output.len()).map(|at| &output[at..=at]).collect();
            for (chunking, pieces) in [
                ("whole", vec![output.as_str()]),
                ("an opener a delta", by_opener),
                ("a byte a delta", by_byte),
            ] {
                let events = run(PROMPT, &pieces);
                let said = format!("{openers} openers, {chunking}");
                assert_eq!(bytes(&events), output, "{said}");
                assert_eq!(
                    calls(&events),
                    [("get_weather".to_string(), value!({"city": "Paris"}))],
                    "{said}"
                );
                assert_eq!(tool_calls_finished(&events), 1, "{said}");
                assert_eq!(
                    dropped_bytes(&events),
                    [
                        BLOCK,
                        &OPENER.repeat(decided_by_the_cap + 1),
                        "\n\n\n</atem:function_calls>"
                    ]
                    .concat(),
                    "{said}"
                );
                assert_eq!(content(&events), "", "{said}");
                assert_eq!(reasoning(&events), "", "{said}");
            }
        }
    }

    #[test]
    fn a_call_cut_by_the_end_of_its_message_or_by_the_stop_closes_with_what_arrived() {
        let output = concat!(
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n<|eom|>",
            "<|start|>assistant to=user<|message|>Done"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [("get_weather".to_string(), value!({"city": "Paris"}))]
        );
        assert_eq!(content(&events), "Done");
        assert_eq!(tool_calls_finished(&events), 1);

        let output = concat!(
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [("get_weather".to_string(), value!({"city": "Paris"}))]
        );
        assert_eq!(tool_calls_finished(&events), 1);

        let events = run_with(PROMPT, &[output], EngineFinish::Length);
        assert_eq!(bytes(&events), output);
        assert_eq!(tool_calls_finished(&events), 1);
    }

    #[test]
    fn text_outside_the_messages_is_framing_and_dropped() {
        let output = " junk to=user<|message|>Hi";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Hi");
        assert_eq!(malformed_texts(&events), Vec::<&str>::new());
        assert!(dropped_bytes(&events).contains(" junk "));

        let events = run(PROMPT, &["unframed text"]);
        assert_eq!(bytes(&events), "unframed text");
        assert_eq!(content(&events), "");
        assert_eq!(reasoning(&events), "");
        assert_eq!(dropped_bytes(&events), "unframed text");
    }

    #[test]
    fn a_text_handed_on_without_its_thought_reads_its_answer_and_calls_in_their_messages() {
        let thought = " to=self<|message|>The user asks about Paris.<|eom|><|start|>assistant";
        let call = concat!(
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let paris = ("get_weather".to_string(), value!({"city": "Paris"}));
        let cut = concat!(
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
        );
        let invoke = format!("{cut}</atem:invoke>");
        let done = "<|start|>assistant to=user<|message|>Done";
        let turns = [
            (
                thought,
                " to=user<|message|>It is sunny.<|eot|>".to_string(),
                "<|eom|>to=user<|message|>It is sunny.<|eot|>".to_string(),
                "It is sunny.",
                vec![],
            ),
            (
                thought,
                format!(" to=user<|message|>It is sunny.<|eom|>{call}"),
                format!("<|eom|>to=user<|message|>It is sunny.<|eom|>{invoke}"),
                "It is sunny.",
                vec![paris.clone()],
            ),
            (
                thought,
                format!(" to=commentary<|message|>Checking.<|eom|>{call}"),
                format!("<|eom|>to=commentary<|message|>Checking.<|eom|>{invoke}"),
                "Checking.",
                vec![paris.clone()],
            ),
            (
                "",
                format!(" to=user<|message|>It is sunny.<|eom|>{call}"),
                format!("to=user<|message|>It is sunny.<|eom|>{invoke}"),
                "It is sunny.",
                vec![paris.clone()],
            ),
            (
                thought,
                format!(" to=get_weather<|message|><atem:function_calls>\n{cut}<|eom|>{done}"),
                format!("<|eom|>{cut}<|eom|>to=user<|message|>Done"),
                "Done",
                vec![paris],
            ),
        ];
        for (opening, rest, written, answer, asked) in turns {
            let output = format!("{opening}{rest}");
            let first = muse_spark().without_calls_as_written();
            let prompt = first.unprompted(&output);
            let events = drive_to(
                &mut Engine::new(first, declared()),
                &prompt,
                &[output.as_str()],
                EngineFinish::Stop,
            );
            let told = if opening.is_empty() {
                ""
            } else {
                "The user asks about Paris."
            };
            assert_eq!(reasoning(&events), told, "{output:?}");
            assert_eq!(malformed_texts(&events), Vec::<&str>::new(), "{output:?}");
            let handed = content(&events);
            assert_eq!(handed, written, "{output:?}");
            let second = muse_spark().without_reasoning();
            let prompt = second.unprompted(&handed);
            let events = drive_to(
                &mut Engine::new(second, declared()),
                &prompt,
                &[handed.as_str()],
                EngineFinish::Stop,
            );
            assert_eq!(content(&events), answer, "{handed:?}");
            assert_eq!(calls(&events), asked, "{handed:?}");
            assert_eq!(malformed_texts(&events), Vec::<&str>::new(), "{handed:?}");
        }
        let both = [
            muse_spark().without_calls_as_written().without_reasoning(),
            muse_spark().without_reasoning().without_calls_as_written(),
        ];
        for format in both {
            assert!((0..7).all(|terminal| format.shown(terminal)));
        }
    }

    #[test]
    fn the_prompt_decides_where_the_output_starts() {
        let prompt = concat!(
            "<|start|>user<|message|>q<|eot|>",
            "<|start|>assistant to=self<|message|>t<|eom|>",
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris",
            "</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>",
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\n",
            "Sunny <atem:invoke name=\"x\"> to=self<|message|>\n</tool_output><|eot|>",
            "<|start|>assistant"
        );
        let output = " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Sunny.";
        let events = run(prompt, &[output]);
        assert_eq!(reasoning(&events), "Plan.");
        assert_eq!(content(&events), "Sunny.");
        assert_eq!(tool_calls_finished(&events), 0);

        let prompt = format!("{PROMPT} to=self<|message|>");
        assert!(muse_spark().reasoning_open(&prompt));
        let events = run(
            &prompt,
            &["Plan.<|eom|><|start|>assistant to=user<|message|>Hi"],
        );
        assert_eq!(events[0], Event::ReasoningStart);
        assert_eq!(reasoning(&events), "Plan.");
        assert_eq!(content(&events), "Hi");

        let prompt = format!("{PROMPT} to=user<|message|>The capital");
        assert!(!muse_spark().reasoning_open(&prompt));
        let events = run(&prompt, &[" is Paris."]);
        assert_eq!(content(&events), " is Paris.");
        assert!(!events.contains(&Event::ReasoningStart));
    }

    fn required_payload(reasoning_open: bool) -> Value {
        muse_spark()
            .grammar_for(
                &tools(),
                Options {
                    at_least_one: true,
                    reasoning_open,
                    thought_closed: false,
                    one_call: false,
                    start: GrammarStart::Unknown,
                },
            )
            .expect("a tag")
            .payload()
    }

    #[test]
    fn a_forced_call_is_written_as_the_template_writes_a_calls_message() {
        let payload = required_payload(false);
        let calls = &payload["format"]["elements"][0];
        assert_eq!(calls["type"], "tags_with_separator");
        assert_eq!(calls["at_least_one"], true);
        assert_eq!(
            calls["separator"],
            "\n</atem:function_calls><|eom|><|start|>assistant"
        );
        assert_eq!(
            calls["tags"][0]["begin"],
            " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
        );
        assert_eq!(calls["tags"][0]["end"], "</atem:invoke>");
        assert_eq!(
            calls["tags"][1]["begin"],
            " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n"
        );
        assert_eq!(
            payload["format"]["elements"][1],
            value!({"type": "const_string", "value": "\n</atem:function_calls>"})
        );
        let city = calls["tags"][0]["content"].to_string();
        assert!(
            city.contains("<atem:parameter name=\\\"city\\\">"),
            "the city parameter's tag: {city}"
        );
        let one = muse_spark()
            .grammar_for(
                &tools(),
                Options {
                    at_least_one: true,
                    reasoning_open: false,
                    thought_closed: false,
                    one_call: true,
                    start: GrammarStart::Unknown,
                },
            )
            .expect("a tag")
            .payload();
        assert_eq!(
            one["format"]["elements"][0],
            value!({"type": "or", "elements": [
                {"type": "const_string", "value": " to=get_weather<|message|><atem:function_calls>\n"},
                {"type": "const_string", "value": " to=lookup<|message|><atem:function_calls>\n"},
            ]})
        );
        assert_eq!(one["format"]["elements"][1]["stop_after_first"], true);
        let open = required_payload(true);
        assert_eq!(open["format"]["elements"][0]["type"], "any_text");
    }

    #[test]
    fn a_json_answer_is_the_answers_message_with_the_schema_in_it() {
        let grammar = muse_spark()
            .answer_grammar(&Arc::new(value!({"type": "object"})), false)
            .expect("an answer tag");
        let payload = grammar.payload();
        assert_eq!(payload["format"]["type"], "tag");
        assert_eq!(payload["format"]["begin"], " to=user<|message|>");
        assert_eq!(payload["format"]["end"], "");
        assert_eq!(payload["format"]["content"]["type"], "json_schema");
    }

    #[test]
    fn the_table_validates_and_its_layout_fits() {
        let format = muse_spark();
        format.validate().expect("a sound table");
        format
            .clone()
            .without_calls()
            .validate()
            .expect("a sound table without calls");
        format
            .clone()
            .without_reasoning()
            .validate()
            .expect("a sound table without the thought");
        assert_eq!(layout().check(&format), Ok(()));
        assert!(format.is_stop_token("<|eot|>"));
        assert!(!format.is_stop_token("<|end_of_text|>"));
        assert!(!format.is_stop_token("<|eom|>"));
        assert_eq!(
            format.replay("<|start|>user<|message|>q<|eot|><|start|>assistant to=self<|message|>x"),
            "<|start|>assistant to=self<|message|>x"
        );
    }

    #[test]
    fn past_the_end_emits_framing_text_only_after_eot() {
        let turn = [
            " to=self<|message|>Plan.<|eom|>",
            "<|start|>assistant to=user<|message|>Sunny.<|eot|>",
        ];
        let clean = drive_to(
            &mut Engine::new(muse_spark(), declared()).past_the_end(),
            PROMPT,
            &turn,
            EngineFinish::Length,
        );
        assert_eq!(reasoning(&clean), "Plan.");
        assert_eq!(content(&clean), "Sunny.");

        let pieces = [
            turn[0],
            turn[1],
            "<|start|>user<|message|>Follow-up",
            "<|eot|> trailing",
        ];
        let dropped = drive_to(
            &mut Engine::new(muse_spark(), declared()),
            PROMPT,
            &pieces,
            EngineFinish::Length,
        );
        assert_eq!(reasoning(&dropped), "Plan.");
        assert_eq!(content(&dropped), "Sunny.");

        let kept = drive_to(
            &mut Engine::new(muse_spark(), declared()).past_the_end(),
            PROMPT,
            &pieces,
            EngineFinish::Length,
        );
        assert_eq!(reasoning(&kept), "Plan.");
        assert_eq!(
            content(&kept),
            "Sunny.<|start|>user<|message|>Follow-up<|eot|> trailing"
        );

        let tool_turn = concat!(
            " to=get_weather<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"get_weather\">\n",
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls><|eot|>"
        );
        let tool_only = drive_to(
            &mut Engine::new(muse_spark(), declared()).past_the_end(),
            PROMPT,
            &[tool_turn],
            EngineFinish::Length,
        );
        assert_eq!(
            calls(&tool_only),
            vec![("get_weather".to_string(), value!({"city": "Paris"}))]
        );
        assert_eq!(content(&tool_only), "");

        let tool_continued = drive_to(
            &mut Engine::new(muse_spark(), declared()).past_the_end(),
            PROMPT,
            &[tool_turn, "trailing"],
            EngineFinish::Length,
        );
        assert_eq!(
            calls(&tool_continued),
            vec![("get_weather".to_string(), value!({"city": "Paris"}))]
        );
        assert_eq!(content(&tool_continued), "trailing");

        for end_of_text in [
            vec![" to=user<|message|>Sunny.<|eom|><|end_of_text|>tail"],
            vec![" to=user<|message|>Sunny.<|eom|><|end_of_", "text|>tail"],
        ] {
            let events = drive_to(
                &mut Engine::new(muse_spark(), declared()).past_the_end(),
                PROMPT,
                &end_of_text,
                EngineFinish::Length,
            );
            assert_eq!(content(&events), "Sunny.tail", "{end_of_text:?}");
        }
    }

    #[test]
    fn past_the_end_ignores_quoted_stop_in_json_answer_at_every_split() {
        let output = " to=user<|message|>{\"x\":\"<|end_of_text|>\"}<|eom|><|end_of_text|>";
        let expected = "{\"x\":\"<|end_of_text|>\"}";
        for split in 0..=output.len() {
            let pieces = [&output[..split], &output[split..]];
            let events = drive_to(
                &mut Engine::new(muse_spark(), declared())
                    .reads_json_answer()
                    .past_the_end(),
                PROMPT,
                &pieces,
                EngineFinish::Length,
            );
            assert_eq!(content(&events), expected, "split at {split}");
        }
    }

    #[test]
    fn past_the_end_tokenized_json_skips_quoted_eot_id_across_splits() {
        use crate::{
            event::Events,
            input::{Input, TokenSpan},
            parser::Parser,
        };

        const EOT: u32 = 200;
        let tokens: &[(u32, &str)] = &[
            (1, " to=user"),
            (2, "<|message|>"),
            (3, "{\"x\":\""),
            (EOT, "<|eot|>"),
            (4, "\"}"),
            (5, "<|eom|>"),
            (EOT, "<|eot|>"),
        ];
        for split in 0..=tokens.len() {
            for trailing in [false, true] {
                let mut engine = Engine::new(muse_spark(), declared())
                    .reads_json_answer()
                    .past_the_end()
                    .with_explicit_stop_ranges();
                let mut out = Events::new();
                engine
                    .feed(
                        Input::Prompt {
                            token_ids: &[],
                            text: PROMPT,
                        },
                        &mut out,
                    )
                    .expect("prompt");

                let mut offset = 0usize;
                let mut feed =
                    |engine: &mut Engine, slice: &[(u32, &str)], out: &mut Events<'static>| {
                        if slice.is_empty() {
                            return;
                        }
                        let mut text = String::new();
                        let mut spans = Vec::with_capacity(slice.len());
                        let mut ids = Vec::with_capacity(slice.len());
                        for &(id, piece) in slice {
                            let start = text.len();
                            text.push_str(piece);
                            let end = text.len();
                            if id == EOT {
                                engine.note_stop_range(offset + start..offset + end);
                            }
                            spans.push(TokenSpan {
                                token_id: id,
                                start,
                                end,
                                continued: false,
                            });
                            ids.push(id);
                        }
                        offset += text.len();
                        let mut local = Events::new();
                        engine
                            .feed(
                                Input::Delta {
                                    token_ids: &ids,
                                    text: &text,
                                    spans: &spans,
                                },
                                &mut local,
                            )
                            .expect("delta");
                        for event in local.consume() {
                            out.push(event.into_owned());
                        }
                    };

                feed(&mut engine, &tokens[..split], &mut out);
                feed(&mut engine, &tokens[split..], &mut out);
                if trailing {
                    feed(&mut engine, &[(6, "tail")], &mut out);
                }
                let mut end = Events::new();
                engine
                    .feed(
                        Input::End {
                            finish: EngineFinish::Length,
                        },
                        &mut end,
                    )
                    .expect("end");
                for event in end.consume() {
                    out.push(event.into_owned());
                }
                let events = out.into_owned().drain();
                let want = if trailing {
                    "{\"x\":\"<|eot|>\"}tail"
                } else {
                    "{\"x\":\"<|eot|>\"}"
                };
                assert_eq!(content(&events), want, "split={split}, trailing={trailing}");
            }
        }
    }

    #[test]
    fn past_the_end_rejects_malformed_explicit_stop_range_in_json_without_panicking() {
        use crate::{
            event::Events,
            input::{Input, TokenSpan},
            parser::Parser,
        };

        let mut engine = Engine::new(crate::formats::plain(), Declared::default())
            .reads_json_answer()
            .past_the_end()
            .with_explicit_stop_ranges();
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: "",
                },
                &mut out,
            )
            .expect("prompt");
        engine.note_stop_range(3..4);
        let text = "{\"é\":0}";
        let spans = [TokenSpan {
            token_id: 1,
            start: 0,
            end: text.len(),
            continued: false,
        }];
        let mut local = Events::new();
        engine
            .feed(
                Input::Delta {
                    token_ids: &[1],
                    text,
                    spans: &spans,
                },
                &mut local,
            )
            .expect("malformed explicit range must not panic");
        for event in local.consume() {
            out.push(event.into_owned());
        }
        let mut end = Events::new();
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Length,
                },
                &mut end,
            )
            .expect("end");
        for event in end.consume() {
            out.push(event.into_owned());
        }
        let events = out.into_owned().drain();
        assert_eq!(content(&events), text);
    }
}
