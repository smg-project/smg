//! Kimi K2: the thought between `<think>` and `</think>`, and a turn's calls as one block from
//! `<|tool_calls_section_begin|>` to `<|tool_calls_section_end|>`. A call keeps the id the model
//! wrote, since the templates render ids back into the prompt.

use crate::{
    format::{CallId, CallSyntax, Emits, Format},
    shape::{
        self, Arguments, Atom, CallLayout, CallShape, Class, Dialect, Layout, Message, NameSource,
        Pattern, Segment, Slot, Spellings, Written,
    },
};

/// The most bytes a call's id holds undecided, the matcher's own default.
const HOLD_CAP_BYTES: u32 = 8192;

pub fn kimi_k2() -> Format {
    table("kimi_k2").opens_turn("<|im_assistant|>assistant<|im_middle|>")
}

/// A `◁think▷` the prompt writes opens no thought (the marker is a turn anchor), and a call's id is
/// minted.
pub fn kimi() -> Format {
    table("kimi")
        .terminal("unicode_think_open", "◁think▷")
        .terminal("unicode_think_close", "◁/think▷")
        .state("unicode_reasoning", Emits::Reasoning)
        .transition("content", "unicode_think_open", "unicode_reasoning")
        .transition("unicode_reasoning", "unicode_think_close", "content")
        .call_id(CallId::Minted)
        .turn_anchor("<|im_assistant|>assistant<|im_middle|>")
        .turn_anchor_starting_in("◁think▷", "content")
}

fn table(name: &str) -> Format {
    Format::new(name)
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("calls_open", "<|tool_calls_section_begin|>")
        .terminal("calls_close", "<|tool_calls_section_end|>")
        .terminal("call_open", "<|tool_call_begin|>")
        .terminal("call_close", "<|tool_call_end|>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Wrapper)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "calls_open", "calls")
        .transition("reasoning", "calls_open", "calls")
        .transition("calls", "call_open", "call")
        .transition("call", "call_close", "calls")
        .transition("call", "calls_close", "content")
        .transition("calls", "calls_close", "content")
        .calls(CallSyntax::Shaped(shape::intern(call_shape())))
        .call_id(CallId::Header)
        .with_layout(layout())
}

/// The structural tags are written from this layout; parsing does not read it.
fn layout() -> Layout {
    let piece = |text: &str| Segment::Lit(text.into());
    Layout {
        call: CallLayout {
            lead: Written::default(),
            header: Written(
                [
                    piece("functions."),
                    Segment::Slot(Slot::Name),
                    piece(":"),
                    Segment::Index,
                    piece("<|tool_call_argument_begin|>"),
                ]
                .into(),
            ),
            before: "".into(),
            parameter: Written::default(),
            between: "".into(),
            after: "".into(),
            trailer: "".into(),
            close: Some("<|tool_call_end|>".into()),
        },
        between_calls: Some("".into()),
        after_calls: "".into(),
        values: Spellings::default(),
        thought: Some(Message {
            before: "".into(),
            after: "".into(),
            stops: false,
            close: Some("</think>".into()),
        }),
        answer: None,
    }
}

fn spaces() -> Atom {
    Atom::Run {
        class: Class::new(
            [(' ', ' '), ('\t', '\t'), ('\n', '\n'), ('\r', '\r')],
            false,
        ),
        min: 0,
        max: None,
        greedy: true,
        capture: None,
    }
}

/// The `functions.` prefix is optional because the gateway's older parser also reads the id without
/// it.
fn call_shape() -> CallShape {
    CallShape {
        header: Pattern(
            [
                spaces(),
                Atom::Maybe("functions.".into()),
                Atom::Run {
                    class: Class::new(
                        [('-', '.'), ('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')],
                        false,
                    ),
                    min: 1,
                    max: None,
                    greedy: true,
                    capture: Some(Slot::Name),
                },
                Atom::Lit(":".into()),
                Atom::Run {
                    class: Class::new([('0', '9')], false),
                    min: 1,
                    max: None,
                    greedy: true,
                    capture: None,
                },
                spaces(),
                Atom::Lit("<|tool_call_argument_begin|>".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Json(Dialect::default()),
        trailer: Pattern::default(),
        word: Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false),
        hold_cap: HOLD_CAP_BYTES,
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::Tool;
    use serde_json::{json as value, Value};

    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, FinishReason},
        grammar::{GrammarStart, Options},
        input::EngineFinish,
        testing::{bytes, calls, content, drive, drive_to, finish, reasoning, tool},
        Declared,
    };

    const PROMPT: &str =
        "<|im_user|>user<|im_middle|>Weather in Paris?<|im_end|><|im_assistant|>assistant<|im_middle|>";
    const PROMPT_THOUGHT_OPEN: &str = concat!(
        "<|im_user|>user<|im_middle|>Weather in Paris?<|im_end|><|im_assistant|>assistant<|im_middle|>",
        "<think>"
    );
    const PROMPT_THOUGHT_CLOSED: &str = concat!(
        "<|im_user|>user<|im_middle|>Weather in Paris?<|im_end|><|im_assistant|>assistant<|im_middle|>",
        "<think></think>"
    );
    const CALL: &str = concat!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0",
        "<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|><|tool_calls_section_end|>"
    );
    const TURN: &str = concat!(
        "Paris and Rome.</think>Checking both.<|tool_calls_section_begin|>",
        "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|>",
        "<|tool_call_begin|>functions.get_weather:1<|tool_call_argument_begin|>{\"city\": \"Rome\", \"days\": 3}<|tool_call_end|>",
        "<|tool_calls_section_end|>"
    );
    const PROMPT_AFTER_RESULT: &str = concat!(
        "<|im_system|>tool<|im_middle|>## Return of functions.get_weather:0\n{\"temperature\": 18}",
        "<|im_end|><|im_assistant|>assistant<|im_middle|>"
    );
    const PROMPT_AFTER_RESULT_THOUGHT_OPEN: &str = concat!(
        "<|im_system|>tool<|im_middle|>## Return of functions.get_weather:0\n{\"temperature\": 18}",
        "<|im_end|><|im_assistant|>assistant<|im_middle|><think>"
    );
    const THOUGHT_CALL_AFTER_RESULT: &str = concat!(
        "Rome too.</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0",
        "<|tool_call_argument_begin|>{\"city\": \"Rome\"}<|tool_call_end|><|tool_calls_section_end|>"
    );
    const CALL_NESTED: &str = concat!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.save_note:0<|tool_call_argument_begin|>",
        "{\"title\": \"計画 🌍\", \"body\": \"a \\\"q\\\" \\\\ b\\nc\", \"tags\": [\"a\", \"b\"], ",
        "\"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}}<|tool_call_end|><|tool_calls_section_end|>"
    );
    const CALL_BRACE_IN_STRING: &str = concat!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.save_note:0<|tool_call_argument_begin|>",
        "{\"title\": \"Braces\", \"body\": \"a } b { c\"}<|tool_call_end|><|tool_calls_section_end|>"
    );

    fn run_with(prompt: &str, pieces: &[&str], finish: EngineFinish) -> Vec<Event<'static>> {
        drive_to(
            &mut Engine::new(kimi_k2(), Declared::default()),
            prompt,
            pieces,
            finish,
        )
    }

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(kimi_k2(), Declared::default()),
            prompt,
            pieces,
        )
    }

    fn ids<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart { id, .. } => Some(id.as_str()),
                _ => None,
            })
            .collect()
    }

    fn starts<'a>(events: &'a [Event<'_>]) -> Vec<(u32, &'a str, &'a str)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallStart {
                    index,
                    name,
                    source,
                    ..
                } => Some((*index, name.as_str(), &*source.text)),
                _ => None,
            })
            .collect()
    }

    fn ends<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { source, .. } => Some(&*source.text),
                _ => None,
            })
            .collect()
    }

    fn malformed(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    fn framing(events: &[Event]) -> String {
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

    #[test]
    fn a_rendered_turn_gives_its_content_its_call_and_every_byte() {
        let output = format!("Let me check.{CALL}");
        let events = run(PROMPT, &[&output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(reasoning(&events), "");
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string()
            )]
        );
        assert_eq!(
            framing(&events),
            "<|tool_calls_section_begin|><|tool_call_begin|><|tool_calls_section_end|>"
        );
        assert_eq!(
            starts(&events),
            [(
                0,
                "get_weather",
                "functions.get_weather:0<|tool_call_argument_begin|>"
            )]
        );
        assert_eq!(ends(&events), ["<|tool_call_end|>"]);
        assert_eq!(malformed(&events), "");
        assert_eq!(finish(&events), (FinishReason::Stop, 1));
    }

    #[test]
    fn the_prompt_decides_where_the_output_starts() {
        let table = kimi_k2();
        assert!(table.reasoning_open(PROMPT_THOUGHT_OPEN));
        assert!(!table.reasoning_open(PROMPT_THOUGHT_CLOSED));
        assert!(!table.reasoning_open(PROMPT));
        let output = format!("Need the weather.</think>{CALL}");
        let events = run(PROMPT_THOUGHT_OPEN, &[&output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reasoning(&events), "Need the weather.");
        assert_eq!(content(&events), "");
        assert_eq!(calls(&events).len(), 1);
        assert_eq!(malformed(&events), "");
        let events = run(PROMPT_THOUGHT_OPEN, &["</think>It is sunny."]);
        assert_eq!(reasoning(&events), "");
        assert_eq!(content(&events), "It is sunny.");
        let events = run(PROMPT_THOUGHT_CLOSED, &["It is sunny."]);
        assert_eq!(reasoning(&events), "");
        assert_eq!(content(&events), "It is sunny.");
        assert_eq!(finish(&events), (FinishReason::Stop, 0));
        let events = run(PROMPT, &["<think>Plan.</think>It is sunny."]);
        assert_eq!(reasoning(&events), "Plan.");
        assert_eq!(content(&events), "It is sunny.");
        // The table departs from the older `kimi_thinking` parser here: a `</think>` never opened
        // is content, the marker included.
        let events = run(PROMPT, &["Plan.</think>It is sunny."]);
        assert_eq!(reasoning(&events), "");
        assert_eq!(content(&events), "Plan.</think>It is sunny.");
        let events = run(PROMPT, &["It is sunny."]);
        assert_eq!(reasoning(&events), "");
        assert_eq!(content(&events), "It is sunny.");
    }

    #[test]
    fn every_cut_reads_the_same_turn() {
        let whole = run(PROMPT_THOUGHT_OPEN, &[TURN]);
        assert_eq!(bytes(&whole), TURN);
        assert_eq!(reasoning(&whole), "Paris and Rome.");
        assert_eq!(content(&whole), "Checking both.");
        assert_eq!(
            calls(&whole),
            [
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Paris\"}".to_string()
                ),
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Rome\", \"days\": 3}".to_string()
                ),
            ]
        );
        assert_eq!(finish(&whole), (FinishReason::Stop, 2));
        for (at, _) in TURN.char_indices().skip(1) {
            let (head, rest) = TURN.split_at(at);
            let events = run(PROMPT_THOUGHT_OPEN, &[head, rest]);
            assert_eq!(bytes(&events), TURN, "cut at {at}");
            assert_eq!(reasoning(&events), reasoning(&whole), "cut at {at}");
            assert_eq!(content(&events), content(&whole), "cut at {at}");
            assert_eq!(calls(&events), calls(&whole), "cut at {at}");
            assert_eq!(framing(&events), framing(&whole), "cut at {at}");
            assert_eq!(malformed(&events), "", "cut at {at}");
            assert_eq!(finish(&events), finish(&whole), "cut at {at}");
        }
    }

    #[test]
    fn every_cut_reads_the_same_shape() {
        let shapes: [(&str, &str, &str, u32); 4] = [
            (PROMPT_THOUGHT_CLOSED, CALL, "", 1),
            (
                PROMPT_AFTER_RESULT_THOUGHT_OPEN,
                THOUGHT_CALL_AFTER_RESULT,
                "Rome too.",
                1,
            ),
            (PROMPT, CALL_NESTED, "", 1),
            (PROMPT, CALL_BRACE_IN_STRING, "", 1),
        ];
        for (prompt, turn, thought, count) in shapes {
            let whole = run(prompt, &[turn]);
            assert_eq!(bytes(&whole), turn);
            assert_eq!(reasoning(&whole), thought, "{turn:?}");
            assert_eq!(content(&whole), "", "{turn:?}");
            assert_eq!(calls(&whole).len() as u32, count, "{turn:?}");
            assert_eq!(malformed(&whole), "", "{turn:?}");
            assert_eq!(finish(&whole), (FinishReason::Stop, count), "{turn:?}");
            for (at, _) in turn.char_indices().skip(1) {
                let (head, rest) = turn.split_at(at);
                let events = run(prompt, &[head, rest]);
                assert_eq!(bytes(&events), turn, "{turn:?} cut at {at}");
                assert_eq!(reasoning(&events), thought, "{turn:?} cut at {at}");
                assert_eq!(content(&events), "", "{turn:?} cut at {at}");
                assert_eq!(calls(&events), calls(&whole), "{turn:?} cut at {at}");
                assert_eq!(ids(&events), ids(&whole), "{turn:?} cut at {at}");
                assert_eq!(framing(&events), framing(&whole), "{turn:?} cut at {at}");
                assert_eq!(malformed(&events), "", "{turn:?} cut at {at}");
                assert_eq!(finish(&events), finish(&whole), "{turn:?} cut at {at}");
            }
        }
        let events = run(PROMPT_THOUGHT_CLOSED, &[CALL]);
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string()
            )]
        );
        assert_eq!(ids(&events), ["functions.get_weather:0"]);
        let events = run(
            PROMPT_AFTER_RESULT_THOUGHT_OPEN,
            &[THOUGHT_CALL_AFTER_RESULT],
        );
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Rome\"}".to_string()
            )]
        );
        assert_eq!(ids(&events), ["functions.get_weather:0"]);
        let events = run(PROMPT, &[CALL_NESTED]);
        let (name, arguments) = &calls(&events)[0];
        assert_eq!(name, "save_note");
        let value: Value = serde_json::from_str(arguments).expect("JSON arguments");
        assert_eq!(
            value,
            serde_json::json!({
                "title": "計画 🌍",
                "body": "a \"q\" \\ b\nc",
                "tags": ["a", "b"],
                "meta": {"nested": {"deep": [1, 2.5, true, null]}},
            })
        );
        let events = run(PROMPT, &[CALL_BRACE_IN_STRING]);
        assert_eq!(
            calls(&events),
            [(
                "save_note".to_string(),
                "{\"title\": \"Braces\", \"body\": \"a } b { c\"}".to_string()
            )]
        );
    }

    #[test]
    fn a_call_carries_the_id_the_model_wrote() {
        assert_eq!(ids(&run(PROMPT, &[CALL])), ["functions.get_weather:0"]);
        assert_eq!(
            ids(&run(PROMPT_THOUGHT_OPEN, &[TURN])),
            ["functions.get_weather:0", "functions.get_weather:1"]
        );
        let output = concat!(
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:1",
            "<|tool_call_argument_begin|>{\"city\": \"Rome\"}<|tool_call_end|><|tool_calls_section_end|>"
        );
        let pieces: Vec<String> = output.chars().map(String::from).collect();
        let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
        for events in [
            run(PROMPT_AFTER_RESULT, &[output]),
            run(PROMPT_AFTER_RESULT, &pieces),
        ] {
            assert_eq!(ids(&events), ["functions.get_weather:1"]);
            assert_eq!(
                calls(&events),
                [(
                    "get_weather".to_string(),
                    "{\"city\": \"Rome\"}".to_string()
                )]
            );
            assert_eq!(finish(&events), (FinishReason::Stop, 1));
        }
        let bare = "<|tool_calls_section_begin|><|tool_call_begin|>get_weather:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>";
        assert_eq!(ids(&run(PROMPT, &[bare])), ["get_weather:0"]);
        // Two calls the model gave one id: the second takes the minted id, so the response's ids
        // stay distinct and a tool result still names one call.
        let repeated = concat!(
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Paris\"}<|tool_call_end|>",
            "<|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Rome\"}<|tool_call_end|>",
            "<|tool_calls_section_end|>"
        );
        let events = run(PROMPT, &[repeated]);
        let given = ids(&events);
        assert_eq!(given.len(), 2);
        assert_eq!(given[0], "functions.get_weather:0");
        assert!(crate::ids::is_minted(given[1]), "{given:?}");
        assert_eq!(finish(&events), (FinishReason::Stop, 2));
    }

    #[test]
    fn two_calls_take_their_own_indexes_and_the_blocks_close_ends_an_open_call() {
        let output = concat!(
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.f:0<|tool_call_argument_begin|>{\"a\": true}<|tool_call_end|>",
            "<|tool_call_begin|>functions.g:1<|tool_call_argument_begin|>{\"b\": \"x",
            "<|tool_calls_section_end|>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [
                ("f".to_string(), "{\"a\": true}".to_string()),
                ("g".to_string(), "{\"b\": \"x".to_string()),
            ]
        );
        let indexes: Vec<u32> = starts(&events).iter().map(|start| start.0).collect();
        assert_eq!(indexes, [0, 1]);
        assert_eq!(
            ends(&events),
            ["<|tool_call_end|>", "<|tool_calls_section_end|>"]
        );
        assert_eq!(content(&events), "");
        assert_eq!(finish(&events), (FinishReason::Stop, 2));
    }

    #[test]
    fn an_id_the_header_does_not_match_opens_no_call() {
        let output = concat!(
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.get_weather<|tool_call_argument_begin|>{}<|tool_call_end|>",
            "<|tool_calls_section_end|>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(calls(&events), Vec::<(String, String)>::new());
        assert_eq!(
            malformed(&events),
            "<|tool_call_begin|>functions.get_weather<|tool_call_argument_begin|>{}<|tool_call_end|>"
        );
        assert_eq!(finish(&events), (FinishReason::Stop, 0));
        for output in [
            "<|tool_calls_section_begin|><|tool_call_begin|>get_weather:0<|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>",
            "<|tool_calls_section_begin|><|tool_call_begin|> functions.get_weather:0 <|tool_call_argument_begin|>{}<|tool_call_end|><|tool_calls_section_end|>",
        ] {
            let events = run(PROMPT, &[output]);
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(
                calls(&events),
                [("get_weather".to_string(), "{}".to_string())],
                "{output:?}"
            );
            assert_eq!(malformed(&events), "", "{output:?}");
            assert_eq!(finish(&events), (FinishReason::Stop, 1), "{output:?}");
        }
    }

    #[test]
    fn a_closing_marker_inside_a_string_argument_ends_the_call_there() {
        // The engine's rule for every table (bellwether #16): a terminal inside a string in a
        // call's arguments is a terminal; the marker is one token the model cannot write as text.
        let output = concat!(
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>functions.save_note:0<|tool_call_argument_begin|>",
            "{\"body\": \"a <|tool_call_end|> b\"}<|tool_call_end|>",
            "<|tool_calls_section_end|>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [("save_note".to_string(), "{\"body\": \"a ".to_string())]
        );
        assert_eq!(ends(&events), ["<|tool_call_end|>"]);
        assert_eq!(malformed(&events), "b\"}<|tool_call_end|>");
        assert_eq!(content(&events), "");
        assert_eq!(finish(&events), (FinishReason::Stop, 1));
    }

    #[test]
    fn a_call_the_end_cuts_is_a_call_with_what_arrived() {
        let piece = "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\": \"Par";
        let events = run(PROMPT, &[piece]);
        assert_eq!(bytes(&events), piece);
        assert_eq!(
            calls(&events),
            [("get_weather".to_string(), "{\"city\": \"Par".to_string())]
        );
        assert_eq!(finish(&events).1, 1);
        let events = run_with(PROMPT, &[piece], EngineFinish::Length);
        assert_eq!(finish(&events).0, FinishReason::Length);
        let piece = "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_wea";
        let events = run_with(PROMPT, &[piece], EngineFinish::Length);
        assert_eq!(bytes(&events), piece);
        assert_eq!(calls(&events), Vec::<(String, String)>::new());
        assert_eq!(finish(&events), (FinishReason::Length, 0));
    }

    #[test]
    fn the_table_validates() {
        let table = kimi_k2();
        assert_eq!(table.validate(), Ok(()));
        assert_eq!(table.name(), "kimi_k2");
    }

    fn forecast() -> Tool {
        tool(
            "detailed_weather_forecast",
            value!({"type": "object", "properties": {
                "location": {"type": "string"},
                "days": {"type": "integer"},
                "details": {"type": "array", "items": {"type": "string"}},
            }, "required": ["location", "days", "details"]}),
        )
    }

    fn artworks() -> Tool {
        tool(
            "metropolitan_museum_get_top_artworks",
            value!({"type": "object", "properties": {
                "number": {"type": "integer"},
                "sort_by": {"type": "string", "enum": ["popularity", "chronological", "alphabetical"]},
            }, "required": ["number"]}),
        )
    }

    fn payload(tools: &[Tool], options: Options) -> Option<Value> {
        kimi_k2()
            .grammar_for(tools, options)
            .map(|grammar| grammar.payload())
    }

    fn forced(reasoning_open: bool, one_call: bool, start: GrammarStart) -> Options {
        Options {
            at_least_one: true,
            reasoning_open,
            thought_closed: false,
            one_call,
            start,
        }
    }

    fn written_call(tool: &Tool) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": format!("<|tool_call_begin|>functions.{}:", tool.function.name)},
            {"type": "sequence", "elements": [
                {"type": "regex", "pattern": "[0-9]+"},
                {"type": "const_string", "value": "<|tool_call_argument_begin|>"},
                {"type": "json_schema", "json_schema": tool.function.parameters_schema()},
            ]},
            {"type": "const_string", "value": "<|tool_call_end|>"},
        ]})
    }

    #[test]
    fn the_table_validates_and_its_layout_fits() {
        let format = kimi_k2();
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
        assert_eq!(format.layout(), Some(&layout()));
    }

    #[test]
    fn a_forced_call_is_the_block_holding_the_id_the_number_and_the_tools_schema() {
        let got = payload(
            &[forecast()],
            forced(false, true, GrammarStart::AfterReasoning),
        )
        .expect("a tag");
        let one_call = value!({"type": "or", "elements": [written_call(&forecast())]});
        let tag = |begin: &str| {
            value!({
                "type": "tag",
                "begin": begin,
                "content": one_call,
                "end": "<|tool_calls_section_end|>",
            })
        };
        assert_eq!(
            got,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<|tool_calls_section_begin|>", "</think>"],
                "tags": [
                    tag("<|tool_calls_section_begin|>"),
                    tag("</think><|tool_calls_section_begin|>"),
                ],
                "at_least_one": true,
                "stop_after_first": true,
            }})
        );
        let got = payload(
            &[forecast(), artworks()],
            forced(false, false, GrammarStart::AfterReasoning),
        )
        .expect("a tag");
        assert_eq!(
            got["format"]["elements"][0],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        let format = &got["format"]["elements"][1]["elements"][0];
        assert_eq!(format["at_least_one"], true);
        assert_eq!(format["stop_after_first"], Value::Null);
        assert_eq!(
            format["tags"][0]["content"],
            value!({"type": "plus", "content": {"type": "or", "elements": [
                written_call(&forecast()),
                written_call(&artworks()),
            ]}})
        );
        assert_eq!(
            payload(&[forecast()], forced(false, true, GrammarStart::FirstToken)),
            payload(&[forecast()], forced(false, true, GrammarStart::Unknown))
        );
        assert_eq!(
            payload(&[forecast()], forced(false, true, GrammarStart::FirstToken)),
            payload(
                &[forecast()],
                forced(false, true, GrammarStart::AfterReasoning)
            )
        );
        // No call owed (`auto`): one tag a way into the block, free text before them.
        let auto = payload(
            &[forecast()],
            Options {
                at_least_one: false,
                reasoning_open: false,
                thought_closed: false,
                one_call: false,
                start: GrammarStart::Unknown,
            },
        )
        .expect("a tag");
        assert_eq!(auto["format"]["at_least_one"], false);
        let calls = value!({"type": "plus", "content": one_call});
        assert_eq!(
            auto["format"]["tags"],
            value!([
                {
                    "type": "tag",
                    "begin": "<|tool_calls_section_begin|>",
                    "content": calls,
                    "end": "<|tool_calls_section_end|>",
                },
                {
                    "type": "tag",
                    "begin": "</think><|tool_calls_section_begin|>",
                    "content": calls,
                    "end": "<|tool_calls_section_end|>",
                },
            ])
        );
    }

    #[test]
    fn with_the_prompts_thought_open_the_tag_follows_the_close_as_the_engine_starts() {
        let gated = payload(
            &[forecast()],
            forced(true, true, GrammarStart::AfterReasoning),
        )
        .expect("a tag");
        assert_eq!(
            gated,
            payload(
                &[forecast()],
                forced(false, true, GrammarStart::AfterReasoning)
            )
            .expect("a tag")
        );
        let first =
            payload(&[forecast()], forced(true, true, GrammarStart::FirstToken)).expect("a tag");
        assert_eq!(first["format"]["type"], "sequence");
        assert_eq!(first["format"]["elements"][0]["type"], "tag");
        assert_eq!(first["format"]["elements"][0]["begin"], "");
        assert_eq!(first["format"]["elements"][0]["end"], "</think>");
        let mut block = gated["format"].clone();
        block["triggers"] = value!(["<|tool_calls_section_begin|>"]);
        block["tags"]
            .as_array_mut()
            .expect("the ways in")
            .truncate(1);
        assert_eq!(first["format"]["elements"][1], block);
        let unknown =
            payload(&[forecast()], forced(true, true, GrammarStart::Unknown)).expect("a tag");
        assert_eq!(unknown["format"]["elements"][0]["type"], "any_text");
        assert_eq!(
            unknown["format"]["elements"][1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        assert_eq!(unknown["format"]["elements"][2], block);
        assert!(payload(&[], forced(false, true, GrammarStart::Unknown)).is_none());
        assert!(payload(
            &[tool("", value!({"type": "object"}))],
            forced(false, true, GrammarStart::Unknown)
        )
        .is_none());
    }

    #[test]
    fn the_kimi_tables_first_token_tag_takes_the_close_once_only_where_a_call_is_owed() {
        for one_call in [false, true] {
            let tag = |at_least_one: bool, start: GrammarStart| {
                kimi()
                    .grammar_for(
                        &[forecast()],
                        Options {
                            at_least_one,
                            ..forced(true, one_call, start)
                        },
                    )
                    .map(|grammar| grammar.payload())
                    .expect("a tag")
            };
            let first = tag(true, GrammarStart::FirstToken);
            let unknown = tag(true, GrammarStart::Unknown);
            let block = &first["format"]["elements"][1];
            assert_eq!(first["format"]["elements"][0]["end"], "</think>");
            assert!(block.is_object(), "one call: {one_call}: {first}");
            assert_eq!(
                block, &unknown["format"]["elements"][2],
                "one call: {one_call}"
            );
            // A turn that owes no call takes the same lead, the thought and its close, and the
            // free text behind it still keeps the close among its triggers: that text is the
            // tag of such a turn behind the engine's gate.
            let free = tag(false, GrammarStart::FirstToken);
            let gated = tag(false, GrammarStart::AfterReasoning);
            assert_eq!(free["format"]["elements"][0]["end"], "</think>");
            assert!(
                gated["format"]["triggers"]
                    .as_array()
                    .is_some_and(|ways| ways.iter().any(|way| way == "</think>")),
                "one call: {one_call}: {gated}"
            );
            assert_eq!(
                free["format"]["elements"][1], gated["format"],
                "one call: {one_call}"
            );
        }
    }

    const FORCED_NAMED_THOUGHT: &str = "The user is asking for a weather forecast for London, United Kingdom for the next 3 days. They want:\n1. High and low temperatures\n2. Humidity\n3. Precipitation\n\nI need to use the detailed_weather_forecast function with:\n- location: \"London, United Kingdom\" (or just \"London\")\n- days: 3\n- details: [\"high_low_temperature\", \"humidity\", \"precipitation\"]\n\nLet me make this function call.";
    const FORCED_NAMED_ARGUMENTS: &str = "{\"location\": \"London, United Kingdom\", \"days\": 3, \"details\": [\"high_low_temperature\", \"humidity\", \"precipitation\"]}";
    const FORCED_REQUIRED_THOUGHT: &str = "The user wants to get the top 5 popular artworks at the Metropolitan Museum of Art, sorted by popularity. This matches exactly with the function I have available. I need to call the function with:\n- number: 5\n- sort_by: \"popularity\" (which is the default, but I'll specify it as requested)\n\nLet me make this function call.";
    const FORCED_REQUIRED_LIST: &str = "[{\"name\": \"metropolitan_museum_get_top_artworks\", \"parameters\": {\"number\": 5, \"sort_by\": \"popularity\"}}]";
    const FORCED_REQUIRED_ARGUMENTS: &str = "{\"number\": 5, \"sort_by\": \"popularity\"}";

    fn written(name: &str, arguments: &str) -> String {
        format!(
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.{name}:0\
             <|tool_call_argument_begin|>{arguments}<|tool_call_end|><|tool_calls_section_end|>"
        )
    }

    #[derive(Debug, PartialEq)]
    struct Said {
        calls: Vec<(String, String)>,
        finish: (FinishReason, u32),
        content: String,
        reasoning: String,
    }

    fn said(events: &[Event]) -> Said {
        Said {
            calls: calls(events),
            finish: finish(events),
            content: content(events),
            reasoning: reasoning(events),
        }
    }

    fn read(tools: &[Tool], pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(kimi_k2(), Declared::of(tools)),
            PROMPT,
            pieces,
        )
    }

    fn the_same_at_every_cut(tools: &[Tool], output: &str) -> Said {
        let whole = said(&read(tools, &[output]));
        let chars: Vec<String> = output.chars().map(String::from).collect();
        let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
        assert_eq!(
            said(&read(tools, &pieces)),
            whole,
            "one character at a time"
        );
        for cut in 1..output.len() {
            if !output.is_char_boundary(cut) {
                continue;
            }
            let events = read(tools, &[&output[..cut], &output[cut..]]);
            assert_eq!(said(&events), whole, "cut at {cut}");
        }
        whole
    }

    #[test]
    fn the_recorded_forced_answers_in_the_tags_shape_read_as_the_thought_and_the_call() {
        let named = format!(
            "<think>{FORCED_NAMED_THOUGHT}</think>{}",
            written("detailed_weather_forecast", FORCED_NAMED_ARGUMENTS)
        );
        assert_eq!(
            the_same_at_every_cut(&[forecast()], &named),
            Said {
                calls: vec![(
                    "detailed_weather_forecast".to_string(),
                    FORCED_NAMED_ARGUMENTS.to_string()
                )],
                finish: (FinishReason::Stop, 1),
                content: String::new(),
                reasoning: FORCED_NAMED_THOUGHT.to_string(),
            }
        );
        let required = format!(
            "<think>{FORCED_REQUIRED_THOUGHT}</think>{}",
            written(
                "metropolitan_museum_get_top_artworks",
                FORCED_REQUIRED_ARGUMENTS
            )
        );
        assert_eq!(
            the_same_at_every_cut(&[artworks()], &required),
            Said {
                calls: vec![(
                    "metropolitan_museum_get_top_artworks".to_string(),
                    FORCED_REQUIRED_ARGUMENTS.to_string()
                )],
                finish: (FinishReason::Stop, 1),
                content: String::new(),
                reasoning: FORCED_REQUIRED_THOUGHT.to_string(),
            }
        );
        let events = read(&[forecast()], &[&named]);
        assert_eq!(ids(&events), ["functions.detailed_weather_forecast:0"]);
        assert_eq!(malformed(&events), "");
    }

    #[test]
    fn the_older_paths_forced_answers_read_as_the_thought_and_json_content() {
        let named = format!("<think>{FORCED_NAMED_THOUGHT}</think>{FORCED_NAMED_ARGUMENTS}");
        assert_eq!(
            the_same_at_every_cut(&[forecast()], &named),
            Said {
                calls: Vec::new(),
                finish: (FinishReason::Stop, 0),
                content: FORCED_NAMED_ARGUMENTS.to_string(),
                reasoning: FORCED_NAMED_THOUGHT.to_string(),
            }
        );
        let required = format!("<think>{FORCED_REQUIRED_THOUGHT}</think>{FORCED_REQUIRED_LIST}");
        assert_eq!(
            the_same_at_every_cut(&[artworks()], &required),
            Said {
                calls: Vec::new(),
                finish: (FinishReason::Stop, 0),
                content: FORCED_REQUIRED_LIST.to_string(),
                reasoning: FORCED_REQUIRED_THOUGHT.to_string(),
            }
        );
    }

    #[test]
    fn the_kimi_table_reads_the_older_parsers_thought_to_its_own_close_and_the_calls_behind_it() {
        let call = (
            "get_weather".to_string(),
            "{\"city\": \"Paris\"}".to_string(),
        );
        let held = format!("A</think>{CALL}B");
        let opened = format!("{PROMPT}◁think▷");
        let prefilled = format!("{PROMPT}Sure.\n◁think▷");
        let cases = [
            (
                PROMPT,
                "◁think▷reasoning content◁/think▷answer".to_string(),
                "reasoning content",
                "answer",
                0,
            ),
            (
                PROMPT,
                "normal ◁think▷thinking◁/think▷answer".to_string(),
                "thinking",
                "normal answer",
                0,
            ),
            (PROMPT, "◁think▷reasoning".to_string(), "reasoning", "", 0),
            (
                PROMPT,
                format!("◁think▷Paris.◁/think▷Checking.{CALL}"),
                "Paris.",
                "Checking.",
                1,
            ),
            (
                PROMPT,
                format!("◁think▷{held}◁/think▷C"),
                held.as_str(),
                "C",
                0,
            ),
            (opened.as_str(), CALL.to_string(), "", "", 1),
            (prefilled.as_str(), CALL.to_string(), "", "", 1),
        ];
        for (prompt, output, thought, answer, called) in cases {
            assert!(!kimi().reasoning_open(prompt), "{prompt}");
            let said = crate::testing::the_same_at_every_cut(
                |pieces| {
                    drive(
                        &mut Engine::new(kimi(), Declared::default()),
                        prompt,
                        pieces,
                    )
                },
                &output,
            );
            assert_eq!(
                (said.reasoning.as_str(), said.content.as_str()),
                (thought, answer),
                "{output}"
            );
            assert_eq!(said.calls, vec![call.clone(); called], "{output}");
        }
    }
}
