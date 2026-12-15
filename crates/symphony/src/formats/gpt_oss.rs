//! gpt-oss (the Harmony response format): a turn of messages, each a header closed by
//! `<|message|>`, a body, and `<|end|>` (another message follows), `<|call|>` (a call, the
//! turn stops) or `<|return|>` (the answer, the turn stops). The header names a channel after
//! `<|channel|>` and, for a call, a recipient `to=functions.NAME` before or after the channel,
//! then an optional `<|constrain|>json`:
//!
//! ```text
//! <|channel|>analysis<|message|>The user asks about Paris.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "Paris"}<|call|>
//! ```
//!
//! The thought is the `analysis` message, the answer the `final` message, and a call a message
//! whose header holds `to=functions.NAME`, on any channel, its body one JSON value. A
//! `commentary` message with no recipient, an `analysis` or `commentary` message to any other
//! recipient, and a message to a tool of the model's own (`to=python`, `to=browser`,
//! `to=container`) on any channel read as the thought. Everything between two messages is
//! framing.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Emits, Format},
    shape::{
        self, Arguments, Atom, CallLayout, CallShape, Class, Dialect, Layout, Message, NameSource,
        Pattern, Segment, Slot, Spellings, Written,
    },
};

/// The most bytes a call's header holds undecided, the matcher's own default.
const HOLD_CAP_BYTES: u32 = 8192;

/// The gpt-oss table.
pub fn gpt_oss() -> Format {
    Format::new("gpt_oss")
        .terminal("analysis", "<|channel|>analysis<|message|>")
        .terminal("final", "<|channel|>final<|message|>")
        .terminal("preamble", "<|channel|>commentary<|message|>")
        .terminal("analysis_to", "<|channel|>analysis")
        .terminal("commentary_to", "<|channel|>commentary")
        .terminal("to_python", "to=python")
        .terminal("to_browser", "to=browser")
        .terminal("to_container", "to=container")
        .terminal("body", "<|message|>")
        .terminal("end", "<|end|>")
        .terminal("start", "<|start|>")
        .terminal("call_open", "to=functions.")
        .terminal("call_close", "<|call|>")
        .state("message", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .state("thought_header", Emits::Content)
        .state("aside", Emits::Content)
        .transition("message", "analysis", "reasoning")
        .transition("message", "final", "content")
        .transition("message", "preamble", "reasoning")
        .transition("message", "body", "content")
        .transition("message", "analysis_to", "thought_header")
        .transition("message", "commentary_to", "thought_header")
        .transition("thought_header", "body", "reasoning")
        .transition("thought_header", "call_open", "call")
        .transition("thought_header", "analysis", "reasoning")
        .transition("thought_header", "final", "content")
        .transition("thought_header", "preamble", "reasoning")
        .transition("message", "to_python", "aside")
        .transition("message", "to_browser", "aside")
        .transition("message", "to_container", "aside")
        .transition("thought_header", "to_python", "aside")
        .transition("thought_header", "to_browser", "aside")
        .transition("thought_header", "to_container", "aside")
        .transition("aside", "body", "reasoning")
        .transition("aside", "analysis", "reasoning")
        .transition("aside", "final", "reasoning")
        .transition("aside", "preamble", "reasoning")
        .transition("reasoning", "end", "message")
        .transition("reasoning", "call_close", "message")
        .transition("content", "end", "message")
        .transition("message", "call_open", "call")
        .transition("call", "call_close", "message")
        .transition("call", "end", "message")
        .transition("call", "start", "message")
        .calls(CallSyntax::Shaped(shape::intern(call_shape())))
        .framing("message")
        .framing("thought_header")
        .framing("aside")
        .closes_at_stop("call")
        .turn_anchor("<|start|>assistant")
        .stop_tokens(["<|return|>", "<|call|>"])
        .stops_the_engine_at([("<|call|>", 200_012), ("<|return|>", 200_002)])
        .with_layout(layout())
        .close_ends_every_message()
        .keeps_exits_out_of_json()
        .reads_undeclared_calls()
        .reads_thought_beside_calls_under("thinking")
        .joins_every_tool_description()
        .writes_the_first_call_alone()
}

/// How a forced call is written: the commentary message to the tool, its header the recipient
/// and the JSON constraint with nothing between them, and the arguments as one JSON value; the
/// turn's stop (`<|call|>`) closes it, so the call writes no close and a turn holds one call:
/// the layout names no text between two calls, and a request that asks for one call at most
/// gets the same tag. A thought before it closes with `<|end|>` and the next message's
/// `<|start|>assistant` follows. The answer has no layout of its own.
///
/// The header is written with no space before `<|constrain|>`, as the gateway has always held a
/// forced call of this format; the model itself writes a space there, and the reader takes both
/// (`docs/tables.md`). The same layout writes the tag of a request that owes no call, and the
/// text after the thought's close stands in a JSON answer's tag. That close ends every message
/// of the conversation, a user's too, so every generation prompt ends with it and the turn's
/// opener: the table says so, and [`Format::thought_closed`] reads no prompt as a closed thought.
fn layout() -> Layout {
    let piece = |text: &str| Segment::Lit(text.into());
    Layout {
        call: CallLayout {
            lead: Written([piece("<|channel|>commentary ")].into()),
            header: Written(
                [
                    Segment::Slot(Slot::Name),
                    piece("<|constrain|>json<|message|>"),
                ]
                .into(),
            ),
            before: "".into(),
            parameter: Written::default(),
            between: "".into(),
            after: "".into(),
            trailer: "".into(),
            close: None,
        },
        between_calls: None,
        after_calls: "".into(),
        values: Spellings::default(),
        thought: Some(Message {
            before: "".into(),
            after: "<|start|>assistant".into(),
            stops: false,
            close: Some("<|end|>".into()),
        }),
        answer: None,
    }
}

/// A call's header after `to=functions.`: the tool's name up to a space or the next marker,
/// whatever else the header holds (the channel, `<|constrain|>json`), and `<|message|>`.
fn call_shape() -> CallShape {
    let name = Class::new([' ', '\t', '\n', '\x0C', '\r', '<'].map(|c| (c, c)), true);
    CallShape {
        header: Pattern(
            [
                Atom::Run {
                    class: name,
                    min: 1,
                    max: None,
                    greedy: true,
                    capture: Some(Slot::Name),
                },
                Atom::Run {
                    class: Class::any(),
                    min: 0,
                    max: None,
                    greedy: false,
                    capture: None,
                },
                Atom::Lit("<|message|>".into()),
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
        adapt,
        engine::Engine,
        grammar::{AddedTokens, GrammarStart, Options},
        testing::{drive, tool},
        Declared,
    };

    /// Each turn reads as the Harmony token parser reads it: the thought, the answer, a call
    /// under either order of its header, and every header whose body is a thought, the stop
    /// token hidden as the stop decoder hides it. Each turn it reads otherwise says so.
    #[test]
    fn a_turn_reads_as_the_harmony_parser_reads_it() {
        let call = ("get_weather", r#"{"city": "Paris"}"#);
        let mut turns = vec![
            (
                "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant\
                 <|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
                 {\"city\": \"Paris\"}"
                    .into(),
                Some("Need the weather."),
                None,
                vec![call],
            ),
            (
                " to=functions.get_weather<|channel|>commentary json<|message|>{\"city\": \"Paris\"}"
                    .into(),
                None,
                None,
                vec![call],
            ),
            (
                "<|channel|>analysis to=functions.get_weather <|constrain|>json<|message|>\
                 {\"city\": \"Paris\"}"
                    .into(),
                None,
                None,
                vec![call],
            ),
            (
                "<|channel|>commentary to=functions.get-weather.v2 json<|message|>{}".into(),
                None,
                None,
                vec![("get-weather.v2", "{}")],
            ),
            (
                "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final\
                 <|message|>The answer."
                    .into(),
                Some("Think."),
                Some("The answer."),
                vec![],
            ),
            // Not the token parser's read: it takes a start marker in a call's body for the
            // arguments' text. The table ends the call there, with no arguments.
            (
                "<|channel|>commentary to=functions.get_weather json<|message|><|start|>assistant"
                    .into(),
                None,
                None,
                vec![("get_weather", "")],
            ),
            // A preamble, then the call it announces.
            (
                "<|channel|>commentary<|message|>Looking it up.<|end|><|start|>assistant\
                 <|channel|>commentary to=functions.get_weather json<|message|>\
                 {\"city\": \"Paris\"}"
                    .into(),
                Some("Looking it up."),
                None,
                vec![call],
            ),
            // A channel whose name begins with a named one and runs on reads as that channel;
            // `final` is named whole, so its body is the answer. Not the token parser's read: it
            // takes each such channel as one of its own.
            ("<|channel|>analysisX<|message|>Hmm.".into(), Some("Hmm."), None, vec![]),
            ("<|channel|>commentaryX<|message|>Hmm.".into(), Some("Hmm."), None, vec![]),
            ("<|channel|>finalX<|message|>Done.".into(), None, Some("Done."), vec![]),
            // A recipient that is no function and no tool of the model's own: the channel decides.
            (
                "<|channel|>commentary to=repo_browser.print_tree <|constrain|>json<|message|>\
                 {\"path\": \".\"}"
                    .into(),
                Some(r#"{"path": "."}"#),
                None,
                vec![],
            ),
            (
                "<|channel|>analysis to=foo<|message|>Let me think.".into(),
                Some("Let me think."),
                None,
                vec![],
            ),
            // A header that names no channel.
            ("<|message|>Plain.".into(), None, Some("Plain."), vec![]),
            // A channel the table does not name: its body is the answer.
            ("<|channel|>notes<|message|>Plain.".into(), None, Some("Plain."), vec![]),
            // A call whose body is no JSON value: the body as written is its arguments.
            (
                "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
                 city=Paris"
                    .into(),
                None,
                None,
                vec![("get_weather", "city=Paris")],
            ),
        ];
        // The model's own tools, under either order of the header and on every channel.
        for tool in ["python", "browser", "container"] {
            for header in [
                format!(" to={tool}<|channel|>analysis<|message|>"),
                format!("<|channel|>analysis to={tool} code<|message|>"),
                format!(" to={tool}<|channel|>commentary code<|message|>"),
                format!(" to={tool}<|channel|>commentary<|message|>"),
                format!(" to={tool}<|channel|>final<|message|>"),
            ] {
                turns.push((
                    format!(
                        "{header}print(1)<|end|><|start|>assistant<|channel|>final<|message|>Done."
                    ),
                    Some("print(1)"),
                    Some("Done."),
                    vec![],
                ));
            }
        }
        for (output, reasoning, content, calls) in turns {
            let output = output.as_str();
            let mut engine = Engine::new(gpt_oss(), Declared::default());
            let events = drive(
                &mut engine,
                "<|start|>user<|message|>Hi<|end|><|start|>assistant",
                &[output],
            );
            let message = adapt::chat::message(0, &events).message;
            assert_eq!(message.reasoning_content.as_deref(), reasoning, "{output}");
            assert_eq!(message.content.as_deref(), content, "{output}");
            let read: Vec<(String, String)> = message
                .tool_calls
                .unwrap_or_default()
                .into_iter()
                .map(|call| {
                    (
                        call.function.name,
                        call.function.arguments.unwrap_or_default(),
                    )
                })
                .collect();
            let expected: Vec<(String, String)> = calls
                .iter()
                .map(|(n, a)| (n.to_string(), a.to_string()))
                .collect();
            assert_eq!(read, expected, "{output}");
        }
    }

    fn tools() -> Vec<Tool> {
        vec![
            tool(
                "get_weather",
                value!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
            ),
            tool(
                "lookup",
                value!({"type": "object", "properties": {"q": {"type": "string"}}}),
            ),
        ]
    }

    fn calls(format: &Format, options: Options) -> Option<Value> {
        format
            .grammar_for(&tools(), options)
            .map(|grammar| grammar.payload())
    }

    #[test]
    fn the_table_validates_and_its_layout_fits() {
        let format = gpt_oss();
        format.validate().expect("a sound table");
        assert_eq!(layout().check(&format), Ok(()));
        assert_eq!(format.layout(), Some(&layout()));
    }

    /// The bytes a forced call of this format has always been held to, before the arguments.
    /// What the tag takes and refuses around them, wherever the prompt and the engine leave the
    /// model, is held as text in `tests/bellwether_templates.rs`.
    const FORCED: &str =
        "<|channel|>commentary to=functions.get_weather<|constrain|>json<|message|>";

    /// The forced bytes are the pipeline's spelling, with no space before `<|constrain|>`; the
    /// chat template renders one there. The table reads both as the same call.
    #[test]
    fn the_forced_bytes_read_back_as_the_call() {
        for output in [
            format!("{FORCED}{{\"city\": \"Paris\"}}"),
            "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>\
             {\"city\": \"Paris\"}"
                .to_string(),
            format!(
                "<|channel|>analysis<|message|>Need the weather.<|end|><|start|>assistant\
                 {FORCED}{{\"city\": \"Paris\"}}"
            ),
        ] {
            let mut engine = Engine::new(gpt_oss(), Declared::default());
            let events = drive(
                &mut engine,
                "<|start|>user<|message|>Hi<|end|><|start|>assistant",
                &[output.as_str()],
            );
            let calls = adapt::chat::message(0, &events)
                .message
                .tool_calls
                .unwrap_or_default();
            assert_eq!(calls.len(), 1, "{output}");
            assert_eq!(calls[0].function.name, "get_weather", "{output}");
            assert_eq!(
                calls[0].function.arguments.as_deref(),
                Some(r#"{"city": "Paris"}"#),
                "{output}"
            );
        }
    }

    /// What the layout writes after the thought's close: the next message's opener.
    const NEXT: &str = "<|start|>assistant";

    const STARTS: [GrammarStart; 4] = [
        GrammarStart::Unknown,
        GrammarStart::Either,
        GrammarStart::AfterReasoning,
        GrammarStart::FirstToken,
    ];

    /// The thought a tag writes for an engine that starts at the first token inside it: text
    /// with none of the table's terminals, up to the thought's close.
    fn open_thought() -> Value {
        value!({
            "type": "tag",
            "begin": "",
            "content": {"type": "any_text", "excludes": [
                "<|channel|>analysis<|message|>", "<|channel|>final<|message|>",
                "<|channel|>commentary<|message|>", "<|channel|>analysis",
                "<|channel|>commentary", "to=python", "to=browser", "to=container",
                "<|message|>", "<|end|>", "<|start|>", "to=functions.", "<|call|>",
            ]},
            "end": "<|end|>",
        })
    }

    /// A JSON answer's tag, which has no layout of its own, is the final message; behind an open
    /// thought the next message's opener now stands after the thought's close, as before a call.
    #[test]
    fn a_json_answer_behind_an_open_thought_opens_the_next_message() {
        let format = gpt_oss();
        let schema = std::sync::Arc::new(value!({"type": "object"}));
        let answer = |begin: &str| {
            value!({
                "type": "tag",
                "begin": begin,
                "content": {"type": "json_schema", "json_schema": {"type": "object"}},
                "end": "<|end|>",
            })
        };
        for start in STARTS {
            let behind_the_prompt = format
                .answer_grammar_for(&schema, false, start)
                .expect("a tag")
                .payload();
            assert_eq!(
                behind_the_prompt["format"],
                answer("<|channel|>final<|message|>"),
                "{start:?}"
            );
            let behind_a_thought = format
                .answer_grammar_for(&schema, true, start)
                .expect("a tag")
                .payload();
            let expected = match start {
                GrammarStart::FirstToken => value!({"type": "sequence", "elements": [
                    open_thought(),
                    answer("<|start|>assistant<|channel|>final<|message|>"),
                ]}),
                GrammarStart::AfterReasoning => {
                    answer("<|start|>assistant<|channel|>final<|message|>")
                }
                GrammarStart::Unknown | GrammarStart::Either => {
                    answer("<|end|><|start|>assistant<|channel|>final<|message|>")
                }
            };
            assert_eq!(behind_a_thought["format"], expected, "{start:?}");
        }
    }

    /// A prompt of the family ends with the close of the message before the turn and the turn's
    /// opener, the bytes the layout writes after a thought: `<|end|>` closes every message alike,
    /// so such a prompt says nothing of a thought and reads as not closed
    /// ([`Format::thought_closed`]).
    #[test]
    fn a_generation_prompt_does_not_read_as_a_closed_thought() {
        let format = gpt_oss();
        for prompt in [
            "<|start|>user<|message|>Hi<|end|><|start|>assistant",
            "<|start|>user<|message|>Hi<|end|>",
            "<|start|>user<|message|>Hi",
            "<|start|>user<|message|>Hi<|end|><|start|>assistant<|channel|>analysis<|message|>",
        ] {
            assert!(!format.thought_closed(prompt), "{prompt}");
        }
    }

    /// The word is this table's own: every other table of the registry whose layout writes text
    /// after the thought's close still reads a prompt that ends with that close and that text as
    /// a closed thought. The walk passes this table and Beam, whose close also ends every message,
    /// by their names, so it holds where the registry
    /// lists the table, and it counts the tables it read, so it does not hold by reading none.
    #[test]
    fn the_close_and_its_text_still_read_closed_in_every_other_registry_table() {
        use crate::formats::registry::Table;
        let own = gpt_oss();
        let mut read = 0;
        for table in Table::ALL {
            let format = table.format();
            let Some(thought) = format.layout().and_then(|layout| layout.thought.as_ref()) else {
                continue;
            };
            let Some(close) = thought.close.as_deref() else {
                continue;
            };
            if thought.after.is_empty() || [own.name(), "beam"].contains(&table.name()) {
                continue;
            }
            assert!(
                format.thought_closed(&format!("x{close}{}", thought.after)),
                "{}",
                table.name()
            );
            read += 1;
        }
        assert!(
            read > 0,
            "no table of the registry writes text after its thought's close"
        );
    }

    /// An engine that starts the grammar behind its reasoning parser has read the thought the
    /// model wrote itself on a prompt that opens none: the forced call then stands behind the
    /// next message's opener, the first of the two begins the pipeline holds a forced call to.
    #[test]
    fn a_forced_call_behind_the_models_own_thought_opens_its_message() {
        let format = gpt_oss();
        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let options = Options {
            at_least_one: true,
            reasoning_open: false,
            thought_closed: format.thought_closed(prompt),
            one_call: false,
            start: GrammarStart::AfterReasoning,
        };
        let payload = calls(&format, options).expect("a tag");
        let elements = &payload["format"]["elements"];
        assert_eq!(elements[0], value!({"type": "const_string", "value": NEXT}));
        let call = &elements[1]["elements"];
        let lead = call[0]["value"].as_str().expect("the lead");
        let header = call[1]["tags"][0]["begin"].as_str().expect("the header");
        assert_eq!(format!("{NEXT}{lead}{header}"), format!("{NEXT}{FORCED}"));
        assert_eq!(elements.as_array().map(Vec::len), Some(2));
    }

    /// A required call, wherever the thought stands.
    fn required() -> Options {
        Options {
            at_least_one: true,
            reasoning_open: false,
            thought_closed: false,
            one_call: false,
            start: GrammarStart::AfterReasoning,
        }
    }

    /// The texts the JSON of a required call's arguments holds none of, as each tool's tag
    /// writes them.
    fn kept_out_of_the_json() -> Vec<String> {
        let payload = calls(&gpt_oss(), required()).expect("a tag");
        let tags = payload["format"]["elements"][1]["elements"][1]["tags"]
            .as_array()
            .expect("the tags")
            .clone();
        assert_eq!(tags.len(), 2, "{payload}");
        let lists: Vec<Vec<String>> = tags
            .iter()
            .map(|tag| {
                serde_json::from_value(tag["content"]["excludes"].clone()).unwrap_or_default()
            })
            .collect();
        assert_eq!(lists[0], lists[1], "{payload}");
        lists[0].clone()
    }

    /// The reader ends a call at its close, at the message's end and at the next message's
    /// start, wherever the JSON of the arguments stands: the tag keeps the three out of it.
    #[test]
    fn a_calls_json_holds_none_of_the_terminals_that_leave_the_call() {
        assert_eq!(kept_out_of_the_json(), ["<|call|>", "<|end|>", "<|start|>"]);
    }

    /// The round trip of what the tag can write: a string of the arguments that spells one of
    /// the table's markers reads back whole, but for the markers that would cut the call at
    /// the reader, and those are the ones the tag keeps out.
    #[test]
    fn a_marker_in_a_string_reads_back_whole_wherever_the_tag_does_not_keep_it_out() {
        let kept_out = kept_out_of_the_json();
        for marker in [
            "<|call|>",
            "<|end|>",
            "<|start|>",
            "<|return|>",
            "<|channel|>",
            "<|message|>",
            "<|constrain|>",
        ] {
            let arguments = format!("{{\"city\": \"x{marker}y\"}}");
            let output = format!("{FORCED}{arguments}");
            let mut engine = Engine::new(gpt_oss(), Declared::default());
            let events = drive(
                &mut engine,
                "<|start|>user<|message|>Hi<|end|><|start|>assistant",
                &[output.as_str()],
            );
            let calls = adapt::chat::message(0, &events)
                .message
                .tool_calls
                .unwrap_or_default();
            assert_eq!(calls.len(), 1, "{marker}");
            let whole = calls[0].function.arguments.as_deref() == Some(arguments.as_str());
            assert_eq!(
                whole,
                !kept_out.iter().any(|kept| kept == marker),
                "{marker}"
            );
        }
    }

    /// The second spelling has no rule for the list: the tag stays expressible there, its JSON
    /// written without the list, and the spelling names that loosening in its notes.
    #[test]
    fn the_tag_with_its_list_has_a_lark_spelling() {
        let format = gpt_oss();
        let grammar = format.grammar_for(&tools(), required()).expect("a tag");
        let tokens = AddedTokens::new(
            format
                .terminal_texts()
                .map(str::to_string)
                .zip(200_000u32..),
            Some(199_999),
        );
        let note = "a JSON schema's excluded words are not held out of its strings";
        let lark = grammar.to_lark(&tokens).expect("a Lark spelling");
        assert!(lark.notes.iter().any(|n| n == note), "{:?}", lark.notes);
    }

    /// The mark is this table's own: the tag of every registered table is the one it was. The
    /// walk passes this table by its name, so it holds where the registry lists the table.
    #[test]
    fn no_other_table_of_the_registry_keeps_exits_out_of_its_json() {
        let own = gpt_oss();
        assert!(own.json_holds_no_exit());
        let mut read = 0;
        for table in crate::formats::Table::ALL {
            if table.name() == own.name() {
                continue;
            }
            assert!(
                !table.format().json_holds_no_exit(),
                "{} keeps exits out of its JSON",
                table.name()
            );
            read += 1;
        }
        assert!(read > 0, "the registry lists no other table");
    }
}
