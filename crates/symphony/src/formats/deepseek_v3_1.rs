//! DeepSeek V3.1: the thought between `<think>` and `</think>`, the prompt opening it (`<think>`)
//! or closing it at once (`</think>`) right after `<｜Assistant｜>`, and the calls as one block,
//! `<｜tool▁calls▁begin｜>` to `<｜tool▁calls▁end｜>`, holding one `<｜tool▁call▁begin｜>` per call:
//! the tool's name, `<｜tool▁sep｜>`, the arguments object alone and `<｜tool▁call▁end｜>`, with
//! nothing between the calls. Content comes before the block. As the checkpoint's template renders
//! it for `deepseek-ai/DeepSeek-V3.1`:
//!
//! ```text
//! Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>
//! ```
//!
//! The templates of DeepSeek V3.1 and V3.1-Terminus write this spelling (the gateway's older
//! `deepseek31` parser's); DeepSeek V3's puts `function<｜tool▁sep｜>` before the name and a
//! `json` code fence around the arguments ([`deepseek_v3`]), and V3.2 and V4 write DSML, each with
//! a table of its own ([`deepseek_v3_2`], [`deepseek_v4`]). DeepSeek-V3.2-Exp's template writes
//! this spelling too, but the engine renders that checkpoint through the V3.2 encoder, so its
//! group reads with [`deepseek_v3_2`]. Recorded as `deepseek-v3.1`, whose parse sets hold content
//! alone: the template takes a call's arguments as a string, so the recorder, whose corpus holds
//! them as an object, refused every call case; the calls stand on the turns the template renders,
//! held in the tests below.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.
//!
//! [`deepseek_v3`]: super::deepseek_v3()
//! [`deepseek_v3_2`]: super::deepseek_v3_2()
//! [`deepseek_v4`]: super::deepseek_v4()

use crate::format::{CallSyntax, Emits, Format};

/// The marker between a call's name and its arguments.
pub const SEP: &str = "<｜tool▁sep｜>";

/// What the template writes between two calls of the block: nothing. The syntax and the layout
/// both say it: the block holds its calls with the syntax's between them, and the tag of a
/// required turn that may hold several calls reads the layout's to take the block and no free
/// text, so the two read this one text.
const BETWEEN_CALLS: &str = "";

/// The DeepSeek V3.1 table.
pub fn deepseek_v3_1() -> Format {
    Format::new("deepseek_v3.1")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("calls_open", "<｜tool▁calls▁begin｜>")
        .terminal("calls_close", "<｜tool▁calls▁end｜>")
        .terminal("call_open", "<｜tool▁call▁begin｜>")
        .terminal("call_close", "<｜tool▁call▁end｜>")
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
        .transition("call", "call_open", "call")
        .transition("call", "calls_close", "content")
        .transition("calls", "calls_close", "content")
        .calls(CallSyntax::NamedArguments {
            marker: SEP,
            between_calls: BETWEEN_CALLS,
        })
        .with_layout(super::calls_layout(BETWEEN_CALLS))
        .opens_turn("<｜Assistant｜>")
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::Tool;
    use serde_json::{json as value, Value};

    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::{DropReason, Event, Events, FinishReason},
        grammar::{GrammarStart, Options},
        input::{EngineFinish, Input},
        parser::Parser,
        testing::{bytes, calls, content, finish, malformed_texts, reasoning, tool},
        Declared,
    };

    /// The generation prompt's tail in chat mode: the turn's opener and the thought closed at once.
    const CHAT: &str = "<｜Assistant｜></think>";
    /// The generation prompt's tail in thinking mode: the turn's opener and the thought opened.
    const THINKING: &str = "<｜Assistant｜><think>";

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        let mut parser = Engine::new(deepseek_v3_1(), Declared::default());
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

    /// A turn as the checkpoint's chat template renders it (`chat_template` of
    /// `deepseek-ai/DeepSeek-V3.1`, the arguments given as the strings the template concatenates):
    /// the prompt's tail, the turn, and the message the template rendered.
    struct RenderedTurn {
        tail: &'static str,
        output: &'static str,
        reasoning: &'static str,
        content: &'static str,
        calls: &'static [(&'static str, &'static str)],
    }

    /// The turns the template renders for the shapes a tool-calling conversation takes: one call,
    /// three calls in one block, a call after content, a call with no arguments, nested and
    /// non-ASCII values, and content alone, in chat mode; and, in thinking mode, the same turns
    /// after the thought the model writes before `</think>` (the template renders no thought back
    /// into the history, so the thought's bytes are this test's).
    const RENDERED_TURNS: &[RenderedTurn] = &[
        RenderedTurn {
            tail: CHAT,
            output: "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "",
            calls: &[("get_weather", "{\"city\": \"Paris\"}")],
        },
        RenderedTurn {
            tail: CHAT,
            output: "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Rome\"}<｜tool▁call▁end｜><｜tool▁call▁begin｜>get_stock_price<｜tool▁sep｜>{\"ticker\": \"MSFT\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "",
            calls: &[
                ("get_weather", "{\"city\": \"Paris\"}"),
                ("get_weather", "{\"city\": \"Rome\"}"),
                ("get_stock_price", "{\"ticker\": \"MSFT\"}"),
            ],
        },
        RenderedTurn {
            tail: CHAT,
            output: "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\", \"unit\": \"celsius\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "Let me check.",
            calls: &[("get_weather", "{\"city\": \"Paris\", \"unit\": \"celsius\"}")],
        },
        RenderedTurn {
            tail: CHAT,
            output: "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_stock_price<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "",
            calls: &[("get_stock_price", "{}")],
        },
        RenderedTurn {
            tail: CHAT,
            output: "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>save_note<｜tool▁sep｜>{\"title\": \"Plan\", \"body\": \"Line one\\nLine two with \\\"quotes\\\" and a backslash \\\\\", \"tags\": [\"a\", \"b\"], \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "",
            calls: &[(
                "save_note",
                "{\"title\": \"Plan\", \"body\": \"Line one\\nLine two with \\\"quotes\\\" and a backslash \\\\\", \"tags\": [\"a\", \"b\"], \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}}",
            )],
        },
        RenderedTurn {
            tail: CHAT,
            output: "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>save_note<｜tool▁sep｜>{\"title\": \"計画 🌍\", \"body\": \"café\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "",
            calls: &[("save_note", "{\"title\": \"計画 🌍\", \"body\": \"café\"}")],
        },
        RenderedTurn {
            tail: CHAT,
            output: "It is sunny in Paris.",
            reasoning: "",
            content: "It is sunny in Paris.",
            calls: &[],
        },
        RenderedTurn {
            tail: THINKING,
            output: "The user asks about Paris.</think><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "The user asks about Paris.",
            content: "",
            calls: &[("get_weather", "{\"city\": \"Paris\"}")],
        },
        RenderedTurn {
            tail: THINKING,
            output: "Say something first.</think>Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "Say something first.",
            content: "Let me check.",
            calls: &[("get_weather", "{\"city\": \"Paris\"}")],
        },
        RenderedTurn {
            tail: THINKING,
            output: "97 is not divisible by 2, 3, 5 or 7.</think>Yes, 97 is prime.",
            reasoning: "97 is not divisible by 2, 3, 5 or 7.",
            content: "Yes, 97 is prime.",
            calls: &[],
        },
        RenderedTurn {
            tail: THINKING,
            output: "</think><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_stock_price<｜tool▁sep｜>{\"ticker\": \"MSFT\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            reasoning: "",
            content: "",
            calls: &[("get_stock_price", "{\"ticker\": \"MSFT\"}")],
        },
    ];

    fn check(turn: &RenderedTurn, events: &[Event], how: &str) {
        assert_eq!(bytes(events), turn.output, "{how}: {:?}", turn.output);
        assert_eq!(
            reasoning(events),
            turn.reasoning,
            "{how}: {:?}",
            turn.output
        );
        assert_eq!(content(events), turn.content, "{how}: {:?}", turn.output);
        let expected: Vec<(String, String)> = turn
            .calls
            .iter()
            .map(|(name, arguments)| ((*name).to_string(), (*arguments).to_string()))
            .collect();
        assert_eq!(calls(events), expected, "{how}: {:?}", turn.output);
        assert_eq!(
            malformed_texts(events),
            Vec::<&str>::new(),
            "{how}: {:?}",
            turn.output
        );
        let count = u32::try_from(turn.calls.len()).expect("a few calls");
        assert_eq!(
            finish(events),
            (FinishReason::Stop, count),
            "{how}: {:?}",
            turn.output
        );
    }

    #[test]
    fn every_turn_the_template_renders_reads_back_as_the_message_it_rendered() {
        for turn in RENDERED_TURNS {
            let events = run(turn.tail, &[turn.output]);
            check(turn, &events, "whole");
        }
    }

    #[test]
    fn every_turn_reads_the_same_at_every_cut() {
        for turn in RENDERED_TURNS {
            for (at, _) in turn.output.char_indices().skip(1) {
                let (head, rest) = turn.output.split_at(at);
                let events = run(turn.tail, &[head, rest]);
                check(turn, &events, &format!("cut at {at}"));
            }
            let pieces: Vec<&str> = turn
                .output
                .char_indices()
                .map(|(at, c)| &turn.output[at..at + c.len_utf8()])
                .collect();
            let events = run(turn.tail, &pieces);
            check(turn, &events, "character by character");
        }
    }

    #[test]
    fn the_markers_are_wrapping_and_the_arguments_are_the_models_bytes() {
        let events = run(CHAT, &[RENDERED_TURNS[2].output]);
        for marker in [
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>",
            "<｜tool▁call▁end｜>",
            "<｜tool▁calls▁end｜>",
        ] {
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    Event::Dropped { text, why: DropReason::Wrapper } if text.text == marker
                )),
                "{marker} dropped as wrapping"
            );
        }
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallStart { index: 0, name, .. } if name == "get_weather"
        )));
    }

    /// Prose between two calls of the block, where the template writes nothing: the chat
    /// message's content and the stream's deltas are the model's words with the spaces between
    /// them, whole, at every cut and one character at a time alike; both calls are read, and the
    /// space after the first call's end and the one before the next call's opener are the
    /// template's.
    #[test]
    fn prose_between_two_calls_reaches_the_client_as_the_model_wrote_it() {
        let output = concat!(
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}",
            "<｜tool▁call▁end｜> and also this one <｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>",
            "{\"city\": \"Rome\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        );
        let prose = "and also this one";
        let expected_calls = [
            (
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string(),
            ),
            (
                "get_weather".to_string(),
                "{\"city\": \"Rome\"}".to_string(),
            ),
        ];
        let shown = |events: &[Event]| chat::message(0, events).message.content;
        let streamed = |events: &[Event]| -> String {
            chat::deltas(0, events)
                .into_iter()
                .filter_map(|choice| choice.delta.content)
                .collect()
        };
        let whole = run(CHAT, &[output]);
        assert_eq!(bytes(&whole), output);
        assert_eq!(calls(&whole), expected_calls);
        assert_eq!(content(&whole), "");
        assert_eq!(malformed_texts(&whole), ["and", " also", " this", " one"]);
        assert_eq!(shown(&whole).as_deref(), Some(prose));
        assert_eq!(streamed(&whole), prose);
        for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
            let events = run(CHAT, &[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            assert_eq!(calls(&events), expected_calls, "cut at {cut}");
            assert_eq!(shown(&events).as_deref(), Some(prose), "cut at {cut}");
            assert_eq!(streamed(&events), prose, "cut at {cut}");
        }
        let pieces: Vec<&str> = output
            .char_indices()
            .map(|(at, c)| &output[at..at + c.len_utf8()])
            .collect();
        let events = run(CHAT, &pieces);
        assert_eq!(bytes(&events), output);
        assert_eq!(calls(&events), expected_calls);
        assert_eq!(shown(&events).as_deref(), Some(prose));
        assert_eq!(streamed(&events), prose);
    }

    #[test]
    fn content_and_a_thought_without_calls_keep_the_other_families_markers_as_text() {
        // The two probes: the fenced `<tool_call>` block is no marker of this table, so it stays
        // content; `</think>` is, so a thought that quotes it ends there (the engine's rule for a
        // marker inside a channel, bellwether #16).
        let fence =
            "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \
                     {\"city\": \"Paris\"}}\n</tool_call>\n```\n\nThat is all.";
        let events = run(CHAT, &[fence]);
        assert_eq!(content(&events), fence);
        assert!(calls(&events).is_empty());
        assert_eq!(finish(&events), (FinishReason::Stop, 0));
        let events = run(
            THINKING,
            &["I could write </think> here but it is just text... no, I will answer.</think>Paris."],
        );
        assert_eq!(reasoning(&events), "I could write ");
        assert_eq!(
            content(&events),
            " here but it is just text... no, I will answer.</think>Paris."
        );
    }

    #[test]
    fn a_block_inside_the_thought_ends_it_and_is_the_calls() {
        // The template closes the thought before the block; a model that opens the block inside
        // its thought still gets its call read, as the V4 table reads it.
        let events = run(
            THINKING,
            &["Calling now<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"],
        );
        assert_eq!(reasoning(&events), "Calling now");
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string()
            )]
        );
        assert_eq!(content(&events), "");
    }

    #[test]
    fn a_stream_cut_inside_a_call_ends_it_with_what_arrived() {
        let mut parser = Engine::new(deepseek_v3_1(), Declared::default());
        let mut out = Events::new();
        parser
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: CHAT,
                },
                &mut out,
            )
            .expect("prompt");
        parser
            .feed(
                Input::Delta {
                    token_ids: &[],
                    text: "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Par",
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
        assert_eq!(
            calls(&events),
            [("get_weather".to_string(), "{\"city\": \"Par".to_string())]
        );
        assert_eq!(finish(&events).0, FinishReason::Length);
    }

    #[test]
    fn the_prompt_decides_where_the_output_starts() {
        let format = deepseek_v3_1();
        assert!(format.reasoning_open("<｜User｜>Hi<｜Assistant｜><think>"));
        assert!(!format.reasoning_open("<｜User｜>Hi<｜Assistant｜></think>"));
        // After a tool result the prompt ends in `<｜tool▁output▁end｜>` with no new opener: the
        // replay walks the previous turn's calls block from its `<｜Assistant｜>` and leaves the
        // output in content, where the template puts it.
        let prompt = "<｜User｜>Weather in Paris?<｜Assistant｜></think><｜tool▁calls▁begin｜>\
                      <｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\"}\
                      <｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>\
                      <｜tool▁output▁begin｜>{\"temperature\": 18}<｜tool▁output▁end｜>";
        assert_eq!(
            format.replay(prompt),
            &prompt[prompt.find("<｜Assistant｜>").expect("the opener")..]
        );
        assert!(!format.reasoning_open(prompt));
        let events = run(prompt, &["It is 18 degrees."]);
        assert_eq!(content(&events), "It is 18 degrees.");
        assert!(calls(&events).is_empty());
        // A marker quoted in an earlier turn moves nothing.
        let quoted = "<｜User｜>What does <think> do?<｜Assistant｜></think>It opens a thought.\
                      <｜end▁of▁sentence｜><｜User｜>And <｜tool▁calls▁begin｜>?<｜Assistant｜></think>";
        assert!(!format.reasoning_open(quoted));
        let events = run(quoted, &["It opens the calls."]);
        assert_eq!(content(&events), "It opens the calls.");
    }

    #[test]
    fn the_table_validates_and_names_its_opener() {
        let format = deepseek_v3_1();
        format.validate().expect("a valid table");
        assert_eq!(format.name(), "deepseek_v3.1");
        assert_eq!(format.turn_opener(), Some("<｜Assistant｜>"));
    }

    /// The arguments of the named case and of the required case of a forced set a live cell ran
    /// against the engine, as the model wrote them under the gateway's older constraint (the
    /// thoughts are this test's: that cell ran in chat mode).
    const FORCED_NAMED_ARGUMENTS: &str = "{\"location\": \"London\", \"days\": 3, \"details\": [\"high_low_temperature\", \"humidity\", \"precipitation\"]}";
    const FORCED_NAMED_THOUGHT: &str = "The user wants a three-day forecast for London with the high and low temperature, the humidity and the precipitation. I call the function with those details.";
    const FORCED_REQUIRED_ARGUMENTS: &str = "{\"number\": 5, \"sort_by\": \"popularity\"}";
    /// The required case's answer under the older path: the list of calls the older constraint
    /// asks for.
    const FORCED_REQUIRED_LIST: &str = "[{\"name\": \"metropolitan_museum_get_top_artworks\", \"parameters\": {\"number\": 5, \"sort_by\": \"popularity\"}}]";

    /// The tools of the two forced cases, with the schemas their calls were recorded under.
    fn forecast() -> Tool {
        tool(
            "detailed_weather_forecast",
            value!({
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "days": {"type": "integer"},
                    "details": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["location", "days"],
            }),
        )
    }

    fn artworks() -> Tool {
        tool(
            "metropolitan_museum_get_top_artworks",
            value!({
                "type": "object",
                "properties": {"number": {"type": "integer"}, "sort_by": {"type": "string"}},
                "required": ["number"],
            }),
        )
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

    fn payload(tools: &[Tool], options: Options) -> Option<Value> {
        deepseek_v3_1()
            .grammar_for(tools, options)
            .map(|grammar| grammar.payload())
    }

    /// One call as the tag writes it: the call's opener, the tool's name and the separator, the
    /// arguments the tool's schema accepts, and the call's close.
    fn written_call(tool: &Tool) -> Value {
        value!({"type": "sequence", "elements": [
            {"type": "const_string", "value": format!("<｜tool▁call▁begin｜>{}<｜tool▁sep｜>", tool.function.name)},
            {"type": "json_schema", "json_schema": tool.function.parameters_schema()},
            {"type": "const_string", "value": "<｜tool▁call▁end｜>"},
        ]})
    }

    /// One call with `arguments` as the tag writes the block around it.
    fn written(name: &str, arguments: &str) -> String {
        format!(
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>{name}<｜tool▁sep｜>{arguments}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
        )
    }

    /// What the table says of an output: the calls, the finish, the content and the reasoning.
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

    /// What the table says of `output` after the prompt's `tail`: the same whole, at every
    /// two-way cut and character by character, every byte accounted for and none malformed.
    fn the_same_at_every_cut(tail: &str, output: &str) -> Said {
        let events = run(tail, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(malformed_texts(&events), Vec::<&str>::new(), "{output:?}");
        let whole = said(&events);
        for (at, _) in output.char_indices().skip(1) {
            let (head, rest) = output.split_at(at);
            assert_eq!(
                said(&run(tail, &[head, rest])),
                whole,
                "cut at {at}: {output:?}"
            );
        }
        let pieces: Vec<&str> = output
            .char_indices()
            .map(|(at, c)| &output[at..at + c.len_utf8()])
            .collect();
        assert_eq!(
            said(&run(tail, &pieces)),
            whole,
            "character by character: {output:?}"
        );
        whole
    }

    #[test]
    fn a_forced_call_is_the_block_holding_the_name_the_separator_and_the_tools_schema() {
        // A named function on a prompt with the thought closed (chat mode), for an engine that
        // starts the grammar after its reasoning parser has seen the thought's close: the block
        // at once, entered from the turn's own state or right after `</think>`, holding the one
        // call as the template writes it (the call's opener, the tool's name, `<｜tool▁sep｜>`,
        // the arguments the tool's schema accepts, the call's close), closed by the block's close,
        // and nothing after it.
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
                "end": "<｜tool▁calls▁end｜>",
            })
        };
        assert_eq!(
            got,
            value!({"format": {
                "type": "triggered_tags",
                "triggers": ["<｜tool▁calls▁begin｜>", "</think>"],
                "tags": [
                    tag("<｜tool▁calls▁begin｜>"),
                    tag("</think><｜tool▁calls▁begin｜>"),
                ],
                "at_least_one": true,
                "stop_after_first": true,
            }})
        );
        // `required` with parallel calls allowed: one or more calls to any of the tools, nothing
        // between them, the block closed after the last, and more blocks may follow back to
        // back. The layout says what stands between two calls, so the tag takes the blocks
        // alone: it has no trigger, and no words stand after a block. The thought's close may
        // stand once, before the first block; a later block opens by the block's opener alone.
        let got = payload(
            &[forecast(), artworks()],
            forced(false, false, GrammarStart::AfterReasoning),
        )
        .expect("a tag");
        assert_eq!(
            got["format"]["elements"][0],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        let format = &got["format"]["elements"][1];
        assert_eq!(format["type"], "tags_with_separator");
        assert_eq!(format["separator"], "");
        assert_eq!(format["at_least_one"], true);
        assert_eq!(format["stop_after_first"], Value::Null);
        assert_eq!(format["tags"][0]["begin"], "<｜tool▁calls▁begin｜>");
        assert_eq!(format["tags"][1], Value::Null);
        assert_eq!(
            format["tags"][0]["content"],
            value!({"type": "plus", "content": {"type": "or", "elements": [
                written_call(&forecast()),
                written_call(&artworks()),
            ]}})
        );
        // With the thought closed by the prompt, the engine's start changes nothing: the template
        // renders no thought the model would write first, and the block follows at once.
        let closed = payload(
            &[forecast()],
            forced(false, true, GrammarStart::AfterReasoning),
        );
        assert_eq!(
            payload(&[forecast()], forced(false, true, GrammarStart::FirstToken)),
            closed
        );
        assert_eq!(
            payload(&[forecast()], forced(false, true, GrammarStart::Unknown)),
            closed
        );
        // No call owed (`auto`): free text before the block already admits `</think>`, so only the
        // block opener itself triggers the grammar (keeping `</think>` in `triggers` would force a
        // tool call after every thought).
        for (reasoning_open, one_call, start) in [
            (false, false, GrammarStart::Unknown),
            (true, false, GrammarStart::Unknown),
            (false, true, GrammarStart::AfterReasoning),
            (true, true, GrammarStart::AfterReasoning),
        ] {
            let auto = payload(
                &[forecast()],
                Options {
                    at_least_one: false,
                    reasoning_open,
                    thought_closed: false,
                    one_call,
                    start,
                },
            )
            .expect("a tag");
            let triggered = if reasoning_open && start == GrammarStart::Unknown {
                assert_eq!(auto["format"]["type"], "sequence");
                &auto["format"]["elements"][1]
            } else {
                &auto["format"]
            };
            assert_eq!(triggered["at_least_one"], false);
            assert_eq!(
                triggered["stop_after_first"],
                if one_call { value!(true) } else { Value::Null }
            );
            assert_eq!(triggered["triggers"], value!(["<｜tool▁calls▁begin｜>"]));
            assert_eq!(triggered["tags"].as_array().map(Vec::len), Some(1));
            assert_eq!(triggered["tags"][0]["begin"], "<｜tool▁calls▁begin｜>");
            let expected_call = value!({"type": "or", "elements": [written_call(&forecast())]});
            let expected_content = if one_call {
                expected_call
            } else {
                value!({"type": "plus", "content": expected_call})
            };
            assert_eq!(triggered["tags"][0]["content"], expected_content);
        }
    }

    #[test]
    fn the_prompts_open_thought_leads_the_tag_by_where_the_engine_starts() {
        // Thinking mode: the prompt ends in `<think>`. After the gate of the engine's reasoning
        // parser, which has read the thought and its close, the block comes at once, the same tag
        // as with the thought closed; from the first token, the thought's text, which writes none
        // of the table's terminals nor the separator, ends at `</think>` and the block follows;
        // where the engine does not say, free text that may close the thought comes first.
        let closed = payload(
            &[forecast()],
            forced(false, true, GrammarStart::AfterReasoning),
        )
        .expect("a tag");
        assert_eq!(
            payload(
                &[forecast()],
                forced(true, true, GrammarStart::AfterReasoning)
            ),
            Some(closed.clone())
        );
        let first =
            payload(&[forecast()], forced(true, true, GrammarStart::FirstToken)).expect("a tag");
        assert_eq!(first["format"]["type"], "sequence");
        // The thought's text may not write the table's terminals; the separator alone opens no
        // call (the call's opener before it is a terminal), so it stays writable.
        assert_eq!(
            first["format"]["elements"][0],
            value!({"type": "tag", "begin": "", "content": {"type": "any_text", "excludes": [
                "<think>", "</think>", "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>",
                "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>",
            ]}, "end": "</think>"})
        );
        // The lead writes the close, so the block behind it opens from its opener alone: the way
        // in that writes the close first gives it up there.
        let mut block = closed["format"].clone();
        block["triggers"] = value!(["<｜tool▁calls▁begin｜>"]);
        block["tags"]
            .as_array_mut()
            .expect("the ways in")
            .truncate(1);
        assert_eq!(first["format"]["elements"][1], block);
        let unknown =
            payload(&[forecast()], forced(true, true, GrammarStart::Unknown)).expect("a tag");
        // The call is owed: the text cannot write the close, which follows it once or not at all.
        assert_eq!(
            unknown["format"]["elements"][0],
            value!({"type": "any_text", "excludes": [
                "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>", "<｜tool▁call▁begin｜>",
                "<｜tool▁call▁end｜>", "</think>",
            ]})
        );
        assert_eq!(
            unknown["format"]["elements"][1],
            value!({"type": "optional", "content": {"type": "const_string", "value": "</think>"}})
        );
        // The same block behind the close this lead may write.
        assert_eq!(unknown["format"]["elements"][2], block);
    }

    #[test]
    fn the_recorded_forced_answers_in_the_tags_shape_read_as_the_thought_and_the_call() {
        // The named case and the required case of the live cell, each as the tag writes it: in
        // thinking mode the thought, its close and the block; in chat mode the block alone. One
        // call with the recorded arguments, the thought as reasoning, no content, `stop` with one
        // call counted; the same in a stream of any shape.
        let named = format!(
            "{FORCED_NAMED_THOUGHT}</think>{}",
            written("detailed_weather_forecast", FORCED_NAMED_ARGUMENTS)
        );
        assert_eq!(
            the_same_at_every_cut(THINKING, &named),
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
        let required = written(
            "metropolitan_museum_get_top_artworks",
            FORCED_REQUIRED_ARGUMENTS,
        );
        assert_eq!(
            the_same_at_every_cut(CHAT, &required),
            Said {
                calls: vec![(
                    "metropolitan_museum_get_top_artworks".to_string(),
                    FORCED_REQUIRED_ARGUMENTS.to_string()
                )],
                finish: (FinishReason::Stop, 1),
                content: String::new(),
                reasoning: String::new(),
            }
        );
    }

    #[test]
    fn the_older_paths_forced_answers_read_as_the_thought_and_json_content() {
        // What the gateway's older path had the model write when the table had no tag: the bare
        // arguments object for a named function, or the list of calls for `required`, after the
        // thought in thinking mode. The table reads them as what they are in its syntax, a
        // thought and content, with no call: the tag is what makes a forced call a call here.
        // Pinned whole and at every cut.
        let named = format!("{FORCED_NAMED_THOUGHT}</think>{FORCED_NAMED_ARGUMENTS}");
        assert_eq!(
            the_same_at_every_cut(THINKING, &named),
            Said {
                calls: Vec::new(),
                finish: (FinishReason::Stop, 0),
                content: FORCED_NAMED_ARGUMENTS.to_string(),
                reasoning: FORCED_NAMED_THOUGHT.to_string(),
            }
        );
        assert_eq!(
            the_same_at_every_cut(CHAT, FORCED_REQUIRED_LIST),
            Said {
                calls: Vec::new(),
                finish: (FinishReason::Stop, 0),
                content: FORCED_REQUIRED_LIST.to_string(),
                reasoning: String::new(),
            }
        );
    }

    /// An argument string may spell the table's markers: inside one of the object's strings the
    /// call's end, the calls' end and the next call's opener are that string's text, whole and
    /// cut inside the marker, and the call ends at its own end behind the object's close.
    #[test]
    fn a_marker_inside_an_argument_string_is_that_strings_text() {
        for marker in [
            "<｜tool▁call▁end｜>",
            "<｜tool▁calls▁end｜>",
            "<｜tool▁call▁begin｜>",
        ] {
            let arguments = format!("{{\"note\": \"a {marker} b\"}}");
            let output = format!(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>save_note<｜tool▁sep｜>{arguments}\
                 <｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            );
            let at = output
                .find(&format!("{marker} b"))
                .expect("the marker in the string")
                + 1;
            for pieces in [vec![output.as_str()], vec![&output[..at], &output[at..]]] {
                let events = run(CHAT, &pieces);
                assert_eq!(content(&events), "", "{pieces:?}");
                assert_eq!(
                    calls(&events),
                    [("save_note".to_string(), arguments.clone())],
                    "{pieces:?}"
                );
            }
        }
    }
}
