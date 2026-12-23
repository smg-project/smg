//! Beam: the messages of the Harmony response format; a call is a message to the tool by its bare
//! name, ` to=NAME`, on the `analysis` channel under `<|constrain|>xml`.

use crate::{
    format::{CallSyntax, Emits, Format},
    shape::{
        self, Arguments, Atom, CallLayout, CallShape, Class, Dialect, End, Layout, Message,
        NameSource, Pattern, Segment, Slot, Spellings, ValueParser, Written,
    },
};

/// The most bytes a call's header holds undecided, the matcher's own default.
const HOLD_CAP_BYTES: u32 = 8192;

pub fn beam() -> Format {
    Format::new("beam")
        .terminal("analysis", "<|channel|>analysis<|message|>")
        .terminal("final", "<|channel|>final<|message|>")
        .terminal("end", "<|end|>")
        .terminal("start", "<|start|>")
        .terminal("call_open", " to=")
        .terminal("call_close", "<|call|>")
        .state("message", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .transition("message", "analysis", "reasoning")
        .transition("message", "final", "content")
        .transition("reasoning", "end", "message")
        .transition("reasoning", "call_close", "message")
        .transition("content", "end", "message")
        .transition("message", "call_open", "call")
        .transition("call", "call_close", "message")
        .transition("call", "end", "message")
        .transition("call", "start", "message")
        .calls(CallSyntax::Shaped(shape::intern(call_shape())))
        .framing("message")
        .closes_at_stop("call")
        .turn_anchor("<|start|>assistant")
        .stop_tokens(["<|return|>", "<|call|>"])
        .with_layout(layout())
        .close_ends_every_message()
}

/// The thought's close, `<|end|>`, ends every message of the conversation, so every generation
/// prompt ends with it and the turn's opener.
fn layout() -> Layout {
    let written = |segments: &[Segment]| Written(segments.into());
    let piece = |text: &str| Segment::Lit(text.into());
    Layout {
        call: CallLayout {
            lead: Written::default(),
            header: written(&[
                Segment::Slot(Slot::Name),
                piece("<|channel|>analysis <|constrain|>xml<|message|>"),
            ]),
            before: "".into(),
            parameter: written(&[
                piece("<rfl:parameter name=\""),
                Segment::Slot(Slot::Key),
                piece("\">\n"),
                Segment::Slot(Slot::Value),
                piece("\n</rfl:parameter>"),
            ]),
            between: "\n".into(),
            after: "".into(),
            trailer: "".into(),
            close: None,
        },
        between_calls: Some("<|end|><|start|>assistant".into()),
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

/// The table names no reader, so values read as the tagged tables read theirs
/// ([`Inferred`](crate::shape::Inferred)), not by the parser below: a value read as text keeps the
/// rest of its whitespace.
fn call_shape() -> CallShape {
    let name = Class::new([' ', '\t', '\n', '\x0C', '\r', '<'].map(|c| (c, c)), true);
    let not_gt = || none_of(">");
    CallShape {
        header: Pattern(
            [
                run(name, 1, true, Some(Slot::Name)),
                run(Class::any(), 0, false, None),
                Atom::Lit("<|message|>".into()),
            ]
            .into(),
        ),
        name: NameSource::Header,
        arguments: Arguments::Params {
            tag: Pattern(
                [
                    Atom::Lit("<rfl:parameter".into()),
                    Atom::Boundary,
                    run(not_gt(), 0, false, None),
                    Atom::Boundary,
                    Atom::Lit("name=\"".into()),
                    run(none_of("\""), 1, true, Some(Slot::Key)),
                    Atom::Lit("\"".into()),
                    run(not_gt(), 0, false, None),
                    Atom::Lit(">".into()),
                    Atom::Run {
                        class: Class::new([('\n', '\n')], false),
                        min: 0,
                        max: Some(1),
                        greedy: true,
                        capture: None,
                    },
                    run(Class::any(), 0, false, Some(Slot::Value)),
                ]
                .into(),
            ),
            ends: [
                End {
                    consume: Pattern([Atom::Lit("\n</rfl:parameter>".into())].into()),
                    ahead: Pattern::default(),
                },
                End {
                    consume: Pattern([Atom::Lit("</rfl:parameter>".into())].into()),
                    ahead: Pattern::default(),
                },
            ]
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

/// The characters `\b` reads as a word's in the parameter tags: the ASCII word characters.
fn word() -> Class {
    Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{adapt, engine::Engine, testing::drive, Declared};

    #[test]
    fn a_turn_reads_as_the_template_writes_it() {
        let call = |name: &str, key: &str, value: &str| {
            format!(
                "<|start|>assistant to={name}<|channel|>analysis <|constrain|>xml<|message|>\
                 <rfl:parameter name=\"{key}\">\n{value}\n</rfl:parameter>"
            )
        };
        let turns = [
            (
                format!(
                    "<|channel|>analysis<|message|>Need the weather.<|end|>{}",
                    call("get_weather", "city", "Paris")
                ),
                Some("Need the weather."),
                None,
                vec![("get_weather", r#"{"city": "Paris"}"#)],
            ),
            (
                format!(
                    "<|channel|>analysis<|message|><|end|>{}<|end|>{}",
                    call("get_weather", "city", "Paris"),
                    call("get_stock_price", "ticker", "AAPL")
                ),
                None,
                None,
                vec![
                    ("get_weather", r#"{"city": "Paris"}"#),
                    ("get_stock_price", r#"{"ticker": "AAPL"}"#),
                ],
            ),
            (
                format!(
                    "<|channel|>analysis<|message|><|end|>{}\n<rfl:parameter name=\"days\">\n3\n\
                     </rfl:parameter>",
                    call("get_weather", "city", "Paris")
                ),
                None,
                None,
                vec![("get_weather", r#"{"city": "Paris", "days": 3}"#)],
            ),
            (
                format!(
                    "<|channel|>analysis<|message|><|end|>{}",
                    call("write_file", "content", "  eggs and milk \t")
                ),
                None,
                None,
                vec![("write_file", r#"{"content": "  eggs and milk \t"}"#)],
            ),
            (
                "<|channel|>analysis<|message|>Think.<|end|><|start|>assistant<|channel|>final\
                 <|message|>Hello!"
                    .to_string(),
                Some("Think."),
                Some("Hello!"),
                vec![],
            ),
        ];
        for (output, reasoning, content, calls) in turns {
            let mut engine = Engine::new(beam(), Declared::default());
            let events = drive(
                &mut engine,
                "<|start|>user<|message|>Hi<|end|><|start|>assistant",
                &[output.as_str()],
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

    #[test]
    fn a_call_header_with_no_name_reads_no_call() {
        let output =
            "<|channel|>analysis<|message|><|end|><|start|>assistant to=<|channel|>analysis \
                      <|constrain|>xml<|message|><rfl:parameter name=\"city\">\nParis\n\
                      </rfl:parameter>";
        let mut engine = Engine::new(beam(), Declared::default());
        let events = drive(
            &mut engine,
            "<|start|>user<|message|>Hi<|end|><|start|>assistant",
            &[output],
        );
        let message = adapt::chat::message(0, &events).message;

        assert_eq!(message.tool_calls.unwrap_or_default().len(), 0, "{output}");
    }

    #[test]
    fn the_table_validates_and_its_layout_fits() {
        let format = beam();
        format.validate().expect("a sound table");
        assert_eq!(layout().check(&format), Ok(()));
        assert_eq!(format.layout(), Some(&layout()));
    }

    #[test]
    fn past_the_end_emits_framing_text_after_nonterminal_return() {
        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        for pieces in [
            vec!["<|channel|>final<|message|>OK<|end|><|return|>tail"],
            vec!["<|channel|>final<|message|>OK<|end|><|ret", "urn|>tail"],
            vec![
                "<|channel|>analysis<|message|>Plan<|end|><|start|>assistant",
                "<|channel|>final<|message|>OK<|end|><|ret",
                "urn|>tail",
            ],
        ] {
            let mut engine = Engine::new(beam(), Declared::default()).past_the_end();
            let events = drive(&mut engine, prompt, &pieces);
            let message = adapt::chat::message(0, &events).message;
            assert_eq!(
                message.content.as_deref(),
                Some("OKtail"),
                "same/split return: {pieces:?}"
            );
        }

        let mut engine = Engine::new(beam(), Declared::default()).past_the_end();
        let events = drive(
            &mut engine,
            prompt,
            &["<|channel|>final<|message|>OK<|ret", "urn|><|end|>tail"],
        );
        let message = adapt::chat::message(0, &events).message;
        assert_eq!(message.content.as_deref(), Some("OK<|return|>tail"));
    }

    #[test]
    fn past_the_end_tokenized_stops_ignore_ordinary_return_text() {
        use crate::{
            event::Events,
            input::{EngineFinish, Input, TokenSpan},
            parser::Parser,
        };

        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let mut engine = Engine::new(beam(), Declared::default())
            .past_the_end()
            .with_explicit_stop_ranges();
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");

        let feed_tokens =
            |engine: &mut Engine, tokens: &[(u32, &str)], out: &mut Events<'static>| {
                let mut text = String::new();
                let mut spans = Vec::with_capacity(tokens.len());
                let mut ids = Vec::with_capacity(tokens.len());
                for &(id, piece) in tokens {
                    let start = text.len();
                    text.push_str(piece);
                    let end = text.len();
                    if id == 105 || id == 106 {
                        engine.note_stop_range(start..end);
                    }
                    spans.push(TokenSpan {
                        token_id: id,
                        start,
                        end,
                        continued: false,
                    });
                    ids.push(id);
                }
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

        feed_tokens(
            &mut engine,
            &[
                (103, "<|channel|>"),
                (200, "analysis"),
                (102, "<|message|>"),
                (201, "<|ret"),
                (202, "urn|>"),
                (101, "<|end|>"),
                (100, "<|start|>"),
                (203, "assistant"),
                (103, "<|channel|>"),
                (204, "final"),
                (102, "<|message|>"),
                (205, "OK"),
                (101, "<|end|>"),
                (105, "<|return|>"),
                (206, "tail"),
            ],
            &mut out,
        );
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
        let message = adapt::chat::message(0, &events).message;
        assert_eq!(message.reasoning_content.as_deref(), Some("<|return|>"));
        assert_eq!(message.content.as_deref(), Some("OKtail"));
    }

    #[test]
    fn past_the_end_malformed_stop_span_falls_back_without_panicking() {
        use crate::{
            event::Events,
            input::{EngineFinish, Input, TokenSpan},
            parser::Parser,
        };

        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let mut engine = Engine::new(beam(), Declared::default())
            .past_the_end()
            .with_explicit_stop_ranges();
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");
        engine.note_stop_range(0..1);
        let bad = [TokenSpan {
            token_id: 1,
            start: 0,
            end: 1,
            continued: false,
        }];
        engine
            .feed(
                Input::Delta {
                    token_ids: &[1],
                    text: "é",
                    spans: &bad,
                },
                &mut out,
            )
            .expect("malformed span falls back to uncounted");
        engine
            .feed(
                Input::End {
                    finish: EngineFinish::Length,
                },
                &mut out,
            )
            .expect("end");
        let events = out.into_owned().drain();
        assert_eq!(adapt::chat::message(0, &events).message.content, None);
    }

    #[test]
    fn past_the_end_explicit_stop_range_handles_adjacent_and_fragmented_stops() {
        use crate::{
            event::Events,
            input::{EngineFinish, Input, TokenSpan},
            parser::Parser,
        };

        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let prefix = "<|channel|>final<|message|>OK<|end|>";
        let r1 = prefix.len()..prefix.len() + 10;
        let r2 = r1.end..r1.end + 10;
        let mut engine = Engine::new(beam(), Declared::default())
            .past_the_end()
            .with_explicit_stop_ranges();
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");
        let feed_raw = |engine: &mut Engine,
                        out: &mut Events<'static>,
                        ids: &[u32],
                        text: &str,
                        spans: &[TokenSpan]| {
            let mut local = Events::new();
            engine
                .feed(
                    Input::Delta {
                        token_ids: ids,
                        text,
                        spans,
                    },
                    &mut local,
                )
                .expect("delta");
            for event in local.consume() {
                out.push(event.into_owned());
            }
        };
        feed_raw(
            &mut engine,
            &mut out,
            &[1],
            prefix,
            &[TokenSpan {
                token_id: 1,
                start: 0,
                end: prefix.len(),
                continued: false,
            }],
        );
        engine.note_stop_range(r1);
        engine.note_stop_range(r2);
        feed_raw(
            &mut engine,
            &mut out,
            &[105],
            "",
            &[TokenSpan {
                token_id: 105,
                start: 0,
                end: 0,
                continued: false,
            }],
        );
        feed_raw(
            &mut engine,
            &mut out,
            &[206],
            "<|return|><|return|>tail",
            &[
                TokenSpan {
                    token_id: 105,
                    start: 0,
                    end: 20,
                    continued: true,
                },
                TokenSpan {
                    token_id: 206,
                    start: 20,
                    end: 24,
                    continued: false,
                },
            ],
        );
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
        let message = adapt::chat::message(0, &events).message;
        assert_eq!(message.content.as_deref(), Some("OK<|return|>tail"));
    }

    #[test]
    fn past_the_end_preserves_consumed_stop_when_falling_back_to_uncounted() {
        use crate::{
            event::Events,
            input::{EngineFinish, Input, TokenSpan},
            parser::Parser,
        };

        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        for bad_tail in [
            vec![],
            vec![TokenSpan {
                token_id: 206,
                start: 0,
                end: 1,
                continued: false,
            }],
        ] {
            let mut engine = Engine::new(beam(), Declared::default())
                .past_the_end()
                .with_explicit_stop_ranges();
            let mut out = Events::new();
            engine
                .feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: prompt,
                    },
                    &mut out,
                )
                .expect("prompt");
            let first = "<|channel|>final<|message|>OK<|end|>";
            let stop = "<|return|>";
            let first_text = format!("{first}{stop}");
            engine.note_stop_range(first.len()..first_text.len());
            let spans = [
                TokenSpan {
                    token_id: 1,
                    start: 0,
                    end: first.len(),
                    continued: false,
                },
                TokenSpan {
                    token_id: 105,
                    start: first.len(),
                    end: first_text.len(),
                    continued: false,
                },
            ];
            let mut local = Events::new();
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[1, 105],
                        text: &first_text,
                        spans: &spans,
                    },
                    &mut local,
                )
                .expect("first delta");
            for event in local.consume() {
                out.push(event.into_owned());
            }
            let mut local = Events::new();
            engine
                .feed(
                    Input::Delta {
                        token_ids: &[206],
                        text: "tail",
                        spans: &bad_tail,
                    },
                    &mut local,
                )
                .expect("uncounted fallback delta");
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
            let message = adapt::chat::message(0, &events).message;
            assert_eq!(
                message.content.as_deref(),
                Some("OKtail"),
                "bad_tail={bad_tail:?}"
            );
        }
    }

    #[test]
    fn past_the_end_empty_explicit_stops_keeps_valid_spans_out_of_text_mode() {
        use crate::{
            event::Events,
            input::{EngineFinish, Input, TokenSpan},
            parser::Parser,
        };

        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        let mut engine = Engine::new(beam(), Declared::default())
            .past_the_end()
            .with_explicit_stop_ranges();
        let mut out = Events::new();
        engine
            .feed(
                Input::Prompt {
                    token_ids: &[],
                    text: prompt,
                },
                &mut out,
            )
            .expect("prompt");
        let text = "<|channel|>analysis<|message|><|return|><|end|><|start|>assistant<|channel|>final<|message|>OK<|end|>";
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
            .expect("delta");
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
        let message = adapt::chat::message(0, &events).message;
        assert_eq!(message.reasoning_content.as_deref(), Some("<|return|>"));
        assert_eq!(message.content.as_deref(), Some("OK"));
    }

    #[test]
    fn past_the_end_rejecting_malformed_range_retains_later_valid_stop_across_splits() {
        use crate::{
            event::Events,
            input::{EngineFinish, Input, TokenSpan},
            parser::Parser,
        };

        let prompt = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
        for (with_second, pieces, expected) in [
            (true, vec!["xé<|return|>tail"], Some("tail")),
            (true, vec!["x", "é<|return|>tail"], Some("tail")),
            (true, vec!["x", "é", "<|return|>", "tail"], Some("tail")),
            (false, vec!["x", "é<|return|>tail"], None),
        ] {
            let mut engine = Engine::new(beam(), Declared::default())
                .past_the_end()
                .with_explicit_stop_ranges();
            let mut out = Events::new();
            engine
                .feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: prompt,
                    },
                    &mut out,
                )
                .expect("prompt");
            engine.note_stop_range(0..2);
            if with_second {
                engine.note_stop_range(3..13);
            }
            for (idx, piece) in pieces.iter().enumerate() {
                let id = (idx + 1) as u32;
                let ids = [id];
                let spans = [TokenSpan {
                    token_id: id,
                    start: 0,
                    end: piece.len(),
                    continued: false,
                }];
                let mut local = Events::new();
                engine
                    .feed(
                        Input::Delta {
                            token_ids: &ids,
                            text: piece,
                            spans: &spans,
                        },
                        &mut local,
                    )
                    .expect("delta");
                for event in local.consume() {
                    out.push(event.into_owned());
                }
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
            let message = adapt::chat::message(0, &events).message;
            assert_eq!(
                message.content.as_deref(),
                expected,
                "with_second={with_second} pieces={pieces:?}"
            );
        }
    }
}
