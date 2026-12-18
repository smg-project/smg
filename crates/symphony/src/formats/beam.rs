//! Beam: the messages of the Harmony response format, each a header closed by `<|message|>`, a
//! body, and `<|end|>` (another message follows), `<|call|>` (a call, the turn stops) or
//! `<|return|>` (the answer, the turn stops). The thought is the `analysis` message and the answer
//! the `final` message, as under `gpt_oss`; a call is a message to the tool by its bare name,
//! ` to=NAME` before the channel, on the `analysis` channel under `<|constrain|>xml`, its body one
//! `<rfl:parameter name="…">` element per argument, the value on a line of its own. Parallel
//! calls are consecutive messages. As the checkpoint's template renders it:
//!
//! ```text
//! <|channel|>analysis<|message|>The user asks about Paris.<|end|><|start|>assistant to=get_weather<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="city">
//! Paris
//! </rfl:parameter><|call|>
//! ```
//!
//! Everything between two messages is framing. Notes on this table: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Emits, Format},
    shape::{
        self, Arguments, Atom, CallLayout, CallShape, Class, Dialect, End, Layout, Message,
        NameSource, Pattern, Segment, Slot, Spellings, ValueParser, Written,
    },
};

/// The most bytes a call's header holds undecided, the matcher's own default.
const HOLD_CAP_BYTES: u32 = 8192;

/// The Beam table.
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

/// How the chat template writes a turn: a call's message as `<|start|>assistant to=NAME`, the
/// analysis channel under the xml constraint and `<|message|>`, each parameter's element with its
/// value on a line of its own, a newline between two elements; `<|end|>` and the next message's
/// `<|start|>assistant` between two calls, the turn's stop (`<|call|>`) after the last; the
/// thought closed by `<|end|>` and followed by the next message's opener. That close ends every
/// message of the conversation, so every generation prompt ends with it and the turn's opener.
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

/// A call's header after ` to=`: the tool's name up to a space or the next marker, whatever else
/// the header holds (the channel, `<|constrain|>xml`), and `<|message|>`; the parameters as
/// `<rfl:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>\n?(?P<value>.*?)` finds them, each value
/// up to `\n</rfl:parameter>` or `</rfl:parameter>`, so the newline the template writes on either
/// side of a value is not the value's. The table names no reader: values read as the tagged tables
/// read theirs ([`Inferred`](crate::shape::Inferred)), not by the parser below, so a value read as
/// text keeps the rest of its whitespace.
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

    /// A turn reads as the template writes it: the thought, then the calls, each a message to
    /// the tool by its bare name with one element a parameter, the values typed where they are
    /// JSON and a text value's blanks at both ends kept; or the answer.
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

    /// A call header that names no tool reads no call: a tool name is one character or more.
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
}
