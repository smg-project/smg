//! Ergo: a turn is a label, `<ctrl0>`, the text and `<ctrl100>`. An assistant turn writes its
//! thought between `<ctrl1>` and `<ctrl2>` (always, empty where it has none), then the content,
//! then each tool call as one JSON object with the members `name` and `arguments` between
//! `<ctrl3>` and `<ctrl4>`, call after call with nothing between. The generation prompt ends
//! with the open thought, and with its closer where thinking is off, so an output begins inside
//! the thought or with the content. The format carries no call id.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Emits, Format},
    shape::{CallLayout, Layout, Segment, Slot, Written},
};

/// The Ergo table.
pub fn ergo() -> Format {
    Format::new("ergo")
        .terminal("think_open", "<ctrl1>")
        .terminal("think_close", "<ctrl2>")
        .terminal("call_open", "<ctrl3>")
        .terminal("call_close", "<ctrl4>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "calls")
        .transition("calls", "call_close", "content")
        .transition("calls", "call_open", "calls")
        .calls(CallSyntax::Json)
        .opens_turn("Assistant<ctrl0>")
        .with_layout(layout())
}

/// What the template writes: nothing after the thought's closer, nothing between two calls, and
/// a call's object compact, `{"name":"NAME","arguments":` before the arguments and `}` after.
fn layout() -> Layout {
    let piece = |text: &str| Segment::Lit(text.into());
    Layout {
        call: CallLayout {
            header: Written(
                [
                    piece("{\"name\":\""),
                    Segment::Slot(Slot::Name),
                    piece("\",\"arguments\":"),
                ]
                .into(),
            ),
            trailer: "}".into(),
            ..CallLayout::default()
        },
        ..super::thought_layout("<ctrl2>", "", "")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::{Event, Events},
        input::{EngineFinish, Input},
        parser::Parser,
        shape::LayoutError,
        testing::{bytes, weather_tools},
        Declared,
    };

    /// The events of an output handed over in `pieces` behind `prompt` (none where it is empty).
    fn run_pieces(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        let mut parser = Engine::new(ergo(), Declared::default());
        let mut out = Events::new();
        if !prompt.is_empty() {
            parser
                .feed(
                    Input::Prompt {
                        token_ids: &[],
                        text: prompt,
                    },
                    &mut out,
                )
                .expect("prompt");
        }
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

    /// The turn as the template writes it behind the prompt that opens the thought, whole and at
    /// every cut in two: the thought, the content on either side of a call, each call with its
    /// name and its arguments, and an empty object for a call that writes no arguments. With no
    /// prompt and no opener the thought's closer is text.
    #[test]
    fn a_turn_reads_behind_the_prompt_that_opens_the_thought() {
        const OPEN: &str = "User<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1>";
        const CLOSED: &str = "User<ctrl0>Hi<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>";
        const PARIS: &str =
            r#"<ctrl3>{"name": "get_weather", "arguments": {"city": "Paris"}}<ctrl4>"#;
        const ROME: &str =
            r#"<ctrl3>{"name": "get_weather", "arguments": {"city": "Rome"}}<ctrl4>"#;
        const BARE: &str = r#"<ctrl3>{"name": "get_time"}<ctrl4>"#;
        // The call as the template writes it: the object compact, no blank in it.
        const COMPACT: &str =
            r#"<ctrl3>{"name":"get_weather","arguments":{"city":"Paris"}}<ctrl4>"#;
        let paris = ("get_weather", r#"{"city": "Paris"}"#);
        let rome = ("get_weather", r#"{"city": "Rome"}"#);
        let compact = ("get_weather", r#"{"city":"Paris"}"#);
        // The prompt and the output, then its thought, its content and its calls.
        let rows = [
            (
                OPEN,
                "I think.<ctrl2>The answer.".to_owned(),
                "I think.",
                "The answer.",
                vec![],
            ),
            (OPEN, format!("t<ctrl2>{PARIS}"), "t", "", vec![paris]),
            (OPEN, format!("t<ctrl2>{COMPACT}"), "t", "", vec![compact]),
            (
                OPEN,
                format!("t<ctrl2>{PARIS}{ROME}"),
                "t",
                "",
                vec![paris, rome],
            ),
            (
                OPEN,
                format!("t<ctrl2>{BARE}"),
                "t",
                "",
                vec![("get_time", "{}")],
            ),
            (CLOSED, "The answer.".to_owned(), "", "The answer.", vec![]),
            (
                OPEN,
                "<ctrl2>The answer.".to_owned(),
                "",
                "The answer.",
                vec![],
            ),
            (
                OPEN,
                format!("t<ctrl2>{PARIS}After."),
                "t",
                "After.",
                vec![paris],
            ),
            (
                OPEN,
                format!("t<ctrl2>Before.{PARIS}"),
                "t",
                "Before.",
                vec![paris],
            ),
            (
                "",
                "t<ctrl2>The answer.".to_owned(),
                "",
                "t<ctrl2>The answer.",
                vec![],
            ),
        ];
        let mut wrong = Vec::new();
        for (prompt, output, thought, content, calls) in &rows {
            for cut in 0..output.len() {
                let events = if cut == 0 {
                    run_pieces(prompt, &[output])
                } else {
                    run_pieces(prompt, &[&output[..cut], &output[cut..]])
                };
                let message = chat::message(0, &events).message;
                let said = message.tool_calls.unwrap_or_default();
                let read: Vec<(&str, &str)> = said
                    .iter()
                    .map(|call| {
                        (
                            call.function.name.as_str(),
                            call.function.arguments.as_deref().unwrap_or_default(),
                        )
                    })
                    .collect();
                if bytes(&events) != *output
                    || message.reasoning_content.as_deref().unwrap_or_default() != *thought
                    || message.content.as_deref().unwrap_or_default() != *content
                    || read != *calls
                {
                    wrong.push(format!(
                        "{output:?} cut at {cut}: {:?}, {:?}, {read:?}",
                        message.reasoning_content, message.content
                    ));
                    break;
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// The tag of a forced call writes the template's text inside the markers: the object compact
    /// and with no newline (the compact row of the case above), as the table's layout gives the
    /// call's header and trailer. The layout fits the table; one whose header does not hold the
    /// name, or that names a close, does not; and one that does not fit shapes nothing, the tag
    /// then being the family's.
    #[test]
    fn a_forced_calls_tag_is_the_templates() {
        let grammar = ergo()
            .grammar(&weather_tools(), true, false)
            .expect("a grammar");
        let payload = grammar.payload().to_string();
        for text in [
            r#""begin":"<ctrl3>{\"name\":\"get_weather\",\"arguments\":""#,
            r#""end":"}<ctrl4>""#,
        ] {
            assert!(payload.contains(text), "{text} is not in {payload}");
        }
        assert_eq!(layout().check(&ergo()), Ok(()));
        let mut unnamed = layout();
        unnamed.call.header = Written::literal("{\"name\":");
        assert_eq!(unnamed.check(&ergo()), Err(LayoutError::Places("header")));
        let mut closed = layout();
        closed.call.close = Some("<ctrl2>".into());
        assert_eq!(
            closed.check(&ergo()),
            Err(LayoutError::Close("call's close"))
        );
        let mut valued = layout();
        valued.call.header = Written(
            [
                Segment::Lit("{\"name\":\"".into()),
                Segment::Slot(Slot::Name),
                Segment::Slot(Slot::Value),
            ]
            .into(),
        );
        assert_eq!(valued.check(&ergo()), Err(LayoutError::Places("header")));
        let unshaped = ergo()
            .with_layout(valued)
            .grammar(&weather_tools(), true, false)
            .expect("a grammar")
            .payload()
            .to_string();
        let family = r#""begin":"<ctrl3>\n{\"name\": \"get_weather\", \"arguments\": ""#;
        assert!(unshaped.contains(family), "{family} is not in {unshaped}");
    }
}
