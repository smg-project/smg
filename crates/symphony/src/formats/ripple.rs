//! Ripple: an optional thought between `<think>` and `</think>` that the model opens itself, each
//! tool call between `<tool_call>` and `</tool_call>` as a JSON object,
//! `{"name": …, "arguments": {…}}`, everything else content. The markers are those of
//! [`qwen3()`](crate::formats::qwen3()) under the JSON syntax; what sets the table apart is how
//! the family reads a marker out of its place: a call's marker inside an open thought ends the
//! thought and opens the call, where Qwen3's template reads it as thought text, and a second
//! `<think>` inside the thought is dropped where it stands.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::format::{CallSyntax, Emits, Format};

/// The Ripple table.
pub fn ripple() -> Format {
    Format::new("ripple")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("call_open", "<tool_call>")
        .terminal("call_close", "</tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("reasoning", "call_open", "calls")
        .transition("content", "call_open", "calls")
        .transition("calls", "call_close", "content")
        .transition("calls", "call_open", "calls")
        .calls(CallSyntax::Json)
        .opens_turn("<|im_start|>assistant")
        .with_layout(super::thought_layout("</think>", "\n\n", "\n"))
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
        testing::bytes,
        Declared,
    };

    fn run_pieces(pieces: &[&str]) -> Vec<Event<'static>> {
        let mut parser = Engine::new(ripple(), Declared::default());
        let mut out = Events::new();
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

    /// The turn as the template writes it and the markers out of their place, whole and at every
    /// cut in two: the thought, the content and the call read apart; a call's marker inside an
    /// open thought ends the thought; a second `<think>` in the thought is dropped and a
    /// `</think>` in the content stays content; a call with no `arguments` member takes an empty
    /// object; a turn with no thought is content.
    #[test]
    fn the_turn_and_its_markers_out_of_place_read_as_the_family_reads_them() {
        const CALL: &str = concat!(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}",
            "\n</tool_call>"
        );
        let paris = Some(r#"{"city": "Paris"}"#);
        // The output, then its thought, its content and the arguments of its one call.
        let rows = [
            (
                format!("<think>\nThe user asks about Paris.\n</think>\nLet me check.\n{CALL}"),
                Some("The user asks about Paris."),
                Some("Let me check."),
                paris,
            ),
            (
                format!("<think>\nI ask the tool.\n{CALL}"),
                Some("I ask the tool."),
                None,
                paris,
            ),
            (
                "<think>\none <think>two\n</think>\nthree </think>four".to_string(),
                Some("one two"),
                Some("three </think>four"),
                None,
            ),
            (
                "<tool_call>\n{\"name\": \"ping\"}\n</tool_call>".to_string(),
                None,
                None,
                Some("{}"),
            ),
            (
                "Paris is sunny.".to_string(),
                None,
                Some("Paris is sunny."),
                None,
            ),
        ];
        let mut wrong = Vec::new();
        for (output, thought, content, arguments) in &rows {
            for cut in 0..output.len() {
                let events = if cut == 0 {
                    run_pieces(&[output])
                } else {
                    run_pieces(&[&output[..cut], &output[cut..]])
                };
                let message = chat::message(0, &events).message;
                let calls = message.tool_calls.unwrap_or_default();
                let read = (
                    message.reasoning_content.as_deref().map(str::trim),
                    message.content.as_deref().map(str::trim),
                    calls
                        .first()
                        .and_then(|call| call.function.arguments.as_deref()),
                );
                if bytes(&events) != *output
                    || read != (*thought, *content, *arguments)
                    || calls.len() != usize::from(arguments.is_some())
                {
                    wrong.push(format!(
                        "{output:?} cut at {cut}: {read:?}, {} calls",
                        calls.len()
                    ));
                    break;
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    #[test]
    fn the_layout_is_the_one_qwen3_gives_the_checkpoint() {
        // The table moves how a marker out of its place reads, not how the structural tags write
        // a turn: a forced call after the thought, and a prompt that closed it, are read with the
        // layout `qwen3` gives the checkpoint under the JSON syntax.
        assert_eq!(
            ripple().layout(),
            crate::formats::qwen3(CallSyntax::Json).layout()
        );
    }
}
