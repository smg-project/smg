//! ZAYA1: the turn of Qwen 3.5 between call markers of its own. The thought stands between
//! `<think>` and `</think>`, and each tool call is written in the tags `<function=NAME>` and
//! `<parameter=KEY>`, each value on a line of its own, as
//! [`qwen3()`](crate::formats::qwen3()) reads them under the tagged syntax; where Qwen writes
//! `<tool_call>` and `</tool_call>` around a call, the family writes `<zyphra_tool_call>` and
//! `</zyphra_tool_call>`, and Qwen's own markers are text to it.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Format},
    tagged::{Placement, Spelling},
};

/// The ZAYA1 table.
pub fn zaya() -> Format {
    super::qwen3::under_call_markers(
        "zaya",
        "<zyphra_tool_call>",
        "</zyphra_tool_call>",
        CallSyntax::Tagged(Spelling::Json, Placement::OwnLine),
    )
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
        let mut parser = Engine::new(zaya(), Declared::default());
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

    /// The turn as the template writes it, whole and at every cut in two: the thought, then the
    /// call between the family's own markers, with its name and its arguments; the same call
    /// between Qwen's markers is no call to this table.
    #[test]
    fn a_call_stands_between_the_familys_own_markers() {
        const BODY: &str =
            "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n";
        // The output, then its thought and the number of its calls.
        let rows = [
            (
                format!(
                    "<think>\nThe user asks about Paris.\n</think>\n\n\
                     <zyphra_tool_call>{BODY}</zyphra_tool_call>\n"
                ),
                Some("The user asks about Paris."),
                1,
            ),
            (format!("<tool_call>{BODY}</tool_call>\n"), None, 0),
        ];
        let mut wrong = Vec::new();
        for (output, thought, count) in &rows {
            for cut in 0..output.len() {
                let events = if cut == 0 {
                    run_pieces(&[output])
                } else {
                    run_pieces(&[&output[..cut], &output[cut..]])
                };
                let message = chat::message(0, &events).message;
                let calls = message.tool_calls.unwrap_or_default();
                let read: Vec<(&str, Option<&str>)> = calls
                    .iter()
                    .map(|call| {
                        (
                            call.function.name.as_str(),
                            call.function.arguments.as_deref(),
                        )
                    })
                    .collect();
                let expected = [("get_weather", Some(r#"{"city": "Paris"}"#))];
                if bytes(&events) != *output
                    || message.reasoning_content.as_deref().map(str::trim) != *thought
                    || read != expected[..*count]
                {
                    wrong.push(format!(
                        "{output:?} cut at {cut}: {:?}, {read:?}",
                        message.reasoning_content
                    ));
                    break;
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }
}
