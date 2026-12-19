//! Step-5: reasoning between `<think>` and `</think>` (opened by the prompt), each tool call
//! between `<tool_call>` and `</tool_call>` using Qwen 3.5's tagged `<function=NAME>` /
//! `<parameter=KEY>` syntax with each value on its own line, everything else content.
//!
//! What sets the table apart from [`qwen3()`](crate::formats::qwen3()) under the tagged syntax:
//!
//! - The template writes nothing (`""`) after `</think>` before the content or the first call, so
//!   forced tool-call and JSON-answer structural tags do not inject `\n\n` after `</think>`.
//! - A `<tool_call>` inside a thought the model did not close ends the thought and opens the call
//!   (matching SGLang's `Step5Detector`), rather than keeping the call inside reasoning text.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::{Placement, Spelling},
};

/// The Step-5 table.
pub fn step5() -> Format {
    Format::new("step5")
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("call_open", "<tool_call>")
        .terminal("call_close", "</tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("reasoning", "call_open", "calls")
        .transition("content", "call_open", "calls")
        .transition("calls", "call_close", "content")
        .transition("calls", "call_open", "calls")
        .calls(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
        .opens_turn("<|im_start|>assistant")
        .with_layout(super::thought_layout("</think>", "", "\n"))
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::Event,
        grammar::{GrammarStart, Options},
        testing::{bytes, drive, the_same_at_every_cut},
        Declared,
    };

    fn tools() -> Vec<Tool> {
        vec![
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "get_weather".to_string(),
                    description: None,
                    parameters: Some(value!({
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                        },
                        "required": ["city"],
                    })),
                    strict: None,
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
            Tool {
                tool_type: "function".to_string(),
                function: Function {
                    name: "ping".to_string(),
                    description: None,
                    parameters: Some(value!({"type": "object"})),
                    strict: None,
                    extra: Default::default(),
                },
                extra: Default::default(),
            },
        ]
    }

    fn run_pieces(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        let tools = tools();
        drive(
            &mut Engine::new(step5(), Declared::of(&tools)),
            prompt,
            pieces,
        )
    }

    /// Prompt-opened and standalone turns, whole and at every single-byte cut:
    /// thought + content + call, a call inside an unclosed thought, a `</think>`
    /// in content staying content, a parameterless call, and a plain answer.
    #[test]
    fn the_turn_and_unclosed_thought_call_read_as_step5_writes_them() {
        const PROMPT_OPENED: &str = "<|im_start|>assistant\n<think>\n";
        const CALL: &str = concat!(
            "<tool_call>\n<function=get_weather>\n",
            "<parameter=city>\nParis\n</parameter>\n",
            "<parameter=days>\n3\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        const PING: &str = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
        let paris = Some(r#"{"city": "Paris", "days": 3}"#);

        let rows = [
            (
                PROMPT_OPENED,
                format!("The user asks about Paris.\n</think>Let me check.\n{CALL}"),
                Some("The user asks about Paris."),
                Some("Let me check."),
                paris,
            ),
            (
                PROMPT_OPENED,
                format!("Need weather first.\n{CALL}"),
                Some("Need weather first."),
                None,
                paris,
            ),
            (
                PROMPT_OPENED,
                "Reasoning.\n</think>three </think>four".to_string(),
                Some("Reasoning."),
                Some("three </think>four"),
                None,
            ),
            (
                PROMPT_OPENED,
                format!("</think>{PING}"),
                None,
                None,
                Some("{}"),
            ),
            (
                PROMPT_OPENED,
                "</think>Paris is sunny.".to_string(),
                None,
                Some("Paris is sunny."),
                None,
            ),
            (
                "",
                format!("<think>\nI ask the tool.\n{CALL}"),
                Some("I ask the tool."),
                None,
                paris,
            ),
            (
                "",
                "Paris is sunny.".to_string(),
                None,
                Some("Paris is sunny."),
                None,
            ),
        ];

        let tools = tools();
        for (prompt, output, thought, content, arguments) in &rows {
            let events = run_pieces(prompt, &[output]);
            assert_eq!(bytes(&events), *output, "every byte conserved: {output:?}");
            let message = chat::message(0, &events).message;
            let calls = message.tool_calls.unwrap_or_default();
            let read = (
                message.reasoning_content.as_deref().map(str::trim),
                message.content.as_deref().map(str::trim),
                calls
                    .first()
                    .and_then(|call| call.function.arguments.as_deref()),
            );
            assert_eq!(
                read,
                (*thought, *content, *arguments),
                "prompt={prompt:?} output={output:?}"
            );
            assert_eq!(
                calls.len(),
                usize::from(arguments.is_some()),
                "prompt={prompt:?} output={output:?}"
            );
            the_same_at_every_cut(
                |pieces| {
                    drive(
                        &mut Engine::new(step5(), Declared::of(&tools)),
                        prompt,
                        pieces,
                    )
                },
                output,
            );
        }
    }

    #[test]
    fn layout_and_forced_grammar_carry_empty_text_after_think_close() {
        let qwen3_empty_after =
            crate::formats::qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine))
                .with_thought_after("");
        assert_eq!(step5().layout(), qwen3_empty_after.layout());

        let tools = tools();
        let format = step5();
        for start in [GrammarStart::AfterReasoning, GrammarStart::FirstToken] {
            let tag = format
                .grammar_for(
                    &tools,
                    Options {
                        at_least_one: true,
                        reasoning_open: true,
                        thought_closed: false,
                        one_call: false,
                        start,
                    },
                )
                .expect("step5 produces a structural tag")
                .payload();
            let serialized = serde_json::to_string(&tag).unwrap();
            assert!(
                !serialized.contains(r#""value":"\n\n""#),
                "step5 must not inject \\n\\n after </think> under {start:?}: {serialized}"
            );
        }
    }
}
