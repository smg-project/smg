//! LFM2.5: reasoning between `<think>` and `</think>`, the turn's calls between
//! `<|tool_call_start|>` and `<|tool_call_end|>` as a Python list, everything else content.

use crate::{
    format::{CallSyntax, Emits, Format},
    pythonic::Dialect,
};

pub fn lfm2_5() -> Format {
    table("lfm2.5", Dialect::LFM2_5)
}

/// [`lfm2_5`] for a template that writes a string argument between double quotes as it is, with no
/// escape: its calls in `Values::QuotedStrings` with the double quote.
pub fn lfm2_5_quoted() -> Format {
    table("lfm2.5_quoted", Dialect::LFM2_5_QUOTED)
}

/// [`lfm2_5`] for a template that writes a string argument between single quotes as it is, with no
/// escape: its calls in `Values::QuotedStrings` with the single quote.
pub fn lfm2_5_single_quoted() -> Format {
    table("lfm2.5_single_quoted", Dialect::LFM2_5_SINGLE_QUOTED)
}

fn table(name: &str, dialect: Dialect) -> Format {
    Format::new(name)
        .terminal("think_open", "<think>")
        .terminal("think_close", "</think>")
        .terminal("calls_open", "<|tool_call_start|>")
        .terminal("calls_close", "<|tool_call_end|>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "calls_open", "calls")
        .transition("calls", "calls_close", "content")
        .calls(CallSyntax::Pythonic(dialect))
        .with_layout(super::calls_layout(dialect.framing.between()))
        .opens_turn("<|im_start|>assistant")
        // Unbounded, the model drifts into whitespace inside a schema's JSON until the budget
        // ends; 32 still leaves room to pretty-print.
        .bounds_answer_whitespace(32)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        engine::Engine,
        event::{Event, FinishReason},
        testing::{arguments_of, drive, indexed_calls, the_same_at_every_cut, tool, Said},
        Declared,
    };

    const AFTER_A_TOOL_RESULT: &str = "<|im_start|>user\nFind the tag that opens a thought.\
        <|im_end|>\n<|im_start|>assistant\n<|tool_call_start|>[search(query='thought tag')]\
        <|tool_call_end|><|im_end|>\n<|im_start|>tool\n{\"snippet\": \"a thought opens with \
        <think>\"}<|im_end|>\n<|im_start|>user\nAnd the tag that closes it?<|im_end|>\n\
        <|im_start|>assistant\n";

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(lfm2_5(), Declared::default()),
            prompt,
            pieces,
        )
    }

    fn text_of(events: &[Event], reasoning: bool) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Reasoning(text) if reasoning => Some(&*text.text),
                Event::Content(text) if !reasoning => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn the_prompt_is_replayed_from_the_turn_opener_the_table_names() {
        let prompt = "<|im_start|>user\nWhy did you print <think> there?<|im_end|>\n\
                      <|im_start|>assistant\n";
        let events = run(
            prompt,
            &["<think>A thought.</think>The marker opens a thought."],
        );
        assert_eq!(text_of(&events, true), "A thought.");
        assert_eq!(text_of(&events, false), "The marker opens a thought.");
        assert!(!events
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { .. })));
    }

    #[test]
    fn a_call_after_a_tool_result_is_the_turns_own_call() {
        let output = "<|tool_call_start|>[search(query='thought close tag')]<|tool_call_end|>";
        assert_eq!(
            the_same_at_every_cut(|pieces| run(AFTER_A_TOOL_RESULT, pieces), output),
            Said {
                calls: vec![(
                    "search".to_string(),
                    r#"{"query": "thought close tag"}"#.to_string()
                )],
                finish: Some((FinishReason::Stop, 1)),
                content: String::new(),
                reasoning: String::new(),
            }
        );
    }

    #[test]
    fn two_calls_after_content_are_two_calls_numbered_in_their_order() {
        let prompt = "<|im_start|>user\nWeather in Lima, time in Quito?<|im_end|>\n\
                      <|im_start|>assistant\n";
        let output = "Looking both up.<|tool_call_start|>[get_weather(city='Lima'), \
                      get_time(zone='America/Guayaquil')]<|tool_call_end|>";
        let said = the_same_at_every_cut(|pieces| run(prompt, pieces), output);
        assert_eq!(said.content, "Looking both up.");
        assert_eq!(said.reasoning, "");
        assert_eq!(said.finish, Some((FinishReason::Stop, 2)));
        let call = |index: u32, name: &str, arguments: &str| {
            (index, name.to_string(), arguments.to_string())
        };
        assert_eq!(
            indexed_calls(&run(prompt, &[output])),
            [
                call(0, "get_weather", r#"{"city": "Lima"}"#),
                call(1, "get_time", r#"{"zone": "America/Guayaquil"}"#),
            ]
        );
    }

    #[test]
    fn with_thinking_off_the_turn_is_content_from_its_first_byte() {
        let prompt = "<|im_start|>user\nSay good morning.<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(
            the_same_at_every_cut(|pieces| run(prompt, pieces), "Good morning!"),
            Said {
                calls: vec![],
                finish: Some((FinishReason::Stop, 0)),
                content: "Good morning!".to_string(),
                reasoning: String::new(),
            }
        );
    }

    #[test]
    fn a_thought_is_reasoning_ahead_of_its_turns_content_and_calls() {
        let kept = "<|im_start|>user\nWeather in Kyiv?<|im_end|>\n<|im_start|>assistant\n\
                    <think>One lookup.</think>Sunny in Kyiv.<|im_end|>\n<|im_start|>user\n\
                    And in Lviv and Odesa?<|im_end|>\n<|im_start|>assistant\n";
        let call = |name: &str, arguments: &str| (name.to_string(), arguments.to_string());
        for (prompt, output, reasoning, content, calls) in [
            (
                AFTER_A_TOOL_RESULT,
                "<think>The close next.</think><|tool_call_start|>\
                 [search(query='thought close tag')]<|tool_call_end|>",
                "The close next.",
                "",
                vec![call("search", r#"{"query": "thought close tag"}"#)],
            ),
            (
                kept,
                "<think>Lviv first.</think><|tool_call_start|>[get_weather(city='Lviv')]\
                 <|tool_call_end|>",
                "Lviv first.",
                "",
                vec![call("get_weather", r#"{"city": "Lviv"}"#)],
            ),
            (
                kept,
                "<think>Two cities, two calls.</think>Checking both.<|tool_call_start|>\
                 [get_weather(city='Lviv'), get_weather(city='Odesa', days=2)]<|tool_call_end|>",
                "Two cities, two calls.",
                "Checking both.",
                vec![
                    call("get_weather", r#"{"city": "Lviv"}"#),
                    call("get_weather", r#"{"city": "Odesa", "days": 2}"#),
                ],
            ),
            (
                kept,
                "<think>Both are sunny today.</think>Sunny in both.",
                "Both are sunny today.",
                "Sunny in both.",
                vec![],
            ),
        ] {
            let tool_calls = calls.len() as u32;
            assert_eq!(
                the_same_at_every_cut(|pieces| run(prompt, pieces), output),
                Said {
                    calls,
                    finish: Some((FinishReason::Stop, tool_calls)),
                    content: content.to_string(),
                    reasoning: reasoning.to_string(),
                },
                "{output:?}"
            );
        }
    }

    #[test]
    fn the_quoted_table_reads_a_string_between_double_quotes_as_written() {
        // No escape between the quotes: a backslash before the closing quote is the value's last
        // character, and quotes that pair up inside are the value's own.
        let output = concat!(
            r#"<|tool_call_start|>[open(path="C:\tmp\", title="the "draft" copy")]"#,
            "<|tool_call_end|>",
        );
        let events = drive(
            &mut Engine::new(lfm2_5_quoted(), Declared::default()),
            "<|im_start|>assistant\n",
            &[output],
        );
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"path": "C:\\tmp\\", "title": "the \"draft\" copy"}"#
        );
    }

    #[test]
    fn the_single_quoted_table_reads_a_string_between_single_quotes_as_written() {
        let output = concat!(
            r"<|tool_call_start|>[open(path='C:\tmp\', title='the 'draft' copy')]",
            "<|tool_call_end|>",
        );
        let events = drive(
            &mut Engine::new(lfm2_5_single_quoted(), Declared::default()),
            "<|im_start|>assistant\n",
            &[output],
        );
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"path": "C:\\tmp\\", "title": "the 'draft' copy"}"#
        );
    }

    #[test]
    fn the_single_quoted_table_reads_a_value_between_single_quotes_as_a_string() {
        let declared = Declared::of(&[tool(
            "f",
            json!({"type": "object", "properties": {
                "note": {"type": ["string", "null"]},
                "count": {"type": "integer"},
            }}),
        )]);
        let output = concat!(
            r#"<|tool_call_start|>[f(note='None', alias='null', code='3', tag="it\'s", "#,
            r#"count=3, done=True, gone=None)]<|tool_call_end|>"#,
        );
        let events = drive(
            &mut Engine::new(lfm2_5_single_quoted(), declared),
            "<|im_start|>assistant\n",
            &[output],
        );
        assert_eq!(
            arguments_of(&events, 0),
            concat!(
                r#"{"note": "None", "alias": "null", "code": "3", "tag": "it's", "#,
                r#""count": 3, "done": true, "gone": null}"#
            )
        );
    }

    #[test]
    fn the_quoted_table_reads_a_value_between_double_quotes_as_a_string() {
        let declared = Declared::of(&[tool(
            "f",
            json!({"type": "object", "properties": {
                "note": {"type": ["string", "null"]},
                "count": {"type": "integer"},
            }}),
        )]);
        let output = concat!(
            r#"<|tool_call_start|>[f(note="None", alias="null", code="3", "#,
            r#"count=3, done=True, gone=None)]<|tool_call_end|>"#,
        );
        let events = drive(
            &mut Engine::new(lfm2_5_quoted(), declared),
            "<|im_start|>assistant\n",
            &[output],
        );
        assert_eq!(
            arguments_of(&events, 0),
            concat!(
                r#"{"note": "None", "alias": "null", "code": "3", "#,
                r#""count": 3, "done": true, "gone": null}"#
            )
        );
    }
}
