//! LFM2.5: reasoning between `<think>` and `</think>`, the turn's calls between
//! `<|tool_call_start|>` and `<|tool_call_end|>` as a Python list (`[get_weather(city='Paris')]`),
//! everything else content. The model writes its own `<think>`, and a turn opens with
//! `<|im_start|>assistant`, so the prompt's replay starts there. Recorded as
//! `lfm2.5-1.2b-instruct` (LiquidAI/LFM2.5-1.2B-Instruct).
//!
//! [`lfm2_5_quoted`] is the same table for a template that writes a string argument between
//! double quotes as it is, with no escape (`[open(path="C:\tmp\")]`), and every other value as
//! Python writes it: the text between double quotes reads as written and is always a string
//! (`"None"` is that word, not null), and a value written bare reads as Python's. Recorded as
//! `lfm2.5-vl-450m` (LiquidAI/LFM2.5-VL-450M).
//!
//! [`lfm2_5_single_quoted`] is that table with the quotes the other way round, for a template
//! that writes a string argument between single quotes as it is (`[open(path='C:\tmp\')]`).
//! Recorded as `lfm2.5-230m` (LiquidAI/LFM2.5-230M).
//!
//! A JSON answer's whitespace is bounded: held to a schema's JSON after a long thought by an
//! engine that starts the grammar at the first token, the model drifted into runs of tabs and
//! newlines inside the object until the budget ended, where its own server, which lets no thought
//! precede the answer, stopped every time. A run of at most thirty-two characters ends a drift of
//! thousands and leaves pretty-printing its room: a newline and four-space indentation to a depth
//! of seven, two-space to fifteen; past that the model writes the next token early, the JSON
//! still valid. The bound goes with the table to every model that reads with it (the d1 family's
//! checkpoints too, on which the drift was not measured).

use crate::{
    format::{CallSyntax, Emits, Format},
    pythonic::Dialect,
};

/// The LFM2.5 table.
pub fn lfm2_5() -> Format {
    table("lfm2.5", Dialect::LFM2_5)
}

/// The LFM2.5 table for a template that writes a string argument between double quotes as it
/// is, with no escape, and every other value as Python writes it: its calls in
/// `Values::QuotedStrings` with the double quote, where the text between them is always a string.
pub fn lfm2_5_quoted() -> Format {
    table("lfm2.5_quoted", Dialect::LFM2_5_QUOTED)
}

/// The LFM2.5 table for a template that writes a string argument between single quotes as it
/// is, with no escape, and every other value as Python writes it: its calls in
/// `Values::QuotedStrings` with the single quote, where the text between them is always a string.
pub fn lfm2_5_single_quoted() -> Format {
    table("lfm2.5_single_quoted", Dialect::LFM2_5_SINGLE_QUOTED)
}

/// The LFM2.5 rows under the table's `name`, its calls in `dialect`.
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
        .opens_turn("<|im_start|>assistant")
        .bounds_answer_whitespace(32)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{
        engine::Engine,
        event::Event,
        testing::{arguments_of, drive, tool},
        Declared,
    };

    fn run(prompt: &str, output: &str) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(lfm2_5(), Declared::default()),
            prompt,
            &[output],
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
        // A marker quoted in the user's turn moves nothing: the replay starts at the last
        // `<|im_start|>assistant` (smg #2843, claude[bot]'s probe).
        let prompt = "<|im_start|>user\nWhy did you print <think> there?<|im_end|>\n\
                      <|im_start|>assistant\n";
        let events = run(
            prompt,
            "<think>A thought.</think>The marker opens a thought.",
        );
        assert_eq!(text_of(&events, true), "A thought.");
        assert_eq!(text_of(&events, false), "The marker opens a thought.");
        assert!(!events
            .iter()
            .any(|event| matches!(event, Event::ToolCallStart { .. })));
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
        // No escape between the quotes: a backslash before the closing quote is the value's last
        // character, and quotes that pair up inside are the value's own.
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
        // As under the quoted table: the quotes are a string's whatever the tool declares or the
        // text spells, and a value written bare, a double-quoted string included, is Python's.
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
        // The template quotes a string alone, so its quotes are a string's whatever the tool
        // declares or the text spells, and a value written bare is Python's.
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
