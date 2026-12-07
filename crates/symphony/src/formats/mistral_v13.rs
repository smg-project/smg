//! Mistral v13: the thought between `[THINK]` and `[/THINK]`, which the model writes itself (the
//! generation prompt ends at `[/INST]` whatever the request says), and each call as `[TOOL_CALLS]`,
//! the tool's name, `[ARGS]` and the arguments object alone, one call after another with nothing
//! between or after them: `[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}`. Content comes before
//! the calls. The templates of Devstral 2, Ministral 3, Mistral Medium 3.5 and Mistral Small 4
//! write this (the v13 tokenizer's spelling; the older `[TOOL_CALLS][{…}]` list of Mistral 7B
//! v0.3 is another syntax, the gateway's older `mistral` parser's). Recorded as
//! `ministral-3-14b-reasoning-2512`, `mistral-medium-3.5-128b`, `mistral-small-4-119b-2603` and
//! the instruct groups `devstral-2-123b-instruct-2512`, `ministral-3-3b-instruct-2512`,
//! `ministral-3-3b-instruct-2512-bf16`, `ministral-3-8b-instruct-2512-bf16` and
//! `ministral-3-14b-instruct-2512-bf16`, whose templates have no thought.
//!
//! The table is named after the tokenizer version that brought `[ARGS]`, and apart from the
//! [`mistral`](super::mistral()) table, which reads 7B v0.3's list, the gateway's older `mistral`
//! parser's format: an operator naming `mistral` reads with that table under `--parser symphony`,
//! and the registry picks this one for the groups above.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::format::{CallSyntax, Emits, Format};

/// The marker between a call's name and its arguments.
pub const ARGS: &str = "[ARGS]";

/// What stands between two calls: nothing. The syntax and the layout both say it, and the tag of
/// several calls reads the layout's, so the two read this one text.
const BETWEEN_CALLS: &str = "";

/// The Mistral v13 table.
pub fn mistral_v13() -> Format {
    Format::new("mistral_v13")
        .terminal("think_open", "[THINK]")
        .terminal("think_close", "[/THINK]")
        .terminal("call_open", "[TOOL_CALLS]")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "call")
        .transition("call", "call_open", "call")
        .calls(CallSyntax::NamedArguments {
            marker: ARGS,
            between_calls: BETWEEN_CALLS,
        })
        .opens_turn("[/INST]")
        .with_layout(super::calls_layout(BETWEEN_CALLS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, FinishReason, MalformedReason, Text},
        testing::{calls, content, drive, finish, reasoning},
        Declared,
    };

    /// The generation prompt's tail: the user turn's close, and nothing more.
    const PROMPT: &str = "[/INST]";

    fn run(prompt: &str, output: &str) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(mistral_v13(), Declared::default()),
            prompt,
            &[output],
        )
    }

    /// A call whose arguments are not JSON carries them as the model wrote them and says once,
    /// with no bytes, that they are no JSON; nothing leaks into content, whole and in pieces.
    #[test]
    fn arguments_that_are_not_json_stay_the_calls_own_and_are_said_to_be_no_json() {
        let output = "[TOOL_CALLS]plot_sine_wave[ARGS]{\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}";
        let per_char: Vec<&str> = output
            .char_indices()
            .map(|(i, c)| &output[i..i + c.len_utf8()])
            .collect();
        let whole = run(PROMPT, output);
        let streamed = drive(
            &mut Engine::new(mistral_v13(), Declared::default()),
            PROMPT,
            &per_char,
        );
        for (how, events) in [("whole", &whole), ("per character", &streamed)] {
            assert_eq!(
                calls(events),
                [(
                    "plot_sine_wave".to_string(),
                    "{\"start_range\": 0, \"end_range\": 2.0 * Math.PI, \"frequency\": 5}"
                        .to_string()
                )],
                "{how}"
            );
            assert_eq!(content(events), "", "{how}");
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, Event::Malformed { .. }))
                    .collect::<Vec<_>>(),
                [&Event::Malformed {
                    text: Text::default(),
                    why: MalformedReason::InvalidArguments,
                }],
                "{how}: the break is said once, with no bytes"
            );
            assert_eq!(finish(events), (FinishReason::Stop, 1), "{how}");
        }
    }

    #[test]
    fn the_thought_then_a_call_as_the_reasoning_template_writes_them() {
        // ministral-3-14b-reasoning-2512/parse/call-single-thinking-on
        let events = run(
            PROMPT,
            "[THINK]The user asks about Paris.[/THINK][TOOL_CALLS]get_weather[ARGS]\
             {\"city\": \"Paris\"}",
        );
        assert_eq!(reasoning(&events), "The user asks about Paris.");
        assert_eq!(content(&events), "");
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string()
            )]
        );
        assert_eq!(finish(&events), (FinishReason::Stop, 1));
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if text.text == "[TOOL_CALLS]"
        )));
    }

    #[test]
    fn calls_follow_one_another_from_their_own_openers_with_content_before_them() {
        // ministral-3-14b-reasoning-2512/parse/calls-parallel-three, call-with-content
        let events = run(
            PROMPT,
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_weather[ARGS]\
             {\"city\": \"Rome\"}[TOOL_CALLS]get_stock_price[ARGS]{\"ticker\": \"MSFT\"}",
        );
        assert_eq!(
            calls(&events),
            [
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Paris\"}".to_string()
                ),
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Rome\"}".to_string()
                ),
                (
                    "get_stock_price".to_string(),
                    "{\"ticker\": \"MSFT\"}".to_string()
                ),
            ]
        );
        let events = run(
            PROMPT,
            "Let me check.[TOOL_CALLS]get_weather[ARGS]\
             {\"city\": \"Paris\", \"unit\": \"celsius\"}",
        );
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\", \"unit\": \"celsius\"}".to_string()
            )]
        );
    }

    #[test]
    fn empty_arguments_and_nested_ones_arrive_as_the_model_wrote_them() {
        // call-empty-arguments, call-nested-arguments
        let events = run(PROMPT, "[TOOL_CALLS]get_stock_price[ARGS]{}");
        assert_eq!(
            calls(&events),
            [("get_stock_price".to_string(), "{}".to_string())]
        );
        let nested = "{\"title\": \"Plan\", \"body\": \"Line one\\nLine two with \\\"quotes\\\" \
                      and a backslash \\\\\", \"tags\": [\"a\", \"b\"], \"meta\": \
                      {\"nested\": {\"deep\": [1, 2.5, true, null]}}}";
        let events = run(PROMPT, &format!("[TOOL_CALLS]save_note[ARGS]{nested}"));
        assert_eq!(
            calls(&events),
            [("save_note".to_string(), nested.to_string())]
        );
    }

    #[test]
    fn content_and_a_thought_without_calls_keep_the_other_families_markers_as_text() {
        // content-thinking-on, reasoning-then-content, and the two probes: neither `<tool_call>`
        // nor `</think>` is this table's, so the fence stays content and the marker reasoning text.
        let events = run(PROMPT, "Hello!");
        assert_eq!(content(&events), "Hello!");
        assert_eq!(finish(&events), (FinishReason::Stop, 0));
        let events = run(
            PROMPT,
            "[THINK]97 is not divisible by 2, 3, 5 or 7.[/THINK]Yes, 97 is prime.",
        );
        assert_eq!(reasoning(&events), "97 is not divisible by 2, 3, 5 or 7.");
        assert_eq!(content(&events), "Yes, 97 is prime.");
        let fence =
            "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \
                     {\"city\": \"Paris\"}}\n</tool_call>\n```\n\nThat is all.";
        let events = run(PROMPT, fence);
        assert_eq!(content(&events), fence);
        assert!(calls(&events).is_empty());
        let events = run(
            PROMPT,
            "[THINK]I could write </think> here but it is just text... no, I will answer.[/THINK]\
             Paris is sunny.",
        );
        assert_eq!(
            reasoning(&events),
            "I could write </think> here but it is just text... no, I will answer."
        );
        assert_eq!(content(&events), "Paris is sunny.");
    }

    #[test]
    fn the_prompt_after_a_tool_result_leaves_the_output_in_content() {
        // After a tool result the prompt ends in `[/TOOL_RESULTS]`, and its last `[/INST]` stands
        // before the previous turn's calls: the replay walks into the call state, which the prompt
        // never enters, so the output starts in content, where the template puts it.
        let prompt = "[INST]Weather in Paris?[/INST][TOOL_CALLS]get_weather[ARGS]{\"city\": \
                      \"Paris\"}</s>[TOOL_RESULTS]{\"temperature\": 18}[/TOOL_RESULTS]";
        assert_eq!(
            mistral_v13().replay(prompt),
            &prompt[prompt.find("[/INST]").expect("the user turn's close")..]
        );
        let events = run(prompt, "It is 18 degrees.");
        assert_eq!(content(&events), "It is 18 degrees.");
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn the_table_validates_and_names_its_opener() {
        let format = mistral_v13();
        format.validate().expect("a valid table");
        assert_eq!(format.name(), "mistral_v13");
        assert_eq!(format.turn_opener(), Some("[/INST]"));
    }

    /// An argument string may spell the calls marker: inside one of the object's strings it is
    /// that string's text, whole and with the marker cut across two pieces, and the next call
    /// starts at the marker behind the object's close.
    #[test]
    fn the_calls_marker_inside_an_argument_string_is_that_strings_text() {
        let first = "{\"note\": \"write [TOOL_CALLS] here\"}";
        let output = format!(
            "[TOOL_CALLS]save_note[ARGS]{first}[TOOL_CALLS]get_weather[ARGS]{{\"city\": \"Rome\"}}"
        );
        let at = output
            .find("CALLS] here")
            .expect("the marker inside the string");
        for pieces in [vec![output.as_str()], vec![&output[..at], &output[at..]]] {
            let events = drive(
                &mut Engine::new(mistral_v13(), Declared::default()),
                PROMPT,
                &pieces,
            );
            assert_eq!(content(&events), "", "{pieces:?}");
            assert_eq!(
                calls(&events),
                [
                    ("save_note".to_string(), first.to_string()),
                    (
                        "get_weather".to_string(),
                        "{\"city\": \"Rome\"}".to_string()
                    ),
                ],
                "{pieces:?}"
            );
        }
    }

    /// A key of the arguments object may spell the calls marker too: it is the key's text.
    #[test]
    fn the_calls_marker_inside_an_argument_key_is_that_keys_text() {
        let first = "{\"[TOOL_CALLS]\": \"here\"}";
        let output = format!(
            "[TOOL_CALLS]save_note[ARGS]{first}[TOOL_CALLS]get_weather[ARGS]{{\"city\": \"Rome\"}}"
        );
        let events = drive(
            &mut Engine::new(mistral_v13(), Declared::default()),
            PROMPT,
            &[output.as_str()],
        );
        assert_eq!(content(&events), "");
        assert_eq!(
            calls(&events),
            [
                ("save_note".to_string(), first.to_string()),
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Rome\"}".to_string()
                ),
            ]
        );
    }

    /// A string nested in an array or an object of the arguments holds the calls marker as its
    /// text as well.
    #[test]
    fn the_calls_marker_inside_a_nested_argument_string_is_that_strings_text() {
        let first = "{\"notes\": [\"write [TOOL_CALLS] here\", {\"next\": \"[TOOL_CALLS]\"}]}";
        let output = format!(
            "[TOOL_CALLS]save_note[ARGS]{first}[TOOL_CALLS]get_weather[ARGS]{{\"city\": \"Rome\"}}"
        );
        let events = drive(
            &mut Engine::new(mistral_v13(), Declared::default()),
            PROMPT,
            &[output.as_str()],
        );
        assert_eq!(content(&events), "");
        assert_eq!(
            calls(&events),
            [
                ("save_note".to_string(), first.to_string()),
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Rome\"}".to_string()
                ),
            ]
        );
    }
}
