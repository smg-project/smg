//! LongCat: reasoning between `<longcat_think>` and `</longcat_think>`, each call between
//! `<longcat_tool_call>` and `</longcat_tool_call>` as its name and keyed arguments.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::keyed,
};

pub fn longcat() -> Format {
    Format::new("longcat")
        .terminal("think_open", "<longcat_think>")
        .terminal("think_close", "</longcat_think>")
        .terminal("call_open", "<longcat_tool_call>")
        .terminal("call_close", "</longcat_tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "call_open", "call")
        .transition("call", "call_close", "content")
        .transition("call", "call_open", "call")
        .calls(CallSyntax::Keyed(keyed::Tags::LONGCAT))
        .opens_turn("<longcat_assistant>")
        .with_layout(super::thought_layout("</longcat_think>", "\n", "\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, Text},
        testing::{
            a_forced_tag_after_a_prompt_that_wrote_the_templates_text,
            a_forced_tag_begins_with_the_templates_text, arguments_of, bytes, calls, content,
            drive, dropped, names, reasoning, the_same_at_every_cut, weather_declared,
            weather_tools,
        },
    };

    /// The generation prompt's tail under the template's default (`/think_off` in the user turn):
    /// the turn opened, an empty thought closed, and the template's newline after the close.
    const PROMPT: &str = "<longcat_assistant><longcat_think>\n\n</longcat_think>\n";

    const THINKING: &str = "<longcat_assistant><longcat_think>";

    const OUTPUT: &str = concat!(
        "Let me check.<longcat_tool_call>get_weather\n",
        "<longcat_arg_key>city</longcat_arg_key>\n",
        "<longcat_arg_value>Paris</longcat_arg_value>\n",
        "<longcat_arg_key>days</longcat_arg_key>\n",
        "<longcat_arg_value>3</longcat_arg_value>\n",
        "</longcat_tool_call>\n"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(longcat(), weather_declared()),
            prompt,
            pieces,
        )
    }

    #[test]
    fn a_rendered_turn_gives_its_content_and_its_call_typed_by_the_tools_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert!(!events
            .iter()
            .any(|event| matches!(event, Event::ReasoningStart)));
        assert_eq!(reasoning(&events), "");
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(events[1], dropped("<longcat_tool_call>"));
        assert_eq!(names(&events), ["get_weather"]);
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris", "days": 3}"#);
        assert!(events.contains(&Event::Dropped {
            text: Text::uncounted("\n"),
            why: DropReason::Whitespace,
        }));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn the_prompt_that_opens_the_thought_starts_the_output_inside_it() {
        let output = "The user asks about Paris.</longcat_think>It is cold there.";
        let events = run(THINKING, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("The user asks about Paris.")),
                dropped("</longcat_think>"),
                Event::ReasoningEnd,
            ]
        );
        assert_eq!(reasoning(&events), "The user asks about Paris.");
        assert_eq!(content(&events), "It is cold there.");
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn two_calls_after_the_thought_and_the_content_with_the_templates_newline_between() {
        let output = concat!(
            "Two cities.</longcat_think>Here are both.<longcat_tool_call>get_weather\n",
            "<longcat_arg_key>city</longcat_arg_key>\n",
            "<longcat_arg_value>Paris</longcat_arg_value>\n",
            "</longcat_tool_call>\n<longcat_tool_call>get_weather\n",
            "<longcat_arg_key>city</longcat_arg_key>\n",
            "<longcat_arg_value>Rome</longcat_arg_value>\n",
            "</longcat_tool_call>\n"
        );
        let events = run(THINKING, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reasoning(&events), "Two cities.");
        assert_eq!(content(&events), "Here are both.");
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris"}"#);
        assert_eq!(arguments_of(&events, 1), r#"{"city": "Rome"}"#);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    #[test]
    fn a_call_without_arguments_is_its_name_and_the_newline() {
        let output = "<longcat_tool_call>get_weather\n</longcat_tool_call>\n";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            calls(&events),
            [("get_weather".to_string(), "{}".to_string())]
        );
        assert_eq!(content(&events), "");
    }

    #[test]
    fn a_call_marker_in_the_content_is_content() {
        let output = "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"get_weather\", \
                      \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n```\n\nThat is all.";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), output);
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn the_prompt_is_replayed_from_the_turn_opener() {
        let prompt = concat!(
            "<longcat_user>Why did you print <longcat_tool_call> there? /think_off ",
            "<longcat_assistant><longcat_think>\n\n</longcat_think>\n"
        );
        let output = "It opens a call.";
        let events = run(prompt, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), output);
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let output = format!("The user asks.</longcat_think>{OUTPUT}");
        let said = the_same_at_every_cut(|pieces| run(THINKING, pieces), &output);
        assert_eq!(said.calls.len(), 1);
    }

    #[test]
    fn a_prompt_with_thinking_off_has_written_the_templates_newline_itself() {
        a_forced_tag_after_a_prompt_that_wrote_the_templates_text(
            &longcat(),
            &weather_tools(),
            PROMPT,
            THINKING,
            "<longcat_tool_call>",
        );
    }

    #[test]
    fn a_forced_call_after_the_thoughts_close_begins_with_the_templates_newline() {
        a_forced_tag_begins_with_the_templates_text(
            &longcat(),
            &weather_tools(),
            "</longcat_think>",
            "\n",
            "<longcat_tool_call>",
        );
    }

    #[test]
    fn the_table_validates() {
        longcat().validate().expect("a sound table");
    }
}
