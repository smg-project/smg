//! K2-Horizon: the prompt opens the thought whatever the request says, since the template has no
//! thinking switch.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::keyed,
};

pub fn k2_horizon() -> Format {
    Format::new("k2_horizon")
        .terminal("think_open", "<ifm|think>")
        .terminal("think_close", "</ifm|think>")
        .terminal("calls_open", "<ifm|tool_calls>")
        .terminal("calls_close", "</ifm|tool_calls>")
        .terminal("call_open", "<ifm|tool_call>")
        .terminal("call_close", "</ifm|tool_call>")
        .state("content", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("calls", Emits::Wrapper)
        .state("call", Emits::Arguments)
        .transition("content", "think_open", "reasoning")
        .transition("reasoning", "think_close", "content")
        .transition("content", "calls_open", "calls")
        .transition("calls", "call_open", "call")
        .transition("call", "call_close", "calls")
        .transition("call", "call_open", "call")
        .transition("calls", "calls_close", "content")
        .calls(CallSyntax::Keyed(keyed::Tags::K2_HORIZON))
        // The block's own newline stands between two calls: the tag of a required turn that may
        // hold several calls takes the blocks and no free text.
        .with_layout(super::calls_layout("\n"))
        .opens_turn("<|ifm|im_start|>assistant")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{Event, Text},
        testing::{arguments_of, bytes, content, drive, dropped, reasoning, weather_declared},
    };

    const PROMPT: &str = "<|ifm|im_start|>assistant\n<ifm|think>\n";

    const OUTPUT: &str = concat!(
        "The user asks about Paris.</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n",
        "<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n",
        "<ifm|arg_key>days</ifm|arg_key>\n<ifm|arg_value>3</ifm|arg_value>\n",
        "</ifm|tool_call>\n</ifm|tool_calls>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(k2_horizon(), weather_declared()),
            prompt,
            pieces,
        )
    }

    #[test]
    fn a_rendered_turn_gives_its_thought_and_its_call_typed_by_the_tools_and_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(
            events[..4],
            [
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("The user asks about Paris.")),
                dropped("</ifm|think>"),
                Event::ReasoningEnd,
            ]
        );
        assert_eq!(reasoning(&events), "The user asks about Paris.");
        assert_eq!(events[4..6], [dropped("<ifm|tool_calls>"), dropped("\n")]);
        assert_eq!(events[6], dropped("<ifm|tool_call>"));
        assert!(matches!(
            &events[7],
            Event::ToolCallStart { index: 0, name, .. } if name == "get_weather"
        ));
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris", "days": 3}"#);
        assert_eq!(content(&events), "");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn content_sits_between_the_thought_and_two_calls_in_one_block() {
        let output = concat!(
            "Two cities.</ifm|think>Here are both.<ifm|tool_calls>\n",
            "<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n",
            "<ifm|arg_value>Paris</ifm|arg_value>\n</ifm|tool_call>\n",
            "<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n",
            "<ifm|arg_value>Rome</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>"
        );
        let events = run(PROMPT, &[output]);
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
    fn a_call_without_arguments_is_its_name_and_a_newline() {
        let output = concat!(
            "</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_weather\n</ifm|tool_call>\n",
            "</ifm|tool_calls>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            events[..6],
            [
                Event::ReasoningStart,
                dropped("</ifm|think>"),
                Event::ReasoningEnd,
                dropped("<ifm|tool_calls>"),
                dropped("\n"),
                dropped("<ifm|tool_call>"),
            ]
        );
        assert!(matches!(
            &events[6],
            Event::ToolCallStart { index: 0, name, .. } if name == "get_weather"
        ));
        assert_eq!(arguments_of(&events, 0), "{}");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn a_call_cut_between_its_tags_streams_the_string_and_closes_the_object_at_the_end() {
        let pieces = [
            "</ifm|think><ifm|tool_calls>\n<ifm|tool_call>get_",
            "weather\n<ifm|arg_key>ci",
            "ty</ifm|arg_key>\n<ifm|arg_value>Par",
            "is</ifm|arg_value>\n</ifm|tool_call>\n</ifm|tool_calls>",
        ];
        let events = run(PROMPT, &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris"}"#);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn the_table_validates() {
        k2_horizon().validate().expect("a sound table");
    }
}
