//! FunctionGemma: each call between `<start_function_call>` and `<end_function_call>` in Gemma's
//! spelling, `call:NAME{key:<escape>text<escape>,…}`, with no thought.

use crate::{
    format::{CallSyntax, Emits, Format},
    gemma::Spelling,
};

pub fn function_gemma() -> Format {
    Format::new("function_gemma")
        .terminal("call_open", "<start_function_call>")
        .terminal("call_close", "<end_function_call>")
        .state("content", Emits::Content)
        .state("call", Emits::Arguments)
        .transition("content", "call_open", "call")
        .transition("call", "call_close", "content")
        .recovery_transition("call", "call_open", "call")
        .calls(CallSyntax::Gemma(Spelling::FUNCTION_GEMMA))
        .opens_turn("<start_of_turn>model")
        .with_layout(super::calls_layout(""))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{CallEnd, DropReason, Event, FinishReason},
        testing::{bytes, calls, content, drive, finish},
        Declared,
    };

    const PROMPT: &str = "<start_of_turn>model\n";

    fn run(prompt: &str, output: &str) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(function_gemma(), Declared::default()),
            prompt,
            &[output],
        )
    }

    fn dropped<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::Wrapper,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_call_as_the_template_writes_it_and_two_one_after_another() {
        let events = run(
            PROMPT,
            "<start_function_call>call:get_weather{city:<escape>Paris<escape>}<end_function_call>",
        );
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\"}".to_string()
            )]
        );
        assert_eq!(content(&events), "");
        assert_eq!(finish(&events), (FinishReason::Stop, 1));
        assert_eq!(
            dropped(&events),
            ["<start_function_call>"],
            "the opener is the template's; the closer is the call's end"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { source, .. } if source.text == "<end_function_call>"
        )));
        let events = run(
            PROMPT,
            "<start_function_call>call:get_weather{city:<escape>Paris<escape>}<end_function_call>\
             <start_function_call>call:get_stock_price{ticker:<escape>AAPL<escape>}\
             <end_function_call>",
        );
        assert_eq!(
            calls(&events),
            [
                (
                    "get_weather".to_string(),
                    "{\"city\": \"Paris\"}".to_string()
                ),
                (
                    "get_stock_price".to_string(),
                    "{\"ticker\": \"AAPL\"}".to_string()
                ),
            ]
        );
        assert_eq!(finish(&events), (FinishReason::Stop, 2));
    }

    #[test]
    fn a_call_left_unclosed_ends_at_the_next_opener_after_its_end() {
        let missing_close = "<start_function_call>call:get_weather{city:<escape>a<escape>}\
            <start_function_call>call:get_stock_price{ticker:<escape>b<escape>}\
            <end_function_call>";
        let u = run(PROMPT, missing_close);
        assert_eq!(bytes(&u), missing_close);
        assert_eq!((calls(&u).len(), content(&u).as_str()), (2, ""));
        assert_eq!(calls(&u)[1].1, r#"{"ticker": "b"}"#);
        assert!(u.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd {
                index: 0,
                ended: CallEnd::Closed,
                source,
            } if source.text.is_empty()
        )));
        assert!(u.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd {
                index: 1,
                ended: CallEnd::Closed,
                source,
            } if source.text == "<end_function_call>"
        )));
        assert_eq!(
            dropped(&u),
            ["<start_function_call>", "<start_function_call>"]
        );
        let v = run(
            PROMPT,
            "<start_function_call>call:get_weather{city:<escape>a <start_function_call> b<escape>}<end_function_call>",
        );
        assert_eq!(calls(&v)[0].1, r#"{"city": "a <start_function_call> b"}"#);
        let w = run(
            PROMPT,
            "<start_function_call>call:get_weather{city:<escape>a<escape>} Use <start_function_call> to open.<end_function_call>",
        );
        assert_eq!(calls(&w).len(), 1);
    }

    #[test]
    fn content_before_the_call_and_empty_arguments() {
        let events = run(
            PROMPT,
            "Let me check.<start_function_call>call:get_weather{city:<escape>Paris<escape>,\
             unit:<escape>celsius<escape>}<end_function_call>",
        );
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(
            calls(&events),
            [(
                "get_weather".to_string(),
                "{\"city\": \"Paris\", \"unit\": \"celsius\"}".to_string()
            )]
        );
        let events = run(
            PROMPT,
            "<start_function_call>call:get_stock_price{}<end_function_call>",
        );
        assert_eq!(
            calls(&events),
            [("get_stock_price".to_string(), "{}".to_string())]
        );
    }

    #[test]
    fn nested_arguments_in_the_templates_spelling_come_back_as_json() {
        let events = run(
            PROMPT,
            "<start_function_call>call:save_note{body:<escape>Line one\nLine two with \"quotes\" \
             and a backslash \\<escape>,meta:{nested:{deep:[1,2.5,true,None]}},tags:[<escape>a\
             <escape>,<escape>b<escape>],title:<escape>Plan<escape>}<end_function_call>",
        );
        assert_eq!(
            calls(&events),
            [(
                "save_note".to_string(),
                "{\"body\": \"Line one\\nLine two with \\\"quotes\\\" and a backslash \\\\\", \
                 \"meta\": {\"nested\": {\"deep\": [1, 2.5, true, null]}}, \"tags\": [\"a\", \
                 \"b\"], \"title\": \"Plan\"}"
                    .to_string()
            )]
        );
    }

    #[test]
    fn content_without_calls_keeps_the_fence_as_text() {
        let events = run(PROMPT, "Hello!");
        assert_eq!(content(&events), "Hello!");
        assert_eq!(finish(&events), (FinishReason::Stop, 0));
        let fence =
            "The syntax is:\n\n```\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \
                     {\"city\": \"Paris\"}}\n</tool_call>\n```\n\nThat is all.";
        let events = run(PROMPT, fence);
        assert_eq!(content(&events), fence);
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn the_prompt_replays_from_the_last_model_turn() {
        let prompt = "<start_of_turn>user\nWeather in Paris?<end_of_turn>\n<start_of_turn>model\n\
                      <start_function_call>call:get_weather{city:<escape>Paris<escape>}\
                      <end_function_call><end_of_turn>\n<start_of_turn>user\nAnd Rome?\
                      <end_of_turn>\n<start_of_turn>model\n";
        assert_eq!(function_gemma().replay(prompt), PROMPT);
        let events = run(prompt, "Rome is sunny.");
        assert_eq!(content(&events), "Rome is sunny.");
        assert!(calls(&events).is_empty());
    }

    #[test]
    fn the_table_validates_and_names_its_opener() {
        let format = function_gemma();
        format.validate().expect("a valid table");
        assert_eq!(format.name(), "function_gemma");
        assert_eq!(format.turn_opener(), Some("<start_of_turn>model"));
    }
}
