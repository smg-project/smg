use serde_json::json;
use symphony::{adapt, CallEnd, Event, Events, FinishReason, Text};

use super::{messages, object_inputs};

#[test]
fn a_symphony_tool_use_input_is_an_object() {
    for (arguments, expected) in [
        (r#"{"city":"Paris"}"#, json!({"city": "Paris"})),
        (r#""Paris""#, json!({})),
        (r#""{\"city\":\"Paris\"}""#, json!({})),
        ("[1, 2]", json!({})),
    ] {
        let mut events = Events::new();
        events.push(Event::ToolCallStart {
            index: 0,
            id: "call_1".into(),
            name: "f".into(),
            source: Text::new("", 0),
        });
        events.push(Event::ToolCallArguments {
            index: 0,
            json: arguments.into(),
            source: Text::new("", 0),
        });
        events.push(Event::ToolCallEnd {
            index: 0,
            source: Text::new("", 0),
            ended: CallEnd::Closed,
        });
        events.push(Event::Finish {
            reason: FinishReason::ToolCalls,
            tool_calls: 1,
            reasoning_tokens: 0,
        });
        let mut output = adapt::messages::output(&events);
        assert!(
            output.refused.is_empty(),
            "{arguments}: the adapter holds the value"
        );
        object_inputs(&mut output.content, "read_messages_with_symphony");
        let messages::ContentBlock::ToolUse { input, .. } = &output.content[0] else {
            panic!("{arguments}: no tool_use block");
        };
        assert_eq!(input, &expected, "{arguments}");
    }
}
