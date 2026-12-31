//! Test support the crate's modules share: readers of an event list, and a
//! driver that feeds a parser one turn.

use openai_protocol::common::{Function, Tool};
use serde_json::{json as value, Value};

use crate::{
    adapt,
    event::{CallEnd, DropReason, Event, Events, FinishReason, MalformedReason, Text},
    format::Format,
    grammar::{GrammarStart, Options},
    input::{EngineFinish, Input},
    parser::Parser,
    Declared,
};

pub(crate) fn bytes(events: &[Event]) -> String {
    events
        .iter()
        .map(|event| match event {
            Event::Content(text) | Event::Reasoning(text) => &*text.text,
            Event::Dropped { text, .. } | Event::Malformed { text, .. } => &*text.text,
            Event::ToolCallStart { source, .. }
            | Event::ToolCallArguments { source, .. }
            | Event::ToolCallEnd { source, .. } => &*source.text,
            Event::ReasoningStart | Event::ReasoningEnd | Event::Finish { .. } => "",
        })
        .collect()
}

pub(crate) fn content(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Content(text) => Some(&*text.text),
            _ => None,
        })
        .collect()
}

pub(crate) fn reasoning(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Reasoning(text) => Some(&*text.text),
            _ => None,
        })
        .collect()
}

pub(crate) fn arguments_of(events: &[Event], call: u32) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallArguments { index, json, .. } if *index == call => Some(json.as_ref()),
            _ => None,
        })
        .collect()
}

pub(crate) fn arguments(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
            _ => None,
        })
        .collect()
}

pub(crate) fn malformed(events: &[Event]) -> Vec<(String, MalformedReason)> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Malformed { text, why } => Some((text.text.to_string(), *why)),
            _ => None,
        })
        .collect()
}

/// Counts a malformed report of no bytes, which the joined texts would not show.
pub(crate) fn malformed_texts<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Malformed { text, .. } => Some(&*text.text),
            _ => None,
        })
        .collect()
}

pub(crate) fn endings(events: &[Event]) -> Vec<(u32, CallEnd)> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallEnd { index, ended, .. } => Some((*index, *ended)),
            _ => None,
        })
        .collect()
}

pub(crate) fn names<'a>(events: &'a [Event<'_>]) -> Vec<&'a str> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallStart { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect()
}

pub(crate) fn calls(events: &[Event]) -> Vec<(String, String)> {
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in events {
        match event {
            Event::ToolCallStart { name, .. } => calls.push((name.clone(), String::new())),
            Event::ToolCallArguments { json, .. } => {
                calls.last_mut().expect("a call started").1.push_str(json);
            }
            _ => {}
        }
    }
    calls
}

pub(crate) fn indexed_calls(events: &[Event]) -> Vec<(u32, String, String)> {
    let mut calls: Vec<(u32, String, String)> = Vec::new();
    for event in events {
        match event {
            Event::ToolCallStart { index, name, .. } => {
                calls.push((*index, name.clone(), String::new()));
            }
            Event::ToolCallArguments { json, .. } => {
                if let Some(last) = calls.last_mut() {
                    last.2.push_str(json);
                }
            }
            _ => {}
        }
    }
    calls
}

/// The engine's reason is as the engine gave it; the adapters refine it to `tool_calls`.
pub(crate) fn finish(events: &[Event]) -> (FinishReason, u32) {
    events
        .iter()
        .find_map(|event| match event {
            Event::Finish {
                reason, tool_calls, ..
            } => Some((reason.clone(), *tool_calls)),
            _ => None,
        })
        .expect("a finish")
}

pub(crate) fn drive(
    parser: &mut impl Parser,
    prompt: &str,
    pieces: &[&str],
) -> Vec<Event<'static>> {
    drive_to(parser, prompt, pieces, EngineFinish::Stop)
}

pub(crate) fn drive_to(
    parser: &mut impl Parser,
    prompt: &str,
    pieces: &[&str],
    finish: EngineFinish,
) -> Vec<Event<'static>> {
    let mut out = Events::new();
    parser
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: prompt,
            },
            &mut out,
        )
        .expect("the prompt");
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
            .expect("a delta");
    }
    parser
        .feed(Input::End { finish }, &mut out)
        .expect("the end");
    out.into_owned().drain()
}

#[derive(Debug, PartialEq)]
pub(crate) struct Said {
    pub(crate) calls: Vec<(String, String)>,
    pub(crate) finish: Option<(FinishReason, u32)>,
    pub(crate) content: String,
    pub(crate) reasoning: String,
}

pub(crate) fn said(events: &[Event]) -> Said {
    let finish = events.iter().find_map(|event| match event {
        Event::Finish {
            reason, tool_calls, ..
        } => Some((reason.clone(), *tool_calls)),
        _ => None,
    });
    Said {
        calls: calls(events),
        finish,
        content: content(events),
        reasoning: reasoning(events),
    }
}

pub(crate) fn the_same_at_every_cut(
    read: impl Fn(&[&str]) -> Vec<Event<'static>>,
    output: &str,
) -> Said {
    let whole = said(&read(&[output]));
    let characters: Vec<&str> = output
        .char_indices()
        .map(|(at, character)| &output[at..at + character.len_utf8()])
        .collect();
    assert_eq!(said(&read(&characters)), whole, "one character at a time");
    for cut in 1..output.len() {
        if !output.is_char_boundary(cut) {
            continue;
        }
        assert_eq!(
            said(&read(&[&output[..cut], &output[cut..]])),
            whole,
            "cut at {cut}"
        );
    }
    whole
}

pub(crate) fn an_invoke_outside_a_block_reads_as_the_engines_do(
    run: impl Fn(&str, &[&str]) -> Vec<Event<'static>>,
    invoke: &str,
    open: &str,
    close: &str,
    chat: &str,
    thinking: &str,
) {
    let call = (
        "add_integers".to_string(),
        r#"{"a": 6, "b": 8}"#.to_string(),
    );
    let shapes: [(&str, String, &str, usize, &str); 6] = [
        ("the bare invoke alone", invoke.to_string(), chat, 1, ""),
        (
            "bare, then the block",
            format!("\n\n:tool\n{invoke}\n\n{open}\n{invoke}\n{close}"),
            chat,
            2,
            "\n\n:tool\n",
        ),
        (
            "bare, then prose",
            format!("{invoke}\nThe sum is 14."),
            chat,
            1,
            "",
        ),
        (
            "inside the thought",
            format!("Let me add.{invoke}</think>Done."),
            thinking,
            0,
            "Done.",
        ),
        (
            "after a preamble",
            format!("Let me check.\n\n{invoke}"),
            chat,
            1,
            "Let me check.\n\n",
        ),
        (
            "two bare invokes",
            format!("{invoke}\n{invoke}"),
            chat,
            2,
            "",
        ),
    ];
    for (name, output, prompt, count, content) in shapes {
        assert_eq!(bytes(&run(prompt, &[&output])), output, "{name}");
        let said = the_same_at_every_cut(|pieces| run(prompt, pieces), &output);
        assert_eq!(said.content, content, "{name}");
        assert_eq!(said.calls.len(), count, "{name}: {:?}", said.calls);
        assert!(
            said.calls.iter().all(|c| *c == call),
            "{name}: {:?}",
            said.calls
        );
        assert_eq!(
            said.finish.map(|(_, calls)| calls),
            Some(count as u32),
            "{name}"
        );
    }
    let events = run(chat, &[invoke]);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Malformed { .. })),
        "{events:?}"
    );
    let choice = adapt::chat::message(0, &events);
    assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(choice.message.content, None);
    let events = run(chat, &[&format!("{invoke}\nThe sum is 14.")]);
    let between: String = malformed(&events)
        .into_iter()
        .filter(|(_, why)| *why == MalformedReason::TextBetweenCalls)
        .map(|(text, _)| text)
        .collect();
    assert_eq!(between, "The sum is 14.");
    assert_eq!(
        adapt::chat::message(0, &events).message.content.as_deref(),
        Some("The sum is 14.")
    );
    let output = format!("Let me add.{invoke}</think>Done.");
    let said = the_same_at_every_cut(|pieces| run(thinking, pieces), &output);
    assert_eq!(said.reasoning, format!("Let me add.{invoke}"));
}

pub(crate) fn an_invoke_whose_arguments_are_json_reads_as_the_engines_do(
    run: impl Fn(&str, &[&str]) -> Vec<Event<'static>>,
    invoke: &str,
    close: &str,
    open: &str,
    block_close: &str,
    chat: &str,
) {
    let call = |arguments: &str| ("get_weather".to_string(), arguments.to_string());
    let compact = r#"{"location": "Paris", "days": 3}"#;
    let on_lines = "{\n    \"location\": \"Paris\"\n}";
    type Shape<'a> = (&'a str, String, &'a str, Vec<(String, String)>);
    let shapes: [Shape; 4] = [
        (
            "right after the tag",
            format!("\n\n{open}\n{invoke}get_weather\">{compact}{close}\n{block_close}"),
            "",
            vec![call(compact)],
        ),
        (
            "on lines of its own",
            format!("{open}\n{invoke}get_weather\">\n{on_lines}\n{close}\n{block_close}"),
            "",
            vec![call(on_lines)],
        ),
        (
            "two after a preamble",
            format!(
                "Let me check.\n\n{open}\n{invoke}get_weather\">\n{compact}\n{close}\n\
                 {invoke}get_weather\">\n{on_lines}\n{close}\n{block_close}"
            ),
            "Let me check.",
            vec![call(compact), call(on_lines)],
        ),
        (
            "outside a block",
            format!("{invoke}get_weather\">\n{compact}\n{close}"),
            "",
            vec![call(compact)],
        ),
    ];
    for (name, output, content, calls) in shapes {
        let events = run(chat, &[&output]);
        assert_eq!(bytes(&events), output, "{name}");
        assert!(malformed(&events).is_empty(), "{name}: {events:?}");
        let said = the_same_at_every_cut(|pieces| run(chat, pieces), &output);
        assert_eq!(said.content, content, "{name}");
        assert_eq!(said.calls, calls, "{name}");
        assert_eq!(
            said.finish.map(|(_, count)| count),
            Some(calls.len() as u32),
            "{name}"
        );
        let choice = adapt::chat::message(0, &events);
        assert_eq!(
            choice.finish_reason.as_deref(),
            Some("tool_calls"),
            "{name}"
        );
    }
}

pub(crate) fn a_call_terminal_ends_an_invoke_whose_arguments_are_json(
    run: impl Fn(&str, &[&str]) -> Vec<Event<'static>>,
    invoke: &str,
    close: &str,
    open: &str,
    block_close: &str,
    chat: &str,
) {
    let cut = r#"{"location": "x "#;
    let next = r#"{"zone": "utc"}"#;
    let head = format!("{open}\n{invoke}get_weather\">{cut}");
    let first = ("get_weather".to_string(), cut.to_string());
    let shapes = [
        (
            "the invoke's close",
            format!("{head}{close} y\", \"days\": 3}}{close}\n{block_close}"),
            vec![first.clone()],
            vec![
                MalformedReason::BlockWithoutACompleteCall,
                MalformedReason::TextBetweenCalls,
            ],
            String::new(),
            Some(format!("y\", \"days\": 3}}{close}")),
        ),
        (
            "the next invoke's opening",
            format!("{head}{invoke}get_time\">{next}{close}\n{block_close}"),
            vec![first.clone(), ("get_time".to_string(), next.to_string())],
            vec![MalformedReason::BlockWithoutACompleteCall],
            String::new(),
            None,
        ),
        (
            "the block's close",
            format!("{head}{block_close} y\"}}{close}\n{block_close}"),
            vec![first],
            vec![
                MalformedReason::BlockWithoutACompleteCall,
                MalformedReason::MarkerOutOfPlace,
            ],
            format!(" y\"}}{close}\n{block_close}"),
            Some(format!(" y\"}}{close}\n{block_close}")),
        ),
    ];
    for (name, output, calls, reasons, content, shown) in shapes {
        let events = run(chat, &[&output]);
        assert_eq!(bytes(&events), output, "{name}");
        let reports = malformed(&events);
        assert_eq!(
            reports.first().map(|(text, _)| text.as_str()),
            Some(""),
            "{name}: {events:?}"
        );
        // It is the one report before the first call's own end: a second one of the same reason
        // would hide behind the first, since a repeated reason is said once.
        let first_call = events
            .iter()
            .position(|event| matches!(event, Event::ToolCallStart { index: 1, .. }))
            .map_or(&events[..], |next| &events[..next]);
        let first_end = first_call
            .iter()
            .position(|event| matches!(event, Event::ToolCallEnd { index: 0, .. }))
            .unwrap_or_else(|| panic!("{name}: the first call has no end of its own: {events:?}"));
        assert_eq!(
            malformed(&first_call[..first_end]).len(),
            1,
            "{name}: {events:?}"
        );
        let mut said_why: Vec<MalformedReason> = reports.into_iter().map(|(_, why)| why).collect();
        said_why.dedup();
        assert_eq!(said_why, reasons, "{name}: {events:?}");
        let said = the_same_at_every_cut(
            |pieces| {
                let events = run(chat, pieces);
                assert_eq!(bytes(&events), output, "{name}: {pieces:?}");
                events
            },
            &output,
        );
        assert_eq!(
            said.finish.map(|(_, count)| count),
            u32::try_from(calls.len()).ok(),
            "{name}"
        );
        assert_eq!(said.calls, calls, "{name}");
        assert_eq!(said.content, content, "{name}");
        let choice = adapt::chat::message(0, &events);
        assert_eq!(
            choice.finish_reason.as_deref(),
            Some("tool_calls"),
            "{name}"
        );
        assert_eq!(
            choice.message.content.as_deref(),
            shown.as_deref(),
            "{name}"
        );
    }
    let events = run(chat, &[&head]);
    assert_eq!(
        malformed(&events),
        [(String::new(), MalformedReason::UnterminatedRegion)],
        "the end of the stream: {events:?}"
    );
}

pub(crate) fn a_forced_tag_begins_with_the_templates_text(
    format: &Format,
    tools: &[Tool],
    close: &str,
    after: &str,
    marker: &str,
) {
    let text = value!({"type": "const_string", "value": after});
    for (choice, one_call, passed) in [
        ("a named function", true, &tools[..1]),
        ("required", false, tools),
    ] {
        let tag_of = |reasoning_open: bool, thought_closed: bool, start: GrammarStart| -> Value {
            format
                .grammar_for(
                    passed,
                    Options {
                        at_least_one: true,
                        reasoning_open,
                        thought_closed,
                        one_call,
                        start,
                    },
                )
                .unwrap_or_else(|| panic!("{choice}: no tag"))
                .payload()
        };
        let tag = |reasoning_open: bool, start: GrammarStart| tag_of(reasoning_open, false, start);
        let calls = tag(false, GrammarStart::Unknown);
        let calls = &calls["format"];
        let tags = call_tags(format, one_call, calls);
        assert_eq!(
            calls["stop_after_first"],
            if one_call { value!(true) } else { Value::Null },
            "{choice}: {calls}"
        );
        assert!(!tags.is_empty(), "{choice}: {calls}");
        for tag in tags {
            let begin = tag["begin"].as_str().expect("a begin");
            assert!(
                begin.starts_with(marker),
                "{choice}: {begin:?} does not begin with {marker:?}"
            );
        }
        assert_eq!(
            tag(false, GrammarStart::FirstToken)["format"],
            *calls,
            "{choice}: at the first token with the thought closed, the calls at once"
        );
        let gated = tag(false, GrammarStart::AfterReasoning);
        assert_eq!(
            gated["format"],
            value!({"type": "sequence", "elements": [text.clone(), calls.clone()]}),
            "{choice}: after the gate"
        );
        assert_eq!(
            tag(true, GrammarStart::AfterReasoning),
            gated,
            "{choice}: after the gate with the thought open"
        );
        for start in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::FirstToken,
        ] {
            assert_eq!(
                tag_of(false, true, start)["format"],
                *calls,
                "{choice}: the prompt wrote the template's text, {start:?}"
            );
        }
        let first = tag(true, GrammarStart::FirstToken);
        let elements = first["format"]["elements"]
            .as_array()
            .unwrap_or_else(|| panic!("{choice}: {first}"));
        assert_eq!(first["format"]["type"], "sequence", "{choice}: {first}");
        assert_eq!(elements.len(), 3, "{choice}: {first}");
        assert_eq!(elements[0]["type"], "tag", "{choice}: {first}");
        assert_eq!(elements[0]["begin"], "", "{choice}: {first}");
        assert_eq!(elements[0]["end"], close, "{choice}: {first}");
        assert_eq!(elements[1], text, "{choice}: {first}");
        assert_eq!(elements[2], *calls, "{choice}: {first}");
        let unknown = tag(true, GrammarStart::Unknown);
        let elements = unknown["format"]["elements"]
            .as_array()
            .unwrap_or_else(|| panic!("{choice}: {unknown}"));
        assert_eq!(unknown["format"]["type"], "sequence", "{choice}: {unknown}");
        assert_eq!(elements.len(), 4, "{choice}: {unknown}");
        assert_eq!(elements[0]["type"], "any_text", "{choice}: {unknown}");
        assert_eq!(
            elements[0]["excludes"]
                .as_array()
                .and_then(|excludes| excludes.last()),
            Some(&value!(close)),
            "{choice}: {unknown}"
        );
        assert_eq!(
            elements[1],
            value!({"type": "optional", "content": {"type": "const_string", "value": close}}),
            "{choice}: {unknown}"
        );
        assert_eq!(elements[2], text, "{choice}: {unknown}");
        assert_eq!(elements[3], *calls, "{choice}: {unknown}");
    }
}

pub(crate) fn a_forced_tag_after_a_prompt_that_wrote_the_templates_text(
    format: &Format,
    tools: &[Tool],
    prompt: &str,
    on: &str,
    marker: &str,
) {
    let name = format.name();
    assert!(
        format.thought_closed(prompt),
        "{name}: the prompt wrote the template's text"
    );
    assert!(
        !format.reasoning_open(prompt),
        "{name}: the prompt closed the thought"
    );
    assert!(
        !format.thought_closed(on),
        "{name}: the thinking-on prompt wrote nothing"
    );
    for start in [
        GrammarStart::Unknown,
        GrammarStart::AfterReasoning,
        GrammarStart::FirstToken,
    ] {
        let tag = format
            .grammar_for(
                tools,
                Options {
                    at_least_one: true,
                    reasoning_open: format.reasoning_open(prompt),
                    thought_closed: format.thought_closed(prompt),
                    one_call: false,
                    start,
                },
            )
            .unwrap_or_else(|| panic!("{name}: no tag"))
            .payload();
        let calls = &tag["format"];
        for tag in call_tags(format, false, calls) {
            let begin = tag["begin"].as_str().expect("a begin");
            assert!(
                begin.starts_with(marker),
                "{name}: {start:?}: {begin:?} does not begin with {marker:?}"
            );
        }
    }
}

fn call_tags<'a>(format: &Format, one_call: bool, calls: &'a Value) -> &'a [Value] {
    let says = format
        .layout()
        .is_some_and(|layout| layout.between_calls.is_some());
    let tags = if says && !one_call {
        assert_eq!(calls["type"], "sequence", "{calls}");
        assert_eq!(calls["elements"][1]["type"], "optional", "{calls}");
        let calls = &calls["elements"][0];
        assert_eq!(calls["type"], "plus", "{calls}");
        &calls["content"]["elements"][0]["elements"]
    } else {
        assert_eq!(calls["type"], "triggered_tags", "{calls}");
        assert_eq!(calls["at_least_one"], true, "{calls}");
        &calls["tags"]
    };
    tags.as_array().expect("tags")
}

pub(crate) fn tool(name: &str, parameters: Value) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: Function {
            name: name.to_string(),
            description: None,
            parameters: Some(parameters),
            strict: None,
            extra: Default::default(),
        },
    }
}

pub(crate) fn weather_tools() -> Vec<Tool> {
    vec![
        tool(
            "get_weather",
            value!({
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer", "minimum": 1},
                    "units": {"type": "string", "enum": ["c", "f"]},
                },
                "required": ["city", "days"],
            }),
        ),
        tool("ping", value!({"type": "object"})),
    ]
}

pub(crate) fn dropped(text: &str) -> Event<'static> {
    Event::Dropped {
        text: Text::uncounted(text.to_owned()),
        why: DropReason::Wrapper,
    }
}

pub(crate) fn weather_declared() -> Declared {
    Declared::of(&[tool(
        "get_weather",
        value!({"type": "object", "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
        }}),
    )])
}

pub(crate) mod events {
    use crate::event::{CallEnd, Event, FinishReason, Text};

    pub(crate) fn call(index: u32, name: &str) -> Event<'static> {
        Event::ToolCallStart {
            index,
            id: format!("call_{index}"),
            name: name.into(),
            source: Text::default(),
        }
    }

    pub(crate) fn arguments(index: u32, json: &str) -> Event<'static> {
        Event::ToolCallArguments {
            index,
            json: json.to_owned().into(),
            source: Text::default(),
        }
    }

    pub(crate) fn end(index: u32) -> Event<'static> {
        Event::ToolCallEnd {
            index,
            source: Text::default(),
            ended: CallEnd::Closed,
        }
    }

    pub(crate) fn finish(reason: FinishReason, tool_calls: u32) -> Event<'static> {
        Event::Finish {
            reason,
            tool_calls,
            reasoning_tokens: 0,
        }
    }
}
