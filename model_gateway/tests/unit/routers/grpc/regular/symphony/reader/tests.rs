use symphony::formats::json::required_calls_schema;

use super::*;

#[test]
fn a_shared_tables_asked_variant_is_kept_and_read_with_by_the_next_request() {
    let shared = Table::Qwen3.shared();
    let first = asked(Arc::clone(&shared), true, false);
    let second = asked(Arc::clone(&shared), true, false);
    assert!(
        Arc::ptr_eq(&first, &second),
        "the same ask of the same shared table reads with the one kept variant"
    );
    assert_eq!(
        *first,
        (*shared).clone().without_calls(),
        "the kept variant is the table without its calls"
    );
    let other = asked(Arc::clone(&shared), false, true);
    assert!(
        !Arc::ptr_eq(&first, &other),
        "another ask is another variant"
    );
    assert_eq!(*other, (*shared).clone().without_reasoning());
    assert!(
        Arc::ptr_eq(&asked(Arc::clone(&shared), false, false), &shared),
        "a request that asks for nothing reads with the shared table itself"
    );
    let named = forced(Arc::clone(&shared), ForcedCall::Arguments, false);
    assert!(
        Arc::ptr_eq(
            &named,
            &forced(Arc::clone(&shared), ForcedCall::Arguments, false)
        ),
        "a forced call's variant is kept like the others"
    );
    assert_eq!(
        *named,
        (*shared).clone().with_forced_call(ForcedCall::Arguments)
    );
    let listed = forced(Arc::clone(&shared), ForcedCall::List, true);
    assert_eq!(
        *listed,
        (*shared)
            .clone()
            .with_forced_call(ForcedCall::List)
            .without_reasoning(),
        "the list a required call writes, the thought kept in the content"
    );
    assert!(!Arc::ptr_eq(&named, &listed) && !Arc::ptr_eq(&named, &first));
    let unique = Arc::new((*shared).clone());
    let weak = Arc::downgrade(&unique);
    let made_over = asked(unique, true, true);
    assert_eq!(
        *made_over,
        (*shared).clone().without_calls().without_reasoning(),
        "a table nobody else holds is made over in place"
    );
    assert!(
        weak.upgrade().is_none(),
        "a table nobody else holds is not kept: nothing pins it"
    );
}
use symphony::{formats::Table, CallEnd};

use crate::routers::grpc::regular::symphony::testing::{assign, constraint, *};

fn read_pieces(
    format: Format,
    prompt: &str,
    pieces: &[&str],
    finish: EngineFinish,
) -> Vec<Event<'static>> {
    let assignment = Assignment {
        format: Arc::new(format),
        prompt: prompt.to_string(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let mut all: Vec<Event<'static>> = Vec::new();
    let mut events = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
    all.extend(events.into_owned().drain());
    for piece in pieces {
        let mut delta = Delta::default();
        let mut events = Events::new();
        reader
            .tail((*piece).to_string(), &mut delta, &mut events)
            .expect("read");
        all.extend(events.into_owned().drain());
    }
    let mut events = Events::new();
    reader.end(finish, who(), &mut events).expect("ended");
    all.extend(events.into_owned().drain());
    all
}

fn newlines(count: usize) -> Vec<&'static str> {
    vec!["\n"; count]
}

fn content_events(events: &[Event<'_>]) -> (Vec<String>, bool) {
    let contents = events
        .iter()
        .filter_map(|event| match event {
            Event::Content(text) => Some(text.text.to_string()),
            _ => None,
        })
        .collect();
    let finish_last = matches!(events.last(), Some(Event::Finish { .. }));
    (contents, finish_last)
}

#[test]
fn an_output_of_whitespace_alone_goes_out_as_one_content_event_before_the_finish() {
    use symphony::{
        formats::{minimax_m3, qwen3},
        tagged::{Placement, Spelling},
        CallSyntax,
    };
    let pieces: Vec<&str> = std::iter::once("</mm:think>")
        .chain(newlines(300))
        .collect();
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &pieces, EngineFinish::Length);
    let (contents, finish_last) = content_events(&events);
    assert_eq!(contents, vec!["\n".repeat(300)], "{events:?}");
    assert!(finish_last, "{events:?}");
    assert!(events
        .iter()
        .all(|event| !matches!(event, Event::Reasoning(_))));
    let tagged = qwen3(CallSyntax::Tagged(Spelling::Json, Placement::OwnLine));
    let pieces: Vec<&str> = std::iter::once("</think>").chain(newlines(300)).collect();
    let events = read_pieces(
        tagged,
        "<|im_start|>assistant\n<think>\n",
        &pieces,
        EngineFinish::Length,
    );
    let (contents, finish_last) = content_events(&events);
    assert_eq!(contents, vec!["\n".repeat(300)], "{events:?}");
    assert!(finish_last, "{events:?}");
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &newlines(3), EngineFinish::Stop);
    assert_eq!(content_events(&events).0, vec!["\n\n\n"]);
}

#[test]
fn a_whole_chat_message_of_whitespace_alone_has_no_content_and_counts_as_empty() {
    use symphony::{adapt::chat::message, formats::minimax_m3};
    let scrape = rendered(|| {
        let events = read_pieces(minimax_m3(), "]~b]ai\n", &newlines(3), EngineFinish::Stop);
        assert_eq!(content_events(&events).0, vec!["\n\n\n"]);
        let choice = message(0, &events);
        assert_eq!(choice.message.content, None, "{events:?}");
        assert!(choice.message.tool_calls.is_none());
        assert!(choice.message.reasoning_content.is_none());
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
    });
    let outputs = line_with(
        &scrape,
        "smg_symphony_outputs_total",
        &["table=\"minimax_m3\"", "outcome=\"empty\""],
    )
    .expect("the outputs counter");
    assert!(outputs.ends_with(" 1"), "{outputs}");
}

#[test]
fn a_thought_ahead_of_a_json_answer_is_content_on_a_prompt_that_closed_the_thought() {
    use symphony::formats::minimax_m3;
    let answer = r#"{"city": "Paris"}"#;
    let thought_first = format!("<mm:think>The capital.</mm:think>{answer}");
    for json_answer in [false, true] {
        let content = |output: &str| {
            let assignment = Assignment {
                format: Arc::new(minimax_m3()),
                prompt: "]~b]user\nhi[e~[\n]~b]ai\n</mm:think>".to_string(),
                forbids_calls: Forbids::Nothing,
                past_the_end: false,
                forcing: None,
                opener: None,
                forced_ids: None,
                json_answer,
                fold_reasoning: false,
                span: Span::none(),
                marked: Some(Arc::default()),
            };
            let mut all: Vec<Event<'static>> = Vec::new();
            let mut events = Events::new();
            let mut reader =
                Reader::new(&assignment, Arc::default(), &mut events).expect("a reader");
            all.extend(events.into_owned().drain());
            let mut delta = Delta::default();
            let mut events = Events::new();
            reader
                .tail(output.to_string(), &mut delta, &mut events)
                .expect("read");
            all.extend(events.into_owned().drain());
            let mut events = Events::new();
            reader
                .end(EngineFinish::Stop, who(), &mut events)
                .expect("ended");
            all.extend(events.into_owned().drain());
            content_of(&all)
        };
        assert_eq!(content(answer), answer, "held to JSON: {json_answer}");
        let read = content(&thought_first);
        assert!(
            read.contains("The capital."),
            "held to JSON: {json_answer}: {read}"
        );
        assert!(
            serde_json::from_str::<Value>(&read).is_err(),
            "held to JSON: {json_answer}: {read}"
        );
    }
}

#[test]
fn whitespace_before_text_or_a_call_is_the_templates_and_goes_out_once_at_most() {
    use symphony::formats::minimax_m3;
    let pieces = ["</mm:think>", "\n", "\n", "Hello"];
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &pieces, EngineFinish::Stop);
    assert_eq!(content_of(&events), "\n\nHello");
    assert_eq!(content_events(&events).0.len(), 1, "{events:?}");
    let pieces = [
        "</mm:think>\n]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"lookup\">",
        "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
    ];
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &pieces, EngineFinish::Stop);
    assert_eq!(content_of(&events), "");
    assert!(events
        .iter()
        .any(|event| matches!(event, Event::ToolCallStart { .. })));
    let events = read_pieces(
        minimax_m3(),
        "]~b]ai\n",
        &["]<]minimax[>["; 5],
        EngineFinish::Length,
    );
    assert_eq!(content_of(&events), "");
    let pieces: Vec<&str> = std::iter::once("<mm:think>").chain(newlines(4)).collect();
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &pieces, EngineFinish::Length);
    assert_eq!(content_of(&events), "");
    let reasoning: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Reasoning(text) => Some(&*text.text),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "\n\n\n\n");
}

const GLM_PROMPT: &str = "<|assistant|><think>";

#[test]
fn an_answer_of_a_refused_call_block_alone_goes_out_as_its_bytes_before_the_finish() {
    use symphony::{adapt::chat::message, formats::glm};
    let scrape = rendered(|| {
        let pieces = [
            "plan</think>",
            "<tool_call>",
            "get_stock_info(company=",
            "\"Apple\")",
            "</tool_call>",
        ];
        let events = read_pieces(glm(), GLM_PROMPT, &pieces, EngineFinish::Stop);
        let (contents, finish_last) = content_events(&events);
        assert_eq!(
            contents,
            vec!["<tool_call>get_stock_info(company=\"Apple\")</tool_call>"],
            "{events:?}"
        );
        assert!(finish_last, "{events:?}");
        assert!(events
            .iter()
            .all(|event| !matches!(event, Event::ToolCallStart { .. })));
        let choice = message(0, &events);
        assert_eq!(
            choice.message.content.as_deref(),
            Some("<tool_call>get_stock_info(company=\"Apple\")</tool_call>")
        );
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan"));
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        let pieces = [
            "</think><tool_call>searchHotels(location=\"San Diego\")",
            "<tool_call>searchHotels(location=\"San",
            " Diego\")",
        ];
        let events = read_pieces(glm(), GLM_PROMPT, &pieces, EngineFinish::Length);
        let (contents, finish_last) = content_events(&events);
        assert_eq!(
            contents,
            vec!["<tool_call>searchHotels(location=\"San Diego\")<tool_call>searchHotels(location=\"San Diego\")"],
            "{events:?}"
        );
        assert!(finish_last, "{events:?}");
    });
    let outputs = line_with(
        &scrape,
        "smg_symphony_outputs_total",
        &["table=\"glm\"", "outcome=\"malformed\""],
    )
    .expect("the outputs counter");
    assert!(outputs.ends_with(" 2"), "{outputs}");
    let reason = line_with(
        &scrape,
        "smg_symphony_malformed_total",
        &["table=\"glm\"", "reason=\"text_where_the_name_should_be\""],
    )
    .expect("the reason counter");
    assert!(reason.ends_with(" 2"), "{reason}");
    assert!(
        line_with(
            &scrape,
            "smg_symphony_outputs_total",
            &["table=\"glm\"", "outcome=\"empty\""]
        )
        .is_none(),
        "{scrape}"
    );
}

#[test]
fn a_call_nested_past_the_bound_reaches_the_client_as_no_whole_call_and_counts_as_malformed() {
    use symphony::{adapt::chat::message, formats::minimax_m3, json::PartialJson};
    let levels = PartialJson::DEFAULT_MAX_DEPTH + 1;
    let body = format!("{}1{}", "<d>".repeat(levels), "</d>".repeat(levels))
        .replace('<', "]<]minimax[>[<");
    let output = format!(
        "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"lookup\">{body}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
    );
    let scrape = rendered(|| {
        let events = read_pieces(minimax_m3(), "]~b]ai\n", &[&output], EngineFinish::Stop);
        let choice = message(0, &events);
        let calls = choice.message.tool_calls.expect("the call");
        assert_eq!(calls.len(), 1, "{events:?}");
        assert_eq!(calls[0].function.name, "lookup");
        let arguments = calls[0].function.arguments.as_deref().expect("arguments");
        assert_eq!(
            arguments,
            format!(
                "{{{}",
                "\"d\": {".repeat(PartialJson::DEFAULT_MAX_DEPTH - 1)
            )
        );
        assert!(
            serde_json::from_str::<Value>(arguments).is_err(),
            "{arguments} reads as a whole value"
        );
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
    });
    let outputs = line_with(
        &scrape,
        "smg_symphony_outputs_total",
        &["table=\"minimax_m3\"", "outcome=\"malformed\""],
    )
    .expect("the outputs counter");
    assert!(outputs.ends_with(" 1"), "{outputs}");
    let reason = line_with(
        &scrape,
        "smg_symphony_malformed_total",
        &["table=\"minimax_m3\"", "reason=\"invalid_arguments\""],
    )
    .expect("the reason counter");
    assert!(reason.ends_with(" 1"), "{reason}");
}

#[test]
fn two_refused_blocks_go_out_as_the_outputs_own_slice() {
    use symphony::{adapt::chat::message, formats::glm};
    let output = "</think><tool_call>a(x=1)</tool_call>\n<tool_call>b(y=2)</tool_call>";
    let released = "<tool_call>a(x=1)</tool_call>\n<tool_call>b(y=2)</tool_call>";
    let cuts: [&[&str]; 3] = [
        &[output],
        &[
            "</think>",
            "<tool_call>",
            "a(x=1)",
            "</tool_call>",
            "\n",
            "<tool_",
            "call>b(y=2)",
            "</tool_call>",
        ],
        &[
            "</think><tool_call>a(x=1)</tool_call>\n",
            "<tool_call>b(y=2)</tool_call>",
        ],
    ];
    for pieces in cuts {
        let events = read_pieces(glm(), GLM_PROMPT, pieces, EngineFinish::Stop);
        let (contents, finish_last) = content_events(&events);
        assert_eq!(contents, vec![released], "{pieces:?}: {events:?}");
        assert!(finish_last, "{events:?}");
        let choice = message(0, &events);
        assert_eq!(choice.message.content.as_deref(), Some(released));
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
    }
    let events = read_pieces(glm(), GLM_PROMPT, &[output, "\n"], EngineFinish::Stop);
    assert_eq!(content_events(&events).0, vec![released], "{events:?}");
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &["</think><tool_call>a(x=1)</tool_call><think>more</think><tool_call>b(y=2)</tool_call>"],
        EngineFinish::Stop,
    );
    assert_eq!(
        content_events(&events).0,
        vec!["<tool_call>a(x=1)</tool_call><tool_call>b(y=2)</tool_call>"],
        "{events:?}"
    );
    let reasoning: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Reasoning(text) => Some(&*text.text),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "more");
}

#[test]
fn a_nameless_block_goes_out_from_its_opener_with_its_newlines() {
    use symphony::formats::glm;
    let output = concat!(
        "plan</think><tool_call>\n<arg_key>city</arg_key>\n",
        "<arg_value>Paris</arg_value>\n</tool_call>"
    );
    let released = concat!(
        "<tool_call>\n<arg_key>city</arg_key>\n",
        "<arg_value>Paris</arg_value>\n</tool_call>"
    );
    let cuts: [&[&str]; 3] = [
        &[output],
        &[
            "plan</think><tool_call>",
            "\n",
            "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
        ],
        &[
            "plan</think>",
            "<tool_call>\n<arg_key>",
            "city</arg_key>\n",
            "<arg_value>Paris</arg_value>",
            "\n</tool_call>",
        ],
    ];
    for pieces in cuts {
        let events = read_pieces(glm(), GLM_PROMPT, pieces, EngineFinish::Stop);
        let (contents, finish_last) = content_events(&events);
        assert_eq!(contents, vec![released], "{pieces:?}: {events:?}");
        assert!(finish_last, "{events:?}");
    }
}

const GLM4_PROMPT: &str = "<|assistant|>";

#[test]
fn the_templates_newlines_around_a_refused_block_stay_the_templates() {
    use symphony::{
        adapt::chat::message,
        formats::{glm4, ling},
    };
    let released = "<tool_call>get_stock_info(company=\"Apple\")</tool_call>";
    let scrape = rendered(|| {
        let pieces = [
            "\n<think>plan</think>",
            "\n",
            "<tool_call>",
            "get_stock_info(company=",
            "\"Apple\")",
            "</tool_call>",
        ];
        let events = read_pieces(glm4(), GLM4_PROMPT, &pieces, EngineFinish::Stop);
        let (contents, finish_last) = content_events(&events);
        assert_eq!(contents, vec![released], "{events:?}");
        assert!(finish_last, "{events:?}");
        let choice = message(0, &events);
        assert_eq!(choice.message.content.as_deref(), Some(released));
        assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan"));
        assert!(choice.message.tool_calls.is_none());
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        let pieces = [
            "plan</think>\n",
            "<tool_call>get_weather(city=\"Paris\")</tool_call>",
            "\n",
        ];
        let events = read_pieces(ling(), "<think>\n", &pieces, EngineFinish::Stop);
        assert_eq!(
            content_events(&events).0,
            vec!["<tool_call>get_weather(city=\"Paris\")</tool_call>"],
            "{events:?}"
        );
    });
    for table in ["glm4", "ling"] {
        let label = format!("table=\"{table}\"");
        let outputs = line_with(
            &scrape,
            "smg_symphony_outputs_total",
            &[&label, "outcome=\"malformed\""],
        )
        .expect("the outputs counter");
        assert!(outputs.ends_with(" 1"), "{outputs}");
        assert!(
            line_with(
                &scrape,
                "smg_symphony_outputs_total",
                &[&label, "outcome=\"empty\""]
            )
            .is_none(),
            "{scrape}"
        );
    }
}

#[test]
fn a_refused_block_after_the_text_goes_out_after_it_before_the_finish() {
    use symphony::{
        adapt::chat::message,
        formats::{glm, glm4, ling},
    };
    let text = "I'll place both orders for you.";
    let block = "<tool_call>whole_foods_order(location=\"downtown\")</tool_call>";
    let answer = format!("{text}{block}");
    let scrape = rendered(|| {
        let cuts: [&[&str]; 3] = [
            &["plan</think>I'll place both orders for you.<tool_call>whole_foods_order(location=\"downtown\")</tool_call>"],
            &[
                "plan</think>",
                "I'll place both ",
                "orders for you.",
                "<tool_call>",
                "whole_foods_order(location=",
                "\"downtown\")",
                "</tool_call>",
            ],
            &[
                "plan</think>I'll place both orders for you.<tool_",
                "call>whole_foods_order(location=\"downtown\")</tool_call>",
            ],
        ];
        for pieces in cuts {
            let events = read_pieces(glm(), GLM_PROMPT, pieces, EngineFinish::Stop);
            let (contents, finish_last) = content_events(&events);
            assert_eq!(contents.concat(), answer, "{pieces:?}: {events:?}");
            assert_eq!(
                contents.last().map(String::as_str),
                Some(block),
                "{pieces:?}: {events:?}"
            );
            assert!(finish_last, "{events:?}");
            assert!(events
                .iter()
                .all(|event| !matches!(event, Event::ToolCallStart { .. })));
            let choice = message(0, &events);
            assert_eq!(choice.message.content.as_deref(), Some(answer.as_str()));
            assert!(choice.message.tool_calls.is_none());
            assert_eq!(choice.message.reasoning_content.as_deref(), Some("plan"));
            assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        }
        let events = read_pieces(
            glm(),
            GLM_PROMPT,
            &[
                "plan</think>Let me look:<tool_call>Read(file_path=\"x",
                "yz",
            ],
            EngineFinish::Length,
        );
        assert_eq!(
            content_events(&events).0,
            vec!["Let me look:", "<tool_call>Read(file_path=\"xyz"],
            "{events:?}"
        );
        let events = read_pieces(
            glm(),
            GLM_PROMPT,
            &[
                "</think>Both:",
                "<tool_call>a(x=1)</tool_call>\n<tool_call>b(y=2)</tool_call>",
            ],
            EngineFinish::Stop,
        );
        assert_eq!(
            content_events(&events).0,
            vec![
                "Both:",
                "<tool_call>a(x=1)</tool_call>\n<tool_call>b(y=2)</tool_call>"
            ],
            "{events:?}"
        );
        let events = read_pieces(
            glm(),
            GLM_PROMPT,
            &[
                "</think><tool_call>a(x=1)</tool_call>",
                "Sorry.",
                "<tool_call>b(y=2)</tool_call>",
            ],
            EngineFinish::Stop,
        );
        assert_eq!(
            content_events(&events).0,
            vec!["Sorry.", "<tool_call>b(y=2)</tool_call>"],
            "{events:?}"
        );
        let block = "<tool_call>get_weather(city=\"Paris\")</tool_call>";
        let pieces = ["\n<think>plan</think>\nI'll check.", block];
        let events = read_pieces(glm4(), GLM4_PROMPT, &pieces, EngineFinish::Stop);
        let (contents, finish_last) = content_events(&events);
        assert!(
            contents.concat().ends_with(&format!("I'll check.{block}")),
            "{events:?}"
        );
        assert_eq!(
            contents.last().map(String::as_str),
            Some(block),
            "{events:?}"
        );
        assert!(finish_last, "{events:?}");
        let pieces = ["plan</think>\nI'll check.", block, "\n"];
        let events = read_pieces(ling(), "<think>\n", &pieces, EngineFinish::Stop);
        let (contents, finish_last) = content_events(&events);
        assert!(
            contents.concat().ends_with(&format!("I'll check.{block}")),
            "{events:?}"
        );
        assert_eq!(
            contents.last().map(String::as_str),
            Some(block),
            "{events:?}"
        );
        assert!(finish_last, "{events:?}");
    });
    for (table, count) in [("glm", " 6"), ("glm4", " 1"), ("ling", " 1")] {
        let label = format!("table=\"{table}\"");
        let outputs = line_with(
            &scrape,
            "smg_symphony_outputs_total",
            &[&label, "outcome=\"malformed\""],
        )
        .expect("the outputs counter");
        assert!(outputs.ends_with(count), "{outputs}");
        assert!(
            line_with(
                &scrape,
                "smg_symphony_outputs_total",
                &[&label, "outcome=\"empty\""]
            )
            .is_none(),
            "{scrape}"
        );
    }
}

#[test]
fn a_refused_block_that_text_or_a_call_follows_stays_dropped() {
    use symphony::formats::glm;
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &[
            "</think><tool_call>Read(file_path=\"x\")</tool_call>",
            "Sorry, no tool for that.",
        ],
        EngineFinish::Stop,
    );
    assert_eq!(
        content_events(&events).0,
        vec!["Sorry, no tool for that."],
        "{events:?}"
    );
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &[
            "</think><tool_call>a(x=1)</tool_call>\n<tool_call>b(y=2)</tool_call>",
            "Sorry, no tool for that.",
        ],
        EngineFinish::Stop,
    );
    assert_eq!(
        content_events(&events).0,
        vec!["Sorry, no tool for that."],
        "{events:?}"
    );
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &[
            "</think>Let me look:<tool_call>Read(file_path=\"x\")</tool_call>",
            "Sorry, no tool for that.",
        ],
        EngineFinish::Stop,
    );
    assert_eq!(
        content_events(&events).0,
        vec!["Let me look:", "Sorry, no tool for that."],
        "{events:?}"
    );
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &["</think><tool_call>modify text with tool call<tool_call>lookup<arg_key>q</arg_key><arg_value>1</arg_value></tool_call>"],
        EngineFinish::Stop,
    );
    assert_eq!(content_of(&events), "", "{events:?}");
    assert!(events
        .iter()
        .any(|event| matches!(event, Event::ToolCallStart { name, .. } if name == "lookup")));
    assert!(matches!(
        events.last(),
        Some(Event::Finish { tool_calls: 1, .. })
    ));
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &["</think>Let me look:<tool_call>Read(file_path=\"x\")</tool_call><tool_call>lookup<arg_key>q</arg_key><arg_value>1</arg_value></tool_call>"],
        EngineFinish::Stop,
    );
    assert_eq!(content_of(&events), "Let me look:", "{events:?}");
    assert!(matches!(
        events.last(),
        Some(Event::Finish { tool_calls: 1, .. })
    ));
    let events = read_pieces(
        glm(),
        GLM_PROMPT,
        &[
            "</think><tool_call>lookup<arg_key>q</arg_key><arg_value>1</arg_value></tool_call>",
            "<tool_call>Read(file_path=\"x\")</tool_call>",
        ],
        EngineFinish::Stop,
    );
    assert_eq!(content_of(&events), "", "{events:?}");
    assert!(matches!(
        events.last(),
        Some(Event::Finish { tool_calls: 1, .. })
    ));
}

#[test]
fn a_request_without_tools_is_read_by_every_table_and_its_calls_are_content() {
    let json = names(Some("json"), None);
    let without = request(json!({}));
    let assigned = assign(&json, &without, None, PROMPT);
    assert_eq!(assigned.format.name(), "json");
    assert_eq!(assigned.format.call_syntax(), None);
    let declared = serde_json::to_value(tools()).expect("tools");
    let with = request(json!({"tools": declared}));
    let assigned = assign(&json, &with, None, PROMPT);
    assert!(assigned.format.call_syntax().is_some());
    let xlam = request(json!({"model": "Salesforce/Llama-xLAM-2-8b-fc-r"}));
    let by_registry = assign(&ModelNames::default(), &xlam, None, PROMPT);
    assert_eq!(by_registry.format.name(), "xlam");
    assert_eq!(by_registry.format.call_syntax(), None);
    for named in ["inkling", "llama_nemotron"] {
        let assigned = assign(&names(Some(named), None), &without, None, PROMPT);
        assert_eq!(assigned.format.name(), named);
        assert_eq!(assigned.format.call_syntax(), None);
    }
}

#[test]
fn explicit_names_win_over_the_registry() {
    let unknown = request(json!({"model": "unknown"}));
    let ling = names(Some("ling"), Some("ling"));
    let assigned = assign(&ling, &unknown, None, PROMPT);
    assert_eq!(assigned.format.name(), "ling");
    let with_tools = request(json!({"model": "unknown", "tools": tools()}));
    for (tool, reasoning, table) in [
        ("sarashina", "deepseek_v3", Table::Sarashina),
        ("qwen3_tagged", "qwen3", Table::Qwen3Tagged),
        ("glm", "glm4", Table::Glm),
    ] {
        let selectors = pair(Some(tool), Some(reasoning));
        for names in [
            ModelNames::labeled(selectors.clone()),
            ModelNames::flagged(&selectors),
        ] {
            let assigned = assign(&names, &with_tools, None, PROMPT);
            assert!(
                Arc::ptr_eq(&assigned.format, &table.shared()),
                "{tool} / {reasoning}"
            );
        }
    }
    let reasoning_only = names(None, Some("deepseek_v3"));
    let assigned = assign(&reasoning_only, &unknown, None, PROMPT);
    assert_eq!(assigned.format.name(), "deepseek_v3");
    let kimi = names(Some("kimi_k3"), None);
    let assigned = assign(&kimi, &request(json!({})), None, PROMPT);
    assert_eq!(assigned.format.name(), "kimi_k3");
    assert_eq!(
        assigned.prompt, PROMPT,
        "no Kimi opener in a Qwen prompt: the whole replays"
    );
    let exaone = request(json!({"model": "LGAI-EXAONE/K-EXAONE-236B-A23B"}));
    let prompt = "<|user|>hi<|endofturn|><|assistant|>\n<think>\n";
    let qwen3 = names(Some("qwen3"), Some("qwen3"));
    let by_name = assign(&qwen3, &exaone, None, prompt);
    let by_registry = assign(&ModelNames::default(), &exaone, None, prompt);
    assert_eq!(by_name.prompt, "<|assistant|>\n<think>\n");
    assert_eq!(by_registry.prompt, "<|assistant|>\n<think>\n");
}

fn table_of(request: &ChatCompletionRequest) -> Arc<Format> {
    reads(&ModelNames::default(), &request.model, &templates())
        .expect("read")
        .expect("a table")
}

fn assigned_format(request: &ChatCompletionRequest) -> Arc<Format> {
    assign(&ModelNames::default(), request, None, PROMPT).format
}

#[test]
fn the_requests_asks_take_a_variant_of_the_table_and_do_not_switch_the_reader() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let kept =
        request(json!({"tools": declared, "tool_choice": "required", "separate_reasoning": false}));
    assert_eq!(
        *assigned_format(&kept),
        Arc::unwrap_or_clone(table_of(&kept)).without_reasoning()
    );
    assert!(constraint(&ModelNames::default(), &kept, &tools(), false).is_some());
    let no_calls = request(json!({"tool_choice": "none"}));
    assert_eq!(
        *assigned_format(&no_calls),
        Arc::unwrap_or_clone(table_of(&no_calls)).without_calls()
    );
    assert!(constraint(&ModelNames::default(), &no_calls, &tools(), false).is_none());
    let neither = request(json!({"separate_reasoning": false}));
    assert_eq!(
        *assigned_format(&neither),
        Arc::unwrap_or_clone(table_of(&neither))
            .without_calls()
            .without_reasoning()
    );
    let both = request(json!({"tools": declared}));
    assert_eq!(assigned_format(&both), table_of(&both));
}

#[test]
fn the_calls_stay_where_the_table_reads_them_without_tools() {
    let undeclared = request(json!({"messages": retry_messages()}));
    let refused = request(json!({"messages": retry_messages(), "tool_choice": "none"}));
    let provider = ProviderProfile::for_model(&undeclared.model);
    assert!(!scans_for_tool_calls_for(&undeclared, provider, false));
    assert!(scans_for_tool_calls_for(&undeclared, provider, true));
    let assigned = |table: &Format, asks: Asks<'_>| {
        assign_for(
            Reading(Arc::new(table.clone()), false),
            asks,
            None,
            PROMPT,
            provider,
            || GrammarStart::Unknown,
        )
    };
    let read = |table: &Format, calls: bool, asks: Asks<'_>| {
        let table = if calls {
            table.clone()
        } else {
            table.clone().without_calls()
        };
        if asks.no_reasoning() {
            table.without_reasoning()
        } else {
            table
        }
    };
    let own = ::symphony::formats::gpt_oss();
    assert!(own.reads_calls_without_tools());
    let kept = assigned(&own, Asks::Chat(&undeclared));
    assert_eq!(*kept.format, read(&own, true, Asks::Chat(&undeclared)));
    assert_eq!(kept.forbids_calls, Forbids::Nothing);
    let forbidden = assigned(&own, Asks::Chat(&refused));
    assert_eq!(
        *forbidden.format,
        read(&own, true, Asks::Chat(&refused)),
        "none keeps the calls the table reads; the reader drops them"
    );
    assert_eq!(forbidden.forbids_calls, Forbids::Every);
    let other = Table::Qwen3.format();
    assert!(!other.reads_calls_without_tools());
    assert_eq!(
        *assigned(&other, Asks::Chat(&undeclared)).format,
        read(&other, false, Asks::Chat(&undeclared)),
        "a table that reads calls only with tools"
    );
}

#[test]
fn the_calls_stay_wherever_the_legacy_path_runs_a_tool_parser() {
    let retry = request(json!({"model": "MiniMax-M3", "messages": retry_messages()}));
    assert!(scans_for_tool_calls_for(
        &retry,
        ProviderProfile::for_model(&retry.model),
        false
    ));
    assert_eq!(
        assigned_format(&retry),
        table_of(&retry),
        "the provider reads calls without tools"
    );
    let refused = request(json!({
        "model": "MiniMax-M3", "messages": retry_messages(), "tool_choice": "none"
    }));
    let forbidden = assign(&ModelNames::default(), &refused, None, PROMPT);
    assert_eq!(
        forbidden.format,
        table_of(&refused),
        "none keeps the calls the provider reads; the reader drops them"
    );
    assert_eq!(forbidden.forbids_calls, Forbids::Every);
    let declared_none = request(json!({"tools": []}));
    assert!(scans_for_tool_calls_for(
        &declared_none,
        ProviderProfile::for_model(&declared_none.model),
        false
    ));
    assert_eq!(
        assigned_format(&declared_none),
        table_of(&declared_none),
        "an empty list is a declaration"
    );
    let undeclared = request(json!({"messages": retry_messages()}));
    assert!(!scans_for_tool_calls_for(
        &undeclared,
        ProviderProfile::for_model(&undeclared.model),
        false
    ));
    assert_eq!(
        *assigned_format(&undeclared),
        Arc::unwrap_or_clone(table_of(&undeclared)).without_calls(),
        "a provider that reads calls only with tools"
    );
    let messages = |extra: Value| {
        super::assign(
            &ModelNames::default(),
            Asks::for_messages(&message_request(extra), false),
            None,
            PROMPT,
            &templates(),
        )
        .expect("read")
        .format
    };
    assert!(messages(json!({"tools": []})).call_syntax().is_some());
    assert_eq!(messages(json!({})).call_syntax(), None);
}

#[test]
fn a_request_held_to_a_json_answer_assigns_a_reader_that_knows_it() {
    let chat =
        |extra: Value| assign(&ModelNames::default(), &request(extra), None, PROMPT).json_answer;
    assert!(chat(json!({"response_format": {"type": "json_object"}})));
    assert!(chat(json!({"response_format": {
        "type": "json_schema",
        "json_schema": {"name": "city", "schema": {"type": "object"}},
    }})));
    assert!(!chat(json!({"response_format": {"type": "text"}})));
    assert!(!chat(json!({})));
    let messages = |extra: Value| {
        super::assign(
            &ModelNames::default(),
            Asks::for_messages(&message_request(extra), false),
            None,
            PROMPT,
            &templates(),
        )
        .expect("read")
        .json_answer
    };
    assert!(messages(json!({"output_config": {
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }})));
    assert!(!messages(json!({})));
}

#[test]
fn a_request_that_ignores_the_end_assigns_a_reader_that_knows_it() {
    let forced = assign(
        &ModelNames::default(),
        &request(json!({"ignore_eos": true})),
        None,
        PROMPT,
    );
    assert!(forced.past_the_end);
    assert_eq!(forced.format.name(), "qwen3");
    let plain = assign(&ModelNames::default(), &request(json!({})), None, PROMPT);
    assert!(!plain.past_the_end);
    let messages = super::assign(
        &ModelNames::default(),
        Asks::for_messages(&message_request(json!({})), false),
        None,
        PROMPT,
        &templates(),
    )
    .expect("read");
    assert!(!messages.past_the_end);
}

#[test]
fn a_framing_table_streams_post_eot_text_when_past_the_end() {
    let prompt = "<|start|>assistant";
    let pieces = [
        " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Sunny.<|eot|>",
        "<|start|>user<|message|>Continued under ignore_eos",
    ];
    let run = |past_the_end: bool| -> String {
        let assignment = Assignment {
            format: Table::MuseSpark.shared(),
            prompt: prompt.to_string(),
            past_the_end,
            ..Assignment::plain()
        };
        let mut all: Vec<Event<'static>> = Vec::new();
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("reader");
        all.extend(events.into_owned().drain());
        for piece in pieces {
            let mut delta = Delta::default();
            let mut events = Events::new();
            reader
                .tail(piece.to_string(), &mut delta, &mut events)
                .expect("read");
            all.extend(events.into_owned().drain());
        }
        let mut events = Events::new();
        reader
            .end(EngineFinish::Length, who(), &mut events)
            .expect("end");
        all.extend(events.into_owned().drain());
        all.iter()
            .filter_map(|event| match event {
                Event::Content(text) => Some(text.text.as_ref()),
                _ => None,
            })
            .collect()
    };

    assert_eq!(run(false), "Sunny.");
    assert_eq!(
        run(true),
        "Sunny.<|start|>user<|message|>Continued under ignore_eos"
    );
}

#[test]
fn a_known_model_is_assigned_its_table_and_the_prompts_replay() {
    let assignment = assign(&ModelNames::default(), &request(json!({})), None, PROMPT);
    assert_eq!(assignment.format.name(), "qwen3");
    assert_eq!(assignment.prompt, "<|im_start|>assistant\n<think>\n");
}

#[test]
fn an_unknown_model_reads_plain_and_a_json_schema_constrains_its_answer() {
    let plain = assign(
        &ModelNames::default(),
        &request(json!({"model":"unknown"})),
        None,
        PROMPT,
    );
    assert_eq!(plain.format.name(), "plain");
    let schema = ("json_schema".to_string(), "{}".to_string());
    let answer = assign(
        &ModelNames::default(),
        &request(json!({})),
        Some(&schema),
        PROMPT,
    );
    assert_eq!(
        *answer.format,
        (*table_of(&request(json!({})))).clone().without_calls()
    );
    assert_eq!(answer.forcing, None);
    let tag = ("structural_tag".to_string(), "{}".to_string());
    assert!(assign(
        &ModelNames::default(),
        &request(json!({})),
        Some(&tag),
        PROMPT
    )
    .format
    .call_syntax()
    .is_none());
}

fn forced_under_the_schema() -> [(Value, Option<&'static str>, ForcedCall, &'static str); 2] {
    [
        (
            json!({"type": "function", "function": {"name": "lookup"}}),
            Some("lookup"),
            ForcedCall::Arguments,
            r#"plan</think>{"q": 1}"#,
        ),
        (
            json!("required"),
            None,
            ForcedCall::List,
            r#"plan</think>[{"name": "lookup", "parameters": {"q": 1}}]"#,
        ),
    ]
}

fn thought_of(events: &[Event<'_>]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Reasoning(text) => Some(&*text.text),
            _ => None,
        })
        .collect()
}

#[test]
fn a_forced_call_under_the_schema_keeps_the_thought_the_models_table_reads() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    for (choice, forcing, _, output) in forced_under_the_schema() {
        let forced = request(json!({
            "tools": declared.clone(), "tool_choice": choice, "separate_reasoning": true,
        }));
        let assignment = assign(&ModelNames::default(), &forced, Some(&schema), PROMPT);
        assert_eq!(assignment.table(), "qwen3");
        assert_eq!(assignment.forcing.as_deref(), forcing);
        let mut replayed = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
        let events = read_tail(&mut reader, output);
        assert_eq!(thought_of(&events), "plan", "{events:?}");
        assert_eq!(content_of(&events), "", "{events:?}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::Malformed { .. })),
            "{events:?}"
        );
        assert_eq!(
            calls_of(&events),
            vec![("lookup".to_string(), json!({"q": 1}))],
            "{events:?}"
        );
    }
}

fn schema_of(forced: &ChatCompletionRequest, tools: &[Tool]) -> (String, String) {
    let schema = if matches!(
        forced.tool_choice.as_ref(),
        Some(ToolChoice::Function { .. })
    ) {
        tools[0].function.parameters_schema().to_string()
    } else {
        required_calls_schema(tools).unwrap().to_string()
    };
    ("json_schema".to_owned(), schema)
}

fn forced_reading(
    forced: &ChatCompletionRequest,
    schema: &(String, String),
    tools: &[Tool],
    start: GrammarStart,
    pieces: &[&str],
) -> (String, String, Vec<(String, Value)>) {
    let events = forced_events(forced, schema, tools, start, pieces);
    (thought_of(&events), content_of(&events), calls_of(&events))
}

fn forced_events(
    forced: &ChatCompletionRequest,
    schema: &(String, String),
    tools: &[Tool],
    start: GrammarStart,
    pieces: &[&str],
) -> Vec<Event<'static>> {
    let assignment = assign_for(
        Reading(Table::Qwen3.shared(), false),
        Asks::Chat(forced),
        Some(schema),
        PROMPT,
        ProviderProfile::for_model(&forced.model),
        || start,
    );
    let mut replayed = Events::new();
    let mut reader =
        Reader::new(&assignment, tools.to_vec().into(), &mut replayed).expect("a reader");
    let mut events = replayed.into_owned().drain();
    let (last, earlier) = pieces.split_last().expect("a piece");
    for piece in earlier {
        let mut delta = Delta::default();
        let mut step = Events::new();
        reader
            .tail((*piece).to_string(), &mut delta, &mut step)
            .expect("read");
        events.extend(step.into_owned().drain());
    }
    events.extend(read_tail(&mut reader, last));
    events
}

fn forced_lookup(
    choice: &Value,
    separate_reasoning: bool,
) -> (ChatCompletionRequest, (String, String)) {
    let forced = request(json!({
        "tools": serde_json::to_value(tools()).expect("tools"), "tool_choice": choice,
        "separate_reasoning": separate_reasoning,
    }));
    let schema = schema_of(&forced, &tools());
    (forced, schema)
}

#[test]
fn a_forced_call_on_workers_that_do_not_say_starts_where_the_outputs_first_bytes_say() {
    let call = vec![("lookup".to_string(), json!({"q": 1}))];
    for (choice, forcing, _, thought_first) in forced_under_the_schema() {
        let (_, json_alone) = thought_first
            .split_once("</think>")
            .expect("a thought first");
        let spaced = format!("{}\n {}", &json_alone[..1], &json_alone[1..]);
        for separate_reasoning in [true, false] {
            let (forced, schema) = forced_lookup(&choice, separate_reasoning);
            let assignment = assign(&ModelNames::default(), &forced, Some(&schema), PROMPT);
            assert_eq!(assignment.prompt, "<|im_start|>assistant\n<think>\n");
            let opener = if forcing.is_some() { b'{' } else { b'[' };
            assert_eq!(assignment.opener, Some(opener));
            let mut replayed = Events::new();
            Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
            assert!(
                replayed.as_slice().is_empty(),
                "nothing is replayed before the output decides"
            );
            let read = |start: GrammarStart, pieces: &[&str]| {
                forced_reading(&forced, &schema, &tools(), start, pieces)
            };
            for (output, thought, known) in [
                (json_alone, "", GrammarStart::FirstToken),
                (spaced.as_str(), "", GrammarStart::FirstToken),
                (thought_first, "plan", GrammarStart::AfterReasoning),
            ] {
                let led = format!("\n {output}");
                let (first, rest) = output.split_at(1);
                for pieces in [
                    vec![output],
                    vec![led.as_str()],
                    vec!["\n ", output],
                    vec!["\n", " ", output],
                    vec![first, rest],
                    vec!["\n", first, rest],
                ] {
                    let case = format!("separated {separate_reasoning}, {pieces:?}");
                    let said = read(GrammarStart::Unknown, &pieces);
                    assert_eq!(
                        said,
                        read(known, &pieces),
                        "{case}: the reading of the start the first bytes name"
                    );
                    let (reasoning, content) = if separate_reasoning {
                        (thought, "")
                    } else {
                        ("", thought)
                    };
                    assert_eq!(
                        (said.0.trim(), said.1.trim()),
                        (reasoning, content),
                        "{case}"
                    );
                    assert_eq!(said.2, call, "{case}");
                }
            }
            let pieces = [&spaced[..1], &spaced[1..3], &spaced[3..]];
            let said = read(GrammarStart::Unknown, &pieces);
            assert_eq!(said, read(GrammarStart::FirstToken, &pieces), "{pieces:?}");
            assert_eq!(said.2, call, "{pieces:?}");
        }
    }
}

#[test]
fn a_thought_that_begins_with_the_jsons_opener_is_read_after_the_prompts_replay() {
    let call = vec![("lookup".to_string(), json!({"q": 1}))];
    for (choice, forcing, _, thought_first) in forced_under_the_schema() {
        let (_, json_alone) = thought_first
            .split_once("</think>")
            .expect("a thought first");
        let thoughts: [&str; 6] = if forcing.is_some() {
            [
                "{thinking} plan",
                "{ plan",
                "{\n1. plan",
                "{{ plan",
                "{[ plan",
                r#"{{"draft": 1}} plan"#,
            ]
        } else {
            [
                "[analysis] plan",
                "[ plan",
                "[\n1. plan",
                "[[ plan",
                "[\" plan",
                r#"[[{"draft": 1}]] plan"#,
            ]
        };
        for separate_reasoning in [true, false] {
            let (forced, schema) = forced_lookup(&choice, separate_reasoning);
            for thought in thoughts {
                let output = format!("{thought}</think>{json_alone}");
                for cut in 0..4 {
                    let pieces = [&output[..cut], &output[cut..]];
                    let case = format!("separated {separate_reasoning}, {pieces:?}");
                    let said =
                        forced_reading(&forced, &schema, &tools(), GrammarStart::Unknown, &pieces);
                    assert_eq!(
                        said,
                        forced_reading(
                            &forced,
                            &schema,
                            &tools(),
                            GrammarStart::AfterReasoning,
                            &pieces
                        ),
                        "{case}: read as after the thought"
                    );
                    let (reasoning, content) = if separate_reasoning {
                        (thought, "")
                    } else {
                        ("", thought)
                    };
                    assert_eq!(
                        (said.0.trim(), said.1.trim()),
                        (reasoning, content),
                        "{case}"
                    );
                    assert_eq!(said.2, call, "{case}");
                }
            }
        }
    }
}

#[test]
fn the_json_alone_starts_in_the_call_whatever_the_json_writes_after_its_opener() {
    for (choice, forcing, _, _) in forced_under_the_schema() {
        let outputs: [&str; 5] = if forcing.is_some() {
            [r#"{"q": 1}"#, "{ \"q\": 1}", "{}", "{ }", "{\n}"]
        } else {
            [
                r#"[{"name": "lookup", "parameters": {"q": 1}}]"#,
                "[ {\"name\": \"lookup\", \"parameters\": {\"q\": 1}}]",
                "[]",
                "[ ]",
                "[\n]",
            ]
        };
        for separate_reasoning in [true, false] {
            let (forced, schema) = forced_lookup(&choice, separate_reasoning);
            for output in outputs {
                for cut in 0..=output.len() {
                    let pieces = [&output[..cut], &output[cut..]];
                    let case = format!("separated {separate_reasoning}, {pieces:?}");
                    let said =
                        forced_reading(&forced, &schema, &tools(), GrammarStart::Unknown, &pieces);
                    assert_eq!(
                        said,
                        forced_reading(
                            &forced,
                            &schema,
                            &tools(),
                            GrammarStart::FirstToken,
                            &pieces
                        ),
                        "{case}: read as from the first token"
                    );
                    assert_eq!(said.0, "", "{case}: no thought");
                }
            }
        }
    }
}

#[test]
fn a_named_call_not_held_to_an_object_starts_in_the_call_where_the_thought_is_kept() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let object = json!({"type": "object", "properties": {"q": {"type": "integer"}}});
    for (parameters, held_to_an_object, written) in [
        (Some(object), true, vec![json!({"q": 1}), json!({})]),
        (None, false, vec![json!({}), json!("Paris"), json!(null)]),
        (Some(json!({"type": "string"})), false, vec![json!("Paris")]),
        (
            Some(json!({"type": "integer"})),
            false,
            vec![json!(7), json!(-7)],
        ),
        (
            Some(json!({"type": "array", "items": {"type": "string"}})),
            false,
            vec![json!(["Paris"]), json!([])],
        ),
        (
            Some(json!({"type": ["object", "null"]})),
            false,
            vec![json!(null), json!({"q": 1})],
        ),
        (
            Some(json!({"properties": {"q": {"type": "integer"}}})),
            false,
            vec![json!(true), json!({"q": 1})],
        ),
        (
            Some(json!({"anyOf": [{"type": "object"}, {"type": "string"}]})),
            false,
            vec![json!("Paris"), json!({})],
        ),
    ] {
        let function = match &parameters {
            Some(parameters) => json!({"name": "lookup", "parameters": parameters}),
            None => json!({"name": "lookup"}),
        };
        let declared = json!([{"type": "function", "function": function}]);
        let tools: Vec<Tool> = serde_json::from_value(declared.clone()).expect("the tool");
        for separate_reasoning in [true, false] {
            let forced = request(json!({
                "tools": declared.clone(), "tool_choice": named.clone(),
                "separate_reasoning": separate_reasoning,
            }));
            let schema = schema_of(&forced, &tools);
            let case = format!("{}, separated {separate_reasoning}", schema.1);
            let assignment = assign(&ModelNames::default(), &forced, Some(&schema), PROMPT);
            if separate_reasoning || held_to_an_object {
                assert_eq!(assignment.opener, Some(b'{'), "{case}");
                assert_eq!(
                    assignment.prompt, "<|im_start|>assistant\n<think>\n",
                    "{case}"
                );
            } else {
                assert_eq!(assignment.opener, None, "{case}");
                assert_eq!(
                    assignment.prompt, "",
                    "{case}: the reader starts in the call"
                );
            }
            for arguments in &written {
                let output = arguments.to_string();
                let said =
                    forced_reading(&forced, &schema, &tools, GrammarStart::Unknown, &[&output]);
                if separate_reasoning && !output.starts_with('{') {
                    assert_eq!(
                        said,
                        forced_reading(
                            &forced,
                            &schema,
                            &tools,
                            GrammarStart::AfterReasoning,
                            &[&output]
                        ),
                        "{case}: {output}"
                    );
                    assert!(said.2.is_empty(), "{case}: {output}");
                } else {
                    let call = vec![("lookup".to_string(), arguments.clone())];
                    assert_eq!(
                        said,
                        (String::new(), String::new(), call),
                        "{case}: {output}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_schemas_root_holds_the_output_to_an_object_only_where_its_type_says_object() {
    for schema in [
        r#"{"type":"object"}"#,
        r#"{"type":"object","properties":{"type":{"type":"string"}}}"#,
        r#"{"properties":{"q":{}},"type":"object","required":["q"]}"#,
        r#" { "$defs" : {"a": {"type": "string"}}, "type" : "object" } "#,
    ] {
        assert!(holds_to_an_object(schema), "{schema}");
    }
    for schema in [
        "{}",
        r#"{"type":"string"}"#,
        r#"{"type":"array","minItems":1}"#,
        r#"{"type":["object","null"]}"#,
        r#"{"properties":{"type":{"type":"object"}}}"#,
        r##"{"$ref":"#/$defs/a","$defs":{"a":{"type":"object"}}}"##,
        r#"{"anyOf":[{"type":"object"},{"type":"string"}]}"#,
        r#"{"type":null}"#,
        "true",
        r#""object""#,
        r#"[{"type":"object"}]"#,
        "",
        r#"{"type":"object""#,
    ] {
        assert!(!holds_to_an_object(schema), "{schema}");
    }
}

#[test]
fn the_steps_held_before_the_start_is_decided_keep_each_tokens_span_at_its_place() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let (forced, schema) = forced_lookup(&named, true);
    let assignment = assign(&ModelNames::default(), &forced, Some(&schema), PROMPT);
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        llm_tokenizer::StopSequenceConfig::default(),
        false,
    );
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    for held in ['{', ' '] {
        let mut delta = Delta::default();
        let mut step = Events::new();
        reader
            .read(&mut decoder, &[u32::from(held)], &mut delta, &mut step)
            .expect("read");
        assert!(step.as_slice().is_empty(), "{held:?} decides nothing");
    }
    let held = &reader.undecided.as_ref().expect("no start yet").held;
    assert_eq!(held.text, "{ ");
    assert_eq!(held.tokens, [u32::from('{'), u32::from(' ')]);
    let span = |token: char, start: usize| TokenSpan {
        token_id: u32::from(token),
        start,
        end: start + 1,
        continued: false,
    };
    assert_eq!(held.spans, [span('{', 0), span(' ', 1)]);
    let rest: Vec<u32> = r#""q": 1}"#.chars().map(u32::from).collect();
    let mut delta = Delta::default();
    let mut events = Events::new();
    reader
        .read(&mut decoder, &rest, &mut delta, &mut events)
        .expect("read");
    assert!(reader.undecided.is_none(), "the third step decides");
    reader
        .end(EngineFinish::Stop, who(), &mut events)
        .expect("ended");
    let events = events.into_owned().drain();
    assert_eq!(
        calls_of(&events),
        vec![("lookup".to_string(), json!({"q": 1}))],
        "{events:?}"
    );
    assert_eq!(thought_of(&events), "", "{events:?}");
}

#[test]
fn a_forced_call_whose_output_never_decides_ends_after_the_prompts_replay() {
    for (choice, forcing, _, _) in forced_under_the_schema() {
        let (forced, schema) = forced_lookup(&choice, true);
        let read = |start: GrammarStart, output: &str| {
            let assignment = assign_for(
                Reading(Table::Qwen3.shared(), false),
                Asks::Chat(&forced),
                Some(&schema),
                PROMPT,
                ProviderProfile::for_model(&forced.model),
                || start,
            );
            let mut replayed = Events::new();
            let mut reader =
                Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
            let mut events = replayed.into_owned().drain();
            events.extend(read_tail(&mut reader, output));
            format!("{events:?}")
        };
        let opener = if forcing.is_some() { "{" } else { "[" };
        for output in [
            String::new(),
            " \n".to_string(),
            opener.to_string(),
            format!("\n{opener}"),
            format!("{opener} \n"),
        ] {
            assert_eq!(
                read(GrammarStart::Unknown, &output),
                read(GrammarStart::AfterReasoning, &output),
                "{output:?}"
            );
        }
    }
}

#[test]
fn whitespace_that_fills_the_outputs_deciding_bytes_starts_the_reader_in_the_call() {
    let is_the_call = |calls: &[(String, String)]| {
        matches!(calls, [(name, arguments)] if name == "lookup"
            && serde_json::from_str::<Value>(arguments).ok() == Some(json!({"q": 1})))
    };
    for (choice, _, _, thought_first) in forced_under_the_schema() {
        let (_, json_alone) = thought_first
            .split_once("</think>")
            .expect("a thought first");
        let (opener, rest) = json_alone.split_at(1);
        let filled = " ".repeat(DECIDING_BYTES);
        let short = &filled[1..];
        let (opened_filled, opened_short) = (&filled[1..], &filled[2..]);
        for separate_reasoning in [true, false] {
            let (forced, schema) = forced_lookup(&choice, separate_reasoning);
            let read = |start: GrammarStart, pieces: &[&str]| {
                let events = forced_events(&forced, &schema, &tools(), start, pieces);
                (
                    thought_of(&events),
                    content_of(&events),
                    calls_written(&events),
                )
            };
            for (output, known, whole_call) in [
                (
                    format!("{filled}{json_alone}"),
                    GrammarStart::FirstToken,
                    true,
                ),
                (
                    format!("{short}{json_alone}"),
                    GrammarStart::FirstToken,
                    true,
                ),
                (
                    format!("{opener}{opened_filled}{rest}"),
                    GrammarStart::FirstToken,
                    true,
                ),
                (
                    format!("{opener}{opened_short}{rest}"),
                    GrammarStart::FirstToken,
                    true,
                ),
                (
                    format!("{short}{thought_first}"),
                    GrammarStart::AfterReasoning,
                    true,
                ),
                (
                    format!("{opener}{opened_short}{thought_first}"),
                    GrammarStart::AfterReasoning,
                    true,
                ),
                (
                    format!("{filled}{thought_first}"),
                    GrammarStart::FirstToken,
                    false,
                ),
                (
                    format!("{opener}{opened_filled}{thought_first}"),
                    GrammarStart::FirstToken,
                    false,
                ),
            ] {
                let case = format!("separated {separate_reasoning}, {known:?}, {output:?}");
                let said = read(known, &[output.as_str()]);
                assert_eq!(is_the_call(&said.2), whole_call, "{case}: {said:?}");
                let bytes: Vec<&str> = (0..output.len()).map(|at| &output[at..=at]).collect();
                let (before, after) = output.split_at(DECIDING_BYTES);
                let (short_of, from) = output.split_at(DECIDING_BYTES - 1);
                let splits: [&[&str]; 4] = [
                    &[output.as_str()],
                    &bytes,
                    &[before, after],
                    &[short_of, from],
                ];
                for pieces in splits {
                    assert_eq!(
                        read(GrammarStart::Unknown, pieces),
                        said,
                        "{case}, in {} steps",
                        pieces.len()
                    );
                }
            }
        }
    }
}

#[test]
fn the_reader_holds_less_than_the_deciding_bytes_before_it_starts() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let (forced, schema) = forced_lookup(&named, true);
    let assignment = assign(&ModelNames::default(), &forced, Some(&schema), PROMPT);
    let step = |reader: &mut Reader, text: &str| {
        let mut delta = Delta::default();
        let mut events = Events::new();
        reader
            .tail(text.to_string(), &mut delta, &mut events)
            .expect("read");
        events.as_slice().len()
    };
    for led in ["", "{"] {
        let mut replayed = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
        step(&mut reader, led);
        for held in led.len() + 1..DECIDING_BYTES {
            assert_eq!(
                step(&mut reader, " "),
                0,
                "{led:?}, byte {held} decides nothing"
            );
            let kept = &reader.undecided.as_ref().expect("no start yet").held;
            assert_eq!(kept.text.len(), held, "{led:?}");
        }
        for _ in 0..4 * DECIDING_BYTES {
            step(&mut reader, " ");
            assert!(
                reader.undecided.is_none(),
                "{led:?}: nothing is held past them"
            );
        }
    }
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    step(&mut reader, &" ".repeat(4 * DECIDING_BYTES));
    assert!(reader.undecided.is_none(), "one long step");
}

fn read_stopping(
    forced: &ChatCompletionRequest,
    schema: &(String, String),
    start: GrammarStart,
    stops: llm_tokenizer::StopSequenceConfig,
    steps: &[&[u32]],
) -> (Vec<bool>, Vec<Event<'static>>) {
    let assignment = assign_for(
        Reading(Table::Qwen3.shared(), false),
        Asks::Chat(forced),
        Some(schema),
        PROMPT,
        ProviderProfile::for_model(&forced.model),
        || start,
    );
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
    let mut decoder = StopSequenceDecoder::new(tokenizer, stops, false);
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let mut events = replayed.into_owned().drain();
    let mut stopped = Vec::new();
    for tokens in steps {
        let mut delta = Delta::default();
        let mut out = Events::new();
        stopped.push(
            reader
                .read(&mut decoder, tokens, &mut delta, &mut out)
                .expect("read"),
        );
        events.extend(out.into_owned().drain());
    }
    let mut out = Events::new();
    reader
        .end(EngineFinish::Stop, who(), &mut out)
        .expect("ended");
    events.extend(out.into_owned().drain());
    (stopped, events)
}

#[test]
fn a_held_token_whose_bytes_the_decoder_kept_back_is_read_with_the_step_that_decides() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let (forced, schema) = forced_lookup(&named, true);
    let tokens = |text: &str| text.chars().map(u32::from).collect::<Vec<u32>>();
    let (kept_back, rest) = (tokens("p"), tokens(r#"lan</think>{"q": 1}"#));
    let read = |start: GrammarStart| {
        let stops = llm_tokenizer::StopSequenceConfig::default().with_stop_sequence("pq");
        read_stopping(&forced, &schema, start, stops, &[&kept_back, &rest])
    };
    let said = |events: &[Event<'_>]| {
        let counted = finished(events).expect("a finish").reasoning_tokens;
        (thought_of(events), calls_of(events), counted)
    };
    let (stopped, events) = read(GrammarStart::Unknown);
    assert_eq!(stopped, [false, false]);
    let call = vec![("lookup".to_string(), json!({"q": 1}))];
    assert_eq!(
        said(&events),
        ("plan".to_string(), call, 4),
        "the held token counts with the thought's other three: {events:?}"
    );
    let (_, known) = read(GrammarStart::AfterReasoning);
    assert_eq!(said(&events), said(&known));
}

#[test]
fn a_stop_met_before_the_start_is_decided_ends_the_output() {
    const STOP: u32 = 0x1f;
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let (forced, schema) = forced_lookup(&named, true);
    let read = |start: GrammarStart| {
        let stops = llm_tokenizer::StopSequenceConfig::default().with_stop_token(STOP);
        read_stopping(
            &forced,
            &schema,
            start,
            stops,
            &[&[u32::from(' ')], &[STOP, u32::from('x')]],
        )
    };
    let (stopped, events) = read(GrammarStart::Unknown);
    assert_eq!(
        stopped,
        [false, true],
        "the held step says the decoder stopped"
    );
    let (known_stopped, known) = read(GrammarStart::AfterReasoning);
    assert_eq!(stopped, known_stopped);
    assert_eq!(format!("{events:?}"), format!("{known:?}"));
}

#[test]
fn an_answer_under_the_schema_is_the_thought_and_then_content_with_no_call() {
    let schema = ("json_schema".to_string(), "{}".to_string());
    let answer = request(json!({
        "tools": serde_json::to_value(tools()).expect("tools"), "separate_reasoning": true,
    }));
    let assignment = assign(&ModelNames::default(), &answer, Some(&schema), PROMPT);
    assert_eq!(assignment.forcing, None);
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let events = read_tail(&mut reader, r#"plan</think>{"a": "<tool_call>"}"#);
    assert_eq!(thought_of(&events), "plan", "{events:?}");
    assert_eq!(content_of(&events), r#"{"a": "<tool_call>"}"#, "{events:?}");
    assert!(calls_of(&events).is_empty(), "{events:?}");
}

#[test]
fn every_table_is_assigned_its_forced_variant_under_the_schema() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    for table in Table::ALL {
        for (choice, forcing, written, _) in forced_under_the_schema() {
            let forced = request(json!({
                "tools": declared.clone(), "tool_choice": choice, "separate_reasoning": true,
            }));
            let assignment = assign_for(
                Reading(table.shared(), false),
                Asks::Chat(&forced),
                Some(&schema),
                PROMPT,
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            );
            assert_eq!(
                *assignment.format,
                table.format().with_forced_call(written),
                "{}",
                table.name()
            );
            assert_eq!(assignment.forcing.as_deref(), forcing, "{}", table.name());
            assert_eq!(
                assignment.table(),
                telemetry::table_label(table.format().name()),
                "{}",
                table.name()
            );
        }
    }
}

fn ids_of(events: &[Event<'_>]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallStart { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_call_kept_after_a_dropped_one_takes_the_familys_id_of_its_place() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    let list = r#"[{"name": "undeclared", "parameters": {"q": 1}}, {"name": "lookup", "parameters": {"q": 2}}]"#;
    let first = json!([{"role": "user", "content": "hi"}]);
    for (model, table, ids) in [
        (
            "moonshotai/Kimi-K2-Instruct",
            Table::KimiK2,
            ["functions.lookup:0", "functions.lookup:1"],
        ),
        (
            "moonshotai/Kimi-K3",
            Table::KimiK3,
            ["lookup_0", "lookup_1"],
        ),
    ] {
        let second = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [
                {"id": ids[0], "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": ids[0], "content": "1"},
        ]);
        for (history, id) in [(first.clone(), ids[0]), (second, ids[1])] {
            let forced = request(json!({
                "model": model, "messages": history,
                "tools": declared.clone(), "tool_choice": "required",
            }));
            let assignment = assign_for(
                Reading(table.shared(), false),
                Asks::Chat(&forced),
                Some(&schema),
                "",
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            );
            let mut replayed = Events::new();
            let mut reader =
                Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
            let events = read_tail(&mut reader, list);
            assert_eq!(ids_of(&events), [id], "{model}: {events:?}");
        }
    }
}

#[test]
fn two_calls_kept_after_a_dropped_one_take_the_familys_ids_of_their_places() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    let list = r#"[{"name": "undeclared", "parameters": {"q": 1}}, {"name": "lookup", "parameters": {"q": 2}}, {"name": "lookup", "parameters": {"q": 3}}]"#;
    for (model, table, ids) in [
        (
            "moonshotai/Kimi-K2-Instruct",
            Table::KimiK2,
            ["functions.lookup:0", "functions.lookup:1"],
        ),
        (
            "moonshotai/Kimi-K3",
            Table::KimiK3,
            ["lookup_0", "lookup_1"],
        ),
    ] {
        let forced = request(json!({
            "model": model, "messages": [{"role": "user", "content": "hi"}],
            "tools": declared.clone(), "tool_choice": "required",
        }));
        let assignment = assign_for(
            Reading(table.shared(), false),
            Asks::Chat(&forced),
            Some(&schema),
            "",
            ProviderProfile::for_model(&forced.model),
            || GrammarStart::Unknown,
        );
        let mut replayed = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
        let events = read_tail(&mut reader, list);
        assert_eq!(ids_of(&events), ids, "{model}: {events:?}");
    }
}

#[test]
fn the_kimi_table_uses_the_models_call_id_format() {
    let asked = request(json!({
        "model": "acme/kimi-tuned",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "1"},
        ],
        "tools": serde_json::to_value(tools()).expect("tools"),
    }));
    let assignment = assign_for(
        Reading(Table::Kimi.shared(), false),
        Asks::Chat(&asked),
        None,
        "",
        ProviderProfile::for_model(&asked.model),
        || GrammarStart::Unknown,
    );
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let events = read_tail(
        &mut reader,
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{\"q\": 1}<|tool_call_end|><|tool_calls_section_end|>",
    );
    assert_eq!(ids_of(&events), ["functions.lookup:1"], "{events:?}");
}

#[test]
fn a_forced_call_takes_the_familys_id_where_the_family_numbers_its_ids() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    let history = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        {"role": "tool", "tool_call_id": "b", "content": "2"},
    ]);
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let list = r#"[{"name": "lookup", "parameters": {"q": 1}}, {"name": "lookup", "parameters": {"q": 2}}]"#;
    for (model, table, ids) in [
        (
            "moonshotai/Kimi-K2-Instruct",
            Table::KimiK2,
            ["functions.lookup:2", "functions.lookup:3"],
        ),
        (
            "moonshotai/Kimi-K3",
            Table::KimiK3,
            ["lookup_2", "lookup_3"],
        ),
    ] {
        for (choice, output, expected) in [
            (named.clone(), r#"{"q": 1}"#, &ids[..1]),
            (json!("required"), list, &ids[..]),
        ] {
            let forced = request(json!({
                "model": model, "messages": history.clone(),
                "tools": declared.clone(), "tool_choice": choice,
            }));
            let assignment = assign_for(
                Reading(table.shared(), false),
                Asks::Chat(&forced),
                Some(&schema),
                "",
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            );
            let mut replayed = Events::new();
            let mut reader =
                Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
            let events = read_tail(&mut reader, output);
            assert_eq!(ids_of(&events), expected, "{model}: {events:?}");
        }
    }
    let minted = request(json!({
        "messages": history, "tools": declared, "tool_choice": named,
    }));
    let assignment = assign(&ModelNames::default(), &minted, Some(&schema), PROMPT);
    assert_eq!(assignment.forced_ids, None);
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let ids = ids_of(&read_tail(&mut reader, r#"plan</think>{"q": 1}"#));
    assert!(
        matches!(ids.as_slice(), [id] if id.starts_with("call_")),
        "{ids:?}"
    );
}

fn read_cut(reader: &mut Reader, output: &str, cut: usize) -> Vec<Event<'static>> {
    let mut all = Vec::new();
    for part in [&output[..cut], &output[cut..]] {
        let mut delta = Delta::default();
        let mut events = Events::new();
        reader
            .tail(part.to_string(), &mut delta, &mut events)
            .expect("read");
        all.extend(events.into_owned().drain());
    }
    let mut events = Events::new();
    reader
        .end(EngineFinish::Stop, who(), &mut events)
        .expect("ended");
    all.extend(events.into_owned().drain());
    all
}

#[test]
fn every_table_reads_the_json_a_schema_forces_as_the_older_arm_does() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    for (choice, output) in [
        (
            json!({"type": "function", "function": {"name": "lookup"}}),
            r#"{"q": "Paris", "n": [1, {"deep": null}]}"#,
        ),
        (
            json!("required"),
            r#"[{"name": "lookup", "parameters": {"q": "Paris"}}, {"name": "lookup", "parameters": {}}]"#,
        ),
    ] {
        let forced = request(json!({"tools": declared.clone(), "tool_choice": choice}));
        let older = if forced
            .tool_choice
            .as_ref()
            .is_some_and(|choice| matches!(choice, ToolChoice::Function { .. }))
        {
            vec![(
                "lookup".to_owned(),
                json!({"q":"Paris","n":[1,{"deep":null}]}),
            )]
        } else {
            vec![
                ("lookup".to_owned(), json!({"q":"Paris"})),
                ("lookup".to_owned(), json!({})),
            ]
        };
        for table in Table::ALL {
            let assignment = assign_for(
                Reading(table.shared(), false),
                Asks::Chat(&forced),
                Some(&schema),
                "",
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            );
            for cut in output
                .char_indices()
                .map(|(at, _)| at)
                .chain([output.len()])
            {
                let mut replayed = Events::new();
                let mut reader =
                    Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
                let events = read_cut(&mut reader, output, cut);
                let case = format!("{} cut {cut}", table.name());
                assert_eq!(calls_of(&events), older, "{case}: {events:?}");
                assert_eq!(content_of(&events), "", "{case}: {events:?}");
                assert_eq!(thought_of(&events), "", "{case}: {events:?}");
            }
        }
    }
}

#[test]
fn the_engines_finish_reasons_map_and_the_rest_carry_through() {
    assert_eq!(engine_finish("stop", None), EngineFinish::Stop);
    assert_eq!(engine_finish("length", None), EngineFinish::Length);
    assert_eq!(engine_finish("abort", None), EngineFinish::Abort);
    assert_eq!(
        engine_finish("failed", None),
        EngineFinish::Other("failed".to_string())
    );
    let repetition = Value::String("repetition_detected".to_string());
    assert_eq!(
        engine_finish("repetition", Some(&repetition)),
        EngineFinish::Other("repetition".to_string()),
        "vLLM's repetition check is another finish than the model's stop"
    );
    let stop_sequence = Value::String("END".to_string());
    let stop_token = Value::from(7);
    assert_eq!(
        engine_finish("stop", Some(&stop_sequence)),
        EngineFinish::Other("stop".to_string()),
        "a stop sequence's stop is another finish than the model's, which closes no call"
    );
    assert_eq!(
        engine_finish("stop", Some(&stop_token)),
        EngineFinish::Stop,
        "a matched token id is the model's stop"
    );
    assert_eq!(
        engine_finish("length", Some(&stop_sequence)),
        EngineFinish::Length,
        "a matched string leaves any other reason as it is"
    );
}

fn call_ends(format: Format, prompt: &str, output: &str, stop_sequence: bool) -> Vec<CallEnd> {
    let matched = Value::String("<days>".to_string());
    read_pieces(
        format,
        prompt,
        &[output],
        engine_finish("stop", stop_sequence.then_some(&matched)),
    )
    .iter()
    .filter_map(|event| match event {
        Event::ToolCallEnd { ended, .. } => Some(*ended),
        _ => None,
    })
    .collect()
}

#[test]
fn a_stop_sequence_leaves_cut_the_call_the_models_stop_would_close() {
    let gpt_oss = concat!(
        "<|channel|>commentary to=functions.lookup <|constrain|>json<|message|>",
        "{\"city\": \"Paris\"}"
    );
    let muse_spark = concat!(
        " to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n",
        "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
    );
    for (table, format, prompt, output) in [
        (
            "gpt_oss",
            symphony::formats::gpt_oss(),
            "<|start|>assistant",
            gpt_oss,
        ),
        (
            "muse_spark",
            symphony::formats::muse_spark(),
            "<|start|>assistant",
            muse_spark,
        ),
    ] {
        assert_eq!(
            call_ends(format.clone(), prompt, output, false),
            [CallEnd::Closed],
            "{table}: the stop row closes the call at the model's stop"
        );
        assert_eq!(
            call_ends(format, prompt, output, true),
            [CallEnd::Cut],
            "{table}: a stop sequence leaves the call cut"
        );
    }
    let minimax_m3 = "<tool_call>\n<invoke name=\"lookup\">\n<city>Seattle</city>\n";
    let format = symphony::formats::minimax_m3;
    let stopped = call_ends(format(), "", minimax_m3, false);
    assert!(
        matches!(stopped[..], [CallEnd::Stop | CallEnd::Closed]),
        "minimax_m3: the model's stop ends the call it finds open, as the syntax reads it: \
         {stopped:?}"
    );
    assert_eq!(
        call_ends(format(), "", minimax_m3, true),
        [CallEnd::Cut],
        "minimax_m3: a stop sequence leaves the call cut"
    );
}

#[test]
fn a_json_answers_quoted_marker_spelling_is_the_answers_text_under_the_assignment() {
    let json = "{\"note\": \"the close is <|end_message|> here\", \"n\": 1}";
    let output = format!("<|content_text|>{json}<|end_message|>");
    let read = |json_answer: bool| {
        let assignment = Assignment {
            format: Arc::new(symphony::formats::inkling().without_calls()),
            prompt: "<|message_model|>".to_string(),
            forbids_calls: Forbids::Nothing,
            past_the_end: false,
            forcing: None,
            opener: None,
            forced_ids: None,
            json_answer,
            fold_reasoning: false,
            span: Span::none(),
            marked: Some(Arc::default()),
        };
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, Arc::default(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        reader
            .tail(output.clone(), &mut delta, &mut events)
            .expect("read");
        reader
            .end(EngineFinish::Stop, who(), &mut events)
            .expect("ended");
        let events = events.as_slice();
        let malformed = events
            .iter()
            .any(|event| matches!(event, Event::Malformed { .. }));
        (content_of(events), malformed)
    };
    assert_eq!(read(true), (json.to_string(), false));
    assert_ne!(
        read(false).0,
        json,
        "the table alone reads the spelling as the close"
    );
}

#[test]
fn a_reader_gives_a_json_answer_bare_when_the_model_said_its_kind_again() {
    let assignment = Assignment {
        format: Arc::new(symphony::formats::inkling().without_calls()),
        prompt: "<|message_model|>".to_string(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let json = "{\"city\": \"Oslo\", \"country\": \"Norway\"}";
    let thought = "<|content_thinking|>plan<|end_message|><|message_model|><|content_text|>";
    for (output, reasoning) in [
        (
            format!("{thought}<|content_text|>{json}<|end_message|>"),
            "plan",
        ),
        (
            format!(
                "{thought}<|content_thinking|>more<|end_message|><|message_model|>\
                     <|content_text|>{json}<|end_message|>"
            ),
            "planmore",
        ),
        (
            format!("<|content_thinking|>plan<|content_text|>{json}<|end_message|>"),
            "plan",
        ),
    ] {
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, Arc::default(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        reader
            .tail(output.clone(), &mut delta, &mut events)
            .expect("read");
        reader
            .end(EngineFinish::Stop, who(), &mut events)
            .expect("ended");
        let events = events.as_slice();
        assert_eq!(content_of(events), json, "{events:?}");
        let thoughts: String = events
            .iter()
            .filter_map(|event| match event {
                Event::Reasoning(text) => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(thoughts, reasoning, "{events:?}");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::Malformed { .. })),
            "{events:?}"
        );
        let Some(Event::Finish { tool_calls, .. }) = events.last() else {
            panic!("a finish");
        };
        assert_eq!(*tool_calls, 0);
    }
}

#[test]
fn a_string_value_a_calls_closing_marker_finds_open_is_delivered_whole_under_tool_calls() {
    use symphony::{adapt::chat::message, formats::glm4};
    let tools: Vec<Tool> = serde_json::from_value(json!([{
        "type": "function", "function": {
            "name": "answer_string",
            "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}}
        }
    }]))
    .expect("tools");
    let assignment = Assignment {
        format: Arc::new(glm4()),
        prompt: GLM4_PROMPT.to_string(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let pieces = [
        "\n<think></think>\n<tool_call>answer_string\n<arg_key>answer</arg_key>\n<arg_value>",
        "Logistic regression is a statistical method for a binary outcome",
        ".",
        "<|end_of_box|>",
        "\n",
        "</tool_call>",
    ];
    let mut all: Vec<Event<'static>> = Vec::new();
    let mut events = Events::new();
    let mut reader = Reader::new(&assignment, tools.into(), &mut events).expect("a reader");
    all.extend(events.into_owned().drain());
    for piece in pieces {
        let mut delta = Delta::default();
        let mut events = Events::new();
        reader
            .tail(piece.to_string(), &mut delta, &mut events)
            .expect("read");
        all.extend(events.into_owned().drain());
    }
    let mut events = Events::new();
    reader
        .end(EngineFinish::Stop, who(), &mut events)
        .expect("ended");
    all.extend(events.into_owned().drain());
    let choice = message(0, &all);
    assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
    let calls = choice.message.tool_calls.expect("one call");
    assert_eq!(calls.len(), 1);
    let arguments: Value =
        serde_json::from_str(calls[0].function.arguments.as_deref().expect("arguments"))
            .expect("whole JSON");
    assert_eq!(
        arguments["answer"],
        "Logistic regression is a statistical method for a binary outcome.<|end_of_box|>\n"
    );
    assert!(all.iter().any(|event| matches!(
        event,
        Event::Malformed {
            why: symphony::MalformedReason::OpenAtTheMarker,
            ..
        }
    )));
    assert_eq!(
        telemetry::reason_label(symphony::MalformedReason::OpenAtTheMarker),
        "open_at_the_marker"
    );
}

#[test]
fn a_reader_ends_once() {
    let assignment = Assignment {
        format: Arc::new(qwen3(CallSyntax::Json)),
        prompt: String::new(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let mut events = Events::new();
    let mut reader = Reader::new(&assignment, Arc::default(), &mut events).expect("a reader");
    assert!(!reader.ended());
    reader
        .end(EngineFinish::Stop, who(), &mut events)
        .expect("ended");
    assert!(finished(events.as_slice()).is_some());
    assert!(reader.ended());
    let mut again = Events::new();
    reader
        .end(EngineFinish::Stop, who(), &mut again)
        .expect("ended");
    assert!(again.is_empty());
}

#[test]
fn an_assignment_carries_the_span_current_where_it_is_made_and_a_failed_output_marks_it() {
    let lines = json_lines(|| {
        let span = request_span();
        assert!(span.id().is_some(), "the subscriber takes the span");
        let assignment = span.in_scope(|| {
            assignment(
                Arc::new(qwen3(CallSyntax::Json)),
                "Qwen/Qwen3-8B",
                PROMPT,
                Forbids::Nothing,
                false,
                None,
                None,
            )
        });
        assert_eq!(assignment.span.id(), span.id());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
        let mut decoder = StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        reader
            .read(&mut decoder, &[u32::from('H')], &mut delta, &mut events)
            .expect("a byte");
        let mut failing = Delta::default();
        let mut after = Events::new();
        reader
            .read(&mut decoder, &[Refusing::REFUSED], &mut failing, &mut after)
            .expect_err("the token no character carries");
        let _entered = span.enter();
        tracing::info!(target: "smg::response", "finished processing request");
    });
    let span = &lines.last().expect("the access log line")["span"];
    assert_eq!(span["name"], "http_request");
    assert_eq!(span["symphony.outcome"], "failed");
    assert_eq!(span["symphony.table"], "qwen3");
    assert_eq!(span["symphony.bytes"], 1);
    assert!(span.get("symphony.finish").is_none(), "{span}");
}

#[test]
fn one_assignment_marks_the_span_once_and_writes_its_line_inside_the_span() {
    // The table is one no other test of this binary reads, so its line buckets hold the two
    // readers' lines, and each line is found by its own fields.
    let lines = json_lines(|| {
        let span = request_span();
        let assignment = span.in_scope(|| {
            assignment(
                Arc::new(symphony::formats::qwen2_5()),
                "Qwen/Qwen2.5-7B-Instruct",
                "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                Forbids::Nothing,
                false,
                None,
                None,
            )
        });
        span.in_scope(|| tracing::info!(target: "smg::response", "finished processing request"));
        let mut events = Events::new();
        let mut unterminated =
            Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        unterminated
            .tail(
                "Hi <tool_call>\n{\"name\": \"get_weather\"".to_string(),
                &mut delta,
                &mut events,
            )
            .expect("read");
        unterminated
            .end(EngineFinish::Length, who(), &mut events)
            .expect("ended");
        let mut events = Events::new();
        let mut nothing = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        nothing
            .end(EngineFinish::Stop, Who { choice: 1, ..who() }, &mut events)
            .expect("ended");
    });
    let position = |field: &str, value: &str| {
        lines
            .iter()
            .position(|line| line[field] == value)
            .unwrap_or_else(|| panic!("no line with {field} {value}: {lines:#?}"))
    };
    let access = position("message", "finished processing request");
    let first = position("outcome", "malformed");
    let second = position("outcome", "empty");
    assert!(access < first && first < second, "{lines:#?}");
    let span = &lines[access]["span"];
    assert_eq!(span["name"], "http_request");
    assert!(span.get("symphony.outcome").is_none(), "{span}");
    let line = &lines[first];
    assert_eq!(line["choice"], 0);
    assert_eq!(line["span"]["name"], "http_request");
    assert_eq!(line["span"]["symphony.outcome"], "malformed");
    assert_eq!(line["span"]["symphony.reason"], "unterminated_region");
    assert_eq!(line["span"]["symphony.choice"], 0);
    let line = &lines[second];
    assert_eq!(line["choice"], 1);
    assert_eq!(line["span"]["symphony.outcome"], "malformed", "{line}");
    assert_eq!(line["span"]["symphony.choice"], 0, "{line}");
}

#[test]
fn a_token_the_decoder_refuses_fails_the_output_and_counts_it_once() {
    let assignment = Assignment {
        format: Arc::new(qwen3(CallSyntax::Json)),
        prompt: String::new(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        llm_tokenizer::StopSequenceConfig::default(),
        false,
    );
    let scrape = rendered(|| {
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        let tokens = [u32::from('H'), Refusing::REFUSED];
        let error = reader
            .read(&mut decoder, &tokens, &mut delta, &mut events)
            .expect_err("the token no character carries");
        assert!(
            matches!(&error, SymphonyError::Read(why)
                if why.contains("Stop decoder failed to process token 55296")),
            "{error}"
        );
        assert!(reader.ended());
        let mut again = Events::new();
        reader
            .end(EngineFinish::Stop, who(), &mut again)
            .expect("ended");
        assert!(again.is_empty());
    });
    let outputs = line_with(
        &scrape,
        "smg_symphony_outputs_total",
        &["table=\"qwen3\"", "outcome=\"failed\""],
    )
    .expect("the failed count");
    assert!(outputs.ends_with(" 1"), "{outputs}");
    assert_eq!(
        scrape.matches("smg_symphony_outputs_total{").count(),
        1,
        "{scrape}"
    );
}

#[tokio::test]
async fn hf_reads_with_the_response_templates_table_and_refuses_a_model_without_one() {
    let templates = template::fixtures::templates_with(
        "Qwen/Qwen3-8B",
        template::fixtures::qwen3_5_tokenizer(),
    )
    .await;
    let hf = names(Some("hf"), Some(" HF "));
    let read = |names: &ModelNames<'_>, request: &ChatCompletionRequest| {
        reads(names, &request.model, &templates)
    };
    for names in [&hf, &names(Some("hf"), None), &names(None, Some("hf"))] {
        let format = read(names, &request(json!({})))
            .expect("read")
            .expect("a table");
        assert_eq!(format.name(), "response_template");
    }
    let kept = request(json!({"separate_reasoning": false}));
    let assigned = super::assign(&hf, Asks::Chat(&kept), None, PROMPT, &templates).expect("read");
    assert_eq!(
        *assigned.format,
        Arc::unwrap_or_clone(read(&hf, &kept).expect("read").expect("a table"))
            .without_calls()
            .without_reasoning()
    );
    let unknown = request(json!({"model": "unknown"}));
    assert_eq!(
        read(&hf, &unknown).expect_err("refused"),
        SymphonyError::Template("no tokenizer is registered for model 'unknown'".to_string())
    );
    assert!(super::assign(&hf, Asks::Chat(&unknown), None, PROMPT, &templates).is_err());
    let assigned = super::assign(
        &hf,
        Asks::Chat(&request(json!({}))),
        None,
        PROMPT,
        &templates,
    )
    .expect("read");
    assert_eq!(assigned.format.name(), "response_template");
    assert_eq!(assigned.prompt, "<|im_start|>assistant\n<think>\n");
}

#[test]
fn a_reader_limited_to_one_call_drops_the_calls_after_the_first() {
    const TWO_CALLS: &str = "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": 1}}\n</tool_call>\
                                 <tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": 2}}\n</tool_call>";
    let assignment = Assignment {
        format: Arc::new(qwen3(CallSyntax::Json)),
        prompt: "<|im_start|>assistant\n".to_string(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let calls = |first_only: bool| {
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events)
            .expect("a reader")
            .first_call_only(first_only);
        let events = read_tail(&mut reader, TWO_CALLS);
        let starts = events
            .iter()
            .filter(|event| matches!(event, Event::ToolCallStart { .. }))
            .count();
        let Some(Event::Finish { tool_calls, .. }) = events.last() else {
            panic!("no finish event");
        };
        (starts, *tool_calls)
    };
    assert_eq!(calls(false), (2, 2));
    assert_eq!(calls(true), (1, 1));
}

#[test]
fn the_tally_counts_the_bytes_a_later_step_merged_into_an_earlier_event() {
    let assignment = Assignment {
        format: Arc::new(qwen3(CallSyntax::Json)),
        prompt: String::new(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let first_run_at = |steps: &[&str]| -> (Option<usize>, usize) {
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        let mut deltas: Vec<Delta> = steps.iter().map(|_| Delta::default()).collect();
        for (text, delta) in steps.iter().zip(deltas.iter_mut()) {
            reader
                .tail((*text).to_string(), delta, &mut events)
                .expect("read");
        }
        reader
            .end(EngineFinish::Stop, who(), &mut events)
            .expect("ended");
        let before = events
            .as_slice()
            .iter()
            .take_while(|event| !matches!(event, Event::Malformed { .. }))
            .map(telemetry::bytes_of)
            .sum();
        (reader.tally.first_run().map(|first| first.at), before)
    };
    let (content, rest) = (
        "Hello",
        " there<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": ",
    );
    let whole = format!("{content}{rest}");
    let (in_one_step, by_the_events) = first_run_at(&[&whole]);
    assert_eq!(in_one_step, Some(by_the_events), "the one-step reading");
    assert!(
        by_the_events > content.len(),
        "the cut call stands after the content"
    );
    assert_eq!(
        first_run_at(&[content, rest]),
        (in_one_step, by_the_events),
        "the two-step reading, its second step's content joined to the first's"
    );
}

#[test]
fn a_bare_answer_the_json_table_reads_as_a_call_comes_back_as_its_text() {
    let assignment = Assignment {
        format: Arc::new(symphony::formats::json().without_calls()),
        prompt: String::new(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let mut events = Events::new();
    let mut reader = Reader::new(&assignment, Arc::default(), &mut events).expect("a reader");
    let answer = "{\"answer\": 42}";
    let events = read_tail(&mut reader, answer);
    let text: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Content(text) | Event::Malformed { text, .. } => Some(&*text.text),
            _ => None,
        })
        .collect();
    assert_eq!(text, answer);
    assert!(!events
        .iter()
        .any(|e| matches!(e, Event::ToolCallStart { .. })));
    let Some(Event::Finish { tool_calls, .. }) = events.last() else {
        panic!("a finish");
    };
    assert_eq!(*tool_calls, 0);
}

#[test]
fn a_call_the_request_forbade_is_dropped_whole_and_counted() {
    use symphony::{formats::qwen3, CallSyntax, FinishReason};
    let assignment = Assignment {
        format: Arc::new(qwen3(CallSyntax::Json)),
        prompt: "<|im_start|>assistant\n".to_string(),
        forbids_calls: Forbids::Every,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let mut events = Vec::new();
    let scrape = rendered(|| {
        let mut out = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut out).expect("a reader");
        events = read_tail(&mut reader, QWEN3_OUTPUT);
    });
    assert!(
        events.iter().all(|event| !matches!(
            event,
            Event::ToolCallStart { .. }
                | Event::ToolCallArguments { .. }
                | Event::ToolCallEnd { .. }
        )),
        "no call is delivered: {events:?}"
    );
    assert!(events.iter().any(|e| matches!(e, Event::Reasoning(_))));
    assert_eq!(content_of(&events).trim(), "Hello");
    let dropped: String = events
        .iter()
        .filter_map(|event| match event {
            Event::Dropped {
                text,
                why: DropReason::ForbiddenCall,
            } => Some(&*text.text),
            _ => None,
        })
        .collect();
    assert!(
        dropped.contains("lookup"),
        "the call's bytes are dropped text, not content: {dropped:?}"
    );
    assert!(
        matches!(
            events.last(),
            Some(Event::Finish {
                reason: FinishReason::Stop,
                tool_calls: 0,
                ..
            })
        ),
        "{events:?}"
    );
    let forbidden = line_with(&scrape, telemetry::CALLS_FORBIDDEN, &["table=\"qwen3\""])
        .expect("the forbidden counter");
    assert!(forbidden.ends_with(" 1"), "{forbidden}");
    let allowed = Assignment {
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
        ..assignment
    };
    let mut out = Events::new();
    let mut reader = Reader::new(&allowed, tools().into(), &mut out).expect("a reader");
    let events = read_tail(&mut reader, QWEN3_OUTPUT);
    assert!(events
        .iter()
        .any(|e| matches!(e, Event::ToolCallStart { name, .. } if name == "lookup")));
}

#[test]
fn a_reader_over_a_tables_variant_gives_the_calls_or_the_thought_as_content() {
    let events = read_with(qwen3(CallSyntax::Json));
    assert!(events.iter().any(|e| matches!(e, Event::Reasoning(_))));
    assert!(events
        .iter()
        .any(|e| matches!(e, Event::ToolCallStart { .. })));
    assert_eq!(content_of(&events).trim(), "Hello");
    let Some(Event::Finish { tool_calls, .. }) = events.last() else {
        panic!("a finish");
    };
    assert_eq!(*tool_calls, 1);
    let events = read_with(qwen3(CallSyntax::Json).without_calls());
    assert!(!events
        .iter()
        .any(|e| matches!(e, Event::ToolCallStart { .. })));
    assert!(events.iter().any(|e| matches!(e, Event::Reasoning(_))));
    let content = content_of(&events);
    assert!(
        content
            .trim_start()
            .starts_with("Hello <tool_call>\n{\"name\": \"lookup\""),
        "{content:?}"
    );
    assert!(content.ends_with("</tool_call>"), "{content:?}");
    assert!(!content.contains("<think>"), "{content:?}");
    let Some(Event::Finish { tool_calls, .. }) = events.last() else {
        panic!("a finish");
    };
    assert_eq!(*tool_calls, 0);
    let events = read_with(qwen3(CallSyntax::Json).without_reasoning());
    assert!(!events
        .iter()
        .any(|e| matches!(e, Event::Reasoning(_) | Event::ReasoningStart)));
    assert!(events
        .iter()
        .any(|e| matches!(e, Event::ToolCallStart { .. })));
    let content = content_of(&events);
    assert!(content.starts_with("<think>plan</think>"), "{content:?}");
    assert!(content.contains("Hello"), "{content:?}");
    assert!(!content.contains("<tool_call>"), "{content:?}");
    let Some(Event::Finish {
        reasoning_tokens, ..
    }) = events.last()
    else {
        panic!("a finish");
    };
    assert_eq!(*reasoning_tokens, 0);
}

fn read_scraped(format: Format, prompt: &str, output: &str) -> (Vec<Event<'static>>, String) {
    let mut events = Vec::new();
    let scrape = rendered(|| {
        let assignment = Assignment {
            format: Arc::new(format),
            prompt: prompt.to_string(),
            forbids_calls: Forbids::Nothing,
            past_the_end: false,
            forcing: None,
            opener: None,
            forced_ids: None,
            json_answer: false,
            fold_reasoning: false,
            span: Span::none(),
            marked: Some(Arc::default()),
        };
        let mut replayed = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
        events.extend(replayed.into_owned().drain());
        events.extend(read_tail(&mut reader, output));
    });
    (events, scrape)
}

fn undeclared_calls(events: &[Event<'_>]) -> Vec<(usize, String)> {
    events
        .iter()
        .enumerate()
        .filter(|(_, event)| {
            matches!(
                event,
                Event::Malformed {
                    why: symphony::MalformedReason::UnknownTool,
                    ..
                }
            )
        })
        .map(|(at, event)| {
            assert_eq!(telemetry::bytes_of(event), 0, "an event of no bytes");
            match &events[at + 1] {
                Event::ToolCallStart { name, .. } => (at, name.clone()),
                other => panic!("a call start right after the event, not {other:?}"),
            }
        })
        .collect()
}

fn calls_written(events: &[Event<'_>]) -> Vec<(String, String)> {
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in events {
        match event {
            Event::ToolCallStart { name, .. } => calls.push((name.clone(), String::new())),
            Event::ToolCallArguments { index, json, .. } => {
                calls[*index as usize].1.push_str(json);
            }
            _ => {}
        }
    }
    calls
}

fn calls_of(events: &[Event<'_>]) -> Vec<(String, Value)> {
    calls_written(events)
        .into_iter()
        .map(|(name, arguments)| {
            let arguments = serde_json::from_str(&arguments).expect("arguments as JSON");
            (name, arguments)
        })
        .collect()
}

#[tracing_test::traced_test]
#[test]
fn a_call_to_a_function_the_request_did_not_declare_goes_out_as_written_and_is_counted() {
    let output = QWEN3_OUTPUT.replace("\"lookup\"", "\"lookup_v2\"");
    let (events, scrape) =
        read_scraped(qwen3(CallSyntax::Json), "<|im_start|>assistant\n", &output);
    let undeclared = undeclared_calls(&events);
    assert_eq!(undeclared.len(), 1, "{events:?}");
    assert_eq!(undeclared[0].1, "lookup_v2");
    assert_eq!(
        calls_of(&events),
        vec![("lookup_v2".to_string(), json!({"q": 1}))]
    );
    assert_eq!(content_of(&events).trim(), "Hello");
    assert!(
        matches!(events.last(), Some(Event::Finish { tool_calls: 1, .. })),
        "{events:?}"
    );
    let outputs = line_with(
        &scrape,
        telemetry::OUTPUTS,
        &["table=\"qwen3\"", "outcome=\"unknown_tool\""],
    )
    .expect("the outputs counter");
    assert!(outputs.ends_with(" 1"), "{outputs}");
    let runs = line_with(
        &scrape,
        telemetry::MALFORMED,
        &["table=\"qwen3\"", "reason=\"unknown_tool\""],
    )
    .expect("the reason counter");
    assert!(runs.ends_with(" 1"), "{runs}");
    assert!(logs_contain(
        "Symphony read a call to a function the request did not declare"
    ));
    assert!(logs_contain("table=\"qwen3\""));
    assert!(logs_contain("tool=\"lookup_v2\""));
    assert!(logs_contain("undeclared_calls=1"));
}

#[tracing_test::traced_test]
#[test]
fn a_declared_and_an_undeclared_call_in_one_output_announce_the_undeclared_one_alone() {
    let output = concat!(
        "plan</think>Sure.",
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>1</arg_value></tool_call>",
        "<tool_call>lookup_v2<arg_key>q</arg_key><arg_value>2</arg_value></tool_call>"
    );
    let (events, scrape) = read_scraped(symphony::formats::glm(), "<|assistant|>\n<think>", output);
    let undeclared = undeclared_calls(&events);
    assert_eq!(undeclared.len(), 1, "{events:?}");
    assert_eq!(undeclared[0].1, "lookup_v2");
    assert!(
        matches!(
            &events[undeclared[0].0 + 1],
            Event::ToolCallStart { index: 1, .. }
        ),
        "{events:?}"
    );
    assert_eq!(
        calls_of(&events),
        vec![
            ("lookup".to_string(), json!({"q": 1})),
            ("lookup_v2".to_string(), json!({"q": 2})),
        ]
    );
    assert!(
        matches!(events.last(), Some(Event::Finish { tool_calls: 2, .. })),
        "{events:?}"
    );
    let outputs = line_with(
        &scrape,
        telemetry::OUTPUTS,
        &["table=\"glm\"", "outcome=\"unknown_tool\""],
    )
    .expect("the outputs counter");
    assert!(outputs.ends_with(" 1"), "{outputs}");
    assert!(logs_contain("table=\"glm\""));
    assert!(logs_contain("tool=\"lookup_v2\""));
    assert!(logs_contain("undeclared_calls=1"));
    assert!(logs_contain("tool_calls=2"));
}

#[test]
fn a_forced_call_reads_as_before_the_name_being_the_requests() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let forced = request(json!({
        "tools": declared,
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }));
    let tag = ("structural_tag".to_string(), "{}".to_string());
    let assigned = assign(
        &ModelNames::default(),
        &forced,
        Some(&tag),
        "<|im_start|>assistant\n",
    );
    assert_eq!(assigned.format.name(), "qwen3");
    let (events, scrape) = read_scraped(
        Arc::unwrap_or_clone(assigned.format),
        "<|im_start|>assistant\n",
        "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": 1}}\n</tool_call>",
    );
    assert!(undeclared_calls(&events).is_empty(), "{events:?}");
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Event::Malformed { .. })),
        "{events:?}"
    );
    assert_eq!(
        calls_of(&events),
        vec![("lookup".to_string(), json!({"q": 1}))]
    );
    let outputs = line_with(
        &scrape,
        telemetry::OUTPUTS,
        &["table=\"qwen3\"", "outcome=\"clean\""],
    )
    .expect("the outputs counter");
    assert!(outputs.ends_with(" 1"), "{outputs}");
}

#[tokio::test(flavor = "current_thread")]
async fn a_whole_output_read_in_chunks_reads_as_the_one_read_in_one_piece() {
    use symphony::formats::minimax_m3;
    let assignment = Assignment {
        format: Arc::new(minimax_m3()),
        prompt: "]~b]ai\n".to_string(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        fold_reasoning: false,
        span: Span::none(),
        marked: Some(Arc::default()),
    };
    let decoder = |stop: Option<&str>| {
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
        StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig {
                stop_sequences: stop.map(str::to_string).into_iter().collect(),
                ..Default::default()
            },
            false,
        )
    };
    let in_one_piece = |ids: &[u32], stop: Option<&str>| {
        let mut decoder = decoder(stop);
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        let mut read = Events::new();
        let stopped = reader
            .read(&mut decoder, ids, &mut delta, &mut read)
            .expect("read");
        let events = format!("{:?}", read.into_owned().drain());
        (stopped, events, format!("{delta:?}"))
    };
    // A thought, its end and an answer, a character a token: 601 tokens.
    let output = format!(
        "{}</mm:think>{}",
        "a thought ".repeat(20),
        "an answer ".repeat(39)
    );
    let ids = |text: &str| -> Vec<u32> { text.chars().map(u32::from).collect() };
    let cases = [0, 1, 2, 255, 256, 257, 511, 512, 513, output.len()]
        .into_iter()
        .map(|len| (ids(&output[..len]), None))
        .chain((0..=output.len()).map(|at| {
            let stopped = format!("{}#!{}", &output[..at], &output[at..]);
            (ids(&stopped), Some("#!"))
        }));
    let mut stops = 0;
    for (ids, stop) in cases {
        let expected = in_one_piece(&ids, stop);
        let mut decoder = decoder(stop);
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
        let mut delta = Delta::default();
        let mut read = Events::new();
        let stopped = reader
            .read_whole(&mut decoder, &ids, &mut delta, &mut read)
            .await
            .expect("read");
        stops += usize::from(stopped);
        let events = format!("{:?}", read.into_owned().drain());
        assert_eq!(
            (stopped, events, format!("{delta:?}")),
            expected,
            "{} tokens, the stop {stop:?}",
            ids.len()
        );
    }
    assert_eq!(stops, output.len() + 1, "every swept stop fired");

    let turns = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&turns);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            counted.fetch_add(1, Ordering::Relaxed);
            tokio::task::yield_now().await;
        }
    });
    let ids = ids(&output);
    let mut decoder = decoder(None);
    let mut events = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut events).expect("a reader");
    let mut delta = Delta::default();
    let mut read = Events::new();
    reader
        .read_whole(&mut decoder, &ids, &mut delta, &mut read)
        .await
        .expect("read");
    other.abort();
    assert!(
        turns.load(Ordering::Relaxed) > 0,
        "the read of a long output held the thread to its end"
    );
}

#[test]
fn harmony_chat_with_kept_reasoning_returns_bodies_alone_streamed_and_whole() {
    use symphony::{adapt::chat::message, formats};

    const PROMPT: &str = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
    let declared = serde_json::to_value(tools()).expect("tools");
    let run = |table: Format,
               req_body: Value,
               constraint: Option<&(String, String)>,
               output: &str,
               streamed: bool| {
        let req = request(req_body);
        let provider = ProviderProfile::for_model(&req.model);
        let assignment = assign_for(
            Reading(Arc::new(table), false),
            Asks::Chat(&req),
            constraint,
            PROMPT,
            provider,
            || GrammarStart::Unknown,
        );
        let req_tools: Arc<[Tool]> = req.tools.clone().unwrap_or_default();
        let mut all = Vec::new();
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, req_tools, &mut events).expect("reader");
        all.extend(events.into_owned().drain());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
        let mut decoder = StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let ids: Vec<u32> = output.chars().map(u32::from).collect();
        if streamed {
            for id in ids {
                let mut delta = Delta::default();
                let mut step = Events::new();
                reader
                    .read(&mut decoder, &[id], &mut delta, &mut step)
                    .expect("read");
                all.extend(step.into_owned().drain());
            }
        } else {
            let mut delta = Delta::default();
            let mut step = Events::new();
            reader
                .read(&mut decoder, &ids, &mut delta, &mut step)
                .expect("read");
            all.extend(step.into_owned().drain());
        }
        let mut end = Events::new();
        reader
            .end(EngineFinish::Stop, who(), &mut end)
            .expect("end");
        all.extend(end.into_owned().drain());
        all
    };
    let summary = |events: &[Event<'_>]| {
        let msg = message(0, events).message;
        let calls: Vec<(String, String)> = msg
            .tool_calls
            .unwrap_or_default()
            .into_iter()
            .map(|c| (c.function.name, c.function.arguments.unwrap_or_default()))
            .collect();
        let rt = finished(events).map_or(0, |f| f.reasoning_tokens);
        (
            msg.content.unwrap_or_default(),
            msg.reasoning_content.unwrap_or_default(),
            calls,
            rt,
        )
    };

    for (name, table) in [("gpt_oss", formats::gpt_oss()), ("beam", formats::beam())] {
        for streamed in [false, true] {
            for (output, want_content) in [
                ("<|channel|>final<|message|>Hello", "Hello"),
                (
                    "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant\
                     <|channel|>final<|message|>Hello",
                    "Plan.Hello",
                ),
            ] {
                let evs = run(
                    table.clone(),
                    json!({"separate_reasoning": false}),
                    None,
                    output,
                    streamed,
                );
                assert!(
                    !evs.iter().any(|e| matches!(
                        e,
                        Event::Reasoning(_) | Event::ReasoningStart | Event::ReasoningEnd
                    )),
                    "{name} streamed={streamed} leaked reasoning events"
                );
                assert_eq!(
                    summary(&evs),
                    (want_content.to_string(), String::new(), vec![], 0),
                    "{name} streamed={streamed} {output:?}"
                );
            }
            // Control: separate_reasoning: true stays split and counts reasoning tokens.
            let split = run(
                table.clone(),
                json!({"separate_reasoning": true}),
                None,
                "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant\
                 <|channel|>final<|message|>Hello",
                streamed,
            );
            let (ct, rs, calls, rt) = summary(&split);
            assert_eq!(
                (ct.as_str(), rs.as_str(), calls.len()),
                ("Hello", "Plan.", 0)
            );
            assert!(rt > 0, "{name} expected reasoning_tokens > 0");
        }
    }

    // gpt_oss: commentary preamble, built-in tool aside, tool call, and forced call.
    for (output, req_body, want_ct, want_calls) in [
        (
            "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant\
             <|channel|>commentary<|message|>One moment.<|end|><|start|>assistant\
             <|channel|>final<|message|>Hello",
            json!({"separate_reasoning": false}),
            "Plan.One moment.Hello",
            vec![],
        ),
        (
            " to=python<|channel|>analysis<|message|>print(1)<|end|><|start|>assistant\
             <|channel|>final<|message|>Done.",
            json!({"separate_reasoning": false}),
            "print(1)Done.",
            vec![],
        ),
        (
            "<|channel|>commentary to=functions.lookup <|constrain|>json<|message|>\
             {\"q\": \"Paris\"}<|call|>",
            json!({"separate_reasoning": false, "tools": declared}),
            "",
            vec![("lookup".to_string(), "{\"q\": \"Paris\"}".to_string())],
        ),
        (
            "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant\
             <|channel|>commentary to=functions.lookup <|constrain|>json<|message|>\
             {\"q\": \"Paris\"}<|call|>",
            json!({"separate_reasoning": false, "tools": declared}),
            "Plan.",
            vec![("lookup".to_string(), "{\"q\": \"Paris\"}".to_string())],
        ),
    ] {
        for streamed in [false, true] {
            let evs = run(formats::gpt_oss(), req_body.clone(), None, output, streamed);
            assert_eq!(
                summary(&evs),
                (want_ct.to_string(), String::new(), want_calls.clone(), 0),
                "gpt_oss streamed={streamed} {output:?}"
            );
        }
    }

    // gpt_oss forced JSON-schema call with kept reasoning.
    let schema = (
        "json_schema".to_string(),
        r#"{"type":"object","properties":{"q":{"type":"string"}}}"#.to_string(),
    );
    let forced_evs = run(
        formats::gpt_oss(),
        json!({
            "separate_reasoning": false,
            "tools": declared,
            "tool_choice": {"type": "function", "function": {"name": "lookup"}}
        }),
        Some(&schema),
        "<|channel|>analysis<|message|>Plan.<|end|>{\"q\": \"Paris\"}",
        false,
    );
    assert_eq!(
        summary(&forced_evs),
        (
            "Plan.".to_string(),
            String::new(),
            vec![("lookup".to_string(), "{\"q\": \"Paris\"}".to_string())],
            0,
        )
    );

    // Beam without tools: thought header dropped, unwritten call stays in content.
    let beam_no_tools = run(
        formats::beam(),
        json!({"separate_reasoning": false}),
        None,
        "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant \
         to=lookup<|channel|>analysis <|constrain|>xml<|message|>\
         <rfl:parameter name=\"q\">\nParis\n</rfl:parameter><|call|>",
        false,
    );
    assert_eq!(
        summary(&beam_no_tools),
        (
            "Plan. to=lookup<|channel|>analysis <|constrain|>xml<|message|>\
             <rfl:parameter name=\"q\">\nParis\n</rfl:parameter>"
                .to_string(),
            String::new(),
            vec![],
            0,
        )
    );
    // Untabled json_schema + separate_reasoning: false strips headers, and every assign_for arm
    // keeps the separate_reasoning: true format when folding.
    for (name, table) in [("gpt_oss", formats::gpt_oss()), ("beam", formats::beam())] {
        let untabled_evs = run(
            table.clone(),
            json!({"separate_reasoning": false}),
            Some(&schema),
            "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant\
             <|channel|>final<|message|>{\"q\":\"Paris\"}",
            false,
        );
        assert_eq!(
            summary(&untabled_evs),
            (
                "Plan.{\"q\":\"Paris\"}".to_string(),
                String::new(),
                vec![],
                0,
            ),
            "{name} untabled json_schema leaked headers"
        );
        for (req_body, cons) in [
            (json!({}), None),
            (json!({}), Some(&schema)),
            (
                json!({
                    "tools": declared,
                    "tool_choice": {"type": "function", "function": {"name": "lookup"}}
                }),
                Some(&schema),
            ),
            (
                json!({"tools": declared, "tool_choice": "required"}),
                Some(&schema),
            ),
        ] {
            let mut kept_body = req_body.clone();
            kept_body["separate_reasoning"] = json!(false);
            let mut split_body = req_body;
            split_body["separate_reasoning"] = json!(true);
            let (kept_req, split_req) = (request(kept_body), request(split_body));
            let shared = Arc::new(table.clone());
            let a_kept = assign_for(
                Reading(Arc::clone(&shared), false),
                Asks::Chat(&kept_req),
                cons,
                PROMPT,
                ProviderProfile::for_model(&kept_req.model),
                || GrammarStart::Unknown,
            );
            let a_split = assign_for(
                Reading(shared, false),
                Asks::Chat(&split_req),
                cons,
                PROMPT,
                ProviderProfile::for_model(&split_req.model),
                || GrammarStart::Unknown,
            );
            assert!(a_kept.fold_reasoning, "{name}");
            assert!(!a_split.fold_reasoning, "{name}");
            assert_eq!(a_kept.format, a_split.format, "{name}");
        }
    }

    // Non-Harmony tables do not fold reasoning under separate_reasoning: false.
    let qwen_req = request(json!({"separate_reasoning": false}));
    let qwen_assign = assign_for(
        Reading(Table::Qwen3.shared(), false),
        Asks::Chat(&qwen_req),
        None,
        "",
        ProviderProfile::for_model(&qwen_req.model),
        || GrammarStart::Unknown,
    );
    assert!(!qwen_assign.fold_reasoning);
    let qwen_evs = run(
        Table::Qwen3.format(),
        json!({"separate_reasoning": false}),
        None,
        "<think>Plan.</think>\nHello",
        false,
    );
    assert_eq!(
        summary(&qwen_evs),
        (
            "<think>Plan.</think>\nHello".to_string(),
            String::new(),
            vec![],
            0,
        )
    );
}

#[test]
fn harmony_folded_reasoning_holds_leading_whitespace_like_content() {
    use symphony::{
        adapt::chat::{delta_without_role, message},
        formats,
    };

    const PROMPT: &str = "<|start|>user<|message|>Hi<|end|><|start|>assistant";
    let declared = serde_json::to_value(tools()).expect("tools");
    let run = |table: Format, req_body: Value, output: &str, streamed: bool| {
        let req = request(req_body);
        let assignment = assign_for(
            Reading(Arc::new(table), false),
            Asks::Chat(&req),
            None,
            PROMPT,
            ProviderProfile::for_model(&req.model),
            || GrammarStart::Unknown,
        );
        let req_tools: Arc<[Tool]> = req.tools.clone().unwrap_or_default();
        let mut all = Vec::new();
        let mut events = Events::new();
        let mut reader = Reader::new(&assignment, req_tools, &mut events).expect("reader");
        all.extend(events.into_owned().drain());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
        let mut decoder = StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let ids: Vec<u32> = output.chars().map(u32::from).collect();
        if streamed {
            for id in ids {
                let mut delta = Delta::default();
                let mut step = Events::new();
                reader
                    .read(&mut decoder, &[id], &mut delta, &mut step)
                    .expect("read");
                all.extend(step.into_owned().drain());
            }
        } else {
            let mut delta = Delta::default();
            let mut step = Events::new();
            reader
                .read(&mut decoder, &ids, &mut delta, &mut step)
                .expect("read");
            all.extend(step.into_owned().drain());
        }
        let mut end = Events::new();
        reader
            .end(EngineFinish::Stop, who(), &mut end)
            .expect("end");
        all.extend(end.into_owned().drain());
        all
    };

    // Blank thought followed by blank final releases "\n\t" once and records outcome="empty".
    for (name, table) in [("gpt_oss", formats::gpt_oss()), ("beam", formats::beam())] {
        let label = format!("table=\"{name}\"");
        for streamed in [false, true] {
            let scrape = rendered(|| {
                let evs = run(
                    table.clone(),
                    json!({"separate_reasoning": false}),
                    "<|channel|>analysis<|message|>\n<|end|><|start|>assistant\
                     <|channel|>final<|message|>\t",
                    streamed,
                );
                assert_eq!(content_events(&evs).0, vec!["\n\t"], "{name} {streamed}");
                let sse: Vec<Option<String>> = evs
                    .iter()
                    .filter_map(|e| delta_without_role(0, e))
                    .map(|c| c.delta.content)
                    .collect();
                assert_eq!(
                    sse,
                    vec![Some("\n\t".to_string()), None],
                    "{name} {streamed}"
                );
                assert_eq!(message(0, &evs).message.content, None, "{name} {streamed}");
            });
            let empty = line_with(
                &scrape,
                "smg_symphony_outputs_total",
                &[&label, "outcome=\"empty\""],
            )
            .expect("empty outcome counter");
            assert!(empty.ends_with(" 1"), "{name} {streamed}: {empty}");
            assert!(
                line_with(
                    &scrape,
                    "smg_symphony_outputs_total",
                    &[&label, "outcome=\"clean\""],
                )
                .is_none(),
                "{name} {streamed} recorded clean on blank answer: {scrape}"
            );
        }

        // U+001F strip space and cut blank thoughts release once as empty too.
        for (input, released) in [
            (
                "<|channel|>analysis<|message|>\u{1f}<|end|><|start|>assistant\
                 <|channel|>final<|message|>\t",
                "\u{1f}\t",
            ),
            ("<|channel|>analysis<|message|>\n", "\n"),
        ] {
            let evs = run(
                table.clone(),
                json!({"separate_reasoning": false}),
                input,
                true,
            );
            assert_eq!(content_events(&evs).0, vec![released], "{name} {input:?}");
        }
    }

    // Blank thought before a tool call emits no content delta (streamed or whole).
    for (name, table, call_output) in [
        (
            "gpt_oss",
            formats::gpt_oss(),
            "<|channel|>analysis<|message|>\n<|end|><|start|>assistant\
             <|channel|>commentary to=functions.lookup <|constrain|>json<|message|>\
             {\"q\": \"Paris\"}<|call|>",
        ),
        (
            "beam",
            formats::beam(),
            "<|channel|>analysis<|message|>\n<|end|><|start|>assistant \
             to=lookup<|channel|>analysis <|constrain|>xml<|message|>\
             <rfl:parameter name=\"q\">\nParis\n</rfl:parameter><|call|>",
        ),
    ] {
        for streamed in [false, true] {
            let evs = run(
                table.clone(),
                json!({"separate_reasoning": false, "tools": declared}),
                call_output,
                streamed,
            );
            assert!(
                content_events(&evs).0.is_empty(),
                "{name} streamed={streamed} emitted spurious content before call: {evs:?}"
            );
            let msg = message(0, &evs).message;
            assert_eq!(msg.content, None, "{name} streamed={streamed}");
            let calls = msg.tool_calls.unwrap_or_default();
            assert_eq!(calls.len(), 1, "{name} streamed={streamed}");
            assert_eq!(calls[0].function.name, "lookup");
        }
    }

    // Multi-chunk leading whitespace merges with non-whitespace (preserving token counts),
    // trailing whitespace inside an active thought streams directly, and a second blank thought
    // resets holdback so its whitespace is dropped.
    let streamed_lead = run(
        formats::gpt_oss(),
        json!({"separate_reasoning": false}),
        "<|channel|>analysis<|message|> \nPlan. <|end|><|start|>assistant\
         <|channel|>analysis<|message|>\n<|end|><|start|>assistant\
         <|channel|>final<|message|>Hello",
        true,
    );
    let first_content = streamed_lead
        .iter()
        .find_map(|e| match e {
            Event::Content(t) => Some((t.text.as_ref(), t.tokens)),
            _ => None,
        })
        .expect("first content");
    assert_eq!(first_content, (" \nP", Some(3)));
    assert_eq!(
        message(0, &streamed_lead).message.content.as_deref(),
        Some(" \nPlan. Hello")
    );
    let whole_lead = run(
        formats::gpt_oss(),
        json!({"separate_reasoning": false}),
        "<|channel|>analysis<|message|> \nPlan. <|end|><|start|>assistant\
         <|channel|>analysis<|message|>\n<|end|><|start|>assistant\
         <|channel|>final<|message|>Hello",
        false,
    );
    assert_eq!(
        message(0, &whole_lead).message.content.as_deref(),
        Some(" \nPlan. Hello")
    );

    // Events::text() preserves exact output byte order (<|message|>\n<|end|>, not <|end|>\n)
    // for blank folded thoughts, both whole and 1-char streamed.
    for (name, table) in [("gpt_oss", formats::gpt_oss()), ("beam", formats::beam())] {
        let blank_then_hello = "<|channel|>analysis<|message|> \n<|end|><|start|>assistant\
             <|channel|>final<|message|>Hello";
        for streamed in [false, true] {
            let evs = run(
                table.clone(),
                json!({"separate_reasoning": false}),
                blank_then_hello,
                streamed,
            );
            assert_eq!(
                message(0, &evs).message.content.as_deref(),
                Some("Hello"),
                "{name} streamed={streamed}"
            );
            let mut gathered = Events::new();
            for event in evs {
                gathered.push(event);
            }
            assert_eq!(
                gathered.text(),
                blank_then_hello,
                "{name} streamed={streamed} broke Events::text() byte order"
            );
        }
    }

    // tool_choice: "none" + forbidden call with leading "\t" inside arguments never leaks "\t"
    // into chat content, with or without a blank folded thought and for both separate_reasoning modes.
    let forbidden_call = "<|channel|>analysis<|message|>\n<|end|><|start|>assistant\
         <|channel|>commentary to=functions.lookup <|constrain|>json<|message|>\
         \t{\"q\": \"Paris\"}<|call|>";
    let forbidden_call_bare = "<|channel|>commentary to=functions.lookup <|constrain|>json\
         <|message|>\t{\"q\": \"Paris\"}<|call|>";
    for streamed in [false, true] {
        let scrape = rendered(|| {
            let evs = run(
                formats::gpt_oss(),
                json!({"separate_reasoning": false, "tools": declared, "tool_choice": "none"}),
                forbidden_call,
                streamed,
            );
            assert_eq!(content_events(&evs).0, vec!["\n"], "streamed={streamed}");
            let sse: Vec<Option<String>> = evs
                .iter()
                .filter_map(|e| delta_without_role(0, e))
                .map(|c| c.delta.content)
                .collect();
            assert_eq!(
                sse,
                vec![Some("\n".to_string()), None],
                "streamed={streamed}"
            );
            let msg = message(0, &evs).message;
            assert_eq!(msg.content, None, "streamed={streamed}");
            assert!(msg.tool_calls.is_none(), "streamed={streamed}");
            let mut dropped_only = Events::new();
            for event in evs {
                if !matches!(event, Event::Content(_)) {
                    dropped_only.push(event);
                }
            }
            assert_eq!(dropped_only.text(), forbidden_call, "streamed={streamed}");
        });
        let empty = line_with(
            &scrape,
            "smg_symphony_outputs_total",
            &["table=\"gpt_oss\"", "outcome=\"empty\""],
        )
        .expect("empty outcome counter");
        assert!(empty.ends_with(" 1"), "streamed={streamed}: {empty}");
        assert!(
            line_with(
                &scrape,
                "smg_symphony_outputs_total",
                &["table=\"gpt_oss\"", "outcome=\"clean\""],
            )
            .is_none(),
            "streamed={streamed} recorded clean on forbidden blank answer"
        );

        let scrape_sep = rendered(|| {
            let evs = run(
                formats::gpt_oss(),
                json!({"separate_reasoning": true, "tools": declared, "tool_choice": "none"}),
                forbidden_call_bare,
                streamed,
            );
            assert!(
                content_events(&evs).0.is_empty(),
                "separate_reasoning=true streamed={streamed} leaked call whitespace: {evs:?}"
            );
            let msg = message(0, &evs).message;
            assert_eq!(msg.content, None, "streamed={streamed}");
            assert!(msg.tool_calls.is_none(), "streamed={streamed}");
            let mut gathered = Events::new();
            for event in &evs {
                gathered.push(event.clone());
            }
            assert_eq!(gathered.text(), forbidden_call_bare, "streamed={streamed}");
            assert!(
                evs.iter().any(|e| matches!(
                    e,
                    Event::Dropped {
                        text,
                        why: DropReason::ForbiddenCall
                    } if text.text == "\t"
                )),
                "call-internal whitespace must be reclassified as ForbiddenCall"
            );
        });
        let empty_sep = line_with(
            &scrape_sep,
            "smg_symphony_outputs_total",
            &["table=\"gpt_oss\"", "outcome=\"empty\""],
        )
        .expect("empty outcome counter");
        assert!(
            empty_sep.ends_with(" 1"),
            "streamed={streamed}: {empty_sep}"
        );
    }

    // Prompt-begun thought preserves trailing whitespace ("\nOK") when substantive output follows
    // while releasing "\n\t" once with outcome="empty" on whitespace-only generation, keeping
    // Events::text() verbatim across both whole and 1-char streamed reads.
    let run_with_prompt_req =
        |table: Format, prompt_text: &str, body: Value, output: &str, streamed: bool| {
            let req = request(body);
            let assignment = assign_for(
                Reading(Arc::new(table), false),
                Asks::Chat(&req),
                None,
                prompt_text,
                ProviderProfile::for_model(&req.model),
                || GrammarStart::Unknown,
            );
            let mut all = Vec::new();
            let mut events = Events::new();
            let mut reader = Reader::new(&assignment, req.tools.unwrap_or_default(), &mut events)
                .expect("reader");
            all.extend(events.into_owned().drain());
            let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
            let mut decoder = StopSequenceDecoder::new(
                tokenizer,
                llm_tokenizer::StopSequenceConfig::default(),
                false,
            );
            let ids: Vec<u32> = output.chars().map(u32::from).collect();
            if streamed {
                for id in ids {
                    let mut delta = Delta::default();
                    let mut step = Events::new();
                    reader
                        .read(&mut decoder, &[id], &mut delta, &mut step)
                        .expect("read");
                    all.extend(step.into_owned().drain());
                }
            } else {
                let mut delta = Delta::default();
                let mut step = Events::new();
                reader
                    .read(&mut decoder, &ids, &mut delta, &mut step)
                    .expect("read");
                all.extend(step.into_owned().drain());
            }
            let mut end = Events::new();
            reader
                .end(EngineFinish::Stop, who(), &mut end)
                .expect("end");
            all.extend(end.into_owned().drain());
            assert_eq!(reader.tally.at(), output.len());
            all
        };
    let run_with_prompt =
        |table: Format, prompt_text: &str, sep: bool, output: &str, streamed: bool| {
            run_with_prompt_req(
                table,
                prompt_text,
                json!({"separate_reasoning": sep}),
                output,
                streamed,
            )
        };
    let begun_prompt = format!("{PROMPT}<|channel|>analysis<|message|>Plan");
    let empty_prompt = format!("{PROMPT}<|channel|>analysis<|message|>");
    let ws_prompt = format!("{PROMPT}<|channel|>analysis<|message|>\n  ");
    let continued = "\n<|end|><|start|>assistant<|channel|>final<|message|>OK";
    let continued_blank = "\n<|end|><|start|>assistant<|channel|>final<|message|>\t";
    let continued_three_blank =
        "\n<|end|><|start|>assistant<|channel|>analysis<|message|>\r<|end|><|start|>assistant\
         <|channel|>final<|message|>\t";
    let continued_second_thought =
        "\n<|end|><|start|>assistant<|channel|>analysis<|message|>Second";
    let continued_same_thought = " \nMore. <|end|><|start|>assistant<|channel|>final<|message|>OK";
    let continued_with_second_blank =
        "\n<|end|><|start|>assistant<|channel|>analysis<|message|>\t<|end|><|start|>assistant\
         <|channel|>final<|message|>OK";
    for (name, table) in [("gpt_oss", formats::gpt_oss()), ("beam", formats::beam())] {
        let label = format!("table=\"{name}\"");
        for streamed in [false, true] {
            let split = run_with_prompt(table.clone(), &begun_prompt, true, continued, streamed);
            let split_msg = message(0, &split).message;
            assert_eq!(split_msg.reasoning_content.as_deref(), Some("\n"), "{name}");
            assert_eq!(split_msg.content.as_deref(), Some("OK"), "{name}");

            let scrape_ok = rendered(|| {
                let kept =
                    run_with_prompt(table.clone(), &begun_prompt, false, continued, streamed);
                assert_eq!(
                    message(0, &kept).message.content.as_deref(),
                    Some("\nOK"),
                    "{name} streamed={streamed} dropped trailing whitespace of prompt-begun thought"
                );
                let mut gathered = Events::new();
                for event in kept {
                    gathered.push(event);
                }
                assert_eq!(
                    gathered.text(),
                    continued,
                    "{name} streamed={streamed} broke Events::text() on begun_prompt + OK"
                );
            });
            assert!(
                line_with(
                    &scrape_ok,
                    "smg_symphony_outputs_total",
                    &[&label, "outcome=\"clean\""],
                )
                .is_some_and(|line| line.ends_with(" 1")),
                "{name} streamed={streamed}: {scrape_ok}"
            );

            let scrape_blank = rendered(|| {
                let blank = run_with_prompt(
                    table.clone(),
                    &begun_prompt,
                    false,
                    continued_blank,
                    streamed,
                );
                assert_eq!(
                    content_events(&blank).0,
                    vec!["\n\t"],
                    "{name} streamed={streamed}"
                );
                let sse: Vec<Option<String>> = blank
                    .iter()
                    .filter_map(|e| delta_without_role(0, e))
                    .map(|c| c.delta.content)
                    .collect();
                assert_eq!(
                    sse,
                    vec![Some("\n\t".to_string()), None],
                    "{name} streamed={streamed}"
                );
                assert_eq!(
                    message(0, &blank).message.content,
                    None,
                    "{name} streamed={streamed}"
                );
                let mut dropped_only = Events::new();
                for event in blank {
                    if !matches!(event, Event::Content(_)) {
                        dropped_only.push(event);
                    }
                }
                assert_eq!(
                    dropped_only.text(),
                    continued_blank,
                    "{name} streamed={streamed} broke verbatim Events::text() on blank begun_prompt"
                );
            });
            assert!(
                line_with(
                    &scrape_blank,
                    "smg_symphony_outputs_total",
                    &[&label, "outcome=\"empty\""],
                )
                .is_some_and(|line| line.ends_with(" 1")),
                "{name} streamed={streamed}: {scrape_blank}"
            );
            assert!(
                line_with(
                    &scrape_blank,
                    "smg_symphony_outputs_total",
                    &[&label, "outcome=\"clean\""],
                )
                .is_none(),
                "{name} streamed={streamed} recorded clean on blank begun_prompt"
            );

            let three_blank = run_with_prompt(
                table.clone(),
                &begun_prompt,
                false,
                continued_three_blank,
                streamed,
            );
            assert_eq!(
                content_events(&three_blank).0,
                vec!["\n\r\t"],
                "{name} streamed={streamed}"
            );

            let cut_blank = run_with_prompt(table.clone(), &begun_prompt, false, "\n", streamed);
            assert_eq!(
                content_events(&cut_blank).0,
                vec!["\n"],
                "{name} streamed={streamed}"
            );

            let second_thought = run_with_prompt(
                table.clone(),
                &begun_prompt,
                false,
                continued_second_thought,
                streamed,
            );
            assert_eq!(
                message(0, &second_thought).message.content.as_deref(),
                Some("\nSecond"),
                "{name} streamed={streamed}"
            );
            let mut gathered = Events::new();
            for event in second_thought {
                gathered.push(event);
            }
            assert_eq!(
                gathered.text(),
                continued_second_thought,
                "{name} streamed={streamed} broke Events::text() across thought close"
            );

            let same_thought = run_with_prompt(
                table.clone(),
                &begun_prompt,
                false,
                continued_same_thought,
                streamed,
            );
            if streamed {
                let first = same_thought
                    .iter()
                    .find_map(|e| match e {
                        Event::Content(t) => Some((t.text.as_ref(), t.tokens)),
                        _ => None,
                    })
                    .expect("first content");
                assert_eq!(first, (" \nM", Some(3)), "{name}");
            }
            assert_eq!(
                message(0, &same_thought).message.content.as_deref(),
                Some(" \nMore. OK"),
                "{name} streamed={streamed}"
            );
            let mut gathered = Events::new();
            for event in same_thought {
                gathered.push(event);
            }
            assert_eq!(
                gathered.text(),
                continued_same_thought,
                "{name} streamed={streamed}"
            );

            let second = run_with_prompt(
                table.clone(),
                &begun_prompt,
                false,
                continued_with_second_blank,
                streamed,
            );
            assert_eq!(
                message(0, &second).message.content.as_deref(),
                Some("\nOK"),
                "{name} streamed={streamed} inherited prompt_begun into second thought"
            );
            let mut gathered = Events::new();
            for event in second {
                gathered.push(event);
            }
            assert_eq!(
                gathered.text(),
                continued_with_second_blank,
                "{name} streamed={streamed}"
            );

            for (kind, p) in [("empty", &empty_prompt), ("ws", &ws_prompt)] {
                let open = run_with_prompt(table.clone(), p, false, continued, streamed);
                assert_eq!(
                    message(0, &open).message.content.as_deref(),
                    Some("OK"),
                    "{name} {kind} prompt streamed={streamed}"
                );
            }
        }
    }

    // Prompt-begun "\n" followed by a forbidden call with call-internal "\t" releases only "\n" as
    // empty, while an allowed call keeps "\n" as content and preserves verbatim Events::text().
    let begun_call = "\n<|end|><|start|>assistant\
         <|channel|>commentary to=functions.lookup <|constrain|>json<|message|>\
         \t{\"q\": \"Paris\"}<|call|>";
    for streamed in [false, true] {
        let allowed = run_with_prompt_req(
            formats::gpt_oss(),
            &begun_prompt,
            json!({"separate_reasoning": false, "tools": declared}),
            begun_call,
            streamed,
        );
        assert_eq!(
            content_events(&allowed).0,
            vec!["\n"],
            "streamed={streamed}"
        );
        let allowed_msg = message(0, &allowed).message;
        assert_eq!(allowed_msg.content, None, "streamed={streamed}");
        assert_eq!(allowed_msg.tool_calls.unwrap_or_default().len(), 1);
        let mut gathered = Events::new();
        for event in allowed {
            gathered.push(event);
        }
        assert_eq!(gathered.text(), begun_call, "streamed={streamed}");

        let scrape = rendered(|| {
            let evs = run_with_prompt_req(
                formats::gpt_oss(),
                &begun_prompt,
                json!({"separate_reasoning": false, "tools": declared, "tool_choice": "none"}),
                begun_call,
                streamed,
            );
            assert_eq!(content_events(&evs).0, vec!["\n"], "streamed={streamed}");
            let msg = message(0, &evs).message;
            assert_eq!(msg.content, None, "streamed={streamed}");
            assert!(msg.tool_calls.is_none(), "streamed={streamed}");
        });
        assert!(
            line_with(
                &scrape,
                "smg_symphony_outputs_total",
                &["table=\"gpt_oss\"", "outcome=\"empty\""],
            )
            .is_some_and(|line| line.ends_with(" 1")),
            "streamed={streamed}: {scrape}"
        );
    }

    // Streaming many whitespace chunks inside a prompt-begun thought queues zero empty wrappers,
    // coalesces retained framing to O(1) events, and drains pending cleanly on both release paths.
    let feed_chunks = |table: Format, prompt_text: &str, chunks: &[&str]| {
        let req = request(json!({"separate_reasoning": false}));
        let assignment = assign_for(
            Reading(Arc::new(table), false),
            Asks::Chat(&req),
            None,
            prompt_text,
            ProviderProfile::for_model(&req.model),
            || GrammarStart::Unknown,
        );
        let mut all = Vec::new();
        let mut events = Events::new();
        let mut reader =
            Reader::new(&assignment, req.tools.unwrap_or_default(), &mut events).expect("reader");
        all.extend(events.into_owned().drain());
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
        let mut decoder = StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        for chunk in chunks {
            let ids: Vec<u32> = chunk.chars().map(u32::from).collect();
            let mut delta = Delta::default();
            let mut step = Events::new();
            reader
                .read(&mut decoder, &ids, &mut delta, &mut step)
                .expect("read");
            all.extend(step.into_owned().drain());
        }
        let mid_pending = reader
            .fold
            .as_ref()
            .map(|f| (f.pending.len(), f.pending.capacity()));
        let mut end = Events::new();
        reader
            .end(EngineFinish::Stop, who(), &mut end)
            .expect("end");
        all.extend(end.into_owned().drain());
        (all, reader, mid_pending)
    };

    let many_ws: String = "\n".repeat(120);
    let resume_tail = "More.<|end|><|start|>assistant<|channel|>final<|message|>OK";
    let resume_full = format!("{many_ws}{resume_tail}");
    for (name, table) in [("gpt_oss", formats::gpt_oss()), ("beam", formats::beam())] {
        // Feed only the 120 whitespace chunks first and verify zero pending wrappers allocated.
        let req = request(json!({"separate_reasoning": false}));
        let assignment = assign_for(
            Reading(Arc::new(table.clone()), false),
            Asks::Chat(&req),
            None,
            &begun_prompt,
            ProviderProfile::for_model(&req.model),
            || GrammarStart::Unknown,
        );
        let mut init = Events::new();
        let mut reader =
            Reader::new(&assignment, req.tools.unwrap_or_default(), &mut init).expect("reader");
        let tokenizer: Arc<dyn Tokenizer> = Arc::new(Refusing::default());
        let mut decoder = StopSequenceDecoder::new(
            tokenizer,
            llm_tokenizer::StopSequenceConfig::default(),
            false,
        );
        let mut streamed_evs = Vec::new();
        streamed_evs.extend(init.into_owned().drain());
        for _ in 0..120 {
            let mut delta = Delta::default();
            let mut step = Events::new();
            reader
                .read(&mut decoder, &[u32::from('\n')], &mut delta, &mut step)
                .expect("read");
            streamed_evs.extend(step.into_owned().drain());
        }
        let fold = reader.fold.as_ref().expect("fold");
        assert!(fold.pending.is_empty(), "{name}: queued empty wrappers");
        assert_eq!(fold.pending.capacity(), 0, "{name}: allocated pending vec");
        assert!(reader.framing.is_empty(), "{name}: queued empty framing");
        assert_eq!(
            reader.framing.capacity(),
            0,
            "{name}: allocated framing vec"
        );
        for ch in resume_tail.chars() {
            let mut delta = Delta::default();
            let mut step = Events::new();
            reader
                .read(&mut decoder, &[u32::from(ch)], &mut delta, &mut step)
                .expect("read");
            streamed_evs.extend(step.into_owned().drain());
        }
        assert!(
            reader.fold.as_ref().expect("fold").pending.is_empty(),
            "{name}: pending not drained on same-thought resume"
        );
        let mut end = Events::new();
        reader
            .end(EngineFinish::Stop, who(), &mut end)
            .expect("end");
        streamed_evs.extend(end.into_owned().drain());
        let first = streamed_evs
            .iter()
            .find_map(|e| match e {
                Event::Content(t) => Some((t.text.as_ref(), t.tokens)),
                _ => None,
            })
            .expect("first content");
        assert_eq!(first.0, format!("{many_ws}M"), "{name}");
        assert_eq!(first.1, Some(121), "{name}");
        assert_eq!(
            message(0, &streamed_evs).message.content.as_deref(),
            Some(format!("{many_ws}More.OK").as_str()),
            "{name}"
        );
        assert_eq!(reader.tally.at(), resume_full.len(), "{name}");
        let mut gathered = Events::new();
        for event in streamed_evs {
            gathered.push(event);
        }
        assert_eq!(gathered.text(), resume_full, "{name}");

        let (whole_evs, whole_reader, _) =
            feed_chunks(table.clone(), &begun_prompt, &[&resume_full]);
        assert_eq!(
            message(0, &whole_evs).message.content.as_deref(),
            Some(format!("{many_ws}More.OK").as_str()),
            "{name} whole"
        );
        assert_eq!(whole_reader.tally.at(), resume_full.len(), "{name} whole");

        // Adjacent retained Dropped { Wrapper } events coalesce into 1 pending event before flush.
        let framing_only = [
            "\n",
            "<|end|>",
            "<|start|>assistant<|channel|>analysis<|message|>",
            "<|end|>",
            "<|start|>assistant<|channel|>final<|message|>",
        ];
        let (_, _, mid) = feed_chunks(table.clone(), &begun_prompt, &framing_only);
        assert_eq!(mid.map(|(len, _)| len), Some(1), "{name}: did not coalesce");

        // Held continuation bytes advance tally.at in source order so FirstRun.at is chunk-invariant.
        let with_malformed = format!("{continued}<|start|>X");
        let char_chunks: Vec<String> = with_malformed.chars().map(|c| c.to_string()).collect();
        let char_refs: Vec<&str> = char_chunks.iter().map(String::as_str).collect();
        for (mode, chunks) in [
            ("whole", vec![with_malformed.as_str()]),
            ("split_after_ok", vec![continued, "<|start|>X"]),
            ("1char", char_refs),
        ] {
            let (evs, r, _) = feed_chunks(table.clone(), &begun_prompt, &chunks);
            assert_eq!(
                r.tally.first_run().expect("MarkerOutOfPlace").at,
                55,
                "{name} {mode}"
            );
            assert_eq!(r.tally.at(), with_malformed.len(), "{name} {mode}");
            assert!(
                r.fold.as_ref().expect("fold").pending.is_empty(),
                "{name} {mode}: pending not drained"
            );
            assert_eq!(
                r.tally.held_counts().0,
                3 + "<|start|>X".len() as u64,
                "{name} {mode}: shown includes held newline"
            );
            let mut g = Events::new();
            for event in evs {
                g.push(event);
            }
            assert_eq!(g.text(), with_malformed, "{name} {mode}");
        }

        let (_, blank_r, _) = feed_chunks(table.clone(), &begun_prompt, &[continued_blank]);
        assert_eq!(
            blank_r.tally.held_counts(),
            (0, 2, continued_blank.len() as u32),
            "{name}: blank continuation records dropped_space and dropped_tokens"
        );
    }
}
