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
use symphony::formats::Table;

use crate::routers::grpc::{
    regular::symphony::testing::{assign, constraint, *},
    utils::parse_json_schema_response,
};

/// A reader over `format` after `prompt`, fed `pieces` one by one, ended with `finish`.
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
        span: Span::none(),
        marked: Arc::default(),
    };
    // A step's events borrow its delta, as a stream's do: each piece is a step of its own,
    // its events taken owned before the next.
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

/// The content events and whether the last event is the `Finish`.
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
    // The recorded case: the thought closed at once, then nothing but newlines to the
    // forced length. The marker is the template's and stays dropped; the newlines are the
    // answer and go out as one content event, with the `Finish` still last.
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
    // The same over a table with tagged calls, whose template opens the thought in the
    // prompt: the output closes it at once, then nothing but newlines.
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
    // Whitespace alone from the first byte, under a stop.
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &newlines(3), EngineFinish::Stop);
    assert_eq!(content_events(&events).0, vec!["\n\n\n"]);
}

/// The same output as a whole chat message: the released whitespace folds into the message,
/// whose adapter leaves whitespace-only content out, as the Messages and Responses adapters
/// do; the output is still counted as `empty`, once.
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

/// The reader's half of a JSON answer on a prompt that closed the thought, for the table that
/// leaves the thought to the model: the prompt's replay leaves the reader past the thought, so
/// an answer that starts with the JSON is content that parses, and a thought written ahead of
/// it is content too, which no longer parses as the JSON the request asked for, whether or
/// not the reader knows the request is held to a JSON answer. So the answer's tag admits no
/// thought on such a prompt (`constraint::AnswerTag`).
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
                span: Span::none(),
                marked: Arc::default(),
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
    // Text after the lead: the table releases the lead as content before it; the reader
    // delivers nothing of its own.
    let pieces = ["</mm:think>", "\n", "\n", "Hello"];
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &pieces, EngineFinish::Stop);
    assert_eq!(content_of(&events), "\n\nHello");
    assert_eq!(content_events(&events).0.len(), 1, "{events:?}");
    // A call after the lead: the lead is the template's spacing and no content goes out.
    let pieces = [
        "</mm:think>\n]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"lookup\">",
        "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
    ];
    let events = read_pieces(minimax_m3(), "]~b]ai\n", &pieces, EngineFinish::Stop);
    assert_eq!(content_of(&events), "");
    assert!(events
        .iter()
        .any(|event| matches!(event, Event::ToolCallStart { .. })));
    // The template's separator alone is the template's: nothing goes out, and the output
    // is still empty.
    let events = read_pieces(
        minimax_m3(),
        "]~b]ai\n",
        &["]<]minimax[>["; 5],
        EngineFinish::Length,
    );
    assert_eq!(content_of(&events), "");
    // Whitespace inside a thought is reasoning as it arrives, so nothing is held for the end.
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

/// The generation prompt's tail of a table whose template opens the thought: the turn
/// opened, and its thought.
const GLM_PROMPT: &str = "<|assistant|><think>";

/// An output that answers with nothing but a call written as Python inside the block's
/// markers, after its thought (the recorded shape): the table refuses the block, never
/// content, so the client would read an empty answer under a finish. The reader releases the
/// block as one content event before the `Finish`, as the model wrote it: the marker that led
/// into it, its text and the marker that ended it; the thought stays reasoning; the whole
/// chat message carries the same content. The same when the stream's end cuts the block. The
/// output counts as malformed under its reasons, with the bytes released on its line.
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
        // The stream's end cuts the second of two such blocks: everything from the first
        // opener goes out, the `Finish` still last.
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

/// A call whose elements nest past the bound the JSON reader applies to every syntax
/// (`PartialJson::DEFAULT_MAX_DEPTH` containers, the arguments object counted) still reaches
/// the client as a call, and as no whole one: the member that crossed the bound is refused,
/// something the model put in the call that the client will not get, so no close is made up
/// for the call (the rule of every tagged syntax): its arguments are the containers the
/// reader took, open, which a strict reader refuses, and the output counts as malformed
/// under `invalid_arguments`, once.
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
        // The arguments object and the containers below it, as many as the reader takes,
        // all open: no close is made up for a call the syntax refused bytes in, and the
        // member that would have crossed the bound is unwritten.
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

/// Two closed blocks after the thought, with the template's newline between them: what goes
/// out is the output's own slice from the first opener to the last refused byte, the newline
/// and the second opener in their places, as one content event over one range, however the
/// stream cut it; the whole chat message carries the same text. A newline after the last
/// block stays the template's. A thought between two blocks stays reasoning: the blocks go
/// out around it, each from its opener.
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

/// A block that names no call, with the template's newline after its opener and between its
/// tags: the call syntax drops the whitespace it carried as wrapping, bytes of no marker, so
/// the opener stays the last marker before the block and the slice released begins at it,
/// the newlines in their places, at every cut; the range is the one slice.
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

/// The generation prompt's tail of a table whose template leaves the thought to the model:
/// the turn opened, nothing more.
const GLM4_PROMPT: &str = "<|assistant|>";

/// A table whose template writes a newline between the thought's close and the first call
/// (`</think>\n<tool_call>`) holds the newline as the template's spacing and drops it when
/// the block opens: the slice released begins at the opener, so the newline before it stays
/// the template's, as a newline after the block, before the stop, does, and the one before
/// the thought the model opens; the released range begins at the opener too. The whole chat
/// message carries the same content. Each output counts as malformed, once, never as empty.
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
        // The same syntax under a prompt that opens the thought, with a newline after the
        // block, before the stop.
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

/// A call written as Python inside the block's markers after the answer's text (the recorded
/// shape: a sentence, then the block): the table keeps the text as content and refuses the
/// block, and nothing comes after it, so the block is the tail of the answer. The reader
/// releases it, from its opener, as one content event after the text, right before the
/// `Finish`, as the model wrote it; the whole chat message carries the text and the block, one
/// after the other; the thought stays reasoning. The same at every cut, when the stream's end
/// cuts the block, with two blocks and the template's newline between them after the text,
/// and on other keyed tables, whose templates write a newline between the thought's close and
/// the text. Each output counts as malformed under its reason, never as empty, with the bytes
/// released on its line.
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
        // The stream's end cuts the block: what came of it goes out after the text.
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
        // Two blocks after the text, the template's newline between them: the slice from the
        // first opener to the last refused byte.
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
        // A block held before the text, then the text, then a block: the first is debris
        // beside the text (the table's rule), the hold starts over behind the text, and the
        // second goes out alone, from its opener.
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
        // Other keyed tables, whose templates write a newline after the thought's close.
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

/// A refused block that text or a call follows is debris, as the table says: nothing of it
/// goes out when text comes after the block, whether or not text came before it, when a
/// well-formed call follows it, before or after text, or when the block follows a call; a
/// thought alone does not make the block the answer. Two blocks and what stands between them
/// the same.
#[test]
fn a_refused_block_that_text_or_a_call_follows_stays_dropped() {
    use symphony::formats::glm;
    // What was held is let go when the answer comes after the block.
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
    // Text on both sides of the block: the text goes out, the block stays dropped.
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
    // A well-formed call after a block of prose: the call, and no content at all.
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
    // A well-formed call after the text and the block: the text and the call, nothing of
    // the block.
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
    // A block after a call: debris beside the call.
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
    // `json` and `xlam` read a bare JSON answer as a call: without tools the request asked
    // for none, so the table goes without its calls and the answer is the text it was, as
    // the legacy parsers leave it when they run no tool parser; a table with call markers
    // goes the same way.
    let json = names(Some("json"), None);
    let without = request(json!({}));
    let assigned = assign(ParserChoice::Symphony, &json, &without, None, PROMPT).expect("assigned");
    assert_eq!(assigned.format.name(), "json");
    assert_eq!(assigned.format.call_syntax(), None);
    let declared = serde_json::to_value(tools()).expect("tools");
    let with = request(json!({"tools": declared}));
    let assigned = assign(ParserChoice::Symphony, &json, &with, None, PROMPT).expect("assigned");
    assert!(assigned.format.call_syntax().is_some());
    let xlam = request(json!({"model": "Salesforce/Llama-xLAM-2-8b-fc-r"}));
    let by_registry = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &xlam,
        None,
        PROMPT,
    )
    .expect("assigned");
    assert_eq!(by_registry.format.name(), "xlam");
    assert_eq!(by_registry.format.call_syntax(), None);
    for named in ["inkling", "llama_nemotron"] {
        let assigned = assign(
            ParserChoice::Symphony,
            &names(Some(named), None),
            &without,
            None,
            PROMPT,
        )
        .expect("assigned");
        assert_eq!(assigned.format.name(), named);
        assert_eq!(assigned.format.call_syntax(), None);
    }
}

#[test]
fn explicit_names_win_over_the_registry() {
    // A table named for a model the registry does not know reads it; a legacy name reads
    // with its alias, or with no alias by a table of its own with the thought of the reasoning
    // name laid on; a table named for a model the registry reads with another wins, and
    // replays from its own opener.
    let unknown = request(json!({"model": "unknown"}));
    let ling = names(Some("ling"), Some("ling"));
    let assigned = assign(ParserChoice::Symphony, &ling, &unknown, None, PROMPT);
    assert_eq!(assigned.expect("assigned").format.name(), "ling");
    let aliased = names(Some("qwen"), Some("qwen3"));
    let assigned = assign(
        ParserChoice::Symphony,
        &aliased,
        &request(json!({})),
        None,
        PROMPT,
    );
    assert_eq!(assigned.expect("assigned").format.name(), "qwen3");
    let own_table = names(Some("sarashina"), Some("deepseek_r1"));
    let assigned = assign(
        ParserChoice::Symphony,
        &own_table,
        &request(json!({})),
        None,
        PROMPT,
    );
    assert_eq!(assigned.expect("assigned").format.name(), "sarashina");
    // A reasoning name alone a table reads the thought for leaves the choice to the registry:
    // a known model takes its table and the table's tag.
    let required = request(json!({"tool_choice": "required"}));
    let reasoning_only = names(None, Some("deepseek_r1"));
    assert!(constraint(
        ParserChoice::Symphony,
        &reasoning_only,
        &required,
        &tools(),
        false
    )
    .is_some());
    let assigned = assign(
        ParserChoice::Symphony,
        &reasoning_only,
        &request(json!({})),
        None,
        PROMPT,
    );
    assert_eq!(assigned.expect("assigned").format.name(), "qwen3");
    // One whose served name holds a part that marks no row reads by the table of that part's
    // calls, with the thought of the reasoning name laid on.
    let no_row = "acme/sarashina2-7b";
    let unknown_required = request(json!({"model": no_row, "tool_choice": "required"}));
    assert!(constraint(
        ParserChoice::Symphony,
        &reasoning_only,
        &unknown_required,
        &tools(),
        false
    )
    .is_some());
    let assigned = assign(
        ParserChoice::Symphony,
        &reasoning_only,
        &request(json!({"model": no_row})),
        None,
        PROMPT,
    );
    assert_eq!(assigned.expect("assigned").format.name(), "sarashina");
    // One a table answers to reads a model the registry does not know with that table.
    let assigned = assign(
        ParserChoice::Symphony,
        &names(None, Some("step3")),
        &unknown,
        None,
        PROMPT,
    );
    assert_eq!(assigned.expect("assigned").format.name(), "steptml");
    // `passthrough` alone is the choice to leave the thought as written: the registry's
    // table reads a known model, without its thought.
    let passthrough_only = names(None, Some("passthrough"));
    let assigned = assign(
        ParserChoice::Symphony,
        &passthrough_only,
        &request(json!({})),
        None,
        PROMPT,
    );
    assert_eq!(assigned.expect("assigned").format.name(), "qwen3");
    let kimi = names(Some("kimi_k3"), None);
    let assigned = assign(
        ParserChoice::Symphony,
        &kimi,
        &request(json!({})),
        None,
        PROMPT,
    );
    let assigned = assigned.expect("assigned");
    assert_eq!(assigned.format.name(), "kimi_k3");
    assert_eq!(
        assigned.prompt, PROMPT,
        "no Kimi opener in a Qwen prompt: the whole replays"
    );
    // The registry's own table named for its model keeps the model's turn opener.
    let exaone = request(json!({"model": "LGAI-EXAONE/K-EXAONE-236B-A23B"}));
    let prompt = "<|user|>hi<|endofturn|><|assistant|>\n<think>\n";
    let qwen3 = names(Some("qwen3"), Some("qwen3"));
    let by_name = assign(ParserChoice::Symphony, &qwen3, &exaone, None, prompt);
    let by_registry = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &exaone,
        None,
        prompt,
    );
    assert_eq!(
        by_name.expect("assigned").prompt,
        "<|assistant|>\n<think>\n"
    );
    assert_eq!(
        by_registry.expect("assigned").prompt,
        "<|assistant|>\n<think>\n"
    );
    // Under legacy the names change nothing.
    assert!(assign(ParserChoice::Legacy, &ling, &unknown, None, PROMPT).is_none());
}

/// The table Symphony reads `request`'s model with, under the default names and no templates.
fn table_of(request: &ChatCompletionRequest) -> Arc<Format> {
    reads(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request.model,
        &templates(),
    )
    .expect("read")
    .expect("a table")
}

/// The table assigned to `request`'s response, under the default names and no templates.
fn assigned_format(request: &ChatCompletionRequest) -> Arc<Format> {
    assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        request,
        None,
        PROMPT,
    )
    .expect("assigned")
    .format
}

#[test]
fn the_requests_asks_take_a_variant_of_the_table_and_do_not_switch_the_reader() {
    // A request that keeps the thought in the content, or asks for no calls, is read by the
    // same table without its thought or its calls; the constraint is the full table's.
    let declared = serde_json::to_value(tools()).expect("tools");
    let kept =
        request(json!({"tools": declared, "tool_choice": "required", "separate_reasoning": false}));
    assert_eq!(
        *assigned_format(&kept),
        Arc::unwrap_or_clone(table_of(&kept)).without_reasoning()
    );
    assert!(constraint(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &kept,
        &tools(),
        false
    )
    .is_some());
    let no_calls = request(json!({"tool_choice": "none"}));
    assert_eq!(
        *assigned_format(&no_calls),
        Arc::unwrap_or_clone(table_of(&no_calls)).without_calls()
    );
    assert!(constraint(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &no_calls,
        &tools(),
        false
    )
    .is_none());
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
    // The third sayer of the rule: a table whose model writes a call whatever the request
    // declares (`Format::reads_calls_without_tools`). No tool is declared and the profile
    // reads calls only with them, yet the table keeps its calls, and a `tool_choice` of
    // `none` forbids every one for the reader to drop; a table without the word goes without
    // its calls for the same request.
    let undeclared = request(json!({"messages": retry_messages()}));
    let refused = request(json!({"messages": retry_messages(), "tool_choice": "none"}));
    let provider = ProviderProfile::for_model(&undeclared.model);
    assert!(!scans_for_tool_calls_for(&undeclared, provider, false));
    assert!(scans_for_tool_calls_for(&undeclared, provider, true));
    let assigned = |table: &Format, asks: Asks<'_>| {
        assign_for(
            Reading::Table(Arc::new(table.clone()), false),
            false,
            asks,
            None,
            PROMPT,
            provider,
            || GrammarStart::Unknown,
        )
        .expect("a table decision is an assignment")
    };
    // The table as the request's reasoning leaves it, its calls kept or not.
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
    // The legacy path scans a response for calls when the request declares tools, an empty
    // list included, or when the model's provider reads calls without any; the table keeps
    // its calls exactly then, so a call the conversation established comes back as a call
    // under either parser, and a `tool_choice` of `none` keeps them for the reader to drop.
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
    let forbidden = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &refused,
        None,
        PROMPT,
    )
    .expect("assigned");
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
    // A Messages request: declared tools, an empty list included, keep the calls; none
    // declared drops them, as the legacy path runs its tool parser on `tools` alone.
    let messages = |extra: Value| {
        super::assign(
            ParserChoice::Symphony,
            &ModelNames::default(),
            Asks::for_messages(&message_request(extra), false),
            None,
            PROMPT,
            &templates(),
        )
        .expect("read")
        .expect("assigned")
        .format
    };
    assert!(messages(json!({"tools": []})).call_syntax().is_some());
    assert_eq!(messages(json!({})).call_syntax(), None);
}

/// A chat request's `json_object` or `json_schema` response format, and a Messages request's
/// output format, reach the assignment as `json_answer`; a text format and a request that
/// asks for none read as before.
#[test]
fn a_request_held_to_a_json_answer_assigns_a_reader_that_knows_it() {
    let chat = |extra: Value| {
        assign(
            ParserChoice::Symphony,
            &ModelNames::default(),
            &request(extra),
            None,
            PROMPT,
        )
        .expect("assigned")
        .json_answer
    };
    assert!(chat(json!({"response_format": {"type": "json_object"}})));
    assert!(chat(json!({"response_format": {
        "type": "json_schema",
        "json_schema": {"name": "city", "schema": {"type": "object"}},
    }})));
    assert!(!chat(json!({"response_format": {"type": "text"}})));
    assert!(!chat(json!({})));
    let messages = |extra: Value| {
        super::assign(
            ParserChoice::Symphony,
            &ModelNames::default(),
            Asks::for_messages(&message_request(extra), false),
            None,
            PROMPT,
            &templates(),
        )
        .expect("read")
        .expect("assigned")
        .json_answer
    };
    assert!(messages(json!({"output_config": {
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }})));
    assert!(!messages(json!({})));
}

/// A chat request's `ignore_eos` reaches the assignment as `past_the_end`, so the reader's
/// tally knows the output carries an unconstrained tail; a request without it, and a
/// Messages request, which cannot ask it, read as before.
#[test]
fn a_request_that_ignores_the_end_assigns_a_reader_that_knows_it() {
    let forced = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request(json!({"ignore_eos": true})),
        None,
        PROMPT,
    )
    .expect("assigned");
    assert!(forced.past_the_end);
    assert_eq!(forced.format.name(), "qwen3");
    let plain = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request(json!({})),
        None,
        PROMPT,
    )
    .expect("assigned");
    assert!(!plain.past_the_end);
    let messages = super::assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        Asks::for_messages(&message_request(json!({})), false),
        None,
        PROMPT,
        &templates(),
    )
    .expect("read")
    .expect("assigned");
    assert!(!messages.past_the_end);
}

#[test]
fn a_known_model_is_assigned_its_table_and_the_prompts_replay() {
    let assignment = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request(json!({})),
        None,
        PROMPT,
    )
    .expect("assigned");
    assert_eq!(assignment.format.name(), "qwen3");
    assert_eq!(assignment.prompt, "<|im_start|>assistant\n<think>\n");
}

#[test]
fn an_unknown_model_is_assigned_the_plain_table_and_a_json_schema_constraint_is_read() {
    let plain = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request(json!({"model": "unknown"})),
        None,
        PROMPT,
    )
    .expect("the plain table reads a model no rule reads");
    assert_eq!(plain.format.name(), "plain");
    // A schema with no call forced is an answer: the table reads it without its calls.
    let schema = ("json_schema".to_string(), "{}".to_string());
    let answer = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request(json!({})),
        Some(&schema),
        PROMPT,
    )
    .expect("the table reads an answer under the schema");
    assert_eq!(
        *answer.format,
        (*table_of(&request(json!({})))).clone().without_calls()
    );
    assert_eq!(answer.forcing, None);
    let tag = ("structural_tag".to_string(), "{}".to_string());
    assert!(assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &request(json!({})),
        Some(&tag),
        PROMPT
    )
    .is_some());
}

/// The two calls a JSON schema forces, as the request asks and as the model writes them
/// after a thought the prompt opened: the function the request names, whose JSON is the
/// arguments alone, and a required call, whose JSON is the list.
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

/// The reasoning text among `events`.
fn thought_of(events: &[Event<'_>]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Reasoning(text) => Some(&*text.text),
            _ => None,
        })
        .collect()
}

/// A call the gateway's JSON schema forces, on an engine that holds the output to the schema
/// once the model's thought is over: the output thinks, closes the thought and then writes
/// the JSON. The model's table reads it with its forced call, so the thought is reasoning and
/// the call holds the JSON alone, for the function the request names and for a required
/// call's list. No legacy parser reads it, and the output counts under the model's table.
#[test]
fn a_forced_call_under_the_schema_keeps_the_thought_the_models_table_reads() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    for (choice, forcing, _, output) in forced_under_the_schema() {
        let forced = request(json!({
            "tools": declared.clone(), "tool_choice": choice, "separate_reasoning": true,
        }));
        let assignment = assign(
            ParserChoice::Symphony,
            &ModelNames::default(),
            &forced,
            Some(&schema),
            PROMPT,
        )
        .expect("the model's table reads the forced call");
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

/// The JSON-schema pair the older registry writes for `forced`'s call over `tools`, the ones
/// its choice calls, as request building passes it: a named function's parameters, or the
/// list of a required call.
fn schema_of(forced: &ChatCompletionRequest, tools: &[Tool]) -> (String, String) {
    let schema = tool_parser::ParserFactory::new()
        .registry()
        .generate_tool_constraint(
            None,
            tools,
            forced.tool_choice.as_ref().expect("a choice"),
            false,
        )
        .expect("a constraint")
        .expect("the older registry's schema")
        .to_tuple();
    assert_eq!(schema.0, "json_schema");
    schema
}

/// What the reader of `forced`'s call under `schema` reads of an output in `pieces`, each a
/// step of its own, after the tests' prompt, for workers that start a grammar at `start`
/// together: the thought, the content and the calls.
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

/// The events of that reading, the prompt's replay first.
fn forced_events(
    forced: &ChatCompletionRequest,
    schema: &(String, String),
    tools: &[Tool],
    start: GrammarStart,
    pieces: &[&str],
) -> Vec<Event<'static>> {
    let assignment = assign_for(
        Reading::Table(Table::Qwen3.shared(), false),
        false,
        Asks::Chat(forced),
        Some(schema),
        PROMPT,
        ProviderProfile::for_model(&forced.model),
        || start,
    )
    .expect("the model's table reads the forced call");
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

/// The forced request of the tests' `lookup` tool under `choice`, the reasoning separated or
/// kept in the content, with the schema pair it is sent with.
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

/// The same request on workers that do not say where they start a grammar: the output is the
/// JSON alone, where the engine held it to the schema from the first token, or the thought,
/// its close and the JSON, and its first bytes say which. The assignment keeps the prompt's
/// replay and names the JSON's opener, and the reader replays nothing until the output
/// decides: the opener and then a byte the JSON writes after it make the output the call
/// from the opener, and any other output is read where the replay leaves the reader, the
/// thought as reasoning, or as content where the request keeps it there, and then the call.
#[test]
fn a_forced_call_on_workers_that_do_not_say_starts_where_the_outputs_first_bytes_say() {
    let call = vec![("lookup".to_string(), json!({"q": 1}))];
    for (choice, forcing, _, thought_first) in forced_under_the_schema() {
        let (_, json_alone) = thought_first
            .split_once("</think>")
            .expect("a thought first");
        // The same JSON with whitespace after its opener, as a grammar lets a model write it.
        let spaced = format!("{}\n {}", &json_alone[..1], &json_alone[1..]);
        for separate_reasoning in [true, false] {
            let (forced, schema) = forced_lookup(&choice, separate_reasoning);
            let assignment = assign(
                ParserChoice::Symphony,
                &ModelNames::default(),
                &forced,
                Some(&schema),
                PROMPT,
            )
            .expect("the model's table reads the forced call");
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
                // Whitespace decides nothing, and neither does the opener alone: the byte
                // after them does, and what came before it is read with the rest as the
                // start it names reads it, whether it came with that byte or in steps of
                // its own before it.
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
            // The opener, the whitespace after it and the rest, each a step of its own: the
            // two held steps are read with the third, which decides.
            let pieces = [&spaced[..1], &spaced[1..3], &spaced[3..]];
            let said = read(GrammarStart::Unknown, &pieces);
            assert_eq!(said, read(GrammarStart::FirstToken, &pieces), "{pieces:?}");
            assert_eq!(said.2, call, "{pieces:?}");
        }
    }
}

/// A thought that begins with the JSON's own opener, on workers that do not say: the byte
/// after the opener is none the JSON writes there, so the output is read where the prompt's
/// replay leaves the reader, as on workers that start a grammar once the thought is over:
/// the thought, its first byte included, and then the call. That byte tells it whether it
/// comes in the opener's step or in a later one, behind whitespace or not, and a second
/// opener is such a byte, whatever follows it: the opener is looked for once.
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

/// The JSON alone on workers that do not say: after its opener comes a byte the JSON writes
/// there, a member's key or the closing brace after an object's brace, a call's brace or the
/// closing bracket after a list's bracket, behind whitespace or not. Every such output is
/// read as on workers that hold the output to the schema from the first token, cut anywhere
/// into two steps: none of it is taken for the thought the prompt opened.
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

/// A named function whose arguments the schema does not hold to an object, on workers that
/// do not say: its JSON alone may open with any byte, so no opener tells it from a thought.
/// With the reasoning kept in the content the reader starts in the call, as on workers that
/// hold the output from the first token: read after the replay, that JSON would be content
/// and no call. With the reasoning separated the opener stays named, and a JSON that opens
/// otherwise is read after the replay, as the thought the prompt opened. A schema whose root
/// says `object` names the opener on both sides.
#[test]
fn a_named_call_not_held_to_an_object_starts_in_the_call_where_the_thought_is_kept() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let object = json!({"type": "object", "properties": {"q": {"type": "integer"}}});
    for (parameters, held_to_an_object, written) in [
        (Some(object), true, vec![json!({"q": 1}), json!({})]),
        // A function declared without parameters is sent the empty schema: any value.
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
            let assignment = assign(
                ParserChoice::Symphony,
                &ModelNames::default(),
                &forced,
                Some(&schema),
                PROMPT,
            )
            .expect("the model's table reads the forced call");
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
                    // The stated limit: no byte tells this JSON from a thought, and it is
                    // read as on workers that start a grammar once the thought is over.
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

/// The root of a schema's text holds the output to an object where it says so, and nowhere
/// else: a root that names no type, a list of types or another type, a root that is no
/// object of keywords, and a text that is no JSON all leave the first byte open.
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

/// The steps held before the start is decided keep their tokens, each span at its place in
/// the joined text: the opener's token and a token of whitespace, read as two steps, are
/// held as two spans one after the other, and the step that decides feeds them to the engine
/// ahead of its own, so the call holds every byte.
#[test]
fn the_steps_held_before_the_start_is_decided_keep_each_tokens_span_at_its_place() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let (forced, schema) = forced_lookup(&named, true);
    let assignment = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &forced,
        Some(&schema),
        PROMPT,
    )
    .expect("the model's table reads the forced call");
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

/// An output that never decides its start, on workers that do not say: whitespace alone,
/// nothing, or the opener with nothing after it, as an output cut there by its length. Its
/// end starts the reader where the prompt's replay leaves it, and the output ends as it does
/// for workers that start a grammar once the thought is over.
#[test]
fn a_forced_call_whose_output_never_decides_ends_after_the_prompts_replay() {
    for (choice, forcing, _, _) in forced_under_the_schema() {
        let (forced, schema) = forced_lookup(&choice, true);
        let read = |start: GrammarStart, output: &str| {
            let assignment = assign_for(
                Reading::Table(Table::Qwen3.shared(), false),
                false,
                Asks::Chat(&forced),
                Some(&schema),
                PROMPT,
                ProviderProfile::for_model(&forced.model),
                || start,
            )
            .expect("the model's table reads the forced call");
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

/// The output's first [`DECIDING_BYTES`] decide, wherever the steps cut them, on workers
/// that do not say. Whitespace is the JSON's until a byte says otherwise: a run of it that
/// fills those bytes, ahead of the opener or behind it, starts the reader in the call, so
/// the JSON behind it is the call, and a thought behind it is read as workers that hold the
/// output to the schema from the first token read it, the stated limit. One byte short of
/// them the next byte still decides: the JSON there is the call and a thought is read after
/// the prompt's replay.
#[test]
fn whitespace_that_fills_the_outputs_deciding_bytes_starts_the_reader_in_the_call() {
    // One call of the tool whose arguments, as written, are the JSON the model meant.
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
        // Behind the opener, itself the first of the deciding bytes.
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
                // The stated limit: the thought behind whitespace that fills them.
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

/// What the reader keeps while the output decides nothing stays short of the deciding
/// bytes, however long the model writes whitespace, ahead of the opener or behind it: a
/// byte a step, each held, until the byte that fills them starts the reader, after which
/// nothing is held. A step that brings more than them at once is not held at all.
#[test]
fn the_reader_holds_less_than_the_deciding_bytes_before_it_starts() {
    let named = json!({"type": "function", "function": {"name": "lookup"}});
    let (forced, schema) = forced_lookup(&named, true);
    let assignment = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &forced,
        Some(&schema),
        PROMPT,
    )
    .expect("the model's table reads the forced call");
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

/// The steps of `tokens` read through a decoder that stops at `stops`, then the output's
/// end, on workers that start a grammar at `start` together: whether each step stopped, and
/// the events.
fn read_stopping(
    forced: &ChatCompletionRequest,
    schema: &(String, String),
    start: GrammarStart,
    stops: llm_tokenizer::StopSequenceConfig,
    steps: &[&[u32]],
) -> (Vec<bool>, Vec<Event<'static>>) {
    let assignment = assign_for(
        Reading::Table(Table::Qwen3.shared(), false),
        false,
        Asks::Chat(forced),
        Some(schema),
        PROMPT,
        ProviderProfile::for_model(&forced.model),
        || start,
    )
    .expect("the model's table reads the forced call");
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

/// A token whose bytes the stop decoder keeps back while the start is undecided (they may
/// begin a stop sequence) is held as its span alone, and the step that decides feeds it to
/// the engine ahead of its own: the output reads as on workers whose start is known, token
/// for token.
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
    // The thought, the calls and the tokens the engine counted for the thought.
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

/// A stop the decoder meets while the start is undecided ends the output there: the step
/// says so, as a step read after the start does, and the end reads what was held, as on
/// workers that start a grammar once the thought is over.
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

/// A schema with no call forced is an answer: the table reads it without its calls, so the
/// thought the prompt opened is reasoning and the JSON after its close is content, a call's
/// marker inside it included.
#[test]
fn an_answer_under_the_schema_is_the_thought_and_then_content_with_no_call() {
    let schema = ("json_schema".to_string(), "{}".to_string());
    let answer = request(json!({
        "tools": serde_json::to_value(tools()).expect("tools"), "separate_reasoning": true,
    }));
    let assignment = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &answer,
        Some(&schema),
        PROMPT,
    )
    .expect("the model's table reads the answer");
    assert_eq!(assignment.forcing, None);
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let events = read_tail(&mut reader, r#"plan</think>{"a": "<tool_call>"}"#);
    assert_eq!(thought_of(&events), "plan", "{events:?}");
    assert_eq!(content_of(&events), r#"{"a": "<tool_call>"}"#, "{events:?}");
    assert!(calls_of(&events).is_empty(), "{events:?}");
}

/// Every table of the registry, the call forced by name and as required: the assignment
/// under the schema is the table's own forced variant, named by the table, with the forced
/// function's name where the request names one. The crate reads a thought and then the JSON
/// with that variant on every table, so the two together are every table under both choices
/// (its case `every_table_reads_a_forced_call_after_each_way_into_its_thought`).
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
                Reading::Table(table.shared(), false),
                false,
                Asks::Chat(&forced),
                Some(&schema),
                PROMPT,
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            )
            .expect("a table reads");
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

/// The ids of the calls among `events`.
fn ids_of(events: &[Event<'_>]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::ToolCallStart { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect()
}

/// Under a choice that forbids some calls a family that numbers its ids by the conversation
/// numbers the calls returned: a call kept after a dropped one takes the id of the place it
/// is returned in, so the first call of the next turn, counted on from the one call the
/// history then holds, takes a different id.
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
        // The second turn's history holds the one call the first turn returned.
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
                Reading::Table(table.shared(), false),
                false,
                Asks::Chat(&forced),
                Some(&schema),
                "",
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            )
            .expect("the table reads the forced call");
            let mut replayed = Events::new();
            let mut reader =
                Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
            let events = read_tail(&mut reader, list);
            assert_eq!(ids_of(&events), [id], "{model}: {events:?}");
        }
    }
}

/// Two calls kept after a dropped one take the ids of the first two places, where the family
/// numbers its ids by the conversation.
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
            Reading::Table(table.shared(), false),
            false,
            Asks::Chat(&forced),
            Some(&schema),
            "",
            ProviderProfile::for_model(&forced.model),
            || GrammarStart::Unknown,
        )
        .expect("the table reads the forced call");
        let mut replayed = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
        let events = read_tail(&mut reader, list);
        assert_eq!(ids_of(&events), ids, "{model}: {events:?}");
    }
}

/// The `kimi` table reads in the place of the legacy parsers, which numbered a Kimi model's
/// calls by the conversation: each call takes the family's id, counted on from the call the
/// history holds, where the model wrote the first number again.
#[test]
fn the_calls_of_a_table_that_gives_way_take_the_familys_id() {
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
        Reading::Table(Table::Kimi.shared(), false),
        false,
        Asks::Chat(&asked),
        None,
        "",
        ProviderProfile::for_model(&asked.model),
        || GrammarStart::Unknown,
    )
    .expect("the table reads the call");
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let events = read_tail(
        &mut reader,
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.lookup:0<|tool_call_argument_begin|>{\"q\": 1}<|tool_call_end|><|tool_calls_section_end|>",
    );
    assert_eq!(ids_of(&events), ["functions.lookup:1"], "{events:?}");
}

/// A forced call's JSON has no header for the table to take an id from. On a family that
/// numbers its ids by the conversation the reader gives the family's id, as the older forced
/// arm does: the K2 line's `functions.{name}:{n}` and the K3 line's `{name}_{n}`, counted on
/// from the calls the history holds, for the function the request names and for a required
/// call's list. Every other model keeps the id the table mints.
#[test]
fn a_forced_call_takes_the_familys_id_where_the_family_numbers_its_ids() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    // Two calls in the history: the forced calls are the conversation's third and fourth.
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
                Reading::Table(table.shared(), false),
                false,
                Asks::Chat(&forced),
                Some(&schema),
                "",
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            )
            .expect("the table reads the forced call");
            let mut replayed = Events::new();
            let mut reader =
                Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
            let events = read_tail(&mut reader, output);
            assert_eq!(ids_of(&events), expected, "{model}: {events:?}");
        }
    }
    // A model whose ids are minted: the table's id stands.
    let minted = request(json!({
        "messages": history, "tools": declared, "tool_choice": named,
    }));
    let assignment = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &minted,
        Some(&schema),
        PROMPT,
    )
    .expect("the table reads the forced call");
    assert_eq!(assignment.forced_ids, None);
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let ids = ids_of(&read_tail(&mut reader, r#"plan</think>{"q": 1}"#));
    assert!(
        matches!(ids.as_slice(), [id] if id.starts_with("call_")),
        "{ids:?}"
    );
}

/// The events of `output` read as two deltas cut at `cut`, then ended by a stop, owned.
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

/// The JSON a schema forces reads through every table as the older arm reads it: the same
/// calls by name and by JSON value and no content, for the function the request names and
/// for a required call's list, whole and cut anywhere into two deltas. The output is the
/// JSON alone after a prompt that opens no thought, which every table reads from its
/// arguments state: a table without a thought has no other, and a table with one was
/// written none.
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
        let (older, rest) =
            parse_json_schema_response(output, forced.tool_choice.as_ref(), &forced.model, 0);
        assert_eq!(rest, "");
        let older: Vec<(String, Value)> = older
            .expect("the older arm reads the calls")
            .into_iter()
            .map(|call| {
                let arguments = call.function.arguments.expect("arguments");
                let arguments = serde_json::from_str(&arguments).expect("arguments as JSON");
                (call.function.name, arguments)
            })
            .collect();
        for table in Table::ALL {
            let assignment = assign_for(
                Reading::Table(table.shared(), false),
                false,
                Asks::Chat(&forced),
                Some(&schema),
                "",
                ProviderProfile::for_model(&forced.model),
                || GrammarStart::Unknown,
            )
            .expect("a table reads");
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
    assert_eq!(engine_finish("stop"), EngineFinish::Stop);
    assert_eq!(engine_finish("length"), EngineFinish::Length);
    assert_eq!(engine_finish("abort"), EngineFinish::Abort);
    assert_eq!(
        engine_finish("failed"),
        EngineFinish::Other("failed".to_string())
    );
}

/// The assignment's `json_answer` reaches the reader's engine: a JSON answer that spells the
/// table's message close inside a string comes back whole under it, with no malformed run,
/// where the table alone reads the spelling as the close.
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
            span: Span::none(),
            marked: Arc::default(),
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
    // The table whose messages say their kind after their opener, as a request without tools
    // reads it, over the two outputs an engine that starts a JSON answer's grammar after its
    // own reasoning parser lets the model write: the text marker twice, or a second thought
    // opened inside the answer's message; and over the answer's marker written inside the
    // thought, which starts the answer there, as the family's own parsers read it. The
    // client sees the bare JSON as content, the thoughts as reasoning, and the reader reads
    // no malformed run.
    let assignment = Assignment {
        format: Arc::new(symphony::formats::inkling().without_calls()),
        prompt: "<|message_model|>".to_string(),
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        span: Span::none(),
        marked: Arc::default(),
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
    // The keyed syntax as a live stream carries it: the model skips the value's closing tag,
    // writes the call's closing marker and then its stop token, which the engine hides. The
    // message carries one call whose arguments parse, the value every byte the model wrote,
    // under `tool_calls`; the output is counted malformed under the marker's reason.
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
        span: Span::none(),
        marked: Arc::default(),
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
        span: Span::none(),
        marked: Arc::default(),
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
        // One byte read whole, then the token no character carries: the output fails after
        // one byte, outside the span, as a stream's reading runs.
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
    // The streamed order: the access line goes out first, then two choices' readers built
    // from one assignment end outside the span, the first with an unterminated call and the
    // second with nothing. The first output's line is written inside the request span with
    // the fields just marked, and the second reading leaves the first's mark. The table is
    // one no other test of this binary reads, so its line buckets hold both lines, and each
    // line is found by its own fields: a suppressed line fails the test instead of passing it.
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
        span: Span::none(),
        marked: Arc::default(),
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
        // The output is over: its end counts nothing more.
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
        reads(ParserChoice::Symphony, names, &request.model, &templates)
    };
    // The template's table reads the model the registry knows with another table, named
    // on both sides or on either alone.
    for names in [&hf, &names(Some("hf"), None), &names(None, Some("hf"))] {
        let format = read(names, &request(json!({})))
            .expect("read")
            .expect("a table");
        assert_eq!(format.name(), "response_template");
    }
    assert!(
        reads(ParserChoice::Legacy, &hf, "Qwen/Qwen3-8B", &templates)
            .expect("read")
            .is_none()
    );
    // What the request asks of the channels takes a variant of the templates' table.
    let kept = request(json!({"separate_reasoning": false}));
    let assigned = super::assign(
        ParserChoice::Symphony,
        &hf,
        Asks::Chat(&kept),
        None,
        PROMPT,
        &templates,
    )
    .expect("read")
    .expect("assigned");
    assert_eq!(
        *assigned.format,
        Arc::unwrap_or_clone(read(&hf, &kept).expect("read").expect("a table"))
            .without_calls()
            .without_reasoning()
    );
    // A model with no table of its own is refused with the reason, in both decisions.
    let unknown = request(json!({"model": "unknown"}));
    assert_eq!(
        read(&hf, &unknown).expect_err("refused"),
        SymphonyError::Template("no tokenizer is registered for model 'unknown'".to_string())
    );
    assert!(super::assign(
        ParserChoice::Symphony,
        &hf,
        Asks::Chat(&unknown),
        None,
        PROMPT,
        &templates
    )
    .is_err());
    let assigned = super::assign(
        ParserChoice::Symphony,
        &hf,
        Asks::Chat(&request(json!({}))),
        None,
        PROMPT,
        &templates,
    )
    .expect("read")
    .expect("assigned");
    assert_eq!(assigned.format.name(), "response_template");
    assert_eq!(assigned.prompt, "<|im_start|>assistant\n<think>\n");
}

/// Limited to one call, the reader keeps the first call's events and
/// counts one call; unlimited, both calls come through.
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
        span: Span::none(),
        marked: Arc::default(),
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

/// The unary reads feed the output and then the decoder's last text into one buffer, where
/// content at the output's end and the flushed text join one event: the tally counts the
/// joined bytes, so a malformed run the end reports after them stands at the byte it stands
/// at when the output comes in one step.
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
        span: Span::none(),
        marked: Arc::default(),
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
        // Where the first malformed event stands, by the events' own bytes.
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
        span: Span::none(),
        marked: Arc::default(),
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

/// `tool_choice: none` over declared tools: the table keeps its calls, the call the model
/// writes anyway is read whole, and the reader drops it, as the engine's own server reads
/// and withholds such a call; the thought and the text are what they are under `auto`, the
/// finish is the engine's `stop`, and the call is counted per table as forbidden.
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
        span: Span::none(),
        marked: Arc::default(),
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
    // The same output under `auto` is a call: the ask, not the table, decides.
    let allowed = Assignment {
        forbids_calls: Forbids::Nothing,
        past_the_end: false,
        forcing: None,
        opener: None,
        forced_ids: None,
        json_answer: false,
        span: Span::none(),
        marked: Arc::default(),
        ..assignment
    };
    let mut out = Events::new();
    let mut reader = Reader::new(&allowed, tools().into(), &mut out).expect("a reader");
    let events = read_tail(&mut reader, QWEN3_OUTPUT);
    assert!(events
        .iter()
        .any(|e| matches!(e, Event::ToolCallStart { name, .. } if name == "lookup")));
}

/// `passthrough` under the table that reads the model, through the assignment: as the
/// tool-call name the marked call is content byte for byte and the thought is read apart;
/// alone as the reasoning name the thought is content byte for byte and the call is a call;
/// both names leave the whole output as content, for a model the registry does not know too.
#[test]
fn passthrough_hands_its_channel_on_unread_under_the_table_that_reads_the_model() {
    const OPENED: &str = "<|im_start|>assistant\n";
    let read = |names: &ModelNames<'_>, model: &str| {
        let declared = request(json!({
            "model": model,
            "tools": serde_json::to_value(tools()).expect("tools"),
        }));
        let assignment =
            assign(ParserChoice::Symphony, names, &declared, None, OPENED).expect("a table reads");
        let mut out = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut out).expect("a reader");
        let events = read_tail(&mut reader, QWEN3_OUTPUT);
        let calls = events
            .iter()
            .filter(|event| matches!(event, Event::ToolCallStart { .. }))
            .count();
        (
            assignment.format.name().to_string(),
            thought_of(&events),
            content_of(&events),
            calls,
        )
    };
    let known = "Qwen/Qwen3-8B";
    let (thought, call) = QWEN3_OUTPUT
        .split_once("\n\nHello ")
        .expect("a thought, then a call");

    // The table itself, for the two readings beside it.
    let (table, read_thought, content, calls) = read(&ModelNames::default(), known);
    assert_eq!(
        (table.as_str(), read_thought.as_str(), calls),
        ("qwen3", "plan", 1)
    );
    assert!(!content.contains(call), "{content}");

    // The tool-call name: the call and its markers are content as written.
    let (table, read_thought, content, calls) = read(&names(Some("passthrough"), None), known);
    assert_eq!(
        (table.as_str(), read_thought.as_str(), calls),
        ("qwen3", "plan", 0)
    );
    assert_eq!(content, format!("\n\nHello {call}"));

    // The reasoning name alone: the thought and its markers are content as written.
    let (table, read_thought, content, calls) = read(&names(None, Some("passthrough")), known);
    assert_eq!(
        (table.as_str(), read_thought.as_str(), calls),
        ("qwen3", "", 1)
    );
    assert_eq!(content, format!("{thought}\n\nHello "));

    // Both names: the whole output is content, whatever the registry knows of the model.
    let whole = names(Some("passthrough"), Some("passthrough"));
    for model in [known, "acme/ministral-3-14b-instruct-w4a16"] {
        let (_, read_thought, content, calls) = read(&whole, model);
        assert_eq!((read_thought.as_str(), calls), ("", 0), "{model}");
        assert_eq!(content, QWEN3_OUTPUT, "{model}");
    }

    // The thought is left unread by the reasoning name in force, the labels' before the
    // flags': a label no table answers to keeps the thought read under the flags'
    // `passthrough`, and a label of `passthrough` leaves it unread under the flags' table.
    let passthrough = pair(None, Some("passthrough"));
    let r1 = ModelNames {
        labels: pair(None, Some("deepseek_r1")),
        flags: &passthrough,
        by_alias: &[],
    };
    let (_, read_thought, _, calls) = read(&r1, known);
    assert_eq!((read_thought.as_str(), calls), ("plan", 1));
    let qwen = pair(Some("qwen"), None);
    let labeled = ModelNames {
        labels: passthrough.clone(),
        flags: &qwen,
        by_alias: &[],
    };
    let (_, read_thought, content, calls) = read(&labeled, known);
    assert_eq!((read_thought.as_str(), calls), ("", 1));
    assert_eq!(content, format!("{thought}\n\nHello "));
}

/// A call the gateway's JSON schema forces under a `passthrough` tool-call name: the table
/// without its calls has no tag for it, as the legacy parsers have none (the older registry
/// writes its schema either way), and the output the schema holds is read as the call, as the
/// legacy path reads it whatever the tool parser.
#[test]
fn a_forced_call_under_a_passthrough_tool_name_is_read_as_the_call() {
    let unread = names(Some("passthrough"), None);
    let forced = request(json!({
        "tools": serde_json::to_value(tools()).expect("tools"),
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }));
    assert!(constraint(ParserChoice::Symphony, &unread, &forced, &tools(), false).is_none());
    let schema = schema_of(&forced, &tools());
    let assignment = assign(
        ParserChoice::Symphony,
        &unread,
        &forced,
        Some(&schema),
        PROMPT,
    )
    .expect("the model's table reads the forced call");
    let mut replayed = Events::new();
    let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
    let events = read_tail(&mut reader, "plan</think>\n\n{\"q\": 1}");
    assert_eq!(thought_of(&events), "plan");
    assert_eq!(
        calls_of(&events),
        vec![("lookup".to_string(), json!({"q": 1}))]
    );
}

#[test]
fn a_reader_over_a_tables_variant_gives_the_calls_or_the_thought_as_content() {
    // The table itself: the thought apart, the call a call.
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
    // Without its calls: the call and its markers are content, the finish counts no call.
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
    // Without its thought: the thought and its markers are content, the call stays a call.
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

/// A request Symphony was configured for is assigned a table whatever its names, and the
/// fallback counter records nothing for it: a model no rule reads, a reasoning name alone
/// over a part that marks no row, a tool-call name with a table of its own beside a reasoning
/// name, and `passthrough` over a model no rule reads; a table's assignment, under a
/// structural tag or the older registry's JSON schema alike, and the gateway's own choice of
/// the legacy parsers, count nothing.
#[test]
fn a_request_symphony_was_configured_for_is_assigned_a_table_and_counts_no_fallback() {
    let unknown = request(json!({"model": "acme/ministral-3-14b-instruct-w4a16"}));
    let known = request(json!({}));
    let assigned = |names: &ModelNames<'_>, request: &ChatCompletionRequest, table: &str| {
        let scrape = rendered(|| {
            let assigned = assign(ParserChoice::Symphony, names, request, None, PROMPT)
                .expect("a table reads the request");
            assert_eq!(assigned.format.name(), table);
        });
        assert!(!scrape.contains(telemetry::FALLBACK), "{scrape}");
    };
    assigned(&ModelNames::default(), &unknown, "plain");
    let no_row = request(json!({"model": "acme/sarashina2-7b"}));
    assigned(&names(None, Some("deepseek_r1")), &no_row, "sarashina");
    assigned(
        &names(Some("sarashina"), Some("deepseek_r1")),
        &known,
        "sarashina",
    );
    // `passthrough` names no reader: the plain table reads a model no rule reads.
    assigned(&names(None, Some("passthrough")), &unknown, "plain");

    // The shape a table without a tag for a forced call hands over: the seam's constraint is
    // nothing, the older registry writes its JSON schema for the named tool, and request
    // building passes it here. The table reads the output with its forced call, so nothing
    // is counted: no legacy parser reads it.
    let forced = request(json!({
        "tools": serde_json::to_value(tools()).expect("tools"),
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }));
    let schema = tool_parser::ParserFactory::new()
        .registry()
        .generate_tool_constraint(
            None,
            &tools(),
            forced.tool_choice.as_ref().expect("a choice"),
            false,
        )
        .expect("a constraint")
        .expect("the older registry's schema")
        .to_tuple();
    assert_eq!(schema.0, "json_schema");
    let scrape = rendered(|| {
        let assigned = assign(
            ParserChoice::Symphony,
            &ModelNames::default(),
            &forced,
            Some(&schema),
            PROMPT,
        )
        .expect("the table reads the forced call");
        assert_eq!(assigned.table(), "qwen3");
        assert_eq!(assigned.forcing.as_deref(), Some("lookup"));
    });
    assert!(!scrape.contains(telemetry::FALLBACK), "{scrape}");
    // A message the same way.
    let message = message_request(json!({}));
    let scrape = rendered(|| {
        let assigned = super::assign(
            ParserChoice::Symphony,
            &ModelNames::default(),
            Asks::for_messages(&message, false),
            Some(&schema),
            PROMPT,
            &templates(),
        )
        .expect("no hf");
        assert!(assigned.is_some());
    });
    assert!(!scrape.contains(telemetry::FALLBACK), "{scrape}");

    // Nothing counted where a table reads, under a structural tag too, nor under `legacy`.
    let tag = ("structural_tag".to_string(), "{}".to_string());
    let scrape = rendered(|| {
        let default = ModelNames::default();
        assert!(assign(ParserChoice::Symphony, &default, &known, None, PROMPT).is_some());
        assert!(assign(
            ParserChoice::Symphony,
            &default,
            &forced,
            Some(&tag),
            PROMPT
        )
        .is_some());
        assert!(assign(ParserChoice::Legacy, &default, &unknown, None, PROMPT).is_none());
        assert!(assign(
            ParserChoice::Legacy,
            &default,
            &known,
            Some(&schema),
            PROMPT
        )
        .is_none());
    });
    assert!(!scrape.contains(telemetry::FALLBACK), "{scrape}");
}

/// The events of `output` read whole by `format` after `prompt`, with the request's one
/// declared tool, under a recorder of their own: the events and the scrape.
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
            span: Span::none(),
            marked: Arc::default(),
        };
        let mut replayed = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut replayed).expect("a reader");
        events.extend(replayed.into_owned().drain());
        events.extend(read_tail(&mut reader, output));
    });
    (events, scrape)
}

/// Where the `UnknownTool` events stand among `events`, each with the name of the call that
/// starts right after it.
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

/// The calls among `events`: each name with its arguments joined, as the events spell them.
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

/// The calls among `events`: each name with its arguments joined.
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
    // The request declares `lookup`; the model calls `lookup_v2`. The engine announces it
    // with its event of no bytes right before the call's start, and the call's events are
    // the ones a declared call gets, the name as written. The output counts once under
    // `unknown_tool`, the call under its reason, and one line names the table and the
    // function; nothing on the wire says so.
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
    // Two keyed blocks back to back, the second to a function the request did not declare:
    // one event, right before the second call's start; both calls go out, in order, with
    // their arguments; the output counts once, with two calls and one undeclared.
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
    // `tool_choice` naming a function: the table reads the output under its structural tag,
    // whose grammar holds the name to the declared one; the reader adds no rule of its own,
    // so the forced call reads clean, as it did.
    let declared = serde_json::to_value(tools()).expect("tools");
    let forced = request(json!({
        "tools": declared,
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
    }));
    let tag = ("structural_tag".to_string(), "{}".to_string());
    let assigned = assign(
        ParserChoice::Symphony,
        &ModelNames::default(),
        &forced,
        Some(&tag),
        "<|im_start|>assistant\n",
    )
    .expect("assigned");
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

/// A whole output read a chunk of tokens at a time ([`Reader::read_whole`]) reads as the same
/// output read in one piece ([`Reader::read`]): the same delta (its text, spans and tokens),
/// the same events and the same stop, for outputs from no token to more than two chunks and
/// for a stop string of two tokens at every place of a long one, so across every chunk
/// boundary. On the test's one thread another task has its turns while a long output is read.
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
        span: Span::none(),
        marked: Arc::default(),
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

/// The two reasoning names whose legacy parser begins in the thought whatever the prompt holds
/// (`deepseek_r1`, `qwen3_thinking`), alone, for a model nothing else reads: the table that
/// reads the thought for the name begins in the thought where the prompt ends on its opener,
/// as every table does. Four answers a name, each beside what the legacy parser of the name
/// reads of the same text: on a prompt that opens the thought the two read alike; on a prompt
/// that opens none, an answer with no marker is content (the legacy parser: the thought, whole,
/// and no content), an answer that holds the closing marker alone is content as written
/// (the legacy parser: the thought before the marker, the content behind it), and an answer
/// that opens and closes its thought itself reads alike again.
#[test]
fn a_thought_name_alone_begins_in_the_thought_only_where_the_prompt_opens_it() {
    let legacy = reasoning_parser::ParserFactory::new();
    let old = |name: &str, output: &str| {
        let mut parser = legacy
            .registry()
            .create_parser(name)
            .expect("a legacy reasoning parser");
        let read = parser
            .detect_and_parse_reasoning(output)
            .expect("a legacy read");
        (read.reasoning_text, read.normal_text)
    };
    let new = |name: &str, prompt: &str, output: &str| {
        let unknown = request(json!({"model": "acme/served-name"}));
        let assignment = assign(
            ParserChoice::Symphony,
            &names(None, Some(name)),
            &unknown,
            None,
            prompt,
        )
        .expect("the name's table reads");
        let mut out = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut out).expect("a reader");
        let events = read_tail(&mut reader, output);
        (
            assignment.format.name().to_string(),
            thought_of(&events),
            content_of(&events),
        )
    };
    let own = |text: &str| text.to_string();
    let mut read = Vec::new();
    for (name, opened, plain) in [
        ("deepseek_r1", "<｜Assistant｜><think>\n", "<｜Assistant｜>"),
        (
            "qwen3_thinking",
            "<|im_start|>assistant\n<think>\n",
            "<|im_start|>assistant\n",
        ),
    ] {
        for (prompt, output) in [
            (opened, "plan</think>answer"),
            (plain, "answer"),
            (plain, "plan</think>answer"),
            (plain, "<think>plan</think>answer"),
        ] {
            read.push((
                name,
                prompt == opened,
                output,
                old(name, output),
                new(name, prompt, output),
            ));
        }
    }
    let both = |thought: &str, content: &str| (own(thought), own(content));
    let table = |name: &str, thought: &str, content: &str| (own(name), own(thought), own(content));
    assert_eq!(
        read,
        [
            (
                "deepseek_r1",
                true,
                "plan</think>answer",
                both("plan", "answer"),
                table("deepseek_v3", "plan", "answer"),
            ),
            (
                "deepseek_r1",
                false,
                "answer",
                both("answer", ""),
                table("deepseek_v3", "", "answer"),
            ),
            (
                "deepseek_r1",
                false,
                "plan</think>answer",
                both("plan", "answer"),
                table("deepseek_v3", "", "plan</think>answer"),
            ),
            (
                "deepseek_r1",
                false,
                "<think>plan</think>answer",
                both("plan", "answer"),
                table("deepseek_v3", "plan", "answer"),
            ),
            (
                "qwen3_thinking",
                true,
                "plan</think>answer",
                both("plan", "answer"),
                table("qwen3", "plan", "answer"),
            ),
            (
                "qwen3_thinking",
                false,
                "answer",
                both("answer", ""),
                table("qwen3", "", "answer"),
            ),
            (
                "qwen3_thinking",
                false,
                "plan</think>answer",
                both("plan", "answer"),
                table("qwen3", "", "plan</think>answer"),
            ),
            (
                "qwen3_thinking",
                false,
                "<think>plan</think>answer",
                both("plan", "answer"),
                table("qwen3", "plan", "answer"),
            ),
        ]
    );
}

/// A served name a part of the third kind marks (`symphony::formats::NamePart::Thought`), one
/// name a table (by its format's name), no parser name set: the table without its calls
/// beside the legacy reasoning parser the name selected, over four answers, on a prompt that
/// opens no thought and on one that opens it (the legacy parser is told so, as the legacy path
/// told it). The two read alike in 17 of the 32 rows; the other 15 stand below, each with both
/// readings: text before an opener the answer writes itself is content (the legacy whole read
/// put it in the thought); an opener written inside a thought the prompt opened stays in the
/// thought as written (the legacy parser took every opener out); the table of `kimi` begins
/// in no thought by the prompt, so an answer that only closes a thought, or holds no marker,
/// is content there; and the legacy parser of `minimax` began in the thought whatever the
/// prompt held, so on a prompt that opens none an answer with no marker, or with the closing
/// marker alone, is content as written.
#[test]
fn a_part_of_the_third_kind_reads_as_its_legacy_parser_did_but_for_the_rows_named() {
    let legacy = reasoning_parser::ParserFactory::new();
    let old = |served: &str, begun: bool, output: &str| {
        let mut parser = legacy
            .registry()
            .create_for_model(served)
            .expect("a legacy reasoning parser");
        if begun {
            parser.mark_reasoning_started();
        }
        let read = parser
            .detect_and_parse_reasoning(output)
            .expect("a legacy read");
        (read.reasoning_text, read.normal_text)
    };
    let new = |served: &str, prompt: &str, output: &str| {
        let unknown = request(json!({"model": served}));
        let assignment = assign(
            ParserChoice::Symphony,
            &names(None, None),
            &unknown,
            None,
            prompt,
        )
        .expect("the part's table reads");
        let mut out = Events::new();
        let mut reader = Reader::new(&assignment, tools().into(), &mut out).expect("a reader");
        let events = read_tail(&mut reader, output);
        (
            assignment.format.name().to_string(),
            thought_of(&events),
            content_of(&events),
        )
    };
    let mut alike = 0;
    let mut apart = Vec::new();
    for (served, table, opened, plain, open, close) in [
        (
            "glm45-flash",
            "glm4",
            "<|assistant|>\n<think>",
            "<|assistant|>\n",
            "<think>",
            "</think>",
        ),
        (
            "kimi-chat",
            "kimi",
            "<|im_assistant|>assistant<|im_middle|>◁think▷",
            "<|im_assistant|>assistant<|im_middle|>",
            "◁think▷",
            "◁/think▷",
        ),
        (
            "mm-m2-chat",
            "minimax_m2",
            "]~b]ai\n<think>\n",
            "]~b]ai\n",
            "<think>",
            "</think>",
        ),
        (
            "nano-v3-chat",
            "qwen3",
            "<|im_start|>assistant\n<think>\n",
            "<|im_start|>assistant\n",
            "<think>",
            "</think>",
        ),
    ] {
        for text in [
            "{o}plan{c}answer",
            "plan{c}answer",
            "answer",
            "note {o}plan{c}answer",
        ] {
            let output = text.replace("{o}", open).replace("{c}", close);
            for (prompt, begun) in [(plain, false), (opened, true)] {
                let was = old(served, begun, &output);
                let (name, thought, content) = new(served, prompt, &output);
                assert_eq!(name, table, "{served}");
                if was == (thought.clone(), content.clone()) {
                    alike += 1;
                } else {
                    apart.push((served, begun, text, was, (thought, content)));
                }
            }
        }
    }
    let both = |thought: &str, content: &str| (thought.to_string(), content.to_string());
    let whole = "{o}plan{c}answer";
    let closed = "plan{c}answer";
    let noted = "note {o}plan{c}answer";
    let again = both("<think>plan", "answer");
    let noted_again = both("note <think>plan", "answer");
    let was_noted = both("note plan", "answer");
    let now_noted = both("plan", "note answer");
    let expected = [
        (
            "glm45-flash",
            true,
            whole,
            both("plan", "answer"),
            again.clone(),
        ),
        (
            "glm45-flash",
            false,
            noted,
            was_noted.clone(),
            now_noted.clone(),
        ),
        (
            "glm45-flash",
            true,
            noted,
            was_noted.clone(),
            noted_again.clone(),
        ),
        (
            "kimi-chat",
            true,
            closed,
            both("plan", "answer"),
            both("", "plan◁/think▷answer"),
        ),
        (
            "kimi-chat",
            true,
            "answer",
            both("answer", ""),
            both("", "answer"),
        ),
        (
            "kimi-chat",
            false,
            noted,
            was_noted.clone(),
            now_noted.clone(),
        ),
        (
            "kimi-chat",
            true,
            noted,
            was_noted.clone(),
            now_noted.clone(),
        ),
        (
            "mm-m2-chat",
            true,
            whole,
            both("plan", "answer"),
            again.clone(),
        ),
        (
            "mm-m2-chat",
            false,
            closed,
            both("plan", "answer"),
            both("", "plan</think>answer"),
        ),
        (
            "mm-m2-chat",
            false,
            "answer",
            both("answer", ""),
            both("", "answer"),
        ),
        (
            "mm-m2-chat",
            false,
            noted,
            was_noted.clone(),
            now_noted.clone(),
        ),
        (
            "mm-m2-chat",
            true,
            noted,
            was_noted.clone(),
            noted_again.clone(),
        ),
        ("nano-v3-chat", true, whole, both("plan", "answer"), again),
        ("nano-v3-chat", false, noted, was_noted.clone(), now_noted),
        ("nano-v3-chat", true, noted, was_noted, noted_again),
    ];
    assert_eq!(apart, expected);
    assert_eq!(alike, 17);
}

/// The three name rules whose legacy tool-call parser no table answered to, a served name each
/// and no parser name set: the table the part of the name marks, beside the whole read of the
/// legacy tool-call parser the rule selected (its stream read asks the request's tools; its
/// whole read does not), the arguments compared as JSON values. The two read alike in 4 of
/// the 9 rows; the other 5 stand below, each with both readings: a value between double
/// quotes is typed by what the tool declares (the legacy read kept the string); text behind
/// the list's end counts as malformed and is no content (the legacy read joined it to the
/// content); a list behind text that calls a tool the request did not declare is content (the
/// legacy read took the first bracketed block, whatever its name); a StepTML value is typed
/// by what the tool declares (the legacy parser typed it by its look, so a declared string
/// `02134` was the number 2134); and a name that holds `deepseek-` reads with the table of
/// that line, where a Python list of calls is content (the legacy rule read it as a call).
/// Beside the tool-call name `pythonic` a reasoning name that names a reader lays that name's
/// thought on the Llama 4 table, which reads no thought of its own: the thought reads as the
/// reasoning parser of `deepseek_r1` read it. With no reader of the thought the table reads
/// the name alone, and a thought is content under it.
#[tokio::test]
async fn a_part_of_a_legacy_call_rule_reads_as_its_parsers_whole_read_did_but_for_the_rows_named() {
    let declared: Vec<Tool> = serde_json::from_value(json!([{
        "type": "function", "function": {
            "name": "get_weather", "parameters": {"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "zip": {"type": "string"}
            }}
        }
    }]))
    .expect("tools");
    let legacy = tool_parser::ParserFactory::new();
    let new = |served: &str, prompt: &str, output: &str| {
        let unknown = request(json!({
            "model": served,
            "tools": serde_json::to_value(&declared).expect("tools"),
        }));
        let assignment = assign(
            ParserChoice::Symphony,
            &names(None, None),
            &unknown,
            None,
            prompt,
        )
        .expect("the part's table reads");
        let mut out = Events::new();
        let mut reader =
            Reader::new(&assignment, declared.clone().into(), &mut out).expect("a reader");
        let events = read_tail(&mut reader, output);
        (
            assignment.format.name().to_string(),
            content_of(&events),
            calls_written(&events),
        )
    };
    let shown = |calls: Vec<(String, String)>| {
        let calls: Vec<String> = calls
            .into_iter()
            .map(|(name, arguments)| {
                let value = serde_json::from_str::<Value>(&arguments)
                    .unwrap_or_else(|_| Value::String(arguments.clone()));
                format!("{name}{value}")
            })
            .collect();
        format!("[{}]", calls.join("; "))
    };
    let invoke = |parameter: &str, value: &str| {
        format!(
            "<｜tool_calls_begin｜><｜tool_call_begin｜>function<｜tool_sep｜>\
             <steptml:invoke name=\"get_weather\">\
             <steptml:parameter name=\"{parameter}\">{value}</steptml:parameter>\
             </steptml:invoke><｜tool_call_end｜><｜tool_calls_end｜>"
        )
    };
    let rows = [
        (
            "acme/llama-4-tune",
            "llama4",
            "<|header_start|>assistant<|header_end|>\n\n",
            [
                ("a list", "[get_weather(city=\"Paris\", days=3)]"),
                (
                    "a quoted number",
                    "[get_weather(city=\"Paris\", days=\"3\")]",
                ),
                ("a list behind text", "Sure. [get_weather(city=\"Paris\")]"),
                ("text behind the list", "[get_weather(city=\"Paris\")] done"),
                ("an undeclared tool", "[other_tool(x=1)]"),
                ("an undeclared tool behind text", "Sure. [other_tool(x=1)]"),
            ]
            .map(|(row, output)| (row, output.to_string()))
            .to_vec(),
        ),
        (
            "acme/step3-tune",
            "steptml",
            "<｜BOT｜>assistant\n",
            vec![
                ("a call", invoke("city", "Paris")),
                ("a string that looks a number", invoke("zip", "02134")),
            ],
        ),
        (
            "acme/deepseek-r1-distill",
            "deepseek_v3",
            "<｜Assistant｜>",
            vec![("a list", "[get_weather(city=\"Paris\")]".to_string())],
        ),
    ];
    let mut alike = 0;
    let mut apart = Vec::new();
    for (served, table, prompt, outputs) in rows {
        for (row, output) in outputs {
            let parser = legacy
                .registry()
                .create_for_model(served)
                .expect("the rule's parser");
            let (text, calls) = parser.parse_complete(&output).await.expect("a legacy read");
            let was = shown(
                calls
                    .into_iter()
                    .map(|call| (call.function.name, call.function.arguments))
                    .collect(),
            );
            let (read_by, content, now) = new(served, prompt, &output);
            let now = shown(now);
            assert_eq!(read_by, table, "{served}");
            if text == content && was == now {
                alike += 1;
            } else {
                apart.push(format!(
                    "{served} | {row} | was {text:?} {was} | is {content:?} {now}"
                ));
            }
        }
    }
    let expected = [
        r#"acme/llama-4-tune | a quoted number | was "" [get_weather{"city":"Paris","days":"3"}] | is "" [get_weather{"city":"Paris","days":3}]"#,
        r#"acme/llama-4-tune | text behind the list | was " done" [get_weather{"city":"Paris"}] | is "" [get_weather{"city":"Paris"}]"#,
        r#"acme/llama-4-tune | an undeclared tool behind text | was "Sure. " [other_tool{"x":1}] | is "Sure. [other_tool(x=1)]" []"#,
        r#"acme/step3-tune | a string that looks a number | was "" [get_weather{"zip":2134}] | is "" [get_weather{"zip":"02134"}]"#,
        r#"acme/deepseek-r1-distill | a list | was "" [get_weather{"city":"Paris"}] | is "[get_weather(city=\"Paris\")]" []"#,
    ];
    assert_eq!(apart, expected);
    assert_eq!(alike, 4);

    let output = "<think>plan</think>answer";
    let mut r1 = reasoning_parser::ParserFactory::new()
        .registry()
        .create_for_model("acme/deepseek-r1-distill")
        .expect("a legacy reasoning parser");
    let was = r1
        .detect_and_parse_reasoning(output)
        .expect("a legacy read");
    assert_eq!(
        (was.reasoning_text.as_str(), was.normal_text.as_str()),
        ("plan", "answer")
    );
    let paired = assign(
        ParserChoice::Symphony,
        &names(Some("pythonic"), Some("deepseek_r1")),
        &request(json!({"model": "acme/served-name"})),
        None,
        "<|header_start|>assistant<|header_end|>\n\n",
    )
    .expect("the name's table reads with the thought of the reasoning name laid on");
    assert_eq!(paired.format.name(), "llama4");
    let mut out = Events::new();
    let mut reader = Reader::new(&paired, declared.clone().into(), &mut out).expect("a reader");
    let events = read_tail(&mut reader, output);
    assert_eq!(thought_of(&events), was.reasoning_text);
    assert_eq!(content_of(&events), was.normal_text);
    let assignment = assign(
        ParserChoice::Symphony,
        &names(Some("pythonic"), None),
        &request(json!({"model": "acme/served-name"})),
        None,
        "<|header_start|>assistant<|header_end|>\n\n",
    )
    .expect("the name's table reads");
    assert_eq!(assignment.format.name(), "llama4");
    let mut out = Events::new();
    let mut reader = Reader::new(&assignment, declared.clone().into(), &mut out).expect("a reader");
    let events = read_tail(&mut reader, output);
    assert_eq!(thought_of(&events), "");
    assert_eq!(content_of(&events), output);
}

/// A text that closes a thought it never opened (`plan</think>answer`), as a served turn under
/// the tool-call name `pythonic` beside the reasoning name `deepseek_r1`, whose legacy parser
/// began inside its thought and read the thought and the answer. The pair begins by the prompt.
/// Where the prompt ends on the opener of the thought, the turn reads as that parser read it.
/// Where the prompt opens no thought, the closing tag closes nothing and the text is content
/// whole: the one reading here that differs from the legacy parser's.
#[test]
fn a_text_that_closes_a_thought_it_never_opened_reads_by_what_the_prompt_opened() {
    let output = "plan</think>answer";
    let mut r1 = reasoning_parser::ParserFactory::new()
        .registry()
        .create_for_model("acme/deepseek-r1-distill")
        .expect("a legacy reasoning parser");
    let was = r1
        .detect_and_parse_reasoning(output)
        .expect("a legacy read");
    assert_eq!(
        (was.reasoning_text.as_str(), was.normal_text.as_str()),
        ("plan", "answer")
    );
    let read = |prompt: &str| {
        let paired = assign(
            ParserChoice::Symphony,
            &names(Some("pythonic"), Some("deepseek_r1")),
            &request(json!({"model": "acme/served-name"})),
            None,
            prompt,
        )
        .expect("the name's table reads with the thought of the reasoning name laid on");
        assert_eq!(paired.format.name(), "llama4");
        let mut out = Events::new();
        let mut reader = Reader::new(&paired, tools().into(), &mut out).expect("a reader");
        let events = read_tail(&mut reader, output);
        (thought_of(&events), content_of(&events))
    };
    let opened = read("<|header_start|>assistant<|header_end|>\n\n<think>\n");
    assert_eq!(
        opened,
        (was.reasoning_text.clone(), was.normal_text.clone())
    );
    let unopened = read("<|header_start|>assistant<|header_end|>\n\n");
    assert_eq!(unopened, (String::new(), output.to_string()));
}

/// A call the gateway's JSON schema forces under a pair of names (`pythonic` beside
/// `deepseek_r1`): the reader makes the forced variant of the laid table, and the rows of the
/// laid thought stay in it. A thought the prompt opened is reasoning and the call holds the
/// JSON alone, for the function the request names and for a required call's list.
#[test]
fn a_forced_call_under_a_pair_of_names_keeps_the_laid_thought() {
    let declared = serde_json::to_value(tools()).expect("tools");
    let schema = ("json_schema".to_string(), "{}".to_string());
    for (choice, forcing, _, output) in forced_under_the_schema() {
        let forced = request(json!({
            "model": "acme/served-name",
            "tools": declared.clone(), "tool_choice": choice, "separate_reasoning": true,
        }));
        let paired = assign(
            ParserChoice::Symphony,
            &names(Some("pythonic"), Some("deepseek_r1")),
            &forced,
            Some(&schema),
            "<|header_start|>assistant<|header_end|>\n\n<think>\n",
        )
        .expect("the pair reads the forced call");
        assert_eq!(paired.format.name(), "llama4");
        assert_eq!(paired.forcing.as_deref(), forcing);
        let mut replayed = Events::new();
        let mut reader = Reader::new(&paired, tools().into(), &mut replayed).expect("a reader");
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
