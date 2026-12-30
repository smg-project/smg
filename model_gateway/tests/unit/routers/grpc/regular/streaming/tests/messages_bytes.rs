use std::sync::Arc;

use futures::StreamExt as _;
use smg_grpc_client::vllm_engine::proto;
use symphony::formats::Table;
use tokio::sync::oneshot;

use super::{
    super::*,
    eof::{
        chat_spec, chunk, complete, complete_with_prompt, dispatch, messages_spec, processor, pull,
        scripted_stream, staged_stream, CharacterTokenizer,
    },
    sse_bytes::assert_recorded_bytes,
};
use crate::routers::grpc::regular::symphony::Assignment;

struct MessagesScenario {
    name: &'static str,
    with_tools: bool,
    thinking: bool,
    qwen_framing: bool,
    model: &'static str,
    frames: Vec<proto::GenerateResponse>,
    must_contain: &'static str,
}

fn scenarios() -> Vec<MessagesScenario> {
    vec![
        MessagesScenario {
            name: "messages_text",
            with_tools: false,
            thinking: false,
            qwen_framing: false,
            model: "fixture-model",
            frames: vec![
                chunk(0, "Hello"),
                chunk(0, ", world"),
                complete_with_prompt(0, "stop", 10),
            ],
            must_contain: r#""text":", world""#,
        },
        MessagesScenario {
            name: "messages_symphony_text",
            with_tools: false,
            thinking: false,
            qwen_framing: true,
            model: "fixture-model",
            frames: vec![
                chunk(0, "Hello"),
                chunk(0, ", wor"),
                chunk(0, "ld"),
                chunk(0, " "),
                chunk(0, "caf\u{e9}"),
                chunk(0, " \"again\""),
                complete_with_prompt(0, "stop", 10),
            ],
            must_contain: r#""text":"ld""#,
        },
        MessagesScenario {
            name: "messages_thinking_then_text",
            with_tools: false,
            thinking: true,
            qwen_framing: false,
            model: "fixture-model",
            frames: vec![
                chunk(0, "<think>because"),
                chunk(0, " of this</think>the answer"),
                complete(0, "stop"),
            ],
            must_contain: r#""thinking":"because""#,
        },
        MessagesScenario {
            name: "messages_tool_use",
            with_tools: true,
            thinking: false,
            qwen_framing: false,
            model: "kimi-fixture",
            frames: vec![
                chunk(0, r#"{"name": "lookup", "#),
                chunk(0, r#""parameters": {"q": "x"}}"#),
                complete(0, "stop"),
            ],
            must_contain: r#""type":"tool_use""#,
        },
        MessagesScenario {
            name: "messages_length",
            with_tools: false,
            thinking: false,
            qwen_framing: false,
            model: "fixture-model",
            frames: vec![chunk(0, "a"), complete(0, "length")],
            must_contain: r#""stop_reason":"max_tokens""#,
        },
    ]
}

async fn stream_bytes(scenario: &MessagesScenario) -> Vec<u8> {
    let (stream, server) = scripted_stream(scenario.frames.clone(), "0").await;
    let dispatch = context::DispatchMetadata {
        request_id: "msg-bytes".to_string(),
        model: scenario.model.to_string(),
        created: 1,
        weight_version: None,
        selection: None,
        span: Span::none(),
    };
    let spec = MessagesResponseSpec {
        prompt_tokens: 0,
        max_tokens: 1,
        context_window: None,
        thinking_requested: scenario.thinking,
        thinking_text_returned: true,
        has_tools: scenario.with_tools,
        chat_tools: if scenario.with_tools {
            chat_spec(true).tools.unwrap()
        } else {
            Vec::new().into()
        },
        stop_sequences: None,
        symphony: Assignment {
            format: if scenario.qwen_framing || scenario.thinking {
                Table::Qwen3.shared()
            } else if scenario.with_tools {
                Table::Json.shared()
            } else {
                Table::Plain.shared()
            },
            prompt: "<|im_start|>assistant\n".to_string(),
            forced_ids: utils::CallIdFamily::of(scenario.model).map(|family| (family, 0)),
            ..Assignment::plain()
        },
        stop_rest: None,
        first_tool_call_only: false,
    };
    let (tx, mut rx) = sse_channel();
    let result = processor()
        .process_messages_streaming_chunks(
            stream,
            dispatch,
            Arc::new(CharacterTokenizer::default()),
            (None, None, false, false, true),
            spec,
            &tx,
            None,
        )
        .await;
    drop(tx);
    let mut bytes = Vec::new();
    while let Some(frame) = rx.recv().await {
        bytes.extend_from_slice(&frame.expect("successful SSE write"));
    }
    server.abort();
    assert!(result.is_ok(), "{}: {result:?}", scenario.name);
    bytes
}

#[tokio::test]
async fn messages_stream_bytes_match_the_recorded_fixtures() {
    for scenario in scenarios() {
        let actual = stream_bytes(&scenario).await;
        assert_recorded_bytes(scenario.name, scenario.must_contain, &actual);
    }
}

#[tokio::test]
async fn ready_engine_messages_share_a_frame_after_the_first_token_on_the_messages_stream() {
    let (gate, gated) = oneshot::channel();
    let (stream, server) = staged_stream(
        vec![
            (None, vec![chunk(0, "a"), chunk(0, "b")]),
            (
                Some(gated),
                vec![chunk(0, "c"), chunk(0, "d"), complete(0, "stop")],
            ),
        ],
        "0",
    )
    .await;
    let (tx, mut rx) = sse_channel();
    let dispatch = context::DispatchMetadata {
        request_id: "msg-frames".to_string(),
        model: "fixture-model".to_string(),
        created: 1,
        weight_version: None,
        selection: None,
        span: Span::none(),
    };
    let processor = processor();
    let reading = async {
        let result = processor
            .process_messages_streaming_chunks(
                stream,
                dispatch,
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, true),
                messages_spec(false),
                &tx,
                None,
            )
            .await;
        drop(tx);
        result
    };
    let reader = async {
        let mut frames = Vec::new();
        for _ in 0..3 {
            frames.push(rx.recv().await.expect("a frame").expect("a write"));
        }
        gate.send(()).expect("the reader waits at the gate");
        while let Some(frame) = rx.recv().await {
            frames.push(frame.expect("a write"));
        }
        frames
    };
    let (result, frames) = tokio::join!(reading, reader);
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    let events: Vec<(usize, String)> = frames
        .iter()
        .map(|frame| {
            let text = String::from_utf8_lossy(frame).to_string();
            (text.matches("event: ").count(), text)
        })
        .collect();
    let shape: Vec<usize> = events.iter().map(|(count, _)| *count).collect();
    assert_eq!(
        shape,
        [1, 2, 1, 3, 2],
        "message_start alone, the block's start with the first token, the second token alone, the two after the gate together, the tail: {events:?}"
    );
    assert!(
        events[0].1.starts_with("event: message_start\n"),
        "{events:?}"
    );
    assert!(
        events[1].1.starts_with("event: content_block_start\n")
            && events[1].1.contains(r#""text":"a""#),
        "{events:?}"
    );
    assert!(events[2].1.contains(r#""text":"b""#), "{events:?}");
    assert!(
        events[3].1.contains(r#""text":"c""#) && events[3].1.contains(r#""text":"d""#),
        "{events:?}"
    );
    assert!(
        events[3].1.contains("event: content_block_stop\n")
            && events[4].1.starts_with("event: message_delta\n")
            && events[4]
                .1
                .ends_with("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"),
        "{events:?}"
    );
}

#[tokio::test]
async fn the_first_tokens_frame_is_pending_to_the_connection_before_the_burst_is_read() {
    let (stream, server) = scripted_stream(
        vec![
            chunk(0, "a"),
            chunk(0, "b"),
            chunk(0, "c"),
            chunk(0, "d"),
            complete(0, "stop"),
        ],
        "0",
    )
    .await;
    let (tx, rx) = driven_channel();
    let processor = processor();
    let spec = messages_spec(false);
    let reading = async move {
        let result = processor
            .process_messages_streaming_chunks(
                stream,
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                (None, None, false, false, false),
                spec,
                &tx,
                None,
            )
            .await;
        assert!(result.is_ok(), "{result:?}");
        ReadingEnd::Complete
    };
    let mut body = DrivenBody::new(Box::pin(reading), rx);
    let mut frames = Vec::new();
    loop {
        let frame = body
            .next()
            .await
            .expect("the body ends only after the first token")
            .expect("a write");
        let text = String::from_utf8(frame.to_vec()).expect("text");
        let first_token = text.contains(r#""text":"a""#);
        frames.push(text);
        if first_token {
            break;
        }
    }
    assert_eq!(
        frames.len(),
        2,
        "message_start, then the first token's frame: {frames:?}"
    );
    assert!(
        frames[1].contains("event: content_block_start"),
        "the first token's frame opens the block: {frames:?}"
    );
    let next = pull(&mut body).await;
    assert!(
        next.is_pending(),
        "the pull after the first token's frame must be pending, not a frame: {next:?}"
    );
    let rest: Vec<String> = body
        .map(|frame| String::from_utf8(frame.expect("a write").to_vec()).expect("text"))
        .collect()
        .await;
    server.abort();
    assert!(
        rest.iter().any(|frame| frame.contains(r#""text":"b""#)),
        "the burst follows: {rest:?}"
    );
    assert!(
        rest.last()
            .is_some_and(|frame| frame.contains("event: message_stop")),
        "the stream ends after the burst: {rest:?}"
    );
}

#[tokio::test]
async fn a_tool_call_whose_arguments_are_not_an_object_streams_an_empty_input() {
    let array_under_symphony = MessagesScenario {
        name: "array_arguments_symphony",
        with_tools: true,
        thinking: false,
        qwen_framing: true,
        model: "fixture-model",
        frames: vec![
            chunk(0, "<tool_call>\n{\"name\": \"lookup\", \"arguments\": [1, "),
            chunk(0, "2]}\n</tool_call>"),
            complete(0, "stop"),
        ],
        must_contain: "",
    };
    let array_under_the_parser = MessagesScenario {
        name: "array_arguments_parser",
        with_tools: true,
        thinking: false,
        qwen_framing: false,
        model: "kimi-fixture",
        frames: vec![
            chunk(0, r#"{"name": "lookup", "#),
            chunk(0, r#""parameters": [1, 2]}"#),
            complete(0, "stop"),
        ],
        must_contain: "",
    };
    for scenario in [array_under_symphony, array_under_the_parser] {
        let bytes = stream_bytes(&scenario).await;
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            text.contains(r#""type":"tool_use""#),
            "{}: {text}",
            scenario.name
        );
        assert!(text.contains(r#""input":{}"#), "{}: {text}", scenario.name);
        assert!(
            !text.contains("input_json_delta"),
            "{}: {text}",
            scenario.name
        );
    }

    let object_under_symphony = MessagesScenario {
        name: "object_arguments_symphony",
        with_tools: true,
        thinking: false,
        qwen_framing: true,
        model: "fixture-model",
        frames: vec![
            chunk(
                0,
                "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": ",
            ),
            chunk(0, "\"x\"}}\n</tool_call>"),
            complete(0, "stop"),
        ],
        must_contain: "",
    };
    let bytes = stream_bytes(&object_under_symphony).await;
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("input_json_delta"), "{text}");
    assert!(text.contains(r#""partial_json":"#), "{text}");
}
