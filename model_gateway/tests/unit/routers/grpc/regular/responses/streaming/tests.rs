use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use openai_protocol::profile::ProviderProfile;
use smg_external_router::retry::REQUEST_TIMEOUT_CODE;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::{super::common::ResponsesProfile, *};
use crate::{
    middleware::TenantRequestMeta,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            common::responses::{
                test_support::response_storage_over,
                utils::{
                    assert_responses_api_usage, namespace_test_request, responses_api_test_usage,
                },
                BackgroundResponses,
            },
            context::SharedComponents,
            pipeline::RequestPipeline,
        },
    },
};

async fn transformed_chat_stream(
    frames: Vec<String>,
) -> mpsc::Receiver<Result<Bytes, std::io::Error>> {
    let body = Body::from_stream(futures_util::stream::iter(
        frames.into_iter().map(Ok::<_, std::convert::Infallible>),
    ));
    let (tx, rx) = mpsc::channel(64);
    process_and_transform_sse_stream(
        body,
        Arc::new(ResponsesRequest {
            store: Some(false),
            ..Default::default()
        }),
        None,
        None,
        Arc::new(smg_data_connector::MemoryResponseStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        None,
        None,
        tx,
    )
    .await
    .unwrap();
    rx
}

#[tokio::test]
async fn terminal_stream_preserves_cache_and_reasoning_usage() {
    for cached in [Some(0), Some(6), None] {
        let mut usage = Usage::from_counts(12, 7).with_reasoning_tokens(2);
        if let Some(cached) = cached {
            usage = usage.with_cached_tokens(cached);
        }
        let chunk = ChatCompletionStreamResponse::builder("chat_test", "test-model")
            .usage(usage)
            .build();
        let frames = vec![
            format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap()),
            "data: [DONE]\n\n".into(),
        ];
        let mut rx = transformed_chat_stream(frames).await;
        let mut terminal = None;
        while let Some(Ok(bytes)) = rx.recv().await {
            let text = std::str::from_utf8(&bytes).unwrap();
            let data = text
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap();
            let event: Value = serde_json::from_str(data).unwrap();
            if event["type"] == "response.completed" {
                terminal = Some(event);
            }
        }
        let terminal = terminal.expect("completed event must be emitted");
        let usage = &terminal["response"]["usage"];
        assert_eq!(usage["input_tokens"], 12);
        assert_eq!(usage["output_tokens"], 7);
        assert_eq!(usage["total_tokens"], 19);
        assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 2);
        assert_eq!(
            usage["input_tokens_details"]["cached_tokens"],
            cached.unwrap_or(0)
        );
    }
}

#[tokio::test]
async fn upstream_error_closes_reasoning_and_emits_failed_response() {
    let reasoning = json!({"id":"chat_test","object":"chat.completion.chunk","created":0,"model":"test-model",
        "choices":[{"index":0,"delta":{"reasoning_content":"Partial reasoning"},"finish_reason":null}]});
    let frames = vec![
        format!("data: {reasoning}\n\n"),
        "data: {\"error\":{\"message\":\"engine unavailable\",\"type\":\"internal_error\"}}\n\n"
            .into(),
        "data: [DONE]\n\n".into(),
    ];
    let mut rx = transformed_chat_stream(frames).await;
    let mut events: Vec<Value> = Vec::new();
    while let Some(Ok(bytes)) = rx.recv().await {
        let text = std::str::from_utf8(&bytes).unwrap();
        let data = text
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        events.push(serde_json::from_str(data).unwrap());
    }
    let added = events
        .iter()
        .find(|e| e["type"] == "response.content_part.added")
        .unwrap();
    let done = events
        .iter()
        .find(|e| e["type"] == "response.content_part.done")
        .expect("open reasoning must close even on error");
    assert_eq!(added["item_id"], done["item_id"]);
    assert_eq!(done["part"]["text"], "Partial reasoning");
    let terminal = events.last().unwrap();
    assert_eq!(terminal["type"], "response.failed");
    assert_eq!(terminal["response"]["status"], "failed");
    assert_eq!(
        terminal["response"]["error"]["message"],
        "engine unavailable"
    );
    assert!(!events.iter().any(|e| e["type"] == "response.completed"));
}

#[tokio::test]
async fn a_stream_cut_by_the_request_timeout_fails_the_response_with_the_timeouts_code() {
    for (error, code) in [
        (
            json!({"message": "the request timed out", "type": "stream_error", "code": REQUEST_TIMEOUT_CODE}),
            REQUEST_TIMEOUT_CODE,
        ),
        (
            json!({"message": "the worker went away", "type": "stream_error"}),
            "stream_error",
        ),
    ] {
        let cut = json!({"error": error});
        let frames = vec![format!("data: {cut}\n\n"), "data: [DONE]\n\n".into()];
        let mut rx = transformed_chat_stream(frames).await;
        let events = drained_events(&mut rx).await;
        let terminal = events.last().expect("a terminal event");
        assert_eq!(terminal["type"], "response.failed", "{cut}");
        assert_eq!(terminal["response"]["error"]["code"], code, "{cut}");
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_streamed_turn_keeps_no_copy_of_its_input() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let message = "u".repeat(512);
    let input: Vec<Value> = (0..256)
        .map(|_| json!({"role": "user", "content": message}))
        .collect();
    let input_len = (input.len() * message.len()) as u64;
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "test-model", "input": input, "store": false}))
            .unwrap();
    let request = Arc::new(request);
    let frames = vec![
        chat_event(
            json!({"role": "assistant", "content": "Hello there."}),
            None,
        ),
        chat_event(json!({}), Some("stop")),
        "data: [DONE]\n\n".to_string(),
    ];
    let body = Body::from_stream(futures_util::stream::iter(
        frames.into_iter().map(Ok::<_, std::convert::Infallible>),
    ));
    let response_storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let conversation_storage = Arc::new(smg_data_connector::MemoryConversationStorage::new());
    let item_storage = Arc::new(smg_data_connector::MemoryConversationItemStorage::new());
    let (tx, mut rx) = mpsc::channel(64);

    let bytes = bytes_allocated_during(|| {
        futures::executor::block_on(process_and_transform_sse_stream(
            body,
            Arc::clone(&request),
            None,
            None,
            response_storage,
            conversation_storage,
            item_storage,
            None,
            None,
            tx,
        ))
        .unwrap();
    });

    let events = futures::executor::block_on(drained_events(&mut rx));
    let terminal = events.last().expect("a terminal event");
    assert_eq!(terminal["type"], "response.completed", "{terminal}");
    assert!(
        bytes < input_len,
        "the turn allocated {bytes} B for an input of {input_len} B"
    );
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn an_unstored_streamed_turn_builds_no_final_object() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let description = "d".repeat(512);
    let properties: serde_json::Map<String, Value> = (0..256)
        .map(|i| {
            let property = json!({"type": "string", "description": description});
            (format!("field_{i}"), property)
        })
        .collect();
    let format_len = (properties.len() * description.len()) as u64;
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "input": "hi",
        "store": false,
        "text": {"format": {
            "type": "json_schema",
            "name": "answer",
            "schema": {"type": "object", "properties": properties}
        }}
    }))
    .unwrap();
    let request = Arc::new(request);
    let frames = vec![
        chat_event(
            json!({"role": "assistant", "content": "Hello there."}),
            None,
        ),
        chat_event(json!({}), Some("stop")),
        "data: [DONE]\n\n".to_string(),
    ];
    let body = Body::from_stream(futures_util::stream::iter(
        frames.into_iter().map(Ok::<_, std::convert::Infallible>),
    ));
    let response_storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let conversation_storage = Arc::new(smg_data_connector::MemoryConversationStorage::new());
    let item_storage = Arc::new(smg_data_connector::MemoryConversationItemStorage::new());
    let (tx, mut rx) = mpsc::channel(64);

    let bytes = bytes_allocated_during(|| {
        futures::executor::block_on(process_and_transform_sse_stream(
            body,
            request,
            None,
            None,
            response_storage,
            conversation_storage,
            item_storage,
            None,
            None,
            tx,
        ))
        .unwrap();
    });

    let events = futures::executor::block_on(drained_events(&mut rx));
    let terminal = events.last().expect("a terminal event");
    assert_eq!(terminal["type"], "response.completed", "{terminal}");
    assert!(
        bytes < format_len,
        "the turn allocated {bytes} B for a text format of {format_len} B"
    );
}

async fn drained_events(rx: &mut mpsc::Receiver<Result<Bytes, std::io::Error>>) -> Vec<Value> {
    let mut events = Vec::new();
    while let Some(Ok(bytes)) = rx.recv().await {
        let text = std::str::from_utf8(&bytes).unwrap();
        events.extend(
            text.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|data| serde_json::from_str::<Value>(data).unwrap()),
        );
    }
    events
}

async fn transformed_and_stored(
    frames: Vec<String>,
    request: ResponsesRequest,
) -> (Vec<Value>, Value) {
    let body = Body::from_stream(futures_util::stream::iter(
        frames.into_iter().map(Ok::<_, std::convert::Infallible>),
    ));
    let storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let (tx, mut rx) = mpsc::channel(64);
    process_and_transform_sse_stream(
        body,
        Arc::new(ResponsesRequest {
            store: Some(true),
            ..request
        }),
        None,
        None,
        storage.clone(),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        None,
        None,
        tx,
    )
    .await
    .unwrap();
    let events = drained_events(&mut rx).await;
    let id = events[0]["response"]["id"]
        .as_str()
        .expect("response.created names the id");
    let stored = storage
        .get_response(&smg_data_connector::ResponseId::from(id))
        .await
        .unwrap()
        .expect("a stored request's record")
        .raw_response;
    (events, stored)
}

fn output_ids(response: &Value) -> Vec<String> {
    response["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["id"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test]
async fn the_stored_streamed_object_serializes_responses_api_usage() {
    let chunk = ChatCompletionStreamResponse::builder("chat_test", "test-model")
        .usage(responses_api_test_usage())
        .build();
    let frames = vec![
        format!("data: {}\n\n", serde_json::to_string(&chunk).unwrap()),
        "data: [DONE]\n\n".into(),
    ];
    let (events, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
    assert_responses_api_usage(&stored);
    let terminal = events.last().expect("a terminal event");
    assert_eq!(terminal["response"]["output"], json!([]), "{terminal}");
    assert_eq!(terminal["response"]["output"], stored["output"]);
}

#[tokio::test]
async fn the_stored_streamed_object_carries_the_items_the_events_announced() {
    let frames = vec![
        chat_event(json!({"reasoning_content":"think"}), None),
        chat_event(json!({"content":"Hello"}), None),
        chat_event(
            json!({"tool_calls":[{"index":0,"id":"call_streamed","type":"function",
                "function":{"name":"lookup","arguments":"{}"}}]}),
            None,
        ),
        chat_event(json!({}), Some("tool_calls")),
        "data: [DONE]\n\n".into(),
    ];
    let (events, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
    let output = stored["output"].as_array().unwrap();
    let kinds: Vec<&str> = output
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["reasoning", "message", "function_call"], "{stored}");
    assert_eq!(output[0]["content"][0]["text"], "think", "{stored}");
    for (item, prefix) in output.iter().zip(["rs_", "msg_", "fc_"]) {
        let id = item["id"].as_str().unwrap();
        assert!(id.starts_with(prefix), "{item}");
        for event_type in ["response.output_item.added", "response.output_item.done"] {
            assert_eq!(
                events
                    .iter()
                    .filter(|e| e["type"] == event_type && e["item"]["id"] == id)
                    .count(),
                1,
                "{event_type} of {id}"
            );
        }
    }
    let call = &output[2];
    assert_eq!(call["call_id"], "call_streamed");
    assert_ne!(call["id"], call["call_id"], "{call}");
    let terminal = events.last().unwrap();
    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(output_ids(&terminal["response"]), output_ids(&stored));
}

#[tokio::test]
async fn namespace_stored_streamed_call_keeps_its_structured_identity() {
    let first = ChatCompletionStreamResponse::builder("chat_test", "test-model")
        .add_choice_tool_name(0, "call_test", "weather.lookup")
        .build();
    let frames = vec![
        format!("data: {}\n\n", serde_json::to_string(&first).unwrap()),
        chat_event(
            json!({"tool_calls":[{"index":0,"function":{"arguments":"{}"}}]}),
            Some("tool_calls"),
        ),
        "data: [DONE]\n\n".into(),
    ];
    let (_, stored) = transformed_and_stored(frames, namespace_test_request()).await;
    assert_eq!(stored["output"][0]["name"], "lookup");
    assert_eq!(stored["output"][0]["namespace"], "weather");
    assert_eq!(stored["output"][0]["arguments"], "{}");
    assert_eq!(stored["output"][0]["call_id"], "call_test");
}

#[tokio::test]
async fn stored_streamed_tool_calls_have_terminal_status() {
    for (finish_reason, expected_status) in [("tool_calls", "completed"), ("length", "incomplete")]
    {
        let frames = vec![
            chat_event(
                json!({"tool_calls":[{"index":0,"id":"call_weather","type":"function",
                    "function":{"name":"weather","arguments":"{}"}}]}),
                Some(finish_reason),
            ),
            "data: [DONE]\n\n".into(),
        ];
        let (_, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
        assert_eq!(stored["status"], expected_status);
        assert_eq!(stored["output"][0]["status"], "completed");
        assert_eq!(stored["output"][0]["call_id"], "call_weather");
        assert_eq!(stored["output"][0]["arguments"], "{}");
        if finish_reason == "length" {
            assert_eq!(stored["incomplete_details"]["reason"], "max_output_tokens");
        }
    }
}

#[tokio::test]
async fn failed_generation_does_not_complete_stored_partial_messages_or_tool_calls() {
    for finish_reason in ["failed", "error"] {
        let frames = vec![
            chat_event(
                json!({"content":"Partial reply","tool_calls":[{"index":0,"id":"call_weather",
                    "type":"function","function":{"name":"weather","arguments":"{\"city\":"}}]}),
                None,
            ),
            chat_event(json!({}), Some(finish_reason)),
            "data: [DONE]\n\n".into(),
        ];
        let (_, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
        assert_eq!(stored["status"], "failed", "{finish_reason}");
        assert_eq!(stored["output"].as_array().unwrap().len(), 2);
        assert_eq!(stored["output"][0]["type"], "message");
        assert_eq!(
            stored["output"][0]["status"], "in_progress",
            "{finish_reason}"
        );
        assert_eq!(stored["output"][0]["content"][0]["text"], "Partial reply");
        let item = &stored["output"][1];
        assert_eq!(item["status"], "in_progress", "{finish_reason}");
        assert_eq!(item["call_id"], "call_weather");
        assert_eq!(item["arguments"], "{\"city\":");
    }
}

#[tokio::test]
async fn length_truncated_stored_tool_call_preserves_earlier_completed_calls() {
    let frames = vec![
        chat_event(
            json!({"tool_calls":[
                {"index":0,"id":"call_weather","type":"function","function":{"name":"weather","arguments":"{}"}},
                {"index":1,"id":"call_time","type":"function","function":{"name":"time","arguments":"{\"tz\":"}}
            ]}),
            None,
        ),
        chat_event(json!({}), Some("length")),
        "data: [DONE]\n\n".into(),
    ];
    let (_, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
    assert_eq!(stored["status"], "incomplete");
    assert_eq!(stored["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(stored["output"].as_array().unwrap().len(), 2);
    assert_eq!(stored["output"][0]["status"], "completed");
    assert_eq!(stored["output"][0]["arguments"], "{}");
    assert_eq!(stored["output"][1]["status"], "incomplete");
    assert_eq!(stored["output"][1]["call_id"], "call_time");
    assert_eq!(stored["output"][1]["arguments"], "{\"tz\":");
}

#[tokio::test]
async fn a_stored_streamed_turn_whose_call_was_cut_reads_incomplete() {
    for finish_reason in [Some("abort"), Some("stop"), None] {
        let frames = vec![
            chat_event(
                json!({"tool_calls":[{"index":0,"id":"call_time","type":"function",
                    "function":{"name":"time","arguments":"{\"tz\":"}}]}),
                None,
            ),
            chat_event(json!({}), finish_reason),
            "data: [DONE]\n\n".into(),
        ];
        let (_, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
        assert_eq!(stored["status"], "incomplete", "{finish_reason:?}");
        assert!(stored["incomplete_details"].is_null(), "{finish_reason:?}");
        assert_eq!(
            stored["output"][0]["status"], "incomplete",
            "{finish_reason:?}"
        );
        assert_eq!(
            stored["output"][0]["arguments"], "{\"tz\":",
            "{finish_reason:?}"
        );
    }
}

#[tokio::test]
async fn a_stored_streamed_turn_whose_custom_call_was_cut_reads_incomplete_and_keeps_its_item() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "hi",
        "tools": [{"type": "custom", "name": "emit_command"}]
    }))
    .unwrap();
    for finish_reason in [Some("abort"), Some("stop"), None] {
        let frames = vec![
            chat_event(
                json!({"tool_calls":[{"index":0,"id":"call_c","type":"function",
                    "function":{"name":"emit_command","arguments":"{\"input\": \"pw"}}]}),
                None,
            ),
            chat_event(json!({}), finish_reason),
            "data: [DONE]\n\n".into(),
        ];
        let (_, stored) = transformed_and_stored(frames, request.clone()).await;
        assert_eq!(stored["status"], "incomplete", "{finish_reason:?}");
        assert!(stored["incomplete_details"].is_null(), "{finish_reason:?}");
        assert_eq!(
            stored["output"][0]["type"], "custom_tool_call",
            "{finish_reason:?}"
        );
        assert_eq!(
            stored["output"][0]["call_id"], "call_c",
            "{finish_reason:?}"
        );
    }
}

#[tokio::test]
async fn failed_terminal_retains_and_closes_partial_message_and_function() {
    for finish in [None, Some("failed"), Some("error")] {
        let mut frames = vec![chat_event(
            json!({"content":"Partial answer","tool_calls":[{"index":0,"id":"call_test",
                "type":"function","function":{"name":"lookup","arguments":"{\"city\":"}}]}),
            None,
        )];
        match finish {
            Some(finish) => frames.push(chat_event(json!({}), Some(finish))),
            None => frames.push(
                "data: {\"error\":{\"code\":\"internal_error\",\"message\":\"engine stopped\"}}\n\n"
                    .into(),
            ),
        }
        frames.push("data: [DONE]\n\n".into());
        let (events, stored) = transformed_and_stored(frames, ResponsesRequest::default()).await;
        let terminal = events.last().unwrap();
        assert_eq!(terminal["type"], "response.failed", "{finish:?}");
        assert_eq!(terminal["response"]["output"].as_array().unwrap().len(), 2);
        assert_eq!(stored["status"], "failed", "{finish:?}");
        assert_eq!(stored["error"], terminal["response"]["error"], "{finish:?}");
        if finish.is_some() {
            assert_eq!(stored["error"]["code"], "server_error");
            assert!(stored["error"]["message"]
                .as_str()
                .is_some_and(|s| !s.is_empty()));
        } else {
            assert_eq!(stored["error"]["code"], "internal_error");
            assert_eq!(stored["error"]["message"], "engine stopped");
        }
        for kind in ["message", "function_call"] {
            let output = terminal["response"]["output"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["type"] == kind)
                .unwrap();
            let saved = stored["output"]
                .as_array()
                .unwrap()
                .iter()
                .find(|item| item["type"] == kind)
                .unwrap();
            assert_eq!(output["status"], "in_progress", "{output}");
            assert_eq!(saved["id"], output["id"]);
            assert_eq!(saved["status"], output["status"]);
            assert_eq!(saved["arguments"], output["arguments"]);
            assert_eq!(saved["content"][0]["text"], output["content"][0]["text"]);
            for event_type in ["response.output_item.added", "response.output_item.done"] {
                assert_eq!(
                    events
                        .iter()
                        .filter(|e| e["type"] == event_type && e["item"]["id"] == output["id"])
                        .count(),
                    1
                );
            }
        }
        for kind in [
            "response.output_text.done",
            "response.content_part.done",
            "response.function_call_arguments.done",
        ] {
            assert_eq!(
                events.iter().filter(|e| e["type"] == kind).count(),
                1,
                "{events:?}"
            );
        }
    }
}

#[tokio::test]
async fn mcp_stream_preserves_structured_upstream_errors() {
    for (error, expected_code) in [
        (
            json!({"code":"overloaded","type":"server_error","message":"busy"}),
            "overloaded",
        ),
        (
            json!({"type":"internal_error","message":"busy"}),
            "internal_error",
        ),
        (
            json!({"code":null,"type":"internal_error","message":"busy"}),
            "internal_error",
        ),
        (json!({"message":"busy"}), "server_error"),
    ] {
        let frame = format!("data: {}\n\n", json!({"error":error}));
        let body = Body::from(frame);
        let mut emitter =
            ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
        let (tx, _rx) = mpsc::channel(64);
        let error = convert_and_accumulate_stream(body, &mut emitter, &tx, |_| false)
            .await
            .unwrap_err();
        let wire = serde_json::to_value(error).unwrap();
        assert_eq!(wire["code"], expected_code, "{wire}");
        assert_eq!(wire["message"], "busy");
    }
}

#[tokio::test]
async fn mcp_converter_hides_server_calls_but_streams_interleaved_client_calls() {
    let chunks: Vec<ChatCompletionStreamResponse> = [
        (json!({"tool_calls":[{"index":0,"id":"call_server","type":"function"},
            {"index":1,"id":"call_client","type":"function"}]}), None),
        (json!({"tool_calls":[{"index":0,"function":{"name":"server_tool","arguments":"{\"q\":"}},
            {"index":1,"function":{"name":"client_tool","arguments":"{\"q\":"}}]}), None),
        (json!({"tool_calls":[{"index":1,"function":{"arguments":"1}"}},
            {"index":0,"function":{"arguments":"2}"}}]}), None),
        (json!({}), Some("tool_calls")),
    ].into_iter().map(|(delta, finish)| serde_json::from_value(json!({
        "id":"chat_test","object":"chat.completion.chunk","created":0,"model":"test-model",
        "choices":[{"index":0,"delta":delta,"finish_reason":finish}],
    })).unwrap()).collect();
    let frames = chunks.into_iter().map(|chunk| {
        Ok::<_, std::convert::Infallible>(format!(
            "data: {}\n\n",
            serde_json::to_string(&chunk).unwrap()
        ))
    });
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, mut rx) = mpsc::channel(64);
    let response = convert_and_accumulate_stream(
        Body::from_stream(futures_util::stream::iter(frames)),
        &mut emitter,
        &tx,
        |name| name == "server_tool",
    )
    .await
    .unwrap();
    assert_eq!(
        response.choices[0]
            .message
            .tool_calls
            .as_ref()
            .unwrap()
            .len(),
        2
    );
    emitter.emit_terminal(None, None, &tx).await.unwrap();
    drop(tx);
    let mut events: Vec<Value> = Vec::new();
    while let Some(Ok(bytes)) = rx.recv().await {
        let text = std::str::from_utf8(&bytes).unwrap();
        events.push(
            serde_json::from_str(
                text.lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .unwrap(),
            )
            .unwrap(),
        );
    }
    let output = events.last().unwrap()["response"]["output"]
        .as_array()
        .unwrap();
    assert_eq!(output.len(), 1, "{events:?}");
    assert_eq!(output[0]["call_id"], "call_client");
    assert_eq!(output[0]["name"], "client_tool");
    assert_eq!(output[0]["arguments"], "{\"q\":1}");
    for kind in [
        "response.output_item.added",
        "response.output_item.done",
        "response.function_call_arguments.done",
    ] {
        assert_eq!(events.iter().filter(|e| e["type"] == kind).count(), 1);
    }
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "response.function_call_arguments.delta")
            .map(|e| e["delta"].as_str().unwrap())
            .collect::<String>(),
        "{\"q\":1}"
    );
    assert!(!events.iter().any(|e| e["item"]["name"] == "server_tool"));
}

#[tokio::test]
async fn mcp_transport_error_keeps_stream_error_code() {
    let body = Body::from_stream(futures_util::stream::iter([Err::<Bytes, _>(
        std::io::Error::other("connection reset"),
    )]));
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, _rx) = mpsc::channel(64);
    let error = convert_and_accumulate_stream(body, &mut emitter, &tx, |_| false)
        .await
        .unwrap_err();
    assert_eq!(error["code"], "stream_error");
    assert!(error["message"]
        .as_str()
        .unwrap()
        .contains("connection reset"));
}

#[tokio::test]
async fn a_stored_stream_whose_client_leaves_is_recorded_as_cancelled() {
    for store in [true, false] {
        let (body_tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
        let body = Body::from_stream(ReceiverStream::new(body_rx));
        let storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
        let (tx, mut rx) = mpsc::channel(64);
        let transform = process_and_transform_sse_stream(
            body,
            Arc::new(ResponsesRequest {
                store: Some(store),
                ..Default::default()
            }),
            None,
            None,
            storage.clone(),
            Arc::new(smg_data_connector::MemoryConversationStorage::new()),
            Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
            None,
            None,
            tx,
        );
        let client = async move {
            body_tx
                .send(Ok(Bytes::from(chat_event(
                    json!({"content":"Hello"}),
                    None,
                ))))
                .await
                .unwrap();
            let mut id = None;
            'read: while let Some(Ok(bytes)) = rx.recv().await {
                let text = std::str::from_utf8(&bytes).unwrap();
                for data in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
                    let event: Value = serde_json::from_str(data).unwrap();
                    if event["type"] == "response.created" {
                        id = event["response"]["id"].as_str().map(str::to_string);
                    }
                    if event["type"] == "response.output_text.delta" {
                        break 'read;
                    }
                }
            }
            drop(rx);
            (id.expect("response.created names the id"), body_tx)
        };
        // The joined futures are large; boxed, they stay off the test's stack.
        let (outcome, (id, body_tx)) = Box::pin(tokio::time::timeout(
            std::time::Duration::from_secs(5),
            async { tokio::join!(transform, client) },
        ))
        .await
        .expect("the body never ends; the client's leaving ends the read");
        assert_eq!(outcome.unwrap_err(), "Client disconnected");
        assert!(
            body_tx.is_closed(),
            "the chat body is dropped with the read"
        );
        let record = storage
            .get_response(&smg_data_connector::ResponseId::from(id.as_str()))
            .await
            .unwrap();
        if !store {
            assert!(record.is_none(), "an unstored response records nothing");
            continue;
        }
        let stored = record.expect("the stored stream's record").raw_response;
        assert_eq!(stored["status"], "cancelled", "{stored}");
        assert!(stored["error"].is_null(), "{stored}");
        assert!(stored["incomplete_details"].is_null(), "{stored}");
        assert_eq!(stored["output"][0]["type"], "message", "{stored}");
        assert_eq!(stored["output"][0]["status"], "in_progress", "{stored}");
        assert_eq!(stored["output"][0]["content"][0]["text"], "Hello");
        assert!(
            stored["output"][0]["id"]
                .as_str()
                .is_some_and(|id| id.starts_with("msg_")),
            "{stored}"
        );
    }
}

async fn read_until<E>(rx: &mut mpsc::Receiver<Result<Bytes, E>>, event_type: &str) -> String {
    let mut id = None;
    'read: while let Some(Ok(bytes)) = rx.recv().await {
        let text = std::str::from_utf8(&bytes).unwrap();
        for data in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
            let event: Value = serde_json::from_str(data).unwrap();
            if event["type"] == "response.created" {
                id = event["response"]["id"].as_str().map(str::to_string);
            }
            if event["type"] == event_type {
                break 'read;
            }
        }
    }
    id.expect("response.created names the id")
}

async fn stored_record(storage: &smg_data_connector::MemoryResponseStorage, id: &str) -> Value {
    storage
        .get_response(&smg_data_connector::ResponseId::from(id))
        .await
        .unwrap()
        .expect("the stored stream's record")
        .raw_response
}

#[tokio::test]
async fn a_client_that_leaves_during_the_closing_events_keeps_the_streamed_message() {
    let (body_tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    let body = Body::from_stream(ReceiverStream::new(body_rx));
    let storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    // One slot, so the client's leaving meets a closing event's send, not the parked body read.
    let (tx, mut rx) = mpsc::channel(1);
    let transform = process_and_transform_sse_stream(
        body,
        Arc::new(ResponsesRequest {
            store: Some(true),
            ..Default::default()
        }),
        None,
        None,
        storage.clone(),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        None,
        None,
        tx,
    );
    let client = async move {
        for frame in [
            chat_event(json!({"content":"Hello"}), None),
            chat_event(json!({}), Some("stop")),
        ] {
            body_tx.send(Ok(Bytes::from(frame))).await.unwrap();
        }
        let id = read_until(&mut rx, "response.output_text.delta").await;
        drop(rx);
        (id, body_tx)
    };
    let (outcome, (id, _body_tx)) = Box::pin(tokio::time::timeout(
        std::time::Duration::from_secs(5),
        async { tokio::join!(transform, client) },
    ))
    .await
    .expect("the client's leaving ends the read");
    assert_eq!(outcome.unwrap_err(), "Client disconnected");
    let stored = stored_record(&storage, &id).await;
    assert_eq!(stored["status"], "completed", "{stored}");
    assert_eq!(stored["output"][0]["type"], "message", "{stored}");
    assert_eq!(stored["output"][0]["status"], "completed", "{stored}");
    assert_eq!(
        stored["output"][0]["content"][0]["text"], "Hello",
        "{stored}"
    );
}

#[tokio::test]
async fn a_client_that_leaves_after_the_finish_keeps_the_finish() {
    let (body_tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    let body = Body::from_stream(ReceiverStream::new(body_rx));
    let storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let (tx, mut rx) = mpsc::channel(64);
    let transform = process_and_transform_sse_stream(
        body,
        Arc::new(ResponsesRequest {
            store: Some(true),
            ..Default::default()
        }),
        None,
        None,
        storage.clone(),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        None,
        None,
        tx,
    );
    let client = async move {
        for frame in [
            chat_event(json!({"content":"Hello"}), None),
            chat_event(json!({}), Some("length")),
        ] {
            body_tx.send(Ok(Bytes::from(frame))).await.unwrap();
        }
        let id = read_until(&mut rx, "response.output_item.done").await;
        drop(rx);
        (id, body_tx)
    };
    let (outcome, (id, _body_tx)) = Box::pin(tokio::time::timeout(
        std::time::Duration::from_secs(5),
        async { tokio::join!(transform, client) },
    ))
    .await
    .expect("the client's leaving ends the read");
    assert_eq!(outcome.unwrap_err(), "Client disconnected");
    let stored = stored_record(&storage, &id).await;
    assert_eq!(stored["status"], "incomplete", "{stored}");
    assert_eq!(
        stored["incomplete_details"]["reason"], "max_output_tokens",
        "{stored}"
    );
    assert_eq!(
        stored["output"][0]["content"][0]["text"], "Hello",
        "{stored}"
    );
    assert_ne!(stored["output"][0]["status"], "in_progress", "{stored}");
}

#[tokio::test]
async fn a_cancelled_record_closes_the_open_reasoning_and_call_items_in_progress() {
    for (delta, leave_at, item_type) in [
        (
            json!({"reasoning_content":"think"}),
            "response.reasoning_text.delta",
            "reasoning",
        ),
        (
            json!({"tool_calls":[{"index":0,"id":"call_open","type":"function",
                "function":{"name":"lookup","arguments":"{\"q\":"}}]}),
            "response.function_call_arguments.delta",
            "function_call",
        ),
    ] {
        let (body_tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
        let body = Body::from_stream(ReceiverStream::new(body_rx));
        let storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
        let (tx, mut rx) = mpsc::channel(64);
        let transform = process_and_transform_sse_stream(
            body,
            Arc::new(ResponsesRequest {
                store: Some(true),
                ..Default::default()
            }),
            None,
            None,
            storage.clone(),
            Arc::new(smg_data_connector::MemoryConversationStorage::new()),
            Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
            None,
            None,
            tx,
        );
        let client = async move {
            body_tx
                .send(Ok(Bytes::from(chat_event(delta, None))))
                .await
                .unwrap();
            let id = read_until(&mut rx, leave_at).await;
            drop(rx);
            (id, body_tx)
        };
        let (outcome, (id, _body_tx)) = Box::pin(tokio::time::timeout(
            std::time::Duration::from_secs(5),
            async { tokio::join!(transform, client) },
        ))
        .await
        .expect("the client's leaving ends the read");
        assert_eq!(outcome.unwrap_err(), "Client disconnected");
        let stored = stored_record(&storage, &id).await;
        assert_eq!(stored["status"], "cancelled", "{item_type}: {stored}");
        assert_eq!(stored["output"][0]["type"], item_type, "{stored}");
        assert_eq!(stored["output"][0]["status"], "in_progress", "{stored}");
    }
}

#[tokio::test]
async fn a_client_that_leaves_while_the_chat_body_is_stalled_ends_the_read_at_once() {
    let (body_tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    let body = Body::from_stream(ReceiverStream::new(body_rx));
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, rx) = mpsc::channel(64);
    let read = convert_and_accumulate_stream(body, &mut emitter, &tx, |_| false);
    let leave = async move {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        drop(rx);
    };
    let (outcome, ()) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::join!(read, leave)
    })
    .await
    .expect("the body never yields; the client's leaving ends the read");
    let error = outcome.unwrap_err();
    assert_eq!(error["code"], "stream_error");
    assert_eq!(error["message"], "Client disconnected");
    assert!(
        body_tx.is_closed(),
        "the chat body is dropped with the read"
    );
}

#[test]
fn the_wait_a_parked_read_registered_wakes_the_reader_after_that_read() {
    use std::{
        cell::Cell,
        future::Future,
        sync::atomic::{AtomicUsize, Ordering},
        task::{Context, Poll, Wake, Waker},
    };

    struct Wakes(AtomicUsize);
    impl Wake for Wakes {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let wakes = Arc::new(Wakes(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&wakes));
    let mut cx = Context::from_waker(&waker);

    let (body_tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(4);
    let body = Body::from_stream(ReceiverStream::new(body_rx));
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, rx) = mpsc::channel(64);
    let rx = Cell::new(Some(rx));
    let mut read = std::pin::pin!(convert_and_accumulate_stream(
        body,
        &mut emitter,
        &tx,
        |_| {
            drop(rx.take());
            true
        }
    ));
    assert!(read.as_mut().poll(&mut cx).is_pending());
    let call = json!({"tool_calls":[{"index":0,"id":"call_server","type":"function",
        "function":{"name":"server_tool","arguments":""}}]});
    body_tx
        .try_send(Ok(Bytes::from_static(b": keep-alive\n\n")))
        .unwrap();
    body_tx
        .try_send(Ok(Bytes::from(chat_event(call, None))))
        .unwrap();
    assert_eq!(wakes.0.load(Ordering::SeqCst), 1, "the frames' one wake");
    let Poll::Ready(Err(error)) = read.as_mut().poll(&mut cx) else {
        panic!("the read ends at the first read after the client left");
    };
    assert_eq!(error["message"], "Client disconnected");
    assert_eq!(
        wakes.0.load(Ordering::SeqCst),
        2,
        "the client's leaving wakes the reader through the kept wait"
    );
}

#[test]
fn the_chat_sse_reader_sorts_a_frames_events() {
    let frame = concat!(
        ": keep-alive\n\n",
        "data: {\"id\":\"chat_test\",\"object\":\"chat.completion.chunk\",\"created\":0,\
             \"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\
             \"finish_reason\":null}]}\n\n",
        "data: {\"unexpected\":true}\n\n",
        "data: {\"error\":{\"type\":\"internal_error\",\"message\":\"engine unavailable\"}}\n\n",
        "data: {\"error\":{\"code\":\"rate_limited\"}}\n\n",
        "data: [DONE]\n\n",
        "data: {\"after\":\"done\"}\n\n",
    );
    let read: Vec<String> = chat_sse_events::<ChatCompletionStreamResponse>(frame)
        .map(|event| match event {
            ChatSseEvent::Chunk(chunk) => format!(
                "chunk:{}",
                chunk.choices[0].delta.content.as_deref().unwrap_or("")
            ),
            ChatSseEvent::UpstreamError(error) => format!("error:{error}"),
            ChatSseEvent::Done => "done".to_string(),
            ChatSseEvent::Other(event) => format!("other:{event}"),
        })
        .collect();
    assert_eq!(
        read,
        [
            "chunk:hi",
            "other:data: {\"unexpected\":true}",
            "error:{\"code\":\"internal_error\",\"message\":\"engine unavailable\"}",
            "error:{\"code\":\"rate_limited\",\"message\":\"Upstream generation failed\"}",
            "done",
            "other:data: {\"after\":\"done\"}",
        ]
    );
}

fn chunk_reads<'a, C: Deserialize<'a> + ChatChunkParts>(
    body: &'a str,
    usage: impl Fn(&C) -> Option<&Usage>,
) -> Vec<String> {
    chat_sse_events::<C>(body)
        .map(|event| match event {
            ChatSseEvent::Chunk(chunk) => {
                let calls: Vec<_> = (0..)
                    .map_while(|at| chunk.tool_call(at))
                    .map(|call| (call.index, call.id, call.name, call.arguments))
                    .collect();
                format!(
                    "chunk: {:?} {:?} {calls:?} {:?} {:?}",
                    chunk.reasoning(),
                    chunk.content(),
                    chunk.finish_reason(),
                    usage(&chunk).map(|usage| json!(usage))
                )
            }
            ChatSseEvent::UpstreamError(error) => format!("error: {error}"),
            ChatSseEvent::Done => "done".to_string(),
            ChatSseEvent::Other(event) => format!("other: {event}"),
        })
        .collect()
}

#[test]
fn the_borrowed_chunk_view_reads_what_the_owned_chunk_reads() {
    let body = [
        ": keep-alive\n\n".to_string(),
        chat_event(json!({"role": "assistant", "content": ""}), None),
        chat_event(json!({"reasoning_content": "th\u{e9} \"why\"\n"}), None),
        chat_event(json!({"content": "Hello"}), None),
        chat_event(json!({"content": " \"quoted\"\n\ttab \u{1F600}"}), None),
        "data: {\"id\":\"chat_test\",\"object\":\"chat.completion.chunk\",\"created\":0,\
             \"model\":\"test-model\",\"choices\":[\
             {\"index\":0,\"delta\":{\"content\":\"first\"},\"finish_reason\":null},\
             {\"index\":1,\"delta\":{\"content\":\"second\"},\"logprobs\":null,\
             \"finish_reason\":null}]}\n\n"
            .to_string(),
        chat_event(
            json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":"}}]}),
            None,
        ),
        chat_event(
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"Paris\"}"}},
                {"index": 1, "id": "call_2", "function": {"name": "get_time"}}]}),
            None,
        ),
        "data: {\"unexpected\":true}\n\n".to_string(),
        chat_event(json!({}), Some("tool_calls")),
        "data: {\"id\":\"chat_test\",\"object\":\"chat.completion.chunk\",\"created\":0,\
             \"model\":\"test-model\",\"choices\":[],\
             \"usage\":{\"prompt_tokens\":3,\"completion_tokens\":5,\"total_tokens\":8}}\n\n"
            .to_string(),
        "data: {\"error\":{\"type\":\"internal_error\",\"message\":\"engine unavailable\"}}\n\n"
            .to_string(),
        "data: [DONE]\n\n".to_string(),
        "data: {\"after\":\"done\"}\n\n".to_string(),
    ]
    .concat();
    let owned = chunk_reads::<ChatCompletionStreamResponse>(&body, |chunk| chunk.usage.as_ref());
    let view = chunk_reads::<ChatChunkView<'_>>(&body, |chunk| chunk.usage.as_ref());
    assert_eq!(view, owned);
    assert_eq!(owned.len(), 13);
    let chunks = owned.iter().filter(|read| read.starts_with("chunk: "));
    assert_eq!(chunks.count(), 9);
    assert!(owned[4].contains("first") && !owned[4].contains("second"));
    assert_eq!(owned[7], "other: data: {\"unexpected\":true}");
    assert_eq!(
        owned[10],
        "error: {\"code\":\"internal_error\",\"message\":\"engine unavailable\"}"
    );
    assert_eq!(owned[11], "done");
    assert_eq!(owned[12], "other: data: {\"after\":\"done\"}");

    let read = |event: &str| -> bool {
        let data = event.trim().strip_prefix("data: ").unwrap();
        let view: ChatChunkView<'_> = serde_json::from_str(data).unwrap();
        let content = view
            .choices
            .0
            .as_ref()
            .and_then(|choice| choice.delta.content.as_ref());
        matches!(content, Some(JsonText(Cow::Borrowed(_))))
    };
    assert!(read(&chat_event(json!({"content": "Hello"}), None)));
    assert!(!read(&chat_event(json!({"content": "a\"b"}), None)));
}

fn chat_event(delta: Value, finish_reason: Option<&str>) -> String {
    format!(
        "data: {}\n\n",
        json!({
            "id":"chat_test","object":"chat.completion.chunk","created":0,"model":"test-model",
            "choices":[{"index":0,"delta":delta,"finish_reason":finish_reason}]
        })
    )
}

#[tokio::test]
async fn drained_frame_feeds_every_chat_chunk_to_the_responses_stream() {
    let frames = vec![
        [
            chat_event(json!({"role":"assistant","content":""}), None),
            chat_event(json!({"content":"Hel"}), None),
            chat_event(json!({"content":"lo"}), None),
        ]
        .concat(),
        [
            chat_event(json!({}), Some("stop")),
            "data: [DONE]\n\n".to_string(),
        ]
        .concat(),
    ];
    let mut rx = transformed_chat_stream(frames).await;
    let mut events: Vec<Value> = Vec::new();
    while let Some(Ok(bytes)) = rx.recv().await {
        let text = std::str::from_utf8(&bytes).unwrap();
        for data in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
            events.push(serde_json::from_str(data).unwrap_or(Value::String(data.to_string())));
        }
    }
    assert!(
        events.iter().all(|e| e["sequence_number"].is_u64()),
        "a chat frame reached the client unconverted: {events:?}"
    );
    let text: String = events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert_eq!(text, "Hello");
    let terminal = events.last().unwrap();
    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(
        terminal["response"]["output"][0]["content"][0]["text"],
        "Hello"
    );
}

#[tokio::test]
async fn drained_frame_feeds_every_chat_chunk_to_the_mcp_converter() {
    let frame = [
        chat_event(
            json!({"tool_calls":[{"index":0,"id":"call_server","type":"function",
                "function":{"name":"server_tool","arguments":""}}]}),
            None,
        ),
        chat_event(
            json!({"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":1}"}}]}),
            None,
        ),
        chat_event(json!({}), Some("tool_calls")),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat();
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, _rx) = mpsc::channel(64);
    let response = convert_and_accumulate_stream(Body::from(frame), &mut emitter, &tx, |name| {
        name == "server_tool"
    })
    .await
    .unwrap();
    let choice = &response.choices[0];
    assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
    let calls = choice
        .message
        .tool_calls
        .as_ref()
        .expect("the server call of the frame is accumulated");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_server");
    assert_eq!(calls[0].function.name, "server_tool");
    assert_eq!(calls[0].function.arguments.as_deref(), Some("{\"q\":1}"));
}

#[tokio::test]
async fn drained_frame_error_fails_the_mcp_stream() {
    let frame = [
        chat_event(json!({"role":"assistant","content":"Part"}), None),
        "data: {\"error\":{\"message\":\"engine unavailable\",\"type\":\"internal_error\"}}\n\n"
            .to_string(),
    ]
    .concat();
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, _rx) = mpsc::channel(64);
    let error = convert_and_accumulate_stream(Body::from(frame), &mut emitter, &tx, |_| false)
        .await
        .unwrap_err();
    assert_eq!(error["code"], "internal_error");
    assert_eq!(error["message"], "engine unavailable");
}

#[tokio::test]
async fn a_body_read_error_fails_the_responses_stream_and_its_record() {
    let frames: Vec<Result<String, std::io::Error>> = vec![
        Ok(chat_event(
            json!({"role":"assistant","content":"Part"}),
            None,
        )),
        Err(std::io::Error::other("the engine reset the connection")),
    ];
    let body = Body::from_stream(futures_util::stream::iter(frames));
    let response_storage = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let (tx, mut rx) = mpsc::channel(64);
    process_and_transform_sse_stream(
        body,
        Arc::new(ResponsesRequest {
            store: Some(true),
            ..Default::default()
        }),
        None,
        None,
        response_storage.clone(),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        None,
        None,
        tx,
    )
    .await
    .unwrap();
    let mut events: Vec<Value> = Vec::new();
    while let Some(Ok(bytes)) = rx.recv().await {
        let text = std::str::from_utf8(&bytes).unwrap();
        for data in text.lines().filter_map(|line| line.strip_prefix("data: ")) {
            events.push(serde_json::from_str(data).unwrap());
        }
    }
    let text: String = events
        .iter()
        .filter(|e| e["type"] == "response.output_text.delta")
        .map(|e| e["delta"].as_str().unwrap())
        .collect();
    assert_eq!(text, "Part", "the text before the cut reaches the client");
    let terminal = events.last().expect("a terminal event");
    assert_eq!(terminal["type"], "response.failed", "{terminal}");
    assert_eq!(terminal["response"]["status"], "failed");
    assert_eq!(terminal["response"]["error"]["code"], "stream_error");
    let message = terminal["response"]["error"]["message"]
        .as_str()
        .expect("the error's message");
    assert!(
        message.starts_with("Stream read error: ")
            && message.contains("the engine reset the connection"),
        "{message}"
    );
    assert!(!events.iter().any(|e| e["type"] == "response.completed"));
    let id = terminal["response"]["id"]
        .as_str()
        .expect("the response id");
    let stored = response_storage
        .get_response(&smg_data_connector::ResponseId::from(id))
        .await
        .unwrap()
        .expect("the failed response is stored");
    assert_eq!(stored.raw_response["status"], "failed");
    assert_eq!(
        stored.raw_response["error"], terminal["response"]["error"],
        "the record carries the error the client saw"
    );
}

#[test]
fn the_events_of_a_frame_are_split_at_the_blank_line_as_before() {
    let frame = "data: {\"a\":1}\n\ndata: {\"b\":2}\n\n\n\n: keep-alive\n\ndata: [DONE]\n\n";
    let events: Vec<&str> = sse_events(frame).collect();
    let split: Vec<&str> = frame
        .split("\n\n")
        .map(str::trim)
        .filter(|event| !event.is_empty())
        .collect();
    assert_eq!(events, split);
    assert_eq!(
        events,
        [
            "data: {\"a\":1}",
            "data: {\"b\":2}",
            ": keep-alive",
            "data: [DONE]"
        ]
    );
    assert_eq!(sse_events("").count(), 0);
    assert_eq!(sse_events("\n\n").count(), 0);
    assert_eq!(sse_events("data: x").collect::<Vec<_>>(), ["data: x"]);
}

#[test]
fn a_frame_of_valid_bytes_is_borrowed_and_an_invalid_one_is_replaced() {
    let valid = b"data: {\"id\":\"chatcmpl-1\"}\n\n";
    let frame = frame_text(valid);
    assert!(matches!(frame, Cow::Borrowed(_)));
    assert_eq!(frame.as_ref(), std::str::from_utf8(valid).unwrap());

    let invalid = b"data: \xff\n\n";
    let frame = frame_text(invalid);
    assert!(matches!(frame, Cow::Owned(_)));
    assert_eq!(frame.as_ref(), "data: \u{FFFD}\n\n");
}

/// The figure is for a test build on x86_64 Linux, and the case runs nowhere else.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn a_streams_future_stays_within_its_measured_size() {
    let (tx, _rx) = mpsc::channel(1);
    let request = Arc::new(ResponsesRequest::default());
    let responses = Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let conversations = Arc::new(smg_data_connector::MemoryConversationStorage::new());
    let items = Arc::new(smg_data_connector::MemoryConversationItemStorage::new());
    let departure = record_departure(
        ResponseStreamEventEmitter::new("resp_1".to_string(), request.model.clone(), 0),
        None,
        &request,
        responses.clone(),
        conversations.clone(),
        items.clone(),
        None,
        None,
        &tx,
    );
    let stream = process_and_transform_sse_stream(
        Body::empty(),
        request.clone(),
        None,
        None,
        responses,
        conversations,
        items,
        None,
        None,
        tx.clone(),
    );
    // Pinned at 6,832 B in a test build; awaited in place, the departure's future (5,504 B) would
    // fit in the room of the stream's other states, so the size does not show its box.
    let held = size_of_val(&stream);
    let departure = size_of_val(&departure);
    assert!(
        held <= 6832,
        "a stream's future is {held} B, over its 6832 B; its departure's future is {departure} B"
    );
}

fn tool_turn_frame() -> String {
    [
        chat_event(json!({"role":"assistant","reasoning_content":"why "}), None),
        chat_event(json!({"reasoning_content":"so"}), None),
        chat_event(json!({"content":"Looking"}), None),
        chat_event(json!({"content":" up"}), None),
        chat_event(
            json!({"tool_calls":[{"index":0,"id":"call_server","type":"function",
                "function":{"name":"server_tool","arguments":"{\"q\":"}}]}),
            None,
        ),
        chat_event(
            json!({"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}),
            None,
        ),
        chat_event(json!({}), Some("tool_calls")),
        "data: [DONE]\n\n".to_string(),
    ]
    .concat()
}

#[tokio::test]
async fn a_streamed_tool_turn_reaches_the_client_whole_and_its_answer_keeps_no_text() {
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, mut rx) = mpsc::channel(64);
    let answer =
        convert_and_accumulate_stream(Body::from(tool_turn_frame()), &mut emitter, &tx, |name| {
            name == "server_tool"
        })
        .await
        .unwrap();
    emitter.emit_terminal(None, None, &tx).await.unwrap();
    drop(tx);
    let events = drained_events(&mut rx).await;
    let deltas: String = events
        .iter()
        .filter(|e| e["type"].as_str().is_some_and(|t| t.ends_with(".delta")))
        .filter_map(|e| e["delta"].as_str())
        .collect();
    assert_eq!(deltas, "why soLooking up");
    let output = &events.last().unwrap()["response"]["output"];
    let kinds: Vec<&str> = output
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["reasoning", "message"], "{output}");
    let stored = output.to_string();
    assert!(
        stored.contains("\"why so\"") && stored.contains("\"Looking up\""),
        "{stored}"
    );

    let message = &answer.choices[0].message;
    assert_eq!(message.reasoning_content.as_deref(), Some("why so"));
    let calls = message.tool_calls.as_deref().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_server");
    assert_eq!(calls[0].function.name, "server_tool");
    assert_eq!(calls[0].function.arguments.as_deref(), Some("{\"q\":1}"));
    assert_eq!(message.content, None, "the emitter alone holds the text");
}

#[tokio::test]
async fn the_next_request_carries_the_thought_and_the_call_of_a_streamed_turn() {
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    let (tx, _rx) = mpsc::channel(64);
    let mut answer =
        convert_and_accumulate_stream(Body::from(tool_turn_frame()), &mut emitter, &tx, |name| {
            name == "server_tool"
        })
        .await
        .unwrap();
    let mut state = ToolLoopState::default();
    let thought = answer
        .choices
        .first_mut()
        .and_then(|choice| choice.message.reasoning_content.take());
    state.keep_turn_thought(thought, || Some("reasoning_content"));
    let call = take_all_tool_calls_from_chat(answer).remove(0);
    state.record_call(
        None,
        call.call_id,
        call.name,
        call.arguments,
        "found".to_string(),
        openai_protocol::responses::ResponseOutputItem::new_function_tool_call(
            "fc_server".to_string(),
            "call_server".to_string(),
            "server_tool".to_string(),
            "{\"q\":1}".to_string(),
            None,
            "completed".to_string(),
        ),
    );
    let carry = serde_json::to_value(&state.calls_to_carry).unwrap();
    assert_eq!(carry[0]["type"], "reasoning", "{carry}");
    assert!(carry[0].to_string().contains("\"why so\""), "{carry}");
    assert_eq!(carry[1]["type"], "function_call", "{carry}");
    assert_eq!(carry[1]["call_id"], "call_server");
    assert_eq!(carry[1]["name"], "server_tool");
    assert_eq!(carry[1]["arguments"], "{\"q\":1}");
    assert_eq!(carry.as_array().unwrap().len(), 2, "{carry}");
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn a_stored_streamed_turn_gives_its_text_to_the_record_not_a_copy() {
    const ID: &str = "resp_stored_turn";

    // Counts bytes this thread allocated while a turn ran, via the allocator's thread counter;
    // frees do not subtract.
    async fn allocated_by_turn(
        frames: Vec<String>,
        store: bool,
    ) -> (u64, Arc<smg_data_connector::MemoryResponseStorage>) {
        let counter = tikv_jemalloc_ctl::thread::allocatedp::read().expect("thread.allocatedp");
        let body = Body::from_stream(futures_util::stream::iter(
            frames.into_iter().map(Ok::<_, std::convert::Infallible>),
        ));
        let responses = Arc::new(smg_data_connector::MemoryResponseStorage::new());
        let conversations = Arc::new(smg_data_connector::MemoryConversationStorage::new());
        let items = Arc::new(smg_data_connector::MemoryConversationItemStorage::new());
        let request = Arc::new(ResponsesRequest {
            store: Some(store),
            ..Default::default()
        });
        let id = Some(ID.to_string());
        let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        let before = counter.get();
        let drain = async move { while rx.recv().await.is_some() {} };
        let run = process_and_transform_sse_stream(
            body,
            request,
            None,
            id,
            responses.clone(),
            conversations,
            items,
            None,
            None,
            tx,
        );
        let (result, ()) = tokio::join!(run, drain);
        let allocated = counter.get() - before;
        result.expect("the turn streams to its end");
        (allocated, responses)
    }

    let delta = format!("{} ", "x".repeat(63));
    let mut events: Vec<String> = (0..2000)
        .map(|_| chat_event(json!({ "content": delta }), None))
        .collect();
    events.push(chat_event(json!({}), Some("stop")));
    events.push("data: [DONE]\n\n".to_string());
    let frames: Vec<String> = events.chunks(50).map(|chunk| chunk.concat()).collect();
    let text = 2000 * delta.len() as u64;

    // Warm-up turns of each kind run first so what a process builds once counts on neither side.
    allocated_by_turn(frames.clone(), true).await;
    allocated_by_turn(frames.clone(), false).await;
    let (stored, storage) = allocated_by_turn(frames.clone(), true).await;
    let (unstored, _) = allocated_by_turn(frames, false).await;

    let record = stored_record(&storage, ID).await;
    assert!(
        record["output"][0]["content"][0]["text"] == delta.repeat(2000),
        "the record does not read the 2,000 deltas as its message text"
    );
    let cost = stored.saturating_sub(unstored);
    assert!(
        cost < 2 * text,
        "storing the turn allocated {cost} B above the unstored turn; its text is {text} B"
    );
}

struct TurnOneToolCallTokenizer {
    base: llm_tokenizer::MockTokenizer,
    fired: AtomicBool,
    on_first_decode: Box<dyn Fn() + Send + Sync>,
}

impl llm_tokenizer::traits::Encoder for TurnOneToolCallTokenizer {
    fn encode(
        &self,
        text: &str,
        add_special: bool,
    ) -> anyhow::Result<llm_tokenizer::traits::Encoding> {
        self.base.encode(text, add_special)
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special: bool,
    ) -> anyhow::Result<Vec<llm_tokenizer::traits::Encoding>> {
        self.base.encode_batch(texts, add_special)
    }
}

impl llm_tokenizer::traits::Decoder for TurnOneToolCallTokenizer {
    fn decode(&self, ids: &[u32], _skip_special: bool) -> anyhow::Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        if !self.fired.swap(true, Ordering::SeqCst) {
            (self.on_first_decode)();
        }
        Ok(r#"<tool_call>{"name":"echo","arguments":{}}</tool_call>"#.to_string())
    }
}

impl llm_tokenizer::traits::Tokenizer for TurnOneToolCallTokenizer {
    fn vocab_size(&self) -> usize {
        self.base.vocab_size()
    }

    fn get_special_tokens(&self) -> &llm_tokenizer::traits::SpecialTokens {
        self.base.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.base.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.base.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        params: llm_tokenizer::chat_template::ChatTemplateParams,
    ) -> anyhow::Result<String> {
        self.base.apply_chat_template(messages, params)
    }
}

fn loaded_history(request: ResponsesRequest) -> LoadedHistory {
    LoadedHistory {
        request,
        input_item_indices: Vec::new(),
    }
}

async fn run_two_turn_streaming_mcp_loop(
    model: &str,
    break_turn_two: impl FnOnce(
        Arc<WorkerRegistry>,
        smg_worker::registry::WorkerId,
        Arc<llm_tokenizer::TokenizerRegistry>,
    ) -> Box<dyn Fn() + Send + Sync>,
) -> (http::StatusCode, String) {
    let (status, body, _, _) =
        run_two_turn_streaming_mcp_loop_stored(model, false, None, break_turn_two).await;
    (status, body)
}

#[tokio::test]
async fn later_turn_reported_refusal_logs_at_debug_not_warn() {
    use smg_worker::worker::WorkerStatus;
    use tracing::Level;

    use crate::observability::logging::test_support::{
        every_line, test_subscriber, LinesAtWarnOrAbove,
    };

    const MODEL: &str = "streaming-mcp-later-turn-refusal-model";

    let lines = LinesAtWarnOrAbove::default();
    let subscriber = test_subscriber(lines.clone());
    let (status, body) = run_two_turn_streaming_mcp_loop(MODEL, |registry, worker_id, _| {
        Box::new(move || {
            registry.transition_status(&worker_id, WorkerStatus::NotReady);
        })
    })
    .await;
    drop(subscriber);

    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert!(
        body.contains("event: response.failed")
            && body.contains("\"code\":\"no_available_workers\""),
        "expected terminal response.failed event for refused second turn, got: {body}"
    );
    let loop_warns: Vec<_> = lines
        .lines()
        .into_iter()
        .filter(|(level, msg)| {
            *level == Level::ERROR || msg.starts_with("Streaming tool loop error:")
        })
        .collect();
    assert!(
        loop_warns.is_empty(),
        "reported refusal on a later streaming MCP turn must not emit WARN/ERROR: {loop_warns:?}"
    );

    let all_lines = every_line();
    let (status, body) = run_two_turn_streaming_mcp_loop(MODEL, |registry, worker_id, _| {
        Box::new(move || {
            registry.transition_status(&worker_id, WorkerStatus::NotReady);
        })
    })
    .await;
    assert_eq!(status, http::StatusCode::OK);
    assert!(
        body.contains("event: response.failed")
            && body.contains("\"code\":\"no_available_workers\""),
        "{body}"
    );
    all_lines.assert(|captured| {
        let has_debug = captured.iter().any(|line| {
            line.contains("DEBUG")
                && line.contains(
                    "Streaming tool loop error: Pipeline execution failed with status 503 Service Unavailable",
                )
        });
        let has_warn = captured.iter().any(|line| {
            line.contains("WARN") && line.contains("Streaming tool loop error:")
        });
        if has_debug && !has_warn {
            Ok(())
        } else {
            Err(format!("expected DEBUG and no WARN for Streaming tool loop error; got {captured:?}"))
        }
    });
}

#[tokio::test]
async fn later_turn_unreported_error_keeps_warn_line() {
    use tracing::Level;

    use crate::observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove};

    const MODEL: &str = "streaming-mcp-later-turn-unreported-error-model";

    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());
    let (status, body) = run_two_turn_streaming_mcp_loop(MODEL, |_, _, tokenizers| {
        Box::new(move || {
            tokenizers.clear();
        })
    })
    .await;

    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert!(
        body.contains("event: response.failed")
            && body.contains("\"code\":\"tokenizer_not_found\""),
        "expected terminal response.failed event for failed second turn, got: {body}"
    );
    assert!(
        lines.lines().iter().any(|(level, msg)| {
            *level == Level::WARN
                && msg == "Streaming tool loop error: Pipeline execution failed with status 500 Internal Server Error"
        }),
        "unreported error on a later streaming MCP turn must keep WARN: {:?}",
        lines.lines()
    );
}

struct RecordingResponseStorage {
    inner: smg_data_connector::MemoryResponseStorage,
    terminal_writes: parking_lot::Mutex<Vec<(String, Option<String>)>>,
    committed_terminal_writes: parking_lot::Mutex<Vec<(String, Option<String>)>>,
    in_progress_gate: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>,
    first_terminal_gate: Option<(
        AtomicBool,
        Arc<tokio::sync::Notify>,
        Arc<tokio::sync::Notify>,
    )>,
}

impl RecordingResponseStorage {
    fn new(in_progress_gate: Option<(Arc<tokio::sync::Notify>, Arc<tokio::sync::Notify>)>) -> Self {
        Self {
            inner: smg_data_connector::MemoryResponseStorage::new(),
            terminal_writes: parking_lot::Mutex::new(Vec::new()),
            committed_terminal_writes: parking_lot::Mutex::new(Vec::new()),
            in_progress_gate,
            first_terminal_gate: None,
        }
    }

    fn with_first_terminal_gate(
        reached: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    ) -> Self {
        Self {
            first_terminal_gate: Some((AtomicBool::new(false), reached, release)),
            ..Self::new(None)
        }
    }

    fn record_if_terminal(&self, raw: &Value, committed: bool) {
        let status = raw["status"].as_str().unwrap_or("");
        if background::is_terminal(status) {
            let entry = (
                status.to_string(),
                raw["error"]["code"].as_str().map(str::to_string),
            );
            self.terminal_writes.lock().push(entry.clone());
            if committed {
                self.committed_terminal_writes.lock().push(entry);
            }
        }
    }

    fn terminal_writes(&self) -> Vec<(String, Option<String>)> {
        self.terminal_writes.lock().clone()
    }

    fn committed_terminal_writes(&self) -> Vec<(String, Option<String>)> {
        self.committed_terminal_writes.lock().clone()
    }
}

response_storage_over! {
    RecordingResponseStorage.inner;
    passes store_response, get_response, delete_response, list_identifier_responses, delete_identifier_responses;
    async fn store_response_if_open(
        &self,
        response: smg_data_connector::StoredResponse,
    ) -> Result<smg_data_connector::ConditionalStore, smg_data_connector::ResponseStorageError> {
        let raw = response.raw_response.clone();
        let outcome = self.inner.store_response_if_open(response).await?;
        self.record_if_terminal(
            &raw,
            matches!(outcome, smg_data_connector::ConditionalStore::Stored),
        );
        Ok(outcome)
    }

    async fn update_response_object_if_open(
        &self,
        id: &smg_data_connector::ResponseId,
        raw_response: Value,
    ) -> Result<smg_data_connector::ConditionalStore, smg_data_connector::ResponseStorageError> {
        let status = raw_response["status"].as_str().unwrap_or("");
        if status == "in_progress" {
            if let Some((reached, release)) = &self.in_progress_gate {
                reached.notify_one();
                release.notified().await;
            }
        } else if background::is_terminal(status) {
            if let Some((fired, reached, release)) = &self.first_terminal_gate {
                if !fired.swap(true, Ordering::SeqCst) {
                    reached.notify_one();
                    release.notified().await;
                }
            }
        }
        let raw = raw_response.clone();
        let outcome = self
            .inner
            .update_response_object_if_open(id, raw_response)
            .await?;
        self.record_if_terminal(
            &raw,
            matches!(outcome, smg_data_connector::ConditionalStore::Stored),
        );
        Ok(outcome)
    }
}

async fn wait_for_background_idle(registry: &BackgroundResponses) {
    for _ in 0..400 {
        if registry.in_flight() == 0 {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!(
        "background slot remained in flight: {}",
        registry.in_flight()
    );
}

async fn build_chat_components(
    model: &str,
    worker_registry: Arc<WorkerRegistry>,
    tokenizer_registry: Arc<llm_tokenizer::TokenizerRegistry>,
    tokenizer: Arc<dyn llm_tokenizer::traits::Tokenizer>,
) -> (Arc<RequestPipeline>, Arc<SharedComponents>) {
    use std::time::Duration;

    use crate::routers::{
        common::placement::tests::placing,
        grpc::{
            mode::Mode,
            pipeline::{Endpoint, PipelineDeps},
            regular::symphony::template::Templates,
            utils::ParserResolver,
        },
    };

    tokenizer_registry
        .load("tok", model, "test", || async move { Ok(tokenizer) })
        .await
        .expect("load test tokenizer");

    let deps = PipelineDeps::new(
        Arc::clone(&worker_registry),
        Arc::new(placing("random")),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = Arc::new(
        RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline"),
    );
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry: Arc::clone(&worker_registry),
        parser_resolver: ParserResolver::with_flags(
            worker_registry,
            Some("qwen3".to_string()),
            None,
        ),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    (pipeline, components)
}

async fn spawn_test_mock_worker(
    model: &str,
) -> (
    Arc<WorkerRegistry>,
    smg_worker::registry::WorkerId,
    tokio::task::AbortHandle,
) {
    use std::time::Duration;

    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock worker");
    let port = listener.local_addr().expect("mock worker address").port();
    let mock_cfg = Arc::new(mock_worker::config::Config {
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: mock_worker::config::SchedulerWire::TokenSpeed,
        model_id: model.to_string(),
        tokenizer_path: model.to_string(),
        gen_delay: Duration::ZERO,
        output_tokens: 1,
        realistic: false,
        ..mock_worker::config::Config::default()
    });
    mock_worker::overrides::fresh_for_port(port);
    #[expect(
        clippy::disallowed_methods,
        reason = "bounded test fixture; server task is explicitly aborted"
    )]
    let server = tokio::spawn(mock_worker::grpc::serve_with_listener(mock_cfg, listener));
    let url = format!("http://127.0.0.1:{port}");
    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = Arc::new(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let worker_id = worker_registry
        .register(worker)
        .expect("register test worker");
    (worker_registry, worker_id, server.abort_handle())
}

async fn build_first_turn_refusal_context(
    model: &str,
    storage: Arc<dyn ResponseStorage>,
) -> (ResponsesContext, Vec<McpServerBinding>, TenantRequestMeta) {
    use llm_tokenizer::{MockTokenizer, TokenizerRegistry};
    use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
    use smg_mcp::{McpConfig, McpOrchestrator, Tool};
    use smg_worker::{
        identity::basic::{ConnectionMode, RuntimeType, WorkerType},
        worker::WorkerStatus,
    };

    use crate::{routers::grpc::backend_client::BasicWorkerBuilder, tenant::TenantKey};

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:1")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let worker_id = worker_registry
        .register(worker)
        .expect("register test worker");
    worker_registry.transition_status(&worker_id, WorkerStatus::NotReady);

    let (pipeline, components) = build_chat_components(
        model,
        worker_registry,
        Arc::new(TokenizerRegistry::new()),
        Arc::new(MockTokenizer::new()),
    )
    .await;

    let mcp_orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("mcp orchestrator"),
    );
    mcp_orchestrator.tool_inventory().insert_tool(
        "echo".to_string(),
        "test-mcp".to_string(),
        Tool::new(
            Cow::Borrowed("echo"),
            Cow::Borrowed("test tool"),
            Arc::new(serde_json::Map::new()),
        ),
    );

    let ctx = ResponsesContext::new(
        pipeline,
        components,
        storage,
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        mcp_orchestrator,
        FormatRegistry::new(),
        None,
        Arc::new(BackgroundResponses::new(4)),
    );
    let bindings = vec![McpServerBinding {
        label: "test".to_string(),
        server_key: "test-mcp".to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    }];
    (
        ctx,
        bindings,
        TenantRequestMeta::new(TenantKey::new("test-tenant")),
    )
}

#[tokio::test]
async fn first_turn_background_refusal_records_one_terminal_error_without_server_error_race() {
    const MODEL: &str = "bg-streaming-mcp-first-turn-refusal-model";

    let cases = [
        (
            "resp_bg_503_stored",
            json!("hi"),
            true,
            http::StatusCode::SERVICE_UNAVAILABLE,
            "no_available_workers",
        ),
        (
            "resp_bg_503_unstored",
            json!("hi"),
            false,
            http::StatusCode::SERVICE_UNAVAILABLE,
            "no_available_workers",
        ),
        (
            "resp_bg_400_conv",
            json!([]),
            true,
            http::StatusCode::BAD_REQUEST,
            "convert_request_failed",
        ),
    ];
    for (id, input, store, expected_status, expected_code) in cases {
        let recording = Arc::new(RecordingResponseStorage::new(None));
        let storage: Arc<dyn ResponseStorage> = recording.clone();
        let (ctx, bindings, tenant) =
            build_first_turn_refusal_context(MODEL, storage.clone()).await;

        let request: ResponsesRequest = serde_json::from_value(json!({
            "model": MODEL,
            "input": input,
            "stream": true,
            "store": store,
            "background": true,
            "max_output_tokens": 2,
        }))
        .expect("responses request");
        let original = Arc::new(request.clone());
        let slot = ctx.background.admit(id).expect("background slot");
        background::store_record(
            &storage,
            &background::queued_response(id, &request),
            &request,
            None,
            None,
        )
        .await
        .expect("store queued record");
        let params = ResponsesCallContext {
            headers: None,
            model_id: MODEL.to_string(),
            profile: ResponsesProfile {
                provider: ProviderProfile::for_model(MODEL),
                prompt_effort: None,
                developer_as_user: false,
            },
            response_id: Some(id.to_string()),
            tenant_request_meta: tenant,
        };

        let answer = execute_tool_loop_streaming(
            &ctx,
            loaded_history(request),
            &original,
            params,
            bindings,
            Some(BackgroundStream::new(slot)),
        )
        .await;
        assert_eq!(answer.status(), expected_status, "{id}");

        wait_for_background_idle(&ctx.background).await;
        let expected_write = ("failed".to_string(), Some(expected_code.to_string()));
        assert!(
            !recording.terminal_writes().is_empty()
                && recording
                    .terminal_writes()
                    .iter()
                    .all(|write| write == &expected_write),
            "{id}: drive must close only with the real refusal code, never server_error: {:?}",
            recording.terminal_writes()
        );

        let answer = background::close_before_stream(&storage, None, id, answer).await;
        assert_eq!(answer.status(), expected_status, "{id}");
        assert!(
            recording
                .terminal_writes()
                .iter()
                .all(|write| write == &expected_write),
            "{id}: every terminal write must carry the real refusal code: {:?}",
            recording.terminal_writes()
        );
        assert_eq!(
            recording.committed_terminal_writes(),
            vec![expected_write],
            "{id}: exactly one terminal write must commit"
        );
        let stored = storage
            .get_response(&smg_data_connector::ResponseId::from(id))
            .await
            .unwrap()
            .expect("background record must exist")
            .raw_response;
        assert_eq!(stored["status"], "failed", "{id}: {stored}");
        assert_eq!(stored["error"]["code"], expected_code, "{id}: {stored}");
    }
}

#[tokio::test]
async fn dropped_caller_before_first_turn_refusal_closes_background_record_with_real_error() {
    const MODEL: &str = "bg-streaming-mcp-dropped-caller-refusal-model";
    const ID: &str = "resp_bg_dropped_caller_503";

    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let recording = Arc::new(RecordingResponseStorage::new(Some((
        Arc::clone(&reached),
        Arc::clone(&release),
    ))));
    let storage: Arc<dyn ResponseStorage> = recording.clone();
    let (ctx, bindings, tenant) = build_first_turn_refusal_context(MODEL, storage.clone()).await;

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": "hi",
        "stream": true,
        "store": true,
        "background": true,
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let slot = ctx.background.admit(ID).expect("background slot");
    background::store_record(
        &storage,
        &background::queued_response(ID, &request),
        &request,
        None,
        None,
    )
    .await
    .expect("store queued record");
    let params = ResponsesCallContext {
        headers: None,
        model_id: MODEL.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(MODEL),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: Some(ID.to_string()),
        tenant_request_meta: tenant,
    };

    let mut call = Box::pin(execute_tool_loop_streaming(
        &ctx,
        loaded_history(request),
        &original,
        params,
        bindings,
        Some(BackgroundStream::new(slot)),
    ));
    tokio::select! {
        _ = &mut call => panic!("call must pause on in_progress gate"),
        () = reached.notified() => {}
    }
    drop(call);
    release.notify_one();

    wait_for_background_idle(&ctx.background).await;
    assert_eq!(
        recording.terminal_writes(),
        vec![(
            "failed".to_string(),
            Some("no_available_workers".to_string())
        )],
        "dropped caller must close once with real refusal error"
    );
    let stored = storage
        .get_response(&smg_data_connector::ResponseId::from(ID))
        .await
        .unwrap()
        .expect("background record must exist")
        .raw_response;
    assert_eq!(stored["status"], "failed", "{stored}");
    assert_eq!(stored["error"]["code"], "no_available_workers", "{stored}");
}

async fn spawn_mcp_server(call_result: Value) -> (String, tokio::task::AbortHandle) {
    use axum::{
        extract::State, http::StatusCode, response::IntoResponse, routing::post, Json, Router,
    };

    async fn handle_mcp(State(call_result): State<Value>, Json(request): Json<Value>) -> Response {
        let method = request["method"].as_str().unwrap_or_default();
        if request.get("id").is_none() {
            return StatusCode::ACCEPTED.into_response();
        }
        let tools = ["echo", "refuse"].map(|name| json!({ "name": name, "description": "test tool", "inputSchema": { "type": "object" } }));
        let result = match method {
            "initialize" => json!({
                "protocolVersion": request["params"]["protocolVersion"],
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "test-mcp", "version": "0" },
            }),
            "tools/list" => json!({ "tools": tools }),
            "prompts/list" => json!({ "prompts": [] }),
            "resources/list" => json!({ "resources": [] }),
            "tools/call" if request["params"]["name"] == "refuse" => {
                let error = json!({ "code": -32000, "message": "refused over my private reason" });
                let body = json!({ "jsonrpc": "2.0", "id": request["id"], "error": error });
                return (StatusCode::OK, Json(body)).into_response();
            }
            "tools/call" => call_result,
            _ => json!({}),
        };
        (
            StatusCode::OK,
            Json(json!({
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": result,
            })),
        )
            .into_response()
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub mcp server");
    let port = listener.local_addr().expect("stub mcp address").port();
    let app = Router::new()
        .route("/mcp", post(handle_mcp))
        .with_state(call_result);
    #[expect(
        clippy::disallowed_methods,
        reason = "bounded test fixture; stub MCP server task is explicitly aborted"
    )]
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://127.0.0.1:{port}/mcp"), task.abort_handle())
}

async fn mcp_orchestrator_at(url: String) -> smg_mcp::McpOrchestrator {
    use smg_mcp::{McpConfig, McpOrchestrator, McpServerConfig, McpTransport};

    McpOrchestrator::new(McpConfig {
        servers: vec![McpServerConfig {
            name: "test-mcp".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: true,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        }],
        ..McpConfig::default()
    })
    .await
    .expect("mcp orchestrator")
}

fn test_mcp_binding() -> McpServerBinding {
    McpServerBinding {
        label: "test".to_string(),
        server_key: "test-mcp".to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    }
}

async fn run_two_turn_streaming_mcp_loop_stored(
    model: &str,
    store: bool,
    background_id: Option<&str>,
    break_turn_two: impl FnOnce(
        Arc<WorkerRegistry>,
        smg_worker::registry::WorkerId,
        Arc<llm_tokenizer::TokenizerRegistry>,
    ) -> Box<dyn Fn() + Send + Sync>,
) -> (
    http::StatusCode,
    String,
    Arc<RecordingResponseStorage>,
    Arc<BackgroundResponses>,
) {
    use llm_tokenizer::{MockTokenizer, TokenizerRegistry};

    use crate::tenant::TenantKey;

    let (worker_registry, worker_id, server) = spawn_test_mock_worker(model).await;
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let on_first_decode = break_turn_two(
        Arc::clone(&worker_registry),
        worker_id,
        Arc::clone(&tokenizer_registry),
    );
    let (pipeline, components) = build_chat_components(
        model,
        worker_registry,
        tokenizer_registry,
        Arc::new(TurnOneToolCallTokenizer {
            base: MockTokenizer::new(),
            fired: AtomicBool::new(false),
            on_first_decode,
        }),
    )
    .await;

    let (mcp_url, mcp_server) =
        spawn_mcp_server(json!({"content": [{"type": "text", "text": "echo-ok"}]})).await;
    let mcp_orchestrator = Arc::new(mcp_orchestrator_at(mcp_url).await);

    let recording = Arc::new(RecordingResponseStorage::new(None));
    let storage: Arc<dyn ResponseStorage> = recording.clone();
    let background_registry = Arc::new(BackgroundResponses::new(4));
    let ctx = ResponsesContext::new(
        pipeline,
        components,
        storage.clone(),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        mcp_orchestrator,
        FormatRegistry::new(),
        None,
        Arc::clone(&background_registry),
    );
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": model,
        "input": "hi",
        "stream": true,
        "store": store,
        "background": background_id.is_some(),
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let background_stream = match background_id {
        Some(id) => {
            let slot = background_registry.admit(id).expect("background slot");
            background::store_record(
                &storage,
                &background::queued_response(id, &request),
                &request,
                None,
                None,
            )
            .await
            .expect("store queued record");
            Some(BackgroundStream::new(slot))
        }
        None => None,
    };
    let params = ResponsesCallContext {
        headers: None,
        model_id: model.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(model),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: background_id.map(str::to_string),
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("test-tenant")),
    };
    let response = execute_tool_loop_streaming(
        &ctx,
        loaded_history(request),
        &original,
        params,
        vec![test_mcp_binding()],
        background_stream,
    )
    .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read stream body");
    if background_id.is_some() {
        wait_for_background_idle(&background_registry).await;
    }
    server.abort();
    mcp_server.abort();
    (
        status,
        String::from_utf8_lossy(&bytes).into_owned(),
        recording,
        background_registry,
    )
}

#[tokio::test]
async fn a_streamed_tool_loop_logs_under_its_requests_span() {
    use std::sync::Mutex;

    use tracing::{info_span, Span};

    use crate::observability::logging::test_support::every_line;

    let _logs = every_line();
    let request = info_span!("http_request");
    let seen = Arc::new(Mutex::new(None));
    let decoding = Arc::clone(&seen);
    run_two_turn_streaming_mcp_loop_stored("tool-loop-span-model", false, None, |_, _, _| {
        Box::new(move || *decoding.lock().unwrap() = Span::current().id())
    })
    .instrument(request.clone())
    .await;

    assert!(request.id().is_some());
    assert_eq!(*seen.lock().unwrap(), request.id());
}

#[test]
fn later_turn_refusal_persists_failed_record_and_emits_terminal_and_metric() {
    use smg_worker::worker::WorkerStatus;

    fn failure_metric_sum(rendered: &str) -> f64 {
        rendered
            .lines()
            .filter(|line| {
                line.starts_with("smg_responses_stream_failures_total{")
                    && line.contains("reason=\"other\"")
            })
            .filter_map(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
            .sum()
    }

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let cases: [(&str, bool, Option<&str>, &str, bool); 4] = [
                (
                    "later-turn-removed-model",
                    true,
                    None,
                    "model_not_found",
                    false,
                ),
                (
                    "later-turn-fg-stored-model",
                    true,
                    None,
                    "no_available_workers",
                    true,
                ),
                (
                    "later-turn-bg-stored-model",
                    true,
                    Some("resp_later_bg_stored"),
                    "no_available_workers",
                    true,
                ),
                (
                    "later-turn-bg-unstored-model",
                    false,
                    Some("resp_later_bg_unstored"),
                    "tokenizer_not_found",
                    false,
                ),
            ];
            let mut expected_metric = 0.0;
            for (model, store, background_id, expected_code, drop_worker) in cases {
                let (status, body, recording, _registry) = run_two_turn_streaming_mcp_loop_stored(
                    model,
                    store,
                    background_id,
                    |registry, worker_id, tokenizers| {
                        if expected_code == "model_not_found" {
                            Box::new(move || {
                                assert!(registry.remove(&worker_id).is_some());
                            })
                        } else if drop_worker {
                            Box::new(move || {
                                registry.transition_status(&worker_id, WorkerStatus::NotReady);
                            })
                        } else {
                            Box::new(move || {
                                tokenizers.clear();
                            })
                        }
                    },
                )
                .await;

                assert_eq!(status, http::StatusCode::OK, "{model}: {body}");
                assert!(!body.contains("tool_loop_error"), "{model}: {body}");
                let events: Vec<Value> = body
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .map(|data| serde_json::from_str::<Value>(data).expect("valid SSE JSON"))
                    .collect();
                let created_id = events[0]["response"]["id"]
                    .as_str()
                    .expect("response.created announces id");
                let terminal = events.last().expect("terminal SSE event");
                assert_eq!(terminal["type"], "response.failed", "{model}: {terminal}");
                assert_eq!(terminal["response"]["id"], created_id, "{model}");
                assert_eq!(terminal["response"]["status"], "failed", "{model}");
                assert_eq!(
                    terminal["response"]["error"]["code"], expected_code,
                    "{model}: {terminal}"
                );
                let stored = recording
                    .inner
                    .get_response(&smg_data_connector::ResponseId::from(created_id))
                    .await
                    .unwrap()
                    .expect("failed response record must be persisted")
                    .raw_response;
                assert_eq!(stored["status"], "failed", "{model}: {stored}");
                assert_eq!(stored["store"], store, "{model}: {stored}");
                assert_eq!(stored["error"]["code"], expected_code, "{model}: {stored}");
                let emitted_call = events
                    .iter()
                    .find(|e| {
                        e["type"] == "response.output_item.done" && e["item"]["type"] == "mcp_call"
                    })
                    .map(|e| &e["item"])
                    .expect("emitted mcp_call output_item.done");
                let terminal_call = terminal["response"]["output"]
                    .as_array()
                    .expect("terminal output array")
                    .iter()
                    .find(|item| item["type"] == "mcp_call")
                    .expect("terminal mcp_call item");
                let stored_output = stored["output"].as_array().expect("output array");
                assert!(
                    stored_output
                        .iter()
                        .any(|item| item["type"] == "mcp_list_tools"),
                    "{model}: mcp_list_tools must be retained in stored output: {stored}"
                );
                let stored_call = stored_output
                    .iter()
                    .find(|item| item["type"] == "mcp_call")
                    .expect("stored mcp_call item");
                let call_id = emitted_call["id"].as_str().expect("mcp_call id");
                assert!(!call_id.is_empty(), "{model}: {emitted_call}");
                for item in [emitted_call, terminal_call, stored_call] {
                    assert_eq!(item["id"], call_id, "{model}: {item}");
                    assert_eq!(item["name"], "echo", "{model}: {item}");
                    assert_eq!(item["status"], "completed", "{model}: {item}");
                    assert!(item["error"].is_null(), "{model}: {item}");
                    assert_eq!(item["output"], "echo-ok", "{model}: {item}");
                }
                if background_id.is_some() {
                    assert_eq!(
                        recording.terminal_writes(),
                        vec![("failed".to_string(), Some(expected_code.to_string()))],
                        "{model}: background record must receive one terminal write"
                    );
                }
                expected_metric += 1.0;
                let rendered = handle.render();
                let errors: Vec<_> = rendered
                    .lines()
                    .filter(|line| {
                        line.starts_with("smg_router_request_errors_total{")
                            && line.contains(&format!("model=\"{model}\""))
                    })
                    .collect();
                assert_eq!(errors.len(), 1, "{model}: {rendered}");
                assert!(
                    errors[0].contains(r#"endpoint="responses""#) && errors[0].ends_with(" 1"),
                    "{model}: {rendered}"
                );
                assert_eq!(
                    failure_metric_sum(&rendered),
                    expected_metric,
                    "{model}: stream failure metric must increment"
                );
            }
        });
    });
}

#[tokio::test]
async fn caller_dropped_after_startup_rejection_is_queued_still_closes_background_record() {
    const MODEL: &str = "bg-streaming-mcp-drop-after-send-model";
    const ID: &str = "resp_bg_drop_after_send";

    let recording = Arc::new(RecordingResponseStorage::new(None));
    let storage: Arc<dyn ResponseStorage> = recording.clone();
    let (ctx, bindings, tenant) = build_first_turn_refusal_context(MODEL, storage.clone()).await;

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": "hi",
        "stream": true,
        "store": true,
        "background": true,
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let slot = ctx.background.admit(ID).expect("background slot");
    background::store_record(
        &storage,
        &background::queued_response(ID, &request),
        &request,
        None,
        None,
    )
    .await
    .expect("store queued record");
    let params = ResponsesCallContext {
        headers: None,
        model_id: MODEL.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(MODEL),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: Some(ID.to_string()),
        tenant_request_meta: tenant,
    };

    let answer = execute_tool_loop_streaming(
        &ctx,
        loaded_history(request),
        &original,
        params,
        bindings,
        Some(BackgroundStream::new(slot)),
    )
    .await;
    assert_eq!(answer.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    drop(answer);

    wait_for_background_idle(&ctx.background).await;
    let stored = storage
        .get_response(&smg_data_connector::ResponseId::from(ID))
        .await
        .unwrap()
        .expect("background record must exist")
        .raw_response;
    assert_eq!(stored["status"], "failed", "{stored}");
    assert_eq!(stored["error"]["code"], "no_available_workers", "{stored}");
}

#[tokio::test]
async fn many_mcp_bindings_do_not_deadlock_stream_startup() {
    use std::time::Duration;

    use llm_tokenizer::{MockTokenizer, TokenizerRegistry};
    use smg_mcp::{McpConfig, McpOrchestrator};

    use crate::tenant::TenantKey;

    const MODEL: &str = "streaming-mcp-many-bindings-model";
    let (worker_registry, _worker_id, server) = spawn_test_mock_worker(MODEL).await;
    let (pipeline, components) = build_chat_components(
        MODEL,
        worker_registry,
        Arc::new(TokenizerRegistry::new()),
        Arc::new(MockTokenizer::new()),
    )
    .await;
    let mcp_orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("mcp orchestrator"),
    );
    let ctx = ResponsesContext::new(
        pipeline,
        components,
        Arc::new(smg_data_connector::MemoryResponseStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        mcp_orchestrator,
        FormatRegistry::new(),
        None,
        Arc::new(BackgroundResponses::new(0)),
    );
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": "hi",
        "stream": true,
        "store": false,
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let params = ResponsesCallContext {
        headers: None,
        model_id: MODEL.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(MODEL),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: None,
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("test-tenant")),
    };
    let bindings: Vec<McpServerBinding> = (0..10)
        .map(|i| McpServerBinding {
            label: format!("srv_{i}"),
            server_key: format!("srv_{i}"),
            allowed_tools: None,
            list_error: None,
            pool_key: None,
        })
        .collect();

    let response = tokio::time::timeout(
        Duration::from_secs(5),
        execute_tool_loop_streaming(
            &ctx,
            loaded_history(request),
            &original,
            params,
            bindings,
            None,
        ),
    )
    .await
    .expect("stream startup deadlocked with 10 MCP bindings");
    assert_eq!(response.status(), http::StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read stream body");
    server.abort();
    let body = String::from_utf8_lossy(&bytes);
    let events: Vec<Value> = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str::<Value>(data).expect("valid SSE JSON"))
        .collect();
    let list_done = events
        .iter()
        .filter(|e| {
            e["type"] == "response.output_item.done" && e["item"]["type"] == "mcp_list_tools"
        })
        .count();
    assert_eq!(list_done, 10, "{body}");
    assert_eq!(events.last().unwrap()["type"], "response.completed");
}

#[tokio::test]
async fn competing_first_turn_background_terminal_writes_commit_once_with_real_error() {
    const MODEL: &str = "bg-streaming-mcp-competing-writes-model";
    const ID: &str = "resp_bg_competing_503";

    let reached = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let recording = Arc::new(RecordingResponseStorage::with_first_terminal_gate(
        Arc::clone(&reached),
        Arc::clone(&release),
    ));
    let storage: Arc<dyn ResponseStorage> = recording.clone();
    let (ctx, bindings, tenant) = build_first_turn_refusal_context(MODEL, storage.clone()).await;

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": "hi",
        "stream": true,
        "store": true,
        "background": true,
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let slot = ctx.background.admit(ID).expect("background slot");
    background::store_record(
        &storage,
        &background::queued_response(ID, &request),
        &request,
        None,
        None,
    )
    .await
    .expect("store queued record");
    let params = ResponsesCallContext {
        headers: None,
        model_id: MODEL.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(MODEL),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: Some(ID.to_string()),
        tenant_request_meta: tenant,
    };

    let answer = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        execute_tool_loop_streaming(
            &ctx,
            loaded_history(request),
            &original,
            params,
            bindings,
            Some(BackgroundStream::new(slot)),
        ),
    )
    .await
    .expect("first-turn startup refusal timed out");
    assert_eq!(answer.status(), http::StatusCode::SERVICE_UNAVAILABLE);

    tokio::time::timeout(std::time::Duration::from_secs(5), reached.notified())
        .await
        .expect("detached runner never reached its terminal write gate");
    let answer = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        background::close_before_stream(&storage, None, ID, answer),
    )
    .await
    .expect("close_before_stream timed out while runner was gated");
    assert_eq!(answer.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    release.notify_one();

    wait_for_background_idle(&ctx.background).await;
    let expected = (
        "failed".to_string(),
        Some("no_available_workers".to_string()),
    );
    assert_eq!(
        recording.terminal_writes(),
        vec![expected.clone(), expected.clone()],
        "both competing writers must carry the real refusal error"
    );
    assert_eq!(
        recording.committed_terminal_writes(),
        vec![expected],
        "conditional storage must commit exactly one competing write"
    );
    let stored = storage
        .get_response(&smg_data_connector::ResponseId::from(ID))
        .await
        .unwrap()
        .expect("background record must exist")
        .raw_response;
    assert_eq!(stored["status"], "failed", "{stored}");
    assert_eq!(stored["error"]["code"], "no_available_workers", "{stored}");
}

#[tokio::test]
async fn foreground_oversized_startup_refusal_preserves_full_error_body() {
    const MODEL: &str = "deepseek-v4-pro";

    let storage: Arc<dyn ResponseStorage> =
        Arc::new(smg_data_connector::MemoryResponseStorage::new());
    let (ctx, bindings, tenant) = build_first_turn_refusal_context(MODEL, storage).await;
    let oversized_call_id = "c".repeat((1 << 20) + 1024);
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {"type": "function_call_output", "call_id": oversized_call_id, "output": "ok"}
        ],
        "stream": true,
        "store": false,
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let params = ResponsesCallContext {
        headers: None,
        model_id: MODEL.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(MODEL),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: None,
        tenant_request_meta: tenant,
    };

    let response = execute_tool_loop_streaming(
        &ctx,
        loaded_history(request),
        &original,
        params,
        bindings,
        None,
    )
    .await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read oversized foreground error body");
    assert!(
        bytes.len() > (1 << 20),
        "foreground startup refusal body must not be truncated or dropped; got {} bytes",
        bytes.len()
    );
    let parsed: Value = serde_json::from_slice(&bytes).expect("valid JSON error body");
    assert_eq!(parsed["error"]["code"], "convert_request_failed");
    assert!(parsed["error"]["message"]
        .as_str()
        .is_some_and(|msg| msg.contains(&oversized_call_id)));
}

struct CountingEncodeTokenizer {
    base: llm_tokenizer::MockTokenizer,
    encode_calls: Arc<AtomicUsize>,
}

impl llm_tokenizer::traits::Encoder for CountingEncodeTokenizer {
    fn encode(
        &self,
        text: &str,
        add_special: bool,
    ) -> anyhow::Result<llm_tokenizer::traits::Encoding> {
        self.encode_calls.fetch_add(1, Ordering::SeqCst);
        self.base.encode(text, add_special)
    }

    fn encode_batch(
        &self,
        texts: &[&str],
        add_special: bool,
    ) -> anyhow::Result<Vec<llm_tokenizer::traits::Encoding>> {
        self.encode_calls.fetch_add(1, Ordering::SeqCst);
        self.base.encode_batch(texts, add_special)
    }
}

impl llm_tokenizer::traits::Decoder for CountingEncodeTokenizer {
    fn decode(&self, ids: &[u32], skip_special: bool) -> anyhow::Result<String> {
        self.base.decode(ids, skip_special)
    }
}

impl llm_tokenizer::traits::Tokenizer for CountingEncodeTokenizer {
    fn vocab_size(&self) -> usize {
        self.base.vocab_size()
    }

    fn get_special_tokens(&self) -> &llm_tokenizer::traits::SpecialTokens {
        self.base.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.base.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.base.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn apply_chat_template(
        &self,
        messages: &[Value],
        params: llm_tokenizer::chat_template::ChatTemplateParams,
    ) -> anyhow::Result<String> {
        self.base.apply_chat_template(messages, params)
    }
}

#[tokio::test]
async fn dropped_foreground_caller_before_spawn_skips_first_turn_dispatch() {
    use std::{future::Future, time::Duration};

    use llm_tokenizer::{MockTokenizer, TokenizerRegistry};
    use smg_mcp::{McpConfig, McpOrchestrator};

    use crate::tenant::TenantKey;

    const MODEL: &str = "fg-streaming-mcp-dropped-before-spawn-model";
    let encode_calls = Arc::new(AtomicUsize::new(0));
    let (worker_registry, _worker_id, server) = spawn_test_mock_worker(MODEL).await;
    let (pipeline, components) = build_chat_components(
        MODEL,
        worker_registry,
        Arc::new(TokenizerRegistry::new()),
        Arc::new(CountingEncodeTokenizer {
            base: MockTokenizer::new(),
            encode_calls: Arc::clone(&encode_calls),
        }),
    )
    .await;
    let mcp_orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("mcp orchestrator"),
    );
    let ctx = ResponsesContext::new(
        pipeline,
        components,
        Arc::new(smg_data_connector::MemoryResponseStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationStorage::new()),
        Arc::new(smg_data_connector::MemoryConversationItemStorage::new()),
        mcp_orchestrator,
        FormatRegistry::new(),
        None,
        Arc::new(BackgroundResponses::new(0)),
    );
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": MODEL,
        "input": "hi",
        "stream": true,
        "store": false,
        "max_output_tokens": 2,
    }))
    .expect("responses request");
    let original = Arc::new(request.clone());
    let params = ResponsesCallContext {
        headers: None,
        model_id: MODEL.to_string(),
        profile: ResponsesProfile {
            provider: ProviderProfile::for_model(MODEL),
            prompt_effort: None,
            developer_as_user: false,
        },
        response_id: None,
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("test-tenant")),
    };
    let bindings = vec![McpServerBinding {
        label: "test".to_string(),
        server_key: "test-mcp".to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    }];

    let waker = futures::task::noop_waker_ref();
    let mut poll_cx = std::task::Context::from_waker(waker);
    let mut call = Box::pin(execute_tool_loop_streaming(
        &ctx,
        loaded_history(request),
        &original,
        params,
        bindings,
        None,
    ));
    assert!(call.as_mut().poll(&mut poll_cx).is_pending());
    drop(call);

    assert_eq!(
        Arc::strong_count(&original),
        2,
        "spawned tool_loop task must hold its clone of original until exit"
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        while Arc::strong_count(&original) > 1 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("detached foreground tool_loop task did not exit after caller disconnect");
    server.abort();
    assert_eq!(
        encode_calls.load(Ordering::SeqCst),
        0,
        "dropped foreground caller must not dispatch turn one"
    );
}

#[tokio::test]
async fn a_failed_mcp_call_is_logged_without_the_tools_text() {
    use crate::observability::logging::test_support::every_line;

    let logs = every_line();
    let (mcp_url, mcp_server) = spawn_mcp_server(json!({
        "content": [{"type": "text", "text": "no record of my private argument"}],
        "isError": true,
    }))
    .await;
    let orchestrator = mcp_orchestrator_at(mcp_url).await;
    let session = McpToolSession::new(&orchestrator, vec![test_mcp_binding()], "test");
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi"})).expect("a request");
    let site = CallSite {
        session: &session,
        format_registry: &FormatRegistry::new(),
        request: &request,
    };
    let mut emitter = ResponseStreamEventEmitter::new("resp_1".to_string(), "m".to_string(), 0);
    let (tx, mut rx) = mpsc::channel(64);

    for name in ["echo", "absent", "refuse"] {
        stream_mcp_call(
            &site,
            &mut ToolLoopState::default(),
            &mut emitter,
            &tx,
            ExtractedToolCall {
                call_id: format!("call_{name}"),
                name: name.to_string(),
                arguments: "{}".to_string(),
            },
        )
        .await
        .expect("the call's events are sent");
    }
    drop(tx);
    mcp_server.abort();

    let events = drained_events(&mut rx).await;
    let failed = events
        .iter()
        .find(|event| event["type"] == "response.mcp_call.failed")
        .expect("the failed call's event");
    assert!(failed.to_string().contains("my private argument"));
    for (tool, kind) in [
        ("echo", "error_kind=\"tool_error\""),
        ("absent", "error_kind=\"tool_not_found\""),
        ("refuse", "error_kind=\"call_failed\""),
    ] {
        let parts = [" WARN ", "resp_1", tool, "error_bytes=", kind];
        logs.assert(|lines| {
            lines
                .iter()
                .any(|line| parts.iter().all(|part| line.contains(part)))
                .then_some(())
                .ok_or_else(|| format!("no line holds {parts:?}: {lines:?}"))
        });
    }
    logs.assert_only_debug_quotes("my private argument");
    logs.assert_only_debug_quotes("my private reason");
}
