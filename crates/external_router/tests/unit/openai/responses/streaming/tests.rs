use std::time::Duration;

use openai_protocol::responses::ResponseInput;
use smg_data_connector::ResponseStorage;

use super::*;

#[tokio::test]
async fn the_terminal_event_writes_completed_on_the_wire_and_leaves_the_value_its_own_status() {
    for (own_status, expected_after) in [
        (Some("incomplete"), Some(json!("incomplete"))),
        (None, None),
    ] {
        let mut final_response = json!({"id": "resp_1", "object": "response", "output": []});
        if let Some(status) = own_status {
            final_response["status"] = json!(status);
        }
        let (tx, mut rx) = sse_channel();
        let mut enc = SseEncoder::new();
        let mut sequence_number = 3;
        assert!(
            send_final_response_event(&mut final_response, &tx, &mut enc, &mut sequence_number)
                .await
        );
        drop(tx);
        let frame = rx.recv().await.expect("the terminal").expect("a frame");
        let frame = String::from_utf8(frame.to_vec()).expect("utf-8");
        let data = frame
            .strip_prefix("event: response.completed\ndata: ")
            .expect("the completed event");
        let event: Value = serde_json::from_str(data.trim_end()).expect("json");
        assert_eq!(
            event["response"]["status"],
            json!("completed"),
            "{own_status:?}"
        );
        assert_eq!(sequence_number, 4, "{own_status:?}");
        assert_eq!(
            final_response.get("status").cloned(),
            expected_after,
            "the value keeps its own status once the event is out"
        );
    }
}

#[tokio::test]
async fn the_tool_call_limit_terminal_is_the_completed_terminal_with_the_non_streamed_note() {
    let request = ResponsesRequest {
        model: "m".to_string(),
        input: ResponseInput::Text("hi".to_string()),
        ..Default::default()
    };
    let ctx = StreamingEventContext {
        original_request: &request,
        previous_response_id: None,
        session: None,
        mcp_format_registry: None,
    };
    let mut state = ToolLoopState::new(Vec::new());
    let created = "{\"type\":\"response.created\",\"sequence_number\":0,\
             \"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\
             \"model\":\"m\",\"status\":\"in_progress\",\"output\":[]}}";

    let mut frames = Vec::new();
    for end in [ToolLoopEnd::Answered, ToolLoopEnd::ToolCallLimit] {
        let (tx, mut rx) = sse_channel();
        let mut enc = SseEncoder::new();
        let mut sequence_number = 7;
        let mut handler = StreamingToolHandler::with_starting_index(0);
        let _ = handler.process_event(Some("response.created"), created);
        let preserved_id = handler.original_response_id().map(str::to_string);
        let mut final_response = handler
            .into_final_response(true)
            .expect("the final response");
        shape_final_response(
            &mut final_response,
            preserved_id.as_deref(),
            &mut state,
            &ctx,
            end,
        );
        assert!(
            send_final_response_event(&mut final_response, &tx, &mut enc, &mut sequence_number,)
                .await
        );
        drop(tx);
        assert_eq!(sequence_number, 8, "{end:?}");
        let frame = rx.recv().await.expect("the terminal").expect("a frame");
        assert!(rx.recv().await.is_none(), "one frame, {end:?}");
        frames.push(String::from_utf8(frame.to_vec()).expect("utf-8"));
    }

    let data = |frame: &str| -> Value {
        let data = frame
            .strip_prefix("event: response.completed\ndata: ")
            .expect("the completed event");
        serde_json::from_str(data.trim_end()).expect("json")
    };
    let answered = data(&frames[0]);
    let mut limited = data(&frames[1]);
    assert_eq!(limited["type"], "response.completed");
    assert_eq!(limited["sequence_number"], 7);
    assert_eq!(limited["response"]["status"], "completed");
    assert_eq!(
        limited["response"]["incomplete_details"],
        json!({ "reason": "max_tool_calls" })
    );
    assert!(answered["response"].get("incomplete_details").is_none());
    limited["response"]
        .as_object_mut()
        .expect("an object")
        .remove("incomplete_details");
    assert_eq!(answered, limited, "the note is the only difference");
}

#[tokio::test]
async fn the_error_event_is_the_shared_frame_at_the_streams_sequence_number() {
    let (tx, mut rx) = sse_channel();
    let mut enc = SseEncoder::new();
    let mut sequence_number = 4;
    send_error_event(
        &tx,
        &mut enc,
        &mut sequence_number,
        STREAM_ERROR,
        "Stream error: connection reset",
    )
    .await;
    drop(tx);
    assert_eq!(sequence_number, 5);
    let frame = rx.recv().await.expect("the error frame").expect("a frame");
    assert_eq!(
        frame,
        SseEncoder::new().encode_responses_error(
            "stream_error",
            "Stream error: connection reset",
            4
        )
    );
    assert!(rx.recv().await.is_none(), "nothing follows the error event");
}

#[test]
fn an_upstream_status_keeps_the_bodys_code_and_message_when_it_has_them() {
    let cases = [
        (
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"error":{"code":"overloaded","type":"server_error","message":"busy"}}"#,
            "overloaded",
            "busy",
        ),
        (
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#,
            "rate_limit_error",
            "slow down",
        ),
        (
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"bad input"}}"#,
            "invalid_request_error",
            "bad input",
        ),
        (
            StatusCode::BAD_GATEWAY,
            "bad gateway",
            "server_error",
            "Upstream error 502 Bad Gateway: bad gateway",
        ),
    ];
    for (status, body, code, message) in cases {
        assert_eq!(
            upstream_status_error(status, body),
            (code.to_string(), message.to_string()),
            "{status} {body}"
        );
    }
}

#[tokio::test]
async fn the_routed_worker_header_names_the_worker_masked() {
    use std::sync::Arc;

    use axum::{
        http::{header::CONTENT_TYPE, StatusCode},
        routing::any,
        Router,
    };
    use openai_protocol::responses::ResponsesRequest;
    use serde_json::json;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };

    use crate::{
        openai::context::StorageHandles,
        test_support::{http_client, StubWorker},
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener");
    let port = listener.local_addr().expect("an address").port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream answering one event stream; aborted at the test's end"
    )]
    let upstream = tokio::spawn(async move {
        let app = Router::new().fallback(any(|| async {
            (
                [(CONTENT_TYPE, "text/event-stream")],
                "event: response.completed\ndata: {}\n\n",
            )
        }));
        axum::serve(listener, app).await.expect("the stub serves");
    });
    let worker_url = format!("http://user:secret@127.0.0.1:{port}");
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("a request");
    let req = StreamingRequest {
        url: format!("{worker_url}/v1/responses"),
        payload: json!({}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::new(MemoryResponseStorage::new()),
            conversation: Arc::new(MemoryConversationStorage::new()),
            conversation_item: Arc::new(MemoryConversationItemStorage::new()),
            request_context: None,
            tenant: None,
        },
    };

    let response = handle_simple_streaming_passthrough(
        &http_client(),
        &StubWorker::at(&worker_url),
        None,
        req,
    )
    .await;
    upstream.abort();

    assert_eq!(response.status(), StatusCode::OK);
    let header = response
        .headers()
        .get("x-smg-routed-worker-id")
        .and_then(|value| value.to_str().ok())
        .expect("the routed-worker header");
    assert!(!header.contains("secret"), "{header}");
    assert_eq!(header, format!("http://***@127.0.0.1:{port}"));
}

#[tokio::test]
async fn a_failed_streamed_forward_answers_without_the_workers_address() {
    use axum::http::StatusCode;

    use crate::test_support::{text_of, RefusedAddress};

    let refused = RefusedAddress::reserve();

    let response = streamed_answer_from(&format!("http://{}", refused.addr())).await;

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = text_of(response).await;
    assert!(!body.contains(&refused.addr().to_string()), "{body}");
}

#[tokio::test]
async fn an_unread_refusal_is_answered_without_the_workers_address() {
    use axum::http::StatusCode;

    use crate::test_support::{answering, text_of};

    let addr = answering(500, "short", true).await;

    let response = streamed_answer_from(&format!("http://{addr}")).await;

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = text_of(response).await;
    assert_eq!(
        body,
        "Failed to read upstream error body: error decoding response body"
    );
}

async fn streamed_answer_from(worker_url: &str) -> Response {
    use std::sync::Arc;

    use openai_protocol::responses::ResponsesRequest;
    use serde_json::json;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };

    use crate::{
        openai::context::StorageHandles,
        test_support::{http_client, StubWorker},
    };

    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("a request");
    let req = StreamingRequest {
        url: format!("{worker_url}/v1/responses"),
        payload: json!({}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::new(MemoryResponseStorage::new()),
            conversation: Arc::new(MemoryConversationStorage::new()),
            conversation_item: Arc::new(MemoryConversationItemStorage::new()),
            request_context: None,
            tenant: None,
        },
    };

    handle_simple_streaming_passthrough(&http_client(), &StubWorker::at(worker_url), None, req)
        .await
}

#[tokio::test]
async fn the_streamed_answer_keeps_every_value_of_a_repeated_upstream_header() {
    use std::sync::Arc;

    use axum::{
        http::{
            header::{CONTENT_TYPE, SET_COOKIE},
            StatusCode,
        },
        response::AppendHeaders,
        routing::any,
        Router,
    };
    use openai_protocol::responses::ResponsesRequest;
    use serde_json::json;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };

    use crate::{
        openai::context::StorageHandles,
        test_support::{http_client, StubWorker},
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener");
    let port = listener.local_addr().expect("an address").port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream answering one event stream; aborted at the test's end"
    )]
    let upstream = tokio::spawn(async move {
        // `AppendHeaders`: the plain header array would insert and keep one cookie.
        let app = Router::new().fallback(any(|| async {
            (
                AppendHeaders([
                    (CONTENT_TYPE, "text/event-stream"),
                    (SET_COOKIE, "a=1"),
                    (SET_COOKIE, "b=2"),
                ]),
                "event: response.completed\ndata: {}\n\n",
            )
        }));
        axum::serve(listener, app).await.expect("the stub serves");
    });
    let worker_url = format!("http://127.0.0.1:{port}");
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("a request");
    let req = StreamingRequest {
        url: format!("{worker_url}/v1/responses"),
        payload: json!({}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::new(MemoryResponseStorage::new()),
            conversation: Arc::new(MemoryConversationStorage::new()),
            conversation_item: Arc::new(MemoryConversationItemStorage::new()),
            request_context: None,
            tenant: None,
        },
    };

    let response = handle_simple_streaming_passthrough(
        &http_client(),
        &StubWorker::at(&worker_url),
        None,
        req,
    )
    .await;
    upstream.abort();

    assert_eq!(response.status(), StatusCode::OK);
    let cookies: Vec<_> = response
        .headers()
        .get_all(SET_COOKIE)
        .iter()
        .map(|value| value.to_str().expect("an ascii cookie"))
        .collect();
    assert_eq!(cookies, ["a=1", "b=2"]);
}

fn chunks(blocks: &[&str]) -> impl Stream<Item = reqwest::Result<Bytes>> + Unpin {
    let frames: Vec<reqwest::Result<Bytes>> = blocks
        .iter()
        .map(|block| Ok(Bytes::from(format!("{block}\n\n"))))
        .collect();
    futures_util::stream::iter(frames)
}

const CREATED: &str = "event: response.created\ndata: {\"type\":\"response.created\",\
                           \"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\
                           \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\
                           \"in_progress\",\"output\":[]}}";
const IN_PROGRESS: &str = "event: response.in_progress\ndata: {\"type\":\
                               \"response.in_progress\",\"sequence_number\":1,\"response\":{\"id\":\
                               \"resp_1\",\"object\":\"response\",\"created_at\":1,\"model\":\"m\",\
                               \"status\":\"in_progress\",\"output\":[]}}";
const DELTA: &str = "event: response.output_text.delta\ndata: {\"type\":\
                         \"response.output_text.delta\",\"sequence_number\":2,\"item_id\":\"msg_1\",\
                         \"output_index\":0,\"content_index\":0,\"delta\":\"hi\"}";
const COMPLETED: &str = "event: response.completed\ndata: {\"type\":\"response.completed\",\
                             \"sequence_number\":3,\"response\":{\"id\":\"resp_1\",\"object\":\
                             \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\
                             \"completed\",\"output\":[]}}";
const CALL_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                              \"response.output_item.added\",\"sequence_number\":1,\"output_index\":0,\
                              \"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\
                              \"call_1\",\"name\":\"lookup\",\"arguments\":\"\"}}";
const CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                             \"response.function_call_arguments.done\",\"sequence_number\":2,\
                             \"item_id\":\"fc_1\",\"output_index\":0,\"arguments\":\"{}\"}";

async fn relayed(
    blocks: &[&str],
    flags: &mut RelayFlags,
    handler: &mut StreamingToolHandler,
    connected: bool,
) -> (RelayEnd, Vec<String>, u64, usize) {
    let request = ResponsesRequest {
        model: "m".to_string(),
        input: ResponseInput::Text("hi".to_string()),
        ..Default::default()
    };
    let ctx = StreamingEventContext {
        original_request: &request,
        previous_response_id: None,
        session: None,
        mcp_format_registry: None,
    };
    let (tx, rx) = sse_channel();
    let rx = connected.then_some(rx);
    let mut encoder = SseEncoder::new();
    let mut sequence_number = 0;
    let mut upstream = TurnStream::new(chunks(blocks));
    let relay = async {
        let end = relay_upstream_stream(
            &mut upstream,
            &mut ChunkProcessor::new(),
            handler,
            flags,
            &[],
            &tx,
            &mut encoder,
            &ctx,
            &mut sequence_number,
        )
        .await;
        drop(tx);
        end
    };
    let read = async {
        let mut frames = Vec::new();
        if let Some(mut rx) = rx {
            while let Some(frame) = rx.recv().await {
                let frame = frame.expect("a frame");
                frames.push(String::from_utf8(frame.to_vec()).expect("utf-8"));
            }
        }
        frames
    };
    let (end, frames) = tokio::join!(relay, read);
    let unread = upstream.count().await;
    (end, frames, sequence_number, unread)
}

#[tokio::test]
async fn the_first_stream_is_forwarded_and_ends_answered() {
    let mut flags = RelayFlags {
        first_iteration: true,
        mcp_list_tools_sent: false,
    };
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let (end, frames, sequence_number, unread) = relayed(
        &[CREATED, IN_PROGRESS, DELTA, COMPLETED],
        &mut flags,
        &mut handler,
        true,
    )
    .await;
    assert_eq!(end, RelayEnd::Answered);
    assert_eq!(unread, 0, "the stream is read to its end");
    let events: Vec<&str> = frames
        .iter()
        .map(|frame| frame.split('\n').next().expect("an event line"))
        .collect();
    assert_eq!(
        events,
        [
            "event: response.created",
            "event: response.in_progress",
            "event: response.output_text.delta"
        ]
    );
    assert_eq!(sequence_number, 3);
    assert_eq!(handler.original_response_id(), Some("resp_1"));
    assert!(flags.mcp_list_tools_sent);
}

#[tokio::test]
async fn a_resumed_stream_skips_created_and_in_progress() {
    let mut flags = RelayFlags {
        first_iteration: false,
        mcp_list_tools_sent: true,
    };
    let mut handler = StreamingToolHandler::with_starting_index(1);
    let (end, frames, sequence_number, unread) = relayed(
        &[CREATED, IN_PROGRESS, DELTA, COMPLETED],
        &mut flags,
        &mut handler,
        true,
    )
    .await;
    assert_eq!(end, RelayEnd::Answered);
    assert_eq!(unread, 0, "the stream is read to its end");
    assert_eq!(frames.len(), 1, "{frames:?}");
    assert!(frames[0].starts_with("event: response.output_text.delta"));
    assert_eq!(sequence_number, 1);
}

#[tokio::test]
async fn a_completed_tool_call_ends_the_relay_with_the_call_pending() {
    let mut flags = RelayFlags {
        first_iteration: true,
        mcp_list_tools_sent: false,
    };
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let (end, _frames, _, unread) = relayed(
        &[CREATED, CALL_ADDED, CALL_DONE, COMPLETED],
        &mut flags,
        &mut handler,
        true,
    )
    .await;
    assert_eq!(end, RelayEnd::ToolCalls);
    assert_eq!(unread, 1, "the completed after the trigger is not read");
    assert_eq!(handler.take_pending_calls().len(), 1);
}

const CALL_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                              \"response.output_item.done\",\"sequence_number\":3,\
                              \"output_index\":0,\"item\":{\"type\":\"function_call\",\"id\":\
                              \"fc_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\
                              \"arguments\":\"{}\",\"status\":\"completed\"}}";
const SECOND_CALL_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                                 \"response.output_item.added\",\"sequence_number\":4,\
                                 \"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\
                                 \"fc_2\",\"call_id\":\"call_2\",\"name\":\"lookup\",\
                                 \"arguments\":\"\"}}";
const SECOND_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                                \"response.function_call_arguments.done\",\"sequence_number\":5,\
                                \"item_id\":\"fc_2\",\"output_index\":1,\"arguments\":\"{}\"}";
const SECOND_CALL_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                     \"response.output_item.done\",\"sequence_number\":6,\
                                     \"output_index\":1,\"item\":{\"type\":\"function_call\",\
                                     \"id\":\"fc_2\",\"call_id\":\"call_2\",\"name\":\"lookup\",\
                                     \"arguments\":\"{}\",\"status\":\"completed\"}}";
const TWO_CALL_TURN: [&str; 10] = [
    CREATED,
    IN_PROGRESS,
    CALL_ADDED,
    CALL_DONE,
    CALL_ITEM_DONE,
    SECOND_CALL_ADDED,
    SECOND_CALL_DONE,
    SECOND_CALL_ITEM_DONE,
    COMPLETED,
    "data: [DONE]",
];

async fn relayed_turn(
    upstream: &mut (impl Stream<Item = reqwest::Result<Bytes>> + Unpin),
) -> (Vec<Vec<String>>, Vec<String>) {
    let mut upstream = TurnStream::new(upstream);
    let request = ResponsesRequest {
        model: "m".to_string(),
        input: ResponseInput::Text("hi".to_string()),
        ..Default::default()
    };
    let ctx = StreamingEventContext {
        original_request: &request,
        previous_response_id: None,
        session: None,
        mcp_format_registry: None,
    };
    let (tx, mut rx) = sse_channel();
    let mut encoder = SseEncoder::new();
    let mut sequence_number = 0;
    let mut flags = RelayFlags {
        first_iteration: true,
        mcp_list_tools_sent: false,
    };
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let mut chunk_processor = ChunkProcessor::new();
    let relay = async {
        let mut handed_over = Vec::new();
        loop {
            let end = relay_upstream_stream(
                &mut upstream,
                &mut chunk_processor,
                &mut handler,
                &mut flags,
                &[],
                &tx,
                &mut encoder,
                &ctx,
                &mut sequence_number,
            )
            .await;
            if end != RelayEnd::ToolCalls {
                assert_eq!(end, RelayEnd::Answered);
                break;
            }
            let calls = handler.take_pending_calls();
            handed_over.push(calls.into_iter().map(|call| call.call_id).collect());
        }
        drop(tx);
        handed_over
    };
    let read = async {
        let mut frames = Vec::new();
        while let Some(frame) = rx.recv().await {
            let frame = frame.expect("a frame");
            frames.push(String::from_utf8(frame.to_vec()).expect("utf-8"));
        }
        frames
    };
    tokio::join!(relay, read)
}

#[tokio::test]
async fn two_interleaved_calls_are_handed_over_each_at_its_own_closing_event() {
    let turn = [
        CREATED,
        IN_PROGRESS,
        CALL_ADDED,
        SECOND_CALL_ADDED,
        CALL_DONE,
        CALL_ITEM_DONE,
        SECOND_CALL_DONE,
        SECOND_CALL_ITEM_DONE,
        COMPLETED,
    ];
    let frames: Vec<reqwest::Result<Bytes>> = turn
        .iter()
        .map(|block| Ok(Bytes::from(format!("{block}\n\n"))))
        .collect();
    let mut upstream = futures_util::stream::iter(frames);
    let (handed_over, _wire) = relayed_turn(&mut upstream).await;
    assert_eq!(
        handed_over,
        [vec!["call_1".to_string()], vec!["call_2".to_string()]]
    );
}

#[tokio::test]
async fn a_turn_of_two_calls_is_handed_over_call_by_call_from_one_stream() {
    for one_chunk in [false, true] {
        let frames: Vec<reqwest::Result<Bytes>> = if one_chunk {
            vec![Ok(Bytes::from(TWO_CALL_TURN.join("\n\n") + "\n\n"))]
        } else {
            TWO_CALL_TURN
                .iter()
                .map(|block| Ok(Bytes::from(format!("{block}\n\n"))))
                .collect()
        };
        let mut upstream = futures_util::stream::iter(frames);
        let (handed_over, wire) = relayed_turn(&mut upstream).await;
        assert_eq!(
            handed_over,
            [vec!["call_1".to_string()], vec!["call_2".to_string()]],
            "in one chunk: {one_chunk}"
        );
        let events: Vec<(&str, Option<u64>)> = wire
            .iter()
            .map(|frame| {
                let name = frame
                    .lines()
                    .find_map(|line| line.strip_prefix("event: "))
                    .unwrap_or_default();
                let index = frame
                    .lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .and_then(|data| serde_json::from_str::<Value>(data).ok())
                    .and_then(|data| data["output_index"].as_u64());
                (name, index)
            })
            .collect();
        assert!(
            !events.iter().any(|(name, _)| {
                *name == "response.output_item.done" || *name == "response.completed"
            }),
            "in one chunk: {one_chunk}: {events:?}"
        );
        assert!(
            !wire.iter().any(|frame| frame.contains("[DONE]")),
            "in one chunk: {one_chunk}: {wire:?}"
        );
        let indexes: Vec<u64> = events.iter().filter_map(|(_, index)| *index).collect();
        assert!(
            indexes.contains(&0) && indexes.contains(&1) && indexes.is_sorted(),
            "in one chunk: {one_chunk}: {events:?}"
        );
    }
}

#[tokio::test]
async fn a_turn_of_two_calls_costs_one_upstream_round_trip() {
    use std::sync::{Arc, Mutex};

    use axum::{
        http::{header::CONTENT_TYPE, StatusCode},
        routing::any,
        Json, Router,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_mcp::McpConfig;

    use crate::{
        openai::context::StorageHandles,
        openai_bridge::FormatRegistry,
        test_support::{http_client, StubWorker},
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener");
    let port = listener.local_addr().expect("an address").port();
    let tool_turn = TWO_CALL_TURN.join("\n\n") + "\n\n";
    let answer = [CREATED, IN_PROGRESS, DELTA, COMPLETED].join("\n\n") + "\n\n";
    let requests: Arc<Mutex<Vec<Value>>> = Arc::default();
    let seen = Arc::clone(&requests);
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream answering one event stream per request; aborted at the test's end"
    )]
    let upstream = tokio::spawn(async move {
        let app = Router::new().fallback(any(move |Json(body): Json<Value>| {
            let resumed = body["input"].as_array().is_some_and(|items| {
                items
                    .iter()
                    .any(|item| item["type"] == "function_call_output")
            });
            seen.lock().expect("the request list").push(body);
            let text = if resumed {
                answer.clone()
            } else {
                tool_turn.clone()
            };
            async move { ([(CONTENT_TYPE, "text/event-stream")], text) }
        }));
        axum::serve(listener, app).await.expect("the stub serves");
    });

    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("an orchestrator with no servers"),
    );
    let client = http_client();
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("a request");
    let req = StreamingRequest {
        url: format!("http://127.0.0.1:{port}/v1/responses"),
        payload: json!({"model": "m", "input": "hi", "stream": true}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::new(MemoryResponseStorage::new()),
            conversation: Arc::new(MemoryConversationStorage::new()),
            conversation_item: Arc::new(MemoryConversationItemStorage::new()),
            request_context: None,
            tenant: None,
        },
    };
    let worker = StubWorker::with_client(&format!("http://127.0.0.1:{port}"), client);
    let response = handle_streaming_with_tool_interception(
        worker,
        None,
        req,
        &orchestrator,
        FormatRegistry::new(),
        Vec::new(),
    );
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the stream to its end");
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8");
    upstream.abort();

    let requests = requests.lock().expect("the request list");
    assert_eq!(requests.len(), 2, "the turn and the answer: {text}");
    let results: Vec<&str> = requests[1]["input"]
        .as_array()
        .expect("an input list")
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .filter_map(|item| item["call_id"].as_str())
        .collect();
    assert_eq!(results, ["call_1", "call_2"], "{text}");
    assert_eq!(
        text.matches("data: [DONE]").count(),
        1,
        "one end sentinel, the loop's own: {text}"
    );
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
}

const MESSAGE_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                             \"response.output_item.added\",\"sequence_number\":4,\
                             \"output_index\":1,\"item\":{\"type\":\"message\",\"id\":\"msg_2\",\
                             \"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
const MESSAGE_DELTA: &str = "event: response.output_text.delta\ndata: {\"type\":\
                             \"response.output_text.delta\",\"sequence_number\":5,\"item_id\":\
                             \"msg_2\",\"output_index\":1,\"content_index\":0,\"delta\":\"so f\"}";
const MESSAGE_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                 \"response.output_item.done\",\"sequence_number\":6,\
                                 \"output_index\":1,\"item\":{\"type\":\"message\",\"id\":\"msg_2\",\
                                 \"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\
                                 \"type\":\"output_text\",\"text\":\"so far\",\"annotations\":[]}]}}";
const LATER_CALL_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                                \"response.output_item.added\",\"sequence_number\":6,\
                                \"output_index\":2,\"item\":{\"type\":\"function_call\",\"id\":\
                                \"fc_3\",\"call_id\":\"call_3\",\"name\":\"lookup\",\
                                \"arguments\":\"\"}}";
const LATER_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                               \"response.function_call_arguments.done\",\"sequence_number\":7,\
                               \"item_id\":\"fc_3\",\"output_index\":2,\"arguments\":\"{}\"}";
const LATER_CALL_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                    \"response.output_item.done\",\"sequence_number\":8,\
                                    \"output_index\":2,\"item\":{\"type\":\"function_call\",\
                                    \"id\":\"fc_3\",\"call_id\":\"call_3\",\"name\":\"lookup\",\
                                    \"arguments\":\"{}\",\"status\":\"completed\"}}";
const INCOMPLETE: &str = "event: response.incomplete\ndata: {\"type\":\"response.incomplete\",\
                          \"sequence_number\":5,\"response\":{\"id\":\"resp_1\",\"object\":\
                          \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\
                          \"incomplete\",\"incomplete_details\":{\"reason\":\
                          \"max_output_tokens\"},\"output\":[]}}";
const FAILED: &str = "event: response.failed\ndata: {\"type\":\"response.failed\",\
                      \"sequence_number\":5,\"response\":{\"id\":\"resp_1\",\"object\":\
                      \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"failed\",\
                      \"output\":[]}}";
const ERROR: &str = "event: error\ndata: {\"type\":\"error\",\"sequence_number\":5,\"code\":\
                     \"server_error\",\"message\":\"the upstream failed\",\"param\":null}";
const FIRST_MESSAGE_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                                   \"response.output_item.added\",\"sequence_number\":1,\
                                   \"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\
                                   \"msg_0\",\"status\":\"in_progress\",\"role\":\"assistant\",\
                                   \"content\":[]}}";
const FIRST_MESSAGE_DELTA: &str = "event: response.output_text.delta\ndata: {\"type\":\
                                   \"response.output_text.delta\",\"sequence_number\":2,\
                                   \"item_id\":\"msg_0\",\"output_index\":0,\"content_index\":0,\
                                   \"delta\":\"first\"}";
const FIRST_MESSAGE_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                       \"response.output_item.done\",\"sequence_number\":3,\
                                       \"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\
                                       \"msg_0\",\"status\":\"completed\",\"role\":\"assistant\",\
                                       \"content\":[{\"type\":\"output_text\",\"text\":\"first\",\
                                       \"annotations\":[]}]}}";
const COMPLETED_WITH_ITS_ITEMS: &str = "event: response.completed\ndata: {\"type\":\
                                        \"response.completed\",\"sequence_number\":7,\
                                        \"response\":{\"id\":\"resp_1\",\"object\":\"response\",\
                                        \"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\
                                        \"output\":[{\"type\":\"message\",\"id\":\"msg_0\",\
                                        \"status\":\"completed\",\"role\":\"assistant\",\
                                        \"content\":[{\"type\":\"output_text\",\"text\":\"first\",\
                                        \"annotations\":[]}]},{\"type\":\"function_call\",\"id\":\
                                        \"fc_2\",\"call_id\":\"call_2\",\"name\":\"lookup\",\
                                        \"arguments\":\"{}\",\"status\":\"completed\"}]}}";

const IDLESS_MESSAGE_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                                    \"response.output_item.added\",\"sequence_number\":1,\
                                    \"output_index\":0,\"item\":{\"type\":\"message\",\
                                    \"status\":\"in_progress\",\"role\":\"assistant\",\
                                    \"content\":[]}}";
const IDLESS_MESSAGE_DELTA: &str = "event: response.output_text.delta\ndata: {\"type\":\
                                    \"response.output_text.delta\",\"sequence_number\":2,\
                                    \"output_index\":0,\"content_index\":0,\"delta\":\"first\"}";
const IDLESS_MESSAGE_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                        \"response.output_item.done\",\"sequence_number\":3,\
                                        \"output_index\":0,\"item\":{\"type\":\"message\",\
                                        \"status\":\"completed\",\"role\":\"assistant\",\
                                        \"content\":[{\"type\":\"output_text\",\"text\":\
                                        \"first\",\"annotations\":[]}]}}";
const COMPLETED_WITH_ITS_IDLESS_MESSAGE: &str = "event: response.completed\ndata: {\"type\":\
    \"response.completed\",\"sequence_number\":7,\"response\":{\"id\":\"resp_1\",\"object\":\
    \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\"output\":[{\"type\":\
    \"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\
    \"output_text\",\"text\":\"first\",\"annotations\":[]}]},{\"type\":\"function_call\",\"id\":\
    \"fc_2\",\"call_id\":\"call_2\",\"name\":\"lookup\",\"arguments\":\"{}\",\"status\":\
    \"completed\"}]}}";
const WAITING_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                                 \"response.function_call_arguments.done\",\"sequence_number\":5,\
                                 \"item_id\":\"fc_2\",\"output_index\":1}";

const CLIENT_CALL_ADDED: &str = "event: response.output_item.added\ndata: {\"type\":\
                                 \"response.output_item.added\",\"sequence_number\":4,\
                                 \"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\
                                 \"fc_9\",\"call_id\":\"call_9\",\"name\":\"app_fn\",\
                                 \"arguments\":\"\"}}";
const CLIENT_CALL_DELTA: &str = "event: response.function_call_arguments.delta\ndata: {\"type\":\
                                 \"response.function_call_arguments.delta\",\
                                 \"sequence_number\":5,\"item_id\":\"fc_9\",\"output_index\":1,\
                                 \"delta\":\"{}\"}";
const CLIENT_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                                \"response.function_call_arguments.done\",\"sequence_number\":6,\
                                \"item_id\":\"fc_9\",\"output_index\":1,\"arguments\":\"{}\"}";
const CLIENT_CALL_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                     \"response.output_item.done\",\"sequence_number\":7,\
                                     \"output_index\":1,\"item\":{\"type\":\"function_call\",\
                                     \"id\":\"fc_9\",\"call_id\":\"call_9\",\"name\":\"app_fn\",\
                                     \"arguments\":\"{}\",\"status\":\"completed\"}}";
const CLIENT_CALL_ITEM_DELTAS: [&str; 2] = [
    "event: response.output_item.delta\ndata: {\"type\":\"response.output_item.delta\",\
     \"sequence_number\":5,\"output_index\":1,\"delta\":{\"type\":\"function_call\",\
     \"arguments\":\"{\"}}",
    "event: response.output_item.delta\ndata: {\"type\":\"response.output_item.delta\",\
     \"sequence_number\":6,\"output_index\":1,\"delta\":{\"type\":\"function_call\",\
     \"arguments\":\"}\"}}",
];
const COMPLETED_WITH_BOTH_CALLS: &str = "event: response.completed\ndata: {\"type\":\
    \"response.completed\",\"sequence_number\":8,\"response\":{\"id\":\"resp_1\",\"object\":\
    \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\"output\":[\
    {\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\
    \"arguments\":\"{}\",\"status\":\"completed\"},{\"type\":\"function_call\",\"id\":\
    \"fc_9\",\"call_id\":\"call_9\",\"name\":\"app_fn\",\"arguments\":\"{}\",\"status\":\
    \"completed\"}]}}";
const EMPTY_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                               \"response.function_call_arguments.done\",\"sequence_number\":2,\
                               \"item_id\":\"fc_1\",\"output_index\":0}";
const LATER_EMPTY_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                                     \"response.function_call_arguments.done\",\
                                     \"sequence_number\":7,\"item_id\":\"fc_3\",\"output_index\":2}";

#[derive(Clone, Copy)]
enum Cut {
    Break,
    Stall,
    Terminal(&'static str),
    End,
    Message,
    MessageThenOpenCall,
    MessageThenWholeCall,
    OpenCallThenWholeCall,
    Nowhere,
    ClientCall,
    ClientCallListed,
    ClientCallListedWithoutId,
    ClientCallThenBreak,
    ClientCallThenTerminal(&'static str),
    WaitingCallThenTerminal(&'static str),
    OpenClientCallThenWholeCall,
    OpenClientCallFedBy(&'static [&'static str]),
    EmptyCallThenBreak,
    MessageAheadOfItsCall(&'static str),
    MessageAheadOfItsWaitingCall {
        has_id: bool,
        terminal: &'static str,
    },
    MessageAheadOfAClientCall,
}

async fn a_turn_cut_behind_its_first_call(
    cut: Cut,
    client: reqwest::Client,
) -> (Vec<Value>, String) {
    a_limited_turn_cut_behind_its_first_call(cut, None, client).await
}

async fn a_limited_turn_cut_behind_its_first_call(
    cut: Cut,
    max_tool_calls: Option<u32>,
    client: reqwest::Client,
) -> (Vec<Value>, String) {
    use smg_data_connector::MemoryResponseStorage;

    let responses = Arc::new(MemoryResponseStorage::new());
    a_limited_turn_stored_in(responses, cut, max_tool_calls, client).await
}

async fn a_limited_turn_stored_in(
    responses: Arc<dyn ResponseStorage>,
    cut: Cut,
    max_tool_calls: Option<u32>,
    client: reqwest::Client,
) -> (Vec<Value>, String) {
    use std::sync::{Arc, Mutex};

    use axum::{
        body::Body,
        http::{header::CONTENT_TYPE, StatusCode},
        routing::any,
        Json, Router,
    };
    use futures_util::stream::{self, BoxStream};
    use smg_data_connector::{MemoryConversationItemStorage, MemoryConversationStorage};
    use smg_mcp::McpConfig;

    use crate::{
        openai::context::StorageHandles, openai_bridge::FormatRegistry, test_support::StubWorker,
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener");
    let port = listener.local_addr().expect("an address").port();
    let first_call = [CREATED, IN_PROGRESS, CALL_ADDED, CALL_DONE, CALL_ITEM_DONE];
    let cut_turn = match cut {
        Cut::Break | Cut::End => [&first_call[..], &[SECOND_CALL_ADDED][..]].concat(),
        Cut::Terminal(event) => [&first_call[..], &[SECOND_CALL_ADDED, event][..]].concat(),
        Cut::Message => [&first_call[..], &[MESSAGE_ADDED, MESSAGE_DELTA][..]].concat(),
        Cut::MessageThenOpenCall => [
            &first_call[..],
            &[MESSAGE_ADDED, MESSAGE_DELTA, LATER_CALL_ADDED][..],
        ]
        .concat(),
        Cut::MessageThenWholeCall => [
            &first_call[..],
            &[
                MESSAGE_ADDED,
                MESSAGE_DELTA,
                LATER_CALL_ADDED,
                LATER_CALL_DONE,
                LATER_CALL_ITEM_DONE,
            ][..],
        ]
        .concat(),
        Cut::OpenCallThenWholeCall => [
            &first_call[..],
            &[
                SECOND_CALL_ADDED,
                LATER_CALL_ADDED,
                LATER_CALL_DONE,
                LATER_CALL_ITEM_DONE,
            ][..],
        ]
        .concat(),
        Cut::Nowhere => [
            &first_call[..],
            &[
                MESSAGE_ADDED,
                MESSAGE_DELTA,
                MESSAGE_ITEM_DONE,
                LATER_CALL_ADDED,
                LATER_CALL_DONE,
                LATER_CALL_ITEM_DONE,
                COMPLETED,
            ][..],
        ]
        .concat(),
        Cut::ClientCall => [
            &first_call[..],
            &[
                CLIENT_CALL_ADDED,
                CLIENT_CALL_DELTA,
                CLIENT_CALL_DONE,
                CLIENT_CALL_ITEM_DONE,
                COMPLETED,
            ][..],
        ]
        .concat(),
        Cut::ClientCallListed | Cut::ClientCallListedWithoutId | Cut::ClientCallThenBreak => [
            &first_call[..],
            &[
                CLIENT_CALL_ADDED,
                CLIENT_CALL_DELTA,
                CLIENT_CALL_DONE,
                CLIENT_CALL_ITEM_DONE,
            ][..],
            if matches!(cut, Cut::ClientCallThenBreak) {
                &[][..]
            } else {
                &[COMPLETED_WITH_BOTH_CALLS][..]
            },
        ]
        .concat(),
        Cut::ClientCallThenTerminal(event) => [
            &first_call[..],
            &[
                CLIENT_CALL_ADDED,
                CLIENT_CALL_DELTA,
                CLIENT_CALL_DONE,
                CLIENT_CALL_ITEM_DONE,
                event,
            ][..],
        ]
        .concat(),
        Cut::WaitingCallThenTerminal(event) => [
            &first_call[..],
            &[LATER_CALL_ADDED, LATER_EMPTY_CALL_DONE, event][..],
        ]
        .concat(),
        Cut::OpenClientCallThenWholeCall => [
            &first_call[..],
            &[
                CLIENT_CALL_ADDED,
                CLIENT_CALL_DELTA,
                LATER_CALL_ADDED,
                LATER_CALL_DONE,
                LATER_CALL_ITEM_DONE,
            ][..],
        ]
        .concat(),
        Cut::OpenClientCallFedBy(events) => [
            &first_call[..],
            &[CLIENT_CALL_ADDED][..],
            events,
            &[LATER_CALL_ADDED, LATER_CALL_DONE, LATER_CALL_ITEM_DONE][..],
        ]
        .concat(),
        Cut::EmptyCallThenBreak => vec![CREATED, IN_PROGRESS, CALL_ADDED, EMPTY_CALL_DONE],
        Cut::Stall => first_call.to_vec(),
        Cut::MessageAheadOfItsCall(terminal) => vec![
            CREATED,
            IN_PROGRESS,
            FIRST_MESSAGE_ADDED,
            FIRST_MESSAGE_DELTA,
            FIRST_MESSAGE_ITEM_DONE,
            SECOND_CALL_ADDED,
            SECOND_CALL_DONE,
            SECOND_CALL_ITEM_DONE,
            terminal,
        ],
        Cut::MessageAheadOfItsWaitingCall { has_id, terminal } => {
            let [added, delta, done] = if has_id {
                [
                    FIRST_MESSAGE_ADDED,
                    FIRST_MESSAGE_DELTA,
                    FIRST_MESSAGE_ITEM_DONE,
                ]
            } else {
                [
                    IDLESS_MESSAGE_ADDED,
                    IDLESS_MESSAGE_DELTA,
                    IDLESS_MESSAGE_ITEM_DONE,
                ]
            };
            vec![
                CREATED,
                IN_PROGRESS,
                added,
                delta,
                done,
                SECOND_CALL_ADDED,
                WAITING_CALL_DONE,
                terminal,
            ]
        }
        Cut::MessageAheadOfAClientCall => vec![
            CREATED,
            IN_PROGRESS,
            FIRST_MESSAGE_ADDED,
            FIRST_MESSAGE_DELTA,
            FIRST_MESSAGE_ITEM_DONE,
            CLIENT_CALL_ADDED,
            CLIENT_CALL_DELTA,
            CLIENT_CALL_DONE,
            CLIENT_CALL_ITEM_DONE,
            LATER_CALL_ADDED,
            LATER_CALL_DONE,
            LATER_CALL_ITEM_DONE,
            COMPLETED,
        ],
    }
    .join("\n\n")
        + "\n\n";
    let cut_turn = if matches!(cut, Cut::ClientCallListedWithoutId) {
        cut_turn.replace("\"id\":\"fc_9\",", "")
    } else {
        cut_turn
    };
    let answer = [CREATED, IN_PROGRESS, DELTA, COMPLETED].join("\n\n") + "\n\n";
    let requests: Arc<Mutex<Vec<Value>>> = Arc::default();
    let seen = Arc::clone(&requests);
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream answering one event stream per request; aborted at the test's end"
    )]
    let upstream = tokio::spawn(async move {
        let app = Router::new().fallback(any(move |Json(body): Json<Value>| {
            let resumed = body["input"].as_array().is_some_and(|items| {
                items
                    .iter()
                    .any(|item| item["type"] == "function_call_output")
            });
            seen.lock().expect("the request list").push(body);
            let frames: BoxStream<'static, io::Result<Bytes>> = if resumed {
                stream::iter([Ok(Bytes::from(answer.clone()))]).boxed()
            } else {
                let head = stream::iter([Ok(Bytes::from(cut_turn.clone()))]);
                match cut {
                    // The frames are on the wire before the connection breaks.
                    Cut::Break
                    | Cut::Message
                    | Cut::MessageThenOpenCall
                    | Cut::MessageThenWholeCall
                    | Cut::OpenCallThenWholeCall
                    | Cut::OpenClientCallThenWholeCall
                    | Cut::OpenClientCallFedBy(_)
                    | Cut::ClientCallThenBreak
                    | Cut::EmptyCallThenBreak => head
                        .chain(stream::once(async {
                            tokio::time::sleep(Duration::from_millis(200)).await;
                            Err(io::Error::other("the upstream broke"))
                        }))
                        .boxed(),
                    Cut::Stall => head.chain(stream::pending()).boxed(),
                    Cut::Terminal(_)
                    | Cut::End
                    | Cut::Nowhere
                    | Cut::ClientCall
                    | Cut::ClientCallListed
                    | Cut::ClientCallListedWithoutId
                    | Cut::ClientCallThenTerminal(_)
                    | Cut::WaitingCallThenTerminal(_)
                    | Cut::MessageAheadOfItsCall(_)
                    | Cut::MessageAheadOfItsWaitingCall { .. }
                    | Cut::MessageAheadOfAClientCall => head.boxed(),
                }
            };
            async move {
                (
                    [(CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(frames),
                )
            }
        }));
        axum::serve(listener, app).await.expect("the stub serves");
    });

    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("an orchestrator with no servers"),
    );
    let mut body = json!({"model": "m", "input": "hi", "stream": true});
    if let Some(limit) = max_tool_calls {
        body["max_tool_calls"] = json!(limit);
    }
    if matches!(
        cut,
        Cut::ClientCall
            | Cut::ClientCallListed
            | Cut::ClientCallListedWithoutId
            | Cut::ClientCallThenBreak
            | Cut::ClientCallThenTerminal(_)
            | Cut::OpenClientCallThenWholeCall
            | Cut::OpenClientCallFedBy(_)
            | Cut::MessageAheadOfAClientCall
    ) {
        body["tools"] = json!([
            { "type": "function", "name": "app_fn", "parameters": { "type": "object" } }
        ]);
    }
    let request: ResponsesRequest = serde_json::from_value(body.clone()).expect("a request");
    let req = StreamingRequest {
        url: format!("http://127.0.0.1:{port}/v1/responses"),
        payload: body,
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: responses,
            conversation: Arc::new(MemoryConversationStorage::new()),
            conversation_item: Arc::new(MemoryConversationItemStorage::new()),
            request_context: None,
            tenant: None,
        },
    };
    let worker = StubWorker::with_client(&format!("http://127.0.0.1:{port}"), client);
    let response = handle_streaming_with_tool_interception(
        worker,
        None,
        req,
        &orchestrator,
        FormatRegistry::new(),
        Vec::new(),
    );
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the stream to its end");
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8");
    upstream.abort();

    let requests = requests.lock().expect("the request list").clone();
    (requests, text)
}

fn assert_served_from_the_first_call(requests: &[Value], text: &str) {
    assert_eq!(
        requests.len(),
        2,
        "the cut turn, then the turn asked again: {text}"
    );
    let results: Vec<&str> = requests[1]["input"]
        .as_array()
        .expect("an input list")
        .iter()
        .filter(|item| item["type"] == "function_call_output")
        .filter_map(|item| item["call_id"].as_str())
        .collect();
    assert_eq!(results, ["call_1"], "{text}");
    assert!(!text.contains("event: error"), "no error event: {text}");
    assert!(text.contains("event: response.completed"), "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
}

#[tokio::test]
async fn a_stream_that_breaks_behind_a_call_that_ran_ends_the_turn_not_the_request() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::Break, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
    assert_the_half_open_call_is_closed(&text);
}

fn assert_the_half_open_call_is_closed(text: &str) {
    assert_eq!(
        text.matches("event: response.output_item.added").count(),
        text.matches("event: response.output_item.done").count(),
        "no item the stream announced stays open: {text}"
    );
    assert_eq!(
        text.split("\n\n")
            .filter(|frame| frame.starts_with("event: response.output_item.done\n"))
            .filter(|frame| frame.contains(NOT_EXECUTED_AT_STREAM_BREAK))
            .count(),
        1,
        "the half-open call says that the stream broke: {text}"
    );
    assert!(
        !text.contains(NOT_EXECUTED_AT_TOOL_CALL_LIMIT),
        "no call reads as stopped at the limit: {text}"
    );
}

#[tokio::test]
async fn an_upstream_terminal_behind_a_call_that_ran_ends_the_turn_not_the_request() {
    use crate::test_support::http_client;

    for event in [INCOMPLETE, FAILED, ERROR] {
        let (requests, text) =
            a_turn_cut_behind_its_first_call(Cut::Terminal(event), http_client()).await;
        assert_served_from_the_first_call(&requests, &text);
        assert_the_half_open_call_is_closed(&text);
        let terminals: Vec<&str> = text
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("event: "))
            .filter_map(|frame| frame.split('\n').next())
            .filter(|name| {
                matches!(
                    *name,
                    "response.completed" | "response.incomplete" | "response.failed" | "error"
                )
            })
            .collect();
        assert_eq!(terminals, ["response.completed"], "{text}");
    }
}

#[tokio::test]
async fn a_stream_that_ends_without_its_terminal_behind_a_call_that_ran_ends_the_turn() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::End, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
    assert_the_half_open_call_is_closed(&text);
}

#[tokio::test]
async fn a_message_a_cut_turn_left_half_open_is_closed_as_incomplete_and_kept() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::Message, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
    assert_eq!(
        text.matches("event: response.output_item.added").count(),
        text.matches("event: response.output_item.done").count(),
        "no item the stream announced stays open: {text}"
    );
    let events: Vec<Value> = text
        .split("\n\n")
        .filter_map(|frame| frame.split_once("\ndata: "))
        .filter_map(|(_, data)| serde_json::from_str(data).ok())
        .collect();
    let closed = events
        .iter()
        .find(|event| {
            event["type"] == "response.output_item.done" && event["item"]["id"] == "msg_2"
        })
        .unwrap_or_else(|| panic!("the message's closing event: {text}"));
    assert_eq!(closed["output_index"], 1, "{text}");
    assert_eq!(
        closed["item"],
        json!({
            "type": "message", "id": "msg_2", "status": "incomplete", "role": "assistant",
            "content": [{"type": "output_text", "text": "so f", "annotations": []}]
        }),
        "{text}"
    );
    let kept: Vec<&Value> = events
        .iter()
        .filter(|event| event["type"] == "response.completed")
        .filter_map(|event| event["response"]["output"].as_array())
        .flatten()
        .filter(|item| item["id"] == "msg_2")
        .collect();
    assert_eq!(kept, [&closed["item"]], "{text}");
}

fn closed_by_index_and_kept(text: &str) -> (Vec<String>, Vec<String>) {
    let events: Vec<Value> = text
        .split("\n\n")
        .filter_map(|frame| frame.split_once("\ndata: "))
        .filter_map(|(_, data)| serde_json::from_str(data).ok())
        .collect();
    let mut closed: Vec<(u64, String)> = events
        .iter()
        .filter(|event| event["type"] == "response.output_item.done")
        .filter_map(|event| {
            let index = event["output_index"].as_u64()?;
            Some((index, event["item"]["id"].as_str()?.to_string()))
        })
        .collect();
    closed.sort();
    let closed: Vec<String> = closed.into_iter().map(|(_, id)| id).collect();
    let kept = events
        .iter()
        .filter(|event| event["type"] == "response.completed")
        .filter_map(|event| event["response"]["output"].as_array())
        .flatten()
        .filter_map(|item| item["id"].as_str())
        .filter(|id| closed.iter().any(|closed| closed == id))
        .map(str::to_string)
        .collect();
    (closed, kept)
}

#[tokio::test]
async fn the_items_a_cut_turn_left_half_open_keep_the_order_of_their_indices() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::MessageThenOpenCall, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
    assert_the_half_open_call_is_closed(&text);
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the call that ran, the message and the half-open call: {text}"
    );
    assert_eq!(closed[1], "msg_2", "{text}");
    assert_eq!(kept, closed, "{text}");
}

#[tokio::test]
async fn a_half_open_message_stands_before_a_later_call_that_ran() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::MessageThenWholeCall, http_client()).await;
    assert_eq!(
        requests.len(),
        2,
        "the cut turn, then one request with the outputs of both calls: {text}"
    );
    assert_eq!(
        text.matches("event: response.output_item.added").count(),
        text.matches("event: response.output_item.done").count(),
        "no item the stream announced stays open: {text}"
    );
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the two calls that ran and the message between them: {text}"
    );
    assert_eq!(closed[1], "msg_2", "{text}");
    assert_eq!(kept, closed, "{text}");
}

#[tokio::test]
async fn a_message_completed_behind_a_call_stays_in_the_final_response() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::Nowhere, http_client()).await;
    assert_eq!(
        requests.len(),
        2,
        "the turn, then one request with the outputs of both calls: {text}"
    );
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the two calls that ran and the message between them: {text}"
    );
    assert_eq!(closed[1], "msg_2", "{text}");
    assert_eq!(kept, closed, "{text}");
    let terminal = text
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .unwrap_or_else(|| panic!("the terminal event: {text}"));
    assert!(
        terminal.contains("\"text\":\"so far\""),
        "the message as the upstream closed it: {text}"
    );
}

#[tokio::test]
async fn a_streamed_call_for_a_function_the_request_declares_is_left_to_the_client() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::ClientCall, http_client()).await;
    assert_eq!(
        requests.len(),
        1,
        "the call waits for the client, the upstream is not asked again: {text}"
    );
    for event in [
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
    ] {
        let frame = text
            .split("\n\n")
            .find(|frame| frame.starts_with(&format!("event: {event}\n")))
            .unwrap_or_else(|| panic!("the client's own {event} event: {text}"));
        assert!(frame.contains("\"item_id\":\"fc_9\""), "{frame}");
    }
    let terminal = text
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .and_then(|frame| frame.split_once("\ndata: "))
        .and_then(|(_, data)| serde_json::from_str::<Value>(data).ok())
        .unwrap_or_else(|| panic!("the terminal event: {text}"));
    let items: Vec<String> = terminal["response"]["output"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    format!(
                        "{}/{}",
                        item["type"].as_str().unwrap_or("-"),
                        item["name"].as_str().unwrap_or("-")
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(items, ["mcp_call/lookup", "function_call/app_fn"], "{text}");
}

fn terminal_items(text: &str) -> Vec<String> {
    let terminal = text
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .and_then(|frame| frame.split_once("\ndata: "))
        .and_then(|(_, data)| serde_json::from_str::<Value>(data).ok())
        .unwrap_or_else(|| panic!("the terminal event: {text}"));
    terminal["response"]["output"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|item| {
                    format!(
                        "{}/{}",
                        item["type"].as_str().unwrap_or("-"),
                        item["name"].as_str().unwrap_or("-")
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

#[tokio::test]
async fn a_client_call_the_terminal_event_lists_stands_once_in_the_final_response() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::ClientCallListed, http_client()).await;
    assert_eq!(requests.len(), 1, "the upstream is not asked again: {text}");
    assert_eq!(
        terminal_items(&text),
        ["mcp_call/lookup", "function_call/app_fn"],
        "{text}"
    );
}

#[tokio::test]
async fn a_turn_cut_behind_a_closed_client_call_ends_the_loop_there() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::ClientCallThenBreak, http_client()).await;
    assert_eq!(requests.len(), 1, "the upstream is not asked again: {text}");
    assert_eq!(
        terminal_items(&text),
        ["mcp_call/lookup", "function_call/app_fn"],
        "{text}"
    );
}

#[tokio::test]
async fn a_client_call_with_no_id_stands_once_in_the_final_response() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::ClientCallListedWithoutId, http_client()).await;
    assert_eq!(requests.len(), 1, "the call waits for the client: {text}");
    assert_eq!(
        terminal_items(&text),
        ["mcp_call/lookup", "function_call/app_fn"],
        "{text}"
    );
}

#[test]
fn an_item_nobody_took_stays_in_the_upstreams_own_list() {
    use crate::openai::responses::accumulator::StreamingResponseAccumulator;

    let mut accumulator = StreamingResponseAccumulator::new();
    accumulator.ingest_event(
        Some("response.output_item.done"),
        r#"{"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"call_9","name":"app_fn","arguments":"{}"}}"#,
    );
    accumulator.ingest_event(
        Some("response.completed"),
        r#"{"type":"response.completed","response":{"id":"resp_1","status":"completed","output":[{"type":"function_call","call_id":"call_9","name":"app_fn","arguments":"{}"},{"type":"custom_tool_call","call_id":"call_9","name":"app_fn","input":""},{"type":"function_call","call_id":"call_8","name":"app_fn","arguments":"{}"}]}}"#,
    );
    assert!(accumulator.take_output_item(0).is_some());

    let response = accumulator
        .into_final_response()
        .expect("the upstream's payload");
    let kept: Vec<String> = response["output"]
        .as_array()
        .expect("the listed items")
        .iter()
        .map(|item| format!("{}/{}", item["type"], item["call_id"]))
        .collect();
    assert_eq!(
        kept,
        [
            r#""custom_tool_call"/"call_9""#,
            r#""function_call"/"call_8""#
        ]
    );
}

#[test]
fn a_taken_item_with_no_id_leaves_the_upstreams_own_list_by_its_place() {
    use crate::openai::responses::accumulator::StreamingResponseAccumulator;

    let first = r#"{"type":"message","content":[{"type":"output_text","text":"first"}]}"#;
    let second = r#"{"type":"message","content":[{"type":"output_text","text":"second"}]}"#;
    let thought = r#"{"type":"reasoning","summary":[]}"#;
    let named = r#"{"type":"message","id":"msg_9","content":[]}"#;
    for (listed, kept) in [
        ([first, second], vec![second]),
        ([thought, first], vec![thought, first]),
        ([named, second], vec![named, second]),
    ] {
        let mut accumulator = StreamingResponseAccumulator::new();
        accumulator.ingest_event(
            Some("response.output_item.done"),
            &format!(r#"{{"type":"response.output_item.done","output_index":0,"item":{first}}}"#),
        );
        accumulator.ingest_event(
            Some("response.completed"),
            &format!(
                r#"{{"type":"response.completed","response":{{"id":"resp_1","output":[{}]}}}}"#,
                listed.join(",")
            ),
        );
        assert!(accumulator.take_output_item(0).is_some());

        let response = accumulator
            .into_final_response()
            .expect("the upstream's payload");
        let expected: Vec<Value> = kept
            .iter()
            .map(|item| serde_json::from_str(item).expect("an item"))
            .collect();
        assert_eq!(response["output"], Value::Array(expected), "of {listed:?}");
    }
}

#[tokio::test]
async fn a_turn_the_upstream_ends_unfinished_behind_a_client_call_keeps_its_outcome() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::ClientCallThenTerminal(INCOMPLETE), http_client())
            .await;
    assert_eq!(requests.len(), 1, "the upstream is not asked again: {text}");
    assert_eq!(
        terminal_items(&text),
        ["mcp_call/lookup", "function_call/app_fn"],
        "{text}"
    );
    assert!(
        text.contains(r#""incomplete_details":{"reason":"max_output_tokens"}"#),
        "{text}"
    );
}

#[test]
fn a_fallback_response_keeps_what_the_upstream_said_of_an_unfinished_turn() {
    use crate::openai::responses::accumulator::StreamingResponseAccumulator;

    let fallback = |unfinished: Option<&str>| {
        let mut accumulator = StreamingResponseAccumulator::new();
        accumulator.ingest_event(
            Some("response.created"),
            r#"{"type":"response.created","response":{"id":"resp_1","status":"in_progress","output":[]}}"#,
        );
        if let Some(event) = unfinished {
            accumulator.keep_unfinished_outcome(&serde_json::from_str(event).expect("an event"));
        }
        accumulator
            .into_final_response()
            .expect("a fallback response")
    };

    let completed = fallback(None);
    assert_eq!(completed["status"], "completed");
    assert!(completed.get("incomplete_details").is_none());

    let incomplete = fallback(Some(
        r#"{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}"#,
    ));
    assert_eq!(incomplete["status"], "incomplete");
    assert_eq!(
        incomplete["incomplete_details"]["reason"],
        "max_output_tokens"
    );

    let failed = fallback(Some(
        r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"the upstream failed"}}}"#,
    ));
    assert_eq!(failed["status"], "failed");
    assert_eq!(failed["error"]["code"], "server_error");
}

#[tokio::test]
async fn a_limited_turn_the_upstream_ends_unfinished_reads_the_limit_stops_outcome() {
    use serde_json::json;

    use crate::{
        openai::responses::accumulator::StreamingResponseAccumulator, test_support::http_client,
    };

    const FAILED_WITH_ERROR: &str = "event: response.failed\ndata: {\"type\":\"response.failed\",\
        \"sequence_number\":5,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\
        \"created_at\":1,\"model\":\"m\",\"status\":\"failed\",\"error\":{\"code\":\
        \"server_error\",\"message\":\"the upstream failed\"},\"output\":[]}}";

    let mut accumulator = StreamingResponseAccumulator::new();
    accumulator.ingest_event(
        Some("response.created"),
        r#"{"type":"response.created","response":{"id":"resp_1","status":"in_progress","output":[]}}"#,
    );
    accumulator.keep_unfinished_outcome(&json!({
        "type": "response.failed",
        "response": { "status": "failed", "error": { "code": "server_error" } }
    }));
    let response = accumulator
        .without_unfinished_outcome()
        .into_final_response()
        .expect("a fallback response");
    assert_eq!(response["status"], "completed");
    assert!(response.get("error").is_none());

    let (_, text) = a_limited_turn_cut_behind_its_first_call(
        Cut::WaitingCallThenTerminal(FAILED_WITH_ERROR),
        Some(1),
        http_client(),
    )
    .await;
    assert!(
        text.contains(r#""incomplete_details":{"reason":"max_tool_calls"}"#),
        "{text}"
    );
    assert!(!text.contains("the upstream failed"), "{text}");
}

#[tokio::test]
async fn a_call_closed_by_an_empty_arguments_event_is_handed_over_at_the_streams_end() {
    let mut flags = RelayFlags {
        first_iteration: true,
        mcp_list_tools_sent: false,
    };
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let (end, _frames, _, unread) = relayed(
        &[CREATED, CALL_ADDED, EMPTY_CALL_DONE, COMPLETED],
        &mut flags,
        &mut handler,
        true,
    )
    .await;
    assert_eq!(end, RelayEnd::ToolCalls);
    assert_eq!(unread, 0, "the turn was read to its end");
    let handed: Vec<String> = handler
        .take_pending_calls()
        .into_iter()
        .map(|call| call.arguments_buffer)
        .collect();
    assert_eq!(handed, [""]);
}

#[tokio::test]
async fn a_message_completed_ahead_of_a_call_stays_in_the_final_response() {
    use smg_data_connector::{MemoryResponseStorage, ResponseId};

    use crate::test_support::http_client;

    let ids = |output: &Value| -> Vec<String> {
        output
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|item| item["id"].as_str())
            .map(str::to_string)
            .collect()
    };
    let mut lost = Vec::new();
    for (lists_its_items, max_tool_calls) in [
        (false, None),
        (true, None),
        (false, Some(0)),
        (true, Some(0)),
    ] {
        let terminal = if lists_its_items {
            COMPLETED_WITH_ITS_ITEMS
        } else {
            COMPLETED
        };
        let responses: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
        let (requests, text) = a_limited_turn_stored_in(
            Arc::clone(&responses),
            Cut::MessageAheadOfItsCall(terminal),
            max_tool_calls,
            http_client(),
        )
        .await;
        assert_eq!(
            requests.len(),
            if max_tool_calls.is_some() { 1 } else { 2 },
            "the turn and, where its call ran, one request with the call's output: {text}"
        );
        let (closed, _) = closed_by_index_and_kept(&text);
        assert_eq!(
            closed.first().map(String::as_str),
            Some("msg_0"),
            "the client read the message closed, first: {text}"
        );
        let on_the_wire: Value = text
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("event: response.completed\ndata: "))
            .find_map(|data| serde_json::from_str(data).ok())
            .unwrap_or_else(|| panic!("the terminal event: {text}"));
        let listed = ids(&on_the_wire["response"]["output"]);
        let stored = responses
            .get_response(&ResponseId::from("resp_1"))
            .await
            .expect("the storage answers")
            .expect("the record");
        let stored = ids(&stored.raw_response["output"]);
        if listed != closed || stored != closed {
            lost.push(format!(
                "the turn's terminal event lists its items: {lists_its_items}, max_tool_calls \
                 {max_tool_calls:?}: closed for the client {closed:?}, in the final response \
                 {listed:?}, in the stored record {stored:?}"
            ));
        }
    }
    assert!(lost.is_empty(), "{lost:#?}");
}

#[tokio::test]
async fn a_message_ahead_of_a_waiting_call_is_listed_once_in_the_final_response() {
    use smg_data_connector::{MemoryResponseStorage, ResponseId};

    use crate::test_support::http_client;

    let listing = |output: &Value| -> Vec<String> {
        output
            .as_array()
            .into_iter()
            .flatten()
            .map(|item| {
                let text = item["content"][0]["text"].as_str().unwrap_or("-");
                format!("{}/{text}", item["type"].as_str().unwrap_or("?"))
            })
            .collect()
    };
    let mut wrong = Vec::new();
    for (has_id, lists_its_items, max_tool_calls) in [
        (true, false, None),
        (true, true, None),
        (true, false, Some(0)),
        (true, true, Some(0)),
        (false, false, None),
        (false, true, None),
        (false, false, Some(0)),
        (false, true, Some(0)),
    ] {
        let terminal = match (lists_its_items, has_id) {
            (false, _) => COMPLETED,
            (true, true) => COMPLETED_WITH_ITS_ITEMS,
            (true, false) => COMPLETED_WITH_ITS_IDLESS_MESSAGE,
        };
        let responses: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
        let (requests, text) = a_limited_turn_stored_in(
            Arc::clone(&responses),
            Cut::MessageAheadOfItsWaitingCall { has_id, terminal },
            max_tool_calls,
            http_client(),
        )
        .await;
        assert_eq!(
            requests.len(),
            if max_tool_calls.is_some() { 1 } else { 2 },
            "the turn and, where its call ran, one request with the call's output: {text}"
        );
        let on_the_wire: Value = text
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("event: response.completed\ndata: "))
            .find_map(|data| serde_json::from_str(data).ok())
            .unwrap_or_else(|| panic!("the terminal event: {text}"));
        let listed = listing(&on_the_wire["response"]["output"]);
        let stored = responses
            .get_response(&ResponseId::from("resp_1"))
            .await
            .expect("the storage answers")
            .expect("the record");
        let stored = listing(&stored.raw_response["output"]);
        let once = ["message/first", "mcp_call/-"];
        if listed != once || stored != once {
            wrong.push(format!(
                "the message carries an id: {has_id}, the turn's terminal event lists its \
                 items: {lists_its_items}, max_tool_calls {max_tool_calls:?}: in the final \
                 response {listed:?}, in the stored record {stored:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[tokio::test]
async fn a_message_completed_ahead_of_a_call_stays_where_a_client_call_ends_the_loop() {
    use smg_data_connector::{MemoryResponseStorage, ResponseId};

    use crate::test_support::http_client;

    let ids = |output: &Value| -> Vec<String> {
        output
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|item| item["id"].as_str())
            .map(str::to_string)
            .collect()
    };
    let responses: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
    let (requests, text) = a_limited_turn_stored_in(
        Arc::clone(&responses),
        Cut::MessageAheadOfAClientCall,
        None,
        http_client(),
    )
    .await;
    assert_eq!(requests.len(), 1, "the upstream is not asked again: {text}");
    let (closed, _) = closed_by_index_and_kept(&text);
    assert_eq!(closed.len(), 3, "the message and both calls: {text}");
    assert_eq!(
        closed.first().map(String::as_str),
        Some("msg_0"),
        "the client read the message closed, first: {text}"
    );
    let on_the_wire: Value = text
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("event: response.completed\ndata: "))
        .find_map(|data| serde_json::from_str(data).ok())
        .unwrap_or_else(|| panic!("the terminal event: {text}"));
    let listed = ids(&on_the_wire["response"]["output"]);
    let stored = responses
        .get_response(&ResponseId::from("resp_1"))
        .await
        .expect("the storage answers")
        .expect("the record");
    let stored = ids(&stored.raw_response["output"]);
    assert_eq!(listed, closed, "the final response: {text}");
    assert_eq!(stored, closed, "the stored record: {text}");
}

#[tokio::test]
async fn a_message_left_open_at_the_tool_call_limit_is_closed_and_kept() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_limited_turn_cut_behind_its_first_call(Cut::MessageThenWholeCall, Some(1), http_client())
            .await;
    assert_eq!(
        requests.len(),
        1,
        "the loop stops at the allowance and asks nothing again: {text}"
    );
    assert_eq!(
        text.matches("event: response.output_item.added").count(),
        text.matches("event: response.output_item.done").count(),
        "no item the stream announced stays open: {text}"
    );
    let closing = text
        .split("\n\n")
        .filter(|frame| frame.starts_with("event: response.output_item.done\n"))
        .find(|frame| frame.contains("\"id\":\"msg_2\""))
        .unwrap_or_else(|| panic!("the message's closing event: {text}"));
    assert!(
        closing.contains("\"status\":\"incomplete\"") && closing.contains("\"text\":\"so f\""),
        "incomplete, with what was streamed: {text}"
    );
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the call that ran, the message and the call over the limit: {text}"
    );
    assert_eq!(closed[1], "msg_2", "{text}");
    assert_eq!(kept, closed, "{text}");
}

#[tokio::test]
async fn a_message_completed_before_the_tool_call_limit_keeps_its_index() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_limited_turn_cut_behind_its_first_call(Cut::Nowhere, Some(1), http_client()).await;
    assert_eq!(
        requests.len(),
        1,
        "the loop stops at the allowance and asks nothing again: {text}"
    );
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the call that ran, the message and the call over the limit: {text}"
    );
    assert_eq!(closed[1], "msg_2", "{text}");
    assert_eq!(kept, closed, "{text}");
}

#[tokio::test]
async fn a_call_still_streaming_at_the_tool_call_limit_is_closed_and_kept() {
    use crate::test_support::http_client;

    let (requests, text) = a_limited_turn_cut_behind_its_first_call(
        Cut::OpenCallThenWholeCall,
        Some(1),
        http_client(),
    )
    .await;
    assert_eq!(
        requests.len(),
        1,
        "the loop stops at the allowance and asks nothing again: {text}"
    );
    assert_eq!(
        text.matches("event: response.output_item.added").count(),
        text.matches("event: response.output_item.done").count(),
        "no item the stream announced stays open: {text}"
    );
    assert_eq!(
        text.split("\n\n")
            .filter(|frame| frame.starts_with("event: response.output_item.done\n"))
            .filter(|frame| frame.contains(NOT_EXECUTED_AT_TOOL_CALL_LIMIT))
            .count(),
        2,
        "the call over the allowance and the call still streaming: {text}"
    );
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the call that ran and the two that did not: {text}"
    );
    assert_eq!(kept, closed, "{text}");
}

#[tokio::test]
async fn a_stream_that_stalls_past_the_deadline_behind_a_call_that_ran_ends_the_turn() {
    use crate::test_support::http_client_with_deadline;

    let client = http_client_with_deadline(Duration::from_millis(500));
    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::Stall, client).await;
    assert_served_from_the_first_call(&requests, &text);
}

#[tokio::test]
async fn the_turns_stream_is_read_while_a_call_runs() {
    use tokio::sync::mpsc;

    let (chunks, upstream) = mpsc::channel::<reqwest::Result<Bytes>>(1);
    let mut stream = TurnStream::new(ReceiverStream::new(upstream));
    let work = async move {
        for chunk in ["one", "two", "three"] {
            chunks
                .send(Ok(Bytes::from_static(chunk.as_bytes())))
                .await
                .expect("a reader");
        }
    };
    tokio::time::timeout(Duration::from_secs(10), stream.read_during(work))
        .await
        .expect("the work ends once the stream is read");
    assert!(!stream.read_ahead_is_full());
    let mut read = Vec::new();
    while let Some(chunk) = stream.next().await {
        read.push(chunk.expect("a chunk"));
    }
    assert_eq!(read, ["one", "two", "three"]);
}

#[tokio::test]
async fn the_read_ahead_stops_at_its_bound_and_the_rest_is_read_after_the_call() {
    use tokio::sync::mpsc;

    let (chunks, upstream) = mpsc::channel::<reqwest::Result<Bytes>>(4);
    for chunk in ["one", "two", "three", "four"] {
        chunks
            .send(Ok(Bytes::from_static(chunk.as_bytes())))
            .await
            .expect("a free slot");
    }
    drop(chunks);
    let mut stream = TurnStream {
        bound: 4,
        ..TurnStream::new(ReceiverStream::new(upstream))
    };
    stream
        .read_during(async {
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
        })
        .await;
    assert!(stream.read_ahead_is_full());
    assert_eq!(stream.read_ahead_bytes, 6, "one and two");
    let mut read = Vec::new();
    while let Some(chunk) = stream.next().await {
        read.push(chunk.expect("a chunk"));
    }
    assert_eq!(read, ["one", "two", "three", "four"]);
    assert_eq!(stream.read_ahead_bytes, 0);
}

#[tokio::test]
async fn a_turn_stream_that_ended_while_a_call_ran_is_not_polled_again() {
    let mut polls = 0;
    let upstream = futures_util::stream::poll_fn(move |_| {
        polls += 1;
        assert_eq!(polls, 1, "an ended stream is polled again");
        Poll::Ready(None::<reqwest::Result<Bytes>>)
    });
    let mut stream = TurnStream::new(upstream);
    stream.read_during(tokio::task::yield_now()).await;
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn a_gone_client_stops_the_relay() {
    let mut flags = RelayFlags {
        first_iteration: true,
        mcp_list_tools_sent: false,
    };
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let (end, frames, sequence_number, unread) = relayed(
        &[CREATED, DELTA, COMPLETED],
        &mut flags,
        &mut handler,
        false,
    )
    .await;
    assert_eq!(end, RelayEnd::Stopped);
    assert_eq!(unread, 2, "the relay stops at the first refused send");
    assert!(frames.is_empty());
    assert_eq!(sequence_number, 1);
}

#[tokio::test]
async fn a_tool_interception_stream_ends_with_the_terminal_and_the_sentinel() {
    use std::sync::Arc;

    use axum::{
        http::{header::CONTENT_TYPE, StatusCode},
        routing::any,
        Router,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_mcp::McpConfig;

    use crate::{
        openai::context::StorageHandles,
        openai_bridge::FormatRegistry,
        test_support::{http_client, StubWorker},
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener");
    let port = listener.local_addr().expect("an address").port();
    let body = [CREATED, IN_PROGRESS, DELTA, COMPLETED, "data: [DONE]"].join("\n\n") + "\n\n";
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream answering one event stream per request; aborted at the test's end"
    )]
    let upstream = tokio::spawn(async move {
        let app = Router::new().fallback(any(move || {
            let body = body.clone();
            async move { ([(CONTENT_TYPE, "text/event-stream")], body) }
        }));
        axum::serve(listener, app).await.expect("the stub serves");
    });
    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("an orchestrator with no servers"),
    );
    let client = http_client();
    let storage = StorageHandles {
        response: Arc::new(MemoryResponseStorage::new()),
        conversation: Arc::new(MemoryConversationStorage::new()),
        conversation_item: Arc::new(MemoryConversationItemStorage::new()),
        request_context: None,
        tenant: None,
    };
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("a request");
    let req = StreamingRequest {
        url: format!("http://127.0.0.1:{port}/v1/responses"),
        payload: json!({"model": "m", "input": "hi", "stream": true}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::clone(&storage.response),
            conversation: Arc::clone(&storage.conversation),
            conversation_item: Arc::clone(&storage.conversation_item),
            request_context: None,
            tenant: None,
        },
    };
    let worker = StubWorker::with_client(&format!("http://127.0.0.1:{port}"), client);
    let response = handle_streaming_with_tool_interception(
        worker,
        None,
        req,
        &orchestrator,
        FormatRegistry::new(),
        Vec::new(),
    );
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the stream to its end");
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8");
    assert!(text.contains("event: response.created\n"), "{text}");
    assert!(
        text.contains("event: response.output_text.delta\n"),
        "{text}"
    );
    assert!(text.contains("event: response.completed\n"), "{text}");
    assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
    // A reader that stops at the first sentinel has read the terminal.
    assert_eq!(text.matches("data: [DONE]").count(), 1, "{text}");
    upstream.abort();
}

#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "the exchange's allocation counts, read from the test's output by the measurement of the relay"
)]
async fn a_streaming_mcp_request_hands_its_payload_to_the_loop_without_a_copy() {
    use std::sync::{Arc, Mutex};

    use axum::{
        extract::Request,
        http::{header::CONTENT_TYPE, StatusCode},
        routing::any,
        Router,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_mcp::McpConfig;

    use crate::{
        openai::context::StorageHandles,
        openai_bridge::FormatRegistry,
        test_support::{counting_alloc, http_client, StubWorker},
    };

    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("an orchestrator with no servers"),
    );
    let client = http_client();
    let answer = [CREATED, IN_PROGRESS, COMPLETED].join("\n\n") + "\n\n";

    let mut by_the_call = Vec::new();
    for input_len in [2usize, 64 * 1024] {
        let input = "x".repeat(input_len);
        let payload = json!({"model": "m", "input": input, "stream": true});
        let body_len = serde_json::to_vec(&payload).expect("the body").len();
        let request: ResponsesRequest = serde_json::from_value(payload.clone()).expect("a request");

        let received: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a listener");
        let port = listener.local_addr().expect("an address").port();
        let (bodies, answer) = (Arc::clone(&received), answer.clone());
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub upstream answering one event stream per request; aborted at the test's end"
        )]
        let upstream = tokio::spawn(async move {
            let app = Router::new().fallback(any(move |req: Request| {
                let (bodies, answer) = (Arc::clone(&bodies), answer.clone());
                async move {
                    let body = axum::body::to_bytes(req.into_body(), usize::MAX)
                        .await
                        .expect("the request body");
                    bodies.lock().expect("the bodies").push(body.to_vec());
                    ([(CONTENT_TYPE, "text/event-stream")], answer)
                }
            }));
            axum::serve(listener, app).await.expect("the stub serves");
        });
        let req = StreamingRequest {
            url: format!("http://127.0.0.1:{port}/v1/responses"),
            payload,
            original_body: request,
            previous_response_id: None,
            existing_mcp_list_tools_labels: Vec::new(),
            storage: StorageHandles {
                response: Arc::new(MemoryResponseStorage::new()),
                conversation: Arc::new(MemoryConversationStorage::new()),
                conversation_item: Arc::new(MemoryConversationItemStorage::new()),
                request_context: None,
                tenant: None,
            },
        };

        let worker = StubWorker::with_client(&format!("http://127.0.0.1:{port}"), client.clone());
        // The call spawns the loop and returns; on this current-thread runtime the loop has not run
        // yet, so the counters move only by what the call itself allocated.
        let (calls_before, bytes_before) = (counting_alloc::calls(), counting_alloc::bytes());
        let response = handle_streaming_with_tool_interception(
            worker,
            None,
            req,
            &orchestrator,
            FormatRegistry::new(),
            Vec::new(),
        );
        let bytes_by_the_call = counting_alloc::bytes() - bytes_before;
        assert_eq!(response.status(), StatusCode::OK);
        let stream = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the stream to its end");
        let (exchange_calls, exchange_bytes) = (
            counting_alloc::calls() - calls_before,
            counting_alloc::bytes() - bytes_before,
        );
        upstream.abort();

        eprintln!(
            "input {input_len} bytes (body {body_len} bytes): the call allocated {bytes_by_the_call} bytes before the loop ran; the exchange {exchange_calls} allocation calls, {exchange_bytes} bytes"
        );
        let stream = String::from_utf8(stream.to_vec()).expect("utf-8");
        assert!(stream.ends_with("data: [DONE]\n\n"), "{stream}");
        let bodies = received.lock().expect("the bodies");
        assert_eq!(bodies.len(), 1, "one turn, one upstream request");
        let on_the_wire: Value = serde_json::from_slice(&bodies[0]).expect("the body is JSON");
        assert_eq!(on_the_wire["input"].as_str().map(str::len), Some(input_len));
        assert_eq!(on_the_wire["model"], json!("m"));
        by_the_call.push((input_len, body_len, bytes_by_the_call));
    }

    let [(_, _, small), (_, large_body, large)] = by_the_call[..] else {
        panic!("two requests measured, {by_the_call:?}");
    };
    let growth = large.saturating_sub(small);
    assert!(
        growth * 4 < large_body,
        "the call's allocation grew by {growth} bytes for a {large_body}-byte body (small request {small} bytes, large {large}): the payload was copied, not moved"
    );
}

#[tokio::test]
async fn a_large_final_response_is_streamed_and_stored_with_the_same_items() {
    use std::sync::Arc;

    use axum::{
        http::{header::CONTENT_TYPE, StatusCode},
        routing::any,
        Router,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, ResponseId,
    };
    use smg_mcp::McpConfig;

    use crate::{
        openai::context::StorageHandles,
        openai_bridge::FormatRegistry,
        test_support::{counting_alloc, http_client, StubWorker},
    };

    let text = "x".repeat(2048);
    let items: Vec<Value> = (0..64)
        .map(|i| {
            json!({
                "type": "message", "id": format!("msg_{i}"), "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}]
            })
        })
        .collect();
    let completed = format!(
        "event: response.completed\ndata: {}",
        json!({
            "type": "response.completed", "sequence_number": 3,
            "response": {
                "id": "resp_1", "object": "response", "created_at": 1, "model": "m",
                "status": "incomplete", "output": items
            }
        })
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener");
    let port = listener.local_addr().expect("an address").port();
    let body = [CREATED, IN_PROGRESS, completed.as_str()].join("\n\n") + "\n\n";
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream answering one event stream per request; aborted at the test's end"
    )]
    let upstream = tokio::spawn(async move {
        let app = Router::new().fallback(any(move || {
            let body = body.clone();
            async move { ([(CONTENT_TYPE, "text/event-stream")], body) }
        }));
        axum::serve(listener, app).await.expect("the stub serves");
    });
    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("an orchestrator with no servers"),
    );
    let client = http_client();
    let storage = StorageHandles {
        response: Arc::new(MemoryResponseStorage::new()),
        conversation: Arc::new(MemoryConversationStorage::new()),
        conversation_item: Arc::new(MemoryConversationItemStorage::new()),
        request_context: None,
        tenant: None,
    };
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi", "stream": true}))
            .expect("a request");
    let req = StreamingRequest {
        url: format!("http://127.0.0.1:{port}/v1/responses"),
        payload: json!({"model": "m", "input": "hi", "stream": true}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::clone(&storage.response),
            conversation: Arc::clone(&storage.conversation),
            conversation_item: Arc::clone(&storage.conversation_item),
            request_context: None,
            tenant: None,
        },
    };

    let worker = StubWorker::with_client(&format!("http://127.0.0.1:{port}"), client);
    let allocations_before = counting_alloc::calls();
    let response = handle_streaming_with_tool_interception(
        worker,
        None,
        req,
        &orchestrator,
        FormatRegistry::new(),
        Vec::new(),
    );
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the stream to its end");
    let stored = storage
        .response
        .get_response(&ResponseId::from("resp_1"))
        .await
        .expect("the storage answers")
        .expect("the record");
    let allocations = counting_alloc::calls() - allocations_before;
    #[expect(
        clippy::print_stderr,
        reason = "the exchange's allocation count, read from the test's output by the measurement of the loop's end"
    )]
    {
        eprintln!("allocations during the streamed loop with 64 items: {allocations}");
    }
    upstream.abort();

    let stream = String::from_utf8(bytes.to_vec()).expect("utf-8");
    let completed_frame = stream
        .split("\n\n")
        .find(|frame| frame.starts_with("event: response.completed\n"))
        .expect("the terminal event");
    let data = completed_frame
        .strip_prefix("event: response.completed\ndata: ")
        .expect("the terminal's data");
    let event: Value = serde_json::from_str(data).expect("the terminal's JSON");
    let on_the_wire = &event["response"];
    assert_eq!(on_the_wire["id"], json!("resp_1"));
    assert_eq!(on_the_wire["status"], json!("completed"));
    assert_eq!(on_the_wire["output"].as_array().map(Vec::len), Some(64));
    assert_eq!(
        stored.raw_response["output"], on_the_wire["output"],
        "the record and the wire carry the same items"
    );
    assert_eq!(
        stored.raw_response["status"],
        json!("incomplete"),
        "the record keeps the status the upstream reported; the wire said completed"
    );
    assert!(stream.ends_with("data: [DONE]\n\n"), "{stream}");
}

fn assert_the_open_client_call_is_closed(text: &str) {
    let mut closing = text
        .split("\n\n")
        .filter(|frame| frame.starts_with("event: response.output_item.done\n"))
        .filter_map(|frame| frame.split_once("\ndata: "))
        .filter_map(|(_, data)| serde_json::from_str::<Value>(data).ok())
        .filter(|event| event["item"]["id"] == "fc_9");
    let event = closing
        .next()
        .expect("a closing event of the client's call");
    assert!(closing.next().is_none(), "one closing event: {text}");
    assert_eq!(event["item"]["type"], "function_call", "{text}");
    assert_eq!(event["item"]["status"], "incomplete", "{text}");
    assert_eq!(
        event["item"]["arguments"], "{}",
        "the arguments streamed for the call: {text}"
    );
}

#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_is_closed_as_incomplete() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::OpenClientCallThenWholeCall, http_client()).await;
    assert_eq!(requests.len(), 2, "the upstream is asked again: {text}");
    assert_the_open_client_call_is_closed(&text);
    assert!(
        !text.contains(NOT_EXECUTED_AT_STREAM_BREAK),
        "no call of the session was left unexecuted: {text}"
    );
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(kept, closed, "{text}");
}

async fn assert_a_cut_turn_closes_the_client_call_fed_by(events: &'static [&'static str]) {
    use crate::test_support::http_client;

    let (_, text) =
        a_turn_cut_behind_its_first_call(Cut::OpenClientCallFedBy(events), http_client()).await;
    assert_the_open_client_call_is_closed(&text);
}

#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_keeps_the_arguments_of_its_done_event() {
    assert_a_cut_turn_closes_the_client_call_fed_by(&[CLIENT_CALL_DONE]).await;
}

#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_keeps_its_deltas_behind_the_done_event() {
    assert_a_cut_turn_closes_the_client_call_fed_by(&[CLIENT_CALL_DELTA, CLIENT_CALL_DONE]).await;
}

#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_keeps_the_arguments_of_its_old_item_deltas() {
    assert_a_cut_turn_closes_the_client_call_fed_by(&CLIENT_CALL_ITEM_DELTAS).await;
}

#[tokio::test]
async fn a_client_call_still_streaming_at_the_tool_call_limit_stays_the_clients() {
    use crate::test_support::http_client;

    let (requests, text) = a_limited_turn_cut_behind_its_first_call(
        Cut::OpenClientCallThenWholeCall,
        Some(1),
        http_client(),
    )
    .await;
    assert_eq!(requests.len(), 1, "the loop stops at the allowance: {text}");
    assert_eq!(
        text.split("\n\n")
            .filter(|frame| frame.starts_with("event: response.output_item.done\n"))
            .filter(|frame| frame.contains(NOT_EXECUTED_AT_TOOL_CALL_LIMIT))
            .count(),
        1,
        "the call over the allowance alone: {text}"
    );
    assert_the_open_client_call_is_closed(&text);
    let (closed, kept) = closed_by_index_and_kept(&text);
    assert_eq!(
        closed.len(),
        3,
        "the call that ran, the client's and the one that did not: {text}"
    );
    assert_eq!(kept, closed, "{text}");
}

#[tokio::test]
async fn a_terminal_behind_a_waiting_call_hands_the_call_over_and_is_not_forwarded() {
    let mut flags = RelayFlags {
        first_iteration: true,
        mcp_list_tools_sent: false,
    };
    let mut handler = StreamingToolHandler::with_starting_index(0);
    let (end, frames, _, unread) = relayed(
        &[CREATED, CALL_ADDED, EMPTY_CALL_DONE, FAILED],
        &mut flags,
        &mut handler,
        true,
    )
    .await;
    assert_eq!(end, RelayEnd::ToolCalls);
    assert_eq!(unread, 0, "the turn was read to its terminal");
    assert!(
        !frames.iter().any(|frame| frame.contains("response.failed")),
        "the client reads no terminal ahead of the call: {frames:?}"
    );
    assert_eq!(handler.take_pending_calls().len(), 1);
}

#[tokio::test]
async fn a_stream_that_breaks_behind_a_waiting_call_ends_the_turn_not_the_request() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::EmptyCallThenBreak, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
}

fn minimal_streaming_request(url: String) -> StreamingRequest {
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };

    use crate::openai::context::StorageHandles;

    let request: ResponsesRequest = serde_json::from_value(
        json!({"model": "m", "input": "hi", "stream": true, "store": false}),
    )
    .expect("a request");
    StreamingRequest {
        url,
        payload: json!({"model": "m", "input": "hi", "stream": true}),
        original_body: request,
        previous_response_id: None,
        existing_mcp_list_tools_labels: Vec::new(),
        storage: StorageHandles {
            response: Arc::new(MemoryResponseStorage::new()),
            conversation: Arc::new(MemoryConversationStorage::new()),
            conversation_item: Arc::new(MemoryConversationItemStorage::new()),
            request_context: None,
            tenant: None,
        },
    }
}

#[tokio::test]
async fn streaming_passthrough_uses_default_provider_override_and_falls_back_to_url() {
    use openai_protocol::worker::ProviderType;

    use crate::test_support::{http_client, http_client_resolving, recording_upstream, StubWorker};

    const SSE: &str = "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\"output\":[]}}\n\n";
    let (addr, recorded, server) = recording_upstream("text/event-stream", SSE).await;
    let proxy_base = format!("http://{addr}");
    let vendor_base = format!("http://api.anthropic.com:{}", addr.port());

    let cases = [
        (
            proxy_base.as_str(),
            http_client(),
            Some(ProviderType::Anthropic),
            "proxy-key",
            Some("proxy-key"),
            Some("2023-06-01"),
            None,
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            Some(ProviderType::OpenAI),
            "openai-key",
            None,
            None,
            Some("Bearer openai-key"),
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            None,
            "fallback-key",
            Some("fallback-key"),
            Some("2023-06-01"),
            None,
        ),
        (
            proxy_base.as_str(),
            http_client(),
            None,
            "generic-key",
            None,
            None,
            Some("Bearer generic-key"),
        ),
    ];

    for (base, client, provider, key, want_x_api_key, want_version, want_auth) in cases {
        let worker = StubWorker::with_provider(base, client.clone(), Some(key), provider.clone());
        let req = minimal_streaming_request(format!("{base}/v1/responses"));
        let response = handle_simple_streaming_passthrough(&client, &worker, None, req).await;
        assert_eq!(response.status(), StatusCode::OK, "{base} {provider:?}");
        let _ = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("stream body");
        let sent = recorded
            .lock()
            .expect("recorder")
            .pop()
            .expect("recorded headers");
        assert_eq!(
            sent.get("x-api-key").and_then(|v| v.to_str().ok()),
            want_x_api_key,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("anthropic-version").and_then(|v| v.to_str().ok()),
            want_version,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("authorization").and_then(|v| v.to_str().ok()),
            want_auth,
            "{base} {provider:?}"
        );
    }

    server.abort();
}

#[tokio::test]
async fn streaming_tool_interception_uses_default_provider_override_and_falls_back_to_url() {
    use openai_protocol::worker::ProviderType;
    use smg_mcp::McpConfig;

    use crate::{
        openai_bridge::FormatRegistry,
        test_support::{http_client, http_client_resolving, recording_upstream, StubWorker},
    };

    const SSE: &str = "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\"output\":[]}}\n\n";
    let (addr, recorded, server) = recording_upstream("text/event-stream", SSE).await;
    let proxy_base = format!("http://{addr}");
    let vendor_base = format!("http://api.anthropic.com:{}", addr.port());
    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("orchestrator"),
    );

    let cases = [
        (
            proxy_base.as_str(),
            http_client(),
            Some(ProviderType::Gemini),
            "gemini-key",
            Some("gemini-key"),
            None,
            None,
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            Some(ProviderType::OpenAI),
            "openai-key",
            None,
            None,
            Some("Bearer openai-key"),
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            None,
            "fallback-key",
            None,
            Some("fallback-key"),
            None,
        ),
        (
            proxy_base.as_str(),
            http_client(),
            None,
            "generic-key",
            None,
            None,
            Some("Bearer generic-key"),
        ),
    ];

    for (base, client, provider, key, want_goog_key, want_x_api_key, want_auth) in cases {
        let worker = StubWorker::with_provider(base, client, Some(key), provider.clone());
        let req = minimal_streaming_request(format!("{base}/v1/responses"));
        let response = handle_streaming_with_tool_interception(
            worker,
            None,
            req,
            &orchestrator,
            FormatRegistry::new(),
            Vec::new(),
        );
        assert_eq!(response.status(), StatusCode::OK, "{base} {provider:?}");
        let _ = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("stream body");
        let sent = recorded
            .lock()
            .expect("recorder")
            .pop()
            .expect("recorded headers");
        assert_eq!(
            sent.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
            want_goog_key,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("x-api-key").and_then(|v| v.to_str().ok()),
            want_x_api_key,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("authorization").and_then(|v| v.to_str().ok()),
            want_auth,
            "{base} {provider:?}"
        );
    }

    server.abort();
}
