use std::time::Duration;

use openai_protocol::responses::ResponseInput;
use smg_data_connector::ResponseStorage;

use super::*;

/// The terminal event says `completed` on the wire whatever the shaped
/// value carries, and the value is left as it was once the event is out:
/// an upstream `incomplete` stays `incomplete` for the record, a value
/// without a status gets none.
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

/// The terminal of a loop stopped at the request's tool-call allowance
/// is the terminal of an answered loop, `response.completed` with the
/// response `completed` at the stream's own sequence number, plus the
/// note the non-streamed loop leaves on the same stop,
/// `incomplete_details.reason` `max_tool_calls`; nothing else differs
/// between the two frames.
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
    let created =
        "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\
             \"response\":{\"id\":\"resp_1\",\"object\":\"response\",\"created_at\":1,\
             \"model\":\"m\",\"status\":\"in_progress\",\"output\":[]}}";

    let mut frames = Vec::new();
    for end in [ToolLoopEnd::Answered, ToolLoopEnd::ToolCallLimit] {
        let (tx, mut rx) = sse_channel();
        let mut enc = SseEncoder::new();
        let mut sequence_number = 7;
        let mut handler = StreamingToolHandler::with_starting_index(0);
        handler.accumulator.ingest_block(created);
        let preserved_id = handler.original_response_id().map(str::to_string);
        let mut final_response = handler
            .accumulator
            .into_final_response()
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

/// The error event that ends a failed stream is the frame every router
/// writes for one, at the stream's own sequence number, which it
/// advances; nothing follows it.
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

/// An upstream status answered after the stream began: the body's own
/// code (else its type) and message when it carries the error envelope;
/// the status's error type, with the status and the body, when it does
/// not.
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

/// The routed-worker header of a streaming answer names the worker
/// masked: the header reaches every client of the stream and the access
/// log copies it, so a credential in a worker URL never reaches either.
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

/// A streamed forward nothing answers: the caller's 502 says why without
/// the worker's address. The HTTP client's own error text ends with the
/// request URL.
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

/// A refusal whose body is lost mid-answer: the caller's answer says so
/// without the worker's address. The HTTP client's text of a failed body
/// read ends with the request URL.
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

/// The plain streaming path's answer to a streamed request for the worker
/// at `worker_url`, over empty stores.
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

/// A header the upstream sent more than once reaches the client of a
/// streamed answer with every value, in order: the relay's copy of the
/// preserved headers appends a pair per value instead of keeping the last.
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

/// The relay's inputs: a stream of chunks, one SSE block per chunk.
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

/// Relays `blocks` through a fresh context with no session; the client
/// reads the frames as they come, or is gone before the first one. Returns
/// the relay's end, the frames, the sequence number and the count of
/// blocks the relay left unread.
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

/// The first stream's events reach the client in order, re-stamped from
/// the stream's own sequence number; the upstream's `response.completed`
/// is not among them (the loop's end sends the terminal); the relay ends
/// answered with the response id kept and the list-tools step taken.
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

/// A resumed stream (after a tool round) skips its own `response.created`
/// and `response.in_progress`: the client saw the first stream's.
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

/// A function call the upstream completes ends the relay with the call
/// pending in the handler: the loop's tool phase runs it, and the blocks
/// after the trigger are not read by this relay.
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
/// One upstream turn that asks for two tools, each call streamed whole
/// before the next opens, the way the public API streams a turn. It ends
/// with the end sentinel some upstreams send after every stream.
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

/// Relays one upstream turn the way the loop does: again on the same
/// stream and processor after every hand-over, the pending calls taken
/// each time, until the relay ends with no call. Returns the call ids of
/// each hand-over and the frames the client read.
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

/// An upstream may open a second call before it closes the first. Each
/// call is handed over at its own closing event: the first call's closing
/// event does not hand over the second, whose arguments have not ended.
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

/// One upstream turn that asks for two tools is handed over call by
/// call: the first relay ends at the first call with that call alone
/// pending; the next, on the same stream, drops the upstream's own
/// `output_item.done` of the call the loop took, opens the second call
/// and hands it over; the last ends at the stream's end with nothing
/// pending. The client reads the first call's events before the second
/// call's, no closing event of the upstream's, no `response.completed`
/// of the upstream's and not its end sentinel. It reads the same when the whole turn comes in one
/// chunk: the blocks a relay left in the processor are the next relay's
/// first.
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

/// The loop over an upstream turn of two calls: both calls are run in
/// the turn's one round trip, in the stream's order, so the next request
/// carries both results and the upstream is asked twice in all (the turn
/// and the answer). The upstream's own end sentinel after the tool turn
/// is not passed on: the client reads one, the loop's, at the end. A loop
/// that left the turn at its first call would send the next request with
/// one result and never read the second call.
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
        openai::context::StorageHandles, openai_bridge::FormatRegistry, test_support::http_client,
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
    let response = handle_streaming_with_tool_interception(
        &client,
        None,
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
/// The upstream's own close of the message of [`MESSAGE_ADDED`].
const MESSAGE_ITEM_DONE: &str = "event: response.output_item.done\ndata: {\"type\":\
                                 \"response.output_item.done\",\"sequence_number\":6,\
                                 \"output_index\":1,\"item\":{\"type\":\"message\",\"id\":\"msg_2\",\
                                 \"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\
                                 \"type\":\"output_text\",\"text\":\"so far\",\"annotations\":[]}]}}";
/// A call that opens behind the message of [`MESSAGE_ADDED`], at the next
/// output index, whether or not that message is still open.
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
/// A message the upstream opens first in its turn, at output index 0,
/// ahead of the turn's call.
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
/// The terminal event of a turn that holds the message of
/// [`FIRST_MESSAGE_ADDED`] and the call of [`SECOND_CALL_ADDED`]: it lists
/// both, the way the public API lists the items of a turn.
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

/// [`FIRST_MESSAGE_ADDED`] for a message that carries no `id`.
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
/// [`COMPLETED_WITH_ITS_ITEMS`] for the message of
/// [`IDLESS_MESSAGE_ADDED`]: the list holds it with no `id`.
const COMPLETED_WITH_ITS_IDLESS_MESSAGE: &str = "event: response.completed\ndata: {\"type\":\
    \"response.completed\",\"sequence_number\":7,\"response\":{\"id\":\"resp_1\",\"object\":\
    \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\"output\":[{\"type\":\
    \"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\
    \"output_text\",\"text\":\"first\",\"annotations\":[]}]},{\"type\":\"function_call\",\"id\":\
    \"fc_2\",\"call_id\":\"call_2\",\"name\":\"lookup\",\"arguments\":\"{}\",\"status\":\
    \"completed\"}]}}";
/// [`EMPTY_CALL_DONE`] for the call of [`SECOND_CALL_ADDED`].
const WAITING_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                                 \"response.function_call_arguments.done\",\"sequence_number\":5,\
                                 \"item_id\":\"fc_2\",\"output_index\":1}";

/// A call for `app_fn`, a function the request of [`Cut::ClientCall`]
/// declares itself, streamed whole at the output index behind the first
/// call.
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
/// The arguments of the call of [`CLIENT_CALL_ADDED`] in two pieces, each on
/// a legacy `response.output_item.delta` event.
const CLIENT_CALL_ITEM_DELTAS: [&str; 2] = [
    "event: response.output_item.delta\ndata: {\"type\":\"response.output_item.delta\",\
     \"sequence_number\":5,\"output_index\":1,\"delta\":{\"type\":\"function_call\",\
     \"arguments\":\"{\"}}",
    "event: response.output_item.delta\ndata: {\"type\":\"response.output_item.delta\",\
     \"sequence_number\":6,\"output_index\":1,\"delta\":{\"type\":\"function_call\",\
     \"arguments\":\"}\"}}",
];
/// The terminal event of the turn of [`Cut::ClientCallListed`]: it lists
/// the turn's two calls, as the public API lists a turn's items.
const COMPLETED_WITH_BOTH_CALLS: &str = "event: response.completed\ndata: {\"type\":\
    \"response.completed\",\"sequence_number\":8,\"response\":{\"id\":\"resp_1\",\"object\":\
    \"response\",\"created_at\":1,\"model\":\"m\",\"status\":\"completed\",\"output\":[\
    {\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"lookup\",\
    \"arguments\":\"{}\",\"status\":\"completed\"},{\"type\":\"function_call\",\"id\":\
    \"fc_9\",\"call_id\":\"call_9\",\"name\":\"app_fn\",\"arguments\":\"{}\",\"status\":\
    \"completed\"}]}}";
/// A `function_call_arguments.done` event of the call of [`CALL_ADDED`]
/// that carries no arguments.
const EMPTY_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                               \"response.function_call_arguments.done\",\"sequence_number\":2,\
                               \"item_id\":\"fc_1\",\"output_index\":0}";
/// [`EMPTY_CALL_DONE`] for the call of [`LATER_CALL_ADDED`].
const LATER_EMPTY_CALL_DONE: &str = "event: response.function_call_arguments.done\ndata: {\"type\":\
                                     \"response.function_call_arguments.done\",\
                                     \"sequence_number\":7,\"item_id\":\"fc_3\",\"output_index\":2}";

/// What the stub upstream of [`a_turn_cut_behind_its_first_call`] does
/// behind the first complete call of its tool turn.
#[derive(Clone, Copy)]
enum Cut {
    /// The second call's item opens and the connection breaks.
    Break,
    /// The stream stays open and writes nothing more.
    Stall,
    /// The second call's item opens, the upstream writes this terminal
    /// event and ends the stream.
    Terminal(&'static str),
    /// The second call's item opens and the stream ends with no terminal
    /// event.
    End,
    /// A message opens, part of its text is streamed and the connection
    /// breaks.
    Message,
    /// A message opens, part of its text is streamed, a later call's item
    /// opens and the connection breaks.
    MessageThenOpenCall,
    /// A message opens, part of its text is streamed, a later call is
    /// streamed whole and the connection breaks.
    MessageThenWholeCall,
    /// The second call's item opens and, while its arguments still stream,
    /// a later call is streamed whole; then the connection breaks.
    OpenCallThenWholeCall,
    /// A message is streamed whole, a later call is streamed whole and the
    /// turn ends with its terminal event: the turn is cut nowhere.
    Nowhere,
    /// The request declares the function `app_fn` itself; a call for it is
    /// streamed whole behind the first call and the turn ends with its
    /// terminal event.
    ClientCall,
    /// [`Cut::ClientCall`] with a terminal event that lists the turn's
    /// items.
    ClientCallListed,
    /// [`Cut::ClientCallListed`] with a call for `app_fn` that carries no
    /// `id`, in its own events and in the terminal event's list alike.
    ClientCallListedWithoutId,
    /// [`Cut::ClientCall`] with no terminal event: the connection breaks
    /// behind the closed call for `app_fn`.
    ClientCallThenBreak,
    /// [`Cut::ClientCall`] with a terminal event that ends the turn
    /// unfinished behind the closed call for `app_fn`.
    ClientCallThenTerminal(&'static str),
    /// A later call of the session opens behind the first call, an empty
    /// `function_call_arguments.done` event leaves it waiting for its
    /// closing item, and the turn then ends unfinished with the given
    /// terminal event: the call is handed over at that event.
    WaitingCallThenTerminal(&'static str),
    /// The request declares `app_fn` itself; a call for it opens behind
    /// the first call and still streams when a later call of the session
    /// is streamed whole; the stream then breaks.
    OpenClientCallThenWholeCall,
    /// [`Cut::OpenClientCallThenWholeCall`] with a call for `app_fn` fed by
    /// the events given, in place of its one
    /// `function_call_arguments.delta` event.
    OpenClientCallFedBy(&'static [&'static str]),
    /// The one call of the turn is closed by a
    /// `function_call_arguments.done` event with no arguments and the
    /// stream breaks before its closing item.
    EmptyCallThenBreak,
    /// No first call: the turn opens with a message, streamed whole, its
    /// one call is streamed whole behind it and the turn ends with this
    /// terminal event.
    MessageAheadOfItsCall(&'static str),
    /// No first call: the turn opens with a message, streamed whole, that
    /// carries an `id` or none; an empty `function_call_arguments.done`
    /// event leaves its one call waiting for its closing item and the turn
    /// ends with this terminal event: the call is handed over at the end
    /// of the stream, behind that event.
    MessageAheadOfItsWaitingCall {
        has_id: bool,
        terminal: &'static str,
    },
    /// No first call: the turn opens with a message, streamed whole; a
    /// call for `app_fn`, which the request declares itself, and a later
    /// call of the session are streamed whole behind it and the turn ends
    /// with its terminal event.
    MessageAheadOfAClientCall,
}

/// [`a_limited_turn_cut_behind_its_first_call`] for a request with no
/// `max_tool_calls`.
async fn a_turn_cut_behind_its_first_call(
    cut: Cut,
    client: reqwest::Client,
) -> (Vec<Value>, String) {
    a_limited_turn_cut_behind_its_first_call(cut, None, client).await
}

/// Serves one streamed request, with the `max_tool_calls` given, from a
/// stub upstream whose tool turn is cut behind its first complete call; the
/// request that carries a tool's output is answered whole. Returns the
/// bodies the upstream got and the stream the client read.
async fn a_limited_turn_cut_behind_its_first_call(
    cut: Cut,
    max_tool_calls: Option<u32>,
    client: reqwest::Client,
) -> (Vec<Value>, String) {
    use smg_data_connector::MemoryResponseStorage;

    let responses = Arc::new(MemoryResponseStorage::new());
    a_limited_turn_stored_in(responses, cut, max_tool_calls, client).await
}

/// [`a_limited_turn_cut_behind_its_first_call`] for a request whose record
/// is written to the response store given.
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

    use crate::{openai::context::StorageHandles, openai_bridge::FormatRegistry};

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
    let response = handle_streaming_with_tool_interception(
        &client,
        None,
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

/// The request of a turn cut behind its first call is served: the upstream
/// is asked again with that call's output alone, no error event goes out,
/// and the stream ends with the terminal event and the sentinel.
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

/// A turn's stream that breaks behind a call the loop ran ends the turn,
/// not the request: the call that ran stays, the item the stream left open
/// is closed with the error of a broken stream (not the one of a spent
/// tool-call allowance), and the upstream is asked again, the way it was
/// asked after every call before one stream served a whole turn.
#[tokio::test]
async fn a_stream_that_breaks_behind_a_call_that_ran_ends_the_turn_not_the_request() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::Break, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
    assert_the_half_open_call_is_closed(&text);
}

/// No item the cut turn announced stays open, and the call it left
/// half-open says that the stream ended, not that the tool-call allowance
/// was spent.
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

/// A turn the upstream ends unfinished behind a call that ran, with its
/// `response.incomplete`, `response.failed` or `error` event, is cut the
/// way a broken stream cuts it: that event is not forwarded, the call the
/// turn left half-open is closed, the upstream is asked again, and the
/// client reads one terminal event, the loop's own.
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

/// The same turn on a stream that ends with no terminal event behind the
/// call: the turn ends there, the half-open call is closed and the
/// upstream is asked again.
#[tokio::test]
async fn a_stream_that_ends_without_its_terminal_behind_a_call_that_ran_ends_the_turn() {
    use crate::test_support::http_client;

    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::End, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
    assert_the_half_open_call_is_closed(&text);
}

/// A message the cut turn left half-open behind the call is closed on the
/// wire as incomplete with the text streamed for it, under its output
/// index, and the final response keeps that item.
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

/// The ids of the items the stream closed, in the order of the output
/// indices the client read for them, and the ids of those items in the
/// final response, in the response's order.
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

/// The items a cut turn left half-open stand in the final response in the
/// order of the output indices the client read for them: a message that
/// opened before the call the cut left half-open stands before that call,
/// though the call is closed first.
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

/// A message a cut turn left half-open stands in the final response before
/// a later call of that turn that ran, as the stream numbered them.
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

/// A message the upstream completes behind a call of a turn stands in the
/// final response whole, at the output index the client read for it,
/// between the turn's two calls: the next turn does not take it away.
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

/// A turn that runs a call of the session and holds a call for a function
/// the request declares itself ends the loop: the upstream is not asked
/// again, the client reads the events of its own call as the upstream wrote
/// them, and the final response lists the call the loop ran and the
/// client's `function_call` item, each once.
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

/// The items of the stream's terminal event as `type/name`.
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

/// The terminal event of such a turn may list the turn's items, as the
/// public API does: the final response lists the client's call once, where
/// the loop placed it, and not again from the upstream's own list.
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

/// A turn cut behind a call for a client function that the upstream closed
/// ends the loop there too: the client holds that call whole, and a next
/// request to the upstream would not carry it.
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

/// A function call's `id` is optional: a client's call that carries none is
/// told in the upstream's own list by its type and `call_id`, and stands
/// once all the same.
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

/// Only the item a caller took leaves the upstream's own list: an item of
/// another type under the taken call's `call_id` stays, and so does a call
/// nobody took.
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

/// An item that carries neither an `id` nor a `call_id` is told in the
/// upstream's own list by its type and its place: the one a caller took
/// leaves the list; an item of its type at another place stays, and so
/// does an item of another type, or one that carries an `id`, at its
/// place.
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

/// A turn the upstream itself ends unfinished behind a closed call of the
/// client ends the loop there as well, and the final response keeps what
/// the upstream said of the turn, as the non-streamed loop keeps it.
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

/// The fallback response of a turn the upstream ended unfinished reads the
/// `status`, `incomplete_details` and `error` the upstream gave it; that of
/// any other turn reads `completed`.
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

/// Only the end at a client's call reads what the upstream said of an
/// unfinished turn. A call that waits for its closing item is handed over
/// at the terminal event that ends the turn unfinished; with the tool-call
/// allowance spent, the stop at the limit builds the final response from
/// that turn and keeps the outcome the stop writes.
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

/// A call whose `function_call_arguments.done` event carried no arguments
/// and whose closing item never comes is handed over at the end of the
/// turn's stream, with no arguments.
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

/// A message the upstream closes ahead of the one call of its turn stays
/// in the final response and in the stored record, first among the items
/// and listed once, whether or not the turn's terminal event lists its
/// items: where the call runs the next turn does not take it away, and
/// where the call is stopped at the tool-call limit it stands as the
/// client read it.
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

/// A message the upstream closes ahead of a call it leaves waiting for its
/// closing item, which the loop hands over at the end of the stream, behind
/// the terminal event, stays first in the final response and in the stored
/// record, listed once: with an `id` or with none, whether or not that
/// event lists the turn's items, where the call runs and where it is
/// stopped at the tool-call limit. At that limit the final response is
/// built from the event's own list: a message with no `id` is told there
/// by its type and its place.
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

/// A message the upstream closes ahead of the first call its turn hands
/// over stays first in the final response and in the stored record, listed
/// once, where the turn also holds a call for a function the request
/// declares itself and so is the loop's last.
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

/// A message the upstream still holds open when the request's tool-call
/// allowance is spent is closed as incomplete with what was streamed, the
/// way a cut turn closes it, and stands in the final response at its output
/// index, between the call that ran and the call that did not.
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

/// A message the upstream completes before the request's tool-call
/// allowance is spent stands in the final response at its output index
/// too, between the call that ran and the call that did not.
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

/// A call whose arguments still stream when the request's tool-call
/// allowance is spent is closed as not executed with the call over the
/// allowance: no item the stream announced stays open, and both stand in
/// the final response behind the call that ran.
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

/// The same turn on a stream that stalls behind the call until the
/// client's deadline: the turn ends at the deadline, not the request.
#[tokio::test]
async fn a_stream_that_stalls_past_the_deadline_behind_a_call_that_ran_ends_the_turn() {
    use crate::test_support::http_client_with_deadline;

    let client = http_client_with_deadline(Duration::from_millis(500));
    let (requests, text) = a_turn_cut_behind_its_first_call(Cut::Stall, client).await;
    assert_served_from_the_first_call(&requests, &text);
}

/// The turn's stream is read while a call runs. The work here ends only
/// when the stream has taken two of its three chunks (the channel has
/// one slot, so the third can rest in it), the way a tool's run outlasts
/// a request's deadline on a stream left unread. What was read meanwhile
/// comes out afterwards in order, then the stream's end. A turn under
/// the read-ahead's bound does not fill it.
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

/// The read-ahead stops at its bound: the rest of the turn waits unread
/// while the call runs and is read after it, in order. The whole turn is
/// in the channel before the work starts and the work gives the reader
/// every chance, so what the read-ahead holds is the bound's doing: the
/// chunk that reached it, and no more.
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

/// A turn's stream that ended while a call ran is not polled again: the
/// client's deadline may have passed by then, and a body read past it
/// answers with the deadline's error, not with the end.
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

/// A client that is gone before the first frame stops the relay at that
/// frame: the frame is numbered, its send fails, nothing is read further
/// and nothing reaches the client.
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

/// The whole interception path against a stub upstream that answers one
/// four-event stream and its own end sentinel: the client reads the
/// stream's events, the loop's terminal and one sentinel, the loop's.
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
        openai::context::StorageHandles, openai_bridge::FormatRegistry, test_support::http_client,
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
    let response = handle_streaming_with_tool_interception(
        &client,
        None,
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

/// The streaming MCP relay hands its request payload to the loop it
/// spawns instead of copying it: what the call itself allocates before
/// the loop runs a single turn (the task, the channel, the loop's own
/// state) does not grow with the request body, where a copy of the whole
/// JSON tree would grow with it byte for byte. The stub upstream's
/// received body is the one serialization the turn needs, as before. The
/// counts are printed for the Numbers table.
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
        test_support::{counting_alloc, http_client},
    };

    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("an orchestrator with no servers"),
    );
    let client = http_client();
    let answer = [CREATED, IN_PROGRESS, COMPLETED].join("\n\n") + "\n\n";

    // (input length, body length, bytes the call allocated) per request.
    let mut by_the_call = Vec::new();
    for input_len in [2usize, 64 * 1024] {
        let input = "x".repeat(input_len);
        let payload = json!({"model": "m", "input": input, "stream": true});
        let body_len = serde_json::to_vec(&payload).expect("the body").len();
        let request: ResponsesRequest = serde_json::from_value(payload.clone()).expect("a request");

        // The stub keeps the body of the one request it answers.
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

        // The call spawns the loop and returns; on this current-thread
        // runtime the loop has not run yet, so the counters move only by
        // what the call itself allocated.
        let (calls_before, bytes_before) = (counting_alloc::calls(), counting_alloc::bytes());
        let response = handle_streaming_with_tool_interception(
            &client,
            None,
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

/// A tool loop whose upstream answers with a large final response (64
/// message items of 2 KiB) ends with the same items on the wire, in the
/// `response.completed` event, and in the stored record, the record
/// carrying the upstream's status. The allocation count of the whole
/// exchange is printed for the measurement of the loop's end.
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
        test_support::{counting_alloc, http_client},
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

    let allocations_before = counting_alloc::calls();
    let response = handle_streaming_with_tool_interception(
        &client,
        None,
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

/// The client's call `fc_9` was closed in the stream once, as a
/// `function_call` item of status `incomplete`.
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

/// A call for a function the client runs that a cut turn left open is
/// closed as an incomplete `function_call` item, not as a call of the
/// session that was not executed; it stays in the final response and the
/// upstream is asked again, as behind every cut turn.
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

/// Serves [`Cut::OpenClientCallFedBy`] with the events given and checks
/// that the cut turn closes the client's call with the arguments `{}`.
async fn assert_a_cut_turn_closes_the_client_call_fed_by(events: &'static [&'static str]) {
    use crate::test_support::http_client;

    let (_, text) =
        a_turn_cut_behind_its_first_call(Cut::OpenClientCallFedBy(events), http_client()).await;
    assert_the_open_client_call_is_closed(&text);
}

/// A call the client runs whose arguments come whole on its
/// `function_call_arguments.done` event, with no delta ahead of it, is
/// closed by a cut turn with those arguments.
#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_keeps_the_arguments_of_its_done_event() {
    assert_a_cut_turn_closes_the_client_call_fed_by(&[CLIENT_CALL_DONE]).await;
}

/// Where a delta streamed the arguments, the
/// `function_call_arguments.done` event that repeats them whole adds
/// nothing to them.
#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_keeps_its_deltas_behind_the_done_event() {
    assert_a_cut_turn_closes_the_client_call_fed_by(&[CLIENT_CALL_DELTA, CLIENT_CALL_DONE]).await;
}

/// The arguments the legacy `response.output_item.delta` event streams for
/// an announced call the client runs are kept the same way, piece by piece.
#[tokio::test]
async fn a_client_call_a_cut_turn_left_open_keeps_the_arguments_of_its_old_item_deltas() {
    assert_a_cut_turn_closes_the_client_call_fed_by(&CLIENT_CALL_ITEM_DELTAS).await;
}

/// A call for a function the client runs that still streams when the
/// request's tool-call allowance is spent is closed the same way: it is no
/// call of the session, so it does not count against the allowance and is
/// not among the calls that were not executed.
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

/// An upstream terminal other than `response.completed` behind a call that
/// waits for its closing item: the call is handed over there, as it was at
/// its empty `arguments.done` event, and the terminal is not forwarded.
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

/// A stream that breaks behind a call that waits for its closing item: the
/// call is handed over there, as it was at its empty `arguments.done`
/// event, and the turn ends, not the request.
#[tokio::test]
async fn a_stream_that_breaks_behind_a_waiting_call_ends_the_turn_not_the_request() {
    use crate::test_support::http_client;

    let (requests, text) =
        a_turn_cut_behind_its_first_call(Cut::EmptyCallThenBreak, http_client()).await;
    assert_served_from_the_first_call(&requests, &text);
}

const RELAYED_TEXT_DELTA: &str = concat!(
    "event: response.output_text.delta\ndata: ",
    r#"{"type":"response.output_text.delta","sequence_number":7,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"so far","logprobs":[],"obfuscation":"Xy12AbCd"}"#
);

fn relayed_request() -> ResponsesRequest {
    ResponsesRequest {
        model: "m".to_string(),
        ..Default::default()
    }
}

/// A delta event is relayed on its type: neither the rewrite nor the
/// accumulator reads it, so no tree is built and nothing is allocated.
#[test]
fn a_delta_event_is_relayed_with_no_allocation() {
    use crate::test_support::counting_alloc;

    let request = relayed_request();
    let mut accumulator = StreamingResponseAccumulator::new();

    let before = counting_alloc::calls();
    let relayed = rewrite_and_record(
        RELAYED_TEXT_DELTA,
        &request,
        Some("resp_prev"),
        Some(&mut accumulator),
    );
    let calls = counting_alloc::calls() - before;

    assert!(matches!(relayed, Cow::Borrowed(block) if block == RELAYED_TEXT_DELTA));
    assert_eq!(calls, 0, "a delta event builds no tree");
}

/// A lifecycle event is parsed once for the rewrite and the record: the step
/// allocates one parse of its payload less than the two apart, but for the
/// one scratch allocation of the type read.
#[test]
fn a_lifecycle_event_is_parsed_once_for_both_steps() {
    use crate::test_support::counting_alloc;

    let data = r#"{"type":"response.completed","sequence_number":9,"response":{"id":"resp_1","object":"response","status":"completed","store":false,"output":[{"id":"msg_1","type":"message","content":[{"type":"output_text","text":"so far"}]}]}}"#;
    let block = format!("event: response.completed\ndata: {data}");
    let request = relayed_request();
    let count = |op: &mut dyn FnMut()| {
        let before = counting_alloc::calls();
        op();
        counting_alloc::calls() - before
    };

    let one_parse = count(&mut || {
        std::hint::black_box(serde_json::from_str::<Value>(data).ok());
    });
    let mut apart = StreamingResponseAccumulator::new();
    let two_steps = count(&mut || {
        let rewritten = rewrite_streaming_block(&block, &request, None)
            .map_or(Cow::Borrowed(block.as_str()), Cow::Owned);
        apart.ingest_block(&rewritten);
    });
    let mut together = StreamingResponseAccumulator::new();
    let step = count(&mut || {
        std::hint::black_box(rewrite_and_record(
            &block,
            &request,
            None,
            Some(&mut together),
        ));
    });

    assert!(apart.is_completed() && together.is_completed());
    assert!(
        step + one_parse <= two_steps + 1,
        "step {step}, two steps {two_steps}, one parse {one_parse}"
    );
}

/// The step relays the bytes and records the response that the rewrite and
/// the record give apart, for every kind of event: a lifecycle event with its
/// type first or last, an event kept by its event line or by its type, an
/// event neither step reads, and a payload the type read cannot settle or the
/// parser refuses.
#[test]
fn the_step_relays_and_records_as_the_two_steps_apart() {
    let deep = format!(
        "data: {{\"type\":\"response.output_text.delta\",\"delta\":{}{}}}",
        "[".repeat(200),
        "]".repeat(200)
    );
    let blocks = [
        "event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\",\"store\":false,\"output\":[]}}",
        "data: {\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\",\"store\":false},\"sequence_number\":1,\"type\":\"response.in_progress\"}",
        "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"content\":[]}}",
        RELAYED_TEXT_DELTA,
        "data: {\"content_index\":0,\"delta\":\" more\",\"item_id\":\"msg_1\",\"output_index\":0,\"type\":\"response.output_text.delta\"}",
        "event: response.output_item.done\ndata: {\"output_index\":0,\"item\":{\"id\":\"msg_1\",\"type\":\"message\",\"content\":[]}}",
        "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"msg_2\",\"type\":\"message\",\"content\":[]}}",
        "data: {\"type\":\"response.created\",\"type\":\"response.output_text.delta\",\"response\":{}}",
        "data: {\"type\":\"response\\u002ein_progress\",\"response\":{\"store\":false}}",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":1e400}",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"\\ud800\"}",
        deep.as_str(),
        "data: [\"response.created\"]",
        "data: not json",
        "data: [DONE]",
        ": keep-alive",
        "event: response.error\ndata: {\"type\":\"response.error\",\"error\":{\"message\":\"cut\"}}",
        "event: response.completed\ndata: {\"type\":\"response.completed\",\"sequence_number\":9,\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"store\":false,\"temperature\":0.7,\"output\":[]}}",
    ];
    let request = relayed_request();
    for stored in [true, false] {
        for cut in [false, true] {
            let mut together = StreamingResponseAccumulator::new();
            let mut apart = StreamingResponseAccumulator::new();
            for block in &blocks[..blocks.len() - usize::from(cut)] {
                let relayed = rewrite_and_record(
                    block,
                    &request,
                    Some("resp_prev"),
                    stored.then_some(&mut together),
                );
                let rewritten = rewrite_streaming_block(block, &request, Some("resp_prev"))
                    .map_or(Cow::Borrowed(*block), Cow::Owned);
                if stored {
                    apart.ingest_block(&rewritten);
                }
                assert_eq!(relayed, rewritten, "{block}");
            }
            assert_eq!(together.encountered_error(), apart.encountered_error());
            assert_eq!(
                together.into_final_response(),
                apart.into_final_response(),
                "stored={stored} cut={cut}"
            );
        }
    }
}
