//! Recorded Responses API gateway contract cases not covered by other tests:
//! - SSE `event:` framing, contiguous 0-based `sequence_number`, 9-event text
//!   lifecycle order, and `resp_`/`msg_` id continuity against
//!   `https://developers.openai.com/api/reference/resources/responses/streaming-events`
//!   (read 2026-12-28).
//! - `POST /v1/responses/{id}/cancel` state transitions and refusals plus repeat
//!   `DELETE /v1/responses/{id}` 404 against
//!   `https://developers.openai.com/api/reference/resources/responses/methods/{cancel,delete}`
//!   (read 2026-12-28).

use std::sync::Arc;

use axum::{
    body::{to_bytes, Body},
    http::{header::CONTENT_TYPE, Method, Request, StatusCode},
    Router,
};
use llm_tokenizer::traits::Tokenizer;
use serde_json::{json, Value};
use smg::{
    app_context::AppContext,
    config::{RouterConfig, RoutingMode},
};
use smg_data_connector::{ResponseId, StoredResponse};
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::net::TcpListener;
use tower::ServiceExt;

use crate::common::{
    self,
    grpc_harness::{
        grpc_router, grpc_router_config, grpc_test_context_with_tokenizer, grpc_workers,
    },
    scripted_tokenizer::ScriptedTokenizer,
    scripted_worker::ScriptedWorker,
};

const STREAM_MODEL: &str = "responses-recorded-stream-model";

fn regular_grpc_config() -> RouterConfig {
    let mut config = grpc_router_config()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .random_policy()
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config
}

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
async fn call_json(app: &Router, method: Method, uri: &str) -> (StatusCode, Value) {
    let request = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .expect("build request");
    let response = app.clone().oneshot(request).await.expect("oneshot request");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read response body");
    let body: Value = serde_json::from_slice(&bytes).expect("response body is JSON");
    (status, body)
}

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
async fn seed_response(context: &AppContext, id: &str, status: &str, background: bool) {
    let mut stored = StoredResponse::new(None);
    stored.id = ResponseId::from(id);
    stored.input = json!([]);
    stored.raw_response = json!({
        "id": id,
        "object": "response",
        "created_at": 1_700_000_000,
        "status": status,
        "background": background,
        "model": "gpt-5.4",
        "output": []
    });
    context
        .response_storage
        .store_response(stored)
        .await
        .expect("seed stored response");
}

#[expect(
    clippy::disallowed_methods,
    reason = "scripted worker is aborted when the test completes or its runtime drops"
)]
#[tokio::test]
async fn responses_stream_emits_documented_events_in_order_with_typed_ids() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let port = listener.local_addr().expect("local addr").port();
    let engine = tokio::spawn(
        ScriptedWorker {
            output_tokens: 3,
            finish_reasons: vec!["stop"],
            generation: Default::default(),
            requests: Default::default(),
        }
        .serve(listener),
    );

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(ScriptedTokenizer::from_chunks(vec![
        "Hello".to_string(),
        " world!".to_string(),
    ]));
    let context =
        grpc_test_context_with_tokenizer(regular_grpc_config(), STREAM_MODEL, tokenizer).await;
    let workers = grpc_workers(
        &[(port, WorkerType::Regular)],
        RuntimeType::TokenSpeed,
        STREAM_MODEL,
    );
    let router = grpc_router(&context, workers).await;
    let app = common::test_app::create_test_app_with_context(Arc::from(router), context);

    let payload = json!({"model": STREAM_MODEL, "input": "Hello", "stream": true});
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .expect("build stream request");

    let response = app.clone().oneshot(request).await.expect("stream response");
    assert_eq!(response.status(), StatusCode::OK);
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.starts_with("text/event-stream"),
        "expected text/event-stream, got {content_type}"
    );

    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read SSE stream");
    let raw_stream = std::str::from_utf8(&bytes).expect("SSE stream is UTF-8");
    assert!(
        !raw_stream.contains("data: [DONE]"),
        "Responses SSE stream ends with a JSON terminal event, not [DONE]: {raw_stream}"
    );

    let mut events = Vec::new();
    let mut pending_event: Option<&str> = None;
    for line in raw_stream.lines() {
        if let Some(event_name) = line.strip_prefix("event: ") {
            pending_event = Some(event_name);
        } else if let Some(data) = line.strip_prefix("data: ") {
            let event: Value =
                serde_json::from_str(data).expect("every SSE data frame is valid JSON");
            let event_name = pending_event
                .take()
                .expect("every SSE data frame has a preceding event: header");
            assert_eq!(
                event["type"].as_str(),
                Some(event_name),
                "SSE event header must match data.type: {event}"
            );
            events.push(event);
        }
    }
    assert!(!events.is_empty(), "expected at least one SSE event");

    for (expected_seq, event) in events.iter().enumerate() {
        assert_eq!(
            event["sequence_number"].as_u64(),
            Some(expected_seq as u64),
            "sequence_number must start at 0 and increment by 1: {event}"
        );
    }

    let mut collapsed_types: Vec<&str> = Vec::new();
    for event in &events {
        let kind = event["type"].as_str().expect("string event type");
        if collapsed_types.last() != Some(&kind) {
            collapsed_types.push(kind);
        }
    }
    assert_eq!(
        collapsed_types,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
        "unexpected Responses stream event order: {events:?}"
    );

    let response_id = events[0]["response"]["id"].as_str().expect("response.id");
    assert!(response_id.starts_with("resp_"), "{response_id}");
    assert_eq!(events[0]["response"]["status"], "in_progress");

    let item_id = events[2]["item"]["id"].as_str().expect("item.id");
    assert!(item_id.starts_with("msg_"), "{item_id}");
    assert_eq!(events[2]["item"]["type"], "message");

    for event in &events[3..events.len() - 1] {
        let carried_id = match event["type"].as_str() {
            Some("response.output_item.done") => event["item"]["id"].as_str(),
            _ => event["item_id"].as_str(),
        };
        assert_eq!(carried_id, Some(item_id), "{event}");
    }

    let completed = events.last().expect("terminal event");
    assert_eq!(completed["response"]["id"], response_id);
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["output"][0]["id"], item_id);
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "Hello world!"
    );
    engine.abort();
}

#[tokio::test]
async fn responses_cancel_state_machine_and_repeat_delete_hold_documented_codes() {
    let context = common::create_test_context(regular_grpc_config()).await;
    let router = grpc_router(&context, vec![]).await;
    let app = common::test_app::create_test_app_with_context(Arc::from(router), context.clone());

    seed_response(&context, "resp_done", "completed", false).await;
    seed_response(&context, "resp_bg_queued", "queued", true).await;
    seed_response(&context, "resp_bg_cancelled", "cancelled", true).await;
    seed_response(&context, "resp_failed", "failed", true).await;
    seed_response(&context, "resp_fg_running", "in_progress", false).await;

    for (uri, expected_id) in [
        ("/v1/responses/resp_bg_queued/cancel", "resp_bg_queued"),
        (
            "/v1/responses/resp_bg_cancelled/cancel",
            "resp_bg_cancelled",
        ),
    ] {
        let (status, body) = call_json(&app, Method::POST, uri).await;
        assert_eq!(status, StatusCode::OK, "{uri}: {body}");
        assert_eq!(body["id"], expected_id, "{uri}: {body}");
        assert_eq!(body["status"], "cancelled", "{uri}: {body}");
    }

    for (uri, expected_code) in [
        (
            "/v1/responses/resp_done/cancel",
            "response_already_completed",
        ),
        (
            "/v1/responses/resp_failed/cancel",
            "response_already_failed",
        ),
        (
            "/v1/responses/resp_fg_running/cancel",
            "cancellation_not_supported",
        ),
    ] {
        let (status, body) = call_json(&app, Method::POST, uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
        assert_eq!(
            body["error"]["type"], "invalid_request_error",
            "{uri}: {body}"
        );
        assert_eq!(body["error"]["code"], expected_code, "{uri}: {body}");
    }

    let (status, _) = call_json(&app, Method::DELETE, "/v1/responses/resp_done").await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = call_json(&app, Method::DELETE, "/v1/responses/resp_done").await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
    assert_eq!(body["error"]["code"], "not_found", "{body}");
}
