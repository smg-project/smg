//! Per-request body-path decision (`--max-buffered-request-bytes`).
//!
//! An eligible request larger than the retry-buffer cap must flow to the
//! worker as a chunked stream, byte-for-byte; with retries disabled it must
//! stream at any size. Under the cap with retries enabled, without a
//! Content-Length, under a text-needing policy, or in a registry serving
//! more than one model, the buffered typed path (which re-serializes and
//! sends a Content-Length) must be used instead.

use std::sync::Arc;

use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{
        header::{CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE, TRANSFER_ENCODING},
        HeaderMap, StatusCode,
    },
    Json,
};
use futures_util::stream;
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg::{
    config::{PolicyConfig, RouterConfig},
    routers::grpc::backend_client::BasicWorkerBuilder,
};
use smg_worker::identity::basic::{Worker, WorkerType};
use tokio::sync::Mutex;
use tower::ServiceExt;

use crate::common::AppTestContext;

type Captured = Arc<Mutex<Vec<(HeaderMap, Bytes)>>>;

/// Loopback engine stub: captures every forwarded generate/chat request and
/// answers with canned JSON.
#[expect(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
async fn spawn_capture_worker() -> (String, Captured) {
    let captured: Captured = Arc::new(Mutex::new(Vec::new()));

    async fn capture(State(sink): State<Captured>, headers: HeaderMap, body: Bytes) -> Json<Value> {
        sink.lock().await.push((headers, body));
        Json(json!({"text": "ok"}))
    }

    let app = axum::Router::new()
        .route("/generate", axum::routing::post(capture))
        .route("/v1/chat/completions", axum::routing::post(capture))
        // Outsize axum's 2MB default so multi-MiB streamed forwards land.
        .layer(axum::extract::DefaultBodyLimit::max(256 * 1024 * 1024))
        .with_state(Arc::clone(&captured));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{addr}"), captured)
}

fn least_load_policy() -> PolicyConfig {
    PolicyConfig::LeastLoad {
        kv_pressure_weight: 0.15,
        mean_prefill_tokens: 1024,
        default_throughput: 2000.0,
    }
}

fn cache_aware_policy() -> PolicyConfig {
    PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
}

fn base_config(max_payload_size: usize) -> RouterConfig {
    RouterConfig::builder()
        .regular_mode(vec![])
        .host("127.0.0.1")
        .port(3002)
        .max_payload_size(max_payload_size)
        .request_timeout_secs(600)
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .build_unchecked()
}

/// App wired through the real `build_app` stack with the capture stub as the
/// only worker.
async fn streaming_app(
    policy: PolicyConfig,
    max_buffered_request_bytes: u64,
    max_payload_size: usize,
) -> (axum::Router, Captured, AppTestContext) {
    let mut config = base_config(max_payload_size);
    config.max_buffered_request_bytes = max_buffered_request_bytes;
    streaming_app_with_config(policy, config).await
}

async fn streaming_app_with_config(
    policy: PolicyConfig,
    mut config: RouterConfig,
) -> (axum::Router, Captured, AppTestContext) {
    let (worker_url, captured) = spawn_capture_worker().await;

    config.policy = policy;
    config.health_check.disable_health_check = true;

    let ctx = AppTestContext::new_with_config(config, vec![]).await;

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&worker_url)
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("mock-model")])
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    ctx.app_context.worker_registry.register(worker);

    let app = ctx.create_app();
    (app, captured, ctx)
}

#[expect(
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
fn generate_payload(text_len: usize) -> Vec<u8> {
    serde_json::to_vec(&json!({"text": "x".repeat(text_len), "stream": false})).unwrap()
}

#[expect(
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
fn chunked_json_request(uri: &str, payload: Vec<u8>, content_length: Option<u64>) -> Request<Body> {
    let chunks: Vec<Result<Bytes, std::io::Error>> = payload
        .chunks(1024)
        .map(|c| Ok(Bytes::copy_from_slice(c)))
        .collect();
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header(CONTENT_TYPE, "application/json");
    if let Some(len) = content_length {
        builder = builder.header(CONTENT_LENGTH, len);
    }
    builder
        .body(Body::from_stream(stream::iter(chunks)))
        .unwrap()
}

#[tokio::test]
async fn large_generate_body_streams_to_worker_chunked() {
    let (app, captured, ctx) = streaming_app(least_load_policy(), 1024, 64 * 1024 * 1024).await;
    let payload = generate_payload(16 * 1024);

    let req = chunked_json_request("/generate", payload.clone(), Some(payload.len() as u64));
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(parsed["text"], "ok");

    let captured = captured.lock().await;
    let (headers, body) = captured.first().unwrap();
    assert_eq!(
        body.as_ref(),
        payload.as_slice(),
        "streamed body must reach the worker byte-for-byte"
    );
    assert!(
        headers.get(CONTENT_LENGTH).is_none(),
        "streamed forward must not carry a Content-Length"
    );
    assert_eq!(
        headers.get(TRANSFER_ENCODING).and_then(|v| v.to_str().ok()),
        Some("chunked")
    );
    drop(captured);
    ctx.shutdown().await;
}

#[tokio::test]
async fn large_chat_body_streams_to_worker_chunked() {
    let (app, captured, ctx) = streaming_app(least_load_policy(), 1024, 64 * 1024 * 1024).await;
    let payload = serde_json::to_vec(&json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "y".repeat(16 * 1024)}]
    }))
    .unwrap();

    let req = chunked_json_request(
        "/v1/chat/completions",
        payload.clone(),
        Some(payload.len() as u64),
    );
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, body) = captured.first().unwrap();
    assert_eq!(body.as_ref(), payload.as_slice());
    assert!(headers.get(CONTENT_LENGTH).is_none());
    drop(captured);
    ctx.shutdown().await;
}

/// The buffered typed path re-serializes a chat request: one with tools and
/// `tool_choice: "none"` reaches the worker with both as sent, so an upstream
/// that renders the prompt itself declares the tools, as the engine's own
/// server does for such a request.
#[tokio::test]
async fn tool_choice_none_forwards_the_tools_to_the_worker() {
    let (app, captured, ctx) =
        streaming_app(least_load_policy(), 64 * 1024, 64 * 1024 * 1024).await;
    let payload = serde_json::to_vec(&json!({
        "model": "mock-model",
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "tool_choice": "none"
    }))
    .unwrap();

    let req = chunked_json_request(
        "/v1/chat/completions",
        payload.clone(),
        Some(payload.len() as u64),
    );
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, body) = captured.first().unwrap();
    assert!(
        headers.get(CONTENT_LENGTH).is_some(),
        "the buffered typed path re-serializes the request"
    );
    let forwarded: Value = serde_json::from_slice(body).unwrap();
    assert_eq!(forwarded["tool_choice"], json!("none"), "{forwarded}");
    assert_eq!(
        forwarded["tools"].as_array().map(Vec::len),
        Some(1),
        "the tools reach the upstream under none: {forwarded}"
    );
    assert_eq!(
        forwarded["tools"][0]["function"]["name"],
        json!("get_weather")
    );
    drop(captured);
    ctx.shutdown().await;
}

#[tokio::test]
async fn body_under_retry_buffer_cap_stays_buffered() {
    let (app, captured, ctx) =
        streaming_app(least_load_policy(), 64 * 1024, 64 * 1024 * 1024).await;
    let payload = generate_payload(64);

    let req = chunked_json_request("/generate", payload.clone(), Some(payload.len() as u64));
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, _) = captured.first().unwrap();
    assert!(
        headers.get(CONTENT_LENGTH).is_some(),
        "the buffered path sends a fixed-length body"
    );
    drop(captured);
    ctx.shutdown().await;
}

#[tokio::test]
async fn retries_disabled_streams_a_small_body() {
    let mut config = base_config(64 * 1024 * 1024);
    config.disable_retries = true;
    let (app, captured, ctx) = streaming_app_with_config(least_load_policy(), config).await;
    let payload = generate_payload(64);

    let req = chunked_json_request("/generate", payload.clone(), Some(payload.len() as u64));
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, body) = captured.first().unwrap();
    assert_eq!(body.as_ref(), payload.as_slice());
    assert!(
        headers.get(CONTENT_LENGTH).is_none(),
        "a pure-forward request must stream at any size"
    );
    drop(captured);
    ctx.shutdown().await;
}

/// `{"model":"mock-model","messages":[{"role":"user","content":"hi"}]}` as a
/// gzip stream (`gzip -9n`).
const CHAT_GZIP: &[u8] = &[
    0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0xca, 0xcd, 0x4f, 0x49,
    0xcd, 0x51, 0xb2, 0x52, 0xca, 0xcd, 0x4f, 0xce, 0xd6, 0x85, 0x70, 0x74, 0x94, 0x72, 0x53, 0x8b,
    0x8b, 0x13, 0xd3, 0x53, 0x8b, 0x95, 0xac, 0xa2, 0xab, 0x95, 0x8a, 0xf2, 0x73, 0x52, 0x95, 0xac,
    0x94, 0x4a, 0x8b, 0x53, 0x8b, 0x94, 0x74, 0x94, 0x92, 0xf3, 0xf3, 0x4a, 0x52, 0xf3, 0x4a, 0x94,
    0xac, 0x94, 0x32, 0x32, 0x95, 0x6a, 0x63, 0x6b, 0x01, 0x89, 0xf0, 0x71, 0x20, 0x42, 0x00, 0x00,
    0x00,
];

/// A body under `gzip` alone is one the JSON extractor decodes: on the road
/// that streams a plain body (a declared length, retries off) it takes the
/// buffered path and reaches the worker as the JSON it holds, with no
/// header of the coding. A body under any other `Content-Encoding`, which
/// the extractor refuses, streams as a plain body does: the worker is sent
/// the bytes as they came.
#[tokio::test]
async fn a_gzip_body_is_buffered_and_decoded_and_any_other_coding_streams_as_it_came() {
    let mut config = base_config(64 * 1024 * 1024);
    config.disable_retries = true;
    let (app, captured, ctx) = streaming_app_with_config(least_load_policy(), config).await;
    let coded = |codings: &[&'static str]| {
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(CONTENT_TYPE, "application/json")
            .header(CONTENT_LENGTH, CHAT_GZIP.len());
        for coding in codings {
            request = request.header(CONTENT_ENCODING, *coding);
        }
        request.body(Body::from(CHAT_GZIP)).unwrap()
    };

    for codings in [
        &["gzip"][..],
        &["x-gzip"][..],
        &["identity, gzip"][..],
        &["identity", "gzip"][..],
    ] {
        let resp = app.clone().oneshot(coded(codings)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{codings:?}");
        let captured = captured.lock().await;
        let (headers, body) = captured.last().unwrap();
        let sent: Value = serde_json::from_slice(body).unwrap_or_default();
        assert_eq!(
            sent["messages"][0]["content"], "hi",
            "{codings:?}: the worker is sent the JSON, not the gzip stream"
        );
        assert!(headers.get(CONTENT_ENCODING).is_none(), "{codings:?}");
    }

    for codings in [&["br"][..], &["gzip, br"][..], &["gzip", "gzip"][..]] {
        let resp = app.clone().oneshot(coded(codings)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{codings:?}");
        let captured = captured.lock().await;
        let (headers, body) = captured.last().unwrap();
        assert_eq!(
            body.as_ref(),
            CHAT_GZIP,
            "{codings:?}: the worker is sent the bytes as they came"
        );
        assert!(
            headers.get(CONTENT_LENGTH).is_none(),
            "{codings:?}: the body streamed"
        );
    }
    assert_eq!(captured.lock().await.len(), 7);
    ctx.shutdown().await;
}

#[tokio::test]
async fn routing_key_override_buffers_and_prefers_header_over_fresh_rids() {
    let (url_a, captured_a) = spawn_capture_worker().await;
    let (url_b, captured_b) = spawn_capture_worker().await;

    let mut config = base_config(64 * 1024 * 1024);
    config.disable_retries = true;
    config.policy = PolicyConfig::RoundRobin;
    config.routing_key_override.enabled = true;
    config.health_check.disable_health_check = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    for url in [&url_a, &url_b] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new("mock-model")])
                .health_config(openai_protocol::worker::HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        ctx.app_context.worker_registry.register(worker);
    }
    let app = ctx.create_app();

    let rids = [
        "request:group:59bc514bcf6d43a7b523563a1e9769a0",
        "request:group:9045ab50ac21477aa6b4f6bd29c475b0",
    ];
    for rid in rids {
        let payload = serde_json::to_vec(&json!({
            "input_ids": [1, 2, 3],
            "stream": false,
            "rid": rid,
        }))
        .unwrap();
        let mut req =
            chunked_json_request("/generate", payload.clone(), Some(payload.len() as u64));
        req.headers_mut()
            .insert("x-smg-routing-key", "conversation-42".parse().unwrap());
        req.headers_mut()
            .insert("x-smg-routing-tokens", "1,2,3".parse().unwrap());
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    let captured_a = captured_a.lock().await;
    let captured_b = captured_b.lock().await;
    assert!(
        matches!((captured_a.len(), captured_b.len()), (2, 0) | (0, 2)),
        "the conversation header must override fresh per-request IDs"
    );
    for ((headers, body), rid) in captured_a.iter().chain(captured_b.iter()).zip(rids) {
        assert!(
            headers.get(CONTENT_LENGTH).is_some(),
            "routing-key override must use the buffered typed path"
        );
        let body: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body["rid"].as_str(), Some(rid));
        assert_eq!(body["input_ids"], json!([1, 2, 3]));
    }
    drop(captured_a);
    drop(captured_b);
    ctx.shutdown().await;
}

#[tokio::test]
async fn default_config_buffers_small_and_streams_past_one_mib() {
    let (app, captured, ctx) =
        streaming_app_with_config(least_load_policy(), base_config(64 * 1024 * 1024)).await;

    let small = generate_payload(64);
    let req = chunked_json_request("/generate", small.clone(), Some(small.len() as u64));
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    {
        let captured = captured.lock().await;
        let (headers, _) = captured.first().unwrap();
        assert!(
            headers.get(CONTENT_LENGTH).is_some(),
            "a retryable body under the 1MiB default must buffer"
        );
    }

    let app = ctx.create_app();
    let large = generate_payload(2 * 1024 * 1024);
    let req = chunked_json_request("/generate", large.clone(), Some(large.len() as u64));
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, body) = captured.last().unwrap();
    assert_eq!(body.as_ref(), large.as_slice());
    assert!(
        headers.get(CONTENT_LENGTH).is_none(),
        "a body past the 1MiB default must stream and forfeit retries"
    );
    drop(captured);
    ctx.shutdown().await;
}

/// Streamed selection is content-blind, so a second model in the registry
/// must force the buffered typed path — which reads the model and lands the
/// request on the right worker even past the retry-buffer cap.
#[tokio::test]
async fn multi_model_registry_buffers_and_routes_to_the_right_model() {
    let (url_a, captured_a) = spawn_capture_worker().await;
    let (url_b, captured_b) = spawn_capture_worker().await;

    let mut config = base_config(64 * 1024 * 1024);
    config.policy = least_load_policy();
    config.health_check.disable_health_check = true;
    let ctx = AppTestContext::new_with_config(config, vec![]).await;
    for (url, model) in [(&url_a, "model-a"), (&url_b, "model-b")] {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .models(vec![ModelCard::new(model)])
                .health_config(openai_protocol::worker::HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        ctx.app_context.worker_registry.register(worker);
    }
    let app = ctx.create_app();

    let payload = serde_json::to_vec(&json!({
        "model": "model-b",
        "messages": [{"role": "user", "content": "y".repeat(2 * 1024 * 1024)}]
    }))
    .unwrap();
    let req = chunked_json_request(
        "/v1/chat/completions",
        payload.clone(),
        Some(payload.len() as u64),
    );
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    assert!(
        captured_a.lock().await.is_empty(),
        "model-a's worker must never see a model-b request"
    );
    let captured = captured_b.lock().await;
    let (headers, _) = captured.first().unwrap();
    assert!(
        headers.get(CONTENT_LENGTH).is_some(),
        "a multi-model registry must take the buffered typed path"
    );
    drop(captured);
    ctx.shutdown().await;
}

#[tokio::test]
async fn missing_content_length_stays_buffered() {
    let (app, captured, ctx) = streaming_app(least_load_policy(), 1024, 64 * 1024 * 1024).await;
    let payload = generate_payload(16 * 1024);

    let req = chunked_json_request("/generate", payload, None);
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, _) = captured.first().unwrap();
    assert!(headers.get(CONTENT_LENGTH).is_some());
    drop(captured);
    ctx.shutdown().await;
}

#[tokio::test]
async fn text_needing_policy_stays_buffered_past_the_cap() {
    let (app, captured, ctx) = streaming_app(cache_aware_policy(), 1024, 64 * 1024 * 1024).await;
    let payload = generate_payload(16 * 1024);

    let req = chunked_json_request("/generate", payload.clone(), Some(payload.len() as u64));
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let captured = captured.lock().await;
    let (headers, _) = captured.first().unwrap();
    assert!(
        headers.get(CONTENT_LENGTH).is_some(),
        "a text-needing policy must keep the buffered path"
    );
    drop(captured);
    ctx.shutdown().await;
}

#[tokio::test]
async fn oversized_streamed_body_is_rejected_with_413() {
    let (app, captured, ctx) = streaming_app(least_load_policy(), 1024, 4096).await;
    // The declared length passes the ingress check; the actual stream is far
    // larger, so the cap must trip while forwarding.
    let payload = generate_payload(64 * 1024);

    let req = chunked_json_request("/generate", payload, Some(2048));
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(
        resp.headers()
            .get("X-SMG-Error-Code")
            .and_then(|v| v.to_str().ok()),
        Some("request_body_too_large")
    );
    assert!(captured.lock().await.is_empty());
    ctx.shutdown().await;
}

/// Issue #10949: a chat request with a key its types do not model at each
/// nested object the issue names (an image's `min_pixels` and `max_pixels`,
/// a video's `max_frames`, an audio's `sample_rate`, a message's, a part's,
/// a tool's and a tool choice's vendor key). Streamed, it reaches the worker
/// as it came (the issue's workaround, `--max-buffered-request-bytes 0`);
/// buffered, the worker is sent the typed request as it is written back.
fn chat_with_nested_extensions() -> Value {
    json!({
        "model": "mock-model",
        "messages": [{
            "role": "user",
            "custom_message": {"k": "v"},
            "content": [
                {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64,iVBORw0KGgo=",
                    "detail": "high",
                    "min_pixels": 78400,
                    "max_pixels": 8028160
                }},
                {"type": "video_url", "video_url": {
                    "url": "https://example.com/clip.mp4",
                    "fps": 2.0,
                    "max_frames": 32
                }},
                {"type": "input_audio", "input_audio": {
                    "data": "UklGRg==",
                    "format": "wav",
                    "sample_rate": 16000
                }},
                {"type": "text", "text": "Describe the media.", "custom_part": 1}
            ]
        }],
        "tools": [{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
            "custom_tool": {"k": "v"}
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "get_weather", "custom_choice": true}
        },
        "max_tokens": 1,
        "stream": false
    })
}

/// The body the worker received for `chat_with_nested_extensions`, relayed
/// on the buffered path under `policy` with a retry buffer of
/// `max_buffered_request_bytes`.
#[expect(
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
async fn relay_buffered_chat_with_nested_extensions(
    policy: PolicyConfig,
    max_buffered_request_bytes: u64,
) -> Value {
    let (app, captured, ctx) =
        streaming_app(policy, max_buffered_request_bytes, 64 * 1024 * 1024).await;
    let payload = serde_json::to_vec(&chat_with_nested_extensions()).unwrap();

    let req = chunked_json_request(
        "/v1/chat/completions",
        payload.clone(),
        Some(payload.len() as u64),
    );
    let resp = app.oneshot(req).await.unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let (headers, body) = captured.lock().await.first().cloned().unwrap();
    assert!(
        headers.get(CONTENT_LENGTH).is_some(),
        "the request must take the buffered path"
    );
    ctx.shutdown().await;
    serde_json::from_slice(&body).unwrap()
}

/// The places of `chat_with_nested_extensions` whose value the worker
/// received dropped or changed.
fn changed_nested_extensions(forwarded: &Value) -> Vec<&'static str> {
    let sent = chat_with_nested_extensions();
    [
        "/messages/0/custom_message",
        "/messages/0/content/0/image_url",
        "/messages/0/content/1/video_url",
        "/messages/0/content/2/input_audio",
        "/messages/0/content/3/custom_part",
        "/tools/0",
        "/tool_choice",
    ]
    .into_iter()
    .filter(|path| forwarded.pointer(path) != sent.pointer(path))
    .collect()
}

/// A policy that reads the request's text keeps the body here at any size,
/// and the typed request it reads is what the worker is sent: the nested
/// objects must reach it whole.
#[tokio::test]
async fn a_text_needing_policy_forwards_the_nested_extension_fields() {
    let forwarded = relay_buffered_chat_with_nested_extensions(cache_aware_policy(), 0).await;
    assert_eq!(
        changed_nested_extensions(&forwarded),
        Vec::<&str>::new(),
        "{forwarded}"
    );
}

/// Under a policy that reads no text, a body under the retry buffer is kept
/// here so it can be sent again: the default configuration's path for a
/// small request.
#[tokio::test]
async fn a_body_kept_for_retry_forwards_the_nested_extension_fields() {
    let forwarded =
        relay_buffered_chat_with_nested_extensions(PolicyConfig::RoundRobin, 64 * 1024).await;
    assert_eq!(
        changed_nested_extensions(&forwarded),
        Vec::<&str>::new(),
        "{forwarded}"
    );
}
