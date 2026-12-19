//! Dispatch wait starts at request entry. The after-body metric subtracts only time spent waiting
//! for the client during the body read. Both include admission, whether the route reads after
//! admission or an attached WASM request hook reads first.
//! Chat cases must share `chat_response_row` with the stream cut test. It measures exact deltas
//! on the same 200 counter with no test-specific label. Transcription leaves that row alone.
//! Any case may be first in the process. Install the recorder before requests to avoid losing data.

use std::{convert::Infallible, str::FromStr, sync::Arc, time::Duration};

use axum::{
    body::{Body, Bytes},
    http::{header::CONTENT_TYPE, Request},
};
use futures::{stream, StreamExt};
use http_body_util::BodyExt;
use llm_tokenizer::{
    traits::{MediaHandling, RendererCapabilities},
    MockTokenizer,
};
use metrics_exporter_prometheus::PrometheusHandle;
use serde_json::json;
use serial_test::serial;
use smg::{
    app_context::AppContext,
    wasm::module::{MiddlewareAttachPoint, WasmModule, WasmModuleAttachPoint, WasmModuleMeta},
};
use smg_test_harness::grpc_harness::{grpc_router_config, serve_canned_worker, Canned};
use tower::ServiceExt;
use uuid::Uuid;
use wasm_encoder::{Component, Module, ModuleSection, TypeSection};

use super::stream_cut_response_test::{
    gateway_app, gateway_app_over, gateway_app_with, MockEngine,
};
use crate::metrics::recorder;

/// No other test in this binary records waits for this model.
const MODEL: &str = "dispatch-wait-after-body-test-model";
const HOOKED_MODEL: &str = "dispatch-wait-with-a-request-hook-model";
const UNHOOKED_MODEL: &str = "dispatch-wait-without-a-request-hook-model";
/// The upload pause should dwarf the gateway's work after the body arrives.
const PAUSE: Duration = Duration::from_millis(1500);
const HELD: Duration = Duration::from_millis(1000);
const DISPATCH_WAIT: &str = "smg_router_dispatch_wait_seconds";
const DISPATCH_WAIT_AFTER_BODY: &str = "smg_router_dispatch_wait_after_body_seconds";
const ADMISSION_QUEUE_DEPTH: &str = "smg_admission_queue_depth";

fn sample<T: FromStr>(rendered: &str, family: &str, field: &str, model: &str) -> Option<T> {
    let prefix = format!("{family}_{field}{{");
    rendered
        .lines()
        .find(|line| line.starts_with(&prefix) && line.contains(model))
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

/// The seconds and the observations `family` holds under `model`.
#[expect(
    clippy::expect_used,
    reason = "test helper: a family with no series for the answer fails the test"
)]
fn waited(rendered: &str, family: &str, model: &str) -> (f64, u64) {
    let seconds = sample(rendered, family, "sum", model).expect("the family's sum for the answer");
    let observations =
        sample(rendered, family, "count", model).expect("the family's count for the answer");
    (seconds, observations)
}

/// Only the held-permit test queues requests in this binary, so it can use the shared gauge.
fn queued(rendered: &str) -> Option<f64> {
    rendered
        .lines()
        .find_map(|line| line.strip_prefix(ADMISSION_QUEUE_DEPTH)?.strip_prefix(' '))
        .and_then(|value| value.parse().ok())
}

fn chat_of(model: &str) -> Bytes {
    Bytes::from(
        json!({
            "model": model,
            "messages": [{"role": "user", "content": "count to twenty"}],
            "max_tokens": 16
        })
        .to_string(),
    )
}

async fn answered(app: axum::Router, body: Body) -> u16 {
    sent(app, "/v1/chat/completions", "application/json", body).await
}

/// Returns the status after draining the response.
#[expect(clippy::expect_used, reason = "test helper")]
async fn sent(app: axum::Router, path: &str, content_type: &str, body: Body) -> u16 {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header(CONTENT_TYPE, content_type)
        .body(body)
        .expect("request");
    let response = app.oneshot(request).await.expect("response");
    let status = response.status().as_u16();
    tokio::time::timeout(Duration::from_secs(30), response.into_body().collect())
        .await
        .expect("the answer ends within its budget")
        .expect("the body");
    status
}

async fn chat_with_a_slow_body(app: &axum::Router) -> u16 {
    answered(app.clone(), in_two_parts(chat_of(MODEL))).await
}

fn in_two_parts(whole: Bytes) -> Body {
    let mut head = whole;
    let tail = head.split_off(head.len() / 2);
    let parts =
        stream::iter([(Duration::ZERO, head), (PAUSE, tail)]).then(|(pause, part)| async move {
            tokio::time::sleep(pause).await;
            Ok::<_, Infallible>(part)
        });
    Body::from_stream(parts)
}

/// A valid component without exports exercises the hook's body read without changing the request.
#[expect(clippy::expect_used, reason = "test helper")]
fn attach_an_inert_module(context: &AppContext) {
    let mut module = Module::new();
    module.section(&TypeSection::new());
    let mut component = Component::new();
    component.section(&ModuleSection(&module));
    let bytes = component.as_slice().to_vec();
    context
        .wasm_manager
        .as_ref()
        .expect("a configuration with wasm enabled gives the context a module manager")
        .register_module_internal(WasmModule {
            module_uuid: Uuid::now_v7(),
            module_meta: WasmModuleMeta {
                name: "inert".to_string(),
                file_path: String::new(),
                sha256_hash: [0; 32],
                size_bytes: bytes.len() as u64,
                created_at: 0,
                last_accessed_at: 0,
                access_count: 0,
                attach_points: vec![WasmModuleAttachPoint::Middleware(
                    MiddlewareAttachPoint::OnRequest,
                )],
                wasm_bytes: Arc::new(bytes),
            },
        })
        .expect("the inert module registers");
}

/// Returns dispatch and after-body waits in seconds. WASM stays enabled in both cases.
/// The body is complete at entry, so its read needs no wait for the client.
#[expect(
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "test helper: the request's task is awaited before the helper returns"
)]
async fn waits_behind_a_held_permit(
    handle: &PrometheusHandle,
    model: &str,
    hooked: bool,
) -> (f64, f64) {
    let engine = MockEngine::start(model).await;
    let config = grpc_router_config()
        .enable_wasm(true)
        .max_concurrent_requests(1);
    let (app, context) = gateway_app_over(config, engine.port, model).await;
    if hooked {
        attach_an_inert_module(&context);
    }
    let permits = context
        .rate_limiter
        .clone()
        .expect("a bound on the requests in flight gives the context its permits");
    permits
        .try_acquire(1.0)
        .expect("the one permit is free ahead of the request");

    let answer = tokio::spawn(answered(app, Body::from(chat_of(model))));
    // Start `HELD` only once the gauge shows the request waiting for the sole permit.
    let asked = tokio::time::Instant::now();
    while !queued(&handle.render()).is_some_and(|depth| depth >= 1.0) {
        assert!(
            !answer.is_finished(),
            "{model}: the request was answered without a wait for the permit"
        );
        assert!(
            asked.elapsed() < Duration::from_secs(30),
            "{model}: the request neither waits for the permit nor is answered"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    tokio::time::sleep(HELD).await;
    permits.return_tokens(1.0);
    assert_eq!(answer.await.expect("the request's task"), 200);

    let rendered = handle.render();
    let (wait, waits) = waited(&rendered, DISPATCH_WAIT, model);
    let (after_body, after_bodies) = waited(&rendered, DISPATCH_WAIT_AFTER_BODY, model);
    assert_eq!(
        (waits, after_bodies),
        (1, 1),
        "{model}: the one answer is observed once in each family"
    );
    engine.stop().await;
    (wait, after_body)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial(chat_response_row)]
async fn a_slow_upload_is_in_the_dispatch_wait_and_not_in_the_wait_after_the_body() {
    let handle = recorder();
    let engine = MockEngine::start(MODEL).await;
    let app = gateway_app(engine.port, MODEL).await;

    assert_eq!(chat_with_a_slow_body(&app).await, 200);

    let rendered = handle.render();
    let (wait, waits) = waited(&rendered, DISPATCH_WAIT, MODEL);
    let (after_body, after_bodies) = waited(&rendered, DISPATCH_WAIT_AFTER_BODY, MODEL);
    assert_eq!(
        (waits, after_bodies),
        (1, 1),
        "the one answer is observed once in each family"
    );
    let pause = PAUSE.as_secs_f64();
    assert!(
        wait >= pause,
        "the dispatch wait ({wait} s) counts from the request's entry and holds the upload's pause"
    );
    assert!(
        wait - after_body >= pause,
        "the wait without the upload ({after_body} s) leaves the upload's pause to \
         the dispatch wait ({wait} s)"
    );

    engine.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[serial(chat_response_row)]
async fn a_wait_for_a_permit_is_in_both_waits_with_no_module_and_behind_a_request_hook() {
    let handle = recorder();
    let held = HELD.as_secs_f64();

    let (wait, after_body) = waits_behind_a_held_permit(&handle, UNHOOKED_MODEL, false).await;
    assert!(
        after_body >= held,
        "without a module the route reads the body behind admission, and the wait for the \
         permit is in the wait without the upload ({after_body} s) as it is in the dispatch \
         wait ({wait} s)"
    );

    let (wait, after_body) = waits_behind_a_held_permit(&handle, HOOKED_MODEL, true).await;
    assert!(
        after_body >= held,
        "with a module the request hook reads the body ahead of admission, and the wait for \
         the permit is in the wait without the upload ({after_body} s) as it is in the \
         dispatch wait ({wait} s)"
    );
}

/// Transcription recognizes this tenant rate limit fixture's model ID.
/// No other test in this binary records waits for it.
const UPLOAD_MODEL: &str = "qwen3-asr-tenant-rl-test-model";
const BOUNDARY: &str = "dispatch-wait-after-body-upload";

fn upload_of() -> Bytes {
    let field = |name: &str, value: &str| {
        format!(
            "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        )
    };
    Bytes::from(
        [
            field("model", UPLOAD_MODEL),
            field("prompt", "Hello world"),
            format!(
                "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
                 filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\nnot real audio\r\n\
                 --{BOUNDARY}--\r\n"
            ),
        ]
        .concat(),
    )
}

/// Transcription measures upload time even without a body deadline.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_slow_multipart_upload_is_in_the_dispatch_wait_and_not_in_the_wait_after_the_body() {
    let handle = recorder();
    let port = serve_canned_worker(Canned {
        model: UPLOAD_MODEL,
        gen_delay: Duration::ZERO,
        output_tokens: 4,
    })
    .await;
    // For this audio turn, template text skips media processing. The canned worker answers with
    // IDs from 100 up, so naming them makes the transcript text.
    let tokenizer = MockTokenizer::new()
        .with_renderer_capabilities(RendererCapabilities {
            media_handling: MediaHandling::TemplateText,
            ..RendererCapabilities::default()
        })
        .with_tokens(&[
            ("spoken", 100),
            ("words", 101),
            ("heard", 102),
            ("here", 103),
        ]);
    let (app, _context) = gateway_app_with(
        grpc_router_config(),
        port,
        UPLOAD_MODEL,
        Arc::new(tokenizer),
    )
    .await;

    let status = sent(
        app,
        "/v1/audio/transcriptions",
        &format!("multipart/form-data; boundary={BOUNDARY}"),
        in_two_parts(upload_of()),
    )
    .await;
    assert_eq!(status, 200);

    let rendered = handle.render();
    let (wait, waits) = waited(&rendered, DISPATCH_WAIT, UPLOAD_MODEL);
    let (after_body, after_bodies) = waited(&rendered, DISPATCH_WAIT_AFTER_BODY, UPLOAD_MODEL);
    assert_eq!(
        (waits, after_bodies),
        (1, 1),
        "the one answer is observed once in each family"
    );
    let pause = PAUSE.as_secs_f64();
    assert!(
        wait >= pause,
        "the dispatch wait ({wait} s) counts from the request's entry and holds the upload's pause"
    );
    assert!(
        wait - after_body >= pause,
        "the wait without the upload ({after_body} s) leaves the upload's pause to \
         the dispatch wait ({wait} s)"
    );
}
