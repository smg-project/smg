//! Dropping the client's response body drops the relay's receiver. The relay must promptly
//! drop the upstream reqwest stream to close the worker connection and abort generation.
//! During a long prefill or a stall, the next chunk may never arrive.

use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    response::sse::{Event, Sse},
    routing::post,
    Json, Router as AxumRouter,
};
use futures_util::{stream, StreamExt};
use http_body_util::BodyExt;
use openai_protocol::{
    model_card::ModelCard,
    transcription::{AudioFile, TranscriptionRequest},
};
use serde_json::json;
use smg::{
    config::RouterConfig,
    routers::{
        grpc::backend_client::BasicWorkerBuilder, pd_router::PDRouter,
        router::Router as HttpRouter, RouterTrait,
    },
    tenant::{RouteRequestMeta, TenantKey},
};
use smg_worker::identity::basic::{Worker, WorkerType};
use tokio::{net::TcpListener, sync::oneshot, time::timeout};

use super::streaming_chat_request;
use crate::common::test_app::{create_test_app_context, create_test_app_context_with_config};

struct DropSignal(Option<oneshot::Sender<()>>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

/// Bound both response startup and the first chunk so a stalled relay cannot hang the tests.
const RELAY_STEP: Duration = Duration::from_secs(10);

/// The receiver signals when the server drops the stalled SSE body on disconnect.
#[expect(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
async fn spawn_stalling_upstream(send_first_chunk: bool) -> (String, oneshot::Receiver<()>) {
    let (dropped_tx, dropped_rx) = oneshot::channel();
    let signal = Arc::new(Mutex::new(Some(DropSignal(Some(dropped_tx)))));

    let handler = move || {
        let signal = Arc::clone(&signal);
        async move {
            let signal = signal.lock().unwrap().take();
            let head =
                send_first_chunk.then(|| Ok::<Event, Infallible>(Event::default().data("head")));
            // Keep `signal` in `map` for exactly the lifetime of the body stream.
            let body = stream::iter(head)
                .chain(stream::pending::<Result<Event, Infallible>>())
                .map(move |item| {
                    let _held = &signal;
                    item
                });
            Sse::new(body)
        }
    };

    let app = AxumRouter::new()
        .route("/v1/chat/completions", post(handler.clone()))
        .route("/v1/audio/transcriptions", post(handler));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    (format!("http://{addr}"), dropped_rx)
}

/// The router reads the prefill response before relaying the decode stream.
#[expect(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
async fn spawn_prompt_upstream() -> String {
    let app = AxumRouter::new().route(
        "/v1/chat/completions",
        post(|| async { Json(json!({"text": "", "meta_info": {}})) }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[expect(
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
fn port_of(url: &str) -> u16 {
    url.rsplit(':').next().unwrap().parse().unwrap()
}

/// A single-router HTTP gateway builds `PDRouter` only in prefill/decode mode. Grand Central
/// plans a pair in that mode and no pair in regular mode.
#[expect(
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
async fn pd_router_for(prefill_url: &str, decode_url: &str) -> PDRouter {
    let config = RouterConfig::builder()
        .prefill_decode_mode(vec![], vec![])
        .build_unchecked();
    let ctx = create_test_app_context_with_config(&config).await;
    let health = openai_protocol::worker::HealthCheckConfig {
        disable_health_check: true,
        ..Default::default()
    };
    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(prefill_url)
            .worker_type(WorkerType::Prefill)
            .bootstrap_port(Some(port_of(prefill_url)))
            .models(vec![ModelCard::new("mock-model")])
            .health_config(health.clone())
            .build(),
    );
    let decode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(decode_url)
            .worker_type(WorkerType::Decode)
            .models(vec![ModelCard::new("mock-model")])
            .health_config(health)
            .build(),
    );
    ctx.worker_registry.register(prefill);
    ctx.worker_registry.register(decode);
    PDRouter::new(&ctx).await.unwrap()
}

#[expect(
    clippy::unwrap_used,
    reason = "test infrastructure - panicking on failure is intentional"
)]
async fn http_router_for(upstream_url: &str) -> HttpRouter {
    let ctx = create_test_app_context().await;
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(upstream_url)
            .models(vec![ModelCard::new("mock-model")])
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    ctx.worker_registry.register(worker);
    HttpRouter::new(&ctx).await.unwrap()
}

fn tenant_meta() -> smg::middleware::TenantRequestMeta {
    RouteRequestMeta::new(TenantKey::from("test-tenant"))
}

#[tokio::test]
async fn chat_relay_closes_upstream_when_client_disconnects_during_prefill() {
    let (upstream_url, dropped_rx) = spawn_stalling_upstream(false).await;
    let router = http_router_for(&upstream_url).await;

    let response = timeout(
        RELAY_STEP,
        router.route_chat(
            None,
            &tenant_meta(),
            Arc::new(streaming_chat_request()),
            "mock-model",
        ),
    )
    .await
    .expect("no routed response within the bound: the relay never started");
    assert_eq!(response.status(), 200);

    drop(response);

    timeout(Duration::from_secs(5), dropped_rx)
        .await
        .expect("upstream response body was not dropped: relay did not notice client disconnect")
        .expect("drop signal sender vanished without firing");
}

/// The relay must detect disconnects even while waiting in `stream.next()`.
#[tokio::test]
async fn chat_relay_closes_upstream_when_client_disconnects_mid_stream() {
    let (upstream_url, mut dropped_rx) = spawn_stalling_upstream(true).await;
    let router = http_router_for(&upstream_url).await;

    let response = timeout(
        RELAY_STEP,
        router.route_chat(
            None,
            &tenant_meta(),
            Arc::new(streaming_chat_request()),
            "mock-model",
        ),
    )
    .await
    .expect("no routed response within the bound: the relay never started");
    assert_eq!(response.status(), 200);

    let mut body = response.into_body();
    let first = timeout(RELAY_STEP, body.frame())
        .await
        .expect("no first relayed chunk within the bound: the relay never streamed");
    assert!(
        matches!(first, Some(Ok(_))),
        "expected a first streamed chunk, got {first:?}"
    );

    assert!(
        dropped_rx.try_recv().is_err(),
        "upstream body dropped while the client was still connected"
    );

    drop(body);

    timeout(Duration::from_secs(5), dropped_rx)
        .await
        .expect("upstream response body was not dropped: relay did not notice client disconnect")
        .expect("drop signal sender vanished without firing");
}

/// Transcription also tracks stream outcomes, which must not delay upstream closure.
#[tokio::test]
async fn transcription_relay_closes_upstream_when_client_disconnects() {
    let (upstream_url, mut dropped_rx) = spawn_stalling_upstream(true).await;
    let router = http_router_for(&upstream_url).await;

    let request = TranscriptionRequest {
        model: "mock-model".to_string(),
        stream: Some(true),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: bytes::Bytes::from_static(b"not real audio"),
        file_name: "test.wav".to_string(),
        content_type: Some("audio/wav".to_string()),
    };

    let response = timeout(
        RELAY_STEP,
        router.route_audio_transcriptions(None, &tenant_meta(), &request, audio, "mock-model"),
    )
    .await
    .expect("no routed response within the bound: the relay never started");
    assert_eq!(response.status(), 200);

    let mut body = response.into_body();
    let first = timeout(RELAY_STEP, body.frame())
        .await
        .expect("no first relayed chunk within the bound: the relay never streamed");
    assert!(
        matches!(first, Some(Ok(_))),
        "expected a first streamed chunk, got {first:?}"
    );
    assert!(
        dropped_rx.try_recv().is_err(),
        "upstream body dropped while the client was still connected"
    );

    drop(body);

    timeout(Duration::from_secs(5), dropped_rx)
        .await
        .expect("upstream response body was not dropped: relay did not notice client disconnect")
        .expect("drop signal sender vanished without firing");
}

/// Prefill has answered, but decode has yet to send its first chunk.
#[tokio::test]
async fn pd_decode_relay_closes_upstream_when_client_disconnects_during_prefill() {
    let prefill_url = spawn_prompt_upstream().await;
    let (decode_url, dropped_rx) = spawn_stalling_upstream(false).await;
    let router = pd_router_for(&prefill_url, &decode_url).await;

    let response = timeout(
        RELAY_STEP,
        router.route_chat(
            None,
            &tenant_meta(),
            Arc::new(streaming_chat_request()),
            "mock-model",
        ),
    )
    .await
    .expect("no routed response within the bound: the relay never started");
    assert_eq!(response.status(), 200);

    drop(response);

    timeout(Duration::from_secs(5), dropped_rx)
        .await
        .expect("decode response body was not dropped: the decode relay did not notice the client disconnect")
        .expect("drop signal sender vanished without firing");
}
