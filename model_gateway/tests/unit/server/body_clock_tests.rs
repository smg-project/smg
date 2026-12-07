//! The body clocks of the routes outside the typed group that read a whole
//! body: a body that stops is ended at the stall timeout, as on the typed
//! routes, on a plain route, on the upload route and on the WebRTC set-up
//! route alike; an upload that keeps arriving is read past the request
//! timeout.

use std::{convert::Infallible, sync::OnceLock};

use axum::{
    body::{to_bytes, Body, Bytes},
    http::{header::CONTENT_TYPE, StatusCode},
};
use futures::{stream, StreamExt};
use llm_tokenizer::registry::TokenizerRegistry;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use tower::ServiceExt;

use super::*;
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    middleware::body_timeout::{REQUEST_BODY_STALLED, REQUEST_BODY_TOO_LARGE},
    policies::PolicyRegistry,
    routers::{
        common::snapshot::WorkerRegistry, factory::router_ids, gateway::Gateway,
        http::router::Router as HttpRouter,
    },
    server::health::ProbeState,
};

/// The data routes of a gateway with no worker, no serving key and a stall
/// timeout of one second.
fn app() -> Router {
    app_with(
        RouterConfig::builder()
            .stream_body_stall_timeout_secs(1)
            .build_unchecked(),
    )
}

/// The data routes of a gateway with no worker and no serving key, under
/// `router_config`.
fn app_with(router_config: RouterConfig) -> Router {
    let context = context_of(router_config);
    let gateway = Gateway::new(context.worker_registry.clone());
    app_of(context, gateway)
}

/// The context of a gateway with no worker, under `router_config`.
fn context_of(router_config: RouterConfig) -> Arc<AppContext> {
    Arc::new(
        AppContext::builder()
            .client(http_client())
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .reasoning_parser_factory(None)
            .tool_parser_factory(None)
            .worker_registry(Arc::new(WorkerRegistry::new()))
            .policy_registry(Arc::new(PolicyRegistry::new(router_config.policy.clone())))
            .router_config(router_config)
            .response_storage(Arc::new(MemoryResponseStorage::new()))
            .conversation_storage(Arc::new(MemoryConversationStorage::new()))
            .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
            .worker_monitor(None)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::new(OnceLock::new()))
            .mcp_orchestrator(Arc::new(OnceLock::new()))
            .build()
            .expect("an app context"),
    )
}

/// The data routes of `context` with no serving key, `gateway` choosing the
/// router of each request.
fn app_of(context: Arc<AppContext>, gateway: Gateway) -> Router {
    let state = Arc::new(AppState {
        router: Arc::new(gateway),
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });
    build_app(
        state,
        AuthConfig::new(None),
        AuthConfig::new(None),
        None,
        1 << 20,
        vec![],
        vec![],
    )
    .expect("the routes build")
}

/// The routes of [`app`] with the HTTP router choosing the worker of each
/// request: it reads a WebRTC set-up body whole before it picks one.
async fn app_with_http_router() -> Router {
    let context = context_of(
        RouterConfig::builder()
            .stream_body_stall_timeout_secs(1)
            .build_unchecked(),
    );
    let gateway = Gateway::new(context.worker_registry.clone());
    let router = HttpRouter::new(&context).await.expect("the HTTP router");
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(router));
    app_of(context, gateway)
}

/// A POST to `path` whose body never sends a byte: the client keeps its
/// connection and stops.
fn stopped(path: &str, content_type: &str) -> Request {
    http::Request::post(path)
        .header(CONTENT_TYPE, content_type)
        .body(Body::from_stream(stream::pending::<
            Result<Bytes, Infallible>,
        >()))
        .expect("a request")
}

/// An upload that keeps arriving for six seconds, a piece every half second:
/// a form of one file part and no `model` field.
fn moving_upload() -> Request {
    let head = Bytes::from_static(
        b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n",
    );
    let pieces = std::iter::once(head)
        .chain(std::iter::repeat_n(Bytes::from_static(b"x"), 10))
        .chain(std::iter::once(Bytes::from_static(b"\r\n--b--\r\n")));
    let body = stream::iter(pieces).then(|piece| async move {
        tokio::time::sleep(Duration::from_millis(500)).await;
        Ok::<_, Infallible>(piece)
    });
    http::Request::post("/v1/audio/transcriptions")
        .header(CONTENT_TYPE, "multipart/form-data; boundary=b")
        .body(Body::from_stream(body))
        .expect("a request")
}

/// The answer of `app` to `request`; a panic where none comes within a bound
/// well past the stall timeout (on the paused clock).
async fn answer_of(app: Router, request: Request) -> Response {
    tokio::time::timeout(Duration::from_secs(60), app.oneshot(request))
        .await
        .expect("an answer within 60 s: a body clock ends the stopped read")
        .expect("the routes answer every request")
}

/// The answer of the routes with a stall timeout of one second to `request`.
async fn answer(request: Request) -> Response {
    answer_of(app(), request).await
}

async fn error_code(response: Response) -> String {
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("a JSON error");
    json["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

/// A body that stops on a plain route (here tokenize) is ended at the stall
/// timeout with the typed routes' answer.
#[tokio::test(start_paused = true)]
async fn a_stopped_body_on_a_plain_route_is_408_request_body_stalled() {
    let response = answer(stopped("/v1/tokenize", "application/json")).await;
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_STALLED);
}

/// So is an upload that stops on the upload route, under its stall clock.
#[tokio::test(start_paused = true)]
async fn a_stopped_upload_is_408_request_body_stalled() {
    let response = answer(stopped(
        "/v1/audio/transcriptions",
        "multipart/form-data; boundary=b",
    ))
    .await;
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_STALLED);
}

/// So is a WebRTC set-up that stops, where the router of the gateway (here
/// the HTTP router) reads the set-up body whole before it picks a worker.
#[tokio::test(start_paused = true)]
async fn a_stopped_webrtc_set_up_is_408_request_body_stalled() {
    let response = answer_of(
        app_with_http_router().await,
        stopped("/v1/realtime/calls", "application/sdp"),
    )
    .await;
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_STALLED);
}

/// A WebRTC set-up over the payload limit with no declared length is ended
/// with the payload limit's own answer: 413 `request_body_too_large`.
#[tokio::test(start_paused = true)]
async fn a_chunked_webrtc_set_up_over_the_payload_limit_is_413_request_body_too_large() {
    let pieces = std::iter::repeat_n(Bytes::from(vec![b'v'; 1 << 16]), 17);
    let request = http::Request::post("/v1/realtime/calls")
        .header(CONTENT_TYPE, "application/sdp")
        .body(Body::from_stream(stream::iter(
            pieces.map(Ok::<_, Infallible>),
        )))
        .expect("a request");
    let response = answer_of(app_with_http_router().await, request).await;
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(error_code(response).await, REQUEST_BODY_TOO_LARGE);
}

/// An upload that keeps arriving past the request timeout is read to its end
/// on the upload route, the stall clock alone holding it: the answer is the
/// form's own (its missing `model`), not 408 `request_body_timeout`.
#[tokio::test(start_paused = true)]
async fn a_moving_upload_is_read_past_the_request_timeout() {
    let router_config = RouterConfig::builder()
        .stream_body_stall_timeout_secs(1)
        .request_timeout_secs(2)
        .build_unchecked();
    let response = answer_of(app_with(router_config), moving_upload()).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(error_code(response).await, "missing_required_parameter");
}

/// An upload over the payload limit with no declared length keeps the upload
/// form's own answer under the stall clock: 400 `invalid_multipart`.
#[tokio::test(start_paused = true)]
async fn a_chunked_upload_over_the_payload_limit_keeps_400_invalid_multipart() {
    let head = Bytes::from_static(
        b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n",
    );
    let pieces = std::iter::once(head)
        .chain(std::iter::repeat_n(Bytes::from(vec![b'x'; 1 << 16]), 17))
        .chain(std::iter::once(Bytes::from_static(b"\r\n--b--\r\n")));
    let request = http::Request::post("/v1/audio/transcriptions")
        .header(CONTENT_TYPE, "multipart/form-data; boundary=b")
        .body(Body::from_stream(stream::iter(
            pieces.map(Ok::<_, Infallible>),
        )))
        .expect("a request");
    let response = answer(request).await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(error_code(response).await, "invalid_multipart");
}
