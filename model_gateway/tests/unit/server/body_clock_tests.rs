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

fn app() -> Router {
    app_with(
        RouterConfig::builder()
            .stream_body_stall_timeout_secs(1)
            .build_unchecked(),
    )
}

fn app_with(router_config: RouterConfig) -> Router {
    let context = context_of(router_config);
    let gateway = Gateway::new(context.worker_registry.clone());
    app_of(context, gateway)
}

fn context_of(router_config: RouterConfig) -> Arc<AppContext> {
    Arc::new(
        AppContext::builder()
            .client(http_client())
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .worker_registry(Arc::new(WorkerRegistry::new()))
            .policy_registry(Arc::new(PolicyRegistry::new(router_config.policy.clone())))
            .router_config(router_config)
            .response_storage(Arc::new(MemoryResponseStorage::new()))
            .conversation_storage(Arc::new(MemoryConversationStorage::new()))
            .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
            .worker_monitor(None)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::default())
            .mcp_orchestrator(Arc::new(OnceLock::new()))
            .build()
            .expect("an app context"),
    )
}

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

fn stopped(path: &str, content_type: &str) -> Request {
    http::Request::post(path)
        .header(CONTENT_TYPE, content_type)
        .body(Body::from_stream(stream::pending::<
            Result<Bytes, Infallible>,
        >()))
        .expect("a request")
}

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

async fn answer_of(app: Router, request: Request) -> Response {
    tokio::time::timeout(Duration::from_secs(60), app.oneshot(request))
        .await
        .expect("an answer within 60 s: a body clock ends the stopped read")
        .expect("the routes answer every request")
}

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

#[tokio::test(start_paused = true)]
async fn a_stopped_body_on_a_plain_route_is_408_request_body_stalled() {
    let response = answer(stopped("/v1/tokenize", "application/json")).await;
    assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
    assert_eq!(error_code(response).await, REQUEST_BODY_STALLED);
}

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

#[tokio::test]
async fn v1_responses_allows_none_for_glm53_card_alias_targeting_deepseek_and_refuses_glm53_with_param(
) {
    use openai_protocol::{model_card::ModelCard, worker::WorkerType};
    use serde_json::{json, Value};
    use smg_worker::test_support::no_health_check;

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let captured = Arc::new(parking_lot::Mutex::new(Vec::<Value>::new()));
    let seen = Arc::clone(&captured);
    let upstream = Router::new().route(
        "/v1/responses",
        post(move |Json(payload): Json<Value>| {
            let seen = Arc::clone(&seen);
            async move {
                seen.lock().push(payload);
                (
                    StatusCode::OK,
                    [(CONTENT_TYPE, "application/json")],
                    json!({
                        "id": "resp_v1_alias",
                        "object": "response",
                        "status": "completed",
                        "output": []
                    })
                    .to_string(),
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    spawn(async move {
        axum::serve(listener, upstream).await.unwrap();
    });

    let context = context_of(RouterConfig::default());
    let worker = BasicWorkerBuilder::new(format!("http://{addr}"))
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .models(vec![
            ModelCard::new("deepseek-v4-pro").with_alias("zai-org/GLM-5.3"),
            ModelCard::new("zai-org/GLM-5.3-Flash").with_alias("glm53-http-ingress-alias"),
        ])
        .build();
    context.worker_registry.register(Arc::new(worker));

    let gateway = Gateway::new(context.worker_registry.clone());
    let router = HttpRouter::new(&context).await.expect("http router");
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(router));
    let app = app_of(context, gateway);

    let allowed = app
        .clone()
        .oneshot(
            http::Request::post("/v1/responses")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": "zai-org/GLM-5.3",
                        "input": "hi",
                        "reasoning": {"effort": "none"}
                    })
                    .to_string(),
                ))
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(allowed.status(), StatusCode::OK);

    for model in ["zai-org/GLM-5.3-Flash", "glm53-http-ingress-alias"] {
        let refused = app
            .clone()
            .oneshot(
                http::Request::post("/v1/responses")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": model,
                            "input": "hi",
                            "reasoning": {"effort": "none"}
                        })
                        .to_string(),
                    ))
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST, "{model}");
        let bytes = to_bytes(refused.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["error"]["code"], "reasoning_effort_not_allowed",
            "{model}: {body}"
        );
        assert_eq!(
            body["error"]["param"], "reasoning.effort",
            "{model}: {body}"
        );
    }

    let seen = captured.lock();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0]["model"], "deepseek-v4-pro");
    assert_eq!(seen[0]["reasoning"]["effort"], "none");
}
