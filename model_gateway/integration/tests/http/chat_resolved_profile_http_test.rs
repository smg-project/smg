#![expect(clippy::unwrap_used, reason = "test failures should panic")]

use std::sync::{Arc, Mutex};

use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        StatusCode,
    },
    response::Response,
    routing::post,
    Router,
};
use common::test_app::{create_test_app_context, create_test_app_with_context};
use openai_protocol::{
    model_card::ModelCard,
    profile::ProviderProfile,
    worker::{HealthCheckConfig, WorkerStatus},
};
use serde_json::{json, Value};
use smg::routers::{
    factory::router_ids, gateway::Gateway, grpc::backend_client::BasicWorkerBuilder,
    http::router::Router as HttpRouter,
};
use smg_worker::identity::basic::ConnectionMode;
use tokio::{net::TcpListener, task::JoinHandle};
use tower::ServiceExt;

use crate::common;

#[derive(Clone)]
struct RecordingState {
    bodies: Arc<Mutex<Vec<Value>>>,
}

struct MockChatUpstream {
    url: String,
    state: RecordingState,
    task: JoinHandle<()>,
}

impl Drop for MockChatUpstream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn handle_chat(State(state): State<RecordingState>, req: Request) -> Response {
    let body = to_bytes(req.into_body(), 1024 * 1024).await.unwrap();
    let parsed: Value = serde_json::from_slice(&body).unwrap();
    let model = parsed["model"].as_str().unwrap_or("unknown").to_string();
    state.bodies.lock().unwrap().push(parsed);
    let reply = json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }]
    })
    .to_string();
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, reply.len())
        .body(Body::from(reply))
        .unwrap()
}

#[expect(
    clippy::disallowed_methods,
    reason = "mock upstream task is aborted by MockChatUpstream::drop"
)]
async fn spawn_upstream() -> MockChatUpstream {
    let state = RecordingState {
        bodies: Arc::new(Mutex::new(Vec::new())),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(handle_chat))
        .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    MockChatUpstream { url, state, task }
}

async fn app_with_cards(entries: &[(&MockChatUpstream, ModelCard)]) -> Router {
    let context = create_test_app_context().await;
    for (upstream, card) in entries {
        let worker = BasicWorkerBuilder::new(&upstream.url)
            .connection_mode(ConnectionMode::Http)
            .status(WorkerStatus::Ready)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .model(card.clone())
            .build();
        context.worker_registry.register(Arc::new(worker)).unwrap();
    }
    let http_router = HttpRouter::new(&context).await.unwrap();
    let gateway = Arc::new(Gateway::new(context.worker_registry.clone()));
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(http_router));
    create_test_app_with_context(gateway, context)
}

async fn post_chat(app: &Router, payload: Value) -> (StatusCode, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn card_only_aliases_preserve_kimi_tools_minimax_root_and_deepseek_efforts() {
    let kimi_up = spawn_upstream().await;
    let minimax_up = spawn_upstream().await;
    let deepseek_up = spawn_upstream().await;
    let flash_up = spawn_upstream().await;
    let app = app_with_cards(&[
        (
            &kimi_up,
            ModelCard::new("moonshotai/Kimi-K3").with_alias("card-kimi"),
        ),
        (
            &minimax_up,
            ModelCard::new("MiniMax-M2").with_alias("card-minimax"),
        ),
        (
            &deepseek_up,
            ModelCard::new("deepseek-v4-pro").with_alias("glm-5.3"),
        ),
        (
            &flash_up,
            ModelCard::new("zai-org/GLM-5.3-Flash").with_alias("card-flash"),
        ),
    ])
    .await;

    let tool = json!([{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]);
    let (status, _) = post_chat(
        &app,
        json!({
            "model": "card-kimi",
            "messages": [
                {"role": "system", "content": "", "tools": tool},
                {"role": "user", "content": "hi"}
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = kimi_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], "moonshotai/Kimi-K3");
    assert_eq!(
        sent["messages"][0]["tools"][0]["function"]["name"],
        "lookup"
    );

    let (status, err) = post_chat(
        &app,
        json!({
            "model": "card-kimi",
            "messages": [{"role": "user", "content": "hi"}],
            "top_p": 0.8
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "top_p_not_allowed");
    assert!(kimi_up.state.bodies.lock().unwrap().is_empty());

    let (status, _) = post_chat(
        &app,
        json!({
            "model": "card-minimax",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "root", "content": "system rule"}
            ]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = minimax_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], "MiniMax-M2");
    assert_eq!(sent["messages"][0]["role"], "root");

    let (status, _) = post_chat(
        &app,
        json!({
            "model": "glm-5.3",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "ultra"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = deepseek_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], "deepseek-v4-pro");
    assert_eq!(sent["reasoning_effort"], "max");

    let (status, _) = post_chat(
        &app,
        json!({
            "model": "card-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "do_sample": false,
            "reasoning_effort": "minimal"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = flash_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], "zai-org/GLM-5.3-Flash");
    assert_eq!(sent["temperature"], 0.0);
    assert_eq!(sent["top_p"], 1.0);
    assert_eq!(sent["top_k"], 1);
    assert_eq!(sent["reasoning_effort"], "low");
}

#[tokio::test]
async fn empty_and_omitted_model_use_the_sole_model_profile_and_refuse_multi_model_fleets() {
    let kimi_up = spawn_upstream().await;
    let single_app = app_with_cards(&[(&kimi_up, ModelCard::new("moonshotai/Kimi-K3"))]).await;
    let tool = json!([{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]);

    for body in [
        json!({"model": "", "messages": [{"role": "system", "content": "", "tools": tool}, {"role": "user", "content": "hi"}]}),
        json!({"messages": [{"role": "system", "content": "", "tools": tool}, {"role": "user", "content": "hi"}]}),
    ] {
        let (status, _) = post_chat(&single_app, body).await;
        assert_eq!(status, StatusCode::OK);
        let sent = kimi_up.state.bodies.lock().unwrap().pop().unwrap();
        assert_eq!(sent["model"], "moonshotai/Kimi-K3");
        assert_eq!(sent["messages"][0]["tools"][0]["function"]["name"], "calc");
    }

    let (status, err) = post_chat(
        &single_app,
        json!({"model": "", "messages": [{"role": "user", "content": "hi"}], "top_p": 0.5}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err["error"]["code"], "top_p_not_allowed");

    let minimax_up = spawn_upstream().await;
    let minimax_app = app_with_cards(&[(&minimax_up, ModelCard::new("MiniMax-M2"))]).await;
    let (status, _) = post_chat(
        &minimax_app,
        json!({"model": "", "messages": [{"role": "root", "content": "rules"}, {"role": "user", "content": "hi"}]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = minimax_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], "MiniMax-M2");
    assert_eq!(sent["messages"][0]["role"], "root");

    let multi_app = app_with_cards(&[
        (&kimi_up, ModelCard::new("moonshotai/Kimi-K3")),
        (&minimax_up, ModelCard::new("MiniMax-M2")),
    ])
    .await;
    for body in [
        json!({"model": "", "messages": [{"role": "user", "content": "hi"}]}),
        json!({"messages": [{"role": "user", "content": "hi"}]}),
    ] {
        let (status, err) = post_chat(&multi_app, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(err["error"]["code"], "missing_required_parameter");
        assert_eq!(err["error"]["param"], "model");
    }
}

#[tokio::test]
async fn directly_served_model_ignores_a_shadowed_configured_alias_at_ingress_and_dispatch() {
    const DIRECT_GPT: &str = "http-shadow/gpt-5.4";
    const DIRECT_K31: &str = "http-shadow/kimi-k3.1";
    ProviderProfile::register_model_aliases([
        (DIRECT_GPT, "deepseek-v4-pro"),
        (DIRECT_K31, "moonshotai/Kimi-K3"),
    ]);

    let gpt_up = spawn_upstream().await;
    let k31_up = spawn_upstream().await;
    let app = app_with_cards(&[
        (&gpt_up, ModelCard::new(DIRECT_GPT)),
        (&k31_up, ModelCard::new(DIRECT_K31)),
    ])
    .await;

    let (status, _) = post_chat(
        &app,
        json!({
            "model": DIRECT_GPT,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "ultra"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = gpt_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], DIRECT_GPT);
    assert_eq!(sent["reasoning_effort"], "ultra");

    let (status, _) = post_chat(
        &app,
        json!({
            "model": DIRECT_K31,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "enabled", "effort": "medium"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let sent = k31_up.state.bodies.lock().unwrap().pop().unwrap();
    assert_eq!(sent["model"], DIRECT_K31);
}
