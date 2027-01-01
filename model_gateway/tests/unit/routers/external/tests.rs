use std::sync::Mutex;

use axum::{http::StatusCode, response::IntoResponse};
use serde_json::{json, Value};
use smg_external_router::spec_for_provider;

use super::*;
use crate::{
    middleware::{RouteRequestMeta, TenantKey},
    routers::{common::placement::tests::placing, grpc::backend_client::BasicWorkerBuilder},
};

mod spec_rate_limits;

#[derive(Debug, Default)]
struct RecordingProvider {
    posted: Mutex<Option<Value>>,
}

#[async_trait]
impl ExternalRouter for RecordingProvider {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "stub"
    }

    async fn route_messages(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        body: CreateMessageRequest,
        _model_id: &str,
    ) -> Response {
        let posted = serde_json::to_value(&body).expect("a request serializes");
        *self.posted.lock().expect("the recorder") = Some(posted);
        StatusCode::OK.into_response()
    }
}

/// A provider refuses the unknown `rid` field, so a Messages request must reach it without the
/// gateway's `rid`.
#[tokio::test]
async fn a_provider_gets_no_rid() {
    let provider = Arc::new(RecordingProvider::default());
    let adapter = ExternalRouterAdapter {
        spec: spec_for_provider(None).expect("the OpenAI-compatible spec"),
        inner: provider.clone(),
        rate_limit_manager: None,
        worker_registry: Arc::new(WorkerRegistry::new()),
        policy_registry: Arc::new(placing("round_robin")),
    };
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 1,
        "rid": "msg_minted",
        "messages": [{"role": "user", "content": "q"}],
    }))
    .expect("a request");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));
    let response = adapter
        .route_messages(None, &tenant_meta, Arc::new(request), "m")
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let posted = provider
        .posted
        .lock()
        .expect("the recorder")
        .take()
        .expect("a posted request");
    assert!(posted.get("rid").is_none(), "{posted}");
    assert_eq!(posted["model"], "m");
    assert_eq!(posted["messages"][0]["content"], "q");
}

#[test]
fn a_hold_counts_the_requests_routing_key() {
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://external:8000").build());
    let adapter = GatewayWorker::handle(Arc::clone(&worker));
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-smg-routing-key",
        "key-123".parse().expect("a header value"),
    );

    let keyed = adapter.hold_load(Some(&headers));
    assert_eq!((worker.load(), worker.routing_key_load()), (1, 1));
    let unkeyed = adapter.hold_load(None);
    assert_eq!((worker.load(), worker.routing_key_load()), (2, 1));

    drop(keyed);
    drop(unkeyed);
    assert_eq!((worker.load(), worker.routing_key_load()), (0, 0));
}

#[test]
fn gateway_and_placed_external_workers_forward_effective_provider_overrides() {
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};

    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": "https://proxy.example.com",
        "runtime_type": "external",
        "provider": "openai",
        "models": [{"id": "spec-model"}],
    }))
    .expect("worker spec");
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::from_spec(spec).build());
    let gateway_worker = GatewayWorker::handle(Arc::clone(&worker));
    let placed = Placed::from(Arc::clone(&worker));
    let placed_worker = GatewayWorker::placed(&placed, None, None);

    worker.set_models(vec![
        ModelCard::new("spec-model")
            .with_alias("spec-alias")
            .with_provider(ProviderType::XAI),
        ModelCard::new("discovered").with_provider(ProviderType::Gemini),
    ]);

    for adapter in [&gateway_worker, &placed_worker] {
        assert_eq!(
            adapter.effective_provider_for_model("spec-model"),
            Some(ProviderType::XAI)
        );
        assert_eq!(
            adapter.effective_provider_for_model("spec-alias"),
            Some(ProviderType::XAI)
        );
        assert_eq!(
            adapter.effective_provider_for_model("discovered"),
            Some(ProviderType::Gemini)
        );
        assert_eq!(
            adapter.effective_provider_for_model("unlisted"),
            Some(ProviderType::OpenAI)
        );
        assert_eq!(
            adapter.provider_for_model("spec-model"),
            Some(&ProviderType::OpenAI)
        );
    }

    worker.set_models(vec![]);
    for adapter in [&gateway_worker, &placed_worker] {
        assert_eq!(
            adapter.effective_provider_for_model("spec-model"),
            Some(ProviderType::OpenAI)
        );
        assert_eq!(
            adapter.effective_provider_for_model("discovered"),
            Some(ProviderType::OpenAI)
        );
    }

    let wildcard_spec: WorkerSpec = serde_json::from_value(json!({
        "url": "https://wildcard.example.com",
        "runtime_type": "external",
    }))
    .expect("wildcard worker spec");
    let wildcard: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::from_spec(wildcard_spec).build());
    let wildcard_gw = GatewayWorker::handle(Arc::clone(&wildcard));
    let wildcard_placed = Placed::from(Arc::clone(&wildcard));
    let wildcard_pw = GatewayWorker::placed(&wildcard_placed, None, None);
    wildcard.set_models(vec![ModelCard::new("discovered")
        .with_alias("discovered-alias")
        .with_provider(ProviderType::XAI)]);
    for adapter in [&wildcard_gw, &wildcard_pw] {
        assert_eq!(
            adapter.effective_provider_for_model("discovered"),
            Some(ProviderType::XAI)
        );
        assert_eq!(
            adapter.effective_provider_for_model("discovered-alias"),
            Some(ProviderType::XAI)
        );
        assert_eq!(adapter.provider_for_model("discovered"), None);
    }
    wildcard.set_models(vec![]);
    for adapter in [&wildcard_gw, &wildcard_pw] {
        assert_eq!(adapter.effective_provider_for_model("discovered"), None);
    }
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn refreshed_qwen_omni_models_keep_passthrough_while_omni_moderation_uses_openai() {
    use std::sync::OnceLock;

    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use openai_protocol::model_card::ModelCard;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_external_router::{
        openai::OpenAIRouter, openai_bridge::FormatRegistry, realtime::RealtimeRegistry,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};
    use tokio::net::TcpListener;

    let received = Arc::new(Mutex::new(Vec::<Value>::new()));
    let received_for_route = Arc::clone(&received);
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "data": [
                        {"id": "Qwen/Qwen2.5-Omni-7B"},
                        {"id": "Qwen3-Omni-30B-A3B-Instruct"},
                        {"id": "omni-moderation-latest"}
                    ]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let received = Arc::clone(&received_for_route);
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    received.lock().expect("received lock").push(body);
                    Json(json!({
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }]
                    }))
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub upstream");
    let addr = listener.local_addr().expect("stub upstream addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve stub");
    });

    let client = Arc::new(
        crate::server::worker_client_builder()
            .no_proxy()
            .build()
            .expect("build loopback client"),
    );
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("initial-model"))
            .http_client(client)
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&worker))
        .expect("register proxy");

    let mcp = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    let ctx = ExternalContext {
        request_timeout: Duration::from_secs(5),
        retry: RetryConfig::default(),
        workers: GatewayWorkers::source(Arc::clone(&registry)),
        mcp: Arc::new(OnceLock::from(Arc::new(mcp))),
        mcp_formats: FormatRegistry::new(),
        responses: Arc::new(MemoryResponseStorage::new()),
        conversations: Arc::new(MemoryConversationStorage::new()),
        conversation_items: Arc::new(MemoryConversationItemStorage::new()),
        realtime: Arc::new(RealtimeRegistry::new()),
        webrtc_bind_addr: None,
        webrtc_stun_server: None,
    };
    let router = OpenAIRouter::new(&ctx).await.expect("build OpenAIRouter");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));

    let send_chat = |model: &str| {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": 5,
            "regex": "[a-z]+",
            "repetition_penalty": 1.1,
            "chat_template_kwargs": {"enable_thinking": false}
        }))
        .expect("chat request");
        req
    };

    for model in [
        "Qwen/Qwen2.5-Omni-7B",
        "Qwen3-Omni-30B-A3B-Instruct",
        "omni-moderation-latest",
    ] {
        let resp = router
            .route_chat(None, &tenant_meta, send_chat(model), model)
            .await;
        assert_eq!(resp.status(), StatusCode::OK, "chat failed for {model}");
    }
    server.abort();

    assert_eq!(
        worker.effective_provider_for_model("Qwen/Qwen2.5-Omni-7B"),
        None
    );
    assert_eq!(
        worker.effective_provider_for_model("Qwen3-Omni-30B-A3B-Instruct"),
        None
    );
    assert_eq!(
        worker.effective_provider_for_model("omni-moderation-latest"),
        Some(ProviderType::OpenAI)
    );

    let payloads = received.lock().expect("received lock");
    assert_eq!(payloads.len(), 3);
    for (idx, model) in [
        (0, "Qwen/Qwen2.5-Omni-7B"),
        (1, "Qwen3-Omni-30B-A3B-Instruct"),
    ] {
        let body = &payloads[idx];
        assert_eq!(body["model"], model);
        assert_eq!(body["top_k"], 5, "top_k stripped for {model}: {body}");
        assert_eq!(
            body["regex"], "[a-z]+",
            "regex stripped for {model}: {body}"
        );
        assert_eq!(
            body["repetition_penalty"], 1.1,
            "repetition_penalty stripped for {model}: {body}"
        );
        assert_eq!(
            body["chat_template_kwargs"]["enable_thinking"], false,
            "chat_template_kwargs stripped for {model}: {body}"
        );
    }

    let moderation_body = &payloads[2];
    assert_eq!(moderation_body["model"], "omni-moderation-latest");
    assert!(moderation_body.get("top_k").is_none(), "{moderation_body}");
    assert!(moderation_body.get("regex").is_none(), "{moderation_body}");
    assert!(
        moderation_body.get("repetition_penalty").is_none(),
        "{moderation_body}"
    );
    assert!(
        moderation_body.get("chat_template_kwargs").is_none(),
        "{moderation_body}"
    );
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn refreshed_qwen_omni_on_grok_proxy_keeps_passthrough_responses_item_reference() {
    use std::sync::OnceLock;

    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_external_router::{
        openai::OpenAIRouter, openai_bridge::FormatRegistry, realtime::RealtimeRegistry,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};
    use tokio::net::TcpListener;

    use crate::workflow::steps::external::{group_models_into_cards, ModelInfo};

    let received_responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    let responses_for_route = Arc::clone(&received_responses);
    let received_chat = Arc::new(Mutex::new(Vec::<Value>::new()));
    let chat_for_route = Arc::clone(&received_chat);
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "data": [
                        {"id": "grok-3"},
                        {"id": "Qwen/Qwen2.5-Omni-7B"},
                        {"id": "private-xai-v2"}
                    ]
                }))
            }),
        )
        .route(
            "/v1/responses",
            post(move |Json(body): Json<Value>| {
                let received = Arc::clone(&responses_for_route);
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    received.lock().expect("responses lock").push(body);
                    Json(json!({
                        "id": "resp_test",
                        "object": "response",
                        "status": "completed",
                        "model": model,
                        "output": []
                    }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let received = Arc::clone(&chat_for_route);
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    received.lock().expect("chat lock").push(body);
                    Json(json!({
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }]
                    }))
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub upstream");
    let addr = listener.local_addr().expect("stub upstream addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve stub");
    });

    let client = Arc::new(
        crate::server::worker_client_builder()
            .no_proxy()
            .build()
            .expect("build loopback client"),
    );
    let initial_cards = group_models_into_cards(vec![ModelInfo {
        id: "grok-3".to_owned(),
        object: "model".to_owned(),
        created: None,
        owned_by: None,
    }]);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(initial_cards)
            .http_client(client)
            .health_config(no_health_check())
            .build(),
    );
    assert_eq!(worker.default_provider(), None);
    assert_eq!(worker.single_spec_provider(), Some(&ProviderType::XAI));

    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&worker))
        .expect("register proxy");

    let mcp = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    let ctx = ExternalContext {
        request_timeout: Duration::from_secs(5),
        retry: RetryConfig::default(),
        workers: GatewayWorkers::source(Arc::clone(&registry)),
        mcp: Arc::new(OnceLock::from(Arc::new(mcp))),
        mcp_formats: FormatRegistry::new(),
        responses: Arc::new(MemoryResponseStorage::new()),
        conversations: Arc::new(MemoryConversationStorage::new()),
        conversation_items: Arc::new(MemoryConversationItemStorage::new()),
        realtime: Arc::new(RealtimeRegistry::new()),
        webrtc_bind_addr: None,
        webrtc_stun_server: None,
    };
    let router = OpenAIRouter::new(&ctx).await.expect("build OpenAIRouter");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));

    let send_responses = |model: &str, item_id: &str| {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": model,
            "input": [{"type": "item_reference", "id": item_id}]
        }))
        .expect("responses request");
        req
    };

    let qwen_resp = router
        .route_responses(
            None,
            &tenant_meta,
            send_responses("Qwen/Qwen2.5-Omni-7B", "msg_qwen_1"),
            "Qwen/Qwen2.5-Omni-7B",
        )
        .await;
    assert_eq!(qwen_resp.status(), StatusCode::OK);

    let grok_resp = router
        .route_responses(
            None,
            &tenant_meta,
            send_responses("grok-3", "msg_grok_1"),
            "grok-3",
        )
        .await;
    assert_eq!(grok_resp.status(), StatusCode::OK);

    let qwen_chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "Qwen/Qwen2.5-Omni-7B",
        "messages": [{"role": "user", "content": "hi"}],
        "top_k": 5,
        "regex": "[a-z]+"
    }))
    .expect("chat request");
    let chat_resp = router
        .route_chat(None, &tenant_meta, qwen_chat, "Qwen/Qwen2.5-Omni-7B")
        .await;
    assert_eq!(chat_resp.status(), StatusCode::OK);
    server.abort();

    assert_eq!(
        worker.effective_provider_for_model("Qwen/Qwen2.5-Omni-7B"),
        None,
        "known passthrough model must not inherit XAI from single-spec grok-3 proxy"
    );
    assert_eq!(
        worker.effective_provider_for_model("grok-3"),
        Some(ProviderType::XAI)
    );
    assert_eq!(
        worker.effective_provider_for_model("private-xai-v2"),
        Some(ProviderType::XAI),
        "unknown custom alias still inherits uniform spec provider"
    );

    let responses = received_responses.lock().expect("responses lock");
    assert_eq!(responses.len(), 2);
    let qwen_body = &responses[0];
    assert_eq!(qwen_body["model"], "Qwen/Qwen2.5-Omni-7B");
    assert_eq!(qwen_body["input"][0]["type"], "item_reference");
    assert_eq!(
        qwen_body["input"][0]["id"], "msg_qwen_1",
        "passthrough must preserve item_reference id (XAIProvider deletes it): {qwen_body}"
    );

    let grok_body = &responses[1];
    assert_eq!(grok_body["model"], "grok-3");
    assert!(
        grok_body["input"][0].get("id").is_none(),
        "XAIProvider must still strip item id for grok-3: {grok_body}"
    );

    let chats = received_chat.lock().expect("chat lock");
    assert_eq!(chats.len(), 1);
    assert_eq!(chats[0]["top_k"], 5);
    assert_eq!(chats[0]["regex"], "[a-z]+");
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn refreshed_bare_gpt_oss_keeps_passthrough_chat_payload() {
    use std::sync::OnceLock;

    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use openai_protocol::model_card::ModelCard;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_external_router::{
        openai::OpenAIRouter, openai_bridge::FormatRegistry, realtime::RealtimeRegistry,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::{identity::basic::WorkerType, test_support::no_health_check};
    use tokio::net::TcpListener;

    let received = Arc::new(Mutex::new(Vec::<Value>::new()));
    let received_for_route = Arc::clone(&received);
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(json!({
                    "data": [
                        {"id": "gpt-oss-20b"},
                        {"id": "gpt-oss:20b"},
                        {"id": "gpt-4o"}
                    ]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let received = Arc::clone(&received_for_route);
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    received.lock().expect("received lock").push(body);
                    Json(json!({
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 1,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop"
                        }]
                    }))
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub upstream");
    let addr = listener.local_addr().expect("stub upstream addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve stub");
    });

    let client = Arc::new(
        crate::server::worker_client_builder()
            .no_proxy()
            .build()
            .expect("build loopback client"),
    );
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("initial-model"))
            .http_client(client)
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(Arc::clone(&worker))
        .expect("register proxy");

    let mcp = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    let ctx = ExternalContext {
        request_timeout: Duration::from_secs(5),
        retry: RetryConfig::default(),
        workers: GatewayWorkers::source(Arc::clone(&registry)),
        mcp: Arc::new(OnceLock::from(Arc::new(mcp))),
        mcp_formats: FormatRegistry::new(),
        responses: Arc::new(MemoryResponseStorage::new()),
        conversations: Arc::new(MemoryConversationStorage::new()),
        conversation_items: Arc::new(MemoryConversationItemStorage::new()),
        realtime: Arc::new(RealtimeRegistry::new()),
        webrtc_bind_addr: None,
        webrtc_stun_server: None,
    };
    let router = OpenAIRouter::new(&ctx).await.expect("build OpenAIRouter");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));

    let send_chat = |model: &str| {
        let req: ChatCompletionRequest = serde_json::from_value(json!({
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": 5,
            "regex": "[a-z]+",
            "repetition_penalty": 1.1,
            "chat_template_kwargs": {"enable_thinking": false}
        }))
        .expect("chat request");
        req
    };

    for model in ["gpt-oss-20b", "gpt-oss:20b", "gpt-4o"] {
        let resp = router
            .route_chat(None, &tenant_meta, send_chat(model), model)
            .await;
        assert_eq!(resp.status(), StatusCode::OK, "chat failed for {model}");
    }
    server.abort();

    assert_eq!(worker.effective_provider_for_model("gpt-oss-20b"), None);
    assert_eq!(worker.effective_provider_for_model("gpt-oss:20b"), None);
    assert_eq!(
        worker.effective_provider_for_model("gpt-4o"),
        Some(ProviderType::OpenAI)
    );

    let payloads = received.lock().expect("received lock");
    assert_eq!(payloads.len(), 3);
    for (idx, model) in [(0, "gpt-oss-20b"), (1, "gpt-oss:20b")] {
        let body = &payloads[idx];
        assert_eq!(body["model"], model);
        assert_eq!(body["top_k"], 5, "top_k stripped for {model}: {body}");
        assert_eq!(
            body["regex"], "[a-z]+",
            "regex stripped for {model}: {body}"
        );
        assert_eq!(
            body["repetition_penalty"], 1.1,
            "repetition_penalty stripped for {model}: {body}"
        );
        assert_eq!(
            body["chat_template_kwargs"]["enable_thinking"], false,
            "chat_template_kwargs stripped for {model}: {body}"
        );
    }

    let gpt4o_body = &payloads[2];
    assert_eq!(gpt4o_body["model"], "gpt-4o");
    assert!(gpt4o_body.get("top_k").is_none(), "{gpt4o_body}");
    assert!(gpt4o_body.get("regex").is_none(), "{gpt4o_body}");
    assert!(
        gpt4o_body.get("repetition_penalty").is_none(),
        "{gpt4o_body}"
    );
    assert!(
        gpt4o_body.get("chat_template_kwargs").is_none(),
        "{gpt4o_body}"
    );
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn registered_xai_proxy_keeps_xai_transform_for_refreshed_qwen_model() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    };

    use axum::{
        routing::{get, post},
        Json, Router,
    };
    use openai_protocol::{
        responses::{ResponseContentPart, ResponseInput, ResponseInputOutputItem},
        worker::WorkerSpec,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_external_router::{
        openai::OpenAIRouter, openai_bridge::FormatRegistry, realtime::RealtimeRegistry,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::jobs::WorkerJobAsker;
    use tokio::net::TcpListener;
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        workflow::{
            data::WorkerRegistrationMode,
            steps::{
                create_worker_workflow_data, ActivateWorkersStep, ClassifyWorkerTypeStep,
                CreateExternalWorkersStep, DiscoverModelsStep, RegisterWorkersStep,
            },
        },
    };

    let models_calls = Arc::new(AtomicUsize::new(0));
    let models_calls_route = Arc::clone(&models_calls);
    let received_responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    let responses_for_route = Arc::clone(&received_responses);

    let app = Router::new()
        .route(
            "/v1/models",
            get(move || {
                let calls = Arc::clone(&models_calls_route);
                async move {
                    if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        Json(json!({ "data": [{"id": "grok-3"}] }))
                    } else {
                        Json(json!({
                            "data": [
                                {"id": "grok-3"},
                                {"id": "Qwen/Qwen2.5-Omni-7B"}
                            ]
                        }))
                    }
                }
            }),
        )
        .route(
            "/v1/responses",
            post(move |Json(body): Json<Value>| {
                let received = Arc::clone(&responses_for_route);
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    received.lock().expect("responses lock").push(body);
                    Json(json!({
                        "id": "resp_test",
                        "object": "response",
                        "status": "completed",
                        "model": model,
                        "output": []
                    }))
                }
            }),
        );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub upstream");
    let addr = listener.local_addr().expect("stub upstream addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve stub");
    });

    let url = format!("http://{addr}");
    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": url,
        "runtime_type": "external",
        "provider": "xai",
        "api_key": "test-xai-key",
    }))
    .expect("xai proxy spec");
    let data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    let mut workflow_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        ClassifyWorkerTypeStep
            .execute(&mut workflow_ctx)
            .await
            .expect("classify"),
        StepResult::Success
    );
    assert_eq!(
        DiscoverModelsStep
            .execute(&mut workflow_ctx)
            .await
            .expect("discover"),
        StepResult::Success
    );
    assert_eq!(
        CreateExternalWorkersStep
            .execute(&mut workflow_ctx)
            .await
            .expect("create"),
        StepResult::Success
    );
    assert_eq!(
        RegisterWorkersStep
            .execute(&mut workflow_ctx)
            .await
            .expect("register"),
        StepResult::Success
    );
    assert_eq!(
        ActivateWorkersStep
            .execute(&mut workflow_ctx)
            .await
            .expect("activate"),
        StepResult::Success
    );

    let worker = app_ctx
        .worker_registry
        .get_by_url(&url)
        .expect("registered xai proxy");

    let mcp = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    let ctx = ExternalContext {
        request_timeout: Duration::from_secs(5),
        retry: RetryConfig::default(),
        workers: GatewayWorkers::source(Arc::clone(&app_ctx.worker_registry)),
        mcp: Arc::new(OnceLock::from(Arc::new(mcp))),
        mcp_formats: FormatRegistry::new(),
        responses: Arc::new(MemoryResponseStorage::new()),
        conversations: Arc::new(MemoryConversationStorage::new()),
        conversation_items: Arc::new(MemoryConversationItemStorage::new()),
        realtime: Arc::new(RealtimeRegistry::new()),
        webrtc_bind_addr: None,
        webrtc_stun_server: None,
    };
    let router = OpenAIRouter::new(&ctx).await.expect("build OpenAIRouter");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));

    let req = ResponsesRequest {
        model: "Qwen/Qwen2.5-Omni-7B".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_prior".to_string(),
            role: "assistant".to_string(),
            content: vec![ResponseContentPart::OutputText {
                text: "Prior answer.".to_string(),
                annotations: vec![],
                logprobs: None,
            }],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    };

    let resp = router
        .route_responses(None, &tenant_meta, req, "Qwen/Qwen2.5-Omni-7B")
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    server.abort();

    assert!(
        models_calls.load(Ordering::SeqCst) >= 2,
        "expected initial discovery plus lazy refresh"
    );
    assert_eq!(
        worker.default_provider(),
        Some(&ProviderType::XAI),
        "production registration must preserve configured xAI provider"
    );
    assert_eq!(
        worker.effective_provider_for_model("Qwen/Qwen2.5-Omni-7B"),
        Some(ProviderType::XAI),
        "configured xAI proxy must keep XAI fallback for refreshed Qwen model"
    );

    let responses = received_responses.lock().expect("responses lock");
    assert_eq!(responses.len(), 1);
    let body = &responses[0];
    assert_eq!(body["model"], "Qwen/Qwen2.5-Omni-7B");
    assert_eq!(
        body["input"][0]["content"][0]["type"], "input_text",
        "XAIProvider must rewrite output_text to input_text on configured xAI proxy: {body}"
    );
    assert!(
        body["input"][0].get("id").is_none(),
        "XAIProvider must strip item id: {body}"
    );
    assert!(
        body["input"][0].get("status").is_none(),
        "XAIProvider must strip item status: {body}"
    );
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn keyless_xai_proxy_preserves_configured_openai_card_and_responses_item_reference_id() {
    use std::sync::OnceLock;

    use axum::{routing::post, Json, Router};
    use openai_protocol::worker::WorkerSpec;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_external_router::{
        openai::OpenAIRouter, openai_bridge::FormatRegistry, realtime::RealtimeRegistry,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::jobs::WorkerJobAsker;
    use tokio::net::TcpListener;
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        workflow::{
            data::WorkerRegistrationMode,
            steps::{
                create_worker_workflow_data, ActivateWorkersStep, ClassifyWorkerTypeStep,
                CreateExternalWorkersStep, DiscoverModelsStep, RegisterWorkersStep,
            },
        },
    };

    let received_responses = Arc::new(Mutex::new(Vec::<Value>::new()));
    let responses_for_route = Arc::clone(&received_responses);
    let app = Router::new().route(
        "/v1/responses",
        post(move |Json(body): Json<Value>| {
            let received = Arc::clone(&responses_for_route);
            async move {
                let model = body["model"].as_str().unwrap_or_default().to_owned();
                received.lock().expect("responses lock").push(body);
                Json(json!({
                    "id": "resp_test",
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "output": []
                }))
            }
        }),
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub upstream");
    let addr = listener.local_addr().expect("stub upstream addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only stub upstream aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve stub");
    });

    let url = format!("http://{addr}");
    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": url,
        "runtime_type": "external",
        "provider": "xai",
        "models": [{"id": "gpt-4o", "provider": "openai"}],
    }))
    .expect("keyless xai proxy spec");
    let data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    let mut workflow_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        ClassifyWorkerTypeStep
            .execute(&mut workflow_ctx)
            .await
            .expect("classify"),
        StepResult::Success
    );
    assert_eq!(
        DiscoverModelsStep
            .execute(&mut workflow_ctx)
            .await
            .expect("discover"),
        StepResult::Success
    );
    assert_eq!(
        CreateExternalWorkersStep
            .execute(&mut workflow_ctx)
            .await
            .expect("create"),
        StepResult::Success
    );
    assert_eq!(
        RegisterWorkersStep
            .execute(&mut workflow_ctx)
            .await
            .expect("register"),
        StepResult::Success
    );
    assert_eq!(
        ActivateWorkersStep
            .execute(&mut workflow_ctx)
            .await
            .expect("activate"),
        StepResult::Success
    );

    let worker = app_ctx
        .worker_registry
        .get_by_url(&url)
        .expect("registered keyless xai proxy");
    assert_eq!(
        worker.effective_provider_for_model("gpt-4o"),
        Some(ProviderType::OpenAI),
        "configured gpt-4o OpenAI card must override xAI worker default"
    );

    let mcp = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    let ctx = ExternalContext {
        request_timeout: Duration::from_secs(5),
        retry: RetryConfig::default(),
        workers: GatewayWorkers::source(Arc::clone(&app_ctx.worker_registry)),
        mcp: Arc::new(OnceLock::from(Arc::new(mcp))),
        mcp_formats: FormatRegistry::new(),
        responses: Arc::new(MemoryResponseStorage::new()),
        conversations: Arc::new(MemoryConversationStorage::new()),
        conversation_items: Arc::new(MemoryConversationItemStorage::new()),
        realtime: Arc::new(RealtimeRegistry::new()),
        webrtc_bind_addr: None,
        webrtc_stun_server: None,
    };
    let router = OpenAIRouter::new(&ctx).await.expect("build OpenAIRouter");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-4o",
        "input": [{"type": "item_reference", "id": "msg_ref_123"}]
    }))
    .expect("responses request");

    let resp = router
        .route_responses(None, &tenant_meta, req, "gpt-4o")
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    server.abort();

    let responses = received_responses.lock().expect("responses lock");
    assert_eq!(responses.len(), 1);
    let body = &responses[0];
    assert_eq!(body["input"][0]["type"], "item_reference");
    assert_eq!(
        body["input"][0]["id"], "msg_ref_123",
        "OpenAI card must preserve item_reference.id instead of applying XAIProvider: {body}"
    );
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn external_router_fails_closed_when_inference_pool_scope_is_present() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        error::extract_error_code_from_response, inference_pool::InferencePoolScope,
    };

    let provider = Arc::new(RecordingProvider::default());
    let adapter = ExternalRouterAdapter {
        spec: spec_for_provider(None).expect("the OpenAI-compatible spec"),
        inner: provider.clone(),
        rate_limit_manager: None,
        worker_registry: Arc::new(WorkerRegistry::new()),
        policy_registry: Arc::new(placing("round_robin")),
    };
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "llama-a").unwrap(),
        None,
    ));
    let tenant_meta =
        RouteRequestMeta::new(TenantKey::from("test-tenant")).with_extension(Arc::clone(&scope));
    let request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "q"}],
    }))
    .expect("a request");

    let response = adapter
        .route_messages(None, &tenant_meta, Arc::new(request), "m")
        .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "inference_pool_unavailable"
    );
    assert!(provider.posted.lock().unwrap().is_none());

    let mut req = Request::new(Body::empty());
    req.extensions_mut().insert(scope);
    let health_resp = adapter.health_generate(req).await;
    assert_eq!(health_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&health_resp),
        "inference_pool_unavailable"
    );
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn external_openai_chat_enforces_resolved_stop_limit() {
    use axum::{routing::post, Json, Router};
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
    use smg_worker::test_support::no_health_check;

    use crate::{app_context::AppContextBuilder, config::RouterConfig};

    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_cb = Arc::clone(&captured);
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let captured = Arc::clone(&captured_cb);
            async move {
                captured.lock().expect("captured").push(body);
                (StatusCode::OK, Json(json!({
                    "id": "chatcmpl_ok", "object": "chat.completion", "created": 1, "model": "http-pairing/deepseek-v4-pro",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                })))
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server aborted at end of test"
    )]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let ctx = AppContextBuilder::from_config(
        RouterConfig {
            enable_igw: true,
            ..RouterConfig::default()
        },
        5,
        None,
        None,
    )
    .await
    .expect("builder")
    .build()
    .expect("ctx");
    let client = Arc::new(
        crate::server::worker_client_builder()
            .no_proxy()
            .build()
            .expect("client"),
    );
    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": format!("http://{addr}"), "runtime_type": "external", "provider": "openai",
    }))
    .expect("spec");
    let worker = Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .http_client(client)
            .health_config(no_health_check())
            .models(vec![
                ModelCard::new("older-glm/glm-5.2").with_alias("older-glm/deepseek-v4-pro"),
                ModelCard::new("http-pairing/deepseek-v4-pro")
                    .with_alias("partial-grpc/deepseek-v4-pro"),
            ])
            .build(),
    );
    worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
    ctx.worker_registry
        .register(worker as Arc<dyn Worker>)
        .expect("register");

    let adapter = ExternalRouterAdapter::mount(smg_external_router::known::OPENAI, &ctx)
        .await
        .expect("openai");
    let tenant = RouteRequestMeta::new(TenantKey::from("test-tenant"));
    let req = |model: &str, stops: usize| -> Arc<ChatCompletionRequest> {
        Arc::new(serde_json::from_value(json!({
            "model": model, "messages": [{"role": "user", "content": "hi"}], "stop": vec!["end"; stops],
        })).expect("chat req"))
    };
    let refused = adapter
        .route_chat(
            None,
            &tenant,
            req("older-glm/deepseek-v4-pro", 5),
            "older-glm/deepseek-v4-pro",
        )
        .await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_slice(
        &axum::body::to_bytes(refused.into_body(), usize::MAX)
            .await
            .expect("body"),
    )
    .expect("json");
    assert_eq!(
        (&err["error"]["code"], &err["error"]["param"]),
        (&json!("array_above_max_length"), &json!("stop"))
    );
    assert!(captured.lock().expect("captured").is_empty());

    assert_eq!(
        adapter
            .route_chat(
                None,
                &tenant,
                req("older-glm/deepseek-v4-pro", 4),
                "older-glm/deepseek-v4-pro",
            )
            .await
            .status(),
        StatusCode::OK
    );
    assert_eq!(
        adapter
            .route_chat(
                None,
                &tenant,
                req("partial-grpc/deepseek-v4-pro", 16),
                "partial-grpc/deepseek-v4-pro",
            )
            .await
            .status(),
        StatusCode::OK
    );
    server.abort();
    {
        let seen = captured.lock().expect("captured");
        assert_eq!(seen.len(), 2);
        assert_eq!(
            (&seen[0]["stop"], &seen[1]["stop"]),
            (&json!(vec!["end"; 4]), &json!(vec!["end"; 16]))
        );
    }
    #[cfg(feature = "provider-anthropic")]
    {
        let ant = ExternalRouterAdapter::mount(smg_external_router::known::ANTHROPIC, &ctx)
            .await
            .expect("anthropic");
        assert_eq!(
            ant.route_chat(
                None,
                &tenant,
                req("older-glm/deepseek-v4-pro", 5),
                "older-glm/deepseek-v4-pro",
            )
            .await
            .status(),
            StatusCode::NOT_IMPLEMENTED
        );
    }
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn external_openai_responses_enforces_resolved_deepseek_profile() {
    use axum::{routing::post, Json, Router};
    use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
    use smg_worker::test_support::no_health_check;

    use crate::{app_context::AppContextBuilder, config::RouterConfig};

    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured_cb = Arc::clone(&captured);
    let app = Router::new().route(
        "/v1/responses",
        post(move |Json(body): Json<Value>| {
            let captured = Arc::clone(&captured_cb);
            async move {
                captured.lock().expect("captured").push(body);
                (
                    StatusCode::OK,
                    Json(json!({
                        "id": "resp_ok", "object": "response", "created_at": 1,
                        "model": "http-pairing/deepseek-v4-pro", "status": "completed", "output": [],
                    })),
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let addr = listener.local_addr().expect("addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream server aborted at end of test"
    )]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let ctx = AppContextBuilder::from_config(
        RouterConfig {
            enable_igw: true,
            ..RouterConfig::default()
        },
        5,
        None,
        None,
    )
    .await
    .expect("builder")
    .build()
    .expect("ctx");
    let client = Arc::new(
        crate::server::worker_client_builder()
            .no_proxy()
            .build()
            .expect("client"),
    );
    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": format!("http://{addr}"), "runtime_type": "external", "provider": "openai",
    }))
    .expect("spec");
    let worker = Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .http_client(client)
            .health_config(no_health_check())
            .models(vec![
                ModelCard::new("older-glm/glm-5.2").with_alias("older-glm/deepseek-v4-pro"),
                ModelCard::new("http-pairing/deepseek-v4-pro")
                    .with_alias("partial-grpc/deepseek-v4-pro"),
            ])
            .build(),
    );
    worker.set_status(openai_protocol::worker::WorkerStatus::Ready);
    ctx.worker_registry
        .register(worker as Arc<dyn Worker>)
        .expect("register");

    let adapter = ExternalRouterAdapter::mount(smg_external_router::known::OPENAI, &ctx)
        .await
        .expect("openai");
    let tenant = RouteRequestMeta::new(TenantKey::from("test-tenant"));
    for (extra, code, param) in [
        (
            json!({"service_tier": "fast"}),
            "invalid_value",
            "service_tier",
        ),
        (
            json!({"max_tool_calls": 0}),
            "integer_below_min_value",
            "max_tool_calls",
        ),
        (
            json!({"reasoning": {"effort": "ultra"}}),
            "invalid_value",
            "reasoning.effort",
        ),
    ] {
        let mut payload = json!({"model": "older-glm/deepseek-v4-pro", "input": "hi"});
        payload
            .as_object_mut()
            .expect("obj")
            .extend(extra.as_object().expect("obj").clone());
        let req: ResponsesRequest = serde_json::from_value(payload).expect("req");
        let refused = adapter
            .route_responses(None, &tenant, req, "older-glm/deepseek-v4-pro")
            .await;
        assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(refused.into_body(), usize::MAX)
                .await
                .expect("body"),
        )
        .expect("json");
        assert_eq!(
            (&body["error"]["code"], &body["error"]["param"]),
            (&json!(code), &json!(param))
        );
    }
    assert!(captured.lock().expect("captured").is_empty());

    let ds_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "partial-grpc/deepseek-v4-pro", "input": "hi", "service_tier": "fast", "max_tool_calls": 0,
        "reasoning": {"effort": "ultra"}, "top_logprobs": 2,
    }))
    .expect("deepseek req");
    assert_eq!(
        adapter
            .route_responses(None, &tenant, ds_req, "partial-grpc/deepseek-v4-pro")
            .await
            .status(),
        StatusCode::OK
    );
    server.abort();
    {
        let seen = captured.lock().expect("captured");
        assert_eq!(seen.len(), 1);
        assert!(seen[0].get("service_tier").is_none() && seen[0].get("max_tool_calls").is_none());
        assert_eq!(seen[0]["reasoning"]["effort"], "max");
        assert_eq!(seen[0]["include"], json!(["message.output_text.logprobs"]));
    }
    #[cfg(feature = "provider-anthropic")]
    {
        let ant = ExternalRouterAdapter::mount(smg_external_router::known::ANTHROPIC, &ctx)
            .await
            .expect("anthropic");
        let fast_req: ResponsesRequest = serde_json::from_value(json!({
            "model": "older-glm/deepseek-v4-pro", "input": "hi", "service_tier": "fast",
        }))
        .expect("fast req");
        assert_eq!(
            ant.route_responses(None, &tenant, fast_req, "older-glm/deepseek-v4-pro")
                .await
                .status(),
            StatusCode::NOT_IMPLEMENTED
        );
    }
}
