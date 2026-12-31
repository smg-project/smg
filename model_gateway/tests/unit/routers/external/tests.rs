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
            adapter.canonical_model_id("spec-alias").as_deref(),
            Some("spec-model")
        );
        assert_eq!(
            adapter.resolve_model("spec-alias"),
            ExternalWorkerModel::Card("spec-model".to_owned())
        );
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

#[cfg(feature = "provider-anthropic")]
#[tokio::test]
async fn external_anthropic_messages_temperature_respects_provider_profile() {
    use axum::{routing::post, Json, Router as AxumRouter};
    use openai_protocol::{
        model_card::ModelCard,
        worker::{WorkerSpec, WorkerStatus},
    };
    use smg_external_router::known::ANTHROPIC;
    use smg_worker::test_support::no_health_check;

    use crate::{app_context::AppContextBuilder, config::RouterConfig};

    const ALIAS: &str = "older-glm/deepseek-v4-pro";
    const GLM: &str = "older-glm/glm-5.2";
    const DS: &str = "deepseek-v4-pro";
    let temps: Arc<Mutex<Vec<Value>>> = Arc::default();
    let srv_temps = Arc::clone(&temps);
    let app = AxumRouter::new().route(
        "/v1/messages",
        post(move |Json(b): Json<Value>| {
            srv_temps.lock().unwrap().push(b["temperature"].clone());
            std::future::ready(Json(json!({
                "id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],
                "model":GLM,"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}
            })))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(clippy::disallowed_methods, reason = "test stub aborted at test end")]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let client = Arc::new(
        crate::server::worker_client_builder()
            .no_proxy()
            .build()
            .unwrap(),
    );
    let cfg = RouterConfig {
        enable_igw: true,
        ..RouterConfig::default()
    };
    let ctx = AppContextBuilder::from_config(cfg, 5, None, None)
        .await
        .unwrap()
        .build()
        .unwrap();
    let glm_card = ModelCard::new(GLM).with_alias(ALIAS);
    let ds_alias = ModelCard::new(DS).with_alias(ALIAS);
    for (url, provider, cards) in [
        ("http://127.0.0.1:1".into(), "openai", vec![ds_alias]),
        (
            format!("http://{addr}"),
            "anthropic",
            vec![glm_card, ModelCard::new(DS)],
        ),
    ] {
        let spec = json!({"url": url, "runtime_type": "external", "provider": provider});
        let ws: WorkerSpec = serde_json::from_value(spec).unwrap();
        let w = Arc::new(
            BasicWorkerBuilder::from_spec(ws)
                .http_client(Arc::clone(&client))
                .health_config(no_health_check())
                .models(cards)
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        ctx.worker_registry.register(w).unwrap();
    }

    let adapter = ExternalRouterAdapter::mount(ANTHROPIC, &ctx).await.unwrap();
    let tenant = RouteRequestMeta::new(TenantKey::from("t-ext"));
    let req = |m, t: Option<f64>, thinking| {
        Arc::new(
            serde_json::from_value::<CreateMessageRequest>(json!({
                "model": m, "max_tokens": 32, "temperature": t, "thinking": thinking,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .unwrap(),
        )
    };

    let over = req(ALIAS, Some(1.5), Value::Null);
    let resp = adapter
        .route_messages(None, &tenant, Arc::clone(&over), ALIAS)
        .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(temps.lock().unwrap().is_empty());

    #[cfg(feature = "provider-openai")]
    {
        let oai = ExternalRouterAdapter::mount(smg_external_router::known::OPENAI, &ctx)
            .await
            .unwrap();
        let resp = oai.route_messages(None, &tenant, over, ALIAS).await;
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
    }

    let on = json!({"type": "enabled", "budget_tokens": 1024});
    let off = json!({"type": "disabled"});
    for (model, temp, thinking) in [
        (ALIAS, Some(0.25), Value::Null),
        (DS, Some(0.25), on),
        (DS, Some(2.0), Value::Null),
        (DS, Some(1.5), off.clone()),
        (DS, None, off),
    ] {
        let resp = adapter
            .route_messages(None, &tenant, req(model, temp, thinking), model)
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    server.abort();
    assert_eq!(
        *temps.lock().unwrap(),
        vec![json!(0.25), json!(1.0), json!(1.0), json!(1.5), json!(1.0)]
    );
}

#[test]
fn gateway_worker_resolve_model_and_eligibility_recheck_handle_refreshes_and_replacements() {
    use smg_external_router::{
        known::ANTHROPIC,
        worker::{ExternalWorkerModel, SelectWorkerRequest},
    };
    use smg_worker::{
        model_card::ModelCard,
        test_support::no_health_check,
        worker::{WorkerSpec, WorkerStatus},
    };

    const ALIAS: &str = "older-glm/deepseek-v4-pro";
    const GLM: &str = "older-glm/glm-5.2";

    let build =
        |url: &str, provider: Option<&str>, cards: Option<Vec<ModelCard>>| -> Arc<dyn Worker> {
            let mut spec_val = json!({"url": url, "runtime_type": "external"});
            if let Some(provider) = provider {
                spec_val["provider"] = json!(provider);
            }
            let spec: WorkerSpec = serde_json::from_value(spec_val).unwrap();
            let mut builder = BasicWorkerBuilder::from_spec(spec).health_config(no_health_check());
            if let Some(cards) = cards {
                builder = builder.models(cards);
            }
            let w: Arc<dyn Worker> = Arc::new(builder.build());
            w.set_status(WorkerStatus::Ready);
            w
        };

    let req = SelectWorkerRequest {
        model_id: ALIAS,
        router: Some(ANTHROPIC),
        ..Default::default()
    };

    // Providerless fleet skips provider filtering, so an untagged proxy remains eligible.
    let providerless_reg = Arc::new(WorkerRegistry::new());
    let untagged = build(
        "http://127.0.0.1:18000",
        None,
        Some(vec![ModelCard::new(GLM).with_alias(ALIAS)]),
    );
    providerless_reg.register(Arc::clone(&untagged)).unwrap();
    let providerless_src = GatewayWorkers::source(Arc::clone(&providerless_reg));
    let untagged_ext = GatewayWorker::handle(Arc::clone(&untagged));
    assert!(providerless_src.is_still_eligible(untagged_ext.as_ref(), &req, true));

    let registry = Arc::new(WorkerRegistry::new());
    let explicit = build(
        "http://127.0.0.1:18001",
        Some("anthropic"),
        Some(vec![ModelCard::new(GLM).with_alias(ALIAS)]),
    );
    let wildcard = build("http://127.0.0.1:18002", Some("anthropic"), None);
    registry.register(Arc::clone(&explicit)).unwrap();
    registry.register(Arc::clone(&wildcard)).unwrap();

    let source = GatewayWorkers::source(Arc::clone(&registry));
    let explicit_ext = GatewayWorker::handle(Arc::clone(&explicit));
    let wildcard_ext = GatewayWorker::handle(Arc::clone(&wildcard));

    assert_eq!(
        explicit_ext.resolve_model(ALIAS),
        ExternalWorkerModel::Card(GLM.to_owned())
    );
    assert_eq!(
        wildcard_ext.resolve_model(ALIAS),
        ExternalWorkerModel::Wildcard
    );

    assert!(source.is_still_eligible(explicit_ext.as_ref(), &req, true));
    assert!(source.is_still_eligible(wildcard_ext.as_ref(), &req, true));

    // Dropping the alias in-place (before fleet republication) reports Unsupported, not Wildcard.
    explicit.set_models(vec![ModelCard::new(GLM)]);
    assert_eq!(
        explicit_ext.resolve_model(ALIAS),
        ExternalWorkerModel::Unsupported
    );
    wildcard.set_models(vec![ModelCard::new(GLM)]);
    assert_eq!(
        wildcard_ext.resolve_model(ALIAS),
        ExternalWorkerModel::Unsupported
    );

    // Changing card provider to OpenAI fails Anthropic router eligibility in a mixed fleet.
    let openai_peer = build(
        "http://127.0.0.1:18003",
        Some("openai"),
        Some(vec![ModelCard::new(GLM).with_alias(ALIAS)]),
    );
    registry.register(openai_peer).unwrap();
    explicit.set_models(vec![ModelCard::new(GLM)
        .with_alias(ALIAS)
        .with_provider(ProviderType::OpenAI)]);
    assert!(!source.is_still_eligible(explicit_ext.as_ref(), &req, true));

    // Restoring Anthropic card, then replacing the worker at the same URL with a new handle,
    // must fail both reuse (`true`) and fresh-reselect (`false`) checks for the old handle.
    explicit.set_models(vec![ModelCard::new(GLM).with_alias(ALIAS)]);
    assert!(source.is_still_eligible(explicit_ext.as_ref(), &req, true));

    let replacement = build(
        "http://127.0.0.1:18001",
        Some("openai"),
        Some(vec![ModelCard::new(GLM).with_alias(ALIAS)]),
    );
    registry.register_or_replace(replacement);
    assert!(!source.is_still_eligible(explicit_ext.as_ref(), &req, true));
    assert!(!source.is_still_eligible(explicit_ext.as_ref(), &req, false));

    // Overloaded worker fails reuse (`true`) but passes overload fallback (`false`) when shed is
    // off; unhealthy worker fails both.
    assert!(registry.set_worker_overloaded(&wildcard, true));
    assert!(!source.is_still_eligible(wildcard_ext.as_ref(), &req, true));
    assert!(source.is_still_eligible(wildcard_ext.as_ref(), &req, false));
    registry.set_overload_shed(true);
    assert!(!source.is_still_eligible(wildcard_ext.as_ref(), &req, false));
    registry.set_overload_shed(false);
    assert!(registry.set_worker_overloaded(&wildcard, false));
    assert!(source.is_still_eligible(wildcard_ext.as_ref(), &req, true));
    wildcard.set_status(WorkerStatus::Failed);
    assert!(!source.is_still_eligible(wildcard_ext.as_ref(), &req, false));
}
