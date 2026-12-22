use std::sync::Mutex;

use axum::{http::StatusCode, response::IntoResponse};
use serde_json::{json, Value};
use smg_external_router::spec_for_provider;

use super::*;
use crate::{
    middleware::{RouteRequestMeta, TenantKey},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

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
    let placed_worker = GatewayWorker::placed(&placed, None);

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
    let wildcard_pw = GatewayWorker::placed(&wildcard_placed, None);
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
