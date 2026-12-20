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

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn external_router_adapter_responses_respects_active_card_aliases_over_inactive_config() {
    use std::sync::OnceLock;

    use axum::{body::to_bytes, http::header::CONTENT_TYPE};
    use llm_tokenizer::registry::TokenizerRegistry;
    use openai_protocol::{model_card::ModelCard, profile::ProviderProfile, worker::WorkerType};
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::test_support::no_health_check;

    use crate::{config::RouterConfig, policies::PolicyRegistry, server::http_client};

    const INACTIVE_GLM53_ALIAS: &str = "ext-inactive-glm53-config-alias";
    const CARD_GLM53_ALIAS: &str = "ext-card-only-glm53-alias";
    ProviderProfile::register_model_aliases([(INACTIVE_GLM53_ALIAS, "zai-org/GLM-5.3")]);

    let captured = Arc::new(Mutex::new(Vec::<Value>::new()));
    let seen = Arc::clone(&captured);
    let app = axum::Router::new().route(
        "/v1/responses",
        axum::routing::post(move |axum::Json(payload): axum::Json<Value>| {
            let seen = Arc::clone(&seen);
            async move {
                seen.lock().unwrap().push(payload);
                (
                    StatusCode::OK,
                    [(CONTENT_TYPE, "application/json")],
                    json!({
                        "id": "resp_ext_adapter",
                        "object": "response",
                        "created_at": 0,
                        "status": "completed",
                        "model": "gpt-4o",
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
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let mcp = Arc::new(OnceLock::new());
    let _ = mcp.set(Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("mcp"),
    ));
    let router_config = RouterConfig::default();
    let ctx = Arc::new(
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
            .mcp_orchestrator(mcp)
            .build()
            .expect("app context"),
    );

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("http://{addr}"))
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(vec![
                ModelCard::new("gpt-4o").with_alias(INACTIVE_GLM53_ALIAS),
                ModelCard::new("zai-org/GLM-5.3").with_alias(CARD_GLM53_ALIAS),
            ])
            .health_config(no_health_check())
            .build(),
    );
    ctx.worker_registry.register(worker);

    let adapter =
        ExternalRouterAdapter::mount(spec_for_provider(None).expect("OpenAI external spec"), &ctx)
            .await
            .expect("mount external adapter");
    let tenant = RouteRequestMeta::new(TenantKey::from("test-ext-glm53"));

    for effort in ["medium", "none"] {
        let req: ResponsesRequest = serde_json::from_value(json!({
            "model": INACTIVE_GLM53_ALIAS,
            "input": "hi",
            "store": false,
            "reasoning": {"effort": effort}
        }))
        .expect("request");
        let resp = adapter
            .route_responses(None, &tenant, req, INACTIVE_GLM53_ALIAS)
            .await;
        assert_eq!(resp.status(), StatusCode::OK, "effort={effort}");
    }

    let refused_req: ResponsesRequest = serde_json::from_value(json!({
        "model": CARD_GLM53_ALIAS,
        "input": "hi",
        "store": false,
        "reasoning": {"effort": "none"}
    }))
    .expect("request");
    let refused = adapter
        .route_responses(None, &tenant, refused_req, CARD_GLM53_ALIAS)
        .await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(refused.into_body(), usize::MAX).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["error"]["code"], "reasoning_effort_not_allowed",
        "{body}"
    );
    assert_eq!(body["error"]["param"], "reasoning.effort", "{body}");

    let mapped_req: ResponsesRequest = serde_json::from_value(json!({
        "model": CARD_GLM53_ALIAS,
        "input": "hi",
        "store": false,
        "reasoning": {"effort": "medium"}
    }))
    .expect("request");
    let mapped = adapter
        .route_responses(None, &tenant, mapped_req, CARD_GLM53_ALIAS)
        .await;
    assert_eq!(mapped.status(), StatusCode::OK);

    let seen = captured.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0]["reasoning"]["effort"], "medium");
    assert_eq!(seen[1]["reasoning"]["effort"], "none");
    assert_eq!(seen[2]["reasoning"]["effort"], "high");
}
