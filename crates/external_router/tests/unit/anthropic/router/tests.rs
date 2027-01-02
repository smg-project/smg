use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::Body,
    extract::{FromRequest, Request},
    http::{header::CONTENT_TYPE, HeaderMap, StatusCode},
    response::Response,
    routing::post,
    Json, Router,
};
use openai_protocol::{
    messages::CreateMessageRequest, profile::ProviderProfile, validated::ValidatedJson,
    worker::ProviderType,
};
use serde_json::{json, Value};
use smg_mcp::{McpConfig, McpOrchestrator};
use tokio::net::TcpListener;

use super::*;
use crate::{
    openai_bridge::FormatRegistry,
    tenant::{TenantKey, TenantRequestMeta},
    test_support::{http_client, RefusedAddress},
    worker::{self, ExternalWorker, LoadHold, SelectWorkerRequest, WorkerSource, WorkerStats},
    RetryConfig,
};

#[derive(Debug)]
struct CanonicalWorker {
    url: String,
    redacted: String,
    canonical: String,
    client: Arc<reqwest::Client>,
}

impl ExternalWorker for CanonicalWorker {
    fn url(&self) -> &str {
        &self.url
    }

    fn redacted_url(&self) -> &str {
        &self.redacted
    }

    fn api_key(&self) -> Option<&String> {
        None
    }

    fn model_id(&self) -> &str {
        &self.canonical
    }

    fn canonical_model_id(&self, _model_id: &str) -> Option<String> {
        Some(self.canonical.clone())
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn provider_for_model(&self, _model_id: &str) -> Option<&ProviderType> {
        None
    }

    fn record_outcome(&self, _status_code: u16) {}

    fn http_client(&self) -> Arc<reqwest::Client> {
        Arc::clone(&self.client)
    }

    fn hold_load(&self, _headers: Option<&HeaderMap>) -> LoadHold {
        Box::new(())
    }
}

#[derive(Debug)]
struct SingleWorker(Arc<dyn ExternalWorker>);

#[async_trait]
impl WorkerSource for SingleWorker {
    async fn select(
        &self,
        _req: &SelectWorkerRequest<'_>,
    ) -> Result<Arc<dyn ExternalWorker>, Response> {
        Ok(Arc::clone(&self.0))
    }

    fn retry_config(&self, _model_id: &str) -> Option<RetryConfig> {
        None
    }

    fn stats(&self) -> WorkerStats {
        WorkerStats::default()
    }

    fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
        vec![Arc::clone(&self.0)]
    }
}

async fn validated_request(body: Value) -> CreateMessageRequest {
    let req = Request::builder()
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("http request");
    ValidatedJson::<CreateMessageRequest>::from_request(req, &())
        .await
        .expect("ingress validation")
        .0
}

#[tokio::test]
async fn external_anthropic_direct_startup_alias_and_vendor_shadow() {
    const FAST: &str = "ext-msg/fast";
    const GLM: &str = "ext-msg/glm-5.2";
    const DEEPSEEK: &str = "ext-msg/deepseek-v4-pro";
    const OPAQUE: &str = "ext-msg/opaque";
    ProviderProfile::register_model_aliases([(FAST, DEEPSEEK), (GLM, DEEPSEEK)]);

    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let cap = Arc::clone(&seen);
    let app = Router::new().route(
        "/v1/messages",
        post(move |Json(body): Json<Value>| {
            let cap = Arc::clone(&cap);
            async move {
                cap.lock().expect("lock").push(body);
                (
                    [(CONTENT_TYPE, "application/json")],
                    r#"{"id":"m","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"model":"m","stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
                )
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub upstream aborted at test end"
    )]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig::default())
            .await
            .expect("mcp orchestrator"),
    );
    let client = Arc::new(http_client());
    let router_for = |canonical: &str| AnthropicRouter {
        router_ctx: RouterContext {
            mcp_orchestrator: Arc::clone(&orchestrator),
            mcp_format_registry: FormatRegistry::new(),
            workers: Arc::new(SingleWorker(Arc::new(CanonicalWorker {
                url: url.clone(),
                redacted: worker::redacted_url(&url).into_owned(),
                canonical: canonical.to_owned(),
                client: Arc::clone(&client),
            }))),
            request_timeout: Duration::from_secs(5),
        },
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t-ext-msg"));

    // Direct startup alias: worker directly advertises FAST, keeping DeepSeek controls.
    let direct_fast = router_for(FAST);
    let ok = validated_request(json!({
        "model": FAST, "max_tokens": 64,
        "thinking": {"type": "enabled"}, "top_k": 0,
        "output_config": {"effort": "ultra"},
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .await;
    let resp = direct_fast.route_messages(None, &tenant, ok, FAST).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let forwarded = seen.lock().expect("lock").pop().expect("upstream body");
    assert_eq!(
        (
            forwarded.get("top_k"),
            &forwarded["output_config"]["effort"]
        ),
        (None, &json!("max"))
    );
    let bad_effort = validated_request(json!({
        "model": FAST, "max_tokens": 64,
        "output_config": {"effort": "extreme"},
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .await;
    assert_eq!(
        direct_fast
            .route_messages(None, &tenant, bad_effort, FAST)
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert!(seen.lock().expect("lock").is_empty());

    // Direct vendor shadow (GLM -> DEEPSEEK startup alias, worker serves GLM) and opaque target
    // behind FAST both re-enforce strict Anthropic bounds.
    for (req_model, served_canonical) in [(GLM, GLM), (FAST, OPAQUE)] {
        let router = router_for(served_canonical);
        for bad in [
            json!({
                "model": req_model, "max_tokens": 2048,
                "thinking": {"type": "enabled"},
                "messages": [{"role": "user", "content": "hi"}],
            }),
            json!({
                "model": req_model, "max_tokens": 2048, "top_k": 0,
                "messages": [{"role": "user", "content": "hi"}],
            }),
        ] {
            let req = validated_request(bad).await;
            assert_eq!(
                router
                    .route_messages(None, &tenant, req, req_model)
                    .await
                    .status(),
                StatusCode::BAD_REQUEST,
                "{req_model} -> {served_canonical}"
            );
        }
        assert!(seen.lock().expect("lock").is_empty());

        let valid = validated_request(json!({
            "model": req_model, "max_tokens": 2048,
            "thinking": {"type": "enabled", "budget_tokens": 1024}, "top_k": 40,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .await;
        assert_eq!(
            router
                .route_messages(None, &tenant, valid, req_model)
                .await
                .status(),
            StatusCode::OK,
            "{req_model} -> {served_canonical}"
        );
        let forwarded = seen.lock().expect("lock").pop().expect("upstream body");
        assert_eq!(
            (&forwarded["thinking"]["budget_tokens"], &forwarded["top_k"]),
            (&json!(1024), &json!(40))
        );
    }

    // Validation runs before MCP setup: invalid effort/top_k rejects with 400, valid reaches MCP (502).
    let dead_mcp = RefusedAddress::reserve();
    let mut mcp_headers = HeaderMap::new();
    mcp_headers.insert("x-smg-mcp", "enabled".parse().expect("header"));
    let glm_router = router_for(GLM);
    for (top_k, expected) in [(0, StatusCode::BAD_REQUEST), (40, StatusCode::BAD_GATEWAY)] {
        let req = validated_request(json!({
            "model": GLM, "max_tokens": 64, "top_k": top_k,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "mcp_toolset", "mcp_server_name": "dead"}],
            "mcp_servers": [{"type": "url", "name": "dead", "url": format!("http://{}", dead_mcp.addr())}],
        }))
        .await;
        assert_eq!(
            glm_router
                .route_messages(Some(&mcp_headers), &tenant, req, GLM)
                .await
                .status(),
            expected,
            "top_k={top_k}"
        );
    }

    server.abort();
}
