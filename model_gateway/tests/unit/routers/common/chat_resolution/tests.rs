use std::sync::Arc;

use async_trait::async_trait;
use axum::{
    body::to_bytes,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use openai_protocol::{
    chat::ChatCompletionRequest, model_card::ModelCard, validated::ChatIngressResolver,
    worker::WorkerStatus,
};
use serde_json::{json, Value};
use smg_external_router::tenant::{TenantKey, TenantRequestMeta};
use smg_worker::identity::basic::{ConnectionMode, Worker};

use super::*;
use crate::routers::{
    factory::router_ids, gateway::Gateway, grpc::backend_client::BasicWorkerBuilder, RouterTrait,
};

#[derive(Debug)]
struct EchoModelRouter;

#[async_trait]
impl RouterTrait for EchoModelRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<ChatCompletionRequest>,
        model_id: &str,
    ) -> Response {
        (StatusCode::OK, model_id.to_string()).into_response()
    }

    fn router_type(&self) -> &'static str {
        "echo"
    }
}

fn worker_with_card(url: &str, card: Option<ModelCard>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .connection_mode(ConnectionMode::Http)
        .status(WorkerStatus::Ready);
    if let Some(card) = card {
        builder = builder.model(card);
    }
    Arc::new(builder.build())
}

async fn response_code(resp: Response) -> (StatusCode, Value) {
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.expect("body");
    (status, serde_json::from_slice(&bytes).expect("json"))
}

#[tokio::test]
async fn sole_model_for_chat_resolves_one_model_and_refuses_zero_or_several() {
    let reg = WorkerRegistry::new();
    let (status, body) = response_code(sole_model_for_chat(&reg, None).unwrap_err()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"]["code"], "no_available_workers");

    let untagged = reg
        .register(worker_with_card("http://untagged:8080", None))
        .expect("register untagged");
    let (status, body) = response_code(sole_model_for_chat(&reg, None).unwrap_err()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "missing_required_parameter");
    assert_eq!(body["error"]["param"], "model");

    let first = reg
        .register(worker_with_card(
            "http://first:8080",
            Some(ModelCard::new("moonshotai/Kimi-K3")),
        ))
        .expect("register first");
    assert_eq!(
        sole_model_for_chat(&reg, None).expect("sole named model"),
        "moonshotai/Kimi-K3"
    );

    reg.register(worker_with_card(
        "http://second:8080",
        Some(ModelCard::new("MiniMax-M2")),
    ))
    .expect("register second");
    let (status, body) = response_code(sole_model_for_chat(&reg, None).unwrap_err()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["code"], "missing_required_parameter");
    assert_eq!(body["error"]["param"], "model");

    reg.remove(&untagged);
    reg.remove(&first);
    assert_eq!(
        sole_model_for_chat(&reg, None).expect("remaining sole model"),
        "MiniMax-M2"
    );
}

#[tokio::test]
async fn pinned_ingress_resolution_prevents_routing_to_a_replacement_model_after_removal() {
    let registry = Arc::new(WorkerRegistry::new());
    let gateway = Gateway::new(Arc::clone(&registry));
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(EchoModelRouter));

    let kimi_id = registry
        .register(worker_with_card(
            "http://kimi:8080",
            Some(ModelCard::new("moonshotai/Kimi-K3").with_alias("fast")),
        ))
        .expect("register kimi");
    let resolver = GatewayChatResolver {
        registry: Arc::clone(&registry),
        scope: None,
        enable_igw: true,
    };
    let resolved = resolver.resolve_model("fast");
    assert_eq!(resolved.canonical.as_deref(), Some("moonshotai/Kimi-K3"));

    registry.remove(&kimi_id);
    registry
        .register(worker_with_card(
            "http://llama:8080",
            Some(ModelCard::new("fast")),
        ))
        .expect("register replacement under alias name");

    let tenant = TenantRequestMeta::new(TenantKey::new("t")).with_extension(IngressResolvedModel {
        requested: "fast".to_string(),
        canonical: resolved.canonical,
        direct_served: resolved.direct_served,
    });
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "fast",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("chat request");
    let resp = gateway
        .route_chat(None, &tenant, Arc::new(req), "fast")
        .await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn pinned_direct_served_model_does_not_fall_back_to_shadowed_alias_after_removal() {
    let registry = Arc::new(WorkerRegistry::new());
    let gateway = Gateway::new(Arc::clone(&registry));
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(EchoModelRouter));

    let direct_id = registry
        .register(worker_with_card(
            "http://gpt:8080",
            Some(ModelCard::new("gpt-5.4")),
        ))
        .expect("register direct gpt-5.4");
    registry
        .register(worker_with_card(
            "http://ds:8080",
            Some(ModelCard::new("deepseek-v4-pro").with_alias("gpt-5.4")),
        ))
        .expect("register deepseek");

    let resolver = GatewayChatResolver {
        registry: Arc::clone(&registry),
        scope: None,
        enable_igw: true,
    };
    let resolved = resolver.resolve_model("gpt-5.4");
    assert!(resolved.direct_served);
    assert!(resolved.canonical.is_none());

    registry.remove(&direct_id);

    let tenant = TenantRequestMeta::new(TenantKey::new("t")).with_extension(IngressResolvedModel {
        requested: "gpt-5.4".to_string(),
        canonical: resolved.canonical,
        direct_served: resolved.direct_served,
    });
    let req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("chat request");
    let resp = gateway
        .route_chat(None, &tenant, Arc::new(req), "gpt-5.4")
        .await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn scoped_sole_model_and_alias_resolution_stay_within_the_requested_inference_pool() {
    use smg_worker::inference_pool::InferencePoolKey;

    let registry = Arc::new(WorkerRegistry::new());
    let pool_a = InferencePoolKey::new("ml", "pool-a").expect("pool a");
    let pool_b = InferencePoolKey::new("ml", "pool-b").expect("pool b");
    let scope_a = Arc::new(InferencePoolScope::new(pool_a.clone(), None));
    let scope_b = Arc::new(InferencePoolScope::new(pool_b.clone(), None));

    let mut w_a = BasicWorkerBuilder::new("http://pool-a:8080")
        .connection_mode(ConnectionMode::Http)
        .status(WorkerStatus::Ready)
        .model(ModelCard::new("moonshotai/Kimi-K3").with_alias("fast"));
    w_a = w_a.inference_pool(pool_a);
    registry
        .register(Arc::new(w_a.build()))
        .expect("register pool a");

    let mut w_b = BasicWorkerBuilder::new("http://pool-b:8080")
        .connection_mode(ConnectionMode::Http)
        .status(WorkerStatus::Ready)
        .model(ModelCard::new("MiniMax-M2"));
    w_b = w_b.inference_pool(pool_b);
    registry
        .register(Arc::new(w_b.build()))
        .expect("register pool b");

    assert_eq!(
        sole_model_for_chat(&registry, Some(&scope_a)).expect("sole in pool-a"),
        "moonshotai/Kimi-K3"
    );
    assert_eq!(
        sole_model_for_chat(&registry, Some(&scope_b)).expect("sole in pool-b"),
        "MiniMax-M2"
    );

    let resolver_b = GatewayChatResolver {
        registry: Arc::clone(&registry),
        scope: Some(scope_b),
        enable_igw: true,
    };
    assert_eq!(
        resolver_b.resolve_model("fast"),
        ChatModelResolution::default(),
        "an alias outside the requested pool must not resolve at ingress"
    );
}
