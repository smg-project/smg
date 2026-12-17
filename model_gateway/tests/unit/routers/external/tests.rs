use std::sync::Mutex;

use axum::{http::StatusCode, response::IntoResponse};
use serde_json::{json, Value};
use smg_external_router::spec_for_provider;

use super::*;
use crate::{
    middleware::{RouteRequestMeta, TenantKey},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

/// A provider router of the kind the adapter mounts, keeping the
/// Messages request it was handed as the JSON it would post: the trait's
/// two required methods, every other route its default.
#[derive(Debug, Default)]
struct RecordingProvider {
    posted: Mutex<Option<Value>>,
    responses_posted: Mutex<Option<(String, Value)>>,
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

    async fn route_responses(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        body: ResponsesRequest,
        model_id: &str,
    ) -> Response {
        let posted = serde_json::to_value(&body).expect("a request serializes");
        *self.responses_posted.lock().expect("the recorder") = Some((model_id.to_string(), posted));
        StatusCode::OK.into_response()
    }
}

/// A Messages request reaches its provider without the gateway's `rid`:
/// a thread turn carries the id the gateway minted, a plain request the
/// client's own, and a provider refuses the unknown field.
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

/// The adapter holds a worker's load under the request's routing key:
/// the key the header names counts on the worker until the hold drops,
/// and a request without the header holds unkeyed load.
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

#[tokio::test]
async fn external_router_rejects_ultra_for_preserved_zai_slot_and_preserves_external_model_id() {
    use axum::body::to_bytes;
    use openai_protocol::{model_card::ModelCard, profile::ProviderProfile};

    let slot = "external-ultra-test/slot";
    let ds = "external-ultra-test/deepseek-v4-pro";
    let ds_alias = "external-ultra-test/ds-card-alias";
    ProviderProfile::register_model_aliases([("external-ultra-test/glm-5.3", slot), (slot, ds)]);

    let registry = Arc::new(WorkerRegistry::new());
    let zai_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://external-zai.example")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(slot))
            .build(),
    );
    registry
        .register(zai_worker)
        .expect("register zai slot worker");
    let ds_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("https://external-ds.example")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(ds).with_alias(ds_alias))
            .build(),
    );
    registry
        .register(ds_worker)
        .expect("register ds external worker");

    let provider = Arc::new(RecordingProvider::default());
    let adapter = ExternalRouterAdapter {
        spec: spec_for_provider(None).expect("the OpenAI-compatible spec"),
        inner: provider.clone(),
        rate_limit_manager: None,
        worker_registry: registry,
    };
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("test-tenant"));

    // A registered external `slot` worker preserves the Z.ai contract and must
    // refuse `ultra` even when `slot=deepseek-v4-pro` deferred body validation.
    let ultra_slot: ResponsesRequest = serde_json::from_value(json!({
        "model": slot,
        "input": "hello",
        "reasoning": { "effort": "ultra" }
    }))
    .expect("responses request");
    let resp = adapter
        .route_responses(None, &tenant_meta, ultra_slot, slot)
        .await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let body_bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let err: Value = serde_json::from_slice(&body_bytes).unwrap();
    assert_eq!(err["error"]["code"], "reasoning_effort_not_allowed");
    assert_eq!(err["error"]["param"], "reasoning.effort");
    assert!(
        provider.responses_posted.lock().unwrap().is_none(),
        "rejected ultra request must never reach external provider"
    );

    // Allowed effort on the external `slot` worker forwards without rewriting.
    let high_slot: ResponsesRequest = serde_json::from_value(json!({
        "model": slot,
        "input": "hello",
        "reasoning": { "effort": "high" }
    }))
    .expect("responses request");
    let ok_slot = adapter
        .route_responses(None, &tenant_meta, high_slot, slot)
        .await;
    assert_eq!(ok_slot.status(), StatusCode::OK);
    let (forwarded_model, forwarded_body) = provider
        .responses_posted
        .lock()
        .unwrap()
        .take()
        .expect("forwarded slot request");
    assert_eq!(forwarded_model, slot);
    assert_eq!(forwarded_body["model"], slot);

    // A DeepSeek card alias on an external worker allows `ultra` and forwards
    // the caller's model name verbatim without rewriting to canonical `ds`.
    let ultra_ds: ResponsesRequest = serde_json::from_value(json!({
        "model": ds_alias,
        "input": "hello",
        "reasoning": { "effort": "ultra" }
    }))
    .expect("responses request");
    let ok_ds = adapter
        .route_responses(None, &tenant_meta, ultra_ds, ds_alias)
        .await;
    assert_eq!(ok_ds.status(), StatusCode::OK);
    let (forwarded_model, forwarded_body) = provider
        .responses_posted
        .lock()
        .unwrap()
        .take()
        .expect("forwarded ds request");
    assert_eq!(forwarded_model, ds_alias);
    assert_eq!(forwarded_body["model"], ds_alias);
}
