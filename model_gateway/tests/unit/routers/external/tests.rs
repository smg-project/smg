use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Mutex,
};

use axum::{body::to_bytes, http::StatusCode, response::IntoResponse};
use bytes::Bytes;
use openai_protocol::model_card::ModelCard;
use serde_json::{json, Value};
use smg_external_router::spec_for_provider;
use smg_grand_central::document::PolicySpec;
use smg_worker::worker::WorkerStatus;
use tokio::sync::Notify;

use super::*;
use crate::{
    app_context::AppContextBuilder,
    config::{PolicyConfig, RouterConfig},
    middleware::{RouteRequestMeta, TenantKey},
    routers::{error::extract_error_code_from_response, grpc::backend_client::BasicWorkerBuilder},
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
        policy_registry: Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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
        policy_registry: Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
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

#[derive(Debug, Default)]
struct UsageStubProvider {
    calls: AtomicUsize,
}

#[async_trait]
impl ExternalRouter for UsageStubProvider {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "stub-usage"
    }

    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: ChatCompletionRequest,
        _model_id: &str,
    ) -> Response {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let body = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 200,
                "total_tokens": 210
            }
        });
        (StatusCode::OK, axum::Json(body)).into_response()
    }
}

fn stub_usage_spec() -> ExternalRouterSpec {
    ExternalRouterSpec {
        router_id: "stub-usage",
        backend: "openai",
        label: "Stub",
        feature: "openai",
        serves: |_| true,
        fallback: true,
        compiled: true,
        build: |_| {
            Box::pin(async {
                Ok(Arc::new(UsageStubProvider::default()) as Arc<dyn ExternalRouter>)
            })
        },
    }
}

fn chat_request(model: &str, text: &str) -> Arc<ChatCompletionRequest> {
    Arc::new(
        serde_json::from_value(json!({
            "model": model,
            "messages": [{"role": "user", "content": text}],
        }))
        .expect("a chat request"),
    )
}

async fn mounted_with_spec(spec: PolicySpec) -> (Box<dyn RouterTrait>, AppContext) {
    let config = RouterConfig {
        grand_central: true,
        enable_igw: true,
        policy_spec: Some(spec),
        ..RouterConfig::default()
    };
    let ctx = AppContextBuilder::from_config(config, 30, None, None)
        .await
        .expect("app context builder")
        .build()
        .expect("app context");
    let worker = BasicWorkerBuilder::new("https://provider.example")
        .runtime_type(RuntimeType::External)
        .models(vec![
            ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI)
        ])
        .build();
    worker.set_status(WorkerStatus::Ready);
    ctx.worker_registry.register(Arc::new(worker));
    let adapter = ExternalRouterAdapter::mount(stub_usage_spec(), &ctx)
        .await
        .expect("mounted adapter");
    (adapter, ctx)
}

#[tokio::test]
async fn provider_chat_request_is_refused_by_spec_request_rate_limit() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "provider_rpm": {
                "share": 1.0,
                "rate_limits": [{
                    "requests_per_minute": 1,
                    "mode": "enforce",
                    "refusal": {
                        "status": 429,
                        "headers": { "x-admission-source": "spec" }
                    }
                }]
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "default",
            "admission": "provider_rpm"
        }]
    }))
    .expect("a valid policy spec");

    let (adapter, _ctx) = mounted_with_spec(spec).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));
    let bob = RouteRequestMeta::new(TenantKey::from("auth:bob"));

    let first = adapter
        .route_chat(None, &alice, chat_request("gpt-4o", "hello"), "gpt-4o")
        .await;
    assert_eq!(
        first.status(),
        StatusCode::OK,
        "first request within budget passes"
    );

    let second = adapter
        .route_chat(None, &alice, chat_request("gpt-4o", "hello"), "gpt-4o")
        .await;
    assert_eq!(
        second.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "second request for the same tenant is refused by the spec rate limit"
    );
    assert_eq!(
        extract_error_code_from_response(&second),
        "policy_rate_limit_exceeded"
    );
    assert!(
        second.headers().contains_key(http::header::RETRY_AFTER),
        "rate limit refusal carries Retry-After"
    );
    assert_eq!(
        second
            .headers()
            .get("x-admission-source")
            .and_then(|v| v.to_str().ok()),
        Some("spec"),
        "custom refusal header is applied"
    );

    let other_tenant = adapter
        .route_chat(None, &bob, chat_request("gpt-4o", "hello"), "gpt-4o")
        .await;
    assert_eq!(
        other_tenant.status(),
        StatusCode::OK,
        "per-tenant limit keeps other tenants independent"
    );
}

#[tokio::test]
async fn provider_chat_token_rate_limit_trues_up_on_completion_usage() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "provider_tpm": {
                "share": 1.0,
                "rate_limits": [{
                    "tokens_per_minute": 100,
                    "mode": "enforce"
                }]
            }
        },
        "bindings": [{
            "match": { "model": "gpt-4o" },
            "profile": "default",
            "admission": "provider_tpm"
        }]
    }))
    .expect("a valid policy spec");

    let (adapter, _ctx) = mounted_with_spec(spec).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));

    let first = adapter
        .route_chat(None, &alice, chat_request("gpt-4o", "hi"), "gpt-4o")
        .await;
    assert_eq!(first.status(), StatusCode::OK, "first small request passes");

    let second = adapter
        .route_chat(None, &alice, chat_request("gpt-4o", "hi"), "gpt-4o")
        .await;
    assert_eq!(
        second.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "actual usage of 210 tokens trues up and exhausts the 100 TPM budget"
    );
    assert_eq!(
        extract_error_code_from_response(&second),
        "policy_rate_limit_exceeded"
    );
}

#[derive(Debug)]
struct ControlledProvider {
    calls: AtomicUsize,
    saw_include_usage: AtomicBool,
    entered: Arc<Notify>,
    release: Arc<Notify>,
    block_first: AtomicBool,
    fail_all: AtomicBool,
}

impl ControlledProvider {
    fn new(block_first: bool, fail_all: bool) -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicUsize::new(0),
            saw_include_usage: AtomicBool::new(false),
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
            block_first: AtomicBool::new(block_first),
            fail_all: AtomicBool::new(fail_all),
        })
    }
}

#[async_trait]
impl ExternalRouter for ControlledProvider {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "stub-controlled"
    }

    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        body: ChatCompletionRequest,
        _model_id: &str,
    ) -> Response {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if body.stream_options.as_ref().and_then(|o| o.include_usage) == Some(true) {
            self.saw_include_usage.store(true, Ordering::SeqCst);
        }
        if self.block_first.swap(false, Ordering::SeqCst) {
            self.entered.notify_one();
            self.release.notified().await;
        }
        if self.fail_all.load(Ordering::SeqCst) {
            return (StatusCode::BAD_GATEWAY, "upstream error").into_response();
        }
        if body.stream {
            let chunks: Vec<Result<Bytes, std::io::Error>> = vec![
                Ok(Bytes::from(
                    "data: {\"id\":\"c1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n",
                )),
                Ok(Bytes::from(
                    "data: {\"id\":\"c1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":200}}\n\n",
                )),
                Ok(Bytes::from("data: [DONE]\n\n")),
            ];
            let stream = futures_util::stream::iter(chunks);
            return Response::builder()
                .status(StatusCode::OK)
                .header(http::header::CONTENT_TYPE, "text/event-stream")
                .body(Body::from_stream(stream))
                .expect("stream response");
        }
        let body = json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "choices": [],
            "usage": { "prompt_tokens": 10, "completion_tokens": 200 }
        });
        (StatusCode::OK, axum::Json(body)).into_response()
    }
}

async fn adapter_with(
    spec: Option<PolicySpec>,
    grand_central: bool,
    provider: Arc<ControlledProvider>,
) -> (Arc<ExternalRouterAdapter>, AppContext) {
    let config = RouterConfig {
        grand_central,
        enable_igw: true,
        policy_spec: spec,
        ..RouterConfig::default()
    };
    let ctx = AppContextBuilder::from_config(config, 30, None, None)
        .await
        .expect("app context builder")
        .build()
        .expect("app context");
    let worker = BasicWorkerBuilder::new("https://provider.example")
        .runtime_type(RuntimeType::External)
        .models(vec![
            ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI)
        ])
        .build();
    worker.set_status(WorkerStatus::Ready);
    ctx.worker_registry.register(Arc::new(worker));
    let adapter = Arc::new(ExternalRouterAdapter {
        spec: spec_for_provider(None).expect("OpenAI spec"),
        inner: provider,
        rate_limit_manager: ctx.rate_limit_manager.clone(),
        worker_registry: ctx.worker_registry.clone(),
        policy_registry: ctx.policy_registry.clone(),
    });
    (adapter, ctx)
}

#[tokio::test]
async fn provider_chat_streaming_token_limit_injects_strips_usage_frame_and_trues_up() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "provider_tpm": {
                "share": 1.0,
                "rate_limits": [{ "tokens_per_minute": 100, "mode": "enforce" }]
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "default",
            "admission": "provider_tpm"
        }]
    }))
    .expect("valid spec");
    let provider = ControlledProvider::new(false, false);
    let (adapter, _ctx) = adapter_with(Some(spec), true, Arc::clone(&provider)).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));
    let stream_req: Arc<ChatCompletionRequest> = Arc::new(
        serde_json::from_value(json!({
            "model": "gpt-4o",
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("stream chat request"),
    );

    let first = adapter
        .route_chat(None, &alice, Arc::clone(&stream_req), "gpt-4o")
        .await;
    assert_eq!(first.status(), StatusCode::OK);
    let body = to_bytes(first.into_body(), usize::MAX)
        .await
        .expect("stream bytes");
    let text = String::from_utf8(body.to_vec()).expect("utf8 stream");
    assert!(
        provider.saw_include_usage.load(Ordering::SeqCst),
        "gateway injects stream_options.include_usage when spec limits tokens"
    );
    assert!(
        !text.contains("\"usage\""),
        "injected usage-only SSE frame is stripped before reaching client: {text}"
    );
    assert!(
        text.contains("\"content\":\"hi\""),
        "content delta preserved"
    );

    let second = adapter.route_chat(None, &alice, stream_req, "gpt-4o").await;
    assert_eq!(
        second.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "streaming usage true-up exhausts the 100 TPM budget"
    );
    assert_eq!(
        extract_error_code_from_response(&second),
        "policy_rate_limit_exceeded"
    );
}

#[tokio::test]
async fn provider_request_honors_spec_hold_sheds_when_full_and_wakes_on_completion() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 2, "max": 2 },
                    "queues": [{ "priority": 0, "size": 1, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "default",
            "admission": "provider_hold"
        }]
    }))
    .expect("valid hold spec");
    let provider = ControlledProvider::new(true, false);
    let (adapter, _ctx) = adapter_with(Some(spec), true, Arc::clone(&provider)).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));

    let second_started = Arc::new(Notify::new());
    let (r1, r2, req3) = tokio::join!(
        adapter.route_chat(None, &alice, chat_request("gpt-4o", "first"), "gpt-4o"),
        async {
            provider.entered.notified().await;
            second_started.notify_one();
            adapter
                .route_chat(None, &alice, chat_request("gpt-4o", "second"), "gpt-4o")
                .await
        },
        async {
            second_started.notified().await;
            tokio::time::sleep(Duration::from_millis(25)).await;
            assert_eq!(
                provider.calls.load(Ordering::SeqCst),
                1,
                "second request waits in hold rather than entering provider"
            );
            let resp = adapter
                .route_chat(None, &alice, chat_request("gpt-4o", "third"), "gpt-4o")
                .await;
            provider.release.notify_one();
            resp
        },
    );
    assert_eq!(
        req3.status(),
        StatusCode::TOO_MANY_REQUESTS,
        "third request sheds when hold queue of size 1 is full"
    );
    assert_eq!(extract_error_code_from_response(&req3), "policy_hold_full");
    assert_eq!(
        req3.headers()
            .get(http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("2")
    );
    assert_eq!(r1.status(), StatusCode::OK);
    assert_eq!(
        r2.status(),
        StatusCode::OK,
        "releasing req1 wakes held req2 and dispatches it"
    );
    assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn provider_request_hold_times_out_with_429_and_retry_after() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "provider_hold": {
                "share": 1.0,
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 3, "max": 3 },
                    "queues": [{ "priority": 0, "size": 2, "timeout_ms": 40 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "default",
            "admission": "provider_hold"
        }]
    }))
    .expect("valid hold spec");
    let provider = ControlledProvider::new(true, false);
    let (adapter, _ctx) = adapter_with(Some(spec), true, Arc::clone(&provider)).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));

    let (r1, timed_out) = tokio::join!(
        adapter.route_chat(None, &alice, chat_request("gpt-4o", "first"), "gpt-4o"),
        async {
            provider.entered.notified().await;
            let resp = adapter
                .route_chat(None, &alice, chat_request("gpt-4o", "second"), "gpt-4o")
                .await;
            provider.release.notify_one();
            resp
        },
    );
    assert_eq!(timed_out.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        extract_error_code_from_response(&timed_out),
        "policy_hold_timeout"
    );
    assert!(timed_out.headers().contains_key(http::header::RETRY_AFTER));
    assert_eq!(r1.status(), StatusCode::OK);
}

#[tokio::test]
async fn provider_failed_response_does_not_true_up_output_tokens_and_releases_hold() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "provider_gate": {
                "share": 1.0,
                "rate_limits": [{ "tokens_per_minute": 100, "mode": "enforce" }],
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [{ "priority": 0, "size": 1, "timeout_ms": 100 }]
                }
            }
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "default",
            "admission": "provider_gate"
        }]
    }))
    .expect("valid spec");
    let provider = ControlledProvider::new(false, true);
    let (adapter, _ctx) = adapter_with(Some(spec), true, Arc::clone(&provider)).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));

    let failed = adapter
        .route_chat(None, &alice, chat_request("gpt-4o", "hi"), "gpt-4o")
        .await;
    assert_eq!(failed.status(), StatusCode::BAD_GATEWAY);

    provider.fail_all.store(false, Ordering::SeqCst);
    let next = adapter
        .route_chat(None, &alice, chat_request("gpt-4o", "hi"), "gpt-4o")
        .await;
    assert_eq!(
        next.status(),
        StatusCode::OK,
        "failed response releases hold slot and leaves remaining token budget usable"
    );
}

#[tokio::test]
async fn provider_request_passes_through_when_unconstrained() {
    let provider_off = ControlledProvider::new(false, false);
    let (adapter_off, _ctx_off) = adapter_with(None, false, Arc::clone(&provider_off)).await;
    let alice = RouteRequestMeta::new(TenantKey::from("auth:alice"));
    for _ in 0..3 {
        let resp = adapter_off
            .route_chat(None, &alice, chat_request("gpt-4o", "hi"), "gpt-4o")
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    let other_only: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "local_only": {
                "share": 1.0,
                "rate_limits": [{ "requests_per_minute": 1, "mode": "enforce" }]
            }
        },
        "bindings": [{
            "match": { "model": "local-llama" },
            "profile": "default",
            "admission": "local_only"
        }]
    }))
    .expect("valid spec");
    let provider_unmatched = ControlledProvider::new(false, false);
    let (adapter_unmatched, _ctx) =
        adapter_with(Some(other_only), true, Arc::clone(&provider_unmatched)).await;
    for _ in 0..3 {
        let resp = adapter_unmatched
            .route_chat(None, &alice, chat_request("gpt-4o", "hi"), "gpt-4o")
            .await;
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "unmatched provider model passes through with no admission limit"
        );
    }
}
