use std::{
    any::Any,
    sync::atomic::{AtomicUsize, Ordering},
};

use async_trait::async_trait;
use axum::{
    body::to_bytes,
    http::{HeaderMap, StatusCode},
    response::IntoResponse,
    Json,
};
use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    model_card::ModelCard, worker::WorkerStatus,
};
use serde_json::{json, Value};
use smg_worker::{
    connection::engine::EngineConnection,
    health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
    identity::{
        basic::{BasicWorker, ConnectionMode, RuntimeType, Worker, WorkerMetadata, WorkerType},
        error::WorkerResult,
    },
};

use super::*;
use crate::{
    middleware::{RouteRequestMeta, TenantKey, TenantRequestMeta},
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
};

fn worker(
    registry: &WorkerRegistry,
    port: u16,
    model: &str,
    role: WorkerType,
    connection: ConnectionMode,
    runtime: RuntimeType,
) {
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{port}"))
                .model(ModelCard::new(model).with_alias(format!("{model}-alias")))
                .worker_type(role)
                .connection_mode(connection)
                .runtime_type(runtime)
                .build(),
        ))
        .unwrap();
}

fn registry() -> Arc<WorkerRegistry> {
    let registry = Arc::new(WorkerRegistry::new());
    worker(
        &registry,
        9601,
        "base",
        WorkerType::Regular,
        ConnectionMode::Grpc,
        RuntimeType::Sglang,
    );
    registry
}

#[test]
fn model_suffix_selects_a_preloaded_adapter_and_preserves_exact_names() {
    let registry = registry();
    let gateway = Gateway::new(Arc::clone(&registry));
    for base in ["base", "base-alias"] {
        let mut model = format!("{base}:adapter");
        let mut path = None;
        assert_eq!(
            gateway
                .normalize_model(None, &mut model, &mut path)
                .expect("adapter"),
            Some(base.to_string())
        );
        assert_eq!(model, base);
        assert_eq!(path.as_deref(), Some("adapter"));
    }
    worker(
        &registry,
        9602,
        "base:revision",
        WorkerType::Regular,
        ConnectionMode::Grpc,
        RuntimeType::Sglang,
    );
    for literal in [
        "base:revision",
        "base:revision-alias",
        "unknown:adapter",
        "unknown:provider:model",
    ] {
        let mut model = literal.to_string();
        let mut path = None;
        assert!(gateway
            .normalize_model(None, &mut model, &mut path)
            .unwrap()
            .is_none());
        assert_eq!(model, literal);
        assert!(path.is_none());
    }
    let mut model = "base:revision:adapter".to_string();
    let mut path = None;
    assert_eq!(
        gateway
            .normalize_model(None, &mut model, &mut path)
            .expect("nested selector"),
        Some("base:revision".to_string())
    );
}

#[test]
fn conflicting_or_empty_adapter_names_are_refused_before_routing() {
    let gateway = Gateway::new(registry());
    for (model, path) in [
        ("base:", None),
        ("base:  ", None),
        ("base:adapter", Some("other")),
    ] {
        assert_eq!(
            gateway
                .normalize_model(None, &mut model.to_string(), &mut path.map(str::to_string))
                .unwrap_err()
                .status(),
            StatusCode::BAD_REQUEST
        );
    }
    let mut model = "base:adapter".to_string();
    let mut path = Some("adapter".to_string());
    assert!(gateway
        .normalize_model(None, &mut model, &mut path)
        .unwrap()
        .is_some());
}

#[test]
fn non_sglang_and_http_model_ids_are_not_reinterpreted() {
    for (connection, runtime) in [
        (ConnectionMode::Grpc, RuntimeType::Vllm),
        (ConnectionMode::Http, RuntimeType::Sglang),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        worker(
            &registry,
            9603,
            "base",
            WorkerType::Regular,
            connection,
            runtime,
        );
        let gateway = Gateway::new(registry);
        let mut model = "base:adapter".to_string();
        let mut path = None;
        assert!(gateway
            .normalize_model(None, &mut model, &mut path)
            .unwrap()
            .is_none());
        assert_eq!(model, "base:adapter");
        assert!(path.is_none());
    }
}

#[derive(Debug)]
struct Capture(&'static str);

#[async_trait]
impl RouterTrait for Capture {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn router_type(&self) -> &'static str {
        self.0
    }
    async fn route_generate(
        &self,
        _: Option<&HeaderMap>,
        _: &TenantRequestMeta,
        body: GenerateRequest,
        model: &str,
    ) -> Response {
        Json(json!({"family": self.0, "model": model, "body_model": body.model, "lora_path": body.lora_path.or(body.lora_id), "stream": body.stream})).into_response()
    }
    async fn route_chat(
        &self,
        _: Option<&HeaderMap>,
        _: &TenantRequestMeta,
        body: Arc<ChatCompletionRequest>,
        model: &str,
    ) -> Response {
        Json(json!({"family": self.0, "model": model, "body_model": body.model, "lora_path": body.lora_path, "stream": body.stream})).into_response()
    }
    async fn route_completion(
        &self,
        _: Option<&HeaderMap>,
        _: &TenantRequestMeta,
        body: CompletionRequest,
        model: &str,
    ) -> Response {
        Json(json!({"family": self.0, "model": model, "body_model": body.model, "lora_path": body.lora_path, "stream": body.stream})).into_response()
    }
}

#[tokio::test]
async fn openai_chat_and_completion_suffixes_route_by_base_across_grpc_families() {
    for igw in [false, true] {
        for (id, label, roles) in [
            (router_ids::GRPC_REGULAR, "grpc", vec![WorkerType::Regular]),
            (
                router_ids::GRPC_PD,
                "grpc_pd",
                vec![WorkerType::Prefill, WorkerType::Decode],
            ),
            (
                router_ids::GRPC_EPD,
                "grpc_epd",
                vec![WorkerType::Encode, WorkerType::Prefill, WorkerType::Decode],
            ),
        ] {
            let registry = Arc::new(WorkerRegistry::new());
            for (index, role) in roles.into_iter().enumerate() {
                worker(
                    &registry,
                    9610 + index as u16,
                    "base",
                    role,
                    ConnectionMode::Grpc,
                    RuntimeType::Sglang,
                );
            }
            worker(
                &registry,
                9620,
                "base",
                WorkerType::Regular,
                ConnectionMode::Http,
                RuntimeType::Sglang,
            );
            let mut gateway = Gateway::new(registry);
            gateway.enable_igw = igw;
            gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(Capture("http")));
            gateway.register_router(id.clone(), Arc::new(Capture(label)));
            if !igw {
                gateway.set_default_router(id);
            }
            let meta = RouteRequestMeta::new(TenantKey::from("test"));
            for stream in [false, true] {
                for (model, path) in [
                    ("base-alias:adapter", None),
                    ("base-alias", Some("adapter")),
                ] {
                    let chat = serde_json::from_value(
                    json!({"model": model, "messages": [], "stream": stream, "lora_path": path}),
                )
                .unwrap();
                    let completion = serde_json::from_value(
                    json!({"model": model, "prompt": "hi", "stream": stream, "lora_path": path}),
                )
                .unwrap();
                    for response in [
                        gateway.route_chat(None, &meta, Arc::new(chat), model).await,
                        gateway
                            .route_completion(None, &meta, completion, model)
                            .await,
                    ] {
                        assert_eq!(response.status(), StatusCode::OK);
                        let response: Value = serde_json::from_slice(
                            &to_bytes(response.into_body(), usize::MAX).await.unwrap(),
                        )
                        .unwrap();
                        assert_eq!(
                            response,
                            json!({"family": label, "model": "base-alias", "body_model": "base-alias", "lora_path": "adapter", "stream": stream})
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn native_selectors_pin_mixed_fleets_and_preserve_http_only_routing() {
    for grpc in [true, false] {
        let registry = if grpc {
            registry()
        } else {
            Arc::new(WorkerRegistry::new())
        };
        worker(
            &registry,
            9630,
            "base",
            WorkerType::Regular,
            ConnectionMode::Http,
            RuntimeType::Sglang,
        );
        let mut gateway = Gateway::new(registry);
        gateway.enable_igw = true;
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(Capture("http")));
        if grpc {
            gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(Capture("grpc")));
        }
        let meta = RouteRequestMeta::new(TenantKey::from("test"));
        for field in ["lora_path", "lora_id"] {
            let mut request = json!({"model": "base", "text": "hi"});
            request[field] = json!("adapter");
            let response = gateway
                .route_generate(
                    None,
                    &meta,
                    serde_json::from_value(request).unwrap(),
                    "base",
                )
                .await;
            let response: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                    .unwrap();
            assert_eq!(response["family"], if grpc { "grpc" } else { "http" });
            assert_eq!(response["lora_path"], "adapter");
        }
    }
}

#[tokio::test]
async fn lora_requests_do_not_read_worker_metadata() {
    let meta = RouteRequestMeta::new(TenantKey::from("test"));
    let reads = Arc::new(AtomicUsize::new(0));
    for size in [8, 64, 512] {
        let registry = Arc::new(WorkerRegistry::new());
        let mut gateway = Gateway::new(Arc::clone(&registry));
        gateway.enable_igw = true;
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(Capture("http")));
        gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(Capture("grpc")));
        let register = |index, mode| {
            let inner = BasicWorkerBuilder::new(format!("{mode}://worker-{index}:9600"))
                .model(ModelCard::new("base"))
                .connection_mode(mode)
                .runtime_type(RuntimeType::Sglang)
                .build();
            registry
                .register(Arc::new(CountedWorker {
                    inner,
                    reads: Arc::clone(&reads),
                }))
                .expect("register")
        };
        for index in 1..size {
            register(index, ConnectionMode::Http);
        }
        let last = register(size, ConnectionMode::Grpc);
        for (model, path, family) in [
            ("base:adapter", None, "grpc"),
            ("base", Some("adapter"), "grpc"),
            ("base", Some("adapter"), "http"),
        ] {
            if family == "http" {
                registry.remove(&last).expect("remove gRPC worker");
                register(size, ConnectionMode::Http);
            }
            reads.store(0, Ordering::Relaxed);
            let chat = serde_json::from_value(json!({
                "model": model, "messages": [], "lora_path": path
            }))
            .expect("chat request");
            let response = gateway.route_chat(None, &meta, Arc::new(chat), model).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                reads.load(Ordering::Relaxed),
                0,
                "{family} {model}, {size} workers"
            );
            let bytes = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body");
            let answer: Value = serde_json::from_slice(&bytes).expect("answer");
            assert_eq!(answer["family"], family);
        }
    }
}

#[cfg(feature = "gateway-api")]
fn pool_worker(port: u16, pool: &str, mode: ConnectionMode, role: WorkerType) -> BasicWorker {
    use smg_worker::{
        inference_pool::{INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
        labels::DISCOVERY_PROVIDER_LABEL,
    };

    BasicWorkerBuilder::new(format!("{mode}://worker:{port}"))
        .model(ModelCard::new("base").with_alias("alias"))
        .worker_type(role)
        .connection_mode(mode)
        .runtime_type(RuntimeType::Sglang)
        .label(INFERENCE_POOL_LABEL, pool)
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
        .build()
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn scoped_single_router_normalizes_each_sglang_grpc_role_before_dispatch() {
    use smg_worker::inference_pool::InferencePoolKey;

    let key = InferencePoolKey::new("ml", "here").expect("key");
    let scope = InferencePoolScope::new(key, None);
    let meta = RouteRequestMeta::new(TenantKey::from("test")).with_extension(Arc::new(scope));
    for (id, role) in [
        (router_ids::GRPC_REGULAR, WorkerType::Regular),
        (router_ids::GRPC_PD, WorkerType::Prefill),
        (router_ids::GRPC_PD, WorkerType::Decode),
        (router_ids::GRPC_EPD, WorkerType::Encode),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let gateway = Gateway::new(Arc::clone(&registry));
        gateway.register_router(id, Arc::new(Capture("grpc")));
        let model = "alias:adapter";
        for (pool, expected_model, adapter) in [
            ("ml/other", model, None),
            ("ml/here", "alias", Some("adapter")),
        ] {
            let worker = pool_worker(9604, pool, ConnectionMode::Grpc, role);
            let registered = registry.register(Arc::new(worker)).expect("register");
            let chat =
                serde_json::from_value(json!({"model": model, "messages": []})).expect("chat");
            let response = gateway.route_chat(None, &meta, Arc::new(chat), model).await;
            assert_eq!(response.status(), StatusCode::OK, "{role:?} in {pool}");
            let bytes = to_bytes(response.into_body(), usize::MAX)
                .await
                .expect("body");
            let answer: Value = serde_json::from_slice(&bytes).expect("answer");
            assert_eq!(answer["model"], expected_model, "{role:?} in {pool}");
            assert_eq!(answer["body_model"], expected_model);
            assert_eq!(answer["lora_path"], json!(adapter));
            let conflicting = serde_json::from_value(json!({
                "model": model, "prompt": "hi", "lora_path": "other"
            }))
            .expect("completion");
            let response = gateway
                .route_completion(None, &meta, conflicting, model)
                .await;
            let expected = if adapter.is_some() {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::OK
            };
            assert_eq!(response.status(), expected, "{role:?} in {pool}");
            registry.remove(&registered).expect("remove");
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn scoped_adapters_use_only_their_own_regular_workers() {
    use smg_worker::{
        connection::backend_tls::BackendTlsPolicyConfig, inference_pool::InferencePoolKey,
    };

    use crate::routers::inference_pool::PoolTlsContext;

    let registry = Arc::new(WorkerRegistry::new());
    let reads = Arc::new(AtomicUsize::new(0));
    let register = |port, pool, mode, role| {
        registry
            .register(Arc::new(CountedWorker {
                inner: pool_worker(port, pool, mode, role),
                reads: Arc::clone(&reads),
            }))
            .expect("register")
    };
    register(9601, "ml/other", ConnectionMode::Grpc, WorkerType::Regular);
    register(9602, "ml/here", ConnectionMode::Http, WorkerType::Regular);
    register(9604, "ml/here", ConnectionMode::Grpc, WorkerType::Prefill);
    let mut gateway = Gateway::new(Arc::clone(&registry));
    gateway.enable_igw = true;
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(Capture("http")));
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(Capture("grpc")));
    let key = InferencePoolKey::new("ml", "here").expect("key");
    let scope = InferencePoolScope::new(key.clone(), None);
    let meta = RouteRequestMeta::new(TenantKey::from("test")).with_extension(Arc::new(scope));
    let model = "alias:adapter";
    let chat = Arc::new(
        serde_json::from_value(json!({
            "model": model, "messages": []
        }))
        .expect("chat"),
    );
    let request = || gateway.route_chat(None, &meta, Arc::clone(&chat), model);
    reads.store(0, Ordering::Relaxed);
    assert_eq!(request().await.status(), StatusCode::SERVICE_UNAVAILABLE);
    let generate: GenerateRequest = serde_json::from_value(json!({
        "model": "alias", "text": "hi", "lora_id": "adapter"
    }))
    .expect("generate");
    let response = gateway
        .route_generate(None, &meta, generate.clone(), "alias")
        .await;
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let answer: Value = serde_json::from_slice(&bytes).expect("answer");
    assert_eq!(answer["family"], "http");
    assert_eq!(answer["lora_path"], "adapter");
    assert_eq!(reads.load(Ordering::Relaxed), 0);

    let here = register(9603, "ml/here", ConnectionMode::Grpc, WorkerType::Regular);
    reads.store(0, Ordering::Relaxed);
    let completion =
        serde_json::from_value(json!({"model": model, "prompt": "hi"})).expect("completion");
    for response in [
        request().await,
        gateway
            .route_completion(None, &meta, completion, model)
            .await,
        gateway.route_generate(None, &meta, generate, "alias").await,
    ] {
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let answer: Value = serde_json::from_slice(&bytes).expect("answer");
        assert_eq!(answer["family"], "grpc");
        assert_eq!(answer["body_model"], "alias");
        assert_eq!(answer["lora_path"], "adapter");
    }
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    let tls = PoolTlsContext::new(BackendTlsPolicyConfig {
        ca_certificates: vec![],
        use_well_known_roots: true,
        sni_hostname: Some("backend.internal".to_string()),
        subject_alt_names: vec![],
        client_identity: None,
    })
    .expect("TLS context");
    let scope = InferencePoolScope::new(key, Some(Arc::new(tls)));
    let secured = RouteRequestMeta::new(TenantKey::from("test")).with_extension(Arc::new(scope));
    let response = gateway
        .route_chat(None, &secured, Arc::clone(&chat), model)
        .await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    registry.remove(&here).expect("remove in-pool gRPC worker");
    assert_eq!(request().await.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[derive(Debug)]
struct CountedWorker {
    inner: BasicWorker,
    reads: Arc<AtomicUsize>,
}

#[async_trait]
impl Worker for CountedWorker {
    fn metadata(&self) -> &WorkerMetadata {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.inner.metadata()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn url(&self) -> &str {
        self.inner.url()
    }
    fn api_key(&self) -> Option<&String> {
        self.inner.api_key()
    }
    fn worker_type(&self) -> &WorkerType {
        &self.metadata().spec.worker_type
    }
    fn connection_mode(&self) -> &ConnectionMode {
        &self.metadata().spec.connection_mode
    }
    fn status(&self) -> WorkerStatus {
        self.inner.status()
    }
    fn set_status(&self, status: WorkerStatus) {
        self.inner.set_status(status);
    }
    fn load(&self) -> usize {
        self.inner.load()
    }
    fn increment_load(&self) {
        self.inner.increment_load();
    }
    fn decrement_load(&self) {
        self.inner.decrement_load();
    }
    fn routing_key_load(&self) -> usize {
        self.inner.routing_key_load()
    }
    fn routing_key_inflight(&self, key: &str) -> usize {
        self.inner.routing_key_inflight(key)
    }
    fn increment_routing_key_load(&self, key: &str) {
        self.inner.increment_routing_key_load(key);
    }
    fn decrement_routing_key_load(&self, key: &str) {
        self.inner.decrement_routing_key_load(key);
    }
    fn processed_requests(&self) -> usize {
        self.inner.processed_requests()
    }
    fn increment_processed(&self) {
        self.inner.increment_processed();
    }
    fn circuit_breaker_state(&self) -> CircuitState {
        self.inner.circuit_breaker_state()
    }
    fn circuit_breaker_can_execute(&self) -> bool {
        self.inner.circuit_breaker_can_execute()
    }
    fn record_circuit_breaker_outcome(&self, success: bool) {
        self.inner.record_circuit_breaker_outcome(success);
    }
    fn resilience(&self) -> &ResolvedResilience {
        self.inner.resilience()
    }
    fn http_client(&self) -> Arc<reqwest::Client> {
        self.inner.http_client()
    }
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.inner.http_client_handle_if_initialized()
    }
    async fn check_health_async(&self) -> WorkerResult<()> {
        self.inner.check_health_async().await
    }
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        self.inner.engine_connection().await
    }
}
