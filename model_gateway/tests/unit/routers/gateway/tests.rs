use std::collections::HashMap;

use async_trait::async_trait;
use axum::{http::StatusCode, response::IntoResponse};
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::basic::{RuntimeType, Worker, WorkerType},
};

use super::*;
use crate::{
    config::types::{PolicyConfig, RoutingKeyOverrideConfig},
    middleware::{RouteRequestMeta, TenantKey},
    routers::{
        common::snapshot::WorkerRegistry, factory::router_ids,
        grpc::backend_client::BasicWorkerBuilder, tests::error_shape,
    },
};

#[derive(Debug)]
struct StubRouter;

#[async_trait]
impl RouterTrait for StubRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_messages_count_tokens(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: CountMessageTokensRequest,
        _model_id: &str,
    ) -> Response {
        StatusCode::OK.into_response()
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: GenerateRequest,
        _model_id: &str,
    ) -> Response {
        (StatusCode::OK, "routed").into_response()
    }

    fn router_type(&self) -> &'static str {
        "stub"
    }
}

#[derive(Debug)]
struct PdStubRouter;

#[async_trait]
impl RouterTrait for PdStubRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: GenerateRequest,
        _model_id: &str,
    ) -> Response {
        (StatusCode::OK, "pd-routed").into_response()
    }

    fn router_type(&self) -> &'static str {
        "pd"
    }
}

#[derive(Debug)]
struct EpdStubRouter;

#[async_trait]
impl RouterTrait for EpdStubRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: GenerateRequest,
        _model_id: &str,
    ) -> Response {
        (StatusCode::OK, "epd-routed").into_response()
    }

    fn router_type(&self) -> &'static str {
        "epd"
    }
}

fn test_gateway(enable_igw: bool) -> Arc<Gateway> {
    let mut manager = Gateway::new(Arc::new(WorkerRegistry::new()));
    manager.enable_igw = enable_igw;
    let manager = Arc::new(manager);
    manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    manager
}

/// The default router is whatever is mounted under its id, whenever it
/// is mounted: named before its router, it is no router until the mount;
/// mounted again under its id, it reads the new router; another router
/// mounted beside it does not move it.
#[test]
fn the_default_router_follows_the_router_mounted_under_its_id() {
    let gateway = test_gateway(false);
    gateway.set_default_router(router_ids::HTTP_PD);
    assert!(gateway.select_router_for_request(None).is_none());

    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    let mounted = gateway
        .select_router_for_request(None)
        .expect("the default, once mounted");

    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    let remounted = gateway
        .select_router_for_request(None)
        .expect("the default, mounted again");
    assert!(!Arc::ptr_eq(&mounted, &remounted));

    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(PdStubRouter));
    let still = gateway
        .select_router_for_request(Some("any-model"))
        .expect("the default, with another router beside it");
    assert!(Arc::ptr_eq(&remounted, &still));
}

/// A lone router speaks for itself — a forward-capable one keeps
/// streaming enabled, a buffering one shows its derived reason — and
/// more than one router makes dispatch model-addressed.
#[test]
fn body_policy_delegates_to_a_lone_router_and_buffers_multi_router() {
    #[derive(Debug)]
    struct ForwardStubRouter;

    #[async_trait]
    impl RouterTrait for ForwardStubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn request_body_policy(&self) -> BodyPolicy {
            BodyPolicy::ForwardCapable
        }

        fn router_type(&self) -> &'static str {
            "stub_forward"
        }
    }

    let forward_manager = {
        let mut m = Gateway::new(Arc::new(WorkerRegistry::new()));
        m.enable_igw = false;
        let m = Arc::new(m);
        m.register_router(router_ids::HTTP_REGULAR, Arc::new(ForwardStubRouter));
        m
    };
    assert_eq!(
        forward_manager.request_body_policy(),
        BodyPolicy::ForwardCapable
    );

    let manager = test_gateway(false);
    assert_eq!(
        manager.request_body_policy(),
        BodyPolicy::MustBuffer("stub")
    );

    let pd_manager = {
        let mut m = Gateway::new(Arc::new(WorkerRegistry::new()));
        m.enable_igw = false;
        let m = Arc::new(m);
        m.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        m
    };
    assert_eq!(
        pd_manager.request_body_policy(),
        BodyPolicy::MustBuffer("pd")
    );

    let manager = test_gateway(false);
    manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    assert_eq!(
        manager.request_body_policy(),
        BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
    );
}

#[test]
fn igw_body_policy_resolves_http_regular_only_when_every_worker_is_non_external_http_regular() {
    use smg_worker::identity::basic::BasicWorker;

    #[derive(Debug)]
    struct ForwardStubRouter;

    #[async_trait]
    impl RouterTrait for ForwardStubRouter {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn request_body_policy(&self) -> BodyPolicy {
            BodyPolicy::ForwardCapable
        }

        fn router_type(&self) -> &'static str {
            "stub_forward"
        }
    }

    assert_eq!(
        ROUTER_FAMILIES[HTTP_REGULAR_FAMILY].router,
        router_ids::HTTP_REGULAR
    );

    let igw_with = |workers: Vec<BasicWorker>| {
        let registry = Arc::new(WorkerRegistry::new());
        for worker in workers {
            registry.register(Arc::new(worker)).expect("register");
        }
        let mut m = Gateway::new(registry);
        m.enable_igw = true;
        let m = Arc::new(m);
        m.register_router(router_ids::HTTP_REGULAR, Arc::new(ForwardStubRouter));
        m.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
        m
    };

    let http_named = || {
        BasicWorkerBuilder::new("http://10.0.0.1:8000")
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("m"))
            .build()
    };
    let http_untagged = || {
        BasicWorkerBuilder::new("http://10.0.0.2:8000")
            .connection_mode(ConnectionMode::Http)
            .build()
    };
    let grpc_regular = || {
        BasicWorkerBuilder::new("grpc://10.0.0.3:8000")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build()
    };
    let http_prefill = || {
        BasicWorkerBuilder::new("http://10.0.0.4:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Prefill)
            .model(ModelCard::new("m"))
            .build()
    };
    let external = || {
        BasicWorkerBuilder::new("https://api.example.com")
            .connection_mode(ConnectionMode::Http)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m"))
            .build()
    };

    let empty = igw_with(vec![]);
    assert_eq!(
        empty.request_body_policy(),
        BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
    );
    assert!(empty
        .forward_capable_router("/v1/chat/completions")
        .is_err());

    let named_only = igw_with(vec![http_named()]);
    assert_eq!(named_only.request_body_policy(), BodyPolicy::ForwardCapable);
    assert!(named_only
        .forward_capable_router("/v1/chat/completions")
        .is_ok());
    assert!(named_only.forward_capable_router("/generate").is_ok());

    // Untagged-only IGW fleet: chat streams, but `/generate` buffers so
    // `route_generate` can still reject model-less requests with `missing_model`.
    let untagged_only = igw_with(vec![http_untagged()]);
    assert_eq!(
        untagged_only.request_body_policy(),
        BodyPolicy::ForwardCapable
    );
    assert!(untagged_only
        .forward_capable_router("/v1/chat/completions")
        .is_ok());
    assert_eq!(
        untagged_only.forward_capable_router("/generate").err(),
        Some(REASON_MODEL_SELECTION)
    );

    for mixed in [
        vec![http_named(), grpc_regular()],
        vec![http_named(), http_prefill()],
        vec![http_named(), external()],
        vec![external()],
        vec![grpc_regular()],
    ] {
        let gw = igw_with(mixed);
        assert_eq!(
            gw.request_body_policy(),
            BodyPolicy::MustBuffer(REASON_MODEL_SELECTION)
        );
        assert_eq!(
            gw.forward_capable_router("/v1/chat/completions").err(),
            Some(REASON_MODEL_SELECTION)
        );
    }
}

fn test_tenant_meta() -> TenantRequestMeta {
    RouteRequestMeta::new(TenantKey::from("test-tenant"))
}

fn body<T: serde::de::DeserializeOwned>(json: serde_json::Value) -> T {
    serde_json::from_value(json).expect("a request body")
}

/// With no router registered, each answer the gateway gives on its own is
/// the JSON error object: a 503 `no_routers` where it has no router to
/// ask, a 404 `no_router` where no router serves the request's model,
/// with the endpoint's own message or the shared one.
#[tokio::test]
async fn a_gateway_without_routers_answers_the_json_error_object() {
    use serde_json::json;

    let gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
    let meta = test_tenant_meta();
    let empty = || Request::new(Body::empty());
    let unavailable = [
        (
            gateway.health_generate(empty()).await,
            "No routers with healthy workers available",
        ),
        (
            gateway.get_server_info(empty()).await,
            "No routers available",
        ),
        (
            gateway.get_model_info(empty()).await,
            "No routers available",
        ),
    ];
    for (answer, message) in unavailable {
        assert_eq!(
            error_shape(answer).await,
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "no_routers".to_owned(),
                message.to_owned()
            )
        );
    }
    let not_found = [
        (
            gateway
                .route_responses(None, &meta, body(json!({"model": "m", "input": "hi"})), "m")
                .await,
            "No router available to handle responses request",
        ),
        (
            gateway
                .route_interactions(None, &meta, body(json!({"input": "hi"})), Some("m"))
                .await,
            "No router available to handle interactions request",
        ),
        (
            gateway.cancel_response(None, &meta, "resp_1").await,
            "No router available to cancel response 'resp_1'",
        ),
        (
            gateway
                .route_rerank(
                    None,
                    &meta,
                    body(json!({"query": "q", "documents": ["d"], "model": "m"})),
                    "m",
                )
                .await,
            "No router available for rerank request",
        ),
        (
            gateway
                .route_realtime_session(None, None, &body(json!({"type": "realtime"})))
                .await,
            "No router available for realtime session request",
        ),
        (
            gateway
                .route_realtime_client_secret(
                    None,
                    None,
                    &body(json!({"session": {"type": "realtime"}})),
                )
                .await,
            "No router available for realtime client secret request",
        ),
        (
            gateway
                .route_realtime_transcription_session(
                    None,
                    None,
                    &body(json!({"type": "transcription"})),
                )
                .await,
            "No router available for realtime transcription request",
        ),
        (
            gateway.route_realtime_ws(empty(), "m").await,
            "No router available for realtime WebSocket request",
        ),
        (
            gateway.route_realtime_webrtc(empty(), "m").await,
            "No router available for realtime WebRTC request",
        ),
        (
            gateway
                .route_chat(
                    None,
                    &meta,
                    Arc::new(body(
                        json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
                    )),
                    "m",
                )
                .await,
            "No router available for this request",
        ),
        (
            gateway
                .route_completion(
                    None,
                    &meta,
                    body(json!({"model": "m", "prompt": "hi"})),
                    "m",
                )
                .await,
            "No router available for this request",
        ),
        (
            gateway
                .route_generate(None, &meta, body(json!({"model": "m", "text": "hi"})), "m")
                .await,
            "No router available for this request",
        ),
        (
            gateway
                .route_embeddings(None, &meta, body(json!({"model": "m", "input": "hi"})), "m")
                .await,
            "No router available for this request",
        ),
        (
            gateway
                .route_classify(None, &meta, body(json!({"model": "m", "input": "hi"})), "m")
                .await,
            "No router available for this request",
        ),
        (
            gateway
                .route_messages(
                    None,
                    &meta,
                    Arc::new(body(json!({
                        "model": "m", "max_tokens": 16,
                        "messages": [{"role": "user", "content": "hi"}]
                    }))),
                    "m",
                )
                .await,
            "No router available for this request",
        ),
        (
            gateway
                .route_messages_count_tokens(
                    None,
                    &meta,
                    body(json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]})),
                    "m",
                )
                .await,
            "No router available for this request",
        ),
    ];
    for (answer, message) in not_found {
        assert_eq!(
            error_shape(answer).await,
            (
                StatusCode::NOT_FOUND,
                "no_router".to_owned(),
                message.to_owned()
            )
        );
    }
}

#[derive(Debug)]
struct DecisionsStubRouter;

#[async_trait]
impl RouterTrait for DecisionsStubRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_decisions(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: DecisionsRequest,
        _model_id: &str,
    ) -> Response {
        StatusCode::OK.into_response()
    }

    fn router_type(&self) -> &'static str {
        "decisions"
    }
}

async fn decision_status(gateway: &Gateway, model: &str) -> StatusCode {
    let body = serde_json::from_value(serde_json::json!({
        "model": model, "input": "evidence",
        "questions": [{"type": "predicate", "instructions": "Is it evidence?"}]
    }))
    .unwrap();
    gateway
        .route_decisions(None, &test_tenant_meta(), body, model)
        .await
        .status()
}

/// A gateway over a mixed fleet: `http_regular` as the HTTP regular router,
/// stubs as the PD and gRPC routers (the gRPC one the default), and five
/// workers serving `m` with the alias `alias` (an HTTP regular one unless
/// `has_http_regular` is false, HTTP prefill and decode ones, a gRPC and a
/// ZMQ regular one).
fn mixed_fleet_gateway(http_regular: Arc<dyn RouterTrait>, has_http_regular: bool) -> Arc<Gateway> {
    let gateway = test_gateway(true);
    gateway.register_router(router_ids::HTTP_REGULAR, http_regular);
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(PdStubRouter));
    gateway.set_default_router(router_ids::GRPC_REGULAR);
    let workers = [
        (ConnectionMode::Http, WorkerType::Regular),
        (ConnectionMode::Http, WorkerType::Prefill),
        (ConnectionMode::Http, WorkerType::Decode),
        (ConnectionMode::Grpc, WorkerType::Regular),
        (ConnectionMode::Zmq, WorkerType::Regular),
    ];
    for (index, (mode, role)) in workers.into_iter().enumerate() {
        if index == 0 && !has_http_regular {
            continue;
        }
        gateway
            .worker_registry
            .register(Arc::new(
                BasicWorkerBuilder::new(format!("http://worker-{index}:8080"))
                    .connection_mode(mode)
                    .worker_type(role)
                    .model(ModelCard::new("m").with_alias("alias"))
                    .build(),
            ))
            .unwrap();
    }
    gateway
}

#[tokio::test]
async fn decisions_use_only_regular_http_workers_in_mixed_fleets() {
    for has_http_regular in [true, false] {
        let gateway = mixed_fleet_gateway(Arc::new(DecisionsStubRouter), has_http_regular);
        let expected = if has_http_regular {
            StatusCode::OK
        } else {
            StatusCode::NOT_IMPLEMENTED
        };
        for _ in 0..32 {
            assert_eq!(decision_status(&gateway, "m").await, expected);
            assert_eq!(decision_status(&gateway, "alias").await, expected);
        }
        assert_eq!(
            decision_status(&gateway, "missing").await,
            StatusCode::NOT_FOUND
        );
    }
}

#[tokio::test]
async fn decisions_use_regular_sglang_grpc_workers() {
    let gateway = test_gateway(true);
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(DecisionsStubRouter));
    gateway
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://worker:8080")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("m").with_alias("alias"))
                .build(),
        ))
        .unwrap();
    assert_eq!(decision_status(&gateway, "m").await, StatusCode::OK);
    assert_eq!(decision_status(&gateway, "alias").await, StatusCode::OK);
}

#[tokio::test]
async fn decisions_respect_single_router_configuration() {
    let gateway = test_gateway(false);
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(DecisionsStubRouter));
    assert_eq!(decision_status(&gateway, "m").await, StatusCode::OK);
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    gateway.set_default_router(router_ids::HTTP_PD);
    assert_eq!(
        decision_status(&gateway, "m").await,
        StatusCode::NOT_IMPLEMENTED
    );
}

#[derive(Debug)]
struct SystemOneStubRouter;

#[async_trait]
impl RouterTrait for SystemOneStubRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_systemone(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        body: SystemOneRequest,
        model_id: &str,
    ) -> Response {
        assert_eq!(body.model, model_id);
        StatusCode::OK.into_response()
    }

    fn router_type(&self) -> &'static str {
        "systemone"
    }
}

async fn systemone_status(gateway: &Gateway, model: &str) -> StatusCode {
    let body = serde_json::from_value(serde_json::json!({
        "model": model,
        "state": {"ticket": "evidence"},
        "questions": {"evidence": {
            "type": "noul", "criteria": {"true": "Has evidence", "false": "No evidence"}
        }}
    }))
    .unwrap();
    gateway
        .route_systemone(None, &test_tenant_meta(), body, model)
        .await
        .status()
}

#[tokio::test]
async fn systemone_uses_only_regular_http_workers_in_mixed_fleets() {
    for has_http_regular in [true, false] {
        let gateway = mixed_fleet_gateway(Arc::new(SystemOneStubRouter), has_http_regular);
        let expected = if has_http_regular {
            StatusCode::OK
        } else {
            StatusCode::NOT_IMPLEMENTED
        };
        for _ in 0..32 {
            assert_eq!(systemone_status(&gateway, "m").await, expected);
            assert_eq!(systemone_status(&gateway, "alias").await, expected);
        }
        for unregistered_model in ["missing", "jev-latest", UNKNOWN_MODEL_ID] {
            assert_eq!(
                systemone_status(&gateway, unregistered_model).await,
                StatusCode::NOT_FOUND
            );
        }
    }
}

#[tokio::test]
async fn systemone_respects_single_router_configuration() {
    let gateway = test_gateway(false);
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(SystemOneStubRouter));
    assert_eq!(systemone_status(&gateway, "m").await, StatusCode::OK);
    assert_eq!(
        systemone_status(&gateway, UNKNOWN_MODEL_ID).await,
        StatusCode::NOT_FOUND
    );
    for unsupported_router in [router_ids::HTTP_PD, router_ids::GRPC_REGULAR] {
        gateway.register_router(unsupported_router.clone(), Arc::new(PdStubRouter));
        gateway.set_default_router(unsupported_router);
        assert_eq!(
            systemone_status(&gateway, "m").await,
            StatusCode::NOT_IMPLEMENTED
        );
    }
}

#[tokio::test]
async fn systemone_requires_a_registered_regular_http_router() {
    let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
    gateway.enable_igw = true;
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    gateway
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://worker:8080")
                .model(ModelCard::new("m"))
                .build(),
        ))
        .unwrap();
    assert_eq!(
        systemone_status(&gateway, "m").await,
        StatusCode::NOT_IMPLEMENTED
    );
}

/// Counting needs a tokenizer, not a decode pool or a wire: a pool of any
/// transport answers it, a disaggregated pool by its prefill workers
/// alone, and a deployment of gRPC workers only (the common one) answers
/// it from the gateway instead of reporting that no router exists. A
/// model no pool serves goes to the default router, whose own answer is
/// the 404 model_not_found (the gRPC router's tests cover it); only a
/// gateway with no router at all answers the 404 itself.
#[tokio::test]
async fn count_tokens_is_served_by_every_pool() {
    let tenant = test_tenant_meta();
    let body = |model: &str| -> CountMessageTokensRequest {
        serde_json::from_value(serde_json::json!({
            "model": model, "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
    };
    for (mode, role, router_id) in [
        (
            ConnectionMode::Http,
            WorkerType::Regular,
            router_ids::HTTP_REGULAR,
        ),
        (
            ConnectionMode::Http,
            WorkerType::Prefill,
            router_ids::HTTP_PD,
        ),
        (
            ConnectionMode::Grpc,
            WorkerType::Regular,
            router_ids::GRPC_REGULAR,
        ),
        (
            ConnectionMode::Grpc,
            WorkerType::Prefill,
            router_ids::GRPC_PD,
        ),
    ] {
        let gateway = test_gateway(true);
        gateway.register_router(router_id.clone(), Arc::new(StubRouter));
        gateway
            .worker_registry
            .register(Arc::new(
                BasicWorkerBuilder::new("http://worker:8080")
                    .connection_mode(mode)
                    .worker_type(role)
                    .model(ModelCard::new("m"))
                    .build(),
            ))
            .unwrap();
        // The served model and an unknown one both reach the router
        // (the stub answers 200 to both); the unknown model's 404 is the
        // router's to give, never a 501 an Anthropic SDK would read as
        // "endpoint unsupported".
        for model in ["m", "missing"] {
            let response = gateway
                .route_messages_count_tokens(None, &tenant, body(model), model)
                .await;
            assert_eq!(response.status(), StatusCode::OK, "{router_id:?} {model}");
        }
    }

    let mut no_router = Gateway::new(Arc::new(WorkerRegistry::new()));
    no_router.enable_igw = true;
    let response = no_router
        .route_messages_count_tokens(None, &tenant, body("m"), "m")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

/// A Messages router that answers with its own name, so a test can read
/// which router the gateway chose.
#[derive(Debug)]
struct NamedMessagesRouter(&'static str);

#[async_trait]
impl RouterTrait for NamedMessagesRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_messages(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<CreateMessageRequest>,
        _model_id: &str,
    ) -> Response {
        (StatusCode::OK, self.0).into_response()
    }

    fn router_type(&self) -> &'static str {
        self.0
    }
}

/// An HTTP router on the fleet-wide GET routes: it answers them itself
/// (the real one proxies them to a worker), naming itself in the body so
/// a test sees which router the gateway chose.
#[derive(Debug)]
struct HttpInfoRouter;

#[async_trait]
impl RouterTrait for HttpInfoRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        (StatusCode::OK, "http").into_response()
    }

    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        (StatusCode::OK, "http").into_response()
    }

    fn router_type(&self) -> &'static str {
        "http"
    }
}

/// A gRPC router on the fleet-wide GET routes: like the real ones it
/// overrides neither, so both answer the trait's `501` not implemented.
#[derive(Debug)]
struct GrpcInfoRouter;

#[async_trait]
impl RouterTrait for GrpcInfoRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        "grpc"
    }
}

/// A disaggregated HTTP router on the fleet-wide GET routes, naming
/// itself as [`HttpInfoRouter`] does (the real one proxies them to a
/// healthy prefill worker).
#[derive(Debug)]
struct PdInfoRouter;

#[async_trait]
impl RouterTrait for PdInfoRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_server_info(&self, _req: Request<Body>) -> Response {
        (StatusCode::OK, "pd").into_response()
    }

    async fn get_model_info(&self, _req: Request<Body>) -> Response {
        (StatusCode::OK, "pd").into_response()
    }

    fn router_type(&self) -> &'static str {
        "pd"
    }
}

async fn answered_by(answer: Response) -> (StatusCode, String) {
    let status = answer.status();
    let body = axum::body::to_bytes(answer.into_body(), usize::MAX)
        .await
        .expect("drain body");
    (
        status,
        String::from_utf8(body.to_vec()).expect("a router's answer"),
    )
}

/// The HTTP router's answer on an info route.
fn http_answer() -> (StatusCode, String) {
    (StatusCode::OK, "http".to_string())
}

/// A gRPC router's answer on an info route: the trait's `501` under `code`.
fn assert_not_implemented(answer: (StatusCode, String), code: &str) {
    assert_eq!(answer.0, StatusCode::NOT_IMPLEMENTED, "{}", answer.1);
    assert!(answer.1.contains(code), "{}", answer.1);
}

/// A multi-router gateway with the HTTP regular router mounted first (the
/// default) and the gRPC regular router beside it.
fn info_gateway() -> Arc<Gateway> {
    let gateway = test_gateway(true);
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(HttpInfoRouter));
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(GrpcInfoRouter));
    gateway
}

/// The fleet-wide GET routes go to a router of the fleet's workers: an
/// HTTP router when one has workers, else the request draw. On a
/// multi-router gateway whose workers are all on the gRPC wire the draw
/// gives the gRPC router, so `/get_model_info` answers its `501` not
/// implemented (the real gRPC routers' answer), as `/get_server_info`
/// already did, not the default router's answer (the HTTP router, mounted
/// first), which for a fleet with no HTTP worker reads as an outage
/// (`no_workers`) on a fleet that is up. With no worker of any family the
/// default router answers both.
#[tokio::test]
async fn the_model_info_route_goes_to_the_router_whose_family_has_the_workers() {
    let gateway = info_gateway();
    let empty = || Request::new(Body::empty());
    assert_eq!(
        answered_by(gateway.get_server_info(empty()).await).await,
        http_answer()
    );
    assert_eq!(
        answered_by(gateway.get_model_info(empty()).await).await,
        http_answer(),
        "no family has workers: the default router answers"
    );
    for url in ["grpc://w1:30000", "grpc://w2:30000"] {
        register_worker(&gateway, url, ConnectionMode::Grpc, WorkerType::Regular);
    }
    assert_not_implemented(
        answered_by(gateway.get_server_info(empty()).await).await,
        "server_info_not_implemented",
    );
    assert_not_implemented(
        answered_by(gateway.get_model_info(empty()).await).await,
        "model_info_not_implemented",
    );
}

/// A fleet on the HTTP wire keeps the HTTP router's answer on both routes:
/// the proxied model info of an HTTP engine is unchanged by the pick.
#[tokio::test]
async fn the_model_info_route_stays_with_the_http_router_on_an_http_fleet() {
    let gateway = info_gateway();
    register_worker(
        &gateway,
        "http://w1:8000",
        ConnectionMode::Http,
        WorkerType::Regular,
    );
    let empty = || Request::new(Body::empty());
    assert_eq!(
        answered_by(gateway.get_server_info(empty()).await).await,
        http_answer()
    );
    assert_eq!(
        answered_by(gateway.get_model_info(empty()).await).await,
        http_answer()
    );
}

/// A fleet served over both wires answers both info routes from the HTTP
/// router every time: the router that renders the info for a worker. The
/// weighted draw of a request would give the gRPC router, which answers
/// neither route, three calls in four on this fleet.
#[tokio::test]
async fn the_info_routes_answer_from_the_http_router_on_a_mixed_fleet() {
    let gateway = info_gateway();
    register_worker(
        &gateway,
        "http://w1:8000",
        ConnectionMode::Http,
        WorkerType::Regular,
    );
    for url in ["grpc://w2:30000", "grpc://w3:30000", "grpc://w4:30000"] {
        register_worker(&gateway, url, ConnectionMode::Grpc, WorkerType::Regular);
    }
    let empty = || Request::new(Body::empty());
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            http_answer(),
            "server info, call {call}"
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            http_answer(),
            "model info, call {call}"
        );
    }
}

/// An HTTP family whose pool has no healthy worker takes no part in the
/// info draw: the routers' proxies read a healthy worker of their pool
/// and answer `503` without one, an answer the other HTTP router would
/// not have given. A ready regular worker beside a not-ready prefill
/// worker (no decode) answers both routes from the regular router on
/// every call, and the mirror from the disaggregated router; a draw by
/// the pools' membership gave each router half the calls in both cases.
#[tokio::test]
async fn the_info_routes_skip_an_http_family_with_no_healthy_worker() {
    for (regular, prefill, expected) in [
        (WorkerStatus::Ready, WorkerStatus::NotReady, "http"),
        (WorkerStatus::NotReady, WorkerStatus::Ready, "pd"),
    ] {
        let gateway = info_gateway();
        gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
        register_worker_in(
            &gateway,
            "http://w1:8000",
            ConnectionMode::Http,
            WorkerType::Regular,
            regular,
        );
        register_worker_in(
            &gateway,
            "http://w2:8000",
            ConnectionMode::Http,
            WorkerType::Prefill,
            prefill,
        );
        let empty = || Request::new(Body::empty());
        let expected = (StatusCode::OK, expected.to_string());
        for call in 0..20 {
            assert_eq!(
                answered_by(gateway.get_server_info(empty()).await).await,
                expected,
                "server info, call {call}, regular {regular:?}, prefill {prefill:?}"
            );
            assert_eq!(
                answered_by(gateway.get_model_info(empty()).await).await,
                expected,
                "model info, call {call}, regular {regular:?}, prefill {prefill:?}"
            );
        }
    }
}

fn message_request(max_tokens: u32) -> CreateMessageRequest {
    serde_json::from_value(serde_json::json!({
        "model": "m", "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap()
}

/// A plain Messages request's task holds the request's pointer, never
/// the request: the task is smaller than one request (it read 584
/// bytes around a 488-byte request while the request came by value).
#[test]
fn a_plain_messages_task_holds_the_request_behind_its_pointer() {
    let gateway = test_gateway(true);
    let meta = test_tenant_meta();
    let task = gateway.route_messages(None, &meta, Arc::new(message_request(1)), "m");
    let task = size_of_val(&*task);
    let request = size_of::<CreateMessageRequest>();
    assert!(
        task < request,
        "the task is {task} bytes beside a request of {request}"
    );
}

/// The name of the router that answered a Messages request for `m`.
async fn messages_router(gateway: &Gateway, max_tokens: u32) -> String {
    let response = gateway
        .route_messages(
            None,
            &test_tenant_meta(),
            Arc::new(message_request(max_tokens)),
            "m",
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

/// A worker of `role` on `mode`, registered ready: the state a worker
/// past its health checks is in, the one the routers' proxies read.
fn register_worker(gateway: &Gateway, url: &str, mode: ConnectionMode, role: WorkerType) {
    register_worker_in(gateway, url, mode, role, WorkerStatus::Ready);
}

fn register_worker_in(
    gateway: &Gateway,
    url: &str,
    mode: ConnectionMode,
    role: WorkerType,
    status: WorkerStatus,
) {
    gateway
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(mode)
                .worker_type(role)
                .model(ModelCard::new("m"))
                .status(status)
                .build(),
        ))
        .unwrap();
}

/// `max_tokens: 0` goes to a router that renders the prompt itself (the
/// gRPC families; the HTTP relay refuses the shape), so a model served
/// over both wires gets the same answer however its workers are split,
/// instead of one that follows the weighted draw; a disaggregated pool
/// qualifies by its prefill pool. A model no gRPC pool serves takes the
/// normal draw, and so does a positive `max_tokens`.
#[tokio::test]
async fn max_tokens_zero_goes_to_a_grpc_router_in_mixed_deployments() {
    let gateway = test_gateway(true);
    gateway.register_router(
        router_ids::HTTP_REGULAR,
        Arc::new(NamedMessagesRouter("http")),
    );
    gateway.register_router(
        router_ids::GRPC_REGULAR,
        Arc::new(NamedMessagesRouter("grpc")),
    );
    register_worker(
        &gateway,
        "grpc://worker-0:30000",
        ConnectionMode::Grpc,
        WorkerType::Regular,
    );
    for index in 1..=3 {
        register_worker(
            &gateway,
            &format!("http://worker-{index}:8080"),
            ConnectionMode::Http,
            WorkerType::Regular,
        );
    }
    let mut answered_by_grpc = 0;
    for _ in 0..16 {
        if messages_router(&gateway, 0).await == "grpc" {
            answered_by_grpc += 1;
        }
    }
    assert_eq!(
        answered_by_grpc, 16,
        "max_tokens: 0 followed the weighted draw between the routers"
    );
    assert!(["grpc", "http"].contains(&messages_router(&gateway, 1).await.as_str()));

    let gateway = test_gateway(true);
    gateway.register_router(
        router_ids::HTTP_REGULAR,
        Arc::new(NamedMessagesRouter("http")),
    );
    gateway.register_router(
        router_ids::GRPC_PD,
        Arc::new(NamedMessagesRouter("grpc-pd")),
    );
    register_worker(
        &gateway,
        "grpc://prefill:30000",
        ConnectionMode::Grpc,
        WorkerType::Prefill,
    );
    register_worker(
        &gateway,
        "grpc://decode:30000",
        ConnectionMode::Grpc,
        WorkerType::Decode,
    );
    for index in 1..=3 {
        register_worker(
            &gateway,
            &format!("http://worker-{index}:8080"),
            ConnectionMode::Http,
            WorkerType::Regular,
        );
    }
    for _ in 0..16 {
        assert_eq!(messages_router(&gateway, 0).await, "grpc-pd");
    }

    let gateway = test_gateway(true);
    gateway.register_router(
        router_ids::HTTP_REGULAR,
        Arc::new(NamedMessagesRouter("http")),
    );
    gateway.register_router(
        router_ids::GRPC_REGULAR,
        Arc::new(NamedMessagesRouter("grpc")),
    );
    register_worker(
        &gateway,
        "http://worker-1:8080",
        ConnectionMode::Http,
        WorkerType::Regular,
    );
    assert_eq!(messages_router(&gateway, 0).await, "http");

    let mut no_router = Gateway::new(Arc::new(WorkerRegistry::new()));
    no_router.enable_igw = true;
    let response = no_router
        .route_messages(None, &test_tenant_meta(), Arc::new(message_request(0)), "m")
        .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
}

fn generate_request_without_model() -> GenerateRequest {
    serde_json::from_value(serde_json::json!({ "text": "hello" })).unwrap()
}

/// Answers a generate request with the model it was handed and the model its
/// forwarded body names, `-` for none.
#[derive(Debug)]
struct GenerateModelEchoRouter;

#[async_trait]
impl RouterTrait for GenerateModelEchoRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_generate(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        body: GenerateRequest,
        model_id: &str,
    ) -> Response {
        let forwarded = serde_json::to_value(&body).unwrap();
        let named = forwarded
            .get("model")
            .map_or_else(|| "-".to_string(), serde_json::Value::to_string);
        (StatusCode::OK, format!("{model_id}/{named}")).into_response()
    }

    fn router_type(&self) -> &'static str {
        "echo"
    }
}

/// Under IGW a model-less `/generate` takes the sole model; with no worker it
/// is `no_available_workers`, else `missing_model`. `None` is an untagged worker.
#[tokio::test]
async fn igw_generate_without_a_model_takes_the_one_model_served() {
    let cases: [(&[Option<&str>], &str, StatusCode, &str); 7] = [
        (
            &[],
            UNKNOWN_MODEL_ID,
            StatusCode::SERVICE_UNAVAILABLE,
            "no_available_workers",
        ),
        (&[Some("m")], UNKNOWN_MODEL_ID, StatusCode::OK, "m/-"),
        (&[Some("m")], " ", StatusCode::OK, "m/-"),
        (
            &[Some("m"), Some("n")],
            UNKNOWN_MODEL_ID,
            StatusCode::BAD_REQUEST,
            "missing_model",
        ),
        (
            &[None],
            UNKNOWN_MODEL_ID,
            StatusCode::BAD_REQUEST,
            "missing_model",
        ),
        (&[Some("m"), None], UNKNOWN_MODEL_ID, StatusCode::OK, "m/-"),
        (
            &[Some("m"), Some("n"), None],
            UNKNOWN_MODEL_ID,
            StatusCode::BAD_REQUEST,
            "missing_model",
        ),
    ];
    for (models, asked, status, answer) in cases {
        let mut gateway = Gateway::new(Arc::new(WorkerRegistry::new()));
        gateway.enable_igw = true;
        gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(GenerateModelEchoRouter));
        for (index, model) in models.iter().enumerate() {
            let mut worker = BasicWorkerBuilder::new(format!("http://worker-{index}:8080"))
                .connection_mode(ConnectionMode::Http)
                .status(WorkerStatus::Ready);
            if let Some(model) = model {
                worker = worker.model(ModelCard::new(*model));
            }
            gateway
                .worker_registry
                .register(Arc::new(worker.build()))
                .unwrap();
        }
        let mut request = generate_request_without_model();
        request.model = asked.to_string();

        let response = gateway
            .route_generate(None, &test_tenant_meta(), request.clone(), &request.model)
            .await;

        // A refusal answers with its code, a routed request with its models.
        let code = route_error::extract_error_code_from_response(&response).to_string();
        let (got_status, body) = answered_by(response).await;
        let got = if got_status.is_success() { body } else { code };
        assert_eq!(
            (got_status, got.as_str()),
            (status, answer),
            "served: {models:?}, asked: {asked:?}"
        );
    }
}

#[tokio::test]
async fn single_router_generate_keeps_default_unknown_model_behavior() {
    let manager = test_gateway(false);
    let request = generate_request_without_model();

    assert_eq!(request.model, UNKNOWN_MODEL_ID);

    let response = manager
        .route_generate(None, &test_tenant_meta(), request.clone(), &request.model)
        .await;

    assert_eq!(response.status(), StatusCode::OK);
}

#[test]
fn weighted_routing_splits_40_pd_60_regular() {
    let registry = Arc::new(WorkerRegistry::new());

    let mut url_idx = 0;
    let mut add_workers = |wtype: WorkerType, count: usize| {
        for _ in 0..count {
            let mut labels = HashMap::new();
            labels.insert("model_id".to_string(), "model-x".to_string());
            let worker = BasicWorkerBuilder::new(format!("http://w{url_idx}:8080"))
                .worker_type(wtype)
                .connection_mode(ConnectionMode::Http)
                .labels(labels)
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build();
            registry.register(Arc::new(worker)).unwrap();
            url_idx += 1;
        }
    };

    // Try adding 2 prefill, 2 decode workers, and 6 regular workers.
    // We should send 40% of traffic to PD and 60% to regular.
    add_workers(WorkerType::Prefill, 2);
    add_workers(WorkerType::Decode, 2);
    add_workers(WorkerType::Regular, 6);

    let mut manager = Gateway::new(registry);
    manager.enable_igw = true;
    let manager = Arc::new(manager);
    manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));
    manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));

    let n = 10_000;
    let pd_count = (0..n)
        .filter(|_| {
            manager
                .select_router_for_request(Some("model-x"))
                .map(|r| r.router_type() == "pd")
                .unwrap_or(false)
        })
        .count();

    let pd_ratio = pd_count as f64 / n as f64;
    let expected = 0.4; // 4 PD workers / 10 total
    let tolerance = 0.05;
    assert!(
        (pd_ratio - expected).abs() < tolerance,
        "PD ratio {pd_ratio:.3} was outside expected {expected} ± {tolerance}",
    );
}

/// A disaggregated pair with one pool missing (the other restarting) is
/// still that family's: the request goes to its router (the one of its
/// wire), whose selection refuses it with the missing pool (a retryable
/// 503), not to the default router, which answers that the model does
/// not exist. With no pool of the model registered at all the default
/// router's answer stands, and with a regular worker beside the
/// incomplete pair the weights decide, as before.
#[test]
fn an_incomplete_disaggregated_pair_keeps_its_family_instead_of_the_default_router() {
    fn gateway_with(
        workers: &[(WorkerType, ConnectionMode)],
        families: &[(&RouterId, &'static str)],
    ) -> Arc<Gateway> {
        let registry = Arc::new(WorkerRegistry::new());
        for (idx, (worker_type, mode)) in workers.iter().enumerate() {
            let mut labels = HashMap::new();
            labels.insert("model_id".to_string(), "model-x".to_string());
            let worker = BasicWorkerBuilder::new(format!("http://worker{idx}:8080"))
                .worker_type(*worker_type)
                .connection_mode(*mode)
                .labels(labels)
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .build();
            registry.register(Arc::new(worker)).unwrap();
        }
        let mut manager = Gateway::new(registry);
        manager.enable_igw = true;
        let manager = Arc::new(manager);
        // The first router registered is the default one; the families
        // answer with their own names.
        manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
        for (id, name) in families {
            manager.register_router((*id).clone(), Arc::new(NamedMessagesRouter(name)));
        }
        manager
    }
    let both_pd = [
        (&router_ids::GRPC_PD, "grpc_pd"),
        (&router_ids::HTTP_PD, "http_pd"),
    ];
    let picked = |workers: &[(WorkerType, ConnectionMode)],
                  families: &[(&RouterId, &'static str)]| {
        gateway_with(workers, families)
            .select_router_for_request(Some("model-x"))
            .expect("a router")
            .router_type()
    };

    // Only the decode worker of a gRPC pair is registered (the prefill is
    // restarting): the gRPC PD router, not the default one.
    assert_eq!(
        picked(&[(WorkerType::Decode, ConnectionMode::Grpc)], &both_pd),
        "grpc_pd"
    );
    // Only the prefill worker: the same.
    assert_eq!(
        picked(&[(WorkerType::Prefill, ConnectionMode::Grpc)], &both_pd),
        "grpc_pd"
    );
    // An HTTP pair missing its prefill worker: the HTTP PD router, the one
    // that selects from the HTTP pools.
    assert_eq!(
        picked(&[(WorkerType::Decode, ConnectionMode::Http)], &both_pd),
        "http_pd"
    );
    // gRPC workers with only the EPD router mounted: the family's second id.
    assert_eq!(
        picked(
            &[(WorkerType::Decode, ConnectionMode::Grpc)],
            &[(&router_ids::GRPC_EPD, "grpc_epd")]
        ),
        "grpc_epd"
    );
    // An encode worker alone is the EPD family's: with no EPD router mounted
    // the default router answers (as for a model nobody serves, its
    // refusal counted and logged as regular traffic), never the PD
    // router; with one mounted (every router is, under IGW) the EPD
    // router, whose selection answers the incomplete set itself.
    assert_eq!(
        picked(&[(WorkerType::Encode, ConnectionMode::Grpc)], &both_pd),
        "stub"
    );
    let with_epd = [
        (&router_ids::GRPC_PD, "grpc_pd"),
        (&router_ids::HTTP_PD, "http_pd"),
        (&router_ids::GRPC_EPD, "grpc_epd"),
    ];
    assert_eq!(
        picked(&[(WorkerType::Encode, ConnectionMode::Grpc)], &with_epd),
        "grpc_epd"
    );
    // An encode worker beside a decode worker (the prefill missing): the EPD
    // family first when it is mounted, the PD family otherwise.
    assert_eq!(
        picked(
            &[
                (WorkerType::Encode, ConnectionMode::Grpc),
                (WorkerType::Decode, ConnectionMode::Grpc),
            ],
            &with_epd
        ),
        "grpc_epd"
    );
    assert_eq!(
        picked(
            &[
                (WorkerType::Encode, ConnectionMode::Grpc),
                (WorkerType::Decode, ConnectionMode::Grpc),
            ],
            &both_pd
        ),
        "grpc_pd"
    );
    // No worker of the model at all: the default router answers for a model
    // nobody serves.
    assert_eq!(picked(&[], &both_pd), "stub");
    // A regular worker beside the incomplete pair: the weights decide,
    // and the incomplete family has none.
    assert_eq!(
        picked(
            &[
                (WorkerType::Decode, ConnectionMode::Grpc),
                (WorkerType::Regular, ConnectionMode::Http),
            ],
            &both_pd
        ),
        "stub"
    );
}

#[test]
fn weighted_routing_selects_epd_for_grpc_epd_workers() {
    let registry = Arc::new(WorkerRegistry::new());

    for (idx, wtype) in [WorkerType::Encode, WorkerType::Prefill, WorkerType::Decode]
        .into_iter()
        .enumerate()
    {
        let mut labels = HashMap::new();
        labels.insert("model_id".to_string(), "model-x".to_string());
        let worker = BasicWorkerBuilder::new(format!("http://epd-w{idx}:8080"))
            .worker_type(wtype)
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels)
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let mut manager = Gateway::new(registry);
    manager.enable_igw = true;
    let manager = Arc::new(manager);
    manager.register_router(router_ids::GRPC_PD, Arc::new(PdStubRouter));
    manager.register_router(router_ids::GRPC_EPD, Arc::new(EpdStubRouter));

    for _ in 0..100 {
        let router = manager
            .select_router_for_request(Some("model-x"))
            .expect("expected EPD router");

        assert_eq!(router.router_type(), "epd");
    }
}

#[test]
fn a_worker_on_a_transport_the_family_cannot_use_does_not_count() {
    // A gRPC prefill worker and a ZMQ decode worker of a runtime whose
    // ZMQ wire carries no rendezvous: the gRPC PD family's pools leave it
    // out, so the fleet is not PD-ready and the
    // request must not be steered to a family that cannot select a pair.
    let registry = Arc::new(WorkerRegistry::new());
    for (url, worker_type, connection) in [
        (
            "grpc://prefill:8080",
            WorkerType::Prefill,
            ConnectionMode::Grpc,
        ),
        ("zmq://decode:8080", WorkerType::Decode, ConnectionMode::Zmq),
        (
            "grpc://regular:8080",
            WorkerType::Regular,
            ConnectionMode::Grpc,
        ),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(connection)
            .model(ModelCard::new("model-x"))
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let mut gateway = Gateway::new(registry);
    gateway.enable_igw = true;
    let gateway = Arc::new(gateway);
    gateway.register_router(router_ids::GRPC_PD, Arc::new(PdStubRouter));
    gateway.register_router(router_ids::GRPC_REGULAR, Arc::new(StubRouter));

    for _ in 0..50 {
        let router = gateway
            .select_router_for_request(Some("model-x"))
            .expect("the regular family serves the model");
        assert_eq!(router.router_type(), "stub");
    }
}

#[test]
fn an_external_worker_sends_the_request_to_its_provider_router() {
    let registry = Arc::new(WorkerRegistry::new());
    let spec: openai_protocol::worker::WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "https://api.anthropic.com",
        "runtime_type": "external",
        "provider": "anthropic",
        "models": [{"id": "claude-3-5-sonnet"}],
    }))
    .unwrap();
    let worker = BasicWorkerBuilder::from_spec(spec)
        .circuit_breaker_config(CircuitBreakerConfig::default())
        .build();
    registry.register(Arc::new(worker)).unwrap();
    let mut gateway = Gateway::new(registry);
    gateway.enable_igw = true;
    let gateway = Arc::new(gateway);
    gateway.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));

    // Without the provider router the request fails instead of falling
    // through to the self-hosted default.
    assert!(gateway
        .select_router_for_request(Some("claude-3-5-sonnet"))
        .is_none());

    gateway.register_router(router_ids::HTTP_ANTHROPIC, Arc::new(PdStubRouter));
    let router = gateway
        .select_router_for_request(Some("claude-3-5-sonnet"))
        .expect("the Anthropic router is mounted");
    assert_eq!(router.router_type(), "pd");
}

#[test]
fn weighted_routing_accepts_model_alias() {
    let registry = Arc::new(WorkerRegistry::new());
    for (url, worker_type) in [
        ("http://prefill:8080", WorkerType::Prefill),
        ("http://decode:8080", WorkerType::Decode),
    ] {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("canonical-model").with_alias("model-alias"))
            .circuit_breaker_config(CircuitBreakerConfig::default())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }

    let mut manager = Gateway::new(registry);
    manager.enable_igw = true;
    let manager = Arc::new(manager);
    manager.register_router(router_ids::HTTP_REGULAR, Arc::new(StubRouter));
    manager.register_router(router_ids::HTTP_PD, Arc::new(PdStubRouter));

    let router = manager
        .select_router_for_request(Some("model-alias"))
        .expect("alias should select the PD router");
    assert_eq!(router.router_type(), "pd");
}

/// A router double that records the headers of each Messages request it
/// is handed and answers 200 with an empty body.
#[derive(Debug, Default)]
struct HeaderRecordingRouter {
    seen: Mutex<Vec<Option<HeaderMap>>>,
}

#[async_trait]
impl RouterTrait for HeaderRecordingRouter {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<CreateMessageRequest>,
        _model_id: &str,
    ) -> Response {
        self.seen.lock().unwrap().push(headers.cloned());
        StatusCode::OK.into_response()
    }

    fn router_type(&self) -> &'static str {
        "recording"
    }
}

impl HeaderRecordingRouter {
    /// The headers of the last request this router was handed.
    fn last_headers(&self) -> Option<HeaderMap> {
        self.seen
            .lock()
            .unwrap()
            .last()
            .expect("a request was routed")
            .clone()
    }

    /// The value under `name` on the last request this router was handed.
    fn last_header(&self, name: &str) -> Option<String> {
        let seen = self.seen.lock().unwrap();
        let headers = seen.last().expect("a request was routed").as_ref()?;
        let value = headers.get(name)?;
        Some(value.to_str().expect("a text key").to_string())
    }

    /// The routing key of the last request this router was handed.
    fn last_routing_key(&self) -> Option<String> {
        self.last_header("x-smg-routing-key")
    }
}

/// A gateway over one recording router, its policies built with the
/// routing-key override on or off.
fn recording_gateway(override_on: bool) -> (Gateway, Arc<HeaderRecordingRouter>) {
    recording_gateway_with(RoutingKeyOverrideConfig {
        enabled: override_on,
        ..Default::default()
    })
}

/// A gateway over one recording router, its policies built with the
/// given routing-key override.
fn recording_gateway_with(
    config: RoutingKeyOverrideConfig,
) -> (Gateway, Arc<HeaderRecordingRouter>) {
    let policies = PolicyRegistry::with_override(PolicyConfig::RoundRobin, config);
    let gateway = Gateway::new(Arc::new(WorkerRegistry::new())).with_policies(Arc::new(policies));
    let recorder = Arc::new(HeaderRecordingRouter::default());
    gateway.register_router(router_ids::HTTP_REGULAR, recorder.clone());
    gateway.set_default_router(router_ids::HTTP_REGULAR);
    (gateway, recorder)
}

/// Under the routing-key override a thread turn routes on its client's
/// `rid` lineage, as a plain request does: the header carries the rid
/// itself when the request set none, so placement's one strip gives the
/// plain request's key, nested suffixes included; a rid over the header's
/// byte cap goes as its derived key, which places one suffix coarser, and
/// a nested rid crossing the cap mid-thread moves to that coarser key at
/// the crossing; a header the client set wins; without the override, a
/// client `rid` or a `thread`, nothing is added.
#[tokio::test]
async fn a_thread_turn_carries_its_client_lineage_as_the_routing_key_under_the_override() {
    use serde_json::json;

    let turn = |rid: serde_json::Value, thread: bool| -> CreateMessageRequest {
        let mut request = json!({
            "model": "m", "max_tokens": 8, "rid": rid,
            "messages": [{"role": "user", "content": "hi"}]
        });
        if thread {
            request["thread"] = json!({"type": "create"});
        }
        body(request)
    };
    let meta = test_tenant_meta();

    let (gateway, seen) = recording_gateway(true);
    let policies = gateway.policies.clone().expect("policies");
    let placed = |seen: &HeaderRecordingRouter| -> Option<String> {
        let headers = seen.last_headers()?;
        policies
            .sticky_header_key(Some(&headers))
            .map(str::to_string)
    };
    gateway
        .route_messages(None, &meta, Arc::new(turn(json!("conv_t2"), true)), "m")
        .await;
    assert_eq!(
        seen.last_routing_key().as_deref(),
        Some("conv_t2"),
        "the header carries the rid itself"
    );
    assert_eq!(
        placed(&seen).as_deref(),
        Some("conv"),
        "placed once stripped"
    );

    gateway
        .route_messages(None, &meta, Arc::new(turn(json!("conv_t1_t2"), true)), "m")
        .await;
    assert_eq!(
        placed(&seen).as_deref(),
        policies.derive_rid_key(Some("conv_t1_t2")),
        "a nested suffix keys as the plain request does"
    );
    assert_eq!(placed(&seen).as_deref(), Some("conv_t1"));

    let base = "a".repeat(ROUTING_KEY_HINT_MAX_BYTES - 3);
    let long = format!("{base}_t1_t2");
    gateway
        .route_messages(None, &meta, Arc::new(turn(json!(long), true)), "m")
        .await;
    assert_eq!(
        seen.last_routing_key().as_deref(),
        policies.derive_rid_key(Some(&long)),
        "a rid over the header's byte cap goes as its derived key"
    );
    assert_eq!(
        placed(&seen).as_deref(),
        Some(base.as_str()),
        "placed one suffix coarser than the plain request's key"
    );

    let near = "b".repeat(ROUTING_KEY_HINT_MAX_BYTES - 6);
    for (rid, key, why) in [
        (
            format!("{near}_t1_t9"),
            format!("{near}_t1"),
            "a nested rid at the cap goes whole and places once stripped",
        ),
        (
            format!("{near}_t1_t10"),
            near.clone(),
            "one byte over the cap, it moves to the coarser key",
        ),
    ] {
        gateway
            .route_messages(None, &meta, Arc::new(turn(json!(rid), true)), "m")
            .await;
        assert_eq!(placed(&seen).as_deref(), Some(key.as_str()), "{why}");
    }

    let mut mine = HeaderMap::new();
    mine.insert("x-smg-routing-key", "mine".parse().unwrap());
    gateway
        .route_messages(
            Some(&mine),
            &meta,
            Arc::new(turn(json!("conv_t2"), true)),
            "m",
        )
        .await;
    assert_eq!(placed(&seen).as_deref(), Some("mine"));

    gateway
        .route_messages(None, &meta, Arc::new(turn(json!(null), true)), "m")
        .await;
    assert_eq!(seen.last_routing_key(), None, "no client rid");

    gateway
        .route_messages(None, &meta, Arc::new(turn(json!("conv_t2"), false)), "m")
        .await;
    assert_eq!(seen.last_routing_key(), None, "a plain request");

    let (gateway, seen) = recording_gateway(false);
    gateway
        .route_messages(None, &meta, Arc::new(turn(json!("conv_t2"), true)), "m")
        .await;
    assert_eq!(seen.last_routing_key(), None, "the override off");
}

/// With several routing-key names configured, the thread layer sends the
/// lineage key under the first, the one placement reads first; a client
/// header under a later name still wins, since the request then carries a
/// routing key already.
#[tokio::test]
async fn a_thread_turn_sends_its_lineage_key_under_the_first_configured_name() {
    use serde_json::json;

    let (gateway, seen) = recording_gateway_with(RoutingKeyOverrideConfig {
        enabled: true,
        headers: vec!["x-routing-key".to_string(), "x-smg-routing-key".to_string()],
        ..Default::default()
    });
    let policies = gateway.policies.clone().expect("policies");
    let meta = test_tenant_meta();
    let turn = || -> CreateMessageRequest {
        body(json!({
            "model": "m", "max_tokens": 8, "rid": "conv_t2",
            "thread": {"type": "create"},
            "messages": [{"role": "user", "content": "hi"}]
        }))
    };
    let placed = |seen: &HeaderRecordingRouter| -> Option<String> {
        let headers = seen.last_headers()?;
        policies
            .sticky_header_key(Some(&headers))
            .map(str::to_string)
    };

    gateway
        .route_messages(None, &meta, Arc::new(turn()), "m")
        .await;
    assert_eq!(
        seen.last_header("x-routing-key").as_deref(),
        Some("conv_t2"),
        "the key goes out under the first configured name"
    );
    assert_eq!(
        seen.last_header("x-smg-routing-key"),
        None,
        "nothing under the second"
    );
    let names: Vec<String> = seen
        .last_headers()
        .expect("the lineage headers")
        .keys()
        .map(|name| name.as_str().to_owned())
        .collect();
    assert_eq!(
        names,
        ["x-routing-key"],
        "the writer adds the configured name and no other: the loader vets that name"
    );
    assert_eq!(
        placed(&seen).as_deref(),
        Some("conv"),
        "placed once stripped"
    );

    let mut mine = HeaderMap::new();
    mine.insert("x-smg-routing-key", "mine".parse().unwrap());
    gateway
        .route_messages(Some(&mine), &meta, Arc::new(turn()), "m")
        .await;
    assert_eq!(
        seen.last_header("x-routing-key"),
        None,
        "a client header under the second name wins: nothing is added under the first"
    );
    assert_eq!(placed(&seen).as_deref(), Some("mine"));
}

#[tokio::test]
async fn the_info_routes_skip_regular_http_when_only_external_workers_are_healthy() {
    let gateway = info_gateway();
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
    gateway
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("https://api.openai.com")
                .connection_mode(ConnectionMode::Http)
                .worker_type(WorkerType::Regular)
                .runtime_type(RuntimeType::External)
                .model(ModelCard::new("gpt-4o"))
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .expect("register external worker");
    register_worker_in(
        &gateway,
        "http://prefill:8000",
        ConnectionMode::Http,
        WorkerType::Prefill,
        WorkerStatus::Ready,
    );

    let empty = || Request::new(Body::empty());
    let pd = (StatusCode::OK, "pd".to_string());
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            pd,
            "server info with external regular + healthy prefill, call {call}"
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            pd,
            "model info with external regular + healthy prefill, call {call}"
        );
    }

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://local:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    gateway
        .worker_registry
        .register(Arc::clone(&local))
        .expect("register local worker");
    local.set_status(WorkerStatus::NotReady);
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            pd,
            "server info after local regular flips NotReady, call {call}"
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            pd,
            "model info after local regular flips NotReady, call {call}"
        );
    }
}

#[tokio::test]
async fn the_info_routes_skip_provider_marked_prefill_workers() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::{http::header::AUTHORIZATION, routing::get, Router as AxumRouter};
    use openai_protocol::worker::WorkerSpec;
    use tokio::net::TcpListener;

    use crate::{config::RouterConfig, routers::http::pd_router::PDRouter};

    let make_prefill = |url: &str, provider: Option<ProviderType>| {
        let mut spec = WorkerSpec::new(url);
        spec.connection_mode = ConnectionMode::Http;
        spec.worker_type = WorkerType::Prefill;
        spec.runtime_type = RuntimeType::Sglang;
        spec.provider = provider;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .model(ModelCard::new("m"))
                .status(WorkerStatus::Ready)
                .build(),
        )
    };

    let gateway = info_gateway();
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
    gateway
        .worker_registry
        .register(make_prefill(
            "http://provider-prefill:8000",
            Some(ProviderType::OpenAI),
        ))
        .expect("register provider-marked prefill");
    register_worker_in(
        &gateway,
        "http://local-regular:8000",
        ConnectionMode::Http,
        WorkerType::Regular,
        WorkerStatus::Ready,
    );

    let empty = || Request::new(Body::empty());
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            http_answer(),
            "server info must ignore provider-marked prefill, call {call}"
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            http_answer(),
            "model info must ignore provider-marked prefill, call {call}"
        );
    }

    let provider_hits = Arc::new(AtomicUsize::new(0));
    let count_provider = |hits: Arc<AtomicUsize>| {
        get(move || {
            let hits = Arc::clone(&hits);
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "provider")
            }
        })
    };
    let app = AxumRouter::new()
        .route(
            "/provider/get_server_info",
            count_provider(Arc::clone(&provider_hits)),
        )
        .route(
            "/provider/get_model_info",
            count_provider(Arc::clone(&provider_hits)),
        )
        .route(
            "/local/get_server_info",
            get(|| async { (StatusCode::OK, "local-prefill") }),
        )
        .route(
            "/local/get_model_info",
            get(|| async { (StatusCode::OK, "local-prefill") }),
        );
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "owned loopback stub aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });

    let ctx = Arc::new(
        AppContext::from_config(RouterConfig::default(), 60, None, None)
            .await
            .expect("app context"),
    );
    let pd = PDRouter::new(&ctx).await.expect("pd router");
    ctx.worker_registry
        .register(make_prefill(
            &format!("http://{addr}/provider"),
            Some(ProviderType::OpenAI),
        ))
        .expect("register provider prefill");

    let req_with_auth = |path: &str| {
        Request::builder()
            .uri(path)
            .header(AUTHORIZATION, "Bearer caller-secret")
            .body(Body::empty())
            .expect("request")
    };
    assert_eq!(
        pd.get_server_info(req_with_auth("/get_server_info"))
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        pd.get_model_info(req_with_auth("/get_model_info"))
            .await
            .status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(provider_hits.load(Ordering::SeqCst), 0);

    ctx.worker_registry
        .register(make_prefill(&format!("http://{addr}/local"), None))
        .expect("register local prefill");
    assert_eq!(
        answered_by(pd.get_server_info(req_with_auth("/get_server_info")).await).await,
        (StatusCode::OK, "local-prefill".to_string())
    );
    assert_eq!(
        answered_by(pd.get_model_info(req_with_auth("/get_model_info")).await).await,
        (StatusCode::OK, "local-prefill".to_string())
    );
    assert_eq!(provider_hits.load(Ordering::SeqCst), 0);
    server.abort();
}

#[tokio::test]
async fn the_info_routes_track_custom_worker_readiness_transitions() {
    use smg_worker::test_support::without_runtime_state;

    let gateway = info_gateway();
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
    let raw_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://custom-prefill:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let custom_prefill = without_runtime_state(raw_prefill);
    let prefill_id = gateway
        .worker_registry
        .register(Arc::clone(&custom_prefill))
        .expect("register custom prefill");
    register_worker_in(
        &gateway,
        "http://local-regular:8000",
        ConnectionMode::Http,
        WorkerType::Regular,
        WorkerStatus::Ready,
    );

    assert_eq!(
        gateway
            .worker_registry
            .transition_status(&prefill_id, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );

    let empty = || Request::new(Body::empty());
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            http_answer(),
            "server info after custom prefill becomes NotReady, call {call}"
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            http_answer(),
            "model info after custom prefill becomes NotReady, call {call}"
        );
    }

    let raw_regular: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://custom-regular:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::NotReady)
            .build(),
    );
    let custom_regular = without_runtime_state(raw_regular);
    let gw_pd = info_gateway();
    gw_pd.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
    let reg_id = gw_pd
        .worker_registry
        .register(Arc::clone(&custom_regular))
        .expect("register custom regular");
    let raw_p2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://custom-prefill-2:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    gw_pd
        .worker_registry
        .register(without_runtime_state(raw_p2))
        .expect("register ready custom prefill");
    assert_eq!(
        gw_pd
            .worker_registry
            .transition_status(&reg_id, WorkerStatus::Ready),
        Some((WorkerStatus::NotReady, WorkerStatus::Ready))
    );
    assert_eq!(
        gw_pd
            .worker_registry
            .transition_status(&reg_id, WorkerStatus::NotReady),
        Some((WorkerStatus::Ready, WorkerStatus::NotReady))
    );
    let pd = (StatusCode::OK, "pd".to_string());
    for call in 0..20 {
        assert_eq!(
            answered_by(gw_pd.get_server_info(empty()).await).await,
            pd,
            "server info after custom regular flips Ready->NotReady, call {call}"
        );
        assert_eq!(
            answered_by(gw_pd.get_model_info(empty()).await).await,
            pd,
            "model info after custom regular flips Ready->NotReady, call {call}"
        );
    }
}

#[tokio::test]
async fn the_info_routes_count_a_wrapper_that_forwards_as_any() {
    use std::any::Any;

    use async_trait::async_trait;
    use smg_worker::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{basic::BasicWorker, error::WorkerResult, metadata::WorkerMetadata},
    };

    #[derive(Debug)]
    struct ForwardingAsAnyWorker(BasicWorker);

    #[async_trait]
    impl Worker for ForwardingAsAnyWorker {
        fn as_any(&self) -> &dyn Any {
            self.0.as_any()
        }
        fn url(&self) -> &str {
            self.0.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.0.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.0.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.0.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.0.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.0.set_status(status);
        }
        fn load(&self) -> usize {
            self.0.load()
        }
        fn increment_load(&self) {
            self.0.increment_load();
        }
        fn decrement_load(&self) {
            self.0.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.0.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.0.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.0.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.0.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.0.processed_requests()
        }
        fn increment_processed(&self) {
            self.0.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.0.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.0.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.0.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.0.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.0.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.0.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.0.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.0.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.0.engine_connection().await
        }
    }

    let gateway = info_gateway();
    let wrapped: Arc<dyn Worker> = Arc::new(ForwardingAsAnyWorker(
        BasicWorkerBuilder::new("http://wrapped-regular:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .build(),
    ));
    let wrapped_id = gateway
        .worker_registry
        .register(wrapped)
        .expect("register forwarding wrapper");
    register_worker_in(
        &gateway,
        "grpc://grpc-regular:9000",
        ConnectionMode::Grpc,
        WorkerType::Regular,
        WorkerStatus::Ready,
    );

    let empty = || Request::new(Body::empty());
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            http_answer(),
            "server info must count forwarding wrapper over gRPC regular, call {call}"
        );
        assert_eq!(
            answered_by(gateway.get_model_info(empty()).await).await,
            http_answer(),
            "model info must count forwarding wrapper over gRPC regular, call {call}"
        );
    }

    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
    register_worker_in(
        &gateway,
        "http://pd-prefill:8000",
        ConnectionMode::Http,
        WorkerType::Prefill,
        WorkerStatus::Ready,
    );
    gateway
        .worker_registry
        .transition_status(&wrapped_id, WorkerStatus::NotReady);
    let pd = (StatusCode::OK, "pd".to_string());
    for call in 0..20 {
        assert_eq!(
            answered_by(gateway.get_server_info(empty()).await).await,
            pd,
            "server info after forwarding wrapper flips NotReady, call {call}"
        );
    }
}

#[test]
fn the_info_draw_ignores_unpublished_custom_prefill_inside_membership_batch() {
    use smg_worker::test_support::without_runtime_state;

    let gateway = info_gateway();
    gateway.register_router(router_ids::HTTP_PD, Arc::new(PdInfoRouter));
    register_worker_in(
        &gateway,
        "http://published-regular:8000",
        ConnectionMode::Http,
        WorkerType::Regular,
        WorkerStatus::Ready,
    );

    let raw_prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://batched-custom-prefill:8000")
            .connection_mode(ConnectionMode::Http)
            .worker_type(WorkerType::Prefill)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new("m"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    let custom_prefill = without_runtime_state(raw_prefill);

    gateway.worker_registry.batch_membership(2, || {
        gateway
            .worker_registry
            .register(Arc::clone(&custom_prefill))
            .expect("register custom prefill inside batch");
        assert!(
            gateway
                .worker_registry
                .global_generation()
                .routing()
                .self_hosted_http_prefill()
                .is_empty(),
            "fleet generation stays unpublished inside batch"
        );
        for call in 0..40 {
            let picked = gateway
                .select_router_for_fleet_info()
                .expect("info router picked");
            assert_eq!(
                picked.router_type(),
                "http",
                "unpublished custom prefill must not receive info draw weight inside batch, call {call}"
            );
        }
    });

    assert_eq!(
        gateway
            .worker_registry
            .global_generation()
            .routing()
            .self_hosted_http_prefill()
            .len(),
        1
    );
}
