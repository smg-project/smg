#![expect(
    clippy::unwrap_used,
    reason = "unit test helpers panic on setup failure"
)]

use std::{any::Any, collections::BTreeSet, sync::Arc};

use async_trait::async_trait;
use axum::{
    body::{to_bytes, Body},
    extract::Request,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    messages::CreateMessageRequest,
    model_card::ModelCard,
    realtime_session::RealtimeSessionCreateRequest,
    worker::{ProviderType, WorkerStatus},
};
use serde_json::json;
use smg_worker::{
    connection::backend_tls::BackendTlsPolicyConfig,
    identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType},
    inference_pool::{InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL},
    labels::DISCOVERY_PROVIDER_LABEL,
};

use super::*;
use crate::{
    middleware::{RouteRequestMeta, TenantKey},
    routers::{
        error::extract_error_code_from_response,
        factory::router_ids,
        grpc::backend_client::BasicWorkerBuilder,
        inference_pool::{InferencePoolScope, PoolTlsContext},
    },
};

const MODEL: &str = "llama-3";

#[derive(Debug)]
struct TagRouter(&'static str);

#[async_trait]
impl RouterTrait for TagRouter {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn router_type(&self) -> &'static str {
        self.0
    }

    async fn route_chat(
        &self,
        _headers: Option<&HeaderMap>,
        _tenant_meta: &TenantRequestMeta,
        _body: Arc<ChatCompletionRequest>,
        _model_id: &str,
    ) -> Response {
        (StatusCode::OK, self.0).into_response()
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

    async fn health_generate(&self, _req: Request<Body>) -> Response {
        (StatusCode::OK, self.0).into_response()
    }
}

fn chat_request() -> Arc<ChatCompletionRequest> {
    Arc::new(
        serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap(),
    )
}

fn meta_with_scope(scope: Arc<InferencePoolScope>) -> TenantRequestMeta {
    RouteRequestMeta::new(TenantKey::from("tenant-a")).with_extension(scope)
}

fn pool_worker(url: &str, mode: ConnectionMode, pool: Option<&str>) -> Arc<dyn Worker> {
    let mut b = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(mode)
        .runtime_type(RuntimeType::Vllm);
    if let Some(pool) = pool {
        b = b
            .label(INFERENCE_POOL_LABEL, pool)
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER);
    }
    let w = b.build();
    w.set_status(WorkerStatus::Ready);
    Arc::new(w)
}

fn external_worker(url: &str) -> Arc<dyn Worker> {
    let mut card = ModelCard::new(MODEL);
    card.provider = Some(ProviderType::OpenAI);
    let w = BasicWorkerBuilder::new(url)
        .model(card)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .runtime_type(RuntimeType::External)
        .label(INFERENCE_POOL_LABEL, "ml/pool-ext")
        .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
        .build();
    w.set_status(WorkerStatus::Ready);
    Arc::new(w)
}

fn igw_gateway(registry: Arc<WorkerRegistry>) -> Arc<Gateway> {
    let mut gw = Gateway::new(registry);
    gw.enable_igw = true;
    let gw = Arc::new(gw);
    gw.register_router(router_ids::HTTP_REGULAR, Arc::new(TagRouter("http")));
    gw.register_router(router_ids::GRPC_REGULAR, Arc::new(TagRouter("grpc")));
    gw.register_router(router_ids::HTTP_PD, Arc::new(TagRouter("pd")));
    gw.register_router(router_ids::HTTP_OPENAI, Arc::new(TagRouter("openai")));
    gw.set_default_router(router_ids::HTTP_REGULAR);
    gw
}

async fn body_text(resp: Response) -> String {
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn two_pools_same_model_route_to_their_own_family_and_empty_pool_fails_closed() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(pool_worker(
            "http://10.0.0.1:8000",
            ConnectionMode::Http,
            Some("ml/pool-http"),
        ))
        .unwrap();
    registry
        .register(pool_worker(
            "grpc://10.0.0.2:9000",
            ConnectionMode::Grpc,
            Some("ml/pool-grpc"),
        ))
        .unwrap();
    // Unlabelled worker must never satisfy a scoped pool.
    registry
        .register(pool_worker(
            "http://10.0.0.3:8000",
            ConnectionMode::Http,
            None,
        ))
        .unwrap();

    let gw = igw_gateway(registry);

    // HTTP pool selects HTTP family only.
    let http_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-http").unwrap(),
        None,
    ));
    for _ in 0..10 {
        let resp = gw
            .route_chat(
                None,
                &meta_with_scope(Arc::clone(&http_scope)),
                chat_request(),
                MODEL,
            )
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_text(resp).await, "http");
    }

    // gRPC pool selects gRPC family only.
    let grpc_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-grpc").unwrap(),
        None,
    ));
    for _ in 0..10 {
        let resp = gw
            .route_chat(
                None,
                &meta_with_scope(Arc::clone(&grpc_scope)),
                chat_request(),
                MODEL,
            )
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_text(resp).await, "grpc");
    }

    // Empty pool -> 503 inference_pool_unavailable (never falls back to default router).
    let empty_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-empty").unwrap(),
        None,
    ));
    let resp = gw
        .route_chat(None, &meta_with_scope(empty_scope), chat_request(), MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_unavailable"
    );
}

#[tokio::test]
async fn mixed_pool_weights_http_and_grpc_families_by_in_pool_counts() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(pool_worker(
            "http://10.0.0.1:8000",
            ConnectionMode::Http,
            Some("ml/mixed"),
        ))
        .unwrap();
    registry
        .register(pool_worker(
            "grpc://10.0.0.2:9000",
            ConnectionMode::Grpc,
            Some("ml/mixed"),
        ))
        .unwrap();

    let gw = igw_gateway(registry);
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "mixed").unwrap(),
        None,
    ));

    let mut seen = BTreeSet::new();
    for _ in 0..64 {
        let resp = gw
            .route_chat(
                None,
                &meta_with_scope(Arc::clone(&scope)),
                chat_request(),
                MODEL,
            )
            .await;
        assert_eq!(resp.status(), StatusCode::OK);
        seen.insert(body_text(resp).await);
    }
    assert_eq!(
        seen,
        BTreeSet::from(["grpc".to_string(), "http".to_string()])
    );
}

/// A family with no ready worker in the pool takes no request. A ready
/// worker outside the pool does not count. If no family has a ready
/// worker, both families keep their weights.
#[tokio::test]
async fn a_pool_family_with_no_ready_worker_in_the_pool_takes_no_request() {
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "mixed").unwrap(),
        None,
    ));
    for (http, grpc, families) in [
        (WorkerStatus::NotReady, WorkerStatus::Ready, &["grpc"][..]),
        (WorkerStatus::Pending, WorkerStatus::Ready, &["grpc"][..]),
        (WorkerStatus::Ready, WorkerStatus::NotReady, &["http"][..]),
        (
            WorkerStatus::NotReady,
            WorkerStatus::Pending,
            &["grpc", "http"][..],
        ),
    ] {
        let registry = Arc::new(WorkerRegistry::new());
        let in_pool = pool_worker(
            "http://10.0.0.1:8000",
            ConnectionMode::Http,
            Some("ml/mixed"),
        );
        in_pool.set_status(http);
        registry.register(in_pool).unwrap();
        let in_pool = pool_worker(
            "grpc://10.0.0.2:9000",
            ConnectionMode::Grpc,
            Some("ml/mixed"),
        );
        in_pool.set_status(grpc);
        registry.register(in_pool).unwrap();
        // Ready, but outside the pool.
        let outside = pool_worker("http://10.0.0.3:8000", ConnectionMode::Http, None);
        registry.register(outside).unwrap();
        let gw = igw_gateway(registry);

        let mut seen = BTreeSet::new();
        for _ in 0..64 {
            let resp = gw
                .route_chat(
                    None,
                    &meta_with_scope(Arc::clone(&scope)),
                    chat_request(),
                    MODEL,
                )
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
            seen.insert(body_text(resp).await);
        }
        let families: BTreeSet<String> = families.iter().map(|family| family.to_string()).collect();
        assert_eq!(seen, families, "HTTP {http:?}, gRPC {grpc:?}");
    }
}

/// A pool with a ready HTTP worker and a gRPC worker that is not ready.
fn pool_with_unready_grpc() -> Arc<Gateway> {
    let registry = Arc::new(WorkerRegistry::new());
    let http = pool_worker(
        "http://10.0.0.1:8000",
        ConnectionMode::Http,
        Some("ml/mixed"),
    );
    registry.register(http).unwrap();
    let grpc = pool_worker(
        "grpc://10.0.0.2:9000",
        ConnectionMode::Grpc,
        Some("ml/mixed"),
    );
    grpc.set_status(WorkerStatus::NotReady);
    registry.register(grpc).unwrap();
    igw_gateway(registry)
}

/// An empty message (a `max_tokens` of 0) goes to the gRPC router, also
/// when its pool worker is not ready: the router answers it without a
/// worker, and the HTTP router refuses it. Other Messages requests take
/// the pool's draw.
#[tokio::test]
async fn a_pool_empty_message_goes_to_grpc_when_its_worker_is_not_ready() {
    let gw = pool_with_unready_grpc();
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "mixed").unwrap(),
        None,
    ));
    for (max_tokens, family) in [(0, "grpc"), (16, "http")] {
        let body: CreateMessageRequest = serde_json::from_value(json!({
            "model": MODEL,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let body = Arc::new(body);
        for _ in 0..64 {
            let meta = meta_with_scope(Arc::clone(&scope));
            let resp = gw
                .route_messages(None, &meta, Arc::clone(&body), MODEL)
                .await;
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(body_text(resp).await, family, "max_tokens {max_tokens}");
        }
    }
}

/// A request that names no model keeps the weights: the draw does not know
/// if it uses a worker.
#[tokio::test]
async fn a_pool_request_that_names_no_model_keeps_the_weights() {
    let gw = pool_with_unready_grpc();
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "mixed").unwrap(),
        None,
    ));
    let mut seen = BTreeSet::new();
    for _ in 0..64 {
        let mut req = Request::new(Body::empty());
        req.extensions_mut().insert(Arc::clone(&scope));
        let resp = gw.health_generate(req).await;
        assert_eq!(resp.status(), StatusCode::OK);
        seen.insert(body_text(resp).await);
    }
    assert_eq!(
        seen,
        BTreeSet::from(["grpc".to_string(), "http".to_string()])
    );
}

#[tokio::test]
async fn external_worker_is_ignored_under_inference_pool_scope() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(external_worker("https://api.openai.com"))
        .unwrap();

    let gw = igw_gateway(registry);
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-ext").unwrap(),
        None,
    ));
    let resp = gw
        .route_chat(None, &meta_with_scope(scope), chat_request(), MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_unavailable"
    );
}

#[tokio::test]
async fn tls_scope_rejects_grpc_only_pool_with_502_and_realtime_with_501() {
    let registry = Arc::new(WorkerRegistry::new());
    registry
        .register(pool_worker(
            "grpc://10.0.0.2:9000",
            ConnectionMode::Grpc,
            Some("ml/grpc-tls"),
        ))
        .unwrap();

    let gw = igw_gateway(registry);
    let tls_ctx = Arc::new(
        PoolTlsContext::new(BackendTlsPolicyConfig {
            ca_certificates: vec![],
            use_well_known_roots: true,
            sni_hostname: Some("backend.internal".to_string()),
            subject_alt_names: vec![],
            client_identity: None,
        })
        .unwrap(),
    );
    let tls_scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "grpc-tls").unwrap(),
        Some(tls_ctx),
    ));

    let resp = gw
        .route_chat(
            None,
            &meta_with_scope(Arc::clone(&tls_scope)),
            chat_request(),
            MODEL,
        )
        .await;
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "backend_tls_unsupported"
    );

    // Realtime REST + WS + WebRTC all return 501 inference_pool_route_unsupported.
    let session_req: RealtimeSessionCreateRequest =
        serde_json::from_value(json!({ "type": "realtime", "model": MODEL })).unwrap();
    let rt_meta = meta_with_scope(Arc::clone(&tls_scope));
    let rt_resp = gw
        .route_realtime_session(None, Some(&rt_meta), &session_req)
        .await;
    assert_eq!(rt_resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&rt_resp),
        "inference_pool_route_unsupported"
    );

    let mut ws_req = Request::new(Body::empty());
    ws_req.extensions_mut().insert(Arc::clone(&tls_scope));
    let ws_resp = gw.route_realtime_ws(ws_req, MODEL).await;
    assert_eq!(ws_resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&ws_resp),
        "inference_pool_route_unsupported"
    );

    let mut webrtc_req = Request::new(Body::empty());
    webrtc_req.extensions_mut().insert(tls_scope);
    let webrtc_resp = gw.route_realtime_webrtc(webrtc_req, MODEL).await;
    assert_eq!(webrtc_resp.status(), StatusCode::NOT_IMPLEMENTED);
    assert_eq!(
        extract_error_code_from_response(&webrtc_resp),
        "inference_pool_route_unsupported"
    );
}

#[tokio::test]
async fn single_router_mode_delegates_to_default_router_for_scope_enforcement() {
    let registry = Arc::new(WorkerRegistry::new());
    let mut gw = Gateway::new(registry);
    gw.enable_igw = false;
    let gw = Arc::new(gw);
    gw.register_router(
        router_ids::HTTP_REGULAR,
        Arc::new(TagRouter("default-http")),
    );
    gw.set_default_router(router_ids::HTTP_REGULAR);

    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "any-pool").unwrap(),
        None,
    ));
    let resp = gw
        .route_chat(None, &meta_with_scope(scope), chat_request(), MODEL)
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(body_text(resp).await, "default-http");
}
