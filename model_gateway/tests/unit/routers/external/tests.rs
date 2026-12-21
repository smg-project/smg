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

#[tokio::test]
async fn external_rate_limit_and_worker_selection_read_one_consistent_snapshot() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use openai_protocol::worker::WorkerSpec;
    use smg_external_router::known;
    use smg_worker::test_support::no_health_check;
    use uuid::Uuid;

    use crate::{
        rate_limit::{RateLimitBackend, ReserveOutcome, ReserveRequest, UsageSettlement},
        routers::error::extract_error_code_from_response,
    };

    struct PublishingLimitBackend {
        registry: Arc<WorkerRegistry>,
        to_register: Mutex<Option<Arc<dyn Worker>>>,
        reserved_models: Mutex<Vec<String>>,
        closed: AtomicUsize,
        denied_model: &'static str,
    }

    #[async_trait]
    impl RateLimitBackend for PublishingLimitBackend {
        async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
            self.reserved_models
                .lock()
                .expect("reserved models")
                .push(request.model_id.unwrap_or_default().to_owned());
            if let Some(worker) = self.to_register.lock().expect("pending worker").take() {
                self.registry.batch_membership(2, || {
                    self.registry.register(worker).expect("register worker A");
                });
            }
            if request.model_id == Some(self.denied_model) {
                ReserveOutcome::Denied {
                    retry_after_secs: 60,
                }
            } else {
                ReserveOutcome::Admitted
            }
        }

        async fn settle_success(&self, _request_charge_id: Uuid, _usage: UsageSettlement) {}

        async fn close_reserved_only(&self, _request_charge_id: Uuid) {
            self.closed.fetch_add(1, Ordering::AcqRel);
        }

        async fn abandon(&self, _request_charge_id: Uuid) {}
    }

    #[derive(Debug)]
    struct SelectingRouter {
        workers: Arc<dyn WorkerSource>,
        selected_urls: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl ExternalRouter for SelectingRouter {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn router_type(&self) -> &'static str {
            "openai"
        }

        async fn route_chat(
            &self,
            headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: ChatCompletionRequest,
            model_id: &str,
        ) -> Response {
            match self
                .workers
                .select(&SelectWorkerRequest {
                    model_id,
                    headers,
                    router: Some(known::OPENAI),
                    ..Default::default()
                })
                .await
            {
                Ok(worker) => {
                    self.selected_urls
                        .lock()
                        .expect("selected urls")
                        .push(worker.url().to_owned());
                    StatusCode::OK.into_response()
                }
                Err(resp) => resp,
            }
        }
    }

    let registry = Arc::new(WorkerRegistry::new());
    let spec: WorkerSpec = serde_json::from_value(json!({
        "url": "https://api.openai.example/v1",
        "runtime_type": "external",
        "provider": "openai",
        "models": [{"id": "A", "aliases": ["x"]}],
    }))
    .expect("worker spec");
    let worker_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build(),
    );
    assert!(worker_a.is_available());
    assert!(worker_a.supports_model("x"));

    let backend = Arc::new(PublishingLimitBackend {
        registry: Arc::clone(&registry),
        to_register: Mutex::new(Some(worker_a)),
        reserved_models: Mutex::new(Vec::new()),
        closed: AtomicUsize::new(0),
        denied_model: "A",
    });
    let router = Arc::new(SelectingRouter {
        workers: GatewayWorkers::source(Arc::clone(&registry)),
        selected_urls: Mutex::new(Vec::new()),
    });
    let adapter = ExternalRouterAdapter {
        spec: known::OPENAI,
        inner: Arc::clone(&router) as Arc<dyn ExternalRouter>,
        rate_limit_manager: Some(Arc::new(RateLimitManager::new(
            Arc::clone(&backend) as Arc<dyn RateLimitBackend>
        ))),
        worker_registry: Arc::clone(&registry),
    };

    let body: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("chat request");
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("header:t1"));

    let first = adapter
        .route_chat(None, &tenant_meta, Arc::new(body.clone()), "x")
        .await;
    assert_eq!(
        first.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "a worker published during reserve().await must not be selected under an unaliased reservation"
    );
    assert_eq!(
        extract_error_code_from_response(&first),
        "model_inventory_unavailable"
    );
    assert!(!smg_external_router::retry::is_retryable_response(&first));
    assert!(router
        .selected_urls
        .lock()
        .expect("selected urls")
        .is_empty());
    assert_eq!(backend.closed.load(Ordering::Acquire), 1);

    let retry = adapter
        .route_chat(None, &tenant_meta, Arc::new(body), "x")
        .await;
    assert_eq!(retry.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(router
        .selected_urls
        .lock()
        .expect("selected urls")
        .is_empty());
    assert_eq!(
        *backend.reserved_models.lock().expect("reserved models"),
        vec!["x".to_string(), "A".to_string()]
    );
}

#[tokio::test]
async fn pinned_external_snapshot_preserves_lazy_refresh_and_isolates_concurrent_shadowing() {
    use axum::{routing::get, Json};
    use openai_protocol::worker::WorkerSpec;
    use smg_external_router::known;
    use smg_worker::test_support::no_health_check;
    use uuid::Uuid;

    use crate::rate_limit::{RateLimitBackend, ReserveOutcome, ReserveRequest, UsageSettlement};

    struct RegisteringBackend {
        registry: Arc<WorkerRegistry>,
        on_reserve: Mutex<Option<Arc<dyn Worker>>>,
        reserved_models: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl RateLimitBackend for RegisteringBackend {
        async fn reserve(&self, request: ReserveRequest<'_>) -> ReserveOutcome {
            self.reserved_models
                .lock()
                .expect("reserved models")
                .push(request.model_id.unwrap_or_default().to_owned());
            if let Some(worker) = self.on_reserve.lock().expect("on_reserve").take() {
                self.registry.register(worker).expect("register worker");
            }
            ReserveOutcome::Admitted
        }

        async fn settle_success(&self, _request_charge_id: Uuid, _usage: UsageSettlement) {}
        async fn close_reserved_only(&self, _request_charge_id: Uuid) {}
        async fn abandon(&self, _request_charge_id: Uuid) {}
    }

    #[derive(Debug)]
    struct SelectingRouter {
        workers: Arc<dyn WorkerSource>,
        selected_urls: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl ExternalRouter for SelectingRouter {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn router_type(&self) -> &'static str {
            "openai"
        }

        async fn route_chat(
            &self,
            headers: Option<&HeaderMap>,
            _tenant_meta: &TenantRequestMeta,
            _body: ChatCompletionRequest,
            model_id: &str,
        ) -> Response {
            match self
                .workers
                .select(&SelectWorkerRequest {
                    model_id,
                    headers,
                    router: Some(known::OPENAI),
                    ..Default::default()
                })
                .await
            {
                Ok(worker) => {
                    self.selected_urls
                        .lock()
                        .expect("selected urls")
                        .push(worker.url().to_owned());
                    StatusCode::OK.into_response()
                }
                Err(resp) => resp,
            }
        }
    }

    let make_worker = |url: &str, models: Value| -> Arc<dyn Worker> {
        let spec: WorkerSpec = serde_json::from_value(json!({
            "url": url,
            "runtime_type": "external",
            "provider": "openai",
            "models": models,
        }))
        .expect("worker spec");
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .health_config(no_health_check())
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let worker_a = make_worker(
        "https://worker-a.example/v1",
        json!([{"id": "A", "aliases": ["x"]}]),
    );
    registry.register(worker_a).expect("register worker A");

    let canonical_x = make_worker("https://worker-x.example/v1", json!([{"id": "x"}]));
    let backend = Arc::new(RegisteringBackend {
        registry: Arc::clone(&registry),
        on_reserve: Mutex::new(Some(canonical_x)),
        reserved_models: Mutex::new(Vec::new()),
    });
    let router = Arc::new(SelectingRouter {
        workers: GatewayWorkers::source(Arc::clone(&registry)),
        selected_urls: Mutex::new(Vec::new()),
    });
    let adapter = ExternalRouterAdapter {
        spec: known::OPENAI,
        inner: Arc::clone(&router) as Arc<dyn ExternalRouter>,
        rate_limit_manager: Some(Arc::new(RateLimitManager::new(
            Arc::clone(&backend) as Arc<dyn RateLimitBackend>
        ))),
        worker_registry: Arc::clone(&registry),
    };
    let tenant_meta = RouteRequestMeta::new(TenantKey::from("header:t1"));
    let req_x: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "x",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("chat req");

    let resp = adapter
        .route_chat(None, &tenant_meta, Arc::new(req_x), "x")
        .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        *backend.reserved_models.lock().expect("reserved models"),
        vec!["A".to_string()]
    );
    assert_eq!(
        *router.selected_urls.lock().expect("selected urls"),
        vec!["https://worker-a.example/v1".to_string()]
    );

    let app = axum::Router::new().route(
        "/v1/models",
        get(|| async { Json(json!({"data": [{"id": "fresh-model"}]})) }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind stub");
    let addr = listener.local_addr().expect("local addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server aborted when the test ends"
    )]
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let registry2 = Arc::new(WorkerRegistry::new());
    let stub_url = format!("http://{addr}");
    registry2
        .register(make_worker(&stub_url, json!([{"id": "declared"}])))
        .expect("register stub worker");
    let late_aliased = make_worker(
        "https://late-b.example/v1",
        json!([{"id": "B", "aliases": ["fresh-model"]}]),
    );
    let backend2 = Arc::new(RegisteringBackend {
        registry: Arc::clone(&registry2),
        on_reserve: Mutex::new(Some(late_aliased)),
        reserved_models: Mutex::new(Vec::new()),
    });
    let router2 = Arc::new(SelectingRouter {
        workers: GatewayWorkers::source(Arc::clone(&registry2)),
        selected_urls: Mutex::new(Vec::new()),
    });
    let adapter2 = ExternalRouterAdapter {
        spec: known::OPENAI,
        inner: Arc::clone(&router2) as Arc<dyn ExternalRouter>,
        rate_limit_manager: Some(Arc::new(RateLimitManager::new(
            Arc::clone(&backend2) as Arc<dyn RateLimitBackend>
        ))),
        worker_registry: Arc::clone(&registry2),
    };
    let req_fresh: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "fresh-model",
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("chat req");

    let resp2 = adapter2
        .route_chat(None, &tenant_meta, Arc::new(req_fresh), "fresh-model")
        .await;
    server.abort();
    assert_eq!(resp2.status(), StatusCode::OK);
    assert_eq!(
        *backend2.reserved_models.lock().expect("reserved models"),
        vec!["fresh-model".to_string()]
    );
    assert_eq!(
        *router2.selected_urls.lock().expect("selected urls"),
        vec![stub_url]
    );
}
