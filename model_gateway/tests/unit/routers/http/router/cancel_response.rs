use std::net::SocketAddr;

use axum::{
    http::header::AUTHORIZATION,
    routing::{get, post, MethodRouter},
    Router as AxumRouter,
};
use openai_protocol::worker::{ProviderType, WorkerSpec};
use parking_lot::Mutex;
use smg_worker::test_support::no_health_check;
use tokio::{net::TcpListener, task::JoinHandle};

use super::{tests::streaming_router, *};
use crate::{
    config::types::PolicyConfig,
    routers::{grpc::backend_client::BasicWorkerBuilder, provider_support},
    tenant::TenantKey,
};

type Seen = Arc<Mutex<Vec<Vec<String>>>>;

fn recorded_credentials(headers: &HeaderMap) -> Vec<String> {
    ["authorization", "x-api-key", "x-goog-api-key"]
        .into_iter()
        .flat_map(|name| {
            headers
                .get_all(name)
                .iter()
                .map(move |value| format!("{name}={}", value.to_str().unwrap_or("<non-utf8>")))
        })
        .collect()
}

fn record_status(seen: Seen, status: StatusCode) -> MethodRouter {
    post(move |headers: HeaderMap| {
        let seen = Arc::clone(&seen);
        async move {
            seen.lock().push(recorded_credentials(&headers));
            status
        }
    })
}

fn require_auth(
    seen: Seen,
    expected_auth: &'static str,
    status: StatusCode,
    body: &'static str,
) -> MethodRouter {
    post(move |headers: HeaderMap| {
        let seen = Arc::clone(&seen);
        async move {
            let creds = recorded_credentials(&headers);
            let authorized = creds.as_slice() == [expected_auth];
            seen.lock().push(creds);
            if authorized {
                (status, body)
            } else {
                (StatusCode::UNAUTHORIZED, "unauthorized")
            }
        }
    })
}

async fn spawn_stub(app: AxumRouter) -> (SocketAddr, JoinHandle<()>) {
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
    (addr, server)
}

fn spec_worker(
    url: String,
    worker_type: WorkerType,
    runtime_type: RuntimeType,
    provider: Option<ProviderType>,
    api_key: Option<&str>,
) -> BasicWorker {
    let mut spec = WorkerSpec::new(url);
    spec.worker_type = worker_type;
    spec.runtime_type = runtime_type;
    spec.provider = provider;
    spec.api_key = api_key.map(str::to_owned);
    BasicWorkerBuilder::from_spec(spec)
        .health_config(no_health_check())
        .build()
}

#[tokio::test]
async fn cancel_response_never_contacts_external_workers_or_leaks_caller_auth() {
    let self_regular_seen: Seen = Arc::default();
    let self_decode_seen: Seen = Arc::default();
    let ext_openai_seen: Seen = Arc::default();
    let ext_anthropic_seen: Seen = Arc::default();
    let ext_gemini_seen: Seen = Arc::default();
    let ext_workflow_seen: Seen = Arc::default();
    let ext_provider_only_seen: Seen = Arc::default();
    let ext_decode_seen: Seen = Arc::default();

    let app = AxumRouter::new()
        .route(
            "/self-regular/v1/responses/{id}/cancel",
            record_status(Arc::clone(&self_regular_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/self-decode/v1/responses/{id}/cancel",
            record_status(Arc::clone(&self_decode_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-openai/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_openai_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-anthropic/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_anthropic_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-gemini/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_gemini_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-workflow/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_workflow_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-provider-only/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_provider_only_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-decode/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_decode_seen), StatusCode::NOT_FOUND),
        );
    let (addr, server) = spawn_stub(app).await;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                format!("http://{addr}/self-regular"),
                WorkerType::Regular,
                RuntimeType::Sglang,
                None,
                Some("worker-local-key"),
            ),
            spec_worker(
                format!("http://{addr}/self-decode"),
                WorkerType::Decode,
                RuntimeType::Sglang,
                None,
                Some("worker-decode-key"),
            ),
            spec_worker(
                format!("http://{addr}/ext-openai"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                None,
            ),
            spec_worker(
                format!("http://{addr}/ext-anthropic"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::Anthropic),
                Some("worker-ant-key"),
            ),
            spec_worker(
                format!("http://{addr}/ext-gemini"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::Gemini),
                None,
            ),
            spec_worker(
                format!("http://{addr}/ext-workflow"),
                WorkerType::Regular,
                RuntimeType::External,
                None,
                Some("worker-ext-key"),
            ),
            spec_worker(
                format!("http://{addr}/ext-provider-only"),
                WorkerType::Regular,
                RuntimeType::Unspecified,
                Some(ProviderType::Anthropic),
                Some("worker-prov-key"),
            ),
            spec_worker(
                format!("http://{addr}/ext-decode"),
                WorkerType::Decode,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                None,
            ),
        ],
    );

    let mut caller_headers = HeaderMap::new();
    caller_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-secret"),
    );
    caller_headers.insert("x-api-key", HeaderValue::from_static("caller-ant-secret"));
    caller_headers.insert(
        "x-goog-api-key",
        HeaderValue::from_static("caller-goog-secret"),
    );
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router
        .cancel_response(Some(&caller_headers), &tenant, "resp_1")
        .await;
    server.abort();

    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        *self_regular_seen.lock(),
        vec![vec!["authorization=Bearer caller-secret".to_owned()]]
    );
    assert_eq!(
        *self_decode_seen.lock(),
        vec![vec!["authorization=Bearer caller-secret".to_owned()]]
    );
    assert!(ext_openai_seen.lock().is_empty(), "openai external hit");
    assert!(
        ext_anthropic_seen.lock().is_empty(),
        "anthropic external hit"
    );
    assert!(ext_gemini_seen.lock().is_empty(), "gemini external hit");
    assert!(ext_workflow_seen.lock().is_empty(), "workflow external hit");
    assert!(
        ext_provider_only_seen.lock().is_empty(),
        "provider-only worker hit"
    );
    assert!(ext_decode_seen.lock().is_empty(), "decode external hit");
}

#[tokio::test]
async fn cancel_response_succeeds_on_self_hosted_workers_with_worker_key_and_caller_auth() {
    let self_regular_seen: Seen = Arc::default();
    let self_decode_seen: Seen = Arc::default();
    let ext_seen: Seen = Arc::default();

    let app = AxumRouter::new()
        .route(
            "/self-regular/v1/responses/{id}/cancel",
            require_auth(
                Arc::clone(&self_regular_seen),
                "authorization=Bearer local-regular-key",
                StatusCode::NOT_FOUND,
                "not found",
            ),
        )
        .route(
            "/self-decode/v1/responses/{id}/cancel",
            require_auth(
                Arc::clone(&self_decode_seen),
                "authorization=Bearer local-decode-key",
                StatusCode::OK,
                r#"{"id":"resp_1","status":"cancelled"}"#,
            ),
        )
        .route(
            "/ext-openai/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_seen), StatusCode::OK),
        );
    let (addr, server) = spawn_stub(app).await;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                format!("http://{addr}/self-regular"),
                WorkerType::Regular,
                RuntimeType::Sglang,
                None,
                Some("local-regular-key"),
            ),
            spec_worker(
                format!("http://{addr}/self-decode"),
                WorkerType::Decode,
                RuntimeType::Sglang,
                None,
                Some("local-decode-key"),
            ),
            spec_worker(
                format!("http://{addr}/ext-openai"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                Some("provider-secret"),
            ),
        ],
    );
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router.cancel_response(None, &tenant, "resp_1").await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read cancel body");
    assert_eq!(body.as_ref(), br#"{"id":"resp_1","status":"cancelled"}"#);
    assert_eq!(
        *self_decode_seen.lock(),
        vec![vec!["authorization=Bearer local-decode-key".to_owned()]]
    );
    for creds in self_regular_seen.lock().iter() {
        assert_eq!(creds.as_slice(), ["authorization=Bearer local-regular-key"]);
    }
    assert!(
        ext_seen.lock().is_empty(),
        "external worker must not be hit"
    );
    server.abort();

    let passthrough_seen: Seen = Arc::default();
    let passthrough_ext_seen: Seen = Arc::default();
    let app = AxumRouter::new()
        .route(
            "/self-passthrough/v1/responses/{id}/cancel",
            require_auth(
                Arc::clone(&passthrough_seen),
                "authorization=Bearer caller-local-token",
                StatusCode::OK,
                r#"{"id":"resp_2","status":"cancelled"}"#,
            ),
        )
        .route(
            "/ext-anthropic/v1/responses/{id}/cancel",
            record_status(Arc::clone(&passthrough_ext_seen), StatusCode::NOT_FOUND),
        );
    let (addr, server) = spawn_stub(app).await;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                format!("http://{addr}/self-passthrough"),
                WorkerType::Regular,
                RuntimeType::Sglang,
                None,
                None,
            ),
            spec_worker(
                format!("http://{addr}/ext-anthropic"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::Anthropic),
                Some("ant-worker-key"),
            ),
        ],
    );
    let mut caller_headers = HeaderMap::new();
    caller_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-local-token"),
    );

    let response = router
        .cancel_response(Some(&caller_headers), &tenant, "resp_2")
        .await;
    server.abort();

    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("read cancel body");
    assert_eq!(body.as_ref(), br#"{"id":"resp_2","status":"cancelled"}"#);
    assert_eq!(
        *passthrough_seen.lock(),
        vec![vec!["authorization=Bearer caller-local-token".to_owned()]]
    );
    assert!(
        passthrough_ext_seen.lock().is_empty(),
        "external worker must not be hit"
    );
}

#[tokio::test]
async fn cancel_response_with_only_external_workers_returns_503_without_sending_requests() {
    let ext_seen: Seen = Arc::default();
    let app = AxumRouter::new()
        .route(
            "/ext-openai/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext-anthropic/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_seen), StatusCode::NOT_FOUND),
        );
    let (addr, server) = spawn_stub(app).await;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                format!("http://{addr}/ext-openai"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                Some("openai-key"),
            ),
            spec_worker(
                format!("http://{addr}/ext-anthropic"),
                WorkerType::Regular,
                RuntimeType::External,
                None,
                None,
            ),
        ],
    );
    let mut caller_headers = HeaderMap::new();
    caller_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-secret"),
    );
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let response = router
        .cancel_response(Some(&caller_headers), &tenant, "resp_1")
        .await;
    server.abort();

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(extract_error_code_from_response(&response), "no_workers");
    assert!(
        ext_seen.lock().is_empty(),
        "external workers must not be hit"
    );
}

#[test]
fn select_first_worker_skips_external_workers_and_keeps_worker_box_ai() {
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                "https://api.x.ai".to_owned(),
                WorkerType::Regular,
                RuntimeType::Unspecified,
                None,
                None,
            ),
            spec_worker(
                "https://api.openai.com".to_owned(),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                None,
            ),
            spec_worker(
                "http://worker.box.ai:8000".to_owned(),
                WorkerType::Regular,
                RuntimeType::Vllm,
                None,
                None,
            ),
        ],
    );

    let selected = router
        .select_first_worker(None)
        .expect("self-hosted worker.box.ai must be selected");
    assert_eq!(selected.url(), "http://worker.box.ai:8000");

    let external_only = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                "https://api.x.ai".to_owned(),
                WorkerType::Regular,
                RuntimeType::Unspecified,
                None,
                None,
            ),
            spec_worker(
                "https://api.openai.com".to_owned(),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                None,
            ),
        ],
    );
    let err = external_only
        .select_first_worker(None)
        .expect_err("external-only fleet must return 503");
    assert_eq!(err.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(extract_error_code_from_response(&err), "no_workers");
}

#[tokio::test]
async fn proxy_get_request_never_forwards_caller_auth_to_external_workers() {
    let record_get = |seen: Seen, body: &'static str| {
        get(move |headers: HeaderMap| {
            let seen = Arc::clone(&seen);
            async move {
                seen.lock().push(recorded_credentials(&headers));
                (StatusCode::OK, body)
            }
        })
    };

    let ext_seen: Seen = Arc::default();
    let self_seen: Seen = Arc::default();
    let app = AxumRouter::new()
        .route(
            "/ext-openai/get_server_info",
            record_get(Arc::clone(&ext_seen), "ext"),
        )
        .route(
            "/ext-openai/get_model_info",
            record_get(Arc::clone(&ext_seen), "ext"),
        )
        .route(
            "/ext-openai/health_generate",
            record_get(Arc::clone(&ext_seen), "ext"),
        )
        .route(
            "/self-regular/get_server_info",
            record_get(Arc::clone(&self_seen), "local"),
        )
        .route(
            "/self-regular/get_model_info",
            record_get(Arc::clone(&self_seen), "local"),
        )
        .route(
            "/self-regular/health_generate",
            record_get(Arc::clone(&self_seen), "local"),
        );
    let (addr, server) = spawn_stub(app).await;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                format!("http://{addr}/ext-openai"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                Some("openai-key"),
            ),
            spec_worker(
                format!("http://{addr}/self-regular"),
                WorkerType::Regular,
                RuntimeType::Sglang,
                None,
                None,
            ),
        ],
    );

    let make_req = |path: &str| {
        Request::builder()
            .uri(path)
            .header(AUTHORIZATION, "Bearer caller-secret")
            .body(Body::empty())
            .expect("get request")
    };
    for response in [
        router.get_server_info(make_req("/get_server_info")).await,
        router.get_model_info(make_req("/get_model_info")).await,
        router.health_generate(make_req("/health_generate")).await,
    ] {
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("read body");
        assert_eq!(body.as_ref(), b"local");
    }
    server.abort();

    assert!(
        ext_seen.lock().is_empty(),
        "external worker must not receive proxy GET requests"
    );
    assert_eq!(self_seen.lock().len(), 3);
}

#[test]
fn targets_provider_keeps_worker_box_ai_and_excludes_api_x_ai() {
    let mut vllm_box = WorkerSpec::new("http://worker.box.ai:8000");
    vllm_box.runtime_type = RuntimeType::Vllm;
    assert!(!provider_support::targets_provider(&vllm_box));

    let unspecified_box = WorkerSpec::new("http://worker.box.ai:8000");
    assert!(!provider_support::targets_provider(&unspecified_box));

    let api_x_ai = WorkerSpec::new("https://api.x.ai");
    assert!(provider_support::targets_provider(&api_x_ai));
}

#[tokio::test]
async fn cancel_response_snapshot_keeps_worker_box_ai_and_excludes_api_x_ai() {
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            spec_worker(
                "http://worker.box.ai:8000".to_owned(),
                WorkerType::Regular,
                RuntimeType::Vllm,
                None,
                None,
            ),
            spec_worker(
                "https://api.x.ai".to_owned(),
                WorkerType::Regular,
                RuntimeType::Unspecified,
                None,
                None,
            ),
        ],
    );
    let eligible: Vec<String> = router
        .worker_registry
        .global_generation()
        .routing()
        .self_hosted_http_cancel(None)
        .iter()
        .map(|w| w.url().to_owned())
        .collect();
    assert_eq!(eligible, ["http://worker.box.ai:8000"]);

    let xai_seen: Seen = Arc::default();
    let app = AxumRouter::new().route(
        "/v1/responses/{id}/cancel",
        record_status(Arc::clone(&xai_seen), StatusCode::NOT_FOUND),
    );
    let (addr, server) = spawn_stub(app).await;
    let xai_worker = BasicWorkerBuilder::from_spec(WorkerSpec::new("https://api.x.ai"))
        .http_request_base_url(format!("http://{addr}"))
        .health_config(no_health_check())
        .build();
    let xai_only = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![xai_worker]);
    let mut headers = HeaderMap::new();
    headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-secret"),
    );
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let resp = xai_only
        .cancel_response(Some(&headers), &tenant, "resp_1")
        .await;
    server.abort();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(extract_error_code_from_response(&resp), "no_workers");
    assert!(xai_seen.lock().is_empty(), "api.x.ai stub must not be hit");
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn scoped_cancel_and_proxy_get_use_pool_snapshot_and_exclude_external_workers() {
    use smg_worker::{
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
    };

    use crate::middleware::RouteRequestMeta;

    let pool_worker = |url: String,
                       worker_type: WorkerType,
                       runtime_type: RuntimeType,
                       provider: Option<ProviderType>,
                       pool: &str| {
        let mut spec = WorkerSpec::new(url);
        spec.worker_type = worker_type;
        spec.runtime_type = runtime_type;
        spec.provider = provider;
        spec.labels
            .insert(INFERENCE_POOL_LABEL.to_owned(), pool.to_owned());
        spec.labels.insert(
            DISCOVERY_PROVIDER_LABEL.to_owned(),
            INFERENCE_POOL_DISCOVERY_PROVIDER.to_owned(),
        );
        BasicWorkerBuilder::from_spec(spec)
            .health_config(no_health_check())
            .build()
    };

    let pool_a_reg_seen: Seen = Arc::default();
    let pool_a_dec_seen: Seen = Arc::default();
    let pool_b_seen: Seen = Arc::default();
    let ext_seen: Seen = Arc::default();
    let get_rec = |seen: Seen, body: &'static str| {
        get(move |headers: HeaderMap| {
            let seen = Arc::clone(&seen);
            async move {
                seen.lock().push(recorded_credentials(&headers));
                (StatusCode::OK, body)
            }
        })
    };
    let app = AxumRouter::new()
        .route(
            "/a-reg/v1/responses/{id}/cancel",
            record_status(Arc::clone(&pool_a_reg_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/a-reg/get_server_info",
            get_rec(Arc::clone(&pool_a_reg_seen), "a-reg"),
        )
        .route(
            "/a-dec/v1/responses/{id}/cancel",
            record_status(Arc::clone(&pool_a_dec_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/b-reg/v1/responses/{id}/cancel",
            record_status(Arc::clone(&pool_b_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/b-reg/get_server_info",
            get_rec(Arc::clone(&pool_b_seen), "b-reg"),
        )
        .route(
            "/ext/v1/responses/{id}/cancel",
            record_status(Arc::clone(&ext_seen), StatusCode::NOT_FOUND),
        )
        .route(
            "/ext/get_server_info",
            get_rec(Arc::clone(&ext_seen), "ext"),
        );
    let (addr, server) = spawn_stub(app).await;

    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![
            pool_worker(
                format!("http://{addr}/ext"),
                WorkerType::Regular,
                RuntimeType::External,
                Some(ProviderType::OpenAI),
                "ml/pool-a",
            ),
            pool_worker(
                format!("http://{addr}/a-reg"),
                WorkerType::Regular,
                RuntimeType::Sglang,
                None,
                "ml/pool-a",
            ),
            pool_worker(
                format!("http://{addr}/a-dec"),
                WorkerType::Decode,
                RuntimeType::Sglang,
                None,
                "ml/pool-a",
            ),
            pool_worker(
                format!("http://{addr}/b-reg"),
                WorkerType::Regular,
                RuntimeType::Sglang,
                None,
                "ml/pool-b",
            ),
        ],
    );

    let scope_a = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "pool-a").expect("pool-a"),
        None,
    ));
    let meta_a =
        RouteRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::clone(&scope_a));
    let mut headers = HeaderMap::new();
    headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer pool-secret"),
    );

    let cancel = router
        .cancel_response(Some(&headers), &meta_a, "resp_1")
        .await;
    assert_eq!(cancel.status(), StatusCode::NOT_FOUND);
    assert_eq!(pool_a_reg_seen.lock().len(), 1);
    assert_eq!(pool_a_dec_seen.lock().len(), 1);
    assert!(pool_b_seen.lock().is_empty());
    assert!(ext_seen.lock().is_empty());

    let mut req = Request::builder()
        .uri("/get_server_info")
        .header(AUTHORIZATION, "Bearer pool-secret")
        .body(Body::empty())
        .expect("get request");
    req.extensions_mut().insert(scope_a);
    let info = router.get_server_info(req).await;
    server.abort();

    assert_eq!(info.status(), StatusCode::OK);
    let body = to_bytes(info.into_body(), usize::MAX)
        .await
        .expect("read body");
    assert_eq!(body.as_ref(), b"a-reg");
    assert_eq!(pool_a_reg_seen.lock().len(), 2);
    assert!(pool_b_seen.lock().is_empty());
    assert!(ext_seen.lock().is_empty());
}
