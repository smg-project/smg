use std::net::SocketAddr;

use axum::{
    http::header::AUTHORIZATION,
    routing::{post, MethodRouter},
    Router as AxumRouter,
};
use openai_protocol::worker::{ProviderType, WorkerSpec};
use parking_lot::Mutex;
use smg_worker::test_support::no_health_check;
use tokio::{net::TcpListener, task::JoinHandle};

use super::{tests::streaming_router, *};
use crate::{
    config::types::PolicyConfig, routers::grpc::backend_client::BasicWorkerBuilder,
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
