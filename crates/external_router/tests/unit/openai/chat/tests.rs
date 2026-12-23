use async_trait::async_trait;
use axum::body::to_bytes;
use openai_protocol::worker::ProviderType;

use super::*;
use crate::{
    error::extract_error_code_from_response,
    retry::REQUEST_TIMEOUT_CODE,
    tenant::TenantKey,
    test_support::{
        answering, counting_alloc, http_client, http_client_resolving, recording_upstream, text_of,
        upstream, RefusedAddress, StubWorker,
    },
    worker::{ExternalWorker, WorkerStats},
};

async fn bytes_of(response: Response) -> Vec<u8> {
    to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("a body")
        .to_vec()
}

fn content_type_of(response: &Response) -> Option<String> {
    response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
}

#[test]
fn a_v41_medium_effort_reaches_the_upstream_as_the_vendors_high() {
    let request = |model: &str| {
        serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "medium",
            "thinking": {"effort": "medium"},
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        }))
        .unwrap()
    };
    let body = chat_for_upstream(request("deepseek-v4.1-flash"));
    assert_eq!(body.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(
        body.thinking
            .as_ref()
            .and_then(|thinking| thinking.effort.as_deref()),
        Some("high")
    );
    assert_eq!(
        body.chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("reasoning_effort")),
        Some(&serde_json::json!("medium"))
    );
    let body = chat_for_upstream(request("gpt-4o"));
    assert_eq!(body.reasoning_effort.as_deref(), Some("medium"));
}

#[tokio::test]
async fn a_buffered_body_keeps_the_upstreams_status_content_type_and_bytes() {
    let response = buffered_body(
        upstream(201, Some("application/json"), "{\"ok\":true}"),
        StatusCode::CREATED,
    )
    .await;
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(
        content_type_of(&response).as_deref(),
        Some("application/json")
    );
    assert_eq!(bytes_of(response).await, b"{\"ok\":true}");
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn stalled_upstream() -> String {
    use futures_util::StreamExt;
    let app = axum::Router::new().fallback(axum::routing::any(|| async {
        let head = futures_util::stream::iter([Ok::<_, std::io::Error>(
            bytes::Bytes::from_static(b"{\"partial\":"),
        )]);
        (
            [(CONTENT_TYPE, "application/json")],
            Body::from_stream(head.chain(futures_util::stream::pending())),
        )
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
fn client_with_timeout(timeout: std::time::Duration) -> reqwest::Client {
    use rustls::crypto::ring::default_provider;
    let _ = default_provider().install_default();
    reqwest::Client::builder().timeout(timeout).build().unwrap()
}

#[tokio::test]
async fn a_buffered_body_the_request_timeout_cuts_is_the_final_504() {
    let url = stalled_upstream().await;
    let client = client_with_timeout(std::time::Duration::from_millis(200));
    let answer = client.post(url).send().await.unwrap();

    let response = buffered_body(answer, StatusCode::OK).await;

    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        extract_error_code_from_response(&response),
        REQUEST_TIMEOUT_CODE
    );
    assert!(!is_retryable_response(&response));
}

/// The HTTP client's text of a failed body read ends with the request URL.
#[tokio::test]
async fn a_buffered_body_cut_short_is_answered_without_the_workers_address() {
    let addr = answering(200, "short", true).await;
    let answer = http_client()
        .post(format!("http://{addr}"))
        .send()
        .await
        .expect("the answer's head");

    let response = buffered_body(answer, StatusCode::OK).await;

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = text_of(response).await;
    assert!(!body.contains(&addr.to_string()), "{body}");
}

#[tokio::test]
async fn a_relayed_body_forwards_the_bytes_and_is_an_event_stream_on_a_success_without_a_type() {
    let response = relayed_body(upstream(200, None, "data: x\n\n"), StatusCode::OK);
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        content_type_of(&response).as_deref(),
        Some("text/event-stream")
    );
    assert_eq!(bytes_of(response).await, b"data: x\n\n");
}

#[derive(Debug)]
struct OneWorker(Arc<dyn ExternalWorker>);

#[async_trait]
impl WorkerSource for OneWorker {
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

fn chat_request(content_bytes: usize) -> ChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [{"role": "user", "content": "x".repeat(content_bytes)}],
    }))
    .expect("a chat request")
}

async fn bytes_allocated_by_the_route(
    deps: &ChatRouterContext<'_>,
    tenant: &TenantRequestMeta,
    content_bytes: usize,
) -> usize {
    let body = chat_request(content_bytes);
    let before = counting_alloc::bytes();
    let response = route_chat(deps, None, tenant, body, "m").await;
    let allocated = counting_alloc::bytes() - before;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "upstream_error",
        "the answer is the one attempt's refused connect"
    );
    allocated
}

/// Expected five bytes per byte of text: the exact serialization's text and value plus the
/// attempt's own serialization.
#[expect(
    clippy::print_stderr,
    reason = "the numbers a pin reads are printed for the Numbers table"
)]
#[tokio::test]
async fn the_serialized_request_is_not_copied_a_second_time_for_the_attempts() {
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}", refused.addr());
    let workers: Arc<dyn WorkerSource> = Arc::new(OneWorker(StubWorker::at(&url)));
    let provider_registry = ProviderRegistry::new();
    let retry_config = RetryConfig {
        max_retries: 0,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };
    let deps = ChatRouterContext {
        workers: &workers,
        provider_registry: &provider_registry,
        retry_config: &retry_config,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t"));
    // Whatever a first request builds once is not the pin's.
    bytes_allocated_by_the_route(&deps, &tenant, 1024).await;
    let (small, large) = (48 * 1024, 96 * 1024);
    let at_small = bytes_allocated_by_the_route(&deps, &tenant, small).await;
    let at_large = bytes_allocated_by_the_route(&deps, &tenant, large).await;
    let per_thousand = at_large.saturating_sub(at_small) * 1000 / (large - small);
    eprintln!(
        "bytes allocated by the chat route: {at_small} for {small} bytes of message text, {at_large} for {large}: {per_thousand} per thousand bytes of text"
    );
    assert!(
        (4000..5500).contains(&per_thousand),
        "bytes allocated per thousand bytes of message text: {per_thousand}"
    );
}

/// A chat request nothing answers: the caller's 503 says why without the
/// worker's address. The HTTP client's own error text ends with the
/// request URL.
#[tokio::test]
async fn a_failed_chat_send_answers_without_the_workers_address() {
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}", refused.addr());
    let workers: Arc<dyn WorkerSource> = Arc::new(OneWorker(StubWorker::at(&url)));
    let provider_registry = ProviderRegistry::new();
    let retry_config = RetryConfig {
        max_retries: 0,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };
    let deps = ChatRouterContext {
        workers: &workers,
        provider_registry: &provider_registry,
        retry_config: &retry_config,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t"));

    let response = route_chat(&deps, None, &tenant, chat_request(1), "m").await;

    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = text_of(response).await;
    assert!(body.contains("Failed to contact upstream"), "{body}");
    assert!(!body.contains(&refused.addr().to_string()), "{body}");
}

const HOSTED_BUDGET_REFUSAL: &str = r#"{"error":{"code":"1210","message":"The max_tokens parameter is illegal.：限制数值范围[1,131072]"}}"#;

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn hosted_zai() -> String {
    let app = axum::Router::new().fallback(axum::routing::post(
        |axum::Json(body): axum::Json<serde_json::Value>| async move {
            let refused = body["max_tokens"]
                .as_u64()
                .is_some_and(|budget| budget > 131_072);
            let (status, answer) = if refused {
                (StatusCode::BAD_REQUEST, HOSTED_BUDGET_REFUSAL)
            } else {
                (StatusCode::OK, r#"{"object":"chat.completion"}"#)
            };
            (status, [(CONTENT_TYPE, "application/json")], answer)
        },
    ));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn a_flash_budget_past_the_hosted_maximum_is_refused_by_the_hosted_api() {
    let url = hosted_zai().await;
    let workers: Arc<dyn WorkerSource> = Arc::new(OneWorker(StubWorker::at(&url)));
    let provider_registry = ProviderRegistry::new();
    let retry_config = RetryConfig {
        max_retries: 0,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };
    let deps = ChatRouterContext {
        workers: &workers,
        provider_registry: &provider_registry,
        retry_config: &retry_config,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t"));
    let flash = |budget: u32| {
        serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
            "model": "glm-5.3-flash",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": budget,
        }))
        .unwrap()
    };

    let served = route_chat(&deps, None, &tenant, flash(131_072), "glm-5.3-flash").await;
    assert_eq!(served.status(), StatusCode::OK);

    let refused = route_chat(&deps, None, &tenant, flash(262_144), "glm-5.3-flash").await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    assert_eq!(text_of(refused).await, HOSTED_BUDGET_REFUSAL);
}

#[tokio::test]
async fn chat_route_uses_default_provider_override_and_falls_back_to_url() {
    let (addr, recorded, server) =
        recording_upstream("application/json", r#"{"object":"chat.completion"}"#).await;
    let proxy_base = format!("http://{addr}");
    let vendor_base = format!("http://api.anthropic.com:{}", addr.port());
    let provider_registry = ProviderRegistry::new();
    let retry_config = RetryConfig {
        max_retries: 0,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t"));

    let mut caller_x_api_key = HeaderMap::new();
    caller_x_api_key.insert("x-api-key", HeaderValue::from_static("caller-key"));

    let mut conflicting_headers = HeaderMap::new();
    conflicting_headers.insert("x-api-key", HeaderValue::from_static("caller-x-key"));
    conflicting_headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer caller-bearer"),
    );

    let cases = [
        (
            proxy_base.as_str(),
            http_client(),
            Some(ProviderType::Anthropic),
            None,
            "proxy-key",
            Some("proxy-key"),
            Some("2023-06-01"),
            None,
            None,
        ),
        (
            proxy_base.as_str(),
            http_client(),
            Some(ProviderType::Anthropic),
            Some(&caller_x_api_key),
            "worker-key",
            Some("caller-key"),
            Some("2023-06-01"),
            None,
            None,
        ),
        (
            proxy_base.as_str(),
            http_client(),
            Some(ProviderType::Gemini),
            None,
            "gemini-key",
            None,
            None,
            Some("gemini-key"),
            None,
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            Some(ProviderType::OpenAI),
            Some(&conflicting_headers),
            "openai-key",
            None,
            None,
            None,
            Some("Bearer caller-bearer"),
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            Some(ProviderType::OpenAI),
            None,
            "openai-key",
            None,
            None,
            None,
            Some("Bearer openai-key"),
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            Some(ProviderType::Custom("oci".to_string())),
            None,
            "custom-key",
            None,
            None,
            None,
            Some("Bearer custom-key"),
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            None,
            Some(&caller_x_api_key),
            "worker-key",
            Some("caller-key"),
            Some("2023-06-01"),
            None,
            None,
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            None,
            None,
            "fallback-key",
            Some("fallback-key"),
            Some("2023-06-01"),
            None,
            None,
        ),
        (
            proxy_base.as_str(),
            http_client(),
            None,
            None,
            "generic-key",
            None,
            None,
            None,
            Some("Bearer generic-key"),
        ),
    ];

    for (
        base,
        client,
        provider,
        headers,
        key,
        want_x_api_key,
        want_version,
        want_goog_key,
        want_auth,
    ) in cases
    {
        let worker = StubWorker::with_provider(base, client, Some(key), provider.clone());
        let workers: Arc<dyn WorkerSource> = Arc::new(OneWorker(worker));
        let deps = ChatRouterContext {
            workers: &workers,
            provider_registry: &provider_registry,
            retry_config: &retry_config,
        };
        let response = route_chat(&deps, headers, &tenant, chat_request(1), "m").await;
        assert_eq!(response.status(), StatusCode::OK, "{base} {provider:?}");
        let sent = recorded
            .lock()
            .expect("recorder")
            .pop()
            .expect("recorded headers");
        assert_eq!(
            sent.get("x-api-key").and_then(|v| v.to_str().ok()),
            want_x_api_key,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("anthropic-version").and_then(|v| v.to_str().ok()),
            want_version,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
            want_goog_key,
            "{base} {provider:?}"
        );
        assert_eq!(
            sent.get("authorization").and_then(|v| v.to_str().ok()),
            want_auth,
            "{base} {provider:?}"
        );
    }

    server.abort();
}

#[tokio::test]
async fn chat_route_auth_follows_default_provider_not_model_card_provider() {
    let (addr, recorded, server) =
        recording_upstream("application/json", r#"{"object":"chat.completion"}"#).await;
    let base = format!("http://{addr}");
    let provider_registry = ProviderRegistry::new();
    let retry_config = RetryConfig {
        max_retries: 0,
        initial_backoff_ms: 0,
        max_backoff_ms: 0,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("t"));

    for (default_provider, model_provider, want_x_api_key, want_version, want_auth) in [
        (
            Some(ProviderType::Anthropic),
            Some(ProviderType::OpenAI),
            Some("proxy-key"),
            Some("2023-06-01"),
            None,
        ),
        (
            Some(ProviderType::OpenAI),
            Some(ProviderType::Anthropic),
            None,
            None,
            Some("Bearer proxy-key"),
        ),
        (
            None,
            Some(ProviderType::Anthropic),
            None,
            None,
            Some("Bearer proxy-key"),
        ),
    ] {
        let worker = StubWorker::with_providers(
            &base,
            http_client(),
            Some("proxy-key"),
            default_provider.clone(),
            model_provider.clone(),
        );
        let workers: Arc<dyn WorkerSource> = Arc::new(OneWorker(worker));
        let deps = ChatRouterContext {
            workers: &workers,
            provider_registry: &provider_registry,
            retry_config: &retry_config,
        };
        let response = route_chat(&deps, None, &tenant, chat_request(1), "m").await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "default={default_provider:?} model={model_provider:?}"
        );
        let sent = recorded
            .lock()
            .expect("recorder")
            .pop()
            .expect("recorded headers");
        assert_eq!(
            sent.get("x-api-key").and_then(|v| v.to_str().ok()),
            want_x_api_key,
            "default={default_provider:?} model={model_provider:?}"
        );
        assert_eq!(
            sent.get("anthropic-version").and_then(|v| v.to_str().ok()),
            want_version,
            "default={default_provider:?} model={model_provider:?}"
        );
        assert_eq!(
            sent.get("authorization").and_then(|v| v.to_str().ok()),
            want_auth,
            "default={default_provider:?} model={model_provider:?}"
        );
    }

    server.abort();
}
