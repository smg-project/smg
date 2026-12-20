use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::{responses::ResponsesRequest, worker::ProviderType};
use serde_json::json;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, ResponseId,
};
use smg_mcp::{McpConfig, McpOrchestrator};

use super::{super::streaming::handle_streaming_response, handle_non_streaming_response};
use crate::{
    openai::{
        context::{
            ComponentRefs, PayloadState, RequestContext, ResponsesComponents, WorkerSelection,
        },
        provider::OpenAIProvider,
    },
    tenant::{RouteRequestMeta, TenantKey},
    test_support::{
        answering, http_client, http_client_resolving, recording_upstream, text_of, RefusedAddress,
        StubWorker, CREDENTIALED_WORKER_URL, MASKED_WORKER_URL,
    },
};

fn context_for(worker_url: &str) -> RequestContext {
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi"})).expect("a request");
    let mut ctx = RequestContext::for_responses(
        Arc::new(request),
        None,
        Some("m".to_string()),
        ComponentRefs::None,
    );
    ctx.state.worker = Some(WorkerSelection {
        worker: StubWorker::at(worker_url),
        provider: Arc::new(OpenAIProvider),
    });
    ctx.state.payload = Some(PayloadState {
        json: json!({}),
        url: format!("{worker_url}/v1/responses"),
    });
    ctx
}

async fn mcp_context_for(worker_url: &str) -> RequestContext {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "tools": [{"type": "mcp", "server_label": "conf"}]
    }))
    .expect("a request");
    let mut ctx = RequestContext::for_responses(
        Arc::new(request),
        None,
        Some("m".to_string()),
        ComponentRefs::Responses(storing_components().await),
    );
    ctx.state.worker = Some(WorkerSelection {
        worker: StubWorker::at(worker_url),
        provider: Arc::new(OpenAIProvider),
    });
    ctx.state.payload = Some(PayloadState {
        json: json!({}),
        url: format!("{worker_url}/v1/responses"),
    });
    ctx
}

async fn storing_components() -> Arc<ResponsesComponents> {
    Arc::new(ResponsesComponents {
        mcp_orchestrator: Arc::new(
            McpOrchestrator::new(McpConfig::default())
                .await
                .expect("an orchestrator without servers"),
        ),
        mcp_format_registry: Default::default(),
        response_storage: Arc::new(MemoryResponseStorage::new()),
        conversation_storage: Arc::new(MemoryConversationStorage::new()),
        conversation_item_storage: Arc::new(MemoryConversationItemStorage::new()),
    })
}

fn storing_context_for(
    worker_url: &str,
    components: &Arc<ResponsesComponents>,
    tenant: &str,
) -> RequestContext {
    let request: ResponsesRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi"})).expect("a request");
    let mut ctx = RequestContext::for_responses(
        Arc::new(request),
        None,
        Some("m".to_string()),
        ComponentRefs::Responses(Arc::clone(components)),
    );
    ctx.tenant_request_meta = Some(RouteRequestMeta::new(TenantKey::new(tenant)));
    ctx.state.worker = Some(WorkerSelection {
        worker: StubWorker::at(worker_url),
        provider: Arc::new(OpenAIProvider),
    });
    ctx.state.payload = Some(PayloadState {
        json: json!({}),
        url: format!("{worker_url}/v1/responses"),
    });
    ctx
}

#[tokio::test]
async fn an_answer_under_an_id_of_another_tenant_leaves_its_record() {
    let addr = answering(
        200,
        r#"{"id":"resp_one","object":"response","status":"completed","model":"m","output":[]}"#,
        false,
    )
    .await;
    let worker_url = format!("http://{addr}");
    let components = storing_components().await;

    let first =
        handle_non_streaming_response(storing_context_for(&worker_url, &components, "auth:a"))
            .await;
    assert_eq!(first.status(), StatusCode::OK);

    let second =
        handle_non_streaming_response(storing_context_for(&worker_url, &components, "auth:b"))
            .await;
    assert_eq!(second.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = text_of(second).await;
    assert!(body.contains("store_response_failed"), "{body}");

    let stored = components
        .response_storage
        .get_response(&ResponseId::from("resp_one"))
        .await
        .expect("a read")
        .expect("the first record");
    assert_eq!(stored.tenant.as_deref(), Some("auth:a"));
}

/// The worker nobody listens at is never reached; a forward there would fail with 502.
#[tokio::test]
async fn an_mcp_tool_that_binds_nothing_is_refused_on_both_routes_before_the_forward() {
    let response =
        handle_non_streaming_response(mcp_context_for(CREDENTIALED_WORKER_URL).await).await;
    assert_eq!(response.status(), StatusCode::FAILED_DEPENDENCY);

    let response = handle_streaming_response(mcp_context_for(CREDENTIALED_WORKER_URL).await).await;
    assert_eq!(response.status(), StatusCode::FAILED_DEPENDENCY);
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_forward_names_the_worker_masked_in_its_line() {
    let response = handle_non_streaming_response(context_for(CREDENTIALED_WORKER_URL)).await;

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(!logs_contain("secret"));
    assert!(!logs_contain("user:"));
    assert!(logs_contain("Failed to forward request to OpenAI"));
    assert!(logs_contain(&format!("{MASKED_WORKER_URL}/v1/responses")));
}

#[tokio::test]
async fn a_failed_forward_answers_without_the_workers_address() {
    let refused = RefusedAddress::reserve();
    let worker_url = format!("http://{}", refused.addr());

    let response = handle_non_streaming_response(context_for(&worker_url)).await;

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = text_of(response).await;
    assert!(!body.contains(&refused.addr().to_string()), "{body}");
}

#[tokio::test]
async fn an_answer_that_is_no_json_is_answered_without_the_workers_address() {
    let addr = answering(200, "not json", false).await;

    let response = handle_non_streaming_response(context_for(&format!("http://{addr}"))).await;

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let body = text_of(response).await;
    assert!(body.contains("Failed to parse upstream response"), "{body}");
    assert!(!body.contains(&addr.to_string()), "{body}");
}

#[tokio::test]
async fn non_streaming_response_uses_default_provider_override_and_falls_back_to_url() {
    const RESPONSE_JSON: &str =
        r#"{"id":"resp_1","object":"response","status":"completed","model":"m","output":[]}"#;
    let (addr, recorded, server) = recording_upstream("application/json", RESPONSE_JSON).await;
    let proxy_base = format!("http://{addr}");
    let vendor_base = format!("http://api.anthropic.com:{}", addr.port());

    let cases = [
        (
            proxy_base.as_str(),
            http_client(),
            Some(ProviderType::Anthropic),
            "proxy-key",
            Some("proxy-key"),
            Some("2023-06-01"),
            None,
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            Some(ProviderType::OpenAI),
            "openai-key",
            None,
            None,
            Some("Bearer openai-key"),
        ),
        (
            vendor_base.as_str(),
            http_client_resolving("api.anthropic.com", addr),
            None,
            "fallback-key",
            Some("fallback-key"),
            Some("2023-06-01"),
            None,
        ),
        (
            proxy_base.as_str(),
            http_client(),
            None,
            "generic-key",
            None,
            None,
            Some("Bearer generic-key"),
        ),
    ];

    for (base, client, provider, key, want_x_api_key, want_version, want_auth) in cases {
        let request: ResponsesRequest =
            serde_json::from_value(json!({"model": "m", "input": "hi"})).expect("a request");
        let mut ctx = RequestContext::for_responses(
            Arc::new(request),
            None,
            Some("m".to_string()),
            ComponentRefs::None,
        );
        ctx.state.worker = Some(WorkerSelection {
            worker: StubWorker::with_provider(base, client, Some(key), provider.clone()),
            provider: Arc::new(OpenAIProvider),
        });
        ctx.state.payload = Some(PayloadState {
            json: json!({}),
            url: format!("{base}/v1/responses"),
        });

        let response = handle_non_streaming_response(ctx).await;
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
            sent.get("authorization").and_then(|v| v.to_str().ok()),
            want_auth,
            "{base} {provider:?}"
        );
    }

    server.abort();
}
