use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::responses::ResponsesRequest;
use serde_json::json;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, ResponseId,
};
use smg_mcp::{BuiltinToolType, McpConfig, McpOrchestrator};

use super::{super::streaming::handle_streaming_response, handle_non_streaming_response};
use crate::{
    openai::{
        context::{
            ComponentRefs, PayloadState, RequestContext, ResponsesComponents, WorkerSelection,
        },
        mcp::test_support::internal_orchestrator,
        provider::OpenAIProvider,
    },
    tenant::{RouteRequestMeta, TenantKey},
    test_support::{
        answering, credential_cases, keeping_credentials, text_of, RefusedAddress, StubWorker,
        CREDENTIALED_WORKER_URL, MASKED_WORKER_URL,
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

#[tokio::test]
async fn each_responses_path_sends_the_credential_as_the_workers_provider_reads_it() {
    let hosted_search = Some((BuiltinToolType::WebSearchPreview, "search"));
    let components = Arc::new(ResponsesComponents {
        mcp_orchestrator: Arc::new(internal_orchestrator(hosted_search).await),
        mcp_format_registry: Default::default(),
        response_storage: Arc::new(MemoryResponseStorage::new()),
        conversation_storage: Arc::new(MemoryConversationStorage::new()),
        conversation_item_storage: Arc::new(MemoryConversationItemStorage::new()),
    });

    let mut wrong = Vec::new();
    for (tools, stream) in [
        (json!([]), false),
        (json!([]), true),
        (json!([{"type": "web_search_preview"}]), false),
        (json!([{"type": "web_search_preview"}]), true),
    ] {
        for case in credential_cases() {
            let (addr, seen) = keeping_credentials("{}").await;
            let worker_url = format!("http://{addr}{}", case.path);
            let request: ResponsesRequest = serde_json::from_value(
                json!({"model": "m", "input": "hi", "stream": stream, "store": false, "tools": tools}),
            )
            .expect("a request");
            let mut ctx = RequestContext::for_responses(
                Arc::new(request),
                Some(case.headers()),
                Some("m".to_string()),
                ComponentRefs::Responses(Arc::clone(&components)),
            );
            ctx.state.worker = Some(WorkerSelection {
                worker: StubWorker::for_case(&worker_url, &case),
                provider: Arc::new(OpenAIProvider),
            });
            ctx.state.payload = Some(PayloadState {
                json: json!({}),
                url: format!("{worker_url}/v1/responses"),
            });

            let response = if stream {
                handle_streaming_response(ctx).await
            } else {
                handle_non_streaming_response(ctx).await
            };
            text_of(response).await;

            let sent = seen.lock().expect("the credentials").clone();
            if sent != [case.expected] {
                wrong.push(format!(
                    "stream {stream}, tools {tools}, worker {:?}, card {:?}: {sent:?}, not {}",
                    case.worker, case.card, case.expected
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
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
