use std::{sync::Arc, time::Duration};

use axum::http::{header::CONTENT_TYPE, StatusCode};
use openai_protocol::interactions::InteractionsRequest;
use serde_json::{json, Value};

use super::non_stream_request_execution;
use crate::{
    gemini::context::{RequestContext, SharedComponents},
    tenant::{TenantKey, TenantRequestMeta},
    test_support::{
        answering, text_of, RefusedAddress, StubWorker, StubWorkers, CREDENTIALED_WORKER_URL,
        MASKED_WORKER_URL,
    },
    upstream_body::{ERROR_BODY_TOO_LARGE, MAX_ERROR_RESPONSE_SIZE},
};

fn context_for(worker_url: &str) -> RequestContext {
    let components = SharedComponents {
        workers: Arc::new(StubWorkers::default()),
        request_timeout: Duration::from_secs(5),
    };
    let request: InteractionsRequest =
        serde_json::from_value(json!({"model": "m", "input": "hi"})).expect("a request");
    let mut ctx = RequestContext::new(
        Arc::new(request),
        None,
        None,
        TenantRequestMeta::new(TenantKey::new("t")),
        Arc::new(components),
    );
    ctx.processing.worker = Some(StubWorker::at(worker_url));
    ctx.processing.upstream_url = Some(format!("{worker_url}/v1beta/interactions"));
    ctx.processing.payload = Some(json!({}));
    ctx
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_send_names_the_worker_masked_in_its_line() {
    let mut ctx = context_for(CREDENTIALED_WORKER_URL);

    let Err(response) = non_stream_request_execution(&mut ctx).await else {
        panic!("a failed send");
    };

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(!logs_contain("secret"));
    assert!(!logs_contain("user:"));
    assert!(logs_contain("Request to worker failed"));
    assert!(logs_contain(&format!(
        "{MASKED_WORKER_URL}/v1beta/interactions"
    )));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_send_goes_without_the_clients_url_in_its_line() {
    let refused = RefusedAddress::reserve();
    let mut ctx = context_for(&format!("http://{}?key=s3cret", refused.addr()));

    let Err(response) = non_stream_request_execution(&mut ctx).await else {
        panic!("a failed send");
    };

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(logs_contain("Request to worker failed"));
    assert!(!logs_contain("s3cret"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_invalid_json_answer_goes_without_the_clients_url_in_its_line() {
    let addr = answering(200, "not json", false).await;
    let mut ctx = context_for(&format!("http://{addr}?key=s3cret"));

    let Err(response) = non_stream_request_execution(&mut ctx).await else {
        panic!("an answer that is no JSON");
    };

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(logs_contain("Upstream returned invalid JSON"));
    assert!(!logs_contain("s3cret"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_unread_refusal_goes_without_the_clients_url_in_its_line() {
    let addr = answering(500, "short", true).await;
    let mut ctx = context_for(&format!("http://{addr}?key=s3cret"));

    let Err(response) = non_stream_request_execution(&mut ctx).await else {
        panic!("a refusal");
    };

    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(logs_contain("Failed to read upstream error body"));
    assert!(logs_contain(&format!("url=http://{addr}")));
    assert!(!logs_contain("s3cret"));
}

#[tokio::test]
async fn an_upstream_error_body_is_passed_on_within_the_bound_only() {
    let at_the_bound: &'static str = "x".repeat(MAX_ERROR_RESPONSE_SIZE).leak();
    let addr = answering(429, at_the_bound, false).await;
    let mut ctx = context_for(&format!("http://{addr}"));

    let Err(response) = non_stream_request_execution(&mut ctx).await else {
        panic!("a refusal");
    };

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok()),
        Some("application/json"),
        "under the bound: the upstream's content type"
    );
    let passed_on = text_of(response).await;
    assert!(
        passed_on == at_the_bound,
        "under the bound: {} bytes came back for the {} the upstream sent",
        passed_on.len(),
        at_the_bound.len()
    );

    let past_the_bound: &'static str = "x".repeat(MAX_ERROR_RESPONSE_SIZE + 1).leak();
    let addr = answering(429, past_the_bound, false).await;
    let mut ctx = context_for(&format!("http://{addr}"));

    let Err(response) = non_stream_request_execution(&mut ctx).await else {
        panic!("a refusal");
    };

    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let answer = text_of(response).await;
    assert!(
        answer.len() < 1024,
        "past the bound: {} bytes of the upstream's error body were passed on",
        answer.len()
    );
    let answer: Value = serde_json::from_str(&answer).expect("the gateway's envelope");
    assert_eq!(answer["error"]["code"], "upstream_error");
    assert_eq!(answer["error"]["message"], ERROR_BODY_TOO_LARGE);
}
