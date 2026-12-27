use axum::http::header::CONTENT_TYPE;

use super::*;
use crate::test_support::{answering, http_client, text_of, upstream, RefusedAddress, StubWorker};

const REALTIME_REFUSAL: &str = r#"{"error":{"message":"Rate limit reached for realtime-model in organization org-abc123 project proj_xyz789 on requests per min (RPM): Limit 3, Used 3, Requested 1.","type":"requests","param":null,"code":"rate_limit_exceeded"}}"#;

#[tokio::test]
async fn a_realtime_refusal_reaches_the_caller_without_the_operators_identifiers() {
    let response = proxy_response(
        upstream(429, Some("application/json"), REALTIME_REFUSAL),
        "realtime-model",
    )
    .await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    let text = text_of(response).await;
    assert!(!text.contains("org-abc123"), "{text}");
    assert!(!text.contains("proj_xyz789"), "{text}");
    assert!(
        text.contains("Rate limit reached for realtime-model"),
        "{text}"
    );
    assert!(text.contains(r#""code":"rate_limit_exceeded""#), "{text}");
}

#[tokio::test]
async fn a_realtime_success_passes_as_it_came() {
    const SESSION: &str =
        r#"{"id":"sess_1","object":"realtime.session","client_secret":{"value":"ek_test"}}"#;
    let response = proxy_response(
        upstream(200, Some("application/json"), SESSION),
        "realtime-model",
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    assert_eq!(text_of(response).await, SESSION);
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_realtime_send_goes_without_the_clients_url_in_its_line() {
    let refused = RefusedAddress::reserve();
    let worker = StubWorker::at(&format!("http://{}?key=s3cret", refused.addr()));
    let mut headers = HeaderMap::new();
    headers.insert("authorization", "Bearer k".parse().expect("a header value"));

    let response = forward_realtime_rest(
        RealtimeLabels {
            router: metrics_labels::ROUTER_OPENAI,
            backend: metrics_labels::BACKEND_EXTERNAL,
        },
        Ok(worker),
        Some(&headers),
        &serde_json::json!({}),
        "realtime-model",
        "/v1/realtime/sessions",
        "realtime_sessions",
    )
    .await;

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(logs_contain("Failed to forward realtime REST request"));
    assert!(!logs_contain("s3cret"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_realtime_body_cut_short_goes_without_the_clients_url_in_its_line() {
    let addr = answering(200, "short", true).await;
    let resp = http_client()
        .get(format!("http://{addr}/v1/realtime/sessions?key=s3cret"))
        .send()
        .await
        .expect("the answer's head");

    let response = proxy_response(resp, "realtime-model").await;

    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(logs_contain("Failed to read upstream response body"));
    assert!(logs_contain("realtime-model"));
    assert!(!logs_contain("s3cret"));
}

#[tokio::test]
async fn realtime_refused_selection_classifies_overload_shed_by_code_not_status() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);

    for status in [StatusCode::NOT_FOUND, StatusCode::NOT_IMPLEMENTED] {
        let refusal = crate::error::create_error(
            status,
            crate::error::WORKER_OVERLOAD_PROTECTION_SHED_ERROR_CODE,
            "All workers for model 'realtime-model' are overloaded",
        );
        let response = forward_realtime_rest(
            RealtimeLabels::HTTP,
            Err(refusal),
            None,
            &serde_json::json!({}),
            "realtime-model",
            "/v1/realtime/sessions",
            "realtime_sessions",
        )
        .await;
        assert_eq!(response.status(), status);
    }

    let page = recorder.handle().render();
    let shed = page.lines().find(|line| {
        line.starts_with("smg_router_request_errors_total{")
            && line.contains(r#"error_type="unavailable""#)
            && line.contains(r#"reason="overload_shed""#)
    });
    assert!(
        shed.is_some_and(|line| line.ends_with(" 2")),
        "expected unavailable/overload_shed count of 2, got:\n{page}"
    );
    assert!(
        !page.contains(r#"reason="model_not_found""#)
            && !page.contains(r#"reason="no_capable_worker""#),
        "overload shed misclassified by status:\n{page}"
    );
}
