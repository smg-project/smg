use super::*;
use crate::test_support::{a_line_holds, only_debug_quotes, text_of, upstream};

const UPSTREAM_REFUSAL: &str = r#"{"error":{"message":"Rate limit reached for model in organization org-abc123 project proj_xyz789","type":"rate_limit","code":"rate_limit_exceeded"}}"#;

#[tokio::test]
async fn an_upstream_errors_body_loses_the_operators_identifiers() {
    let response = answer_error(
        upstream(429, Some("application/json"), UPSTREAM_REFUSAL),
        "m",
    )
    .await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[CONTENT_TYPE], "application/json");
    let text = text_of(response).await;
    assert!(!text.contains("org-abc123"), "{text}");
    assert!(!text.contains("proj_xyz789"), "{text}");
    assert!(text.contains("Rate limit reached for model"), "{text}");
    assert!(text.contains(r#""code":"rate_limit_exceeded""#), "{text}");
}

/// As `upstream`, with a provider's request ID.
fn identified(status: u16, body: impl Into<reqwest::Body>) -> reqwest::Response {
    let mut response = upstream(status, Some("application/json"), body);
    response
        .headers_mut()
        .insert("x-request-id", HeaderValue::from_static("req_upstream"));
    response
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_upstream_error_body_past_the_bound_is_answered_without_it() {
    let body = format!(
        r#"{{"error":{{"message":"{}"}}}}"#,
        "x".repeat(MAX_ERROR_RESPONSE_SIZE)
    );
    let response = answer_error(identified(429, body), "m").await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let text = text_of(response).await;
    assert!(!text.contains("xxxx"), "{text}");
    assert!(text.contains("too large"), "{text}");
    logs_assert(a_line_holds("WARN", &["body too large", "req_upstream"]));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_upstream_error_body_that_cannot_be_read_keeps_the_upstreams_status() {
    let chunks = vec![
        Ok::<Vec<u8>, std::io::Error>(b"{\"error\":".to_vec()),
        Err(std::io::Error::other("connection reset")),
    ];
    let body = reqwest::Body::wrap_stream(futures::stream::iter(chunks));
    let response = answer_error(identified(403, body), "m").await;
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let text = text_of(response).await;
    assert!(
        text.contains("Failed to read upstream error response"),
        "{text}"
    );
    assert!(!text.contains("connection reset"), "{text}");
    logs_assert(a_line_holds("WARN", &["Failed to read", "req_upstream"]));
}

const QUOTING_REFUSAL: &str = r#"{"error":{"message":"invalid message: my private prompt","type":"invalid_request_error","code":"invalid_value"}}"#;

#[tracing_test::traced_test]
#[tokio::test]
async fn an_upstream_errors_line_names_its_type_and_code_and_not_its_text() {
    let response = answer_error(identified(400, QUOTING_REFUSAL), "m").await;

    assert!(text_of(response).await.contains("my private prompt"));
    logs_assert(a_line_holds(
        "WARN",
        &[
            "Upstream error",
            "invalid_request_error",
            "invalid_value",
            "req_upstream",
        ],
    ));
    logs_assert(only_debug_quotes("my private prompt"));
}
