use axum::http::StatusCode;
use metrics_exporter_prometheus::PrometheusBuilder;

use super::{probe::counted_failure, *};
use crate::test_support::{
    a_line_holds, answering, only_debug_quotes, text_of, upstream, RefusedAddress, StubWorker,
    CREDENTIALED_WORKER_URL, MASKED_WORKER_URL,
};

const UPSTREAM_REFUSAL: &str = r#"{"error":{"message":"Rate limit reached for model in organization org-abc123 project proj_xyz789","type":"rate_limit","code":"rate_limit_exceeded"}}"#;

const UPSTREAM_ANSWER: &str = r#"{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"web_fetch_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"web_fetch_result","url":"https://example.com","content":{"type":"document","source":{"type":"text","media_type":"text/plain","data":"page"}}}},{"type":"text","text":"done"}],"stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"diagnostics":{"cache_miss_reason":null},"usage":{"input_tokens":7,"output_tokens":3,"speed":"fast","server_tool_use":{"web_search_requests":0,"web_fetch_requests":1}},"container":null}"#;

fn tokens_line(
    handle: &metrics_exporter_prometheus::PrometheusHandle,
    model: &str,
    token_type: &str,
) -> Option<String> {
    let model = format!("model=\"{model}\"");
    let token_type = format!("token_type=\"{token_type}\"");
    handle
        .render()
        .lines()
        .find(|line| {
            line.starts_with("smg_router_tokens_total{")
                && line.contains(&model)
                && line.contains(&token_type)
        })
        .map(str::to_string)
}

#[tokio::test]
async fn a_plain_answer_leaves_as_the_provider_wrote_it() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let answer = upstream(200, Some("application/json"), UPSTREAM_ANSWER);

    let response = relay_response(answer, "relayed", Instant::now()).await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(CONTENT_TYPE)
            .expect("a content type"),
        "application/json"
    );
    assert_eq!(text_of(response).await, UPSTREAM_ANSWER);
    let input = tokens_line(&handle, "relayed", "input").expect("input tokens counted");
    let output = tokens_line(&handle, "relayed", "output").expect("output tokens counted");
    assert!(input.ends_with(" 7"), "{input}");
    assert!(output.ends_with(" 3"), "{output}");
}

#[tokio::test]
async fn a_plain_answer_that_is_no_json_object_is_still_a_parse_error() {
    for body in ["not json", "[1, 2]"] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _guard = metrics::set_default_local_recorder(&recorder);
        let answer = upstream(200, Some("application/json"), body);

        let response = relay_response(answer, "broken", Instant::now()).await;

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY, "{body}");
        assert!(text_of(response).await.contains("parse_error"), "{body}");
        let (error_type, _, count, _) = counted_failure(&handle, "broken");
        assert_eq!((error_type.as_str(), count), ("parse_error", 1), "{body}");
    }
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_answer_that_does_not_parse_is_logged_without_its_text() {
    let answer = upstream(200, Some("application/json"), r#""my private answer""#);

    relay_response(answer, "m", Instant::now()).await;

    logs_assert(a_line_holds(
        "ERROR",
        &["Failed to parse response", "body_bytes=19"],
    ));
    logs_assert(only_debug_quotes("my private answer"));
}

#[tokio::test]
async fn a_plain_answer_without_a_content_type_is_relayed_as_json() {
    let response = relay_response(upstream(200, None, UPSTREAM_ANSWER), "m", Instant::now()).await;
    assert_eq!(
        response
            .headers()
            .get(CONTENT_TYPE)
            .expect("a content type"),
        "application/json"
    );
}

#[tokio::test]
async fn an_upstream_errors_body_loses_the_operators_identifiers() {
    let refusal = upstream(429, None, UPSTREAM_REFUSAL);
    let response = handle_error_response(refusal, "m", Instant::now()).await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let text = text_of(response).await;
    assert!(!text.contains("org-abc123"), "{text}");
    assert!(!text.contains("proj_xyz789"), "{text}");
    assert!(text.contains("Rate limit reached for model"), "{text}");
}

#[expect(
    clippy::disallowed_methods,
    reason = "a test binary's client factory; the process TLS crypto provider is installed first"
)]
fn client_with_timeout(timeout: Duration) -> reqwest::Client {
    use rustls::crypto::ring::default_provider;
    let _ = default_provider().install_default();
    reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .expect("a client")
}

fn request() -> CreateMessageRequest {
    serde_json::from_value(serde_json::json!({
        "model": "m",
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "q"}],
    }))
    .expect("a request")
}

#[tracing_test::traced_test]
#[tokio::test]
async fn the_transports_lines_name_the_worker_masked() {
    let worker = StubWorker::at(CREDENTIALED_WORKER_URL);
    let (url, headers) = build_request(worker.as_ref(), None);
    assert_eq!(url, format!("{CREDENTIALED_WORKER_URL}/v1/messages"));

    let client = worker.http_client();
    let answer = send_request(
        &client,
        &url,
        &headers,
        &request(),
        Duration::from_secs(5),
        "m",
        Instant::now(),
    )
    .await;

    let response = answer.expect_err("a failed send");
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(!logs_contain("secret"));
    assert!(!logs_contain("user:"));
    assert!(logs_contain("Request built"));
    assert!(logs_contain("Request to worker failed"));
    assert!(logs_contain(&format!("{MASKED_WORKER_URL}/v1/messages")));
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "the test's stalled upstream, aborted before the test ends"
)]
async fn a_plain_answer_whose_body_stalls_is_a_deadline() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let url = format!(
        "http://{}/v1/messages",
        listener.local_addr().expect("an address")
    );
    let stalled = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.expect("a connection");
        let mut request = vec![0_u8; 4096];
        let _ = socket.read(&mut request).await;
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n{\"id\":",
            )
            .await
            .expect("the headers");
        tokio::time::sleep(Duration::from_secs(5)).await;
        drop(socket);
    });
    let budget = Duration::from_millis(200);
    let start = Instant::now();

    let response = send_request(
        &client_with_timeout(budget),
        &url,
        &HeaderMap::new(),
        &request(),
        budget,
        "stalled-upstream",
        start,
    )
    .await
    .expect("the headers arrive");
    let relayed = relay_response(response, "stalled-upstream", start).await;

    assert_eq!(relayed.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        counted_failure(&handle, "stalled-upstream"),
        ("timeout".to_string(), "deadline".to_string(), 1, 1)
    );
    stalled.abort();
}

#[tokio::test]
async fn a_send_that_times_out_is_counted_as_a_deadline_against_the_model() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let url = format!(
        "http://{}/v1/messages",
        silent.local_addr().expect("an address")
    );
    let budget = Duration::from_millis(50);

    let answer = send_request(
        &client_with_timeout(budget),
        &url,
        &HeaderMap::new(),
        &request(),
        budget,
        "silent-upstream",
        Instant::now(),
    )
    .await;

    let response = answer.expect_err("a failed send");
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(
        counted_failure(&handle, "silent-upstream"),
        ("timeout".to_string(), "deadline".to_string(), 1, 1)
    );
}

#[tokio::test]
async fn a_refused_connection_is_counted_as_a_transport_disconnect_against_the_model() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}/v1/messages", refused.addr());

    let answer = send_request(
        &client_with_timeout(Duration::from_secs(5)),
        &url,
        &HeaderMap::new(),
        &request(),
        Duration::from_secs(5),
        "closed-port",
        Instant::now(),
    )
    .await;

    let response = answer.expect_err("a failed send");
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        counted_failure(&handle, "closed-port"),
        (
            "backend_error".to_string(),
            "transport_disconnect".to_string(),
            1,
            1
        )
    );
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_send_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}/v1/messages?key=s3cret", refused.addr());

    let answer = send_request(
        &client_with_timeout(Duration::from_secs(5)),
        &url,
        &HeaderMap::new(),
        &request(),
        Duration::from_secs(5),
        "closed-port",
        Instant::now(),
    )
    .await;

    let body = text_of(answer.expect_err("a failed send")).await;
    assert!(!body.contains("s3cret"), "{body}");
    assert!(!body.contains(&refused.addr().to_string()), "{body}");
    assert!(logs_contain("Request to worker failed"));
    assert!(!logs_contain("s3cret"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_answer_that_is_no_json_goes_without_the_clients_url_in_its_line() {
    let addr = answering(200, "not json", false).await;
    let response = client_with_timeout(Duration::from_secs(5))
        .get(format!("http://{addr}/v1/messages?key=s3cret"))
        .send()
        .await
        .expect("the answer's head");

    let Err(answer) = parse_response(response, "m", Instant::now()).await else {
        panic!("an answer that is no JSON");
    };

    assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
    assert!(logs_contain("Failed to parse response"));
    assert!(!logs_contain("s3cret"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_body_cut_short_goes_without_the_clients_url() {
    let addr = answering(200, "short", true).await;
    let response = client_with_timeout(Duration::from_secs(5))
        .get(format!("http://{addr}/v1/messages?key=s3cret"))
        .send()
        .await
        .expect("the answer's head");

    let answer = relay_response(response, "m", Instant::now()).await;

    assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
    let body = text_of(answer).await;
    assert!(!body.contains("s3cret"), "{body}");
    assert!(logs_contain("Reading the response body failed"));
    assert!(!logs_contain("s3cret"));
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

#[test]
fn the_configured_key_goes_out_when_the_caller_sent_none() {
    let configured = "provider-key".to_string();

    let none = propagated_headers(None, Some(&configured));
    assert_eq!(header(&none, "x-api-key"), Some("provider-key"));
    assert_eq!(header(&none, "anthropic-version"), Some("2023-06-01"));

    let mut callers = HeaderMap::new();
    callers.insert("x-api-key", HeaderValue::from_static("callers-key"));
    callers.insert("anthropic-version", HeaderValue::from_static("2024-01-01"));
    callers.insert("x-request-id", HeaderValue::from_static("r-1"));
    let own = propagated_headers(Some(&callers), Some(&configured));
    assert_eq!(header(&own, "x-api-key"), Some("callers-key"));
    assert_eq!(header(&own, "anthropic-version"), Some("2024-01-01"));
    assert!(own.get("x-request-id").is_none());

    let mut bearer = HeaderMap::new();
    bearer.insert(
        "authorization",
        HeaderValue::from_static("Bearer callers-key"),
    );
    let with_bearer = propagated_headers(Some(&bearer), Some(&configured));
    assert_eq!(
        header(&with_bearer, "authorization"),
        Some("Bearer callers-key")
    );
    assert!(with_bearer.get("x-api-key").is_none());

    assert!(propagated_headers(None, None).is_empty());
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_upstream_errors_line_names_its_type_and_not_its_text() {
    let refusal = upstream(
        400,
        None,
        r#"{"type":"error","error":{"type":"invalid_request_error","message":"invalid message: my private prompt"}}"#,
    );

    let response = handle_error_response(refusal, "m", Instant::now()).await;

    assert!(text_of(response).await.contains("my private prompt"));
    logs_assert(a_line_holds(
        "WARN",
        &["Upstream error", "invalid_request_error"],
    ));
    logs_assert(only_debug_quotes("my private prompt"));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn an_error_body_with_nothing_to_show_is_logged_with_the_providers_request_id() {
    let cut = futures::stream::iter([Err::<Vec<u8>, _>(std::io::Error::other("cut"))]);
    for (body, line) in [
        ("".into(), "body_bytes=0"),
        (
            "x".repeat(MAX_ERROR_RESPONSE_SIZE + 1).into(),
            "Error response body too large",
        ),
        (
            reqwest::Body::wrap_stream(cut),
            "Failed to read error response body",
        ),
    ] {
        let mut refusal = upstream(502, None, body);
        refusal
            .headers_mut()
            .insert("request-id", HeaderValue::from_static("req_upstream"));

        let response = handle_error_response(refusal, "m", Instant::now()).await;

        assert!(text_of(response).await.contains("Backend returned error"));
        logs_assert(a_line_holds("WARN", &[line, "502", "req_upstream"]));
    }
}

fn header_values<'a>(headers: &'a HeaderMap, name: &str) -> Vec<&'a str> {
    headers
        .get_all(name)
        .iter()
        .map(|value| value.to_str().expect("ascii header value"))
        .collect()
}

#[test]
fn repeated_anthropic_beta_headers_all_propagate_while_single_value_headers_keep_last() {
    let mut input = HeaderMap::new();
    input.append(
        "anthropic-beta",
        HeaderValue::from_static("prompt-caching-2024-07-31"),
    );
    input.append(
        "anthropic-beta",
        HeaderValue::from_static("extended-thinking-2025-01-24"),
    );
    input.append(
        "anthropic-beta",
        HeaderValue::from_static("interleaved-thinking-2025-05-14"),
    );
    input.append("anthropic-version", HeaderValue::from_static("2023-06-01"));
    input.append("anthropic-version", HeaderValue::from_static("2024-01-01"));
    input.append("x-api-key", HeaderValue::from_static("first-key"));
    input.append("x-api-key", HeaderValue::from_static("second-key"));
    input.append("authorization", HeaderValue::from_static("Bearer first"));
    input.append("authorization", HeaderValue::from_static("Bearer second"));
    input.insert("x-request-id", HeaderValue::from_static("r-1"));

    let propagated = propagated_headers(Some(&input), None);
    assert_eq!(
        header_values(&propagated, "anthropic-beta"),
        [
            "prompt-caching-2024-07-31",
            "extended-thinking-2025-01-24",
            "interleaved-thinking-2025-05-14",
        ]
    );
    assert_eq!(
        header_values(&propagated, "anthropic-version"),
        ["2024-01-01"]
    );
    assert_eq!(header_values(&propagated, "x-api-key"), ["second-key"]);
    assert_eq!(
        header_values(&propagated, "authorization"),
        ["Bearer second"]
    );
    assert!(propagated.get("x-request-id").is_none());

    let mut beta_only = HeaderMap::new();
    beta_only.append(
        "anthropic-beta",
        HeaderValue::from_static("prompt-caching-2024-07-31"),
    );
    beta_only.append(
        "anthropic-beta",
        HeaderValue::from_static("extended-thinking-2025-01-24"),
    );
    let configured = "provider-key".to_string();
    let with_fallback = propagated_headers(Some(&beta_only), Some(&configured));
    assert_eq!(
        header_values(&with_fallback, "anthropic-beta"),
        ["prompt-caching-2024-07-31", "extended-thinking-2025-01-24"]
    );
    assert_eq!(header(&with_fallback, "x-api-key"), Some("provider-key"));
    assert_eq!(
        header(&with_fallback, "anthropic-version"),
        Some("2023-06-01")
    );
}

#[tokio::test]
#[expect(
    clippy::disallowed_methods,
    reason = "test upstream server capturing outbound headers, aborted before the test ends"
)]
async fn send_request_delivers_all_appended_anthropic_beta_headers_upstream() {
    use std::sync::{Arc, Mutex};

    use axum::{routing::post, Router};
    use tokio::sync::oneshot;

    let (tx, rx) = oneshot::channel::<HeaderMap>();
    let tx = Arc::new(Mutex::new(Some(tx)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let addr = listener.local_addr().expect("an address");
    let server = tokio::spawn(async move {
        let app = Router::new().route(
            "/v1/messages",
            post(move |headers: HeaderMap| {
                let tx = Arc::clone(&tx);
                async move {
                    if let Some(sender) = tx.lock().expect("lock").take() {
                        let _ = sender.send(headers);
                    }
                    (StatusCode::OK, UPSTREAM_ANSWER)
                }
            }),
        );
        axum::serve(listener, app).await.expect("test server");
    });

    let mut input = HeaderMap::new();
    input.append(
        "anthropic-beta",
        HeaderValue::from_static("prompt-caching-2024-07-31"),
    );
    input.append(
        "anthropic-beta",
        HeaderValue::from_static("extended-thinking-2025-01-24"),
    );
    input.append("anthropic-version", HeaderValue::from_static("2023-06-01"));
    input.append("anthropic-version", HeaderValue::from_static("2024-01-01"));

    let worker = StubWorker::at(&format!("http://{addr}"));
    let (url, headers) = build_request(worker.as_ref(), Some(&input));
    let response = send_request(
        &client_with_timeout(Duration::from_secs(5)),
        &url,
        &headers,
        &request(),
        Duration::from_secs(5),
        "m",
        Instant::now(),
    )
    .await
    .expect("upstream accepts request");
    assert_eq!(response.status(), StatusCode::OK);

    let received = rx.await.expect("captured headers");
    assert_eq!(
        header_values(&received, "anthropic-beta"),
        ["prompt-caching-2024-07-31", "extended-thinking-2025-01-24"]
    );
    assert_eq!(
        header_values(&received, "anthropic-version"),
        ["2024-01-01"]
    );
    server.abort();
}
