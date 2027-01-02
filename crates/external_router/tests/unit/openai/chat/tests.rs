use async_trait::async_trait;
use axum::body::to_bytes;
use http_body_util::BodyExt as _;
use metrics_exporter_prometheus::PrometheusBuilder;

use super::*;
use crate::{
    error::extract_error_code_from_response,
    retry::REQUEST_TIMEOUT_CODE,
    sse::{SseDecoder, StreamFailureSignal},
    tenant::TenantKey,
    test_support::{
        answering, answering_with_type, counting_alloc, http_client, text_of, upstream,
        RefusedAddress, StubWorker,
    },
    worker::{ExternalWorker, WorkerStats},
};

fn test_model() -> Arc<str> {
    Arc::from("test-chat-model")
}

/// Decodes every SSE frame in `body` and verifies that every non-`[DONE]` payload is valid JSON,
/// returning the parsed JSON payloads and the count of `[DONE]` frames.
fn decode_sse_json_events(body: &str) -> (Vec<serde_json::Value>, usize) {
    let mut decoder = SseDecoder::with_max_size(body.len().max(1));
    decoder.push(body.as_bytes()).expect("valid SSE buffer");
    let mut events = Vec::new();
    let mut done_count = 0;
    while let Some(frame) = decoder.next_frame() {
        let frame = frame.expect("valid UTF-8 SSE frame");
        if frame.is_done() {
            done_count += 1;
            continue;
        }
        assert_eq!(
            done_count, 0,
            "no event may follow [DONE] in SSE body: {body:?}"
        );
        let value: serde_json::Value = frame
            .decode_data()
            .unwrap_or_else(|e| panic!("non-JSON SSE event {:?}: {e}\nbody: {body:?}", frame.data));
        events.push(value);
    }
    assert!(
        decoder.flush().is_none(),
        "no trailing unterminated frame left in SSE body: {body:?}"
    );
    (events, done_count)
}

fn cut_stream(content_type: Option<&'static str>, chunks: Vec<Bytes>) -> reqwest::Response {
    let items = chunks
        .into_iter()
        .map(Ok)
        .chain(std::iter::once(Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "cut",
        ))));
    upstream(
        200,
        content_type,
        reqwest::Body::wrap_stream(futures_util::stream::iter(items)),
    )
}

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
async fn stalled_upstream(content_type: &'static str, head_bytes: &'static [u8]) -> String {
    use futures_util::StreamExt;
    let app = axum::Router::new().fallback(axum::routing::any(move || async move {
        let head =
            futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(head_bytes))]);
        (
            [(CONTENT_TYPE, content_type)],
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

fn short_timeout_client() -> reqwest::Client {
    client_with_timeout(std::time::Duration::from_millis(200))
}

#[tokio::test]
async fn a_buffered_body_the_request_timeout_cuts_is_the_final_504() {
    let url = stalled_upstream("application/json", b"{\"partial\":").await;
    let client = short_timeout_client();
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
    let response = relayed_body(
        upstream(200, None, "data: x\n\n"),
        StatusCode::OK,
        test_model(),
    );
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        content_type_of(&response).as_deref(),
        Some("text/event-stream")
    );
    let signal = response
        .extensions()
        .get::<StreamFailureSignal>()
        .cloned()
        .expect("SSE response carries stream failure signal");
    assert_eq!(bytes_of(response).await, b"data: x\n\n");
    assert!(!signal.told(), "healthy stream does not mark failure");

    let trailing = relayed_body(
        upstream(200, Some("text/event-stream"), "data: tail"),
        StatusCode::OK,
        test_model(),
    );
    assert_eq!(
        bytes_of(trailing).await,
        b"data: tail",
        "clean EOF flushes trailing bytes verbatim"
    );
}

#[tokio::test]
async fn a_relayed_body_cut_mid_stream_ends_with_a_typed_error_event_and_done() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    for content_type in [
        Some("text/event-stream"),
        Some("text/event-stream; charset=utf-8"),
        None,
    ] {
        let addr = answering_with_type(200, content_type, "data: {\"id\":\"1\"}\n\n", true).await;
        let answer = http_client()
            .post(format!("http://{addr}"))
            .send()
            .await
            .expect("the answer's head");

        let response = relayed_body(answer, StatusCode::OK, test_model());
        assert_eq!(response.status(), StatusCode::OK);
        let signal = response
            .extensions()
            .get::<StreamFailureSignal>()
            .cloned()
            .expect("SSE response carries stream failure signal");
        let body = text_of(response).await;
        assert!(signal.told(), "SSE cut tells stream failure signal");

        let (events, done_count) = decode_sse_json_events(&body);
        assert_eq!(events.len(), 2, "expected payload and error event: {body}");
        assert_eq!(events[0], serde_json::json!({"id": "1"}));
        assert_eq!(events[1]["error"]["type"], "stream_error", "{body}");
        assert!(
            events[1]["error"]["message"]
                .as_str()
                .expect("error message")
                .starts_with("Stream error: "),
            "message names stream error: {body}"
        );
        assert!(
            events[1]["error"].get("code").is_none(),
            "non-timeout cut omits code: {body}"
        );
        assert!(
            !body.contains(&addr.to_string()),
            "upstream address must not leak: {body}"
        );
        assert!(
            !body.contains("for url"),
            "reqwest url suffix must not leak: {body}"
        );
        assert_eq!(done_count, 1, "stream terminates with one DONE: {body}");
    }

    let rendered = handle.render();
    assert!(
        rendered.lines().any(|line| {
            line.starts_with("smg_router_request_errors_total{")
                && line.contains("router_type=\"openai\"")
                && line.contains("backend_type=\"external\"")
                && line.contains("endpoint=\"chat\"")
                && line.contains("error_type=\"streaming_error\"")
                && line.contains("reason=\"transport_disconnect\"")
                && line.ends_with(" 3")
        }),
        "router error counter must record SSE stream disconnects:\n{rendered}"
    );
}

#[tokio::test]
async fn a_relayed_body_cut_mid_frame_discards_incomplete_json_before_the_error_event() {
    let addr = answering_with_type(
        200,
        Some("text/event-stream"),
        "data: {\"id\":\"1\"}\n\ndata: {\"partial\"",
        true,
    )
    .await;
    let answer = http_client()
        .post(format!("http://{addr}"))
        .send()
        .await
        .expect("the answer's head");

    let response = relayed_body(answer, StatusCode::OK, test_model());
    let body = text_of(response).await;
    assert!(
        !body.contains("partial"),
        "incomplete frame must be discarded: {body:?}"
    );
    let (events, done_count) = decode_sse_json_events(&body);
    assert_eq!(events.len(), 2, "complete payload then error: {body}");
    assert_eq!(events[0], serde_json::json!({"id": "1"}));
    assert_eq!(events[1]["error"]["type"], "stream_error", "{body}");
    assert!(
        !body.contains(&addr.to_string()),
        "upstream address must not leak: {body}"
    );
    assert_eq!(done_count, 1, "stream terminates with one DONE: {body}");

    let single_cr = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![Bytes::from_static(
                b"data: {\"id\":\"1\"}\n\ndata: {\"partial\"}\r",
            )],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    assert!(
        !single_cr.contains("partial"),
        "incomplete single-CR frame must be discarded: {single_cr:?}"
    );
    let (events, done_count) = decode_sse_json_events(&single_cr);
    assert_eq!(events.len(), 2, "complete event then stream_error");
    assert_eq!(events[0], serde_json::json!({"id": "1"}));
    assert_eq!(events[1]["error"]["type"], "stream_error");
    assert_eq!(done_count, 1);
}

#[tokio::test]
async fn a_relayed_body_cut_before_any_bytes_starts_directly_with_the_error_event() {
    let addr = answering_with_type(200, Some("text/event-stream"), "", true).await;
    let answer = http_client()
        .post(format!("http://{addr}"))
        .send()
        .await
        .expect("the answer's head");

    let response = relayed_body(answer, StatusCode::OK, test_model());
    let body = text_of(response).await;
    assert!(
        body.starts_with("data: "),
        "empty stream cut needs no leading blank line: {body:?}"
    );
    let (events, done_count) = decode_sse_json_events(&body);
    assert_eq!(events.len(), 1, "only error event emitted: {body}");
    assert_eq!(events[0]["error"]["type"], "stream_error", "{body}");
    assert!(
        !body.contains(&addr.to_string()),
        "upstream address must not leak: {body}"
    );
    assert_eq!(done_count, 1, "stream terminates with one DONE: {body}");
}

#[tokio::test]
async fn a_relayed_body_cut_by_the_request_timeout_carries_the_timeout_code() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let url = stalled_upstream("text/event-stream", b"data: {\"id\":\"1\"}\n\n").await;
    let host_port = url.strip_prefix("http://").expect("http scheme");
    let client = short_timeout_client();
    let answer = client
        .post(&url)
        .send()
        .await
        .expect("the answer's head before stall");

    let response = relayed_body(answer, StatusCode::OK, test_model());
    let signal = response
        .extensions()
        .get::<StreamFailureSignal>()
        .cloned()
        .expect("SSE response carries stream failure signal");
    let body = text_of(response).await;
    assert!(signal.told(), "timeout cut tells stream failure signal");

    let (events, done_count) = decode_sse_json_events(&body);
    assert_eq!(
        events.len(),
        2,
        "complete payload then timeout error: {body}"
    );
    assert_eq!(events[0], serde_json::json!({"id": "1"}));
    assert_eq!(events[1]["error"]["type"], "stream_error", "{body}");
    assert_eq!(
        events[1]["error"]["code"], REQUEST_TIMEOUT_CODE,
        "timeout cut carries REQUEST_TIMEOUT_CODE: {body}"
    );
    assert!(
        events[1]["error"]["message"]
            .as_str()
            .expect("error message")
            .starts_with("Stream error: "),
        "message names stream error: {body}"
    );
    assert!(
        !body.contains(host_port),
        "upstream address must not leak on timeout: {body}"
    );
    assert_eq!(done_count, 1, "stream terminates with one DONE: {body}");

    let rendered = handle.render();
    assert!(
        rendered.lines().any(|line| {
            line.starts_with("smg_router_request_errors_total{")
                && line.contains("error_type=\"timeout\"")
                && line.contains("reason=\"deadline\"")
                && line.ends_with(" 1")
        }),
        "router error counter must record timeout/deadline:\n{rendered}"
    );
}

#[tokio::test]
async fn a_relayed_body_aborts_non_sse_cuts_without_appending_sse_frames() {
    for content_type in ["application/json", "text/event-stream-custom"] {
        let addr = answering_with_type(200, Some(content_type), "{\"partial\":", true).await;
        let answer = http_client()
            .post(format!("http://{addr}"))
            .send()
            .await
            .expect("the answer's head");

        let response = relayed_body(answer, StatusCode::OK, test_model());
        assert_eq!(content_type_of(&response).as_deref(), Some(content_type));
        assert!(
            response.extensions().get::<StreamFailureSignal>().is_none(),
            "non-SSE response aborts via Err frame instead of StreamFailureSignal"
        );
        let err = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect_err("truncated non-SSE body must abort the HTTP transfer");
        let text = err.to_string();
        assert!(text.contains("Stream error:"), "{text}");
        assert!(
            !text.contains(&addr.to_string()),
            "upstream address must not leak: {text}"
        );
        assert!(
            !text.contains("for url"),
            "reqwest url suffix must not leak: {text}"
        );
    }
}

#[tokio::test]
async fn a_relayed_body_suppresses_synthetic_events_after_complete_done() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let cases: &[&[&[u8]]] = &[
        &[b"data: {\"id\":1}\n\ndata: [DONE]\n\n"],
        &[b"data: {\"id\":1}\r\n\r\ndata: [DO", b"NE]\r\n", b"\r\n"],
        &[b"data: {\"id\":1}\n\ndata: [DONE]\n\ndata: {\"trailing\""],
    ];
    for chunks in cases {
        let response = relayed_body(
            cut_stream(
                Some("text/event-stream"),
                chunks.iter().copied().map(Bytes::from_static).collect(),
            ),
            StatusCode::OK,
            test_model(),
        );
        let signal = response
            .extensions()
            .get::<StreamFailureSignal>()
            .cloned()
            .expect("SSE response carries stream failure signal");
        let body = text_of(response).await;
        assert!(
            !signal.told(),
            "post-[DONE] transport error does not mark failure: {body:?}"
        );
        let (events, done_count) = decode_sse_json_events(&body);
        assert_eq!(events, vec![serde_json::json!({"id": 1})], "{body:?}");
        assert_eq!(done_count, 1, "exactly one DONE without synthetic error");
    }

    let rendered = handle.render();
    assert!(
        !rendered.contains("smg_router_request_errors_total"),
        "post-[DONE] cuts must not increment router error metrics:\n{rendered}"
    );
}

#[tokio::test]
async fn a_relayed_body_recognizes_frame_boundaries_split_across_chunks() {
    let split_crlf = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![
                Bytes::from_static(b"data: {}\r\n"),
                Bytes::from_static(b"\r\n"),
                Bytes::from_static(b""),
            ],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    assert!(
        split_crlf.starts_with("data: {}\r\n\r\ndata: {\"error\":"),
        "CRLF blank line across chunks needs no extra separator: {split_crlf:?}"
    );
    let (events, done_count) = decode_sse_json_events(&split_crlf);
    assert_eq!(events.len(), 2);
    assert_eq!(done_count, 1);

    let split_lf = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![Bytes::from_static(b"data: {}\n"), Bytes::from_static(b"\n")],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    assert!(
        split_lf.starts_with("data: {}\n\ndata: {\"error\":"),
        "LF blank line across chunks needs no extra separator: {split_lf:?}"
    );
    let (events, done_count) = decode_sse_json_events(&split_lf);
    assert_eq!(events.len(), 2);
    assert_eq!(done_count, 1);

    let single_lf = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![Bytes::from_static(b"data: {}\n")],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    assert!(
        single_lf.starts_with("data: {\"error\":"),
        "unfinished single-LF frame is discarded before error: {single_lf:?}"
    );
    let (events, done_count) = decode_sse_json_events(&single_lf);
    assert_eq!(events.len(), 1);
    assert_eq!(done_count, 1);

    let single_crlf = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![Bytes::from_static(b"data: {}\r\n")],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    assert!(
        single_crlf.starts_with("data: {\"error\":"),
        "unfinished single-CRLF frame is discarded before error: {single_crlf:?}"
    );
    let (events, done_count) = decode_sse_json_events(&single_crlf);
    assert_eq!(events.len(), 1);
    assert_eq!(done_count, 1);

    let short_chunks = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![Bytes::from_static(b"\n"), Bytes::from_static(b"\n")],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    assert!(
        short_chunks.starts_with("\n\ndata: {\"error\":"),
        "chunks shorter than SentTail window track boundary without panicking: {short_chunks:?}"
    );
    let (events, done_count) = decode_sse_json_events(&short_chunks);
    assert_eq!(events.len(), 1);
    assert_eq!(done_count, 1);
}

#[tokio::test]
#[tracing_test::traced_test]
async fn a_relayed_body_logs_mid_stream_failures_without_the_upstream_address() {
    let sse_addr = answering_with_type(200, Some("text/event-stream"), "data: {}\n\n", true).await;
    let sse_answer = http_client()
        .post(format!("http://{sse_addr}"))
        .send()
        .await
        .expect("the answer's head");
    let _ = text_of(relayed_body(
        sse_answer,
        StatusCode::OK,
        Arc::from("logged-sse-model"),
    ))
    .await;

    let json_addr = answering_with_type(200, Some("application/json"), "{\"partial\":", true).await;
    let json_answer = http_client()
        .post(format!("http://{json_addr}"))
        .send()
        .await
        .expect("the answer's head");
    let _ = to_bytes(
        relayed_body(json_answer, StatusCode::OK, Arc::from("logged-json-model")).into_body(),
        usize::MAX,
    )
    .await
    .expect_err("truncated non-SSE body aborts");

    let sse_addr_text = sse_addr.to_string();
    let json_addr_text = json_addr.to_string();
    logs_assert(|lines| {
        for model in ["logged-sse-model", "logged-json-model"] {
            let warned = lines.iter().any(|line| {
                line.contains(" WARN ")
                    && line.contains(model)
                    && line.contains("Upstream chat stream failed mid-body")
                    && line.contains("error decoding response body: ")
            });
            if !warned {
                return Err(format!(
                    "missing chained WARN line for {model} mid-stream cut: {lines:?}"
                ));
            }
        }
        if let Some(leaked) = lines.iter().find(|line| {
            line.contains(&sse_addr_text)
                || line.contains(&json_addr_text)
                || ((line.contains("logged-sse-model") || line.contains("logged-json-model"))
                    && line.contains("for url"))
        }) {
            return Err(format!("upstream address leaked to log: {leaked}"));
        }
        Ok(())
    });
}

#[tokio::test]
async fn a_relayed_body_preserves_bare_cr_delimited_events_and_done() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    for raw in [
        b"data: {\"id\":\"1\"}\r\r".as_slice(),
        b"data: {\"id\":\"1\"}\n\r".as_slice(),
        b"data: {\"id\":\"1\"}\r\n\r".as_slice(),
        b"data: {\"id\":\"1\"}\r\rdata: {\"partial\"".as_slice(),
    ] {
        let response = relayed_body(
            cut_stream(Some("text/event-stream"), vec![Bytes::from_static(raw)]),
            StatusCode::OK,
            test_model(),
        );
        let body = text_of(response).await;
        assert!(
            !body.contains("partial"),
            "trailing partial event must be discarded: {body:?}"
        );
        let (events, done_count) = decode_sse_json_events(&body);
        assert_eq!(
            events.len(),
            2,
            "bare-CR event preserved before error: {body:?}"
        );
        assert_eq!(events[0], serde_json::json!({"id": "1"}));
        assert_eq!(events[1]["error"]["type"], "stream_error", "{body:?}");
        assert_eq!(done_count, 1);
    }

    let done_recorder = PrometheusBuilder::new().build_recorder();
    let done_handle = done_recorder.handle();
    let _done_guard = metrics::set_default_local_recorder(&done_recorder);

    for raw in [
        b"data: {\"id\":1}\r\rdata: [DONE]\r\r".as_slice(),
        b"data: {\"id\":1}\r\n\rdata: [DONE]\r\n\r".as_slice(),
    ] {
        let response = relayed_body(
            cut_stream(Some("text/event-stream"), vec![Bytes::from_static(raw)]),
            StatusCode::OK,
            test_model(),
        );
        let signal = response
            .extensions()
            .get::<StreamFailureSignal>()
            .cloned()
            .expect("SSE response carries stream failure signal");
        let body = text_of(response).await;
        assert!(
            !signal.told(),
            "bare-CR [DONE] suppresses failure signal: {body:?}"
        );
        let (events, done_count) = decode_sse_json_events(&body);
        assert_eq!(events, vec![serde_json::json!({"id": 1})], "{body:?}");
        assert_eq!(done_count, 1, "bare-CR [DONE] suppresses synthetic error");
    }
    assert!(
        !done_handle
            .render()
            .contains("smg_router_request_errors_total"),
        "bare-CR post-[DONE] cuts must not record router errors"
    );

    let split_chunks: &[&[&[u8]]] = &[
        &[
            b"data: {\"id\":\"1\"}\r\n\r",
            b"\ndata: {\"id\":\"2\"}\r\n\r\n",
        ],
        &[
            b"data: {\"id\":\"1\"}\r\n\r",
            b"\n",
            b"data: {\"id\":\"2\"}\r\n\r\n",
        ],
    ];
    for chunks in split_chunks {
        let body = reqwest::Body::wrap_stream(futures_util::stream::iter(
            chunks
                .iter()
                .copied()
                .map(|c| Ok::<_, std::io::Error>(Bytes::from_static(c))),
        ));
        let response = relayed_body(
            upstream(200, Some("text/event-stream"), body),
            StatusCode::OK,
            test_model(),
        );
        assert_eq!(
            bytes_of(response).await,
            b"data: {\"id\":\"1\"}\r\n\r\ndata: {\"id\":\"2\"}\r\n\r\n",
            "healthy split CRLF stream stays byte-identical"
        );
    }

    assert!(
        handle.render().contains("smg_router_request_errors_total"),
        "non-DONE bare-CR cuts still record router error metrics"
    );
}

#[tokio::test]
async fn a_relayed_body_appends_only_done_after_an_upstream_error_event() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let cases: &[(&[u8], usize)] = &[
        (
            b"data: {\"id\":\"1\"}\n\ndata: {\"error\":{\"message\":\"overloaded\",\"type\":\"server_error\"}}\n\n",
            2,
        ),
        (
            b"data: {\"error\":{\"message\":\"overloaded\"}}\n\ndata: {\"partial\"",
            1,
        ),
        (b"data: {\"type\":\"error\",\"message\":\"upstream\"}\r\r", 1),
        (b"data: {\"error\":\ndata: {\"message\":\"multiline\"}}\n\n", 1),
    ];

    for &(raw, expected_events) in cases {
        let response = relayed_body(
            cut_stream(Some("text/event-stream"), vec![Bytes::from_static(raw)]),
            StatusCode::OK,
            test_model(),
        );
        let signal = response
            .extensions()
            .get::<StreamFailureSignal>()
            .cloned()
            .expect("SSE response carries stream failure signal");
        let body = text_of(response).await;
        assert!(
            signal.told(),
            "disconnect after upstream error retains edge failure signal: {body:?}"
        );
        let (events, done_count) = decode_sse_json_events(&body);
        assert_eq!(
            events.len(),
            expected_events,
            "must not emit a second error event: {body:?}"
        );
        let error_events = events
            .iter()
            .filter(|ev| !ev["error"].is_null() || ev["type"] == "error")
            .count();
        assert_eq!(error_events, 1, "exactly one error event: {body:?}");
        assert_eq!(done_count, 1, "missing [DONE] appended: {body:?}");
    }

    let rendered = handle.render();
    assert!(
        rendered.lines().any(|line| {
            line.starts_with("smg_router_request_errors_total{")
                && line.contains("error_type=\"streaming_error\"")
                && line.contains("reason=\"transport_disconnect\"")
                && line.ends_with(" 4")
        }),
        "failure accounting retained for cuts after upstream error:\n{rendered}"
    );

    let non_error_body = text_of(relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![Bytes::from_static(
                b"data: {\"id\":\"1\",\"error\":null,\"choices\":[{\"delta\":{\"content\":\"error\"}}]}\n\n",
            )],
        ),
        StatusCode::OK,
        test_model(),
    ))
    .await;
    let (events, done_count) = decode_sse_json_events(&non_error_body);
    assert_eq!(
        events.len(),
        2,
        "null error field or content text does not suppress stream_error: {non_error_body:?}"
    );
    assert_eq!(events[1]["error"]["type"], "stream_error");
    assert_eq!(done_count, 1);
}

#[tokio::test]
async fn a_relayed_body_cancels_the_upstream_when_the_client_disconnects() {
    use tokio::sync::oneshot;

    struct StallWithDropSignal {
        first: Option<Bytes>,
        second_poll: Option<oneshot::Sender<()>>,
        _dropped: oneshot::Sender<()>,
    }

    impl futures_util::Stream for StallWithDropSignal {
        type Item = Result<Bytes, std::io::Error>;

        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            if let Some(bytes) = self.first.take() {
                return std::task::Poll::Ready(Some(Ok(bytes)));
            }
            if let Some(tx) = self.second_poll.take() {
                let _ = tx.send(());
            }
            std::task::Poll::Pending
        }
    }

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    for (content_type, head) in [
        ("text/event-stream", b"data: {\"partial\"".as_slice()),
        ("application/json", b"{\"partial\":".as_slice()),
    ] {
        let (stalled_tx, stalled_rx) = oneshot::channel();
        let (dropped_tx, dropped_rx) = oneshot::channel();
        let body = reqwest::Body::wrap_stream(StallWithDropSignal {
            first: Some(Bytes::from_static(head)),
            second_poll: Some(stalled_tx),
            _dropped: dropped_tx,
        });
        let response = relayed_body(
            upstream(200, Some(content_type), body),
            StatusCode::OK,
            test_model(),
        );
        let signal = response.extensions().get::<StreamFailureSignal>().cloned();
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(1), stalled_rx)
                .await
                .is_ok(),
            "relay must read the partial chunk and await the next {content_type} chunk"
        );
        drop(response);
        assert!(
            tokio::time::timeout(std::time::Duration::from_secs(1), dropped_rx)
                .await
                .is_ok(),
            "dropping {content_type} response must cancel stalled upstream stream"
        );
        if let Some(signal) = signal {
            assert!(
                !signal.told(),
                "disconnected client must not trigger edge stream failure signal"
            );
        }
    }

    assert!(
        !handle.render().contains("smg_router_request_errors_total"),
        "disconnected client must not increment router error metrics:\n{}",
        handle.render()
    );
}

#[tokio::test]
async fn a_frame_buffer_streams_oversized_frames_through_and_recovers_after_their_delimiter() {
    let mut buf = FrameBuffer::new(32);
    let mut emitted = Vec::new();
    for piece in buf.push(Bytes::from_static(b"data: {\"big\":\"")) {
        emitted.extend_from_slice(&piece);
    }
    assert!(
        emitted.is_empty(),
        "incomplete frame under bound stays buffered"
    );

    for piece in buf.push(Bytes::from_static(b"012345678901234567890123456789\r\n")) {
        emitted.extend_from_slice(&piece);
    }
    assert!(
        !emitted.is_empty(),
        "oversized frame flushes instead of growing"
    );
    assert!(
        buf.in_oversized_frame(),
        "lone CRLF on oversized frame stays in oversized state"
    );

    for piece in buf.push(Bytes::from_static(b"\r\ndata: {\"partial\"")) {
        emitted.extend_from_slice(&piece);
    }
    assert!(
        emitted.ends_with(b"\r\n\r\n"),
        "split delimiter ends oversized passthrough and buffers next partial frame"
    );
    assert!(!buf.in_oversized_frame());
    buf.discard_pending();
    assert!(!emitted.windows(b"partial".len()).any(|w| w == b"partial"));

    let big_value = "a".repeat(MAX_PENDING_FRAME_BYTES);
    let oversized_head = format!("data: {{\"big\":\"{big_value}\"");
    let after_delim = relayed_body(
        cut_stream(
            Some("text/event-stream"),
            vec![
                Bytes::from(oversized_head),
                Bytes::from_static(b"}\n\ndata: {\"partial\""),
            ],
        ),
        StatusCode::OK,
        test_model(),
    );
    let after_signal = after_delim
        .extensions()
        .get::<StreamFailureSignal>()
        .cloned()
        .expect("SSE response carries stream failure signal");
    let body = text_of(after_delim).await;
    assert!(after_signal.told());
    let (events, done_count) = decode_sse_json_events(&body);
    assert_eq!(events.len(), 2, "healthy >1 MiB frame then stream_error");
    assert_eq!(events[0]["big"], big_value);
    assert_eq!(events[1]["error"]["type"], "stream_error");
    assert_eq!(done_count, 1);

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let truncated_oversized = format!("data: {{\"big\":\"{big_value}\"");
    let addr =
        answering_with_type(200, Some("text/event-stream"), &truncated_oversized, true).await;
    let answer = http_client()
        .post(format!("http://{addr}"))
        .send()
        .await
        .expect("the answer's head");
    let response = relayed_body(answer, StatusCode::OK, test_model());
    let signal = response
        .extensions()
        .get::<StreamFailureSignal>()
        .cloned()
        .expect("SSE response carries stream failure signal");

    let mut body = response.into_body();
    let mut forwarded = Vec::new();
    let mut aborted = None;
    while let Some(frame) = body.frame().await {
        match frame {
            Ok(frame) => {
                if let Some(data) = frame.data_ref() {
                    forwarded.extend_from_slice(data);
                }
            }
            Err(err) => {
                aborted = Some(err.to_string());
                break;
            }
        }
    }
    let err_text = aborted.expect("cut mid-oversized frame must abort transfer with Err");
    assert!(err_text.contains("Stream error:"), "{err_text}");
    assert!(
        !err_text.contains(&addr.to_string()),
        "upstream address must not leak: {err_text}"
    );
    assert!(
        !err_text.contains("for url"),
        "reqwest url suffix must not leak: {err_text}"
    );
    assert!(
        !signal.told(),
        "Err abort lets EdgeBody::failed count stream_error without StreamFailureSignal"
    );
    assert!(
        !forwarded.windows(2).any(|w| w == b"\n\n"),
        "mid-oversized abort must not dispatch partial JSON with blank line"
    );
    assert!(
        !forwarded
            .windows(b"stream_error".len())
            .any(|w| w == b"stream_error")
            && !forwarded.windows(b"[DONE]".len()).any(|w| w == b"[DONE]"),
        "mid-oversized abort must not append stream_error or [DONE]"
    );
    assert!(
        handle.render().lines().any(|line| {
            line.starts_with("smg_router_request_errors_total{")
                && line.contains("error_type=\"streaming_error\"")
                && line.contains("reason=\"transport_disconnect\"")
                && line.ends_with(" 1")
        }),
        "mid-oversized abort still records router error metrics:\n{}",
        handle.render()
    );
}

#[tokio::test]
async fn a_streamed_route_chat_cut_mid_stream_emits_stream_error_and_done() {
    let addr = answering_with_type(
        200,
        Some("text/event-stream"),
        "data: {\"id\":\"chatcmpl-1\"}\n\ndata: {\"partial\"",
        true,
    )
    .await;
    let url = format!("http://{addr}");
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
    let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "gpt-4o",
        "stream": true,
        "messages": [{"role": "user", "content": "Hello"}],
    }))
    .expect("streaming chat request");

    let response = route_chat(&deps, None, &tenant, req, "gpt-4o").await;
    assert_eq!(response.status(), StatusCode::OK);
    let signal = response
        .extensions()
        .get::<StreamFailureSignal>()
        .cloned()
        .expect("streaming chat response carries failure signal");
    let body = text_of(response).await;
    assert!(signal.told());
    let (events, done_count) = decode_sse_json_events(&body);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0], serde_json::json!({"id": "chatcmpl-1"}));
    assert_eq!(events[1]["error"]["type"], "stream_error");
    assert_eq!(done_count, 1);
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
