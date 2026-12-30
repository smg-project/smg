use axum::{body::to_bytes, http::StatusCode, response::IntoResponse, Json};
use serde_json::{json, Value};

use super::{handles, render_with_recorder, sorted_series, Metrics};
use crate::routers::{
    common::{attempt_ledger::mark_upstream_answer, decisions::SglangDecisionAdapter},
    error,
};

#[test]
fn kept_response_counters_separate_named_codes_before_and_after_success() {
    let rendered = render_with_recorder(|| {
        handles::force_on_this_thread(Some(true));
        for (status, code) in [
            (200, "stream_error"),
            (200, ""),
            (200, ""),
            (200, "call_upstream_timeout"),
            (429, "rate_limited"),
        ] {
            Metrics::record_http_response("/v1/chat/completions", status, code);
        }
        handles::reset();
    });
    assert_eq!(
        sorted_series(&rendered),
        [
            r#"smg_http_responses_total{path="/v1/chat/completions",status_code="200",error_code=""} 2"#,
            r#"smg_http_responses_total{path="/v1/chat/completions",status_code="200",error_code="call_upstream_timeout"} 1"#,
            r#"smg_http_responses_total{path="/v1/chat/completions",status_code="200",error_code="stream_error"} 1"#,
            r#"smg_http_responses_total{path="/v1/chat/completions",status_code="429",error_code="rate_limited"} 1"#,
        ]
    );
}

#[tokio::test]
async fn decisions_worker_codes_share_one_label_on_both_response_counters() {
    let request = serde_json::from_value(json!({
        "model": "m",
        "input": "Ready.",
        "questions": [{"type": "predicate", "instructions": "Is it ready?"}],
    }))
    .expect("valid Decisions request");
    let adapter = SglangDecisionAdapter::new(&request).expect("supported request");
    let mut codes = Vec::new();
    for (code, message) in [("worker_a", Some("failed")), ("worker_b", None)] {
        let body = json!({"error": {"code": code, "message": message}});
        let mut answer = (StatusCode::BAD_GATEWAY, Json(body)).into_response();
        mark_upstream_answer(&mut answer);
        let response = adapter.clone().convert_response(answer, 4096).await;
        assert_eq!(response.headers()[error::HEADER_X_SMG_ERROR_CODE], code);
        codes.push(error::extract_error_code_from_response(&response).to_owned());
        let bytes = to_bytes(response.into_body(), 4096).await.expect("body");
        let body: Value = serde_json::from_slice(&bytes).expect("JSON error");
        assert_eq!(body["error"]["code"], code);
    }
    let failure = error::bad_gateway("call_upstream_connection_failed", "refused");
    let response = adapter.convert_response(failure, 4096).await;
    codes.push(error::extract_error_code_from_response(&response).to_owned());
    for keep in [false, true] {
        let rendered = render_with_recorder(|| {
            handles::force_on_this_thread(Some(keep));
            for code in &codes {
                Metrics::record_http_response("/v1/decisions", 502, code);
                Metrics::record_router_upstream_response("http", 502, code);
            }
            handles::reset();
        });
        assert_eq!(
            sorted_series(&rendered),
            [
                r#"smg_http_responses_total{path="/v1/decisions",status_code="502",error_code="call_upstream_connection_failed"} 1"#,
                r#"smg_http_responses_total{path="/v1/decisions",status_code="502",error_code="upstream_decisions_error"} 2"#,
                r#"smg_router_upstream_responses_total{router_type="http",status_code="502",error_code="call_upstream_connection_failed"} 1"#,
                r#"smg_router_upstream_responses_total{router_type="http",status_code="502",error_code="upstream_decisions_error"} 2"#,
            ]
        );
    }
}
