#![allow(clippy::unwrap_used)]

use axum::{
    body::Body,
    http::{header::CONTENT_TYPE, Request, StatusCode},
};
use tower::ServiceExt;

use crate::common::{
    mock_worker::{HealthStatus, MockWorkerConfig, WorkerType},
    AppTestContext,
};

fn worker(port: u16) -> MockWorkerConfig {
    MockWorkerConfig {
        port,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    }
}

async fn send(
    app: &axum::Router,
    method: &str,
    uri: &str,
) -> (StatusCode, String, serde_json::Value) {
    let req = Request::builder()
        .method(method)
        .uri(uri)
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| serde_json::json!({"not_json": String::from_utf8_lossy(&bytes)}));
    (status, content_type, body)
}

#[tokio::test]
async fn the_public_routes_refuse_a_bad_path_segment_or_query_string_in_the_envelope() {
    let ctx = AppTestContext::new(vec![worker(18132)]).await;
    let app = ctx.create_app();
    for (uri, param) in [
        ("/v1/models/%ff", "id"),
        ("/v1/conversations/%ff", "conversation_id"),
    ] {
        let (status, content_type, body) = send(&app, "GET", uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
        assert!(
            content_type.starts_with("application/json"),
            "{uri}: {content_type} {body}"
        );
        assert_eq!(
            body["error"]["type"], "invalid_request_error",
            "{uri}: {body}"
        );
        assert_eq!(body["error"]["code"], "invalid_value", "{uri}: {body}");
        assert_eq!(body["error"]["param"], param, "{uri}: {body}");
    }
    let uri = "/v1/conversations/conv_missing/items?limit=-1";
    let (status, content_type, body) = send(&app, "GET", uri).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
    assert!(
        content_type.starts_with("application/json"),
        "{uri}: {content_type} {body}"
    );
    assert_eq!(
        body["error"]["type"], "invalid_request_error",
        "{uri}: {body}"
    );
    assert_eq!(body["error"]["code"], "invalid_value", "{uri}: {body}");
    assert_eq!(body["error"]["param"], "limit", "{uri}: {body}");
    ctx.shutdown().await;
}

#[tokio::test]
async fn the_management_routes_refuse_a_bad_path_segment_or_query_string_in_the_envelope() {
    let ctx = AppTestContext::new(vec![worker(18133)]).await;
    let app = ctx.create_app();
    for uri in [
        "/workers?origin=bogus",
        "/workers?format=bogus",
        "/workers/%ff",
    ] {
        let (status, content_type, body) = send(&app, "GET", uri).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}: {body}");
        assert!(
            content_type.starts_with("application/json"),
            "{uri}: {content_type} {body}"
        );
        assert_eq!(body["code"], "BAD_REQUEST", "{uri}: {body}");
        assert!(body["error"].is_string(), "{uri}: {body}");
    }
    let (status, content_type, body) = send(&app, "DELETE", "/wasm/%ff").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        content_type.starts_with("application/json"),
        "{content_type} {body}"
    );
    assert_eq!(body["code"], "BAD_REQUEST", "{body}");
    assert!(body["error"].is_string(), "{body}");
    ctx.shutdown().await;
}
