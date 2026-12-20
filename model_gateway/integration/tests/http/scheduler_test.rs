use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use common::{
    mock_worker::{HealthStatus, MockWorkerConfig, WorkerType},
    AppTestContext,
};
use serde_json::json;
use smg::config::RouterConfig;
use tower::ServiceExt;

use crate::common;

fn scheduler_config(enabled: bool, max_concurrent_requests: i32) -> RouterConfig {
    let mut config = RouterConfig::builder()
        .regular_mode(vec![])
        .random_policy()
        .host("127.0.0.1")
        .port(3002)
        .max_payload_size(256 * 1024 * 1024)
        .request_timeout_secs(600)
        .worker_startup_timeout_secs(1)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(max_concurrent_requests)
        .queue_timeout_secs(60)
        .priority_scheduler_enabled(enabled)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config
}

fn mock(port: u16) -> MockWorkerConfig {
    MockWorkerConfig {
        port,
        worker_type: WorkerType::Regular,
        health_status: HealthStatus::Healthy,
        response_delay_ms: 0,
        fail_rate: 0.0,
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn generate_status(app: axum::Router) -> StatusCode {
    let payload = json!({ "text": "hello", "stream": false });
    let req = Request::builder()
        .method("POST")
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    app.oneshot(req).await.unwrap().status()
}

#[tokio::test]
async fn scheduler_enabled_serves_generate() {
    // The default class reservations fit no capacity below 178; there legacy admission serves.
    let ctx = AppTestContext::new_with_config(scheduler_config(true, 512), vec![mock(19090)]).await;
    assert_eq!(generate_status(ctx.create_app()).await, StatusCode::OK);
    assert!(
        ctx.app_context.inflight_tracker.is_empty(),
        "slot/permit must be released after the response completes"
    );
    ctx.shutdown().await;
}

#[tokio::test]
async fn scheduler_enabled_honors_priority_header() {
    let ctx = AppTestContext::new_with_config(scheduler_config(true, 512), vec![mock(19091)]).await;
    let payload = json!({ "text": "hi", "stream": false });
    let req = Request::builder()
        .method("POST")
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .header("x-smg-priority", "interactive")
        .body(Body::from(serde_json::to_string(&payload).unwrap()))
        .unwrap();
    let resp = ctx.create_app().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    ctx.shutdown().await;
}

#[tokio::test]
async fn scheduler_disabled_legacy_serves_generate() {
    let ctx = AppTestContext::new_with_config(scheduler_config(false, 64), vec![mock(19092)]).await;
    assert_eq!(generate_status(ctx.create_app()).await, StatusCode::OK);
    ctx.shutdown().await;
}

#[tokio::test]
async fn scheduler_enabled_low_capacity_falls_back_and_serves() {
    let ctx = AppTestContext::new_with_config(scheduler_config(true, 8), vec![mock(19093)]).await;
    assert_eq!(generate_status(ctx.create_app()).await, StatusCode::OK);
    ctx.shutdown().await;
}
