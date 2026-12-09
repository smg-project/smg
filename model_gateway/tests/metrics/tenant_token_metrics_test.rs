//! Full-stack integration tests for opt-in HTTP per-tenant token metrics.
//!
//! Drives requests through the real `auth_middleware -> tenant_resolution ->
//! http::Router -> /metrics` pipeline using `AppTestContext` and `MockWorker`,
//! reading series from the binary's shared Prometheus recorder.

#![expect(
    clippy::unwrap_used,
    reason = "test failures should panic with clear assertion context"
)]

use axum::{
    body::Body,
    http::{
        header::{AUTHORIZATION, CONTENT_TYPE},
        Request, StatusCode,
    },
    Router,
};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use serial_test::serial;
use smg::{
    config::TenantApiKeyEntry, observability::metrics_server::start_metrics_server,
    server::connection_timeouts::ConnectionTimeouts,
};
use tower::ServiceExt;

use crate::{
    common::{test_app::scrape, AppTestContext, TestRouterConfig, TestWorkerConfig},
    metrics::recorder,
};

fn assert_has_line(rendered: &str, expected: &str) {
    assert!(
        rendered.lines().any(|line| line == expected),
        "missing `{expected}` in:\n{rendered}"
    );
}

async fn send_json(
    app: &Router,
    path: &str,
    bearer: Option<&str>,
    payload: Value,
) -> (StatusCode, Vec<u8>) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header(CONTENT_TYPE, "application/json");
    if let Some(token) = bearer {
        builder = builder.header(AUTHORIZATION, format!("Bearer {token}"));
    }
    let req = builder
        .body(Body::from(serde_json::to_vec(&payload).unwrap()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, bytes)
}

#[tokio::test]
#[serial(chat_response_row)]
async fn full_stack_auth_to_metrics_records_only_named_tenant_keys_when_enabled() {
    let handle = recorder();
    let (metrics_addr, _server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .expect("metrics server binds an ephemeral port");

    let mut config = TestRouterConfig::round_robin(0);
    config.tenant_token_metrics_enabled = true;
    config.api_key = Some("shared-e2e-secret".to_string());
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "tenant-e2e-enabled".to_string(),
        key: "tenant-e2e-secret".to_string(),
    }];

    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(0)]).await;
    let app = ctx.create_app();

    // Unauthenticated request must be rejected by auth_middleware.
    let (status, _) = send_json(
        &app,
        "/v1/chat/completions",
        None,
        json!({
            "model": "mock-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Shared --api-key caller succeeds but must not emit tenant token series.
    let (status, _) = send_json(
        &app,
        "/v1/chat/completions",
        Some("shared-e2e-secret"),
        json!({
            "model": "mock-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Named tenant key: buffered chat (reported), streamed chat (MockWorker omits usage -> unreported).
    for stream in [false, true] {
        let (status, _) = send_json(
            &app,
            "/v1/chat/completions",
            Some("tenant-e2e-secret"),
            json!({
                "model": "mock-model",
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    // Named tenant key: buffered + streamed /v1/messages (both reported: 10 input + 5 output each).
    for stream in [false, true] {
        let (status, _) = send_json(
            &app,
            "/v1/messages",
            Some("tenant-e2e-secret"),
            json!({
                "model": "mock-model",
                "max_tokens": 16,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    // Named tenant key: buffered /v1/responses (reported: 10 input + 5 output).
    let (status, _) = send_json(
        &app,
        "/v1/responses",
        Some("tenant-e2e-secret"),
        json!({
            "model": "mock-model",
            "input": "hi",
            "stream": false,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let body = scrape(metrics_addr).await;

    assert!(
        body.contains("# HELP smg_tenant_tokens_total "),
        "missing # HELP smg_tenant_tokens_total:\n{body}"
    );
    assert!(
        body.contains("# HELP smg_tenant_token_usage_outcomes_total "),
        "missing # HELP smg_tenant_token_usage_outcomes_total:\n{body}"
    );

    for expected in [
        "smg_tenant_tokens_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"chat\",token_type=\"input\"} 10",
        "smg_tenant_tokens_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"chat\",token_type=\"output\"} 5",
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"chat\",outcome=\"reported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"chat\",outcome=\"unreported\"} 1",
        "smg_tenant_tokens_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"messages\",token_type=\"input\"} 20",
        "smg_tenant_tokens_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"messages\",token_type=\"output\"} 10",
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"messages\",outcome=\"reported\"} 2",
        "smg_tenant_tokens_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"responses\",token_type=\"input\"} 10",
        "smg_tenant_tokens_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"responses\",token_type=\"output\"} 5",
        "smg_tenant_token_usage_outcomes_total{tenant=\"tenant-e2e-enabled\",model=\"mock-model\",endpoint=\"responses\",outcome=\"reported\"} 1",
    ] {
        assert_has_line(&body, expected);
    }

    for line in body.lines().filter(|l| {
        l.starts_with("smg_tenant_tokens_total{")
            || l.starts_with("smg_tenant_token_usage_outcomes_total{")
    }) {
        assert!(
            !line.contains("tenant=\"auth:")
                && (line.contains("tenant=\"tenant-e2e-enabled\"")
                    || line.contains("tenant=\"tenant-help\"")),
            "unexpected tenant token series: {line}"
        );
    }

    ctx.shutdown().await;
}

#[tokio::test]
#[serial(chat_response_row)]
async fn full_stack_auth_to_metrics_stays_silent_when_flag_disabled() {
    let handle = recorder();
    let (metrics_addr, _server) = start_metrics_server(
        handle,
        "127.0.0.1".to_string(),
        0,
        None,
        ConnectionTimeouts::disabled(),
    )
    .await
    .expect("metrics server binds an ephemeral port");

    let mut config = TestRouterConfig::round_robin(0);
    assert!(!config.tenant_token_metrics_enabled);
    config.tenant_api_keys = vec![TenantApiKeyEntry {
        tenant_id: "tenant-e2e-disabled".to_string(),
        key: "tenant-e2e-disabled-secret".to_string(),
    }];

    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(0)]).await;
    let app = ctx.create_app();

    let (status, _) = send_json(
        &app,
        "/v1/chat/completions",
        Some("tenant-e2e-disabled-secret"),
        json!({
            "model": "mock-model",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = send_json(
        &app,
        "/v1/messages",
        Some("tenant-e2e-disabled-secret"),
        json!({
            "model": "mock-model",
            "max_tokens": 16,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let body = scrape(metrics_addr).await;
    assert!(
        !body.contains("tenant=\"tenant-e2e-disabled\""),
        "disabled flag emitted series for tenant-e2e-disabled:\n{body}"
    );

    ctx.shutdown().await;
}
