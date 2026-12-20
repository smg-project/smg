use std::sync::Arc;

use axum::http::StatusCode;
use openai_protocol::completion::CompletionRequest;
use smg::{
    app_context::AppContext,
    config::{PolicyConfig, RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{error::extract_error_code_from_response, RouterFactory},
    tenant::TenantKey,
};

use crate::common::create_test_context_with_mock_tokenizer;

const MODEL: &str = "test-model";

fn grpc_modes() -> Vec<RoutingMode> {
    vec![
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        },
        RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
    ]
}

async fn grpc_ctx(mode: RoutingMode) -> Arc<AppContext> {
    let config = RouterConfig::builder()
        .mode(mode)
        .grpc_connection()
        .policy(PolicyConfig::Random)
        .host("127.0.0.1")
        .port(3001)
        .max_payload_size(1024 * 1024)
        .request_timeout_secs(60)
        .worker_startup_timeout_secs(10)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
        .build_unchecked();

    // The harness's mock tokenizer needs no file or network, where a hub download made hosts
    // without egress fail the test.
    create_test_context_with_mock_tokenizer(config, MODEL).await
}

#[expect(
    clippy::expect_used,
    reason = "test setup helper; failures should panic"
)]
fn completion_request(prompt: serde_json::Value) -> CompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 8,
    }))
    .expect("completion request")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn grpc_completion_accepts_prompt_arrays_in_every_mode() {
    for mode in grpc_modes() {
        let mode_label = format!("{mode:?}");
        let ctx = grpc_ctx(mode).await;
        let router = RouterFactory::create_router(&ctx).await.expect("router");
        let tenant_meta = TenantRequestMeta::new(TenantKey::new("test-tenant"));

        let scalar = completion_request(serde_json::json!("Hello world"));
        let scalar_response = router
            .route_completion(None, &tenant_meta, scalar, MODEL)
            .await;
        let scalar_status = scalar_response.status();
        let scalar_code = extract_error_code_from_response(&scalar_response).to_string();

        let array = completion_request(serde_json::json!(["Hello world", "Hello test"]));
        let array_response = router
            .route_completion(None, &tenant_meta, array, MODEL)
            .await;

        assert_ne!(
            array_response.status(),
            StatusCode::BAD_REQUEST,
            "array prompt must not be rejected at preparation ({mode_label})"
        );
        let array_code = extract_error_code_from_response(&array_response).to_string();
        assert_ne!(
            array_code, "batch_prompts_not_supported",
            "array gate must be gone ({mode_label})"
        );
        assert_eq!(
            (array_response.status(), array_code),
            (scalar_status, scalar_code),
            "array and scalar prompts must hit the same worker-selection wall ({mode_label})"
        );
    }
}
