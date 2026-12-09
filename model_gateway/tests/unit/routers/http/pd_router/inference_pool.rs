use std::sync::Arc;

use axum::{body::Body, extract::Request, http::StatusCode};
use openai_protocol::{chat::ChatCompletionRequest, messages::CountMessageTokensRequest};
use serde_json::json;
use smg_worker::inference_pool::InferencePoolKey;

use super::*;
use crate::{
    config::types::PolicyConfig,
    middleware::{RouteRequestMeta, TenantKey},
    routers::{error::extract_error_code_from_response, inference_pool::InferencePoolScope},
};

fn test_pd_router() -> PDRouter {
    PDRouter {
        worker_registry: Arc::new(WorkerRegistry::new()),
        policy_registry: Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin)),
        retry_config: RetryConfig::default(),
        api_key: None,
        max_payload_size: 1024 * 1024,
        prefill_admission: None,
        moriio_dp_turn: AtomicUsize::new(0),
        rate_limit_manager: None,
    }
}

#[tokio::test]
async fn pd_router_fails_closed_with_503_for_scoped_inference_pool_requests() {
    let router = test_pd_router();
    let scope = Arc::new(InferencePoolScope::new(
        InferencePoolKey::new("ml", "llama-a").unwrap(),
        None,
    ));
    let meta =
        RouteRequestMeta::new(TenantKey::from("tenant-a")).with_extension(Arc::clone(&scope));

    // Chat (via route_pd).
    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "llama-3",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let resp = router
        .route_chat(None, &meta, Arc::new(chat), "llama-3")
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_unsupported_mode"
    );

    // count_tokens.
    let count: CountMessageTokensRequest = serde_json::from_value(json!({
        "model": "llama-3",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();
    let resp = router
        .route_messages_count_tokens(None, &meta, count, "llama-3")
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&resp),
        "inference_pool_unsupported_mode"
    );

    // health_generate / get_server_info / get_model_info.
    for kind in ["health", "server_info", "model_info"] {
        let mut req = Request::new(Body::empty());
        req.extensions_mut().insert(Arc::clone(&scope));
        let resp = match kind {
            "health" => router.health_generate(req).await,
            "server_info" => router.get_server_info(req).await,
            _ => router.get_model_info(req).await,
        };
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{kind}");
        assert_eq!(
            extract_error_code_from_response(&resp),
            "inference_pool_unsupported_mode",
            "{kind}"
        );
    }
}
