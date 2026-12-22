//! Exercise both typed HTTP routes against the bodies the workers actually receive.

use axum::extract::FromRequest;
use openai_protocol::{profile::ProviderProfile, validated::ValidatedJson, worker::WorkerStatus};
use serde_json::json;
use smg_worker::test_support::worker_with_model_aliases;

use super::{tests::spawn_recording_stub, *};
use crate::{app_context::testing::create_test_app_context, tenant::TenantKey};

const ALIAS: &str = "http-live-target/kimi-k2";
const K3: &str = "http-live-target/kimi-k3";
const K2: &str = "http-live-target/moonshotai/Kimi-K2.6";

async fn send(
    router: &dyn RouterTrait,
    tenant: &TenantRequestMeta,
    alias: &str,
    mut fields: Value,
) -> Response {
    fields["model"] = json!(alias);
    fields["messages"] = json!([{"role":"user", "content":"hi"}]);
    let request = Request::builder()
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(fields.to_string()))
        .expect("chat request");
    let ValidatedJson(chat) = ValidatedJson::<ChatCompletionRequest>::from_request(request, &())
        .await
        .expect("valid ingress");
    router.route_chat(None, tenant, Arc::new(chat), alias).await
}

type Recorded = Arc<std::sync::Mutex<Vec<(String, Value)>>>;

async fn http_workers(live: &str, alias: &str) -> (Router, PDRouter, Vec<Recorded>) {
    let app = create_test_app_context();
    let mut recorded = Vec::new();
    for role in [WorkerType::Regular, WorkerType::Prefill, WorkerType::Decode] {
        let (url, log) = spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;
        let worker = worker_with_model_aliases(&url, live, &[alias], role);
        worker.set_status(WorkerStatus::Ready);
        app.worker_registry
            .register(worker)
            .expect("registered worker");
        recorded.push(log);
    }
    let single = Router::new(&app).await.expect("regular router");
    let pair = PDRouter::new(&app).await.expect("PD router");
    (single, pair, recorded)
}

#[tokio::test]
async fn regular_and_pd_http_apply_k3_rules_only_for_the_live_target() {
    ProviderProfile::register_model_aliases([(ALIAS, K3)]);
    for live in [K3, K2] {
        let (single, pair, recorded) = http_workers(live, ALIAS).await;
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let routes: [&dyn RouterTrait; 2] = [&single, &pair];
        for router in routes {
            let response = send(router, &tenant, ALIAS, json!({"top_p":0.8})).await;
            if live == K3 {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST);
                let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body");
                let body: Value = serde_json::from_slice(&bytes).expect("error");
                assert_eq!(body["error"]["code"], "top_p_not_allowed");
            } else {
                assert_eq!(response.status(), StatusCode::OK);
            }
        }
        if live == K3 {
            assert!(recorded
                .iter()
                .all(|log| log.lock().expect("requests").is_empty()));
        }
        for router in routes {
            assert_eq!(
                send(router, &tenant, ALIAS, json!({})).await.status(),
                StatusCode::OK
            );
        }
        for log in recorded {
            let calls = log.lock().expect("requests");
            assert_eq!(calls.len(), if live == K3 { 1 } else { 2 });
            for (path, body) in calls.iter() {
                assert_eq!(path, "/v1/chat/completions");
                assert_eq!(body["model"], live);
            }
            if live == K3 {
                assert_eq!(calls[0].1["temperature"], 1.0);
                assert_eq!(calls[0].1["top_p"], 0.95);
                assert_eq!(calls[0].1["n"], 1);
            } else {
                assert_eq!(calls[0].1["top_p"], 0.8);
                assert!(calls[1].1.get("top_p").is_none());
                assert!(calls[1].1.get("temperature").is_none());
            }
        }
    }
}

#[tokio::test]
async fn both_http_routers_map_effort_only_for_the_live_deepseek_target() {
    const CARD: &str = "effort-routing/fast";
    const K31: &str = "effort-routing/kimi-k3.1-pro";
    const DEEPSEEK: &str = "effort-routing/deepseek-v4-pro";
    ProviderProfile::register_model_aliases([(K31, DEEPSEEK)]);
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    for (live, expected) in [(K31, "medium"), (DEEPSEEK, "high")] {
        let (single, pair, recorded) = http_workers(live, CARD).await;
        let routes: [&dyn RouterTrait; 2] = [&single, &pair];
        for router in routes {
            for fields in [
                json!({"thinking":{"effort":"medium"}}),
                json!({"reasoning_effort":"medium"}),
            ] {
                assert_eq!(
                    send(router, &tenant, CARD, fields).await.status(),
                    StatusCode::OK
                );
            }
        }
        for log in recorded {
            let calls = log.lock().expect("worker requests");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].1["model"], live);
            assert_eq!(calls[0].1["thinking"]["effort"], expected);
            assert_eq!(calls[1].1["reasoning_effort"], expected);
        }
    }
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn an_out_of_pool_alias_cannot_replace_a_scope_refusal_with_a_k3_error() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        error::extract_error_code_from_response, inference_pool::InferencePoolScope,
    };

    const CARD: &str = "scope-before-effort/fast";
    let (single, pair, recorded) = http_workers("scope-before-effort/kimi-k3", CARD).await;
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let routes: [(&dyn RouterTrait, &str); 2] = [
        (&single, "inference_pool_unavailable"),
        (&pair, "inference_pool_unsupported_mode"),
    ];
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    for (router, code) in routes {
        let response = send(router, &tenant, CARD, json!({"top_p":0.8})).await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(extract_error_code_from_response(&response), code);
    }
    let rendered = recorder.handle().render();
    for name in [
        "smg_router_requests_total",
        "smg_router_request_errors_total",
    ] {
        smg_worker::test_support::assert_metric(
            &rendered,
            name,
            &[
                r#"model="scope-before-effort/kimi-k3""#,
                r#"endpoint="chat""#,
                r#"backend_type="regular""#,
            ],
            "1",
        );
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}

#[tokio::test]
async fn flash_sampling_is_not_reapplied_by_either_non_flash_http_route() {
    const FLASH: &str = "http-restore/glm-5.3-flash";
    let (single, pair, recorded) = http_workers("http-restore/glm-5.3", FLASH).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let routes: [&dyn RouterTrait; 2] = [&single, &pair];
    for router in routes {
        let response = send(
            router,
            &tenant,
            FLASH,
            json!({"top_p":0,"temperature":0.7,"top_k":42}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response = send(
            router,
            &tenant,
            FLASH,
            json!({"do_sample":false,"temperature":0.7,"top_p":0.8,"top_k":42}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
    }
    for log in recorded {
        let calls = log.lock().expect("worker requests");
        assert_eq!(calls.len(), 1);
        let body = &calls[0].1;
        assert_eq!(body["temperature"], 0.7);
        assert_eq!(body["top_p"], 0.8);
        assert_eq!(body["top_k"], 42);
    }
}

#[tokio::test]
async fn neither_http_route_grants_medium_to_a_direct_k3_with_an_inactive_k31_alias() {
    const BASE: &str = "direct-http/kimi-k3";
    ProviderProfile::register_model_aliases([(BASE, "direct-http/kimi-k3.1-pro")]);
    let (single, pair, recorded) = http_workers(BASE, "direct-http/unused").await;
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let routes: [&dyn RouterTrait; 2] = [&single, &pair];
    for router in routes {
        let response = send(
            router,
            &tenant,
            BASE,
            json!({"thinking":{"effort":"medium"}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("error");
        let body: Value = serde_json::from_slice(&bytes).expect("error");
        assert_eq!(body["error"]["code"], "thinking_effort_invalid");
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_direct_k3_outside_the_http_pool_cannot_refuse_medium() {
    use smg_worker::inference_pool::InferencePoolKey;

    use crate::routers::{
        error::extract_error_code_from_response, inference_pool::InferencePoolScope,
    };
    const BASE: &str = "scoped-direct-http/kimi-k3";
    ProviderProfile::register_model_aliases([(BASE, "scoped-direct-http/kimi-k3.1-pro")]);
    let (single, pair, recorded) = http_workers(BASE, "scoped-direct-http/unused").await;
    let scope = InferencePoolScope::new(InferencePoolKey::new("ml", "empty").expect("pool"), None);
    let tenant =
        TenantRequestMeta::new(TenantKey::new("test-tenant")).with_extension(Arc::new(scope));
    let routes: [(&dyn RouterTrait, &str); 2] = [
        (&single, "inference_pool_unavailable"),
        (&pair, "inference_pool_unsupported_mode"),
    ];
    for (router, code) in routes {
        let response = send(
            router,
            &tenant,
            BASE,
            json!({"thinking":{"effort":"medium"}}),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(extract_error_code_from_response(&response), code);
    }
    assert!(recorded
        .iter()
        .all(|log| log.lock().expect("requests").is_empty()));
}
