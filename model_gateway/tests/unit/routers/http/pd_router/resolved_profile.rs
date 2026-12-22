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

async fn send(router: &dyn RouterTrait, mut fields: Value) -> Response {
    fields["model"] = json!(ALIAS);
    fields["messages"] = json!([{"role":"user", "content":"hi"}]);
    let request = Request::builder()
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(fields.to_string()))
        .expect("chat request");
    let ValidatedJson(chat) = ValidatedJson::<ChatCompletionRequest>::from_request(request, &())
        .await
        .expect("K2 ingress");
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    router
        .route_chat(None, &tenant, Arc::new(chat), ALIAS)
        .await
}

#[tokio::test]
async fn regular_and_pd_http_apply_k3_rules_only_for_the_live_target() {
    ProviderProfile::register_model_aliases([(ALIAS, K3)]);
    for live in [K3, K2] {
        let app = create_test_app_context();
        let mut recorded = Vec::new();
        for role in [WorkerType::Regular, WorkerType::Prefill, WorkerType::Decode] {
            let (url, log) = spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;
            let worker = worker_with_model_aliases(&url, live, &[ALIAS], role);
            worker.set_status(WorkerStatus::Ready);
            app.worker_registry
                .register(worker)
                .expect("registered worker");
            recorded.push(log);
        }
        let single = Router::new(&app).await.expect("regular router");
        let pair = PDRouter::new(&app).await.expect("PD router");
        let routes: [&dyn RouterTrait; 2] = [&single, &pair];
        for router in routes {
            let response = send(router, json!({"top_p":0.8})).await;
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
            assert_eq!(send(router, json!({})).await.status(), StatusCode::OK);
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
