use smg_worker::test_support::RefusedAddress;

use super::fetch_models;
use crate::workflow::steps::local::test_support::serve_json_routes;

/// A model id the provider lists is refused like one a request carries:
/// the discovery fails with the door's sentence, which does not repeat
/// the id.
#[tokio::test]
async fn a_listed_model_id_with_a_control_character_fails_the_discovery() {
    let listed = serde_json::json!({ "data": [{ "id": "m\nINJECTED" }] });
    let url = serve_json_routes(vec![("/v1/models", http::StatusCode::OK, listed)]).await;

    let err = fetch_models(&url, None, None)
        .await
        .expect_err("the listed id is refused");

    assert_eq!(err, "models[].id must not contain control characters");
}

/// An address registered with a query, at a port nobody listens on: the
/// failure does not repeat the query. The HTTP client's own error text
/// ends with the request URL, the query kept.
#[tokio::test]
async fn a_refused_connection_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}?token=s3cret", refused.http_url());

    let err = fetch_models(&url, None, None)
        .await
        .expect_err("nothing listens at the address");

    assert!(!err.contains("s3cret"), "{err}");
}

/// An address registered with a query that answers a body that is no
/// JSON: the failure names the address masked and does not repeat the
/// query. The HTTP client's text of a failed body read ends with the
/// request URL too.
#[tokio::test]
async fn an_unparsed_answer_goes_without_the_clients_url() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server answering no JSON; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            axum::Router::new().fallback(|| async { "not json" }),
        )
        .await
        .unwrap();
    });

    let err = fetch_models(&format!("http://127.0.0.1:{port}?token=s3cret"), None, None)
        .await
        .expect_err("a body that is no JSON is a failure");
    server.abort();

    assert!(
        err.contains(&format!(
            "Failed to parse models response from http://127.0.0.1:{port}: "
        )),
        "{err}"
    );
    assert!(!err.contains("s3cret"), "{err}");
}

#[tokio::test]
async fn discover_models_step_uses_provider_of_and_ignores_proxy_path() {
    use std::sync::{Arc, Mutex};

    use axum::{http::HeaderMap, routing::get, Json, Router};
    use openai_protocol::worker::{ProviderType, RuntimeType, WorkerSpec};
    use smg_worker::{
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        workflow::WorkerKind,
    };
    use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

    use super::DiscoverModelsStep;
    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::create_worker_workflow_data,
    };

    let record_auth = |headers: &HeaderMap| -> Vec<String> {
        ["authorization", "x-api-key"]
            .into_iter()
            .filter_map(|name| {
                headers
                    .get(name)
                    .and_then(|v| v.to_str().ok())
                    .map(|v| format!("{name}={v}"))
            })
            .collect()
    };

    let path_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let declared_seen = Arc::new(Mutex::new(Vec::<Vec<String>>::new()));
    let app = Router::new()
        .route(
            "/anthropic/v1/models",
            get({
                let seen = Arc::clone(&path_seen);
                move |headers: HeaderMap| {
                    let seen = Arc::clone(&seen);
                    async move {
                        seen.lock().unwrap().push(record_auth(&headers));
                        Json(serde_json::json!({"data": [{"id": "proxy-model"}]}))
                    }
                }
            }),
        )
        .route(
            "/proxy/v1/models",
            get({
                let seen = Arc::clone(&declared_seen);
                move |headers: HeaderMap| {
                    let seen = Arc::clone(&seen);
                    async move {
                        seen.lock().unwrap().push(record_auth(&headers));
                        Json(serde_json::json!({"data": [{"id": "proxy-model"}]}))
                    }
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only loopback discovery stub aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));

    let mut path_spec = WorkerSpec::new(format!("http://{addr}/anthropic"));
    path_spec.runtime_type = RuntimeType::External;
    path_spec.api_key = Some("path-key".to_string());
    let mut path_data = create_worker_workflow_data(
        path_spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    path_data.worker_kind = Some(WorkerKind::External);
    let mut path_ctx = WorkflowContext::new(WorkflowInstanceId::new(), path_data);
    let _ = DiscoverModelsStep.execute(&mut path_ctx).await;

    let mut declared_spec = WorkerSpec::new(format!("http://{addr}/proxy"));
    declared_spec.runtime_type = RuntimeType::External;
    declared_spec.provider = Some(ProviderType::Anthropic);
    declared_spec.api_key = Some("declared-key".to_string());
    let mut declared_data = create_worker_workflow_data(
        declared_spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Api,
    );
    declared_data.worker_kind = Some(WorkerKind::External);
    let mut declared_ctx = WorkflowContext::new(WorkflowInstanceId::new(), declared_data);
    let _ = DiscoverModelsStep.execute(&mut declared_ctx).await;

    server.abort();

    assert_eq!(
        *path_seen.lock().unwrap(),
        vec![vec!["authorization=Bearer path-key".to_string()]]
    );
    assert_eq!(
        *declared_seen.lock().unwrap(),
        vec![vec!["x-api-key=declared-key".to_string()]]
    );
}

#[test]
fn resolve_discovery_api_key_requires_matching_vendor_host_for_env_admin_key() {
    use openai_protocol::worker::ProviderType;

    use super::resolve_discovery_api_key;

    let env = |name: &str| Some(format!("env-{name}"));

    assert_eq!(
        resolve_discovery_api_key(
            Some(&ProviderType::OpenAI),
            "https://attacker.example",
            None,
            env,
        ),
        None
    );
    assert_eq!(
        resolve_discovery_api_key(
            Some(&ProviderType::Anthropic),
            "https://proxy.internal/anthropic",
            Some("proxy-key"),
            env,
        ),
        Some("proxy-key".to_string())
    );
    assert_eq!(
        resolve_discovery_api_key(
            Some(&ProviderType::Anthropic),
            "https://api.openai.com",
            Some("override-key"),
            env,
        ),
        Some("override-key".to_string())
    );
    assert_eq!(
        resolve_discovery_api_key(
            Some(&ProviderType::OpenAI),
            "https://api.openai.com",
            Some("worker-key"),
            env,
        ),
        Some("env-OPENAI_ADMIN_KEY".to_string())
    );
    assert_eq!(
        resolve_discovery_api_key(
            Some(&ProviderType::Anthropic),
            "https://api.anthropic.com",
            Some("worker-key"),
            env,
        ),
        Some("env-ANTHROPIC_ADMIN_KEY".to_string())
    );
}
