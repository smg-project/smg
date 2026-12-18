use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use openai_protocol::{
    model_card::ModelCard,
    worker::{ProviderType, RuntimeType, WorkerModels, WorkerSpec},
};
use smg_worker::{
    jobs::{WorkerJobAsker, WorkerRegistrationMode},
    test_support::RefusedAddress,
    workflow::WorkerKind,
};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

use super::{fetch_models, DiscoverModelsStep};
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::common::snapshot::WorkerRegistry,
    workflow::{create_worker_workflow_data, steps::local::test_support::serve_json_routes},
};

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
async fn keyless_registration_preserves_declared_model_cards_and_skips_discovery() {
    use axum::{routing::get, Router};
    use tokio::net::TcpListener;

    let calls = Arc::new(AtomicUsize::new(0));
    let app = Router::new().route(
        "/v1/models",
        get({
            let calls = Arc::clone(&calls);
            move || {
                let calls = Arc::clone(&calls);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    r#"{"data": []}"#
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only loopback stub aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let declared = vec![
        ModelCard::new("proxied-ant")
            .with_alias("proxied-ant-latest")
            .with_provider(ProviderType::Anthropic),
        ModelCard::new("proxied-gpt").with_provider(ProviderType::OpenAI),
    ];

    let mut spec = WorkerSpec::new(format!("http://{addr}"));
    spec.runtime_type = RuntimeType::External;
    spec.models = WorkerModels::from(declared.clone());
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::External);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        DiscoverModelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(ctx.data.model_cards, declared);

    let mut wildcard_spec = WorkerSpec::new(format!("http://{addr}"));
    wildcard_spec.runtime_type = RuntimeType::External;
    let mut wildcard_data = create_worker_workflow_data(
        wildcard_spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Api,
    );
    wildcard_data.worker_kind = Some(WorkerKind::External);
    let mut wildcard_ctx = WorkflowContext::new(WorkflowInstanceId::new(), wildcard_data);
    assert_eq!(
        DiscoverModelsStep.execute(&mut wildcard_ctx).await.unwrap(),
        StepResult::Success
    );
    assert!(wildcard_ctx.data.model_cards.is_empty());

    server.abort();
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn keyed_registration_still_discovers_models_from_endpoint() {
    use std::sync::Mutex;

    use axum::{http::HeaderMap, routing::get, Json, Router};
    use tokio::net::TcpListener;

    let auth_seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
    let app = Router::new().route(
        "/v1/models",
        get({
            let auth_seen = Arc::clone(&auth_seen);
            move |headers: HeaderMap| {
                let auth_seen = Arc::clone(&auth_seen);
                async move {
                    let auth = headers
                        .get(http::header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_owned);
                    auth_seen.lock().unwrap().push(auth);
                    Json(serde_json::json!({
                        "data": [
                            {"id": "gpt-4o"},
                            {"id": "gpt-4o-2024-08-06"}
                        ]
                    }))
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only loopback stub aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let mut spec = WorkerSpec::new(format!("http://{addr}"));
    spec.runtime_type = RuntimeType::External;
    spec.api_key = Some("discovery-secret".to_owned());
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("declared-only")));
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::External);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        DiscoverModelsStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    server.abort();

    assert_eq!(
        *auth_seen.lock().unwrap(),
        vec![Some("Bearer discovery-secret".to_owned())]
    );
    assert_eq!(ctx.data.model_cards.len(), 1);
    assert_eq!(ctx.data.model_cards[0].id, "gpt-4o");
    assert_eq!(ctx.data.model_cards[0].aliases, ["gpt-4o-2024-08-06"]);
    assert_eq!(ctx.data.model_cards[0].provider, Some(ProviderType::OpenAI));
}
