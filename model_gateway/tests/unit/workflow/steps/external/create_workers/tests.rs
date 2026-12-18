use openai_protocol::worker::{ProviderType, WorkerModels, WorkerSpec};
use smg_worker::jobs::{WorkerJobAsker, WorkerRegistrationMode};
use wfaas::{StepResult, WorkflowContext, WorkflowInstanceId};

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BackendConnector},
    server::http_client,
    workflow::create_worker_workflow_data,
};

fn parts<'a>(
    cards: &'a [ModelCard],
    labels: &'a HashMap<String, String>,
    client: &Arc<reqwest::Client>,
) -> ExternalWorkerParts<'a> {
    ExternalWorkerParts {
        url: "https://api.example.com",
        engine_connector: BackendConnector::shared(),
        model_cards: cards,
        api_key: Some("key"),
        labels,
        priority: 3,
        cost: 1.5,
        http_client: Arc::new(LazyHttpClient::ready(Arc::clone(client))),
        http2: true,
        resilience: ResolvedResilience::default(),
        circuit_breaker: CircuitBreakerConfig::default(),
        health: HealthCheckConfig::default(),
        health_endpoint: "/health",
    }
}

/// The wildcard worker and the worker with discovered models are the same
/// worker but for the models: one build, one set of settings.
#[test]
fn the_worker_is_built_the_same_way_with_and_without_model_cards() {
    let client = Arc::new(http_client());
    let labels = HashMap::from([("tier".to_string(), "gold".to_string())]);
    let cards = [ModelCard::new("m1"), ModelCard::new("m2")];
    let wildcard = build_external_worker(parts(&[], &labels, &client));
    let listed = build_external_worker(parts(&cards, &labels, &client));

    assert!(wildcard.metadata().is_wildcard());
    assert_eq!(wildcard.metadata().model_ids().count(), 0);
    assert!(!listed.metadata().is_wildcard());
    assert_eq!(
        listed.metadata().model_ids().collect::<Vec<_>>(),
        ["m1", "m2"]
    );

    for worker in [&wildcard, &listed] {
        let spec = &worker.metadata().spec;
        assert_eq!(worker.url(), "https://api.example.com");
        assert_eq!(spec.worker_type, WorkerType::Regular);
        assert_eq!(spec.connection_mode, ConnectionMode::Http);
        assert_eq!(spec.runtime_type, RuntimeType::External);
        assert_eq!(worker.api_key().map(String::as_str), Some("key"));
        assert_eq!(worker.priority(), 3);
        assert_eq!(worker.cost(), 1.5);
        assert_eq!(spec.labels, labels);
        assert_eq!(worker.metadata().health_endpoint, "/health");
    }
}

#[tokio::test]
async fn create_external_worker_step_preserves_declared_models_without_discovery() {
    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let declared = ModelCard::new("proxied-ant").with_provider(ProviderType::Anthropic);

    let mut spec = WorkerSpec::new("http://proxy.internal:8080");
    spec.runtime_type = RuntimeType::External;
    spec.models = WorkerModels::Single(Box::new(declared.clone()));
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::External);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateExternalWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = &ctx.data.actual_workers.as_ref().unwrap()[0];
    assert!(!worker.metadata().is_wildcard());
    assert_eq!(worker.models(), vec![declared]);
    assert_eq!(
        worker.provider_for_model("proxied-ant"),
        Some(&ProviderType::Anthropic)
    );
    assert!(worker.supports_model("proxied-ant"));
    assert!(!worker.supports_model("other-provider-model"));

    let mut wildcard_spec = WorkerSpec::new("http://wildcard.internal:8080");
    wildcard_spec.runtime_type = RuntimeType::External;
    let mut wildcard_data = create_worker_workflow_data(
        wildcard_spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    wildcard_data.worker_kind = Some(WorkerKind::External);
    let mut wildcard_ctx = WorkflowContext::new(WorkflowInstanceId::new(), wildcard_data);
    assert_eq!(
        CreateExternalWorkersStep
            .execute(&mut wildcard_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );
    let wildcard_worker = &wildcard_ctx.data.actual_workers.as_ref().unwrap()[0];
    assert!(wildcard_worker.metadata().is_wildcard());
    assert!(wildcard_worker.models().is_empty());

    let discovered = vec![ModelCard::new("discovered-m").with_provider(ProviderType::OpenAI)];
    let mut keyed_spec = WorkerSpec::new("http://keyed.internal:8080");
    keyed_spec.runtime_type = RuntimeType::External;
    keyed_spec.api_key = Some("secret".to_owned());
    keyed_spec.models = WorkerModels::Single(Box::new(ModelCard::new("declared-ignored")));
    let mut keyed_data = create_worker_workflow_data(
        keyed_spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Api,
    );
    keyed_data.worker_kind = Some(WorkerKind::External);
    keyed_data.model_cards = discovered.clone();
    let mut keyed_ctx = WorkflowContext::new(WorkflowInstanceId::new(), keyed_data);
    assert_eq!(
        CreateExternalWorkersStep
            .execute(&mut keyed_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );
    let keyed_worker = &keyed_ctx.data.actual_workers.as_ref().unwrap()[0];
    assert_eq!(keyed_worker.models(), discovered);
}

#[cfg(any(feature = "provider-anthropic", feature = "provider-openai"))]
async fn register_via_workflow(spec: WorkerSpec, registry: Arc<WorkerRegistry>) -> Arc<dyn Worker> {
    use smg_worker::workflow::WORKER_REGISTRATION_WORKFLOW;
    use wfaas::{WorkflowEngine, WorkflowId, WorkflowStatus};

    use crate::workflow::create_worker_registration_workflow;

    let url = spec.url.clone();
    let config = RouterConfig::default();
    let host = app_context_for_tests(config.clone(), Arc::clone(&registry));
    let engine = WorkflowEngine::new();
    engine
        .register_workflow(create_worker_registration_workflow(&config))
        .unwrap();
    let id = engine
        .start_workflow(
            WorkflowId::new(WORKER_REGISTRATION_WORKFLOW),
            create_worker_workflow_data(
                spec,
                WorkerRegistrationMode::Upsert,
                host,
                WorkerJobAsker::Api,
            ),
        )
        .await
        .unwrap();
    let state = engine
        .wait_for_terminal_state(id, &url, Duration::from_secs(30))
        .await
        .unwrap();
    assert_eq!(state.status, WorkflowStatus::Completed);
    registry.get_by_url(&url).unwrap()
}

#[cfg(any(feature = "provider-anthropic", feature = "provider-openai"))]
async fn start_recording_proxy() -> (
    String,
    Arc<std::sync::Mutex<Vec<Vec<String>>>>,
    tokio::task::JoinHandle<()>,
) {
    use axum::{http::HeaderMap, routing::get, Json, Router};
    use tokio::net::TcpListener;

    let seen = Arc::new(std::sync::Mutex::new(Vec::<Vec<String>>::new()));
    let app = Router::new().route(
        "/proxy/v1/models",
        get({
            let seen = Arc::clone(&seen);
            move |headers: HeaderMap| {
                let seen = Arc::clone(&seen);
                async move {
                    let creds: Vec<String> = ["authorization", "x-api-key", "x-goog-api-key"]
                        .into_iter()
                        .filter_map(|name| {
                            headers
                                .get(name)
                                .and_then(|v| v.to_str().ok())
                                .map(|v| format!("{name}={v}"))
                        })
                        .collect();
                    seen.lock().unwrap().push(creds);
                    Json(serde_json::json!({"data": []}))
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
    (format!("http://{addr}/proxy"), seen, server)
}

#[cfg(feature = "provider-anthropic")]
#[tokio::test]
async fn keyless_external_workflow_keeps_declared_cards_and_blocks_other_provider_selection() {
    use axum::http::{header::AUTHORIZATION, HeaderMap, HeaderValue, StatusCode};
    use smg_external_router::known;

    use crate::routers::common::worker_selection::{SelectWorkerRequest, WorkerSelector};

    let (proxy_url, seen, server) = start_recording_proxy().await;
    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": proxy_url,
        "runtime_type": "external",
        "models": [{"id": "proxied-ant", "provider": "anthropic"}],
    }))
    .unwrap();
    let registry = Arc::new(WorkerRegistry::new());
    let worker = register_via_workflow(spec, Arc::clone(&registry)).await;

    assert!(!worker.metadata().is_wildcard());
    assert_eq!(
        worker.models(),
        vec![ModelCard::new("proxied-ant").with_provider(ProviderType::Anthropic)]
    );
    assert_eq!(
        worker.provider_for_model("proxied-ant"),
        Some(&ProviderType::Anthropic)
    );
    assert!(seen.lock().unwrap().is_empty());

    let selector = WorkerSelector::new(&registry);
    let matched = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "proxied-ant",
            router: Some(known::ANTHROPIC),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(matched.url(), proxy_url);

    let mut other_headers = HeaderMap::new();
    other_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-other-provider-secret"),
    );
    let refused = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "other-provider-model",
            headers: Some(&other_headers),
            router: Some(known::GEMINI),
            ..Default::default()
        })
        .await
        .expect_err("other provider selection must not match card-scoped proxy");
    server.abort();

    assert_eq!(refused.status(), StatusCode::NOT_FOUND);
    assert!(
        seen.lock().unwrap().is_empty(),
        "other provider credentials must not reach the card-scoped proxy"
    );
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn keyless_openai_card_workflow_blocks_anthropic_selection_and_credentials() {
    use axum::http::{header::AUTHORIZATION, HeaderMap, HeaderValue, StatusCode};
    use smg_external_router::known;

    use crate::routers::common::worker_selection::{SelectWorkerRequest, WorkerSelector};

    let (proxy_url, seen, server) = start_recording_proxy().await;
    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": proxy_url,
        "runtime_type": "external",
        "models": [{"id": "proxied-gpt", "provider": "openai"}],
    }))
    .unwrap();
    let registry = Arc::new(WorkerRegistry::new());
    let worker = register_via_workflow(spec, Arc::clone(&registry)).await;

    assert!(!worker.metadata().is_wildcard());
    assert_eq!(
        worker.provider_for_model("proxied-gpt"),
        Some(&ProviderType::OpenAI)
    );
    assert!(seen.lock().unwrap().is_empty());

    let mut ant_headers = HeaderMap::new();
    ant_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-ant-secret"),
    );
    let refused = WorkerSelector::new(&registry)
        .select_worker(&SelectWorkerRequest {
            model_id: "other-ant-model",
            headers: Some(&ant_headers),
            router: Some(known::ANTHROPIC),
            ..Default::default()
        })
        .await
        .expect_err("anthropic selection must not match openai card-scoped proxy");
    server.abort();

    assert_eq!(refused.status(), StatusCode::NOT_FOUND);
    assert!(
        seen.lock().unwrap().is_empty(),
        "anthropic caller credentials must not reach the openai card-scoped proxy"
    );
}
