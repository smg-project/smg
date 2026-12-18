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
        provider: None,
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

#[cfg(feature = "provider-anthropic")]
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

#[cfg(feature = "provider-anthropic")]
async fn start_recording_proxy() -> (
    String,
    Arc<std::sync::Mutex<Vec<Vec<String>>>>,
    tokio::task::JoinHandle<()>,
) {
    use axum::{http::HeaderMap, Json, Router};
    use tokio::net::TcpListener;

    let seen = Arc::new(std::sync::Mutex::new(Vec::<Vec<String>>::new()));
    let app = Router::new().fallback({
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
    });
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
async fn keyless_external_workflow_preserves_declared_cards_and_inherited_provider() {
    use smg_external_router::{ids, known, spec_for_provider};

    use crate::routers::common::worker_selection::{SelectWorkerRequest, WorkerSelector};

    let (proxy_url, seen, server) = start_recording_proxy().await;
    let registry = Arc::new(WorkerRegistry::new());

    // 1. Per-card provider on a generic proxy URL.
    let card_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": proxy_url,
        "runtime_type": "external",
        "models": [{"id": "proxied-ant", "provider": "anthropic"}],
    }))
    .unwrap();
    let card_worker = register_via_workflow(card_spec, Arc::clone(&registry)).await;
    assert!(!card_worker.metadata().is_wildcard());
    assert_eq!(
        card_worker.models(),
        vec![ModelCard::new("proxied-ant").with_provider(ProviderType::Anthropic)]
    );
    assert_eq!(
        card_worker.provider_for_model("proxied-ant"),
        Some(&ProviderType::Anthropic)
    );
    assert!(card_worker.supports_model("proxied-ant"));
    assert!(!card_worker.supports_model("other-provider-model"));
    assert_eq!(
        spec_for_provider(card_worker.provider_for_model("proxied-ant")).map(|s| s.router_id),
        Some(ids::ANTHROPIC)
    );

    // 2. Worker-level provider inherited by a providerless declared card.
    let inherited_url = format!("{proxy_url}-inherited");
    let inherited_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": inherited_url,
        "runtime_type": "external",
        "provider": "anthropic",
        "models": [{"id": "inherited-ant"}],
    }))
    .unwrap();
    let inherited_worker = register_via_workflow(inherited_spec, Arc::clone(&registry)).await;
    assert!(!inherited_worker.metadata().is_wildcard());
    assert_eq!(
        inherited_worker.default_provider(),
        Some(&ProviderType::Anthropic)
    );
    assert_eq!(
        inherited_worker.provider_for_model("inherited-ant"),
        Some(&ProviderType::Anthropic)
    );
    assert_eq!(
        spec_for_provider(inherited_worker.provider_for_model("inherited-ant"))
            .map(|s| s.router_id),
        Some(ids::ANTHROPIC)
    );

    let selector = WorkerSelector::new(&registry);
    let picked_card = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "proxied-ant",
            router: Some(known::ANTHROPIC),
            ..Default::default()
        })
        .await
        .expect("generic proxy with anthropic card stays selectable alongside provider workers");
    assert_eq!(picked_card.url(), proxy_url);

    // 3. Keyless wildcard keeps its worker-level provider and remains wildcard.
    let wildcard_url = format!("{proxy_url}-wildcard");
    let wildcard_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": wildcard_url,
        "runtime_type": "external",
        "provider": "anthropic",
    }))
    .unwrap();
    let wildcard_worker = register_via_workflow(wildcard_spec, Arc::clone(&registry)).await;
    assert!(wildcard_worker.metadata().is_wildcard());
    assert!(wildcard_worker.models().is_empty());
    assert_eq!(
        wildcard_worker.default_provider(),
        Some(&ProviderType::Anthropic)
    );

    wildcard_worker.increment_load();
    let picked_over_wildcard = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "proxied-ant",
            router: Some(known::ANTHROPIC),
            ..Default::default()
        })
        .await
        .expect("card proxy remains eligible beside an Anthropic wildcard");
    assert_eq!(picked_over_wildcard.url(), proxy_url);

    server.abort();
    assert!(seen.lock().unwrap().is_empty());
}

#[cfg(all(feature = "provider-anthropic", feature = "provider-openai"))]
#[tokio::test]
async fn keyless_spec_provider_workers_isolate_overlap_and_openai_miss_refresh() {
    use axum::http::{header::AUTHORIZATION, HeaderMap, HeaderValue, StatusCode};
    use smg_external_router::known;

    use crate::routers::common::worker_selection::{SelectWorkerRequest, WorkerSelector};

    let (ant_url, ant_seen, ant_server) = start_recording_proxy().await;
    let (openai_url, openai_seen, openai_server) = start_recording_proxy().await;
    let registry = Arc::new(WorkerRegistry::new());

    let ant_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": ant_url,
        "runtime_type": "external",
        "provider": "anthropic",
        "models": [
            {"id": "shared-model"},
            {"id": "override-gpt", "provider": "openai"},
        ],
    }))
    .unwrap();
    let ant_worker = register_via_workflow(ant_spec, Arc::clone(&registry)).await;
    assert_eq!(
        ant_worker.provider_for_model("shared-model"),
        Some(&ProviderType::Anthropic)
    );
    assert_eq!(
        ant_worker.provider_for_model("override-gpt"),
        Some(&ProviderType::OpenAI)
    );

    let openai_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": openai_url,
        "runtime_type": "external",
        "provider": "openai",
        "models": [{"id": "shared-model"}],
    }))
    .unwrap();
    let openai_worker = register_via_workflow(openai_spec, Arc::clone(&registry)).await;
    for _ in 0..4 {
        ant_worker.increment_load();
    }

    let selector = WorkerSelector::new(&registry);
    let picked_ant = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "shared-model",
            router: Some(known::ANTHROPIC),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(picked_ant.url(), ant_url);

    let picked_openai = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "shared-model",
            router: Some(known::OPENAI),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(picked_openai.url(), openai_worker.url());

    let picked_override = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "override-gpt",
            router: Some(known::OPENAI),
            ..Default::default()
        })
        .await
        .expect("per-card OpenAI override on an Anthropic worker must stay selectable");
    assert_eq!(picked_override.url(), ant_url);

    let mut openai_headers = HeaderMap::new();
    openai_headers.insert(
        AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-openai-secret"),
    );
    let miss = selector
        .select_worker(&SelectWorkerRequest {
            model_id: "missing-openai-model",
            headers: Some(&openai_headers),
            router: Some(known::OPENAI),
            ..Default::default()
        })
        .await
        .expect_err("unknown OpenAI model must miss");
    ant_server.abort();
    openai_server.abort();

    assert_eq!(miss.status(), StatusCode::NOT_FOUND);
    assert!(
        ant_seen.lock().unwrap().is_empty(),
        "OpenAI miss must not forward caller credentials to an Anthropic-provider proxy"
    );
    assert_eq!(
        *openai_seen.lock().unwrap(),
        vec![vec!["authorization=Bearer caller-openai-secret".to_owned()]]
    );
}

#[tokio::test]
async fn create_external_worker_step_preserves_provider_of_config_and_card_precedence() {
    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));

    // URL-derived provider (no explicit spec.provider, providerless card).
    let mut url_spec = WorkerSpec::new("https://api.anthropic.com");
    url_spec.runtime_type = RuntimeType::External;
    let mut url_data = create_worker_workflow_data(
        url_spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_ctx),
        WorkerJobAsker::Api,
    );
    url_data.worker_kind = Some(WorkerKind::External);
    url_data.model_cards = vec![
        ModelCard::new("url-inherited-ant"),
        ModelCard::new("card-override-gpt").with_provider(ProviderType::OpenAI),
    ];
    let mut url_ctx = WorkflowContext::new(WorkflowInstanceId::new(), url_data);
    assert_eq!(
        CreateExternalWorkersStep
            .execute(&mut url_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );
    let url_worker = &url_ctx.data.actual_workers.as_ref().unwrap()[0];
    assert_eq!(
        url_worker.default_provider(),
        Some(&ProviderType::Anthropic)
    );
    assert_eq!(
        url_worker.provider_for_model("url-inherited-ant"),
        Some(&ProviderType::Anthropic)
    );
    assert_eq!(
        url_worker.provider_for_model("card-override-gpt"),
        Some(&ProviderType::OpenAI)
    );

    // Explicit spec.provider overrides URL host, and empty data.model_cards stays wildcard
    // (DiscoverModelsStep is the sole owner of populating model_cards).
    let mut explicit_spec = WorkerSpec::new("https://api.openai.com");
    explicit_spec.runtime_type = RuntimeType::External;
    explicit_spec.provider = Some(ProviderType::Anthropic);
    explicit_spec.models = WorkerModels::Single(Box::new(ModelCard::new("not-populated")));
    let mut explicit_data = create_worker_workflow_data(
        explicit_spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Api,
    );
    explicit_data.worker_kind = Some(WorkerKind::External);
    let mut explicit_ctx = WorkflowContext::new(WorkflowInstanceId::new(), explicit_data);
    assert_eq!(
        CreateExternalWorkersStep
            .execute(&mut explicit_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );
    let explicit_worker = &explicit_ctx.data.actual_workers.as_ref().unwrap()[0];
    assert_eq!(
        explicit_worker.default_provider(),
        Some(&ProviderType::Anthropic)
    );
    assert!(explicit_worker.metadata().is_wildcard());
}
