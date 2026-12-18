use super::*;
use crate::{routers::grpc::backend_client::BackendConnector, server::http_client};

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

#[tokio::test]
async fn create_external_worker_step_matches_provider_of_classification() {
    use openai_protocol::worker::{ProviderType, WorkerSpec};
    use smg_worker::jobs::{WorkerJobAsker, WorkerRegistrationMode};
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests, config::RouterConfig,
        routers::common::snapshot::WorkerRegistry, workflow::create_worker_workflow_data,
    };

    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    for (url, configured, expected) in [
        (
            "https://api.openai.com/?label=anthropic",
            None,
            Some(ProviderType::OpenAI),
        ),
        (
            "https://api.anthropic.com",
            None,
            Some(ProviderType::Anthropic),
        ),
        ("https://api.x.ai", None, Some(ProviderType::XAI)),
        (
            "https://generativelanguage.googleapis.com",
            None,
            Some(ProviderType::Gemini),
        ),
        ("https://proxy.internal/anthropic", None, None),
        ("https://api.minimax.ai", None, None),
        (
            "https://proxy.internal/anthropic",
            Some(ProviderType::Anthropic),
            Some(ProviderType::Anthropic),
        ),
    ] {
        let mut spec = WorkerSpec::new(url);
        spec.runtime_type = RuntimeType::External;
        spec.provider = configured;
        let mut data = create_worker_workflow_data(
            spec,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&app_ctx),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::External);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        CreateExternalWorkersStep
            .execute(&mut ctx)
            .await
            .expect("create external worker");
        let built = ctx
            .data
            .actual_workers
            .as_ref()
            .and_then(|workers| workers.first())
            .expect("worker built");
        assert_eq!(built.default_provider(), expected.as_ref(), "{url}");
    }
}

#[tokio::test]
async fn keyless_registration_keeps_configured_cards_instead_of_unroutable_wildcard() {
    use openai_protocol::worker::{ProviderType, WorkerSpec};
    use smg_external_router::known;
    use smg_worker::jobs::{WorkerJobAsker, WorkerRegistrationMode};
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        routers::{common::snapshot::WorkerRegistry, provider_support},
        workflow::{create_worker_workflow_data, steps::DiscoverModelsStep},
    };

    let openai_only: Vec<_> = known::all()
        .into_iter()
        .map(|mut spec| {
            spec.compiled = spec.backend == "openai";
            spec
        })
        .collect();

    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "https://proxy.internal",
        "runtime_type": "external",
        "provider": "anthropic",
        "models": [{"id": "gpt-4o", "provider": "openai"}],
    }))
    .expect("worker spec");
    assert_eq!(
        provider_support::missing_router_among(&spec, &openai_only),
        None
    );

    let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        app_ctx,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::External);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    DiscoverModelsStep
        .execute(&mut ctx)
        .await
        .expect("discover models");
    CreateExternalWorkersStep
        .execute(&mut ctx)
        .await
        .expect("create external worker");

    let built = ctx
        .data
        .actual_workers
        .as_ref()
        .and_then(|workers| workers.first())
        .expect("worker built");
    assert!(!built.metadata().is_wildcard());
    assert!(built.supports_model("gpt-4o"));
    assert!(!built.supports_model("claude-3-5-sonnet"));
    assert_eq!(
        built.provider_for_model("gpt-4o"),
        Some(&ProviderType::OpenAI)
    );
    assert_eq!(
        provider_support::missing_router_among(&built.metadata().spec, &openai_only),
        None
    );
}
