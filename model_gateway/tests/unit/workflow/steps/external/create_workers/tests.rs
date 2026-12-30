use super::*;
use crate::{routers::grpc::backend_client::BackendConnector, server::http_client};

fn parts<'a>(
    cards: &'a [ModelCard],
    labels: &'a HashMap<String, String>,
    client: &Arc<reqwest::Client>,
) -> ExternalWorkerParts<'a> {
    ExternalWorkerParts {
        url: "https://api.example.com",
        engine_connector: BackendConnector::shared(),
        model_cards: cards,
        discovered_models: false,
        declared_models: &openai_protocol::worker::WorkerModels::Wildcard,
        kept_mark: None,
        provider: None,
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
async fn create_external_workers_step_carries_configured_and_url_providers() {
    use openai_protocol::worker::{ProviderType, WorkerSpec};
    use smg_worker::jobs::WorkerJobAsker;
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        routers::common::snapshot::WorkerRegistry,
        workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data},
    };

    let cases = [
        (
            "http://internal-proxy:8000",
            Some(ProviderType::XAI),
            Some(ProviderType::XAI),
        ),
        ("https://api.x.ai", None, Some(ProviderType::XAI)),
        ("https://x.ai", None, Some(ProviderType::XAI)),
        ("https://api.box.ai", None, None),
        ("https://helix.ai", None, None),
        ("api.openai.com", None, Some(ProviderType::OpenAI)),
        ("http://internal-proxy:8000", None, None),
    ];

    for (url, configured, expected) in cases {
        let app_ctx =
            app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
        let mut spec = WorkerSpec::new(url);
        spec.runtime_type = RuntimeType::External;
        spec.provider = configured;
        let mut data = create_worker_workflow_data(
            spec,
            WorkerRegistrationMode::Upsert,
            app_ctx,
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::External);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

        assert_eq!(
            CreateExternalWorkersStep
                .execute(&mut ctx)
                .await
                .expect("create external worker"),
            StepResult::Success
        );
        let worker = &ctx.data.actual_workers.as_ref().expect("workers")[0];
        assert_eq!(
            worker.metadata().spec.provider,
            expected,
            "unexpected spec.provider for {url}"
        );
        assert_eq!(
            worker.default_provider(),
            expected.as_ref(),
            "unexpected default_provider for {url}"
        );
    }
}

#[tokio::test]
async fn create_external_workers_step_preserves_configured_models_when_discovery_is_empty() {
    use openai_protocol::worker::{ProviderType, WorkerSpec};
    use smg_worker::jobs::WorkerJobAsker;
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        routers::common::snapshot::WorkerRegistry,
        workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data},
    };

    let run = |spec: WorkerSpec, discovered: Vec<ModelCard>| async move {
        let app_ctx =
            app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
        let mut data = create_worker_workflow_data(
            spec,
            WorkerRegistrationMode::Upsert,
            app_ctx,
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::External);
        data.model_cards = discovered;
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            CreateExternalWorkersStep
                .execute(&mut ctx)
                .await
                .expect("create external worker"),
            StepResult::Success
        );
        Arc::clone(&ctx.data.actual_workers.as_ref().expect("workers")[0])
    };

    let mut configured = WorkerSpec::new("http://internal-proxy:8000");
    configured.runtime_type = RuntimeType::External;
    configured.provider = Some(ProviderType::XAI);
    configured.models = vec![
        ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI),
        ModelCard::new("grok-3"),
    ]
    .into();
    let kept = run(configured.clone(), vec![]).await;
    assert!(
        !kept.metadata().is_wildcard(),
        "configured cards must survive skipped discovery"
    );
    assert!(!kept.metadata().has_discovered_models());
    assert_eq!(
        kept.metadata().model_ids().collect::<Vec<_>>(),
        ["gpt-4o", "grok-3"]
    );
    assert_eq!(
        kept.effective_provider_for_model("gpt-4o"),
        Some(ProviderType::OpenAI)
    );
    assert_eq!(
        kept.effective_provider_for_model("grok-3"),
        Some(ProviderType::XAI)
    );

    let mut empty = WorkerSpec::new("http://internal-proxy:8000");
    empty.runtime_type = RuntimeType::External;
    empty.provider = Some(ProviderType::XAI);
    let wildcard = run(empty, vec![]).await;
    assert!(
        wildcard.metadata().is_wildcard(),
        "worker becomes wildcard only when neither discovery nor config lists models"
    );
    assert!(!wildcard.metadata().has_discovered_models());

    let discovered = run(
        configured,
        vec![ModelCard::new("discovered-only").with_provider(ProviderType::XAI)],
    )
    .await;
    assert!(discovered.metadata().has_discovered_models());
    assert_eq!(
        discovered.metadata().model_ids().collect::<Vec<_>>(),
        ["discovered-only"]
    );
}

#[tokio::test]
async fn create_external_workers_preserves_declared_openai_provider_with_and_without_discovery() {
    use openai_protocol::worker::{ProviderType, WorkerSpec};
    use smg_worker::{jobs::WorkerJobAsker, labels::DECLARED_PROVIDER_LABEL};
    use wfaas::WorkflowInstanceId;

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        routers::common::snapshot::WorkerRegistry,
        workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data},
    };

    let run = |registry: Arc<WorkerRegistry>,
               mode: WorkerRegistrationMode,
               spec: WorkerSpec,
               discovered: Vec<ModelCard>| async move {
        let app_ctx = app_context_for_tests(RouterConfig::default(), registry);
        let mut data = create_worker_workflow_data(spec, mode, app_ctx, WorkerJobAsker::Api);
        data.worker_kind = Some(WorkerKind::External);
        data.model_cards = discovered;
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        assert_eq!(
            CreateExternalWorkersStep
                .execute(&mut ctx)
                .await
                .expect("create external worker"),
            StepResult::Success
        );
        Arc::clone(&ctx.data.actual_workers.as_ref().expect("workers")[0])
    };

    let mut declared = WorkerSpec::new("https://proxy.googleapis.com");
    declared.runtime_type = RuntimeType::External;
    declared.provider = Some(ProviderType::Gemini);
    declared.models = vec![ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI)].into();

    let found = vec![
        ModelCard::new("gpt-4o").with_provider(ProviderType::OpenAI),
        ModelCard::new("grok-3").with_provider(ProviderType::XAI),
        ModelCard::new("llama-3"),
    ];

    let without_discovery = run(
        Arc::new(WorkerRegistry::new()),
        WorkerRegistrationMode::Upsert,
        declared.clone(),
        vec![],
    )
    .await;
    let with_discovery = run(
        Arc::new(WorkerRegistry::new()),
        WorkerRegistrationMode::Upsert,
        declared,
        found.clone(),
    )
    .await;

    let mut undeclared = WorkerSpec::new("https://proxy.googleapis.com");
    undeclared.runtime_type = RuntimeType::External;
    undeclared.provider = Some(ProviderType::Gemini);
    let registry = Arc::new(WorkerRegistry::new());
    let discovered_only = run(
        Arc::clone(&registry),
        WorkerRegistrationMode::Upsert,
        undeclared,
        found,
    )
    .await;
    let id = registry
        .register(Arc::clone(&discovered_only))
        .expect("register discovered worker");
    let replace = || WorkerRegistrationMode::ReplaceById {
        worker_id: id.as_str().to_owned(),
        expected_revision: discovered_only.revision(),
    };
    let echoed = (*discovered_only.metadata().spec).clone();
    let echoed_put = run(Arc::clone(&registry), replace(), echoed.clone(), vec![]).await;
    let mut without_mark = echoed;
    without_mark.labels.remove(DECLARED_PROVIDER_LABEL);
    let unmarked_put = run(registry, replace(), without_mark, vec![]).await;

    let mut wrong = Vec::new();
    for (case, worker, model, expected) in [
        (
            "configured without discovery",
            &without_discovery,
            "gpt-4o",
            ProviderType::OpenAI,
        ),
        (
            "configured with discovery (matching)",
            &with_discovery,
            "gpt-4o",
            ProviderType::OpenAI,
        ),
        (
            "configured with discovery (other inferred)",
            &with_discovery,
            "grok-3",
            ProviderType::Gemini,
        ),
        (
            "configured with discovery (untagged)",
            &with_discovery,
            "llama-3",
            ProviderType::Gemini,
        ),
        (
            "undeclared with discovery",
            &discovered_only,
            "gpt-4o",
            ProviderType::Gemini,
        ),
        (
            "PUT echoing mark without discovery",
            &echoed_put,
            "gpt-4o",
            ProviderType::Gemini,
        ),
        (
            "PUT omitting mark declares anew",
            &unmarked_put,
            "gpt-4o",
            ProviderType::OpenAI,
        ),
    ] {
        let got = worker.metadata().declared_provider_for_model(model);
        if got != Some(&expected) {
            wrong.push(format!("{case} ({model}): {got:?}, not {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
