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

#[test]
fn build_external_worker_preserves_declared_provider_and_leaves_unset_none() {
    let client = Arc::new(http_client());
    let labels = HashMap::new();

    for (url, configured) in [
        (
            "https://anthropic-proxy.internal",
            Some(ProviderType::OpenAI),
        ),
        ("https://proxy.internal", Some(ProviderType::Anthropic)),
        ("https://api.example.com", None),
    ] {
        let mut p = parts(&[], &labels, &client);
        p.url = url;
        p.provider = configured.as_ref();
        let worker = build_external_worker(p);
        assert_eq!(worker.default_provider(), configured.as_ref(), "{url}");
    }
}

#[cfg(feature = "provider-openai")]
#[tokio::test]
async fn create_external_workers_step_preserves_declared_provider_for_chat_auth() {
    use std::sync::Mutex;

    use axum::{
        http::{header::CONTENT_TYPE, HeaderMap, HeaderValue, StatusCode},
        routing::any,
        Router,
    };
    use openai_protocol::chat::ChatCompletionRequest;
    use smg_external_router::known;
    use smg_mcp::{McpConfig, McpOrchestrator};
    use smg_worker::jobs::{WorkerJobAsker, WorkerRegistrationMode};
    use tokio::net::TcpListener;
    use wfaas::{WorkflowContext, WorkflowInstanceId};

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        middleware::{RouteRequestMeta, TenantKey},
        routers::{common::snapshot::WorkerRegistry, external::ExternalRouterAdapter},
        workflow::create_worker_workflow_data,
    };

    let recorded = Arc::new(Mutex::new(Vec::<HeaderMap>::new()));
    let seen = Arc::clone(&recorded);
    let app = Router::new().fallback(any(move |headers: HeaderMap| {
        let seen = Arc::clone(&seen);
        async move {
            seen.lock().expect("recorder").push(headers);
            (
                StatusCode::OK,
                [(CONTENT_TYPE, "application/json")],
                r#"{"object":"chat.completion"}"#,
            )
        }
    }));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("loopback port");
    let addr = listener.local_addr().expect("bound addr");
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only loopback stub aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.expect("stub serves");
    });

    let register_and_chat =
        |path: &str, provider: Option<ProviderType>, api_key: &str, headers: Option<HeaderMap>| {
            let recorded = Arc::clone(&recorded);
            let url = format!("http://{addr}{path}");
            let api_key = api_key.to_string();
            async move {
                let registry = Arc::new(WorkerRegistry::new());
                let app_ctx = app_context_for_tests(RouterConfig::default(), Arc::clone(&registry));
                let _ = app_ctx.mcp_orchestrator.set(Arc::new(
                    McpOrchestrator::new(McpConfig::default())
                        .await
                        .expect("orchestrator"),
                ));

                let mut spec = WorkerSpec::new(url);
                spec.runtime_type = RuntimeType::External;
                spec.provider = provider;
                spec.api_key = Some(api_key);

                let mut data = create_worker_workflow_data(
                    spec,
                    WorkerRegistrationMode::Upsert,
                    Arc::clone(&app_ctx),
                    WorkerJobAsker::Api,
                );
                data.worker_kind = Some(WorkerKind::External);
                let mut wf_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
                CreateExternalWorkersStep
                    .execute(&mut wf_ctx)
                    .await
                    .expect("step succeeds");

                let worker = wf_ctx
                    .data
                    .actual_workers
                    .expect("actual workers")
                    .pop()
                    .expect("one worker");
                registry.register(Arc::clone(&worker));

                let router = ExternalRouterAdapter::mount(known::OPENAI, &app_ctx)
                    .await
                    .expect("mount router");
                let body: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                }))
                .expect("chat request");
                let tenant = RouteRequestMeta::new(TenantKey::from("t"));
                let response = router
                    .route_chat(headers.as_ref(), &tenant, Arc::new(body), "m")
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
                let sent = recorded
                    .lock()
                    .expect("recorder")
                    .pop()
                    .expect("recorded headers");
                (worker, sent)
            }
        };

    let mut conflicting = HeaderMap::new();
    conflicting.insert("x-api-key", HeaderValue::from_static("caller-x-key"));
    conflicting.insert(
        "authorization",
        HeaderValue::from_static("Bearer caller-bearer"),
    );
    let (openai_worker, sent) = register_and_chat(
        "/anthropic",
        Some(ProviderType::OpenAI),
        "worker-key",
        Some(conflicting),
    )
    .await;
    assert_eq!(
        sent.get("authorization").and_then(|v| v.to_str().ok()),
        Some("Bearer caller-bearer"),
        "explicit OpenAI worker on an anthropic-named proxy must keep Authorization"
    );
    assert_eq!(sent.get("x-api-key").and_then(|v| v.to_str().ok()), None);
    assert_eq!(
        sent.get("anthropic-version").and_then(|v| v.to_str().ok()),
        None
    );
    assert_eq!(
        openai_worker.default_provider(),
        Some(&ProviderType::OpenAI)
    );

    let (anthropic_worker, sent) =
        register_and_chat("/proxy", Some(ProviderType::Anthropic), "proxy-key", None).await;
    assert_eq!(
        sent.get("x-api-key").and_then(|v| v.to_str().ok()),
        Some("proxy-key")
    );
    assert_eq!(
        sent.get("anthropic-version").and_then(|v| v.to_str().ok()),
        Some("2023-06-01")
    );
    assert_eq!(
        sent.get("authorization").and_then(|v| v.to_str().ok()),
        None
    );
    assert_eq!(
        anthropic_worker.default_provider(),
        Some(&ProviderType::Anthropic)
    );

    let (plain_worker, sent) = register_and_chat("/plain", None, "generic-key", None).await;
    assert_eq!(
        sent.get("authorization").and_then(|v| v.to_str().ok()),
        Some("Bearer generic-key")
    );
    assert_eq!(plain_worker.default_provider(), None);

    server.abort();
}
