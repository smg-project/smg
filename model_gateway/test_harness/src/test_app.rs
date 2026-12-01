use std::{
    net::SocketAddr,
    sync::{Arc, OnceLock},
};

use axum::Router;
use llm_tokenizer::registry::TokenizerRegistry;
use openai_protocol::model_card::ModelCard;
use reqwest::Client;
use smg::{
    app_context::{AppContext, AppContextBuilder},
    config::RouterConfig,
    middleware::{AuthConfig, TokenBucket},
    policies::PolicyRegistry,
    routers::{
        common::snapshot::{WorkerMonitor, WorkerRegistry},
        grpc::backend_client::BasicWorkerBuilder,
        RouterTrait,
    },
    server::{build_app, build_apps, health, AppState, GatewayApps},
};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use smg_mcp::{McpConfig, McpOrchestrator};
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};

/// Create a test Axum application using the actual server's build_app function
#[expect(
    clippy::unwrap_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub fn create_test_app(
    router: Arc<dyn RouterTrait>,
    client: Client,
    router_config: &RouterConfig,
) -> Router {
    // Initialize rate limiter
    let rate_limiter = match router_config.max_concurrent_requests {
        n if n <= 0 => None,
        n => {
            let rate_limit_tokens = router_config
                .rate_limit_tokens_per_second
                .filter(|&t| t > 0)
                .unwrap_or(0);
            Some(Arc::new(TokenBucket::new(
                n as usize,
                rate_limit_tokens as usize,
            )))
        }
    };

    // Initialize registries
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::new(router_config.policy.clone()));

    // Initialize storage backends
    let response_storage = Arc::new(MemoryResponseStorage::new());
    let conversation_storage = Arc::new(MemoryConversationStorage::new());
    let conversation_item_storage = Arc::new(MemoryConversationItemStorage::new());

    // Initialize the worker monitor with the same interval the
    // production builder uses so tests exercise the real polling
    // cadence.
    let worker_monitor = Some(Arc::new(WorkerMonitor::new(
        worker_registry.clone(),
        policy_registry.clone(),
        router_config.load_monitor_interval_secs,
        router_config.engine_metrics,
        router_config.disable_load_monitoring,
    )));

    // Create empty OnceLock for worker job queue and workflow engines
    let worker_job_queue = Arc::new(OnceLock::new());
    let workflow_engines = Arc::new(OnceLock::new());

    // Create AppContext using builder pattern
    let app_context = Arc::new(
        AppContext::builder()
            .router_config(router_config.clone())
            .client(client)
            .rate_limiter(rate_limiter)
            .tokenizer_registry(Arc::new(TokenizerRegistry::new())) // tokenizer
            .reasoning_parser_factory(None) // reasoning_parser_factory
            .tool_parser_factory(None) // tool_parser_factory
            .worker_registry(worker_registry)
            .policy_registry(policy_registry)
            .response_storage(response_storage)
            .conversation_storage(conversation_storage)
            .conversation_item_storage(conversation_item_storage)
            .worker_monitor(worker_monitor)
            .worker_job_queue(worker_job_queue)
            .workflow_engines(workflow_engines)
            .build()
            .unwrap(),
    );

    // Mirror production wiring: start the WorkerMonitor event loop so
    // tests that depend on event-driven group reconciliation exercise
    // the real code path instead of an inert monitor.
    if let Some(monitor) = &app_context.worker_monitor {
        monitor.start_event_loop();
    }

    // Create AppState with the test router and context
    let app_state = Arc::new(AppState {
        router,
        probe_state: start_probe_state(&app_context),
        context: app_context,
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });

    // Configure request ID headers (use defaults if not specified)
    let request_id_headers = router_config.request_id_headers.clone().unwrap_or_else(|| {
        vec![
            "x-request-id".to_string(),
            "x-correlation-id".to_string(),
            "x-trace-id".to_string(),
            "request-id".to_string(),
        ]
    });

    let serving_auth_config = AuthConfig::with_tenant_keys(
        router_config.api_key.clone(),
        &router_config.tenant_api_keys,
    );
    let admin_auth_config = AuthConfig::new(router_config.api_key.clone());

    // Use the actual server's build_app function
    #[expect(
        clippy::expect_used,
        reason = "test helper assumes router config is already validated"
    )]
    build_app(
        app_state,
        serving_auth_config,
        admin_auth_config,
        None, // No control plane auth for tests
        router_config.max_payload_size,
        request_id_headers,
        router_config.cors_allowed_origins.clone(),
    )
    .expect("valid tenant resolution config")
}

/// Mirror production wiring: cached probe state plus its readiness
/// maintainer, so `/readiness` reflects worker registry state in tests.
/// The initial snapshot is computed synchronously, so workers registered
/// before app creation are visible immediately; later mutations arrive via
/// the registry event subscription. Must be called from a tokio runtime.
fn start_probe_state(app_context: &Arc<AppContext>) -> Arc<health::ProbeState> {
    let probe_state = health::ProbeState::new(app_context.inflight_tracker.clone());
    let _maintainer = health::spawn_readiness_maintainer(
        probe_state.clone(),
        app_context.worker_registry.clone(),
        app_context.tokenizer_registry.clone(),
        app_context.router_config.clone(),
    );
    probe_state
}

/// Create a test Axum application with an existing AppContext
pub fn create_test_app_with_context(
    router: Arc<dyn RouterTrait>,
    app_context: Arc<AppContext>,
) -> Router {
    create_test_app_with_context_and_auth(router, app_context, None)
}

/// Exercise the production route wrapper with initialized control-plane auth.
pub fn create_test_app_with_context_and_auth(
    router: Arc<dyn RouterTrait>,
    app_context: Arc<AppContext>,
    control_plane_auth: Option<smg_auth::ControlPlaneAuthState>,
) -> Router {
    build_test_apps(router, app_context, control_plane_auth, false).data
}

/// The production routers with an existing AppContext: the data listener's
/// and, with `admin_listener`, the admin listener's.
pub fn create_test_apps_with_context(
    router: Arc<dyn RouterTrait>,
    app_context: Arc<AppContext>,
    admin_listener: bool,
) -> GatewayApps {
    build_test_apps(router, app_context, None, admin_listener)
}

/// The production routers with initialized control-plane auth: the data
/// listener's and, with `admin_listener`, the admin listener's.
pub fn create_test_apps_with_context_and_auth(
    router: Arc<dyn RouterTrait>,
    app_context: Arc<AppContext>,
    control_plane_auth: Option<smg_auth::ControlPlaneAuthState>,
    admin_listener: bool,
) -> GatewayApps {
    build_test_apps(router, app_context, control_plane_auth, admin_listener)
}

fn build_test_apps(
    router: Arc<dyn RouterTrait>,
    app_context: Arc<AppContext>,
    control_plane_auth: Option<smg_auth::ControlPlaneAuthState>,
    admin_listener: bool,
) -> GatewayApps {
    // Create AppState with the test router and context
    let app_state = Arc::new(AppState {
        router,
        probe_state: start_probe_state(&app_context),
        context: app_context.clone(),
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });

    // Get config from the context
    let router_config = &app_context.router_config;

    // Configure request ID headers (use defaults if not specified)
    let request_id_headers = router_config.request_id_headers.clone().unwrap_or_else(|| {
        vec![
            "x-request-id".to_string(),
            "x-correlation-id".to_string(),
            "x-trace-id".to_string(),
            "request-id".to_string(),
        ]
    });

    let serving_auth_config = AuthConfig::with_tenant_keys(
        router_config.api_key.clone(),
        &router_config.tenant_api_keys,
    );
    let admin_auth_config = AuthConfig::new(router_config.api_key.clone());

    // Use the actual server's build_app function
    #[expect(
        clippy::expect_used,
        reason = "test helper assumes router config is already validated"
    )]
    build_apps(
        app_state,
        serving_auth_config,
        admin_auth_config,
        control_plane_auth,
        router_config.max_payload_size,
        request_id_headers,
        router_config.cors_allowed_origins.clone(),
        admin_listener,
    )
    .expect("valid tenant resolution config")
}

/// Create a minimal test AppContext for unit tests
pub async fn create_test_app_context() -> Arc<AppContext> {
    create_test_app_context_with_config(&RouterConfig::default()).await
}

/// [`create_test_app_context`] over the test's own `router_config` (its
/// payload cap, policy or timeouts), no server bound. Borrowed: an async fn
/// keeps a by-value argument twice in its future, and the callers' futures
/// sit close to the size lint.
///
/// A run that turns Grand Central on for the harness's contexts
/// ([`crate::GRAND_CENTRAL_ENV`]) turns it on for this one too. Its
/// configuration then says so, its policy registry is that
/// configuration's, and the engine is started over the stock stages by
/// the gateway's own start for a context with no load monitor, which this
/// one is.
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub async fn create_test_app_context_with_config(router_config: &RouterConfig) -> Arc<AppContext> {
    // A test's upstreams are its own loopback servers; the environment's
    // proxy would otherwise sit in the path of every request.
    let client = smg::server::http_client_builder()
        .no_proxy()
        .build()
        .expect("test client");

    // Initialize empty OnceLocks
    let worker_job_queue = Arc::new(OnceLock::new());
    let workflow_engines = Arc::new(OnceLock::new());

    // Initialize MCP orchestrator with empty config
    let mcp_orchestrator_lock = Arc::new(OnceLock::new());
    let empty_config = McpConfig {
        servers: vec![],
        pool: Default::default(),
        proxy: None,
        warmup: vec![],
        inventory: Default::default(),
        policy: Default::default(),
    };
    let mcp_orchestrator = McpOrchestrator::new(empty_config)
        .await
        .expect("Failed to create MCP orchestrator");
    mcp_orchestrator_lock.set(Arc::new(mcp_orchestrator)).ok();

    // Under the harness's value the context runs Grand Central, as the
    // harness's other builders make theirs. Made behind the await above:
    // the future holds no second configuration.
    let forced = crate::grand_central_forced().then(|| RouterConfig {
        grand_central: true,
        ..router_config.clone()
    });
    let router_config = forced.as_ref().unwrap_or(router_config);

    // Initialize registries
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(if forced.is_some() {
        PolicyRegistry::of_config(router_config)
    } else {
        PolicyRegistry::new(router_config.policy.clone())
    });
    if forced.is_some() {
        AppContextBuilder::start_engine_for_bench(
            router_config,
            &policy_registry,
            &worker_registry,
            None,
        )
        .expect("Grand Central starts");
    }

    // Initialize storage backends
    let response_storage = Arc::new(MemoryResponseStorage::new());
    let conversation_storage = Arc::new(MemoryConversationStorage::new());
    let conversation_item_storage = Arc::new(MemoryConversationItemStorage::new());

    Arc::new(
        AppContext::builder()
            .router_config(router_config.clone())
            .client(client)
            .rate_limiter(None)
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .reasoning_parser_factory(None)
            .tool_parser_factory(None)
            .worker_registry(worker_registry)
            .policy_registry(policy_registry)
            .response_storage(response_storage)
            .conversation_storage(conversation_storage)
            .conversation_item_storage(conversation_item_storage)
            .worker_monitor(None)
            .worker_job_queue(worker_job_queue)
            .workflow_engines(workflow_engines)
            .mcp_orchestrator(mcp_orchestrator_lock)
            .build()
            .unwrap(),
    )
}

/// Register an external worker (OpenAI-compatible API endpoint) in the test AppContext.
///
/// This is used by tests that need to test the OpenAI router, which expects
/// workers to be registered in the WorkerRegistry before routing requests.
///
/// # Arguments
/// * `ctx` - The AppContext to register the worker in
/// * `url` - The base URL of the external API endpoint
/// * `models` - Optional list of model IDs this worker supports. If empty, uses "gpt-3.5-turbo" as default.
pub fn register_external_worker(ctx: &Arc<AppContext>, url: &str, models: Option<Vec<&str>>) {
    let model_list: Vec<ModelCard> = models
        .unwrap_or_else(|| vec!["gpt-3.5-turbo"])
        .into_iter()
        .map(ModelCard::new)
        .collect();

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .models(model_list)
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );

    ctx.worker_registry.register(worker);
}

/// Register an external worker with a custom model card that has aliases.
///
/// # Arguments
/// * `ctx` - The AppContext to register the worker in
/// * `url` - The base URL of the external API endpoint
/// * `model_card` - A fully configured ModelCard with aliases, provider, etc.
pub fn register_external_worker_with_card(ctx: &Arc<AppContext>, url: &str, model_card: ModelCard) {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .runtime_type(RuntimeType::External)
            .model(model_card)
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );

    ctx.worker_registry.register(worker);
}

/// The text of the metrics endpoint at `addr`.
#[expect(clippy::expect_used, reason = "test helper")]
pub async fn scrape(addr: SocketAddr) -> String {
    smg::server::http_client()
        .get(format!("http://{addr}/metrics"))
        .send()
        .await
        .expect("metrics endpoint reachable")
        .text()
        .await
        .expect("metrics body")
}

/// The body of `response` as text, up to one mebibyte.
#[expect(clippy::expect_used, reason = "test helper")]
pub async fn read_body(response: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("response body");
    String::from_utf8(bytes.to_vec()).expect("utf-8 body")
}
