// These modules are used by tests and benchmarks
#![allow(dead_code, clippy::allow_attributes, clippy::large_futures)]

pub mod decode_stream;
pub mod engine_answers;
pub mod grpc_harness;
pub mod held_worker;
/// The gateway's hub fetcher (beside the checkpoint tokenizer fixtures of the
/// gRPC router's tests), re-exported so a test binary that links both crates
/// has one module and one download lock.
pub use smg::routers::grpc::tokenizer_cache::hub_fetch;
pub mod metrics_capture;
pub mod mock_mcp_server;
#[cfg(feature = "provider-openai")]
pub mod mock_openai_server;
pub mod mock_worker;
pub mod scripted_tokenizer;
pub mod scripted_worker;
pub mod sse_keepalive_support;
pub mod streaming_helpers;
pub mod test_app;
pub mod test_certs;
pub mod test_config;
pub mod tls_mock_worker;
#[cfg(test)]
mod worker_name_census;

// Re-export commonly used test builders
use std::{
    collections::HashMap,
    future::Future,
    pin::Pin,
    sync::{Arc, OnceLock},
};

use llm_tokenizer::{mock::MockTokenizer, registry::TokenizerRegistry, traits::Tokenizer};
use mock_worker::{MockWorker, MockWorkerConfig};
use openai_protocol::{
    common::{Function, Tool},
    model_card::ModelCard,
};
use serde_json::json;
use smg::{
    app_context::{AppContext, AppContextBuilder},
    config::{RouterConfig, RoutingMode},
    middleware::TokenBucket,
    policies::PolicyRegistry,
    routers::{
        common::snapshot::{WorkerMonitor, WorkerRegistry},
        gateway::Gateway,
        grpc::backend_client::BasicWorkerBuilder,
        RouterFactory, RouterTrait,
    },
    wasm::module_manager::WasmModuleManager,
    workflow::Job,
};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage, StorageBundle,
};
use smg_grand_central::stages::StageRegistry;
use smg_worker::{
    health::liveness,
    identity::basic::{RuntimeType, Worker, WorkerType},
};
#[allow(unused_imports)]
pub use test_config::{TestRouterConfig, TestWorkerConfig};

/// Test context for directly testing mock workers without full router setup.
pub struct WorkerTestContext {
    pub workers: Vec<MockWorker>,
    pub worker_urls: Vec<String>,
}

impl WorkerTestContext {
    #[expect(
        clippy::unwrap_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub async fn new(worker_configs: Vec<MockWorkerConfig>) -> Self {
        let mut workers = Vec::new();
        let mut worker_urls = Vec::new();

        for worker_config in worker_configs {
            let mut worker = MockWorker::new(worker_config);
            let url = worker.start().await.unwrap();
            worker_urls.push(url);
            workers.push(worker);
        }

        if !workers.is_empty() {
            tokio::time::sleep(tokio::time::Duration::from_millis(200)).await;
        }

        Self {
            workers,
            worker_urls,
        }
    }

    pub fn first_worker_url(&self) -> Option<&str> {
        self.worker_urls.first().map(|s| s.as_str())
    }

    pub async fn make_request(
        &self,
        endpoint: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let client = smg::server::http_client_builder()
            .no_proxy()
            .build()
            .map_err(|e| format!("test client: {e}"))?;
        let worker_url = self
            .first_worker_url()
            .ok_or_else(|| "No workers available".to_string())?;

        let response = client
            .post(format!("{worker_url}{endpoint}"))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Request failed: {e}"))?;

        if !response.status().is_success() {
            return Err(format!("Request failed with status: {}", response.status()));
        }

        response
            .json::<serde_json::Value>()
            .await
            .map_err(|e| format!("Failed to parse response: {e}"))
    }

    pub async fn make_streaming_request(
        &self,
        endpoint: &str,
        body: serde_json::Value,
    ) -> Result<Vec<String>, String> {
        use futures_util::StreamExt;

        let client = smg::server::http_client_builder()
            .no_proxy()
            .build()
            .map_err(|e| format!("test client: {e}"))?;
        let worker_url = self
            .first_worker_url()
            .ok_or_else(|| "No workers available".to_string())?;

        let response = client
            .post(format!("{worker_url}{endpoint}"))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Request failed: {e}"))?;

        if !response.status().is_success() {
            return Err(format!("Request failed with status: {}", response.status()));
        }

        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");

        if !content_type.contains("text/event-stream") {
            return Err("Response is not a stream".to_string());
        }

        let mut stream = response.bytes_stream();
        let mut events = Vec::new();

        while let Some(chunk) = stream.next().await {
            if let Ok(bytes) = chunk {
                let text = String::from_utf8_lossy(&bytes);
                for line in text.lines() {
                    if let Some(stripped) = line.strip_prefix("data: ") {
                        events.push(stripped.to_string());
                    }
                }
            }
        }

        Ok(events)
    }

    pub async fn shutdown(mut self) {
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
        for worker in &mut self.workers {
            worker.stop().await;
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
    }
}

/// Test context for integration tests that go through the full axum app stack.
pub struct AppTestContext {
    pub workers: Vec<MockWorker>,
    pub router: Arc<dyn RouterTrait>,
    pub config: RouterConfig,
    pub app_context: Arc<AppContext>,
    /// The URL each worker bound, in the order the configs were given.
    pub worker_urls: Vec<String>,
    /// The port each worker's config named, parallel to `worker_urls`.
    named_ports: Vec<u16>,
}

/// Rewrite a URL that names one of the started workers by its configured port
/// to the address that worker actually bound; any other URL is left alone.
fn rebind_url(url: &mut String, bound_by_named_port: &HashMap<u16, String>) {
    let named = url
        .trim_end_matches('/')
        .rsplit(':')
        .next()
        .and_then(|port| port.parse::<u16>().ok());
    if let Some(bound) = named.and_then(|port| bound_by_named_port.get(&port)) {
        url.clone_from(bound);
    }
}

impl AppTestContext {
    pub fn new(
        worker_configs: Vec<MockWorkerConfig>,
    ) -> Pin<Box<dyn Future<Output = Self> + Send>> {
        Box::pin(async move {
            let mut config = RouterConfig::builder()
                .regular_mode(vec![])
                .random_policy()
                .host("127.0.0.1")
                .port(3002)
                .max_payload_size(256 * 1024 * 1024)
                .request_timeout_secs(600)
                .worker_startup_timeout_secs(1)
                .worker_startup_check_interval_secs(1)
                .max_concurrent_requests(64)
                .queue_timeout_secs(60)
                .build_unchecked();
            // Test mock workers don't need health checks — start Ready immediately.
            // Tests that need to exercise Pending/Failed semantics should use
            // `new_with_config()` with an explicit config.
            config.health_check.disable_health_check = true;

            Self::new_with_config(config, worker_configs).await
        })
    }

    #[expect(
        clippy::unwrap_used,
        clippy::expect_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn new_with_config(
        mut config: RouterConfig,
        worker_configs: Vec<MockWorkerConfig>,
    ) -> Pin<Box<dyn Future<Output = Self> + Send>> {
        Box::pin(async move {
            let mut workers = Vec::new();
            let mut worker_urls = Vec::new();
            let mut named_ports = Vec::new();
            // Workers bind ephemeral ports (see `MockWorker::start`); the
            // ports the configs name are identities. URLs the router config
            // spells out with those names are rewritten to the bound
            // addresses below.
            let mut bound_by_named_port: HashMap<u16, String> = HashMap::new();

            for worker_config in worker_configs {
                let named_port = worker_config.port;
                let mut worker = MockWorker::new(worker_config);
                let url = worker.start().await.unwrap();
                if named_port != 0 {
                    bound_by_named_port.insert(named_port, url.clone());
                }
                named_ports.push(named_port);
                worker_urls.push(url);
                workers.push(worker);
            }

            if !workers.is_empty() {
                tokio::time::sleep(tokio::time::Duration::from_millis(200)).await;
            }

            match &mut config.mode {
                RoutingMode::Regular {
                    worker_urls: ref mut urls,
                }
                | RoutingMode::OpenAI {
                    worker_urls: ref mut urls,
                }
                | RoutingMode::Anthropic {
                    worker_urls: ref mut urls,
                }
                | RoutingMode::Gemini {
                    worker_urls: ref mut urls,
                } => {
                    if urls.is_empty() {
                        urls.clone_from(&worker_urls);
                    } else {
                        for url in urls.iter_mut() {
                            rebind_url(url, &bound_by_named_port);
                        }
                    }
                }
                RoutingMode::PrefillDecode {
                    prefill_urls,
                    decode_urls,
                    ..
                } => {
                    for (url, _) in prefill_urls.iter_mut() {
                        rebind_url(url, &bound_by_named_port);
                    }
                    for url in decode_urls.iter_mut() {
                        rebind_url(url, &bound_by_named_port);
                    }
                }
                RoutingMode::EncodePrefillDecode {
                    encode_urls,
                    prefill_urls,
                    decode_urls,
                    ..
                } => {
                    for (url, _) in encode_urls.iter_mut().chain(prefill_urls.iter_mut()) {
                        rebind_url(url, &bound_by_named_port);
                    }
                    for url in decode_urls.iter_mut() {
                        rebind_url(url, &bound_by_named_port);
                    }
                }
            }

            let app_context = create_test_context(config.clone()).await;

            if !worker_urls.is_empty() {
                let job_queue = app_context
                    .worker_job_queue
                    .get()
                    .expect("JobQueue should be initialized");
                let job = Job::InitializeWorkersFromConfig {
                    router_config: Box::new(config.clone()),
                };
                job_queue
                    .submit(job)
                    .await
                    .expect("Failed to submit worker initialization job");

                let expected_count = worker_urls.len();
                let start = tokio::time::Instant::now();
                let timeout_duration = tokio::time::Duration::from_secs(10);
                loop {
                    let healthy_workers = app_context
                        .worker_registry
                        .get_all()
                        .iter()
                        .filter(|w| w.is_healthy())
                        .count();

                    if healthy_workers >= expected_count {
                        break;
                    }

                    assert!(
                        start.elapsed() <= timeout_duration,
                        "Timeout waiting for {expected_count} workers to become healthy (only {healthy_workers} ready)"
                    );

                    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
                }

                // A hash policy places a request on the ring the gateway
                // keeps for the model, and that ring follows a registration
                // by one fill of a task: a case starts on the ring of the
                // workers it asked for.
                while !app_context
                    .policy_registry
                    .hash_rings_are_current(&app_context.worker_registry)
                {
                    assert!(
                        start.elapsed() <= timeout_duration,
                        "Timeout waiting for the hash rings to follow the registered workers"
                    );
                    tokio::time::sleep(tokio::time::Duration::from_millis(1)).await;
                }
            }

            let inner_router = RouterFactory::create_router(&app_context).await.unwrap();
            let manager = Gateway::new(app_context.worker_registry.clone())
                .with_policies(app_context.policy_registry.clone());
            let router_id = Gateway::determine_router_id(&config.mode, config.connection_mode);
            let manager = Arc::new(manager);
            manager.register_router(router_id, Arc::from(inner_router));
            let router: Arc<dyn RouterTrait> = manager;

            Self {
                workers,
                router,
                config,
                app_context,
                worker_urls,
                named_ports,
            }
        })
    }

    /// The URL bound by the worker whose config named `port` (the port a
    /// test spelled in its `MockWorkerConfig`, not the one actually bound).
    #[expect(
        clippy::expect_used,
        reason = "test helper - panicking on failure is intentional"
    )]
    pub fn worker_url_for(&self, port: u16) -> &str {
        let index = self
            .named_ports
            .iter()
            .position(|named| *named == port)
            .expect("a worker config named this port");
        &self.worker_urls[index]
    }

    pub fn create_app(&self) -> axum::Router {
        test_app::create_test_app_with_context(
            Arc::clone(&self.router),
            Arc::clone(&self.app_context),
        )
    }

    /// The production routers: the data listener's and, with
    /// `admin_listener`, the admin listener's.
    pub fn create_apps(&self, admin_listener: bool) -> smg::server::GatewayApps {
        test_app::create_test_apps_with_context(
            Arc::clone(&self.router),
            Arc::clone(&self.app_context),
            admin_listener,
        )
    }

    /// The production routers with initialized control-plane auth.
    pub fn create_apps_with_auth(
        &self,
        control_plane_auth: Option<smg_auth::ControlPlaneAuthState>,
        admin_listener: bool,
    ) -> smg::server::GatewayApps {
        test_app::create_test_apps_with_context_and_auth(
            Arc::clone(&self.router),
            Arc::clone(&self.app_context),
            control_plane_auth,
            admin_listener,
        )
    }

    pub async fn shutdown(mut self) {
        for worker in &mut self.workers {
            worker.stop().await;
        }
    }
}

tokio::task_local! {
    /// The table of stages a test lent the Grand Central of the contexts it
    /// builds ([`with_policy_stages`]).
    static POLICY_STAGES: StageRegistry;
}

/// Runs `test` with `stages` lent to the Grand Central of every context it
/// builds by [`create_test_context`] or one of its siblings in this file,
/// which [`AppTestContext`] and the gRPC harness call. The contexts of
/// `test_app` read no table: where the run's value starts their engine
/// ([`GRAND_CENTRAL_ENV`]), it stands over the stock one inside this call
/// too. Where a context's configuration runs Grand Central
/// (`grand_central: true`), this harness starts the engine by the
/// gateway's own start, over the document in force (a supplied one,
/// `policy_spec`, too) validated against `stages`. It is the table a host
/// brings a served gateway (`smg::server::Extensions::policy_stages`): the
/// stock stages and the test's own, so the document may name both. Outside
/// this call a context's engine is started over the stock table. The lent
/// table says the default configuration's words and holds its judge
/// (`RouterConfig::stage_table`): a context's own configuration never
/// judges a lent table.
///
/// The table is lent to the task that awaits this call: a context built on a
/// task the test spawned does not see it.
pub async fn with_policy_stages<T>(stages: StageRegistry, test: impl Future<Output = T>) -> T {
    let stages = RouterConfig::default().stage_table(Some(stages));
    POLICY_STAGES.scope(stages, test).await
}

/// The environment value that runs a test run's contexts under Grand
/// Central, whatever their configuration says:
/// `SMG_TEST_GRAND_CENTRAL=on`. It reaches the contexts built by
/// [`create_test_context`] or one of its siblings in this file, which
/// [`AppTestContext`] and the gRPC harness call, and the contexts of
/// `test_app` (`create_test_app_context` and
/// `create_test_app_context_with_config`): a test binary built on them
/// runs on Grand Central with no change to its tests. `test_app`'s
/// `create_test_app` wraps a router the test built in an app with a
/// context of its own, which places no request and reads no value.
pub const GRAND_CENTRAL_ENV: &str = "SMG_TEST_GRAND_CENTRAL";

/// Whether this run turns Grand Central on for the contexts the
/// value reaches ([`GRAND_CENTRAL_ENV`]).
pub fn grand_central_forced() -> bool {
    std::env::var(GRAND_CENTRAL_ENV).is_ok_and(|value| value == "on")
}

/// Starts the Grand Central of a context this harness builds, where its
/// configuration runs Grand Central: by the gateway's own start
/// ([`AppContextBuilder::start_engine_by_hand`]), over the table the
/// test lent ([`with_policy_stages`]) or else the stock one. A refused
/// document fails the test with the refusal's words. With Grand
/// Central off nothing is started.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
fn start_engine(
    config: &RouterConfig,
    policies: &PolicyRegistry,
    registry: &Arc<WorkerRegistry>,
    monitor: &WorkerMonitor,
) {
    let start = |stages: Option<&StageRegistry>| {
        AppContextBuilder::start_engine_by_hand(config, stages, policies, registry, monitor)
    };
    POLICY_STAGES
        .try_with(|stages| start(Some(stages)))
        .unwrap_or_else(|_| start(None))
        .expect("Grand Central starts");
}

/// Shared `AppContext` construction tail for the `create_test_context_*`
/// family below: registries, storage backends, worker monitor, job queue,
/// workflow engines, OpenAI-mode external worker registration, and MCP
/// orchestrator startup are identical across all of them. Only the
/// tokenizer registry, whether the legacy parser factories are built, the
/// rate-limit manager, and MCP config vary by caller, so those are the only
/// parameters.
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
async fn build_test_app_context(
    mut config: RouterConfig,
    tokenizer_registry: Arc<TokenizerRegistry>,
    legacy_parsers: bool,
    rate_limit_manager: Option<Arc<smg::rate_limit::RateLimitManager>>,
    mcp_config: smg_mcp::McpConfig,
    storages: Option<StorageBundle>,
) -> Arc<AppContext> {
    use smg_mcp::McpOrchestrator;

    if grand_central_forced() {
        config.grand_central = true;
    }

    // See `test_app::create_test_app_context`: no environment proxy in a test's path.
    let client = smg::server::http_client_builder()
        .no_proxy()
        .build()
        .expect("test client");

    // Initialize rate limiter
    let rate_limiter = match config.max_concurrent_requests {
        n if n <= 0 => None,
        n => {
            let rate_limit_tokens = config
                .rate_limit_tokens_per_second
                .filter(|&t| t > 0)
                .unwrap_or(0);
            Some(Arc::new(TokenBucket::new(
                n as usize,
                rate_limit_tokens as usize,
            )))
        }
    };

    // The configuration's liveness budgets before the policy registry is
    // built, as `AppContextBuilder::from_config` orders them: the first call
    // in a process wins.
    liveness::configure_from(config.worker_liveness_budgets());

    // Initialize registries. The policy registry is the configuration's, as
    // `AppContextBuilder::from_config` builds it: under its pairing mode
    // (without it a test router pairs under the default mode whatever its
    // configuration says), and with no classic policy where the
    // configuration runs Grand Central.
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policy_registry = Arc::new(PolicyRegistry::of_config(&config));

    // Initialize storage backends (Memory for tests, unless the caller brought
    // its own: a history store that is down, for one).
    let StorageBundle {
        response_storage,
        conversation_storage,
        conversation_item_storage,
    } = storages.unwrap_or_else(|| StorageBundle {
        response_storage: Arc::new(MemoryResponseStorage::new()),
        conversation_storage: Arc::new(MemoryConversationStorage::new()),
        conversation_item_storage: Arc::new(MemoryConversationItemStorage::new()),
    });

    // Initialize load monitor
    let worker_monitor = Some(Arc::new(WorkerMonitor::new(
        worker_registry.clone(),
        policy_registry.clone(),
        config.load_monitor_interval_secs,
        config.engine_metrics,
        config.disable_load_monitoring,
    )));

    // Grand Central behind the load monitor, as the server's builder
    // starts it: nothing where the configuration leaves the controller off.
    if let Some(monitor) = &worker_monitor {
        start_engine(&config, &policy_registry, &worker_registry, monitor);
    }

    // Create empty OnceLock for worker job queue, workflow engines, and mcp orchestrator
    let worker_job_queue = Arc::new(OnceLock::new());
    let workflow_engines = Arc::new(OnceLock::new());
    let mcp_orchestrator_lock = Arc::new(OnceLock::new());

    let app_context = Arc::new(
        AppContext::builder()
            // Building applies the configuration's liveness budgets
            // (process-wide, the first context a test binary builds sets
            // them), as it does for the server.
            .router_config(config.clone())
            .client(client)
            .rate_limiter(rate_limiter)
            // The module manager where the configuration enables wasm, as
            // the server's builder makes it: an app over a context without
            // one attaches no wasm hook.
            .wasm_manager(
                config
                    .enable_wasm
                    .then(|| Arc::new(WasmModuleManager::with_default_config())),
            )
            .rate_limit_manager(rate_limit_manager)
            .tokenizer_registry(tokenizer_registry)
            // `Default` builds each factory: naming its type would make this
            // crate depend on the legacy parser crates.
            .reasoning_parser_factory(legacy_parsers.then(Default::default))
            .tool_parser_factory(legacy_parsers.then(Default::default))
            .worker_registry(worker_registry)
            .policy_registry(policy_registry)
            .response_storage(response_storage)
            .conversation_storage(conversation_storage)
            .conversation_item_storage(conversation_item_storage)
            .worker_monitor(worker_monitor)
            .worker_job_queue(worker_job_queue)
            .workflow_engines(workflow_engines)
            .mcp_orchestrator(mcp_orchestrator_lock)
            .build()
            .unwrap(),
    );

    // Mirror production wiring: start the WorkerMonitor event
    // loop so tests exercise the event-driven group reconciliation
    // path instead of an inert monitor.
    if let Some(monitor) = &app_context.worker_monitor {
        monitor.start_event_loop();
    }

    // Initialize JobQueue after AppContext is created
    let weak_context = Arc::downgrade(&app_context);
    let job_queue =
        smg::workflow::JobQueue::new(smg::workflow::JobQueueConfig::default(), weak_context);
    app_context
        .worker_job_queue
        .set(job_queue)
        .expect("JobQueue should only be initialized once");

    // Initialize typed workflow engines
    use smg::workflow::WorkflowEngines;
    let engines = WorkflowEngines::new(&config);
    app_context
        .workflow_engines
        .set(engines)
        .expect("WorkflowEngines should only be initialized once");

    // Register external workers for OpenAI mode
    if let RoutingMode::OpenAI { worker_urls, .. } = &config.mode {
        for url in worker_urls {
            // Create a worker that supports common test models
            let models = vec![
                ModelCard::new("mock-model"),
                ModelCard::new("gpt-4"),
                ModelCard::new("gpt-3.5-turbo"),
            ];
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .runtime_type(RuntimeType::External)
                    .models(models)
                    .health_config(openai_protocol::worker::HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            );
            app_context.worker_registry.register(worker);
        }
    }

    let mcp_orchestrator = McpOrchestrator::new(mcp_config)
        .await
        .expect("Failed to create MCP orchestrator");
    app_context
        .mcp_orchestrator
        .set(Arc::new(mcp_orchestrator))
        .ok()
        .expect("McpOrchestrator should only be initialized once");

    app_context
}

/// An empty MCP config -- no servers, defaults everywhere -- for the
/// `create_test_context_*` variants that don't exercise MCP themselves.
fn empty_mcp_config() -> smg_mcp::McpConfig {
    smg_mcp::McpConfig {
        servers: vec![],
        pool: Default::default(),
        proxy: None,
        warmup: vec![],
        inventory: Default::default(),
        policy: Default::default(),
    }
}

/// Helper function to create AppContext for tests
pub fn create_test_context(
    config: RouterConfig,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    create_test_context_with_tokenizer_registry(config, Arc::new(TokenizerRegistry::new()))
}

/// Same as [`create_test_context`], but with a caller-supplied tokenizer
/// registry instead of an always-empty one, and real (not `None`) parser
/// factories -- `GrpcRouter::new` requires both to be `Some`. For tests that
/// build a real gRPC router (e.g. against a gRPC mock worker, which has no
/// tokenizer artifacts of its own to autoload from).
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub fn create_test_context_with_tokenizer_registry(
    config: RouterConfig,
    tokenizer_registry: Arc<TokenizerRegistry>,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    Box::pin(async move {
        // Build the tenant rate limiter from `config` the same way
        // `AppContext::from_config` does (that path's own
        // `maybe_rate_limit_manager` is private, so it's replicated here via
        // the public direct setter added for this purpose).
        let tenant_rate_limit_manager = smg::rate_limit::RateLimitManager::from_config(&config)
            .expect("tenant rate limit config should be valid");
        create_test_context_with_rate_limiter(config, tokenizer_registry, tenant_rate_limit_manager)
            .await
    })
}

/// [`create_test_context_with_tokenizer_registry`] with a tenant rate limiter
/// of the caller's (a manager over a backend of the test's, or none) in place
/// of the one `config` would build.
pub fn create_test_context_with_rate_limiter(
    config: RouterConfig,
    tokenizer_registry: Arc<TokenizerRegistry>,
    rate_limit_manager: Option<Arc<smg::rate_limit::RateLimitManager>>,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    Box::pin(async move {
        build_test_app_context(
            config,
            tokenizer_registry,
            true,
            rate_limit_manager,
            empty_mcp_config(),
            None,
        )
        .await
    })
}

/// `create_test_context_with_tokenizer_registry` over a registry holding the
/// mock tokenizer for `model` (loaded as `tokenizer-id`, source `test`): the
/// context the gRPC worker tests run their routers in.
pub fn create_test_context_with_mock_tokenizer(
    config: RouterConfig,
    model: &str,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    let model = model.to_string();
    Box::pin(async move {
        let tokenizer_registry = mock_tokenizer_registry(&model).await;
        create_test_context_with_tokenizer_registry(config, tokenizer_registry).await
    })
}

/// A tokenizer registry holding the mock tokenizer for `model`, loaded as
/// `tokenizer-id` from source `test`: what the context helpers run on, for
/// the tests that build their context some other way.
pub async fn mock_tokenizer_registry(model: &str) -> Arc<TokenizerRegistry> {
    tokenizer_registry_with(model, Arc::new(MockTokenizer::new())).await
}

/// A tokenizer registry holding `tokenizer` for `model`, loaded as
/// `tokenizer-id` from source `test`: the one load behind
/// [`mock_tokenizer_registry`] and the gRPC harness's context over a
/// tokenizer of the binary's own.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub async fn tokenizer_registry_with(
    model: &str,
    tokenizer: Arc<dyn Tokenizer>,
) -> Arc<TokenizerRegistry> {
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    tokenizer_registry
        .load(
            "tokenizer-id",
            model,
            "test",
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("the tokenizer loads");
    tokenizer_registry
}

/// `create_test_context_with_tokenizer_registry` over the caller's storage
/// backends instead of the in-memory ones.
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub fn create_test_context_with_storages(
    config: RouterConfig,
    tokenizer_registry: Arc<TokenizerRegistry>,
    storages: StorageBundle,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    Box::pin(async move {
        let tenant_rate_limit_manager = smg::rate_limit::RateLimitManager::from_config(&config)
            .expect("tenant rate limit config should be valid");
        build_test_app_context(
            config,
            tokenizer_registry,
            true,
            tenant_rate_limit_manager,
            empty_mcp_config(),
            Some(storages),
        )
        .await
    })
}

/// Helper function to create AppContext for tests with parser factories initialized
pub fn create_test_context_with_parsers(
    config: RouterConfig,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    Box::pin(build_test_app_context(
        config,
        Arc::new(TokenizerRegistry::new()),
        true,
        None,
        empty_mcp_config(),
        None,
    ))
}

/// Helper function to create AppContext for tests with MCP config from file
#[expect(
    clippy::expect_used,
    reason = "test helper - panicking on failure is intentional"
)]
pub fn create_test_context_with_mcp_config(
    config: RouterConfig,
    mcp_config_path: &str,
) -> Pin<Box<dyn Future<Output = Arc<AppContext>> + Send>> {
    let mcp_config_path = mcp_config_path.to_owned();
    Box::pin(async move {
        let mcp_config = smg_mcp::McpConfig::from_file(&mcp_config_path)
            .await
            .expect("Failed to load MCP config from file");
        build_test_app_context(
            config,
            Arc::new(TokenizerRegistry::new()),
            false,
            None,
            mcp_config,
            None,
        )
        .await
    })
}

/// Waits for `done` to hold, polling it every 20 ms, within `bound`; the
/// bound passing first fails the test naming `what`. The wait for something
/// another task finishes (a registration, a promotion, a recovery): the
/// condition ends it, where a fixed sleep is too long on a quiet machine and
/// too short on a loaded one.
pub async fn wait_until(what: &str, bound: std::time::Duration, mut done: impl FnMut() -> bool) {
    let started = tokio::time::Instant::now();
    while !done() {
        assert!(started.elapsed() < bound, "{what}: not within {bound:?}");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// Waits, within `bound`, for the worker at `url` to be registered and its
/// registration job to be over. The registration workflow inserts the worker
/// into the registry and then activates it and updates the policies, so a
/// worker in the registry alone may still be unready; a finished job's entry
/// leaves the job queue's status map. A failed one's stays with the job's
/// message, and the wait fails at once naming it.
#[expect(
    clippy::expect_used,
    reason = "test helper: a context without a job queue fails the fixture"
)]
pub async fn wait_for_worker_registration(
    app_context: &AppContext,
    url: &str,
    bound: std::time::Duration,
) {
    let queue = app_context
        .worker_job_queue
        .get()
        .expect("the context's job queue");
    wait_until(&format!("the registration of {url}"), bound, || {
        let failed = queue
            .get_status(url)
            .filter(|status| status.status == "failed");
        assert!(
            failed.is_none(),
            "the registration of {url} failed: {:?}",
            failed.and_then(|status| status.message)
        );
        app_context
            .worker_registry
            .get_all_urls()
            .iter()
            .any(|registered| registered == url)
            && queue.get_status(url).is_none()
    })
    .await;
}

/// Common test prompts for consistency across tests
pub const TEST_PROMPTS: [&str; 4] = [
    "deep learning is",
    "Deep learning is",
    "has anyone seen nemo lately",
    "another prompt",
];

/// Pre-computed hashes for verification
pub const EXPECTED_HASHES: [u64; 4] = [
    1209591529327510910,
    4181375434596349981,
    6245658446118930933,
    5097285695902185237,
];

/// Create a comprehensive set of test tools covering all parser test scenarios
pub fn create_test_tools() -> Vec<Tool> {
    vec![
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "search".to_string(),
                description: Some("Search for information".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_weather".to_string(),
                description: Some("Get weather information".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "location": {"type": "string"},
                        "date": {"type": "string"},
                        "units": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "calculate".to_string(),
                description: Some("Perform calculations".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "translate".to_string(),
                description: Some("Translate text".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "to": {"type": "string"},
                        "target_lang": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_time".to_string(),
                description: Some("Get current time".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "timezone": {"type": "string"},
                        "format": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_current_time".to_string(),
                description: Some("Get current time".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "timezone": {"type": "string"},
                        "format": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "update_settings".to_string(),
                description: Some("Update settings".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "preferences": {"type": "object"},
                        "notifications": {"type": "boolean"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "ping".to_string(),
                description: Some("Ping service".to_string()),
                parameters: Some(json!({"type": "object", "properties": {}})),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "test".to_string(),
                description: Some("Test function".to_string()),
                parameters: Some(json!({"type": "object", "properties": {}})),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "process".to_string(),
                description: Some("Process data".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "count": {"type": "number"},
                        "rate": {"type": "number"},
                        "enabled": {"type": "boolean"},
                        "data": {"type": "object"},
                        "text": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "web_search".to_string(),
                description: Some("Search the web".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "num_results": {"type": "number"},
                        "search_type": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "get_tourist_attractions".to_string(),
                description: Some("Get tourist attractions".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "config".to_string(),
                description: Some("Configuration function".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "debug": {"type": "boolean"},
                        "verbose": {"type": "boolean"},
                        "optional": {"type": "null"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "test_func".to_string(),
                description: Some("Test function".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "bool_true": {"type": "boolean"},
                        "bool_false": {"type": "boolean"},
                        "none_val": {"type": "null"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "create".to_string(),
                description: Some("Create resource".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "email": {"type": "string"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "add".to_string(),
                description: Some("Add operation".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "number"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "calc".to_string(),
                description: Some("Calculate".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "func1".to_string(),
                description: Some("Function 1".to_string()),
                parameters: Some(json!({"type": "object", "properties": {}})),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "func2".to_string(),
                description: Some("Function 2".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "y": {"type": "number"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "tool1".to_string(),
                description: Some("Tool 1".to_string()),
                parameters: Some(json!({"type": "object", "properties": {}})),
                strict: None,
                extra: Default::default(),
            },
        },
        Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "tool2".to_string(),
                description: Some("Tool 2".to_string()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "y": {"type": "number"}
                    }
                })),
                strict: None,
                extra: Default::default(),
            },
        },
    ]
}
