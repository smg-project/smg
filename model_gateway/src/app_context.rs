use std::{
    sync::{Arc, OnceLock},
    time::Duration,
};

use dashmap::DashSet;
use llm_multimodal::MediaConnector;
use llm_tokenizer::registry::TokenizerRegistry;
use openai_protocol::profile::ProviderProfile;
use reqwest::Client;
use smg_data_connector::{
    create_storage, ConversationItemStorage, ConversationStorage, ResponseStorage,
    StorageFactoryConfig,
};
use smg_external_router::realtime::webrtc::default_bind_addr;
use smg_grand_central::{
    document::{
        operator::{SpecFileWatch, SpecRejected},
        AppliedSpec, IndexKind, LeftOut, PolicySpec,
    },
    engine::{CacheIndexes, InProcess, Members, WorkerData},
    service::worker_follower::{ClientIdentity, LinkKeeper, PemFile, Tls},
    stages::StageRegistry,
};
use smg_mcp::McpOrchestrator;
#[cfg(any(test, feature = "test-util"))]
use smg_worker::load::state::LoadReceiver;
use smg_worker::{
    connection::{
        backend_tls::{BackendTlsPolicyConfig, PoolBackendTlsRegistry},
        engine::EngineConnector,
        http_client::{
            build_client, connect_timeout_secs_below, pool_idle_timeout, WorkerHttpClientCache,
            DEFAULT_CONNECT_TIMEOUT_SECS,
        },
    },
    health::liveness,
    inference_pool::InferencePoolKey,
    settings::RegistrationSettings,
    workflow::WorkflowHost,
};
use tokio::sync::broadcast::error::RecvError;
use tracing::{debug, info};

use crate::{
    admin::worker_service::WorkerService,
    config::{validation::ConfigValidator, RouterConfig},
    engine_host::{labels::Respec, lent_trees::EngineCaches},
    kv_events::event_monitor::KvEventMonitor,
    middleware::{
        concurrency::AutoAdmissionBound, scheduler::SchedulerSettings, AuthConfig, TokenBucket,
    },
    observability::{inflight_tracker::InFlightRequestTracker, metrics::Metrics},
    policies::PolicyRegistry,
    rate_limit::RateLimitManager,
    rl_adapter,
    routers::{
        common::{
            copies::{Copies, CopySpecs},
            openai_bridge::FormatRegistry,
            overload, pd_admission,
            placement::NO_PLAN_BOUND_CODE,
            prefill_admission::PrefillAdmission,
            realtime::RealtimeRegistry,
            snapshot::{ModelWorkerSnapshot, WorkerMonitor, WorkerRegistry},
        },
        gateway::Gateway,
        grpc::{
            backend_client::{BackendConnector, Fronting},
            multimodal::MultimodalConfigRegistry,
            regular::symphony::{check_names, read_by_alias, ByAlias},
        },
    },
    server::worker_client_builder,
    wasm::{config::WasmRuntimeConfig, module_manager::WasmModuleManager},
    workflow::{
        data::RegistrationNotes, steps::shared::follow_spec, JobQueue, TokenizerLoadFailures,
        WorkflowEngines,
    },
};

fn left_out_line(left: &[LeftOut]) -> String {
    let records: Vec<String> = left.iter().map(ToString::to_string).collect();
    format!(
        "the policy spec in force binds no plan for the requests that need these plans: {}. Each such request is answered 501 {NO_PLAN_BOUND_CODE}",
        records.join("; ")
    )
}

/// Why an `AppContext` could not be built: a required field unset or an invalid configuration.
#[derive(Debug)]
pub enum AppContextBuildError {
    MissingField(&'static str),
    InvalidConfig(String),
}

impl std::fmt::Display for AppContextBuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingField(field) => write!(f, "Missing required field: {field}"),
            Self::InvalidConfig(msg) => write!(f, "Invalid configuration: {msg}"),
        }
    }
}

impl std::error::Error for AppContextBuildError {}

pub(crate) struct ListFollower {
    keeper: parking_lot::Mutex<Option<LinkKeeper>>,
    /// CA roots only, no client identity; held here so `--secrets-auto-reload` rotates its CA
    /// bundle alongside `AppContext::worker_client_cache`.
    http_client_cache: Option<Arc<WorkerHttpClientCache>>,
}

impl ListFollower {
    pub(crate) async fn stop(&self) {
        let Some(keeper) = self.keeper.lock().take() else {
            return;
        };
        keeper.stop().await;
    }

    /// A follower that left its controller answers no, as one that went with its context does: the
    /// gateway is stopping.
    pub(crate) fn has_first_snapshot(&self) -> bool {
        let keeper = self.keeper.lock();
        keeper.as_ref().is_some_and(LinkKeeper::has_first_snapshot)
    }

    pub(crate) fn http_client_cache(&self) -> Option<Arc<WorkerHttpClientCache>> {
        self.http_client_cache.clone()
    }
}

trait ErasedWorkflowEngines: Send + Sync {
    fn engines(&self) -> &WorkflowEngines;
    fn into_inner(self: Box<Self>) -> WorkflowEngines;
}

impl ErasedWorkflowEngines for WorkflowEngines {
    fn engines(&self) -> &WorkflowEngines {
        self
    }

    fn into_inner(self: Box<Self>) -> WorkflowEngines {
        *self
    }
}

/// Type-erased `OnceLock<WorkflowEngines>` that breaks the `AppContext -> WorkflowEngines ->
/// WorkflowData -> AppContext` auto-trait cycle (`Send`/`Sync`).
#[derive(Default)]
pub struct WorkflowEnginesSlot(OnceLock<Box<dyn ErasedWorkflowEngines>>);

impl WorkflowEnginesSlot {
    pub const fn new() -> Self {
        Self(OnceLock::new())
    }

    pub fn get(&self) -> Option<&WorkflowEngines> {
        self.0.get().map(|v| v.engines())
    }

    pub fn set(&self, engines: WorkflowEngines) -> Result<(), WorkflowEngines> {
        self.0
            .set(Box::new(engines))
            .map_err(ErasedWorkflowEngines::into_inner)
    }
}

impl std::fmt::Debug for WorkflowEnginesSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkflowEnginesSlot")
            .field("initialized", &self.0.get().is_some())
            .finish()
    }
}

#[derive(Clone)]
pub struct AppContext {
    pub client: Client,
    pub router_config: RouterConfig,
    pub gateway_auth: AuthConfig,
    pub rate_limiter: Option<Arc<TokenBucket>>,
    pub(crate) auto_bound: Option<Arc<AutoAdmissionBound>>,
    pub rate_limit_manager: Option<Arc<RateLimitManager>>,
    pub tokenizer_registry: Arc<TokenizerRegistry>,
    pub tokenizer_load_failures: Arc<TokenizerLoadFailures>,
    /// Written under the registry's per-name lock before the entry is published, so a reader that
    /// sees the entry sees the record.
    pub worker_loaded_tokenizers: Arc<DashSet<String>>,
    pub multimodal_config_registry: Arc<MultimodalConfigRegistry>,
    pub(crate) media_connector: OnceLock<Arc<MediaConnector>>,
    pub worker_registry: Arc<WorkerRegistry>,
    pub(crate) worker_follower: Option<Arc<ListFollower>>,
    pub(crate) stated_name: Option<String>,
    pub(crate) _spec_file_watch: Option<Arc<SpecFileWatch>>,
    engine_connector: Arc<dyn EngineConnector>,
    pub prefill_admission: Option<Arc<PrefillAdmission>>,
    pub policy_registry: Arc<PolicyRegistry>,
    pub gateway: Option<Arc<Gateway>>,
    pub response_storage: Arc<dyn ResponseStorage>,
    pub conversation_storage: Arc<dyn ConversationStorage>,
    pub conversation_item_storage: Arc<dyn ConversationItemStorage>,
    pub worker_monitor: Option<Arc<WorkerMonitor>>,
    pub configured_reasoning_parser: Option<String>,
    pub configured_tool_parser: Option<String>,
    pub(crate) by_alias: Arc<[ByAlias]>,
    pub worker_job_queue: Arc<OnceLock<Arc<JobQueue>>>,
    pub workflow_engines: Arc<WorkflowEnginesSlot>,
    pub mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
    pub mcp_format_registry: FormatRegistry,
    pub wasm_manager: Option<Arc<WasmModuleManager>>,
    pub worker_service: Arc<WorkerService>,
    pub worker_client_cache: Arc<WorkerHttpClientCache>,
    pub pool_backend_tls: Arc<PoolBackendTlsRegistry>,
    pub registration_settings: RegistrationSettings,
    pub inflight_tracker: Arc<InFlightRequestTracker>,
    pub kv_event_monitor: Option<Arc<KvEventMonitor>>,
    pub rl: Option<Arc<smg_rl::RlState>>,
    pub realtime_registry: Arc<RealtimeRegistry>,
    /// Bind address for WebRTC UDP sockets (`None` = `0.0.0.0`, auto-detect).
    pub webrtc_bind_addr: Option<std::net::IpAddr>,
    /// STUN server for ICE candidate gathering. Defaults to `stun.l.google.com:19302`; `"none"` to disable.
    pub webrtc_stun_server: Option<String>,
}

impl AppContext {
    pub(crate) fn current_client(&self) -> Arc<Client> {
        self.worker_client_cache
            .default_slot()
            .map_or_else(|_| Arc::new(self.client.clone()), |slot| slot.client())
    }

    pub(crate) fn followed_worker_client_cache(&self) -> Option<Arc<WorkerHttpClientCache>> {
        self.worker_follower
            .as_ref()
            .and_then(|follower| follower.http_client_cache())
    }
}

impl std::fmt::Debug for AppContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppContext")
            .field("router_config", &self.router_config)
            .finish_non_exhaustive()
    }
}

fn start_prefill_admission_notifier(
    worker_registry: &WorkerRegistry,
    admission: &Arc<PrefillAdmission>,
) -> Result<(), AppContextBuildError> {
    let mut events = worker_registry.subscribe_events();
    let admission = Arc::downgrade(admission);
    let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
        AppContextBuildError::InvalidConfig(format!(
            "Prefill admission requires a Tokio runtime: {error}"
        ))
    })?;
    runtime.spawn(async move {
        while let Ok(_) | Err(RecvError::Lagged(_)) = events.recv().await {
            let Some(admission) = admission.upgrade() else {
                break;
            };
            admission.notify_capacity_changed();
        }
    });
    Ok(())
}

pub(crate) const DEFAULT_INFLIGHT_PER_CORE: usize = 1024;

pub(crate) const DEFAULT_INFLIGHT_FLOOR: usize = 4096;

fn default_max_concurrent_requests() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    (cores * DEFAULT_INFLIGHT_PER_CORE).max(DEFAULT_INFLIGHT_FLOOR)
}

pub(crate) fn effective_max_concurrent_requests(configured: i32) -> Option<usize> {
    match configured {
        0 => None,
        n if n < 0 => Some(default_max_concurrent_requests()),
        n => usize::try_from(n).ok(),
    }
}

fn spec_holds_requests(document: &PolicySpec) -> bool {
    document
        .admissions
        .iter()
        .any(|(name, admission)| admission.holds() && document.names_admission(name))
}

fn spec_uses_labeled_pools(document: &PolicySpec) -> bool {
    document
        .bindings
        .iter()
        .any(|binding| !binding.labels.is_empty())
}

pub struct AppContextBuilder {
    client: Option<Client>,
    uses_custom_client: bool,
    default_request_timeout_secs: Option<u64>,
    router_config: Option<RouterConfig>,
    rate_limiter: Option<Arc<TokenBucket>>,
    auto_bound: Option<Arc<AutoAdmissionBound>>,
    rate_limit_manager: Option<Arc<RateLimitManager>>,
    tokenizer_registry: Option<Arc<TokenizerRegistry>>,
    worker_registry: Option<Arc<WorkerRegistry>>,
    worker_follower: Option<Arc<ListFollower>>,
    stated_name: Option<String>,
    spec_file_watch: Option<Arc<SpecFileWatch>>,
    engine_connector: Arc<dyn EngineConnector>,
    policy_registry: Option<Arc<PolicyRegistry>>,
    gateway: Option<Arc<Gateway>>,
    response_storage: Option<Arc<dyn ResponseStorage>>,
    conversation_storage: Option<Arc<dyn ConversationStorage>>,
    conversation_item_storage: Option<Arc<dyn ConversationItemStorage>>,
    worker_monitor: Option<Arc<WorkerMonitor>>,
    worker_job_queue: Option<Arc<OnceLock<Arc<JobQueue>>>>,
    workflow_engines: Option<Arc<WorkflowEnginesSlot>>,
    mcp_orchestrator: Option<Arc<OnceLock<Arc<McpOrchestrator>>>>,
    mcp_format_registry: Option<FormatRegistry>,
    wasm_manager: Option<Arc<WasmModuleManager>>,
    kv_event_monitor: Option<Arc<KvEventMonitor>>,
    webrtc_bind_addr: Option<std::net::IpAddr>,
    webrtc_stun_server: Option<String>,
}

impl WorkflowHost for AppContext {
    type Generation = ModelWorkerSnapshot;
    type RegistrationNotes = RegistrationNotes;

    fn worker_registry(&self) -> &Arc<WorkerRegistry> {
        &self.worker_registry
    }

    fn worker_client_cache(&self) -> &WorkerHttpClientCache {
        &self.worker_client_cache
    }

    fn registration_settings(&self) -> &RegistrationSettings {
        &self.registration_settings
    }

    fn discovers_zmq_ranks(&self) -> bool {
        !self.follows_controller()
    }

    fn withholds_its_key_from_grpc(&self) -> bool {
        true
    }

    fn engine_connector(&self) -> Arc<dyn EngineConnector> {
        Arc::clone(&self.engine_connector)
    }

    fn pool_backend_tls(&self, key: &InferencePoolKey) -> Option<Arc<BackendTlsPolicyConfig>> {
        self.pool_backend_tls.get(key)
    }

    fn pool_backend_tls_registry(&self) -> Option<Arc<PoolBackendTlsRegistry>> {
        Some(Arc::clone(&self.pool_backend_tls))
    }
}

impl AppContext {
    pub fn builder() -> AppContextBuilder {
        AppContextBuilder::new()
    }

    pub(crate) fn follows_controller(&self) -> bool {
        self.worker_follower.is_some()
    }

    /// Create AppContext from config with all components initialized.
    pub fn from_config(
        router_config: RouterConfig,
        request_timeout_secs: u64,
        webrtc_bind_addr: Option<std::net::IpAddr>,
        webrtc_stun_server: Option<String>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Self, String>> + Send>> {
        Self::from_config_with_extensions(
            router_config,
            request_timeout_secs,
            webrtc_bind_addr,
            webrtc_stun_server,
            None,
            None,
        )
    }

    pub(crate) fn from_config_with_extensions(
        router_config: RouterConfig,
        request_timeout_secs: u64,
        webrtc_bind_addr: Option<std::net::IpAddr>,
        webrtc_stun_server: Option<String>,
        connector: Option<Arc<dyn EngineConnector>>,
        policy_stages: Option<StageRegistry>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Self, String>> + Send>> {
        Box::pin(async move {
            Box::pin(AppContextBuilder::from_config_with_extensions(
                router_config,
                request_timeout_secs,
                webrtc_bind_addr,
                webrtc_stun_server,
                connector,
                policy_stages,
            ))
            .await?
            .build()
            .map_err(|e| e.to_string())
        })
    }
}

fn has_https_worker(config: &RouterConfig) -> bool {
    use crate::config::RoutingMode;

    let https = |url: &str| url.starts_with("https://");
    match &config.mode {
        RoutingMode::Regular { worker_urls }
        | RoutingMode::OpenAI { worker_urls }
        | RoutingMode::Anthropic { worker_urls }
        | RoutingMode::Gemini { worker_urls } => worker_urls.iter().any(|url| https(url)),
        RoutingMode::PrefillDecode {
            prefill_urls,
            decode_urls,
            ..
        } => {
            prefill_urls.iter().any(|(url, _)| https(url))
                || decode_urls.iter().any(|url| https(url))
        }
        RoutingMode::EncodePrefillDecode {
            encode_urls,
            prefill_urls,
            decode_urls,
            ..
        } => {
            encode_urls
                .iter()
                .chain(prefill_urls)
                .any(|(url, _)| https(url))
                || decode_urls.iter().any(|url| https(url))
        }
    }
}

fn shed_retry_after_secs(interval: Duration) -> u64 {
    interval.as_secs() + u64::from(interval.subsec_nanos() != 0)
}

/// A controller keeps one session under a name, so two gateways stating one name end each other's
/// session; port 0 gets a random name. 253 bytes is the controller's bound on a stated name.
fn gateway_name(hostname: Option<String>, port: u16) -> String {
    hostname
        .filter(|host| !host.is_empty() && port != 0)
        .map(|host| format!("{host}-{port}"))
        .filter(|name| name.len() <= 253 && smg_grand_central::store::token(name))
        .unwrap_or_else(|| format!("smg-{}", uuid::Uuid::now_v7()))
}

const CONTROLLER_ROOT: &str = "--grand-central-ca-cert-path";
const CONTROLLER_CERT: &str = "--grand-central-client-cert-path";
const CONTROLLER_KEY: &str = "--grand-central-client-key-path";

pub(crate) fn controller_tls(cfg: &RouterConfig) -> Result<(Option<Tls>, Option<String>), String> {
    let paths = (
        cfg.grand_central_ca_cert_path.as_ref(),
        cfg.grand_central_client_cert_path.as_ref(),
        cfg.grand_central_client_key_path.as_ref(),
    );
    let req = |a, b| Err(format!("Grand Central: {a} requires {b}"));
    let (ca, pair) = match paths {
        (None, None, None) => return Ok((None, None)),
        (None, Some(_), _) => return req(CONTROLLER_CERT, CONTROLLER_ROOT),
        (None, None, Some(_)) => return req(CONTROLLER_KEY, CONTROLLER_ROOT),
        (Some(ca), None, None) => (ca, None),
        (Some(ca), Some(c), Some(k)) => (ca, Some((c, k))),
        (Some(_), Some(_), None) => return req(CONTROLLER_CERT, CONTROLLER_KEY),
        (Some(_), None, Some(_)) => return req(CONTROLLER_KEY, CONTROLLER_CERT),
    };
    let root = PemFile::of(CONTROLLER_ROOT, ca.clone());
    root.check_as_root()
        .map_err(|e| format!("Grand Central: {e}"))?;
    let Some((c, k)) = pair else {
        return Ok((Some(Tls::of(root, None)), None));
    };
    let id = ClientIdentity::of(
        PemFile::of(CONTROLLER_CERT, c.clone()),
        PemFile::of(CONTROLLER_KEY, k.clone()),
    );
    let subject = id.check().map_err(|e| format!("Grand Central: {e}"))?;
    Ok((Some(Tls::of(root, Some(id))), Some(subject)))
}

type SpecInForce = (PolicySpec, AppliedSpec);

type SpecChecked = (
    Option<SpecInForce>,
    Option<StageRegistry>,
    Option<SchedulerSettings>,
);

impl AppContextBuilder {
    pub fn new() -> Self {
        Self::new_with_connector(None)
    }

    fn new_with_connector(connector: Option<Arc<dyn EngineConnector>>) -> Self {
        Self {
            client: None,
            uses_custom_client: false,
            default_request_timeout_secs: None,
            router_config: None,
            rate_limiter: None,
            auto_bound: None,
            rate_limit_manager: None,
            tokenizer_registry: None,
            worker_registry: None,
            worker_follower: None,
            stated_name: None,
            spec_file_watch: None,
            engine_connector: connector.map_or_else(BackendConnector::shared, Fronting::around),
            policy_registry: None,
            gateway: None,
            response_storage: None,
            conversation_storage: None,
            conversation_item_storage: None,
            worker_monitor: None,
            worker_job_queue: None,
            workflow_engines: None,
            mcp_orchestrator: None,
            mcp_format_registry: None,
            wasm_manager: None,
            kv_event_monitor: None,
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
        }
    }

    pub fn client(mut self, client: Client) -> Self {
        self.client = Some(client);
        self.uses_custom_client = true;
        self
    }

    pub fn router_config(mut self, router_config: RouterConfig) -> Self {
        self.router_config = Some(router_config);
        self
    }

    pub fn rate_limiter(mut self, rate_limiter: Option<Arc<TokenBucket>>) -> Self {
        self.rate_limiter = rate_limiter;
        self
    }

    /// Sets the tenant rate limiter to one the caller built, instead of one built from the
    /// configuration.
    pub fn rate_limit_manager(mut self, rate_limit_manager: Option<Arc<RateLimitManager>>) -> Self {
        self.rate_limit_manager = rate_limit_manager;
        self
    }

    fn maybe_rate_limit_manager(mut self, config: &RouterConfig) -> Result<Self, String> {
        self.rate_limit_manager = RateLimitManager::from_config(config)?;
        Ok(self)
    }

    pub fn tokenizer_registry(mut self, tokenizer_registry: Arc<TokenizerRegistry>) -> Self {
        self.tokenizer_registry = Some(tokenizer_registry);
        self
    }

    pub fn worker_registry(mut self, worker_registry: Arc<WorkerRegistry>) -> Self {
        self.worker_registry = Some(worker_registry);
        self
    }

    pub fn policy_registry(mut self, policy_registry: Arc<PolicyRegistry>) -> Self {
        self.policy_registry = Some(policy_registry);
        self
    }

    pub fn gateway(mut self, gateway: Option<Arc<Gateway>>) -> Self {
        self.gateway = gateway;
        self
    }

    pub fn response_storage(mut self, response_storage: Arc<dyn ResponseStorage>) -> Self {
        self.response_storage = Some(response_storage);
        self
    }

    pub fn conversation_storage(
        mut self,
        conversation_storage: Arc<dyn ConversationStorage>,
    ) -> Self {
        self.conversation_storage = Some(conversation_storage);
        self
    }

    pub fn conversation_item_storage(
        mut self,
        conversation_item_storage: Arc<dyn ConversationItemStorage>,
    ) -> Self {
        self.conversation_item_storage = Some(conversation_item_storage);
        self
    }

    pub fn worker_monitor(mut self, worker_monitor: Option<Arc<WorkerMonitor>>) -> Self {
        self.worker_monitor = worker_monitor;
        self
    }

    pub fn worker_job_queue(mut self, worker_job_queue: Arc<OnceLock<Arc<JobQueue>>>) -> Self {
        self.worker_job_queue = Some(worker_job_queue);
        self
    }

    pub fn workflow_engines(mut self, workflow_engines: Arc<WorkflowEnginesSlot>) -> Self {
        self.workflow_engines = Some(workflow_engines);
        self
    }

    pub fn mcp_orchestrator(
        mut self,
        mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
    ) -> Self {
        self.mcp_orchestrator = Some(mcp_orchestrator);
        self
    }

    pub fn mcp_format_registry(mut self, registry: FormatRegistry) -> Self {
        self.mcp_format_registry = Some(registry);
        self
    }

    pub fn wasm_manager(mut self, wasm_manager: Option<Arc<WasmModuleManager>>) -> Self {
        self.wasm_manager = wasm_manager;
        self
    }

    pub fn kv_event_monitor(mut self, kv_event_monitor: Option<Arc<KvEventMonitor>>) -> Self {
        self.kv_event_monitor = kv_event_monitor;
        self
    }

    pub fn webrtc_bind_addr(mut self, addr: Option<std::net::IpAddr>) -> Self {
        self.webrtc_bind_addr = addr;
        self
    }

    pub fn webrtc_stun_server(mut self, server: Option<String>) -> Self {
        self.webrtc_stun_server = server;
        self
    }

    pub fn build(self) -> Result<AppContext, AppContextBuildError> {
        let router_config = self
            .router_config
            .ok_or(AppContextBuildError::MissingField("router_config"))?;
        // The configuration's liveness budgets (the stall, wedge and stale
        // thresholds and the warm-up slice, see `smg_worker::health::liveness`) take
        // effect for every context built from it, the server's and a test's
        // alike. They are process-wide and the first call wins, so a
        // constructor that builds the policy registry itself configures them
        // before that build (`from_config` and the test harness do).
        // This call covers a context assembled without such a constructor.
        liveness::configure_from(router_config.worker_liveness_budgets());
        crate::rayon_pool::build().map_err(AppContextBuildError::InvalidConfig)?;
        let configured_reasoning_parser = router_config.reasoning_parser.clone();
        let configured_tool_parser = router_config.tool_call_parser.clone();

        if let Err(why) = check_names(
            configured_tool_parser.as_deref(),
            configured_reasoning_parser.as_deref(),
        ) {
            let symphony_tables: Vec<&str> = symphony::formats::Table::ALL
                .iter()
                .map(|table| table.name())
                .collect();
            tracing::error!(
                tool_call_parser = ?configured_tool_parser,
                reasoning_parser = ?configured_reasoning_parser,
                symphony_tables = %symphony_tables.join(", "),
                reason = %why,
                "Invalid parser configuration"
            );
            return Err(AppContextBuildError::InvalidConfig(why.into()));
        }
        let by_alias = read_by_alias(
            router_config
                .model_aliases
                .iter()
                .map(|(alias, served)| (alias.as_str(), served.as_str())),
        )
        .into();

        let worker_registry = self
            .worker_registry
            .ok_or(AppContextBuildError::MissingField("worker_registry"))?;
        let policy_registry = self
            .policy_registry
            .ok_or(AppContextBuildError::MissingField("policy_registry"))?;
        if let Some(wait) =
            router_config.worker_url_cleanup_wait_for(policy_registry.keeps_classic_policies())
        {
            worker_registry.enable_url_cleanup(wait);
        }
        let worker_job_queue = self
            .worker_job_queue
            .ok_or(AppContextBuildError::MissingField("worker_job_queue"))?;

        let prefill_admission =
            usize::try_from(router_config.prefill_max_inflight_requests_per_worker)
                .ok()
                .filter(|max| *max > 0)
                .map(|max| {
                    Arc::new(PrefillAdmission::new(
                        max,
                        router_config.effective_prefill_queue_size(),
                        Duration::from_secs(router_config.effective_prefill_queue_timeout_secs()),
                    ))
                });
        if let Some(admission) = prefill_admission
            .as_ref()
            .filter(|_| router_config.effective_prefill_queue_size() > 0)
        {
            start_prefill_admission_notifier(&worker_registry, admission)?;
        }
        // Where no runtime is entered nothing warms the hash rings, and the first reader of a
        // generation fills its ring.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            policy_registry.keep_rings_warm(&worker_registry, &runtime);
        }

        let inflight_tracker = InFlightRequestTracker::new();
        let worker_service = Arc::new(WorkerService::with_gateway_instance(
            worker_registry.clone(),
            worker_job_queue.clone(),
            router_config.clone(),
            inflight_tracker.instance_id(),
        ));

        let client = self
            .client
            .ok_or(AppContextBuildError::MissingField("client"))?;
        let worker_client_cache = Arc::new(WorkerHttpClientCache::new(
            router_config.worker_http_client_settings(),
        ));
        if self.uses_custom_client {
            worker_client_cache.pin_default_client(Arc::new(client.clone()));
        } else if let Some(timeout_secs) = self.default_request_timeout_secs {
            if timeout_secs != router_config.request_timeout_secs {
                worker_client_cache.set_default_request_timeout_secs(timeout_secs);
            }
        }
        let registration_settings = router_config.registration_settings();
        let gateway_auth = AuthConfig::with_tenant_keys(
            router_config.api_key.clone(),
            &router_config.tenant_api_keys,
        );
        policy_registry
            .callers()
            .follow_serving_keys(gateway_auth.clone());

        // Under a Grand Central controller, RL control calls use the CA-only follower cache so no
        // gateway client certificate is presented to followed workers.
        let rl_client_cache = self
            .worker_follower
            .as_ref()
            .and_then(|follower| follower.http_client_cache())
            .unwrap_or_else(|| Arc::clone(&worker_client_cache));
        let rl = rl_adapter::build_rl_state(&worker_registry, &rl_client_cache, &router_config);
        if let Some(ref rl) = rl {
            let remote = router_config.grand_central_address.is_some();
            rl.set_cache_flush_hook(crate::server::rl_flush_hook(&policy_registry, remote));
        }
        let tokenizer_registry = self
            .tokenizer_registry
            .ok_or(AppContextBuildError::MissingField("tokenizer_registry"))?;
        let multimodal_config_registry = Arc::new(
            MultimodalConfigRegistry::with_tokenizer_registry(Arc::clone(&tokenizer_registry)),
        );
        Ok(AppContext {
            gateway_auth,
            client,
            router_config,
            rate_limiter: self.rate_limiter,
            auto_bound: self.auto_bound,
            rate_limit_manager: self.rate_limit_manager,
            tokenizer_registry,
            multimodal_config_registry,
            media_connector: OnceLock::new(),
            tokenizer_load_failures: Arc::new(TokenizerLoadFailures::new()),
            worker_loaded_tokenizers: Arc::new(DashSet::new()),
            worker_registry,
            worker_follower: self.worker_follower,
            stated_name: self.stated_name,
            _spec_file_watch: self.spec_file_watch,
            engine_connector: self.engine_connector,
            prefill_admission,
            policy_registry,
            gateway: self.gateway,
            response_storage: self
                .response_storage
                .ok_or(AppContextBuildError::MissingField("response_storage"))?,
            conversation_storage: self
                .conversation_storage
                .ok_or(AppContextBuildError::MissingField("conversation_storage"))?,
            conversation_item_storage: self.conversation_item_storage.ok_or(
                AppContextBuildError::MissingField("conversation_item_storage"),
            )?,
            worker_monitor: self.worker_monitor,
            configured_reasoning_parser,
            configured_tool_parser,
            by_alias,
            worker_job_queue,
            workflow_engines: self
                .workflow_engines
                .ok_or(AppContextBuildError::MissingField("workflow_engines"))?,
            mcp_orchestrator: self
                .mcp_orchestrator
                .ok_or(AppContextBuildError::MissingField("mcp_orchestrator"))?,
            mcp_format_registry: self.mcp_format_registry.unwrap_or_default(),
            wasm_manager: self.wasm_manager,
            worker_service,
            worker_client_cache,
            pool_backend_tls: Arc::new(PoolBackendTlsRegistry::new()),
            registration_settings,
            inflight_tracker,
            kv_event_monitor: self.kv_event_monitor,
            rl,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: self.webrtc_bind_addr,
            webrtc_stun_server: self.webrtc_stun_server,
        })
    }

    /// A builder with every component made from `router_config`, ready for [`Self::build`].
    pub async fn from_config(
        router_config: RouterConfig,
        request_timeout_secs: u64,
        webrtc_bind_addr: Option<std::net::IpAddr>,
        webrtc_stun_server: Option<String>,
    ) -> Result<Self, String> {
        Box::pin(Self::from_config_with_extensions(
            router_config,
            request_timeout_secs,
            webrtc_bind_addr,
            webrtc_stun_server,
            None,
            None,
        ))
        .await
    }

    async fn from_config_with_extensions(
        router_config: RouterConfig,
        request_timeout_secs: u64,
        webrtc_bind_addr: Option<std::net::IpAddr>,
        webrtc_stun_server: Option<String>,
        connector: Option<Arc<dyn EngineConnector>>,
        policy_stages: Option<StageRegistry>,
    ) -> Result<Self, String> {
        // The policy document is checked first, before the stores, storage hooks and listeners, so
        // a refused document ends the start in its own words.
        let (policy, policy_stages, caps) = Self::spec_checked(&router_config, policy_stages)?;
        let policy_stages = policy_stages.map(Arc::new);
        ConfigValidator::validate_grand_central_address(&router_config)
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        let under_controller = router_config.grand_central_address.is_some();
        let mut copies = None;
        if let Some(document) = policy.as_ref().and_then(|(spec, _)| spec.for_copies()) {
            let stock = || Arc::new(router_config.stage_table(None));
            let stages = policy_stages.clone().unwrap_or_else(stock);
            let spec = router_config.hosted_policy(&document, &stages);
            spec.map_err(|refused| format!("Grand Central: {refused}"))?;
            let config = router_config.clone();
            let specs: CopySpecs = Box::new(move |own| {
                config
                    .hosted_policy(own, &stages)
                    .map_err(|error| error.to_string())
            });
            copies = Some((document, specs));
        }
        let supplied = router_config.policy_spec.is_some();
        let (respec, pushed_stages) = match (policy.is_some(), under_controller) {
            (true, false) if supplied => (
                Some(Self::respec(&router_config, None, caps.clone())),
                policy_stages,
            ),
            (true, false) => (
                Some(Self::respec(&router_config, policy_stages, caps.clone())),
                None,
            ),
            (_, true) => (None, policy_stages),
            (false, false) => (None, None),
        };
        ProviderProfile::register_model_aliases(
            router_config
                .model_aliases
                .iter()
                .map(|(alias, canonical)| (alias.as_str(), canonical.as_str())),
        );
        // The configuration's liveness budgets take effect before the policy
        // registry is built below (the first call wins; `build` keeps its
        // call for a context assembled without this constructor).
        liveness::configure_from(router_config.worker_liveness_budgets());
        // Ahead of the first work on rayon's pool: the storage hook's compile.
        crate::rayon_pool::build()?;
        let holds = policy.as_ref().is_some_and(|(d, _)| spec_holds_requests(d));
        Ok(Self::new_with_connector(connector)
            .with_client(&router_config, request_timeout_secs)?
            .maybe_rate_limiter(&router_config, holds)
            .maybe_rate_limit_manager(&router_config)?
            .with_tokenizer_registry()
            .with_worker_registry()
            .with_policy_registry(&router_config)
            .with_storage(&router_config)
            .await?
            .with_worker_monitor(&router_config)?
            .with_worker_job_queue()
            .with_workflow_engines()
            .with_mcp_orchestrator(&router_config)
            .await?
            .with_wasm_manager(&router_config)
            .with_kv_event_monitor()
            .with_engine(policy, copies, respec, under_controller)?
            .with_worker_follower(&router_config, pushed_stages, caps)?
            .with_auto_bound()
            .webrtc_bind_addr(
                webrtc_bind_addr.or_else(|| Some(default_bind_addr(&router_config.host))),
            )
            .webrtc_stun_server(
                webrtc_stun_server.or_else(|| Some("stun.l.google.com:19302".to_string())),
            )
            .router_config(router_config))
    }

    fn with_client(mut self, config: &RouterConfig, timeout_secs: u64) -> Result<Self, String> {
        let has_tls_config = config.client_identity.is_some() || !config.ca_certificates.is_empty();
        let tls_required = has_tls_config || has_https_worker(config);

        // Idle pooled connections must expire before the backend's keep-alive closes them (engines
        // default to 5s), or checkout races the server's FIN.
        let pool_idle_timeout = pool_idle_timeout(config.upstream_pool_idle_timeout_secs);
        // Parsed once: the builder closure runs again if the first build fails for want of a root
        // store.
        let identity = config
            .client_identity
            .as_deref()
            .map(reqwest::Identity::from_pem)
            .transpose()
            .map_err(|e| format!("Failed to create client identity: {e}"))?;
        let ca_certificates = config
            .ca_certificates
            .iter()
            .map(|pem| reqwest::Certificate::from_pem(pem))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("Failed to add CA certificate: {e}"))?;
        if has_tls_config {
            debug!("Using rustls TLS backend for TLS/mTLS connections");
        }
        if identity.is_some() {
            debug!("mTLS client authentication enabled");
        }
        if !ca_certificates.is_empty() {
            debug!(
                "Added {} CA certificate(s) for worker verification",
                ca_certificates.len()
            );
        }

        let make_builder = || {
            let mut client_builder = worker_client_builder()
                .pool_idle_timeout(pool_idle_timeout)
                .pool_max_idle_per_host(500)
                .timeout(Duration::from_secs(timeout_secs))
                // Kept below the request timeout so a dark host fails as a connect timeout; under a
                // 1 s request timeout the two timers race.
                .connect_timeout(Duration::from_secs(connect_timeout_secs_below(
                    DEFAULT_CONNECT_TIMEOUT_SECS,
                    timeout_secs,
                )))
                .tcp_nodelay(true)
                .tcp_keepalive(Some(Duration::from_secs(30)));
            if has_tls_config {
                client_builder = client_builder.use_rustls_tls();
            }
            if let Some(identity) = &identity {
                client_builder = client_builder.identity(identity.clone());
            }
            for cert in &ca_certificates {
                client_builder = client_builder.add_root_certificate(cert.clone());
            }
            client_builder
        };
        let client = build_client(make_builder, tls_required, "HTTP client")?;

        self.client = Some(client);
        self.default_request_timeout_secs = Some(timeout_secs);
        Ok(self)
    }

    fn maybe_rate_limiter(mut self, config: &RouterConfig, spec_holds: bool) -> Self {
        let auto = config.uses_auto_admission_bound();
        let bypassed =
            config.max_concurrent_requests < 0 && !config.priority_scheduler_enabled && spec_holds;
        let capacity = match effective_max_concurrent_requests(config.max_concurrent_requests) {
            None => {
                info!(
                    "Admission bound disabled (max_concurrent_requests = 0): in-flight requests are unbounded"
                );
                if !config.priority_scheduler_enabled {
                    Metrics::set_admission_inflight_limit(0);
                }
                self.rate_limiter = None;
                return self;
            }
            Some(bound) if bypassed => {
                match config.rate_limit_tokens_per_second.filter(|&t| t > 0) {
                    Some(rps) => info!(
                        rps,
                        burst = bound,
                        "Standing admission bound disabled for all traffic while a policy spec scheduler holds requests; the rate limit still applies"
                    ),
                    None => info!(
                        "Admission bound disabled for all traffic while a policy spec scheduler holds requests"
                    ),
                }
                bound
            }
            Some(bound) if auto => {
                info!(
                    "Admission bound: automatic, starting at {bound} in-flight requests (90% of single-model healthy servers' max_running_requests shared across gateways when any reports; fallback: {DEFAULT_INFLIGHT_PER_CORE} per core, at least {DEFAULT_INFLIGHT_FLOOR}; --max-concurrent-requests overrides it, 0 disables it)"
                );
                bound
            }
            Some(bound) if config.max_concurrent_requests < 0 => {
                info!(
                    "Admission bound: at most {bound} in-flight requests (default: {DEFAULT_INFLIGHT_PER_CORE} per available core, at least {DEFAULT_INFLIGHT_FLOOR}; --max-concurrent-requests overrides it, 0 disables it)"
                );
                bound
            }
            Some(bound) => {
                info!(
                    "Admission bound: at most {bound} in-flight requests (max_concurrent_requests)"
                );
                bound
            }
        };
        if !config.priority_scheduler_enabled {
            Metrics::set_admission_inflight_limit(if bypassed { 0 } else { capacity });
        }
        // No refill unless configured: the cap bounds standing concurrency, not admission rate.
        let rate_limit_tokens = config
            .rate_limit_tokens_per_second
            .filter(|&t| t > 0)
            .unwrap_or(0);
        let bucket = Arc::new(TokenBucket::new(capacity, rate_limit_tokens as usize));
        if bypassed {
            let _ = bucket.set_bound(capacity, Some(true));
        }
        if auto {
            self.auto_bound = Some(AutoAdmissionBound::new(Arc::clone(&bucket), capacity));
        }
        self.rate_limiter = Some(bucket);
        self
    }

    fn with_auto_bound(self) -> Self {
        if let (Some(bound), Some(reg)) = (&self.auto_bound, &self.worker_registry) {
            bound.watch_workers(Arc::clone(reg));
        }
        self
    }

    fn with_tokenizer_registry(mut self) -> Self {
        self.tokenizer_registry = Some(Arc::new(TokenizerRegistry::new()));
        self
    }

    fn with_worker_registry(mut self) -> Self {
        self.worker_registry = Some(Arc::new(
            WorkerRegistry::new().with_engine_connector(Arc::clone(&self.engine_connector)),
        ));
        self
    }

    fn with_policy_registry(mut self, config: &RouterConfig) -> Self {
        let p = PolicyRegistry::of_config(config).with_outer_limiter(self.rate_limiter.clone());
        self.policy_registry = Some(Arc::new(p));
        self
    }

    async fn with_storage(mut self, config: &RouterConfig) -> Result<Self, String> {
        let hook: Option<Arc<dyn smg_data_connector::hooks::StorageHook>> =
            match &config.storage_hook_wasm_path {
                Some(path) => {
                    let bytes = tokio::fs::read(path)
                        .await
                        .map_err(|e| format!("failed to read WASM storage hook at {path}: {e}"))?;
                    let wasm_hook =
                        tokio::task::spawn_blocking(move || smg_wasm::WasmStorageHook::new(&bytes))
                            .await
                            .map_err(|e| format!("WASM compilation task panicked: {e}"))?
                            .map_err(|e| {
                                format!("failed to compile WASM storage hook at {path}: {e}")
                            })?;
                    debug!("loaded WASM storage hook from {path}");
                    Some(Arc::new(wasm_hook))
                }
                None => None,
            };

        let storage_config = StorageFactoryConfig {
            backend: &config.history_backend,
            oracle: config.oracle.as_ref(),
            postgres: config.postgres.as_ref(),
            redis: config.redis.as_ref(),
            memory: config.memory.as_ref(),
            hook,
        };
        let bundle = create_storage(storage_config).await?;

        self.response_storage = Some(bundle.response_storage);
        self.conversation_storage = Some(bundle.conversation_storage);
        self.conversation_item_storage = Some(bundle.conversation_item_storage);

        Ok(self)
    }

    fn with_worker_monitor(mut self, config: &RouterConfig) -> Result<Self, String> {
        let policy_registry = self
            .policy_registry
            .as_ref()
            .ok_or_else(|| "policy_registry must be set before load monitor".to_string())?
            .clone();
        let registry = self
            .worker_registry
            .as_ref()
            .ok_or_else(|| "worker_registry must be set before load monitor".to_string())?
            .clone();
        let interval = config.load_monitor_interval_secs;
        let (engine_metrics, conditional) = (config.engine_metrics, config.disable_load_monitoring);
        let monitor = WorkerMonitor::new(
            registry,
            Arc::clone(&policy_registry),
            interval,
            engine_metrics,
            conditional,
        );
        let monitor = Arc::new(match config.load_monitor_interval_ms {
            Some(millis) => monitor.with_interval(Duration::from_millis(millis)),
            None => monitor,
        });
        policy_registry.set_load_receiver(Some(monitor.subscribe()));
        // Retry-After uses the configured interval even when gRPC pushes load.
        overload::set_shed_retry_after_secs(shed_retry_after_secs(config.load_monitor_interval()));
        if let Some(registry) = self.worker_registry.as_ref() {
            registry.set_overload_shed(config.shed_word_in_force());
        }
        pd_admission::configure(config.pd_admission_wait_secs, config.disable_pd_admission);
        self.worker_monitor = Some(monitor);
        Ok(self)
    }

    fn policy_in_force(
        config: &RouterConfig,
        stages: Option<&StageRegistry>,
        caps: Option<&SchedulerSettings>,
    ) -> Result<Option<(PolicySpec, AppliedSpec)>, String> {
        if !config.grand_central {
            return Ok(None);
        }
        ConfigValidator::validate_scheduler_beside_a_waiting_pair(config)
            .and_then(|()| ConfigValidator::validate_prefill_admission_beside_a_spec(config))
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        if !config.engine_decides() {
            info!(
                "Grand Central on and placing no request: mode = {} places its requests by no routing policy",
                config.mode_type()
            );
            return Ok(None);
        }
        let stock = config.stage_table(None);
        let stages = stages.unwrap_or(&stock);
        let document = config
            .policy_document_in_force_over(stages, caps)
            .map_err(|refused| format!("Grand Central: {}", config.settings_refusal(&refused)))?;
        let checked = config.hosted_policy(&document, stages);
        let spec = checked.map_err(|refused| format!("Grand Central: {refused}"))?;
        let mut entries = document.index.values();
        if config.policy_spec.is_none() && entries.any(|entry| entry.kind == IndexKind::Hash) {
            let block = spec.block_size().max(1);
            let most = u32::try_from(spec.max_block_hashes()).unwrap_or(u32::MAX);
            let past = spec.boundaries_past_hashes();
            if !past.is_empty() {
                let reach = u64::from(most) * u64::from(block);
                tracing::warn!(
                    "Grand Central: cache_index = hash: cache_boundaries {past:?} lie past the {reach} tokens a request is hashed to at the document's block size of {block} tokens, so cache_aware remembers no prefill-decode pair at them unless the model's workers report a larger block"
                );
            }
        }
        let left = config
            .left_out(&document, stages)
            .map_err(|refused| format!("Grand Central: {}", config.settings_refusal(&refused)))?;
        if !left.is_empty() {
            if config.classic_can_start() {
                let records: Vec<String> = left.iter().map(ToString::to_string).collect();
                let refusal = format!(
                    "the policy spec these flags mean binds no plan for the requests that need these plans: {}",
                    records.join("; ")
                );
                return Err(format!(
                    "Grand Central: {}",
                    config.with_classic_way_back(refusal)
                ));
            }
            tracing::warn!("Grand Central: {}", left_out_line(&left));
        }
        config
            .supplied_shed_word()
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        for warning in config.overload_warnings(&document, &spec) {
            tracing::warn!("Grand Central: {warning}");
        }
        Ok(Some((document, spec)))
    }

    pub(crate) fn spec_checked(
        config: &RouterConfig,
        stages: Option<StageRegistry>,
    ) -> Result<SpecChecked, String> {
        let stages = stages.map(|own| config.stage_table(Some(own)));
        let caps = config
            .grand_central
            .then(|| config.scheduler_caps())
            .flatten();
        let policy = Self::policy_in_force(config, stages.as_ref(), caps.as_ref())?;
        Ok((policy, stages, caps))
    }

    fn with_engine(
        self,
        policy: Option<(PolicySpec, AppliedSpec)>,
        copies: Option<(PolicySpec, CopySpecs)>,
        respec: Option<Respec>,
        pushed: bool,
    ) -> Result<Self, String> {
        let Some((document, spec)) = policy else {
            return Ok(self);
        };
        if let Some(bound) = &self.auto_bound {
            bound.set_spec(
                spec_holds_requests(&document),
                spec_uses_labeled_pools(&document),
            );
        }
        let unset = |field: &str| format!("{field} must be set before Grand Central");
        let policies = self
            .policy_registry
            .as_ref()
            .ok_or_else(|| unset("policy_registry"))?;
        let registry = self
            .worker_registry
            .as_ref()
            .ok_or_else(|| unset("worker_registry"))?;
        let monitor = self
            .worker_monitor
            .as_ref()
            .ok_or_else(|| unset("worker_monitor"))?;
        let cache_events = self
            .kv_event_monitor
            .as_ref()
            .ok_or_else(|| unset("kv_event_monitor"))?;
        let events = Some(cache_events);
        let later = respec.is_some() || pushed;
        let data = WorkerData::of(
            Arc::clone(registry) as Arc<dyn Members>,
            Some(monitor.subscribe()),
            Self::engine_caches(&document, &spec, events, policies, registry, later),
        );
        Self::start_engine(spec, data, policies, registry, respec)?;
        if let Some((document, specs)) = copies {
            let (workers, loads) = (Arc::clone(registry), monitor.subscribe());
            let copies = Copies::of(document, specs, workers, Some(loads), events.cloned());
            policies.copies.get_or_init(|| Box::leak(Box::new(copies)));
        }
        Ok(self)
    }

    fn respec(
        config: &RouterConfig,
        stages: Option<Arc<StageRegistry>>,
        caps: Option<SchedulerSettings>,
    ) -> Respec {
        let config = config.clone();
        let stages = stages.unwrap_or_else(|| Arc::new(config.stage_table(None)));
        Box::new(move |labels, generation| {
            config.hosted_policy_with_caps(labels, generation, &stages, caps.as_ref())
        })
    }

    fn engine_caches(
        document: &PolicySpec,
        spec: &AppliedSpec,
        events: Option<&Arc<KvEventMonitor>>,
        policies: &PolicyRegistry,
        workers: &WorkerRegistry,
        later: bool,
    ) -> Option<Arc<dyn CacheIndexes>> {
        if spec.needs().sent_prefixes {
            policies.lend_trees(document, spec.block_size(), workers);
        }
        let caches = EngineCaches::of(events.cloned(), policies.lent_cell(), later)?;
        Some(Arc::new(caches) as Arc<dyn CacheIndexes>)
    }

    fn start_engine(
        spec: AppliedSpec,
        data: WorkerData,
        policies: &PolicyRegistry,
        workers: &Arc<WorkerRegistry>,
        respec: Option<Respec>,
    ) -> Result<(), String> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            format!("Grand Central: the engine's task needs a Tokio runtime: {error}")
        })?;
        // One engine for the life of the process: its placements borrow it.
        let (engine, task) = InProcess::start(spec, data);
        // The engine's task holds nothing a shutdown waits for; it ends with the runtime.
        runtime.spawn(task);
        // The maker stands before the engine does: a registration finds
        // both, or no engine and decides nothing.
        if let Some(respec) = respec {
            policies.set_respec(respec, Arc::clone(workers));
        }
        policies.set_engine(engine);
        Ok(())
    }

    fn with_worker_follower(
        mut self,
        config: &RouterConfig,
        stages: Option<Arc<StageRegistry>>,
        caps: Option<SchedulerSettings>,
    ) -> Result<Self, String> {
        let Some(address) = &config.grand_central_address else {
            return Ok(self.with_spec_watch(config, stages, caps));
        };
        {
            use smg_grand_central::{
                service::worker_follower::WorkerFollowerSettings, store::MemoryStore,
                worker_host::Objects,
            };

            let unset = |field: &str| format!("{field} must be set before the worker follower");
            let registry = self
                .worker_registry
                .as_ref()
                .ok_or_else(|| unset("worker_registry"))?;
            let policies = self
                .policy_registry
                .as_ref()
                .ok_or_else(|| unset("policy_registry"))?;
            let followed_cache = Arc::new(WorkerHttpClientCache::new(
                config.followed_worker_http_client_settings(),
            ));
            let objects = Objects::new(Arc::clone(registry))
                .with_connector(Arc::clone(&self.engine_connector))
                .with_model_aliases(config.model_aliases.clone())
                .with_circuit_breaker(config.registration_settings().circuit_breaker)
                .with_http_clients(Arc::clone(&followed_cache));
            let objects = Arc::new(objects);
            let (tls, subject) = controller_tls(config)?;
            let name = subject
                .unwrap_or_else(|| gateway_name(std::env::var("HOSTNAME").ok(), config.port));
            let dial = match &tls {
                Some(tls) if tls.identity.is_some() => ", under mutual TLS",
                Some(_) => ", under TLS",
                None => "",
            };
            info!(
                "Grand Central: gateway {name} follows the workers of the controller at {address}{dial}"
            );
            self.stated_name = Some(name.clone());
            let store = Arc::new(MemoryStore::new());
            let engine = policies.engine().ok_or(
                "Grand Central must be started before the reader of its controller's specs",
            )?;
            objects.state_overload_roles(&store, engine.spec().overload_roles(), &|| false);
            let peer = WorkerFollowerSettings::of(address.clone(), tls, name).with_engine(engine);
            let followed_windows =
                pd_admission::FollowedDecodeWindows::new(registry, config.disable_pd_admission);
            let followed_registry = Arc::clone(registry);
            let followed_objects = Arc::clone(&objects);
            let mut keeper = LinkKeeper::start(peer, store, Arc::clone(&objects), move || {
                followed_windows.drain(&followed_registry, &followed_objects);
            });
            // Under a controller there are no copies, which alone would share the stages.
            let stages = stages.and_then(Arc::into_inner);
            let stages = stages.unwrap_or_else(|| config.stage_table(None));
            let denied = config.denied_view_headers().map(str::to_owned);
            keeper.link().say_breaker_vetoes();
            policies.set_controller(keeper.under_controller(objects));
            let (policies, workers) = (Arc::clone(policies), Arc::clone(registry));
            let unstated = config.max_concurrent_requests < 0 && !config.priority_scheduler_enabled;
            let limiter = self.rate_limiter.as_ref().filter(|_| unstated);
            let (bypass, fallback) = (
                limiter.map(Arc::downgrade),
                default_max_concurrent_requests(),
            );
            keeper.read_pushes(engine, stages, denied.into(), move |document, spec| {
                let holds = spec_holds_requests(&document);
                policies.put_pushed(engine, &workers, document, spec)?;
                let bucket = bypass.as_ref().and_then(std::sync::Weak::upgrade);
                if bucket.is_some_and(|b| b.set_bound(fallback, Some(holds))) {
                    let new = if holds { 0 } else { fallback };
                    Metrics::set_admission_inflight_limit(new);
                    info!(new, spec_holds = holds, "Admission bound updated");
                }
                Ok(())
            });
            let follower = ListFollower {
                keeper: parking_lot::Mutex::new(Some(keeper)),
                http_client_cache: Some(followed_cache),
            };
            self.worker_follower = Some(Arc::new(follower));
        }
        Ok(self)
    }

    /// Routes derive their pair classes at startup, so changing `plans.pd-pair.pairing` requires a
    /// restart.
    fn with_spec_watch(
        mut self,
        config: &RouterConfig,
        stages: Option<Arc<StageRegistry>>,
        caps: Option<SchedulerSettings>,
    ) -> Self {
        let (Some(_), Some(path)) = (&config.policy_spec, &config.policy_spec_path) else {
            return self;
        };
        let (policies, workers) = (self.policy_registry.clone(), self.worker_registry.clone());
        let engine = policies.as_ref().and_then(|policies| policies.engine());
        let (Some(engine), Some(policies), Some(workers)) = (engine, policies, workers) else {
            return self;
        };
        let pairing = config.pd_pairing_in_force();
        let own = || config.stage_table(None).into();
        let st = stages.clone().unwrap_or_else(own);
        let check_st = Arc::clone(&st);
        let mut edited = config.clone();
        let check = move |document: PolicySpec| {
            let asks =
                document.explain.sample != 0 || document.issued_session_headers().next().is_some();
            edited.policy_spec = Some(document);
            let checked = Self::policy_in_force(&edited, stages.as_deref(), caps.as_ref())?;
            if edited.pd_pairing_in_force() != pairing
                || asks && !engine.keeps_sample() && !engine.issues_session_ids()
            {
                return Err("Grand Central: the edit turns `plans.pd-pair.pairing`, or turns on `explain.sample` or `issue_session_id` under a spec with neither: this gateway reads each at its start alone: restart it".to_owned());
            }
            if let Some(doc) = checked.as_ref().and_then(|(d, _)| d.for_copies()) {
                let err = |e| format!("Grand Central: {e}");
                edited.hosted_policy(&doc, &check_st).map_err(err)?;
            }
            Ok(checked)
        };
        let streams = self
            .kv_event_monitor
            .clone()
            .zip(self.worker_monitor.clone());
        let copies = st.sends_copies().then(|| {
            *policies.copies.get_or_init(|| {
                let cfg = config.clone();
                let specs: CopySpecs =
                    Box::new(move |o| cfg.hosted_policy(o, &st).map_err(|e| e.to_string()));
                let (e, l) = streams.clone().map(|(e, l)| (e, l.subscribe())).unzip();
                let c = Copies::of(None, specs, Arc::clone(&workers), l, e);
                Box::leak(Box::new(c))
            })
        });
        let runtime = tokio::runtime::Handle::current();
        let bound = self.auto_bound.as_ref().map(Arc::downgrade);
        let put = move |document: PolicySpec, spec| -> Result<(), SpecRejected> {
            let holds = spec_holds_requests(&document);
            let labeled_pools = spec_uses_labeled_pools(&document);
            let next = document.for_copies();
            let live = || policies.put_pushed(engine, &workers, document, spec);
            match copies {
                Some(c) => runtime.block_on(c.swap(next, live))?,
                None => live()?,
            }
            if let Some(bound) = bound.as_ref().and_then(std::sync::Weak::upgrade) {
                bound.set_spec(holds, labeled_pools);
            }
            if let Some((events, loads)) = streams.clone() {
                let (policies, workers) = (Arc::clone(&policies), Arc::clone(&workers));
                // No shutdown waits for it: a stream it has not moved yet ends with the process.
                runtime.spawn(async move {
                    follow_spec(&events, &loads, &policies, &workers).await;
                });
            }
            Ok(())
        };
        let watch = SpecFileWatch::start(path.into(), engine, check, put);
        self.spec_file_watch = Some(Arc::new(watch));
        self
    }

    /// Starts Grand Central's engine for a context a test builds by hand, with the start's own two
    /// steps and nothing added: `policy_in_force`, then `start_engine`.
    #[cfg(any(test, feature = "test-util"))]
    pub fn start_engine_by_hand(
        config: &RouterConfig,
        stages: Option<&StageRegistry>,
        policies: &PolicyRegistry,
        registry: &Arc<WorkerRegistry>,
        monitor: &WorkerMonitor,
    ) -> Result<(), String> {
        let caps = config.scheduler_caps();
        if let Some((document, spec)) = Self::policy_in_force(config, stages, caps.as_ref())? {
            let respec = stages.is_none().then(|| Self::respec(config, None, caps));
            let later = respec.is_some();
            let data = WorkerData::of(
                Arc::clone(registry) as Arc<dyn Members>,
                Some(monitor.subscribe()),
                Self::engine_caches(&document, &spec, None, policies, registry, later),
            );
            Self::start_engine(spec, data, policies, registry, respec)?;
        }
        Ok(())
    }

    /// Starts Grand Central's engine for a bench, which has no context or load monitor:
    /// `policy_in_force` over the stock stages, then `start_engine`.
    #[cfg(any(test, feature = "test-util"))]
    pub fn start_engine_for_bench(
        config: &RouterConfig,
        policies: &PolicyRegistry,
        registry: &Arc<WorkerRegistry>,
        loads: Option<LoadReceiver>,
    ) -> Result<(), String> {
        let caps = config.scheduler_caps();
        if let Some((document, spec)) = Self::policy_in_force(config, None, caps.as_ref())? {
            let data = WorkerData::of(
                Arc::clone(registry) as Arc<dyn Members>,
                loads,
                Self::engine_caches(&document, &spec, None, policies, registry, true),
            );
            let respec = Some(Self::respec(config, None, caps));
            Self::start_engine(spec, data, policies, registry, respec)?;
        }
        Ok(())
    }

    fn with_worker_job_queue(mut self) -> Self {
        self.worker_job_queue = Some(Arc::new(OnceLock::new()));
        self
    }

    fn with_workflow_engines(mut self) -> Self {
        self.workflow_engines = Some(Arc::new(WorkflowEnginesSlot::new()));
        self
    }

    async fn with_mcp_orchestrator(mut self, router_config: &RouterConfig) -> Result<Self, String> {
        let mcp_orchestrator_lock = Arc::new(OnceLock::new());

        let config = mcp_bootstrap_config(router_config.mcp_config.as_ref());
        debug!(
            max_connections = config.pool.max_connections,
            proxy = config.proxy.is_some(),
            "Initializing MCP orchestrator; config-file servers register through the job queue"
        );

        let orchestrator = McpOrchestrator::new(config)
            .await
            .map_err(|e| format!("Failed to initialize MCP orchestrator: {e}"))?;
        if let Some(mcp_config) = router_config.mcp_config.as_ref() {
            orchestrator
                .note_configured_static_servers(mcp_config.servers.iter().map(|s| s.name.clone()));
        }

        mcp_orchestrator_lock
            .set(Arc::new(orchestrator))
            .map_err(|_| "Failed to set MCP orchestrator in OnceLock".to_string())?;

        self.mcp_orchestrator = Some(mcp_orchestrator_lock);
        self.mcp_format_registry = Some(FormatRegistry::new());
        Ok(self)
    }

    fn with_kv_event_monitor(mut self) -> Self {
        let monitor = Arc::new(KvEventMonitor::new());
        debug!("Created KV event monitor for the workers' KV-event and load streams");
        if let Some(worker_monitor) = &self.worker_monitor {
            monitor.set_load_sink(worker_monitor);
        }
        if let Some(registry) = &self.worker_registry {
            monitor.set_worker_registry(registry);
        }
        monitor.start_stats_task();

        if let Some(ref registry) = self.policy_registry {
            registry.set_kv_event_monitor(Some(Arc::clone(&monitor)));
            monitor.follow_peers(registry);
        }

        self.kv_event_monitor = Some(monitor);
        self
    }

    fn with_wasm_manager(mut self, config: &RouterConfig) -> Self {
        self.wasm_manager = if config.enable_wasm {
            Some(Arc::new(WasmModuleManager::new(
                WasmRuntimeConfig::default(),
            )))
        } else {
            None
        };
        self
    }
}

impl Default for AppContextBuilder {
    fn default() -> Self {
        Self::new()
    }
}

fn mcp_bootstrap_config(file: Option<&smg_mcp::McpConfig>) -> smg_mcp::McpConfig {
    let mut config = file.cloned().unwrap_or_default();
    config.servers.clear();
    config.with_env_proxy()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use openai_protocol::worker::{HealthCheckConfig, WorkerSpec, WorkerStatus};
    use smg_worker::{
        connection::engine::NO_ENGINE_CONNECTOR,
        identity::basic::{ConnectionMode, Worker, WorkerType},
        kv_events::SubscriptionKind,
        test_support::RefusedAddress,
    };
    use tracing_test::traced_test;

    use super::*;
    use crate::{
        config::types::PolicyConfig,
        routers::{
            common::{
                prefill_admission::{test_support::select_worker, PrefillAdmissionAttempt},
                snapshot::test_support::worker_of,
            },
            grpc::backend_client::BasicWorkerBuilder,
        },
    };

    async fn spawn_echo_server() -> String {
        let app = axum::Router::new().route("/probe", axum::routing::get(|| async { "ok" }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind echo server");
        let addr = listener.local_addr().expect("echo server address");
        #[expect(
            clippy::disallowed_methods,
            reason = "test server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("echo serve");
        });
        format!("http://{addr}/probe")
    }

    #[test]
    fn child_with_client_without_native_roots() {
        use smg_worker::connection::http_client::no_root_store;

        if std::env::var(no_root_store::CASE).is_err() {
            return;
        }
        AppContextBuilder::new()
            .with_client(&RouterConfig::default(), 5)
            .expect("a gateway without TLS configuration starts without a root store");
    }

    #[test]
    #[cfg_attr(
        any(target_vendor = "apple", windows, target_os = "android"),
        ignore = "the native verifier does not use SSL_CERT_FILE/SSL_CERT_DIR"
    )]
    fn the_gateway_client_builds_without_a_native_root_store() {
        use smg_worker::connection::http_client::no_root_store;

        no_root_store::run(
            &no_root_store::test_name(module_path!(), "child_with_client_without_native_roots"),
            "plaintext",
        );
    }

    #[test]
    fn https_worker_urls_make_tls_required() {
        use crate::config::RoutingMode;

        let with_worker = |url: &str| RouterConfig {
            mode: RoutingMode::Regular {
                worker_urls: vec![url.to_string()],
            },
            ..RouterConfig::default()
        };
        assert!(!has_https_worker(&with_worker("http://worker:8000")));
        assert!(has_https_worker(&with_worker("https://worker:8443")));
    }

    fn built_client(upstream_http2: bool) -> Client {
        let config = RouterConfig {
            upstream_http2,
            ..RouterConfig::default()
        };
        AppContextBuilder::new()
            .with_client(&config, 5)
            .expect("client builds")
            .client
            .expect("client set")
    }

    #[tokio::test]
    async fn shared_client_ignores_upstream_http2() {
        let url = spawn_echo_server().await;
        let resp = built_client(true)
            .get(&url)
            .send()
            .await
            .expect("h1 request");
        assert_eq!(resp.version(), http::Version::HTTP_11);
        assert_eq!(resp.text().await.expect("body"), "ok");
    }

    #[tokio::test]
    async fn default_client_stays_http1() {
        let url = spawn_echo_server().await;
        let resp = built_client(false)
            .get(&url)
            .send()
            .await
            .expect("h1 request");
        assert_eq!(resp.version(), http::Version::HTTP_11);
        assert_eq!(resp.text().await.expect("body"), "ok");
    }

    async fn ten_tokens_and_no_refill(rate_limit_tokens_per_second: Option<i32>) {
        let config = RouterConfig {
            max_concurrent_requests: 10,
            rate_limit_tokens_per_second,
            ..RouterConfig::default()
        };
        let bucket = AppContextBuilder::new()
            .maybe_rate_limiter(&config, false)
            .rate_limiter
            .expect("rate limiter should be enabled");

        assert!(bucket.try_acquire(10.0).is_ok());
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(bucket.try_acquire(1.0).is_err());

        bucket.return_tokens_sync(1.0);
        assert!(bucket.try_acquire(1.0).is_ok());
    }

    #[tokio::test]
    async fn unset_rate_limit_defaults_to_no_refill() {
        ten_tokens_and_no_refill(None).await;
    }

    #[test]
    fn unset_concurrency_cap_gets_a_host_derived_bound() {
        let bucket = AppContextBuilder::new()
            .maybe_rate_limiter(&RouterConfig::default(), false)
            .rate_limiter
            .expect("the unset cap must still bound in-flight requests");
        let bound = default_max_concurrent_requests();
        assert!(bound >= DEFAULT_INFLIGHT_FLOOR);

        for admitted in 0..bound {
            assert!(
                bucket.try_acquire(1.0).is_ok(),
                "request {admitted} is within the bound of {bound}"
            );
        }
        assert!(
            bucket.try_acquire(1.0).is_err(),
            "the request past the bound must be rejected, not admitted"
        );

        bucket.return_tokens_sync(1.0);
        assert!(bucket.try_acquire(1.0).is_ok());
    }

    #[test]
    fn zero_concurrency_cap_disables_admission_control() {
        let config = RouterConfig {
            max_concurrent_requests: 0,
            ..RouterConfig::default()
        };
        assert!(AppContextBuilder::new()
            .maybe_rate_limiter(&config, false)
            .rate_limiter
            .is_none());
    }

    #[tokio::test]
    async fn explicit_zero_rate_limit_disables_refill() {
        ten_tokens_and_no_refill(Some(0)).await;
    }

    fn config_with_policy(policy: PolicyConfig) -> RouterConfig {
        RouterConfig {
            policy,
            ..Default::default()
        }
    }

    fn kv_monitor_created_for(policy: PolicyConfig) -> bool {
        let config = config_with_policy(policy);
        AppContextBuilder::new()
            .with_policy_registry(&config)
            .with_kv_event_monitor()
            .kv_event_monitor
            .is_some()
    }

    #[test]
    fn worker_monitor_wires_load_receiver_into_policies() {
        use crate::policies::as_cache_aware;

        let mut config = config_with_policy(PolicyConfig::CacheAware {
            cache_threshold: 0.5,
            balance_abs_threshold: 32,
            balance_rel_threshold: 1.1,
            eviction_interval_secs: 0,
            max_tree_size: 1000,
            block_size: 16,
            balance_token_usage_threshold: 1.0,
            overload_token_usage_threshold: 1.0,
            overlap_decay: 1.0,
            selection_temperature: 0.0,
            cache_index: Default::default(),
            cache_ttl_secs: None,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
        });
        config.grand_central = false;
        let builder = AppContextBuilder::new()
            .with_client(&config, 5)
            .expect("client builds")
            .with_worker_registry()
            .with_policy_registry(&config)
            .with_worker_monitor(&config)
            .expect("worker monitor builds");

        let policy = builder
            .policy_registry
            .as_ref()
            .expect("policy registry set")
            .get_default_policy();
        let cache_aware = as_cache_aware(policy.as_ref()).expect("default policy is cache-aware");
        assert!(cache_aware.has_load_receiver_for_test());
    }

    #[test]
    fn the_worker_monitor_takes_its_interval_in_milliseconds_over_the_seconds() {
        let built_with = |millis: Option<u64>| {
            let config = RouterConfig {
                load_monitor_interval_secs: 5,
                load_monitor_interval_ms: millis,
                ..config_with_policy(PolicyConfig::RoundRobin)
            };
            AppContextBuilder::new()
                .with_client(&config, 5)
                .expect("client builds")
                .with_worker_registry()
                .with_policy_registry(&config)
                .with_worker_monitor(&config)
                .expect("worker monitor builds")
                .worker_monitor
                .expect("the worker monitor")
                .interval()
        };
        assert_eq!(built_with(Some(250)), Duration::from_millis(250));
        assert_eq!(built_with(None), Duration::from_secs(5));
    }

    #[test]
    fn the_sheds_retry_after_raises_a_fraction_to_the_next_second() {
        for (millis, seconds) in [(100, 1), (250, 1), (1_000, 1), (1_500, 2), (10_000, 10)] {
            assert_eq!(
                shed_retry_after_secs(Duration::from_millis(millis)),
                seconds,
                "{millis} ms"
            );
        }
    }

    #[test]
    fn every_policy_creates_the_kv_event_monitor() {
        assert!(kv_monitor_created_for(PolicyConfig::Passthrough));
        assert!(kv_monitor_created_for(PolicyConfig::RoundRobin));
        assert!(kv_monitor_created_for(PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        }));
        assert!(kv_monitor_created_for(PolicyConfig::cache_aware(
            0.5, 32, 1.1, 30, 1000
        )));
    }

    #[test]
    fn a_cache_aware_policy_from_a_worker_label_gets_the_kv_event_monitor() {
        use crate::policies::as_cache_aware;

        let mut config = config_with_policy(PolicyConfig::Random);
        config.grand_central = false;
        let builder = AppContextBuilder::new()
            .with_policy_registry(&config)
            .with_kv_event_monitor();
        assert!(builder.kv_event_monitor.is_some());
        let registry = builder
            .policy_registry
            .as_ref()
            .expect("policy registry set");
        let policy = registry.on_worker_added("affine", Some("cache_aware"));
        let cache_aware =
            as_cache_aware(policy.as_ref()).expect("the label's policy is cache-aware");
        assert!(cache_aware.kv_event_monitor_is_set_for_test());
    }

    #[tokio::test]
    async fn a_dropped_context_lets_its_worker_monitor_go() {
        let mut config = RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked();
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None)
            .await
            .expect("a context");
        let monitor = Arc::downgrade(context.worker_monitor.as_ref().expect("the worker monitor"));
        drop(context);
        assert!(
            monitor.upgrade().is_none(),
            "the worker monitor outlives its context"
        );
    }

    #[tokio::test]
    async fn the_start_lends_the_engine_the_token_trees_its_document_reads() {
        use std::time::Instant;

        use openai_protocol::worker::RuntimeType;

        use crate::routers::common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::{test_support::grpc_worker, RoutingPool},
        };

        let started = |policy: PolicyConfig| async {
            let mut config = config_with_policy(policy);
            config.grand_central = true;
            config.health_check.disable_health_check = true;
            let context = AppContext::from_config(config, 30, None, None).await;
            context.expect("a context")
        };
        let plain = started(PolicyConfig::RoundRobin).await;
        assert!(plain.policy_registry.engine().is_some());
        assert!(plain.policy_registry.lent_trees().is_none());

        let context = started(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)).await;
        let trees = context.policy_registry.lent_trees();
        let trees = trees.expect("the start made the trees");
        for at in 0..4 {
            let url = format!("grpc://w{at}:9000");
            let worker = grpc_worker(&url, "m", RuntimeType::Vllm, &[]);
            context.worker_registry.register(worker).expect("a worker");
        }
        let turn = |said: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(said),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &context.worker_registry,
                &context.policy_registry,
                "m",
                RoutingPool::GrpcPipelineRegular,
                None,
                inputs,
                Stated::nothing,
            );
            placed.expect("a worker").into_worker().url().to_owned()
        };
        let mut said: Vec<u32> = (0..256).collect();
        let first = turn(&said);
        for next in 1..8_u32 {
            said.extend(next * 1_000_000..next * 1_000_000 + 16);
            assert_eq!(turn(&said), first, "turn {next}");
        }
        let tree = trees.token_tree("m");
        let held: Vec<String> = tree.get_tenant_token_counts().into_keys().collect();
        assert_eq!(held, [first.as_str()]);

        let registry = &context.worker_registry;
        registry.remove_by_url(&first).expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while !tree.get_tenant_token_counts().is_empty() {
            assert!(Instant::now() < bound, "the trees' task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        let mut paged = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        if let PolicyConfig::CacheAware { block_size, .. } = &mut paged {
            *block_size = 8;
        }
        let supplied = config_with_policy(paged.clone()).policy_document();
        let by_settings = started(paged).await.policy_registry.lent_trees();
        let by_settings = by_settings.expect("the start made the trees");
        assert_eq!(by_settings.token_tree("m").page_size(), 8);
        let mut config = RouterConfig {
            grand_central: true,
            policy_spec: Some(supplied.expect("the settings' document")),
            ..RouterConfig::default()
        };
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None).await;
        let by_document = context.expect("a context").policy_registry.lent_trees();
        let by_document = by_document.expect("the supplied document reads sent prefixes");
        assert_eq!(by_document.token_tree("m").page_size(), 8);

        let mut config = config_with_policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
        config.grand_central = true;
        let policies = Arc::new(PolicyRegistry::of_config(&config));
        let registry = Arc::new(WorkerRegistry::new());
        let monitor =
            WorkerMonitor::new(Arc::clone(&registry), Arc::clone(&policies), 1, false, true);
        let by_hand =
            AppContextBuilder::start_engine_by_hand(&config, None, &policies, &registry, &monitor);
        by_hand.expect("the settings' own document");
        assert!(policies.lent_trees().is_some());
    }

    #[tokio::test]
    async fn the_start_under_a_temperature_a_decay_or_an_accounting_time_places_requests() {
        for setting in [
            "selection_temperature",
            "overlap_decay",
            "selection_accounting_ttl_ms",
        ] {
            a_start_places_a_conversation(setting).await;
        }
    }

    #[tokio::test]
    async fn the_start_under_the_uncached_credit_places_requests() {
        a_start_places_a_conversation("balance_uncached_credit").await;
    }

    async fn a_start_places_a_conversation(setting: &str) {
        use openai_protocol::worker::RuntimeType;

        use crate::routers::common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::{test_support::grpc_worker, RoutingPool},
        };

        let mut policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        if let PolicyConfig::CacheAware {
            selection_temperature,
            overlap_decay,
            selection_accounting_ttl_ms,
            balance_uncached_credit,
            ..
        } = &mut policy
        {
            match setting {
                "selection_temperature" => *selection_temperature = 0.05,
                "overlap_decay" => *overlap_decay = 0.5,
                "balance_uncached_credit" => *balance_uncached_credit = true,
                _ => *selection_accounting_ttl_ms = 200,
            }
        }
        let mut config = config_with_policy(policy);
        config.grand_central = true;
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None).await;
        let context = context.expect("the gateway starts under the setting");
        assert!(
            context.policy_registry.engine().is_some(),
            "the engine runs"
        );
        for at in 0..4 {
            let url = format!("grpc://w{at}:9000");
            let worker = grpc_worker(&url, "m", RuntimeType::Vllm, &[]);
            context.worker_registry.register(worker).expect("a worker");
        }
        let turn = |said: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(said),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &context.worker_registry,
                &context.policy_registry,
                "m",
                RoutingPool::GrpcPipelineRegular,
                None,
                inputs,
                Stated::nothing,
            );
            placed.expect("a worker").into_worker().url().to_owned()
        };
        let mut said: Vec<u32> = (0..256).collect();
        let first = turn(&said);
        for next in 1..8_u32 {
            said.extend(next * 1_000_000..next * 1_000_000 + 16);
            assert_eq!(turn(&said), first, "turn {next}");
        }
    }

    #[tokio::test]
    async fn the_start_lends_the_engine_the_placement_map_a_hash_index_reads() {
        a_start_reads_the_placement_map_it_lends(false).await;
    }

    #[tokio::test]
    async fn the_start_under_the_uncached_credit_beside_a_hash_index_observes_no_match_ratio() {
        a_start_reads_the_placement_map_it_lends(true).await;
    }

    async fn a_start_reads_the_placement_map_it_lends(credits: bool) {
        use std::time::Instant;

        use kv_index::{hash_token_head, live_holders_in};
        use openai_protocol::worker::RuntimeType;

        use crate::{
            config::types::CacheIndexKind,
            routers::common::{
                placement::{select_single, PlacementInputs, Stated},
                snapshot::{test_support::grpc_worker, RoutingPool},
            },
        };

        let mut policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096);
        if let PolicyConfig::CacheAware {
            cache_index,
            cache_boundaries,
            balance_uncached_credit,
            ..
        } = &mut policy
        {
            *cache_index = CacheIndexKind::Hash;
            *cache_boundaries = vec![64, 256];
            *balance_uncached_credit = credits;
        }
        let mut config = config_with_policy(policy).unreported();
        config.grand_central = true;
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None).await;
        let context = context.expect("a context");
        let owner = context.policy_registry.lent_trees();
        let owner = owner.expect("the start made the owner of the map");
        for at in 0..4 {
            let url = format!("grpc://w{at}:9000");
            let worker = grpc_worker(&url, "m", RuntimeType::Vllm, &[]);
            context.worker_registry.register(worker).expect("a worker");
        }
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let scrape = recorder.handle();
        let turn = |said: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(said),
                ..PlacementInputs::default()
            };
            let placed = metrics::with_local_recorder(&recorder, || {
                select_single(
                    &context.worker_registry,
                    &context.policy_registry,
                    "m",
                    RoutingPool::GrpcPipelineRegular,
                    None,
                    inputs,
                    Stated::nothing,
                )
            });
            placed.expect("a worker").into_worker().url().to_owned()
        };
        let mut said: Vec<u32> = (0..256).collect();
        let first = turn(&said);
        for next in 1..8_u32 {
            said.extend(next * 1_000_000..next * 1_000_000 + 16);
            assert_eq!(turn(&said), first, "turn {next}");
        }
        let mut other: Vec<u32> = (0..64).collect();
        other.extend(9_000_000..9_000_400);
        assert_eq!(turn(&other), first, "the head of 64 tokens");
        let rendered = scrape.render();
        let selections = rendered
            .lines()
            .filter(|line| line.starts_with("smg_worker_selection_total{"));
        let counted: u64 = selections
            .filter_map(|line| line.rsplit_once(' ')?.1.parse::<u64>().ok())
            .sum();
        assert_eq!(counted, 9, "{rendered}");
        let ratio = "smg_cache_aware_match_ratio";
        assert!(
            !rendered.lines().any(|line| line.starts_with(ratio)),
            "{rendered}"
        );

        let map = owner.placement_map("m");
        let hour = Duration::from_secs(3_600);
        let holders = |prompt: &[u32], end: usize| {
            let key = (end, hash_token_head(None::<[u32; 2]>, &prompt[..end]));
            let names = |held: &[kv_index::PlacementHolder]| {
                let names = held.iter().map(|holder| holder.worker_url.clone());
                names.collect::<Vec<_>>()
            };
            live_holders_in(&map, key, Instant::now(), hour, names)
        };
        for (prompt, end) in [(&said, 64), (&said, 256), (&other, 256)] {
            let held = holders(prompt, end);
            assert_eq!(held, Some(vec![first.clone()]), "the head of {end}");
        }
        assert_eq!(map.len(), 3, "a key for each head written");

        let registry = &context.worker_registry;
        registry.remove_by_url(&first).expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while !map.is_empty() {
            assert!(Instant::now() < bound, "the map's task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test]
    async fn a_model_whose_index_holds_no_block_is_decided_in_the_lent_tree() {
        use std::time::Instant;

        use kv_index::{ContentHash, SequenceHash, StoredBlock};
        use openai_protocol::worker::RuntimeType;

        use crate::{
            kv_events::index_backend::{KvIndex, WorkerBlocks},
            routers::common::{
                placement::{select_single, PlacementInputs, Stated},
                snapshot::{test_support::grpc_worker, RoutingPool},
            },
        };

        let mut config = config_with_policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
        config.grand_central = true;
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None).await;
        let context = context.expect("a context");
        let trees = context.policy_registry.lent_trees();
        let tree = trees.expect("the start made the trees").token_tree("m");
        let monitor = context.kv_event_monitor.as_ref();
        let index = Arc::new(KvIndex::chain());
        monitor
            .expect("the monitor")
            .set_index("m", Arc::clone(&index));
        for at in 0..4 {
            let url = format!("grpc://w{at}:9000");
            let worker = grpc_worker(&url, "m", RuntimeType::Vllm, &[]);
            context.worker_registry.register(worker).expect("a worker");
        }
        let turn = |said: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(said),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &context.worker_registry,
                &context.policy_registry,
                "m",
                RoutingPool::GrpcPipelineRegular,
                None,
                inputs,
                Stated::nothing,
            );
            placed.expect("a worker").into_worker().url().to_owned()
        };
        let mut said: Vec<u32> = (0..256).collect();
        let first = turn(&said);
        for next in 1..8_u32 {
            said.extend(next * 1_000_000..next * 1_000_000 + 16);
            assert_eq!(turn(&said), first, "turn {next}");
        }
        let held: Vec<String> = tree.get_tenant_token_counts().into_keys().collect();
        assert_eq!(held, [first.as_str()]);

        let worker = index.intern_worker("grpc://w0:9000").expect("a number");
        let block = StoredBlock {
            seq_hash: SequenceHash(1),
            content_hash: ContentHash(101),
        };
        let stored = index.apply_stored(worker, &[block], None, &mut WorkerBlocks::default());
        stored.expect("a block stored");
        let counted = || tree.get_tenant_token_counts().into_values().sum::<usize>();
        let bound = Instant::now() + Duration::from_secs(60);
        let mut prompt = 100_u32;
        loop {
            let before = counted();
            prompt += 1;
            let fresh: Vec<u32> = (prompt * 1_000_000..prompt * 1_000_000 + 64).collect();
            turn(&fresh);
            if counted() == before {
                break;
            }
            assert!(Instant::now() < bound, "the list never left the tree");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    #[tokio::test]
    async fn the_start_lends_the_engine_the_string_trees_a_request_of_text_reads() {
        use std::{fmt::Write as _, time::Instant};

        use kv_index::TenantId;
        use openai_protocol::worker::RuntimeType;

        use crate::routers::common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::{test_support::grpc_worker, RoutingPool},
        };

        let mut config = config_with_policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096));
        config.grand_central = true;
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None).await;
        let context = context.expect("a context");
        let trees = context.policy_registry.lent_trees();
        let trees = trees.expect("the start made the trees");
        for at in 0..4 {
            let url = format!("grpc://w{at}:9000");
            let worker = grpc_worker(&url, "m", RuntimeType::Vllm, &[]);
            context.worker_registry.register(worker).expect("a worker");
        }
        let turn = |said: &str| {
            let inputs = PlacementInputs {
                text: Some(said),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &context.worker_registry,
                &context.policy_registry,
                "m",
                RoutingPool::GrpcPipelineRegular,
                None,
                inputs,
                Stated::nothing,
            );
            placed.expect("a worker").into_worker().url().to_owned()
        };
        let mut said: String = (0..16).map(|window| format!("{window:<64}")).collect();
        let first = turn(&said);
        for next in 1..8 {
            let words = format!("turn {next}");
            write!(said, "{words:<64}").expect("a string takes its words");
            assert_eq!(turn(&said), first, "turn {next}");
        }
        let tree = trees.string_tree("m");
        let found = tree.match_prefix_with_counts(&said);
        assert_eq!(found.matched_char_count, said.chars().count());
        assert_eq!(found.matched_tenants, [TenantId::from(first.as_str())]);
        let tokens = trees.token_tree("m").get_tenant_token_counts();
        assert!(tokens.is_empty(), "no token tree takes a prompt of text");

        let registry = &context.worker_registry;
        registry.remove_by_url(&first).expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while !tree.get_tenant_char_count().is_empty() {
            assert!(Instant::now() < bound, "the trees' task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    #[tokio::test]
    async fn a_context_built_on_a_runtime_fills_the_hash_rings_itself() {
        use openai_protocol::UNKNOWN_MODEL_ID;

        use crate::routers::common::snapshot::WorkerRegistryExt as _;

        let mut config = RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked();
        config.health_check.disable_health_check = true;
        let context = AppContext::from_config(config, 30, None, None)
            .await
            .expect("a context");
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://ring:8080")
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        context.worker_registry.register(worker).expect("a worker");

        let bound = std::time::Instant::now() + Duration::from_secs(30);
        while !context
            .worker_registry
            .get_routing_snapshot(UNKNOWN_MODEL_ID)
            .hash_ring_is_filled()
        {
            assert!(
                std::time::Instant::now() < bound,
                "no task filled the ring of the generation"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    fn a_providers_gateway_with_the_option_on() -> RouterConfig {
        let mut config = RouterConfig {
            mode: crate::config::RoutingMode::OpenAI {
                worker_urls: Vec::new(),
            },
            grand_central: true,
            ..RouterConfig::default()
        };
        config.health_check.disable_health_check = true;
        config
    }

    #[tokio::test]
    async fn a_providers_gateway_starts_with_the_option_on_and_runs_no_engine() {
        use crate::config::PdPairingMode;

        let config = RouterConfig {
            pd_pairing_mode: PdPairingMode::Strict,
            ..a_providers_gateway_with_the_option_on()
        };
        let context = AppContext::from_config(config, 30, None, None)
            .await
            .expect("the gateway starts");
        let registry = &context.policy_registry;
        assert!(registry.engine().is_none(), "no engine runs");
        assert!(registry.keeps_classic_policies());
        assert_eq!(registry.pd_pairing_mode(), PdPairingMode::Strict);
    }

    #[tokio::test]
    async fn a_document_supplied_to_a_providers_gateway_is_refused_at_the_start() {
        use smg_grand_central::document::PolicySpec;

        let config = RouterConfig {
            policy_spec: Some(PolicySpec::preset("round_robin").expect("a preset")),
            ..a_providers_gateway_with_the_option_on()
        };
        let words = config
            .policy_document()
            .expect_err("the mode has no document")
            .to_string();
        assert!(words.contains("openai"), "{words}");

        let refused = AppContext::from_config(config, 30, None, None)
            .await
            .expect_err("the start is refused");
        assert_eq!(refused, format!("Grand Central: {words}"));
    }

    #[tokio::test]
    async fn a_providers_mode_beside_other_routers_starts_the_engine() {
        let config = RouterConfig {
            enable_igw: true,
            ..a_providers_gateway_with_the_option_on()
        };
        let regular = RouterConfig {
            mode: RouterConfig::default().mode,
            ..config.clone()
        };
        assert_eq!(
            config.policy_document_in_force(),
            regular.policy_document_in_force(),
            "the regular document"
        );

        let context = AppContext::from_config(config, 30, None, None)
            .await
            .expect("the gateway starts");
        let registry = &context.policy_registry;
        assert!(registry.engine().is_some(), "the engine runs");
        assert!(!registry.keeps_classic_policies());
    }

    #[tokio::test]
    async fn the_start_alone_says_once_that_the_option_moves_nothing() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use crate::config::validation::ConfigValidator;

        const LINE: &str = "Grand Central on and placing no request: mode = openai";
        let config = a_providers_gateway_with_the_option_on();
        assert!(PolicyRegistry::of_config(&config).keeps_classic_policies());
        assert_eq!(config.pd_pairing_in_force(), config.pd_pairing_mode);
        ConfigValidator::validate_policy_document(&config).expect("no document to refuse");
        assert!(!logs.contain(LINE), "a reader other than the start said it");

        AppContext::from_config(config, 30, None, None)
            .await
            .expect("the gateway starts");
        logs.assert(|lines: &[&str]| {
            match lines.iter().filter(|line| line.contains(LINE)).count() {
                1 => Ok(()),
                said => Err(format!("the start said the line {said} times")),
            }
        });
    }

    #[tokio::test]
    async fn the_start_under_the_hash_index_runs_its_engine_and_says_nothing_of_it() {
        use smg_grand_central::document::Override;

        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use crate::config::{validation::ConfigValidator, CacheIndexKind, PolicyConfig};

        const LINE: &str = "cache_index = hash";
        let of_kind = |kind: CacheIndexKind| {
            let boundaries = vec![512, 2048];
            let mut config = RouterConfig {
                policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1_000),
                cache_boundaries: boundaries.clone(),
                grand_central: true,
                ..RouterConfig::default()
            };
            if let PolicyConfig::CacheAware {
                cache_index,
                cache_boundaries,
                ..
            } = &mut config.policy
            {
                *cache_index = kind;
                *cache_boundaries = boundaries;
            }
            config.health_check.disable_health_check = true;
            config
        };
        let hashed = of_kind(CacheIndexKind::Hash);
        let document = hashed
            .policy_document_in_force()
            .expect("the settings' document");
        let mut entries = document.index.values();
        assert!(entries.any(|entry| entry.kind == IndexKind::Hash));
        ConfigValidator::validate_policy_document(&hashed).expect("the start's check takes it");
        let step = |config: &RouterConfig| AppContextBuilder::policy_in_force(config, None, None);
        let off = RouterConfig {
            grand_central: false,
            ..hashed.clone()
        };
        assert!(matches!(step(&off), Ok(None)));
        assert!(matches!(step(&of_kind(CacheIndexKind::Tree)), Ok(Some(_))));
        let supplied = RouterConfig {
            policy_spec: Some(document.clone()),
            ..hashed.clone()
        };
        assert!(matches!(step(&supplied), Ok(Some(_))));
        let mut credited = hashed.clone();
        if let PolicyConfig::CacheAware {
            balance_uncached_credit,
            ..
        } = &mut credited.policy
        {
            *balance_uncached_credit = true;
        }
        assert!(
            matches!(step(&credited), Ok(Some(_))),
            "the check takes the uncached credit beside a hash index"
        );
        assert!(!logs.contain(LINE), "a step of the start said it");
        let mut unwritten = document.clone();
        unwritten.bindings[0].profile = Some("unwritten".into());
        let refused = RouterConfig {
            policy_spec: Some(unwritten),
            ..hashed.clone()
        };
        assert!(
            matches!(step(&refused), Err(refusal) if refusal.starts_with("Grand Central: ")),
            "the check refuses a binding whose profile is not written"
        );
        assert!(!logs.contain(LINE), "a refused start said it");
        let stock = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let mut overriding = stock
            .policy_document_in_force()
            .expect("the default settings' document");
        overriding.bindings[0].profile_override = Override::Allowed;
        let named = RouterConfig {
            policy_spec: Some(overriding),
            ..stock
        };
        let taken = step(&named);
        assert!(
            matches!(taken, Ok(Some(_))),
            "the check takes a request that names its profile: {:?}",
            taken.err()
        );

        let context = AppContext::from_config(hashed, 30, None, None)
            .await
            .expect("the gateway starts");
        let registry = &context.policy_registry;
        assert!(registry.engine().is_some(), "the engine runs");
        assert!(!logs.contain(LINE), "the start said it");
    }

    #[tokio::test]
    async fn the_start_says_once_which_boundaries_of_a_hash_index_key_no_pair() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use crate::config::{CacheIndexKind, PolicyConfig};

        const LINE: &str = "cache_index = hash";
        const SAID: &str = "cache_boundaries [65552, 131072] lie past the 65536 tokens a request is hashed to at the document's block size of 16 tokens, so cache_aware remembers no prefill-decode pair at them";
        let of_kind = |kind: CacheIndexKind| {
            let boundaries = vec![512, 65_552, 131_072];
            let mut config = RouterConfig {
                policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1_000),
                cache_boundaries: boundaries.clone(),
                grand_central: true,
                ..RouterConfig::default()
            };
            if let PolicyConfig::CacheAware {
                cache_index,
                cache_boundaries,
                ..
            } = &mut config.policy
            {
                *cache_index = kind;
                *cache_boundaries = boundaries;
            }
            config.health_check.disable_health_check = true;
            config
        };
        let hashed = of_kind(CacheIndexKind::Hash);
        let document = hashed
            .policy_document_in_force()
            .expect("the settings' document");
        let step = |config: &RouterConfig| AppContextBuilder::policy_in_force(config, None, None);
        let off = RouterConfig {
            grand_central: false,
            ..hashed.clone()
        };
        assert!(matches!(step(&off), Ok(None)));
        assert!(matches!(step(&of_kind(CacheIndexKind::Tree)), Ok(Some(_))));
        let supplied = RouterConfig {
            policy_spec: Some(document),
            ..hashed.clone()
        };
        assert!(matches!(step(&supplied), Ok(Some(_))));
        assert!(!logs.contain(LINE), "a step of the start said it");

        let context = AppContext::from_config(hashed, 30, None, None)
            .await
            .expect("the gateway starts");
        let registry = &context.policy_registry;
        assert!(registry.engine().is_some(), "the engine runs");
        logs.assert(|lines: &[&str]| {
            let said: Vec<_> = lines.iter().filter(|line| line.contains(LINE)).collect();
            match said.as_slice() {
                [line] if line.contains("WARN") && line.contains(SAID) => Ok(()),
                [line] => Err(format!("the start said it otherwise: {line}")),
                said => Err(format!("the start said the line {} times", said.len())),
            }
        });
    }

    #[tokio::test]
    async fn the_start_says_once_which_families_the_spec_in_force_leaves_out() {
        use smg_grand_central::document::{PlanName, RoutingSettingsError};

        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use crate::config::{PolicyConfig, RoutingKeyOverrideConfig, RoutingMode};

        const LINE: &str = "binds no plan for the requests that need these plans";
        let under = |headers: &[&str]| {
            let mut config = RouterConfig {
                enable_igw: true,
                grand_central: true,
                policy: PolicyConfig::ConsistentHashing,
                mode: RoutingMode::PrefillDecode {
                    prefill_urls: Vec::new(),
                    decode_urls: Vec::new(),
                    prefill_policy: Some(PolicyConfig::RoundRobin),
                    decode_policy: Some(PolicyConfig::RoundRobin),
                },
                routing_key_override: RoutingKeyOverrideConfig {
                    enabled: true,
                    headers: headers.iter().map(|&header| header.to_owned()).collect(),
                    ..RoutingKeyOverrideConfig::default()
                },
                ..RouterConfig::default()
            };
            config.health_check.disable_health_check = true;
            config
        };
        let left_out = |config: &RouterConfig| {
            let document = config.policy_document_in_force();
            let document = document.expect("the settings' document");
            let left = config.left_out(&document, &config.stage_table(None));
            left.expect("the planner's answer")
        };
        let unnamed = under(&["x-other"]);
        let left = left_out(&unnamed);
        let [record] = left.as_slice() else {
            panic!("one record, not {left:?}");
        };
        assert_eq!(record.plans, [PlanName::Epd, PlanName::Single]);
        let refusal = record.refusal.as_ref().expect("the plans' refusal");
        assert!(matches!(
            refusal,
            RoutingSettingsError::UnsupportedSetting {
                setting: "routing_key_override.headers",
                ..
            }
        ));
        let refusal = refusal.to_string();
        assert!(
            refusal.contains("x-smg-routing-key") && !refusal.contains("--grand-central off"),
            "{refusal}"
        );
        let said = format!(
            "Grand Central: the policy spec these flags mean binds no plan for the requests that need these plans: {}, {} ({refusal}); pass --grand-central off to keep the classic routing policies for this release",
            PlanName::Epd.name(),
            PlanName::Single.name()
        );
        let named = under(&["x-smg-routing-key"]);
        assert_eq!(left_out(&named), []);
        let off = RouterConfig {
            grand_central: false,
            ..unnamed.clone()
        };

        for (silent, engine) in [(off, false), (named, true)] {
            let context = AppContext::from_config(silent, 30, None, None)
                .await
                .expect("the gateway starts");
            assert_eq!(context.policy_registry.engine().is_some(), engine);
        }
        assert!(
            !logs.contain(LINE),
            "a start with no family left out said it"
        );

        let controlled = RouterConfig {
            grand_central_address: Some("ctrl:30100".to_owned()),
            ..unnamed.clone()
        };
        let refused = AppContext::from_config(unnamed, 30, None, None)
            .await
            .expect_err("the start is refused when flags leave a family unbound");
        assert_eq!(refused, said);

        // Under a controller `--grand-central off` cannot start: the start warns instead.
        let controlled_warn = left_out_line(&left_out(&controlled));
        match AppContextBuilder::policy_in_force(&controlled, None, None) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("the engine runs under a controller"),
            Err(refused) => panic!("a gateway under a controller starts: {refused}"),
        }

        let mut supplied = RouterConfig {
            enable_igw: true,
            policy_spec: Some(PolicySpec::preset("round_robin").expect("a preset")),
            ..RouterConfig::default()
        };
        supplied.health_check.disable_health_check = true;
        let supplied_warn = left_out_line(&left_out(&supplied));
        let context = AppContext::from_config(supplied, 30, None, None)
            .await
            .expect("a supplied spec leaving a family unbound still starts");
        assert!(context.policy_registry.engine().is_some());
        logs.assert(|lines: &[&str]| {
            let lines: Vec<_> = lines.iter().filter(|line| line.contains(LINE)).collect();
            match lines.as_slice() {
                [controller, spec]
                    if controller.contains("WARN")
                        && controller.contains(controlled_warn.as_str())
                        && spec.contains("WARN")
                        && spec.contains(supplied_warn.as_str()) =>
                {
                    Ok(())
                }
                other => Err(format!(
                    "expected the controller's warning, then the supplied spec's: {other:?}"
                )),
            }
        });
    }

    #[test]
    fn maybe_rate_limit_manager_disabled_is_ok_none() {
        let config = RouterConfig::default();
        let result = AppContextBuilder::new().maybe_rate_limit_manager(&config);
        assert!(result.is_ok());
        assert!(result.unwrap().rate_limit_manager.is_none());
    }

    #[test]
    fn maybe_rate_limit_manager_enabled_with_missing_file_fails_startup() {
        let config = RouterConfig::builder()
            .tenant_rate_limit_enabled(true)
            .tenant_rate_limit_config(Some("/nonexistent/rate_limit.yaml".to_string()))
            .build_unchecked();
        assert!(AppContextBuilder::new()
            .maybe_rate_limit_manager(&config)
            .is_err());
    }

    #[tokio::test]
    async fn maybe_rate_limit_manager_enabled_with_valid_policy_succeeds() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rate_limit.yaml");
        std::fs::write(
            &path,
            "default_policy:\n  tokens_per_minute: 1000\n  requests_per_minute: 60\n",
        )
        .unwrap();
        let config = RouterConfig::builder()
            .tenant_rate_limit_enabled(true)
            .tenant_rate_limit_config(Some(path.to_str().unwrap().to_string()))
            .build_unchecked();
        let result = AppContextBuilder::new().maybe_rate_limit_manager(&config);
        assert!(result.is_ok());
        assert!(result.unwrap().rate_limit_manager.is_some());
    }

    #[test]
    fn mcp_bootstrap_keeps_everything_but_the_server_list() {
        let file: smg_mcp::McpConfig = serde_yaml::from_str(
            r#"
servers:
  - name: "docs"
    protocol: sse
    url: "https://mcp.example.com/sse"
pool:
  max_connections: 7
proxy:
  https: "http://proxy.example:3128"
policy:
  default: deny
"#,
        )
        .unwrap();
        assert_eq!(file.servers.len(), 1);

        let config = mcp_bootstrap_config(Some(&file));
        assert!(
            config.servers.is_empty(),
            "servers register through the job queue"
        );
        assert_eq!(config.pool.max_connections, 7);
        assert_eq!(
            config
                .proxy
                .as_ref()
                .and_then(|proxy| proxy.https.as_deref()),
            Some("http://proxy.example:3128")
        );
        assert!(matches!(
            config.policy.default,
            smg_mcp::PolicyDecisionConfig::Deny
        ));

        assert!(mcp_bootstrap_config(None).servers.is_empty());
    }

    #[test]
    fn mcp_bootstrap_reads_the_proxy_from_the_environment_when_the_file_has_none() {
        std::env::set_var("MCP_HTTPS_PROXY", "http://env-proxy.example:3128");
        let config = mcp_bootstrap_config(None);
        std::env::remove_var("MCP_HTTPS_PROXY");
        assert_eq!(
            config
                .proxy
                .as_ref()
                .and_then(|proxy| proxy.https.as_deref()),
            Some("http://env-proxy.example:3128")
        );
    }

    #[tokio::test]
    async fn the_gateways_registry_connects_its_mesh_imports() {
        let refused = RefusedAddress::reserve();
        let registry = AppContextBuilder::new()
            .with_worker_registry()
            .worker_registry
            .expect("the registry");
        let mut spec = WorkerSpec::new(format!("grpc://{}", refused.addr()));
        spec.connection_mode = ConnectionMode::Grpc;
        registry.on_remote_worker_state(&smg_worker::registry::RemoteWorkerState {
            worker_id: "peer-w1".to_string(),
            model_id: "m".to_string(),
            url: spec.url.clone(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&spec).expect("a spec encodes"),
        });
        let import = registry.get_all().pop().expect("the import");
        assert_eq!(*import.connection_mode(), ConnectionMode::Grpc);

        match import.engine_connection().await {
            Ok(connection) => assert!(connection.is_some()),
            Err(refusal) => assert!(
                !refusal.to_string().contains(NO_ENGINE_CONNECTOR),
                "{refusal}"
            ),
        }
    }

    #[tokio::test]
    async fn worker_status_change_wakes_prefill_admission() {
        let registry = Arc::new(WorkerRegistry::new());
        let admission = Arc::new(PrefillAdmission::new(1, 1, Duration::from_secs(1)));
        start_prefill_admission_notifier(&registry, &admission).unwrap();

        let first = worker_of("http://prefill-1:8000", WorkerType::Prefill);
        registry.register(Arc::clone(&first)).unwrap();
        let occupied = admission.admit(None, select_worker(&first)).await.unwrap();

        let attempts = Arc::new(AtomicUsize::new(0));
        #[expect(
            clippy::disallowed_methods,
            reason = "test waiter must run concurrently with worker status changes"
        )]
        let waiting = tokio::spawn({
            let admission = Arc::clone(&admission);
            let registry = Arc::clone(&registry);
            let attempts = Arc::clone(&attempts);
            async move {
                admission
                    .admit(None, |capacity| {
                        attempts.fetch_add(1, Ordering::Relaxed);
                        let workers = registry.get_by_type(WorkerType::Prefill);
                        if workers.is_empty() {
                            return PrefillAdmissionAttempt::Unavailable;
                        }
                        workers
                            .iter()
                            .find(|worker| worker.is_available() && capacity.has_capacity(worker))
                            .map_or(PrefillAdmissionAttempt::AtCapacity, |worker| {
                                capacity.select(Arc::clone(worker), Arc::clone(worker))
                            })
                    })
                    .await
            }
        });

        tokio::time::timeout(Duration::from_secs(1), async {
            while admission.queued_requests() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        let second: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://prefill-2:8000")
                .worker_type(WorkerType::Prefill)
                .build(),
        );
        let second_id = registry.register(Arc::clone(&second)).unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while attempts.load(Ordering::Relaxed) < 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(admission.queued_requests(), 1);

        registry.transition_status(&second_id, WorkerStatus::Ready);
        let selected = tokio::time::timeout(Duration::from_secs(1), waiting)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        assert_eq!(selected.selected.url(), second.url());
        drop(selected);
        drop(occupied);
    }

    #[traced_test]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_kv_event_monitor_reads_the_apps_worker_registry() {
        let config = config_with_policy(PolicyConfig::Random);
        let builder = AppContextBuilder::new()
            .with_worker_registry()
            .with_policy_registry(&config)
            .with_kv_event_monitor();
        let monitor = builder
            .kv_event_monitor
            .as_ref()
            .expect("the monitor is built");
        let registry = builder
            .worker_registry
            .as_ref()
            .expect("the worker registry is built");
        // A port that refuses connections at once: the stream's task loops
        // on reconnects until `stop`, with no engine involved.
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:1")
                .connection_mode(ConnectionMode::Grpc)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );

        monitor
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        assert!(logs_contain(
            "no KV event stream for a worker the registry no longer holds"
        ));
        assert!(!logs_contain("Starting KV event subscription"));

        registry
            .register(Arc::clone(&worker))
            .expect("the worker registers");
        monitor
            .on_worker_added(&worker, SubscriptionKind::Loads)
            .await;
        assert!(logs_contain("Starting KV event subscription"));
        monitor.stop().await;
    }
}

#[cfg(test)]
mod effective_max_concurrent_requests_tests {
    use super::{default_max_concurrent_requests, effective_max_concurrent_requests};

    #[test]
    fn the_sentinels_resolve_to_off_the_default_and_the_value() {
        assert_eq!(effective_max_concurrent_requests(0), None);
        assert_eq!(
            effective_max_concurrent_requests(-1),
            Some(default_max_concurrent_requests())
        );
        assert_eq!(effective_max_concurrent_requests(7), Some(7));
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use std::sync::Arc;

    use smg_worker::connection::http_client::WorkerHttpClientCache;

    use super::{AppContext, AppContextBuilder, BackendConnector, WorkflowEnginesSlot};
    use crate::{
        admin::worker_service::WorkerService,
        config::RouterConfig,
        middleware::{AuthConfig, TokenBucket},
        observability::inflight_tracker::InFlightRequestTracker,
        policies::PolicyRegistry,
        routers::{
            common::{
                openai_bridge,
                placement::hold::placing_by,
                realtime::RealtimeRegistry,
                snapshot::{WorkerMonitor, WorkerRegistry},
            },
            grpc::multimodal::MultimodalConfigRegistry,
        },
        server::http_client,
    };

    /// A context whose engine places by the document of `router_config`.
    pub(crate) fn app_context_for_tests(
        router_config: RouterConfig,
        worker_registry: Arc<WorkerRegistry>,
    ) -> Arc<AppContext> {
        let policies = placing_by(&router_config, &worker_registry)
            .with_pd_pairing_mode(router_config.pd_pairing_mode);
        app_context_placed_by(policies, router_config, worker_registry)
    }

    /// For a test that sets its own engine: a registry keeps its first one.
    pub(crate) fn app_context_without_engine(
        router_config: RouterConfig,
        worker_registry: Arc<WorkerRegistry>,
    ) -> Arc<AppContext> {
        let policies = PolicyRegistry::for_engine(
            router_config.policy.clone(),
            router_config.routing_key_override.clone(),
        )
        .with_pd_pairing_mode(router_config.pd_pairing_mode);
        app_context_placed_by(policies, router_config, worker_registry)
    }

    /// A context with the engine started as the gateway starts it, so that a worker's label gives
    /// its model a policy.
    pub(crate) fn started_app_context(mut router_config: RouterConfig) -> AppContext {
        router_config.grand_central = true;
        let policies = PolicyRegistry::of_config(&router_config);
        let workers = Arc::new(WorkerRegistry::new());
        let context = app_context_placed_by(policies, router_config, Arc::clone(&workers));
        let policies = &context.policy_registry;
        let monitor =
            WorkerMonitor::new(Arc::clone(&workers), Arc::clone(policies), 1, false, true);
        AppContextBuilder::start_engine_by_hand(
            &context.router_config,
            None,
            policies,
            &workers,
            &monitor,
        )
        .expect("the settings' own spec");
        AppContext::clone(&context)
    }

    pub(crate) fn classic_app_context(router_config: RouterConfig) -> Arc<AppContext> {
        let policies = PolicyRegistry::with_override(
            router_config.policy.clone(),
            router_config.routing_key_override.clone(),
        )
        .with_pd_pairing_mode(router_config.pd_pairing_mode);
        app_context_placed_by(policies, router_config, Arc::new(WorkerRegistry::new()))
    }

    pub(crate) fn app_context_placed_by(
        policies: PolicyRegistry,
        router_config: RouterConfig,
        worker_registry: Arc<WorkerRegistry>,
    ) -> Arc<AppContext> {
        if let Some(wait) =
            router_config.worker_url_cleanup_wait_for(policies.keeps_classic_policies())
        {
            worker_registry.enable_url_cleanup(wait);
        }
        let job_queue = Arc::new(std::sync::OnceLock::new());
        let tokenizer_registry = Arc::new(llm_tokenizer::registry::TokenizerRegistry::new());
        let multimodal_config_registry = Arc::new(
            MultimodalConfigRegistry::with_tokenizer_registry(Arc::clone(&tokenizer_registry)),
        );

        let inflight_tracker = InFlightRequestTracker::new();
        Arc::new(AppContext {
            gateway_auth: AuthConfig::new(None),
            client: http_client(),
            router_config: router_config.clone(),
            rate_limiter: Some(Arc::new(TokenBucket::new(1000, 1000))),
            auto_bound: None,
            rate_limit_manager: None,
            worker_registry: Arc::clone(&worker_registry),
            worker_follower: None,
            stated_name: None,
            _spec_file_watch: None,
            engine_connector: BackendConnector::shared(),
            prefill_admission: None,
            policy_registry: Arc::new(policies),
            gateway: None,
            response_storage: Arc::new(smg_data_connector::MemoryResponseStorage::new()),
            conversation_storage: Arc::new(smg_data_connector::MemoryConversationStorage::new()),
            conversation_item_storage: Arc::new(
                smg_data_connector::MemoryConversationItemStorage::new(),
            ),
            worker_monitor: None,
            configured_reasoning_parser: None,
            configured_tool_parser: None,
            by_alias: Arc::new([]),
            worker_job_queue: Arc::clone(&job_queue),
            workflow_engines: Arc::new(WorkflowEnginesSlot::new()),
            mcp_orchestrator: Arc::new(std::sync::OnceLock::new()),
            mcp_format_registry: openai_bridge::FormatRegistry::new(),
            tokenizer_registry,
            multimodal_config_registry,
            media_connector: std::sync::OnceLock::new(),
            tokenizer_load_failures: Arc::default(),
            worker_loaded_tokenizers: Arc::default(),
            wasm_manager: None,
            worker_client_cache: Arc::new(WorkerHttpClientCache::new(
                router_config.worker_http_client_settings(),
            )),
            pool_backend_tls: Arc::new(super::PoolBackendTlsRegistry::new()),
            registration_settings: router_config.registration_settings(),
            worker_service: Arc::new(WorkerService::with_gateway_instance(
                worker_registry,
                job_queue,
                router_config,
                inflight_tracker.instance_id(),
            )),
            inflight_tracker,
            kv_event_monitor: None,
            rl: None,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
        })
    }

    pub(crate) fn create_test_app_context() -> Arc<AppContext> {
        let router_config = RouterConfig::builder()
            .worker_startup_timeout_secs(1)
            .build_unchecked();

        app_context_for_tests(router_config, Arc::new(WorkerRegistry::new()))
    }

    pub(crate) fn live_app_context() -> Arc<AppContext> {
        use std::sync::OnceLock;

        use llm_tokenizer::registry::TokenizerRegistry;
        use smg_data_connector::{
            MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
        };

        use crate::{
            config::{HealthCheckConfig, PolicyConfig, RoutingMode},
            workflow::{JobQueue, JobQueueConfig, WorkflowEngines},
        };

        let config = RouterConfig::builder()
            .mode(RoutingMode::Regular {
                worker_urls: vec![],
            })
            .policy(PolicyConfig::RoundRobin)
            .worker_startup_timeout_secs(5)
            .worker_startup_check_interval_secs(1)
            .health_check_config(HealthCheckConfig {
                drain_settle_secs: 0,
                ..HealthCheckConfig::default()
            })
            .build_unchecked();
        let workers = Arc::new(WorkerRegistry::new());
        let context = Arc::new(
            AppContext::builder()
                .router_config(config.clone())
                .client(http_client())
                .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
                .policy_registry(Arc::new(placing_by(&config, &workers)))
                .worker_registry(workers)
                .response_storage(Arc::new(MemoryResponseStorage::new()))
                .conversation_storage(Arc::new(MemoryConversationStorage::new()))
                .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
                .worker_job_queue(Arc::new(OnceLock::new()))
                .workflow_engines(Arc::new(WorkflowEnginesSlot::new()))
                .mcp_orchestrator(Arc::new(OnceLock::new()))
                .build()
                .unwrap(),
        );
        context
            .worker_job_queue
            .set(JobQueue::new(
                JobQueueConfig::default(),
                Arc::downgrade(&context),
            ))
            .ok();
        context
            .workflow_engines
            .set(WorkflowEngines::new(&context.router_config))
            .ok();
        context
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    mod follower {
        use std::sync::Arc;

        use smg_grand_central::{
            service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
            store::MemoryStore,
            worker_host::Objects,
        };

        use crate::{app_context::ListFollower, routers::common::snapshot::ModelWorkerSnapshot};

        impl ListFollower {
            pub(crate) fn start(
                settings: WorkerFollowerSettings,
                store: Arc<MemoryStore>,
                objects: Arc<Objects<ModelWorkerSnapshot>>,
                after_event: impl Fn() + Send + Sync + 'static,
            ) -> Self {
                let keeper = LinkKeeper::start(settings, store, objects, after_event);
                Self {
                    keeper: parking_lot::Mutex::new(Some(keeper)),
                    http_client_cache: None,
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/app_context/worker_follower_tests.rs"]
pub(crate) mod worker_follower_tests;

#[cfg(test)]
#[path = "../tests/unit/app_context/spec_file_watch_tests.rs"]
mod spec_file_watch_tests;

#[cfg(test)]
#[path = "../tests/unit/app_context/scheduler_beside_a_waiting_pair.rs"]
mod scheduler_beside_a_waiting_pair;

#[cfg(test)]
#[path = "../tests/unit/app_context/scheduler_caps.rs"]
mod scheduler_caps;

#[cfg(test)]
#[path = "../tests/unit/app_context/pool_backend_tls_tests.rs"]
mod pool_backend_tls_tests;

#[cfg(test)]
#[path = "../tests/unit/app_context/workflow_engines_slot.rs"]
mod workflow_engines_slot;
