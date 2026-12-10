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
    document::{operator::SpecFileWatch, AppliedSpec, IndexKind, LeftOut, PolicySpec},
    engine::{CacheIndexes, InProcess, Members, WorkerData},
    service::worker_follower::{LinkKeeper, PemFile, Tls},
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
    middleware::{scheduler::settings_from_config, AuthConfig, TokenBucket},
    observability::inflight_tracker::InFlightRequestTracker,
    policies::{kv_index::event_monitor::KvEventMonitor, EngineCaches, PolicyRegistry},
    rate_limit::RateLimitManager,
    rl_adapter,
    routers::{
        common::{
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
    workflow::{data::RegistrationNotes, JobQueue, TokenizerLoadFailures, WorkflowEngines},
};

/// The start's one line for the families of requests that the policy
/// document in force binds no plan for (`RouterConfig::left_out`). Each
/// record is said once, in the Grand Central crate's own form: its
/// families by the names a document spells their plans with, then the
/// routing settings' refusal where the record holds one. The code is the
/// one such a request is answered.
fn left_out_line(left: &[LeftOut]) -> String {
    let records: Vec<String> = left.iter().map(ToString::to_string).collect();
    format!(
        "the policy spec in force binds no plan for the requests that need these plans: {}. Each such request is answered 501 {NO_PLAN_BOUND_CODE}",
        records.join("; ")
    )
}

/// Error type for AppContext builder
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

/// A gateway's side of its controller, where the gateway is under one: the
/// Grand Central crate's keeper of the gateway's one link, whose task
/// follows the controller's worker list on that link's channel, and which
/// keeps the reader of the policy specs the controller pushes over it
/// ([`LinkKeeper::read_pushes`]). Dropped unstopped, the keeper ends
/// without a wait, and empties the cell the gateway's requests ask
/// through. The type builds on every target. On one that is neither Linux
/// nor macOS the validator refuses a controller's address, so no gateway
/// there holds a follower.
pub(crate) struct ListFollower {
    keeper: parking_lot::Mutex<Option<LinkKeeper>>,
    /// HTTP client cache for Grand Central followed workers (CA roots only,
    /// no client identity), retained inside the follower so
    /// `--secrets-auto-reload` rotates its CA bundle alongside
    /// `AppContext::worker_client_cache` without enlarging `AppContext`.
    http_client_cache: Option<Arc<WorkerHttpClientCache>>,
}

impl ListFollower {
    /// Ends the gateway's side of its controller and waits for it
    /// ([`LinkKeeper::stop`]): the cell the gateway's requests ask through
    /// is emptied first, then the reader of the pushed specs ends, on its
    /// blocking thread, then the keeper's task. The link's last clone goes
    /// with them, so the session ends here, and the controller reads its
    /// end. The start's exit calls this behind the drain: the worker list
    /// is followed while the requests in flight end. A second call finds
    /// nothing to stop.
    pub(crate) async fn stop(&self) {
        let Some(keeper) = self.keeper.lock().take() else {
            return;
        };
        keeper.stop().await;
    }

    /// Whether the keeper has taken a first snapshot of its controller's
    /// worker list ([`LinkKeeper::has_first_snapshot`]): what the gateway's
    /// readiness waits for. A follower that left its controller answers no,
    /// as one that went with its context does: the gateway is stopping.
    pub(crate) fn has_first_snapshot(&self) -> bool {
        let keeper = self.keeper.lock();
        keeper.as_ref().is_some_and(LinkKeeper::has_first_snapshot)
    }

    /// HTTP client cache used by workers followed from this controller.
    pub(crate) fn http_client_cache(&self) -> Option<Arc<WorkerHttpClientCache>> {
        self.http_client_cache.clone()
    }
}

#[derive(Clone)]
pub struct AppContext {
    pub client: Client,
    pub router_config: RouterConfig,
    /// Every credential that authenticates as this gateway: the shared
    /// `api_key` plus any per-tenant keys, derived once from `router_config`.
    /// The serving auth layer and the `/v1/models` BYOK short-circuit both
    /// read this set, so they cannot drift apart.
    pub gateway_auth: AuthConfig,
    pub rate_limiter: Option<Arc<TokenBucket>>,
    pub rate_limit_manager: Option<Arc<RateLimitManager>>,
    pub tokenizer_registry: Arc<TokenizerRegistry>,
    /// The served models whose tokenizer load was skipped or failed for good:
    /// written by the tokenizer registration (a worker's autoload, an
    /// operator's request), read where a request finds no tokenizer for its
    /// model.
    pub tokenizer_load_failures: Arc<TokenizerLoadFailures>,
    /// The ids of the tokenizer entries a worker's registration loaded:
    /// written by the registration workflow's loader under the registry's
    /// per-name lock, before the entry is published (a reader that sees the
    /// entry sees the record), read by the removal workflow's release step
    /// and by the second look of a put-back or a worker's load, which take
    /// no other entry (the startup entry and an operator's stay however
    /// their models' workers come and go), and dropped with the entry on
    /// every removal path, the operator's `DELETE /v1/tokenizers/{id}`
    /// included: that ends the worker's ownership, and the model's next
    /// registration loads afresh and records again.
    pub worker_loaded_tokenizers: Arc<DashSet<String>>,
    pub multimodal_config_registry: Arc<MultimodalConfigRegistry>,
    /// The media connector of this context's gRPC routers: they fetch media
    /// under the one resolved setting, so the first router builds it and the
    /// next take it.
    pub(crate) media_connector: OnceLock<Arc<MediaConnector>>,
    pub worker_registry: Arc<WorkerRegistry>,
    /// The gateway's side of its controller, where the gateway is under one
    /// (`grand_central_address`): the keeper of its one link, whose task
    /// writes the controller's workers into `worker_registry`, and the
    /// reader of the specs the controller pushes. Both end when the last
    /// clone of this context is dropped.
    pub(crate) worker_follower: Option<Arc<ListFollower>>,
    /// The name this gateway states to its controller, where it is under
    /// one: the gateway's ID in the controller's own calls.
    pub(crate) stated_name: Option<String>,
    /// The watch of the policy spec file this gateway was started with,
    /// where it runs under no controller: an edit of the file takes force
    /// with no restart (`AppContextBuilder::with_spec_watch`). Nothing
    /// reads it: it is held for its end, when the last clone of this
    /// context is dropped.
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
    /// The served models a `--model-alias` reads under Symphony, read once at the build
    /// (`regular::symphony::read_by_alias`): this context's own, which its gRPC router and
    /// its workers' registration read, so no context reads what another recorded.
    pub(crate) by_alias: Arc<[ByAlias]>,
    pub worker_job_queue: Arc<OnceLock<Arc<JobQueue>>>,
    pub workflow_engines: Arc<OnceLock<WorkflowEngines>>,
    pub mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
    pub mcp_format_registry: FormatRegistry,
    pub wasm_manager: Option<Arc<WasmModuleManager>>,
    pub worker_service: Arc<WorkerService>,
    /// Worker-directed HTTP clients, shared across workers with the same
    /// effective connection config.
    pub worker_client_cache: Arc<WorkerHttpClientCache>,
    /// Process-local Gateway API `BackendTLSPolicy` registry for
    /// `InferencePool` worker probes and health checks. Empty unless populated
    /// by the Gateway API runtime; TLS key material never enters `WorkerSpec`.
    pub pool_backend_tls: Arc<PoolBackendTlsRegistry>,
    /// What the worker crate's registration steps read of the configuration.
    pub registration_settings: RegistrationSettings,
    pub inflight_tracker: Arc<InFlightRequestTracker>,
    pub kv_event_monitor: Option<Arc<KvEventMonitor>>,
    /// RL control plane state; `None` unless `router_config.rl.enabled`.
    pub rl: Option<Arc<smg_rl::RlState>>,
    pub realtime_registry: Arc<RealtimeRegistry>,
    /// Bind address for WebRTC UDP sockets (`None` = `0.0.0.0`, auto-detect).
    pub webrtc_bind_addr: Option<std::net::IpAddr>,
    /// STUN server for ICE candidate gathering. Defaults to `stun.l.google.com:19302`; `"none"` to disable.
    pub webrtc_stun_server: Option<String>,
}

impl AppContext {
    /// Current shared HTTP client for gateway-initiated probes (`/v1/models`,
    /// worker classification). Preserves an explicitly supplied
    /// [`AppContextBuilder::client`] (pinned in `worker_client_cache`);
    /// otherwise follows `worker_client_cache` TLS hot reloads via its lazy
    /// default slot, falling back to the static startup `client`.
    pub(crate) fn current_client(&self) -> Arc<Client> {
        self.worker_client_cache
            .default_slot()
            .map_or_else(|_| Arc::new(self.client.clone()), |slot| slot.client())
    }

    /// HTTP client cache for Grand Central followed workers (CA roots only,
    /// no client identity), when this gateway follows a controller.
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

/// In-flight requests admitted per available core when
/// `max_concurrent_requests` is unset.
pub(crate) const DEFAULT_INFLIGHT_PER_CORE: usize = 1024;

/// Floor of the derived in-flight bound, so a router with few cores still
/// admits a fleet's worth of long-lived streams.
pub(crate) const DEFAULT_INFLIGHT_FLOOR: usize = 4096;

/// The in-flight bound used when `max_concurrent_requests` is unset (-1):
/// 1024 per available core, at least 4096. Far above a healthy router's
/// in-flight count (arrival rate x latency), and the point past which an
/// overloaded router sheds instead of queueing without bound: every parked
/// request holds its body and its encoding until it is served, so growth
/// without a bound only ends at the memory limit.
fn default_max_concurrent_requests() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    (cores * DEFAULT_INFLIGHT_PER_CORE).max(DEFAULT_INFLIGHT_FLOOR)
}

/// The admission bound `max_concurrent_requests` resolves to: none when
/// admission control is off (0), the host-derived default when unset (-1),
/// the value otherwise. The one place the sentinels are read, for the
/// admission bucket and for the start-up checks that compare with it.
pub(crate) fn effective_max_concurrent_requests(configured: i32) -> Option<usize> {
    match configured {
        0 => None,
        n if n < 0 => Some(default_max_concurrent_requests()),
        n => usize::try_from(n).ok(),
    }
}

pub struct AppContextBuilder {
    client: Option<Client>,
    uses_custom_client: bool,
    default_request_timeout_secs: Option<u64>,
    router_config: Option<RouterConfig>,
    rate_limiter: Option<Arc<TokenBucket>>,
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
    workflow_engines: Option<Arc<OnceLock<WorkflowEngines>>>,
    mcp_orchestrator: Option<Arc<OnceLock<Arc<McpOrchestrator>>>>,
    mcp_format_registry: Option<FormatRegistry>,
    wasm_manager: Option<Arc<WasmModuleManager>>,
    kv_event_monitor: Option<Arc<KvEventMonitor>>,
    webrtc_bind_addr: Option<std::net::IpAddr>,
    webrtc_stun_server: Option<String>,
}

/// The context hosts the worker crate's workflow steps: they read the
/// registry, the worker clients, the registration's settings and the engine
/// connector through this and nothing else of the gateway.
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

    /// Whether a controller supplies this gateway's workers: the context
    /// was built under a controller's address and holds the follower of its
    /// worker list. The start asks it at each step such a gateway leaves to
    /// the controller: the health loop and the load monitor's loop.
    pub(crate) fn follows_controller(&self) -> bool {
        self.worker_follower.is_some()
    }

    /// Create AppContext from config with all components initialized
    /// This is the main entry point that replaces ~194 lines of initialization in server.rs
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

    /// [`Self::from_config`] over what a host added: its worker connector,
    /// and the table of policy stages its policy document may name. With no
    /// table the document is checked against the stock one.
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

/// Whether a worker URL given in the configuration needs TLS. Discovered
/// workers are not known yet when the shared client is built.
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

/// The whole seconds the overload shed advertises as Retry-After under a
/// load monitor that polls every `interval`. The header carries no
/// fraction, so an interval with one is raised to the next second.
fn shed_retry_after_secs(interval: Duration) -> u64 {
    interval.as_secs() + u64::from(interval.subsec_nanos() != 0)
}

/// The name this gateway states to its controller, made once at the start:
/// `hostname`, the host's name as the environment gives it (a pod's name in
/// a cluster), a dash and `port`, the port the gateway listens on, where a
/// controller takes the whole for a name: one token of at most 253 bytes,
/// the bound the controller's contract gives a stated name. Else a random
/// one: with no host name, and under port 0, which a test or a library host
/// binds, so that two of those state two names. A controller keeps one
/// session under a name, so two gateways that state one name end each
/// other's session. The port keeps two gateways of one host apart.
fn gateway_name(hostname: Option<String>, port: u16) -> String {
    hostname
        .filter(|host| !host.is_empty() && port != 0)
        .map(|host| format!("{host}-{port}"))
        .filter(|name| name.len() <= 253 && smg_grand_central::store::token(name))
        .unwrap_or_else(|| format!("smg-{}", uuid::Uuid::now_v7()))
}

/// The flag that names the root of the dial to a controller, as a failed
/// read says it.
const CONTROLLER_ROOT: &str = "--grand-central-ca-cert-path";

/// The TLS of this gateway's dial to its controller: the one root file its
/// configuration names (`grand_central_ca_cert_path`), which proves the
/// controller's certificate. With no file the dial is plain. With one it is
/// never plain: the keeper dials under TLS, trusts that root alone and
/// holds the certificate to the address's host. The gateway presents no
/// certificate of its own.
///
/// The file is checked once here as the root of that dial
/// ([`PemFile::check_as_root`]), which holds it to what the keeper's dial
/// holds it to at each dial. So a start under a path nobody can read, under
/// a file with a block that does not decode, or under one of which the
/// dial's root store takes no certificate, is refused, in words that name
/// the flag and the path and nothing of the file. A start that went on
/// would fail at every dial and hold no worker.
fn controller_tls(config: &RouterConfig) -> Result<Option<Tls>, String> {
    let Some(path) = &config.grand_central_ca_cert_path else {
        return Ok(None);
    };
    let root = PemFile::of(CONTROLLER_ROOT, path.clone());
    root.check_as_root()
        .map_err(|unusable| format!("Grand Central: {unusable}"))?;
    Ok(Some(Tls::of(root, None)))
}

/// A policy spec in force with its checked form, as a start's check leaves it.
type SpecInForce = (PolicySpec, AppliedSpec);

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
            rate_limit_manager: None,
            tokenizer_registry: None,
            worker_registry: None,
            worker_follower: None,
            stated_name: None,
            spec_file_watch: None,
            // A host's connector is wrapped once: the gateway fronts each
            // gRPC connection it makes.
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

    /// Set an already-built tenant rate limiter directly, bypassing
    /// `maybe_rate_limit_manager`'s config-loading. For callers (test
    /// harnesses) that build `AppContext` piecemeal rather than through
    /// `from_config` and so can't reach that private, config-driven setter.
    pub fn rate_limit_manager(mut self, rate_limit_manager: Option<Arc<RateLimitManager>>) -> Self {
        self.rate_limit_manager = rate_limit_manager;
        self
    }

    /// Build the tenant rate limiter from config. `Ok(None)` (feature
    /// disabled) is a valid, non-fatal outcome. `Err` (enabled but the
    /// policy YAML failed to load/parse/validate) fails startup — an
    /// operator who explicitly turned rate limiting on must not get a
    /// gateway that silently runs unlimited.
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

    pub fn workflow_engines(mut self, workflow_engines: Arc<OnceLock<WorkflowEngines>>) -> Self {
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
        // Resolve aliases at startup so requests can look up the recorded table.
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
        let worker_job_queue = self
            .worker_job_queue
            .ok_or(AppContextBuildError::MissingField("worker_job_queue"))?;

        // Under a spec this gateway makes no admission of its own. A setter
        // can hand this build another configuration than a start checked, so
        // the refusal is held here too, of that configuration and its registry.
        let under_a_spec = router_config.spec_it_runs_under().or_else(|| {
            policy_registry
                .runs_supplied_document()
                .then_some(("under a spec", "The spec"))
        });
        if let Some(under) = under_a_spec {
            ConfigValidator::refuse_own_admissions(&router_config, under)
                .map_err(|refused| AppContextBuildError::InvalidConfig(refused.to_string()))?;
        }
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
        // The hash rings are filled where a membership change is heard, off
        // the request path. Where no runtime is entered nothing warms them,
        // and the first reader of a generation fills its ring.
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            policy_registry.keep_rings_warm(&worker_registry, &runtime);
        }

        // Create WorkerService from the already-built components
        let worker_service = Arc::new(WorkerService::new(
            worker_registry.clone(),
            worker_job_queue.clone(),
            router_config.clone(),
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

        // When following a Grand Central controller, gRPC/ZMQ RL control calls
        // must use the CA-only follower cache so no gateway client certificate
        // is presented to followed workers (including after TLS rotations).
        let rl_client_cache = self
            .worker_follower
            .as_ref()
            .and_then(|follower| follower.http_client_cache())
            .unwrap_or_else(|| Arc::clone(&worker_client_cache));
        let rl = rl_adapter::build_rl_state(&worker_registry, &rl_client_cache, &router_config);
        Ok(AppContext {
            gateway_auth,
            client,
            router_config,
            rate_limiter: self.rate_limiter,
            rate_limit_manager: self.rate_limit_manager,
            tokenizer_registry: self
                .tokenizer_registry
                .ok_or(AppContextBuildError::MissingField("tokenizer_registry"))?,
            multimodal_config_registry: Arc::new(MultimodalConfigRegistry::new()),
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
            inflight_tracker: InFlightRequestTracker::new(),
            kv_event_monitor: self.kv_event_monitor,
            rl,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: self.webrtc_bind_addr,
            webrtc_stun_server: self.webrtc_stun_server,
        })
    }

    /// Initialize AppContext from config - creates ALL components
    /// This replaces ~194 lines of initialization logic from server.rs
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
        // The policy document comes first, checked against the stages the
        // host registered: ahead of the stores, the storage hooks and every
        // listener, so a document that is refused ends the start in its own
        // words. The engine is started last, from the document that was
        // checked here.
        let (policy, policy_stages) = Self::spec_checked(&router_config, policy_stages)?;
        // The maker of every later spec takes the very table that check
        // read: a spec a worker's `policy` label builds is validated over it.
        // A gateway under a controller is handed none: its workers and their
        // labels are the controller's, and a label there builds no document
        // of this gateway's own. Its later specs are the ones its controller
        // pushes, and each is checked over that same table. Beside a
        // supplied spec no label is read, so the maker there takes the stock
        // table, and the start's own goes to the watch of the spec's file,
        // which checks each edit over it.
        let under_controller = router_config.grand_central_address.is_some();
        let supplied = router_config.policy_spec.is_some();
        let (respec, pushed_stages) = match (policy.is_some(), under_controller) {
            (true, false) if supplied => (Some(Self::respec(&router_config, None)), policy_stages),
            (true, false) => (Some(Self::respec(&router_config, policy_stages)), None),
            (_, true) => (None, policy_stages),
            (false, false) => (None, None),
        };
        // A served model aliased under a vendor name keeps that vendor's
        // contract profile after the alias is resolved into the served name.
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
        Ok(Self::new_with_connector(connector)
            .with_client(&router_config, request_timeout_secs)?
            .maybe_rate_limiter(&router_config)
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
            .with_engine(policy, respec, under_controller)?
            .with_worker_follower(&router_config, pushed_stages)?
            .webrtc_bind_addr(
                webrtc_bind_addr.or_else(|| Some(default_bind_addr(&router_config.host))),
            )
            .webrtc_stun_server(
                webrtc_stun_server.or_else(|| Some("stun.l.google.com:19302".to_string())),
            )
            .router_config(router_config))
    }

    /// Create the shared HTTP client for upstream calls not addressed to a
    /// registered worker (external providers, IGW model discovery, worker
    /// classification). Worker-directed traffic uses each worker's own client
    /// from [`WorkerHttpClientCache`].
    ///
    /// Uses the rustls TLS backend when TLS/mTLS is configured (client cert or
    /// CA certs provided) for PKCS#8 key support; plain HTTP skips TLS setup.
    /// A host without a native CA root store is tolerated unless TLS is
    /// needed (see [`build_client`]).
    fn with_client(mut self, config: &RouterConfig, timeout_secs: u64) -> Result<Self, String> {
        let has_tls_config = config.client_identity.is_some() || !config.ca_certificates.is_empty();
        // With a client identity, a CA bundle or an HTTPS worker URL, TLS is
        // needed: a missing root store is then an error, not worked around.
        let tls_required = has_tls_config || has_https_worker(config);

        // Idle pooled connections must expire before the backend server's
        // keep-alive closes them (the engines' default: 5s), or checkout races
        // the server's FIN and non-idempotent sends fail.
        let pool_idle_timeout = pool_idle_timeout(config.upstream_pool_idle_timeout_secs);
        // mTLS client identity and CA certificates for verifying worker TLS
        // (both loaded during config creation), parsed once: the builder
        // closure runs again if the first build fails for want of a root store.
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
                // Below the request timeout, as the worker clients keep it
                // (`smg_worker::connection::http_client::connect_timeout_secs_below`): a dark
                // external host fails as a connect timeout, not as the
                // request's own (except under a 1 s request timeout, where the
                // two timers race).
                .connect_timeout(Duration::from_secs(connect_timeout_secs_below(
                    DEFAULT_CONNECT_TIMEOUT_SECS,
                    timeout_secs,
                )))
                .tcp_nodelay(true)
                .tcp_keepalive(Some(Duration::from_secs(30)));
            // Force rustls backend when TLS is configured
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

    /// Create the admission bucket from config: an explicit
    /// `max_concurrent_requests` is the cap, 0 disables admission control,
    /// and the unset value (-1) takes the host-derived default so an
    /// overloaded router sheds instead of queueing without bound.
    fn maybe_rate_limiter(mut self, config: &RouterConfig) -> Self {
        let capacity = match effective_max_concurrent_requests(config.max_concurrent_requests) {
            None => {
                info!(
                    "Admission bound disabled (max_concurrent_requests = 0): in-flight requests are unbounded"
                );
                self.rate_limiter = None;
                return self;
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
        // No refill unless explicitly configured: the cap bounds
        // standing concurrency, not admission rate.
        let rate_limit_tokens = config
            .rate_limit_tokens_per_second
            .filter(|&t| t > 0)
            .unwrap_or(0);
        self.rate_limiter = Some(Arc::new(TokenBucket::new(
            capacity,
            rate_limit_tokens as usize,
        )));
        self
    }

    /// Create empty tokenizer registry
    ///
    /// Tokenizers are loaded via the tokenizer_registration workflow, which is triggered:
    /// - At startup (if --tokenizer-path or --model-path is provided)
    /// - When workers connect (registers under model_id)
    /// - Via POST /v1/tokenizers API (registers under user-specified name)
    ///
    /// This unified approach ensures consistent behavior (caching, validation) across all paths.
    fn with_tokenizer_registry(mut self) -> Self {
        self.tokenizer_registry = Some(Arc::new(TokenizerRegistry::new()));
        self
    }

    /// Create worker registry
    fn with_worker_registry(mut self) -> Self {
        self.worker_registry = Some(Arc::new(
            WorkerRegistry::new().with_engine_connector(Arc::clone(&self.engine_connector)),
        ));
        self
    }

    /// Create policy registry: the one that makes no classic policy where
    /// the configuration runs Grand Central
    /// ([`PolicyRegistry::of_config`]).
    fn with_policy_registry(mut self, config: &RouterConfig) -> Self {
        self.policy_registry = Some(Arc::new(PolicyRegistry::of_config(config)));
        self
    }

    /// Create all storage backends using the factory function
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

    /// Create load monitor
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
        // The monitor's snapshot feeds every policy that consumes it; the
        // monitor polls every group by default, conditionally under
        // `--disable-load-monitoring`.
        let monitor = WorkerMonitor::new(
            registry,
            Arc::clone(&policy_registry),
            interval,
            engine_metrics,
            conditional,
        );
        // An interval stated in milliseconds takes the place of the seconds.
        let monitor = Arc::new(match config.load_monitor_interval_ms {
            Some(millis) => monitor.with_interval(Duration::from_millis(millis)),
            None => monitor,
        });
        policy_registry.set_load_receiver(Some(monitor.subscribe()));
        // The overload shed advertises the poll interval as Retry-After — the
        // veto cannot clear between polls.
        overload::set_shed_retry_after_secs(shed_retry_after_secs(config.load_monitor_interval()));
        // The shed word in force: a supplied document's own where Grand
        // Central runs one, else the configuration's.
        if let Some(registry) = self.worker_registry.as_ref() {
            registry.set_overload_shed(config.overload_words_in_force().shed);
        }
        // PD dispatch waits here, not in the decode engine's queue, when the
        // pair's running window is full.
        pd_admission::configure(config.pd_admission_wait_secs, config.disable_pd_admission);
        self.worker_monitor = Some(monitor);
        Ok(self)
    }

    /// The policy document this process runs under Grand Central
    /// (`grand_central: on`), with its checked form: the document in
    /// force, which is the one the routing settings mean or a supplied one,
    /// validated against `stages`. A host's table holds the stock stages and
    /// the host's own, so a supplied document may name both. With no table
    /// the document is validated against the stock one. Either table is one
    /// `RouterConfig::stage_table` made, and the routing settings are
    /// asked over the same table. `None` where the configuration leaves the
    /// classic policies in place.
    ///
    /// A document that is refused ends the start with the refusal's own
    /// words, before a store is opened and before the gateway listens.
    ///
    /// The priority scheduler's switch is held first, ahead of the
    /// document's read. Beside a pair that this gateway's flags make wait
    /// it is refused by the validator's rule, for a configuration that was
    /// never validated too
    /// (`ConfigValidator::validate_scheduler_beside_a_waiting_pair`).
    ///
    /// A document that reads a request's priority band ends the start too
    /// where the priority scheduler's settings are not read, with that
    /// scheduler on or off. An admission that is on and states a load limit
    /// judges a request by its band, under count-only as well: one of
    /// rate limits alone reads no band. A binding that matches by a priority
    /// takes a request by it. This gateway reads a band's class by those
    /// settings. The refusal names such an admission, or with none the
    /// first such binding's field, and the settings' own fault: the
    /// field, its value, which is the file's path for a fault of the file,
    /// and the reason. It stands ahead of the document's check. Under any
    /// other document this test ends no start, and the policy registry
    /// says in one warning that every request is in band 0.
    ///
    /// The classic policies stay in place with the option off, and with it
    /// on in a gateway whose every router is one provider's
    /// (`RouterConfig::engine_decides`). That gateway places its
    /// requests by no routing policy, so the option moves nothing there,
    /// and this start says so in one log line.
    ///
    /// A request carries `view.max_block_hashes` block hashes at most, and
    /// the routing settings never raise that count. Where the document the
    /// settings mean holds an index entry of the hash kind and a boundary
    /// past those blocks, the start runs and `cache_aware` remembers no
    /// prefill-decode pair at that boundary, which this start says in one
    /// warning that names the setting, `cache_boundaries`. It counts with
    /// the document's block size, which a request is hashed by until the
    /// model's workers report their own. A request of token ids placed
    /// alone is decided inside the placement map the engine is lent
    /// ([`Self::engine_caches`]), which keys every boundary its prompt
    /// reaches. A supplied document states its own view, which the warning
    /// does not read.
    ///
    /// A gateway's routers serve families of requests: single requests,
    /// pairs and encode requests. Where the document in force binds no
    /// plan for one of them, the start runs and each such request is
    /// answered 501 under [`NO_PLAN_BOUND_CODE`]. This start says so in
    /// one warning ([`left_out_line`]): the families by their plans'
    /// names, and behind them the routing settings' own refusal of the
    /// plan that would have bound them. A supplied document has no such
    /// refusal, and the line is said at every start where it binds fewer
    /// families than the routers serve: a gateway of many routers under a
    /// document of single plans alone names the pair's plan and the
    /// encode request's each time. A family the document binds for some
    /// models alone is not said. With nothing left out the start says
    /// nothing, and with the option off this step returns at its first
    /// test.
    ///
    /// The overload veto's two words are held last
    /// (`RouterConfig::supplied_overload_words`). They are read again where
    /// the registration settings are made and the registry's shed word is
    /// set. A supplied document this gateway refuses for them is refused
    /// here, behind the document's own check and in the same form. Under a
    /// controller each pushed spec sets the shed word again, and the
    /// pairing word with it (`PolicyRegistry::put_pushed`).
    ///
    /// This gateway's own admissions are held first, ahead of the
    /// document's read: under a spec their five options are refused by the
    /// validator's rule, for a configuration that was never validated too
    /// (`ConfigValidator::validate_own_admissions_under_a_spec`).
    fn policy_in_force(
        config: &RouterConfig,
        stages: Option<&StageRegistry>,
    ) -> Result<Option<(PolicySpec, AppliedSpec)>, String> {
        if !config.grand_central {
            return Ok(None);
        }
        ConfigValidator::validate_scheduler_beside_a_waiting_pair(config)
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        if !config.engine_decides() {
            info!(
                "Grand Central on and placing no request: mode = {} places its requests by no routing policy",
                config.mode_type()
            );
            return Ok(None);
        }
        ConfigValidator::validate_own_admissions_under_a_spec(config)
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        // One table for the settings' planner and for the check: the one
        // this start was handed, or the stock one of this gateway. The
        // stock one is made either way: a table's making is a start's cost.
        let stock = config.stage_table(None);
        let stages = stages.unwrap_or(&stock);
        let document = config
            .policy_document_in_force_over(stages)
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        // A spec that reads a request's band needs one this gateway can
        // state: an admission that a binding names and that states a load
        // limit reads it, and so does a binding that matches by a priority.
        // An admission of limits alone holds no request and reads none. The
        // scheduler's settings are read here for that one question.
        let mut admissions = document.admissions.iter();
        let on = admissions.find(|(name, admission)| {
            document.names_admission(name) && !admission.load_limits.is_empty()
        });
        let on = on.map(|(name, _)| format!("admissions.{name}"));
        let mut bindings = document.bindings.iter();
        let banded = bindings.position(|binding| binding.matcher.priority.is_some());
        let banded = banded.map(|at| format!("bindings[{at}].match.priority"));
        if let Some(reads) = on.or(banded) {
            settings_from_config(config).map_err(|unread| {
                format!("Grand Central: {reads} needs a request's priority band, and this gateway reads none: {unread}")
            })?;
        }
        let checked = config.hosted_policy(&document, stages);
        let spec = checked.map_err(|refused| format!("Grand Central: {refused}"))?;
        // A hash entry keys a pair's side at the view's boundaries by the
        // request's blocks, and no request carries a block past the view's
        // bound. A request placed alone is keyed by its token ids in the
        // lent placement map, at every boundary. The line stands behind
        // the check, so a refused start says its refusal alone.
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
        // The families the routers serve and the document binds no plan
        // for. The line stands behind the check too. The settings' planner
        // answered this document's own call above, so it refuses nothing
        // here that it took there.
        let left = config
            .left_out(&document, stages)
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        if !left.is_empty() {
            tracing::warn!("Grand Central: {}", left_out_line(&left));
        }
        // The overload veto's two words come last, behind the document's
        // own check and its lines.
        config
            .supplied_overload_words()
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        Ok(Some((document, spec)))
    }

    /// A start's whole check of its policy spec, and nothing else of a
    /// start: the spec in force with its checked form, and the overload
    /// veto's two words behind it ([`Self::policy_in_force`]). A host's
    /// table is made the gateway's first, with this gateway's own words
    /// (`RouterConfig::stage_table`): it lends its ring, states a request's
    /// caller and says what a caller can be. The table comes back for the
    /// maker of later specs, or for the watch of the spec's file.
    ///
    /// A start runs this first, and `--check-policy-spec` runs it alone: a
    /// spec passes that switch exactly where a start takes it. An edit of a
    /// watched spec file is held to the same check, over the table made
    /// here ([`Self::with_spec_watch`]).
    pub(crate) fn spec_checked(
        config: &RouterConfig,
        stages: Option<StageRegistry>,
    ) -> Result<(Option<SpecInForce>, Option<StageRegistry>), String> {
        let stages = stages.map(|own| config.stage_table(Some(own)));
        let policy = Self::policy_in_force(config, stages.as_ref())?;
        Ok((policy, stages))
    }

    /// Starts Grand Central over `policy`, where the configuration runs
    /// Grand Central: the document [`Self::policy_in_force`]
    /// answered, with its checked form. It is the last step of the start,
    /// so the engine is handed where this process keeps its workers' data,
    /// each once: the worker registry, the load monitor's channel, and the
    /// cache-event monitor with the trees the engine is lent
    /// ([`Self::engine_caches`]). `pushed` says that a controller can push
    /// this gateway a later spec: such a spec can bring the trees too, as
    /// one a label builds can.
    fn with_engine(
        self,
        policy: Option<(PolicySpec, AppliedSpec)>,
        respec: Option<crate::policies::Respec>,
        pushed: bool,
    ) -> Result<Self, String> {
        let Some((document, spec)) = policy else {
            return Ok(self);
        };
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
        Ok(self)
    }

    /// The maker of every later spec of this process. A spec it makes is
    /// the one the routing settings mean with a model's own policy for each
    /// worker's `policy` label. It is checked as the start checks its own
    /// (`RouterConfig::hosted_policy_with_labels`). The maker owns a copy of
    /// the settings and `stages`, the table the start was handed, or the
    /// stock one where it was handed none, as `RouterConfig::stage_table`
    /// makes either.
    ///
    /// The registry is handed it with the engine and puts each spec it makes
    /// in force on that engine. It hands the spec's document with the
    /// checked spec: the trees the engine is lent are sized by that
    /// document.
    fn respec(config: &RouterConfig, stages: Option<StageRegistry>) -> crate::policies::Respec {
        let config = config.clone();
        let stages = stages.unwrap_or_else(|| config.stage_table(None));
        Box::new(move |labels, generation| {
            config.hosted_policy_with_labels(labels, generation, &stages)
        })
    }

    /// What the engine is handed of this process's caches, as one object
    /// ([`EngineCaches`]): `events`, the cache-event monitor where the
    /// process keeps one, and the trees the engine is lent.
    ///
    /// With the engine on no classic policy object is built, so no policy
    /// keeps the trees of the prompts this process sent. The start asks the
    /// registry for them in a policy's place
    /// ([`PolicyRegistry::lend_trees`]). It asks only where `spec`, the
    /// checked form of `document`, reads the prefixes sent to each worker.
    /// That is the document's own word, whatever the settings name the
    /// policy.
    ///
    /// The trees take the document's numbers too: its block size, and each
    /// model's `index` entry. They follow `workers`, the registry the engine
    /// is handed: a worker it lost is taken out of them.
    ///
    /// The object reads the trees through their cell, which a later spec
    /// can fill. Where the start's spec reads no sent prefix, the first
    /// later spec that reads them lends the trees: one a worker's `policy`
    /// label puts in force, or one a controller pushes. A classic registry
    /// builds that model's trees at its registration. So the engine is
    /// handed the object wherever a later spec can come (`later`): the
    /// registry holds a maker of specs for the workers' labels, or the
    /// gateway is under a controller, which holds no maker. `None` where
    /// the process keeps neither a monitor nor trees and no later spec can
    /// bring them.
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

    /// Starts the Grand Central that places every request of this process:
    /// one engine, by the Grand Central crate's one start call, over the checked
    /// document ([`Self::policy_in_force`]) and `data`, where this process
    /// keeps its workers' data. The engine's task follows the registry's
    /// events and tells the document's stages a worker that joined or was
    /// removed, and it keeps the newest load snapshot at hand. It is
    /// spawned on the runtime this context is built on, and the placement
    /// functions find the engine through `policies`. `workers` is the
    /// registry `data` holds, by its own type: `policies` keeps it with
    /// the maker of later specs and publishes its lists again behind each
    /// spec a worker's label puts in force.
    fn start_engine(
        spec: AppliedSpec,
        data: WorkerData,
        policies: &PolicyRegistry,
        workers: &Arc<WorkerRegistry>,
        respec: Option<crate::policies::Respec>,
    ) -> Result<(), String> {
        let runtime = tokio::runtime::Handle::try_current().map_err(|error| {
            format!("Grand Central: the engine's task needs a Tokio runtime: {error}")
        })?;
        // One engine for the life of the process: its placements borrow it.
        let (engine, task) = InProcess::start(spec, data);
        // The engine's task keeps nothing a shutdown waits for: its upkeep,
        // its load snapshot and its follow of the registry end with the
        // runtime.
        runtime.spawn(task);
        // The maker stands before the engine does: a registration finds
        // both, or no engine and decides nothing.
        if let Some(respec) = respec {
            policies.set_respec(respec, Arc::clone(workers));
        }
        policies.set_engine(engine);
        Ok(())
    }

    /// Puts the gateway under the controller its configuration names
    /// (`grand_central_address`), behind the engine's start: the Grand
    /// Central crate's keeper dials the gateway's one link, and its watch
    /// writes the controller's worker list into this process's own
    /// registry, through the crate's holder of worker objects over that
    /// registry. Each object is handed this context's connector, as a
    /// worker this gateway registers is, and its card the gateway's model
    /// aliases. The engine decides over that list as over one this gateway
    /// registered, and under the spec the controller pushes over the link.
    ///
    /// An object that dials over HTTP takes its client from a cache made
    /// here of this gateway's settings, as a worker this gateway registers
    /// takes one of the gateway's own cache. That cache holds no client
    /// certificate ([`RouterConfig::followed_worker_http_client_settings`]),
    /// and no object is handed the gateway's key for its workers.
    ///
    /// The keeper reads those pushes too ([`LinkKeeper::read_pushes`]),
    /// over `stages`, the table the start was handed, or the stock one, and
    /// the header names this gateway denies a spec's view. A spec its pass
    /// takes is put in force on the gateway's own engine, under that
    /// engine's next number ([`PolicyRegistry::put_pushed`]), and the
    /// controller is answered. A refused one is answered in the pass's
    /// words, and the spec in force stays. Until the first push the gateway
    /// decides under the spec its own flags mean.
    ///
    /// The keeper dials for the life of the context, and waits and dials
    /// again while the controller is away: the start waits for no list. The
    /// dial is plain. The address is held to the validator's refusals here
    /// too, for a configuration that was never validated. Without an
    /// address no follower is started: a gateway alone watches its own spec
    /// file where it was started with one ([`Self::with_spec_watch`]), over
    /// the same `stages`.
    fn with_worker_follower(
        mut self,
        config: &RouterConfig,
        stages: Option<StageRegistry>,
    ) -> Result<Self, String> {
        // Held ahead of the address's own read: a root given with no
        // address is one of the refusals.
        ConfigValidator::validate_grand_central_address(config)
            .map_err(|refused| format!("Grand Central: {refused}"))?;
        let Some(address) = &config.grand_central_address else {
            return Ok(self.with_spec_watch(config, stages));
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
            // The gateway's own names for models reach each followed worker's
            // card, as its registration settings reach a registered one's.
            // A followed worker that dials over HTTP takes its client from a
            // cache of this gateway's settings, less its client certificate.
            // Its breaker takes the settings a registered worker's takes: the
            // registration settings' own, the off switch inside them.
            let followed_cache = Arc::new(WorkerHttpClientCache::new(
                config.followed_worker_http_client_settings(),
            ));
            let objects = Objects::new(Arc::clone(registry))
                .with_connector(Arc::clone(&self.engine_connector))
                .with_model_aliases(config.model_aliases.clone())
                .with_circuit_breaker(config.registration_settings().circuit_breaker)
                .with_http_clients(Arc::clone(&followed_cache));
            let objects = Arc::new(objects);
            // A root file the dial could not use refuses the start here,
            // ahead of the first dial.
            let tls = controller_tls(config)?;
            let name = gateway_name(std::env::var("HOSTNAME").ok(), config.port);
            // With no root the line reads as it did, to the letter.
            let dial = if tls.is_some() { ", under TLS" } else { "" };
            info!(
                "Grand Central: gateway {name} follows the workers of the controller at {address}{dial}"
            );
            // Kept for the explain route's 404, which tells an operator
            // the ID its controller knows this gateway by.
            self.stated_name = Some(name.clone());
            let settings = WorkerFollowerSettings::of(address.clone(), tls, name);
            let store = Arc::new(MemoryStore::new());
            let engine = policies.engine().ok_or(
                "Grand Central must be started before the reader of its controller's specs",
            )?;
            let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
            // A pushed spec is checked over a table the gateway's maker
            // made, as the start's own spec is.
            let stages = stages.unwrap_or_else(|| config.stage_table(None));
            let denied = config.denied_view_headers().map(str::to_owned);
            // Where an answer names a worker this gateway's own circuit
            // breaker refuses, the link says the gateway's veto of it.
            keeper.link().say_breaker_vetoes();
            // The registry's cell is the keeper's: a request's ask of the
            // controller goes through the link, and names each worker by
            // the holder's record. The keeper empties it where it stops.
            policies.set_controller(keeper.under_controller(objects));
            let (policies, workers) = (Arc::clone(policies), Arc::clone(registry));
            keeper.read_pushes(engine, stages, denied.into(), move |document, spec| {
                policies.put_pushed(engine, &workers, document, spec)
            });
            let follower = ListFollower {
                keeper: parking_lot::Mutex::new(Some(keeper)),
                http_client_cache: Some(followed_cache),
            };
            self.worker_follower = Some(Arc::new(follower));
        }
        Ok(self)
    }

    /// Starts the watch of the policy spec file a gateway alone was started
    /// with (`policy_spec_path`), behind the engine's start: the Grand
    /// Central crate's watch ([`SpecFileWatch`]), the one a controller
    /// watches its own file by. The file system's change notices wake its
    /// look, and a look comes every 30 seconds besides: each second where
    /// the file's directory cannot be watched. It reads the file whole once
    /// the file stood still for one look, a second. No request waits on it.
    ///
    /// An edit is held to the start's own check ([`Self::policy_in_force`])
    /// over `stages`, the table the start checked its spec over, with the
    /// edited document in the supplied one's place. So an edit takes force
    /// only where a start would take the file, and `--check-policy-spec`
    /// says where a start would. The refusals below stand beside that
    /// check, and the switch tells none of them. A spec the check takes is
    /// put in force on the gateway's engine by the road a controller's push
    /// takes ([`PolicyRegistry::put_pushed`]), under that engine's next
    /// number. A refused edit is logged and counted rejected by the crate's
    /// watch, and the spec in force stays.
    ///
    /// Two words of a spec are read by this gateway at its start alone: the
    /// `overload` blocks' switch, which every worker object's default
    /// thresholds are made under, and the pair plan's `pairing`, which the
    /// routes derive a pair's classes under. An edit that turns either is
    /// refused in words that name both: a restart turns them.
    ///
    /// The layer that states a request's own id is laid at a start alone
    /// too, where the start's spec asks that id: it keeps a sample of its
    /// decisions or issues a session id. So an edit that asks the id is
    /// refused, in the same words, while the spec in force asks none: where
    /// no layer stands it would take force and do nothing. A spec that asks
    /// may be edited to one that asks none, and behind that edit only a
    /// restart asks again.
    ///
    /// Nothing is started where the configuration names no file, where the
    /// path's document was never loaded (that configuration runs the
    /// routing settings' document), or where no engine stands: with the
    /// option off no watch runs. Under a controller's address this step is
    /// not reached: the controller's pushes are the later specs there.
    fn with_spec_watch(mut self, config: &RouterConfig, stages: Option<StageRegistry>) -> Self {
        let (Some(_), Some(path)) = (&config.policy_spec, &config.policy_spec_path) else {
            return self;
        };
        let (policies, workers) = (self.policy_registry.clone(), self.worker_registry.clone());
        let engine = policies.as_ref().and_then(|policies| policies.engine());
        let (Some(engine), Some(policies), Some(workers)) = (engine, policies, workers) else {
            return self;
        };
        let protection = config.overload_words_in_force().protection;
        let pairing = config.pd_pairing_in_force();
        let mut edited = config.clone();
        let check = move |document: PolicySpec| {
            let asks =
                document.explain.sample != 0 || document.issued_session_headers().next().is_some();
            edited.policy_spec = Some(document);
            let checked = Self::policy_in_force(&edited, stages.as_ref())?;
            if edited.overload_words_in_force().protection != protection
                || edited.pd_pairing_in_force() != pairing
                || asks && !engine.keeps_sample() && !engine.issues_session_ids()
            {
                return Err("Grand Central: the edit turns `overload.enabled` or `plans.pd-pair.pairing`, or turns on `explain.sample` or `issue_session_id` under a spec with neither: this gateway reads each at its start alone: restart it".to_owned());
            }
            Ok(checked)
        };
        let put = move |document, spec| policies.put_pushed(engine, &workers, document, spec);
        let watch = SpecFileWatch::start(path.into(), engine, check, put);
        self.spec_file_watch = Some(Arc::new(watch));
        self
    }

    /// Grand Central's start for a context a test builds by hand, field
    /// by field, where no builder step of this file runs: the start's own
    /// two steps, in their order and with nothing added (`policy_in_force`,
    /// then `start_engine`). It is not a second start. `stages` is
    /// the table a host would bring, where the test brings one. It is read
    /// as the test made it: the gateway's own words and its judge are in
    /// it only where the test made it by `RouterConfig::stage_table`,
    /// and they are those of the configuration it was made by. A
    /// configuration that leaves Grand Central off starts nothing.
    /// The engine is handed the test's worker registry and its load
    /// monitor's channel. Such a context keeps no cache-event monitor, so
    /// the engine is handed none, and the trees it is lent where its
    /// document reads them (`engine_caches`).
    ///
    /// The registry is handed the maker of later specs where the test
    /// brings no table (`respec` over the stock one). A table a
    /// test lends for this call cannot be kept behind it, so a start over
    /// one hands no maker, and a worker's `policy` label is not applied
    /// there.
    #[cfg(any(test, feature = "test-util"))]
    pub fn start_engine_by_hand(
        config: &RouterConfig,
        stages: Option<&StageRegistry>,
        policies: &PolicyRegistry,
        registry: &Arc<WorkerRegistry>,
        monitor: &WorkerMonitor,
    ) -> Result<(), String> {
        if let Some((document, spec)) = Self::policy_in_force(config, stages)? {
            let respec = stages.is_none().then(|| Self::respec(config, None));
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

    /// Grand Central's start for a bench, which builds no context and
    /// keeps no load monitor: the start's own two steps, in their order and
    /// with nothing added (`policy_in_force` over the stock stages, then
    /// `start_engine`), as [`Self::start_engine_by_hand`] runs
    /// them for a test. The engine is handed the bench's worker registry and
    /// `loads`, the channel of the load feed the bench publishes where a
    /// monitor would. A bench keeps no cache-event monitor, so the engine is
    /// handed none, and the trees it is lent where its document reads
    /// them (`engine_caches`). A configuration that leaves Grand
    /// Central off starts nothing. The test harness starts a test's
    /// context that keeps no load monitor by this call too, with no feed.
    #[cfg(any(test, feature = "test-util"))]
    pub fn start_engine_for_bench(
        config: &RouterConfig,
        policies: &PolicyRegistry,
        registry: &Arc<WorkerRegistry>,
        loads: Option<LoadReceiver>,
    ) -> Result<(), String> {
        if let Some((document, spec)) = Self::policy_in_force(config, None)? {
            let data = WorkerData::of(
                Arc::clone(registry) as Arc<dyn Members>,
                loads,
                Self::engine_caches(&document, &spec, None, policies, registry, true),
            );
            let respec = Some(Self::respec(config, None));
            Self::start_engine(spec, data, policies, registry, respec)?;
        }
        Ok(())
    }

    /// Create worker job queue OnceLock container
    fn with_worker_job_queue(mut self) -> Self {
        self.worker_job_queue = Some(Arc::new(OnceLock::new()));
        self
    }

    /// Create workflow engines OnceLock container
    fn with_workflow_engines(mut self) -> Self {
        self.workflow_engines = Some(Arc::new(OnceLock::new()));
        self
    }

    /// Create and initialize the MCP orchestrator from the operator's MCP
    /// config (`--mcp-config-path`), minus its server list.
    ///
    /// The servers are registered later via the InitializeMcpServers job, so
    /// startup never waits on one. The pool limits, the global proxy, the
    /// inventory settings and the approval policy have to be in place before
    /// that: the orchestrator resolves each server's proxy against its global
    /// proxy and builds its policy engine once, at construction.
    async fn with_mcp_orchestrator(mut self, router_config: &RouterConfig) -> Result<Self, String> {
        // Create OnceLock container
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

        // Store the initialized orchestrator in the OnceLock
        mcp_orchestrator_lock
            .set(Arc::new(orchestrator))
            .map_err(|_| "Failed to set MCP orchestrator in OnceLock".to_string())?;

        self.mcp_orchestrator = Some(mcp_orchestrator_lock);
        self.mcp_format_registry = Some(FormatRegistry::new());
        Ok(self)
    }

    /// Create the KV event monitor: the streams of the gRPC workers.
    ///
    /// Every gateway has one, whatever its policies: a worker under a
    /// cache-aware policy streams its KV events into the model's index, every
    /// other gRPC worker streams its load records alone, so load-aware
    /// routing prices a worker by a record at the engine's cadence rather
    /// than by the last poll (`start_kv_stream` picks the kind per worker,
    /// for a registration and for an update that rebuilt the worker alike;
    /// HTTP and ZMQ workers are never subscribed). The monitor itself
    /// is cheap (empty maps) and stays dormant until workers are added; a
    /// model without an events subscription has no index and no index
    /// gauges.
    fn with_kv_event_monitor(mut self) -> Self {
        let monitor = Arc::new(KvEventMonitor::new());
        debug!("Created KV event monitor for the workers' KV-event and load streams");
        // The load records on the streams are polls of the worker.
        if let Some(worker_monitor) = &self.worker_monitor {
            monitor.set_load_sink(worker_monitor);
        }
        // The add reads the registry before it stops or starts a stream: a
        // worker the registry no longer holds under its URL gets none.
        if let Some(registry) = &self.worker_registry {
            monitor.set_worker_registry(registry);
        }
        monitor.start_stats_task();

        // Inject monitor into PolicyRegistry — propagates to default_policy
        // and any cache-aware policy created later from a worker's policy
        // label.
        if let Some(ref registry) = self.policy_registry {
            registry.set_kv_event_monitor(Some(Arc::clone(&monitor)));
        }

        self.kv_event_monitor = Some(monitor);
        self
    }

    /// Create wasm manager if enabled in config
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

/// The orchestrator's startup configuration: the operator's MCP file with
/// its server list removed (the `InitializeMcpServers` job registers those
/// once the gateway is up), and the global proxy taken from the environment
/// (`MCP_HTTP_PROXY`, `MCP_HTTPS_PROXY`, `MCP_NO_PROXY`, or their unprefixed
/// forms) when the file sets none.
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

    /// Loopback echo server; axum::serve accepts HTTP/1.1 and prior-knowledge
    /// h2c on the same listener, mirroring a dual-protocol engine.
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

    /// Child-process body of the root-store test below (see
    /// `smg_worker::connection::http_client::no_root_store`); a no-op unless the case
    /// variable is set.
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

    /// `--upstream-http2` is a worker-client concern; the shared client keeps
    /// negotiating normally (HTTP/1.1 on cleartext, ALPN on TLS).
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

    /// The admission bucket of a ten-request cap under
    /// `rate_limit_tokens_per_second` hands out its ten tokens and refills
    /// none over 150 ms; a returned token is handed out again.
    async fn ten_tokens_and_no_refill(rate_limit_tokens_per_second: Option<i32>) {
        let config = RouterConfig {
            max_concurrent_requests: 10,
            rate_limit_tokens_per_second,
            ..RouterConfig::default()
        };
        let bucket = AppContextBuilder::new()
            .maybe_rate_limiter(&config)
            .rate_limiter
            .expect("rate limiter should be enabled");

        assert!(bucket.try_acquire(10.0).is_ok());
        // An earlier fallback refilled at max_concurrent_requests per second,
        // which would restore a token during this wait.
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(bucket.try_acquire(1.0).is_err());

        bucket.return_tokens_sync(1.0);
        assert!(bucket.try_acquire(1.0).is_ok());
    }

    #[tokio::test]
    async fn unset_rate_limit_defaults_to_no_refill() {
        ten_tokens_and_no_refill(None).await;
    }

    /// With no explicit cap the admission bucket still exists, sized by the
    /// host-derived default: the request past the bound is rejected instead
    /// of queued without limit, and a completion frees a slot again.
    #[test]
    fn unset_concurrency_cap_gets_a_host_derived_bound() {
        let bucket = AppContextBuilder::new()
            .maybe_rate_limiter(&RouterConfig::default())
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
            .maybe_rate_limiter(&config)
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

    /// Whether `with_kv_event_monitor` creates the monitor under `policy`.
    /// This run of the builder needs no storage or network.
    fn kv_monitor_created_for(policy: PolicyConfig) -> bool {
        let config = config_with_policy(policy);
        AppContextBuilder::new()
            .with_policy_registry(&config)
            .with_kv_event_monitor()
            .kv_event_monitor
            .is_some()
    }

    /// The load-snapshot feed must be wired whenever the worker monitor is
    /// built — without a KV-event monitor in the chain — so HTTP-only
    /// cache-aware deployments get waiting-prefill and KV-usage data.
    #[test]
    fn worker_monitor_wires_load_receiver_into_policies() {
        use crate::policies::as_cache_aware;

        let config = config_with_policy(PolicyConfig::CacheAware {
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
            cache_ttl_secs: 180,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
        });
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

    /// The load monitor is built with the interval the configuration states
    /// in milliseconds, over its seconds, and with the seconds where it
    /// states no milliseconds.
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

    /// The shed's Retry-After is the poll interval in whole seconds: an
    /// interval with a fraction is raised to the next second, and whole
    /// seconds read as they are.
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

    /// Every policy gets the monitor: a cache-aware one for its indexes, any
    /// other for the load stream of its gRPC workers, which the policies'
    /// load feed reads in place of the poll.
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

    /// The monitor reaches a cache-aware policy created later from a
    /// worker's policy label under a non-cache-aware default: its model's
    /// workers get the event-driven index rather than the approximate tree.
    #[test]
    fn a_cache_aware_policy_from_a_worker_label_gets_the_kv_event_monitor() {
        use crate::policies::as_cache_aware;

        let config = config_with_policy(PolicyConfig::Random);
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

    /// A dropped context lets its worker monitor go: the monitor holds the
    /// policy registry, and nothing the context builds holds the monitor
    /// back.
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

    /// The start lends Grand Central the gateway's own token trees
    /// where the document in force reads the prefixes sent to each worker,
    /// and makes none under a document that reads none. Under `cache_aware`
    /// a conversation's next turns then go back to the worker its first turn
    /// was sent to, and the model's tree holds the conversation for that
    /// worker alone.
    ///
    /// The classic policy keeps such a tree itself and reads it the same
    /// way (`model_gateway/src/policies/cache_aware.rs`,
    /// `select_worker_with_tokens`).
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

        // The start made the trees with the task that follows the context's
        // own registry: the worker that leaves it is taken out of them.
        let registry = &context.worker_registry;
        registry.remove_by_url(&first).expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while !tree.get_tenant_token_counts().is_empty() {
            assert!(Instant::now() < bound, "the trees' task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        // The trees take the document's numbers. The document the settings
        // mean states the settings' block size. A supplied document states
        // its own, whatever policy the settings name.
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

        // The start a test makes by hand lends the trees by the same rule.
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

    /// Under Grand Central a `cache_aware` policy with a selection
    /// temperature, with an overlap decay, or with an accounting time
    /// starts its engine and places its requests. The settings write each
    /// on the stage that reads a prompt's holders. That stage draws among
    /// them, and decays each by its backlog: a conversation's next turns
    /// go back to the one worker its first turn was sent to, which is
    /// drawn among nobody and stands at its own floor. No worker of the
    /// case reports a cache event, so the accounting time reads nothing.
    ///
    /// The classic policy draws among the holders of a prefix the same way
    /// (`model_gateway/src/policies/cost/default.rs`, `AffinityGroupPicker`)
    /// and decays them so (`model_gateway/src/policies/cache_aware.rs`,
    /// `apply_overlap_decay`). It books a dispatch for its accounting time
    /// beside its index of cache events alone (`resolve_selection`).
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

    /// Under Grand Central a `cache_aware` policy with the uncached credit
    /// starts its engine and places its requests. The settings write it on
    /// the stage that reads a prompt's holders: a send to a worker that
    /// holds the request's head then counts the prompt left to prefill. A
    /// conversation's next turns go back to the worker its first turn was
    /// sent to.
    ///
    /// The classic policy books that remainder for the holder it picks
    /// (`model_gateway/src/policies/cache_aware.rs`,
    /// `select_final_from_affinity`).
    #[tokio::test]
    async fn the_start_under_the_uncached_credit_places_requests() {
        a_start_places_a_conversation("balance_uncached_credit").await;
    }

    /// One start of the two cases above, under the setting named.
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

    /// Under `cache_aware` with a hash index the start lends Grand Central
    /// the gateway's own placement map. A conversation's next turns go back
    /// to the worker its first turn was sent to, and so does a prompt that
    /// shares the conversation's first head alone. The map names that
    /// worker at every boundary the conversation reaches, and the worker
    /// leaves the map when it leaves the registry. No turn observes a
    /// match ratio, a first turn and a turn that goes back alike.
    ///
    /// The classic policy keeps such a map itself and decides inside it the
    /// same way, and its hash decision observes no match ratio
    /// (`model_gateway/src/policies/cache_aware.rs`, `select_worker_hash`).
    #[tokio::test]
    async fn the_start_lends_the_engine_the_placement_map_a_hash_index_reads() {
        a_start_reads_the_placement_map_it_lends(false).await;
    }

    /// Under the uncached credit beside a hash index the start runs its
    /// engine, and a conversation is placed as it is with the word unset.
    /// A turn that goes back to its holder states the head the map names,
    /// for the engine's count of sends alone: no turn observes a match
    /// ratio.
    ///
    /// The classic policy books a holder of its map the prompt less the
    /// boundary it holds, and observes no match ratio there
    /// (`model_gateway/src/policies/cache_aware.rs`, `select_worker_hash`).
    #[tokio::test]
    async fn the_start_under_the_uncached_credit_beside_a_hash_index_observes_no_match_ratio() {
        a_start_reads_the_placement_map_it_lends(true).await;
    }

    /// One start of the two cases above: where `credits`, under the
    /// uncached credit.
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
        let mut config = config_with_policy(policy);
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
        // Each turn is placed under the case's own recorder.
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
        // The first 64 tokens alone are shared: a small share of the
        // prompt, and the deepest head that has a holder.
        let mut other: Vec<u32> = (0..64).collect();
        other.extend(9_000_000..9_000_400);
        assert_eq!(turn(&other), first, "the head of 64 tokens");
        // The recorder heard the nine turns, and no match ratio of any: a
        // first turn and a turn that went back to its holder alike.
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

        // The start made the map with the task that follows the context's
        // own registry: the worker that leaves it is taken out of the map.
        let registry = &context.worker_registry;
        registry.remove_by_url(&first).expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while !map.is_empty() {
            assert!(Instant::now() < bound, "the map's task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// A model whose index of cache events holds no block is decided in the
    /// token tree the gateway lends, and its list leaves the tree once the
    /// index holds a block. A gRPC model's index stands from the enrolment
    /// of its first worker, so the gateway answers the engine no index
    /// while it holds none (`KvEventMonitor`'s `CacheIndexes::index`).
    /// Until the first cache event a conversation's turns are stored in the
    /// tree and return by it. The engine reads the index again when it
    /// reads its table of the list again, a second at most behind the
    /// block, and from then on no prompt is written to the tree.
    ///
    /// The classic policy reads an index that holds no block as no index
    /// and then reads its own token tree
    /// (`event_index_for`, `model_gateway/src/policies/cache_aware.rs`).
    /// It asks at each request of token ids under a tree index that it
    /// does not shed for KV pressure first, so it leaves its tree with
    /// the block.
    #[tokio::test]
    async fn a_model_whose_index_holds_no_block_is_decided_in_the_lent_tree() {
        use std::time::Instant;

        use kv_index::{ContentHash, SequenceHash, StoredBlock};
        use openai_protocol::worker::RuntimeType;

        use crate::{
            policies::kv_index::index_backend::{KvIndex, WorkerBlocks},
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
        // The model's index as the enrolment of its first worker leaves it.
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

        // A worker's first event stores a block.
        let worker = index.intern_worker("grpc://w0:9000").expect("a number");
        let block = StoredBlock {
            seq_hash: SequenceHash(1),
            content_hash: ContentHash(101),
        };
        let stored = index.apply_stored(worker, &[block], None, &mut WorkerBlocks::default());
        stored.expect("a block stored");
        // Each prompt is one no worker was sent. While the list reads the
        // tree the prompt is written there, and once the list left the tree
        // no count moves.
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

    /// The start lends Grand Central the gateway's own string trees
    /// beside its token trees. Under `cache_aware` a conversation whose
    /// requests hold their prompt as text goes back, turn after turn, to
    /// the worker its first turn was sent to, and the model's string tree
    /// holds the whole conversation for that worker alone. No token tree
    /// takes a prompt of text, and the worker that leaves the registry is
    /// taken out of the string tree too.
    ///
    /// The classic policy keeps such a tree itself and reads it the same
    /// way (`model_gateway/src/policies/cache_aware.rs`,
    /// `select_worker_with_text`).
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
        // A first turn of sixteen windows of text, 64 bytes a window by the
        // settings' block size, and each next turn one window more.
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

        // The trees' task takes the worker that leaves out of the string
        // tree, as out of the token tree.
        let registry = &context.worker_registry;
        registry.remove_by_url(&first).expect("the removal");
        let bound = Instant::now() + Duration::from_secs(60);
        while !tree.get_tenant_char_count().is_empty() {
            assert!(Instant::now() < bound, "the trees' task never purged");
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }

    /// A context built on a runtime starts the task that fills the hash
    /// rings: the ring of a generation is filled with no request to read it.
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

    /// A gateway whose one router is a provider's, with Grand
    /// Central on.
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

    /// A gateway whose one router is a provider's places its requests by no
    /// routing policy, so Grand Central's option moves nothing
    /// there. The gateway starts, no engine runs, the registry keeps the
    /// classic policies, and the pairing mode is the configuration's own.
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

    /// A supplied document is never dropped in silence: beside a provider's
    /// mode alone the start refuses it in the Grand Central crate's words, which
    /// name the mode.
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

    /// A pair gateway that Grand Central places for, under no spec, with a
    /// cap of 2 on its prefill requests in flight.
    fn a_pair_gateway_with_a_prefill_cap() -> RouterConfig {
        RouterConfig {
            mode: crate::config::RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            },
            grand_central: true,
            prefill_max_inflight_requests_per_worker: 2,
            ..RouterConfig::default()
        }
    }

    /// That gateway beside a supplied document: the pair presets.
    fn beside_a_document(own: &RouterConfig) -> RouterConfig {
        use smg_grand_central::document::PolicySpec;

        let presets = PolicySpec::pair_presets("round_robin", "round_robin");
        RouterConfig {
            policy_spec: Some(presets.expect("the pair presets")),
            ..own.clone()
        }
    }

    /// A start holds a configuration it was handed unvalidated to the
    /// validator's rule for the gateway's own admissions. Beside a supplied
    /// document and under a controller's address the start is refused for
    /// the cap, by its flag and in the validator's words. Under no spec the
    /// start's step takes the same cap.
    #[tokio::test]
    async fn a_start_under_a_spec_refuses_the_gateways_own_prefill_admission() {
        let own = a_pair_gateway_with_a_prefill_cap();
        let beside = beside_a_document(&own);
        let under = RouterConfig {
            grand_central_address: Some("127.0.0.1:1".to_owned()),
            ..own.clone()
        };
        for config in [beside, under] {
            let words = config.validate().expect_err("the validator's refusal");
            let refused = AppContext::from_config(config, 30, None, None)
                .await
                .expect_err("the start is refused");
            assert_eq!(refused, format!("Grand Central: {words}"));
            assert!(
                refused.contains("--prefill-max-inflight-requests-per-worker is refused"),
                "{refused}"
            );
        }
        let step = AppContextBuilder::policy_in_force(&own, None);
        assert!(matches!(step, Ok(Some(_))), "the cap stands under no spec");
    }

    /// A build holds the configuration it is handed to the same refusal: a
    /// setter can hand it another one than a start checked. Beside a
    /// supplied document the build is refused for the cap, in the
    /// validator's words. It is refused too where the registry runs a
    /// supplied document that the configuration does not name. Under no
    /// spec the cap is taken, and the build goes on to the first field that
    /// this case leaves out.
    #[tokio::test]
    async fn a_build_under_a_spec_refuses_the_gateways_own_prefill_admission() {
        use std::sync::OnceLock;

        let build = |config: &RouterConfig, policies: PolicyRegistry| {
            AppContext::builder()
                .router_config(config.clone())
                .worker_registry(Arc::new(WorkerRegistry::new()))
                .policy_registry(Arc::new(policies))
                .worker_job_queue(Arc::new(OnceLock::new()))
                .build()
        };
        let refusal =
            |config: &RouterConfig, policies: PolicyRegistry| match build(config, policies) {
                Err(AppContextBuildError::InvalidConfig(words)) => words,
                Err(other) => panic!("another refusal: {other}"),
                Ok(_) => panic!("the build is taken"),
            };
        let own = a_pair_gateway_with_a_prefill_cap();
        let classic = || PolicyRegistry::new(own.policy.clone());

        let beside = beside_a_document(&own);
        let words = beside.validate().expect_err("the validator's refusal");
        assert_eq!(refusal(&beside, classic()), words.to_string());

        let no_cap = RouterConfig {
            prefill_max_inflight_requests_per_worker: 0,
            ..beside
        };
        let under = refusal(&own, PolicyRegistry::of_config(&no_cap));
        assert!(
            under.contains("--prefill-max-inflight-requests-per-worker is refused under a spec"),
            "{under}"
        );

        let built = build(&own, classic());
        assert!(
            matches!(built, Err(AppContextBuildError::MissingField(_))),
            "the cap stands under no spec"
        );
    }

    /// Under the multi-router setting a provider's mode has the regular
    /// document: the engine starts, and it decides for the gateway's
    /// self-hosted routers.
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

    /// The start says that the option moves nothing, once. The option's
    /// other readers say nothing.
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

    /// Under Grand Central a `cache_aware` policy over the hash kind of the
    /// cache index keeps a request it placed alone in the placement map
    /// the engine is lent, and a side of a pair in the engine's record of
    /// sent prefixes. With boundaries a request reaches, the start runs its
    /// engine and says no line of the index: not at its step with Grand
    /// Central off, under the tree kind, over a supplied document or under
    /// the uncached credit, not where the check refuses the start, and not
    /// where the gateway starts.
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
        let step = |config: &RouterConfig| AppContextBuilder::policy_in_force(config, None);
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
        // The uncached credit beside the hash index is a setting the check
        // takes: a holder's pick inside the lent map states its head.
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
        // A document the check refuses: the start ends by the refusal alone.
        // Its first binding names a profile the document does not write.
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
        // The gateway hands the engine the profile a request names, so its
        // check takes a document that lets a request name one. A supplied
        // document that differs from the settings' stands beside the
        // default settings alone.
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

    /// A request carries `view.max_block_hashes` block hashes at most, which
    /// the routing settings never raise, so under the hash kind of the
    /// cache index a boundary past them keys no side of a prefill-decode
    /// pair. The start runs its engine and says so once, by the setting's
    /// name and the boundaries past. Its step says nothing with Grand
    /// Central off, under the tree kind, or over a supplied document, which
    /// states its own view.
    #[tokio::test]
    async fn the_start_says_once_which_boundaries_of_a_hash_index_key_no_pair() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use crate::config::{CacheIndexKind, PolicyConfig};

        const LINE: &str = "cache_index = hash";
        const SAID: &str = "cache_boundaries [8192, 32768] lie past the 4096 tokens a request is hashed to at the document's block size of 16 tokens, so cache_aware remembers no prefill-decode pair at them";
        let of_kind = |kind: CacheIndexKind| {
            let boundaries = vec![512, 8192, 32768];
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
        let step = |config: &RouterConfig| AppContextBuilder::policy_in_force(config, None);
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

    /// A gateway's routers serve families of requests, and the policy spec
    /// in force can bind a plan for fewer of them: each request of a family
    /// left out is answered 501 under one code. The start runs its engine
    /// and says so once, in one warning: the families by their plans'
    /// names, then the refusal of the plans the routing settings passed
    /// over, said once. So a gateway of many routers in a pair mode under
    /// the sticky override, whose main hash ring reads the routing key
    /// header where the override's headers leave it out. Where those
    /// headers name it nothing is left out, and neither that start nor one
    /// with Grand Central off says the line.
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
        // The override's headers leave the routing key header out. The
        // settings pass their three sides and their two families over for
        // one refusal, and the pair's own plan stands.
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
        let said = format!(
            "{}, {} ({refusal}). Each such request is answered 501 {NO_PLAN_BOUND_CODE}",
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

        let context = AppContext::from_config(unnamed, 30, None, None)
            .await
            .expect("the gateway starts");
        let registry = &context.policy_registry;
        assert!(registry.engine().is_some(), "the engine runs");
        logs.assert(|lines: &[&str]| {
            let lines: Vec<_> = lines.iter().filter(|line| line.contains(LINE)).collect();
            match lines.as_slice() {
                [line] if !line.contains("WARN") || !line.contains(said.as_str()) => {
                    Err(format!("the start said it otherwise: {line}"))
                }
                [line] => match line.matches(refusal.as_str()).count() {
                    1 => Ok(()),
                    times => Err(format!("the line says the refusal {times} times: {line}")),
                },
                lines => Err(format!("the start said the line {} times", lines.len())),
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

    /// The registry the gateway builds connects its mesh imports through
    /// the gateway's connector: an imported gRPC worker's connect reaches
    /// for its engine, it is not refused for want of a connector.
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

    /// The app wires its worker registry into the monitor: an add for a
    /// gRPC worker the registry does not hold starts no stream, and the
    /// same worker gets one once registered.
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

    /// The three readings of `max_concurrent_requests`, pinned in one place
    /// for the admission bucket and the start-up checks alike.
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

/// The test fixture shared by the modules whose cases need an `AppContext`
/// built by hand.
#[cfg(test)]
pub(crate) mod testing {
    use std::sync::Arc;

    use smg_worker::connection::http_client::WorkerHttpClientCache;

    use super::{AppContext, BackendConnector};
    use crate::{
        admin::worker_service::WorkerService,
        config::RouterConfig,
        middleware::{AuthConfig, TokenBucket},
        observability::inflight_tracker::InFlightRequestTracker,
        policies::PolicyRegistry,
        routers::{
            common::{openai_bridge, realtime::RealtimeRegistry, snapshot::WorkerRegistry},
            grpc::multimodal::MultimodalConfigRegistry,
        },
        server::http_client,
    };

    /// An `AppContext` over `router_config` and `worker_registry`: in-memory
    /// storage, a generous rate limiter, no gateway, worker monitor or WASM
    /// manager, the policy registry the configuration's policy, routing-key
    /// override and pairing mode select, and an uninitialized worker job
    /// queue: submitted jobs are accepted and queued but never processed, so a
    /// test observes what a step or a pass submits without spawning workflow
    /// background tasks.
    pub(crate) fn app_context_for_tests(
        router_config: RouterConfig,
        worker_registry: Arc<WorkerRegistry>,
    ) -> Arc<AppContext> {
        let job_queue = Arc::new(std::sync::OnceLock::new());

        Arc::new(AppContext {
            gateway_auth: AuthConfig::new(None),
            client: http_client(),
            router_config: router_config.clone(),
            rate_limiter: Some(Arc::new(TokenBucket::new(1000, 1000))),
            rate_limit_manager: None,
            worker_registry: Arc::clone(&worker_registry),
            worker_follower: None,
            stated_name: None,
            _spec_file_watch: None,
            engine_connector: BackendConnector::shared(),
            prefill_admission: None,
            policy_registry: Arc::new(
                PolicyRegistry::with_override(
                    router_config.policy.clone(),
                    router_config.routing_key_override.clone(),
                )
                .with_pd_pairing_mode(router_config.pd_pairing_mode),
            ),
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
            workflow_engines: Arc::new(std::sync::OnceLock::new()),
            mcp_orchestrator: Arc::new(std::sync::OnceLock::new()),
            mcp_format_registry: openai_bridge::FormatRegistry::new(),
            tokenizer_registry: Arc::new(llm_tokenizer::registry::TokenizerRegistry::new()),
            multimodal_config_registry: Arc::new(MultimodalConfigRegistry::new()),
            media_connector: std::sync::OnceLock::new(),
            tokenizer_load_failures: Arc::default(),
            worker_loaded_tokenizers: Arc::default(),
            wasm_manager: None,
            worker_client_cache: Arc::new(WorkerHttpClientCache::new(
                router_config.worker_http_client_settings(),
            )),
            pool_backend_tls: Arc::new(super::PoolBackendTlsRegistry::new()),
            registration_settings: router_config.registration_settings(),
            worker_service: Arc::new(WorkerService::new(
                worker_registry,
                job_queue,
                router_config,
            )),
            inflight_tracker: InFlightRequestTracker::new(),
            kv_event_monitor: None,
            rl: None,
            realtime_registry: Arc::new(RealtimeRegistry::new()),
            webrtc_bind_addr: None,
            webrtc_stun_server: None,
        })
    }

    /// An `AppContext` with an uninitialized worker job queue: submitted jobs are
    /// accepted and queued but never processed, so a test observes what is
    /// *submitted* without spawning workflow background tasks.
    /// [`live_app_context`] is the one whose jobs run.
    pub(crate) fn create_test_app_context() -> Arc<AppContext> {
        let router_config = RouterConfig::builder()
            .worker_startup_timeout_secs(1)
            .build_unchecked();

        // Note: Using uninitialized queue for tests to avoid spawning background workers
        // Jobs submitted during tests will queue but not be processed
        app_context_for_tests(router_config, Arc::new(WorkerRegistry::new()))
    }

    /// An `AppContext` whose jobs run: a live job queue and workflow engines, so
    /// a test observes what the registry *ends up with* once its jobs run.
    /// Regular routing with round-robin, a five-second startup window for an
    /// engine slow to answer its probes, and no drain wait on removal.
    /// [`create_test_app_context`] is the one whose jobs never run.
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
        let context = Arc::new(
            AppContext::builder()
                .router_config(config.clone())
                .client(http_client())
                .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
                .worker_registry(Arc::new(WorkerRegistry::new()))
                .policy_registry(Arc::new(PolicyRegistry::new(config.policy.clone())))
                .response_storage(Arc::new(MemoryResponseStorage::new()))
                .conversation_storage(Arc::new(MemoryConversationStorage::new()))
                .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
                .worker_job_queue(Arc::new(OnceLock::new()))
                .workflow_engines(Arc::new(OnceLock::new()))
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

    /// The follower of a case that needs no context: on the two targets
    /// that build a controller, which such a case serves.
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
            /// A follower that keeps the link and reads no pushed spec,
            /// started as the crate's worker follower is: for a case that
            /// follows a controller's list over a bare registry, where no
            /// engine stands to put a spec in force on.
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

// The follower's cases: their file holds itself to the two targets that
// build a controller. Another file's case that serves a controller takes
// the controller's shape from them.
#[cfg(test)]
#[path = "../tests/unit/app_context/worker_follower_tests.rs"]
pub(crate) mod worker_follower_tests;

// The cases of a gateway alone that watches its spec file.
#[cfg(test)]
#[path = "../tests/unit/app_context/spec_file_watch_tests.rs"]
mod spec_file_watch_tests;

// The cases of the priority scheduler's switch beside a pair that waits,
// at the start, at the check of a policy spec and at an edit's check.
#[cfg(test)]
#[path = "../tests/unit/app_context/scheduler_beside_a_waiting_pair.rs"]
mod scheduler_beside_a_waiting_pair;

// The cases of per-InferencePool BackendTLSPolicy lookup and mTLS registration.
#[cfg(test)]
#[path = "../tests/unit/app_context/pool_backend_tls_tests.rs"]
mod pool_backend_tls_tests;
