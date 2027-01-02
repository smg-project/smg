use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    future::Future,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use dashmap::{mapref::entry::Entry, DashMap, DashSet};
use parking_lot::RwLock;
use rmcp::{
    model::{CallToolRequestParams, CallToolResult},
    service::{ClientInitializeError, RunningService, ServiceError},
    transport::streamable_http_client::StreamableHttpError,
    RoleClient,
};
use rustls::crypto::{ring, CryptoProvider};
use serde_json::Value;
use tokio::{
    sync::mpsc,
    time::{error::Elapsed, Timeout},
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

use super::{
    config::{
        ArgMappingConfig, BuiltinToolType, McpConfig, McpProxyConfig, McpServerConfig,
        McpTransport, Prompt, Resource,
    },
    handler::{HandlerRequestContext, RefreshRequest, SmgClientHandler},
    metrics::McpMetrics,
    pool::{Listing, McpConnectionPool, PoolKey, UrlLookup},
    reconnect::ReconnectionManager,
};
use crate::{
    approval::{
        audit::AuditLog, policy::PolicyEngine, ApprovalDecision, ApprovalManager, ApprovalMode,
        ApprovalOutcome, ApprovalParams, McpApprovalRequest,
    },
    error::{McpError, McpResult},
    inventory::{
        AliasTarget, ArgMapping, QualifiedToolName, ToolCategory, ToolEntry, ToolInventory,
        ALIAS_SERVER_KEY,
    },
    tenant::TenantContext,
};

const MAX_LISTING_PAGES: usize = 1_000;

const MAX_LISTING_BYTES: usize = {
    use rmcp::transport::async_rw::DEFAULT_MAX_LINE_LENGTH;
    DEFAULT_MAX_LINE_LENGTH
};

fn listing_error_message(error: &ServiceError) -> String {
    if let ServiceError::TransportSend(transport) = error {
        if let Some(StreamableHttpError::Client(client_err)) = transport
            .error
            .downcast_ref::<StreamableHttpError<reqwest::Error>>()
        {
            if let Some(status) = client_err.status() {
                return format!("Transport send error: HTTP status {status}");
            }
            if let Some(source) = std::error::Error::source(client_err) {
                return format!("Transport send error: {source}");
            }
            return "Transport send error: HTTP client error".to_string();
        }
    }
    error.to_string()
}

/// Fails past [`MAX_LISTING_PAGES`] pages or, once a second page is named, past
/// [`MAX_LISTING_BYTES`] bytes including the first page; a one-page listing is taken as sent.
async fn walk_pages<T, P, F>(mut page: P) -> Result<Vec<T>, String>
where
    T: serde::Serialize,
    P: FnMut(Option<String>) -> F,
    F: Future<Output = Result<(Vec<T>, Option<String>), ServiceError>>,
{
    let mut items = Vec::new();
    let mut bytes = 0usize;
    let mut cursor = None;
    for _ in 0..MAX_LISTING_PAGES {
        let later_page = cursor.is_some();
        let (listed, next) = page(cursor)
            .await
            .map_err(|error| listing_error_message(&error))?;
        if later_page || next.is_some() {
            bytes = listed
                .iter()
                .fold(bytes, |sum, item| sum.saturating_add(serialized_len(item)));
            if bytes > MAX_LISTING_BYTES {
                return Err("the listing holds more bytes than one message".to_string());
            }
        }
        items.extend(listed);
        match next {
            Some(next) => cursor = Some(next),
            None => return Ok(items),
        }
    }
    Err("the listing runs past the pages one listing walks".to_string())
}

fn serialized_len(item: &impl serde::Serialize) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut count = Count(0);
    match serde_json::to_writer(&mut count, item) {
        Ok(()) => count.0,
        Err(_) => usize::MAX,
    }
}

fn page_at(cursor: Option<String>) -> rmcp::model::PaginatedRequestParams {
    rmcp::model::PaginatedRequestParams::default().with_cursor(cursor)
}

/// The listing is boxed: a connect awaits it inline and gateway start awaits each connect, so an
/// inline listing would grow both.
async fn tools_within<S: rmcp::service::Service<RoleClient>>(
    bound: Duration,
    client: &RunningService<RoleClient, S>,
    server_key: &str,
    log_label: &str,
    category: ToolCategory,
) -> Result<Vec<ToolEntry>, String> {
    let log_label = match category {
        ToolCategory::Static => configured_label(log_label),
        _ => printable_label(log_label),
    };
    let listing = Box::pin(tools_of(client, server_key, log_label, category));
    match tokio::time::timeout(bound, listing).await {
        Ok(listed) => listed,
        Err(_) => {
            warn!("Listing tools from '{}' did not end in time", log_label);
            Err("the tool listing did not end in time".to_string())
        }
    }
}

/// A caller hands the listing boxed, as [`tools_within`] boxes its own.
async fn listed_within<T>(
    bound: Duration,
    listing: impl Future<Output = Option<T>>,
    server_key: &str,
    kind: &str,
) -> Option<T> {
    match tokio::time::timeout(bound, listing).await {
        Ok(listed) => listed,
        Err(_) => {
            warn!("Listing {} from '{}' did not end in time", kind, server_key);
            None
        }
    }
}

async fn tools_of<S: rmcp::service::Service<RoleClient>>(
    client: &RunningService<RoleClient, S>,
    server_key: &str,
    log_label: &str,
    category: ToolCategory,
) -> Result<Vec<ToolEntry>, String> {
    let listing = walk_pages(|cursor| async move {
        let page = client.peer().list_tools(Some(page_at(cursor))).await?;
        Ok::<_, ServiceError>((page.tools, page.next_cursor))
    });
    match listing.await {
        Ok(tools) => {
            info!("Discovered {} tools from '{}'", tools.len(), log_label);
            Ok(tools
                .into_iter()
                .enumerate()
                .map(|(position, tool)| {
                    ToolEntry::from_server_tool(server_key, tool)
                        .with_category(category)
                        .with_position(position)
                })
                .collect())
        }
        Err(e) => {
            warn!("Failed to list tools from '{}': {}", log_label, e);
            Err(e)
        }
    }
}

async fn prompts_of<S: rmcp::service::Service<RoleClient>>(
    client: &RunningService<RoleClient, S>,
    server_key: &str,
) -> Option<Vec<(String, Prompt)>> {
    let listing = walk_pages(|cursor| async move {
        let page = client.peer().list_prompts(Some(page_at(cursor))).await?;
        Ok::<_, ServiceError>((page.prompts, page.next_cursor))
    });
    match listing.await {
        Ok(prompts) => {
            info!("Discovered {} prompts from '{}'", prompts.len(), server_key);
            Some(
                prompts
                    .into_iter()
                    .map(|prompt| (prompt.name.clone(), prompt))
                    .collect(),
            )
        }
        Err(e) => {
            debug!("No prompts from '{}': {}", server_key, e);
            None
        }
    }
}

async fn resources_of<S: rmcp::service::Service<RoleClient>>(
    client: &RunningService<RoleClient, S>,
    server_key: &str,
) -> Option<Vec<(String, Resource)>> {
    let listing = walk_pages(|cursor| async move {
        let page = client.peer().list_resources(Some(page_at(cursor))).await?;
        Ok::<_, ServiceError>((page.resources, page.next_cursor))
    });
    match listing.await {
        Ok(resources) => {
            info!(
                "Discovered {} resources from '{}'",
                resources.len(),
                server_key
            );
            Some(
                resources
                    .into_iter()
                    .map(|resource| (resource.uri.clone(), resource))
                    .collect(),
            )
        }
        Err(e) => {
            debug!("No resources from '{}': {}", server_key, e);
            None
        }
    }
}

fn arg_mapping_of(config: &ArgMappingConfig) -> ArgMapping {
    let mut mapping = ArgMapping::new();
    for (from, to) in &config.renames {
        mapping = mapping.with_rename(from, to);
    }
    for (key, value) in &config.defaults {
        mapping = mapping.with_default(key, value.clone());
    }
    for (key, value) in &config.overrides {
        mapping = mapping.with_override(key, value.clone());
    }
    mapping
}

/// The listing goes in before what the server no longer lists goes out, so a reader finds every
/// tool both listings hold at every moment.
fn swap_server_tools(inventory: &ToolInventory, config: &McpServerConfig, tools: Vec<ToolEntry>) {
    let listed: HashSet<String> = tools
        .iter()
        .map(|entry| entry.tool_name().to_string())
        .collect();
    for mut entry in tools {
        let direct = config
            .tools
            .as_ref()
            .and_then(|configs| configs.get(entry.tool_name()))
            .filter(|tool_config| tool_config.alias.is_none())
            .and_then(|tool_config| tool_config.arg_mapping.as_ref());
        if let Some(mapping) = direct {
            entry.arg_mapping = Some(arg_mapping_of(mapping));
        }
        inventory.insert_entry(entry);
    }
    inventory.retain_server_tool_entries(&config.name, &listed);
}

fn install_prompts(inventory: &ToolInventory, server_key: &str, prompts: Vec<(String, Prompt)>) {
    for (name, prompt) in prompts {
        inventory.insert_prompt(name, server_key.to_string(), prompt);
    }
}

fn install_resources(
    inventory: &ToolInventory,
    server_key: &str,
    resources: Vec<(String, Resource)>,
) {
    for (uri, resource) in resources {
        inventory.insert_resource(uri, server_key.to_string(), resource);
    }
}

fn register_alias(
    inventory: &ToolInventory,
    alias_name: &str,
    target_server: &str,
    target_tool: &str,
    arg_mapping: Option<ArgMapping>,
) -> McpResult<()> {
    let target_entry = inventory
        .get_entry(target_server, target_tool)
        .ok_or_else(|| McpError::ToolNotFound(format!("{target_server}:{target_tool}")))?;

    let alias_target = AliasTarget {
        target: QualifiedToolName::new(target_server, target_tool),
        arg_mapping,
    };

    let alias_entry = ToolEntry::new(
        QualifiedToolName::new(ALIAS_SERVER_KEY, alias_name),
        target_entry.tool.clone(),
    )
    .with_alias(alias_target);

    inventory.insert_entry(alias_entry);

    inventory.register_alias(
        alias_name.to_string(),
        QualifiedToolName::new(target_server, target_tool),
    );

    info!(
        "Registered alias '{}' → '{}:{}'",
        alias_name, target_server, target_tool
    );
    Ok(())
}

fn apply_tool_configs(inventory: &ToolInventory, config: &McpServerConfig) {
    let Some(tools) = &config.tools else {
        return;
    };
    for (tool_name, tool_config) in tools {
        if !inventory.has_tool_qualified(&config.name, tool_name) {
            warn!(
                "Tool config for '{}:{}' but tool not found on server",
                config.name, tool_name
            );
            continue;
        }
        if let Some(alias_name) = &tool_config.alias {
            let arg_mapping = tool_config.arg_mapping.as_ref().map(arg_mapping_of);
            if let Err(e) =
                register_alias(inventory, alias_name, &config.name, tool_name, arg_mapping)
            {
                warn!(
                    "Failed to register alias '{}' for '{}:{}': {}",
                    alias_name, config.name, tool_name, e
                );
            } else {
                info!(
                    "Registered alias '{}' → '{}:{}'",
                    alias_name, config.name, tool_name
                );
            }
        }
    }
}

fn build_request_headers(
    token: Option<&str>,
    custom_headers: &HashMap<String, String>,
) -> McpResult<reqwest::header::HeaderMap> {
    let mut headers = reqwest::header::HeaderMap::new();

    if let Some(tok) = token {
        headers.insert(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {tok}")
                .parse()
                .map_err(|e| McpError::Transport(format!("auth token: {e}")))?,
        );
    }

    for (key, value) in custom_headers {
        headers.insert(
            reqwest::header::HeaderName::from_bytes(key.as_bytes())
                .map_err(|e| McpError::Transport(format!("header name: {e}")))?,
            value
                .parse()
                .map_err(|e| McpError::Transport(format!("header value: {e}")))?,
        );
    }

    Ok(headers)
}

/// The HTTP client takes the process provider (reqwest's `rustls-no-provider` feature) and panics
/// at build time when there is none; a provider installed earlier stays.
fn install_crypto_provider() {
    if CryptoProvider::get_default().is_none() {
        // An error here means another thread installed one in between, which is the outcome wanted.
        let _ = ring::default_provider().install_default();
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "the crate's one direct client construction; the process TLS crypto provider is installed first"
)]
pub(crate) fn http_client_builder() -> reqwest::ClientBuilder {
    install_crypto_provider();
    reqwest::Client::builder().default_headers(default_request_headers())
}

/// The client is built without decoders, so it accepts only `identity`; a coded body would fail to
/// parse as a protocol message (RFC 9110, section 12.5.3).
fn default_request_headers() -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT_ENCODING,
        reqwest::header::HeaderValue::from_static("identity"),
    );
    headers
}

const REDIRECT_LEAVES_ORIGIN: &str =
    "a redirect outside the origin of the server entry is not followed";

fn same_origin_redirects() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let next = attempt.url();
        let same_origin = attempt.previous().last().is_some_and(|before| {
            before.scheme() == next.scheme()
                && before.host_str() == next.host_str()
                && before.port_or_known_default() == next.port_or_known_default()
        });
        let hops = attempt.previous().len();
        if !same_origin {
            attempt.error(REDIRECT_LEAVES_ORIGIN)
        } else if hops > 10 {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    })
}

/// States the cause from the failure's typed parts alone: the library's texts quote the server's
/// address, credentials included, and what the server answered.
fn streamable_connect_failed(context: &str, error: &ClientInitializeError) -> McpError {
    type Failure = StreamableHttpError<reqwest::Error>;
    let cause = match error {
        ClientInitializeError::TransportError { error, .. } => {
            match error.error.downcast_ref::<Failure>() {
                Some(Failure::Client(error)) => client_failure(error),
                Some(Failure::HttpStatus(error)) => format!("HTTP {}", error.status),
                Some(Failure::AuthRequired(_)) => "HTTP 401".to_string(),
                Some(Failure::InsufficientScope(_)) => "HTTP 403".to_string(),
                Some(Failure::UnexpectedServerResponse(text)) => text
                    // The library's `HTTP 404`; the server's words follow it.
                    .get(..8)
                    .filter(|head| head.starts_with("HTTP ") && head[5..].parse::<u16>().is_ok())
                    .unwrap_or("an unexpected answer")
                    .to_string(),
                _ => "an unexpected answer".to_string(),
            }
        }
        ClientInitializeError::JsonRpcError(error) => format!("JSON-RPC error {}", error.code.0),
        _ => "no MCP handshake".to_string(),
    };
    McpError::ConnectionFailed(format!("{context}: {cause}"))
}

fn client_failure(error: &reqwest::Error) -> String {
    use std::error::Error;

    let mut causes = std::iter::successors(error.source(), |cause| (*cause).source());
    if error.is_redirect() {
        // The redirect policy's own reason.
        return causes.next().map_or_else(String::new, ToString::to_string);
    }
    if error.is_timeout() {
        return "timed out".to_string();
    }
    match causes.find_map(|cause| cause.downcast_ref::<std::io::Error>()) {
        Some(io) => io_failure(io),
        None => "the request failed".to_string(),
    }
}

fn io_failure(io: &std::io::Error) -> String {
    // The HTTPS connector wraps the TLS client's I/O error in another.
    let io = std::iter::successors(Some(io), |io| io.get_ref()?.downcast_ref())
        .last()
        .unwrap_or(io);
    let tls = io
        .get_ref()
        .and_then(|err| err.downcast_ref::<rustls::Error>());
    match (tls, io.kind().to_string()) {
        (Some(rustls::Error::InvalidCertificate(_)), _) => {
            "its certificate was refused".to_string()
        }
        (Some(_), _) => "the TLS handshake failed".to_string(),
        // The resolver's error has no stable kind name and no OS code; a socket error carries one.
        (_, kind) if kind == "uncategorized error" && io.raw_os_error().is_none() => {
            "the host was not found".to_string()
        }
        (_, kind) => format!("no answer: {kind}"),
    }
}

fn build_http_client(
    proxy_config: Option<&McpProxyConfig>,
    token: Option<&str>,
    custom_headers: &HashMap<String, String>,
) -> McpResult<reqwest::Client> {
    let mut builder = http_client_builder()
        .connect_timeout(Duration::from_secs(10))
        .redirect(same_origin_redirects());

    if let Some(proxy_cfg) = proxy_config {
        builder = super::proxy::apply_proxy_to_builder(builder, proxy_cfg)?;
    }

    let req_headers = build_request_headers(token, custom_headers)?;
    if !req_headers.is_empty() {
        builder = builder.default_headers(req_headers);
    }

    builder
        .build()
        .map_err(|e| McpError::Transport(format!("build HTTP client: {e}")))
}

fn sse_unsupported(server_name: &str) -> McpError {
    McpError::Transport(format!(
        "server '{server_name}': the SSE client transport was removed in rmcp 1.7; \
         use 'protocol: streamable' instead"
    ))
}

// Long enough for host-like names, short enough to mask signed tokens (68+ bytes) and long keys.
const MAX_LABEL_LEN: usize = 64;

/// Request-supplied label for logs and errors: kept when <= `MAX_LABEL_LEN` bytes, starting with
/// an ASCII letter and using only ASCII letters, digits, `-`, and `_`; else `"unnamed"`.
pub fn printable_label(label: &str) -> &str {
    let plain = |c: char| c.is_ascii_alphanumeric() || c == '-' || c == '_';
    if label.len() <= MAX_LABEL_LEN
        && label.starts_with(|c: char| c.is_ascii_alphabetic())
        && label.chars().all(plain)
    {
        label
    } else {
        "unnamed"
    }
}

/// Configured server name for tool-listing logs; request labels must use [`printable_label`].
/// Kept for 1..=`MAX_LABEL_LEN` ASCII letters, digits, `.`, `-`, and `_`; else `"unnamed"`.
fn configured_label(label: &str) -> &str {
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_');
    if !label.is_empty() && label.len() <= MAX_LABEL_LEN && label.chars().all(plain) {
        label
    } else {
        "unnamed"
    }
}

type McpClientWithHandler = RunningService<RoleClient, SmgClientHandler>;

#[derive(Clone)]
struct ServerEntry {
    client: Arc<McpClientWithHandler>,
    handler: Arc<SmgClientHandler>,
    config: McpServerConfig,
    list_error: Option<String>,
}

/// A connected dynamic server: its URL, the key it is pooled under, and why listing its tools
/// failed (`None` when it did not).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectedServer {
    pub server_key: String,
    pub list_error: Option<String>,
    pub pool_key: PoolKey,
}

enum ApprovalExecutionResult {
    Success(CallToolResult),
    PendingApproval(McpApprovalRequest),
}

#[derive(Debug, Clone)]
pub struct ToolExecutionInput {
    pub call_id: String,
    pub tool_name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolExecutionOutput {
    pub call_id: String,
    pub tool_name: String,
    pub server_key: String,
    pub server_label: String,
    pub arguments_str: String,
    pub output: Value,
    pub is_error: bool,
    pub error_message: Option<String>,
    /// [`McpError::kind`] of a call that failed, as opposed to a tool that answered an error.
    pub error_kind: Option<&'static str>,
    pub duration: Duration,
}

impl ToolExecutionOutput {
    /// Test-only constructor for downstream crates blocked by
    /// `#[non_exhaustive]`. One positional arg per public field is
    /// intentional so adding a field forces every test to consider it.
    #[expect(
        clippy::too_many_arguments,
        reason = "Test fixture constructor; one arg per field is intentional."
    )]
    pub fn new_for_test(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        server_key: impl Into<String>,
        server_label: impl Into<String>,
        arguments_str: impl Into<String>,
        output: Value,
        is_error: bool,
        error_message: Option<String>,
        error_kind: Option<&'static str>,
        duration: Duration,
    ) -> Self {
        Self {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            server_key: server_key.into(),
            server_label: server_label.into(),
            arguments_str: arguments_str.into(),
            output,
            is_error,
            error_message,
            error_kind,
            duration,
        }
    }
}

/// Result from resolved tool execution that preserves interactive approval state.
#[derive(Debug, Clone)]
pub enum ToolExecutionResult {
    Executed(ToolExecutionOutput),
    PendingApproval(PendingToolExecution),
}

/// A tool call held for the user's approval, with the approval request to send them.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PendingToolExecution {
    pub call_id: String,
    pub tool_name: String,
    pub server_key: String,
    pub server_label: String,
    pub arguments_str: String,
    pub approval_request: McpApprovalRequest,
    pub duration: Duration,
}

impl ToolExecutionResult {
    /// Flattens the result into an output, turning a pending approval into an error output.
    #[must_use]
    pub fn into_output(self) -> ToolExecutionOutput {
        match self {
            Self::Executed(output) => output,
            Self::PendingApproval(pending) => ToolExecutionOutput {
                call_id: pending.call_id,
                tool_name: pending.tool_name,
                server_key: pending.server_key,
                server_label: pending.server_label,
                arguments_str: pending.arguments_str,
                output: serde_json::json!({
                    "error": "Tool requires approval (not supported in this context)"
                }),
                is_error: true,
                error_message: Some(
                    "Tool requires approval (not supported in this context)".to_string(),
                ),
                error_kind: Some(McpError::APPROVAL),
                duration: pending.duration,
            },
        }
    }
}

/// Main orchestrator for MCP operations.
pub struct McpOrchestrator {
    static_servers: Arc<DashMap<String, ServerEntry>>,
    configured_static_servers: DashSet<String>,
    /// The first server registered for a type keeps it; written where an entry goes into
    /// `static_servers`, emptied where that map is.
    builtin_servers: Arc<RwLock<Vec<(BuiltinToolType, String, String)>>>,
    tool_inventory: Arc<ToolInventory>,
    approval_manager: Arc<ApprovalManager>,
    connection_pool: Arc<McpConnectionPool>,
    metrics: Arc<McpMetrics>,
    refresh_tx: mpsc::Sender<RefreshRequest>,
    active_executions: Arc<AtomicUsize>,
    shutdown_token: CancellationToken,
    reconnection_locks: Arc<DashMap<String, Arc<ReconnectionLock>>>,
    reconnection: ReconnectionManager,
    reconnect_attempt_bound: Duration,
    config: McpConfig,
}

impl McpOrchestrator {
    pub async fn new(config: McpConfig) -> McpResult<Self> {
        config
            .validate()
            .map_err(|e| McpError::Config(e.to_string()))?;

        let tool_inventory = Arc::new(ToolInventory::new());
        let metrics = Arc::new(McpMetrics::new());

        let audit_log = Arc::new(AuditLog::new());
        let policy_engine = Arc::new(PolicyEngine::from_yaml_config(
            &config.policy,
            Arc::clone(&audit_log),
        ));
        let approval_manager = Arc::new(ApprovalManager::new(policy_engine, audit_log));

        let mut connection_pool =
            McpConnectionPool::with_full_config(config.pool.max_connections, config.proxy.clone());

        let inventory_clone = Arc::clone(&tool_inventory);
        let metrics_clone = Arc::clone(&metrics);
        connection_pool.set_eviction_callback(move |key: &PoolKey| {
            debug!(
                "LRU evicted dynamic server '{}' (tenant: {:?}) - clearing tools from inventory",
                key.url, key.tenant_id
            );
            inventory_clone.clear_server_tools(&key.url);
            // The latency stats leave behind the clear: a call ending meanwhile reads the tool gone
            // and drops its own.
            metrics_clone.forget_server_latencies(&key.url);
        });

        let connection_pool = Arc::new(connection_pool);

        let (refresh_tx, refresh_rx) = mpsc::channel(100);

        let orchestrator = Self {
            static_servers: Arc::new(DashMap::new()),
            configured_static_servers: config.servers.iter().map(|s| s.name.clone()).collect(),
            builtin_servers: Arc::new(RwLock::new(Vec::new())),
            tool_inventory,
            approval_manager,
            connection_pool,
            metrics,
            refresh_tx,
            active_executions: Arc::new(AtomicUsize::new(0)),
            shutdown_token: CancellationToken::new(),
            reconnection_locks: Arc::new(DashMap::new()),
            reconnection: ReconnectionManager::default(),
            reconnect_attempt_bound: config.reconnect_attempt_timeout(),
            config: config.clone(),
        };

        for server_config in &config.servers {
            if let Err(e) = orchestrator.connect_static_server(server_config).await {
                if server_config.required {
                    return Err(e);
                }
                error!(
                    "Failed to connect to optional server '{}': {}",
                    server_config.name, e
                );
            }
        }

        orchestrator.spawn_refresh_handler(refresh_rx);

        info!(
            "McpOrchestrator initialized with {} static servers",
            orchestrator.static_servers.len()
        );

        Ok(orchestrator)
    }

    #[cfg(test)]
    pub fn new_test() -> Self {
        Self::new_test_with_config(McpConfig::default())
    }

    #[cfg(test)]
    pub fn new_test_with_config(config: McpConfig) -> Self {
        use crate::approval::{audit::AuditLog, policy::PolicyEngine};

        let (refresh_tx, _) = mpsc::channel(10);
        let audit_log = Arc::new(AuditLog::new());
        let policy_engine = Arc::new(PolicyEngine::new(Arc::clone(&audit_log)));
        let approval_manager = Arc::new(ApprovalManager::new(policy_engine, audit_log));

        Self {
            static_servers: Arc::new(DashMap::new()),
            configured_static_servers: config.servers.iter().map(|s| s.name.clone()).collect(),
            builtin_servers: Arc::new(RwLock::new(Vec::new())),
            tool_inventory: Arc::new(ToolInventory::new()),
            approval_manager,
            connection_pool: Arc::new(McpConnectionPool::new()),
            metrics: Arc::new(McpMetrics::new()),
            refresh_tx,
            active_executions: Arc::new(AtomicUsize::new(0)),
            shutdown_token: CancellationToken::new(),
            reconnection_locks: Arc::new(DashMap::new()),
            reconnection: ReconnectionManager {
                max_retries: 1,
                base_delay: Duration::ZERO,
                max_delay: Duration::ZERO,
            },
            reconnect_attempt_bound: config.reconnect_attempt_timeout(),
            config,
        }
    }

    pub async fn connect_static_server(&self, config: &McpServerConfig) -> McpResult<()> {
        self.configured_static_servers.insert(config.name.clone());
        // Skip if already connected (handles duplicate registrations from workflow)
        if self.static_servers.contains_key(&config.name) {
            debug!(
                "Server '{}' already connected, skipping duplicate registration",
                config.name
            );
            return Ok(());
        }
        self.establish_static_server(config).await
    }

    async fn establish_static_server(&self, config: &McpServerConfig) -> McpResult<()> {
        self.static_connector()
            .establish_static_server(config)
            .await
    }

    async fn connect_server_impl(
        &self,
        config: &McpServerConfig,
        handler: SmgClientHandler,
    ) -> McpResult<McpClientWithHandler> {
        StaticConnector::connect_server_impl(self.config.proxy.as_ref(), config, handler).await
    }

    fn static_connector(&self) -> StaticConnector {
        StaticConnector {
            static_servers: Arc::clone(&self.static_servers),
            builtin_servers: Arc::clone(&self.builtin_servers),
            tool_inventory: Arc::clone(&self.tool_inventory),
            approval_manager: Arc::clone(&self.approval_manager),
            metrics: Arc::clone(&self.metrics),
            refresh_tx: self.refresh_tx.clone(),
            proxy: self.config.proxy.clone(),
            listing_bound: self.reconnect_attempt_bound,
        }
    }
}

struct StaticConnector {
    static_servers: Arc<DashMap<String, ServerEntry>>,
    builtin_servers: Arc<RwLock<Vec<(BuiltinToolType, String, String)>>>,
    tool_inventory: Arc<ToolInventory>,
    approval_manager: Arc<ApprovalManager>,
    metrics: Arc<McpMetrics>,
    refresh_tx: mpsc::Sender<RefreshRequest>,
    proxy: Option<McpProxyConfig>,
    listing_bound: Duration,
}

impl StaticConnector {
    /// Nothing of the server changes while listings are on their way; the write-back runs under the
    /// name's guard, and a recovery leaves the dropped entry in the map until the new one replaces
    /// it.
    async fn establish_static_server(&self, config: &McpServerConfig) -> McpResult<()> {
        info!("Connecting to static server '{}'", config.name);

        let handler = Arc::new(
            SmgClientHandler::new(&config.name, Arc::clone(&self.approval_manager))
                .with_refresh_channel(self.refresh_tx.clone()),
        );

        let client =
            Self::connect_server_impl(self.proxy.as_ref(), config, (*handler).clone()).await?;
        let client = Arc::new(client);

        let key = config.name.as_str();
        let bound = self.listing_bound;
        let (tools, list_error) =
            match tools_within(bound, client.as_ref(), key, key, ToolCategory::Static).await {
                Ok(tools) => (tools, None),
                Err(message) => (Vec::new(), Some(message)),
            };
        let prompts = Box::pin(prompts_of(client.as_ref(), key));
        let prompts = listed_within(bound, prompts, key, "prompts").await;
        let resources = Box::pin(resources_of(client.as_ref(), key));
        let resources = listed_within(bound, resources, key, "resources").await;

        // The write-back: nothing awaits between the guard and the entry.
        let slot = self.static_servers.entry(config.name.clone());
        swap_server_tools(&self.tool_inventory, config, tools);
        self.tool_inventory.clear_server_prompts(key);
        if let Some(prompts) = prompts {
            install_prompts(&self.tool_inventory, key, prompts);
        }
        self.tool_inventory.clear_server_resources(key);
        if let Some(resources) = resources {
            install_resources(&self.tool_inventory, key, resources);
        }
        self.apply_tool_configs(config);
        let entry = ServerEntry {
            client,
            handler,
            config: config.clone(),
            list_error,
        };
        match slot {
            Entry::Vacant(vacant) => {
                let inserted = vacant.insert(entry);
                self.metrics.record_connection_opened();
                drop(inserted);
            }
            Entry::Occupied(mut occupied) => {
                occupied.insert(entry);
            }
        }

        self.index_builtin_server(config);
        info!("Connected to static server '{}'", config.name);
        Ok(())
    }

    fn apply_tool_configs(&self, config: &McpServerConfig) {
        apply_tool_configs(&self.tool_inventory, config);
    }

    async fn connect_server_impl(
        proxy: Option<&McpProxyConfig>,
        config: &McpServerConfig,
        handler: SmgClientHandler,
    ) -> McpResult<McpClientWithHandler> {
        use rmcp::{
            transport::{
                streamable_http_client::StreamableHttpClientTransportConfig, ConfigureCommandExt,
                StreamableHttpClientTransport, TokioChildProcess,
            },
            ServiceExt,
        };

        match &config.transport {
            McpTransport::Stdio {
                command,
                args,
                envs,
            } => {
                let transport = TokioChildProcess::new(
                    tokio::process::Command::new(command).configure(|cmd| {
                        cmd.args(args)
                            .envs(envs.iter())
                            .stderr(std::process::Stdio::inherit());
                    }),
                )
                .map_err(|e| McpError::Transport(format!("create stdio transport: {e}")))?;

                Box::pin(handler.serve(transport)).await.map_err(|e| {
                    McpError::ConnectionFailed(format!("initialize stdio client: {e}"))
                })
            }

            McpTransport::Sse { .. } => Err(sse_unsupported(&config.name)),

            McpTransport::Streamable {
                url,
                token,
                headers: custom_headers,
            } => {
                let proxy_config = super::proxy::resolve_proxy_config(config, proxy);
                let http_client =
                    build_http_client(proxy_config, token.as_deref(), custom_headers)?;
                let cfg = StreamableHttpClientTransportConfig::with_uri(url.as_str());

                let transport = StreamableHttpClientTransport::with_client(http_client, cfg);

                Box::pin(handler.serve(transport))
                    .await
                    .map_err(|e| streamable_connect_failed("initialize streamable client", &e))
            }
        }
    }

    fn index_builtin_server(&self, config: &McpServerConfig) {
        let (Some(builtin_type), Some(tool_name)) =
            (config.builtin_type, &config.builtin_tool_name)
        else {
            return;
        };
        let mut index = self.builtin_servers.write();
        if !index.iter().any(|(held, ..)| *held == builtin_type) {
            index.push((builtin_type, config.name.clone(), tool_name.clone()));
        }
    }
}

impl McpOrchestrator {
    fn spawn_refresh_handler(&self, mut rx: mpsc::Receiver<RefreshRequest>) {
        let token = self.shutdown_token.clone();
        let tool_inventory = Arc::clone(&self.tool_inventory);
        let static_servers = Arc::clone(&self.static_servers);
        let bound = self.reconnect_attempt_bound;

        #[expect(
            clippy::disallowed_methods,
            reason = "background refresh handler runs for orchestrator lifetime; shutdown is coordinated via CancellationToken"
        )]
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    () = token.cancelled() => {
                        debug!("Refresh handler shutting down");
                        break;
                    }
                    Some(request) = rx.recv() => {
                        debug!("Processing refresh request for '{}'", request.server_key);

                        // Take the client and config out of the map's guard before the listings'
                        // round-trips, so a removal or insert on the same shard does not wait
                        // behind them.
                        let found = static_servers
                            .get(&request.server_key)
                            .map(|entry| (Arc::clone(&entry.client), entry.config.clone()));
                        if let Some((client, config)) = found {
                            // When the tool listing fails nothing changes; prompts and resources
                            // are cleared only when their own listing succeeded.
                            let key = request.server_key.as_str();
                            let Ok(tools) =
                                tools_within(bound, client.as_ref(), key, key, ToolCategory::Static)
                                    .await
                            else {
                                continue;
                            };
                            let prompts = Box::pin(prompts_of(client.as_ref(), key));
                            let prompts = listed_within(bound, prompts, key, "prompts").await;
                            let resources = Box::pin(resources_of(client.as_ref(), key));
                            let resources =
                                listed_within(bound, resources, key, "resources").await;
                            // Write back only if the entry still holds this connection; a recovery
                            // writes back under this guard too. The listing error is cleared last,
                            // so no error means the tools are there.
                            let mut server = match static_servers.get_mut(key) {
                                Some(entry) if Arc::ptr_eq(&entry.client, &client) => entry,
                                _ => continue,
                            };
                            swap_server_tools(&tool_inventory, &config, tools);
                            if let Some(prompts) = prompts {
                                tool_inventory.clear_server_prompts(key);
                                install_prompts(&tool_inventory, key, prompts);
                            }
                            if let Some(resources) = resources {
                                tool_inventory.clear_server_resources(key);
                                install_resources(&tool_inventory, key, resources);
                            }
                            apply_tool_configs(&tool_inventory, &config);
                            server.list_error = None;
                            drop(server);
                            info!(
                                "Refreshed '{}'; the inventory now holds {} tools",
                                key,
                                tool_inventory.counts().0
                            );
                        }
                    }

                    else => break,
                }
            }
        });
    }

    /// Finds the server and tool name configured for a built-in tool type, connected first.
    pub fn find_builtin_server(&self, builtin_type: BuiltinToolType) -> Option<(String, String)> {
        let extract_builtin = |server_config: &McpServerConfig| {
            if let (Some(cfg_type), Some(tool_name)) = (
                &server_config.builtin_type,
                &server_config.builtin_tool_name,
            ) {
                if *cfg_type == builtin_type {
                    return Some((server_config.name.clone(), tool_name.clone()));
                }
            }
            None
        };

        let connected = self
            .builtin_servers
            .read()
            .iter()
            .find(|(held, ..)| *held == builtin_type)
            .map(|(_, server, tool)| (server.clone(), tool.clone()));
        if connected.is_some() {
            return connected;
        }

        for server_config in &self.config.servers {
            if let Some(result) = extract_builtin(server_config) {
                return Some(result);
            }
        }

        None
    }

    /// Returns the set of server names that have `builtin_type` configured.
    pub fn builtin_server_names(&self) -> HashSet<String> {
        let mut names = HashSet::new();

        for entry in self.static_servers.iter() {
            if entry.config.builtin_type.is_some() {
                names.insert(entry.config.name.clone());
            }
        }

        for server_config in &self.config.servers {
            if server_config.builtin_type.is_some() {
                names.insert(server_config.name.clone());
            }
        }

        names
    }

    pub fn internal_server_names(&self) -> HashSet<String> {
        let mut names = HashSet::new();

        for entry in self.static_servers.iter() {
            if entry.config.internal {
                names.insert(entry.config.name.clone());
            }
        }

        for server_config in &self.config.servers {
            if server_config.internal {
                names.insert(server_config.name.clone());
            }
        }

        names
    }

    pub(crate) fn is_internal_server(&self, name: &str) -> bool {
        self.static_servers
            .get(name)
            .is_some_and(|entry| entry.config.internal)
            || self
                .config
                .servers
                .iter()
                .any(|server| server.internal && server.name == name)
    }

    pub(crate) fn is_builtin_server(&self, name: &str) -> bool {
        self.static_servers
            .get(name)
            .is_some_and(|entry| entry.config.builtin_type.is_some())
            || self
                .config
                .servers
                .iter()
                .any(|server| server.builtin_type.is_some() && server.name == name)
    }

    pub(crate) fn is_pooled(&self, key: &PoolKey) -> bool {
        self.connection_pool.contains(key)
    }

    pub(crate) fn pooled_tools(&self, key: &PoolKey) -> Option<Arc<[ToolEntry]>> {
        self.connection_pool.listed_tools(key)
    }

    /// Runs one tool on a server already chosen, reporting a call that needs approval as an error.
    pub async fn execute_tool_resolved(
        &self,
        input: ToolExecutionInput,
        server_key: &str,
        server_label: &str,
        request_ctx: &McpRequestContext<'_>,
    ) -> ToolExecutionOutput {
        self.execute_tool_resolved_result(input, server_key, server_label, request_ctx)
            .await
            .into_output()
    }

    /// Execute a single resolved tool while preserving pending approval state.
    pub async fn execute_tool_resolved_result(
        &self,
        input: ToolExecutionInput,
        server_key: &str,
        server_label: &str,
        request_ctx: &McpRequestContext<'_>,
    ) -> ToolExecutionResult {
        let entry = self.tool_inventory.get_entry(server_key, &input.tool_name);
        self.execute_resolved_entry_result(entry, input, server_key, server_label, request_ctx)
            .await
    }

    pub(crate) async fn execute_resolved_entry_result(
        &self,
        entry: Option<ToolEntry>,
        input: ToolExecutionInput,
        server_key: &str,
        server_label: &str,
        request_ctx: &McpRequestContext<'_>,
    ) -> ToolExecutionResult {
        let start = Instant::now();
        let arguments_str = input.arguments.to_string();

        let qualified = QualifiedToolName::new(server_key, &input.tool_name);
        let named = if request_ctx.pool_key.is_some() {
            printable_label(server_label)
        } else {
            server_label
        };

        match entry {
            Some(entry) => match self
                .execute_tool_entry_result(
                    &entry,
                    qualified,
                    &input.call_id,
                    input.arguments,
                    named,
                    request_ctx,
                )
                .await
            {
                ToolExecutionResult::Executed(mut output) => {
                    output.call_id = input.call_id;
                    output.tool_name = input.tool_name;
                    output.server_key = server_key.to_string();
                    output.server_label = server_label.to_string();
                    output.arguments_str = arguments_str;
                    ToolExecutionResult::Executed(output)
                }
                ToolExecutionResult::PendingApproval(mut pending) => {
                    pending.call_id = input.call_id;
                    pending.tool_name = input.tool_name;
                    pending.server_key = server_key.to_string();
                    pending.server_label = server_label.to_string();
                    pending.arguments_str = arguments_str;
                    ToolExecutionResult::PendingApproval(pending)
                }
            },
            None => {
                let server = match &request_ctx.pool_key {
                    Some(key) if key.url == server_key => named,
                    _ => server_key,
                };
                let err = format!(
                    "Tool '{}' not found on server '{}'",
                    input.tool_name, server
                );
                ToolExecutionResult::Executed(ToolExecutionOutput {
                    call_id: input.call_id,
                    tool_name: input.tool_name,
                    server_key: server_key.to_string(),
                    server_label: server_label.to_string(),
                    arguments_str,
                    output: serde_json::json!({ "error": &err }),
                    is_error: true,
                    error_message: Some(err),
                    error_kind: Some(McpError::TOOL_NOT_FOUND),
                    duration: start.elapsed(),
                })
            }
        }
    }

    async fn execute_tool_entry_result(
        &self,
        entry: &ToolEntry,
        qualified: QualifiedToolName,
        call_id: &str,
        arguments: Value,
        server_label: &str,
        request_ctx: &McpRequestContext<'_>,
    ) -> ToolExecutionResult {
        self.active_executions.fetch_add(1, Ordering::SeqCst);
        let _guard = scopeguard::guard(Arc::clone(&self.active_executions), |count| {
            count.fetch_sub(1, Ordering::SeqCst);
        });
        self.metrics.record_call_start(&qualified);
        let call_start_time = Instant::now();

        let result = match self
            .execute_tool_with_approval_raw_internal(
                entry,
                call_id,
                arguments,
                server_label,
                request_ctx,
            )
            .await
        {
            Ok(ApprovalExecutionResult::Success(raw_result)) => {
                ToolExecutionResult::Executed(ToolExecutionOutput {
                    call_id: String::new(),
                    tool_name: entry.tool_name().to_string(),
                    server_key: entry.server_key().to_string(),
                    server_label: entry.server_key().to_string(),
                    arguments_str: String::new(),
                    output: Self::call_result_to_json(&raw_result),
                    is_error: raw_result.is_error.unwrap_or(false),
                    error_message: None,
                    error_kind: None,
                    duration: call_start_time.elapsed(),
                })
            }
            Ok(ApprovalExecutionResult::PendingApproval(approval_request)) => {
                ToolExecutionResult::PendingApproval(PendingToolExecution {
                    call_id: String::new(),
                    tool_name: entry.tool_name().to_string(),
                    server_key: entry.server_key().to_string(),
                    server_label: entry.server_key().to_string(),
                    arguments_str: String::new(),
                    approval_request,
                    duration: call_start_time.elapsed(),
                })
            }
            Err(e) => {
                let err = format!("Tool call failed: {e}");
                ToolExecutionResult::Executed(ToolExecutionOutput {
                    call_id: String::new(),
                    tool_name: entry.tool_name().to_string(),
                    server_key: entry.server_key().to_string(),
                    server_label: entry.server_key().to_string(),
                    arguments_str: String::new(),
                    output: serde_json::json!({ "error": &err }),
                    is_error: true,
                    error_message: Some(err),
                    error_kind: Some(e.kind()),
                    duration: call_start_time.elapsed(),
                })
            }
        };

        let succeeded =
            !matches!(&result, ToolExecutionResult::Executed(output) if output.is_error);
        let duration_ms = call_start_time.elapsed().as_millis() as u64;
        self.metrics
            .record_call_end(&qualified, succeeded, duration_ms);
        // The lookup is read again with the entry locked: a tool that is held again keeps its
        // stats.
        if entry.category == ToolCategory::Dynamic
            && !self.tool_inventory.holds(&entry.qualified_name)
        {
            self.metrics.forget_tool_latency_unless(&qualified, || {
                self.tool_inventory.holds(&entry.qualified_name)
            });
        }
        result
    }

    async fn execute_tool_with_approval_raw_internal(
        &self,
        entry: &ToolEntry,
        call_id: &str,
        arguments: Value,
        server_label: &str,
        request_ctx: &McpRequestContext<'_>,
    ) -> McpResult<ApprovalExecutionResult> {
        let elicitation_id = Self::approval_elicitation_id(entry.tool_name(), call_id);
        let approval_params = ApprovalParams {
            request_id: &request_ctx.request_id,
            server_key: entry.server_key(),
            elicitation_id: &elicitation_id,
            tool_name: entry.tool_name(),
            hints: &entry.annotations,
            message: &format!("Allow execution of '{}'?", entry.tool_name()),
            tenant_ctx: &request_ctx.tenant_ctx,
        };

        let outcome = self
            .approval_manager
            .handle_approval(request_ctx.approval_mode, approval_params)
            .await?;

        match outcome {
            ApprovalOutcome::Decided(decision) => {
                if !decision.is_allowed() {
                    self.metrics.record_approval_denied();
                    return Err(McpError::ToolDenied(entry.tool_name().to_string()));
                }
                self.metrics.record_approval_granted();
                let result = self
                    .execute_tool_with_reconnect(
                        entry,
                        arguments,
                        server_label,
                        request_ctx.pool_key.as_ref(),
                    )
                    .await?;
                Ok(ApprovalExecutionResult::Success(result))
            }
            ApprovalOutcome::Pending {
                approval_request,
                rx,
                ..
            } => {
                self.metrics.record_approval_requested();

                if request_ctx.approval_mode == ApprovalMode::Interactive {
                    return Ok(ApprovalExecutionResult::PendingApproval(approval_request));
                }

                match rx.await {
                    Ok(ApprovalDecision::Approved) => {
                        self.metrics.record_approval_granted();
                        let result = self
                            .execute_tool_with_reconnect(
                                entry,
                                arguments,
                                server_label,
                                request_ctx.pool_key.as_ref(),
                            )
                            .await?;
                        Ok(ApprovalExecutionResult::Success(result))
                    }
                    Ok(ApprovalDecision::Denied { reason }) => {
                        self.metrics.record_approval_denied();
                        Err(McpError::ToolDenied(reason))
                    }
                    Err(_) => Err(McpError::ToolDenied("Channel closed".to_string())),
                }
            }
        }
    }
    async fn execute_tool_with_reconnect(
        &self,
        entry: &ToolEntry,
        arguments: Value,
        server_label: &str,
        pool_key: Option<&PoolKey>,
    ) -> McpResult<CallToolResult> {
        // A tool that targets another server by now (an alias retargeted since its session was
        // made) is called without the pool key.
        let pool_key = pool_key.filter(|key| key.url == Self::target_server_key(entry));

        // One deadline covers the first attempt, the recovery after a disconnect and the replay.
        let deadline = self
            .config
            .call_timeout()
            .map(|bound| Instant::now() + bound);

        let initial_client = self
            .static_servers
            .get(Self::target_server_key(entry))
            .map(|e| Arc::clone(&e.client));

        match self
            .execute_tool_impl(
                entry,
                arguments.clone(),
                Self::remaining(deadline),
                server_label,
                pool_key,
            )
            .await
        {
            Ok(result) => Ok(result),
            Err(McpError::ServerDisconnected(name)) => {
                // Decide replay eligibility before recovery: a tool with side effects gets an
                // unknown outcome whether or not the connection comes back.
                let replayable = Self::replayable(entry);
                let recovery = match pool_key {
                    Some(_) => Err(McpError::ServerDisconnected(name.clone())),
                    None => Self::bounded(
                        Self::remaining(deadline),
                        self.recover_after_disconnect(&name, initial_client),
                    )
                    .await
                    .unwrap_or_else(|_elapsed| {
                        Err(McpError::CallTimeout {
                            server: name.clone(),
                            tool: entry
                                .alias_target
                                .as_ref()
                                .map_or_else(|| entry.tool_name(), |alias| alias.target.tool_name())
                                .to_string(),
                            secs: self.config.pool.call_timeout,
                        })
                    }),
                };
                Self::after_recovery(replayable, recovery, &name, entry.tool_name())?;
                self.execute_tool_impl(
                    entry,
                    arguments,
                    Self::remaining(deadline),
                    server_label,
                    pool_key,
                )
                .await
            }
            Err(e) => Err(e),
        }
    }

    fn target_server_key(entry: &ToolEntry) -> &str {
        match &entry.alias_target {
            Some(alias) => alias.target.server_key(),
            None => entry.server_key(),
        }
    }

    /// A server that is neither static nor configured came through the dynamic pool; answer the
    /// disconnect so no reconnection lock is kept under a key a client named in its request.
    async fn recover_after_disconnect(
        &self,
        name: &str,
        initial_client: Option<Arc<McpClientWithHandler>>,
    ) -> McpResult<()> {
        if initial_client.is_none() && !self.config.servers.iter().any(|s| s.name == name) {
            return Err(McpError::ServerDisconnected(name.to_string()));
        }

        // The lease's drop releases the lock entry on every exit path, a cancelled request's
        // included.
        let lease = ReconnectionLockLease::take(&self.reconnection_locks, name).await;

        // Read the verdict and drop the map guard before awaiting anything.
        let already_reconnected =
            self.static_servers
                .get(name)
                .map(|current| match &initial_client {
                    Some(initial) => !Arc::ptr_eq(initial, &current.client),
                    None => true,
                });

        let recovery = match already_reconnected {
            Some(true) => {
                debug!("Server '{}' already reconnected by another task", name);
                Ok(())
            }
            _ if lease.a_cycle_ran_while_waiting() => {
                debug!("Server '{}' recovery already failed for this wave", name);
                Err(McpError::ServerDisconnected(name.to_string()))
            }
            _ if self.shutdown_token.is_cancelled() => {
                Err(McpError::ServerDisconnected(name.to_string()))
            }
            _ => {
                // The cycle takes the lease and runs on a task of its own: a
                // caller cut at its deadline drops this wait, not the cycle.
                return self
                    .spawn_recovery_cycle(name, lease)
                    .await
                    .unwrap_or_else(|join_error| {
                        error!(
                            "Server '{}' recovery cycle ended abnormally: {}",
                            name, join_error
                        );
                        Err(McpError::ServerDisconnected(name.to_string()))
                    });
            }
        };
        drop(lease);
        recovery
    }

    /// The cycle holds the lock to its own end and is counted before the lease releases, a
    /// cancelled one too; a panic skips the count, so the next caller starts a new cycle.
    fn spawn_recovery_cycle(
        &self,
        name: &str,
        lease: ReconnectionLockLease,
    ) -> tokio::task::JoinHandle<McpResult<()>> {
        let server_config = Self::recovery_config(
            self.static_servers
                .get(name)
                .map(|entry| entry.config.clone()),
            &self.config.servers,
            name,
        );
        let connector = self.static_connector();
        let reconnection = ReconnectionManager {
            max_retries: self.reconnection.max_retries,
            base_delay: self.reconnection.base_delay,
            max_delay: self.reconnection.max_delay,
        };
        let attempt_bound = self.reconnect_attempt_bound;
        let token = self.shutdown_token.clone();
        let name = name.to_string();

        #[expect(
            clippy::disallowed_methods,
            reason = "a recovery cycle outlives the call that started it; it ends by itself or at shutdown via CancellationToken"
        )]
        tokio::spawn(async move {
            let cycle = async {
                let server_config = server_config?;
                warn!(
                    "Server '{}' disconnected, initiating thread-safe recovery",
                    name
                );
                reconnection
                    .reconnect(&name, || async {
                        Self::bounded(
                            Some(attempt_bound),
                            connector.establish_static_server(&server_config),
                        )
                        .await
                        .unwrap_or_else(|_elapsed| {
                            Err(McpError::ConnectionFailed(format!(
                                "no connection to '{}' within {}s",
                                name,
                                attempt_bound.as_secs()
                            )))
                        })
                    })
                    .await
            };
            let recovery = tokio::select! {
                biased;
                () = token.cancelled() => Err(McpError::ServerDisconnected(name.clone())),
                recovery = cycle => recovery,
            };
            lease.cycle_finished();
            drop(lease);
            recovery
        })
    }

    fn recovery_config(
        connected: Option<McpServerConfig>,
        configured: &[McpServerConfig],
        name: &str,
    ) -> McpResult<McpServerConfig> {
        connected
            .or_else(|| configured.iter().find(|s| s.name == name).cloned())
            .ok_or_else(|| McpError::ServerNotFound(name.to_string()))
    }

    /// The listing's hints are read as they came, not through the entry's approval set, whose
    /// defaults for an absent hint belong to policy.
    fn replayable(entry: &ToolEntry) -> bool {
        let listed = |hint: fn(&rmcp::model::ToolAnnotations) -> Option<bool>| {
            entry.tool.annotations.as_ref().and_then(hint) == Some(true)
        };
        entry.annotations.idempotent
            || entry.annotations.read_only
            || listed(|hints| hints.idempotent_hint)
            || listed(|hints| hints.read_only_hint)
    }

    /// A deadline already passed yields a zero budget, which the bounded call reports as a timeout
    /// rather than running.
    fn remaining(deadline: Option<Instant>) -> Option<Duration> {
        deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()))
    }

    /// `Ok(())` means re-issue the call; a call that must not be replayed is an unknown outcome
    /// whether recovery succeeded or not.
    fn after_recovery(
        replayable: bool,
        recovery: McpResult<()>,
        server: &str,
        tool: &str,
    ) -> McpResult<()> {
        if !replayable {
            match recovery {
                Err(McpError::CallTimeout { .. }) => warn!(
                    "Server '{}' not reconnected within the deadline of a non-replayable call to '{}'; recovery continues",
                    server, tool
                ),
                Err(err) => warn!(
                    "Server '{}' recovery failed after a non-replayable call to '{}': {}",
                    server, tool, err
                ),
                Ok(()) => {}
            }
            return Err(McpError::OutcomeUnknown {
                server: server.to_string(),
                tool: tool.to_string(),
            });
        }
        recovery
    }

    /// Keyed by the model's call id so two calls to the same tool in one turn get two approvals
    /// instead of the second being rejected as a duplicate.
    fn approval_elicitation_id(tool_name: &str, call_id: &str) -> String {
        if call_id.is_empty() {
            format!("tool-{tool_name}")
        } else {
            format!("tool-{tool_name}-{call_id}")
        }
    }

    /// tokio clamps an unrepresentable deadline to "never", so `Duration::MAX` is safe; a plain
    /// function stores the call future once in the caller's state machine.
    fn bounded<F: Future>(bound: Option<Duration>, call: F) -> Timeout<F> {
        tokio::time::timeout(bound.unwrap_or(Duration::MAX), call)
    }

    fn map_call_result(
        server_key: &str,
        tool: &str,
        configured_secs: u64,
        result: Result<Result<CallToolResult, ServiceError>, Elapsed>,
    ) -> McpResult<CallToolResult> {
        match result {
            Ok(Ok(result)) => Ok(result),
            Ok(Err(ServiceError::TransportClosed | ServiceError::TransportSend(_))) => {
                Err(McpError::ServerDisconnected(server_key.to_string()))
            }
            Ok(Err(e)) => Err(McpError::ToolExecution(format!("MCP call failed: {e}"))),
            Err(_elapsed) => Err(McpError::CallTimeout {
                server: server_key.to_string(),
                tool: tool.to_string(),
                secs: configured_secs,
            }),
        }
    }

    async fn execute_tool_impl(
        &self,
        entry: &ToolEntry,
        mut arguments: Value,
        bound: Option<Duration>,
        server_label: &str,
        pool_key: Option<&PoolKey>,
    ) -> McpResult<CallToolResult> {
        let target_server = Self::target_server_key(entry);
        let (target_tool, mapping) = match &entry.alias_target {
            Some(alias) => (alias.target.tool_name(), alias.arg_mapping.as_ref()),
            None => (entry.tool_name(), entry.arg_mapping.as_ref()),
        };
        if let Some(mapping) = mapping {
            arguments = Self::apply_arg_mapping(arguments, mapping);
        }

        Self::coerce_arg_types(&mut arguments, &entry.tool.input_schema);

        let mut request = CallToolRequestParams::new(Cow::Owned(target_tool.to_string()));
        if let Value::Object(map) = arguments {
            request = request.with_arguments(map);
        }

        self.execute_on_server(target_server, request, bound, server_label, pool_key)
            .await
    }

    fn coerce_arg_types(args: &mut Value, schema: &serde_json::Map<String, Value>) {
        let Some(props) = schema.get("properties").and_then(|p| p.as_object()) else {
            return;
        };
        let Some(args_map) = args.as_object_mut() else {
            return;
        };

        for (key, val) in args_map.iter_mut() {
            let should_be_number = props
                .get(key)
                .and_then(|s| s.get("type"))
                .and_then(|t| t.as_str())
                .is_some_and(|t| matches!(t, "number" | "integer"));

            if should_be_number {
                if let Some(number) = val.as_str().and_then(Self::number_from_text) {
                    *val = Value::Number(number);
                }
            }
        }
    }

    fn number_from_text(text: &str) -> Option<serde_json::Number> {
        if let Ok(integer) = text.parse::<i64>() {
            return Some(integer.into());
        }
        if let Ok(integer) = text.parse::<u64>() {
            return Some(integer.into());
        }
        text.parse::<f64>()
            .ok()
            .and_then(serde_json::Number::from_f64)
    }

    fn apply_arg_mapping(mut args: Value, mapping: &ArgMapping) -> Value {
        if let Value::Object(ref mut map) = args {
            for (from, to) in &mapping.renames {
                if let Some(value) = map.remove(from) {
                    map.insert(to.clone(), value);
                }
            }

            for (key, default_value) in &mapping.defaults {
                map.entry(key.clone())
                    .or_insert_with(|| default_value.clone());
            }

            // Apply forced overrides last so config wins over model-produced values
            for (key, override_value) in &mapping.overrides {
                map.insert(key.clone(), override_value.clone());
            }
        }
        args
    }

    fn call_result_to_json(result: &CallToolResult) -> Value {
        serde_json::to_value(&result.content).unwrap_or_else(|e| {
            warn!(
                "Failed to serialize CallToolResult to JSON: {}. Falling back to empty object.",
                e
            );
            Value::Object(serde_json::Map::new())
        })
    }

    async fn execute_on_server(
        &self,
        server_key: &str,
        request: CallToolRequestParams,
        bound: Option<Duration>,
        server_label: &str,
        pool_key: Option<&PoolKey>,
    ) -> McpResult<CallToolResult> {
        // `bound` is what is left of the configured budget; the message reports the configured
        // value.
        let configured_secs = self.config.pool.call_timeout;
        let tool = request.name.to_string();

        // A call with a pool key uses only the connection pooled under that key; when the pool
        // holds none, the server reads as not found.
        if let Some(key) = pool_key {
            // The inventory holds one list per address for every key pooled under it, so a call on
            // an address pooled under more than one key is refused.
            if matches!(
                self.connection_pool.get_unique_by_url(server_key),
                UrlLookup::Ambiguous
            ) {
                warn!(
                    "Refusing tool execution on '{}': multiple pooled connections share this \
                     URL with different credentials/tenants; cannot select one safely",
                    server_label
                );
                return Err(McpError::ServerAccessDenied(format!(
                    "ambiguous MCP connection for '{server_label}': multiple credentials or \
                     tenants are pooled for this URL"
                )));
            }
            let Some(client) = self.connection_pool.get(key) else {
                return Err(McpError::ServerNotFound(server_label.to_string()));
            };
            let result = Self::bounded(bound, client.call_tool(request)).await;
            return Self::map_call_result(server_label, &tool, configured_secs, result);
        }

        // Clone the client out of the map so no shard guard is held across
        // the call: reconnection removes entries from the same map.
        let static_client = self
            .static_servers
            .get(server_key)
            .map(|entry| Arc::clone(&entry.client));
        if let Some(client) = static_client {
            let result = Self::bounded(bound, client.call_tool(request)).await;
            return Self::map_call_result(server_key, &tool, configured_secs, result);
        }

        Err(McpError::ServerNotFound(server_key.to_string()))
    }

    /// Register a tool alias (e.g., `web_search` → `brave:brave_web_search`).
    pub fn register_alias(
        &self,
        alias_name: &str,
        target_server: &str,
        target_tool: &str,
        arg_mapping: Option<ArgMapping>,
    ) -> McpResult<()> {
        register_alias(
            &self.tool_inventory,
            alias_name,
            target_server,
            target_tool,
            arg_mapping,
        )
    }

    /// Create a per-request context for tool execution.
    pub fn create_request_context<'a>(
        &'a self,
        request_id: impl Into<String>,
        tenant_ctx: TenantContext,
        approval_mode: ApprovalMode,
    ) -> McpRequestContext<'a> {
        self.create_request_context_with_headers(
            request_id,
            tenant_ctx,
            approval_mode,
            HashMap::new(),
        )
    }

    /// Create a per-request context for tool execution with forwarded headers.
    pub fn create_request_context_with_headers<'a>(
        &'a self,
        request_id: impl Into<String>,
        tenant_ctx: TenantContext,
        approval_mode: ApprovalMode,
        forwarded_headers: HashMap<String, String>,
    ) -> McpRequestContext<'a> {
        McpRequestContext::new(
            self,
            request_id.into(),
            tenant_ctx,
            approval_mode,
            forwarded_headers,
        )
    }

    /// Set request context on all static server handlers.
    pub fn set_handler_contexts(&self, ctx: &HandlerRequestContext) {
        for entry in self.static_servers.iter() {
            entry.handler.set_request_context(ctx.clone());
        }
    }

    /// Clear request context from all static server handlers.
    pub fn clear_handler_contexts(&self) {
        for entry in self.static_servers.iter() {
            entry.handler.clear_request_context();
        }
    }

    /// Returns the key a server is known by: its URL, or its command and arguments for stdio.
    pub fn server_key(config: &McpServerConfig) -> String {
        match &config.transport {
            McpTransport::Streamable { url, .. } | McpTransport::Sse { url, .. } => url.clone(),
            McpTransport::Stdio { command, args, .. } => {
                format!("{}:{}", command, args.join(" "))
            }
        }
    }

    /// Connect to a dynamic server and add it to the connection pool.
    pub async fn connect_dynamic_server(
        &self,
        config: McpServerConfig,
    ) -> McpResult<ConnectedServer> {
        self.connect_dynamic_server_with_tenant(config, None).await
    }

    pub async fn connect_dynamic_server_with_tenant(
        &self,
        config: McpServerConfig,
        tenant_id: Option<String>,
    ) -> McpResult<ConnectedServer> {
        use rmcp::{
            transport::{
                streamable_http_client::StreamableHttpClientTransportConfig,
                StreamableHttpClientTransport,
            },
            ServiceExt,
        };

        let pool_key = PoolKey::from_config(&config, tenant_id);
        let server_key = pool_key.url.clone();

        // A pooled connection whose listing failed or has not returned yet lists again for this
        // caller, so a transient refusal does not stand until eviction.
        let mut pooled = self.connection_pool.get(&pool_key);
        if let Some(closed) = pooled.take_if(|client| client.is_transport_closed()) {
            self.connection_pool.remove(&pool_key, &closed);
        }
        if pooled.is_some() && self.connection_pool.is_listed(&pool_key) {
            return Ok(ConnectedServer {
                server_key,
                list_error: None,
                pool_key,
            });
        }

        let inventory_clone = Arc::clone(&self.tool_inventory);
        let global_proxy = self.config.proxy.clone();

        let client = match pooled {
            Some(client) => client,
            None => {
                self.connection_pool
                    .get_or_create(pool_key.clone(), config.clone(), |cfg, _proxy| async move {
                        match &cfg.transport {
                            McpTransport::Streamable {
                                url,
                                token,
                                headers: custom_headers,
                            } => {
                                let proxy_config =
                                    super::proxy::resolve_proxy_config(&cfg, global_proxy.as_ref());
                                let http_client = build_http_client(
                                    proxy_config,
                                    token.as_deref(),
                                    custom_headers,
                                )?;
                                let cfg_http =
                                    StreamableHttpClientTransportConfig::with_uri(url.as_str());

                                let transport = StreamableHttpClientTransport::with_client(
                                    http_client,
                                    cfg_http,
                                );

                                Box::pin(().serve(transport))
                                    .await
                                    .map_err(|e| streamable_connect_failed("streamable", &e))
                            }
                            McpTransport::Sse { .. } => {
                                Err(sse_unsupported(printable_label(&cfg.name)))
                            }
                            McpTransport::Stdio { .. } => Err(McpError::Transport(
                                "Stdio not supported for dynamic connections".to_string(),
                            )),
                        }
                    })
                    .await?
            }
        };

        let (entries, list_error) = match tools_within(
            self.reconnect_attempt_bound,
            client.as_ref(),
            &server_key,
            &config.name,
            ToolCategory::Dynamic,
        )
        .await
        {
            Ok(entries) => (entries, None),
            Err(message) => (Vec::new(), Some(message)),
        };
        let mut names = HashSet::with_capacity(entries.len());
        let mut own: Vec<ToolEntry> = entries
            .iter()
            .rev()
            .filter(|entry| names.insert(entry.tool_name()))
            .cloned()
            .collect();
        own.reverse();
        let still_pooled = self.connection_pool.set_listing(
            &pool_key,
            &client,
            match &list_error {
                Some(message) => Listing::Failed(message.clone()),
                None => Listing::Listed,
            },
            own.into(),
            || {
                for entry in entries {
                    inventory_clone.insert_entry(entry);
                }
            },
        );
        if !still_pooled {
            debug!(
                "Dynamic server '{}' (tenant: {:?}) left the pool during its listing - its \
                 tools stay out of the inventory",
                printable_label(&config.name),
                pool_key.tenant_id
            );
        }

        Ok(ConnectedServer {
            server_key,
            list_error,
            pool_key,
        })
    }

    /// Lists every tool in the inventory; the tenant does not filter them.
    pub fn list_tools(&self, _tenant_ctx: Option<&TenantContext>) -> Vec<ToolEntry> {
        self.tool_inventory
            .list_tools()
            .into_iter()
            .filter_map(|(tool_name, server_key, _)| {
                self.tool_inventory.get_entry(&server_key, &tool_name)
            })
            .collect()
    }

    /// Lists the tools of the given servers, in the order given, each server's tools in the order
    /// the server listed them.
    pub fn list_tools_for_servers(&self, server_keys: &[String]) -> Vec<ToolEntry> {
        let mut ranked = self.tool_inventory.entries_of_servers(server_keys);
        ranked.sort_by(|(rank_a, a), (rank_b, b)| {
            (rank_a, a.position.is_none(), a.position, a.tool_name()).cmp(&(
                rank_b,
                b.position.is_none(),
                b.position,
                b.tool_name(),
            ))
        });
        ranked.into_iter().map(|(_, entry)| entry).collect()
    }

    /// Get a tool by qualified name.
    pub fn get_tool(&self, server_key: &str, tool_name: &str) -> Option<ToolEntry> {
        self.tool_inventory.get_entry(server_key, tool_name)
    }

    /// Check if a tool exists.
    pub fn has_tool(&self, server_key: &str, tool_name: &str) -> bool {
        self.tool_inventory
            .has_tool_qualified(server_key, tool_name)
    }

    pub fn list_servers(&self) -> Vec<String> {
        let mut servers: Vec<_> = self
            .static_servers
            .iter()
            .map(|e| e.key().clone())
            .collect();
        servers.extend(self.connection_pool.list_keys().into_iter().map(|k| k.url));
        servers.sort();
        servers.dedup();
        servers
    }

    pub fn tool_inventory(&self) -> Arc<ToolInventory> {
        Arc::clone(&self.tool_inventory)
    }

    /// Why a static server's last tool listing failed, or `None` when it succeeded or the server is
    /// not static.
    pub fn list_error_for_server(&self, server_key: &str) -> Option<String> {
        self.static_servers
            .get(server_key)
            .and_then(|entry| entry.list_error.clone())
    }

    /// A server stays held until shutdown, a dropped transport included; a server whose first
    /// connect failed, or whose registration is still retrying, is not held.
    pub fn has_static_server(&self, server_key: &str) -> bool {
        self.static_servers.contains_key(server_key)
    }

    /// Records configured static server labels before their registration attempts connect.
    pub fn note_configured_static_servers(&self, names: impl IntoIterator<Item = String>) {
        for name in names {
            self.configured_static_servers.insert(name);
        }
    }

    /// True for any static server label configured on this orchestrator, connected or not.
    pub fn has_configured_static_server(&self, server_key: &str) -> bool {
        self.configured_static_servers.contains(server_key)
            || self.static_servers.contains_key(server_key)
    }

    pub fn approval_manager(&self) -> Arc<ApprovalManager> {
        Arc::clone(&self.approval_manager)
    }

    pub fn metrics(&self) -> Arc<McpMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Resolve a pending approval request.
    pub async fn resolve_approval(
        &self,
        request_id: &str,
        server_key: &str,
        elicitation_id: &str,
        approved: bool,
        reason: Option<String>,
        tenant_ctx: &TenantContext,
    ) -> McpResult<()> {
        self.approval_manager
            .resolve(
                request_id,
                server_key,
                elicitation_id,
                approved,
                reason,
                tenant_ctx,
            )
            .await
    }

    pub fn pending_approval_count(&self) -> usize {
        self.approval_manager.pending_count()
    }

    /// Interactive approval when the API supports MCP approval requests, policy-only otherwise.
    pub fn determine_approval_mode(supports_mcp_approval: bool) -> ApprovalMode {
        if supports_mcp_approval {
            ApprovalMode::Interactive
        } else {
            ApprovalMode::PolicyOnly
        }
    }

    /// Waits up to 30 seconds for running calls, then cancels approvals and drops all servers.
    pub async fn shutdown(&self) {
        tracing::info!("Starting graceful shutdown of McpOrchestrator");

        self.shutdown_token.cancel();

        // A recovery cycle outlives its call, so no execution counts it; an empty lock map means no
        // cycle is left to put an entry back behind the clears.
        let start = Instant::now();
        let timeout = Duration::from_secs(30);
        while self.active_executions.load(Ordering::SeqCst) > 0
            || !self.reconnection_locks.is_empty()
        {
            if start.elapsed() >= timeout {
                tracing::warn!(
                    "Shutdown timeout reached; {} executions still active",
                    self.active_executions.load(Ordering::SeqCst)
                );
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        self.approval_manager.cancel_all_pending();

        self.static_servers.retain(|_, _| {
            self.metrics.record_connection_closed();
            false
        });
        self.builtin_servers.write().clear();
        self.connection_pool.clear();

        self.tool_inventory.clear_all();

        tracing::info!("McpOrchestrator shutdown complete");
    }
}

/// Per-request context for MCP operations.
pub struct McpRequestContext<'a> {
    orchestrator: &'a McpOrchestrator,
    pub request_id: String,
    pub tenant_ctx: TenantContext,
    pub approval_mode: ApprovalMode,
    pub forwarded_headers: HashMap<String, String>,
    pub pool_key: Option<PoolKey>,
    dynamic_tools: RwLock<HashMap<QualifiedToolName, ToolEntry>>,
    dynamic_clients: RwLock<HashMap<String, Arc<McpClientWithHandler>>>,
}

impl<'a> McpRequestContext<'a> {
    fn new(
        orchestrator: &'a McpOrchestrator,
        request_id: String,
        tenant_ctx: TenantContext,
        approval_mode: ApprovalMode,
        forwarded_headers: HashMap<String, String>,
    ) -> Self {
        Self {
            orchestrator,
            request_id,
            tenant_ctx,
            approval_mode,
            forwarded_headers,
            pool_key: None,
            dynamic_tools: RwLock::new(HashMap::new()),
            dynamic_clients: RwLock::new(HashMap::new()),
        }
    }

    /// Get the handler request context for setting on handlers.
    pub fn handler_context(&self) -> HandlerRequestContext {
        HandlerRequestContext::new(
            &self.request_id,
            self.approval_mode,
            self.tenant_ctx.clone(),
            self.forwarded_headers.clone(),
        )
    }

    pub async fn add_dynamic_server(&self, config: &McpServerConfig) -> McpResult<()> {
        let handler = SmgClientHandler::new(
            &config.name,
            Arc::clone(&self.orchestrator.approval_manager),
        );

        let client = self
            .orchestrator
            .connect_server_impl(config, handler)
            .await?;

        let entries = match tools_within(
            self.orchestrator.reconnect_attempt_bound,
            &client,
            &config.name,
            &config.name,
            ToolCategory::Dynamic,
        )
        .await
        {
            Ok(entries) => entries,
            Err(e) => {
                if let Err(close_err) = client.cancel().await {
                    warn!("Error closing dynamic client: {}", close_err);
                }
                return Err(McpError::ConnectionFailed(format!(
                    "list tools from '{}': {e}",
                    config.name
                )));
            }
        };
        let mut tools = self.dynamic_tools.write();
        tools.retain(|name, _| name.server_key() != config.name);
        for entry in entries {
            tools.insert(entry.qualified_name.clone(), entry);
        }
        self.dynamic_clients
            .write()
            .insert(config.name.clone(), Arc::new(client));
        Ok(())
    }

    /// Lists every tool in the inventory plus the tools of the servers this request added.
    pub fn list_tools(&self) -> Vec<ToolEntry> {
        let mut tools = self.orchestrator.list_tools(Some(&self.tenant_ctx));

        tools.extend(self.dynamic_tools.read().values().cloned());

        tools
    }

    pub fn dynamic_server_keys(&self) -> Vec<String> {
        self.dynamic_clients.read().keys().cloned().collect()
    }
}

impl<'a> Drop for McpRequestContext<'a> {
    fn drop(&mut self) {
        let clients = self.dynamic_clients.get_mut();
        if clients.is_empty() {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        for (_, client) in clients.drain() {
            if let Some(client) = Arc::into_inner(client) {
                handle.spawn(async move {
                    if let Err(e) = client.cancel().await {
                        warn!("Error closing dynamic client: {}", e);
                    }
                });
            }
        }
    }
}
struct ReconnectionLock {
    lock: Arc<tokio::sync::Mutex<()>>,
    cycles: AtomicU64,
}

struct ReconnectionLockLease {
    locks: Arc<DashMap<String, Arc<ReconnectionLock>>>,
    name: String,
    state: Option<Arc<ReconnectionLock>>,
    cycles_at_request: u64,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl ReconnectionLockLease {
    /// The lease exists before the wait, so a waiter dropped before it acquires still runs the
    /// release; the cycle count is read before the wait.
    async fn take(locks: &Arc<DashMap<String, Arc<ReconnectionLock>>>, name: &str) -> Self {
        let state = Arc::clone(
            locks
                .entry(name.to_string())
                .or_insert_with(|| {
                    Arc::new(ReconnectionLock {
                        lock: Arc::new(tokio::sync::Mutex::new(())),
                        cycles: AtomicU64::new(0),
                    })
                })
                .value(),
        );
        let cycles_at_request = state.cycles.load(Ordering::Acquire);
        let lock = Arc::clone(&state.lock);
        let mut lease = Self {
            locks: Arc::clone(locks),
            name: name.to_string(),
            state: Some(state),
            cycles_at_request,
            guard: None,
        };
        lease.guard = Some(lock.lock_owned().await);
        lease
    }

    fn a_cycle_ran_while_waiting(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.cycles.load(Ordering::Acquire) != self.cycles_at_request)
    }

    fn cycle_finished(&self) {
        if let Some(state) = &self.state {
            state.cycles.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Drop for ReconnectionLockLease {
    fn drop(&mut self) {
        // The guard and this lease's own clone go first; what is left is the
        // map's entry and the clones of leases still waiting.
        drop(self.guard.take());
        drop(self.state.take());
        self.locks
            .remove_if(self.name.as_str(), |_, held| Arc::strong_count(held) == 1);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/core/orchestrator/integration_tests.rs"]
mod integration_tests;

#[cfg(test)]
#[path = "../../tests/unit/core/orchestrator/tests.rs"]
mod tests;
