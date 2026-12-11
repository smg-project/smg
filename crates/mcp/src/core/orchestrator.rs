//! MCP Orchestrator - Main entry point for all MCP operations.
//!
//! `McpOrchestrator` coordinates between:
//! - Server connections (static from config, dynamic from requests)
//! - Tool inventory with qualified names and aliasing
//! - Approval manager (interactive + policy-only modes)
//! - Response transformation (MCP → OpenAI formats)
//! - Metrics and monitoring
//!
//! ## Usage
//!
//! ```ignore
//! // Initialize orchestrator
//! let orchestrator = McpOrchestrator::new(config).await?;
//!
//! // Create per-request context
//! let request_ctx = orchestrator.create_request_context(tenant_ctx);
//!
//! // Call a tool
//! let result = orchestrator.call_tool(
//!     "brave",           // server_key
//!     "web_search",      // tool_name
//!     json!({"query": "rust programming"}),
//!     "brave",           // server_label (user-facing)
//!     &request_ctx,
//! ).await?;
//! ```

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    future::Future,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use dashmap::DashMap;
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

/// The most pages one listing of a server walks.
const MAX_LISTING_PAGES: usize = 1_000;

/// The most bytes the items of one listing hold together, serialized: the
/// bound one message of a server holds.
const MAX_LISTING_BYTES: usize = {
    use rmcp::transport::async_rw::DEFAULT_MAX_LINE_LENGTH;
    DEFAULT_MAX_LINE_LENGTH
};

/// The items of one listing, page by page: `page` asks for the page at a
/// cursor and answers its items and the next cursor. The listing fails past
/// [`MAX_LISTING_PAGES`] pages or, once it names a second page, past
/// [`MAX_LISTING_BYTES`] bytes of items, its first page included; a listing
/// of one page is taken as the server sent it.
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
        let (listed, next) = page(cursor).await.map_err(|error| error.to_string())?;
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

/// The bytes `item` serializes to, counted without a buffer; an item that
/// cannot be serialized counts past any bound.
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

/// The page at `cursor` of a listing request.
fn page_at(cursor: Option<String>) -> rmcp::model::PaginatedRequestParams {
    rmcp::model::PaginatedRequestParams::default().with_cursor(cursor)
}

/// [`tools_of`] for a configured server, under `bound`: a listing that has
/// not ended by then fails like any other. The listing is boxed, as every
/// bounded listing is: a connect awaits it inline and the start of a gateway
/// awaits each connect, so a listing held inline would grow both.
async fn tools_within<S: rmcp::service::Service<RoleClient>>(
    bound: Duration,
    client: &RunningService<RoleClient, S>,
    server_key: &str,
) -> Result<Vec<ToolEntry>, String> {
    let listing = Box::pin(tools_of(client, server_key, ToolCategory::Static));
    match tokio::time::timeout(bound, listing).await {
        Ok(listed) => listed,
        Err(_) => {
            warn!("Listing tools from '{}' did not end in time", server_key);
            Err("the tool listing did not end in time".to_string())
        }
    }
}

/// The `kind` listing of a server under `bound`: `None`, after a warning,
/// when it has not ended by then, as when it failed. A caller hands the
/// listing boxed, as [`tools_within`] boxes its own.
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

/// A server's tools as inventory entries under `category`: the listing and
/// the entries; the failure's message, after one warning, when the server
/// cannot be listed (the caller keeps it as the server's listing error: a
/// static server's entry, a pooled connection and the request's binding).
async fn tools_of<S: rmcp::service::Service<RoleClient>>(
    client: &RunningService<RoleClient, S>,
    server_key: &str,
    category: ToolCategory,
) -> Result<Vec<ToolEntry>, String> {
    let listing = walk_pages(|cursor| async move {
        let page = client.peer().list_tools(Some(page_at(cursor))).await?;
        Ok::<_, ServiceError>((page.tools, page.next_cursor))
    });
    match listing.await {
        Ok(tools) => {
            info!("Discovered {} tools from '{}'", tools.len(), server_key);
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
            warn!("Failed to list tools from '{}': {}", server_key, e);
            Err(e)
        }
    }
}

/// A server's prompts by name: `None`, after a debug line, when the listing
/// failed (a server without prompts answers so).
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

/// A server's resources by uri: `None`, after a debug line, when the listing
/// failed (a server without resources answers so).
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

/// The argument mapping a tool config sets.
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

/// Puts a server's tool listing into the inventory in place: the listing
/// goes in (a tool of the same name is overwritten), then what the server no
/// longer lists goes out with the aliases that target it. A reader finds
/// every tool both listings hold at every moment; an empty listing leaves
/// the server without tools. A tool goes in with the argument mapping
/// `config` sets on the tool itself, so a call never finds it without; a
/// tool with an alias carries its mapping on the alias.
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

/// Puts a server's prompts into the inventory.
fn install_prompts(inventory: &ToolInventory, server_key: &str, prompts: Vec<(String, Prompt)>) {
    for (name, prompt) in prompts {
        inventory.insert_prompt(name, server_key.to_string(), prompt);
    }
}

/// Puts a server's resources into the inventory.
fn install_resources(
    inventory: &ToolInventory,
    server_key: &str,
    resources: Vec<(String, Resource)>,
) {
    for (uri, resource) in resources {
        inventory.insert_resource(uri, server_key.to_string(), resource);
    }
}

/// Registers `alias_name` for `target_server:target_tool` in the inventory,
/// with its argument mapping; the target must be in the inventory.
fn register_alias(
    inventory: &ToolInventory,
    alias_name: &str,
    target_server: &str,
    target_tool: &str,
    arg_mapping: Option<ArgMapping>,
) -> McpResult<()> {
    // Verify target exists
    let target_entry = inventory
        .get_entry(target_server, target_tool)
        .ok_or_else(|| McpError::ToolNotFound(format!("{target_server}:{target_tool}")))?;

    // Create alias entry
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

    // Also register in the aliases index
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

/// Applies a server config's aliases, each with its argument mapping, to the
/// server's entries in the inventory. A tool without an alias took its
/// mapping when its listing went in (`swap_server_tools`).
fn apply_tool_configs(inventory: &ToolInventory, config: &McpServerConfig) {
    let Some(tools) = &config.tools else {
        return;
    };
    for (tool_name, tool_config) in tools {
        // Check if the tool exists
        if !inventory.has_tool_qualified(&config.name, tool_name) {
            warn!(
                "Tool config for '{}:{}' but tool not found on server",
                config.name, tool_name
            );
            continue;
        }
        // If there's an alias, register it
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

/// Build request headers from token and custom headers.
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

/// Installs `ring` as the process-level TLS crypto provider unless one is
/// installed already. The HTTP client takes the process provider (reqwest's
/// `rustls-no-provider` feature) and panics at build time when there is
/// none, so the factory installs it before building a client; a provider
/// the embedding process installed earlier stays.
fn install_crypto_provider() {
    if CryptoProvider::get_default().is_none() {
        // An error here means another thread installed one in between,
        // which is the outcome wanted.
        let _ = ring::default_provider().install_default();
    }
}

/// A client builder with the process-level TLS crypto provider installed and
/// the crate's request headers: every HTTP client of this crate comes from
/// here.
#[expect(
    clippy::disallowed_methods,
    reason = "the crate's one direct client construction; the process TLS crypto provider is installed first"
)]
pub(crate) fn http_client_builder() -> reqwest::ClientBuilder {
    install_crypto_provider();
    reqwest::Client::builder().default_headers(default_request_headers())
}

/// The headers every client of this crate sends with every request: the
/// client names `identity` as the one content coding it accepts. It is built
/// without decoders, so a coded body would fail to parse as a protocol
/// message; a server that honours the header never sends one (RFC 9110,
/// section 12.5.3).
fn default_request_headers() -> reqwest::header::HeaderMap {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::ACCEPT_ENCODING,
        reqwest::header::HeaderValue::from_static("identity"),
    );
    headers
}

/// What the connect of a server entry fails with where its server answers a
/// redirect outside the origin of the entry. It names no address: where a
/// redirect points is the server's word.
const REDIRECT_LEAVES_ORIGIN: &str =
    "a redirect outside the origin of the server entry is not followed";

/// The redirects a server entry's client follows: only those inside the
/// origin of the address before them (its scheme, host and port), up to the
/// hop limit of the library's default policy. A redirect to any other address
/// is an error that reads [`REDIRECT_LEAVES_ORIGIN`], so no header of the
/// entry reaches it.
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

/// The failure of a streamable connect. A redirect the entry's client refused
/// ([`same_origin_redirects`]) reads as the reason the policy gave: the error
/// of the HTTP library names only the address the redirect came from.
fn streamable_connect_failed(context: &str, error: &ClientInitializeError) -> McpError {
    let refused = if let ClientInitializeError::TransportError { error, .. } = error {
        match error
            .error
            .downcast_ref::<StreamableHttpError<reqwest::Error>>()
        {
            Some(StreamableHttpError::Client(error)) if error.is_redirect() => {
                std::error::Error::source(error)
            }
            _ => None,
        }
    } else {
        None
    };
    match refused {
        Some(reason) => McpError::ConnectionFailed(format!("{context}: {reason}")),
        None => McpError::ConnectionFailed(format!("{context}: {error}")),
    }
}

/// Build the HTTP client of a server entry, with its proxy and headers. It
/// follows a redirect only inside the origin of the address before it
/// ([`same_origin_redirects`]); a redirect to another address is an error.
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

/// rmcp 1.7 dropped the standalone SSE client transport (HTTP+SSE was
/// superseded by Streamable HTTP in the MCP spec). Servers still configured
/// with `protocol: sse` get a clear error pointing at the replacement.
fn sse_unsupported(server_name: &str) -> McpError {
    McpError::Transport(format!(
        "server '{server_name}': the SSE client transport was removed in rmcp 1.7; \
         use 'protocol: streamable' instead"
    ))
}

/// Responses checks a label at intake; a Messages server `name` is free text:
/// empty, an address or a line break that would split a log line is `unnamed`.
pub(super) fn printable_label(label: &str) -> &str {
    if label.is_empty() || label.contains("://") || label.contains(char::is_control) {
        "unnamed"
    } else {
        label
    }
}

/// Type alias for MCP client with handler.
type McpClientWithHandler = RunningService<RoleClient, SmgClientHandler>;

/// Server entry with client, handler, and config.
#[derive(Clone)]
struct ServerEntry {
    client: Arc<McpClientWithHandler>,
    handler: Arc<SmgClientHandler>,
    config: McpServerConfig,
    /// Why the server's tool listing failed; `None` once a listing succeeded
    /// (the first load, a refresh).
    list_error: Option<String>,
}

/// A dynamic server as its connect leaves it: its URL (`server_key`, the
/// name its tools are listed under), the key its connection is pooled under
/// (`pool_key`), and why its tools could not be listed (`None` when they
/// were). The caller keeps the outcome with its binding; the pool keeps it
/// with the connection for a later hit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConnectedServer {
    pub server_key: String,
    pub list_error: Option<String>,
    /// The key the connection is pooled under. A binding of this server
    /// carries it, and a tool call takes its connection by it.
    pub pool_key: PoolKey,
}

/// Internal result type for approval-checked execution.
enum ApprovalExecutionResult {
    /// Tool executed successfully, contains raw result.
    Success(CallToolResult),
    /// Pending approval from user (interactive mode only).
    PendingApproval(McpApprovalRequest),
}

// ============================================================================
// Batch Tool Execution Types
// ============================================================================

/// Input for batch tool execution.
///
/// This is a simplified input format that allows routers to batch
/// multiple tool calls without worrying about the underlying execution details.
#[derive(Debug, Clone)]
pub struct ToolExecutionInput {
    /// Unique identifier for this tool call (from LLM response).
    pub call_id: String,
    /// Name of the tool to execute.
    pub tool_name: String,
    /// Tool arguments as JSON.
    pub arguments: Value,
}

/// Output from batch tool execution.
///
/// `#[non_exhaustive]` so additive fields don't break consumers; only
/// `smg-mcp` constructs this in production. External tests use
/// [`ToolExecutionOutput::new_for_test`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ToolExecutionOutput {
    /// The call_id from the input (for matching).
    pub call_id: String,
    /// Name of the tool that was executed.
    ///
    /// This is the display name used for response transformation/output.
    pub tool_name: String,
    /// Server key where the tool was executed (internal identifier, may be URL).
    pub server_key: String,
    /// User-facing server label for API responses.
    pub server_label: String,
    /// Original arguments JSON string (for conversation history).
    pub arguments_str: String,
    /// Raw tool output as Value (for conversation history and transformation).
    pub output: Value,
    /// Whether the execution resulted in an error.
    pub is_error: bool,
    /// Error message if `is_error` is true.
    pub error_message: Option<String>,
    /// Execution duration.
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

/// Pending approval from resolved tool execution.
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
    /// Convert the result to the legacy flattened output shape.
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
                duration: pending.duration,
            },
        }
    }
}

/// Main orchestrator for MCP operations.
///
/// Thread-safe and designed for sharing across async tasks.
pub struct McpOrchestrator {
    /// Static servers (from config, never evicted). Shared with the refresh
    /// handler, which must see a server's current client after a recovery
    /// re-inserts it.
    static_servers: Arc<DashMap<String, ServerEntry>>,
    /// The connected server that answers each builtin tool type, with the tool it names: what
    /// a walk of `static_servers` would find, kept by type so a lookup takes no walk (a walk
    /// allocates once per shard). Written where an entry goes into `static_servers`, emptied
    /// where that map is; the first server registered for a type keeps it.
    builtin_servers: Arc<RwLock<Vec<(BuiltinToolType, String, String)>>>,
    /// Tool inventory with qualified names.
    tool_inventory: Arc<ToolInventory>,
    /// Approval manager for interactive and policy-only modes.
    approval_manager: Arc<ApprovalManager>,
    /// Connection pool for dynamic servers.
    connection_pool: Arc<McpConnectionPool>,
    /// Metrics and monitoring.
    metrics: Arc<McpMetrics>,
    /// Channel for refresh requests from handlers.
    refresh_tx: mpsc::Sender<RefreshRequest>,
    active_executions: Arc<AtomicUsize>,
    shutdown_token: CancellationToken,
    reconnection_locks: Arc<DashMap<String, Arc<ReconnectionLock>>>,
    /// The retry schedule of one recovery cycle.
    reconnection: ReconnectionManager,
    /// The bound of one attempt of a recovery cycle: the configuration's
    /// `McpConfig::reconnect_attempt_timeout`, which only a test lowers.
    reconnect_attempt_bound: Duration,
    /// Original config for reference.
    config: McpConfig,
    /// Whether this orchestrator connects to no server
    /// ([`Self::refuse_servers`]).
    servers_refused: AtomicBool,
}

impl McpOrchestrator {
    /// Create a new orchestrator with the given configuration.
    ///
    /// Policy is built from `config.policy`. Default policy allows all tools.
    pub async fn new(config: McpConfig) -> McpResult<Self> {
        // Validate configuration (server pairs, no duplicate builtin_types)
        config
            .validate()
            .map_err(|e| McpError::Config(e.to_string()))?;

        let tool_inventory = Arc::new(ToolInventory::new());
        let metrics = Arc::new(McpMetrics::new());

        // Build approval manager from config
        let audit_log = Arc::new(AuditLog::new());
        let policy_engine = Arc::new(PolicyEngine::from_yaml_config(
            &config.policy,
            Arc::clone(&audit_log),
        ));
        let approval_manager = Arc::new(ApprovalManager::new(policy_engine, audit_log));

        // Create connection pool with eviction callback
        let mut connection_pool =
            McpConnectionPool::with_full_config(config.pool.max_connections, config.proxy.clone());

        let inventory_clone = Arc::clone(&tool_inventory);
        let metrics_clone = Arc::clone(&metrics);
        connection_pool.set_eviction_callback(move |key: &PoolKey| {
            debug!(
                "LRU evicted dynamic server '{}' (tenant: {:?}) - clearing tools from inventory",
                key.url, key.tenant_id
            );
            // Tools are registered by URL, so clear by URL
            inventory_clone.clear_server_tools(&key.url);
            // The latency stats of those tools leave with them, behind the
            // clear: a call ending meanwhile reads the tool gone and drops
            // its own.
            metrics_clone.forget_server_latencies(&key.url);
        });

        let connection_pool = Arc::new(connection_pool);

        // Create refresh channel
        let (refresh_tx, refresh_rx) = mpsc::channel(100);

        let orchestrator = Self {
            static_servers: Arc::new(DashMap::new()),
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
            servers_refused: AtomicBool::new(false),
        };

        // Connect to static servers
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

        // Start background refresh task
        orchestrator.spawn_refresh_handler(refresh_rx);

        info!(
            "McpOrchestrator initialized with {} static servers",
            orchestrator.static_servers.len()
        );

        Ok(orchestrator)
    }

    /// Create a simplified orchestrator for testing.
    #[cfg(test)]
    pub fn new_test() -> Self {
        Self::new_test_with_config(McpConfig::default())
    }

    /// Create a simplified orchestrator with a specific config for testing.
    #[cfg(test)]
    pub fn new_test_with_config(config: McpConfig) -> Self {
        use crate::approval::{audit::AuditLog, policy::PolicyEngine};

        let (refresh_tx, _) = mpsc::channel(10);
        let audit_log = Arc::new(AuditLog::new());
        let policy_engine = Arc::new(PolicyEngine::new(Arc::clone(&audit_log)));
        let approval_manager = Arc::new(ApprovalManager::new(policy_engine, audit_log));

        Self {
            static_servers: Arc::new(DashMap::new()),
            builtin_servers: Arc::new(RwLock::new(Vec::new())),
            tool_inventory: Arc::new(ToolInventory::new()),
            approval_manager,
            connection_pool: Arc::new(McpConnectionPool::new()),
            metrics: Arc::new(McpMetrics::new()),
            refresh_tx,
            active_executions: Arc::new(AtomicUsize::new(0)),
            shutdown_token: CancellationToken::new(),
            reconnection_locks: Arc::new(DashMap::new()),
            // One attempt and no delay: a test's failing recovery fails at once.
            reconnection: ReconnectionManager {
                max_retries: 1,
                base_delay: Duration::ZERO,
                max_delay: Duration::ZERO,
            },
            reconnect_attempt_bound: config.reconnect_attempt_timeout(),
            config,
            servers_refused: AtomicBool::new(false),
        }
    }

    // ========================================================================
    // Server Connection
    // ========================================================================

    /// Has this orchestrator connect to no server from here on, whoever
    /// names it: a server of the configuration, and a server a request
    /// names for itself, are refused before any dial with
    /// [`McpError::ServerAccessDenied`]. For a host that lets what its
    /// requests carry leave over its own connections alone. It is not
    /// undone, and a connection made before it is not closed.
    pub fn refuse_servers(&self) {
        self.servers_refused.store(true, Ordering::Release);
    }

    /// The refusal of `server`, where this orchestrator connects to none.
    fn refused(&self, server: &str) -> McpResult<()> {
        if self.servers_refused.load(Ordering::Acquire) {
            return Err(McpError::ServerAccessDenied(format!(
                "{server}: this gateway connects to no MCP server"
            )));
        }
        Ok(())
    }

    /// Connect to a static server from config.
    ///
    /// This method:
    /// 1. Establishes a connection to the MCP server
    /// 2. Loads tools, prompts, and resources from the server
    /// 3. Applies tool configurations (aliases, response formats)
    /// 4. Registers the server as a static server
    ///
    /// Static servers are never evicted from the connection pool.
    pub async fn connect_static_server(&self, config: &McpServerConfig) -> McpResult<()> {
        self.refused(&config.name)?;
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

    /// Connect a static server through the handles a recovery cycle's task
    /// shares with the orchestrator.
    async fn establish_static_server(&self, config: &McpServerConfig) -> McpResult<()> {
        self.static_connector()
            .establish_static_server(config)
            .await
    }

    /// Internal server connection logic.
    async fn connect_server_impl(
        &self,
        config: &McpServerConfig,
        handler: SmgClientHandler,
    ) -> McpResult<McpClientWithHandler> {
        StaticConnector::connect_server_impl(self.config.proxy.as_ref(), config, handler).await
    }

    /// What connecting a static server reads of this orchestrator.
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

/// What connecting a static server reads of the orchestrator, as shared
/// handles and two copied settings. A recovery cycle runs on a task of its
/// own and borrows nothing of the call that started it; start-up connects
/// through the same value, so a static server's entry is put in place one
/// way.
struct StaticConnector {
    static_servers: Arc<DashMap<String, ServerEntry>>,
    builtin_servers: Arc<RwLock<Vec<(BuiltinToolType, String, String)>>>,
    tool_inventory: Arc<ToolInventory>,
    approval_manager: Arc<ApprovalManager>,
    metrics: Arc<McpMetrics>,
    refresh_tx: mpsc::Sender<RefreshRequest>,
    proxy: Option<McpProxyConfig>,
    /// The bound of each listing of a connect, the reconnect attempt bound.
    listing_bound: Duration,
}

impl StaticConnector {
    /// Connect a static server and put its entry in place: the connection,
    /// its three listings, then one write-back under the name's guard: the
    /// tools swapped in place, the prompts and the resources replaced, the
    /// tool configurations, and the entry, replacing whatever entry the name
    /// held. Nothing of the server's changes while the listings are on their
    /// way, so through a recovery a reader finds the tools both listings
    /// hold; a tool listing that failed leaves the server without tools and
    /// the failure on its entry. A refresh writes back under the same guard,
    /// after checking the connection there, so a refresh that listed on the
    /// dropped connection lands before this write-back or not at all. A
    /// recovery runs this beside the dropped entry, which stays in the map,
    /// settings and visibility flags included, until the new connection
    /// replaces it (a server registered after start-up has no other copy of
    /// them); an attempt that fails changes nothing.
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
        let (tools, list_error) = match tools_within(bound, client.as_ref(), key).await {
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
        // Store server entry with config for builtin lookups
        slot.insert(ServerEntry {
            client,
            handler,
            config: config.clone(),
            list_error,
        });

        self.metrics.record_connection_opened();
        self.index_builtin_server(config);
        info!("Connected to static server '{}'", config.name);
        Ok(())
    }

    /// Apply tool configurations from server config (aliases with their arg mappings).
    fn apply_tool_configs(&self, config: &McpServerConfig) {
        apply_tool_configs(&self.tool_inventory, config);
    }

    /// Internal server connection logic. It reads the proxy setting alone,
    /// so a dynamic server connects through it with no connector built.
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

    /// Record a connected server as the answer for its builtin type, unless an earlier server
    /// holds the type. A recovery puts a server's own settings back, so it changes nothing here.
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
    /// Spawn background handler for inventory refresh requests.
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
                    // Stop the loop if the shutdown token is triggered
                    () = token.cancelled() => {
                        debug!("Refresh handler shutting down");
                        break;
                    }
                    // Process refresh requests as they arrive
                    Some(request) = rx.recv() => {
                        debug!("Processing refresh request for '{}'", request.server_key);

                        // The client and the config out of the map's guard
                        // before the listings' round-trips: a removal or an
                        // insert on the same shard must not wait behind them.
                        let found = static_servers
                            .get(&request.server_key)
                            .map(|entry| (Arc::clone(&entry.client), entry.config.clone()));
                        if let Some((client, config)) = found {
                            // The tool listing first: when it fails nothing
                            // changes and the other two listings are not
                            // made. Prompts and resources are cleared only
                            // when their own listing succeeded, so one that
                            // fails keeps what the server had. The tools are
                            // swapped in place, each with the argument
                            // mapping its config sets, so a reader finds
                            // every tool both listings hold, whole. The
                            // config's aliases go over the result, as at a
                            // connect.
                            let key = request.server_key.as_str();
                            let Ok(tools) = tools_within(bound, client.as_ref(), key).await
                            else {
                                continue;
                            };
                            let prompts = Box::pin(prompts_of(client.as_ref(), key));
                            let prompts = listed_within(bound, prompts, key, "prompts").await;
                            let resources = Box::pin(resources_of(client.as_ref(), key));
                            let resources =
                                listed_within(bound, resources, key, "resources").await;
                            // The write-back is this connection's: a recovery
                            // during the listings replaced the entry (or a
                            // removal dropped it), and its own load's tools
                            // and outcome stand, not a stale listing's. A
                            // recovery writes back under this guard too, so
                            // the check holds until this listing is in. The
                            // entry stays held while the listing goes in and
                            // its error is cleared last: a reader that finds
                            // no listing error finds the tools.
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

    // ========================================================================
    // Tool Execution
    // ========================================================================

    /// Find the MCP server configured to handle a built-in tool type.
    ///
    /// Returns `(server_key, tool_name)` for the configured server, or
    /// `None` if no server handles this builtin. Per-tool `ResponseFormat`
    /// lives in the gateway's `FormatRegistry` — callers look it up there.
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

        // A connected server first, one registered after start-up included: read by type from
        // the index its registration wrote, with no walk of the server map.
        let connected = self
            .builtin_servers
            .read()
            .iter()
            .find(|(held, ..)| *held == builtin_type)
            .map(|(_, server, tool)| (server.clone(), tool.clone()));
        if connected.is_some() {
            return connected;
        }

        // Fallback to initial config servers (handles edge cases where servers
        // from the initial config haven't connected yet, and supports tests).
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

        // Check connected static servers first
        for entry in self.static_servers.iter() {
            if entry.config.builtin_type.is_some() {
                names.insert(entry.config.name.clone());
            }
        }

        // Also check initial config (covers not-yet-connected servers and tests)
        for server_config in &self.config.servers {
            if server_config.builtin_type.is_some() {
                names.insert(server_config.name.clone());
            }
        }

        names
    }

    /// Returns the set of server names that are configured as internal.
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

    /// Whether a server of this name is configured as internal: the answer
    /// [`Self::internal_server_names`] holds for the name, read by key.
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

    /// Whether a server of this name has `builtin_type` configured: the
    /// answer [`Self::builtin_server_names`] holds for the name, read by key.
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

    /// Whether the pool holds a connection under `key`: the request's own, or
    /// one pooled since under the same key.
    pub(crate) fn is_pooled(&self, key: &PoolKey) -> bool {
        self.connection_pool.contains(key)
    }

    /// The tools the connection pooled under `key` listed, with its own
    /// caller's credentials and tenant; `None` once the pool holds no
    /// connection under it.
    pub(crate) fn pooled_tools(&self, key: &PoolKey) -> Option<Arc<[ToolEntry]>> {
        self.connection_pool.listed_tools(key)
    }

    /// Execute a single tool using an already-resolved qualified binding.
    ///
    /// This path does not perform tool-name reverse lookup. Callers must provide
    /// the exact `server_key` and tool name to execute.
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

    /// The same for the entry a caller read under `server_key` and the
    /// tool's name: the entry it checked is the entry that runs.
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
                    duration: call_start_time.elapsed(),
                })
            }
        };

        let succeeded =
            !matches!(&result, ToolExecutionResult::Executed(output) if output.is_error);
        let duration_ms = call_start_time.elapsed().as_millis() as u64;
        self.metrics
            .record_call_end(&qualified, succeeded, duration_ms);
        // A dynamic server's stats leave with its last pooled connection: a
        // call that ends behind that eviction keeps none. The lookup is read
        // again with the entry locked: a tool that is held again keeps its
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

    /// Internal implementation of approval-checked tool execution.
    /// Returns either the raw `CallToolResult` or a pending approval request.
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

                // In interactive mode, return pending approval
                if request_ctx.approval_mode == ApprovalMode::Interactive {
                    return Ok(ApprovalExecutionResult::PendingApproval(approval_request));
                }

                // In policy-only mode, wait for decision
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
        // A pool key is its own address's: a tool that targets another server
        // by now (an alias retargeted since its session was made) is called
        // without it.
        let pool_key = pool_key.filter(|key| key.url == Self::target_server_key(entry));

        // One deadline for the whole call: the first attempt, the recovery
        // after a disconnect and the replay behind it share the configured
        // bound instead of each starting a fresh one.
        let deadline = self
            .config
            .call_timeout()
            .map(|bound| Instant::now() + bound);

        // Capture the client the call is about to use, under the server it
        // reaches, to tell a replacement from the one that failed.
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
                // Decide replay eligibility before any recovery work: a tool
                // with side effects gets an unknown outcome whether or not
                // the connection comes back.
                let replayable = Self::replayable(entry);
                // A pooled connection is not recovered: the reconnection is
                // the configured servers'.
                let recovery = match pool_key {
                    Some(_) => Err(McpError::ServerDisconnected(name.clone())),
                    // A server that is not back by the deadline of the call ends
                    // the call at its bound; a caller queued behind the recovery
                    // of another call is bounded by its own deadline the same way.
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

    /// The server a call reaches: an alias's target, else the entry's own.
    /// The client captured before the call and the recovery after a drop
    /// are keyed by it, as the disconnect error names it.
    fn target_server_key(entry: &ToolEntry) -> &str {
        match &entry.alias_target {
            Some(alias) => alias.target.server_key(),
            None => entry.server_key(),
        }
    }

    /// The recovery a dropped transport gets. A server that is not a static
    /// one (no entry under its key when the call began and none configured)
    /// reached the transport through the dynamic pool, which this path does
    /// not rebuild, so the drop is answered as the disconnect it is, and no
    /// reconnection lock is kept under a key a client named in its request.
    /// A static server reconnects under its lock, one task at a time; the
    /// lock's entry leaves the map with the last lease out, so the map's
    /// size follows the servers recovering, not the servers that ever
    /// dropped. The callers that dropped during one outage are one wave: the
    /// first starts the recovery cycle, which runs on a task of its own (a
    /// caller cut at its deadline ends its wait, not the cycle; see
    /// `spawn_recovery_cycle`), the ones queued behind it read the
    /// cycle that ran while they waited and, with the client unchanged (the
    /// cycle failed), answer the disconnect without a cycle of their own; a
    /// server that never returns holds no growing queue of cycles.
    async fn recover_after_disconnect(
        &self,
        name: &str,
        initial_client: Option<Arc<McpClientWithHandler>>,
    ) -> McpResult<()> {
        if initial_client.is_none() && !self.config.servers.iter().any(|s| s.name == name) {
            return Err(McpError::ServerDisconnected(name.to_string()));
        }

        // One recovery at a time per server; the lease's drop releases the
        // lock entry on every exit path, a cancelled request's included (the
        // server's own entry is the cycle's to put back).
        let lease = ReconnectionLockLease::take(&self.reconnection_locks, name).await;

        // A client differing from the one that failed means another task
        // already reconnected it. Read the verdict and drop the map guard
        // before awaiting anything.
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
            // No cycle starts behind a shutdown.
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

    /// Rebuild a static server's connection on a task of its own, which
    /// takes the server's reconnection lock with `lease` and holds it to the
    /// cycle's own end: the first attempt that puts the entry back, the last
    /// attempt of the retry schedule, or shutdown. No call ends a cycle; the
    /// one that started it waits on the returned handle under its own
    /// deadline. The dropped entry stays in the map until the new connection
    /// replaces it, so the server's settings and visibility flags are never
    /// absent while it recovers or after a failed attempt. Each attempt runs
    /// under `McpConfig::reconnect_attempt_timeout`: no call owns the
    /// cycle, so an attempt that never answers ends as a failed one. The
    /// cycle is counted before the lease releases, a cancelled one too, so
    /// the callers queued behind it answer the disconnect instead of each
    /// starting a cycle. A panic in an attempt skips the count and releases
    /// the lock: the next caller in line starts a new cycle.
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

    /// The settings a server's connection is rebuilt with: what its entry was
    /// connected with first (a server registered after start-up, the way the
    /// gateway registers every one of its servers, is not in the
    /// configuration's list), the configuration's list otherwise.
    fn recovery_config(
        connected: Option<McpServerConfig>,
        configured: &[McpServerConfig],
        name: &str,
    ) -> McpResult<McpServerConfig> {
        connected
            .or_else(|| configured.iter().find(|s| s.name == name).cloned())
            .ok_or_else(|| McpError::ServerNotFound(name.to_string()))
    }

    /// Whether a call whose transport dropped may be re-issued: only a tool
    /// that cannot double-execute, one marked idempotent or read-only by the
    /// entry's own annotations or by the hints the server listed with the
    /// tool. The listing is read as it came (`tool.annotations`), not through
    /// the entry's approval set, whose defaults for an absent hint belong to
    /// policy decisions. The MCP spec says the idempotency hint is only
    /// meaningful for tools with side effects, so read-only tools rarely set
    /// it.
    fn replayable(entry: &ToolEntry) -> bool {
        let listed = |hint: fn(&rmcp::model::ToolAnnotations) -> Option<bool>| {
            entry.tool.annotations.as_ref().and_then(hint) == Some(true)
        };
        entry.annotations.idempotent
            || entry.annotations.read_only
            || listed(|hints| hints.idempotent_hint)
            || listed(|hints| hints.read_only_hint)
    }

    /// Time left under `deadline`, or `None` for an unbounded call. A deadline
    /// already passed yields a zero budget, which the bounded call reports as
    /// a timeout rather than running.
    fn remaining(deadline: Option<Instant>) -> Option<Duration> {
        deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()))
    }

    /// What a disconnected call becomes once recovery was attempted: `Ok(())`
    /// means re-issue it. A call that must not be replayed is an unknown
    /// outcome whether recovery succeeded or not; the recovery error then only
    /// gets logged, since later calls are what it matters to.
    fn after_recovery(
        replayable: bool,
        recovery: McpResult<()>,
        server: &str,
        tool: &str,
    ) -> McpResult<()> {
        if !replayable {
            match recovery {
                // The call was cut at its deadline; its cycle goes on.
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

    /// Elicitation id for an interactive approval.
    ///
    /// Keyed by the model's call id so that two calls to the same tool in one
    /// turn get two approvals instead of the second being rejected as a
    /// duplicate. Falls back to the tool name when no call id is known.
    fn approval_elicitation_id(tool_name: &str, call_id: &str) -> String {
        if call_id.is_empty() {
            format!("tool-{tool_name}")
        } else {
            format!("tool-{tool_name}-{call_id}")
        }
    }

    /// Run a tool call, or the recovery it waits for, under the configured
    /// bound, if any.
    ///
    /// A disabled bound becomes a deadline that never fires: tokio clamps an
    /// unrepresentable deadline to "never", so `Duration::MAX` is safe. This
    /// is a plain function so the call future is stored once in the caller's
    /// state machine rather than duplicated through an async-fn argument slot.
    fn bounded<F: Future>(bound: Option<Duration>, call: F) -> Timeout<F> {
        tokio::time::timeout(bound.unwrap_or(Duration::MAX), call)
    }

    /// Map a bounded tool call to the crate error. `configured_secs` is the
    /// operator's bound, reported on expiry even when a replay ran on the
    /// remainder of it.
    fn map_call_result(
        server_key: &str,
        tool: &str,
        configured_secs: u64,
        result: Result<Result<CallToolResult, ServiceError>, Elapsed>,
    ) -> McpResult<CallToolResult> {
        match result {
            Ok(Ok(result)) => Ok(result),
            // Typed detection for transport-level failures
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

    /// Execute tool without approval (internal use).
    async fn execute_tool_impl(
        &self,
        entry: &ToolEntry,
        mut arguments: Value,
        bound: Option<Duration>,
        server_label: &str,
        pool_key: Option<&PoolKey>,
    ) -> McpResult<CallToolResult> {
        // The server the call reaches is the one the recovery is keyed by;
        // the tool and the argument mapping come from the alias's target or
        // the entry itself.
        let target_server = Self::target_server_key(entry);
        let (target_tool, mapping) = match &entry.alias_target {
            Some(alias) => (alias.target.tool_name(), alias.arg_mapping.as_ref()),
            None => (entry.tool_name(), entry.arg_mapping.as_ref()),
        };
        if let Some(mapping) = mapping {
            arguments = Self::apply_arg_mapping(arguments, mapping);
        }

        // Coerce argument types based on tool schema
        // LLMs often return numbers as strings (e.g., "5" instead of 5)
        Self::coerce_arg_types(&mut arguments, &entry.tool.input_schema);

        // Build request. `CallToolRequestParams` is `#[non_exhaustive]` in rmcp
        // 1.7 (added `meta`/`task`), so construct via the builder.
        let mut request = CallToolRequestParams::new(Cow::Owned(target_tool.to_string()));
        if let Value::Object(map) = arguments {
            request = request.with_arguments(map);
        }

        // Execute on server
        self.execute_on_server(target_server, request, bound, server_label, pool_key)
            .await
    }

    /// Coerce argument types based on tool schema.
    ///
    /// LLMs often output numbers as strings, so we convert them based on the schema.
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

    /// The JSON number a string argument spells. An integer text within 64
    /// bits keeps its exact value; any other text is a float only where it
    /// is finite. `None` leaves the argument the string it was.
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

    /// Apply argument mapping for tool calls.
    fn apply_arg_mapping(mut args: Value, mapping: &ArgMapping) -> Value {
        if let Value::Object(ref mut map) = args {
            // Apply renames
            for (from, to) in &mapping.renames {
                if let Some(value) = map.remove(from) {
                    map.insert(to.clone(), value);
                }
            }

            // Apply defaults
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

    /// Convert CallToolResult to JSON value.
    fn call_result_to_json(result: &CallToolResult) -> Value {
        // Serialize the CallToolResult content to JSON
        // The content is a Vec of annotated content items
        serde_json::to_value(&result.content).unwrap_or_else(|e| {
            warn!(
                "Failed to serialize CallToolResult to JSON: {}. Falling back to empty object.",
                e
            );
            Value::Object(serde_json::Map::new())
        })
    }

    /// Execute a tool call on a server.
    async fn execute_on_server(
        &self,
        server_key: &str,
        request: CallToolRequestParams,
        bound: Option<Duration>,
        server_label: &str,
        pool_key: Option<&PoolKey>,
    ) -> McpResult<CallToolResult> {
        // Every call is bounded: a hung server must not hold a tool loop open
        // forever, and a call that outlives the bound is reported as unknown
        // rather than retried. `bound` is what is left of the configured
        // budget; the message reports the configured value.
        let configured_secs = self.config.pool.call_timeout;
        let tool = request.name.to_string();

        // A call made for a binding with a pool key uses the connection
        // pooled under that key (made with its own caller's credentials) and
        // no other, whatever is held under the server's name; when the pool
        // holds none under the key, the call reads the server as not found.
        if let Some(key) = pool_key {
            // The inventory holds one list of an address for every key
            // pooled under it, so a call on an address pooled under more
            // than one key stays refused.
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
            // Note: Pooled connections trigger Disconnected but
            // recovery logic is currently scoped to static servers.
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

    // ========================================================================
    // Alias Registration
    // ========================================================================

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

    // ========================================================================
    // Request Context
    // ========================================================================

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

    // ========================================================================
    // Dynamic Server Connection
    // ========================================================================

    /// Generate a unique key for a server configuration.
    ///
    /// The key is based on the transport URL, making it suitable for connection pooling.
    pub fn server_key(config: &McpServerConfig) -> String {
        match &config.transport {
            McpTransport::Streamable { url, .. } | McpTransport::Sse { url, .. } => url.clone(),
            McpTransport::Stdio { command, args, .. } => {
                format!("{}:{}", command, args.join(" "))
            }
        }
    }

    /// Connect to a dynamic server and add it to the connection pool.
    ///
    /// This is used for per-request MCP servers specified in tool configurations.
    /// Returns the server key (URL) that references the connection and the
    /// outcome of its tool listing.
    ///
    /// The connection is keyed by (url, auth_hash, tenant_id) to ensure:
    /// - Different auth tokens get different connections
    /// - Different tenants are isolated
    pub async fn connect_dynamic_server(
        &self,
        config: McpServerConfig,
    ) -> McpResult<ConnectedServer> {
        self.connect_dynamic_server_with_tenant(config, None).await
    }

    /// Connect to a dynamic server with tenant isolation.
    ///
    /// Like `connect_dynamic_server` but includes tenant_id in the pool key
    /// for proper tenant isolation.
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

        self.refused(&config.name)?;
        let pool_key = PoolKey::from_config(&config, tenant_id);
        let server_key = pool_key.url.clone();

        // A connection with the same auth and tenant whose tools are listed
        // is a pool hit. One whose listing failed, or has not returned yet
        // (its opener is still listing), lists again for this caller: a
        // transient refusal does not stand until eviction, and a caller
        // arriving during another's listing takes no pending listing for a
        // success.
        let mut pooled = self.connection_pool.get(&pool_key);
        // A pooled connection whose transport is closed answers no call: it
        // leaves the pool, and this caller connects anew.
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

        // Connect via the pool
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
                            McpTransport::Sse { .. } => Err(sse_unsupported(&cfg.name)),
                            McpTransport::Stdio { .. } => Err(McpError::Transport(
                                "Stdio not supported for dynamic connections".to_string(),
                            )),
                        }
                    })
                    .await?
            }
        };

        // The tools go to the inventory by URL, while this connection is
        // still pooled under its key; the listing's outcome and the tools
        // themselves stay with this connection (its pool key): a binding of
        // the key reads them, never a listing made with other credentials or
        // for another tenant. One entry a name, the last listed, as the
        // inventory keeps them.
        let (entries, list_error) =
            match tools_of(client.as_ref(), &server_key, ToolCategory::Dynamic).await {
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
                pool_key.url, pool_key.tenant_id
            );
        }

        Ok(ConnectedServer {
            server_key,
            list_error,
            pool_key,
        })
    }

    // ========================================================================
    // Queries
    // ========================================================================

    /// List all tools visible to a tenant.
    pub fn list_tools(&self, _tenant_ctx: Option<&TenantContext>) -> Vec<ToolEntry> {
        self.tool_inventory
            .list_tools()
            .into_iter()
            .filter_map(|(tool_name, server_key, _)| {
                self.tool_inventory.get_entry(&server_key, &tool_name)
            })
            .collect()
    }

    /// List tools for specific servers: the servers in the order given, each
    /// server's tools in its listing order (the inventory's maps keep neither),
    /// an entry without a position after the listed ones, the name settling
    /// ties. Read by server key, cloning only these servers' entries.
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

    /// List all connected servers.
    pub fn list_servers(&self) -> Vec<String> {
        let mut servers: Vec<_> = self
            .static_servers
            .iter()
            .map(|e| e.key().clone())
            .collect();
        // Extract URLs from pool keys (may have duplicates for different auth/tenants)
        servers.extend(self.connection_pool.list_keys().into_iter().map(|k| k.url));
        servers.sort();
        servers.dedup();
        servers
    }

    /// Get the tool inventory.
    pub fn tool_inventory(&self) -> Arc<ToolInventory> {
        Arc::clone(&self.tool_inventory)
    }

    /// Why a static server's tools could not be listed, when its last listing
    /// failed; a dynamic server answers that at its connect
    /// (`ConnectedServer::list_error`) and the request's binding keeps it.
    pub fn list_error_for_server(&self, server_key: &str) -> Option<String> {
        self.static_servers
            .get(server_key)
            .and_then(|entry| entry.list_error.clone())
    }

    /// Whether a configured server is held under `server_key`: one that
    /// connected, at construction or by a later registration, and is held
    /// until shutdown, a dropped transport included (a server whose first
    /// connect failed, or whose registration is still retrying, is not held).
    pub fn has_static_server(&self, server_key: &str) -> bool {
        self.static_servers.contains_key(server_key)
    }

    /// Get the approval manager.
    pub fn approval_manager(&self) -> Arc<ApprovalManager> {
        Arc::clone(&self.approval_manager)
    }

    /// Get metrics.
    pub fn metrics(&self) -> Arc<McpMetrics> {
        Arc::clone(&self.metrics)
    }

    // ========================================================================
    // Interactive Mode API (Issue #103)
    // ========================================================================

    /// Resolve a pending approval request.
    ///
    /// Called when the client responds to an approval request in interactive mode.
    /// This matches the OpenAI Responses API `mcp_approval_response` format.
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

    /// Get the count of pending approvals for a request.
    pub fn pending_approval_count(&self) -> usize {
        self.approval_manager.pending_count()
    }

    /// Determine the approval mode based on API type.
    ///
    /// | API                      | Mode         |
    /// |--------------------------|--------------|
    /// | OpenAI Responses API     | Interactive  |
    /// | OpenAI Chat Completions  | PolicyOnly   |
    /// | Anthropic Messages API   | PolicyOnly   |
    /// | Batch processing         | PolicyOnly   |
    pub fn determine_approval_mode(supports_mcp_approval: bool) -> ApprovalMode {
        if supports_mcp_approval {
            ApprovalMode::Interactive
        } else {
            ApprovalMode::PolicyOnly
        }
    }

    // ========================================================================
    // Lifecycle
    // ========================================================================

    /// Shutdown the orchestrator gracefully.
    pub async fn shutdown(&self) {
        tracing::info!("Starting graceful shutdown of McpOrchestrator");

        self.shutdown_token.cancel();

        // Wait for active executions and recovery cycles (30s timeout). A
        // cycle outlives the call that started it, so no execution counts
        // it; it holds its server's reconnection lock to its own end, and
        // the cancelled token ends it at its next poll. An empty lock map
        // means no cycle is left to put an entry back behind the clears.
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

        // Cancel pending approvals
        self.approval_manager.cancel_all_pending();

        for _ in self.static_servers.iter() {
            self.metrics.record_connection_closed();
        }
        self.static_servers.clear();
        self.builtin_servers.write().clear();
        self.connection_pool.clear();

        self.tool_inventory.clear_all();

        tracing::info!("McpOrchestrator shutdown complete");
    }
}

/// Per-request context for MCP operations.
///
/// Holds request-specific state and provides access to the orchestrator
/// for tool execution with proper tenant isolation.
pub struct McpRequestContext<'a> {
    orchestrator: &'a McpOrchestrator,
    pub request_id: String,
    pub tenant_ctx: TenantContext,
    pub approval_mode: ApprovalMode,
    pub forwarded_headers: HashMap<String, String>,
    /// The pool key a call is made with: a server named by `server_url` is
    /// called on the connection pooled under it (`ConnectedServer::pool_key`).
    /// A session sets it from its binding; `None` calls a configured server.
    pub pool_key: Option<PoolKey>,
    /// Dynamic tools added for this request only.
    dynamic_tools: DashMap<QualifiedToolName, ToolEntry>,
    /// Dynamic server clients for this request.
    dynamic_clients: DashMap<String, Arc<McpClientWithHandler>>,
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
            dynamic_tools: DashMap::new(),
            dynamic_clients: DashMap::new(),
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

    /// Add a dynamic server for this request.
    pub async fn add_dynamic_server(&self, config: &McpServerConfig) -> McpResult<()> {
        self.orchestrator.refused(&config.name)?;
        let handler = SmgClientHandler::new(
            &config.name,
            Arc::clone(&self.orchestrator.approval_manager),
        );

        let client = self
            .orchestrator
            .connect_server_impl(config, handler)
            .await?;
        let client = Arc::new(client);

        // Load tools
        for entry in tools_of(client.as_ref(), &config.name, ToolCategory::Dynamic)
            .await
            .unwrap_or_default()
        {
            self.dynamic_tools
                .insert(entry.qualified_name.clone(), entry);
        }

        self.dynamic_clients.insert(config.name.clone(), client);
        Ok(())
    }

    /// List all tools visible in this request context.
    pub fn list_tools(&self) -> Vec<ToolEntry> {
        let mut tools = self.orchestrator.list_tools(Some(&self.tenant_ctx));

        // Add dynamic tools
        for entry in &self.dynamic_tools {
            tools.push(entry.value().clone());
        }

        tools
    }

    /// Get server keys for dynamic clients.
    pub fn dynamic_server_keys(&self) -> Vec<String> {
        self.dynamic_clients
            .iter()
            .map(|e| e.key().clone())
            .collect()
    }
}

impl<'a> Drop for McpRequestContext<'a> {
    fn drop(&mut self) {
        // Cleanup dynamic clients
        if !self.dynamic_clients.is_empty() {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                // Collect keys first, then remove to get exclusive ownership of Arc
                let keys: Vec<_> = self
                    .dynamic_clients
                    .iter()
                    .map(|e| e.key().clone())
                    .collect();
                for key in keys {
                    if let Some((_, client)) = self.dynamic_clients.remove(&key) {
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
        }
    }
}
/// A static server's reconnection state: the lock one recovery holds at a
/// time, and the number of recovery cycles finished under it, by which a
/// waiter tells a cycle that ran during its wait from none.
struct ReconnectionLock {
    lock: Arc<tokio::sync::Mutex<()>>,
    cycles: AtomicU64,
}

/// A static server's reconnection lock, held for one recovery. The map's
/// entry leaves with the last lease out, on every exit path: the release is
/// the lease's drop, so a task dropped mid-await (a cancelled request)
/// releases too, and a lease still waiting keeps the entry with its clone.
/// It owns its handle on the map and the server's name, so a recovery
/// cycle's task can hold it.
struct ReconnectionLockLease {
    locks: Arc<DashMap<String, Arc<ReconnectionLock>>>,
    name: String,
    state: Option<Arc<ReconnectionLock>>,
    cycles_at_request: u64,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl ReconnectionLockLease {
    /// Take the server's lock, creating its entry if no lease holds one. The
    /// lease exists before the wait, so a waiter dropped before it acquires
    /// still runs the release; the cycle count is read before the wait.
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

    /// Whether a recovery cycle finished between this lease's request and
    /// its acquisition: the wave this caller belongs to has had its cycle.
    fn a_cycle_ran_while_waiting(&self) -> bool {
        self.state
            .as_ref()
            .is_some_and(|state| state.cycles.load(Ordering::Acquire) != self.cycles_at_request)
    }

    /// Count the cycle this lease ran, for the leases waiting behind it.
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
