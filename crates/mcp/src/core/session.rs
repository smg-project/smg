//! Pass one [`McpToolSession`] by reference per request so router signatures stay independent
//! of the session's execution state.

use std::{
    collections::{HashMap, HashSet},
    hash::Hash,
};

use futures::stream::{self, StreamExt};

use super::{
    config::BuiltinToolType,
    orchestrator::{
        printable_label, McpOrchestrator, McpRequestContext, ToolExecutionInput,
        ToolExecutionOutput, ToolExecutionResult,
    },
    pool::PoolKey,
    UNKNOWN_SERVER_KEY,
};
use crate::{
    approval::ApprovalMode,
    error::McpError,
    inventory::{QualifiedToolName, ToolCategory, ToolEntry},
    tenant::TenantContext,
};

/// Default user-facing label for MCP servers when no explicit label is provided.
pub const DEFAULT_SERVER_LABEL: &str = "mcp";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerBinding {
    /// User-facing label (e.g. the `server_label` from the request).
    pub label: String,
    /// Internal key used to look up the server in the orchestrator.
    pub server_key: String,
    /// `None` allows all tools for this binding. Otherwise, a tool or its alias target must
    /// match a name in the list after trimming list entries and dropping empty ones.
    pub allowed_tools: Option<Vec<String>>,
    /// Listing failure at connect, or `Server not found` if a listed binding's pool key is
    /// gone at session creation. `None` means no listing error.
    pub list_error: Option<String>,
    /// The dynamic connection's key, or `None` for configured servers. Calls on this binding
    /// targeting the key's address may use only the connection pooled under that key.
    pub pool_key: Option<PoolKey>,
}

#[derive(Debug, Clone)]
struct ExposedToolBinding {
    // Aliases separate execution (`server_key`) from classification, authorization and
    // privacy checks, which must use `associated_server_key`, not `server_key`.
    server_key: String,
    associated_server_key: String,
    server_label: String,
    /// Index in `all_mcp_servers` supplying the label and the call's pool key.
    binding_index: Option<usize>,
    resolved_tool_name: String,
    /// Target at listing time, or `None` for a server's own tool.
    alias_target: Option<QualifiedToolName>,
    is_builtin_routed: bool,
    approval_mode: ApprovalMode,
}

/// Request snapshot of tool exposure, server visibility and routing.
pub struct McpToolSession<'a> {
    orchestrator: &'a McpOrchestrator,
    request_id: String,
    tenant_ctx: TenantContext,
    forwarded_headers: HashMap<String, String>,
    all_mcp_servers: Vec<McpServerBinding>,
    mcp_servers: Vec<McpServerBinding>,
    mcp_tools: Vec<ToolEntry>,
    exposed_name_map: HashMap<String, ExposedToolBinding>,
    exposed_name_by_qualified: HashMap<QualifiedToolName, String>,
    internal_server_keys: HashSet<String>,
    builtin_server_keys: HashSet<String>,
    internal_non_builtin_server_labels: HashSet<String>,
}

/// Build each binding's allowlist once per pass over the tools.
type LabelledAllowlist<'b> = (&'b McpServerBinding, Option<HashSet<&'b str>>);

impl<'a> McpToolSession<'a> {
    /// Uses the default tenant and policy-only approval, with each server's tools filtered
    /// by its bindings' allowlists.
    pub fn new(
        orchestrator: &'a McpOrchestrator,
        mcp_servers: Vec<McpServerBinding>,
        request_id: impl Into<String>,
    ) -> Self {
        Self::new_with_headers(orchestrator, mcp_servers, request_id, HashMap::new())
    }

    /// Like [`Self::new`], preserving forwarded headers in the execution context.
    pub fn new_with_headers(
        orchestrator: &'a McpOrchestrator,
        mut mcp_servers: Vec<McpServerBinding>,
        request_id: impl Into<String>,
        forwarded_headers: HashMap<String, String>,
    ) -> Self {
        let request_id = request_id.into();
        let tenant_ctx = TenantContext::default();
        let server_keys: Vec<String> = mcp_servers.iter().map(|b| b.server_key.clone()).collect();
        let (mut mcp_tools, listed_by) =
            Self::collect_visible_mcp_tools(orchestrator, &mcp_servers, &server_keys);
        // Check after reading tools to catch keys lost during setup. If listing succeeded,
        // report a missing key as a missing server, as a call would, instead of an empty list.
        for binding in &mut mcp_servers {
            if binding.list_error.is_none()
                && binding
                    .pool_key
                    .as_ref()
                    .is_some_and(|key| !orchestrator.is_pooled(key))
            {
                binding.list_error = Some(
                    McpError::ServerNotFound(printable_label(&binding.label).to_string())
                        .to_string(),
                );
            }
        }

        // See `list_tools_for_server` for the model's view across bindings.
        let mut open_server_keys: HashSet<&str> = HashSet::new();
        let mut allowed_tools_by_server_key: HashMap<&str, HashSet<&str>> = HashMap::new();
        for b in &mcp_servers {
            match b.allowed_tools.as_deref() {
                None => {
                    open_server_keys.insert(b.server_key.as_str());
                }
                Some(tools) => allowed_tools_by_server_key
                    .entry(b.server_key.as_str())
                    .or_default()
                    .extend(Self::allowlist(tools)),
            }
        }
        allowed_tools_by_server_key.retain(|key, _| !open_server_keys.contains(key));

        if !allowed_tools_by_server_key.is_empty() {
            mcp_tools.retain(|entry| {
                match allowed_tools_by_server_key.get(Self::associated_server_key(entry)) {
                    None => true,
                    Some(allowed) => Self::matches_allowed_tool_name(entry, allowed),
                }
            });
        }
        // Looking up bound names avoids locking and allocating per shard as core counts grow.
        let internal_server_keys: HashSet<String> = mcp_servers
            .iter()
            .filter(|binding| orchestrator.is_internal_server(&binding.server_key))
            .map(|binding| binding.server_key.clone())
            .collect();
        let builtin_server_keys: HashSet<String> = mcp_servers
            .iter()
            .filter(|binding| orchestrator.is_builtin_server(&binding.server_key))
            .map(|binding| binding.server_key.clone())
            .collect();
        // Without a bound built-in server, only an alias targeting an unbound server
        // can match a built-in tool.
        let may_route_builtin = !builtin_server_keys.is_empty()
            || mcp_tools.iter().any(|entry| {
                entry.alias_target.as_ref().is_some_and(|alias| {
                    !server_keys
                        .iter()
                        .any(|key| key == alias.target.server_key())
                })
            });
        let builtin_tool_bindings = if may_route_builtin {
            Self::builtin_tool_bindings(orchestrator)
        } else {
            HashSet::new()
        };
        let (exposed_name_map, exposed_name_by_qualified) = Self::build_exposed_function_tools(
            &mcp_tools,
            &mcp_servers,
            &builtin_tool_bindings,
            &listed_by,
        );
        let internal_non_builtin_server_labels: HashSet<String> = mcp_servers
            .iter()
            .filter(|binding| {
                internal_server_keys.contains(&binding.server_key)
                    && !builtin_server_keys.contains(&binding.server_key)
            })
            .map(|binding| binding.label.clone())
            .collect();
        let visible_mcp_servers: Vec<McpServerBinding> = mcp_servers
            .iter()
            .filter(|b| !builtin_server_keys.contains(&b.server_key))
            .cloned()
            .collect();

        Self {
            orchestrator,
            request_id,
            tenant_ctx,
            forwarded_headers,
            all_mcp_servers: mcp_servers,
            mcp_servers: visible_mcp_servers,
            mcp_tools,
            exposed_name_map,
            exposed_name_by_qualified,
            internal_server_keys,
            builtin_server_keys,
            internal_non_builtin_server_labels,
        }
    }

    // --- Accessors ---

    pub fn orchestrator(&self) -> &McpOrchestrator {
        self.orchestrator
    }

    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Non-builtin bindings for `mcp_list_tools` output.
    pub fn mcp_servers(&self) -> &[McpServerBinding] {
        &self.mcp_servers
    }

    /// Returns all MCP servers including builtin ones.
    pub fn all_mcp_servers(&self) -> &[McpServerBinding] {
        &self.all_mcp_servers
    }

    pub fn mcp_tools(&self) -> &[ToolEntry] {
        &self.mcp_tools
    }

    /// Returns true if the name is exposed to the model for this session.
    pub fn has_exposed_tool(&self, tool_name: &str) -> bool {
        self.exposed_name_map.contains_key(tool_name)
    }

    /// Router adapters should pass this mapping to response bridge builders.
    pub fn exposed_name_by_qualified(&self) -> &HashMap<QualifiedToolName, String> {
        &self.exposed_name_by_qualified
    }

    // --- Delegation methods ---

    /// Uses exposed names with the ordering and limits of [`Self::execute_tool_results`].
    pub async fn execute_tools(&self, inputs: Vec<ToolExecutionInput>) -> Vec<ToolExecutionOutput> {
        self.execute_tool_results(inputs)
            .await
            .into_iter()
            .map(ToolExecutionResult::into_output)
            .collect()
    }

    /// Runs up to eight calls concurrently, preserving input order and pending approvals.
    pub async fn execute_tool_results(
        &self,
        inputs: Vec<ToolExecutionInput>,
    ) -> Vec<ToolExecutionResult> {
        const MAX_IN_FLIGHT_TOOL_CALLS: usize = 8;
        stream::iter(inputs)
            .map(|input| self.execute_tool_result(input))
            .buffered(MAX_IN_FLIGHT_TOOL_CALLS)
            .collect()
            .await
    }

    /// Execute a single tool using this session's exposed-name mapping.
    pub async fn execute_tool(&self, input: ToolExecutionInput) -> ToolExecutionOutput {
        self.execute_tool_result(input).await.into_output()
    }

    /// Execute a single tool while preserving pending approval state.
    pub async fn execute_tool_result(&self, input: ToolExecutionInput) -> ToolExecutionResult {
        let invoked_name = input.tool_name.clone();
        let exposed = self.exposed_name_map.get(&invoked_name);
        // Run only the entry checked here. Its alias target must match the session's,
        // so registering an alias again with a different target cannot redirect the call.
        let entry = exposed.and_then(|binding| {
            let pooled = binding.alias_target.is_none()
                && binding
                    .binding_index
                    .and_then(|index| self.all_mcp_servers.get(index))
                    .is_some_and(|b| b.pool_key.is_some());
            // Aliases read the inventory. For a pooled server's own tool, use the session's
            // copy from that connection only while the inventory still holds the name.
            // Evicting the last key for the address clears its tools.
            if pooled {
                self.orchestrator
                    .tool_inventory()
                    .has_tool_qualified(&binding.server_key, &binding.resolved_tool_name)
                    .then(|| {
                        self.mcp_tools.iter().find(|entry| {
                            entry.server_key() == binding.server_key
                                && entry.tool_name() == binding.resolved_tool_name
                        })
                    })
                    .flatten()
                    .cloned()
            } else {
                self.orchestrator
                    .tool_inventory()
                    .get_entry(&binding.server_key, &binding.resolved_tool_name)
            }
        });
        let admitted = exposed.filter(|binding| {
            entry.as_ref().is_none_or(|now| {
                now.alias_target.as_ref().map(|alias| &alias.target)
                    == binding.alias_target.as_ref()
            })
        });

        if let Some(binding) = admitted {
            let resolved_tool_name = binding.resolved_tool_name.clone();
            let mut request_ctx = self.request_ctx_for(binding.approval_mode);
            request_ctx.pool_key = binding
                .binding_index
                .and_then(|index| self.all_mcp_servers.get(index))
                .and_then(|b| b.pool_key.clone());
            let mut result = self
                .orchestrator
                .execute_resolved_entry_result(
                    entry,
                    ToolExecutionInput {
                        call_id: input.call_id,
                        tool_name: resolved_tool_name.clone(),
                        arguments: input.arguments,
                    },
                    &binding.server_key,
                    &binding.server_label,
                    &request_ctx,
                )
                .await;

            match &mut result {
                ToolExecutionResult::Executed(output) => {
                    output.tool_name = invoked_name;
                }
                ToolExecutionResult::PendingApproval(pending) => {
                    pending.tool_name = invoked_name;
                }
            }

            result
        } else {
            // A tool the session listed is refused under its own binding.
            let (server_key, server_label) = match exposed {
                Some(binding) => (binding.server_key.as_str(), binding.server_label.as_str()),
                None => (
                    UNKNOWN_SERVER_KEY,
                    self.all_mcp_servers
                        .first()
                        .map_or(DEFAULT_SERVER_LABEL, |b| b.label.as_str()),
                ),
            };
            let err = format!("Tool '{invoked_name}' is not in this session's exposed tool map");
            ToolExecutionResult::Executed(ToolExecutionOutput {
                call_id: input.call_id,
                tool_name: invoked_name.clone(),
                server_key: server_key.to_string(),
                server_label: server_label.to_string(),
                arguments_str: input.arguments.to_string(),
                output: serde_json::json!({ "error": &err }),
                is_error: true,
                error_message: Some(err),
                duration: std::time::Duration::default(),
            })
        }
    }

    /// Use the exposed tool's session label. Unknown names fall back to the first binding's
    /// label, or [`DEFAULT_SERVER_LABEL`] if there are no bindings.
    pub fn resolve_tool_server_label(&self, tool_name: &str) -> String {
        let fallback_label = self
            .all_mcp_servers
            .first()
            .map(|b| b.label.as_str())
            .unwrap_or(DEFAULT_SERVER_LABEL);

        self.exposed_name_map
            .get(tool_name)
            .map(|binding| binding.server_label.clone())
            .unwrap_or_else(|| fallback_label.to_string())
    }

    /// Apply the mode to tools admitted by `server_label`, narrowed by `allowed_tool_names`
    /// if supplied. When several labels bind a server, each can require approval for tools
    /// it admits, even those attributed to another label. The stricter mode wins.
    pub fn set_approval_mode(
        &mut self,
        server_label: &str,
        allowed_tool_names: Option<&[String]>,
        mode: ApprovalMode,
    ) {
        let bindings: Vec<LabelledAllowlist<'_>> = self
            .all_mcp_servers
            .iter()
            .filter(|b| b.label == server_label)
            .map(|b| (b, b.allowed_tools.as_deref().map(Self::allowlist)))
            .collect();
        let names = allowed_tool_names.map(Self::allowlist);
        for entry in &self.mcp_tools {
            let key = Self::associated_server_key(entry);
            let admitted = bindings.iter().any(|(b, allowed)| {
                b.server_key == key
                    && allowed
                        .as_ref()
                        .is_none_or(|allowed| Self::matches_allowed_tool_name(entry, allowed))
            });
            if !admitted
                || names
                    .as_ref()
                    .is_some_and(|names| !Self::matches_allowed_tool_name(entry, names))
            {
                continue;
            }
            let Some(name) = self.exposed_name_by_qualified.get(&entry.qualified_name) else {
                continue;
            };
            if let Some(binding) = self
                .exposed_name_map
                .get_mut(name)
                .filter(|binding| binding.approval_mode == ApprovalMode::PolicyOnly)
            {
                binding.approval_mode = mode;
            }
        }
    }

    pub fn is_internal_server_label(&self, server_label: &str) -> bool {
        self.all_mcp_servers.iter().any(|binding| {
            binding.label == server_label && self.is_internal_server_key(&binding.server_key)
        })
    }

    /// True if the label is internal and not built-in routed. Use it across response redaction
    /// paths so internal filtering stays consistent.
    pub fn is_internal_non_builtin_server_label(&self, server_label: &str) -> bool {
        self.internal_non_builtin_server_labels
            .contains(server_label)
    }

    pub fn is_internal_tool(&self, tool_name: &str) -> bool {
        self.exposed_name_map
            .get(tool_name)
            .is_some_and(|binding| self.is_internal_server_key(&binding.associated_server_key))
    }

    pub fn is_builtin_server_label(&self, server_label: &str) -> bool {
        self.all_mcp_servers.iter().any(|binding| {
            binding.label == server_label && self.builtin_server_keys.contains(&binding.server_key)
        })
    }

    pub fn is_builtin_tool(&self, tool_name: &str) -> bool {
        self.exposed_name_map
            .get(tool_name)
            .is_some_and(|binding| binding.is_builtin_routed)
    }

    pub fn is_internal_non_builtin_tool(&self, tool_name: &str) -> bool {
        self.is_internal_tool(tool_name) && !self.is_builtin_tool(tool_name)
    }

    fn is_internal_server_key(&self, server_key: &str) -> bool {
        self.internal_server_keys.contains(server_key)
    }

    /// The session filters the server's collected tools by the union of its allowlists for
    /// the model. One open binding skips this filter. See [`Self::list_tools_for_binding`].
    pub fn list_tools_for_server(&self, server_key: &str) -> Vec<ToolEntry> {
        self.mcp_tools
            .iter()
            .filter(|entry| Self::associated_server_key(entry) == server_key)
            .cloned()
            .collect()
    }

    /// The binding's [`McpServerBinding::list_error`] for the `mcp_list_tools` item.
    pub fn list_error_for_binding(&self, server_label: &str, server_key: &str) -> Option<String> {
        self.all_mcp_servers
            .iter()
            .find(|binding| binding.label == server_label && binding.server_key == server_key)
            .and_then(|binding| binding.list_error.clone())
    }

    /// Narrow [`Self::list_tools_for_server`] to this binding's own allowlist.
    pub fn list_tools_for_binding(&self, binding: &McpServerBinding) -> Vec<ToolEntry> {
        let allowed = binding.allowed_tools.as_deref().map(Self::allowlist);
        self.list_tools_for_server(&binding.server_key)
            .into_iter()
            .filter(|entry| {
                allowed
                    .as_ref()
                    .is_none_or(|allowed| Self::matches_allowed_tool_name(entry, allowed))
            })
            .collect()
    }

    /// The tools listed under `server_label` for `server_key`: the binding's
    /// own set when that label is bound, the server's tools otherwise.
    pub fn list_tools_for_label(&self, server_label: &str, server_key: &str) -> Vec<ToolEntry> {
        match self
            .all_mcp_servers
            .iter()
            .find(|b| b.label == server_label && b.server_key == server_key)
        {
            Some(binding) => self.list_tools_for_binding(binding),
            None => self.list_tools_for_server(server_key),
        }
    }

    pub fn qualified_name_for_exposed(&self, tool_name: &str) -> Option<QualifiedToolName> {
        let binding = self.exposed_name_map.get(tool_name)?;
        Some(QualifiedToolName::new(
            &binding.server_key,
            &binding.resolved_tool_name,
        ))
    }

    /// Hide an internal tool's function call unless the user declared that name as a function.
    pub fn should_hide_function_call_like(
        &self,
        name: &str,
        user_function_names: &HashSet<String>,
    ) -> bool {
        self.is_internal_tool(name) && !user_function_names.contains(name)
    }

    /// True when an `mcp_call`/`mcp_approval_request` item should be hidden.
    /// `name` is the tool name; `server_label` is the user-facing label.
    pub fn should_hide_mcp_call_like_by_label(&self, name: &str, server_label: &str) -> bool {
        let matches_internal_server = self.is_internal_non_builtin_server_label(server_label);
        if self.has_exposed_tool(name) {
            self.is_internal_non_builtin_tool(name)
        } else {
            matches_internal_server
        }
    }

    /// Like [`Self::should_hide_mcp_call_like_by_label`] for JSON filters that already checked
    /// whether the label belongs to an internal, non-builtin server.
    pub fn should_hide_mcp_call_like_by_server_flag(
        &self,
        name: &str,
        matches_internal_server: bool,
    ) -> bool {
        if self.has_exposed_tool(name) {
            self.is_internal_non_builtin_tool(name)
        } else {
            matches_internal_server
        }
    }

    /// Prefer the listing binding from `listed_by` over the fallback in `binding_for_entry`.
    fn build_exposed_function_tools(
        tools: &[ToolEntry],
        mcp_servers: &[McpServerBinding],
        builtin_tool_bindings: &HashSet<QualifiedToolName>,
        listed_by: &HashMap<QualifiedToolName, usize>,
    ) -> (
        HashMap<String, ExposedToolBinding>,
        HashMap<QualifiedToolName, String>,
    ) {
        let mut name_counts: HashMap<&str, usize> = HashMap::new();
        for entry in tools {
            *name_counts.entry(entry.tool_name()).or_insert(0) += 1;
        }

        let mut used_exposed_names: HashSet<String> = HashSet::with_capacity(tools.len());
        let mut name_suffixes: HashMap<String, usize> = HashMap::with_capacity(tools.len());
        let mut exposed_name_map: HashMap<String, ExposedToolBinding> =
            HashMap::with_capacity(tools.len());
        let mut exposed_name_by_qualified: HashMap<QualifiedToolName, String> =
            HashMap::with_capacity(tools.len());
        let bindings: Vec<LabelledAllowlist<'_>> = mcp_servers
            .iter()
            .map(|b| (b, b.allowed_tools.as_deref().map(Self::allowlist)))
            .collect();

        for entry in tools {
            let server_key = entry.server_key().to_string();
            let associated_server_key = Self::associated_server_key(entry);
            let binding_index = listed_by
                .get(&entry.qualified_name)
                .copied()
                .or_else(|| Self::binding_for_entry(entry, &bindings));
            let server_label = binding_index
                .and_then(|index| mcp_servers.get(index))
                .map_or(associated_server_key, |b| b.label.as_str())
                .to_string();
            let resolved_tool_name = entry.tool_name().to_string();
            let is_builtin_routed = Self::builtin_binding_for_entry(entry, builtin_tool_bindings);

            let base_exposed_name = if name_counts.get(entry.tool_name()).copied().unwrap_or(0) <= 1
            {
                resolved_tool_name.clone()
            } else {
                format!(
                    "mcp_{}_{}",
                    sanitize_tool_token(&server_label),
                    sanitize_tool_token(&resolved_tool_name)
                )
            };

            let suffix = name_suffixes.entry(base_exposed_name.clone()).or_insert(0);
            let mut exposed_name = if *suffix == 0 {
                base_exposed_name.clone()
            } else {
                format!("{base_exposed_name}_{suffix}")
            };
            while used_exposed_names.contains(&exposed_name) {
                *suffix += 1;
                exposed_name = format!("{base_exposed_name}_{suffix}");
            }
            used_exposed_names.insert(exposed_name.clone());

            exposed_name_by_qualified.insert(entry.qualified_name.clone(), exposed_name.clone());

            exposed_name_map.insert(
                exposed_name,
                ExposedToolBinding {
                    server_key,
                    associated_server_key: associated_server_key.to_string(),
                    server_label,
                    binding_index,
                    resolved_tool_name,
                    alias_target: entry.alias_target.as_ref().map(|a| a.target.clone()),
                    is_builtin_routed,
                    approval_mode: ApprovalMode::PolicyOnly,
                },
            );
        }

        (exposed_name_map, exposed_name_by_qualified)
    }

    /// `server_keys` must match `bindings` in order. Collect direct tools in that order.
    /// Pooled bindings use only their connection's listing for their credentials and tenant.
    /// For repeated keys, take each qualified name once. Pooled bindings take only names
    /// they allow and record their index in `listed_by`. Bindings without pool keys read each
    /// server once and add all remaining names. A lone binding needs no duplicate check.
    fn collect_visible_mcp_tools(
        orchestrator: &McpOrchestrator,
        bindings: &[McpServerBinding],
        server_keys: &[String],
    ) -> (Vec<ToolEntry>, HashMap<QualifiedToolName, usize>) {
        let bound_again: HashSet<&str> = if bindings.len() > 1 {
            let mut bound = HashSet::with_capacity(bindings.len());
            bindings
                .iter()
                .map(|binding| binding.server_key.as_str())
                .filter(|server_key| !bound.insert(*server_key))
                .collect()
        } else {
            HashSet::new()
        };
        let mut read_servers: HashSet<&str> = HashSet::new();
        let mut held: HashSet<QualifiedToolName> = HashSet::new();
        let mut listed_by: HashMap<QualifiedToolName, usize> = HashMap::new();
        let mut direct_tools: Vec<ToolEntry> = Vec::new();
        for (index, binding) in bindings.iter().enumerate() {
            let entries = match &binding.pool_key {
                Some(key) => orchestrator
                    .pooled_tools(key)
                    .map_or_else(Vec::new, |tools| tools.to_vec()),
                None if bound_again.contains(binding.server_key.as_str())
                    && !read_servers.insert(binding.server_key.as_str()) =>
                {
                    continue
                }
                None => {
                    orchestrator.list_tools_for_servers(std::slice::from_ref(&binding.server_key))
                }
            };
            if !bound_again.contains(binding.server_key.as_str()) {
                if direct_tools.is_empty() {
                    direct_tools = entries;
                } else {
                    direct_tools.extend(entries);
                }
            } else if binding.pool_key.is_some() {
                let allowed = binding.allowed_tools.as_deref().map(Self::allowlist);
                let taken = direct_tools.len();
                append_new_names(
                    &mut direct_tools,
                    &mut held,
                    entries.into_iter().filter(|entry| {
                        allowed
                            .as_ref()
                            .is_none_or(|allowed| Self::matches_allowed_tool_name(entry, allowed))
                    }),
                    |entry| entry.qualified_name.clone(),
                );
                listed_by.extend(
                    direct_tools[taken..]
                        .iter()
                        .map(|entry| (entry.qualified_name.clone(), index)),
                );
            } else {
                append_new_names(&mut direct_tools, &mut held, entries, |entry| {
                    entry.qualified_name.clone()
                });
            }
        }
        let server_key_set: HashSet<&str> = server_keys.iter().map(String::as_str).collect();

        let mut aliases_by_target: HashMap<QualifiedToolName, Vec<ToolEntry>> = HashMap::new();
        for alias_entry in orchestrator
            .tool_inventory()
            .list_by_category(ToolCategory::Alias)
        {
            let Some(target) = alias_entry
                .alias_target
                .as_ref()
                .map(|alias| alias.target.clone())
            else {
                continue;
            };
            if !server_key_set.contains(target.server_key()) {
                continue;
            }
            aliases_by_target
                .entry(target)
                .or_default()
                .push(alias_entry);
        }

        let mut visible_tools = Vec::with_capacity(
            direct_tools.len() + aliases_by_target.values().map(Vec::len).sum::<usize>(),
        );

        for direct_entry in direct_tools {
            if let Some(mut alias_entries) = aliases_by_target.remove(&direct_entry.qualified_name)
            {
                visible_tools.append(&mut alias_entries);
            } else {
                visible_tools.push(direct_entry);
            }
        }

        for (_, mut alias_entries) in aliases_by_target {
            visible_tools.append(&mut alias_entries);
        }

        (visible_tools, listed_by)
    }

    fn associated_server_key(entry: &ToolEntry) -> &str {
        entry
            .alias_target
            .as_ref()
            .map(|alias| alias.target.server_key())
            .unwrap_or_else(|| entry.server_key())
    }

    /// Use the first binding of the associated server that admits the tool, falling back
    /// to that server's first binding.
    fn binding_for_entry(entry: &ToolEntry, bindings: &[LabelledAllowlist<'_>]) -> Option<usize> {
        let key = Self::associated_server_key(entry);
        let mut of_server = bindings
            .iter()
            .enumerate()
            .filter(|(_, (b, _))| b.server_key == key)
            .peekable();
        let first = of_server.peek().map(|(index, _)| *index);
        of_server
            .find(|(_, (_, allowed))| {
                allowed
                    .as_ref()
                    .is_none_or(|allowed| Self::matches_allowed_tool_name(entry, allowed))
            })
            .map(|(index, _)| index)
            .or(first)
    }

    fn allowlist(tools: &[String]) -> HashSet<&str> {
        tools
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect()
    }

    fn matches_allowed_tool_name(entry: &ToolEntry, allowed: &HashSet<&str>) -> bool {
        allowed.contains(entry.tool_name())
            || entry
                .alias_target
                .as_ref()
                .is_some_and(|alias| allowed.contains(alias.target.tool_name()))
    }

    fn builtin_tool_bindings(orchestrator: &McpOrchestrator) -> HashSet<QualifiedToolName> {
        BuiltinToolType::all()
            .into_iter()
            .filter_map(|builtin_type| orchestrator.find_builtin_server(builtin_type))
            .map(|(server_key, tool_name)| QualifiedToolName::new(server_key, tool_name))
            .collect()
    }

    fn builtin_binding_for_entry(
        entry: &ToolEntry,
        builtin_tool_bindings: &HashSet<QualifiedToolName>,
    ) -> bool {
        let target = entry
            .alias_target
            .as_ref()
            .map(|alias| &alias.target)
            .unwrap_or(&entry.qualified_name);
        builtin_tool_bindings.contains(target)
    }

    fn request_ctx_for(&self, approval_mode: ApprovalMode) -> McpRequestContext<'a> {
        self.orchestrator.create_request_context_with_headers(
            self.request_id.clone(),
            self.tenant_ctx.clone(),
            approval_mode,
            self.forwarded_headers.clone(),
        )
    }
}

fn sanitize_tool_token(input: &str) -> String {
    let mut out = String::with_capacity(input.len().max(1));
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let out = out.trim_matches('_');
    if out.is_empty() {
        "tool".to_string()
    } else {
        out.to_string()
    }
}

/// Append the first entry per new name in order, adding it to `held` in one lookup per entry.
fn append_new_names<T, K: Eq + Hash>(
    tools: &mut Vec<T>,
    held: &mut HashSet<K>,
    entries: impl IntoIterator<Item = T>,
    name: impl Fn(&T) -> K,
) {
    tools.extend(entries.into_iter().filter(|entry| held.insert(name(entry))));
}

#[cfg(test)]
#[path = "../../tests/unit/core/session/tests.rs"]
mod tests;
