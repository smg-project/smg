use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use axum::{http::StatusCode, response::Response};
use openai_protocol::responses::{McpAllowedTools, ResponseTool, ResponsesRequest};
use serde_json::{json, Value};
use smg_mcp::{
    BuiltinToolType, McpError, McpOrchestrator, McpServerBinding, McpServerConfig, McpTransport,
};
use tracing::{debug, warn};
use url::Url;

use crate::{
    error,
    openai_bridge::{
        self, apply_hosted_tool_overrides, extract_hosted_tool_overrides, FormatRegistry,
        ResponseFormat,
    },
    worker::{
        backslash_hides_userinfo, redact_http_urls_in_text, redact_urls_in_text, redacted_url,
    },
};

/// Default maximum tool loop iterations (safety limit).
pub const DEFAULT_MAX_ITERATIONS: usize = 10;

/// `None` means no restriction. Any explicit `read_only` exposes no tools: without `readOnlyHint`
/// filtering, the names alone could expose tools the caller excluded.
pub fn project_allowed_tools(value: Option<&McpAllowedTools>) -> Option<Vec<String>> {
    value.and_then(|at| match at {
        McpAllowedTools::List(names) => Some(names.clone()),
        McpAllowedTools::Filter(filter) => match (&filter.tool_names, &filter.read_only) {
            (_, Some(_)) => Some(Vec::new()),
            (Some(names), None) => Some(names.clone()),
            (None, None) => None,
        },
    })
}

/// An MCP server that a request names, as input to [`connect_mcp_servers`].
pub struct McpServerInput {
    pub label: String,
    pub url: Option<String>,
    pub authorization: Option<String>,
    pub headers: HashMap<String, String>,
    pub allowed_tools: Option<Vec<String>>,
}

fn is_http_server_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

fn has_sse_segments(parsed: &Url) -> bool {
    parsed
        .path_segments()
        .is_some_and(|mut segments| segments.any(|segment| segment == "sse"))
}

/// A `server_url` that `connect_mcp_servers` dials: valid HTTP(S) without hidden userinfo or SSE.
fn dials_server_url(url: &str) -> bool {
    is_http_server_url(url)
        && !backslash_hides_userinfo(url)
        && Url::parse(url).is_ok_and(|parsed| !has_sse_segments(&parsed))
}

/// Connect each input's HTTP(S) URL, or bind a connected server by label when the URL is absent,
/// and return the bindings that succeeded.
pub async fn connect_mcp_servers(
    mcp_orchestrator: &Arc<McpOrchestrator>,
    format_registry: &FormatRegistry,
    inputs: &[McpServerInput],
) -> Vec<McpServerBinding> {
    let mut mcp_servers: Vec<McpServerBinding> = Vec::new();

    for input in inputs {
        if let Some(server_url) = input
            .url
            .as_ref()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            if !is_http_server_url(server_url) {
                let masked_url = redact_server_url(server_url);
                warn!(
                    label = %redact_skip_label(&input.label, server_url, &masked_url),
                    "Ignoring MCP server_url with unsupported scheme: {}",
                    masked_url
                );
                continue;
            }
            if backslash_hides_userinfo(server_url) {
                warn!(
                    label = %redact_skip_label(&input.label, server_url, "<redacted-url>"),
                    "Ignoring MCP server_url with a backslash before '@' in its authority: <redacted-url>"
                );
                continue;
            }

            let Ok(parsed_url) = Url::parse(server_url) else {
                let masked_url = redact_server_url(server_url);
                warn!(
                    label = %redact_skip_label(&input.label, server_url, &masked_url),
                    "Ignoring malformed MCP server_url: {}",
                    masked_url
                );
                continue;
            };

            let token = input.authorization.clone();
            let headers = input.headers.clone();
            let server_url = server_url.to_string();

            let transport = if has_sse_segments(&parsed_url) {
                McpTransport::Sse {
                    url: server_url,
                    token,
                    headers,
                }
            } else {
                McpTransport::Streamable {
                    url: server_url,
                    token,
                    headers,
                }
            };

            let server_config = McpServerConfig {
                name: input.label.clone(),
                transport,
                proxy: None,
                required: false,
                tools: None,
                builtin_type: None,
                builtin_tool_name: None,
                internal: false,
            };

            let server_key = McpOrchestrator::server_key(&server_config);

            match openai_bridge::connect_dynamic_server(
                mcp_orchestrator,
                format_registry,
                server_config,
            )
            .await
            {
                Ok(connected) => {
                    // Labels for the same server share its pooled client but list tools separately.
                    if !mcp_servers
                        .iter()
                        .any(|b| b.server_key == server_key && b.label == input.label)
                    {
                        mcp_servers.push(McpServerBinding {
                            label: input.label.clone(),
                            server_key,
                            allowed_tools: input.allowed_tools.clone(),
                            list_error: connected.list_error,
                            pool_key: Some(connected.pool_key),
                        });
                    }
                }
                Err(err) => {
                    let masked_key = redact_server_url(&server_key);
                    let shown_label = redact_skip_label(&input.label, &server_key, &masked_key);
                    warn!(
                        "Failed to connect MCP server {}: {}",
                        masked_key,
                        format_connect_error(&err, &input.label, &shown_label)
                    );
                }
            }
        }
        // Skip unknown labels without losing other bindings. If none bind,
        // `ensure_request_mcp_routing` handles the missing connection.
        else if !mcp_orchestrator.has_static_server(&input.label) {
            warn!(
                "Ignoring MCP tool '{}': no server_url and no connected MCP server of that name",
                redact_label(&input.label)
            );
        } else if !mcp_servers.iter().any(|b| b.server_key == input.label) {
            mcp_servers.push(McpServerBinding {
                label: input.label.clone(),
                server_key: input.label.clone(),
                allowed_tools: input.allowed_tools.clone(),
                list_error: mcp_orchestrator.list_error_for_server(&input.label),
                pool_key: None,
            });
        }
    }

    mcp_servers
}

fn trim_label(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || c.is_ascii_control())
}

fn redact_label(label: &str) -> Cow<'_, str> {
    match redact_http_urls_in_text(trim_label(label)) {
        Cow::Owned(masked) => Cow::Owned(masked),
        Cow::Borrowed(_) => Cow::Borrowed(label),
    }
}

fn redact_server_url(url: &str) -> Cow<'_, str> {
    let before_query = url.split(['?', '#']).next().unwrap_or(url);
    if before_query.contains(['\t', '\r', '\n']) && before_query.contains('@') {
        return Cow::Owned("<redacted-url>".to_string());
    }
    match redacted_url(url) {
        Cow::Borrowed(masked) => redact_http_urls_in_text(masked),
        Cow::Owned(masked) => Cow::Owned(redact_http_urls_in_text(&masked).into_owned()),
    }
}

fn redact_error_text(text: &str) -> Cow<'_, str> {
    match redact_urls_in_text(text) {
        Cow::Borrowed(text) => redact_http_urls_in_text(text),
        Cow::Owned(masked) => Cow::Owned(redact_http_urls_in_text(&masked).into_owned()),
    }
}

fn redact_skip_label<'a>(label: &'a str, server_url: &str, masked_url: &'a str) -> Cow<'a, str> {
    let trimmed_url = trim_label(server_url);
    if label == server_url || (!trimmed_url.is_empty() && trim_label(label) == trimmed_url) {
        Cow::Borrowed(masked_url)
    } else {
        redact_label(label)
    }
}

fn format_connect_error(err: &McpError, label: &str, shown_label: &str) -> String {
    const HTTP_STATUS: &str = "unexpected server response: ";
    const JSON_RPC: &str = "JSON-RPC error: ";
    const MARKERS: [&str; 11] = [
        HTTP_STATUS,
        JSON_RPC,
        "Unexpected content type",
        "expect initialized response",
        "expect initialized result",
        "conflict initialized response id",
        "uncorrelated error response",
        "no compatible protocol version",
        "Deserialize error",
        "SSE error",
        "Session re-initialization failed",
    ];
    if let McpError::ConnectionFailed(detail) = err {
        if let Some((at, marker)) = MARKERS
            .into_iter()
            .filter_map(|marker| detail.find(marker).map(|at| (at, marker)))
            .min_by_key(|&(at, _)| at)
        {
            return match marker {
                HTTP_STATUS => {
                    let rest = &detail[at + marker.len()..];
                    let status = rest.strip_prefix("HTTP ").and_then(|s| {
                        let d = s.get(..3)?;
                        let exact = d.bytes().all(|b| b.is_ascii_digit())
                            && !s.as_bytes().get(3).is_some_and(u8::is_ascii_digit);
                        exact.then(|| d.parse().ok().and_then(|c| StatusCode::from_u16(c).ok()))?
                    });
                    let prefix = redact_error_text(&detail[..at]);
                    match status {
                        Some(s) => format!(
                            "Connection failed: {prefix}unexpected server response: HTTP {s}"
                        ),
                        None => format!("Connection failed: {prefix}unexpected server response"),
                    }
                }
                JSON_RPC => {
                    let rest = &detail[at + marker.len()..];
                    let prefix = redact_error_text(&detail[..at]);
                    match rest
                        .split_once(':')
                        .and_then(|(c, _)| c.trim().parse::<i64>().ok())
                    {
                        Some(code) => format!("Connection failed: {prefix}JSON-RPC error {code}"),
                        None => format!("Connection failed: {prefix}JSON-RPC error"),
                    }
                }
                _ => {
                    let kept = redact_error_text(&detail[..at + marker.len()]);
                    format!("Connection failed: {kept}")
                }
            };
        }
    }
    if let McpError::Transport(detail) = err {
        if let Some(rest) = detail
            .strip_prefix("server '")
            .and_then(|s| s.strip_prefix(label))
            .and_then(|s| s.strip_prefix("':"))
        {
            return format!(
                "Transport error: server '{}':{}",
                shown_label,
                redact_error_text(rest)
            );
        }
    }
    redact_error_text(&err.to_string()).into_owned()
}

/// A built-in tool's configured MCP target and output format.
#[derive(Debug, Clone)]
pub struct BuiltinToolRouting {
    pub builtin_type: BuiltinToolType,
    pub server_name: String,
    pub tool_name: String,
    pub response_format: ResponseFormat,
}

/// Return routes only for requested built-ins with a configured MCP server.
pub fn collect_builtin_routing(
    mcp_orchestrator: &Arc<McpOrchestrator>,
    format_registry: &FormatRegistry,
    tools: Option<&[ResponseTool]>,
) -> Vec<BuiltinToolRouting> {
    let Some(tools) = tools else {
        return Vec::new();
    };

    let mut routing = Vec::new();

    for tool in tools {
        let Some(builtin_type) = openai_bridge::builtin_type_for_response_tool(tool) else {
            continue;
        };

        if let Some((server_name, tool_name)) = mcp_orchestrator.find_builtin_server(builtin_type) {
            debug!(
                builtin_type = ?builtin_type,
                server = %server_name,
                tool = %tool_name,
                "Found MCP server for built-in tool type"
            );

            let response_format = format_registry.lookup_by_names(&server_name, &tool_name);

            routing.push(BuiltinToolRouting {
                builtin_type,
                server_name,
                tool_name,
                response_format,
            });
        } else {
            warn!(
                builtin_type = %builtin_type,
                "Request includes built-in tool but no MCP server is configured for it"
            );
        }
    }

    routing
}

pub fn extract_builtin_types(tools: &[ResponseTool]) -> Vec<BuiltinToolType> {
    tools
        .iter()
        .filter_map(openai_bridge::builtin_type_for_response_tool)
        .collect()
}

/// Uses [`extract_builtin_types`] to keep this check in sync with routing as built-in types change.
pub fn request_uses_mcp_routing(tools: &[ResponseTool]) -> bool {
    tools.iter().any(|t| matches!(t, ResponseTool::Mcp(_)))
        || !extract_builtin_types(tools).is_empty()
}

/// The gateway handles explicit MCP tools and built-ins with a configured server.
/// A built-in without a configured server does not trigger MCP routing.
pub fn is_gateway_managed(orchestrator: &McpOrchestrator, tool: &ResponseTool) -> bool {
    matches!(tool, ResponseTool::Mcp(_))
        || openai_bridge::builtin_type_for_response_tool(tool)
            .is_some_and(|kind| orchestrator.find_builtin_server(kind).is_some())
}

/// Function names the request declares itself; a namespace member is `namespace.name`.
pub fn collect_user_function_names(request: &ResponsesRequest) -> HashSet<String> {
    request
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .flat_map(|tool| match tool {
            ResponseTool::Function(function_tool) => vec![function_tool.function.name.clone()],
            ResponseTool::Namespace(namespace) => namespace
                .tools
                .iter()
                .filter_map(|member| {
                    if let openai_protocol::responses::NamespaceTool::Function(ft) = member {
                        Some(format!("{}.{}", namespace.name, ft.function.name))
                    } else {
                        None
                    }
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect()
}

/// Bind the servers of `inputs` plus the configured server of each type in `builtin_types`; `None`
/// when nothing is bound.
pub async fn ensure_mcp_servers(
    orchestrator: &Arc<McpOrchestrator>,
    format_registry: &FormatRegistry,
    inputs: &[McpServerInput],
    builtin_types: &[BuiltinToolType],
) -> Option<Vec<McpServerBinding>> {
    let mut mcp_servers = connect_mcp_servers(orchestrator, format_registry, inputs).await;

    for &builtin_type in builtin_types {
        if let Some((server_name, tool_name)) = orchestrator.find_builtin_server(builtin_type) {
            debug!(
                builtin_type = ?builtin_type,
                server = %server_name,
                tool = %tool_name,
                "Adding static server for built-in tool routing"
            );
            if !mcp_servers.iter().any(|b| b.server_key == server_name) {
                let list_error = orchestrator.list_error_for_server(&server_name);
                mcp_servers.push(McpServerBinding {
                    label: server_name.clone(),
                    server_key: server_name,
                    allowed_tools: None,
                    list_error,
                    pool_key: None,
                });
            }
        } else {
            warn!(
                builtin_type = %builtin_type,
                "Request includes built-in tool but no MCP server is configured for it"
            );
        }
    }

    if mcp_servers.is_empty() {
        None
    } else {
        Some(mcp_servers)
    }
}

/// Bind the MCP servers and built-in tool servers that Responses `tools` need, via
/// [`ensure_mcp_servers`]; `None` when nothing is bound.
pub async fn ensure_request_mcp_client(
    mcp_orchestrator: &Arc<McpOrchestrator>,
    format_registry: &FormatRegistry,
    tools: &[ResponseTool],
) -> Option<Vec<McpServerBinding>> {
    let inputs: Vec<McpServerInput> = tools
        .iter()
        .filter_map(|tool| match tool {
            ResponseTool::Mcp(mcp) => Some(McpServerInput {
                label: mcp.server_label.clone(),
                url: mcp.server_url.clone(),
                authorization: mcp.authorization.clone(),
                headers: mcp.headers.clone().unwrap_or_default(),
                allowed_tools: project_allowed_tools(mcp.allowed_tools.as_ref()),
            }),
            _ => None,
        })
        .collect();

    let builtin_types = extract_builtin_types(tools);

    ensure_mcp_servers(mcp_orchestrator, format_registry, &inputs, &builtin_types).await
}

/// A gateway-managed tool must allow the `direct` caller, else 400; no binding with an `mcp` tool
/// fails before forwarding (424). `Ok(None)` means no MCP server was bound.
pub async fn ensure_request_mcp_routing(
    mcp_orchestrator: &Arc<McpOrchestrator>,
    format_registry: &FormatRegistry,
    tools: &[ResponseTool],
) -> Result<Option<Vec<McpServerBinding>>, Response> {
    for (idx, tool) in tools.iter().enumerate() {
        if tool.allows_direct_calls() {
            continue;
        }
        if is_gateway_managed(mcp_orchestrator, tool) {
            return Err(error::bad_request(
                "tool_not_supported",
                format!(
                    "Invalid 'tools[{idx}].allowed_callers': gateway-managed tools must allow the 'direct' caller."
                ),
            ));
        }
    }
    match ensure_request_mcp_client(mcp_orchestrator, format_registry, tools).await {
        Some(servers) => Ok(Some(servers)),
        None if tools
            .iter()
            .any(|tool| matches!(tool, ResponseTool::Mcp(_))) =>
        {
            warn!("Failed to connect to MCP servers: the request names an mcp tool and none bound");
            let mut resp = error::failed_dependency(
                "connect_mcp_server_failed",
                "Failed to connect to MCP servers. Check server_url and authorization, or that \
                 a server_label without server_url names a configured server.",
            );
            let dependency_failure = tools.iter().any(|t| {
                matches!(t, ResponseTool::Mcp(m) if m
                .server_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map_or_else(
                    || mcp_orchestrator.has_configured_static_server(&m.server_label),
                    dials_server_url,
                ))
            });
            if !dependency_failure {
                error::mark_client_fault(&mut resp);
            }
            Err(resp)
        }
        None => Ok(None),
    }
}

fn inject_user_into_hosted_args(
    arguments: &mut Value,
    response_format: ResponseFormat,
    user: Option<&str>,
) {
    if response_format.to_builtin_tool_type().is_none() {
        return;
    }
    let Some(user_value) = user.filter(|u| !u.is_empty()) else {
        return;
    };
    let Value::Object(args_map) = arguments else {
        return;
    };
    // The model may emit null for an unset parameter in a synthesized tool schema.
    if let Some(existing) = args_map.get("user") {
        if !existing.is_null() {
            debug!(
                "Hosted-tool dispatch args already include a non-null 'user'; \
                 preserving model-supplied value over request-level identifier"
            );
            return;
        }
    }
    args_map.insert("user".to_string(), json!(user_value));
}

/// Leave `Passthrough` tools alone: caller-defined schemas may reject an extra `user` field.
pub fn prepare_hosted_dispatch_args(
    arguments: &mut Value,
    response_format: ResponseFormat,
    request_tools: &[ResponseTool],
    request_user: Option<&str>,
) {
    if let Some(kind) = response_format.to_builtin_tool_type() {
        if let Some(overrides) = extract_hosted_tool_overrides(request_tools, kind) {
            apply_hosted_tool_overrides(arguments, &overrides);
        }
    }
    inject_user_into_hosted_args(arguments, response_format, request_user);
}

#[cfg(test)]
#[path = "../tests/unit/mcp_utils/tests.rs"]
mod tests;
