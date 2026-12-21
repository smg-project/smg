//! Use these instead of calling the orchestrator's connect directly; forgetting
//! `populate_from_server_config` silently downgrades hosted-tool dispatch to `mcp_call`.

use smg_mcp::{ConnectedServer, McpOrchestrator, McpResult, McpServerConfig};

use super::FormatRegistry;

pub async fn connect_static_server(
    orchestrator: &McpOrchestrator,
    registry: &FormatRegistry,
    config: &McpServerConfig,
) -> McpResult<()> {
    orchestrator.connect_static_server(config).await?;
    registry.populate_from_server_config(config);
    Ok(())
}

/// Connect a dynamic MCP server and record its tools' formats in `registry`; returns the server's
/// assigned key and the outcome of its tool listing.
pub async fn connect_dynamic_server(
    orchestrator: &McpOrchestrator,
    registry: &FormatRegistry,
    config: McpServerConfig,
) -> McpResult<ConnectedServer> {
    let connected = orchestrator.connect_dynamic_server(config.clone()).await?;
    registry.populate_from_server_config(&config);
    Ok(connected)
}
