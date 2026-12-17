//! HTTP proxy configuration for MCP connections.

use super::config::{McpProxyConfig, McpServerConfig};
use crate::error::{McpError, McpResult};

/// See [`McpServerConfig::proxy`] for precedence. If neither proxy is set, `None` leaves
/// the client to use reqwest's environment proxies, if any.
pub(crate) fn resolve_proxy_config<'a>(
    server_config: &'a McpServerConfig,
    global_proxy: Option<&'a McpProxyConfig>,
) -> Option<&'a McpProxyConfig> {
    if server_config.proxy.is_some() {
        server_config.proxy.as_ref()
    } else {
        global_proxy
    }
}

fn configured(
    made: reqwest::Result<reqwest::Proxy>,
    scheme: &str,
    proxy_cfg: &McpProxyConfig,
) -> McpResult<reqwest::Proxy> {
    let mut proxy = made.map_err(|e| McpError::Config(format!("Invalid {scheme} proxy: {e}")))?;
    if let Some(ref no_proxy) = proxy_cfg.no_proxy {
        proxy = proxy.no_proxy(reqwest::NoProxy::from_string(no_proxy));
    }
    if let (Some(ref username), Some(ref password)) = (&proxy_cfg.username, &proxy_cfg.password) {
        proxy = proxy.basic_auth(username, password);
    }
    Ok(proxy)
}

/// Leave the builder open for further settings such as auth headers.
/// Proxy construction errors become `McpError::Config` naming the scheme.
pub(super) fn apply_proxy_to_builder(
    mut builder: reqwest::ClientBuilder,
    proxy_cfg: &McpProxyConfig,
) -> McpResult<reqwest::ClientBuilder> {
    if let Some(ref http_proxy) = proxy_cfg.http {
        builder = builder.proxy(configured(
            reqwest::Proxy::http(http_proxy),
            "HTTP",
            proxy_cfg,
        )?);
    }

    if let Some(ref https_proxy) = proxy_cfg.https {
        builder = builder.proxy(configured(
            reqwest::Proxy::https(https_proxy),
            "HTTPS",
            proxy_cfg,
        )?);
    }

    Ok(builder)
}

#[cfg(test)]
#[path = "../../tests/unit/core/proxy/tests.rs"]
mod tests;
