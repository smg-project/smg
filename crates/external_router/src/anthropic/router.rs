use std::{any::Any, collections::HashMap, fmt, time::Instant};

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use openai_protocol::{messages::CreateMessageRequest, profile::ProviderProfile};
use tracing::{error, info};

use super::{
    context::{RequestContext, RouterContext},
    mcp, non_streaming, streaming, worker,
};
use crate::{
    error::bad_gateway, header_utils, known, mcp_utils, metrics::metrics_labels,
    tenant::TenantRequestMeta, worker::SelectWorkerRequest, ExternalContext, ExternalRouter,
};

/// Router for Anthropic-specific APIs.
pub struct AnthropicRouter {
    router_ctx: RouterContext,
}

impl fmt::Debug for AnthropicRouter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicRouter")
            .field("request_timeout", &self.router_ctx.request_timeout)
            .finish()
    }
}

impl AnthropicRouter {
    pub fn new(ctx: &ExternalContext) -> Result<Self, String> {
        let router_ctx = RouterContext {
            mcp_orchestrator: ctx.mcp_orchestrator("Anthropic")?,
            mcp_format_registry: ctx.mcp_formats.clone(),
            workers: ctx.workers.clone(),
            request_timeout: ctx.request_timeout,
        };

        Ok(Self { router_ctx })
    }
}

#[async_trait]
impl ExternalRouter for AnthropicRouter {
    fn as_any(&self) -> &dyn Any {
        self
    }

    async fn route_messages(
        &self,
        headers: Option<&HeaderMap>,
        tenant_meta: &TenantRequestMeta,
        body: CreateMessageRequest,
        model_id: &str,
    ) -> Response {
        let mut request = body;
        let headers_owned = headers.cloned();
        let start = Instant::now();
        let is_streaming = request.stream.unwrap_or(false);

        let selected_worker = match self
            .router_ctx
            .workers
            .select(&SelectWorkerRequest {
                model_id,
                headers,
                router: Some(known::ANTHROPIC),
                ..Default::default()
            })
            .await
        {
            Ok(w) => w,
            Err(resp) => return resp,
        };

        let served = selected_worker.canonical_model_id(model_id);
        let canonical = served.as_deref().filter(|id| *id != model_id);
        let provider = ProviderProfile::for_resolved_model(model_id, canonical)
            .effective_dispatch_profile(model_id, canonical);
        let betas = header_utils::messages_betas(headers);
        if let Err(err) =
            provider.prepare_resolved_messages(&mut request, model_id, canonical, betas)
        {
            worker::record_router_request(model_id, is_streaming);
            worker::record_failure_metrics(
                model_id,
                start,
                metrics_labels::ERROR_VALIDATION,
                metrics_labels::REASON_INVALID_REQUEST,
            );
            return openai_protocol::validated::validation_error_response(&err);
        }

        let mcp_servers = if header_utils::is_smg_mcp_enabled(headers) && request.has_mcp_toolset()
        {
            let toolset_allowed = mcp::collect_allowed_tools_per_server(request.tools.as_ref());

            let inputs: Vec<mcp_utils::McpServerInput> = request
                .mcp_server_configs()
                .unwrap_or_default()
                .iter()
                .map(|server| mcp_utils::McpServerInput {
                    label: server.name.clone(),
                    url: Some(server.url.clone()),
                    authorization: server.authorization_token.clone(),
                    headers: HashMap::new(),
                    allowed_tools: toolset_allowed.get(&server.name).and_then(|v| v.clone()),
                })
                .collect();

            let Some(servers) = mcp_utils::ensure_mcp_servers(
                &self.router_ctx.mcp_orchestrator,
                &self.router_ctx.mcp_format_registry,
                &inputs,
                &[],
            )
            .await
            else {
                error!("Failed to connect to any MCP servers");
                return bad_gateway(
                    "mcp_connection_failed",
                    "Failed to connect to MCP servers. Check server URLs and authorization.",
                );
            };
            info!(
                server_count = servers.len(),
                "MCP: connected to MCP servers"
            );
            Some(servers)
        } else {
            None
        };

        info!(
            model = %model_id,
            streaming = %is_streaming,
            mcp = %mcp_servers.is_some(),
            "Processing Messages API request"
        );

        let req_ctx = RequestContext {
            request,
            headers: headers_owned,
            model_id: model_id.to_string(),
            tenant_request_meta: tenant_meta.clone(),
            mcp_servers,
            worker: selected_worker,
        };

        if is_streaming {
            streaming::execute(&self.router_ctx, req_ctx).await
        } else {
            non_streaming::execute(&self.router_ctx, req_ctx).await
        }
    }

    fn router_type(&self) -> &'static str {
        "anthropic"
    }
}

#[cfg(test)]
#[path = "../../tests/unit/anthropic/router/tests.rs"]
mod tests;
