use std::{any::Any, collections::HashMap, fmt, sync::Arc, time::Instant};

use async_trait::async_trait;
use axum::{http::HeaderMap, response::Response};
use openai_protocol::{messages::CreateMessageRequest, profile::ProviderProfile};
use tracing::{error, info};

use super::{
    context::{RequestContext, RouterContext},
    mcp, non_streaming, streaming, worker,
};
use crate::{
    error::{bad_gateway, service_unavailable},
    header_utils, known, mcp_utils,
    metrics::metrics_labels,
    tenant::TenantRequestMeta,
    worker::{ExternalWorker, ExternalWorkerModel, SelectWorkerRequest},
    ExternalContext, ExternalRouter,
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

    fn select_request<'a>(
        headers: Option<&'a HeaderMap>,
        model_id: &'a str,
    ) -> SelectWorkerRequest<'a> {
        SelectWorkerRequest {
            model_id,
            headers,
            router: Some(known::ANTHROPIC),
            ..Default::default()
        }
    }

    fn profile_for_worker_model(
        model_id: &str,
        resolved: &ExternalWorkerModel,
    ) -> Result<ProviderProfile, Response> {
        let canonical = match resolved {
            ExternalWorkerModel::Card(id) => (id.as_str() != model_id).then_some(id.as_str()),
            ExternalWorkerModel::Wildcard => None,
            ExternalWorkerModel::Unsupported => {
                return Err(service_unavailable(
                    "service_unavailable",
                    format!("Selected worker no longer serves model '{model_id}'"),
                ));
            }
        };
        Ok(ProviderProfile::for_resolved_model(model_id, canonical)
            .effective_dispatch_profile(model_id, canonical))
    }

    async fn select_checked_worker(
        &self,
        select_req: &SelectWorkerRequest<'_>,
    ) -> Result<
        (
            Arc<dyn ExternalWorker>,
            ExternalWorkerModel,
            ProviderProfile,
        ),
        Response,
    > {
        let worker = self.router_ctx.workers.select(select_req).await?;
        if !self
            .router_ctx
            .workers
            .is_still_eligible(worker.as_ref(), select_req, false)
        {
            return Err(service_unavailable(
                "service_unavailable",
                format!(
                    "Selected worker is no longer eligible for model '{}'",
                    select_req.model_id
                ),
            ));
        }
        let resolved = worker.resolve_model(select_req.model_id);
        let profile = Self::profile_for_worker_model(select_req.model_id, &resolved)?;
        Ok((worker, resolved, profile))
    }

    fn record_validation_failure(model_id: &str, is_streaming: bool, start: Instant) {
        worker::record_router_request(model_id, is_streaming);
        worker::record_failure_metrics(
            model_id,
            start,
            metrics_labels::ERROR_VALIDATION,
            metrics_labels::REASON_INVALID_REQUEST,
        );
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
        let select_req = Self::select_request(headers, model_id);

        let (preflight, mcp_servers) =
            if header_utils::is_smg_mcp_enabled(headers) && request.has_mcp_toolset() {
                // Only requests exceeding Generic bounds can fail post-selection validation; skip
                // preflight for normal requests so MCP setup runs a single selection.
                let preflight = if ProviderProfile::Generic
                    .validate_resolved_messages(&request)
                    .is_err()
                {
                    let (worker, resolved, profile) =
                        match self.select_checked_worker(&select_req).await {
                            Ok(selected) => selected,
                            Err(resp) => return resp,
                        };
                    if let Err(err) = profile.validate_resolved_messages(&request) {
                        Self::record_validation_failure(model_id, is_streaming, start);
                        return openai_protocol::validated::validation_error_response(&err);
                    }
                    Some((worker, resolved, profile))
                } else {
                    None
                };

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
                (preflight, Some(servers))
            } else {
                (None, None)
            };

        let (selected_worker, provider) = match preflight {
            Some((worker, prev_resolved, prev_profile))
                if self.router_ctx.workers.is_still_eligible(
                    worker.as_ref(),
                    &select_req,
                    true,
                ) && worker.resolve_model(model_id) == prev_resolved =>
            {
                (worker, prev_profile)
            }
            _ => match self.select_checked_worker(&select_req).await {
                Ok((worker, _, profile)) => (worker, profile),
                Err(resp) => return resp,
            },
        };

        if let Err(err) = provider.prepare_resolved_messages(&mut request) {
            Self::record_validation_failure(model_id, is_streaming, start);
            return openai_protocol::validated::validation_error_response(&err);
        }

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
