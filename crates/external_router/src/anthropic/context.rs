use std::{sync::Arc, time::Duration};

use axum::http::HeaderMap;
use openai_protocol::messages::CreateMessageRequest;
use smg_mcp::{McpOrchestrator, McpServerBinding};

use crate::{
    openai_bridge::FormatRegistry,
    tenant::TenantRequestMeta,
    worker::{ExternalWorker, WorkerSource},
};

#[derive(Clone)]
pub(crate) struct RouterContext {
    pub mcp_orchestrator: Arc<McpOrchestrator>,
    pub mcp_format_registry: FormatRegistry,
    pub workers: Arc<dyn WorkerSource>,
    pub request_timeout: Duration,
}

pub(crate) struct RequestContext {
    pub request: CreateMessageRequest,
    pub headers: Option<HeaderMap>,
    pub model_id: String,
    #[expect(
        dead_code,
        reason = "tenant-scoped Anthropic consumers land after the shared serving-path plumbing"
    )]
    pub tenant_request_meta: TenantRequestMeta,
    pub mcp_servers: Option<Vec<McpServerBinding>>,
    /// Worker selected once in `route_messages`, reused for all iterations.
    pub worker: Arc<dyn ExternalWorker>,
}
