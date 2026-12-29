use std::{borrow::Cow, collections::HashMap, sync::Arc};

use parking_lot::RwLock;
#[expect(
    deprecated,
    reason = "MCP deprecated server-to-client logging (SEP-2577); servers on the earlier protocol versions still send it, so the handler keeps forwarding it until the type goes"
)]
use rmcp::model::{LoggingLevel, LoggingMessageNotificationParam};
use rmcp::{
    model::{
        CancelledNotificationParam, ClientConfig, ElicitRequestParams, ElicitResult,
        ElicitationAction, ProgressNotificationParam, RequestId, ResourceUpdatedNotificationParam,
    },
    service::{NotificationContext, RequestContext},
    ClientHandler, RoleClient,
};
use tokio::sync::mpsc;
use tracing::{debug, enabled, error, info, warn, Level};

use crate::{
    approval::{ApprovalManager, ApprovalMode, ApprovalOutcome, ApprovalParams},
    tenant::TenantContext,
};

/// Request to refresh server inventory.
#[derive(Debug, Clone)]
pub struct RefreshRequest {
    pub server_key: String,
}

/// Per-request context set before tool execution, cleared after.
#[derive(Debug, Clone)]
pub struct HandlerRequestContext {
    pub request_id: String,
    pub approval_mode: ApprovalMode,
    pub tenant_ctx: TenantContext,
    pub forwarded_headers: HashMap<String, String>,
}

impl HandlerRequestContext {
    pub fn new(
        request_id: impl Into<String>,
        approval_mode: ApprovalMode,
        tenant_ctx: TenantContext,
        forwarded_headers: HashMap<String, String>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            approval_mode,
            tenant_ctx,
            forwarded_headers,
        }
    }
}

#[derive(Clone)]
pub struct SmgClientHandler {
    server_key: Arc<str>,
    approval_manager: Arc<ApprovalManager>,
    client_info: ClientConfig,
    request_ctx: Arc<RwLock<Option<HandlerRequestContext>>>,
    refresh_tx: Option<mpsc::Sender<RefreshRequest>>,
}

impl SmgClientHandler {
    pub fn new(server_key: impl AsRef<str>, approval_manager: Arc<ApprovalManager>) -> Self {
        let mut client_info = ClientConfig::default();
        client_info.client_info.name = "smg".to_string();
        client_info.client_info.version = env!("CARGO_PKG_VERSION").to_string();

        Self {
            server_key: Arc::from(server_key.as_ref()),
            approval_manager,
            client_info,
            request_ctx: Arc::new(RwLock::new(None)),
            refresh_tx: None,
        }
    }

    #[must_use]
    pub fn with_refresh_channel(mut self, tx: mpsc::Sender<RefreshRequest>) -> Self {
        self.refresh_tx = Some(tx);
        self
    }

    #[must_use]
    pub fn with_client_info(mut self, info: ClientConfig) -> Self {
        self.client_info = info;
        self
    }

    pub fn set_request_context(&self, ctx: HandlerRequestContext) {
        *self.request_ctx.write() = Some(ctx);
    }

    pub fn clear_request_context(&self) {
        *self.request_ctx.write() = None;
    }

    pub fn request_context(&self) -> Option<HandlerRequestContext> {
        self.request_ctx.read().clone()
    }

    pub fn server_key(&self) -> &str {
        &self.server_key
    }

    fn send_refresh(&self) {
        if let Some(tx) = &self.refresh_tx {
            let _ = tx
                .try_send(RefreshRequest {
                    server_key: self.server_key.to_string(),
                })
                .map_err(|e| {
                    warn!(
                        server_key = %self.server_key,
                        error = %e,
                        "Failed to send refresh request"
                    );
                });
        }
    }

    #[expect(
        deprecated,
        reason = "MCP deprecated server-to-client logging (SEP-2577); servers on the earlier protocol versions still send it, so the handler keeps forwarding it until the type goes"
    )]
    fn log_server_message(&self, params: &LoggingMessageNotificationParam) {
        if params.level == LoggingLevel::Debug && !enabled!(Level::DEBUG) {
            return;
        }
        // The server writes all of it, and may quote a tool call's arguments or output.
        let data = params.data.to_string();
        let data_bytes = data.len();

        match params.level {
            LoggingLevel::Emergency | LoggingLevel::Alert | LoggingLevel::Critical => {
                error!(
                    server_key = %self.server_key,
                    data_bytes,
                    server_level = ?params.level,
                    "MCP server log message"
                );
            }
            LoggingLevel::Error => {
                error!(
                    server_key = %self.server_key,
                    data_bytes,
                    "MCP server log message"
                );
            }
            LoggingLevel::Warning => {
                warn!(
                    server_key = %self.server_key,
                    data_bytes,
                    "MCP server log message"
                );
            }
            LoggingLevel::Notice | LoggingLevel::Info => {
                info!(
                    server_key = %self.server_key,
                    data_bytes,
                    "MCP server log message"
                );
            }
            LoggingLevel::Debug => {}
        }
        debug!(
            server_key = %self.server_key,
            logger = shown(params.logger.as_deref().unwrap_or("mcp")),
            server_level = ?params.level,
            data_bytes,
            data = shown(&data),
            "MCP server log text"
        );
    }

    fn log_cancellation(&self, params: &CancelledNotificationParam) {
        info!(server_key = %self.server_key, "MCP server cancelled request");
        let request_id = params.request_id.as_ref().map(|id| match id {
            RequestId::String(id) => Cow::Borrowed(shown(id)),
            RequestId::Number(id) => Cow::Owned(id.to_string()),
        });
        debug!(
            server_key = %self.server_key,
            request_id = request_id.as_deref(),
            reason = params.reason.as_deref().map(shown),
            "MCP cancellation reason"
        );
    }

    fn log_resource_update(&self, params: &ResourceUpdatedNotificationParam) {
        info!(server_key = %self.server_key, "MCP server resource updated");
        debug!(server_key = %self.server_key, uri = shown(&params.uri), "MCP updated resource");
    }
}

/// What one DEBUG line holds of a text the server wrote.
fn shown(text: &str) -> &str {
    &text[..text.floor_char_boundary(8 * 1024)]
}

impl ClientHandler for SmgClientHandler {
    async fn create_elicitation(
        &self,
        request: ElicitRequestParams,
        context: RequestContext<RoleClient>,
    ) -> Result<ElicitResult, rmcp::ErrorData> {
        use crate::annotations::ToolAnnotations;

        let elicitation_id = match &context.id {
            RequestId::String(s) => s.to_string(),
            RequestId::Number(n) => n.to_string(),
        };

        let req_ctx = self.request_ctx.read().clone().ok_or_else(|| {
            rmcp::ErrorData::internal_error("No request context set for elicitation", None)
        })?;

        // Elicitation has no tool name, so the user-facing message serves as the tool identifier.
        let message = match &request {
            ElicitRequestParams::FormElicitationParams { message, .. }
            | ElicitRequestParams::UrlElicitationParams { message, .. } => message,
            _ => {
                return Err(rmcp::ErrorData::invalid_params(
                    "elicitation kind not supported",
                    None,
                ));
            }
        };

        // Default annotations (conservative - not read-only, potentially destructive)
        let hints = ToolAnnotations::default();

        let params = ApprovalParams {
            request_id: &req_ctx.request_id,
            server_key: &self.server_key,
            elicitation_id: &elicitation_id,
            tool_name: "elicitation",
            hints: &hints,
            message,
            tenant_ctx: &req_ctx.tenant_ctx,
        };

        let outcome = self
            .approval_manager
            .handle_approval(req_ctx.approval_mode, params)
            .await
            .map_err(|e| rmcp::ErrorData::internal_error(e.to_string(), None))?;

        let result_for = |allowed: bool| {
            ElicitResult::new(if allowed {
                ElicitationAction::Accept
            } else {
                ElicitationAction::Decline
            })
        };

        match outcome {
            ApprovalOutcome::Decided(decision) => Ok(result_for(decision.is_allowed())),
            ApprovalOutcome::Pending { rx, .. } => {
                // Wait for user response
                match rx.await {
                    Ok(decision) => Ok(result_for(decision.is_approved())),
                    Err(_) => Err(rmcp::ErrorData::internal_error(
                        "Approval channel closed",
                        None,
                    )),
                }
            }
        }
    }

    async fn on_cancelled(
        &self,
        params: CancelledNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        self.log_cancellation(&params);
    }

    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        debug!(
            server_key = %self.server_key,
            token = ?params.progress_token,
            progress = %params.progress,
            total = ?params.total,
            message = ?params.message,
            "MCP server progress"
        );
    }

    async fn on_resource_updated(
        &self,
        params: ResourceUpdatedNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        self.log_resource_update(&params);
    }

    async fn on_resource_list_changed(&self, _context: NotificationContext<RoleClient>) {
        info!(server_key = %self.server_key, "MCP server resource list changed");
        self.send_refresh();
    }

    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        info!(server_key = %self.server_key, "MCP server tool list changed");
        self.send_refresh();
    }

    async fn on_prompt_list_changed(&self, _context: NotificationContext<RoleClient>) {
        info!(server_key = %self.server_key, "MCP server prompt list changed");
        self.send_refresh();
    }

    fn get_info(&self) -> ClientConfig {
        self.client_info.clone()
    }

    #[expect(
        deprecated,
        reason = "MCP deprecated server-to-client logging (SEP-2577); servers on the earlier protocol versions still send it, so the handler keeps forwarding it until the type goes"
    )]
    async fn on_logging_message(
        &self,
        params: LoggingMessageNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        self.log_server_message(&params);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/core/handler/tests.rs"]
mod tests;
