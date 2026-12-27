//! Model Context Protocol (MCP) client implementation. The crate is OpenAI-protocol-free.

pub mod annotations;
pub mod approval;
pub mod core;
pub mod error;
pub mod inventory;
pub mod tenant;
pub use core::{
    ArgMappingConfig, BuiltinToolType, ConfigValidationError, ConnectedServer,
    HandlerRequestContext, LatencySnapshot, McpConfig, McpMetrics, McpOrchestrator,
    McpRequestContext, McpServerBinding, McpServerConfig, McpToolSession, McpTransport,
    MetricsSnapshot, PendingToolExecution, PolicyConfig, PolicyDecisionConfig, PoolKey,
    RefreshRequest, ResponseFormatConfig, ServerPolicyConfig, SmgClientHandler, Tool, ToolConfig,
    ToolExecutionInput, ToolExecutionOutput, ToolExecutionResult, TrustLevelConfig,
    DEFAULT_SERVER_LABEL,
};

pub use annotations::{AnnotationType, ToolAnnotations};
pub use approval::ApprovalMode;
pub use error::{ApprovalError, McpError, McpResult};
pub use inventory::{
    AliasTarget, ArgMapping, QualifiedToolName, ToolCategory, ToolEntry, ToolInventory,
};
pub use tenant::{SessionId, TenantContext, TenantId};
