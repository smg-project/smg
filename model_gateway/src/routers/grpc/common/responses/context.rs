use std::sync::Arc;

use smg_data_connector::{
    ConversationItemStorage, ConversationStorage, RequestContext as StorageRequestContext,
    ResponseStorage,
};
use smg_mcp::McpOrchestrator;

use super::BackgroundResponses;
use crate::routers::{
    common::openai_bridge::FormatRegistry,
    grpc::{context::SharedComponents, pipeline::RequestPipeline},
};

#[derive(Clone)]
pub(crate) struct ResponsesContext {
    pub pipeline: Arc<RequestPipeline>,

    pub components: Arc<SharedComponents>,

    pub response_storage: Arc<dyn ResponseStorage>,

    pub conversation_storage: Arc<dyn ConversationStorage>,

    pub conversation_item_storage: Arc<dyn ConversationItemStorage>,

    pub mcp_orchestrator: Arc<McpOrchestrator>,

    pub mcp_format_registry: FormatRegistry,

    /// This request's storage-hook context (the middleware's header-derived
    /// task-local), derived by the route in the request task; `None` in the
    /// contexts the router stores at start-up, outside any request.
    pub request_context: Option<StorageRequestContext>,

    /// The background responses in flight (shared by every context of the
    /// router, so one cap and one cancel registry serve all of them).
    pub background: Arc<BackgroundResponses>,
}

impl ResponsesContext {
    #[expect(
        clippy::too_many_arguments,
        reason = "responses context assembles shared pipeline + storage handles in one place"
    )]
    pub fn new(
        pipeline: Arc<RequestPipeline>,
        components: Arc<SharedComponents>,
        response_storage: Arc<dyn ResponseStorage>,
        conversation_storage: Arc<dyn ConversationStorage>,
        conversation_item_storage: Arc<dyn ConversationItemStorage>,
        mcp_orchestrator: Arc<McpOrchestrator>,
        mcp_format_registry: FormatRegistry,
        request_context: Option<StorageRequestContext>,
        background: Arc<BackgroundResponses>,
    ) -> Self {
        Self {
            pipeline,
            components,
            response_storage,
            conversation_storage,
            conversation_item_storage,
            mcp_orchestrator,
            mcp_format_registry,
            request_context,
            background,
        }
    }
}
