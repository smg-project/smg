use async_trait::async_trait;
use serde_json::Value;

pub use crate::context::ExtraColumns;
use crate::context::RequestContext;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageOperation {
    CreateConversation,
    GetConversation,
    UpdateConversation,
    DeleteConversation,

    CreateItem,
    LinkItem,
    LinkItems,
    ListItems,
    GetItem,
    IsItemLinked,
    DeleteItem,

    StoreResponse,
    GetResponse,
    DeleteResponse,
    GetResponseChain,
    ListIdentifierResponses,
    DeleteIdentifierResponses,
}

#[derive(Debug)]
pub enum BeforeHookResult {
    Continue(ExtraColumns),

    Reject(String),
}

impl Default for BeforeHookResult {
    fn default() -> Self {
        Self::Continue(ExtraColumns::new())
    }
}

#[derive(Debug, thiserror::Error)]
pub enum HookError {
    #[error("hook rejected: {0}")]
    Rejected(String),

    #[error("hook error: {0}")]
    Internal(String),
}

/// Only `Ok(BeforeHookResult::Reject(_))` signals a refusal; an `Err` from either hook logs a
/// warning and the operation continues.
#[async_trait]
pub trait StorageHook: Send + Sync + 'static {
    /// For [`StorageOperation::StoreResponse`], a full write sends `StoredResponse` but
    /// `update_response_object_if_open` sends only `{id, raw_response}`.
    async fn before(
        &self,
        operation: StorageOperation,
        context: Option<&RequestContext>,
        payload: &Value,
    ) -> Result<BeforeHookResult, HookError>;

    /// Conditional stores and status transitions run `after` only for `ConditionalStore::Stored`;
    /// for `StoreResponse` the result is the response ID.
    async fn after(
        &self,
        operation: StorageOperation,
        context: Option<&RequestContext>,
        payload: &Value,
        result: &Value,
        extra: &ExtraColumns,
    ) -> Result<ExtraColumns, HookError>;
}

#[cfg(test)]
#[path = "../tests/unit/hooks/tests.rs"]
mod tests;
