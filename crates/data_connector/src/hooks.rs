//! A single pair of hooks dispatches on [`StorageOperation`] for auditing, validation,
//! tenancy and field population. This keeps the trait small and maps to WASM guest exports.

use std::collections::HashMap;

use async_trait::async_trait;
use serde_json::Value;

use crate::context::RequestContext;

/// Hooks can supply values for schema-defined extra columns on writes.
/// On reads, `after` receives the values from `before`.
pub type ExtraColumns = HashMap<String, Value>;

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

    /// Both full writes and status transitions use this operation. See [`StorageHook::before`]
    /// for payloads and [`StorageHook::after`] for conditional writes.
    StoreResponse,
    GetResponse,
    DeleteResponse,
    GetResponseChain,
    ListIdentifierResponses,
    DeleteIdentifierResponses,
}

#[derive(Debug)]
pub enum BeforeHookResult {
    /// On writes, the backend can persist these values alongside core data.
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

/// Only `Ok(BeforeHookResult::Reject(_))` from `before` signals a refusal. Wrappers
/// normally return an error to the caller. A rejected output-item lookup returns a miss.
/// An `Err` from either hook logs a warning and lets the operation continue.
#[async_trait]
pub trait StorageHook: Send + Sync + 'static {
    /// Receives the operation arguments as JSON. For [`StorageOperation::StoreResponse`],
    /// a full write sends `StoredResponse`, but `update_response_object_if_open` sends only
    /// `{id, raw_response}`. Both conditional writes run `before` on every attempt.
    async fn before(
        &self,
        operation: StorageOperation,
        context: Option<&RequestContext>,
        payload: &Value,
    ) -> Result<BeforeHookResult, HookError>;

    /// On success, receives the same `payload` and `extra` from `before` plus the JSON result.
    /// For `StoreResponse`, the result is the response ID. Conditional stores and status
    /// transitions run `after` only for `ConditionalStore::Stored`. Callers may use the
    /// returned columns in responses.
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
