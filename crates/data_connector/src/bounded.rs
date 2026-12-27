//! Each remote history store call is answered within the backend's `op_timeout_secs` (a chain walk
//! per record). On Oracle the bound ends the wait, not the statement, so a write answered as a
//! timeout may have been applied.

use std::{future::Future, sync::Arc, time::Duration};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use tracing::warn;

use crate::core::{
    ConditionalStore, Conversation, ConversationId, ConversationItem, ConversationItemId,
    ConversationItemResult, ConversationItemStorage, ConversationItemStorageError,
    ConversationMetadata, ConversationResult, ConversationStorage, ConversationStorageError,
    ListParams, NewConversation, NewConversationItem, ResponseId, ResponseResult, ResponseStorage,
    ResponseStorageError, StoredResponse,
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct CallBound {
    backend: &'static str,
    timeout: Duration,
}

impl CallBound {
    pub(crate) fn new(backend: &'static str, timeout: Duration) -> Self {
        Self { backend, timeout }
    }

    async fn run<T, E, F>(
        &self,
        operation: &'static str,
        call: F,
        timeout_error: fn(String) -> E,
    ) -> Result<T, E>
    where
        F: Future<Output = Result<T, E>>,
    {
        match tokio::time::timeout(self.timeout, call).await {
            Ok(result) => result,
            Err(_) => {
                let bound_secs = self.timeout.as_secs_f64();
                warn!(
                    backend = self.backend,
                    operation, bound_secs, "History store call exceeded its bound"
                );
                Err(timeout_error(format!(
                    "the {} {operation} call exceeded its bound of {bound_secs} s",
                    self.backend
                )))
            }
        }
    }
}

pub(crate) struct BoundedResponseStorage {
    inner: Arc<dyn ResponseStorage>,
    bound: CallBound,
}

impl BoundedResponseStorage {
    pub(crate) fn new(inner: Arc<dyn ResponseStorage>, bound: CallBound) -> Self {
        Self { inner, bound }
    }
}

#[async_trait]
impl ResponseStorage for BoundedResponseStorage {
    async fn store_response(&self, response: StoredResponse) -> ResponseResult<ResponseId> {
        self.bound
            .run(
                "store_response",
                self.inner.store_response(response),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> ResponseResult<Option<StoredResponse>> {
        self.bound
            .run(
                "get_response",
                self.inner.get_response(response_id),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()> {
        self.bound
            .run(
                "delete_response",
                self.inner.delete_response(response_id),
                ResponseStorageError::Timeout,
            )
            .await
    }

    // `get_response_chain` and `get_response_chain_for` stay the trait's default so each record of
    // a walk is one bounded `get_response`.

    async fn find_response_by_output_item(
        &self,
        item_id: &str,
    ) -> ResponseResult<Option<StoredResponse>> {
        self.bound
            .run(
                "find_response_by_output_item",
                self.inner.find_response_by_output_item(item_id),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn list_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>> {
        self.bound
            .run(
                "list_identifier_responses",
                self.inner
                    .list_identifier_responses(identifier, tenant, limit),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn delete_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<usize> {
        self.bound
            .run(
                "delete_identifier_responses",
                self.inner.delete_identifier_responses(identifier, tenant),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn expire_response(
        &self,
        response_id: &ResponseId,
        after: Duration,
    ) -> ResponseResult<()> {
        self.bound
            .run(
                "expire_response",
                self.inner.expire_response(response_id, after),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> ResponseResult<ConditionalStore> {
        self.bound
            .run(
                "store_response_if_open",
                self.inner.store_response_if_open(response),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn update_response_object_if_open(
        &self,
        response_id: &ResponseId,
        raw_response: Value,
    ) -> ResponseResult<ConditionalStore> {
        self.bound
            .run(
                "update_response_object_if_open",
                self.inner
                    .update_response_object_if_open(response_id, raw_response),
                ResponseStorageError::Timeout,
            )
            .await
    }

    async fn delete_unstored_older_than(&self, cutoff: DateTime<Utc>) -> ResponseResult<usize> {
        self.bound
            .run(
                "delete_unstored_older_than",
                self.inner.delete_unstored_older_than(cutoff),
                ResponseStorageError::Timeout,
            )
            .await
    }
}

pub(crate) struct BoundedConversationStorage {
    inner: Arc<dyn ConversationStorage>,
    bound: CallBound,
}

impl BoundedConversationStorage {
    pub(crate) fn new(inner: Arc<dyn ConversationStorage>, bound: CallBound) -> Self {
        Self { inner, bound }
    }
}

#[async_trait]
impl ConversationStorage for BoundedConversationStorage {
    async fn create_conversation(
        &self,
        input: NewConversation,
    ) -> ConversationResult<Conversation> {
        self.bound
            .run(
                "create_conversation",
                self.inner.create_conversation(input),
                ConversationStorageError::Timeout,
            )
            .await
    }

    async fn get_conversation(
        &self,
        id: &ConversationId,
    ) -> ConversationResult<Option<Conversation>> {
        self.bound
            .run(
                "get_conversation",
                self.inner.get_conversation(id),
                ConversationStorageError::Timeout,
            )
            .await
    }

    async fn update_conversation(
        &self,
        id: &ConversationId,
        metadata: Option<ConversationMetadata>,
    ) -> ConversationResult<Option<Conversation>> {
        self.bound
            .run(
                "update_conversation",
                self.inner.update_conversation(id, metadata),
                ConversationStorageError::Timeout,
            )
            .await
    }

    async fn delete_conversation(&self, id: &ConversationId) -> ConversationResult<bool> {
        self.bound
            .run(
                "delete_conversation",
                self.inner.delete_conversation(id),
                ConversationStorageError::Timeout,
            )
            .await
    }
}

pub(crate) struct BoundedConversationItemStorage {
    inner: Arc<dyn ConversationItemStorage>,
    bound: CallBound,
}

impl BoundedConversationItemStorage {
    pub(crate) fn new(inner: Arc<dyn ConversationItemStorage>, bound: CallBound) -> Self {
        Self { inner, bound }
    }
}

#[async_trait]
impl ConversationItemStorage for BoundedConversationItemStorage {
    async fn create_item(
        &self,
        item: NewConversationItem,
    ) -> ConversationItemResult<ConversationItem> {
        self.bound
            .run(
                "create_item",
                self.inner.create_item(item),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()> {
        self.bound
            .run(
                "link_item",
                self.inner.link_item(conversation_id, item_id, added_at),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    /// Forwarded so a backend's one-round-trip override runs instead of the per-item default.
    async fn link_items(
        &self,
        conversation_id: &ConversationId,
        items: &[(ConversationItemId, DateTime<Utc>)],
    ) -> ConversationItemResult<()> {
        self.bound
            .run(
                "link_items",
                self.inner.link_items(conversation_id, items),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    async fn list_items(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<Vec<ConversationItem>> {
        self.bound
            .run(
                "list_items",
                self.inner.list_items(conversation_id, params),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    async fn list_page(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<(Vec<ConversationItem>, bool)> {
        // The page read is the store's list read: it runs under that operation's name.
        self.bound
            .run(
                "list_items",
                self.inner.list_page(conversation_id, params),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    async fn get_item(
        &self,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<Option<ConversationItem>> {
        self.bound
            .run(
                "get_item",
                self.inner.get_item(item_id),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    async fn is_item_linked(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<bool> {
        self.bound
            .run(
                "is_item_linked",
                self.inner.is_item_linked(conversation_id, item_id),
                ConversationItemStorageError::Timeout,
            )
            .await
    }

    async fn delete_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<()> {
        self.bound
            .run(
                "delete_item",
                self.inner.delete_item(conversation_id, item_id),
                ConversationItemStorageError::Timeout,
            )
            .await
    }
}

#[cfg(test)]
#[path = "../tests/unit/bounded/tests.rs"]
mod tests;
