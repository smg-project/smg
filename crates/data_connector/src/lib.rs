//! Storage backends for conversations, conversation items and responses.

mod bounded;
mod common;
pub mod config;
pub mod context;
mod core;
mod factory;
mod hooked;
pub mod hooks;
mod memory;
mod noop;
mod oracle;
mod oracle_migrations;
mod postgres;
mod postgres_migrations;
mod redis;
pub mod schema;
#[cfg(test)]
#[path = "../tests/unit/test_support.rs"]
pub(crate) mod test_support;
pub(crate) mod versioning;

pub use core::{
    is_unstored, tenant_scope_allows, visible_chain, AddedAtSequence, ConditionalStore,
    Conversation, ConversationId, ConversationItem, ConversationItemId, ConversationItemStorage,
    ConversationItemStorageError, ConversationStorage, ConversationStorageError, Failure,
    ListParams, NewConversation, NewConversationItem, ResponseId, ResponseStorage,
    ResponseStorageError, SortOrder, StorageFailure, StoredResponse, TERMINAL_RESPONSE_STATUSES,
    UNSTORED_RETENTION,
};

pub use config::{HistoryBackend, MemoryConfig, OracleConfig, PostgresConfig, RedisConfig};
pub use context::{
    current_extra_columns, current_request_context, with_extra_columns, with_request_context,
    RequestContext,
};
pub use factory::{create_storage, redacted_url, StorageBundle, StorageFactoryConfig};
pub use hooks::{BeforeHookResult, ExtraColumns, HookError, StorageHook, StorageOperation};
pub use memory::{MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage};
pub use schema::{ColumnDef, SchemaConfig, TableConfig};
