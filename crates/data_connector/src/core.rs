use std::{
    collections::{HashMap, HashSet},
    fmt::{Display, Formatter, Write},
    sync::Arc,
    time::Duration,
};

use async_trait::async_trait;
use chrono::{DateTime, SubsecRound, Utc};
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value};
use tokio::sync::oneshot;

/// Generate 50 hex characters from 25 cryptographically random bytes.
fn random_hex_id() -> String {
    let mut rng = rand::rng();
    let mut bytes = [0u8; 25];
    rng.fill_bytes(&mut bytes);
    let mut hex_string = String::with_capacity(50);
    for b in &bytes {
        // Writing to a String is infallible; discard the always-Ok result.
        let _ = write!(hex_string, "{b:02x}");
    }
    hex_string
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct ConversationId(pub String);

impl ConversationId {
    pub fn new() -> Self {
        Self(format!("conv_{}", random_hex_id()))
    }
}

impl Default for ConversationId {
    fn default() -> Self {
        Self::new()
    }
}

impl From<String> for ConversationId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ConversationId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl Display for ConversationId {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub type ConversationMetadata = JsonMap<String, Value>;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NewConversation {
    /// Optional conversation ID (if None, a random ID will be generated)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<ConversationId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<ConversationMetadata>,
    /// The tenant the conversation is scoped to (see [`Conversation::tenant`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Conversation {
    pub id: ConversationId,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<ConversationMetadata>,
    /// Identity the gateway resolved at creation, if any. See [`tenant_scope_allows`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

impl Conversation {
    pub fn new(new_conversation: NewConversation) -> Self {
        Self {
            id: new_conversation.id.unwrap_or_default(),
            created_at: Utc::now(),
            metadata: new_conversation.metadata,
            tenant: new_conversation.tenant,
        }
    }

    pub fn with_parts(
        id: ConversationId,
        created_at: DateTime<Utc>,
        metadata: Option<ConversationMetadata>,
        tenant: Option<String>,
    ) -> Self {
        Self {
            id,
            created_at,
            metadata,
            tenant,
        }
    }

    /// [`tenant_scope_allows`] governs reads, writes and deletion.
    pub fn is_visible_to(&self, tenant: Option<&str>) -> bool {
        tenant_scope_allows(self.tenant.as_deref(), tenant)
    }
}

/// Only a matching tenant may access a scoped record. All callers may access records
/// without a tenant, including those predating the field and those stored with tenant
/// identity disabled or unresolved (anonymous or address-only callers).
pub fn tenant_scope_allows(record: Option<&str>, caller: Option<&str>) -> bool {
    match record {
        None => true,
        Some(record) => Some(record) == caller,
    }
}

/// Given an oldest-first chain from [`ResponseStorage::get_response_chain`], keep the
/// newest visible suffix in place. A hidden response cuts history like a missing one.
/// A hidden head leaves the chain empty.
pub fn visible_chain(
    mut responses: Vec<Arc<StoredResponse>>,
    tenant: Option<&str>,
) -> Vec<Arc<StoredResponse>> {
    let hidden_up_to = responses
        .iter()
        .rposition(|response| !response.is_visible_to(tenant))
        .map_or(0, |index| index + 1);
    responses.drain(..hidden_up_to);
    responses
}

pub type ConversationResult<T> = Result<T, ConversationStorageError>;

/// See [`StorageFailure`] for timeout, outage and hook rejection handling.
#[derive(Debug, thiserror::Error)]
pub enum ConversationStorageError {
    #[error("Conversation not found: {0}")]
    ConversationNotFound(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    #[error("Storage timeout: {0}")]
    Timeout(String),

    #[error("Storage unavailable: {0}")]
    Unavailable(String),

    #[error("Rejected by the storage hook: {0}")]
    Rejected(String),

    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
}

#[async_trait]
pub trait ConversationStorage: Send + Sync + 'static {
    async fn create_conversation(&self, input: NewConversation)
        -> ConversationResult<Conversation>;

    async fn get_conversation(
        &self,
        id: &ConversationId,
    ) -> ConversationResult<Option<Conversation>>;

    async fn update_conversation(
        &self,
        id: &ConversationId,
        metadata: Option<ConversationMetadata>,
    ) -> ConversationResult<Option<Conversation>>;

    async fn delete_conversation(&self, id: &ConversationId) -> ConversationResult<bool>;

    /// Return the in-memory count, or `None` if counting would require a query.
    fn stored_record_count(&self) -> Option<usize> {
        None
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
pub struct ConversationItemId(pub String);

impl Display for ConversationItemId {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for ConversationItemId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ConversationItemId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationItem {
    pub id: ConversationItemId,
    pub response_id: Option<String>,
    pub item_type: String,
    pub role: Option<String>,
    pub content: Value,
    pub status: Option<String>,
    pub created_at: DateTime<Utc>,
    /// Identity resolved for the conversation write or stored response, if any.
    /// See [`tenant_scope_allows`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

impl ConversationItem {
    /// [`tenant_scope_allows`] governs `item_reference` and adoption by ID.
    pub fn is_visible_to(&self, tenant: Option<&str>) -> bool {
        tenant_scope_allows(self.tenant.as_deref(), tenant)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NewConversationItem {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<ConversationItemId>,
    pub response_id: Option<String>,
    pub item_type: String,
    pub role: Option<String>,
    pub content: Value,
    pub status: Option<String>,
    /// The tenant the item is scoped to (see [`ConversationItem::tenant`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SortOrder {
    Asc,
    Desc,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListParams {
    pub limit: usize,
    pub order: SortOrder,
    pub after: Option<String>, // item_id cursor
}

/// Use one sequence per batch of links. Backends sort by `added_at` then item ID, so
/// random IDs can reorder ties. Use the current time in whole microseconds (SQL precision)
/// or one microsecond past the previous stamp, whichever is later.
#[derive(Debug, Default)]
pub struct AddedAtSequence {
    last: Option<DateTime<Utc>>,
}

impl AddedAtSequence {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn next_added_at(&mut self) -> DateTime<Utc> {
        let now = Utc::now().trunc_subsecs(6);
        let next = match self.last {
            Some(last) if now <= last => last + chrono::TimeDelta::microseconds(1),
            _ => now,
        };
        self.last = Some(next);
        next
    }
}

pub type ConversationItemResult<T> = Result<T, ConversationItemStorageError>;

#[derive(Debug, thiserror::Error)]
pub enum ConversationItemStorageError {
    #[error("Not found: {0}")]
    NotFound(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    /// See [`StorageFailure::timed_out`] and [`StorageFailure::is_unavailable`].
    #[error("Storage timeout: {0}")]
    Timeout(String),

    #[error("Storage unavailable: {0}")]
    Unavailable(String),

    #[error("Rejected by the storage hook: {0}")]
    Rejected(String),

    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
}

#[async_trait]
pub trait ConversationItemStorage: Send + Sync + 'static {
    /// Store the item under `item.id` or a fresh ID for its type and return it as stored.
    /// Items are write-once. Every backend must return an existing item unchanged on ID
    /// reuse, including echoed response items. Never merge or replace it.
    async fn create_item(
        &self,
        item: NewConversationItem,
    ) -> ConversationItemResult<ConversationItem>;

    /// Relinking must move the single link to the new `added_at` position on every backend.
    /// SQL stores upsert on the conversation and item IDs.
    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()>;

    /// Backends may batch the default loop but must preserve [`Self::link_item`] semantics.
    async fn link_items(
        &self,
        conversation_id: &ConversationId,
        items: &[(ConversationItemId, DateTime<Utc>)],
    ) -> ConversationItemResult<()> {
        for (item_id, added_at) in items {
            self.link_item(conversation_id, item_id, *added_at).await?;
        }
        Ok(())
    }

    async fn list_items(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<Vec<ConversationItem>>;

    /// Mark a page complete only when the store knows no item follows. The default treats a
    /// short read as the end. Override it if [`Self::list_items`] can return a short page
    /// with more items remaining. The default asks for one extra item only below `isize::MAX`
    /// because SQL stores saturate oversized limits.
    async fn list_page(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<(Vec<ConversationItem>, bool)> {
        let limit = params.limit;
        let asked = limit.saturating_add(usize::from(limit < isize::MAX.unsigned_abs()));
        let params = ListParams {
            limit: asked,
            ..params
        };
        let mut items = self.list_items(conversation_id, params).await?;
        let ended = items.len() < asked;
        items.truncate(limit);
        Ok((items, ended))
    }

    async fn get_item(
        &self,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<Option<ConversationItem>>;

    async fn is_item_linked(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<bool>;

    /// Delete an item link from a conversation (does not delete the item itself)
    async fn delete_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<()>;

    /// Count items under the same rule as [`ConversationStorage::stored_record_count`].
    fn stored_record_count(&self) -> Option<usize> {
        None
    }
}

pub fn make_item_id(item_type: &str) -> ConversationItemId {
    let hex_string = random_hex_id();

    let prefix = match item_type {
        "message" => "msg",
        "reasoning" => "rs",
        "mcp_call" => "mcp",
        "mcp_list_tools" => "mcpl",
        "function_call" => "fc",
        other => {
            let fallback: String = other.chars().take(3).collect();
            if fallback.is_empty() {
                return ConversationItemId(format!("itm_{hex_string}"));
            }
            return ConversationItemId(format!("{fallback}_{hex_string}"));
        }
    };
    ConversationItemId(format!("{prefix}_{hex_string}"))
}

#[derive(Debug, Clone, Hash, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResponseId(pub String);

impl ResponseId {
    pub fn new() -> Self {
        Self(ulid::Ulid::new().to_string())
    }
}

impl Display for ResponseId {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Default for ResponseId {
    fn default() -> Self {
        Self::new()
    }
}

impl From<String> for ResponseId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl From<&str> for ResponseId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredResponse {
    /// Unique response ID
    pub id: ResponseId,

    pub previous_response_id: Option<ResponseId>,

    /// Input items as JSON array
    pub input: Value,

    pub created_at: DateTime<Utc>,

    /// Safety identifier for content moderation
    pub safety_identifier: Option<String>,

    /// Model used for generation
    pub model: Option<String>,

    #[serde(default)]
    pub conversation_id: Option<String>,

    /// Raw OpenAI response payload
    #[serde(default)]
    pub raw_response: Value,

    /// Identity the gateway resolved for the storing request, if any. See [`tenant_scope_allows`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

impl StoredResponse {
    pub fn new(previous_response_id: Option<ResponseId>) -> Self {
        Self {
            id: ResponseId::new(),
            previous_response_id,
            input: Value::Array(vec![]),
            created_at: Utc::now(),
            safety_identifier: None,
            model: None,
            conversation_id: None,
            raw_response: Value::Null,
            tenant: None,
        }
    }

    /// [`tenant_scope_allows`] governs reads, continuations and deletion.
    pub fn is_visible_to(&self, tenant: Option<&str>) -> bool {
        tenant_scope_allows(self.tenant.as_deref(), tenant)
    }
}

/// The gateway and conditional writes must agree on which statuses close a response.
/// [`ResponseStorage::store_response_if_open`] must leave these records unchanged.
pub const TERMINAL_RESPONSE_STATUSES: [&str; 4] =
    ["completed", "incomplete", "failed", "cancelled"];

/// For SQL `IN` predicates over fixed status lists.
pub(crate) fn sql_string_list(values: &[&str]) -> String {
    values
        .iter()
        .map(|value| format!("'{value}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

impl StoredResponse {
    pub fn is_closed(&self) -> bool {
        self.raw_response["status"]
            .as_str()
            .is_some_and(|status| TERMINAL_RESPONSE_STATUSES.contains(&status))
    }
}

/// What [`ResponseStorage::store_response_if_open`] found under the id.
#[derive(Debug, Clone)]
pub enum ConditionalStore {
    /// An open record (including one without status) accepted the write. See
    /// [`ResponseStorage::update_response_object_if_open`] for skipped objects.
    Stored,
    /// The write left a closed record unchanged. Carries the record read back.
    Closed(Box<StoredResponse>),
    /// Nothing is stored under the id; nothing was written.
    Missing,
}

/// Refuse cross-tenant replacement without naming either tenant.
pub(crate) fn id_held_by_another_record() -> ResponseStorageError {
    ResponseStorageError::StorageError("the response id is held by another record".to_string())
}

/// After a conditional write changes nothing, `writer` distinguishes an unchecked write
/// from a checked one, including `Some(None)` for an unscoped writer. Only a checked
/// mismatch on an open record returns [`id_held_by_another_record`].
pub(crate) fn unmoved_store_outcome(
    current: Option<StoredResponse>,
    writer: Option<Option<&str>>,
) -> ResponseResult<ConditionalStore> {
    match current {
        None => Ok(ConditionalStore::Missing),
        Some(current)
            if writer.is_some_and(|writer| current.tenant.as_deref() != writer)
                && !current.is_closed() =>
        {
            Err(id_held_by_another_record())
        }
        Some(current) => Ok(ConditionalStore::Closed(Box::new(current))),
    }
}

/// Sharing in-memory records lets callers rebuild history without copying each response
/// and its items on every turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseChain {
    /// The responses in chronological order
    pub responses: Vec<Arc<StoredResponse>>,

    pub metadata: HashMap<String, Value>,
}

impl Default for ResponseChain {
    fn default() -> Self {
        Self::new()
    }
}

impl ResponseChain {
    pub fn new() -> Self {
        Self {
            responses: Vec::new(),
            metadata: HashMap::new(),
        }
    }

    pub fn add_response(&mut self, response: StoredResponse) {
        self.responses.push(Arc::new(response));
    }

    pub fn add_shared(&mut self, response: Arc<StoredResponse>) {
        self.responses.push(response);
    }
}

/// See [`StorageFailure`] for timeout, outage and hook rejection handling.
#[derive(Debug, thiserror::Error)]
pub enum ResponseStorageError {
    #[error("Response not found: {0}")]
    ResponseNotFound(String),

    #[error("Invalid chain: {0}")]
    InvalidChain(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    #[error("Storage timeout: {0}")]
    Timeout(String),

    #[error("Storage unavailable: {0}")]
    Unavailable(String),

    #[error("Rejected by the storage hook: {0}")]
    Rejected(String),

    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
}

pub type ResponseResult<T> = Result<T, ResponseStorageError>;

/// Classify backend failures at the source (see [`Failure`]) without parsing error text.
pub trait StorageFailure {
    /// The call exceeded `op_timeout_secs`.
    fn timed_out(&self) -> bool;
    /// Timeouts and outages map to a retryable `503 storage_unavailable`. Outages include
    /// lost or unavailable connections, I/O or protocol failures, shutdown and connection
    /// exhaustion. Operation and record errors keep the endpoint's own answer, including
    /// constraint violations, hook refusals, missing or undecodable records and invalid chains.
    fn is_unavailable(&self) -> bool;
}

macro_rules! storage_failure_impl {
    ($error:ty) => {
        impl StorageFailure for $error {
            fn timed_out(&self) -> bool {
                matches!(self, Self::Timeout(_))
            }
            fn is_unavailable(&self) -> bool {
                matches!(self, Self::Timeout(_) | Self::Unavailable(_))
            }
        }

        impl $error {
            pub fn from_failure(failure: Failure) -> Self {
                match failure {
                    Failure::Unavailable(text) => Self::Unavailable(text),
                    Failure::Storage(text) => Self::StorageError(text),
                }
            }

            pub fn pool_unavailable(error: &dyn std::error::Error) -> Self {
                Self::from_failure(Failure::pool(error))
            }

            pub fn from_redis(error: redis::RedisError) -> Self {
                Self::from_failure(Failure::redis(&error))
            }

            pub fn from_pg(error: tokio_postgres::Error) -> Self {
                Self::from_failure(Failure::postgres(&error))
            }
        }
    };
}
storage_failure_impl!(ResponseStorageError);
storage_failure_impl!(ConversationStorageError);
storage_failure_impl!(ConversationItemStorageError);

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    Unavailable(String),
    /// The store answered with a failure of the operation.
    Storage(String),
}

impl Failure {
    /// Any pool checkout failure counts as unavailable. Keep the cause chain.
    pub fn pool(error: &dyn std::error::Error) -> Self {
        Self::Unavailable(format!(
            "no connection from the pool: {}",
            describe_error(error)
        ))
    }

    /// Redis connection refusals, dropped connections, I/O, timeout, cluster and unrecoverable
    /// errors indicate unavailability. Other errors, such as a wrong type or refused command,
    /// are store answers.
    pub fn redis(error: &redis::RedisError) -> Self {
        let text = error.to_string();
        if error.is_connection_refusal()
            || error.is_connection_dropped()
            || error.is_io_error()
            || error.is_timeout()
            || error.is_cluster_error()
            || error.is_unrecoverable_error()
        {
            Self::Unavailable(text)
        } else {
            Self::Storage(text)
        }
    }

    /// Treat missing server answers, connection exceptions (08), resource shortages (53),
    /// operator interventions (57P) and read-only transactions (25006, e.g. after failover)
    /// as unavailable. Other server answers are operation failures.
    pub fn postgres(error: &tokio_postgres::Error) -> Self {
        let text = describe_error(error);
        let Some(db) = error.as_db_error() else {
            return Self::Unavailable(text);
        };
        let code = db.code().code();
        if code.starts_with("08")
            || code.starts_with("53")
            || code.starts_with("57P")
            || *db.code() == tokio_postgres::error::SqlState::READ_ONLY_SQL_TRANSACTION
        {
            Self::Unavailable(text)
        } else {
            Self::Storage(text)
        }
    }
}

/// Pool errors wrap driver errors that may show only `db error`. Include the server message
/// from the source chain, skipping causes whose text already ends the message.
pub(crate) fn describe_error(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_text = cause.to_string();
        if !text.ends_with(&cause_text) {
            text.push_str(": ");
            text.push_str(&cause_text);
        }
        source = cause.source();
    }
    text
}

#[cfg(test)]
#[path = "../tests/unit/core/failure_tests.rs"]
mod failure_tests;

/// An unreachable history store prevents startup. Postgres and Redis allow `op_timeout_secs`
/// for a connection and round trip. Oracle uses the pool wait for its synchronous login.
/// A refusal fails immediately. A missed deadline reports the bound.
#[derive(Debug)]
pub(crate) enum StoreContactError {
    Failed(String),
    NoAnswer,
}

/// Run synchronous login or bootstrap on a dedicated thread. Runtime shutdown waits for
/// `spawn_blocking` tasks, so a stalled driver could otherwise prevent exit after timeout.
/// `None` waits indefinitely. A timeout returns `NoAnswer` while the thread can continue
/// until the driver returns or the process exits. `Failed` carries the cause. Keep thread
/// errors generic because either startup step can fail.
pub(crate) async fn contact_blocking<T: Send + 'static>(
    bound: Option<Duration>,
    connect: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, StoreContactError> {
    let (tx, rx) = oneshot::channel();
    std::thread::Builder::new()
        .name("history-store-start-up".to_string())
        .spawn(move || {
            // The receiver is gone when the bound fired first: nothing to do.
            let _ = tx.send(connect());
        })
        .map_err(|e| {
            StoreContactError::Failed(format!("the start-up thread could not start: {e}"))
        })?;
    let answer = match bound {
        Some(bound) => match tokio::time::timeout(bound, rx).await {
            Ok(answer) => answer,
            Err(_elapsed) => return Err(StoreContactError::NoAnswer),
        },
        None => rx.await,
    };
    match answer {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(cause)) => Err(StoreContactError::Failed(cause)),
        Err(_gone) => Err(StoreContactError::Failed(
            "the start-up thread ended without an answer".to_string(),
        )),
    }
}

/// Keep the newest records up to this limit on bounded walks without an explicit depth.
pub(crate) const CHAIN_DEPTH_LIMIT: usize = 100;

#[async_trait]
pub trait ResponseStorage: Send + Sync {
    /// Store by ID so clients can poll a background response from `queued` through its terminal
    /// object. Replace a record only for the same tenant where the schema stores tenant identity.
    /// An absent tenant matches only another absent tenant. A mismatch leaves the record intact
    /// and returns [`ResponseStorageError::StorageError`].
    async fn store_response(&self, response: StoredResponse) -> ResponseResult<ResponseId>;

    /// Replace only an existing open record, subject to [`Self::store_response`]'s tenant check.
    /// A missing status counts as open. Leave missing and [terminal](TERMINAL_RESPONSE_STATUSES)
    /// records unchanged. The default read and write are two round trips with a race window.
    /// The memory and remote stores check and write atomically so concurrent gateways cannot
    /// overwrite a terminal status through this method.
    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> ResponseResult<ConditionalStore> {
        match self.get_response(&response.id).await? {
            None => Ok(ConditionalStore::Missing),
            Some(current) if current.is_closed() => Ok(ConditionalStore::Closed(Box::new(current))),
            Some(_) => {
                self.store_response(response).await?;
                Ok(ConditionalStore::Stored)
            }
        }
    }

    /// Change only an open record's `raw_response` for transitions such as `in_progress`,
    /// `cancelled` or `failed`. Preserve request context and hook columns even outside a request.
    /// The default resubmits the whole record via [`Self::store_response_if_open`]. Memory and
    /// remote stores use one conditional write. When the schema skips `raw_response`, remote
    /// stores can report `Stored` without writing.
    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: Value,
    ) -> ResponseResult<ConditionalStore> {
        match self.get_response(id).await? {
            None => Ok(ConditionalStore::Missing),
            Some(current) if current.is_closed() => Ok(ConditionalStore::Closed(Box::new(current))),
            Some(mut current) => {
                current.raw_response = raw_response;
                self.store_response_if_open(current).await
            }
        }
    }

    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> ResponseResult<Option<StoredResponse>>;

    async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()>;

    /// Follow `previous_response_id` back up to `max_depth` records and return oldest first.
    /// With `None`, the default has no depth limit and memory uses `CHAIN_DEPTH_LIMIT`.
    /// The default calls [`Self::get_response`] and detects cycles. Override it and
    /// [`Self::get_response_chain_for`] together for a faster walk.
    async fn get_response_chain(
        &self,
        response_id: &ResponseId,
        max_depth: Option<usize>,
    ) -> ResponseResult<ResponseChain> {
        let mut chain = ResponseChain::new();
        let mut current_id = Some(response_id.clone());
        let mut seen = HashSet::new();

        while let Some(ref lookup_id) = current_id {
            if let Some(limit) = max_depth {
                if seen.len() >= limit {
                    break;
                }
            }

            if !seen.insert(lookup_id.clone()) {
                return Err(ResponseStorageError::InvalidChain(format!(
                    "cycle detected at response {}",
                    lookup_id.0
                )));
            }

            let fetched = self.get_response(lookup_id).await?;
            match fetched {
                Some(response) => {
                    current_id.clone_from(&response.previous_response_id);
                    chain.add_response(response);
                }
                None => break,
            }
        }

        chain.responses.reverse();
        Ok(chain)
    }

    /// Responses loaders use this tenant-aware walk. Return the newest visible suffix,
    /// oldest first, up to `CHAIN_DEPTH_LIMIT` records. A hidden, missing or
    /// [unstored](is_unstored) head yields no history. The default stops after reading
    /// the first hidden record.
    async fn get_response_chain_for(
        &self,
        response_id: &ResponseId,
        tenant: Option<&str>,
    ) -> ResponseResult<ResponseChain> {
        let mut chain = ResponseChain::new();
        let mut seen = HashSet::new();
        let mut next = Some(response_id.clone());
        while let Some(id) = next.take() {
            if chain.responses.len() >= CHAIN_DEPTH_LIMIT {
                break;
            }
            if seen.contains(&id) {
                return Err(ResponseStorageError::InvalidChain(format!(
                    "cycle detected at response {}",
                    id.0
                )));
            }
            match self.get_response(&id).await? {
                Some(response)
                    if response.is_visible_to(tenant)
                        && !(seen.is_empty() && is_unstored(&response)) =>
                {
                    next.clone_from(&response.previous_response_id);
                    chain.add_response(response);
                }
                _ => break,
            }
            seen.insert(id);
        }
        chain.responses.reverse();
        Ok(chain)
    }

    /// Resolve `item_reference` by ID in `raw_response.output`. Without an index, the
    /// default returns `None` to avoid a table scan.
    async fn find_response_by_output_item(
        &self,
        item_id: &str,
    ) -> ResponseResult<Option<StoredResponse>> {
        let _ = item_id;
        Ok(None)
    }

    /// List recent responses for a safety identifier: those a caller of
    /// `tenant` may see (see [`StoredResponse::is_visible_to`]), newest first.
    async fn list_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>>;

    /// Delete visible responses for the safety identifier and return the count removed.
    async fn delete_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<usize>;

    /// Request expiry after `after` where the store supports deadlines. Monotonic: a store with
    /// deadlines never moves an existing earlier deadline later (it sets a missing deadline or
    /// tightens a later one, leaving an already-earlier deadline or missing record untouched;
    /// sub-millisecond durations clamp to 1 ms on millisecond-resolution backends). The default
    /// sets none; stores without deadlines rely on [`Self::delete_unstored_older_than`].
    async fn expire_response(
        &self,
        response_id: &ResponseId,
        after: Duration,
    ) -> ResponseResult<()> {
        let _ = (response_id, after);
        Ok(())
    }

    /// Remove terminal `store: false` records that ended before `cutoff` (see
    /// `unstored_terminal_before`). This covers gateways that stopped during polling.
    /// Without an object query, the default deletes nothing and returns zero.
    async fn delete_unstored_older_than(&self, cutoff: DateTime<Utc>) -> ResponseResult<usize> {
        let _ = cutoff;
        Ok(0)
    }

    /// Count responses under the same rule as [`ConversationStorage::stored_record_count`].
    fn stored_record_count(&self) -> Option<usize> {
        None
    }
}

/// A background response with `store: false` survives only for polling. The API cannot
/// use it as a previous response or treat its items as stored.
pub fn is_unstored(response: &StoredResponse) -> bool {
    response.raw_response.get("store").and_then(Value::as_bool) == Some(false)
}

/// For a closed [unstored](is_unstored) response, compare `completed_at` to `cutoff`
/// in seconds, falling back to creation time if no integer timestamp is available.
pub fn unstored_terminal_before(response: &StoredResponse, cutoff: DateTime<Utc>) -> bool {
    let raw = &response.raw_response;
    if !is_unstored(response) {
        return false;
    }
    if !response.is_closed() {
        return false;
    }
    let ended = raw
        .get("completed_at")
        .and_then(Value::as_i64)
        .unwrap_or_else(|| response.created_at.timestamp());
    ended < cutoff.timestamp()
}

impl Default for StoredResponse {
    fn default() -> Self {
        Self::new(None)
    }
}

#[cfg(test)]
#[path = "../tests/unit/core/tests.rs"]
mod tests;
