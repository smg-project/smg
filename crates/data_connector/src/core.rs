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

fn random_hex_id() -> String {
    let mut rng = rand::rng();
    let mut bytes = [0u8; 25];
    rng.fill_bytes(&mut bytes);
    let mut hex_string = String::with_capacity(50);
    for b in &bytes {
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<ConversationId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<ConversationMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Conversation {
    pub id: ConversationId,
    pub created_at: DateTime<Utc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<ConversationMetadata>,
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

    /// Whether a caller of `tenant` may read, write or delete this conversation, by
    /// [`tenant_scope_allows`].
    pub fn is_visible_to(&self, tenant: Option<&str>) -> bool {
        tenant_scope_allows(self.tenant.as_deref(), tenant)
    }
}

/// Records without a tenant are accessible to all callers; a scoped record only to a matching
/// tenant.
pub fn tenant_scope_allows(record: Option<&str>, caller: Option<&str>) -> bool {
    match record {
        None => true,
        Some(record) => Some(record) == caller,
    }
}

/// Drop from an oldest-first chain every response up to and including the newest one that `tenant`
/// may not see.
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

/// Error of a conversation store; [`StorageFailure`] tells whether it is a timeout or an outage.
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant: Option<String>,
}

impl ConversationItem {
    /// Whether a caller of `tenant` may use this item by `item_reference` or adopt it by ID, by
    /// [`tenant_scope_allows`].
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

/// Backends sort by `added_at` then item ID, so use one sequence per batch; stamps are whole
/// microseconds (SQL precision), strictly increasing.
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
    /// Items are write-once: on ID reuse every backend must return the existing item unchanged,
    /// never merge or replace it.
    async fn create_item(
        &self,
        item: NewConversationItem,
    ) -> ConversationItemResult<ConversationItem>;

    /// Relinking must move the single link to the new `added_at` position on every backend.
    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()>;

    /// Link each item at its `added_at` as [`Self::link_item`] does; a backend may override this to
    /// batch the links.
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

    /// Override if [`Self::list_items`] can return a short page with more items remaining; the
    /// default asks for one extra item only below `isize::MAX` because SQL stores saturate
    /// oversized limits.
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

    /// Return the in-memory item count, or `None` if counting would require a query.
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
    pub id: ResponseId,

    pub previous_response_id: Option<ResponseId>,

    pub input: Value,

    pub created_at: DateTime<Utc>,

    pub safety_identifier: Option<String>,

    pub model: Option<String>,

    #[serde(default)]
    pub conversation_id: Option<String>,

    #[serde(default)]
    pub raw_response: Value,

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

    /// Whether a caller of `tenant` may read, continue from or delete this response, by
    /// [`tenant_scope_allows`].
    pub fn is_visible_to(&self, tenant: Option<&str>) -> bool {
        tenant_scope_allows(self.tenant.as_deref(), tenant)
    }
}

/// The gateway and conditional writes must agree on which statuses close a response.
pub const TERMINAL_RESPONSE_STATUSES: [&str; 4] =
    ["completed", "incomplete", "failed", "cancelled"];

/// The polling window of a closed [unstored](is_unstored) response, close to the public API's.
pub const UNSTORED_RETENTION: Duration = Duration::from_secs(10 * 60);

pub(crate) fn sql_string_list(values: &[&str]) -> String {
    values
        .iter()
        .map(|value| format!("'{value}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn object_is_closed(raw_response: &Value) -> bool {
    let status = raw_response["status"].as_str();
    status.is_some_and(|status| TERMINAL_RESPONSE_STATUSES.contains(&status))
}

pub(crate) fn object_is_unstored(raw_response: &Value) -> bool {
    raw_response["store"] == false
}

impl StoredResponse {
    pub fn is_closed(&self) -> bool {
        object_is_closed(&self.raw_response)
    }
}

/// What [`ResponseStorage::store_response_if_open`] found under the id.
#[derive(Debug, Clone)]
pub enum ConditionalStore {
    Stored,
    Closed(Box<StoredResponse>),
    Missing,
}

/// Refuse cross-tenant replacement without naming either tenant.
pub(crate) fn id_held_by_another_record() -> ResponseStorageError {
    ResponseStorageError::StorageError("the response id is held by another record".to_string())
}

/// `writer` distinguishes an unchecked write (`None`) from a checked one, including `Some(None)`
/// for an unscoped writer.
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

/// A chain of responses with its metadata; responses are shared by `Arc` so callers rebuild history
/// without copying them.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponseChain {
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

/// Error of a response store; [`StorageFailure`] tells whether it is a timeout or an outage.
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

/// Tells whether a storage error is a timeout or an outage without parsing its text.
pub trait StorageFailure {
    /// Whether the call exceeded `op_timeout_secs`.
    fn timed_out(&self) -> bool;
    /// Timeouts and outages map to a retryable `503 storage_unavailable`; operation and record
    /// errors keep the endpoint's own answer.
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
    Storage(String),
}

impl Failure {
    /// A pool checkout failure, always classed as unavailable.
    pub fn pool(error: &dyn std::error::Error) -> Self {
        Self::Unavailable(format!(
            "no connection from the pool: {}",
            describe_error(error)
        ))
    }

    /// Classify a Redis error: refused or dropped connections, I/O, timeout, cluster and
    /// unrecoverable errors are unavailable, others are storage errors.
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

    /// Missing server answers and SQLSTATE 08, 53, 57P and 25006 (read-only, e.g. after failover)
    /// count as unavailable.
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

#[derive(Debug)]
pub(crate) enum StoreContactError {
    Failed(String),
    NoAnswer,
}

/// Runtime shutdown waits for `spawn_blocking` tasks, so a dedicated thread keeps a stalled driver
/// from blocking exit; on timeout the thread may run on.
pub(crate) async fn contact_blocking<T: Send + 'static>(
    bound: Option<Duration>,
    connect: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, StoreContactError> {
    let (tx, rx) = oneshot::channel();
    std::thread::Builder::new()
        .name("history-store-start-up".to_string())
        .spawn(move || {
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

pub(crate) const CHAIN_DEPTH_LIMIT: usize = 100;

#[async_trait]
pub trait ResponseStorage: Send + Sync {
    /// Where the schema stores tenant identity, replace a record only for the same tenant (absent
    /// matches only absent); a mismatch leaves it intact and returns
    /// [`ResponseStorageError::StorageError`].
    async fn store_response(&self, response: StoredResponse) -> ResponseResult<ResponseId>;

    /// The default read and write race; memory and remote stores check and write atomically so
    /// concurrent gateways cannot overwrite a terminal status.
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

    /// Overrides write only the object, so hook columns survive a transition outside a request.
    /// When the schema skips `raw_response`, remote stores can report `Stored` without writing.
    /// Redis asks for [`UNSTORED_RETENTION`] at most on an [unstored](is_unstored) record it closes.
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

    /// Override it and [`Self::get_response_chain_for`] together for a faster walk.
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

    /// A hidden, missing or [unstored](is_unstored) head yields no history.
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

    /// Without an index, the default returns `None` to avoid a table scan.
    async fn find_response_by_output_item(
        &self,
        item_id: &str,
    ) -> ResponseResult<Option<StoredResponse>> {
        let _ = item_id;
        Ok(None)
    }

    /// List recent responses for a safety identifier: those a caller of `tenant` may see (see
    /// [`StoredResponse::is_visible_to`]), newest first.
    async fn list_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>>;

    /// Delete the responses for the safety identifier that a caller of `tenant` may see; returns
    /// how many.
    async fn delete_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<usize>;

    /// Request monotonic expiry after `after` where supported: never extends an earlier deadline
    /// (sub-millisecond durations clamp to 1 ms on millisecond-resolution backends). The default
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
    /// `unstored_terminal_before`).
    async fn delete_unstored_older_than(&self, cutoff: DateTime<Utc>) -> ResponseResult<usize> {
        let _ = cutoff;
        Ok(0)
    }

    /// Return the in-memory response count, or `None` if counting would require a query.
    fn stored_record_count(&self) -> Option<usize> {
        None
    }
}

/// A background response with `store: false` survives only for polling. The API cannot
/// use it as a previous response or treat its items as stored.
pub fn is_unstored(response: &StoredResponse) -> bool {
    object_is_unstored(&response.raw_response)
}

/// Whether `response` is a closed [unstored](is_unstored) response that ended before `cutoff`, by
/// `completed_at` in seconds or else by its creation time.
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
