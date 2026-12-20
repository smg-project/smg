//! Redis storage implementation using RedisStore helper

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    sync::{Arc, LazyLock},
    time::Duration,
};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use deadpool_redis::{Connection, Manager, Pool, PoolConfig, Runtime, Timeouts};
use redis::{AsyncCommands, AsyncConnectionConfig};
use serde_json::Value;

use crate::{
    common::{
        parse_conversation_metadata, parse_json_value, parse_raw_response,
        resolve_extra_column_values,
    },
    config::RedisConfig,
    context::current_extra_columns,
    core::{
        id_held_by_another_record, make_item_id, ConditionalStore, Conversation, ConversationId,
        ConversationItem, ConversationItemId, ConversationItemResult, ConversationItemStorage,
        ConversationItemStorageError, ConversationMetadata, ConversationResult,
        ConversationStorage, ConversationStorageError, ListParams, NewConversation,
        NewConversationItem, ResponseId, ResponseResult, ResponseStorage, ResponseStorageError,
        SortOrder, StoreContactError, StoredResponse, TERMINAL_RESPONSE_STATUSES,
    },
    schema::SchemaConfig,
};

pub(crate) struct RedisStore {
    pool: Pool,
    retention_days: Option<u64>,
    pub(crate) schema: Arc<SchemaConfig>,
}

impl RedisStore {
    pub fn new(config: RedisConfig) -> Result<Self, String> {
        let schema = config.schema.clone().unwrap_or_default();
        schema.validate()?;
        let schema = Arc::new(schema);

        // The `bounded` wrappers the factory installs bound each call as a whole. The pool and the
        // client library bound their own steps (connect, response, pool wait, create, recycle) at
        // twice that: backstops that clean up after a call the wrapper already answered, never the
        // first to fire. The library's defaults (500 ms response, 1 s connection) failed every call
        // to a store a few hundred milliseconds away.
        let backstop = config.op_timeout().saturating_mul(2);
        let connection = AsyncConnectionConfig::new()
            .set_connection_timeout(Some(backstop))
            .set_response_timeout(Some(backstop));
        let manager = Manager::new_with_config(config.url.as_str(), connection)
            .map_err(|e| format!("Invalid Redis connection URL: {e}"))?;
        let mut pool_config = PoolConfig::new(config.pool_max);
        pool_config.timeouts = Timeouts {
            wait: Some(backstop),
            create: Some(backstop),
            recycle: Some(backstop),
        };
        let pool = Pool::builder(manager)
            .config(pool_config)
            .runtime(Runtime::Tokio1)
            .build()
            .map_err(|e| format!("Failed to build Redis connection pool: {e}"))?;
        Ok(Self {
            pool,
            retention_days: config.retention_days,
            schema,
        })
    }

    /// Start-up contact: one connection and one round trip within `bound`, so a store that
    /// refuses the connection, or accepts it and never answers, is a verdict before the gateway
    /// serves.
    pub(crate) async fn contact(&self, bound: Duration) -> Result<(), StoreContactError> {
        let round_trip = async {
            let mut conn = self.pool.get().await.map_err(|e| e.to_string())?;
            redis::cmd("PING")
                .query_async::<String>(&mut *conn)
                .await
                .map_err(|e| e.to_string())?;
            Ok::<(), String>(())
        };
        match tokio::time::timeout(bound, round_trip).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(cause)) => Err(StoreContactError::Failed(cause)),
            Err(_elapsed) => Err(StoreContactError::NoAnswer),
        }
    }

    /// The retention of a stored record and of the keys that go with it, in
    /// seconds; `None` when records are kept for good.
    fn retention_seconds(&self) -> Option<u64> {
        self.retention_days.map(|days| days * 24 * 60 * 60)
    }

    /// Appends the expiry of an index key that lists records (a conversation's items, a safety
    /// identifier's responses): the retention counted from this write, so the index lives as long
    /// as the newest record it lists could and then goes by itself. Nothing when records are kept
    /// for good.
    fn expire_index(&self, pipe: &mut redis::Pipeline, key: &str) {
        if let Some(seconds) = self.retention_seconds() {
            pipe.expire(key, seconds as i64).ignore();
        }
    }
}

impl Clone for RedisStore {
    fn clone(&self) -> Self {
        Self {
            pool: self.pool.clone(),
            retention_days: self.retention_days,
            schema: self.schema.clone(),
        }
    }
}

pub(super) struct RedisConversationStorage {
    store: RedisStore,
}

impl RedisConversationStorage {
    pub fn new(store: RedisStore) -> Self {
        Self { store }
    }

    /// A pooled connection, or this store's error for an unavailable pool.
    async fn conn(&self) -> Result<Connection, ConversationStorageError> {
        self.store
            .pool
            .get()
            .await
            .map_err(|e| ConversationStorageError::pool_unavailable(&e))
    }

    fn conversation_key(&self, id: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:conversation:{id}"),
            None => format!("conversation:{id}"),
        }
    }

    fn parse_metadata(
        metadata: Option<String>,
    ) -> Result<Option<ConversationMetadata>, ConversationStorageError> {
        parse_conversation_metadata(metadata).map_err(ConversationStorageError::StorageError)
    }

    /// The tenant stored on a conversation's hash: `None` when the schema
    /// skips the column or the record carries none.
    async fn read_tenant(
        &self,
        conn: &mut Connection,
        key: &str,
    ) -> Result<Option<String>, ConversationStorageError> {
        let s = &self.store.schema.conversations;
        if s.is_skipped("tenant") {
            return Ok(None);
        }
        conn.hget(key, s.col("tenant"))
            .await
            .map_err(ConversationStorageError::from_redis)
    }
}

#[async_trait]
impl ConversationStorage for RedisConversationStorage {
    async fn create_conversation(
        &self,
        input: NewConversation,
    ) -> Result<Conversation, ConversationStorageError> {
        let conversation = Conversation::new(input);
        let id_str = conversation.id.0.as_str();
        let created_at: DateTime<Utc> = conversation.created_at;
        let metadata_json = conversation
            .metadata
            .as_ref()
            .map(serde_json::to_string)
            .transpose()?;

        let s = &self.store.schema.conversations;

        let mut conn = self.conn().await?;
        let key = self.conversation_key(id_str);

        let mut pipe = redis::pipe();
        pipe.hset(&key, s.col("id"), id_str);
        if !s.is_skipped("created_at") {
            pipe.hset(&key, s.col("created_at"), created_at.to_rfc3339());
        }
        if !s.is_skipped("metadata") {
            if let Some(meta) = metadata_json {
                pipe.hset(&key, s.col("metadata"), meta);
            }
        }
        if !s.is_skipped("tenant") {
            if let Some(tenant) = &conversation.tenant {
                pipe.hset(&key, s.col("tenant"), tenant);
            }
        }

        let hook_extra = current_extra_columns().unwrap_or_default();
        for (name, val) in resolve_extra_column_values(s, &hook_extra) {
            if let Some(v) = val {
                pipe.hset(&key, name, v);
            }
        }

        if let Some(days) = self.store.retention_days {
            pipe.expire(&key, (days * 24 * 60 * 60) as i64);
        }

        pipe.query_async::<()>(&mut conn)
            .await
            .map_err(ConversationStorageError::from_redis)?;

        Ok(conversation)
    }

    async fn get_conversation(
        &self,
        id: &ConversationId,
    ) -> Result<Option<Conversation>, ConversationStorageError> {
        let s = &self.store.schema.conversations;

        let id_str = id.0.as_str();
        let key = self.conversation_key(id_str);
        let mut conn = self.conn().await?;

        let exists: bool = conn
            .exists(&key)
            .await
            .map_err(ConversationStorageError::from_redis)?;
        if !exists {
            return Ok(None);
        }

        let created_at = if s.is_skipped("created_at") {
            Utc::now()
        } else {
            let created_at_str: String = conn
                .hget(&key, s.col("created_at"))
                .await
                .map_err(ConversationStorageError::from_redis)?;
            DateTime::parse_from_rfc3339(&created_at_str)
                .map_err(|e| ConversationStorageError::StorageError(e.to_string()))?
                .with_timezone(&Utc)
        };

        let metadata = if s.is_skipped("metadata") {
            None
        } else {
            let metadata_json: Option<String> = conn
                .hget(&key, s.col("metadata"))
                .await
                .map_err(ConversationStorageError::from_redis)?;
            Self::parse_metadata(metadata_json)?
        };

        let tenant = self.read_tenant(&mut conn, &key).await?;
        Ok(Some(Conversation::with_parts(
            id.clone(),
            created_at,
            metadata,
            tenant,
        )))
    }

    async fn update_conversation(
        &self,
        id: &ConversationId,
        metadata: Option<ConversationMetadata>,
    ) -> Result<Option<Conversation>, ConversationStorageError> {
        let s = &self.store.schema.conversations;

        let id_str = id.0.as_str();
        let key = self.conversation_key(id_str);
        let mut conn = self.conn().await?;

        let exists: bool = conn
            .exists(&key)
            .await
            .map_err(ConversationStorageError::from_redis)?;
        if !exists {
            return Ok(None);
        }

        if !s.is_skipped("metadata") {
            let col_meta = s.col("metadata");
            let metadata_json = metadata.as_ref().map(serde_json::to_string).transpose()?;

            if let Some(meta) = metadata_json {
                conn.hset::<_, _, _, ()>(&key, col_meta, meta)
                    .await
                    .map_err(ConversationStorageError::from_redis)?;
            } else {
                conn.hdel::<_, _, ()>(&key, col_meta)
                    .await
                    .map_err(ConversationStorageError::from_redis)?;
            }
        }

        let created_at = if s.is_skipped("created_at") {
            Utc::now()
        } else {
            let col_created = s.col("created_at");
            let created_at_str: String = conn
                .hget(&key, col_created)
                .await
                .map_err(ConversationStorageError::from_redis)?;
            DateTime::parse_from_rfc3339(&created_at_str)
                .map_err(|e| ConversationStorageError::StorageError(e.to_string()))?
                .with_timezone(&Utc)
        };

        let tenant = self.read_tenant(&mut conn, &key).await?;
        Ok(Some(Conversation::with_parts(
            id.clone(),
            created_at,
            metadata,
            tenant,
        )))
    }

    async fn delete_conversation(&self, id: &ConversationId) -> ConversationResult<bool> {
        let id_str = id.0.as_str();
        let key = self.conversation_key(id_str);
        let items_key = format!("{key}:items");

        let mut conn = self.conn().await?;

        // The pipeline answers one count per DEL (the conversation key, then
        // its item index); the conversation existed if its key was deleted.
        let (deleted, _item_index_deleted): (usize, usize) = redis::pipe()
            .del(&key)
            .del(&items_key)
            .query_async(&mut conn)
            .await
            .map_err(ConversationStorageError::from_redis)?;

        Ok(deleted > 0)
    }
}

pub(super) struct RedisConversationItemStorage {
    store: RedisStore,
}

impl RedisConversationItemStorage {
    pub fn new(store: RedisStore) -> Self {
        Self { store }
    }

    /// A pooled connection, or this store's error for an unavailable pool.
    async fn conn(&self) -> Result<Connection, ConversationItemStorageError> {
        self.store
            .pool
            .get()
            .await
            .map_err(|e| ConversationItemStorageError::pool_unavailable(&e))
    }

    fn item_key(&self, id: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:item:{id}"),
            None => format!("item:{id}"),
        }
    }

    fn conv_items_key(&self, conv_id: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:conversation:{conv_id}:items"),
            None => format!("conversation:{conv_id}:items"),
        }
    }

    /// Parses a Redis hash into a `ConversationItem`; corrupt data is an error, not a default.
    /// Fields listed in `skip_columns` use defaults, as they were not stored.
    fn build_item_from_map(
        &self,
        map: &HashMap<String, String>,
        fallback_id: &str,
    ) -> Result<ConversationItem, ConversationItemStorageError> {
        let si = &self.store.schema.conversation_items;

        let col_id = si.col("id");
        let id = ConversationItemId(
            map.get(col_id)
                .cloned()
                .unwrap_or_else(|| fallback_id.to_string()),
        );

        let response_id = if si.is_skipped("response_id") {
            None
        } else {
            map.get(si.col("response_id")).cloned()
        };

        let item_type = if si.is_skipped("item_type") {
            "message".to_string()
        } else {
            let col_item_type = si.col("item_type");
            map.get(col_item_type)
                .filter(|s| !s.is_empty())
                .cloned()
                .ok_or_else(|| {
                    ConversationItemStorageError::StorageError(format!(
                        "item {fallback_id} missing {col_item_type}"
                    ))
                })?
        };

        let role = if si.is_skipped("role") {
            None
        } else {
            map.get(si.col("role")).cloned()
        };

        let status = if si.is_skipped("status") {
            None
        } else {
            map.get(si.col("status")).cloned()
        };

        let content = if si.is_skipped("content") {
            Value::Null
        } else {
            match map.get(si.col("content")) {
                Some(s) => serde_json::from_str(s)
                    .map_err(ConversationItemStorageError::SerializationError)?,
                None => Value::Null,
            }
        };

        let created_at = if si.is_skipped("created_at") {
            Utc::now()
        } else {
            let col_created = si.col("created_at");
            let created_at_str = map.get(col_created).ok_or_else(|| {
                ConversationItemStorageError::StorageError(format!(
                    "item {fallback_id} missing {col_created}"
                ))
            })?;
            DateTime::parse_from_rfc3339(created_at_str)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|e| {
                    ConversationItemStorageError::StorageError(format!(
                        "item {fallback_id} invalid {col_created}: {e}"
                    ))
                })?
        };
        let tenant = if si.is_skipped("tenant") {
            None
        } else {
            map.get(si.col("tenant")).cloned()
        };

        Ok(ConversationItem {
            id,
            response_id,
            item_type,
            role,
            content,
            status,
            created_at,
            tenant,
        })
    }
}

/// How many ids a read of a conversation's index asks: from the head the caller's count and
/// one more (tells whether a link stands behind the count); behind a cursor 32 more (the cursor
/// and the links that share its score). A sum past `isize::MAX` is asked as that value, which
/// no index holds; added and cast unchecked it overflows or wraps.
fn index_count(limit: usize, behind_cursor: bool) -> isize {
    let slack = if behind_cursor { 32 } else { 1 };
    isize::try_from(limit.saturating_add(slack)).unwrap_or(isize::MAX)
}

/// The fewest rows a list read asks behind a batch that held an expired row.
const EXPIRED_STRIDE: usize = 32;

/// One read of a conversation's index.
struct Links {
    /// The ids in the order of the read: from the cursor on where the index holds it
    /// (the cursor and the links that share its score first), else from the start.
    ids: Vec<String>,
    /// The index holds the cursor of the read.
    behind_cursor: bool,
    /// The index answered every id asked for, so it may hold more.
    full: bool,
}

/// What the index tells of the links that share a cursor's score.
#[derive(Default)]
struct Tied {
    /// How many links share the score, the cursor among them: none where the index does
    /// not hold the cursor.
    links: usize,
    /// How many of them read before the cursor.
    before: usize,
}

/// The reads of the store behind a list read, so that a test drives [`list_walk`]
/// against a scripted index.
trait LinkReads {
    fn newest_first(&self) -> bool;

    /// One read of the index for `count` links behind `after`: [`index_count`] ids. A
    /// read behind a cursor the index holds leaves out the first `skip` of them.
    fn links(
        &mut self,
        after: Option<&str>,
        count: usize,
        skip: usize,
    ) -> impl Future<Output = ConversationItemResult<Links>> + Send;

    /// The links of the index that share the score of `after`: how many, itself among
    /// them, and how many of them read before it. None where the index does not hold it.
    fn tied(&mut self, after: &str) -> impl Future<Output = ConversationItemResult<Tied>> + Send;

    /// Appends the rows of `ids` that are still there, none past `limit` rows in `items`,
    /// and answers how many were there.
    fn rows(
        &mut self,
        ids: &[String],
        items: &mut Vec<ConversationItem>,
        limit: usize,
    ) -> impl Future<Output = ConversationItemResult<usize>> + Send;
}

/// The ids a list read keeps of one read of the index, `count` at most behind the
/// cursor, and whether the index may hold more behind them: it answered every id asked
/// for, the cut dropped ids behind the kept ones, or the read does not hold the cursor
/// its score read found (the link left the index between the two commands of the
/// read), which tells nothing of what stands behind the cursor.
fn cut(links: Links, cursor: Option<&str>, count: usize) -> (Vec<String>, bool) {
    let Links {
        mut ids,
        behind_cursor,
        full,
    } = links;
    let Some(cursor) = cursor.filter(|_| behind_cursor) else {
        ids.truncate(count);
        return (ids, full);
    };
    let at = ids.iter().position(|id| id == cursor);
    let behind = at.map_or(ids.len(), |at| at + 1);
    let more = full || at.is_none() || ids.len() - behind > count;
    (ids.into_iter().skip(behind).take(count).collect(), more)
}

/// Whether a read behind `cursor` answered every id asked for and holds no link behind
/// the cursor: the cursor is its last link, or stands later among the links that share
/// its score than the read reached. [`cut`] keeps nothing of such a read.
fn holds_none_behind(links: &Links, cursor: &str) -> bool {
    links.behind_cursor
        && links.full
        && links
            .ids
            .iter()
            .position(|id| id == cursor)
            .is_none_or(|at| at + 1 == links.ids.len())
}

/// A read behind a cursor, read on where it holds no link behind the cursor.
///
/// Such a read starts at the first link that shares the cursor's score, so with `count + 31`
/// such links or more before the cursor a full read ends at or before the cursor, and the list
/// read would keep none of it over live rows. Further reads start a whole number of steps in (a
/// step is a full read less its last link), so a cursor that ended one read stands first in the
/// next. The index tells once how many links share the cursor's score and how many read before
/// it ([`Tied`]); the first further read starts at the step that holds the cursor's place: with
/// no link moving meanwhile, one count and one further read. If that read does not hold the
/// cursor with a link behind it, a link moved meanwhile and the further reads take every step
/// from the first. A read that holds a link behind its cursor, or that the index did not fill,
/// asks nothing more, and none starts past the links that share the score, so a link leaving
/// the index meanwhile cannot send the read through the whole index.
///
/// A further read is the answer only where it holds the cursor. One that does not (a link before
/// the cursor left the index meanwhile, or the cursor itself did) tells nothing of what stands
/// behind the cursor, so the first read stays the answer: [`cut`] keeps none of it and more may
/// follow.
async fn read_on_to_cursor<R: LinkReads + Send>(
    reads: &mut R,
    links: Links,
    cursor: &str,
    count: usize,
) -> ConversationItemResult<Links> {
    if !holds_none_behind(&links, cursor) {
        return Ok(links);
    }
    let tied = reads.tied(cursor).await?;
    // A full read less its last link, which stands first in the next read.
    let step = links.ids.len().saturating_sub(1);
    // The step that holds the cursor's place, the first step at least: where a walk of every
    // step from the first ends.
    let place = tied
        .before
        .checked_rem(step)
        .map_or(step, |past| (tied.before - past).max(step));
    // A count of as many links before the cursor as share its score, or more, names no place among
    // them: the cursor was written again behind the read of its score. Where they fill a step or
    // more, the read at that place starts past the cursor and is not asked.
    let past_the_links = tied.before >= tied.links && tied.links >= step;
    if place > step && !past_the_links {
        let on = reads.links(Some(cursor), count, place).await?;
        if !holds_none_behind(&on, cursor) && on.ids.iter().any(|id| id == cursor) {
            return Ok(on);
        }
        // A link moved meanwhile and the cursor left that step: every step from the first.
    }
    let mut skip = step;
    while skip < tied.links {
        let on = reads.links(Some(cursor), count, skip).await?;
        if !holds_none_behind(&on, cursor) {
            let holds_cursor = on.ids.iter().any(|id| id == cursor);
            return Ok(if holds_cursor { on } else { links });
        }
        skip += on.ids.len().saturating_sub(1).max(1);
    }
    Ok(links)
}

/// A list read over `reads`: `limit` rows behind `after`.
///
/// The first batch is the whole read unless it leaves rows owed while the index may hold more.
/// Two things do that: a row that expired (its link stays in the index, so a batch can come back
/// short while live rows follow), and 32 or more links that share a cursor's score and read
/// before it (the room [`index_count`] asks past the count; a read behind a cursor starts at the
/// first link of its score). Only then does the read go on behind the last link it read, asking
/// the rows owed, [`EXPIRED_STRIDE`] at least.
///
/// A link written again between two batches comes back behind the cursor: its row is listed once,
/// the batch that read it again is short by it as by an expired row, and the next batch starts
/// behind the last link read. A further batch that brings no live row, or whose every link is
/// listed already, ends the read: a run of expired rows that fills a batch reads as the end of the
/// list, and an index whose rows all expired is not walked to its end. Every other further batch
/// brought a new row and left the count short, so a read asks `limit` further batches at most.
/// Newest first, a batch that held a live row and ends in an expired one ends the read too:
/// retention takes rows in link order, so nothing older is live.
///
/// A cursor late among links that share its score, the caller's or the read's own: a read of the
/// index that holds no link behind it is read on to the cursor ([`read_on_to_cursor`]), so the
/// page lists the rows behind the cursor.
///
/// The read also answers whether the list ended behind the rows it lists: `true` only where the
/// index holds no link behind the last link the read read and that link is the last row listed;
/// with no link read, where the index holds none behind the cursor. A link behind the last row
/// leaves it `false`, also one whose row expired or lies past the count, and so does a read that
/// ends on its own cursor.
async fn list_walk<R: LinkReads + Send>(
    reads: &mut R,
    mut after: Option<String>,
    limit: usize,
) -> ConversationItemResult<(Vec<ConversationItem>, bool)> {
    let mut items: Vec<ConversationItem> = Vec::new();
    let mut count = limit;
    let mut first = true;
    let mut ended = false;
    loop {
        let mut links = reads.links(after.as_deref(), count, 0).await?;
        if let Some(cursor) = after.as_deref() {
            links = read_on_to_cursor(reads, links, cursor, count).await?;
        }
        // A caller's cursor the index does not hold reads from the start; the read's
        // own, a link that left the index meanwhile, ends the read.
        if !first && !links.behind_cursor {
            break;
        }
        let (mut ids, more) = cut(links, after.as_deref(), count);
        // A batch that brings no link: the list ended where the index holds none behind
        // the cursor and, in a further batch, that cursor is the last row listed.
        ended = !more
            && ids.is_empty()
            && (first || after.as_ref() == items.last().map(|item| &item.id.0));
        // The last link read where the drop takes it: the next batch starts behind it.
        let mut listed_last = None;
        if !first {
            // A link written again between two batches is read twice: its row is listed once.
            let listed: HashSet<&str> = items.iter().map(|item| item.id.0.as_str()).collect();
            if ids.last().is_some_and(|id| listed.contains(id.as_str())) {
                listed_last = ids.pop();
            }
            ids.retain(|id| !listed.contains(id.as_str()));
        }
        if ids.is_empty() {
            break;
        }
        let live = reads.rows(&ids, &mut items, limit).await?;
        // A batch that brought links: the list ended where the index holds none behind
        // them and the last of them is the last row listed. A link whose row expired,
        // was listed before or lies past the count stands behind the rows.
        ended = !more && listed_last.is_none() && items.last().map(|item| &item.id.0) == ids.last();
        let owed = limit.saturating_sub(items.len());
        let run_of_expired = !first && live == 0;
        // Newest first, nothing older than an expired row is live where retention took it:
        // a batch that held a live row and ends in an expired one ends the read. Its last
        // link was live where the last row built is its own: a batch that owes rows built
        // every live row it read.
        let expired_tail =
            reads.newest_first() && live > 0 && items.last().map(|item| &item.id.0) != ids.last();
        // The read goes on while it owes rows and the index may hold more: the batch held
        // an expired row or a link listed before, or links that share its cursor's score
        // took the room of the read.
        if owed == 0 || !more || run_of_expired || expired_tail {
            break;
        }
        after = listed_last.or_else(|| ids.into_iter().next_back());
        count = owed.max(EXPIRED_STRIDE);
        first = false;
    }
    Ok((items, ended))
}

/// The store's reads of one list read: a conversation's index and the rows of its
/// links, on one connection.
struct IndexReads<'a> {
    storage: &'a RedisConversationItemStorage,
    conn: Connection,
    key: String,
    order: SortOrder,
}

impl LinkReads for IndexReads<'_> {
    fn newest_first(&self) -> bool {
        self.order == SortOrder::Desc
    }

    async fn links(
        &mut self,
        after: Option<&str>,
        count: usize,
        skip: usize,
    ) -> ConversationItemResult<Links> {
        let mut min = "-inf".to_string();
        let mut max = "+inf".to_string();
        let mut behind_cursor = false;

        if let Some(after_id) = after {
            let score: Option<f64> = self
                .conn
                .zscore(&self.key, after_id)
                .await
                .map_err(ConversationItemStorageError::from_redis)?;
            if let Some(s) = score {
                behind_cursor = true;
                match self.order {
                    SortOrder::Asc => min = s.to_string(),
                    SortOrder::Desc => max = s.to_string(),
                }
            }
        }

        let fetch_limit = index_count(count, behind_cursor);
        // Only a read behind a cursor the index holds starts at the links of one score.
        let offset = if behind_cursor {
            isize::try_from(skip).unwrap_or(isize::MAX)
        } else {
            0
        };

        let ids: Vec<String> = match self.order {
            SortOrder::Asc => self
                .conn
                .zrangebyscore_limit(&self.key, min, max, offset, fetch_limit)
                .await
                .map_err(ConversationItemStorageError::from_redis)?,
            SortOrder::Desc => self
                .conn
                .zrevrangebyscore_limit(&self.key, max, min, offset, fetch_limit)
                .await
                .map_err(ConversationItemStorageError::from_redis)?,
        };
        let full = isize::try_from(ids.len()).is_ok_and(|n| n >= fetch_limit);

        Ok(Links {
            ids,
            behind_cursor,
            full,
        })
    }

    async fn tied(&mut self, after: &str) -> ConversationItemResult<Tied> {
        let score: Option<f64> = self
            .conn
            .zscore(&self.key, after)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;
        let Some(score) = score.map(|s| s.to_string()) else {
            return Ok(Tied::default());
        };
        // One state of the index: the links of the score, the place of the cursor in the
        // order of the read and the links of the scores that read before its own.
        let open = format!("({score}");
        let mut pipe = redis::pipe();
        pipe.atomic().zcount(&self.key, &score, &score);
        match self.order {
            SortOrder::Asc => pipe
                .zrank(&self.key, after)
                .zcount(&self.key, "-inf", &open),
            SortOrder::Desc => pipe
                .zrevrank(&self.key, after)
                .zcount(&self.key, &open, "+inf"),
        };
        let (links, rank, ahead): (usize, Option<usize>, usize) = pipe
            .query_async(&mut self.conn)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;
        // A cursor that left the index behind the score read has no place: the further
        // reads then start at the first step.
        let before = rank.map_or(0, |rank| rank.saturating_sub(ahead));
        Ok(Tied { links, before })
    }

    async fn rows(
        &mut self,
        ids: &[String],
        items: &mut Vec<ConversationItem>,
        limit: usize,
    ) -> ConversationItemResult<usize> {
        let mut pipe = redis::pipe();
        for iid in ids {
            pipe.hgetall(self.storage.item_key(iid));
        }

        let results: Vec<HashMap<String, String>> = pipe
            .query_async(&mut self.conn)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;

        // A further batch reads more rows than the read owes: none is built past the count.
        let mut live = 0;
        items.reserve_exact(results.len().min(limit.saturating_sub(items.len())));
        for (i, map) in results.into_iter().enumerate() {
            if map.is_empty() {
                continue;
            }

            live += 1;
            if items.len() < limit {
                items.push(self.storage.build_item_from_map(&map, &ids[i])?);
            }
        }

        Ok(live)
    }
}

/// The sorted-set score of a conversation link: `added_at` in milliseconds, with the microseconds
/// as the fraction. Links a microsecond apart keep their order (on whole milliseconds they tied,
/// and Redis orders a tie by the member, the random item id). A whole-millisecond stamp scores
/// as plain milliseconds, so links already stored keep their place.
fn link_score(added_at: DateTime<Utc>) -> f64 {
    added_at.timestamp_micros() as f64 / 1000.0
}

/// The write of [`ConversationItemStorage::create_item`], one run on the server: the hash under
/// `KEYS[1]` is written (its fields `ARGV[2..]`, in pairs; its expiry `ARGV[1]`, in seconds, when
/// not empty) only when no key exists under the id, and an empty table is answered then. An
/// existing hash is answered as it is (`HGETALL`) and left untouched, so a second create under
/// an id is the stored item on this backend as on the others.
const CREATE_ITEM_SCRIPT: &str = "
if redis.call('EXISTS', KEYS[1]) == 1 then return redis.call('HGETALL', KEYS[1]) end
for i = 2, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end
if ARGV[1] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return {}
";

/// [`CREATE_ITEM_SCRIPT`] as the client runs it, built once: its text and the hash the server
/// knows it by are the same at every item write.
static CREATE_ITEM: LazyLock<redis::Script> =
    LazyLock::new(|| redis::Script::new(CREATE_ITEM_SCRIPT));

#[async_trait]
impl ConversationItemStorage for RedisConversationItemStorage {
    async fn create_item(
        &self,
        item: NewConversationItem,
    ) -> Result<ConversationItem, ConversationItemStorageError> {
        let NewConversationItem {
            id: opt_id,
            response_id,
            item_type,
            role,
            content,
            status,
            tenant,
        } = item;
        let id = opt_id.unwrap_or_else(|| make_item_id(&item_type));
        let created_at = Utc::now();
        let content_json = serde_json::to_string(&content)?;

        let conversation_item = ConversationItem {
            id,
            response_id,
            item_type,
            role,
            content,
            status,
            created_at,
            tenant,
        };

        let si = &self.store.schema.conversation_items;
        let id_str = conversation_item.id.0.as_str();
        let key = self.item_key(id_str);

        let mut conn = self.conn().await?;

        let mut fields: Vec<(&str, String)> = vec![(si.col("id"), id_str.to_string())];
        if !si.is_skipped("response_id") {
            if let Some(rid) = &conversation_item.response_id {
                fields.push((si.col("response_id"), rid.clone()));
            }
        }
        if !si.is_skipped("item_type") {
            fields.push((si.col("item_type"), conversation_item.item_type.clone()));
        }
        if !si.is_skipped("role") {
            if let Some(r) = &conversation_item.role {
                fields.push((si.col("role"), r.clone()));
            }
        }
        if !si.is_skipped("content") {
            fields.push((si.col("content"), content_json));
        }
        if !si.is_skipped("status") {
            if let Some(s) = &conversation_item.status {
                fields.push((si.col("status"), s.clone()));
            }
        }
        if !si.is_skipped("created_at") {
            fields.push((si.col("created_at"), created_at.to_rfc3339()));
        }
        if !si.is_skipped("tenant") {
            if let Some(tenant) = &conversation_item.tenant {
                fields.push((si.col("tenant"), tenant.clone()));
            }
        }

        let hook_extra = current_extra_columns().unwrap_or_default();
        for (name, val) in resolve_extra_column_values(si, &hook_extra) {
            if let Some(v) = val {
                fields.push((name, v));
            }
        }

        // One run on the server: the hash is written only when nothing is stored under the id,
        // and an existing hash is answered as it is, so a second create under an id is the
        // stored item here as on every backend.
        let retention = self
            .store
            .retention_seconds()
            .map(|seconds| seconds.to_string())
            .unwrap_or_default();
        let mut invocation = CREATE_ITEM.key(&key);
        invocation.arg(retention);
        for (field, value) in &fields {
            invocation.arg(*field).arg(value);
        }
        let stored: HashMap<String, String> = invocation
            .invoke_async(&mut conn)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;
        if stored.is_empty() {
            return Ok(conversation_item);
        }
        self.build_item_from_map(&stored, id_str)
    }

    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()> {
        let cid = conversation_id.0.as_str();
        let iid = item_id.0.as_str();
        let key = self.conv_items_key(cid);

        let score = link_score(added_at);

        let mut conn = self.conn().await?;
        let mut pipe = redis::pipe();
        pipe.zadd(&key, iid, score).ignore();
        self.store.expire_index(&mut pipe, &key);
        pipe.query_async::<()>(&mut *conn)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;

        Ok(())
    }

    async fn link_items(
        &self,
        conversation_id: &ConversationId,
        items: &[(ConversationItemId, DateTime<Utc>)],
    ) -> ConversationItemResult<()> {
        if items.is_empty() {
            return Ok(());
        }

        let cid = conversation_id.0.as_str();
        let key = self.conv_items_key(cid);

        let mut conn = self.conn().await?;

        let mut pipe = redis::pipe();
        for (item_id, added_at) in items {
            let score = link_score(*added_at);
            pipe.zadd(&key, item_id.0.as_str(), score).ignore();
        }
        self.store.expire_index(&mut pipe, &key);
        pipe.query_async::<()>(&mut *conn)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;

        Ok(())
    }

    async fn list_items(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<Vec<ConversationItem>> {
        let (items, _) = self.list_page(conversation_id, params).await?;
        Ok(items)
    }

    /// The list read of this store with what its index knows. A read can come back
    /// short while rows follow (an expired row, links that share a score), so the list
    /// ended only where the last read of the index found no link behind the rows.
    async fn list_page(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<(Vec<ConversationItem>, bool)> {
        let cid = conversation_id.0.as_str();
        let key = self.conv_items_key(cid);
        let conn = self.conn().await?;

        let mut reads = IndexReads {
            storage: self,
            conn,
            key,
            order: params.order,
        };
        list_walk(&mut reads, params.after, params.limit).await
    }

    async fn get_item(
        &self,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<Option<ConversationItem>> {
        let iid = item_id.0.as_str();
        let key = self.item_key(iid);
        let mut conn = self.conn().await?;

        let map: HashMap<String, String> = conn
            .hgetall(&key)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;

        if map.is_empty() {
            return Ok(None);
        }

        self.build_item_from_map(&map, iid).map(Some)
    }

    async fn is_item_linked(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<bool> {
        let cid = conversation_id.0.as_str();
        let iid = item_id.0.as_str();
        let key = self.conv_items_key(cid);

        let mut conn = self.conn().await?;
        let score: Option<f64> = conn
            .zscore(&key, iid)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;

        Ok(score.is_some())
    }

    async fn delete_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<()> {
        let cid = conversation_id.0.as_str();
        let iid = item_id.0.as_str();
        let key = self.conv_items_key(cid);

        let mut conn = self.conn().await?;
        conn.zrem::<_, _, ()>(&key, iid)
            .await
            .map_err(ConversationItemStorageError::from_redis)?;

        Ok(())
    }
}

pub(super) struct RedisResponseStorage {
    store: RedisStore,
}

impl RedisResponseStorage {
    pub fn new(store: RedisStore) -> Self {
        Self { store }
    }

    /// A pooled connection, or this store's error for an unavailable pool.
    async fn conn(&self) -> Result<Connection, ResponseStorageError> {
        self.store
            .pool
            .get()
            .await
            .map_err(|e| ResponseStorageError::pool_unavailable(&e))
    }

    fn response_key(&self, id: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:response:{id}"),
            None => format!("response:{id}"),
        }
    }

    /// `ARGV[1]` of [`store_if_open_script`]: the field holding the stored
    /// object, or empty when the schema skips it. With no status to check
    /// the script writes while the record exists, as the SQL stores' plain
    /// update for the same schema does.
    fn object_field_arg(&self) -> &str {
        let sr = &self.store.schema.responses;
        if sr.is_skipped("raw_response") {
            ""
        } else {
            sr.col("raw_response")
        }
    }

    fn safety_key(&self, identifier: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:safety:{identifier}:responses"),
            None => format!("safety:{identifier}:responses"),
        }
    }

    /// The key that points from an output item id at the response that
    /// produced it: the lookup behind `item_reference` input items. Written
    /// with the response (a hash cannot be searched by a field of its JSON
    /// payload short of scanning every response) and removed with it.
    fn output_item_key(&self, item_id: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:output_item:{item_id}"),
            None => format!("output_item:{item_id}"),
        }
    }

    /// The output-item keys pointing at the responses stored under `keys`,
    /// read from each hash's `raw_response` (before the hashes go).
    async fn output_item_keys_of_many(
        &self,
        conn: &mut Connection,
        keys: &[String],
    ) -> ResponseResult<Vec<String>> {
        let sr = &self.store.schema.responses;
        if sr.is_skipped("raw_response") || keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut pipe = redis::pipe();
        for key in keys {
            pipe.hget(key, sr.col("raw_response"));
        }
        let raws: Vec<Option<String>> = pipe
            .query_async(conn)
            .await
            .map_err(ResponseStorageError::from_redis)?;
        let mut out = Vec::new();
        for raw in raws {
            let raw = parse_raw_response(raw).map_err(ResponseStorageError::StorageError)?;
            out.extend(
                output_item_ids(&raw)
                    .into_iter()
                    .map(|item_id| self.output_item_key(item_id)),
            );
        }
        Ok(out)
    }

    /// The fields of the response's hash, in the order they are written,
    /// skipping the configured `skip_columns` and appending the extra
    /// columns of hooks or defaults.
    fn hash_fields<'a>(
        &'a self,
        response: &'a StoredResponse,
    ) -> Result<Vec<(&'a str, String)>, ResponseStorageError> {
        let sr = &self.store.schema.responses;
        let mut fields: Vec<(&str, String)> = vec![(sr.col("id"), response.id.0.clone())];
        if !sr.is_skipped("previous_response_id") {
            if let Some(prev) = &response.previous_response_id {
                fields.push((sr.col("previous_response_id"), prev.0.clone()));
            }
        }
        if !sr.is_skipped("conversation_id") {
            if let Some(cid) = &response.conversation_id {
                fields.push((sr.col("conversation_id"), cid.clone()));
            }
        }
        if !sr.is_skipped("input") {
            fields.push((sr.col("input"), serde_json::to_string(&response.input)?));
        }
        if !sr.is_skipped("created_at") {
            fields.push((sr.col("created_at"), response.created_at.to_rfc3339()));
        }
        if !sr.is_skipped("safety_identifier") {
            if let Some(safety) = &response.safety_identifier {
                fields.push((sr.col("safety_identifier"), safety.clone()));
            }
        }
        if !sr.is_skipped("model") {
            if let Some(model) = &response.model {
                fields.push((sr.col("model"), model.clone()));
            }
        }
        if !sr.is_skipped("tenant") {
            if let Some(tenant) = &response.tenant {
                fields.push((sr.col("tenant"), tenant.clone()));
            }
        }
        if !sr.is_skipped("raw_response") {
            fields.push((
                sr.col("raw_response"),
                serde_json::to_string(&response.raw_response)?,
            ));
        }
        let hook_extra = current_extra_columns().unwrap_or_default();
        for (name, val) in resolve_extra_column_values(sr, &hook_extra) {
            if let Some(v) = val {
                fields.push((name, v));
            }
        }
        Ok(fields)
    }

    /// One run of `script` (a script of [`store_script`]) on the hash under `key`, answered with
    /// its verdict. Keys after `key`: the output-item keys of `raw_response`, then the index of the
    /// `identifier` entry (none: no entry). The arguments then carry the tenant check (`writer`,
    /// the tenant of the write; none: no check), the response id, the retention, the entry's score
    /// and the hash's `fields`.
    #[expect(
        clippy::too_many_arguments,
        reason = "one run of a store script: its keys and arguments, each named"
    )]
    async fn write_record(
        &self,
        script: &redis::Script,
        conn: &mut Connection,
        key: &str,
        response_id: &str,
        raw_response: &Value,
        fields: &[(&str, String)],
        writer: Option<Option<&str>>,
        identifier: Option<(String, f64)>,
    ) -> ResponseResult<String> {
        let sr = &self.store.schema.responses;
        let mut invocation = script.key(key);
        if !sr.is_skipped("raw_response") {
            for item_id in output_item_ids(raw_response) {
                invocation.key(self.output_item_key(item_id));
            }
        }
        if let Some((index, _)) = &identifier {
            invocation.key(index);
        }
        let retention = self
            .store
            .retention_seconds()
            .map(|seconds| seconds.to_string())
            .unwrap_or_default();
        let tenant_field = match writer {
            Some(_) if !sr.is_skipped("tenant") => sr.col("tenant"),
            _ => "",
        };
        let writer = writer
            .flatten()
            .map(|tenant| format!("={tenant}"))
            .unwrap_or_default();
        invocation
            .arg(self.object_field_arg())
            .arg(tenant_field)
            .arg(writer)
            .arg(response_id)
            .arg(retention);
        match identifier {
            Some((_, score)) => invocation.arg(score),
            None => invocation.arg(""),
        };
        for (field, value) in fields {
            invocation.arg(*field).arg(value);
        }
        invocation
            .invoke_async(conn)
            .await
            .map_err(ResponseStorageError::from_redis)
    }

    /// Appends to `pipe` the response's entry in the index of its safety
    /// identifier, if it has one, and the index's expiry (the retention, as
    /// the record's). Nothing when the schema skips the identifier.
    fn index_by_identifier(&self, pipe: &mut redis::Pipeline, response: &StoredResponse) {
        if let Some((safety_key, score)) = self.identifier_entry(response) {
            pipe.zadd(&safety_key, response.id.0.as_str(), score)
                .ignore();
            self.store.expire_index(pipe, &safety_key);
        }
    }

    /// The key of the index of the response's safety identifier and the
    /// score of its entry there (its creation, in milliseconds), if it has
    /// one. None when the schema skips the identifier.
    fn identifier_entry(&self, response: &StoredResponse) -> Option<(String, f64)> {
        if self.store.schema.responses.is_skipped("safety_identifier") {
            return None;
        }
        let safety = response.safety_identifier.as_deref()?;
        Some((
            self.safety_key(safety),
            response.created_at.timestamp_millis() as f64,
        ))
    }

    /// Pushes the identifier index's expiry forward with the record's, after a write that moved the
    /// record's expiry without re-indexing it (a status transition's object update). The identifier
    /// is read from the hash: the index key depends on it, so it cannot be declared to the write's
    /// script up front. Nothing without a retention, under a schema that skips the identifier, or
    /// for a record without one. Callers treat an error as bookkeeping undone, not a failed write.
    async fn refresh_identifier_index(
        &self,
        conn: &mut Connection,
        key: &str,
    ) -> ResponseResult<()> {
        let sr = &self.store.schema.responses;
        let Some(seconds) = self.store.retention_seconds() else {
            return Ok(());
        };
        if sr.is_skipped("safety_identifier") {
            return Ok(());
        }
        let safety: Option<String> = conn
            .hget(key, sr.col("safety_identifier"))
            .await
            .map_err(ResponseStorageError::from_redis)?;
        if let Some(safety) = safety {
            conn.expire::<_, ()>(self.safety_key(&safety), seconds as i64)
                .await
                .map_err(ResponseStorageError::from_redis)?;
        }
        Ok(())
    }

    /// Build a `StoredResponse` from the Redis hash map returned by `HGETALL`.
    /// Fields listed in `skip_columns` use defaults since they were not stored.
    fn build_response_from_map(
        &self,
        map: HashMap<String, String>,
        fallback_id: &str,
    ) -> Result<StoredResponse, ResponseStorageError> {
        let s = &self.store.schema.responses;

        let col_id = s.col("id");
        let id = ResponseId(
            map.get(col_id)
                .cloned()
                .unwrap_or_else(|| fallback_id.to_string()),
        );

        let previous_response_id = if s.is_skipped("previous_response_id") {
            None
        } else {
            map.get(s.col("previous_response_id"))
                .map(|v| ResponseId(v.clone()))
        };
        let conversation_id = if s.is_skipped("conversation_id") {
            None
        } else {
            map.get(s.col("conversation_id")).cloned()
        };

        let input = if s.is_skipped("input") {
            Value::Array(vec![])
        } else {
            parse_json_value(map.get(s.col("input")).cloned())
                .map_err(ResponseStorageError::StorageError)?
        };

        let created_at = if s.is_skipped("created_at") {
            Utc::now()
        } else {
            let col_created = s.col("created_at");
            let created_at_str = map.get(col_created).ok_or_else(|| {
                ResponseStorageError::StorageError(format!(
                    "response {fallback_id} missing {col_created}"
                ))
            })?;
            DateTime::parse_from_rfc3339(created_at_str)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|e| {
                    ResponseStorageError::StorageError(format!(
                        "response {fallback_id} invalid {col_created}: {e}"
                    ))
                })?
        };

        let safety_identifier = if s.is_skipped("safety_identifier") {
            None
        } else {
            map.get(s.col("safety_identifier")).cloned()
        };
        let model = if s.is_skipped("model") {
            None
        } else {
            map.get(s.col("model")).cloned()
        };
        let raw_response = if s.is_skipped("raw_response") {
            Value::Null
        } else {
            parse_raw_response(map.get(s.col("raw_response")).cloned())
                .map_err(ResponseStorageError::StorageError)?
        };
        let tenant = if s.is_skipped("tenant") {
            None
        } else {
            map.get(s.col("tenant")).cloned()
        };

        Ok(StoredResponse {
            id,
            previous_response_id,
            input,
            created_at,
            safety_identifier,
            model,
            conversation_id,
            raw_response,
            tenant,
        })
    }

    /// The responses stored under `response_ids`, in that order, those that hold `identifier` and
    /// that the caller's `tenant` may see; with them the ids whose hash is gone (the retention took
    /// it), which belong in no index any more.
    ///
    /// A store adds an id to the index of the identifier it writes and takes it out of no other, so
    /// a response stored again under another identifier keeps its id in the index of the first. Its
    /// record tells the identifier it holds: such an id is no response of `identifier`, and it
    /// stays in that index until its record is gone.
    async fn visible_responses(
        &self,
        conn: &mut Connection,
        response_ids: &[String],
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<(Vec<StoredResponse>, Vec<String>)> {
        if response_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut pipe = redis::pipe();
        for id in response_ids {
            pipe.hgetall(self.response_key(id));
        }
        let results: Vec<HashMap<String, String>> = pipe
            .query_async(conn)
            .await
            .map_err(ResponseStorageError::from_redis)?;

        let mut out: Vec<StoredResponse> = Vec::with_capacity(results.len());
        let mut gone: Vec<String> = Vec::new();
        for (i, map) in results.into_iter().enumerate() {
            if map.is_empty() {
                gone.push(response_ids[i].clone());
                continue;
            }
            let response = self.build_response_from_map(map, &response_ids[i])?;
            if response.safety_identifier.as_deref() == Some(identifier)
                && response.is_visible_to(tenant)
            {
                out.push(response);
            }
        }
        Ok((out, gone))
    }

    /// Takes `ids` out of the identifier index under `index`, each only while its record is gone
    /// ([`TAKE_OUT_GONE_SCRIPT`]). The caller read or deleted the records by an earlier command: a
    /// response stored again under one of the ids since then keeps its place in the index.
    ///
    /// A server that answers the script with an error ([`server_answered`]) gets the plain `ZREM`
    /// behind it, which takes the ids out whatever stands under their records: there alone a
    /// response stored again since the earlier command still loses its place. A failure without an
    /// answer is returned as it is.
    async fn take_out_gone<I: AsRef<str> + Sync>(
        &self,
        conn: &mut Connection,
        index: &str,
        ids: &[I],
    ) -> ResponseResult<()> {
        self.take_out_gone_by(conn, TAKE_OUT_GONE_SCRIPT, index, ids)
            .await
    }

    /// [`Self::take_out_gone`] with the script given by its text.
    async fn take_out_gone_by<I: AsRef<str> + Sync>(
        &self,
        conn: &mut Connection,
        script: &str,
        index: &str,
        ids: &[I],
    ) -> ResponseResult<()> {
        let script = redis::Script::new(script);
        let mut invocation = script.key(index);
        for id in ids {
            invocation
                .key(self.response_key(id.as_ref()))
                .arg(id.as_ref());
        }
        let outcome: redis::RedisResult<()> = invocation.invoke_async(conn).await;
        match outcome {
            Err(answer) if server_answered(&answer) => {
                let ids: Vec<&str> = ids.iter().map(AsRef::as_ref).collect();
                conn.zrem::<_, _, ()>(index, ids)
                    .await
                    .map_err(ResponseStorageError::from_redis)
            }
            outcome => outcome.map_err(ResponseStorageError::from_redis),
        }
    }
}

#[async_trait]
impl ResponseStorage for RedisResponseStorage {
    async fn store_response(
        &self,
        response: StoredResponse,
    ) -> Result<ResponseId, ResponseStorageError> {
        let response_id = response.id.clone();
        let key = self.response_key(&response_id.0);
        let fields = self.hash_fields(&response)?;

        let mut conn = self.conn().await?;

        // The tenant check, the hash, its output-item keys, the identifier's index entry and their
        // expiries in the one round trip, as one script: a hash of another tenant is never written
        // over, and a stored record never stands without its index entry.
        let outcome = self
            .write_record(
                &STORE,
                &mut conn,
                &key,
                &response_id.0,
                &response.raw_response,
                &fields,
                Some(response.tenant.as_deref()),
                self.identifier_entry(&response),
            )
            .await?;
        if outcome == "held" {
            return Err(id_held_by_another_record());
        }

        Ok(response_id)
    }

    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> ResponseResult<ConditionalStore> {
        let key = self.response_key(&response.id.0);
        let fields = self.hash_fields(&response)?;

        let mut conn = self.conn().await?;

        // The status check, the hash write, the output-item keys and the expiry run as one script:
        // nothing closes the record between the check and the write, and the record is never stored
        // without the keys that find it, whatever becomes of the connection afterwards.
        let outcome = self
            .write_record(
                &STORE_IF_OPEN,
                &mut conn,
                &key,
                &response.id.0,
                &response.raw_response,
                &fields,
                Some(response.tenant.as_deref()),
                None,
            )
            .await?;
        match outcome.as_str() {
            "held" => Err(id_held_by_another_record()),
            "stored" => {
                // The first store made this entry (the identifier does not change between the
                // writes of one response); this refreshes the index's expiry as the script
                // refreshed the record's. The write is committed: a failure here is bookkeeping,
                // logged, and leaves the index with its earlier expiry until the next write under
                // the identifier; the caller is told what was written.
                let mut pipe = redis::pipe();
                self.index_by_identifier(&mut pipe, &response);
                if !pipe.is_empty() {
                    if let Err(e) = pipe.query_async::<()>(&mut conn).await {
                        tracing::warn!(
                            response_id = %response.id.0,
                            error = %e,
                            "the record was stored; its identifier index keeps its earlier expiry"
                        );
                    }
                }
                Ok(ConditionalStore::Stored)
            }
            "closed" => {
                drop(conn);
                Ok(match self.get_response(&response.id).await? {
                    Some(current) => ConditionalStore::Closed(Box::new(current)),
                    None => ConditionalStore::Missing,
                })
            }
            _ => Ok(ConditionalStore::Missing),
        }
    }

    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: Value,
    ) -> ResponseResult<ConditionalStore> {
        let sr = &self.store.schema.responses;
        if sr.is_skipped("raw_response") {
            // No object field: nothing a transition could move.
            return Ok(ConditionalStore::Stored);
        }
        let key = self.response_key(&id.0);
        let json_raw_response = serde_json::to_string(&raw_response)?;
        let mut conn = self.conn().await?;
        // The same script as the full store, with the object's field alone; the output-item keys
        // and the expiry follow the object in the same run.
        let outcome = self
            .write_record(
                &STORE_IF_OPEN,
                &mut conn,
                &key,
                &id.0,
                &raw_response,
                &[(sr.col("raw_response"), json_raw_response)],
                None,
                None,
            )
            .await?;
        match outcome.as_str() {
            "stored" => {
                // The script moved the record's expiry; the identifier's index follows, so the
                // record is listed under it for as long as it exists. A failure of the refresh is
                // logged: the write is committed and the index keeps its earlier expiry until the
                // next write.
                if let Err(e) = self.refresh_identifier_index(&mut conn, &key).await {
                    tracing::warn!(
                        response_id = %id.0,
                        error = %e,
                        "the record moved; its identifier index keeps its earlier expiry"
                    );
                }
                Ok(ConditionalStore::Stored)
            }
            "closed" => {
                drop(conn);
                Ok(match self.get_response(id).await? {
                    Some(current) => ConditionalStore::Closed(Box::new(current)),
                    None => ConditionalStore::Missing,
                })
            }
            _ => Ok(ConditionalStore::Missing),
        }
    }

    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> Result<Option<StoredResponse>, ResponseStorageError> {
        let id = response_id.0.as_str();
        let key = self.response_key(id);
        let mut conn = self.conn().await?;

        let map: HashMap<String, String> = conn
            .hgetall(&key)
            .await
            .map_err(ResponseStorageError::from_redis)?;

        if map.is_empty() {
            return Ok(None);
        }

        self.build_response_from_map(map, id).map(Some)
    }

    async fn find_response_by_output_item(
        &self,
        item_id: &str,
    ) -> ResponseResult<Option<StoredResponse>> {
        if self.store.schema.responses.is_skipped("raw_response") {
            return Ok(None);
        }
        let mut conn = self.conn().await?;

        let response_id: Option<String> = conn
            .get(self.output_item_key(item_id))
            .await
            .map_err(ResponseStorageError::from_redis)?;
        // `get_response` takes a pooled connection of its own: this one goes
        // back first, so the lookup holds one connection at a time.
        drop(conn);
        match response_id {
            Some(id) => self.get_response(&ResponseId(id)).await,
            None => Ok(None),
        }
    }

    async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()> {
        let sr = &self.store.schema.responses;

        let id = response_id.0.as_str();
        let key = self.response_key(id);
        let mut conn = self.conn().await?;

        let output_item_keys = self
            .output_item_keys_of_many(&mut conn, std::slice::from_ref(&key))
            .await?;

        if sr.is_skipped("safety_identifier") {
            conn.del::<_, ()>(&key)
                .await
                .map_err(ResponseStorageError::from_redis)?;
        } else {
            let col_safety = sr.col("safety_identifier");

            let (safety, ()): (Option<String>, ()) = redis::pipe()
                .atomic()
                .hget(&key, col_safety)
                .del(&key)
                .query_async(&mut conn)
                .await
                .map_err(ResponseStorageError::from_redis)?;

            // The id leaves its identifier's index only while the record is
            // still gone: a response stored again under it meanwhile keeps
            // its place.
            if let Some(s) = safety {
                self.take_out_gone(&mut conn, &self.safety_key(&s), &[id])
                    .await?;
            }
        }

        if !output_item_keys.is_empty() {
            conn.del::<_, ()>(output_item_keys)
                .await
                .map_err(ResponseStorageError::from_redis)?;
        }

        Ok(())
    }

    async fn expire_response(
        &self,
        response_id: &ResponseId,
        after: Duration,
    ) -> ResponseResult<()> {
        let key = self.response_key(response_id.0.as_str());
        let mut conn = self.conn().await?;

        // The record and the output-item keys pointing at it go together;
        // the identifier index tolerates a member whose record is gone.
        let mut keys = self
            .output_item_keys_of_many(&mut conn, std::slice::from_ref(&key))
            .await?;
        keys.push(key);
        let millis = i64::try_from(after.as_millis().max(1)).unwrap_or(i64::MAX);
        let mut pipe = redis::pipe();
        pipe.ignore_errors();
        for key in &keys {
            pipe.invoke_script(EXPIRE_IF_EARLIER.key(key).arg(millis));
        }
        let results: Vec<redis::RedisResult<i64>> = pipe
            .query_async(&mut conn)
            .await
            .map_err(ResponseStorageError::from_redis)?;
        let mut first_error = None;
        let mut retry = redis::pipe();
        retry.ignore_errors();
        for (key, result) in keys.iter().zip(results) {
            match result {
                Ok(_) => {}
                Err(e) if is_noscript(&e) => {
                    retry.invoke_script(EXPIRE_IF_EARLIER.key(key).arg(millis));
                }
                Err(e) => {
                    first_error.get_or_insert(e);
                }
            }
        }
        if !retry.is_empty() {
            if let Err(e) = EXPIRE_IF_EARLIER.load_async(&mut conn).await {
                first_error.get_or_insert(e);
            } else {
                match retry
                    .query_async::<Vec<redis::RedisResult<i64>>>(&mut conn)
                    .await
                {
                    Ok(retried) => {
                        for result in retried {
                            if let Err(e) = result {
                                first_error.get_or_insert(e);
                            }
                        }
                    }
                    Err(e) => {
                        first_error.get_or_insert(e);
                    }
                }
            }
        }
        if let Some(e) = first_error {
            return Err(ResponseStorageError::from_redis(e));
        }
        Ok(())
    }

    async fn list_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>> {
        let sr = &self.store.schema.responses;
        if sr.is_skipped("safety_identifier") {
            return Ok(Vec::new());
        }

        let key = self.safety_key(identifier);
        let mut conn = self.conn().await?;

        // The whole index, newest first: the tenant and the identifier are
        // fields of each record, so the limit applies after the records the
        // caller may not see, and those stored again under another
        // identifier, are dropped.
        let response_ids: Vec<String> = conn
            .zrevrange(&key, 0, -1)
            .await
            .map_err(ResponseStorageError::from_redis)?;

        let (mut out, gone) = self
            .visible_responses(&mut conn, &response_ids, identifier, tenant)
            .await?;
        // The ids whose hash the retention took leave the index here, each
        // only while its record is still gone.
        if !gone.is_empty() {
            self.take_out_gone(&mut conn, &key, &gone).await?;
        }
        if let Some(limit) = limit {
            out.truncate(limit);
        }
        Ok(out)
    }

    async fn delete_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<usize> {
        let sr = &self.store.schema.responses;
        if sr.is_skipped("safety_identifier") {
            return Ok(0);
        }

        let key = self.safety_key(identifier);
        let mut conn = self.conn().await?;

        let response_ids: Vec<String> = conn
            .zrange(&key, 0, -1)
            .await
            .map_err(ResponseStorageError::from_redis)?;
        if response_ids.is_empty() {
            return Ok(0);
        }

        // Only the records of this identifier that the caller may see go; the
        // others keep their place in the index; the ids whose hash is already
        // gone leave it too, each only while its record is still gone.
        let (visible, gone) = self
            .visible_responses(&mut conn, &response_ids, identifier, tenant)
            .await?;
        if !gone.is_empty() {
            self.take_out_gone(&mut conn, &key, &gone).await?;
        }
        let visible_ids: Vec<String> = visible.into_iter().map(|response| response.id.0).collect();
        let count = visible_ids.len();
        if count == 0 {
            return Ok(0);
        }

        let response_keys: Vec<String> =
            visible_ids.iter().map(|id| self.response_key(id)).collect();
        let output_item_keys = self
            .output_item_keys_of_many(&mut conn, &response_keys)
            .await?;

        let mut pipe = redis::pipe();
        for response_key in &response_keys {
            pipe.del(response_key);
        }
        for item_key in &output_item_keys {
            pipe.del(item_key);
        }
        // An index left empty goes with its last member.
        pipe.zrem(&key, &visible_ids);

        pipe.query_async::<()>(&mut conn)
            .await
            .map_err(ResponseStorageError::from_redis)?;

        Ok(count)
    }
}

/// The take-out of ids from an identifier's index, one run on the server: `KEYS[1]` the index,
/// `KEYS[2..]` the record keys of the ids `ARGV[1..]`, in the same order. An id leaves the index
/// only while no key stands under its record.
const TAKE_OUT_GONE_SCRIPT: &str = "
for i = 1, #ARGV do if redis.call('EXISTS', KEYS[i + 1]) == 0 then redis.call('ZREM', KEYS[1], ARGV[i]) end end
";

/// Whether `error` is an error the server answered, of any code: one the client knows by kind
/// or one it does not ([`redis::ErrorKind::Extension`]). A failure without an answer (a lost
/// connection, a timeout, an error of the client itself) is none.
fn server_answered(error: &redis::RedisError) -> bool {
    use redis::ErrorKind;
    matches!(error.kind(), ErrorKind::Server(_) | ErrorKind::Extension)
}

fn is_noscript(error: &redis::RedisError) -> bool {
    error.kind() == redis::ErrorKind::Server(redis::ServerErrorKind::NoScript)
}

/// [`store_script`] of [`ResponseStorage::store_response`] as the client runs it, built once:
/// its text and the hash the server knows it by are the same at every write.
static STORE: LazyLock<redis::Script> = LazyLock::new(|| redis::Script::new(&store_script(false)));

/// [`store_if_open_script`] as the client runs it, built once: its text and the hash the server
/// knows it by are the same at every conditional write.
static STORE_IF_OPEN: LazyLock<redis::Script> =
    LazyLock::new(|| redis::Script::new(&store_if_open_script()));

/// Monotonic single-key expiry (`KEYS[1]`, `ARGV[1]` = milliseconds >= 1): sets an expiry when none
/// exists (`-1`) or tightens a longer one (`ms < pttl`), leaving missing (`-2`), imminent (`0`),
/// and earlier/equal deadlines untouched. One key per call avoids `CROSSSLOT` on Redis Cluster.
const EXPIRE_IF_EARLIER_SCRIPT: &str = "
local pttl = redis.call('PTTL', KEYS[1])
local ms = tonumber(ARGV[1])
if pttl == -1 or (pttl > 0 and ms < pttl) then
  return redis.call('PEXPIRE', KEYS[1], ARGV[1])
end
return 0
";

static EXPIRE_IF_EARLIER: LazyLock<redis::Script> =
    LazyLock::new(|| redis::Script::new(EXPIRE_IF_EARLIER_SCRIPT));

/// The script of [`ResponseStorage::store_response_if_open`]:
/// [`store_script`] with the status check.
fn store_if_open_script() -> String {
    store_script(true)
}

/// The script of a response's write: `KEYS[1]` is the response's hash and `KEYS[2..]` the
/// output-item keys that point at it, then the index of its safety identifier when it has an
/// entry there. `ARGV[1]` is the name of the field holding the stored object (empty when the
/// schema skips it), `ARGV[2]` the name of the tenant field (empty: no tenant check), `ARGV[3]`
/// the tenant of the write after a `=` (empty: none), `ARGV[4]` the response id (what each
/// output-item key holds), `ARGV[5]` the retention in seconds (empty: none), `ARGV[6]` the score
/// of its identifier entry, the last key (empty: no entry, and no such key), `ARGV[7..]` the
/// hash's fields and values.
///
/// An existing hash whose tenant is not the tenant of the write (no tenant is one of its own) is
/// left as it is and answers `held`. With `check_open`, it writes only while the stored object's
/// status is not terminal ([`TERMINAL_RESPONSE_STATUSES`]) and answers `stored`, `closed`, `held`
/// or `missing`; without, `stored` or `held`. A hash that exists without the object field, or
/// without a status in it, counts as open, as a row whose object column is NULL does in the SQL
/// stores; so does every existing hash under a schema that skips the field, where the SQL stores'
/// update is plain. Only a hash that is gone is `missing`.
///
/// The fields, the output-item keys, the identifier entry and the expiries are written in the one
/// run: a record is never stored without the keys that find it, whatever becomes of the
/// connection afterwards (a retry finds the record closed and writes nothing more, so the keys
/// would never come).
fn store_script(check_open: bool) -> String {
    let open = if check_open {
        let closed = TERMINAL_RESPONSE_STATUSES
            .iter()
            .map(|status| format!("status == '{status}'"))
            .collect::<Vec<_>>()
            .join(" or ");
        format!(
            "
local raw = nil
if ARGV[1] ~= '' then raw = redis.call('HGET', KEYS[1], ARGV[1]) end
if not raw and redis.call('EXISTS', KEYS[1]) == 0 then return 'missing' end
local status = ''
if raw then
  local ok, doc = pcall(cjson.decode, raw)
  if ok and type(doc) == 'table' and type(doc['status']) == 'string' then status = doc['status'] end
end
if {closed} then return 'closed' end"
        )
    } else {
        String::new()
    };
    format!(
        "{open}
if ARGV[2] ~= '' and redis.call('EXISTS', KEYS[1]) == 1 then
  local held = redis.call('HGET', KEYS[1], ARGV[2])
  if (held and ('=' .. held) or '') ~= ARGV[3] then return 'held' end
end
for i = 7, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end
local items = #KEYS
if ARGV[6] ~= '' then items = items - 1 end
for k = 2, items do
  if ARGV[5] == '' then redis.call('SET', KEYS[k], ARGV[4]) else redis.call('SETEX', KEYS[k], ARGV[5], ARGV[4]) end
end
if ARGV[5] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[5]) end
if ARGV[6] ~= '' then
  redis.call('ZADD', KEYS[#KEYS], ARGV[6], ARGV[4])
  if ARGV[5] ~= '' then redis.call('EXPIRE', KEYS[#KEYS], ARGV[5]) end
end
return 'stored'
"
    )
}

/// The ids of the output items of a stored response (`raw_response.output[].id`).
fn output_item_ids(raw_response: &Value) -> Vec<&str> {
    raw_response
        .get("output")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("id").and_then(Value::as_str))
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
#[path = "../tests/unit/redis/tests.rs"]
mod tests;
