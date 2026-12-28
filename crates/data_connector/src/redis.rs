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
        UNSTORED_RETENTION,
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

        // The `bounded` wrappers bound each call; the pool and client bound their own steps at
        // twice that as backstops, never first to fire. Library defaults (500 ms, 1 s) fail distant
        // stores.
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

    /// In seconds; `None` when records are kept for good.
    fn retention_seconds(&self) -> Option<u64> {
        self.retention_days.map(|days| days * 24 * 60 * 60)
    }

    /// In seconds, for a write of the object `raw` over an open record. The write that closes an
    /// unstored one sets its window: a caller that loses the answer never calls `expire_response`.
    fn retention_seconds_of(&self, raw: &Value) -> Option<u64> {
        let retention = self.retention_seconds();
        if !crate::core::object_is_closed(raw) || !crate::core::object_is_unstored(raw) {
            return retention;
        }
        let window = UNSTORED_RETENTION.as_secs();
        Some(retention.map_or(window, |seconds| seconds.min(window)))
    }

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

/// Behind a cursor asks 32 more (the cursor and links sharing its score); a sum past `isize::MAX`
/// is asked as that value, since unchecked it overflows or wraps.
fn index_count(limit: usize, behind_cursor: bool) -> isize {
    let slack = if behind_cursor { 32 } else { 1 };
    isize::try_from(limit.saturating_add(slack)).unwrap_or(isize::MAX)
}

const EXPIRED_STRIDE: usize = 32;

struct Links {
    ids: Vec<String>,
    /// The index holds the cursor of the read.
    behind_cursor: bool,
    full: bool,
}

#[derive(Default)]
struct Tied {
    links: usize,
    before: usize,
}

trait LinkReads {
    fn newest_first(&self) -> bool;

    fn links(
        &mut self,
        after: Option<&str>,
        count: usize,
        skip: usize,
    ) -> impl Future<Output = ConversationItemResult<Links>> + Send;

    fn tied(&mut self, after: &str) -> impl Future<Output = ConversationItemResult<Tied>> + Send;

    fn rows(
        &mut self,
        ids: &[String],
        items: &mut Vec<ConversationItem>,
        limit: usize,
    ) -> impl Future<Output = ConversationItemResult<usize>> + Send;
}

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

fn holds_none_behind(links: &Links, cursor: &str) -> bool {
    links.behind_cursor
        && links.full
        && links
            .ids
            .iter()
            .position(|id| id == cursor)
            .is_none_or(|at| at + 1 == links.ids.len())
}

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
    let step = links.ids.len().saturating_sub(1);
    let place = tied
        .before
        .checked_rem(step)
        .map_or(step, |past| (tied.before - past).max(step));
    // As many links before the cursor as share its score, or more, means the cursor was written
    // again behind the score read; where they fill a step or more, the read at `place` is skipped.
    let past_the_links = tied.before >= tied.links && tied.links >= step;
    if place > step && !past_the_links {
        let on = reads.links(Some(cursor), count, place).await?;
        if !holds_none_behind(&on, cursor) && on.ids.iter().any(|id| id == cursor) {
            return Ok(on);
        }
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

/// The read answers whether the list ended: `true` only where the index holds no link behind the
/// last link read and that link is the last row listed, or, with no link read, none behind the
/// cursor.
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
        if !first && !links.behind_cursor {
            break;
        }
        let (mut ids, more) = cut(links, after.as_deref(), count);
        ended = !more
            && ids.is_empty()
            && (first || after.as_ref() == items.last().map(|item| &item.id.0));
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
        ended = !more && listed_last.is_none() && items.last().map(|item| &item.id.0) == ids.last();
        let owed = limit.saturating_sub(items.len());
        let run_of_expired = !first && live == 0;
        // Newest first, retention takes rows in link order, so a batch with a live row that ends in
        // an expired one ends the read.
        let expired_tail =
            reads.newest_first() && live > 0 && items.last().map(|item| &item.id.0) != ids.last();
        if owed == 0 || !more || run_of_expired || expired_tail {
            break;
        }
        after = listed_last.or_else(|| ids.into_iter().next_back());
        count = owed.max(EXPIRED_STRIDE);
        first = false;
    }
    Ok((items, ended))
}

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

/// Score is `added_at` in milliseconds with microseconds as the fraction; whole-millisecond stamps
/// score as plain milliseconds, so links already stored keep their place.
fn link_score(added_at: DateTime<Utc>) -> f64 {
    added_at.timestamp_micros() as f64 / 1000.0
}

const CREATE_ITEM_SCRIPT: &str = "
if redis.call('EXISTS', KEYS[1]) == 1 then return redis.call('HGETALL', KEYS[1]) end
for i = 2, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end
if ARGV[1] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[1]) end
return {}
";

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

    fn output_item_key(&self, item_id: &str) -> String {
        match &self.store.schema.owner {
            Some(owner) => format!("{owner}:output_item:{item_id}"),
            None => format!("output_item:{item_id}"),
        }
    }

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
        retention: Option<u64>,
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
        let retention = retention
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

    fn index_by_identifier(&self, pipe: &mut redis::Pipeline, response: &StoredResponse) {
        if let Some((safety_key, score)) = self.identifier_entry(response) {
            pipe.zadd(&safety_key, response.id.0.as_str(), score)
                .ignore();
            self.store.expire_index(pipe, &safety_key);
        }
    }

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

    /// Callers treat an error as bookkeeping undone, not a failed write.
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

    /// A response stored again under another identifier keeps its id in the first index until its
    /// record is gone; such an id is no response of `identifier`.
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

    /// Ids leave the index only while their record is gone; a server error answer falls back to
    /// plain `ZREM`, which removes them regardless. A failure without an answer is returned.
    async fn take_out_gone<I: AsRef<str> + Sync>(
        &self,
        conn: &mut Connection,
        index: &str,
        ids: &[I],
    ) -> ResponseResult<()> {
        self.take_out_gone_by(conn, TAKE_OUT_GONE_SCRIPT, index, ids)
            .await
    }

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
                self.store.retention_seconds(),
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

        // The status check and the write run as one script, so nothing closes the record between
        // them and the record is never stored without the keys that find it.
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
                self.store.retention_seconds(),
            )
            .await?;
        match outcome.as_str() {
            "held" => Err(id_held_by_another_record()),
            "stored" => {
                // The write is committed: a failure here is logged and leaves the index with its
                // earlier expiry until the next write under the identifier.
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
            return Ok(ConditionalStore::Stored);
        }
        let key = self.response_key(&id.0);
        let json_raw_response = serde_json::to_string(&raw_response)?;
        let fields = [(sr.col("raw_response"), json_raw_response)];
        let mut conn = self.conn().await?;
        let write = async |conn: &mut Connection, retention| {
            self.write_record(
                &STORE_IF_OPEN,
                conn,
                &key,
                &id.0,
                &raw_response,
                &fields,
                None,
                None,
                retention,
            )
            .await
        };
        let window = self.store.retention_seconds_of(&raw_response);
        let unlimited = self.store.retention_days.is_none();
        let outcome = match write(&mut conn, window).await {
            // With the retention off the server may refuse every expiry; the response still closes.
            Err(e @ ResponseStorageError::StorageError(_)) if unlimited && window.is_some() => {
                tracing::warn!(response_id = %id.0, error = %e, "Redis refused a command of the closing write; trying it without an expiry");
                write(&mut conn, None).await?
            }
            outcome => outcome?,
        };
        match outcome.as_str() {
            "stored" => {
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

        // Delete item keys together with the hash so a timeout or `take_out_gone`
        // failure never leaves orphaned item keys behind a removed hash.
        let mut keys = self
            .output_item_keys_of_many(&mut conn, std::slice::from_ref(&key))
            .await?;

        if sr.is_skipped("safety_identifier") {
            keys.push(key);
            conn.del::<_, ()>(&keys)
                .await
                .map_err(ResponseStorageError::from_redis)?;
        } else {
            let col_safety = sr.col("safety_identifier");
            let mut pipe = redis::pipe();
            pipe.atomic().hget(&key, col_safety);
            keys.push(key);

            let (safety, ()): (Option<String>, ()) = pipe
                .del(&keys)
                .query_async(&mut conn)
                .await
                .map_err(ResponseStorageError::from_redis)?;

            if let Some(s) = safety {
                self.take_out_gone(&mut conn, &self.safety_key(&s), &[id])
                    .await?;
            }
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

        let item_keys = self
            .output_item_keys_of_many(&mut conn, std::slice::from_ref(&key))
            .await?;
        let millis = i64::try_from(after.as_millis().max(1)).unwrap_or(i64::MAX);
        // Expire item keys before the record: any item failure leaves the record
        // untouched so `delete_response` can still discover all item keys.
        if !item_keys.is_empty() {
            expire_keys_if_earlier(&mut conn, &item_keys, millis).await?;
        }
        expire_keys_if_earlier(&mut conn, std::slice::from_ref(&key), millis).await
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

        // The tenant and identifier are fields of each record, so the limit applies after records
        // the caller may not see, or stored again under another identifier, are dropped.
        let response_ids: Vec<String> = conn
            .zrevrange(&key, 0, -1)
            .await
            .map_err(ResponseStorageError::from_redis)?;

        let (mut out, gone) = self
            .visible_responses(&mut conn, &response_ids, identifier, tenant)
            .await?;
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
        pipe.zrem(&key, &visible_ids);

        pipe.query_async::<()>(&mut conn)
            .await
            .map_err(ResponseStorageError::from_redis)?;

        Ok(count)
    }
}

const TAKE_OUT_GONE_SCRIPT: &str = "
for i = 1, #ARGV do if redis.call('EXISTS', KEYS[i + 1]) == 0 then redis.call('ZREM', KEYS[1], ARGV[i]) end end
";

fn server_answered(error: &redis::RedisError) -> bool {
    use redis::ErrorKind;
    matches!(error.kind(), ErrorKind::Server(_) | ErrorKind::Extension)
}

fn is_noscript(error: &redis::RedisError) -> bool {
    error.kind() == redis::ErrorKind::Server(redis::ServerErrorKind::NoScript)
}

async fn expire_keys_if_earlier(
    conn: &mut Connection,
    keys: &[String],
    millis: i64,
) -> ResponseResult<()> {
    let mut pipe = redis::pipe();
    pipe.ignore_errors();
    for key in keys {
        pipe.invoke_script(EXPIRE_IF_EARLIER.key(key).arg(millis));
    }
    let results: Vec<redis::RedisResult<i64>> = pipe
        .query_async(conn)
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
        if let Err(e) = EXPIRE_IF_EARLIER.load_async(conn).await {
            first_error.get_or_insert(e);
        } else {
            match retry
                .query_async::<Vec<redis::RedisResult<i64>>>(conn)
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

static STORE: LazyLock<redis::Script> = LazyLock::new(|| redis::Script::new(&store_script(false)));

static STORE_IF_OPEN: LazyLock<redis::Script> =
    LazyLock::new(|| redis::Script::new(&store_if_open_script()));

/// Monotonic single-key expiry (`KEYS[1]`, `ARGV[1]` = ms >= 1): sets a missing deadline (`-1`) or
/// tightens a later one, leaving a gone key (`-2`), imminent (`0`), equal and earlier ones as-is.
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

fn store_if_open_script() -> String {
    store_script(true)
}

/// KEYS[1] the hash, KEYS[2..] output-item keys then any identifier index; ARGV[1] object field,
/// [2] tenant field, [3] `=`tenant, [4] id, [5] retention s, [6] entry score, [7..] fields.
/// Over an open record the expiry goes first: a refused one leaves the record as it was. `STORE`
/// writes the object first, as its record may be new and `EXPIRE` does nothing to a missing key.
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
    let expire = "if ARGV[5] ~= '' then redis.call('EXPIRE', KEYS[1], ARGV[5]) end";
    let (first, last) = if check_open {
        (expire, "")
    } else {
        ("", expire)
    };
    format!(
        "{open}
if ARGV[2] ~= '' and redis.call('EXISTS', KEYS[1]) == 1 then
  local held = redis.call('HGET', KEYS[1], ARGV[2])
  if (held and ('=' .. held) or '') ~= ARGV[3] then return 'held' end
end
{first}
for i = 7, #ARGV - 1, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end
local items = #KEYS
if ARGV[6] ~= '' then items = items - 1 end
for k = 2, items do
  if ARGV[5] == '' then redis.call('SET', KEYS[k], ARGV[4]) else redis.call('SETEX', KEYS[k], ARGV[5], ARGV[4]) end
end
{last}
if ARGV[6] ~= '' then
  redis.call('ZADD', KEYS[#KEYS], ARGV[6], ARGV[4])
  if ARGV[5] ~= '' then redis.call('EXPIRE', KEYS[#KEYS], ARGV[5]) end
end
return 'stored'
"
    )
}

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
