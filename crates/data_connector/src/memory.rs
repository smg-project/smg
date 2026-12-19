//! Nonpersistent stores for development and tests. See [`MemoryConfig`] for eviction limits.

use std::{
    collections::{hash_map::Entry, BTreeMap, HashMap, HashSet, VecDeque},
    hash::Hash,
    sync::Arc,
};

use async_trait::async_trait;
use chrono::{DateTime, TimeDelta, Utc};
use parking_lot::RwLock;

use super::core::*;
use crate::config::MemoryConfig;

#[derive(Debug, Clone, Copy)]
struct Bounds {
    max: Option<usize>,
    retention: Option<TimeDelta>,
}

impl Bounds {
    fn new(max: Option<usize>, retention: Option<std::time::Duration>) -> Self {
        Self {
            max,
            retention: retention.and_then(|retention| TimeDelta::from_std(retention).ok()),
        }
    }

    fn expired(&self, stamp: DateTime<Utc>, now: DateTime<Utc>) -> bool {
        self.retention
            .is_some_and(|retention| now.signed_duration_since(stamp) >= retention)
    }

    fn over(&self, count: usize) -> bool {
        self.max.is_some_and(|max| count > max)
    }
}

/// Why an entry at the front of the order is up for eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    Expired,
    Over,
}

/// What became of the record an eviction asked a store to drop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fate {
    Removed,
    Absent,
    /// Requeue at the back with the original stamp so retention does not restart.
    Stays,
}

/// Entries queue in insertion order, with touches and reinsertions moving IDs to the back.
/// Only a sequence matching `live` may evict its ID. Stale entries left by deletions or
/// newer appends must never evict a newer record.
struct Order<K> {
    queue: VecDeque<(DateTime<Utc>, u64, K)>,
    live: HashMap<K, u64>,
    next: u64,
}

impl<K> Default for Order<K> {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            live: HashMap::new(),
            next: 0,
        }
    }
}

impl<K: Clone + Eq + Hash> Order<K> {
    fn push(&mut self, stamp: DateTime<Utc>, id: K) {
        self.next += 1;
        self.live.insert(id.clone(), self.next);
        self.queue.push_back((stamp, self.next, id));
    }

    /// Only live IDs move to the back. Compact because each touch leaves a stale entry.
    fn touch(&mut self, now: DateTime<Utc>, id: &K) {
        // Updating in place avoids copying the ID again for a map that already owns it.
        if let Some(sequence) = self.live.get_mut(id) {
            self.next += 1;
            *sequence = self.next;
            self.queue.push_back((now, self.next, id.clone()));
            self.compact();
        }
    }

    fn forget(&mut self, id: &K) {
        self.live.remove(id);
        self.compact();
    }

    fn clear(&mut self) {
        self.queue.clear();
        self.live.clear();
    }

    /// Batch removal of stale entries for amortized constant time per write.
    fn compact(&mut self) {
        if self.queue.len() > 2 * self.live.len().max(64) {
            let live = &self.live;
            self.queue.retain(|(_, seq, id)| live.get(id) == Some(seq));
        }
    }

    /// Each append takes the next sequence number, so binary search works even after requeueing.
    fn stamp_of(&self, id: &K) -> Option<DateTime<Utc>> {
        let seq = *self.live.get(id)?;
        let at = self
            .queue
            .binary_search_by_key(&seq, |(_, entry, _)| *entry)
            .ok()?;
        Some(self.queue[at].0)
    }

    /// Pass the store's actual record count as `len`. Evict from the front while expired or
    /// over capacity, asking `remove` for each live ID's fate. Limit the pass to the initial
    /// queue length so requeued records are considered at most once. Return the number removed.
    fn evict(
        &mut self,
        bounds: &Bounds,
        now: DateTime<Utc>,
        mut len: usize,
        mut remove: impl FnMut(&K, Why) -> Fate,
    ) -> usize {
        let mut evicted = 0;
        let mut budget = self.queue.len();
        while budget > 0 {
            let Some((stamp, _, _)) = self.queue.front() else {
                break;
            };
            let why = if bounds.expired(*stamp, now) {
                Why::Expired
            } else if bounds.over(len) {
                Why::Over
            } else {
                break;
            };
            budget -= 1;
            let Some((stamp, seq, id)) = self.queue.pop_front() else {
                break;
            };
            if self.live.get(&id) != Some(&seq) {
                continue;
            }
            match remove(&id, why) {
                Fate::Removed => {
                    self.live.remove(&id);
                    evicted += 1;
                    len -= 1;
                }
                Fate::Absent => {
                    self.live.remove(&id);
                }
                Fate::Stays => self.push(stamp, id),
            }
        }
        self.compact();
        evicted
    }
}

#[derive(Default)]
struct ConversationInner {
    conversations: HashMap<ConversationId, Conversation>,
    order: Order<ConversationId>,
}

impl ConversationInner {
    fn evict(&mut self, bounds: &Bounds, now: DateTime<Utc>) -> usize {
        let Self {
            conversations,
            order,
        } = self;
        let len = conversations.len();
        let evicted = order.evict(bounds, now, len, |id, _| {
            if conversations.remove(id).is_some() {
                Fate::Removed
            } else {
                Fate::Absent
            }
        });
        if evicted > 0 {
            tracing::debug!(
                evicted,
                left = conversations.len(),
                "Memory history: conversations evicted"
            );
        }
        evicted
    }
}

/// Small conversation records follow [`MemoryConfig::retention_secs`] from last use.
/// Their items have a separate count limit.
#[derive(Clone)]
pub struct MemoryConversationStorage {
    inner: Arc<RwLock<ConversationInner>>,
    bounds: Bounds,
}

impl Default for MemoryConversationStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryConversationStorage {
    /// A store with the default bounds ([`MemoryConfig::default`]).
    pub fn new() -> Self {
        Self::with_config(&MemoryConfig::default())
    }

    pub fn with_config(config: &MemoryConfig) -> Self {
        Self {
            inner: Arc::new(RwLock::new(ConversationInner::default())),
            bounds: Bounds::new(None, config.retention()),
        }
    }

    /// Return the number evicted for inactivity as of `now`.
    pub fn evict_at(&self, now: DateTime<Utc>) -> usize {
        self.inner.write().evict(&self.bounds, now)
    }

    /// The stamp the retention of `id` counts from.
    #[cfg(test)]
    pub(super) fn stamp_of(&self, id: &ConversationId) -> Option<DateTime<Utc>> {
        self.inner.read().order.stamp_of(id)
    }
}

#[async_trait]
impl ConversationStorage for MemoryConversationStorage {
    async fn create_conversation(
        &self,
        input: NewConversation,
    ) -> ConversationResult<Conversation> {
        let conversation = Conversation::new(input);
        let mut store = self.inner.write();
        let now = Utc::now();
        if store
            .conversations
            .insert(conversation.id.clone(), conversation.clone())
            .is_none()
        {
            store.order.push(now, conversation.id.clone());
        }
        store.evict(&self.bounds, now);
        Ok(conversation)
    }

    async fn get_conversation(
        &self,
        id: &ConversationId,
    ) -> ConversationResult<Option<Conversation>> {
        let mut store = self.inner.write();
        let conversation = store.conversations.get(id).cloned();
        if conversation.is_some() {
            store.order.touch(Utc::now(), id);
        }
        Ok(conversation)
    }

    async fn update_conversation(
        &self,
        id: &ConversationId,
        metadata: Option<ConversationMetadata>,
    ) -> ConversationResult<Option<Conversation>> {
        let mut store = self.inner.write();
        if let Some(entry) = store.conversations.get_mut(id) {
            entry.metadata = metadata;
            let updated = entry.clone();
            store.order.touch(Utc::now(), id);
            return Ok(Some(updated));
        }

        Ok(None)
    }

    async fn delete_conversation(&self, id: &ConversationId) -> ConversationResult<bool> {
        let mut store = self.inner.write();
        let removed = store.conversations.remove(id).is_some();
        if removed {
            store.order.forget(id);
        }
        Ok(removed)
    }

    fn stored_record_count(&self) -> Option<usize> {
        Some(self.inner.read().conversations.len())
    }
}

/// Match SQL order by `added_at` then item ID. Memory retains the full timestamp, SQL microseconds.
type LinkKey = (DateTime<Utc>, String);

/// Both indexes must cover the same items and share one conversation lookup.
#[derive(Default)]
struct ConversationLinks {
    by_key: BTreeMap<LinkKey, ConversationItemId>,
    by_item: HashMap<String, LinkKey>,
}

/// One lock across the maps prevents lock order inversions.
#[derive(Default)]
struct ConversationItemInner {
    /// Clone the `Arc` under lock and copy the item after unlocking so writers needn't wait.
    items: HashMap<ConversationItemId, Arc<ConversationItem>>,
    /// Per-conversation links; a conversation without a link has no entry.
    links: HashMap<ConversationId, ConversationLinks>,
    /// The conversations each item is linked into: an evicted item leaves all of them.
    item_conversations: HashMap<ConversationItemId, HashSet<ConversationId>>,
    order: Order<ConversationItemId>,
}

impl ConversationItemInner {
    fn insert_or_get(
        &mut self,
        id: ConversationItemId,
        item: &Arc<ConversationItem>,
        bounds: &Bounds,
    ) -> Arc<ConversationItem> {
        if let Some(stored) = self.items.get(&id) {
            Arc::clone(stored)
        } else {
            self.items.insert(id.clone(), Arc::clone(item));
            self.order.push(item.created_at, id);
            self.evict(bounds, item.created_at);
            Arc::clone(item)
        }
    }

    /// Remove the previous key when the stamp changes, or a list would show the item twice
    /// and a delete would remove just one entry.
    fn link(
        &mut self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) {
        // Eviction unlinks through the item, so never link an already evicted item.
        if !self.items.contains_key(item_id) {
            return;
        }
        let key: LinkKey = (added_at, item_id.0.clone());
        // Look up by reference to avoid cloning the conversation ID for an occupied entry.
        let links = match self.links.get_mut(conversation_id) {
            Some(links) => links,
            None => self.links.entry(conversation_id.clone()).or_default(),
        };
        if let Some(previous) = links.by_item.insert(item_id.0.clone(), key.clone()) {
            links.by_key.remove(&previous);
        }
        links.by_key.insert(key, item_id.clone());
        self.item_conversations
            .entry(item_id.clone())
            .or_default()
            .insert(conversation_id.clone());
    }

    /// Drop empty entries from both the conversation and item indexes.
    fn unlink(&mut self, conversation_id: &ConversationId, item_id: &ConversationItemId) {
        if let Some(links) = self.links.get_mut(conversation_id) {
            if let Some(key) = links.by_item.remove(&item_id.0) {
                links.by_key.remove(&key);
                if links.by_key.is_empty() {
                    self.links.remove(conversation_id);
                }
            }
        }
        if let Some(conversations) = self.item_conversations.get_mut(item_id) {
            conversations.remove(conversation_id);
            if conversations.is_empty() {
                self.item_conversations.remove(item_id);
            }
        }
    }

    fn evict_item(&mut self, item_id: &ConversationItemId) -> bool {
        let existed = self.items.remove(item_id).is_some();
        if let Some(conversations) = self.item_conversations.remove(item_id) {
            for conversation_id in conversations {
                if let Some(links) = self.links.get_mut(&conversation_id) {
                    if let Some(key) = links.by_item.remove(&item_id.0) {
                        links.by_key.remove(&key);
                        if links.by_key.is_empty() {
                            self.links.remove(&conversation_id);
                        }
                    }
                }
            }
        }
        existed
    }

    fn evict(&mut self, bounds: &Bounds, now: DateTime<Utc>) -> usize {
        let len = self.items.len();
        let mut order = std::mem::take(&mut self.order);
        let evicted = order.evict(bounds, now, len, |id, _| {
            if self.evict_item(id) {
                Fate::Removed
            } else {
                Fate::Absent
            }
        });
        self.order = order;
        if evicted > 0 {
            tracing::debug!(
                evicted,
                left = self.items.len(),
                "Memory history: conversation items evicted"
            );
        }
        evicted
    }

    /// `None` when the conversation has no links.
    fn page(
        &self,
        conversation_id: &ConversationId,
        params: &ListParams,
    ) -> Option<Vec<Arc<ConversationItem>>> {
        let links = self.links.get(conversation_id)?;
        let map = &links.by_key;

        let after_key: Option<LinkKey> = if let Some(after_id) = &params.after {
            links.by_item.get(after_id).cloned()
        } else {
            None
        };

        let take = params.limit;
        let mut shared: Vec<Arc<ConversationItem>> = Vec::with_capacity(take.min(map.len()));

        use std::ops::Bound::{Excluded, Unbounded};

        let mut push_item = |key: &ConversationItemId| -> bool {
            if let Some(it) = self.items.get(key) {
                shared.push(Arc::clone(it));
                if shared.len() == take {
                    return true;
                }
            }
            false
        };

        match (params.order, after_key) {
            (SortOrder::Desc, Some(k)) => {
                for ((_ts, _id), item_key) in map.range(..k).rev() {
                    if push_item(item_key) {
                        break;
                    }
                }
            }
            (SortOrder::Desc, None) => {
                for ((_ts, _id), item_key) in map.iter().rev() {
                    if push_item(item_key) {
                        break;
                    }
                }
            }
            (SortOrder::Asc, Some(k)) => {
                for ((_ts, _id), item_key) in map.range((Excluded(k), Unbounded)) {
                    if push_item(item_key) {
                        break;
                    }
                }
            }
            (SortOrder::Asc, None) => {
                for ((_ts, _id), item_key) in map {
                    if push_item(item_key) {
                        break;
                    }
                }
            }
        }

        Some(shared)
    }

    fn item(&self, item_id: &ConversationItemId) -> Option<Arc<ConversationItem>> {
        self.items.get(item_id).cloned()
    }

    fn is_linked(&self, conversation_id: &ConversationId, item_id: &ConversationItemId) -> bool {
        self.links
            .get(conversation_id)
            .is_some_and(|links| links.by_item.contains_key(&item_id.0))
    }

    fn item_count(&self) -> usize {
        self.items.len()
    }
}

/// Items follow the count and age limits in [`MemoryConfig`].
#[derive(Clone)]
pub struct MemoryConversationItemStorage {
    inner: Arc<RwLock<ConversationItemInner>>,
    bounds: Bounds,
}

impl Default for MemoryConversationItemStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryConversationItemStorage {
    /// A store with the default bounds ([`MemoryConfig::default`]).
    pub fn new() -> Self {
        Self::with_config(&MemoryConfig::default())
    }

    pub fn with_config(config: &MemoryConfig) -> Self {
        Self {
            inner: Arc::new(RwLock::new(ConversationItemInner::default())),
            bounds: Bounds::new(Some(config.max_items), config.retention()),
        }
    }

    /// Return the number of items evicted and unlinked under [`MemoryConfig`] at `now`.
    pub fn evict_at(&self, now: DateTime<Utc>) -> usize {
        self.inner.write().evict(&self.bounds, now)
    }
}

#[async_trait]
impl ConversationItemStorage for MemoryConversationItemStorage {
    async fn create_item(
        &self,
        new_item: NewConversationItem,
    ) -> ConversationItemResult<ConversationItem> {
        let id = new_item
            .id
            .clone()
            .unwrap_or_else(|| make_item_id(&new_item.item_type));
        let created_at = Utc::now();
        let item = Arc::new(ConversationItem {
            id: id.clone(),
            response_id: new_item.response_id,
            item_type: new_item.item_type,
            role: new_item.role,
            content: new_item.content,
            status: new_item.status,
            created_at,
            tenant: new_item.tenant,
        });
        #[cfg(test)]
        let built = Arc::downgrade(&item);
        // Keep lookup, insertion and eviction under one lock. Copy or free the item afterward.
        let stored = self.inner.write().insert_or_get(id, &item, &self.bounds);
        #[cfg(test)]
        LOCK_FREE_AT_COPY.with(|free| free.set(Some(self.inner.try_write().is_some())));
        #[cfg(test)]
        BUILT_ITEM_OUTLIVES_LOCK.with(|alive| alive.set(Some(built.strong_count() > 0)));
        Ok(Arc::unwrap_or_clone(stored))
    }

    async fn link_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
        added_at: DateTime<Utc>,
    ) -> ConversationItemResult<()> {
        self.inner.write().link(conversation_id, item_id, added_at);
        Ok(())
    }

    async fn link_items(
        &self,
        conversation_id: &ConversationId,
        items: &[(ConversationItemId, DateTime<Utc>)],
    ) -> ConversationItemResult<()> {
        let mut store = self.inner.write();
        for (item_id, added_at) in items {
            store.link(conversation_id, item_id, *added_at);
        }
        Ok(())
    }

    async fn list_items(
        &self,
        conversation_id: &ConversationId,
        params: ListParams,
    ) -> ConversationItemResult<Vec<ConversationItem>> {
        // The limit check runs after each push, so zero would otherwise return every item.
        if params.limit == 0 {
            return Ok(Vec::new());
        }

        let Some(shared) = self.inner.read().page(conversation_id, &params) else {
            return Ok(Vec::new());
        };
        #[cfg(test)]
        LOCK_FREE_AT_COPY.with(|free| free.set(Some(self.inner.try_write().is_some())));
        Ok(shared.into_iter().map(Arc::unwrap_or_clone).collect())
    }

    async fn get_item(
        &self,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<Option<ConversationItem>> {
        let shared = self.inner.read().item(item_id);
        #[cfg(test)]
        LOCK_FREE_AT_COPY.with(|free| free.set(Some(self.inner.try_write().is_some())));
        Ok(shared.map(Arc::unwrap_or_clone))
    }

    async fn is_item_linked(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<bool> {
        Ok(self.inner.read().is_linked(conversation_id, item_id))
    }

    async fn delete_item(
        &self,
        conversation_id: &ConversationId,
        item_id: &ConversationItemId,
    ) -> ConversationItemResult<()> {
        self.inner.write().unlink(conversation_id, item_id);
        Ok(())
    }

    fn stored_record_count(&self) -> Option<usize> {
        Some(self.inner.read().item_count())
    }
}

#[derive(Default)]
struct InnerStore {
    /// Share records with chains. On ID lookup or a conditional write returning `Closed`,
    /// clone the `Arc` under lock and copy the record afterward so writers needn't wait.
    responses: HashMap<ResponseId, Arc<StoredResponse>>,
    /// Each ID appears once under its own safety identifier, if any, and nowhere else.
    identifier_index: HashMap<String, Vec<ResponseId>>,
    /// Replacing a record preserves its eviction position.
    order: Order<ResponseId>,
}

impl InnerStore {
    /// Count eviction skips running responses so clients can poll them. Expiry still applies.
    fn running(&self, id: &ResponseId) -> bool {
        self.responses.get(id).is_some_and(|response| {
            matches!(
                response
                    .raw_response
                    .get("status")
                    .and_then(serde_json::Value::as_str),
                Some("queued" | "in_progress")
            )
        })
    }

    fn remove(&mut self, response_id: &ResponseId) -> bool {
        let Some(response) = self.responses.remove(response_id) else {
            return false;
        };
        self.order.forget(response_id);
        self.unlink_one(&response, false);
        true
    }

    /// With `short_only`, return false for lists longer than `SHORT_LIST` so the caller can
    /// batch removals in [`Self::unlink`]. Return true when the ID is removed or already absent.
    fn unlink_one(&mut self, response: &StoredResponse, short_only: bool) -> bool {
        let Some(identifier) = &response.safety_identifier else {
            return true;
        };
        let Some(listed) = self.identifier_index.get_mut(identifier) else {
            return true;
        };
        if short_only && listed.len() > SHORT_LIST {
            return false;
        }
        listed.retain(|id| {
            #[cfg(test)]
            count_listed_id_read();
            *id != response.id
        });
        if listed.is_empty() {
            self.identifier_index.remove(identifier);
        }
        true
    }

    /// Walk each affected list once for deferred removals. Drop any emptied lists.
    fn unlink(&mut self, gone: &[Arc<StoredResponse>]) {
        let mut by_identifier: HashMap<&str, HashSet<&ResponseId>> = HashMap::new();
        for response in gone {
            if let Some(identifier) = &response.safety_identifier {
                by_identifier
                    .entry(identifier.as_str())
                    .or_default()
                    .insert(&response.id);
            }
        }
        for (identifier, ids) in by_identifier {
            self.unlink_where(identifier, |id| ids.contains(id));
        }
    }

    fn unlink_where(&mut self, identifier: &str, went: impl Fn(&ResponseId) -> bool) {
        if let Some(listed) = self.identifier_index.get_mut(identifier) {
            listed.retain(|id| {
                #[cfg(test)]
                count_listed_id_read();
                !went(id)
            });
            if listed.is_empty() {
                self.identifier_index.remove(identifier);
            }
        }
    }

    fn evict(&mut self, bounds: &Bounds, now: DateTime<Utc>) -> usize {
        let len = self.responses.len();
        let mut order = std::mem::take(&mut self.order);
        // Unlink the first record immediately so a single eviction needs no batch. Defer
        // subsequent removals only for long lists.
        let mut first = true;
        let mut later: Vec<Arc<StoredResponse>> = Vec::new();
        let evicted = order.evict(bounds, now, len, |id, why| {
            if why == Why::Over && self.running(id) {
                Fate::Stays
            } else if let Some(response) = self.responses.remove(id) {
                if !self.unlink_one(&response, !first) {
                    later.push(response);
                }
                first = false;
                Fate::Removed
            } else {
                Fate::Absent
            }
        });
        self.order = order;
        self.unlink(&later);
        if evicted > 0 {
            tracing::debug!(
                evicted,
                left = self.responses.len(),
                "Memory history: responses evicted"
            );
        }
        evicted
    }
}

/// For lists this short, immediate removal costs less than batching.
const SHORT_LIST: usize = 16;

#[cfg(test)]
thread_local! {
    /// Count IDs read during unlinking per thread to isolate concurrent tests.
    static LISTED_IDS_READ: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_listed_id_read() {
    LISTED_IDS_READ.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
fn listed_ids_read() -> u64 {
    LISTED_IDS_READ.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    /// Was the write lock free when this thread last copied a record or item?
    static LOCK_FREE_AT_COPY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Did the item this thread's last create built still live after the write lock was released?
    static BUILT_ITEM_OUTLIVES_LOCK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// See [`MemoryConfig::max_responses`] for the count exception for `queued` and
/// `in_progress` responses. They remain subject to retention.
#[derive(Clone)]
pub struct MemoryResponseStorage {
    /// Single lock wrapping the maps to prevent deadlocks and ensure atomic updates
    store: Arc<RwLock<InnerStore>>,
    bounds: Bounds,
}

impl MemoryResponseStorage {
    /// A store with the default bounds ([`MemoryConfig::default`]).
    pub fn new() -> Self {
        Self::with_config(&MemoryConfig::default())
    }

    pub fn with_config(config: &MemoryConfig) -> Self {
        Self {
            store: Arc::new(RwLock::new(InnerStore::default())),
            bounds: Bounds::new(Some(config.max_responses), config.retention()),
        }
    }

    /// Return the number evicted under [`MemoryConfig`] at `now`.
    pub fn evict_at(&self, now: DateTime<Utc>) -> usize {
        self.store.write().evict(&self.bounds, now)
    }

    /// Apply [`ResponseStorage::store_response`] under one lock. A different tenant's record
    /// blocks replacement unless eviction or expiry frees the ID. Check bounds after writing.
    pub fn replace_response(&self, response: StoredResponse) -> ResponseResult<ResponseId> {
        let now = Utc::now();
        // Prepare the shared record and ID copies before locking so readers and writers
        // needn't wait for them.
        let response_id = response.id.clone();
        let ids = [response.id.clone(), response.id.clone()];
        let stored = Arc::new(response);
        let mut store = self.store.write();
        store.insert_unless_held(stored, ids, &self.bounds, now)?;
        store.evict(&self.bounds, now);
        Ok(response_id)
    }

    /// For a streamed turn's final write, pass a response with the same ID as `held` from
    /// [`Self::store_response_if_absent`]. Write only if that allocation still holds the ID.
    /// Return false if it was evicted or replaced.
    pub fn replace_response_if_held(
        &self,
        held: &Arc<StoredResponse>,
        response: StoredResponse,
    ) -> bool {
        let now = Utc::now();
        let mut store = self.store.write();
        if !store.holds(held) {
            return false;
        }
        store.insert(Arc::new(response), now);
        store.evict(&self.bounds, now);
        true
    }

    pub fn remove_response(&self, response_id: &ResponseId) {
        self.store.write().remove(response_id);
    }

    /// Remove only the exact allocation, leaving any replacement under the same ID intact.
    pub fn remove_response_if_held(&self, held: &Arc<StoredResponse>) -> bool {
        let mut store = self.store.write();
        store.holds(held) && store.remove(&held.id)
    }

    /// Evict before checking for an occupied ID so evicted records free their IDs. Check and
    /// insert under one lock to serialize competing writers, then evict for the count limit.
    /// Return the stored allocation for `_if_held` checks, or the submitted record on conflict.
    pub fn store_response_if_absent(
        &self,
        response: StoredResponse,
    ) -> Result<Arc<StoredResponse>, Box<StoredResponse>> {
        self.store_response_if_absent_at(response, Utc::now())
    }

    fn store_response_if_absent_at(
        &self,
        response: StoredResponse,
        now: DateTime<Utc>,
    ) -> Result<Arc<StoredResponse>, Box<StoredResponse>> {
        let mut store = self.store.write();
        store.evict(&self.bounds, now);
        if store.responses.contains_key(&response.id) {
            return Err(Box::new(response));
        }
        let stored = store.insert(Arc::new(response), now);
        store.evict(&self.bounds, now);
        Ok(stored)
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> MemoryStoreStats {
        let store = self.store.read();
        MemoryStoreStats {
            response_count: store.responses.len(),
            identifier_count: store.identifier_index.len(),
        }
    }

    /// The entries the order holds, the live ones and the ones left behind.
    #[cfg(test)]
    pub(super) fn order_len(&self) -> usize {
        self.store.read().order.queue.len()
    }

    pub fn clear(&self) {
        let mut store = self.store.write();
        store.responses.clear();
        store.identifier_index.clear();
        store.order.clear();
    }
}

impl Default for MemoryResponseStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl InnerStore {
    /// Compare allocations because a reused ID can hold an equal record.
    fn holds(&self, held: &Arc<StoredResponse>) -> bool {
        self.responses
            .get(&held.id)
            .is_some_and(|stored| Arc::ptr_eq(stored, held))
    }

    fn insert(&mut self, stored: Arc<StoredResponse>, now: DateTime<Utc>) -> Arc<StoredResponse> {
        let replaced = self.responses.insert(stored.id.clone(), stored.clone());
        self.file(&stored, replaced, stored.id.clone(), now);
        stored
    }

    /// Use the caller's two ID copies as map key and order entry. One map lookup covers
    /// the tenant check and write unless tenants differ. On conflict evict and recheck.
    /// Count eviction can requeue a running record behind newer entries, so the pass may
    /// miss it. Check its own stamp too so an expired record cannot block the write.
    fn insert_unless_held(
        &mut self,
        stored: Arc<StoredResponse>,
        [key, entry]: [ResponseId; 2],
        bounds: &Bounds,
        now: DateTime<Utc>,
    ) -> ResponseResult<()> {
        let replaced = match self.responses.entry(key) {
            Entry::Occupied(held) if held.get().tenant != stored.tenant => {
                self.evict(bounds, now);
                if self.responses.contains_key(&entry) {
                    let past_retention = self
                        .order
                        .stamp_of(&entry)
                        .is_some_and(|stamp| bounds.expired(stamp, now));
                    if !past_retention {
                        return Err(id_held_by_another_record());
                    }
                    self.remove(&entry);
                }
                self.responses.insert(entry.clone(), stored.clone())
            }
            Entry::Occupied(mut held) => Some(held.insert(stored.clone())),
            Entry::Vacant(free) => {
                free.insert(stored.clone());
                None
            }
        };
        self.file(&stored, replaced, entry, now);
        Ok(())
    }

    fn file(
        &mut self,
        stored: &StoredResponse,
        replaced: Option<Arc<StoredResponse>>,
        entry: ResponseId,
        now: DateTime<Utc>,
    ) {
        // Each deletion unlinks the ID. When a safety identifier changes, scan the old list
        // if present. The ID cannot already appear in the new list, so append without scanning.
        let same_identifier = replaced
            .as_ref()
            .is_some_and(|old| old.safety_identifier == stored.safety_identifier);
        if !same_identifier {
            if let Some(old) = &replaced {
                self.unlink_one(old, false);
            }
            if let Some(safety_identifier) = &stored.safety_identifier {
                self.identifier_index
                    .entry(safety_identifier.clone())
                    .or_default()
                    .push(entry.clone());
            }
        }
        if replaced.is_none() {
            self.order.push(now, entry);
        }
        tracing::debug!(
            memory_store_size = self.responses.len(),
            "Response stored in memory"
        );
    }
}

#[async_trait]
impl ResponseStorage for MemoryResponseStorage {
    async fn store_response(&self, mut response: StoredResponse) -> ResponseResult<ResponseId> {
        if response.id.0.is_empty() {
            response.id = ResponseId::new();
        }

        self.replace_response(response)
    }

    async fn store_response_if_open(
        &self,
        response: StoredResponse,
    ) -> ResponseResult<ConditionalStore> {
        // Both conditional writes hold one lock from status check through update to prevent
        // another writer from closing the record in between.
        let mut store = self.store.write();
        match store.responses.get(&response.id) {
            None => Ok(ConditionalStore::Missing),
            Some(current) if current.is_closed() => {
                let current = Arc::clone(current);
                drop(store);
                #[cfg(test)]
                LOCK_FREE_AT_COPY.with(|free| free.set(Some(self.store.try_write().is_some())));
                let closed = Arc::unwrap_or_clone(current);
                Ok(ConditionalStore::Closed(Box::new(closed)))
            }
            Some(current) if current.tenant != response.tenant => Err(id_held_by_another_record()),
            Some(_) => {
                let now = Utc::now();
                store.insert(Arc::new(response), now);
                store.evict(&self.bounds, now);
                Ok(ConditionalStore::Stored)
            }
        }
    }

    async fn update_response_object_if_open(
        &self,
        id: &ResponseId,
        raw_response: serde_json::Value,
    ) -> ResponseResult<ConditionalStore> {
        let mut store = self.store.write();
        match store.responses.get_mut(id) {
            None => Ok(ConditionalStore::Missing),
            Some(current) if current.is_closed() => {
                let current = Arc::clone(current);
                drop(store);
                #[cfg(test)]
                LOCK_FREE_AT_COPY.with(|free| free.set(Some(self.store.try_write().is_some())));
                let closed = Arc::unwrap_or_clone(current);
                Ok(ConditionalStore::Closed(Box::new(closed)))
            }
            Some(current) => {
                // Copy on write preserves the original object for existing chains and lookups
                // still copying the record outside the lock.
                Arc::make_mut(current).raw_response = raw_response;
                Ok(ConditionalStore::Stored)
            }
        }
    }

    async fn get_response(
        &self,
        response_id: &ResponseId,
    ) -> ResponseResult<Option<StoredResponse>> {
        let shared = self.store.read().responses.get(response_id).cloned();
        #[cfg(test)]
        LOCK_FREE_AT_COPY.with(|free| free.set(Some(self.store.try_write().is_some())));
        let result = shared.map(Arc::unwrap_or_clone);
        tracing::debug!(response_id = %response_id.0, found = result.is_some(), "Memory response lookup");
        Ok(result)
    }

    async fn delete_response(&self, response_id: &ResponseId) -> ResponseResult<()> {
        self.remove_response(response_id);
        Ok(())
    }

    async fn get_response_chain(
        &self,
        response_id: &ResponseId,
        max_depth: Option<usize>,
    ) -> ResponseResult<ResponseChain> {
        let mut chain = ResponseChain::new();
        let max_depth = max_depth.unwrap_or(CHAIN_DEPTH_LIMIT);

        // Hold one read lock so writers cannot break the chain between hops. Borrow the
        // next ID from each locked record.
        let store = self.store.read();
        let mut current_id = Some(response_id);
        let mut depth = 0;

        while let Some(id) = current_id {
            if depth >= max_depth {
                break;
            }

            if let Some(response) = store.responses.get(id) {
                current_id = response.previous_response_id.as_ref();
                chain.add_shared(Arc::clone(response));
                depth += 1;
            } else {
                break;
            }
        }
        drop(store);

        chain.responses.reverse();

        Ok(chain)
    }

    async fn get_response_chain_for(
        &self,
        response_id: &ResponseId,
        tenant: Option<&str>,
    ) -> ResponseResult<ResponseChain> {
        // Filter the same depth-limited snapshot after releasing the lock.
        let mut chain = self.get_response_chain(response_id, None).await?;
        if chain.responses.last().is_some_and(|head| is_unstored(head)) {
            chain.responses.clear();
        }
        chain.responses = visible_chain(chain.responses, tenant);
        Ok(chain)
    }

    async fn find_response_by_output_item(
        &self,
        item_id: &str,
    ) -> ResponseResult<Option<StoredResponse>> {
        let store = self.store.read();
        let found = store
            .responses
            .values()
            .find(|response| {
                response
                    .raw_response
                    .get("output")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|items| {
                        items.iter().any(|item| {
                            item.get("id").and_then(serde_json::Value::as_str) == Some(item_id)
                        })
                    })
            })
            .map(|response| StoredResponse::clone(response));
        Ok(found)
    }

    async fn list_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
        limit: Option<usize>,
    ) -> ResponseResult<Vec<StoredResponse>> {
        let store = self.store.read();

        if let Some(user_response_ids) = store.identifier_index.get(identifier) {
            let mut responses_with_time: Vec<_> = user_response_ids
                .iter()
                .filter_map(|id| store.responses.get(id))
                .filter(|r| r.is_visible_to(tenant))
                .map(|r| (r.created_at, r))
                .collect();

            responses_with_time.sort_by_key(|(created_at, _)| std::cmp::Reverse(*created_at));

            let limit = limit.unwrap_or(responses_with_time.len());
            let user_responses: Vec<StoredResponse> = responses_with_time
                .into_iter()
                .take(limit)
                .map(|(_, r)| StoredResponse::clone(r))
                .collect();

            Ok(user_responses)
        } else {
            Ok(Vec::new())
        }
    }

    async fn delete_unstored_older_than(&self, cutoff: DateTime<Utc>) -> ResponseResult<usize> {
        let mut store = self.store.write();
        let expired: Vec<ResponseId> = store
            .responses
            .iter()
            .filter(|(_, response)| unstored_terminal_before(response, cutoff))
            .map(|(id, _)| id.clone())
            .collect();
        let mut later: Vec<Arc<StoredResponse>> = Vec::new();
        for id in &expired {
            if let Some(response) = store.responses.remove(id) {
                store.order.forget(id);
                if !store.unlink_one(&response, true) {
                    later.push(response);
                }
            }
        }
        store.unlink(&later);
        Ok(expired.len())
    }

    async fn delete_identifier_responses(
        &self,
        identifier: &str,
        tenant: Option<&str>,
    ) -> ResponseResult<usize> {
        let mut store = self.store.write();

        let Some(user_response_ids) = store.identifier_index.remove(identifier) else {
            return Ok(0);
        };
        // The records the caller may see go; the others keep their index entry.
        let (gone, kept): (Vec<ResponseId>, Vec<ResponseId>) =
            user_response_ids.into_iter().partition(|id| {
                store
                    .responses
                    .get(id)
                    .is_none_or(|r| r.is_visible_to(tenant))
            });
        let count = gone
            .iter()
            .filter(|id| store.responses.remove(id).is_some())
            .count();
        for id in &gone {
            store.order.forget(id);
        }
        if !kept.is_empty() {
            store.identifier_index.insert(identifier.to_string(), kept);
        }
        Ok(count)
    }

    fn stored_record_count(&self) -> Option<usize> {
        Some(self.store.read().responses.len())
    }
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(super) struct MemoryStoreStats {
    pub response_count: usize,
    pub identifier_count: usize,
}

#[cfg(test)]
#[path = "../tests/unit/memory/tests.rs"]
mod tests;
