//! Applications must use prefix-scoped [`CrdtNamespace`] and [`StreamNamespace`] handles
//! instead of accessing [`MeshKV`] directly.

use std::{
    collections::{HashSet, VecDeque},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc,
    },
};

use bytes::Bytes;
use dashmap::{mapref::entry::Entry as DashMapEntry, DashMap};
use parking_lot::RwLock;
use tokio::sync::mpsc::{self, error::TrySendError};

use crate::{
    crdt_kv::{CrdtOrMap, MergeStrategy, Operation, OperationLog},
    transport::chunk_assembler::ChunkAssembler,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamRouting {
    Broadcast,
    Targeted,
}

#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Targeted buffer limit in payload bytes. Overflow evicts the oldest entries first.
    pub max_buffer_bytes: usize,
    pub routing: StreamRouting,
}

/// A full channel drops events except for incoming repair pages, which wait for space
/// within the batch's deadline. The namespace prefix determines the channel capacity.
pub struct Subscription {
    /// `(key, value)` with `None` for deletion. Values keep one `Bytes` fragment for a
    /// single-value write or one per chunk after reassembly.
    pub receiver: mpsc::Receiver<SubscriptionEvent>,
}

/// `None` means no sender name was supplied; the sender name is routing metadata and does not
/// authenticate the sender.
pub struct PeerSubscription {
    pub receiver: mpsc::Receiver<PeerSubscriptionEvent>,
}

/// A callback that a `Broadcast` namespace runs each gossip round to hand over its `(key, value)`
/// entries, through [`MeshKV::collect_round_batch`].
pub type StreamDrainFn = Box<dyn Fn() -> Vec<(String, Bytes)> + Send + Sync>;

/// Dropping the handle unregisters the drain callback.
pub struct DrainHandle {
    prefix: String,
    drain_registry: Arc<DrainRegistry>,
}

impl Drop for DrainHandle {
    fn drop(&mut self) {
        self.drain_registry.remove(&self.prefix);
    }
}

type SubscriptionEvent = (String, Option<Vec<Bytes>>);

/// A [`Subscription`] event prefixed with the optional sender name from [`PeerSubscription`].
pub type PeerSubscriptionEvent = (Option<Arc<str>>, String, Option<Vec<Bytes>>);

enum SubscriberTx {
    Plain(mpsc::Sender<SubscriptionEvent>),
    WithPeer(mpsc::Sender<PeerSubscriptionEvent>),
}

impl SubscriberTx {
    fn is_closed(&self) -> bool {
        match self {
            Self::Plain(tx) => tx.is_closed(),
            Self::WithPeer(tx) => tx.is_closed(),
        }
    }
}

const PAGE_STALLED: u64 = 1;

struct Subscriber {
    tx: SubscriberTx,
    // The low bit marks a stall. Each delivery advances the generation to invalidate older timeouts.
    page_state: AtomicU64,
}

impl Subscriber {
    fn mark_stalled(&self, snapshot: u64) {
        if snapshot & PAGE_STALLED == 0
            && self
                .page_state
                .compare_exchange(
                    snapshot,
                    snapshot | PAGE_STALLED,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            tracing::warn!("repair page subscriber timed out, dropping pages until it drains");
        }
    }
}

async fn reserve_page<T>(
    tx: &mpsc::Sender<T>,
    stalled: bool,
    deadline: tokio::time::Instant,
) -> Result<mpsc::Permit<'_, T>, TrySendError<()>> {
    if stalled {
        return tx.try_reserve();
    }
    tokio::time::timeout_at(deadline, tx.reserve())
        .await
        .map_err(|_| TrySendError::Full(()))?
        .map_err(|_| TrySendError::Closed(()))
}

struct SubscriberRegistry {
    subscribers: DashMap<String, Vec<Arc<Subscriber>>>,
}

impl SubscriberRegistry {
    fn new() -> Self {
        Self {
            subscribers: DashMap::new(),
        }
    }

    fn prune_closed(&self) {
        self.subscribers.retain(|_, senders| {
            senders.retain(|s| !s.tx.is_closed());
            !senders.is_empty()
        });
    }

    fn register(&self, prefix: &str, tx: mpsc::Sender<SubscriptionEvent>) {
        self.add(prefix, SubscriberTx::Plain(tx));
    }

    fn register_with_peer(&self, prefix: &str, tx: mpsc::Sender<PeerSubscriptionEvent>) {
        self.add(prefix, SubscriberTx::WithPeer(tx));
    }

    fn add(&self, prefix: &str, tx: SubscriberTx) {
        self.prune_closed();
        self.subscribers
            .entry(prefix.to_string())
            .or_default()
            .push(Arc::new(Subscriber {
                tx,
                page_state: AtomicU64::new(0),
            }));
    }

    fn notify(&self, key: &str, value: Option<Vec<Bytes>>) {
        self.notify_from(None, key, value);
    }

    fn notify_from(&self, source_peer: Option<&Arc<str>>, key: &str, value: Option<Vec<Bytes>>) {
        let mut stale_prefixes: Vec<String> = Vec::new();
        for entry in &self.subscribers {
            let prefix = entry.key();
            if key.starts_with(prefix.as_str()) {
                let mut saw_closed = false;
                for subscriber in entry.value() {
                    let tx = &subscriber.tx;
                    if tx.is_closed() {
                        saw_closed = true;
                        continue;
                    }
                    let closed = match tx {
                        SubscriberTx::Plain(tx) => matches!(
                            tx.try_send((key.to_string(), value.clone())),
                            Err(TrySendError::Closed(_))
                        ),
                        SubscriberTx::WithPeer(tx) => matches!(
                            tx.try_send((
                                source_peer.map(Arc::clone),
                                key.to_string(),
                                value.clone(),
                            )),
                            Err(TrySendError::Closed(_))
                        ),
                    };
                    if closed {
                        saw_closed = true;
                    }
                }
                if saw_closed {
                    stale_prefixes.push(prefix.clone());
                }
            }
        }
        for prefix in stale_prefixes {
            if let Some(mut entry) = self.subscribers.get_mut(&prefix) {
                entry.retain(|s| !s.tx.is_closed());
            }
            self.subscribers
                .remove_if(&prefix, |_, senders| senders.is_empty());
        }
    }
}

struct DrainRegistry {
    drains: DashMap<String, Arc<StreamDrainFn>>,
}

impl DrainRegistry {
    fn new() -> Self {
        Self {
            drains: DashMap::new(),
        }
    }

    fn register(&self, prefix: &str, drain: StreamDrainFn) {
        let entry = self.drains.entry(prefix.to_string());
        assert!(
            matches!(&entry, DashMapEntry::Vacant(_)),
            "drain already registered for prefix '{prefix}'"
        );
        entry.or_insert(Arc::new(drain));
    }

    fn remove(&self, prefix: &str) {
        self.drains.remove(prefix);
    }

    fn drain_all(&self) -> Vec<(String, Bytes)> {
        let mut all_entries = Vec::new();
        for entry in &self.drains {
            let drain_fn = entry.value();
            all_entries.extend(drain_fn());
        }
        all_entries
    }
}

fn subscriber_capacity_for_prefix(prefix: &str) -> usize {
    match prefix {
        "worker:" => 1000,
        "policy:" => 100,
        "rl:" => 100,
        "config:" => 100,
        "td:" => 50,
        "tree:req:" => 100,
        "tree:page:" => 32,
        _ => 100, // default for unknown prefixes
    }
}

#[track_caller]
fn assert_key_in_prefix(key: &str, prefix: &str) {
    assert!(
        key.starts_with(prefix),
        "key '{key}' does not match prefix '{prefix}'"
    );
}

/// A namespace whose values persist and merge across nodes by the namespace's merge strategy.
pub struct CrdtNamespace {
    prefix: String,
    store: Arc<CrdtOrMap>,
    subscriber_registry: Arc<SubscriberRegistry>,
    merge_strategy: MergeStrategy,
}

impl CrdtNamespace {
    /// Notifications use the value read back by `get`, as with remote merges. Engines such as
    /// `rl:` can normalize the input.
    pub fn put(&self, key: &str, value: Vec<u8>) {
        assert_key_in_prefix(key, &self.prefix);
        self.store.insert(key.to_string(), value);
        let canonical = self.store.get(key);
        self.subscriber_registry
            .notify(key, canonical.map(|v| vec![Bytes::from(v)]));
    }

    /// Get the current value for a key, or `None` if not present or tombstoned.
    pub fn get(&self, key: &str) -> Option<Vec<u8>> {
        assert_key_in_prefix(key, &self.prefix);
        self.store.get(key)
    }

    /// Delete `key` and notify subscribers; gossip propagates the tombstone, which wins over older
    /// versions.
    pub fn delete(&self, key: &str) {
        assert_key_in_prefix(key, &self.prefix);
        self.store.remove(key);
        self.subscriber_registry.notify(key, None);
    }

    /// List all live keys matching a sub-prefix within this namespace.
    pub fn keys(&self, sub_prefix: &str) -> Vec<String> {
        let full_prefix = format!("{}{}", self.prefix, sub_prefix);
        self.store
            .keys()
            .into_iter()
            .filter(|k| k.starts_with(&full_prefix))
            .collect()
    }

    /// Watch keys under `sub_prefix` relative to the namespace prefix.
    pub fn subscribe(&self, sub_prefix: &str) -> Subscription {
        let full_prefix = format!("{}{}", self.prefix, sub_prefix);
        let capacity = subscriber_capacity_for_prefix(&self.prefix);
        let (tx, rx) = mpsc::channel(capacity);
        self.subscriber_registry.register(&full_prefix, tx);
        Subscription { receiver: rx }
    }

    pub fn merge_strategy(&self) -> &MergeStrategy {
        &self.merge_strategy
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }
}

/// Lossy: an entry dropped on overflow or backpressure is not resent, so the application
/// regenerates it.
pub struct StreamNamespace {
    prefix: String,
    routing: StreamRouting,
    max_buffer_bytes: usize,
    targeted_buffer: parking_lot::Mutex<VecDeque<(String, String, Bytes)>>,
    targeted_buffer_bytes: AtomicUsize,
    subscriber_registry: Arc<SubscriberRegistry>,
    drain_registry: Arc<DrainRegistry>,
}

impl StreamNamespace {
    /// Queue `value` for `peer_id` in the next round, evicting the oldest entries past the byte
    /// budget; panics unless the namespace is `Targeted`.
    pub fn publish_to(&self, peer_id: &str, key: &str, value: Bytes) {
        assert_eq!(
            self.routing,
            StreamRouting::Targeted,
            "publish_to() is only valid on Targeted namespaces, not Broadcast (prefix: '{}')",
            self.prefix
        );
        assert_key_in_prefix(key, &self.prefix);
        let value_len = value.len();
        let mut buf = self.targeted_buffer.lock();
        buf.push_back((peer_id.to_string(), key.to_string(), value));
        self.targeted_buffer_bytes
            .fetch_add(value_len, Ordering::Relaxed);
        while self.targeted_buffer_bytes.load(Ordering::Relaxed) > self.max_buffer_bytes
            && !buf.is_empty()
        {
            if let Some((_, _, dropped)) = buf.pop_front() {
                self.targeted_buffer_bytes
                    .fetch_sub(dropped.len(), Ordering::Relaxed);
            }
        }
    }

    /// Subscribe to messages for keys matching a sub-prefix within this namespace.
    pub fn subscribe(&self, sub_prefix: &str) -> Subscription {
        let full_prefix = format!("{}{}", self.prefix, sub_prefix);
        let capacity = subscriber_capacity_for_prefix(&self.prefix);
        let (tx, rx) = mpsc::channel(capacity);
        self.subscriber_registry.register(&full_prefix, tx);
        Subscription { receiver: rx }
    }

    /// Watch keys under `sub_prefix` relative to the namespace prefix, each event carrying the
    /// optional sender name.
    pub fn subscribe_with_sender(&self, sub_prefix: &str) -> PeerSubscription {
        let full_prefix = format!("{}{}", self.prefix, sub_prefix);
        let capacity = subscriber_capacity_for_prefix(&self.prefix);
        let (tx, rx) = mpsc::channel(capacity);
        self.subscriber_registry
            .register_with_peer(&full_prefix, tx);
        PeerSubscription { receiver: rx }
    }

    /// Only for `Broadcast` namespaces because [`StreamDrainFn`] entries have no peer ID.
    /// Keep the [`DrainHandle`] for as long as the callback should run.
    pub fn register_drain(&self, drain: StreamDrainFn) -> DrainHandle {
        assert_eq!(
            self.routing,
            StreamRouting::Broadcast,
            "register_drain() is only valid on Broadcast namespaces (prefix: '{}')",
            self.prefix
        );
        self.drain_registry.register(&self.prefix, drain);
        DrainHandle {
            prefix: self.prefix.clone(),
            drain_registry: self.drain_registry.clone(),
        }
    }

    /// Take all `(peer_id, key, value)` entries and reset the buffer for the next round.
    pub fn drain_targeted_buffer(&self) -> Vec<(String, String, Bytes)> {
        let mut buf = self.targeted_buffer.lock();
        self.targeted_buffer_bytes.store(0, Ordering::Relaxed);
        std::mem::take(&mut *buf).into()
    }

    pub fn routing(&self) -> StreamRouting {
        self.routing
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Configured byte budget for this namespace's targeted send buffer.
    pub fn max_buffer_bytes(&self) -> usize {
        self.max_buffer_bytes
    }
}

/// Entries shared by the per-peer senders for one gossip round.
#[derive(Debug, Default)]
pub struct RoundBatch {
    pub targeted_entries: Vec<(String, String, Bytes)>,
    pub drain_entries: Vec<(String, Bytes)>,
    pub crdt_ops: Arc<OperationLog>,
}

impl std::fmt::Debug for MeshKV {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshKV")
            .field("server_name", &self.server_name)
            .field("replica_id", &self.replica_id)
            .finish_non_exhaustive()
    }
}

pub struct MeshKV {
    store: Arc<CrdtOrMap>,
    configured_prefixes: RwLock<HashSet<String>>,
    stream_namespaces: RwLock<Vec<Arc<StreamNamespace>>>,
    subscriber_registry: Arc<SubscriberRegistry>,
    drain_registry: Arc<DrainRegistry>,
    chunk_assembler: Arc<ChunkAssembler>,
    configs: Arc<CrdtNamespace>,
    server_name: String,
    replica_id: u64,
}

impl MeshKV {
    /// Registers `config:` with `LastWriterWins` so [`Self::configs()`] needs no separate setup.
    pub fn new(server_name: String) -> Self {
        let replica_id = Self::derive_replica_id(&server_name);
        let store = Arc::new(CrdtOrMap::new());
        store.register_merge_strategy("config:".to_string(), MergeStrategy::LastWriterWins);
        let subscriber_registry = Arc::new(SubscriberRegistry::new());
        let configured_prefixes = HashSet::from(["config:".to_string()]);
        let configs = Arc::new(CrdtNamespace {
            prefix: "config:".to_string(),
            store: store.clone(),
            subscriber_registry: subscriber_registry.clone(),
            merge_strategy: MergeStrategy::LastWriterWins,
        });
        Self {
            store,
            configured_prefixes: RwLock::new(configured_prefixes),
            stream_namespaces: RwLock::new(Vec::new()),
            subscriber_registry,
            drain_registry: Arc::new(DrainRegistry::new()),
            chunk_assembler: Arc::new(ChunkAssembler::new()),
            configs,
            server_name,
            replica_id,
        }
    }

    /// The `config:` namespace, for cluster-wide configuration.
    pub fn configs(&self) -> Arc<CrdtNamespace> {
        self.configs.clone()
    }

    pub(crate) fn chunk_assembler(&self) -> Arc<ChunkAssembler> {
        self.chunk_assembler.clone()
    }

    /// Only dead-node cleanup may call this, after every live peer has acked past the tombstones
    /// and absent peers are declared dead; never by time alone, or a returning peer can resurrect a
    /// deleted key.
    pub fn gc_tombstones(&self) -> usize {
        self.store.gc_tombstones()
    }

    /// For stream delivery, pass the complete value and the connection peer when known.
    pub(crate) fn notify_subscribers_from(
        &self,
        source_peer: Option<&Arc<str>>,
        key: &str,
        value: Option<Vec<Bytes>>,
    ) {
        self.subscriber_registry
            .notify_from(source_peer, key, value);
    }

    pub(crate) async fn notify_repair_page(
        &self,
        source_peer: Option<&Arc<str>>,
        key: &str,
        fragments: Vec<Bytes>,
        deadline: tokio::time::Instant,
    ) {
        // Release all registry guards before waiting on a slow subscriber.
        let mut senders = Vec::new();
        for entry in &self.subscriber_registry.subscribers {
            if key.starts_with(entry.key().as_str()) {
                senders.extend(entry.value().iter().cloned());
            }
        }
        let mut saw_closed = false;
        for subscriber in senders {
            let snapshot = subscriber.page_state.load(Ordering::Relaxed);
            let stalled = snapshot & PAGE_STALLED != 0;
            let result = match &subscriber.tx {
                SubscriberTx::Plain(tx) => reserve_page(tx, stalled, deadline)
                    .await
                    .map(|permit| permit.send((key.to_owned(), Some(fragments.clone())))),
                SubscriberTx::WithPeer(tx) => {
                    reserve_page(tx, stalled, deadline).await.map(|permit| {
                        permit.send((
                            source_peer.cloned(),
                            key.to_owned(),
                            Some(fragments.clone()),
                        ));
                    })
                }
            };
            match result {
                Ok(()) => {
                    subscriber
                        .page_state
                        .update(Ordering::Relaxed, Ordering::Relaxed, |state| {
                            state.wrapping_add(2) & !PAGE_STALLED
                        });
                }
                Err(TrySendError::Closed(())) => saw_closed = true,
                Err(TrySendError::Full(())) => subscriber.mark_stalled(snapshot),
            }
        }
        if saw_closed {
            self.subscriber_registry.prune_closed();
        }
    }

    fn derive_replica_id(server_name: &str) -> u64 {
        let hash = blake3::hash(server_name.as_bytes());
        // blake3::Hash::as_bytes() returns &[u8; 32], so first_chunk is infallible.
        let bytes: &[u8; 8] = hash.as_bytes().first_chunk().unwrap_or(&[0; 8]);
        u64::from_le_bytes(*bytes)
    }

    pub fn configure_crdt_prefix(
        &self,
        prefix: &str,
        merge_strategy: MergeStrategy,
    ) -> Arc<CrdtNamespace> {
        {
            let mut prefixes = self.configured_prefixes.write();
            assert!(
                !prefixes.contains(prefix),
                "Prefix '{prefix}' is already configured. Each prefix must be configured exactly once."
            );
            prefixes.insert(prefix.to_string());
        }
        self.store
            .register_merge_strategy(prefix.to_string(), merge_strategy);

        Arc::new(CrdtNamespace {
            prefix: prefix.to_string(),
            store: self.store.clone(),
            subscriber_registry: self.subscriber_registry.clone(),
            merge_strategy,
        })
    }

    pub fn configure_stream_prefix(
        &self,
        prefix: &str,
        config: StreamConfig,
    ) -> Arc<StreamNamespace> {
        {
            let mut prefixes = self.configured_prefixes.write();
            assert!(
                !prefixes.contains(prefix),
                "Prefix '{prefix}' is already configured. Each prefix must be configured exactly once."
            );
            prefixes.insert(prefix.to_string());
        }

        let ns = Arc::new(StreamNamespace {
            prefix: prefix.to_string(),
            routing: config.routing,
            max_buffer_bytes: config.max_buffer_bytes,
            targeted_buffer: parking_lot::Mutex::new(VecDeque::new()),
            targeted_buffer_bytes: AtomicUsize::new(0),
            subscriber_registry: self.subscriber_registry.clone(),
            drain_registry: self.drain_registry.clone(),
        });
        self.stream_namespaces.write().push(ns.clone());
        ns
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn replica_id(&self) -> u64 {
        self.replica_id
    }

    /// Call exactly once per gossip round. Collection consumes the targeted buffers and invokes
    /// every registered [`StreamDrainFn`].
    pub fn collect_round_batch(&self) -> RoundBatch {
        let mut targeted_entries = Vec::new();

        for ns in self.stream_namespaces.read().iter() {
            targeted_entries.extend(ns.drain_targeted_buffer());
        }

        let drain_entries = self.drain_registry.drain_all();

        let crdt_ops = self.store.operation_log_snapshot();

        RoundBatch {
            targeted_entries,
            drain_entries,
            crdt_ops,
        }
    }

    /// Notify only on live value changes, with the canonical value as in [`CrdtNamespace::put`].
    /// Replaying the same operations with the same IDs produces no duplicate events.
    pub(crate) fn merge_crdt_ops(&self, ops: Vec<Operation>) {
        let mut log = OperationLog::new();
        for op in ops {
            log.append(op);
        }
        for change in self.store.merge(&log) {
            self.subscriber_registry
                .notify(&change.key, change.value.map(|v| vec![Bytes::from(v)]));
        }
    }

    pub fn is_prefix_configured(&self, prefix: &str) -> bool {
        self.configured_prefixes.read().contains(prefix)
    }
}

#[cfg(test)]
#[path = "../tests/unit/kv/tests.rs"]
mod tests;
