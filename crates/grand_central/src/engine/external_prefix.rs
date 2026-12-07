//! Generic sub-millisecond interface for shared external KV prefix caches.
//!
//! External KV stores (such as Mooncake Store, LMCache, or peer-to-peer KV
//! caches) can serve prompt prefixes across workers without a per-worker
//! `kv_events` stream. To keep routing decisions sub-millisecond, Grand Central
//! separates state synchronization from decision-time reads:
//!
//! - **Out-of-band sync plane:** a host's background task or client watches the
//!   external store and updates an in-memory [`ExternalPrefixCache`].
//! - **Decision hot path:** Grand Central calls [`ExternalPrefixCache::holds_a_block`]
//!   and [`ExternalPrefixCache::prefix_blocks`] synchronously against in-process
//!   memory, with no async waits and no HTTP/gRPC round trips.
//! - **Passive self-healing:** off the decision path, clean response completions
//!   that report fewer cached tokens than predicted invoke
//!   [`ExternalPrefixCache::invalidate_from`] to clear stale in-memory entries.

use std::sync::Arc;

use kv_index::{chain_prefix_hash, ChainIndex, ContentHash, SequenceHash, ShardedChainIndex};

/// One model's shared external KV prefix cache as its host keeps it in memory
/// (for example, a background-synced view of Mooncake Store, LMCache, or a
/// peer-to-peer KV store).
///
/// # Sub-millisecond Decision Contract
///
/// Grand Central calls [`Self::holds_a_block`] and [`Self::prefix_blocks`]
/// synchronously on the routing decision path. Implementations **must** answer
/// from in-process memory in sub-millisecond time and **must never** perform
/// network I/O, HTTP/gRPC round trips, or blocking waits during a decision.
/// External store clients synchronize state out-of-band on background tasks.
pub trait ExternalPrefixCache: Send + Sync {
    /// Whether the external cache currently holds any block for this model.
    ///
    /// Read in constant time when a pool's table is built and checked before
    /// each decision. While `false`, decisions skip [`Self::prefix_blocks`]
    /// completely. Defaults to `true` for hosts whose
    /// [`ExternalPrefixCaches::cache`] returns `None` while empty.
    fn holds_a_block(&self) -> bool {
        true
    }

    /// Consecutive leading blocks of `block_hashes` (each `block_size` tokens,
    /// hashed from the prompt head under [`crate::engine::HashSeeds::event`])
    /// held in the shared external KV store.
    ///
    /// Values exceeding `block_hashes.len()` are clamped by the engine. Must
    /// read in-process memory only, with no network or disk I/O.
    fn prefix_blocks(&self, block_hashes: &[u64], block_size: u32) -> u32;

    /// Non-blocking passive miss notification: a completed response reported
    /// fewer cached blocks than [`Self::prefix_blocks`] predicted, indicating
    /// that blocks along `block_hashes[from_block..]` were silently evicted or
    /// unavailable in the external store.
    ///
    /// `block_hashes` carries the request's full hashed prompt blocks (not
    /// truncated to the predicted prefix depth) so flat-set mirrors can also
    /// prune orphaned descendant keys at or past `from_block`.
    ///
    /// Invoked off the decision path on clean response completion. Must not
    /// block on network I/O (evict in-memory state directly or notify a
    /// background sync worker via a non-blocking channel such as `try_send`).
    fn invalidate_from(&self, block_hashes: &[u64], from_block: usize) {
        let _ = (block_hashes, from_block);
    }
}

/// Where a host keeps its models' shared external KV prefix caches.
///
/// # Sub-millisecond Routing Contract
///
/// Both [`Self::cache`] and [`Self::block_size`] may run on the routing path
/// (for example, when a pool's table is built during a request or a prompt is
/// hashed). Implementations **must** read non-blocking, in-process metadata
/// only and **must never** perform network or disk I/O.
pub trait ExternalPrefixCaches: Send + Sync {
    /// The shared external prefix cache for `model`, or `None` when external
    /// prefix caching is not active for `model`.
    ///
    /// Queried when a pool's table is built (which can happen on the routing
    /// path), never once per request on a warm table. Must use non-blocking,
    /// in-process metadata only.
    fn cache(&self, model: &str) -> Option<Arc<dyn ExternalPrefixCache>>;

    /// Optional cache block size of `model` in tokens, used when no per-worker
    /// cache-event index states a block size of record.
    ///
    /// Must use non-blocking, in-process metadata only.
    fn block_size(&self, model: &str) -> Option<u32> {
        let _ = model;
        None
    }
}

/// Wraps a single [`ExternalPrefixCache`] as [`ExternalPrefixCaches`] serving
/// every model (used by `WorkerData::with_external_cache` and
/// `Affinity::set_external_cache` for single-model hosts or hosts whose models
/// share an interchangeable KV namespace).
#[cfg(feature = "in-process")]
pub(crate) struct SharedExternalCache(pub(crate) Arc<dyn ExternalPrefixCache>);

#[cfg(feature = "in-process")]
impl ExternalPrefixCaches for SharedExternalCache {
    fn cache(&self, _model: &str) -> Option<Arc<dyn ExternalPrefixCache>> {
        Some(Arc::clone(&self.0))
    }
}

/// Folds a per-block content hash (`block_hash`) onto `parent` (`None` at
/// block 0) into a position-dependent cumulative prefix hash.
///
/// Custom [`ExternalPrefixCache`] implementations backed by flat hash sets can
/// fold `block_hashes` step-by-step with this function so identical token
/// blocks at different prompt offsets never collide.
#[inline]
#[must_use]
pub fn chain_block_hash(parent: Option<u64>, block_hash: u64) -> u64 {
    match parent {
        None => block_hash,
        Some(prev) => chain_prefix_hash(SequenceHash(prev), ContentHash(block_hash)).0,
    }
}

impl ExternalPrefixCache for ChainIndex {
    fn holds_a_block(&self) -> bool {
        self.has_external_blocks()
    }

    fn prefix_blocks(&self, block_hashes: &[u64], _block_size: u32) -> u32 {
        self.external_depth(block_hashes, |&hash| hash)
    }

    fn invalidate_from(&self, block_hashes: &[u64], from_block: usize) {
        self.invalidate_external_from(block_hashes, |&hash| hash, from_block);
    }
}

impl ExternalPrefixCache for ShardedChainIndex {
    fn holds_a_block(&self) -> bool {
        self.has_external_blocks()
    }

    fn prefix_blocks(&self, block_hashes: &[u64], _block_size: u32) -> u32 {
        self.external_depth(block_hashes, |&hash| hash)
    }

    fn invalidate_from(&self, block_hashes: &[u64], from_block: usize) {
        self.invalidate_external_from(block_hashes, |&hash| hash, from_block);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/external_prefix/tests.rs"]
mod tests;
