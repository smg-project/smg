//! The chain index split into shards: each shard is a complete [`ChainIndex`] holding the workers
//! assigned to it, a lookup walks every shard and unions the scores.
//!
//! Why: with lanes on both sockets, a single index has every run's version, length, coverage
//! words and child table, the arena's bump pointer and free lists, and the run slab written from
//! both sockets; the replay's duplicated corpus turns that into true sharing, and the lane CPU
//! per event doubles to triples against one socket. One shard per socket, written only by that
//! socket's lanes, removes every such line except the shared non-empty root count (updated only
//! on root 0<->1 flips); the lookup, which writes nothing, reads them all.
//!
//! Exactness does not depend on the assignment: a shard is exact for its own workers whatever
//! the caller's affinity, and the shards' worker sets are disjoint, so the union of their
//! scores is the single index's answer. A caller with no control over which thread applies
//! which worker (the gateway's runtime workers on both sockets) is exact and merely pays the
//! sharing it did not avoid. `shards = 1` is the chain index itself behind one indirection:
//! the same ids, the same lookups, the same memory.
//!
//! Worker ids carry the shard: `shard << SHARD_SHIFT | local id`, so an id names its shard
//! without a table, and with one shard the ids are the chain index's own. Content held by workers
//! on two shards is stored once per shard (hash arrays and run headers; the lane maps are per
//! worker either way), which is the price of the split; `entry_count` counts it once per shard.

use std::{
    collections::BTreeSet,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use parking_lot::Mutex;

use crate::{
    block::{ApplyError, ContentHash, OverlapScores, SequenceHash, StoredBlock, WorkerIdExhausted},
    chain_index::{ChainIndex, ChainIndexStats, SharedNonempty, DEFAULT_MAX_WORKERS},
    lane_map::ChainBlockMap,
};

/// A shard holds at most `1 << SHARD_SHIFT` worker slots (the chain index allows 1,024).
pub const SHARD_SHIFT: u32 = 16;

const LOCAL_MASK: u32 = (1 << SHARD_SHIFT) - 1;

/// A chain index per shard; see the module documentation.
pub struct ShardedChainIndex {
    shards: Box<[ChainIndex]>,
    nonempty_roots: Arc<SharedNonempty>,
    /// Serializes cross-shard intern misses (`shards > 1`) before any shard lock; holds the cursor.
    next_shard: Mutex<usize>,
}

impl ShardedChainIndex {
    /// `shards` chain indexes (at least one) with `max_workers` worker slots each.
    pub fn new(shards: usize, max_workers: usize) -> Self {
        let shards = shards.max(1);
        assert!(
            shards <= 1 << (32 - SHARD_SHIFT),
            "at most {} shards",
            1 << (32 - SHARD_SHIFT)
        );
        let nonempty = Arc::new(SharedNonempty::new(AtomicUsize::new(0)));
        Self {
            shards: (0..shards)
                .map(|_| ChainIndex::with_nonempty(max_workers, Some(Arc::clone(&nonempty))))
                .collect(),
            nonempty_roots: nonempty,
            next_shard: Mutex::new(0),
        }
    }

    /// `shards` chain indexes with the chain index's default worker slots.
    pub fn with_shards(shards: usize) -> Self {
        Self::new(shards, DEFAULT_MAX_WORKERS)
    }

    pub fn shards(&self) -> usize {
        self.shards.len()
    }

    /// One shard's index, for per-shard figures.
    pub fn shard(&self, shard: usize) -> &ChainIndex {
        &self.shards[shard]
    }

    #[cfg(test)]
    pub(crate) fn lower_arena_cap(&mut self, words: usize) {
        for shard in &mut self.shards {
            shard.lower_arena_cap(words);
        }
    }

    /// The shard a worker id names.
    #[inline]
    pub fn shard_of(worker: u32) -> usize {
        (worker >> SHARD_SHIFT) as usize
    }

    /// A worker's id within its shard.
    #[inline]
    pub fn local_id(worker: u32) -> u32 {
        worker & LOCAL_MASK
    }

    #[inline]
    fn global(shard: usize, local: u32) -> u32 {
        ((shard as u32) << SHARD_SHIFT) | local
    }

    #[inline]
    fn index_of(&self, worker: u32) -> &ChainIndex {
        &self.shards[Self::shard_of(worker)]
    }

    /// Intern `name` in `shard`; the id it already has if it is interned anywhere.
    pub fn intern_worker_in(&self, shard: usize, name: &str) -> Result<u32, WorkerIdExhausted> {
        assert!(
            shard < self.shards.len(),
            "shard {shard} of {}",
            self.shards.len()
        );
        if self.shards.len() == 1 {
            return self.shards[0].intern_worker(name);
        }
        if let Some(id) = self.worker_id(name) {
            return Ok(id);
        }
        self.intern_worker_locked(Some(shard), name)
    }

    /// Intern `name`, in the shard it already has or else the next one round robin: for a caller
    /// without a placement of its own.
    pub fn intern_worker(&self, name: &str) -> Result<u32, WorkerIdExhausted> {
        if self.shards.len() == 1 {
            return self.shards[0].intern_worker(name);
        }
        if let Some(id) = self.worker_id(name) {
            return Ok(id);
        }
        self.intern_worker_locked(None, name)
    }

    #[cold]
    #[inline(never)]
    fn intern_worker_locked(
        &self,
        target: Option<usize>,
        name: &str,
    ) -> Result<u32, WorkerIdExhausted> {
        let mut next = self.next_shard.lock();
        if let Some(id) = self.worker_id(name) {
            return Ok(id);
        }
        let shard = match target {
            Some(shard) => shard,
            None => {
                let shard = *next;
                *next = (shard + 1) % self.shards.len();
                shard
            }
        };
        self.shards[shard]
            .intern_worker(name)
            .map(|local| Self::global(shard, local))
    }

    pub fn worker_id(&self, name: &str) -> Option<u32> {
        self.shards.iter().enumerate().find_map(|(shard, index)| {
            index
                .worker_id(name)
                .map(|local| Self::global(shard, local))
        })
    }

    /// Store `blocks` for `worker` after `parent` (position 0 when `None`).
    pub fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        map: &mut ChainBlockMap,
    ) -> Result<(), ApplyError> {
        self.index_of(worker)
            .apply_stored(Self::local_id(worker), blocks, parent, map)
    }

    /// Forget the named blocks of `worker`; unknown hashes are ignored.
    pub fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], map: &mut ChainBlockMap) {
        self.index_of(worker)
            .apply_removed(Self::local_id(worker), hashes, map);
    }

    /// Forget every block of `worker` (the engine cleared its cache); the map is emptied.
    pub fn apply_cleared(&self, worker: u32, map: &mut ChainBlockMap) {
        self.index_of(worker)
            .apply_cleared(Self::local_id(worker), map);
    }

    /// Forget every block of `worker` (the worker left) and free its slot in its shard.
    pub fn remove_worker(&self, worker: u32, map: ChainBlockMap) {
        self.index_of(worker)
            .remove_worker(Self::local_id(worker), map);
    }

    /// Whether `worker`'s lane map holds the block with engine hash `key`.
    pub fn is_held(&self, worker: u32, map: &ChainBlockMap, key: SequenceHash) -> bool {
        self.index_of(worker).is_held(map, key)
    }

    pub fn worker_block_count(&self, worker: u32) -> usize {
        self.index_of(worker)
            .worker_block_count(Self::local_id(worker))
    }

    /// Whether no worker holds a block (O(1) count; Acquire pairs with Release on weak memory).
    pub fn is_empty(&self) -> bool {
        self.nonempty_roots.load(Ordering::Acquire) == 0
    }

    /// Blocks held across all workers (a block two workers hold counts twice).
    pub fn current_size(&self) -> usize {
        self.shards.iter().map(ChainIndex::current_size).sum()
    }

    /// Distinct blocks held, per shard and summed: content held on two shards counts twice.
    pub fn entry_count(&self) -> usize {
        self.shards.iter().map(ChainIndex::entry_count).sum()
    }

    /// With `early_exit`, only the workers holding the first block are scored, each scored 1.
    pub fn find_matches(&self, content_hashes: &[ContentHash], early_exit: bool) -> OverlapScores {
        if let [only] = &*self.shards {
            return only.find_matches(content_hashes, early_exit);
        }
        let mut out = OverlapScores::default();
        self.score_into(
            content_hashes,
            |content| content.0,
            early_exit,
            |worker, score| {
                out.scores.insert(worker, score);
            },
        );
        out
    }

    /// The lookup behind [`find_matches`](Self::find_matches) for callers with their own hash type
    /// and result shape, over every shard: `report` receives `(worker, score)` once per worker with
    /// a non-empty prefix.
    pub fn score_into<T>(
        &self,
        content_hashes: &[T],
        hash_of: impl Fn(&T) -> u64,
        early_exit: bool,
        mut report: impl FnMut(u32, u32),
    ) -> usize {
        if let [only] = &*self.shards {
            return only.score_into(content_hashes, &hash_of, early_exit, report);
        }
        let Some(first) = content_hashes.first() else {
            return 0;
        };
        let first = hash_of(first);
        let mut walked = 0;
        for (shard, index) in self.shards.iter().enumerate() {
            let Some(entry) = index.head_entry(first) else {
                continue;
            };
            walked += index.score_from(
                entry,
                content_hashes,
                &hash_of,
                early_exit,
                |worker, score| {
                    report(Self::global(shard, worker), score);
                },
            );
        }
        walked
    }

    /// Worker sets are disjoint, so the concatenation of every shard's reports is `score_into`'s
    /// answer.
    pub fn score_shard_into<T>(
        &self,
        shard: usize,
        content_hashes: &[T],
        hash_of: impl Fn(&T) -> u64,
        early_exit: bool,
        mut report: impl FnMut(u32, u32),
    ) -> usize {
        self.shards[shard].score_into(content_hashes, hash_of, early_exit, |worker, score| {
            report(Self::global(shard, worker), score);
        })
    }

    /// How many shards hold a chain starting with `first` (a diagnostic for the lookup's shard
    /// filter: a shard without the head costs one root probe, a shard with it a walk).
    pub fn shards_holding_head(&self, first: u64) -> usize {
        self.shards
            .iter()
            .filter(|index| index.head_entry(first).is_some())
            .count()
    }

    /// Mergeable adjacent pairs and the blocks their children hold, summed over the shards (see
    /// [`ChainIndex::debug_mergeable`]).
    #[doc(hidden)]
    pub fn debug_mergeable(&self) -> (usize, usize) {
        self.shards
            .iter()
            .map(ChainIndex::debug_mergeable)
            .fold((0, 0), |(p, b), (q, c)| (p + q, b + c))
    }

    /// Shape and memory counters summed over the shards.
    pub fn stats(&self) -> ChainIndexStats {
        let mut total = ChainIndexStats::default();
        for stats in self.shards.iter().map(ChainIndex::stats) {
            total.runs_allocated += stats.runs_allocated;
            total.runs_free += stats.runs_free;
            total.runs_live += stats.runs_live;
            total.blocks_live += stats.blocks_live;
            total.arena_bytes += stats.arena_bytes;
            total.arena_free_bytes += stats.arena_free_bytes;
            total.arena_chunk_bytes += stats.arena_chunk_bytes;
            total.header_bytes += stats.header_bytes;
            total.slab_bytes += stats.slab_bytes;
            total.engine_conflicts += stats.engine_conflicts;
            total.cap_refusals += stats.cap_refusals;
            total.landing_mismatches += stats.landing_mismatches;
            total.moved_hashes += stats.moved_hashes;
            total.splits_by_branch += stats.splits_by_branch;
            total.splits_by_hole += stats.splits_by_hole;
            total.splits_by_mid_run_store += stats.splits_by_mid_run_store;
            total.splits_by_prefix_holders += stats.splits_by_prefix_holders;
            total.runs_died += stats.runs_died;
            total.partial_entries += stats.partial_entries;
            total.max_partials = total.max_partials.max(stats.max_partials);
            total.child_entries += stats.child_entries;
            total.child_tombstones += stats.child_tombstones;
        }
        total
    }

    /// Shape and memory counters of each shard.
    pub fn shard_stats(&self) -> Vec<ChainIndexStats> {
        self.shards.iter().map(ChainIndex::stats).collect()
    }

    /// Every block every worker holds, as `(worker, position, content hash, prefix hash)`, with the
    /// workers' ids as the caller knows them.
    pub fn debug_blocks(&self) -> BTreeSet<(u32, usize, ContentHash, SequenceHash)> {
        self.shards
            .iter()
            .enumerate()
            .flat_map(|(shard, index)| {
                index
                    .debug_blocks()
                    .into_iter()
                    .map(move |(worker, position, content, prefix)| {
                        (Self::global(shard, worker), position, content, prefix)
                    })
            })
            .collect()
    }
}

impl Default for ShardedChainIndex {
    fn default() -> Self {
        Self::with_shards(1)
    }
}

#[cfg(test)]
#[path = "../tests/unit/sharded/tests.rs"]
mod tests;
