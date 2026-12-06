//! The chain index split into shards: each shard is a complete [`ChainIndex`] holding the workers
//! assigned to it, a lookup walks every shard and unions the scores.
//!
//! Why: with lanes on both sockets of a host, a single index has every run's version, length,
//! coverage words and child table, the arena's bump pointer and free lists, and the run slab
//! written from both sockets; the replay's duplicated corpus turns that into true sharing, and
//! the lane CPU per event doubles to triples against one socket. One shard per socket, each
//! written only by the lanes of that socket, removes every such line: no run state is shared
//! between shards, and the lookup, which writes nothing, reads them all.
//!
//! Exactness does not depend on the assignment: a shard is exact for its own workers whatever
//! the caller's affinity, the worker sets of the shards are disjoint, so the union of their
//! scores is the single index's answer. A caller with no control over which thread applies
//! which worker (the gateway's runtime workers on both sockets) is exact and merely pays the
//! sharing it did not avoid. `shards = 1` is the chain index itself behind one indirection:
//! the same ids, the same lookups, the same memory.
//!
//! Worker ids carry the shard: `shard << SHARD_SHIFT | local id`, so an id names its shard
//! without a table, and with one shard the ids are the chain index's own. Content held by workers
//! on two shards is stored once per shard (hash arrays and run headers; the lane maps are per
//! worker either way), which is the price of the split; `entry_count` counts it once per shard.
//!
//! When the optional shared external-tier lane is enabled (`external_capacity > 0`), shard 0 hosts
//! the single shared external lane so all external prefixes live in one bounded LRU. External
//! writes land in shard 0's slab and arena, and external-only runs under shard 0's root can cause
//! shard 0's `head_entry` probe in [`ShardedChainIndex::score_into`] to walk shard 0 even when
//! only external residency is present. [`ShardedChainIndex::deepest_with_external_into`] walks
//! every shard (mapping worker ids through `shard << SHARD_SHIFT | local`) and takes the shared
//! external depth from shard 0.

use std::{
    collections::BTreeSet,
    sync::atomic::{AtomicUsize, Ordering},
};

use crate::{
    block::{ApplyError, ContentHash, OverlapScores, SequenceHash, StoredBlock, WorkerIdExhausted},
    chain_index::{ChainIndex, ChainIndexStats},
    lane_map::ChainBlockMap,
};

/// Bits of a worker id below the shard number; a shard holds at most `1 << SHARD_SHIFT` worker
/// slots (the chain index allows 1,024).
pub const SHARD_SHIFT: u32 = 16;

const LOCAL_MASK: u32 = (1 << SHARD_SHIFT) - 1;

/// A chain index per shard; see the module documentation.
pub struct ShardedChainIndex {
    shards: Box<[ChainIndex]>,
    /// Where the next worker interned without a shard goes (round robin).
    next_shard: AtomicUsize,
}

impl ShardedChainIndex {
    /// `shards` chain indexes (at least one) with `max_workers` worker slots each.
    pub fn new(shards: usize, max_workers: usize) -> Self {
        Self::with_external_capacity(shards, max_workers, 0)
    }

    /// `shards` chain indexes (at least one) with `max_workers` worker slots each and a bounded
    /// shared external-tier lane retaining at most `external_capacity` distinct blocks on shard 0.
    pub fn with_external_capacity(
        shards: usize,
        max_workers: usize,
        external_capacity: usize,
    ) -> Self {
        let shards = shards.max(1);
        assert!(
            shards <= 1 << (32 - SHARD_SHIFT),
            "at most {} shards",
            1 << (32 - SHARD_SHIFT)
        );
        Self {
            shards: (0..shards)
                .map(|shard| {
                    if shard == 0 {
                        ChainIndex::with_external_capacity(max_workers, external_capacity)
                    } else {
                        let index = ChainIndex::with_max_workers(max_workers);
                        if external_capacity > 0 {
                            index.mark_external_enabled();
                            index.ensure_worker_incarnations();
                        }
                        index
                    }
                })
                .collect(),
            next_shard: AtomicUsize::new(0),
        }
    }

    /// `shards` chain indexes with the chain index's default worker slots.
    pub fn with_shards(shards: usize) -> Self {
        let shards = shards.max(1);
        Self {
            shards: (0..shards).map(|_| ChainIndex::new()).collect(),
            next_shard: AtomicUsize::new(0),
        }
    }

    pub fn shards(&self) -> usize {
        self.shards.len()
    }

    /// One shard's index, for per-shard figures.
    pub fn shard(&self, shard: usize) -> &ChainIndex {
        &self.shards[shard]
    }

    /// Lowers every shard's arena cap so a test reaches the caps in a few stores.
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
        if let Some(id) = self.worker_id(name) {
            return Ok(id);
        }
        self.shards[shard]
            .intern_worker(name)
            .map(|local| Self::global(shard, local))
    }

    /// Intern `name`, in the shard it already has or else the next one round robin: for a
    /// caller without a placement of its own (exact whatever the shard, see the module notes).
    pub fn intern_worker(&self, name: &str) -> Result<u32, WorkerIdExhausted> {
        if let Some(id) = self.worker_id(name) {
            return Ok(id);
        }
        let shard = if self.shards.len() == 1 {
            0
        } else {
            self.next_shard.fetch_add(1, Ordering::Relaxed) % self.shards.len()
        };
        self.intern_worker_in(shard, name)
    }

    /// The id of an interned worker.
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

    /// Configure the shared external-tier capacity bound (hosted on shard 0).
    pub fn set_external_capacity(&self, capacity: usize) {
        if capacity > 0 {
            for shard in &self.shards {
                shard.mark_external_enabled();
                shard.ensure_worker_incarnations();
            }
        }
        self.shards[0].set_external_capacity(capacity);
    }

    /// Maximum distinct blocks retained in the shared external-tier lane (`0` = disabled).
    pub fn external_capacity(&self) -> usize {
        self.shards[0].external_capacity()
    }

    /// Number of distinct blocks currently held in the shared external-tier lane.
    pub fn external_block_count(&self) -> usize {
        self.shards[0].external_block_count()
    }

    /// Whether the shared external-tier lane currently holds at least one block.
    pub fn has_external_blocks(&self) -> bool {
        self.shards[0].has_external_blocks()
    }

    /// Store `blocks` in the shared external lane (hosted on shard 0) after `parent`.
    ///
    /// See [`ChainIndex::apply_external_stored`] for parent-resolution and `local_map`
    /// generation requirements.
    pub fn apply_external_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        local_map: Option<&ChainBlockMap>,
    ) -> Result<usize, ApplyError> {
        if blocks.is_empty() || self.shards[0].external_capacity() == 0 {
            return Ok(0);
        }
        let shard = Self::shard_of(worker);
        let local = Self::local_id(worker);
        let incarnation = self.shards[shard].worker_incarnation(local);
        if shard == 0 {
            return self.shards[0].apply_external_stored_with_incarnation(
                worker,
                local,
                incarnation,
                blocks,
                parent,
                local_map,
                None,
                None,
            );
        }
        // Fast path for nonzero shards: try shard 0's external alias map first without walking or
        // allocating the local prefix chain. Only reconstruct the local prefix from `shards[shard]`
        // on an alias miss when a `local_map` parent is supplied.
        let first = self.shards[0].apply_external_stored_with_incarnation(
            worker,
            local,
            incarnation,
            blocks,
            parent,
            None,
            None,
            None,
        );
        if !matches!(first, Err(ApplyError::ParentBlockNotFound)) {
            return first;
        }
        let Some(parent_hash) = parent else {
            return first;
        };
        let Some((at, expected_gen)) =
            local_map.and_then(|map| map.get_with_generation(parent_hash))
        else {
            return first;
        };
        let Some((_, prefix, chain)) =
            self.shards[shard].local_parent_origin(local, at, expected_gen)
        else {
            return first;
        };
        self.shards[0].apply_external_stored_with_incarnation(
            worker,
            local,
            incarnation,
            blocks,
            parent,
            None,
            Some(prefix),
            Some(chain.as_slice()),
        )
    }

    /// Forget `hashes` (named by `worker`'s engine hashes at its current incarnation) from the
    /// shared external lane.
    pub fn apply_external_removed(&self, worker: u32, hashes: &[SequenceHash]) {
        let shard = Self::shard_of(worker);
        let local = Self::local_id(worker);
        let incarnation = self.shards[shard].worker_incarnation(local);
        self.shards[0].apply_external_removed_with_incarnation(worker, incarnation, hashes);
    }

    /// Forget shared external residency along `content_hashes` starting at `from_block`.
    pub fn invalidate_external_from<T>(
        &self,
        content_hashes: &[T],
        hash_of: impl Fn(&T) -> u64,
        from_block: usize,
    ) -> usize {
        self.shards[0].invalidate_external_from(content_hashes, hash_of, from_block)
    }

    /// Empty the shared external lane without disturbing per-worker holdings.
    pub fn clear_external(&self) {
        self.shards[0].clear_external();
    }

    /// Lock-free lookup of consecutive leading blocks held in the shared external lane.
    pub fn external_depth<T>(&self, content_hashes: &[T], hash_of: impl Fn(&T) -> u64) -> u32 {
        self.shards[0].external_depth(content_hashes, hash_of)
    }

    /// Lock-free lookup combining up to `cap` deepest per-worker holders across every shard
    /// (filtered by global worker ids in `within`, reporting global worker ids in `kept`) and the
    /// shared external-tier prefix depth hosted on shard 0.
    ///
    /// With a single shard (`shards == 1`), delegates directly to shard 0's single-walk lookup
    /// with zero extra work.
    pub fn deepest_with_external_into<T>(
        &self,
        content_hashes: &[T],
        hash_of: impl Fn(&T) -> u64,
        within: &[u64],
        cap: usize,
        mut below: impl FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) -> (usize, u32) {
        if let [only] = &*self.shards {
            return only.deepest_with_external_into(
                content_hashes,
                hash_of,
                within,
                cap,
                below,
                kept,
            );
        }
        kept.clear();
        let Some(first) = content_hashes.first() else {
            return (0, 0);
        };
        if cap == 0 || within.is_empty() {
            return self.shards[0].deepest_with_external_into(
                content_hashes,
                hash_of,
                within,
                cap,
                below,
                kept,
            );
        }
        let within_has = |global: u32| -> bool {
            within
                .get((global / 64) as usize)
                .is_some_and(|word| (word & (1u64 << (global % 64))) != 0)
        };
        let (mut walked, ext_depth) = if self.shards[0].has_external_blocks() {
            self.shards[0].score_with_external_into(content_hashes, &hash_of, |local, depth| {
                let global = Self::global(0, local);
                if within_has(global) {
                    kept.push((global, depth));
                }
            })
        } else {
            let walked =
                self.shards[0].score_into(content_hashes, &hash_of, false, |local, depth| {
                    let global = Self::global(0, local);
                    if within_has(global) {
                        kept.push((global, depth));
                    }
                });
            (walked, 0)
        };
        let first_hash = hash_of(first);
        for (shard, index) in self.shards.iter().enumerate().skip(1) {
            let Some(entry) = index.head_entry(first_hash) else {
                continue;
            };
            walked += index.score_from(entry, content_hashes, &hash_of, false, |local, depth| {
                let global = Self::global(shard, local);
                if within_has(global) {
                    kept.push((global, depth));
                }
            });
        }
        if kept.len() > cap {
            kept.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let cutoff = kept[cap - 1].1;
            let deeper = kept.partition_point(|&(_, depth)| depth > cutoff);
            let slots = cap - deeper;
            let mut seen = 0u32;
            for idx in deeper..kept.len() {
                let entry = kept[idx];
                if entry.1 < cutoff {
                    break;
                }
                seen += 1;
                if (seen as usize) <= slots {
                    kept[deeper + seen as usize - 1] = entry;
                } else {
                    let pick = below(seen) as usize;
                    if pick < slots {
                        kept[deeper + pick] = entry;
                    }
                }
            }
            kept.truncate(cap);
        }
        (walked, ext_depth)
    }

    /// Whether `worker`'s lane map holds the block with engine hash `key`.
    pub fn is_held(&self, worker: u32, map: &ChainBlockMap, key: SequenceHash) -> bool {
        self.index_of(worker).is_held(map, key)
    }

    /// Blocks `worker` holds.
    pub fn worker_block_count(&self, worker: u32) -> usize {
        self.index_of(worker)
            .worker_block_count(Self::local_id(worker))
    }

    /// Whether no worker of any shard holds a block (O(shards), each under its root's version).
    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(ChainIndex::is_empty)
    }

    /// Blocks held across all workers (a block two workers hold counts twice).
    pub fn current_size(&self) -> usize {
        self.shards.iter().map(ChainIndex::current_size).sum()
    }

    /// Distinct blocks held, per shard and summed: content held on two shards counts twice,
    /// which is exactly the memory the split costs.
    pub fn entry_count(&self) -> usize {
        self.shards.iter().map(ChainIndex::entry_count).sum()
    }

    /// Score every worker by how many leading blocks of the request it holds; the union over
    /// the shards. With `early_exit`, the workers holding the first block, each scored 1.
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

    /// The lookup behind [`find_matches`](Self::find_matches) for callers with their own hash
    /// type and result shape, over every shard: `report` receives `(worker, score)` once per
    /// worker with a non-empty prefix. Returns the runs walked, summed over the shards.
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
            // A shard whose root has no run starting with the request's first block holds
            // nothing of it: one probe of its root table and the shard is passed over.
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

    /// The lookup over one shard alone, for a caller that fans a lookup out to one thread per
    /// shard (one per socket) and merges: the call walks only that shard's memory, and `report`
    /// receives `(worker, score)` with the worker's global id, exactly the pairs
    /// [`score_into`](Self::score_into) would report for the shard. Worker sets are disjoint
    /// across shards, so the concatenation of every shard's reports is `score_into`'s answer.
    /// Returns the runs walked on the shard.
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
            total.external_blocks_live += stats.external_blocks_live;
            total.external_evictions += stats.external_evictions;
            total.external_invalidations += stats.external_invalidations;
            total.external_engine_conflicts += stats.external_engine_conflicts;
            total.external_cap_refusals += stats.external_cap_refusals;
            total.external_splits_by_hole += stats.external_splits_by_hole;
        }
        total
    }

    /// Shape and memory counters of each shard.
    pub fn shard_stats(&self) -> Vec<ChainIndexStats> {
        self.shards.iter().map(ChainIndex::stats).collect()
    }

    /// Every block every worker holds, as `(worker, position, content hash, prefix hash)`,
    /// with the workers' ids as the caller knows them.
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
