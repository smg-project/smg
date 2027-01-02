use std::{
    collections::{hash_map::Entry, HashMap},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use kv_index::{
    salt::{content_hash_with_seed, namespace_seed},
    ApplyError, ContentHash, GroupKind, SequenceHash, StoredBlock, WorkerGroups,
};
use rustc_hash::{FxHashMap, FxHashSet};
use tracing::warn;

use crate::{
    common_proto::{
        kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheEvent, KvCacheLocality,
        KvCacheTier, KvEventBatch,
    },
    metrics::writers::Metrics,
};

/// One model's index, as the cache events write it.
pub trait BlockIndex {
    /// The reverse map a writer keeps for each worker.
    type Held: HeldBlocks;

    /// Store blocks after `parent`, or from the root when it is absent.
    fn apply_stored(
        &self,
        worker: u32,
        blocks: &[StoredBlock],
        parent: Option<SequenceHash>,
        held: &mut Self::Held,
    ) -> Result<(), ApplyError>;

    fn apply_removed(&self, worker: u32, hashes: &[SequenceHash], held: &mut Self::Held);

    fn apply_cleared(&self, worker: u32, held: &mut Self::Held);

    /// The worker's cache group view, created on the first call.
    fn groups(&self, worker: u32) -> Arc<WorkerGroups>;
}

/// The blocks the index holds for one worker, by sequence hash.
#[expect(
    clippy::len_without_is_empty,
    reason = "The apply rules need the number of held blocks"
)]
pub trait HeldBlocks: Default {
    fn contains_key(&self, hash: SequenceHash) -> bool;

    fn len(&self) -> usize;

    /// The sequence hashes the worker holds, in any order.
    fn hashes(&self) -> Vec<SequenceHash>;
}

/// Apply a single KV cache event to the indexer.
pub fn apply_event<I: BlockIndex>(
    event: &KvCacheEvent,
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    let Some(ref data) = event.data else {
        return;
    };

    match data {
        kv_cache_event::Data::Stored(stored) => {
            match worker_blocks.admit(
                stored.kv_cache_spec_kind.as_deref(),
                stored.group_idx,
                tokenful(stored),
                stored.locality,
                stored.ownership.as_deref(),
            ) {
                // A kind-less store of a group that is the main signal
                // is the index's, as its tokenful stores are.
                Placement::Main | Placement::MainAndGroup(_) => {
                    apply_stored(stored, worker_id, indexer, worker_blocks);
                }
                Placement::Group(mask) => {
                    apply_group_stored(stored, mask, true, true, worker_id, indexer, worker_blocks);
                }
                Placement::Skip => {}
            }
        }
        kv_cache_event::Data::Removed(removed) => {
            match worker_blocks.admit(
                None,
                removed.group_idx,
                false,
                removed.locality,
                removed.ownership.as_deref(),
            ) {
                Placement::Main => {
                    if removed
                        .group_idx
                        .is_some_and(|group| worker_blocks.shown.is_main_signal(group))
                    {
                        worker_blocks.counters.window_only_removals += 1;
                    }
                    apply_removed(removed, worker_id, indexer, worker_blocks);
                }
                Placement::MainAndGroup(mask) => {
                    worker_blocks.counters.window_only_removals += 1;
                    apply_removed(removed, worker_id, indexer, worker_blocks);
                    apply_group_removed(removed, mask, worker_blocks);
                }
                Placement::Group(mask) => {
                    apply_group_removed(removed, mask, worker_blocks);
                }
                Placement::Skip => {}
            }
        }
        kv_cache_event::Data::Cleared(cleared) => {
            if worker_blocks.admit(None, None, false, None, cleared.ownership.as_deref())
                == Placement::Main
            {
                apply_cleared(worker_id, indexer, worker_blocks);
            }
        }
    }
}

/// Stores of cache groups other than main attention come last: the engines publish them ahead of
/// the main group's store of the same blocks.
pub fn apply_events<I: BlockIndex>(
    events: &[KvCacheEvent],
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    let (restarted, hybrid) = worker_blocks.shown.show_batch(events);
    if let Some((group, group_count)) = restarted {
        main_group_shown(worker_id, indexer, worker_blocks, group, group_count);
    }
    if hybrid && worker_blocks.groups.is_none() {
        let indexed = worker_blocks.blocks.len();
        if indexed > 0 {
            worker_blocks.counters.group_view_late += 1;
            warn!(
                worker_id,
                indexed,
                "KV cache group view created after the worker's main blocks were indexed; its rule stays off until the worker's next clear or a restart leaves the view complete"
            );
        }
        worker_blocks.view(indexer, worker_id).created_over(indexed);
    }
    use kv_cache_event::Data;
    let (mut deferred, mut index, mut groups) = (Vec::<Option<Deferred<'_>>>::new(), None, 0u64);
    let mut seg_width = segment_main_width(events, &worker_blocks.shown);
    let replay =
        |(ev, store, _, mask): Deferred<'_>, state: &mut WorkerIndexState<I::Held>| match mask {
            Some(mask) => apply_group_stored(store, mask, false, true, worker_id, indexer, state),
            None => apply_event(ev, worker_id, indexer, state),
        };
    for (pos, event) in events.iter().enumerate() {
        if let Some(Data::Stored(stored)) = &event.data {
            let (typed, width) = (stored.kv_cache_spec_kind.is_some(), store_width(stored));
            let min_width = worker_blocks.block_of_record.max(seg_width);
            let sub = typed && width.is_some_and(|w| (w as i32) < min_width);
            if let Some(group) = stored.group_idx.filter(|_| {
                !foreign(stored)
                    && stored_tier(stored).is_some()
                    && worker_blocks.shown.is_group_store(stored)
            }) {
                if sub {
                    worker_blocks.shown.show_group(group);
                    worker_blocks.counters.sub_block_stores += 1;
                    worker_blocks.counters.sub_block_blocks += stored.blocks.len() as u64;
                    continue;
                }
                let learned = typed.then(|| {
                    let mask = group_mask(group);
                    worker_blocks.shown.show_group(group);
                    let state = &mut *worker_blocks;
                    apply_group_stored(stored, mask, true, false, worker_id, indexer, state);
                    mask
                });
                groups |= 1 << group.min(63);
                deferred.push(Some((event, stored, group, learned)));
                if let Some(map) = &mut index {
                    index_deferred(map, group, stored, deferred.len() - 1);
                }
                continue;
            }
        }
        match event.data.as_ref().filter(|_| !deferred.is_empty()) {
            Some(Data::Cleared(cleared)) if !foreign_owner(cleared.ownership.as_deref()) => {
                for entry in deferred.drain(..).flatten() {
                    replay(entry, worker_blocks);
                }
                (index, groups) = (None, 0);
            }
            Some(Data::Stored(stored)) if !foreign(stored) => {
                let kind = stored.kv_cache_spec_kind.as_deref();
                let main = kind.is_some_and(|kind| MAIN_ATTENTION_KINDS.contains(&kind));
                for slot in deferred.iter_mut().filter(|_| main) {
                    if let Some(entry) = slot.take_if(|(_, _, group, mask)| {
                        mask.is_some() && Some(*group) == stored.group_idx
                    }) {
                        replay(entry, worker_blocks);
                    }
                }
            }
            Some(Data::Removed(removed))
                if !foreign_owner(removed.ownership.as_deref()) && !remote(removed.locality) =>
            {
                let tier = indexed_tier(removed.tier, removed.cache_level);
                let has = |&group: &u32| groups & (1 << group.min(63)) != 0;
                if let (Some(rem_tier), Some(group)) = (tier, removed.group_idx.filter(has)) {
                    let live = |hash| worker_blocks.has_group_copy(hash, group, rem_tier);
                    let hashes = &removed.block_hashes;
                    for slot in rem_slots(&deferred, &mut index, (group, rem_tier), hashes, live) {
                        if let Some(entry) = deferred[slot].take() {
                            replay(entry, worker_blocks);
                        }
                    }
                }
            }
            _ => {}
        }
        apply_event(event, worker_id, indexer, worker_blocks);
        if is_owned_clear(event) {
            seg_width = segment_main_width(&events[pos + 1..], &worker_blocks.shown);
        }
    }
    for entry in deferred.into_iter().flatten() {
        replay(entry, worker_blocks);
    }
}

type Deferred<'a> = (&'a KvCacheEvent, &'a KvBlocksStored, u32, Option<u16>);
type DeferredIndex = FxHashMap<(u32, i64), [Vec<usize>; 2]>;

fn is_owned_clear(event: &KvCacheEvent) -> bool {
    matches!(&event.data, Some(kv_cache_event::Data::Cleared(cleared)) if !foreign_owner(cleared.ownership.as_deref()))
}

fn segment_main_width(events: &[KvCacheEvent], shown: &GroupsShown) -> i32 {
    let mut width = 0;
    for event in events.iter().take_while(|event| !is_owned_clear(event)) {
        if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
            let main = !foreign(stored) && stored_tier(stored).is_some() && tokenful(stored);
            if main && !shown.is_group_store(stored) {
                width = width.max(store_width(stored).unwrap_or(0));
            }
        }
    }
    width as i32
}

fn index_deferred(index: &mut DeferredIndex, group: u32, stored: &KvBlocksStored, slot: usize) {
    let tier = stored_tier(stored).map_or(0, |tier| tier as usize);
    for block in &stored.blocks {
        let bucket = &mut index.entry((group, block.block_hash)).or_default()[tier];
        if bucket.last() != Some(&slot) {
            bucket.push(slot);
        }
    }
}

fn rem_slots(
    deferred: &[Option<Deferred<'_>>],
    index: &mut Option<DeferredIndex>,
    (group, rem_tier): (u32, IndexedTier),
    hashes: &[i64],
    live: impl Fn(SequenceHash) -> bool,
) -> Vec<usize> {
    let map = index.get_or_insert_with(|| {
        let mut built = FxHashMap::default();
        for (slot, entry) in deferred.iter().enumerate() {
            if let Some(&(_, store, store_group, _)) = entry.as_ref() {
                index_deferred(&mut built, store_group, store, slot);
            }
        }
        built
    });
    let (same, other, mut matched) = (rem_tier as usize, 1 - rem_tier as usize, Vec::new());
    for &hash in hashes {
        let Some(buckets) = map.get_mut(&(group, hash)) else {
            continue;
        };
        let drained = std::mem::take(&mut buckets[same]);
        let first = drained.iter().find(|&&slot| deferred[slot].is_some());
        let cut = live(hash.into()).then_some(0).or_else(|| {
            first.map(|&slot| buckets[other].partition_point(|&other_slot| other_slot <= slot))
        });
        matched.extend(drained);
        if let Some(cut) = cut {
            matched.extend(buckets[other].split_off(cut));
        }
    }
    matched.sort_unstable();
    matched.dedup();
    matched
}
/// The time, stored and removed block counts, and age of one batch from [`apply_batch_measured`].
#[derive(Debug, Clone, Copy)]
pub struct AppliedBatchStats {
    pub took: Duration,
    pub stored_blocks: usize,
    pub removed_blocks: usize,
    pub lag: Option<f64>,
}

/// Applies a batch's events, records metrics for the stores the index did not take, and returns
/// the batch's time, block counts and age.
pub fn apply_batch_measured<I: BlockIndex>(
    batch: &KvEventBatch,
    worker_url: &str,
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) -> AppliedBatchStats {
    let started = Instant::now();
    let counters_before = worker_blocks.counters;
    let (mut stored_blocks, mut removed_blocks) = (0usize, 0usize);
    for event in &batch.events {
        match &event.data {
            Some(kv_cache_event::Data::Stored(stored)) => stored_blocks += stored.blocks.len(),
            Some(kv_cache_event::Data::Removed(removed)) => {
                removed_blocks += removed.block_hashes.len();
            }
            _ => {}
        }
    }
    apply_events(&batch.events, worker_id, indexer, worker_blocks);
    let took = started.elapsed();
    record_not_indexed(worker_url, &worker_blocks.counters, &counters_before);
    let lag = if batch.snapshot.is_some() || batch.replayed {
        None
    } else {
        batch_lag(batch.timestamp)
    };
    AppliedBatchStats {
        took,
        stored_blocks,
        removed_blocks,
        lag,
    }
}

/// Applies a batch to a worker's index, records its metrics under `stored_op` and `disposition`,
/// and returns the time it took.
pub fn apply_counted<I: BlockIndex>(
    batch: &KvEventBatch,
    worker_url: &str,
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
    stored_op: &'static str,
    disposition: &'static str,
) -> Duration {
    let stats = apply_batch_measured(batch, worker_url, worker_id, indexer, worker_blocks);
    Metrics::record_kv_event_applied(
        worker_url,
        stored_op,
        stats.stored_blocks,
        stats.removed_blocks,
        stats.lag,
        disposition,
    );
    stats.took
}

fn record_not_indexed(worker_url: &str, after: &WorkerIndexCounters, before: &WorkerIndexCounters) {
    let (stores, blocks) = after.parentless_since(before);
    if stores > 0 {
        Metrics::record_kv_event_parentless(worker_url, stores, blocks);
    }
    let (stores, blocks) = after.sub_block_since(before);
    if stores > 0 {
        Metrics::record_kv_event_sub_block(worker_url, stores, blocks);
    }
    let (stores, blocks) = after.cap_refused_since(before);
    if stores > 0 {
        Metrics::record_kv_event_cap_refused(worker_url, stores, blocks);
    }
}

/// None for an unstamped batch or a stamp ahead of this clock.
fn batch_lag(published_at: f64) -> Option<f64> {
    if published_at <= 0.0 {
        return None;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let lag = now - published_at;
    (lag.is_finite() && lag >= 0.0).then_some(lag)
}

fn apply_stored<I: BlockIndex>(
    stored: &KvBlocksStored,
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    let Some(tier) = stored_tier(stored) else {
        worker_blocks.counters.untracked_tier += 1;
        return;
    };
    if worker_blocks.sub_block(worker_id, &stored.blocks) {
        return;
    }
    if stored.blocks.is_empty() {
        return;
    }
    if stored.blocks.iter().any(|block| block.token_ids.is_empty()) {
        worker_blocks.counters.tokenless_stores += 1;
        return;
    }
    worker_blocks.retire_if_active(stored.group_idx);

    let parent_seq_hash = stored.parent_block_hash.map(SequenceHash::from);
    if parent_seq_hash.is_some_and(|parent| !worker_blocks.blocks.contains_key(parent)) {
        worker_blocks.counters.parentless_stores += 1;
        worker_blocks.counters.parentless_blocks += stored.blocks.len() as u64;
        let hashes = stored
            .blocks
            .iter()
            .map(|b| SequenceHash::from(b.block_hash));
        worker_blocks.note_held_copies(hashes, tier);
        return;
    }

    let seed = namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
    let mut blocks = std::mem::take(&mut worker_blocks.scratch_stored);
    blocks.clear();
    blocks.extend(
        stored
            .blocks
            .iter()
            .map(|block| convert_kv_block(block, seed)),
    );
    let had_blocks = worker_blocks.blocks.len() > 0;
    let mut indexed = std::mem::take(&mut worker_blocks.scratch_indexed);
    indexed.clear();
    indexed.extend(
        blocks
            .iter()
            .map(|b| worker_blocks.blocks.contains_key(b.seq_hash)),
    );

    let placed_after = match indexer.apply_stored(
        worker_id,
        &blocks,
        parent_seq_hash,
        &mut worker_blocks.blocks,
    ) {
        Ok(()) => {
            worker_blocks.note_stored(
                blocks.iter().map(|b| b.seq_hash),
                &indexed,
                blocks.len(),
                tier,
            );
            Some((parent_seq_hash, blocks.len()))
        }
        Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound) => {
            worker_blocks.counters.parentless_stores += 1;
            worker_blocks.counters.parentless_blocks += blocks.len() as u64;
            worker_blocks.note_held_copies(blocks.iter().map(|b| b.seq_hash), tier);
            None
        }
        Err(ApplyError::ArenaCapReached { placed }) => {
            note_cap_refusal(worker_blocks, worker_id, blocks.len() - placed);
            if had_blocks && worker_blocks.blocks.len() == 0 {
                worker_blocks.copies.clear();
                if let Some(view) = worker_blocks.groups.clone() {
                    worker_blocks.restart_groups(&view);
                }
                None
            } else {
                worker_blocks.note_stored(
                    blocks.iter().map(|b| b.seq_hash),
                    &indexed,
                    placed,
                    tier,
                );
                (placed > 0).then_some((parent_seq_hash, placed))
            }
        }
    };
    if let (Some((parent, placed)), Some(view)) = (placed_after, worker_blocks.groups.clone()) {
        let named: Vec<(SequenceHash, ContentHash)> = blocks
            .iter()
            .take(placed)
            .map(|block| (block.seq_hash, block.content_hash))
            .collect();
        let promoted = view.main_stored(parent, &named);
        worker_blocks.counters.group_blocks += promoted as u64;
        if promoted != 0 {
            worker_blocks.mark_group_placed(&named);
        }
        worker_blocks.counters.group_unnamed = view.unnamed_blocks();
    }
    if blocks.capacity() > SCRATCH_CAP {
        blocks.clear();
        blocks.shrink_to(SCRATCH_CAP);
    }
    if indexed.capacity() > SCRATCH_CAP {
        indexed.clear();
        indexed.shrink_to(SCRATCH_CAP);
    }
    worker_blocks.scratch_stored = blocks;
    worker_blocks.scratch_indexed = indexed;
}

fn note_cap_refusal<H: HeldBlocks>(
    worker_blocks: &mut WorkerIndexState<H>,
    worker_id: u32,
    refused: usize,
) {
    worker_blocks.counters.cap_refused_stores += 1;
    worker_blocks.counters.cap_refused_blocks += refused as u64;
    if worker_blocks.counters.cap_refused_stores == 1 {
        warn!(
            worker_id = worker_id,
            blocks = refused,
            "KV index declined a store at an arena cap (a run's fan-out or length); \
             further refusals for this worker are counted, not logged"
        );
    }
}

fn apply_group_stored<I: BlockIndex>(
    stored: &KvBlocksStored,
    mask: u16,
    learn: bool,
    place: bool,
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    let Some(tier) = stored_tier(stored) else {
        worker_blocks.counters.untracked_tier += 1;
        return;
    };
    let width = stored
        .blocks
        .first()
        .map_or(0, |block| block.block_size)
        .max(0);
    if width > 0 && worker_blocks.block_of_record > 0 && width < worker_blocks.block_of_record {
        worker_blocks.counters.sub_block_stores += 1;
        worker_blocks.counters.sub_block_blocks += stored.blocks.len() as u64;
        return;
    }
    let view = worker_blocks.view(indexer, worker_id);
    let kind = (mask.count_ones() == 1)
        .then(|| {
            group_kind(
                stored.kv_cache_spec_kind.as_deref(),
                stored.kv_cache_spec_sliding_window,
            )
        })
        .flatten();
    for group in (0..u16::BITS).filter(|group| learn && mask & (1 << group) != 0) {
        view.learn(group, kind, width as u32);
    }
    if !place {
        return;
    }
    match stored.group_idx.filter(|_| mask != 0) {
        Some(group) => worker_blocks.store_group(&view, group, tier, &stored.blocks),
        None => worker_blocks.counters.group_unplaced += stored.blocks.len() as u64,
    }
    worker_blocks.counters.group_stores += 1;
    worker_blocks.counters.group_dropped = view.dropped_blocks();
}

fn apply_group_removed<H: HeldBlocks>(
    removed: &KvBlocksRemoved,
    mask: u16,
    worker_blocks: &mut WorkerIndexState<H>,
) {
    let Some(tier) = indexed_tier(removed.tier, removed.cache_level) else {
        worker_blocks.counters.untracked_tier += 1;
        return;
    };
    worker_blocks.counters.group_removals += 1;
    if let Some(group) = removed.group_idx.filter(|_| mask != 0) {
        worker_blocks.remove_group(group, tier, &removed.block_hashes);
    }
}

/// A removal names one tier; a block leaves the index only when no indexed copy remains on
/// another tier.
fn apply_removed<I: BlockIndex>(
    removed: &KvBlocksRemoved,
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    let Some(tier) = indexed_tier(removed.tier, removed.cache_level) else {
        worker_blocks.counters.untracked_tier += 1;
        return;
    };

    let hashes = removed.block_hashes.iter().map(|&h| SequenceHash::from(h));
    let mut seq_hashes = std::mem::take(&mut worker_blocks.scratch_removed);
    seq_hashes.clear();
    if tier == IndexedTier::Device && worker_blocks.copies.is_empty() {
        seq_hashes.extend(hashes);
    } else {
        seq_hashes.extend(hashes.filter(|&seq_hash| worker_blocks.release(seq_hash, tier)));
    }

    indexer.apply_removed(worker_id, &seq_hashes, &mut worker_blocks.blocks);
    if let Some(view) = &worker_blocks.groups {
        view.main_removed(&seq_hashes);
    }
    if seq_hashes.capacity() > SCRATCH_CAP {
        seq_hashes.clear();
        seq_hashes.shrink_to(SCRATCH_CAP);
    }
    worker_blocks.scratch_removed = seq_hashes;
}

fn main_group_shown<I: BlockIndex>(
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
    group: u32,
    group_count: usize,
) {
    let dropped = worker_blocks.blocks.len();
    let held = (group_count == 1 && group_mask(group) != 0).then(|| worker_blocks.blocks.hashes());
    indexer.apply_cleared(worker_id, &mut worker_blocks.blocks);
    worker_blocks.counters.main_signal_dropped += dropped as u64;
    let view = worker_blocks.view(indexer, worker_id);
    worker_blocks.restart_groups(&view);
    match group_count {
        1 if group_mask(group) != 0 => {
            worker_blocks.migrate_signal_copies(&view, group, held.as_deref().unwrap_or(&[]));
            worker_blocks.counters.group_dropped = view.dropped_blocks();
        }
        _ => {
            let over = dropped.max(worker_blocks.copies.len());
            worker_blocks.copies.clear();
            if over > 0 {
                worker_blocks.counters.group_view_late += 1;
                warn!(
                    worker_id,
                    main_signal_dropped = dropped,
                    groups = group_count,
                    "KV cache group view restarted over the blocks of more than one main-signal group, or of one the rule cannot read; its rule stays off until the worker's next clear"
                );
            }
            view.created_over(over);
        }
    }
}

/// Drops every block of a worker from the index and forgets its copies and its block of record.
pub fn apply_cleared<I: BlockIndex>(
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    indexer.apply_cleared(worker_id, &mut worker_blocks.blocks);
    worker_blocks.index_emptied();
}

/// Turns a wire block into a stored block, hashing its tokens under `seed`.
#[inline]
pub fn convert_kv_block(block: &KvBlock, seed: u64) -> StoredBlock {
    StoredBlock {
        seq_hash: SequenceHash::from(block.block_hash),
        content_hash: content_hash_with_seed(&block.token_ids, seed),
    }
}

/// Disk and external copies are not indexed; a hit there costs an engine-side fetch the router
/// cannot price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexedTier {
    Device,
    Host,
}

/// Absent `cache_level` means the device; `None` when the index does not track that tier.
#[inline]
pub fn indexed_tier(tier: Option<i32>, cache_level: Option<i32>) -> Option<IndexedTier> {
    let tier = match tier.and_then(|tier| KvCacheTier::try_from(tier).ok()) {
        Some(KvCacheTier::Unspecified) | None => match cache_level.unwrap_or(0) {
            0 => KvCacheTier::Device,
            1 => KvCacheTier::Host,
            2 => KvCacheTier::Disk,
            _ => KvCacheTier::External,
        },
        Some(tier) => tier,
    };
    match tier {
        KvCacheTier::Unspecified | KvCacheTier::Device => Some(IndexedTier::Device),
        KvCacheTier::Host => Some(IndexedTier::Host),
        KvCacheTier::Disk | KvCacheTier::External => None,
    }
}

/// The tier a store's blocks are on, when the index tracks it: the store's `tier`, else its first
/// block's `cache_level`.
#[inline]
pub fn stored_tier(stored: &KvBlocksStored) -> Option<IndexedTier> {
    let first_level = stored.blocks.first().and_then(|block| block.cache_level);
    indexed_tier(stored.tier, first_level)
}

/// A width of zero or less is unknown, and names none.
#[inline]
pub fn store_width(stored: &KvBlocksStored) -> Option<u32> {
    stored
        .blocks
        .first()
        .and_then(|block| u32::try_from(block.block_size).ok())
        .filter(|&width| width > 0)
}

const MAIN_ATTENTION_KINDS: [&str; 3] = ["full_attention", "mla_attention", "sink_full_attention"];

/// `kvcr` is a residency agent; its events are skipped.
#[inline]
fn foreign_owner(ownership: Option<&str>) -> bool {
    ownership.is_some_and(|owner| owner.eq_ignore_ascii_case("kvcr"))
}

#[inline]
fn remote(locality: Option<i32>) -> bool {
    locality.is_some_and(|locality| locality == KvCacheLocality::Remote as i32)
}

/// [`GroupsShown::admit`] and the batch pre-scans skip it, so a foreign store shows neither a main
/// group nor a window group.
#[inline]
fn foreign(stored: &KvBlocksStored) -> bool {
    foreign_owner(stored.ownership.as_deref()) || remote(stored.locality)
}

/// Whether every block of a store carries its tokens: a main-lane store does, a group lane's store
/// (hashes only) does not.
#[inline]
pub fn tokenful(stored: &KvBlocksStored) -> bool {
    !stored.blocks.is_empty()
        && stored
            .blocks
            .iter()
            .all(|block| !block.token_ids.is_empty())
}

const WINDOW_KINDS: [&str; 2] = ["sliding_window", "sliding_window_mla"];

const STATE_KIND: &str = "mamba";

fn group_kind(kind: Option<&str>, window: Option<u32>) -> Option<GroupKind> {
    let kind = kind?;
    Some(if MAIN_ATTENTION_KINDS.contains(&kind) {
        GroupKind::Main
    } else if WINDOW_KINDS.contains(&kind) {
        GroupKind::SlidingWindow {
            window: window.unwrap_or(0),
        }
    } else if kind == STATE_KIND {
        GroupKind::State
    } else {
        GroupKind::Unknown
    })
}

/// Where a cache event goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Main,
    MainSignal,
    Group(u32),
    MainAndGroup(u32),
    ForeignOwner,
    Remote,
    GroupNameless,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    Main,
    Group(u16),
    MainAndGroup(u16),
    Skip,
}

fn group_mask(group: u32) -> u16 {
    1u16.checked_shl(group).unwrap_or(0)
}

/// An engine's full report mode re-announces whole hit chains without removals, so the cap bounds
/// the extra removals needed before the block leaves the index.
const COPIES_CAP: u8 = 8;

/// What the index did not take at face value, by reason; logged when the worker's subscription
/// ends.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerIndexCounters {
    untracked_tier: u64,
    pub group_stores: u64,
    pub group_blocks: u64,
    pub group_unplaced: u64,
    pub group_removals: u64,
    pub group_nameless: u64,
    group_dropped: u64,
    pub group_unnamed: u64,
    pub group_view_late: u64,
    tokenless_stores: u64,
    window_only_stores: u64,
    window_only_removals: u64,
    pub main_signal_dropped: u64,
    remote: u64,
    foreign_owner: u64,
    unknown_copy: u64,
    duplicate_copies: u64,
    capped_copies: u64,
    pub parentless_stores: u64,
    pub parentless_blocks: u64,
    pub cap_refused_stores: u64,
    pub cap_refused_blocks: u64,
    /// Not indexed: a request is chunked at the block of record and never matches one, and their
    /// parents are never published.
    pub sub_block_stores: u64,
    pub sub_block_blocks: u64,
}

impl WorkerIndexCounters {
    pub fn parentless_since(&self, before: &Self) -> (u64, u64) {
        (
            self.parentless_stores - before.parentless_stores,
            self.parentless_blocks - before.parentless_blocks,
        )
    }

    pub fn cap_refused_since(&self, before: &Self) -> (u64, u64) {
        (
            self.cap_refused_stores - before.cap_refused_stores,
            self.cap_refused_blocks - before.cap_refused_blocks,
        )
    }

    pub fn sub_block_since(&self, before: &Self) -> (u64, u64) {
        (
            self.sub_block_stores - before.sub_block_stores,
            self.sub_block_blocks - before.sub_block_blocks,
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Copies {
    device: u8,
    host: u8,
}

impl Copies {
    fn on(&mut self, tier: IndexedTier) -> &mut u8 {
        match tier {
            IndexedTier::Device => &mut self.device,
            IndexedTier::Host => &mut self.host,
        }
    }

    fn none(self) -> bool {
        self.device == 0 && self.host == 0
    }

    fn take(&mut self, tier: IndexedTier) -> Option<bool> {
        let count = self.on(tier);
        *count = count.checked_sub(1)?;
        Some(self.none())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GroupCopies {
    copies: Copies,
    placed: bool,
}

/// Matches `WorkerGroups`'s pending-block cap so `restart_groups` prunes excess placed hashes first.
const GROUP_PENDING_CAP: usize = 1 << 20;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct OverflowGroups {
    non_main: FxHashSet<u32>,
    main_signal: FxHashSet<u32>,
}

#[inline]
fn shown_bit(group: u32) -> u64 {
    1u64.checked_shl(group).unwrap_or(0)
}

/// What a worker's stream has shown about its cache groups.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupsShown {
    /// A removal never names its kind, so a kind-less event of a group here is the group's, never
    /// the main group's.
    non_main_groups: u64,
    /// Kept across clears, like the groups, so a snapshot replay reads as the stream did.
    main_shown: bool,
    main_signal_groups: u64,
    main_signal_first: u32,
    overflow: Option<Box<OverflowGroups>>,
}

impl GroupsShown {
    /// Later events for a group may omit its kind; an unlearned group without a kind is the main
    /// group, since an engine with one group names nothing.
    #[inline]
    pub fn admit(
        &mut self,
        kind: Option<&str>,
        group_idx: Option<u32>,
        tokenful: bool,
        locality: Option<i32>,
        ownership: Option<&str>,
    ) -> Admission {
        if foreign_owner(ownership) {
            return Admission::ForeignOwner;
        }
        if remote(locality) {
            return Admission::Remote;
        }
        match (kind, group_idx) {
            (Some(kind), group) if MAIN_ATTENTION_KINDS.contains(&kind) => {
                self.main_shown = true;
                if let Some(group) = group {
                    self.unshow_group(group);
                }
                Admission::Main
            }
            (Some(_), Some(group)) if tokenful && !self.main_shown => {
                self.main_signal(group);
                Admission::MainSignal
            }
            (Some(_), Some(group)) => {
                self.show_group(group);
                Admission::Group(group)
            }
            (Some(_), None) => Admission::GroupNameless,
            (None, Some(group)) => match (self.is_main_signal(group), self.knows_group(group)) {
                (true, true) => Admission::MainAndGroup(group),
                (false, true) => Admission::Group(group),
                _ => Admission::Main,
            },
            (None, None) => Admission::Main,
        }
    }

    fn knows_group(&self, group: u32) -> bool {
        let bit = shown_bit(group);
        if bit != 0 {
            self.non_main_groups & bit != 0
        } else {
            self.overflow
                .as_deref()
                .is_some_and(|ov| ov.non_main.contains(&group))
        }
    }

    fn show_group(&mut self, group: u32) {
        let bit = shown_bit(group);
        if bit != 0 {
            self.non_main_groups |= bit;
        } else {
            self.overflow
                .get_or_insert_with(Default::default)
                .non_main
                .insert(group);
        }
    }

    fn unshow_group(&mut self, group: u32) {
        let bit = shown_bit(group);
        if bit != 0 {
            self.non_main_groups &= !bit;
        } else if let Some(ov) = self.overflow.as_deref_mut() {
            ov.non_main.remove(&group);
            if ov.non_main.is_empty() && ov.main_signal.is_empty() {
                self.overflow = None;
            }
        }
    }

    fn is_main_signal(&self, group: u32) -> bool {
        let bit = shown_bit(group);
        if bit != 0 {
            self.main_signal_groups & bit != 0
        } else {
            self.overflow
                .as_deref()
                .is_some_and(|ov| ov.main_signal.contains(&group))
        }
    }

    fn has_main_signal(&self) -> bool {
        self.main_signal_groups != 0
            || self
                .overflow
                .as_deref()
                .is_some_and(|ov| !ov.main_signal.is_empty())
    }

    fn main_signal(&mut self, group: u32) {
        if !self.has_main_signal() {
            self.main_signal_first = group;
        }
        let bit = shown_bit(group);
        if bit != 0 {
            self.main_signal_groups |= bit;
        } else {
            self.overflow
                .get_or_insert_with(Default::default)
                .main_signal
                .insert(group);
        }
    }

    /// Whether a store belongs to a cache group other than main attention
    /// and should be applied last.
    #[inline]
    pub fn is_group_store(&self, stored: &KvBlocksStored) -> bool {
        match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
            (Some(kind), Some(_)) => {
                !MAIN_ATTENTION_KINDS.contains(&kind) && (self.main_shown || !tokenful(stored))
            }
            (None, Some(group)) => self.knows_group(group) && !self.is_main_signal(group),
            _ => false,
        }
    }

    /// First signal group and count when this first main group restarts a window-only worker.
    fn main_group_shown(&mut self) -> Option<(u32, usize)> {
        if self.main_shown {
            return None;
        }
        self.main_shown = true;
        let overflow_count = self
            .overflow
            .as_deref()
            .map_or(0, |ov| ov.main_signal.len());
        let count = self.main_signal_groups.count_ones() as usize + overflow_count;
        if count == 0 {
            return None;
        }
        self.non_main_groups |= std::mem::take(&mut self.main_signal_groups);
        if let Some(ov) = self.overflow.as_deref_mut() {
            ov.non_main.extend(ov.main_signal.drain());
        }
        Some((std::mem::take(&mut self.main_signal_first), count))
    }

    /// On restart, returns the first group and group count of the old main signal; the flag says
    /// whether the worker needs a group view.
    #[inline]
    pub fn show_batch(&mut self, events: &[KvCacheEvent]) -> (Option<(u32, usize)>, bool) {
        // The main group first, so a window group's store ahead of it in the batch reads as a
        // group's, not as the worker's main signal.
        let mut restarted = None;
        let mut hybrid = false;
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if foreign(stored) {
                    continue;
                }
                let main = match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
                    (Some(kind), _) => MAIN_ATTENTION_KINDS.contains(&kind),
                    (None, None) => true,
                    (None, Some(_)) => false,
                };
                if main && !self.main_shown {
                    if let Some(signal) = self.main_group_shown() {
                        restarted = Some(signal);
                        hybrid = true;
                    }
                }
            }
        }
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if foreign(stored) {
                    continue;
                }
                if let (Some(kind), Some(group)) =
                    (stored.kv_cache_spec_kind.as_deref(), stored.group_idx)
                {
                    if MAIN_ATTENTION_KINDS.contains(&kind) {
                        continue;
                    }
                    if self.main_shown || !tokenful(stored) {
                        self.show_group(group);
                        hybrid = true;
                    } else {
                        self.main_signal(group);
                    }
                }
            }
        }
        (restarted, hybrid)
    }
}

/// The engines do not deduplicate physical blocks, so main copies (`copies`) and non-main group
/// copies (`group_copies`) are counted per tier; an indexed main block without a `copies` entry is
/// a single device copy.
#[derive(Default)]
pub struct WorkerIndexState<H: HeldBlocks> {
    pub blocks: H,
    copies: HashMap<SequenceHash, Copies>,
    /// Per-`(hash, group)` non-main group copies (`<= COPIES_CAP` per tier) and placement status.
    group_copies: FxHashMap<(SequenceHash, u32), GroupCopies>,
    /// Bitmask of groups (`0..16`) with a learned rule in `WorkerGroups`; stays across `view.clear()`.
    active_groups: u16,
    /// Bitmask of promoted groups whose existing `placed` blocks must reactivate `view` on re-demotion.
    promoted_groups: u16,
    pub groups: Option<Arc<WorkerGroups>>,
    shown: GroupsShown,
    /// 0 until a store names a width.
    block_of_record: i32,
    /// A narrower width after a clear is logged, since the model-level size that chunks requests
    /// keeps the old width.
    record_before_clear: i32,
    pub counters: WorkerIndexCounters,
    scratch_stored: Vec<StoredBlock>,
    scratch_indexed: Vec<bool>,
    scratch_removed: Vec<SequenceHash>,
}

const SCRATCH_CAP: usize = 1024;

impl<H: HeldBlocks> WorkerIndexState<H> {
    /// Resets the worker's copies, group view and block of record after the index dropped all its
    /// blocks, at a clear of its stream or on its own.
    pub fn index_emptied(&mut self) {
        if let Some(view) = &self.groups {
            view.clear();
        }
        self.copies.clear();
        self.group_copies.clear();
        self.promoted_groups = 0;
        self.record_before_clear = self.block_of_record;
        self.block_of_record = 0;
    }

    /// Runs [`Self::index_emptied`] and takes the worker's group view anew from `indexer`, which
    /// may hold a new one since it emptied the worker's blocks.
    pub fn index_emptied_in<I: BlockIndex<Held = H>>(&mut self, indexer: &I, worker_id: u32) {
        self.index_emptied();
        if let Some(old) = &mut self.groups {
            let next = indexer.groups(worker_id);
            if !Arc::ptr_eq(old, &next) {
                self.active_groups = 0;
            }
            *old = next;
        }
    }

    /// At the call's end the lender gets what stands in `blocks`, which may be a new, empty map an
    /// index's clear left; returns `apply`'s answer and the block count then.
    pub fn holding<R>(&mut self, lent: &mut H, apply: impl FnOnce(&mut Self) -> R) -> (R, usize) {
        struct Held<'a, H: HeldBlocks> {
            state: &'a mut WorkerIndexState<H>,
            lent: &'a mut H,
        }

        impl<H: HeldBlocks> Drop for Held<'_, H> {
            fn drop(&mut self) {
                std::mem::swap(&mut self.state.blocks, self.lent);
            }
        }

        std::mem::swap(&mut self.blocks, lent);
        let held = Held { state: self, lent };
        let answer = apply(held.state);
        let blocks = held.state.blocks.len();
        (answer, blocks)
    }

    /// The worker's block of record: tokens per block of the widest block its stores carried since
    /// its last clear, and none until a store names a width.
    pub fn block_of_record(&self) -> Option<u32> {
        u32::try_from(self.block_of_record)
            .ok()
            .filter(|&width| width > 0)
    }

    fn admit(
        &mut self,
        kind: Option<&str>,
        group_idx: Option<u32>,
        tokenful: bool,
        locality: Option<i32>,
        ownership: Option<&str>,
    ) -> Placement {
        match self
            .shown
            .admit(kind, group_idx, tokenful, locality, ownership)
        {
            Admission::Main => Placement::Main,
            Admission::MainSignal => {
                self.counters.window_only_stores += 1;
                Placement::Main
            }
            Admission::Group(group) => Placement::Group(group_mask(group)),
            Admission::MainAndGroup(group) => Placement::MainAndGroup(group_mask(group)),
            Admission::ForeignOwner => {
                self.counters.foreign_owner += 1;
                Placement::Skip
            }
            Admission::Remote => {
                self.counters.remote += 1;
                Placement::Skip
            }
            Admission::GroupNameless => {
                self.counters.group_nameless += 1;
                Placement::Skip
            }
        }
    }

    fn view<I: BlockIndex<Held = H>>(&mut self, indexer: &I, worker_id: u32) -> Arc<WorkerGroups> {
        Arc::clone(self.groups.get_or_insert_with(|| indexer.groups(worker_id)))
    }

    fn sub_block(&mut self, worker_id: u32, blocks: &[KvBlock]) -> bool {
        let Some(width) = blocks
            .first()
            .map(|block| block.block_size)
            .filter(|&width| width > 0)
        else {
            return false;
        };
        if self.record_before_clear > 0 {
            if width < self.record_before_clear {
                warn!(
                    worker_id,
                    before = self.record_before_clear,
                    after = width,
                    "the first KV event store after a clear names a narrower block than the \
                     worker's previous record: its stores are indexed, but requests are chunked \
                     at the model's learned block size until the model's last worker leaves"
                );
            }
            self.record_before_clear = 0;
        }
        if width > self.block_of_record {
            self.block_of_record = width;
        } else if width < self.block_of_record {
            self.counters.sub_block_stores += 1;
            self.counters.sub_block_blocks += blocks.len() as u64;
            return true;
        }
        false
    }

    fn retire_if_active(&mut self, group_idx: Option<u32>) {
        let Some(group) = group_idx.filter(|&group| !self.shown.is_main_signal(group)) else {
            return;
        };
        let mask = group_mask(group);
        if let (Some(view), true) = (&self.groups, self.active_groups & mask != 0) {
            self.active_groups &= !mask;
            view.learn(group, Some(GroupKind::Main), 0);
            self.promoted_groups |= mask;
        }
    }

    fn mark_group_placed(&mut self, blocks: &[(SequenceHash, ContentHash)]) {
        for &(hash, _) in blocks {
            for group in 0..u16::BITS {
                if let Some(entry) = self.group_copies.get_mut(&(hash, group)) {
                    if !std::mem::replace(&mut entry.placed, true) {
                        self.promoted_groups &= !group_mask(group);
                    }
                }
            }
        }
    }

    fn restart_groups(&mut self, view: &WorkerGroups) {
        let room = GROUP_PENDING_CAP.saturating_sub(view.pending_blocks());
        let over = self.group_copies.len() > room;
        let (mut seen, mut excess) = (FxHashSet::default(), FxHashSet::default());
        self.group_copies.retain(|&(hash, group), entry| {
            let placed = std::mem::replace(&mut entry.placed, false);
            let prune = over
                && placed
                && (excess.contains(&hash) || (seen.insert(hash) && seen.len() > room));
            if prune {
                excess.insert(hash);
                view.removed(group_mask(group), &[hash]);
            }
            !prune
        });
        view.restarted();
        if !excess.is_empty() {
            let waited = view.waiting(1, &excess.into_iter().collect::<Vec<_>>());
            debug_assert_eq!(waited, 0, "pruned hashes only raise the dropped count");
        }
        self.counters.group_dropped = view.dropped_blocks();
    }

    fn store_group(&mut self, view: &WorkerGroups, group: u32, tier: IndexedTier, raw: &[KvBlock]) {
        let (mask, mut dropped) = (group_mask(group), view.dropped_blocks());
        self.active_groups |= mask;
        for block in raw {
            let hash = SequenceHash::from(block.block_hash);
            let placed = if let Some(entry) = self.group_copies.get_mut(&(hash, group)) {
                let count = entry.copies.on(tier);
                let capped = *count >= COPIES_CAP;
                *count += u8::from(!capped);
                self.counters.capped_copies += u64::from(capped);
                if entry.placed && self.promoted_groups & mask != 0 {
                    view.stored(mask, &[hash]);
                    view.removed(mask, &[hash]);
                }
                entry.placed
            } else {
                let (placed, after) = (view.stored(mask, &[hash]).0 != 0, view.dropped_blocks());
                if placed || after == dropped {
                    let entry = self.group_copies.entry((hash, group)).or_default();
                    (*entry.copies.on(tier), entry.placed) = (1, placed);
                }
                dropped = after;
                placed
            };
            if placed {
                self.promoted_groups &= !mask;
            }
            self.counters.group_blocks += u64::from(placed);
            self.counters.group_unplaced += u64::from(!placed);
        }
    }

    fn migrate_signal_copies(&mut self, view: &WorkerGroups, group: u32, held: &[SequenceHash]) {
        let (mask, mut migrated) = (group_mask(group), std::mem::take(&mut self.copies));
        let single = Copies { device: 1, host: 0 };
        for &hash in held {
            migrated.entry(hash).or_insert(single);
        }
        for (hash, copies) in migrated {
            if let Some(entry) = self.group_copies.get_mut(&(hash, group)) {
                let dst = &mut entry.copies;
                dst.device = dst.device.saturating_add(copies.device).min(COPIES_CAP);
                dst.host = dst.host.saturating_add(copies.host).min(COPIES_CAP);
            } else if view.waiting(mask, &[hash]) != 0 {
                self.group_copies.entry((hash, group)).or_default().copies = copies;
            }
        }
    }

    fn remove_group(&mut self, group: u32, tier: IndexedTier, hashes: &[i64]) {
        let mut evicted = Vec::new();
        for hash in hashes.iter().copied().map(SequenceHash::from) {
            if let Entry::Occupied(mut entry) = self.group_copies.entry((hash, group)) {
                if let Some(emptied) = entry.get_mut().copies.take(tier) {
                    if emptied {
                        entry.remove();
                        evicted.push(hash);
                    }
                    continue;
                }
            }
            self.counters.unknown_copy += 1;
        }
        if let Some(view) = self.groups.as_ref().filter(|_| !evicted.is_empty()) {
            view.removed(group_mask(group), &evicted);
        }
    }

    fn has_group_copy(&self, hash: SequenceHash, group: u32, tier: IndexedTier) -> bool {
        self.group_copies
            .get(&(hash, group))
            .is_some_and(|entry| *Copies::on(&mut { entry.copies }, tier) > 0)
    }

    fn note_held_copies(&mut self, hashes: impl Iterator<Item = SequenceHash>, tier: IndexedTier) {
        if self.blocks.len() == 0 {
            return;
        }
        for seq_hash in hashes {
            if self.blocks.contains_key(seq_hash) {
                self.note_stored(std::iter::once(seq_hash), &[true], 0, tier);
            }
        }
    }

    fn note_stored(
        &mut self,
        hashes: impl Iterator<Item = SequenceHash>,
        was_indexed: &[bool],
        placed: usize,
        tier: IndexedTier,
    ) {
        if tier == IndexedTier::Device && self.copies.is_empty() && !was_indexed.contains(&true) {
            return;
        }
        for (idx, (seq_hash, &indexed)) in hashes.zip(was_indexed).enumerate() {
            if idx >= placed && !indexed {
                continue;
            }
            let entry = match self.copies.entry(seq_hash) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(vacant) => match tier {
                    IndexedTier::Device if !indexed => continue,
                    _ => vacant.insert(Copies {
                        device: u8::from(indexed),
                        host: 0,
                    }),
                },
            };
            let count = entry.on(tier);
            if *count > 0 {
                self.counters.duplicate_copies += 1;
            }
            if *count < COPIES_CAP {
                *count += 1;
            } else {
                self.counters.capped_copies += 1;
            }
        }
    }

    /// `true` when no counted copy remains and the block should leave the index.
    fn release(&mut self, seq_hash: SequenceHash, tier: IndexedTier) -> bool {
        match self.copies.entry(seq_hash) {
            Entry::Occupied(mut entry) => {
                let count = entry.get_mut().on(tier);
                if *count == 0 {
                    self.counters.unknown_copy += 1;
                    return false;
                }
                *count -= 1;
                if entry.get().none() {
                    entry.remove();
                    true
                } else {
                    false
                }
            }
            Entry::Vacant(_) => match tier {
                IndexedTier::Device => true,
                IndexedTier::Host => {
                    self.counters.unknown_copy += 1;
                    false
                }
            },
        }
    }
}

#[cfg(test)]
mod tests;
