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
                    apply_group_stored(stored, mask, worker_id, indexer, worker_blocks);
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
                Placement::MainAndGroup(_) => {
                    worker_blocks.counters.window_only_removals += 1;
                    apply_removed(removed, worker_id, indexer, worker_blocks);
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
    let mut deferred = Vec::new();
    for event in events {
        if let Some(kv_cache_event::Data::Stored(s)) = &event.data {
            if worker_blocks.shown.is_group_store(s) && !foreign(s) && stored_tier(s).is_some() {
                if let (Some(_), Some(g)) = (&s.kv_cache_spec_kind, s.group_idx) {
                    worker_blocks.shown.show_group(g);
                }
                deferred.push(event);
                continue;
            }
        }
        let mut seen = None;
        deferred.retain(|&e| {
            let flush = worker_blocks.flushes(event, e, &mut seen);
            if flush {
                apply_event(e, worker_id, indexer, worker_blocks);
            }
            !flush
        });
        apply_event(event, worker_id, indexer, worker_blocks);
    }
    for event in deferred {
        apply_event(event, worker_id, indexer, worker_blocks);
    }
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
    let g = stored.group_idx;
    let sig = g.filter(|&g| worker_blocks.shown.is_main_signal(g));
    worker_blocks.retire_if_active(g.filter(|_| sig.is_none()));

    let parent_seq_hash = stored.parent_block_hash.map(SequenceHash::from);
    if parent_seq_hash.is_some_and(|parent| !worker_blocks.blocks.contains_key(parent)) {
        worker_blocks.counters.parentless_stores += 1;
        worker_blocks.counters.parentless_blocks += stored.blocks.len() as u64;
        let hashes = stored
            .blocks
            .iter()
            .map(|b| SequenceHash::from(b.block_hash));
        worker_blocks.note_held_copies(hashes, sig, tier);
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
                sig,
                tier,
            );
            Some((parent_seq_hash, blocks.len()))
        }
        Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound) => {
            worker_blocks.counters.parentless_stores += 1;
            worker_blocks.counters.parentless_blocks += blocks.len() as u64;
            worker_blocks.note_held_copies(blocks.iter().map(|b| b.seq_hash), sig, tier);
            None
        }
        Err(ApplyError::ArenaCapReached { placed }) => {
            note_cap_refusal(worker_blocks, worker_id, blocks.len() - placed);
            if had_blocks && worker_blocks.blocks.len() == 0 {
                worker_blocks.drain_main_copies(None);
                if let Some(view) = worker_blocks.groups.clone() {
                    worker_blocks.restart_groups(&view);
                }
                None
            } else {
                worker_blocks.note_stored(
                    blocks.iter().map(|b| b.seq_hash),
                    &indexed,
                    placed,
                    sig,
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
    for group in (0..u16::BITS).filter(|group| mask & (1 << group) != 0) {
        view.learn(group, kind, width as u32);
    }
    match stored.group_idx.filter(|_| mask != 0) {
        Some(g) => worker_blocks.store_group(&view, g, tier, &stored.blocks),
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
    if let Some(g) = removed.group_idx.filter(|_| mask != 0) {
        let hashes = removed.block_hashes.iter().map(|&h| SequenceHash::from(h));
        worker_blocks.remove_group(g, tier, hashes);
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
    let (mut fallback, plain, g) = (
        None,
        !worker_blocks.shown.has_main_signal(),
        removed.group_idx,
    );
    if let Some(g) = g.filter(|&g| worker_blocks.shown.is_main_signal(g)) {
        let group_too = worker_blocks.shown.knows_group(g);
        let mut unmatched = Vec::new();
        for hash in hashes {
            match worker_blocks.take_main_copy(hash, g, tier) {
                Some(true) => seq_hashes.push(hash),
                Some(false) => {}
                None if group_too => unmatched.push(hash),
                None => worker_blocks.counters.unknown_copy += 1,
            }
        }
        fallback = (!unmatched.is_empty()).then_some((g, unmatched));
    } else if plain && tier == IndexedTier::Device && worker_blocks.copies.is_empty() {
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
    if let Some((g, unmatched)) = fallback {
        worker_blocks.counters.group_removals += 1;
        worker_blocks.remove_group(g, tier, unmatched.into_iter());
    }
}

fn main_group_shown<I: BlockIndex>(
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
    group: u32,
    group_count: usize,
) {
    let signal = worker_blocks.blocks.hashes();
    indexer.apply_cleared(worker_id, &mut worker_blocks.blocks);
    worker_blocks.counters.main_signal_dropped += signal.len() as u64;
    let view = worker_blocks.view(indexer, worker_id);
    worker_blocks.restart_groups(&view);
    match group_count {
        1 if group_mask(group) != 0 => {
            worker_blocks.drain_main_copies(Some((&view, group)));
        }
        _ => {
            let over = signal.len().max(worker_blocks.drain_main_copies(None));
            if over > 0 {
                worker_blocks.counters.group_view_late += 1;
                warn!(
                    worker_id,
                    main_signal_dropped = signal.len(),
                    groups = group_count,
                    "KV cache group view restarted over the blocks of more than one main-signal group, or of one the rule cannot read; its rule stays off until the worker's next clear"
                );
            }
            view.created_over(over);
        }
    }
    worker_blocks.counters.group_dropped = view.dropped_blocks();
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

    fn get(mut self, tier: IndexedTier) -> u8 {
        *self.on(tier)
    }

    fn take(&mut self, tier: IndexedTier) -> Option<bool> {
        let count = self.on(tier);
        *count = count.checked_sub(1)?;
        Some(self.none())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GroupCopies {
    main: Copies,
    group: Copies,
    placed: bool,
}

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

    fn find_main_signal(&self, mut f: impl FnMut(u32) -> bool) -> Option<u32> {
        let mut bits = self.main_signal_groups;
        while bits != 0 {
            let g = bits.trailing_zeros();
            bits &= bits - 1;
            if f(g) {
                return Some(g);
            }
        }
        let ov = self.overflow.as_deref()?;
        ov.main_signal.iter().copied().find(|&g| f(g))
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

/// The engines do not deduplicate physical blocks, so copies are counted per tier and a removal
/// evicts a block only when none remains; an indexed block without a `copies` entry is a single
/// device copy.
#[derive(Default)]
pub struct WorkerIndexState<H: HeldBlocks> {
    pub blocks: H,
    copies: HashMap<SequenceHash, Copies>,
    group_copies: FxHashMap<(SequenceHash, u32), GroupCopies>,
    active_groups: u16,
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
        if let Some(g) = group_idx.filter(|&g| self.active_groups & group_mask(g) != 0) {
            let mask = group_mask(g);
            self.active_groups &= !mask;
            if let Some(view) = &self.groups {
                view.learn(g, Some(GroupKind::Main), 0);
                self.promoted_groups |= mask;
            }
        }
    }

    fn mark_group_placed(&mut self, blocks: &[(SequenceHash, ContentHash)]) {
        for &(h, _) in blocks {
            for g in 0..u16::BITS {
                if let Some(e) = self.group_copies.get_mut(&(h, g)) {
                    if !e.group.none() && !e.placed {
                        e.placed = true;
                        self.promoted_groups &= !group_mask(g);
                    }
                }
            }
        }
    }

    fn restart_groups(&mut self, view: &WorkerGroups) {
        let room = GROUP_PENDING_CAP.saturating_sub(view.pending_blocks());
        let over = self.group_copies.len() > room;
        let (mut seen, mut excess) = (FxHashSet::default(), FxHashSet::default());
        self.group_copies.retain(|&(h, g), e| {
            let placed = std::mem::replace(&mut e.placed, false);
            if !over || !placed || !(excess.contains(&h) || (seen.insert(h) && seen.len() > room)) {
                return true;
            }
            excess.insert(h);
            e.group = Copies::default();
            view.removed(group_mask(g), &[h]);
            !e.main.none()
        });
        view.restarted();
        if !excess.is_empty() {
            let waited = view.waiting(1, &excess.into_iter().collect::<Vec<_>>());
            debug_assert_eq!(waited, 0, "pruned hashes only raise the dropped count");
        }
        self.counters.group_dropped = view.dropped_blocks();
    }

    fn store_group(&mut self, view: &WorkerGroups, g: u32, t: IndexedTier, blocks: &[KvBlock]) {
        let (mask, mut dropped) = (group_mask(g), view.dropped_blocks());
        self.active_groups |= mask;
        for b in blocks {
            let h = SequenceHash::from(b.block_hash);
            if let Some(e) = self.group_copies.get_mut(&(h, g)) {
                let cap = e.main.get(t) + e.group.get(t) >= COPIES_CAP;
                self.counters.capped_copies += u64::from(cap);
                if !e.group.none() {
                    *e.group.on(t) += u8::from(!cap);
                    if e.placed && self.promoted_groups & mask != 0 {
                        self.promoted_groups &= !mask;
                        view.stored(mask, &[h]);
                        view.removed(mask, &[h]);
                    }
                    self.counters.group_blocks += u64::from(e.placed);
                    self.counters.group_unplaced += u64::from(!e.placed);
                    continue;
                }
                if cap {
                    continue;
                }
            }
            let ok = view.stored(mask, &[h]).0 != 0;
            self.counters.group_blocks += u64::from(ok);
            self.counters.group_unplaced += u64::from(!ok);
            if ok {
                self.promoted_groups &= !mask;
            } else if view.dropped_blocks() != dropped {
                dropped = view.dropped_blocks();
                continue;
            }
            let e = self.group_copies.entry((h, g)).or_default();
            (*e.group.on(t), e.placed) = (1, ok);
        }
    }

    fn drain_main_copies(&mut self, into: Option<(&WorkerGroups, u32)>) -> usize {
        let (mut dropped, mut migrated) = (self.copies.len(), Vec::new());
        self.copies.clear();
        self.group_copies.retain(|&(h, g), e| {
            let main = std::mem::take(&mut e.main);
            dropped += usize::from(!main.none());
            if !main.none() && into.is_some_and(|(_, t)| g == t) {
                migrated.push((h, main));
            }
            !e.group.none()
        });
        if let Some((view, group)) = into {
            for (h, main) in migrated {
                if let Some(e) = self.group_copies.get_mut(&(h, group)) {
                    e.group.device = e.group.device.saturating_add(main.device).min(COPIES_CAP);
                    e.group.host = e.group.host.saturating_add(main.host).min(COPIES_CAP);
                } else if view.waiting(group_mask(group), &[h]) != 0 {
                    self.group_copies.entry((h, group)).or_default().group = main;
                }
            }
        }
        dropped
    }

    fn pop_copy(&mut self, key: (SequenceHash, u32), t: IndexedTier, main: bool) -> Option<bool> {
        let Entry::Occupied(mut e) = self.group_copies.entry(key) else {
            return None;
        };
        let v = e.get_mut();
        let emptied = (if main { &mut v.main } else { &mut v.group }).take(t)?;
        v.placed &= main || !emptied;
        if v.main.none() && v.group.none() {
            e.remove();
        }
        Some(emptied)
    }

    fn remove_group(&mut self, g: u32, t: IndexedTier, hs: impl Iterator<Item = SequenceHash>) {
        if group_mask(g) == 0 {
            return;
        }
        let mut evicted = Vec::new();
        for h in hs {
            match self.pop_copy((h, g), t, false) {
                Some(true) => evicted.push(h),
                Some(false) => {}
                None => self.counters.unknown_copy += 1,
            }
        }
        if let Some(v) = self.groups.as_ref().filter(|_| !evicted.is_empty()) {
            v.removed(group_mask(g), &evicted);
        }
    }

    fn flushes(&self, a: &KvCacheEvent, b: &KvCacheEvent, s: &mut Option<FxHashSet<i64>>) -> bool {
        use kv_cache_event::Data;
        let (r, ds) = match (&a.data, &b.data) {
            (Some(Data::Cleared(c)), _) => return !foreign_owner(c.ownership.as_deref()),
            (Some(Data::Stored(s)), Some(Data::Stored(ds))) => {
                let k = s.kv_cache_spec_kind.as_deref();
                let main = k.is_some_and(|k| MAIN_ATTENTION_KINDS.contains(&k));
                return main
                    && ds.kv_cache_spec_kind.is_some()
                    && !foreign(s)
                    && ds.group_idx == s.group_idx;
            }
            (Some(Data::Removed(r)), Some(Data::Stored(ds))) => (r, ds),
            _ => return false,
        };
        let (Some(rt), Some(g)) = (indexed_tier(r.tier, r.cache_level), r.group_idx) else {
            return false;
        };
        if ds.group_idx != Some(g) || foreign_owner(r.ownership.as_deref()) || remote(r.locality) {
            return false;
        }
        let (gc, same) = (&self.group_copies, stored_tier(ds) == Some(rt));
        let set = s.get_or_insert_with(|| r.block_hashes.iter().copied().collect());
        let live = |h| gc.get(&(h, g)).is_some_and(|e| e.group.get(rt) > 0);
        let hit = |b: &KvBlock| set.contains(&b.block_hash) && (same || live(b.block_hash.into()));
        ds.blocks.iter().any(hit)
    }

    fn signal_holder(&self, h: SequenceHash, tier: Option<IndexedTier>) -> Option<u32> {
        self.shown.find_main_signal(|g| {
            let ok = |e: &GroupCopies| tier.map_or_else(|| !e.main.none(), |t| e.main.get(t) > 0);
            self.group_copies.get(&(h, g)).is_some_and(ok)
        })
    }

    /// Consumes one main-index copy of `(hash, tier)` owned by signal `group`: `None` when none is
    /// held, `Some(evict)` when consumed.
    fn take_main_copy(&mut self, h: SequenceHash, g: u32, t: IndexedTier) -> Option<bool> {
        let emptied = self.pop_copy((h, g), t, true)?;
        Some(emptied && !self.copies.contains_key(&h) && self.signal_holder(h, None).is_none())
    }

    fn take_any_signal_main(&mut self, hash: SequenceHash, tier: IndexedTier) -> bool {
        let Some(g) = self.signal_holder(hash, Some(tier)) else {
            self.counters.unknown_copy += 1;
            return false;
        };
        self.take_main_copy(hash, g, tier).unwrap_or(false)
    }

    fn note_held_copies(
        &mut self,
        hashes: impl Iterator<Item = SequenceHash>,
        signal: Option<u32>,
        tier: IndexedTier,
    ) {
        if self.blocks.len() == 0 {
            return;
        }
        for seq_hash in hashes {
            if self.blocks.contains_key(seq_hash) {
                self.note_stored(std::iter::once(seq_hash), &[true], 0, signal, tier);
            }
        }
    }

    fn note_stored(
        &mut self,
        hashes: impl Iterator<Item = SequenceHash>,
        was_indexed: &[bool],
        placed: usize,
        signal: Option<u32>,
        tier: IndexedTier,
    ) {
        let dev_only = tier == IndexedTier::Device && self.copies.is_empty();
        if dev_only && !self.shown.has_main_signal() && !was_indexed.contains(&true) {
            return;
        }
        for (idx, (seq_hash, &indexed)) in hashes.zip(was_indexed).enumerate() {
            if idx >= placed && !indexed {
                continue;
            }
            let sig = self.signal_holder(seq_hash, None).is_some();
            if let Some(group) = signal {
                if indexed && !sig && !self.copies.contains_key(&seq_hash) {
                    self.copies.insert(seq_hash, Copies { device: 1, host: 0 });
                }
                let e = self.group_copies.entry((seq_hash, group)).or_default();
                let main = e.main.get(tier);
                let capped = main + e.group.get(tier) >= COPIES_CAP;
                self.counters.duplicate_copies += u64::from(main > 0);
                self.counters.capped_copies += u64::from(capped);
                if !capped {
                    *e.main.on(tier) += 1;
                } else if main == 0 {
                    (*e.group.on(tier), *e.main.on(tier)) = (e.group.get(tier) - 1, 1);
                }
                continue;
            }
            let entry = match self.copies.entry(seq_hash) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(vacant) => match tier {
                    IndexedTier::Device if !indexed && !sig => continue,
                    _ => vacant.insert(Copies {
                        device: u8::from(indexed && !sig),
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
        let sig = self.signal_holder(seq_hash, None).is_some();
        match self.copies.entry(seq_hash) {
            Entry::Occupied(mut entry) => {
                let count = entry.get_mut().on(tier);
                if *count == 0 {
                    return self.take_any_signal_main(seq_hash, tier);
                }
                *count -= 1;
                if entry.get().none() {
                    entry.remove();
                    !sig
                } else {
                    false
                }
            }
            Entry::Vacant(_) if sig => self.take_any_signal_main(seq_hash, tier),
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
