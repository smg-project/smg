use std::{
    collections::{hash_map::Entry, HashMap},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use kv_index::{
    salt::{content_hash_with_seed, namespace_seed},
    ApplyError, ContentHash, GroupKind, SequenceHash, StoredBlock, WorkerGroups,
};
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
            if worker_blocks.reject_malformed(worker_id, stored) {
                return;
            }
            worker_blocks.shown.show_hash_only_group(stored);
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

fn is_accepted_clear(event: &KvCacheEvent) -> bool {
    matches!(
        &event.data,
        Some(kv_cache_event::Data::Cleared(cleared)) if !foreign_owner(cleared.ownership.as_deref())
    )
}

/// Stores of cache groups other than main attention come last: the engines publish them ahead of
/// the main group's store of the same blocks.
pub fn apply_events<I: BlockIndex>(
    events: &[KvCacheEvent],
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    worker_blocks.apply_segments(
        events,
        |wb, segment| apply_segment(segment, worker_id, indexer, wb),
        |wb, clear| apply_event(clear, worker_id, indexer, wb),
    );
}

fn apply_segment<I: BlockIndex>(
    events: &[KvCacheEvent],
    worker_id: u32,
    indexer: &I,
    worker_blocks: &mut WorkerIndexState<I::Held>,
) {
    let (restarted, hybrid) = worker_blocks
        .shown
        .show_segment(events, worker_blocks.block_of_record);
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
        if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
            if worker_blocks.shown.is_group_store(stored) {
                deferred.push((event, None));
                continue;
            }
        } else if !deferred.is_empty() {
            if let Some(kv_cache_event::Data::Removed(removed)) = &event.data {
                if let Some((group, sig)) = worker_blocks.shown.deferred_removal(removed) {
                    if sig {
                        worker_blocks.counters.window_only_removals += 1;
                        apply_removed(removed, worker_id, indexer, worker_blocks);
                    }
                    deferred.push((event, sig.then(|| group_mask(group))));
                    continue;
                }
            }
        }
        apply_event(event, worker_id, indexer, worker_blocks);
    }
    for (event, mask) in deferred {
        if let (Some(mask), Some(kv_cache_event::Data::Removed(removed))) = (mask, &event.data) {
            apply_group_removed(removed, mask, worker_blocks);
        } else {
            apply_event(event, worker_id, indexer, worker_blocks);
        }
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
            Some(kv_cache_event::Data::Stored(stored)) => stored_blocks += stored_len(stored),
            Some(kv_cache_event::Data::Removed(removed)) => {
                removed_blocks += removed.block_hashes.len();
            }
            _ => {}
        }
    }
    apply_events(&batch.events, worker_id, indexer, worker_blocks);
    let took = started.elapsed();
    record_not_indexed(worker_url, &worker_blocks.counters, &counters_before);
    let lag = if batch.snapshot.is_some() {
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
    if worker_blocks.reject_malformed(worker_id, stored) {
        return;
    }
    let Some(tier) = stored_tier(stored) else {
        worker_blocks.counters.untracked_tier += 1;
        return;
    };
    if stored.blocks.is_empty() && stored.block_hashes.is_empty() {
        return;
    }
    if !tokenful(stored) {
        worker_blocks.counters.tokenless_stores += 1;
        return;
    }
    if worker_blocks.sub_block(worker_id, stored) {
        return;
    }
    if let (None, Some(group)) = (&stored.kv_cache_spec_kind, stored.group_idx) {
        worker_blocks.shown.show_main_group(group, false);
    }

    let mut blocks = std::mem::take(&mut worker_blocks.scratch_stored);
    blocks.clear();
    if stored.content_hashes.is_empty() {
        let seed = namespace_seed(stored.lora_name.as_deref(), stored.cache_salt.as_deref());
        blocks.extend(stored.blocks.iter().map(|b| convert_kv_block(b, seed)));
    } else {
        let flat = stored.block_hashes.iter().zip(&stored.content_hashes);
        blocks.extend(flat.map(|(&h, &c)| StoredBlock {
            seq_hash: h.into(),
            content_hash: ContentHash(c),
        }));
    }
    worker_blocks.note_stored(&blocks, tier);

    let parent_seq_hash = stored.parent_block_hash.map(SequenceHash::from);

    let placed_after = match indexer.apply_stored(
        worker_id,
        &blocks,
        parent_seq_hash,
        &mut worker_blocks.blocks,
    ) {
        Ok(()) => Some((parent_seq_hash, blocks.len())),
        Err(ApplyError::WorkerNotTracked | ApplyError::ParentBlockNotFound) => {
            // Cold start or parent evicted — retry without parent to start a new chain.
            worker_blocks.counters.parentless_stores += 1;
            worker_blocks.counters.parentless_blocks += blocks.len() as u64;
            match indexer.apply_stored(worker_id, &blocks, None, &mut worker_blocks.blocks) {
                Ok(()) => Some((None, blocks.len())),
                Err(ApplyError::ArenaCapReached { placed }) => {
                    note_cap_refusal(worker_blocks, worker_id, blocks.len() - placed);
                    worker_blocks.note_declined(&blocks, placed, tier);
                    Some((None, placed))
                }
                Err(e) => {
                    warn!(
                        worker_id = worker_id,
                        error = %e,
                        "Failed to apply stored event after fallback"
                    );
                    None
                }
            }
        }
        Err(ApplyError::ArenaCapReached { placed }) => {
            note_cap_refusal(worker_blocks, worker_id, blocks.len() - placed);
            worker_blocks.note_declined(&blocks, placed, tier);
            Some((parent_seq_hash, placed))
        }
    };
    if let (Some((parent, placed)), Some(view)) = (placed_after, &worker_blocks.groups) {
        let named: Vec<(SequenceHash, ContentHash)> = blocks
            .iter()
            .take(placed)
            .map(|block| (block.seq_hash, block.content_hash))
            .collect();
        worker_blocks.counters.group_blocks += view.main_stored(parent, &named) as u64;
        worker_blocks.counters.group_unnamed = view.unnamed_blocks();
    }
    if blocks.capacity() > SCRATCH_CAP {
        blocks.clear();
        blocks.shrink_to(SCRATCH_CAP);
    }
    worker_blocks.scratch_stored = blocks;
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
    if worker_blocks.reject_malformed(worker_id, stored) {
        return;
    }
    if stored_tier(stored).is_none() {
        worker_blocks.counters.untracked_tier += 1;
        return;
    }
    let width = store_width(stored).map_or(0, |w| i32::try_from(w).unwrap_or(0));
    if width > 0 && worker_blocks.block_of_record > 0 && width < worker_blocks.block_of_record {
        worker_blocks.counters.sub_block_stores += 1;
        worker_blocks.counters.sub_block_blocks += stored_len(stored) as u64;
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
    let hashes: Vec<SequenceHash> = if stored.blocks.is_empty() {
        stored.block_hashes.iter().map(|&h| h.into()).collect()
    } else {
        stored.blocks.iter().map(|b| b.block_hash.into()).collect()
    };
    let (placed, unplaced) = view.stored(mask, &hashes);
    worker_blocks.counters.group_stores += 1;
    worker_blocks.counters.group_blocks += placed as u64;
    worker_blocks.counters.group_unplaced += unplaced as u64;
    worker_blocks.counters.group_dropped = view.dropped_blocks();
}

fn apply_group_removed<H: HeldBlocks>(
    removed: &KvBlocksRemoved,
    mask: u16,
    worker_blocks: &mut WorkerIndexState<H>,
) {
    if indexed_tier(removed.tier, removed.cache_level).is_none() {
        worker_blocks.counters.untracked_tier += 1;
        return;
    }
    worker_blocks.counters.group_removals += 1;
    if let Some(view) = &worker_blocks.groups {
        let hashes: Vec<SequenceHash> = removed
            .block_hashes
            .iter()
            .map(|&hash| SequenceHash::from(hash))
            .collect();
        view.removed(mask, &hashes);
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
    let signal = worker_blocks.blocks.hashes();
    indexer.apply_cleared(worker_id, &mut worker_blocks.blocks);
    worker_blocks.copies.clear();
    worker_blocks.counters.main_signal_dropped += signal.len() as u64;
    let view = worker_blocks.view(indexer, worker_id);
    view.restarted();
    match group_count {
        1 if group_mask(group) != 0 => {
            view.waiting(group_mask(group), &signal);
            worker_blocks.counters.group_dropped = view.dropped_blocks();
        }
        _ => {
            if !signal.is_empty() {
                worker_blocks.counters.group_view_late += 1;
                warn!(
                    worker_id,
                    main_signal_dropped = signal.len(),
                    groups = group_count,
                    "KV cache group view restarted over the blocks of more than one main-signal group, or of one the rule cannot read; its rule stays off until the worker's next clear"
                );
            }
            view.created_over(signal.len());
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MalformedStore {
    MixedEncoding,
    HashLengthMismatch,
}

fn malformed_store(s: &KvBlocksStored) -> Option<MalformedStore> {
    if !s.blocks.is_empty()
        && (!s.block_hashes.is_empty() || !s.content_hashes.is_empty() || s.block_size != 0)
    {
        return Some(MalformedStore::MixedEncoding);
    }
    if !s.content_hashes.is_empty() && s.content_hashes.len() != s.block_hashes.len() {
        return Some(MalformedStore::HashLengthMismatch);
    }
    None
}

/// The tier a store's blocks are on, when the index tracks it: the store's `tier`, else its first
/// block's `cache_level`.
#[inline]
pub fn stored_tier(stored: &KvBlocksStored) -> Option<IndexedTier> {
    if malformed_store(stored).is_some() {
        return None;
    }
    let first_level = stored.blocks.first().and_then(|block| block.cache_level);
    indexed_tier(stored.tier, first_level)
}

fn stored_len(stored: &KvBlocksStored) -> usize {
    if malformed_store(stored).is_some() {
        return 0;
    }
    stored.blocks.len().max(stored.block_hashes.len())
}

/// A width of zero or less is unknown, and names none.
#[inline]
pub fn store_width(stored: &KvBlocksStored) -> Option<u32> {
    if malformed_store(stored).is_some() {
        return None;
    }
    if stored.blocks.is_empty() {
        let size = stored.block_size;
        return (!stored.block_hashes.is_empty() && i32::try_from(size).is_ok_and(|w| w > 0))
            .then_some(size);
    }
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

/// Whether every block carries its tokens, or in the flat encoding its content hash: a main-lane
/// store does, a group lane's store (block hashes only) does not.
#[inline]
pub fn tokenful(stored: &KvBlocksStored) -> bool {
    if malformed_store(stored).is_some() {
        return false;
    }
    if !stored.content_hashes.is_empty() {
        return true;
    }
    !stored.blocks.is_empty()
        && stored
            .blocks
            .iter()
            .all(|block| !block.token_ids.is_empty())
}

fn hash_only_store(s: &KvBlocksStored) -> bool {
    let no_tok = s.blocks.iter().all(|b| b.token_ids.is_empty());
    stored_len(s) > 0 && s.content_hashes.is_empty() && no_tok
}

fn accepts_width(stored: &KvBlocksStored, record: &mut i32) -> bool {
    if stored_tier(stored).is_none() || !tokenful(stored) {
        return false;
    }
    if let Some(width) = store_width(stored).and_then(|w| i32::try_from(w).ok()) {
        if width > *record {
            *record = width;
        } else if width < *record {
            return false;
        }
    }
    true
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
    mixed_encoding_stores: u64,
    mismatched_hash_stores: u64,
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
}

/// What a worker's stream has shown about its cache groups.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupsShown {
    /// A removal never names its kind, so a kind-less event of a group here is the group's, never
    /// the main group's.
    non_main_groups: Vec<u32>,
    /// Kept across clears, like the groups, so a snapshot replay reads as the stream did.
    main_shown: bool,
    main_groups: Vec<(u32, bool)>,
    main_signal_groups: Vec<u32>,
    rejected: Vec<u32>,
}

impl GroupsShown {
    /// Later events for a group may omit its kind; an unlearned group without a kind defaults to
    /// main here, while `show_batch` and `apply_event` first file kind-less hash-only stores under
    /// `non_main_groups`.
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
            (Some(kind), group) if MAIN_ATTENTION_KINDS.contains(&kind) && tokenful => {
                if !self.main_shown {
                    self.main_shown = true;
                    self.clear_inferred();
                }
                if let Some(group) = group {
                    self.show_main_group(group, true);
                }
                Admission::Main
            }
            (Some(kind), _) if MAIN_ATTENTION_KINDS.contains(&kind) => Admission::Main,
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
                (true, false) if tokenful => Admission::MainSignal,
                (false, true) if tokenful && !self.main_shown && self.rejected.contains(&group) => {
                    Admission::MainSignal
                }
                (false, true) => Admission::Group(group),
                _ => Admission::Main,
            },
            (None, None) => Admission::Main,
        }
    }

    fn knows_group(&self, group: u32) -> bool {
        self.non_main_groups.contains(&group) || self.rejected.contains(&group)
    }

    fn is_main(&self, group: u32) -> bool {
        self.main_groups.iter().any(|&(g, _)| g == group) || self.is_main_signal(group)
    }

    fn clear_inferred(&mut self) {
        self.main_groups.retain(|&(_, confirmed)| confirmed);
    }

    fn forget(&mut self, group: u32) {
        self.rejected.retain(|&g| g != group);
        self.main_groups.retain(|&(g, _)| g != group);
    }

    fn show_main_group(&mut self, group: u32, confirmed: bool) {
        if confirmed {
            self.forget(group);
            self.non_main_groups.retain(|&g| g != group);
            self.main_signal_groups.retain(|&g| g != group);
        } else if !self.main_shown && self.rejected.contains(&group) {
            self.main_signal(group);
            return;
        } else if self.is_main(group) {
            return;
        }
        self.main_groups.push((group, confirmed));
    }

    fn show_group(&mut self, group: u32) {
        self.forget(group);
        if !self.non_main_groups.contains(&group) {
            self.non_main_groups.push(group);
        }
    }

    /// A kind-less grouped store with neither tokens nor content hashes belongs to a group lane;
    /// the first eligible shape an unknown kind-less group shows sets its lane until a store names
    /// its kind or an inferred main group expires on clear.
    fn show_hash_only_group(&mut self, s: &KvBlocksStored) {
        if let Some(group) = s.group_idx {
            let kindless = s.kv_cache_spec_kind.is_none() && !foreign(s);
            if kindless && hash_only_store(s) && !self.is_main(group) {
                self.show_group(group);
            }
        }
    }

    fn note_rejected_group(&mut self, s: &KvBlocksStored) {
        let kind = s.kv_cache_spec_kind.as_deref();
        if foreign(s) || !kind.is_some_and(|k| !MAIN_ATTENTION_KINDS.contains(&k)) {
            return;
        }
        if let Some(g) = s
            .group_idx
            .filter(|&g| !self.is_main(g) && !self.knows_group(g))
        {
            self.rejected.push(g);
        }
    }

    fn deferred_removal(&self, removed: &KvBlocksRemoved) -> Option<(u32, bool)> {
        let group = removed.group_idx.filter(|&g| self.knows_group(g))?;
        (!foreign_owner(removed.ownership.as_deref()) && !remote(removed.locality))
            .then_some((group, self.is_main_signal(group)))
    }

    fn is_main_signal(&self, group: u32) -> bool {
        self.main_signal_groups.contains(&group)
    }

    fn main_signal(&mut self, group: u32) {
        self.forget(group);
        if !self.main_signal_groups.contains(&group) {
            self.main_signal_groups.push(group);
        }
    }

    /// Whether a store belongs to a cache group other than main attention
    /// and should be applied last.
    #[inline]
    pub fn is_group_store(&self, stored: &KvBlocksStored) -> bool {
        if malformed_store(stored).is_some() {
            return false;
        }
        match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
            (Some(kind), Some(_)) => {
                !MAIN_ATTENTION_KINDS.contains(&kind) && (self.main_shown || !tokenful(stored))
            }
            (None, Some(group)) if !self.is_main_signal(group) => {
                self.non_main_groups.contains(&group)
                    || (self.rejected.contains(&group) && (self.main_shown || !tokenful(stored)))
                    || (hash_only_store(stored) && !self.is_main(group))
            }
            _ => false,
        }
    }

    /// `true` when this first main group restarts a worker whose main signal was a window group.
    fn main_group_shown(&mut self) -> bool {
        if self.main_shown {
            return false;
        }
        self.main_shown = true;
        self.clear_inferred();
        if self.main_signal_groups.is_empty() {
            return false;
        }
        for group in std::mem::take(&mut self.main_signal_groups) {
            self.show_group(group);
        }
        true
    }

    /// On restart, returns the first group and group count of the old main signal; the flag says
    /// whether the worker needs a group view.
    #[inline]
    pub fn show_batch(&mut self, events: &[KvCacheEvent]) -> (Option<(u32, usize)>, bool) {
        let mut out = (None, false);
        for (i, segment) in events.split(is_accepted_clear).enumerate() {
            if i > 0 {
                self.clear_inferred();
            }
            let (restarted, hybrid) = self.show_segment(segment, 0);
            out = (out.0.or(restarted), out.1 || hybrid);
        }
        out
    }

    fn show_segment(
        &mut self,
        events: &[KvCacheEvent],
        min_width: i32,
    ) -> (Option<(u32, usize)>, bool) {
        // The main group first, so a window group's store ahead of it in the batch reads as a
        // group's, not as the worker's main signal.
        let mut restarted = None;
        let mut hybrid = false;
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if foreign(stored) || !tokenful(stored) {
                    continue;
                }
                let main = match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
                    (Some(kind), _) => MAIN_ATTENTION_KINDS.contains(&kind),
                    (None, None) => true,
                    (None, Some(_)) => false,
                };
                if main && !self.main_shown {
                    let signal_groups = &self.main_signal_groups;
                    let signal = signal_groups
                        .first()
                        .map(|&group| (group, signal_groups.len()));
                    if self.main_group_shown() {
                        restarted = signal;
                        hybrid = true;
                    }
                }
                if let (true, Some(group)) = (main, stored.group_idx) {
                    self.show_main_group(group, true);
                }
            }
        }
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if foreign(stored) {
                    continue;
                }
                if malformed_store(stored).is_some() {
                    self.note_rejected_group(stored);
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
        let mut record = min_width;
        let mut claimed_main: Vec<u32> = Vec::new();
        for event in events {
            if let Some(kv_cache_event::Data::Stored(stored)) = &event.data {
                if foreign(stored) || malformed_store(stored).is_some() {
                    continue;
                }
                let (kind, group) = (stored.kv_cache_spec_kind.as_deref(), stored.group_idx);
                if kind.map_or_else(|| group.is_none(), |k| MAIN_ATTENTION_KINDS.contains(&k)) {
                    accepts_width(stored, &mut record);
                } else if let Some(group) = group {
                    if self.is_main(group) || claimed_main.contains(&group) {
                        accepts_width(stored, &mut record);
                    } else if kind.is_none()
                        && !self.main_shown
                        && tokenful(stored)
                        && self.rejected.contains(&group)
                    {
                        if accepts_width(stored, &mut record) {
                            self.main_signal(group);
                        }
                    } else if self.knows_group(group) || hash_only_store(stored) {
                        self.show_group(group);
                        hybrid = true;
                    } else if accepts_width(stored, &mut record) {
                        claimed_main.push(group);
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
    pub groups: Option<Arc<WorkerGroups>>,
    shown: GroupsShown,
    /// 0 until a store names a width.
    block_of_record: i32,
    batch_width: i32,
    /// A narrower width after a clear is logged, since the model-level size that chunks requests
    /// keeps the old width.
    record_before_clear: i32,
    pub counters: WorkerIndexCounters,
    scratch_stored: Vec<StoredBlock>,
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
        self.shown.clear_inferred();
        self.batch_width = 0;
        self.record_before_clear = self.block_of_record;
        self.block_of_record = 0;
    }

    /// Runs [`Self::index_emptied`] and takes the worker's group view anew from `indexer`, which
    /// may hold a new one since it emptied the worker's blocks.
    pub fn index_emptied_in<I: BlockIndex<Held = H>>(&mut self, indexer: &I, worker_id: u32) {
        self.index_emptied();
        if self.groups.is_some() {
            self.groups = Some(indexer.groups(worker_id));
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

    /// Tokens per block of the widest admitted main store since the last clear, or during the
    /// last `apply_events` batch when it cleared after storing; none until a store names a width.
    pub fn block_of_record(&self) -> Option<u32> {
        u32::try_from(self.block_of_record.max(self.batch_width))
            .ok()
            .filter(|&width| width > 0)
    }

    fn apply_segments(
        &mut self,
        events: &[KvCacheEvent],
        mut on_segment: impl FnMut(&mut Self, &[KvCacheEvent]),
        mut on_clear: impl FnMut(&mut Self, &KvCacheEvent),
    ) {
        self.batch_width = 0;
        let mut rest = events;
        while let Some(cut) = rest.iter().position(is_accepted_clear) {
            on_segment(self, &rest[..cut]);
            let seen = self.batch_width;
            on_clear(self, &rest[cut]);
            self.batch_width = seen;
            rest = &rest[cut + 1..];
        }
        on_segment(self, rest);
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

    fn reject_malformed(&mut self, worker_id: u32, s: &KvBlocksStored) -> bool {
        let Some(reason) = malformed_store(s) else {
            return false;
        };
        self.shown.note_rejected_group(s);
        let counter = match reason {
            MalformedStore::MixedEncoding => &mut self.counters.mixed_encoding_stores,
            MalformedStore::HashLengthMismatch => &mut self.counters.mismatched_hash_stores,
        };
        *counter += 1;
        if *counter == 1 {
            warn!(
                worker_id,
                ?reason,
                blocks = s.blocks.len(),
                block_hashes = s.block_hashes.len(),
                content_hashes = s.content_hashes.len(),
                block_size = s.block_size,
                "KV index rejected a malformed store; further stores with this reason for this worker are counted, not logged"
            );
        }
        true
    }

    fn sub_block(&mut self, worker_id: u32, stored: &KvBlocksStored) -> bool {
        let Some(width) = store_width(stored).and_then(|width| i32::try_from(width).ok()) else {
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
            self.counters.sub_block_blocks += stored_len(stored) as u64;
            return true;
        }
        self.batch_width = self.batch_width.max(width);
        false
    }

    fn note_stored(&mut self, blocks: &[StoredBlock], tier: IndexedTier) {
        for block in blocks {
            let indexed = self.blocks.contains_key(block.seq_hash);
            if tier == IndexedTier::Device && !indexed && self.copies.is_empty() {
                continue;
            }
            let entry = match self.copies.entry(block.seq_hash) {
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

    fn note_declined(&mut self, blocks: &[StoredBlock], placed: usize, tier: IndexedTier) {
        for block in blocks.iter().skip(placed) {
            if self.blocks.contains_key(block.seq_hash) {
                continue;
            }
            if let Entry::Occupied(mut entry) = self.copies.entry(block.seq_hash) {
                let count = entry.get_mut().on(tier);
                *count = count.saturating_sub(1);
                if entry.get().none() {
                    entry.remove();
                }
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
