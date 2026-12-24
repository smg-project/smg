use std::{collections::HashMap, sync::Arc, time::Duration};

use kv_index::{groups::MAX_GROUPS, SequenceHash};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlocksStored, KvEventBatch, KvSnapshotChunk,
};
use smg_worker::{
    identity::{basic::Worker, endpoint::Endpoint},
    kv_events::apply::{
        apply_cleared, apply_counted, store_width, stored_tier, tokenful,
        Admission as ApplyAdmission, GroupsShown, WorkerIndexState,
    },
    metrics::writers::Metrics,
};
use tracing::{debug, info, warn};

use super::KvEventMonitor;
use crate::policies::kv_index::{
    event_monitor::{
        port::{BatchFacts, ResyncReason},
        recovery::{Admission, RankState},
    },
    index_backend::{KvIndex, WorkerBlocks},
};

pub(super) struct RankTarget {
    pub(super) worker_id: u32,
    pub(super) worker_url: String,
    /// Kept alive, never read for data: while it lives a retired URL stays retired, so the purge's
    /// zero gauge writes do not recreate the URL's series.
    pub(super) worker: Arc<dyn Worker>,
    pub(super) index: WorkerIndexState<WorkerBlocks>,
}

#[derive(Default)]
pub(super) struct WorkerStreamState {
    pub(super) ranks: HashMap<i32, RankState>,
    pub(super) index: WorkerIndexState<WorkerBlocks>,
    pub(super) shown: GroupsShown,
    pub(super) snapshot: Option<SnapshotProgress>,
    /// On a standalone row only this rank's batches (and unranked ones) enter or clear `index`; on
    /// a shared row every batch routes to the target of `dp_rank.unwrap_or(0)`, if attached.
    pub(super) rank: Option<i32>,
    pub(super) saw_unranked: bool,
    pub(super) targets: Option<HashMap<i32, RankTarget>>,
    pub(super) resync_applied: u64,
    /// Same lifetime guard as `RankTarget::worker` for standalone rows.
    pub(super) worker: Option<Arc<dyn Worker>>,
    pub(super) removed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SnapshotProgress {
    count: u32,
    applied: u32,
    blocks: u64,
}

impl WorkerStreamState {
    pub(super) fn of_rank(rank: Option<usize>) -> Self {
        Self {
            rank: rank.and_then(|rank| i32::try_from(rank).ok()),
            ..Self::default()
        }
    }

    fn indexes(&self, batch: &KvEventBatch) -> bool {
        if let Some(targets) = &self.targets {
            return targets.contains_key(&batch.dp_rank.unwrap_or(0));
        }
        match (self.rank, batch.dp_rank) {
            (Some(mine), Some(theirs)) => mine == theirs,
            _ => true,
        }
    }

    fn target_url<'a>(&'a self, primary_url: &'a str, rank: i32) -> &'a str {
        self.targets
            .as_ref()
            .and_then(|targets| targets.get(&rank))
            .map_or(primary_url, |target| target.worker_url.as_str())
    }

    fn degraded_for(&self, rank: i32) -> usize {
        if self.targets.is_some() {
            usize::from(self.ranks.get(&rank).is_some_and(RankState::is_degraded))
        } else {
            self.degraded_ranks()
        }
    }

    /// The cursor to send when resubscribing: rank 0's last applied sequence (the servicers
    /// replay rank 0's publisher). Other ranks keep their cursors and dedup what arrives.
    #[cfg(test)]
    pub(super) fn resume_sequence(&self) -> u64 {
        self.ranks.get(&0).map_or(0, RankState::resume_from)
    }

    pub(super) fn reconnected(&mut self) {
        for rank in self.ranks.values_mut() {
            rank.reconnected();
        }
    }

    /// Another rank's unreplayed gap says nothing about this worker's index, so only ranks this
    /// worker indexes count.
    pub(super) fn degraded_ranks(&self) -> usize {
        self.ranks
            .iter()
            .filter(|(rank, cursor)| self.counts_rank(**rank) && cursor.is_degraded())
            .count()
    }

    fn counts_rank(&self, rank: i32) -> bool {
        Self::rank_counted(self.rank, self.saw_unranked, rank)
    }

    fn rank_counted(pinned: Option<i32>, saw_unranked: bool, rank: i32) -> bool {
        match pinned {
            None => true,
            Some(mine) => mine == rank || (rank == 0 && saw_unranked),
        }
    }

    pub(super) fn abandon_snapshot(&mut self) -> bool {
        for cursor in self.ranks.values_mut() {
            cursor.reset_sequence();
        }
        let progress = self.snapshot.take();
        if let Some(progress) = progress {
            debug_assert!(progress.applied < progress.count);
        }
        progress.is_some()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum BatchOutcome {
    /// Applied to the index.
    Applied,
    /// Dropped (a duplicate), held (a snapshot tail) or another rank's (counted, not indexed).
    Skipped,
    /// A gap: the caller reconnects asking for a replay from `expected`.
    Gap { expected: u64, received: u64 },
}

fn batch_clears_cache(batch: &KvEventBatch) -> bool {
    batch.events.iter().any(|event| {
        matches!(
            &event.data,
            Some(kv_cache_event::Data::Cleared(cleared))
                if GroupsShown::default().admit(None, None, false, None, cleared.ownership.as_deref())
                    == ApplyAdmission::Main
        )
    })
}

fn index_empty(index: &WorkerIndexState<WorkerBlocks>) -> bool {
    index.blocks.is_empty()
        && index
            .groups
            .as_deref()
            .is_none_or(|g| g.retained_blocks() == 0 && g.pending_blocks() == 0)
}

fn group_unplaced_and_dropped(index: &WorkerIndexState<WorkerBlocks>) -> (u64, u64) {
    index.groups.as_deref().map_or((0, 0), |groups| {
        (
            groups.groups().iter().map(|group| group.unplaced).sum(),
            groups.dropped_blocks(),
        )
    })
}

struct PooledBefore {
    block_of_record: u32,
    valid_group_unplaced: u64,
    group_dropped: u64,
    retained_blocks: usize,
    named_blocks: usize,
}

impl PooledBefore {
    fn capture(index: &WorkerIndexState<WorkerBlocks>) -> Self {
        let (valid_group_unplaced, group_dropped) = group_unplaced_and_dropped(index);
        let (retained_blocks, named_blocks) = index
            .groups
            .as_deref()
            .map_or((0, 0), |g| (g.retained_blocks(), g.named_blocks()));
        Self {
            block_of_record: index.block_of_record().unwrap_or(0),
            valid_group_unplaced,
            group_dropped,
            retained_blocks,
            named_blocks,
        }
    }
}

fn pooled_batch_placed(
    batch: &KvEventBatch,
    shown: &mut GroupsShown,
    index: &WorkerIndexState<WorkerBlocks>,
    before: Option<&PooledBefore>,
) -> bool {
    let (restarted, _) = shown.show_batch(&batch.events);
    let mut bor = before.map_or(0, |b| b.block_of_record);
    let mut main_placed = false;
    let mut valid_group_blocks = 0u64;
    let mut inspect = |stored: &KvBlocksStored, shown: &mut GroupsShown| {
        let admission = shown.admit(
            stored.kv_cache_spec_kind.as_deref(),
            stored.group_idx,
            tokenful(stored),
            stored.locality,
            stored.ownership.as_deref(),
        );
        if stored_tier(stored).is_none() {
            return;
        }
        match admission {
            ApplyAdmission::Main | ApplyAdmission::MainSignal | ApplyAdmission::MainAndGroup(_) => {
                if let Some(width) = store_width(stored) {
                    if width < bor {
                        return;
                    }
                    bor = width;
                }
                if tokenful(stored) {
                    main_placed |= stored
                        .blocks
                        .iter()
                        .any(|b| index.blocks.contains_key(SequenceHash::from(b.block_hash)));
                }
            }
            ApplyAdmission::Group(group) if group < MAX_GROUPS => {
                if store_width(stored).is_some_and(|width| width < bor) {
                    return;
                }
                valid_group_blocks += stored.blocks.len() as u64;
            }
            ApplyAdmission::Group(_)
            | ApplyAdmission::ForeignOwner
            | ApplyAdmission::Remote
            | ApplyAdmission::GroupNameless => {}
        }
    };
    let mut deferred = Vec::new();
    for event in &batch.events {
        let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
            continue;
        };
        if shown.is_group_store(stored) {
            deferred.push(stored);
            continue;
        }
        inspect(stored, shown);
    }
    for stored in deferred {
        inspect(stored, shown);
    }
    let Some(before) = before else {
        return true;
    };
    if main_placed {
        return true;
    }
    let (valid_after, dropped_after) = group_unplaced_and_dropped(index);
    let valid_unplaced_delta = valid_after - before.valid_group_unplaced;
    if valid_group_blocks > valid_unplaced_delta {
        return true;
    }
    let non_store_dropped = match restarted {
        Some((group, count)) => {
            let waiting = if count == 1 && group < MAX_GROUPS {
                index.counters.main_signal_dropped
            } else {
                0
            };
            let moved = if before.retained_blocks > 0 {
                before.named_blocks as u64
            } else {
                0
            };
            waiting + moved
        }
        None => 0,
    };
    let store_dropped = (dropped_after - before.group_dropped).saturating_sub(non_store_dropped);
    valid_unplaced_delta > store_dropped
}

impl KvEventMonitor {
    pub(super) fn admit_batch(
        batch: &KvEventBatch,
        facts: BatchFacts,
        worker_url: &str,
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        on_batch: &mut impl FnMut(&KvEventBatch),
    ) -> BatchOutcome {
        if let Some(chunk) = &batch.snapshot {
            return Self::admit_snapshot_chunk(
                batch, chunk, facts, worker_url, worker_id, indexer, state, on_batch,
            );
        }
        let rank = batch.dp_rank.unwrap_or(0);
        let mut degraded_changed = false;
        if state.targets.is_none() && batch.dp_rank.is_none() {
            degraded_changed |= !state.saw_unranked;
            state.saw_unranked = true;
        }
        let degraded = &mut degraded_changed;
        let outcome = Self::admit_live_batch(
            batch, facts, worker_url, worker_id, indexer, state, on_batch, degraded,
        );
        if degraded_changed && (state.targets.is_none() || state.indexes(batch)) {
            let url = state.target_url(worker_url, rank);
            Metrics::set_kv_event_degraded_ranks(url, state.degraded_for(rank));
        }
        outcome
    }

    /// Run a live batch through its rank's cursor and apply it. Sets `degraded_changed`
    /// wherever a published degraded count can move; the caller republishes the gauge once.
    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn admit_live_batch(
        batch: &KvEventBatch,
        facts: BatchFacts,
        worker_url: &str,
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        on_batch: &mut impl FnMut(&KvEventBatch),
        degraded_changed: &mut bool,
    ) -> BatchOutcome {
        let rank = batch.dp_rank.unwrap_or(0);
        let seq = facts.sequence;
        let clears = facts.clears;
        let clears_cache = batch_clears_cache(batch);
        // A clear reaches the index only if the batch's rank is one this worker indexes.
        let indexed = state.indexes(batch);
        let shared_unattached = state.targets.is_some() && !indexed;
        let cursor = state.ranks.entry(rank).or_default();
        // Read before `admit` can drop a pending replay: a restart noticed here loses the
        // replay's batches as a refused resume does.
        let pending = cursor.pending_gap();
        let incarnation = facts.publisher_incarnation;
        let admission = cursor.admit_with(seq, clears, clears_cache, indexed, incarnation);
        match admission {
            Admission::Apply => {}
            Admission::Stale => {
                let url = state.target_url(worker_url, rank);
                debug!(worker_url = %Endpoint::redacted_str(url), rank, received = seq, "Skipping stale KV event batch");
                Metrics::record_kv_event_batch(url, "stale");
                return BatchOutcome::Skipped;
            }
            Admission::Restart if indexed => {
                let dropped = Self::clear_worker(worker_id, indexer, state, rank, false);
                let url = state.target_url(worker_url, rank);
                warn!(
                    worker_url = %Endpoint::redacted_str(url),
                    rank,
                    received = seq,
                    "KV event publisher restarted; clearing the worker's index state"
                );
                // A replay pending on this rank (on a standalone row also on ranks `clear_worker`
                // reset) went with the old publisher: counted missed once, as in `reset_worker`.
                Metrics::record_kv_event_missed_batches(url, pending + dropped);
                Metrics::record_kv_event_resync(url, ResyncReason::PublisherRestart.as_str());
                *degraded_changed = true;
            }
            Admission::Restart => {
                // Another rank's publisher restarted: this worker's index holds none of its blocks,
                // so nothing is cleared and the other cursors keep their place.
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    rank,
                    received = seq,
                    "KV event publisher of another rank restarted; this worker's index is kept"
                );
                Metrics::record_kv_event_missed_batches(worker_url, pending);
                *degraded_changed = true;
            }
            Admission::Replay { .. } if shared_unattached => {
                cursor.resync_to(seq, facts.publisher_incarnation);
            }
            Admission::Replay { expected } => {
                // A sighting, not a loss: the replay may bring every batch of the gap, so nothing
                // is counted missed here.
                let url = state.target_url(worker_url, rank);
                Metrics::record_kv_event_gap(url, "replay_requested", 0);
                return BatchOutcome::Gap {
                    expected,
                    received: seq,
                };
            }
            Admission::Unrecovered { missed, cleared } => {
                let dropped = (cleared && indexed)
                    .then(|| Self::clear_worker(worker_id, indexer, state, rank, true));
                let url = state.target_url(worker_url, rank);
                warn!(
                    worker_url = %Endpoint::redacted_str(url),
                    rank,
                    missed,
                    cleared,
                    "KV event gap could not be replayed; continuing from the live stream"
                );
                if let Some(dropped) = dropped {
                    Metrics::record_kv_event_missed_batches(url, dropped);
                    Metrics::record_kv_event_resync(url, ResyncReason::GapCleared.as_str());
                }
                Metrics::record_kv_event_gap(
                    url,
                    if cleared {
                        "unrecovered_cleared"
                    } else {
                        "unrecovered_kept"
                    },
                    missed,
                );
                *degraded_changed = true;
            }
        }

        on_batch(batch);
        if !indexed {
            Metrics::record_kv_event_batch(worker_url, "other_rank");
            return BatchOutcome::Skipped;
        }
        if clears_cache {
            *degraded_changed = true;
        }
        let took = Self::apply_indexed_batch(
            batch,
            rank,
            clears_cache,
            worker_url,
            worker_id,
            indexer,
            state,
            "stored",
            "applied",
        );
        let url = state.target_url(worker_url, rank);
        Metrics::record_kv_event_apply(url, took.as_secs_f64());
        BatchOutcome::Applied
    }

    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn admit_snapshot_chunk(
        batch: &KvEventBatch,
        chunk: &KvSnapshotChunk,
        facts: BatchFacts,
        worker_url: &str,
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        on_batch: &mut impl FnMut(&KvEventBatch),
    ) -> BatchOutcome {
        let rank = batch.dp_rank.unwrap_or(0);
        if state.targets.is_none() && batch.dp_rank.is_none() {
            state.saw_unranked = true;
        }
        let unknown_before = facts.snapshot.is_some_and(|said| said.unknown_before);
        if chunk.index == 0 || state.snapshot.is_none() {
            if chunk.index != 0 {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    rank,
                    index = chunk.index,
                    "KV event relay snapshot arrived without its first chunk; taking it as a resync"
                );
            }
            info!(
                worker_url = %Endpoint::redacted_str(worker_url),
                rank,
                chunks = chunk.count,
                blocks = chunk.blocks,
                unknown_before = chunk.unknown_before,
                through = batch.sequence_number + u64::from(chunk.count.saturating_sub(chunk.index + 1)),
                "KV event relay served a state snapshot; replacing the worker's index state"
            );
            if unknown_before {
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    rank,
                    unknown_before = chunk.unknown_before,
                    "KV event relay snapshot starts late: the engine's blocks from before the \
                     relay's record are unknown; the worker's index is partial until they leave \
                     the engine (rank degraded)"
                );
            }
            if let Some(targets) = &mut state.targets {
                for target in targets.values_mut() {
                    apply_cleared(target.worker_id, indexer, &mut target.index);
                    Metrics::set_kv_index_blocks(&target.worker_url, 0);
                    Metrics::record_kv_event_resync(
                        &target.worker_url,
                        ResyncReason::Snapshot.as_str(),
                    );
                }
            } else {
                apply_cleared(worker_id, indexer, &mut state.index);
                Metrics::set_kv_index_blocks(worker_url, 0);
                Metrics::record_kv_event_resync(worker_url, ResyncReason::Snapshot.as_str());
            }
            for cursor in state.ranks.values_mut() {
                cursor.reset();
            }
            state.snapshot = Some(SnapshotProgress {
                count: chunk.count.max(1),
                applied: 0,
                blocks: chunk.blocks,
            });
        }
        let cursor = state.ranks.entry(rank).or_default();
        cursor.resync_to(facts.sequence, facts.publisher_incarnation);
        if unknown_before {
            cursor.mark_degraded();
        }
        on_batch(batch);
        let indexed = state.indexes(batch);
        if indexed {
            let clears_cache = batch_clears_cache(batch);
            Self::apply_indexed_batch(
                batch,
                rank,
                clears_cache,
                worker_url,
                worker_id,
                indexer,
                state,
                "snapshot",
                "snapshot",
            );
        } else {
            Metrics::record_kv_event_batch(worker_url, "other_rank");
        }
        if let Some(progress) = &mut state.snapshot {
            progress.applied += 1;
            if progress.applied >= progress.count {
                info!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    chunks = progress.count,
                    blocks = progress.blocks,
                    through = batch.sequence_number,
                    "KV event relay snapshot applied; continuing with live events"
                );
                state.snapshot = None;
                if let Some(targets) = &state.targets {
                    for (&r, t) in targets {
                        Metrics::set_kv_event_degraded_ranks(&t.worker_url, state.degraded_for(r));
                    }
                } else {
                    Metrics::set_kv_event_degraded_ranks(worker_url, state.degraded_ranks());
                }
            }
        }
        if indexed {
            BatchOutcome::Applied
        } else {
            BatchOutcome::Skipped
        }
    }

    #[expect(clippy::too_many_arguments, reason = "hot-path plumbing, not state")]
    fn apply_indexed_batch(
        batch: &KvEventBatch,
        rank: i32,
        clears_cache: bool,
        worker_url: &str,
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        stored_op: &'static str,
        disposition: &'static str,
    ) -> Duration {
        if let Some(targets) = &mut state.targets {
            let Some(t) = targets.get_mut(&rank) else {
                return Duration::ZERO;
            };
            let took = apply_counted(
                batch,
                &t.worker_url,
                t.worker_id,
                indexer,
                &mut t.index,
                stored_op,
                disposition,
            );
            Metrics::set_kv_index_blocks(&t.worker_url, indexer.worker_block_count(t.worker_id));
            return took;
        }
        if clears_cache {
            for (other, cursor) in &mut state.ranks {
                cursor.index_emptied(*other == rank);
            }
        }
        let before = (!clears_cache).then(|| PooledBefore::capture(&state.index));
        let took = apply_counted(
            batch,
            worker_url,
            worker_id,
            indexer,
            &mut state.index,
            stored_op,
            disposition,
        );
        Metrics::set_kv_index_blocks(worker_url, indexer.worker_block_count(worker_id));
        let placed = pooled_batch_placed(batch, &mut state.shown, &state.index, before.as_ref());
        if index_empty(&state.index) {
            for cursor in state.ranks.values_mut() {
                cursor.clear_holds();
            }
        } else if placed {
            if let Some(cursor) = state.ranks.get_mut(&rank) {
                cursor.note_stored();
            }
        }
        took
    }

    fn clear_worker(
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        rank: i32,
        degrade_siblings: bool,
    ) -> u64 {
        if let Some(targets) = &mut state.targets {
            if let Some(t) = targets.get_mut(&rank) {
                apply_cleared(t.worker_id, indexer, &mut t.index);
            }
            return 0;
        }
        apply_cleared(worker_id, indexer, &mut state.index);
        let (pinned, saw_unranked) = (state.rank, state.saw_unranked);
        let mut dropped = 0;
        for (other, cursor) in &mut state.ranks {
            if *other == rank {
                cursor.index_emptied(true);
            } else {
                dropped += cursor.pending_gap();
                if degrade_siblings {
                    let counted = WorkerStreamState::rank_counted(pinned, saw_unranked, *other);
                    cursor.reset_after_sibling_gap(counted);
                } else {
                    cursor.reset();
                }
            }
        }
        dropped
    }

    pub(super) fn reset_worker(
        indexer: &KvIndex,
        worker_id: u32,
        state: &mut WorkerStreamState,
        worker_url: &str,
        reason: ResyncReason,
    ) {
        Self::reset_worker_inner(indexer, worker_id, state, worker_url, reason.as_str());
    }

    pub(super) fn reset_worker_in_place(
        indexer: &KvIndex,
        worker_id: u32,
        state: &mut WorkerStreamState,
        worker_url: &str,
    ) {
        Self::reset_worker_inner(indexer, worker_id, state, worker_url, "member_joined");
    }

    fn reset_worker_inner(
        indexer: &KvIndex,
        worker_id: u32,
        state: &mut WorkerStreamState,
        worker_url: &str,
        reason: &'static str,
    ) {
        if let Some(targets) = &mut state.targets {
            for (&r, cursor) in &mut state.ranks {
                let pending = cursor.pending_gap();
                cursor.reset();
                if let Some(t) = targets.get(&r) {
                    Metrics::record_kv_event_missed_batches(&t.worker_url, pending);
                }
            }
            state.snapshot = None;
            for t in targets.values_mut() {
                apply_cleared(t.worker_id, indexer, &mut t.index);
                Metrics::record_kv_event_resync(&t.worker_url, reason);
                Metrics::set_kv_event_degraded_ranks(&t.worker_url, 0);
                Metrics::set_kv_index_blocks(&t.worker_url, 0);
            }
            return;
        }
        apply_cleared(worker_id, indexer, &mut state.index);
        let pending: u64 = state.ranks.values().map(RankState::pending_gap).sum();
        for cursor in state.ranks.values_mut() {
            cursor.reset();
        }
        state.snapshot = None;
        Metrics::record_kv_event_missed_batches(worker_url, pending);
        Metrics::record_kv_event_resync(worker_url, reason);
        Metrics::set_kv_event_degraded_ranks(worker_url, 0);
        Metrics::set_kv_index_blocks(worker_url, indexer.worker_block_count(worker_id));
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/policies/kv_index/event_monitor/admission/tests.rs"]
mod tests;
