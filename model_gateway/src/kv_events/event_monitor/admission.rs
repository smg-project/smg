use std::{collections::HashMap, sync::Arc, time::Duration};

use smg_grpc_client::common_proto::{kv_cache_event, KvEventBatch, KvSnapshotChunk};
use smg_worker::{
    identity::{basic::Worker, endpoint::Endpoint},
    kv_events::apply::{
        apply_cleared, apply_counted, Admission as ApplyAdmission, GroupsShown, WorkerIndexState,
    },
    metrics::writers::Metrics,
};
use tracing::{debug, info, warn};

use super::KvEventMonitor;
use crate::kv_events::{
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
    pub(super) snapshot: Option<SnapshotProgress>,
    /// True while any rank may still be unsettled after an unfinished snapshot.
    pub(super) has_unsettled: bool,
    /// On a standalone row only this rank's batches (and unranked ones) enter or clear `index`; on
    /// a shared row every batch routes to the target of `dp_rank.unwrap_or(0)`, if attached.
    pub(super) rank: Option<i32>,
    /// While set, blocks of rank 0's unranked batches may be in `index` or missing from it, so
    /// rank 0 counts. Holds the incarnation rank 0 was in when that last became so.
    pub(super) unranked_life: Option<u64>,
    pub(super) pre_snapshot_unranked_life: Option<u64>,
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
        if let Some(targets) = &self.targets {
            return targets.contains_key(&rank);
        }
        match self.rank {
            None => true,
            Some(mine) => mine == rank || (rank == 0 && self.unranked_life.is_some()),
        }
    }

    fn for_each_rank(&mut self, mut visit: impl FnMut(i32, &mut RankState, bool)) {
        let mut ranks = std::mem::take(&mut self.ranks);
        for (&rank, cursor) in &mut ranks {
            visit(rank, cursor, self.counts_rank(rank));
        }
        self.ranks = ranks;
    }

    fn publish_degraded(&self, primary_url: &str) {
        if let Some(targets) = &self.targets {
            for (&rank, target) in targets {
                let degraded = self.degraded_for(rank);
                Metrics::set_kv_event_degraded_ranks(&target.worker_url, degraded);
            }
        } else {
            Metrics::set_kv_event_degraded_ranks(primary_url, self.degraded_ranks());
        }
    }

    fn restore_unranked_life(&mut self) {
        if let Some(prior) = self.pre_snapshot_unranked_life.take() {
            self.unranked_life.get_or_insert(prior);
        }
    }

    pub(super) fn abandon_snapshot(&mut self) -> bool {
        let mut has_unsettled = false;
        self.for_each_rank(|_, cursor, counted| {
            cursor.abandon_snapshot(counted);
            has_unsettled |= cursor.is_unsettled();
        });
        self.has_unsettled = has_unsettled;
        self.restore_unranked_life();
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
        if state.has_unsettled {
            state.has_unsettled = false;
            state.restore_unranked_life();
            state.ranks.values_mut().for_each(RankState::settle);
            state.publish_degraded(worker_url);
        }
        let rank = batch.dp_rank.unwrap_or(0);
        let mut degraded_changed = false;
        let degraded = &mut degraded_changed;
        let outcome = Self::admit_live_batch(
            batch, facts, worker_url, worker_id, indexer, state, on_batch, degraded,
        );
        if state.targets.is_none() && batch.dp_rank.is_none() {
            let life = state.ranks.get(&0).map_or(0, RankState::incarnation);
            degraded_changed |= state.unranked_life.replace(life).is_none();
        }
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
        // A clear reaches the index only if the batch's rank is one this worker indexes.
        let indexed = state.indexes(batch);
        let shared_unattached = state.targets.is_some() && !indexed;
        // Another counted rank that is live or degraded may have blocks here that a clear drops.
        let clears_cache = indexed
            && batch_clears_cache(batch)
            && (state.targets.is_some()
                || state.ranks.iter().all(|(&other, sibling)| {
                    other == rank || !state.counts_rank(other) || !sibling.is_active()
                }));
        let cursor = state.ranks.entry(rank).or_default();
        // Read before `admit` can drop a pending replay: a restart noticed here loses the
        // replay's batches as a refused resume does.
        let pending = cursor.pending_gap();
        let last_incarnation = cursor.incarnation();
        let incarnation = facts.publisher_incarnation;
        let admission = cursor.admit_with(seq, clears, clears_cache, indexed, incarnation);
        let rank_incarnation = cursor.incarnation();
        match admission {
            Admission::Apply => {}
            Admission::Stale => {
                let url = state.target_url(worker_url, rank);
                debug!(worker_url = %Endpoint::redacted_str(url), rank, received = seq, "Skipping stale KV event batch");
                Metrics::record_kv_event_batch(url, "stale");
                return BatchOutcome::Skipped;
            }
            Admission::Restart if indexed => {
                // A rank already heard in the new incarnation loses live blocks, as at a large gap.
                let new_life = incarnation != 0 && incarnation != last_incarnation;
                let lives_on = |other: &RankState| new_life && other.incarnation() == incarnation;
                // Unranked batches of an older life lost nothing here: rank 0 stops counting first.
                let zero_lives_on = state.ranks.get(&0).is_some_and(lives_on);
                state.unranked_life = state
                    .unranked_life
                    .filter(|&life| zero_lives_on && life == incarnation);
                let dropped =
                    Self::clear_worker(worker_id, indexer, state, rank, rank_incarnation, lives_on);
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
                // The exception: what unranked batches stored may be left from its old life.
                if state.counts_rank(rank) {
                    if state.index.blocks.is_empty()
                        && state.index.groups.as_ref().is_none_or(|groups| {
                            groups.retained_blocks() == 0 && groups.pending_blocks() == 0
                        })
                    {
                        state.unranked_life = None;
                    } else {
                        state.ranks.entry(rank).or_default().mark_degraded();
                    }
                }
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
                let dropped = (cleared && indexed).then(|| {
                    Self::clear_worker(worker_id, indexer, state, rank, rank_incarnation, |_| true)
                });
                let cleared = dropped.is_some();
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
            batch, worker_url, worker_id, indexer, state, "stored", "applied",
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
            let mut has_unsettled = false;
            state.for_each_rank(|_, cursor, counted| {
                cursor.start_over_unsettled(counted, facts.publisher_incarnation);
                has_unsettled |= cursor.is_unsettled();
            });
            state.has_unsettled = has_unsettled;
            state.pre_snapshot_unranked_life = state
                .unranked_life
                .take()
                .or(state.pre_snapshot_unranked_life);
            state.snapshot = Some(SnapshotProgress {
                count: chunk.count.max(1),
                applied: 0,
                blocks: chunk.blocks,
            });
        }
        if state.targets.is_none() && batch.dp_rank.is_none() {
            state.unranked_life = Some(facts.publisher_incarnation);
            state.pre_snapshot_unranked_life = None;
        }
        let cursor = state.ranks.entry(rank).or_default();
        cursor.resync_to(facts.sequence, facts.publisher_incarnation);
        if unknown_before {
            cursor.mark_degraded();
        }
        on_batch(batch);
        let indexed = state.indexes(batch);
        if indexed {
            Self::apply_indexed_batch(
                batch, worker_url, worker_id, indexer, state, "snapshot", "snapshot",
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
                state.has_unsettled = false;
                state.pre_snapshot_unranked_life = None;
                state
                    .ranks
                    .values_mut()
                    .for_each(RankState::snapshot_completed);
                state.publish_degraded(worker_url);
            }
        }
        if indexed {
            BatchOutcome::Applied
        } else {
            BatchOutcome::Skipped
        }
    }

    fn apply_indexed_batch(
        batch: &KvEventBatch,
        worker_url: &str,
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        stored_op: &'static str,
        disposition: &'static str,
    ) -> Duration {
        let (url, id, index) = match &mut state.targets {
            Some(targets) => match targets.get_mut(&batch.dp_rank.unwrap_or(0)) {
                Some(t) => (t.worker_url.as_str(), t.worker_id, &mut t.index),
                None => return Duration::ZERO,
            },
            None => (worker_url, worker_id, &mut state.index),
        };
        let took = apply_counted(batch, url, id, indexer, index, stored_op, disposition);
        Metrics::set_kv_index_blocks(url, indexer.worker_block_count(id));
        took
    }

    /// A standalone row's other ranks start over; one that `lives_on` lost blocks it still holds.
    fn clear_worker(
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        rank: i32,
        incarnation: u64,
        lives_on: impl Fn(&RankState) -> bool,
    ) -> u64 {
        debug_assert!(!state.has_unsettled);
        state.pre_snapshot_unranked_life = None;
        if let Some(targets) = &mut state.targets {
            if let Some(t) = targets.get_mut(&rank) {
                apply_cleared(t.worker_id, indexer, &mut t.index);
            }
            return 0;
        }
        apply_cleared(worker_id, indexer, &mut state.index);
        let mut dropped = 0;
        state.for_each_rank(|other, cursor, counted| {
            if other != rank {
                dropped += cursor.pending_gap();
                if lives_on(cursor) {
                    cursor.reset_after_sibling_gap(counted, incarnation);
                } else {
                    cursor.reset();
                }
            }
        });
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
            state.has_unsettled = false;
            state.pre_snapshot_unranked_life = None;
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
        state.unranked_life = None;
        state.pre_snapshot_unranked_life = None;
        state.has_unsettled = false;
        state.snapshot = None;
        Metrics::record_kv_event_missed_batches(worker_url, pending);
        Metrics::record_kv_event_resync(worker_url, reason);
        Metrics::set_kv_event_degraded_ranks(worker_url, 0);
        Metrics::set_kv_index_blocks(worker_url, indexer.worker_block_count(worker_id));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/kv_events/event_monitor/admission/tests.rs"]
mod tests;
