//! One stream's state: the admission cursor per data-parallel rank, gap
//! recovery, relay snapshots, and the metrics around an applied batch.

use std::{collections::HashMap, time::Duration};

use smg_grpc_client::common_proto::{KvEventBatch, KvSnapshotChunk};
use smg_worker::{
    identity::endpoint::Endpoint,
    kv_events::apply::{apply_cleared, apply_counted, WorkerIndexState},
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

/// Uniform per-rank target on a shared multi-rank engine row.
pub(super) struct RankTarget {
    pub(super) worker_id: u32,
    pub(super) worker_url: String,
    pub(super) index: WorkerIndexState<WorkerBlocks>,
}

/// A worker's subscription state: one admission cursor per data-parallel rank (every
/// publisher numbers its own batches) over either a standalone worker's `index` or
/// uniform per-rank `targets` on a shared engine row (routing every batch strictly to
/// `dp_rank.unwrap_or(0)`). Cursors and copy counts never mix.
#[derive(Default)]
pub(super) struct WorkerStreamState {
    pub(super) ranks: HashMap<i32, RankState>,
    pub(super) index: WorkerIndexState<WorkerBlocks>,
    /// A relay snapshot whose chunks are still arriving on the stream.
    pub(super) snapshot: Option<SnapshotProgress>,
    /// The carrier's rank; `None` for a worker standing for its whole engine.
    /// On a standalone row (`targets` is `None`), only this rank's batches (and unranked
    /// ones, every rank's) enter or clear `index`. On a shared row (`targets` is `Some`),
    /// every batch routes strictly to `dp_rank.unwrap_or(0)` when attached in `targets`.
    pub(super) rank: Option<i32>,
    /// Standalone rows only (never set when `targets` is `Some`): whether a batch naming no
    /// rank has ridden rank 0's cursor, so that cursor counts toward this worker's degraded
    /// ranks even when the worker stands for another rank.
    pub(super) saw_unranked: bool,
    /// Shared rows only: every attached rank (carrier and siblings) by DP rank.
    pub(super) targets: Option<HashMap<i32, RankTarget>>,
}

/// Where an in-band relay snapshot stands (`KvSnapshotChunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SnapshotProgress {
    count: u32,
    applied: u32,
    blocks: u64,
}

impl WorkerStreamState {
    /// The state of a worker standing for `rank` of its engine (`None`: the whole engine).
    pub(super) fn of_rank(rank: Option<usize>) -> Self {
        Self {
            rank: rank.and_then(|rank| i32::try_from(rank).ok()),
            ..Self::default()
        }
    }

    /// Whether a batch's blocks enter an index on this row: on a shared row, strictly
    /// `dp_rank.unwrap_or(0)` when attached; on a standalone row, its own rank or unranked.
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

    /// A new stream connection was made: every rank's next batch is its first on it.
    pub(super) fn reconnected(&mut self) {
        for rank in self.ranks.values_mut() {
            rank.reconnected();
        }
    }

    /// The degraded cursors among the ranks this worker indexes: every rank of an unpinned
    /// worker; for a rank worker its own rank, plus rank 0's once a batch naming no rank
    /// (every rank's, indexed here) has ridden it. Another rank's unreplayed gap says nothing
    /// about this worker's index.
    pub(super) fn degraded_ranks(&self) -> usize {
        self.ranks
            .iter()
            .filter(|(rank, cursor)| self.counts_rank(**rank) && cursor.is_degraded())
            .count()
    }

    /// Whether `rank`'s cursor carries batches this worker indexes.
    fn counts_rank(&self, rank: i32) -> bool {
        match self.rank {
            None => true,
            Some(mine) => mine == rank || (rank == 0 && self.saw_unranked),
        }
    }

    /// A stream's snapshot was abandoned: start every cursor over so the next subscription
    /// asks from zero, whether or not this sink still considers the snapshot open. Returns
    /// whether a snapshot was open.
    pub(super) fn abandon_snapshot(&mut self) -> bool {
        for cursor in self.ranks.values_mut() {
            cursor.reset();
        }
        let progress = self.snapshot.take();
        if let Some(progress) = progress {
            debug_assert!(progress.applied < progress.count);
        }
        progress.is_some()
    }
}

/// What `admit_batch` did with a batch.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum BatchOutcome {
    /// Applied to the index.
    Applied,
    /// Dropped (a duplicate), held (a snapshot tail) or another rank's (counted, not indexed).
    Skipped,
    /// A gap: the caller reconnects asking for a replay from `expected`.
    Gap { expected: u64, received: u64 },
}

impl KvEventMonitor {
    /// Run one batch through its rank's admission cursor and apply it to the worker's index
    /// state. The cursor decides by `facts`, the batch's header as the collector read it.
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
        // The first batch naming no rank puts rank 0's cursor into a pinned worker's
        // degraded count: a gauge change in its own right, republished below.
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
        // A clear reaches the index only if the batch's rank is one this worker indexes:
        // another rank's restart or cleared gap says nothing about this worker's blocks.
        let indexed = state.indexes(batch);
        let shared_unattached = state.targets.is_some() && !indexed;
        let cursor = state.ranks.entry(rank).or_default();
        // Read before `admit` can drop a pending replay: a restart noticed here loses the
        // replay's batches as a refused resume does.
        let pending = cursor.pending_gap();
        let admission = cursor.admit(seq, clears);
        match admission {
            Admission::Apply => {}
            Admission::Stale => {
                let url = state.target_url(worker_url, rank);
                debug!(worker_url = %Endpoint::redacted_str(url), rank, received = seq, "Skipping stale KV event batch");
                Metrics::record_kv_event_batch(url, "stale");
                return BatchOutcome::Skipped;
            }
            Admission::Restart if indexed => {
                let dropped = Self::clear_worker(worker_id, indexer, state, rank);
                let url = state.target_url(worker_url, rank);
                warn!(
                    worker_url = %Endpoint::redacted_str(url),
                    rank,
                    received = seq,
                    "KV event publisher restarted; clearing the worker's index state"
                );
                // A replay pending on this rank (and on a standalone row, on another rank
                // whose cursor `clear_worker` reset; shared rows reset no other cursor) went
                // with the old publisher and counts as missed once, as in `reset_worker`.
                Metrics::record_kv_event_missed_batches(url, pending + dropped);
                Metrics::record_kv_event_resync(url, ResyncReason::PublisherRestart.as_str());
                *degraded_changed = true;
            }
            Admission::Restart => {
                // Another rank's publisher restarted: its cursor started over in `admit`
                // and this worker's index holds none of its blocks, so nothing is cleared
                // and the other cursors keep their place (a whole-engine restart clears a
                // rank worker once, through its own rank's restart). A replay pending on
                // that rank went with its old publisher.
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
                // No target indexes this rank: skip replay reconnect and advance its cursor.
                cursor.resync_to(seq);
            }
            Admission::Replay { expected } => {
                // A sighting, not a loss: the replay may bring every batch of the gap, so
                // nothing is counted missed at the request. The loss is counted once where
                // it is known: on the unrecovered outcome, or where a pending replay is
                // dropped (`reset_worker` when the resume is refused, `clear_worker` when a
                // publisher starts over or a gap is cleared, on this rank or another).
                let url = state.target_url(worker_url, rank);
                Metrics::record_kv_event_gap(url, "replay_requested", 0);
                return BatchOutcome::Gap {
                    expected,
                    received: seq,
                };
            }
            Admission::Unrecovered { missed, cleared } => {
                let dropped = (cleared && indexed)
                    .then(|| Self::clear_worker(worker_id, indexer, state, rank));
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
            // Another rank's batch: its cursor moved, but its blocks are that rank's
            // cache, not this worker's. Counted, not indexed.
            Metrics::record_kv_event_batch(worker_url, "other_rank");
            return BatchOutcome::Skipped;
        }
        let took = Self::apply_indexed_batch(
            batch, worker_url, worker_id, indexer, state, "stored", "applied",
        );
        let url = state.target_url(worker_url, rank);
        Metrics::record_kv_event_apply(url, took.as_secs_f64());
        BatchOutcome::Applied
    }

    /// A chunk of a relay state snapshot (`KvSnapshotChunk`): the live set the relay
    /// recorded, replacing the worker's state. Chunk 0 clears the worker and every cursor
    /// and counts a `snapshot` resync; every chunk is applied outside the admission rules
    /// and moves its rank's cursor to its stamp, which the relay chose so that live events
    /// continue after the last one. Its blocks are counted under `op="snapshot"` (the
    /// relay's record, not stores the publisher sent) and reach the index-blocks gauge.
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
        // Read once, from the collector's facts: the first chunk's log line and the
        // cursor's mark rest on one answer.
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
        cursor.resync_to(facts.sequence);
        if unknown_before {
            cursor.mark_degraded();
        }
        on_batch(batch);
        // Another rank's chunk takes its share of the snapshot's bookkeeping (the clear
        // above, its rank's cursor, the count below) but none of its blocks.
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

    /// Apply a batch this worker indexes and count it with [`apply_counted`], then set the
    /// worker's index-blocks gauge. Returns how long the apply took; the live stream
    /// publishes it as its pace, a snapshot chunk does not.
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

    /// One rank's publisher lost its history (a restart, or an unreplayable gap too large
    /// to keep). On a shared row (`targets` is `Some`), clears only `rank`'s target, keeps
    /// every other cursor and its pending replay, and returns `0`. On a standalone row,
    /// clears the pooled index state, resets the other ranks' cursors so their next batch
    /// starts fresh, and returns their dropped pending-replay batches to count as missed.
    fn clear_worker(
        worker_id: u32,
        indexer: &KvIndex,
        state: &mut WorkerStreamState,
        rank: i32,
    ) -> u64 {
        if let Some(targets) = &mut state.targets {
            if let Some(t) = targets.get_mut(&rank) {
                apply_cleared(t.worker_id, indexer, &mut t.index);
            }
            return 0;
        }
        apply_cleared(worker_id, indexer, &mut state.index);
        let mut dropped = 0;
        for (other, cursor) in &mut state.ranks {
            if *other != rank {
                dropped += cursor.pending_gap();
                cursor.reset();
            }
        }
        dropped
    }

    /// The server declared its history gone: drop the worker's index state and every
    /// cursor, so the next stream is taken from wherever it starts. A pending replay is lost
    /// with them: the batches it was asked for count as missed, once, beside the resync.
    pub(super) fn reset_worker(
        indexer: &KvIndex,
        worker_id: u32,
        state: &mut WorkerStreamState,
        worker_url: &str,
        reason: ResyncReason,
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
                Metrics::record_kv_event_resync(&t.worker_url, reason.as_str());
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
        Metrics::record_kv_event_resync(worker_url, reason.as_str());
        Metrics::set_kv_event_degraded_ranks(worker_url, 0);
        Metrics::set_kv_index_blocks(worker_url, indexer.worker_block_count(worker_id));
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/policies/kv_index/event_monitor/admission/tests.rs"]
mod tests;
