//! The index sink: the KV event port over each model's [`KvIndex`]. It holds
//! what a worker's subscription task held as a local before the port stood
//! between the two: the worker's stream state (the admission cursor of each
//! rank over the worker's index state), found by the row's id on every call
//! and gone when the worker is removed.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use dashmap::DashMap;
use kv_index::WorkerIdExhausted;
use parking_lot::Mutex;
use rustc_hash::FxBuildHasher;
use smg_grpc_client::common_proto::{kv_cache_event, KvEventBatch};
use smg_worker::{
    identity::endpoint::Endpoint,
    kv_events::apply::{store_width, WorkerIndexCounters, WorkerIndexState},
    metrics::writers::Metrics,
};
use tracing::{debug, error, info, warn};

use super::{
    admission::{self, RankTarget, WorkerStreamState},
    port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
    KvBlockSize, KvEventMonitor,
};
use crate::policies::kv_index::index_backend::{KvIndex, WorkerBlocks};

/// The sink's name for one engine's row: made at [`IndexSink::open_engine`] and
/// given back by the collector on every call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RowId(u64);

/// Per-engine row state: queued sibling members before open, or the active [`RowId`].
enum EngineRow {
    Pending(Vec<(String, Option<usize>)>),
    Open(RowId),
}

/// What the sink keeps for one worker: where its blocks go, and the state of
/// its stream.
struct Row {
    index: Arc<KvIndex>,
    /// The worker's id in `index`.
    worker_id: u32,
    worker_url: String,
    engine_key: String,
    model_id: String,
    /// Locked for one call by the stream task, or briefly by member attach/remove.
    state: Mutex<WorkerStreamState>,
}

/// The sink of every events subscription of one monitor.
pub(crate) struct IndexSink {
    /// The rows by id, read on every call: the ids are the sink's own
    /// counter, so the map takes the cheap hasher.
    rows: DashMap<RowId, Arc<Row>, FxBuildHasher>,
    engine_rows: Mutex<HashMap<String, EngineRow>>,
    next_row: AtomicU64,
    /// The monitor's block sizes by model, which a stored block confirms.
    block_sizes: Arc<DashMap<String, KvBlockSize>>,
}

/// A row for the length of one subscription, and the sink its collector
/// feeds: the collector holds the row and hands it to the job that says the
/// worker left, so a task aborted while that job is pending takes nothing
/// from under it. Dropped without [`KvEventSink::removed`] (the task
/// panicked, or was aborted ahead of that job), it takes the row's state
/// with it, as the task's local went, and leaves the worker's blocks in the
/// index, as they stayed.
pub(crate) struct OpenRow {
    sink: Arc<IndexSink>,
    id: RowId,
}

impl OpenRow {
    /// The row as its collector holds it, with the row's id.
    pub(crate) fn into_feed(self) -> (Arc<Self>, RowId) {
        let id = self.id;
        (Arc::new(self), id)
    }
}

/// Every call goes to the sink the row stands in.
impl KvEventSink for OpenRow {
    type Batch = KvEventBatch;
    type Id = RowId;

    fn admit(&self, id: RowId, rank: u16, facts: BatchFacts, batch: &KvEventBatch) -> BatchOutcome {
        self.sink.admit(id, rank, facts, batch)
    }

    fn reconnected(&self, id: RowId) {
        self.sink.reconnected(id);
    }

    fn resync(&self, id: RowId, rank: Option<u16>, reason: ResyncReason) {
        self.sink.resync(id, rank, reason);
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        self.sink.cursor(id, rank)
    }

    fn removed(&self, id: RowId) {
        self.sink.removed(id);
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.sink.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.sink.set_block_size(model, size);
    }
}

impl Drop for OpenRow {
    fn drop(&mut self) {
        if let Some((_, row)) = self.sink.rows.remove(&self.id) {
            self.sink.clear_engine_row(&row.engine_key, self.id);
        }
    }
}

impl KvEventMonitor {
    /// Learn the model's `block_size` from the stored blocks of a batch.
    ///
    /// The first stored block replaces a provisional size (a `WorkerSpec`
    /// seed): the event stream reflects the backend's actual page size.
    /// After that a block only raises the size. Hybrid engines publish,
    /// beside their full blocks, partial entries at their hash granularity
    /// (a fraction of the block, for a prefix boundary a later request can
    /// resume at); a request chunked at that size would never match a full
    /// block, so a smaller block never lowers the size of record.
    /// `CacheAwarePolicy` uses the size to chunk request tokens into blocks
    /// for overlap scoring.
    pub(super) fn learn_block_size(
        block_sizes: &DashMap<String, KvBlockSize>,
        model_id: &str,
        batch: &KvEventBatch,
    ) {
        for event in &batch.events {
            let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
                continue;
            };
            let Some(tokens) = store_width(stored).and_then(|width| usize::try_from(width).ok())
            else {
                continue;
            };
            // The common case, a block of the size of record, costs one shared
            // read; the write lock is taken only to change the size.
            if block_sizes
                .get(model_id)
                .is_some_and(|size| size.from_events && tokens <= size.tokens)
            {
                continue;
            }
            let mut entry = block_sizes
                .entry(model_id.to_string())
                .or_insert(KvBlockSize {
                    tokens: 0,
                    from_events: false,
                });
            if entry.from_events && tokens <= entry.tokens {
                continue;
            }
            let previous = (entry.tokens > 0).then_some(entry.tokens);
            *entry = KvBlockSize {
                tokens,
                from_events: true,
            };
            Metrics::set_kv_block_size(model_id, tokens);
            info!(
                model_id = %model_id,
                block_size = tokens,
                previous,
                "Learned block_size from KV event"
            );
        }
    }
}

impl IndexSink {
    /// A sink with no row, over the monitor's block sizes.
    pub(super) fn new(block_sizes: Arc<DashMap<String, KvBlockSize>>) -> Self {
        Self {
            rows: DashMap::with_hasher(FxBuildHasher),
            engine_rows: Mutex::new(HashMap::new()),
            next_row: AtomicU64::new(0),
            block_sizes,
        }
    }

    pub(super) fn prepare_engine(&self, engine_key: &str) {
        self.engine_rows
            .lock()
            .insert(engine_key.to_string(), EngineRow::Pending(Vec::new()));
    }

    fn clear_engine_row(&self, engine_key: &str, id: RowId) {
        let mut engine_rows = self.engine_rows.lock();
        if matches!(engine_rows.get(engine_key), Some(EngineRow::Open(open)) if *open == id) {
            engine_rows.remove(engine_key);
        }
    }

    /// Intern the worker in its model's `index` and open a row with nothing
    /// in it: no cursor, no block. `rank` is the rank the worker stands for,
    /// `None` for its whole engine.
    #[cfg(test)]
    pub(super) fn open(
        self: &Arc<Self>,
        index: Arc<KvIndex>,
        model_id: &str,
        worker_url: &str,
        rank: Option<usize>,
    ) -> Result<OpenRow, WorkerIdExhausted> {
        self.open_engine(index, model_id, worker_url, worker_url, rank)
    }

    /// Intern the carrier and any pre-enrolled sibling ranks of `engine_key`.
    pub(super) fn open_engine(
        self: &Arc<Self>,
        index: Arc<KvIndex>,
        model_id: &str,
        engine_key: &str,
        worker_url: &str,
        rank: Option<usize>,
    ) -> Result<OpenRow, WorkerIdExhausted> {
        let worker_id = match index.intern_worker(worker_url) {
            Ok(id) => id,
            Err(err) => {
                let dropped = {
                    let mut engine_rows = self.engine_rows.lock();
                    if matches!(engine_rows.get(engine_key), Some(EngineRow::Pending(_))) {
                        match engine_rows.remove(engine_key) {
                            Some(EngineRow::Pending(members)) => members,
                            _ => Vec::new(),
                        }
                    } else {
                        Vec::new()
                    }
                };
                for (member_url, _) in dropped {
                    warn!(
                        worker_url = %Endpoint::redacted_str(&member_url),
                        engine = %Endpoint::redacted_str(engine_key),
                        error = %err,
                        "Dropping queued KV-event member because carrier failed to intern"
                    );
                    Metrics::record_kv_event_subscription_failure(&member_url, "intern_failed");
                }
                return Err(err);
            }
        };
        let id = RowId(self.next_row.fetch_add(1, Ordering::Relaxed));
        let row = Arc::new(Row {
            index,
            worker_id,
            worker_url: worker_url.to_string(),
            engine_key: engine_key.to_string(),
            model_id: model_id.to_string(),
            state: Mutex::new(WorkerStreamState::of_rank(rank)),
        });
        // Hold row.state across publishing Open(id) so a concurrent remove_member
        // waits until queued pending members are attached instead of missing them.
        let mut state = row.state.lock();
        self.rows.insert(id, Arc::clone(&row));
        let pending = match self
            .engine_rows
            .lock()
            .insert(engine_key.to_string(), EngineRow::Open(id))
        {
            Some(EngineRow::Pending(members)) => members,
            _ => Vec::new(),
        };
        for (url, member_rank) in pending {
            Self::attach_target(&row, &mut state, &url, member_rank);
        }
        drop(state);
        Ok(OpenRow {
            sink: Arc::clone(self),
            id,
        })
    }

    fn attach_target(
        row: &Row,
        state: &mut WorkerStreamState,
        worker_url: &str,
        rank: Option<usize>,
    ) -> bool {
        let Some(dp_rank) = rank.and_then(|r| i32::try_from(r).ok()) else {
            warn!(
                worker_url = %Endpoint::redacted_str(worker_url),
                ?rank,
                "Cannot attach KV-event member without a valid DP rank"
            );
            return false;
        };
        if row.worker_url == worker_url
            || state
                .extra_ranks
                .get(&dp_rank)
                .is_some_and(|existing| existing.worker_url == worker_url)
        {
            return false;
        }
        let already_seen = state.ranks.contains_key(&dp_rank) || state.saw_unranked;
        match row.index.intern_worker(worker_url) {
            Ok(worker_id) => {
                state.extra_ranks.insert(
                    dp_rank,
                    RankTarget {
                        worker_id,
                        worker_url: worker_url.to_string(),
                        index: WorkerIndexState::default(),
                    },
                );
                already_seen
            }
            Err(e) => {
                error!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    error = %e,
                    "Failed to intern worker; KV events from this worker will \
                     not feed cache-aware routing"
                );
                Metrics::record_kv_event_subscription_failure(worker_url, "intern_failed");
                false
            }
        }
    }

    /// Attach a sibling rank worker; returns `true` if batches for this rank
    /// already arrived on the open stream before it joined.
    pub(super) fn enroll_member(
        &self,
        engine_key: &str,
        worker_url: &str,
        rank: Option<usize>,
    ) -> bool {
        let open_id = match self.engine_rows.lock().get_mut(engine_key) {
            Some(EngineRow::Pending(members)) => {
                if !members.iter().any(|(url, _)| url == worker_url) {
                    members.push((worker_url.to_string(), rank));
                }
                return false;
            }
            Some(EngineRow::Open(id)) => *id,
            None => {
                warn!(
                    engine = %Endpoint::redacted_str(engine_key),
                    worker_url = %Endpoint::redacted_str(worker_url),
                    "Cannot attach KV-event member: engine row not found"
                );
                return false;
            }
        };
        let Some(row) = self.row(open_id) else {
            warn!(
                engine = %Endpoint::redacted_str(engine_key),
                worker_url = %Endpoint::redacted_str(worker_url),
                "Cannot attach KV-event member: engine row already closed"
            );
            return false;
        };
        let mut state = row.state.lock();
        Self::attach_target(&row, &mut state, worker_url, rank)
    }

    /// Detach one non-carrier rank worker and purge its blocks from `KvIndex`.
    pub(super) fn remove_member(&self, engine_key: &str, worker_url: &str) {
        let open_id = match self.engine_rows.lock().get_mut(engine_key) {
            Some(EngineRow::Pending(members)) => {
                members.retain(|(url, _)| url != worker_url);
                return;
            }
            Some(EngineRow::Open(id)) => *id,
            None => return,
        };
        let Some(row) = self.row(open_id) else {
            return;
        };
        let removed = {
            let mut state = row.state.lock();
            let rank = state
                .extra_ranks
                .iter()
                .find_map(|(&r, target)| (target.worker_url == worker_url).then_some(r));
            rank.and_then(|r| {
                state.ranks.remove(&r);
                state.extra_ranks.remove(&r)
            })
        };
        if let Some(target) = removed {
            Self::purge_worker(
                &row.index,
                target.worker_id,
                &target.worker_url,
                target.index,
            );
        }
    }

    fn purge_worker(
        index: &KvIndex,
        worker_id: u32,
        worker_url: &str,
        state: WorkerIndexState<WorkerBlocks>,
    ) {
        let WorkerIndexState {
            blocks, counters, ..
        } = state;
        if counters != WorkerIndexCounters::default() {
            debug!(
                worker_id,
                ?counters,
                "KV events the index did not take as is"
            );
        }
        index.remove_worker(worker_id, blocks);
        Metrics::set_kv_index_blocks(worker_url, 0);
    }

    /// The row under `id`, held past the map's own lock.
    fn row(&self, id: RowId) -> Option<Arc<Row>> {
        self.rows.get(&id).map(|row| Arc::clone(row.value()))
    }
}

impl KvEventSink for IndexSink {
    type Batch = KvEventBatch;
    type Id = RowId;

    /// `rank` is not read: the batch is the wire message and names its own
    /// rank, or none, and the row's cursors are keyed by that.
    fn admit(
        &self,
        id: RowId,
        _rank: u16,
        facts: BatchFacts,
        batch: &KvEventBatch,
    ) -> BatchOutcome {
        let Some(row) = self.row(id) else {
            return BatchOutcome::Skipped;
        };
        let mut state = row.state.lock();
        // The admission calls this once the cursor took the batch, before
        // the batch is applied: a stored block of it confirms the model's
        // block size there.
        let mut taken = false;
        let mut on_taken = |batch: &KvEventBatch| {
            taken = true;
            KvEventMonitor::learn_block_size(&self.block_sizes, &row.model_id, batch);
        };
        let outcome = KvEventMonitor::admit_batch(
            batch,
            facts,
            &row.worker_url,
            row.worker_id,
            &row.index,
            &mut state,
            &mut on_taken,
        );
        match outcome {
            admission::BatchOutcome::Gap { expected, received } => {
                BatchOutcome::Gap { expected, received }
            }
            _ if taken => BatchOutcome::Applied,
            _ => BatchOutcome::Skipped,
        }
    }

    fn reconnected(&self, id: RowId) {
        if let Some(row) = self.row(id) {
            row.state.lock().reconnected();
        }
    }

    fn resync(&self, id: RowId, rank: Option<u16>, reason: ResyncReason) {
        if reason == ResyncReason::Snapshot {
            // A snapshot's start, said ahead of its first chunk. This sink
            // reads the start in that chunk's own batch, where it clears the
            // worker and counts the resync: the word ahead changes nothing.
            return;
        }
        let Some(row) = self.row(id) else {
            return;
        };
        let mut state = row.state.lock();
        if let (Some(asked), Some(mine)) = (rank, state.rank) {
            let asked_rank = i32::from(asked);
            if asked_rank != mine && !state.extra_ranks.contains_key(&asked_rank) {
                return;
            }
        }
        if reason == ResyncReason::SnapshotAbandoned {
            // The snapshot stream cannot be trusted: the cursors start over,
            // so the next subscription asks from zero, and the blocks stay
            // until the next snapshot's first chunk clears them. No resync is
            // counted for it.
            state.abandon_snapshot();
            return;
        }
        KvEventMonitor::reset_worker(
            &row.index,
            row.worker_id,
            &mut state,
            &row.worker_url,
            reason,
        );
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        let row = self.row(id)?;
        let state = row.state.lock();
        let cursor = state.ranks.get(&i32::from(rank))?;
        Some(KvCursor {
            applied: cursor.resume_from(),
            replay_pending: cursor.pending_gap() > 0,
            degraded: cursor.is_degraded(),
        })
    }

    /// The caller runs this off the async runtime: the worker's blocks leave
    /// the index inside the call.
    fn removed(&self, id: RowId) {
        let Some((_, row)) = self.rows.remove(&id) else {
            return;
        };
        self.clear_engine_row(&row.engine_key, id);
        let state = std::mem::take(&mut *row.state.lock());
        Self::purge_worker(&row.index, row.worker_id, &row.worker_url, state.index);
        for (_, target) in state.extra_ranks {
            Self::purge_worker(
                &row.index,
                target.worker_id,
                &target.worker_url,
                target.index,
            );
        }
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.block_sizes
            .get(model)
            .and_then(|size| u32::try_from(size.tokens).ok())
    }

    /// A registration's size stands only where none is known: the first
    /// stored block replaces it, and it never replaces a size the events
    /// named.
    fn set_block_size(&self, model: &str, size: u32) {
        let known = self
            .block_sizes
            .entry(model.to_string())
            .or_insert(KvBlockSize {
                tokens: usize::try_from(size).unwrap_or(usize::MAX),
                from_events: false,
            });
        // Under the entry's lock, as the learn site writes it, so a size a
        // stream learns meanwhile is not overwritten on the gauge by the
        // seed.
        Metrics::set_kv_block_size(model, known.tokens);
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/policies/kv_index/event_monitor/index_sink/tests.rs"]
mod tests;
