use std::{
    collections::{hash_map::Entry, HashMap},
    num::NonZeroUsize,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use dashmap::DashMap;
use kv_index::WorkerIdExhausted;
use parking_lot::Mutex;
use rustc_hash::{FxBuildHasher, FxHashSet};
use smg_grand_central::engine::{CacheIndex, PeerGroup};
use smg_grpc_client::common_proto::{kv_cache_event, KvBlocksStored, KvEventBatch};
use smg_worker::{
    identity::{basic::Worker, endpoint::Endpoint},
    kv_events::{
        apply::{
            store_width, stored_tier, tokenful, Admission, GroupsShown, WorkerIndexCounters,
            WorkerIndexState,
        },
        MemberEnroll,
    },
    metrics::writers::Metrics,
};
use tokio::sync::watch;
use tracing::{debug, error, info, warn};

use super::{
    admission::{self, RankTarget, WorkerStreamState},
    port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason, ResyncWatch},
    BlockSizeSource, KvBlockSize, KvEventMonitor,
};
use crate::kv_events::index_backend::{KvIndex, WorkerBlocks};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RowId(u64);

type PendingMember = (String, i32, Arc<dyn Worker>);

enum EngineRow {
    Pending(u64, Vec<PendingMember>),
    Open(RowId),
}

struct Row {
    index: Arc<KvIndex>,
    worker_id: u32,
    worker_url: String,
    engine_key: Option<String>,
    model_id: String,
    state: Mutex<WorkerStreamState>,
    /// Held by `removed_count` from before it sets `state.removed` until its targets are purged, so
    /// a caller that sees `removed` waits here for the purge. Lock order: `purge`, then `state`.
    purge: Mutex<()>,
    refused_members: Mutex<Vec<String>>,
    resync_tx: watch::Sender<u64>,
}

struct ClearRowOnDrop<'a> {
    sink: &'a IndexSink,
    id: RowId,
    engine_key: Option<&'a str>,
}

impl Drop for ClearRowOnDrop<'_> {
    fn drop(&mut self) {
        self.sink.rows.remove(&self.id);
        self.sink.clear_engine_row(self.engine_key, self.id);
    }
}

type PeerGroupsOf = dyn Fn(&dyn Worker) -> Vec<PeerGroup> + Send + Sync;

pub(crate) struct IndexSink {
    rows: DashMap<RowId, Arc<Row>, FxBuildHasher>,
    engine_rows: Mutex<HashMap<String, EngineRow>>,
    next_row: AtomicU64,
    next_pending: AtomicU64,
    block_sizes: Arc<DashMap<String, KvBlockSize>>,
    pub(super) peer_groups: OnceLock<Box<PeerGroupsOf>>,
}

/// Unopened shared-engine reservation; drop clears `EngineRow::Pending` only for a matching id.
pub(super) struct PendingEngine {
    sink: Arc<IndexSink>,
    engine_key: Option<String>,
    id: u64,
}

impl PendingEngine {
    fn take(mut self) -> Option<(String, u64)> {
        self.engine_key.take().map(|key| (key, self.id))
    }
}

impl Drop for PendingEngine {
    fn drop(&mut self) {
        if let Some(engine_key) = self.engine_key.take() {
            self.sink.take_pending(&engine_key, self.id, None);
        }
    }
}

/// Dropped without [`KvEventSink::removed`] (task panicked or aborted), it takes the row's state
/// with it and leaves the worker's blocks in the index.
pub(crate) struct OpenRow {
    sink: Arc<IndexSink>,
    id: RowId,
}

impl OpenRow {
    pub(crate) fn into_feed(self) -> (Arc<Self>, RowId) {
        let id = self.id;
        (Arc::new(self), id)
    }
}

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

    fn take_resync(&self, id: RowId) -> Option<ResyncWatch> {
        self.sink.take_resync(id)
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        self.sink.cursor(id, rank)
    }

    fn removed(&self, id: RowId) {
        self.sink.removed(id);
    }

    fn removed_count(&self, id: RowId) -> usize {
        self.sink.removed_count(id)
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
        let Some(row) = self.sink.row(self.id) else {
            return;
        };
        let mut state = row.state.lock();
        if state.removed {
            return;
        }
        state.removed = true;
        self.sink.rows.remove(&self.id);
        self.sink
            .clear_engine_row(row.engine_key.as_deref(), self.id);
    }
}

fn supersedes(next: KvBlockSize, current: KvBlockSize) -> bool {
    (next.source, next.tokens) > (current.source, current.tokens)
}

#[derive(Default)]
struct MainGroups {
    low: u64,
    high: Option<FxHashSet<u32>>,
}

impl MainGroups {
    fn insert(&mut self, group: u32) {
        if group < 64 {
            self.low |= 1u64 << group;
        } else {
            self.high.get_or_insert_with(Default::default).insert(group);
        }
    }

    fn contains(&self, group: u32) -> bool {
        if group < 64 {
            (self.low & (1u64 << group)) != 0
        } else {
            self.high.as_ref().is_some_and(|set| set.contains(&group))
        }
    }
}

/// Batch-level classification used only for unindexed `other_rank` batches that have no
/// `WorkerIndexState` on this row; indexed batches read directly from `WorkerIndexState`.
fn batch_store_source(
    shown: &mut GroupsShown,
    stored: &KvBlocksStored,
    confirmed_main: &MainGroups,
) -> Option<BlockSizeSource> {
    if !tokenful(stored) || stored_tier(stored).is_none() {
        return None;
    }
    match shown.admit(
        stored.kv_cache_spec_kind.as_deref(),
        stored.group_idx,
        true,
        stored.locality,
        stored.ownership.as_deref(),
    ) {
        Admission::Main => match (stored.kv_cache_spec_kind.as_deref(), stored.group_idx) {
            (None, Some(group)) if !confirmed_main.contains(group) => Some(BlockSizeSource::Signal),
            _ => Some(BlockSizeSource::Main),
        },
        Admission::MainSignal | Admission::MainAndGroup(_) => Some(BlockSizeSource::Signal),
        _ => None,
    }
}

impl KvEventMonitor {
    fn record_block_size(
        block_sizes: &DashMap<String, KvBlockSize>,
        model_id: &str,
        width: u32,
        source: BlockSizeSource,
    ) {
        let Ok(tokens) = usize::try_from(width) else {
            return;
        };
        let next = KvBlockSize { tokens, source };
        if block_sizes
            .get(model_id)
            .is_some_and(|size| !supersedes(next, *size))
        {
            return;
        }
        let mut entry = block_sizes
            .entry(model_id.to_string())
            .or_insert(KvBlockSize {
                tokens: 0,
                source: BlockSizeSource::Seed,
            });
        if !supersedes(next, *entry) {
            return;
        }
        let previous = NonZeroUsize::new(entry.tokens).map(NonZeroUsize::get);
        *entry = next;
        Metrics::set_kv_block_size(model_id, tokens);
        info!(
            model_id = %model_id,
            block_size = tokens,
            previous,
            "Learned block_size from KV event"
        );
    }

    fn learn_from_worker_state(
        block_sizes: &DashMap<String, KvBlockSize>,
        model_id: &str,
        state: &WorkerIndexState<WorkerBlocks>,
    ) {
        if let Some(width) = state.main_block_of_record() {
            Self::record_block_size(block_sizes, model_id, width, BlockSizeSource::Main);
        } else if let Some(width) = state.block_of_record() {
            Self::record_block_size(block_sizes, model_id, width, BlockSizeSource::Signal);
        }
    }

    pub(super) fn learn_block_size(
        block_sizes: &DashMap<String, KvBlockSize>,
        model_id: &str,
        batch: &KvEventBatch,
    ) {
        let mut shown = GroupsShown::default();
        shown.show_batch(&batch.events);
        let mut confirmed_main = MainGroups::default();
        for event in &batch.events {
            let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
                continue;
            };
            if let (Some(kind), Some(group)) =
                (stored.kv_cache_spec_kind.as_deref(), stored.group_idx)
            {
                if GroupsShown::default().admit(
                    Some(kind),
                    Some(group),
                    true,
                    stored.locality,
                    stored.ownership.as_deref(),
                ) == Admission::Main
                {
                    confirmed_main.insert(group);
                }
            }
        }
        for event in &batch.events {
            let Some(kv_cache_event::Data::Stored(stored)) = &event.data else {
                continue;
            };
            let Some(width) = store_width(stored) else {
                continue;
            };
            let Some(source) = batch_store_source(&mut shown, stored, &confirmed_main) else {
                continue;
            };
            Self::record_block_size(block_sizes, model_id, width, source);
        }
    }
}

impl IndexSink {
    pub(super) fn new(block_sizes: Arc<DashMap<String, KvBlockSize>>) -> Self {
        Self {
            rows: DashMap::with_hasher(FxBuildHasher),
            engine_rows: Mutex::new(HashMap::new()),
            next_row: AtomicU64::new(0),
            next_pending: AtomicU64::new(0),
            block_sizes,
            peer_groups: OnceLock::new(),
        }
    }

    /// Puts `worker`, if `index` numbers it, into the peer groups that the spec in force answers.
    pub(super) fn join_peers(&self, index: &KvIndex, worker: &dyn Worker) {
        if let Some((peers, groups_of)) = index.peers().zip(self.peer_groups.get()) {
            let number = || index.worker_id(worker.url());
            peers.join(worker, number, || groups_of(worker));
        }
    }

    #[must_use]
    pub(super) fn prepare_engine(self: &Arc<Self>, engine_key: &str) -> PendingEngine {
        let id = self.next_pending.fetch_add(1, Ordering::Relaxed);
        let mut engine_rows = self.engine_rows.lock();
        match engine_rows.entry(engine_key.to_string()) {
            Entry::Occupied(mut occupied) => match occupied.get_mut() {
                EngineRow::Pending(prev_id, _) => *prev_id = id,
                EngineRow::Open(row_id) => {
                    warn!(
                        engine = %Endpoint::redacted_str(engine_key),
                        ?row_id,
                        "Overwriting open engine row with pending reservation"
                    );
                    *occupied.get_mut() = EngineRow::Pending(id, Vec::new());
                }
            },
            Entry::Vacant(vacant) => {
                vacant.insert(EngineRow::Pending(id, Vec::new()));
            }
        }
        PendingEngine {
            sink: Arc::clone(self),
            engine_key: Some(engine_key.to_string()),
            id,
        }
    }

    fn clear_engine_row(&self, engine_key: Option<&str>, id: RowId) {
        let Some(engine_key) = engine_key else { return };
        let mut engine_rows = self.engine_rows.lock();
        if matches!(engine_rows.get(engine_key), Some(EngineRow::Open(open)) if *open == id) {
            engine_rows.remove(engine_key);
        }
    }

    /// Removes matching `Pending` when `promote_to` is `None`, or promotes it to `Open(row_id)`.
    fn take_pending(
        &self,
        engine_key: &str,
        pending_id: u64,
        promote_to: Option<RowId>,
    ) -> Option<Vec<PendingMember>> {
        let mut engine_rows = self.engine_rows.lock();
        if !matches!(
            engine_rows.get(engine_key),
            Some(EngineRow::Pending(id, _)) if *id == pending_id
        ) {
            return None;
        }
        let prev = match promote_to {
            Some(row_id) => engine_rows.insert(engine_key.to_string(), EngineRow::Open(row_id)),
            None => engine_rows.remove(engine_key),
        };
        match prev {
            Some(EngineRow::Pending(_, members)) => Some(members),
            _ => None,
        }
    }

    pub(super) fn open_with_worker(
        self: &Arc<Self>,
        index: Arc<KvIndex>,
        model_id: &str,
        worker_url: &str,
        rank: Option<usize>,
        worker: Arc<dyn Worker>,
        pending: Option<PendingEngine>,
    ) -> Result<OpenRow, WorkerIdExhausted> {
        debug_assert!(pending.as_ref().is_none_or(|p| Arc::ptr_eq(&p.sink, self)));
        let worker_id = match index.intern_worker(worker_url) {
            Ok(id) => id,
            Err(error) => {
                if let Some((engine, id)) = pending.and_then(PendingEngine::take) {
                    for (url, _, _worker) in
                        self.take_pending(&engine, id, None).into_iter().flatten()
                    {
                        warn!(worker_url = %Endpoint::redacted_str(&url), engine = %Endpoint::redacted_str(&engine), %error, "Dropping queued KV-event member: carrier intern failed");
                        Metrics::record_kv_event_subscription_failure(&url, "intern_failed");
                    }
                }
                return Err(error);
            }
        };
        self.join_peers(&index, worker.as_ref());
        let mut state = WorkerStreamState::of_rank(rank);
        if let Some(dp_rank) = state.rank.filter(|_| pending.is_some()) {
            state.targets = Some(HashMap::from([(
                dp_rank,
                RankTarget {
                    worker_id,
                    worker_url: worker_url.to_string(),
                    worker,
                    index: WorkerIndexState::default(),
                },
            )]));
        } else {
            state.worker = Some(worker);
        }
        let (engine_key, pending_id) = pending
            .filter(|_| state.targets.is_some())
            .and_then(PendingEngine::take)
            .unzip();
        let id = RowId(self.next_row.fetch_add(1, Ordering::Relaxed));
        let row = Arc::new(Row {
            index,
            worker_id,
            worker_url: worker_url.to_string(),
            engine_key,
            model_id: model_id.to_string(),
            state: Mutex::new(state),
            purge: Mutex::new(()),
            refused_members: Mutex::new(Vec::new()),
            resync_tx: watch::channel(0).0,
        });
        let mut replaced = Vec::new();
        if let (Some(engine_key), Some(pending_id)) = (row.engine_key.as_deref(), pending_id) {
            // Hold row.state across publishing Open(id) so a concurrent remove_member waits.
            let mut state = row.state.lock();
            self.rows.insert(id, Arc::clone(&row));
            if let Some(members) = self.take_pending(engine_key, pending_id, Some(id)) {
                for (url, member_rank, member_worker) in members {
                    let (outcome, old) =
                        self.attach_target(&row, &mut state, &url, member_rank, member_worker);
                    if outcome == MemberEnroll::Full {
                        row.refused_members.lock().push(url);
                    }
                    if let Some(old) = old {
                        replaced.push(old);
                    }
                }
            } else {
                state.worker = state
                    .targets
                    .take()
                    .and_then(|mut t| state.rank.and_then(|r| t.remove(&r)))
                    .map(|t| t.worker);
                warn!(
                    worker_url = %Endpoint::redacted_str(worker_url),
                    engine = %Endpoint::redacted_str(engine_key),
                    "Shared engine reservation superseded before open; opening standalone row"
                );
            }
        } else {
            self.rows.insert(id, Arc::clone(&row));
        }
        for old in replaced {
            Self::purge_target(&row.index, old);
        }
        Ok(OpenRow {
            sink: Arc::clone(self),
            id,
        })
    }

    fn attach_target(
        &self,
        row: &Row,
        state: &mut WorkerStreamState,
        worker_url: &str,
        dp_rank: i32,
        worker: Arc<dyn Worker>,
    ) -> (MemberEnroll, Option<RankTarget>) {
        let Some(targets) = &mut state.targets else {
            return (MemberEnroll::Unavailable, None);
        };
        if let Some(existing) = targets
            .get_mut(&dp_rank)
            .filter(|e| e.worker_url == worker_url)
        {
            self.join_peers(&row.index, worker.as_ref());
            existing.worker = worker;
            return (MemberEnroll::Attached, None);
        }
        let Ok(worker_id) = row.index.intern_worker(worker_url).inspect_err(|error| {
            error!(worker_url = %Endpoint::redacted_str(worker_url), %error, "Failed to intern KV-event member");
            Metrics::record_kv_event_subscription_failure(worker_url, "intern_failed");
        }) else {
            return (MemberEnroll::Full, None);
        };
        self.join_peers(&row.index, worker.as_ref());
        let seen = state.ranks.contains_key(&dp_rank);
        let old = targets.insert(
            dp_rank,
            RankTarget {
                worker_id,
                worker_url: worker_url.to_string(),
                worker,
                index: WorkerIndexState::default(),
            },
        );
        if seen {
            row.resync_tx.send_modify(|rev| *rev = rev.wrapping_add(1));
        }
        (MemberEnroll::Attached, old)
    }

    pub(super) fn enroll_member_with_worker(
        &self,
        engine_key: &str,
        worker_url: &str,
        rank: Option<usize>,
        worker: Arc<dyn Worker>,
    ) -> MemberEnroll {
        let Some(dp_rank) = rank.and_then(|r| u16::try_from(r).ok()).map(i32::from) else {
            warn!(worker_url = %Endpoint::redacted_str(worker_url), ?rank, "Ignoring KV-event member: missing or out-of-range DP rank");
            return MemberEnroll::Unavailable;
        };
        let open_id = match self.engine_rows.lock().get_mut(engine_key) {
            Some(EngineRow::Pending(_, members)) => {
                if let Some((_, _, slot)) = members.iter_mut().find(|(url, _, _)| url == worker_url)
                {
                    *slot = worker;
                } else {
                    members.push((worker_url.to_string(), dp_rank, worker));
                }
                return MemberEnroll::Attached;
            }
            Some(EngineRow::Open(id)) => Some(*id),
            None => None,
        };
        let Some(row) = open_id.and_then(|id| self.row(id)) else {
            warn!(engine = %Endpoint::redacted_str(engine_key), worker_url = %Endpoint::redacted_str(worker_url), "Cannot attach KV-event member: engine row unavailable");
            return MemberEnroll::Unavailable;
        };
        let (outcome, replaced) =
            self.attach_target(&row, &mut row.state.lock(), worker_url, dp_rank, worker);
        if outcome == MemberEnroll::Attached {
            row.refused_members.lock().retain(|u| u != worker_url);
        }
        if let Some(old) = replaced {
            Self::purge_target(&row.index, old);
        }
        outcome
    }

    #[cfg(test)]
    pub(super) fn resync_requested(&self, id: RowId) -> u64 {
        self.row(id).map_or(0, |row| *row.resync_tx.borrow())
    }

    /// Drains queued members refused for capacity when `engine_key`'s carrier opened; a failed
    /// carrier open drops the pending entry, so callers re-enroll members after reopen.
    pub(super) fn take_refused_members(&self, engine_key: &str) -> Vec<String> {
        let open_id = match self.engine_rows.lock().get(engine_key) {
            Some(EngineRow::Open(id)) => *id,
            _ => return Vec::new(),
        };
        self.row(open_id)
            .map(|row| std::mem::take(&mut *row.refused_members.lock()))
            .unwrap_or_default()
    }

    #[cfg(test)]
    pub(super) fn remove_member(&self, engine_key: &str, worker_url: &str) {
        let _ = self.remove_member_count(engine_key, worker_url);
    }

    pub(super) fn remove_member_count(&self, engine_key: &str, worker_url: &str) -> usize {
        let open_id = match self.engine_rows.lock().get_mut(engine_key) {
            Some(EngineRow::Pending(_, members)) => {
                members.retain(|(url, _, _)| url != worker_url);
                return 0;
            }
            Some(EngineRow::Open(id)) => *id,
            None => return 0,
        };
        let Some(row) = self.row(open_id) else {
            return 0;
        };
        let removed = {
            let mut guard = row.state.lock();
            if guard.removed {
                drop(guard);
                drop(row.purge.lock());
                return 0;
            }
            let WorkerStreamState { ranks, targets, .. } = &mut *guard;
            targets.as_mut().and_then(|targets| {
                let rank = targets
                    .iter()
                    .find_map(|(&r, t)| (t.worker_url == worker_url).then_some(r))?;
                if let Some(cursor) = ranks.get_mut(&rank) {
                    cursor.clear_pending_replay();
                }
                targets.remove(&rank)
            })
        };
        row.refused_members.lock().retain(|u| u != worker_url);
        if let Some(t) = removed {
            Self::purge_target(&row.index, t);
            return 1;
        }
        0
    }

    fn purge_target(index: &KvIndex, target: RankTarget) {
        let _worker = target.worker;
        Self::purge_worker(index, target.worker_id, &target.worker_url, target.index);
    }

    fn purge_worker(
        index: &KvIndex,
        worker_id: u32,
        worker_url: &str,
        state: WorkerIndexState<WorkerBlocks>,
    ) {
        if state.counters != WorkerIndexCounters::default() {
            debug!(worker_id, counters = ?state.counters, "KV events the index did not take as is");
        }
        index.remove_worker(worker_id, state.blocks);
        Metrics::set_kv_index_blocks(worker_url, 0);
        Metrics::set_kv_event_degraded_ranks(worker_url, 0);
    }

    fn row(&self, id: RowId) -> Option<Arc<Row>> {
        self.rows.get(&id).map(|row| Arc::clone(row.value()))
    }
}

impl KvEventSink for IndexSink {
    type Batch = KvEventBatch;
    type Id = RowId;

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
        if state.removed {
            return BatchOutcome::Skipped;
        }
        let mut taken = false;
        let mut on_taken = |_batch: &KvEventBatch| {
            taken = true;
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
        if outcome == admission::BatchOutcome::Applied {
            if let Some(worker_index) = state.index_for(batch.dp_rank.unwrap_or(0)) {
                KvEventMonitor::learn_from_worker_state(
                    &self.block_sizes,
                    &row.model_id,
                    worker_index,
                );
            }
        } else if taken {
            KvEventMonitor::learn_block_size(&self.block_sizes, &row.model_id, batch);
        }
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
            let mut state = row.state.lock();
            if !state.removed {
                state.reconnected();
            }
        }
    }

    fn resync(&self, id: RowId, rank: Option<u16>, reason: ResyncReason) {
        if reason == ResyncReason::Snapshot {
            // A snapshot's start changes nothing here: its first chunk's own batch clears the
            // worker and counts the resync.
            return;
        }
        let Some(row) = self.row(id) else {
            return;
        };
        let mut state = row.state.lock();
        if state.removed {
            return;
        }
        if let (Some(asked), Some(mine)) = (rank, state.rank) {
            let asked = i32::from(asked);
            if state
                .targets
                .as_ref()
                .map_or(asked != mine, |t| !t.contains_key(&asked))
            {
                return;
            }
        }
        if reason == ResyncReason::SnapshotAbandoned {
            // The cursors start over so the next subscription asks from zero; the blocks stay until
            // the next snapshot's first chunk clears them, and no resync is counted.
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

    fn take_resync(&self, id: RowId) -> Option<ResyncWatch> {
        let row = self.row(id)?;
        let mut state = row.state.lock();
        if state.removed {
            return None;
        }
        let target_count = state.targets.as_ref()?.len();
        let requested = *row.resync_tx.borrow();
        let resynced = state.resync_applied != requested;
        if resynced {
            state.resync_applied = requested;
            info!(
                worker_url = %Endpoint::redacted_str(&row.worker_url),
                model_id = %row.model_id,
                targets = target_count,
                revision = requested,
                "Applying in-place KV event row resync"
            );
            KvEventMonitor::reset_worker_in_place(
                &row.index,
                row.worker_id,
                &mut state,
                &row.worker_url,
            );
        }
        Some(ResyncWatch {
            changes: row.resync_tx.subscribe(),
            applied: state.resync_applied,
            resynced,
        })
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        let row = self.row(id)?;
        let state = row.state.lock();
        if state.removed {
            return None;
        }
        let cursor = state.ranks.get(&i32::from(rank))?;
        Some(KvCursor {
            applied: cursor.resume_from(),
            publisher_incarnation: cursor.incarnation(),
            replay_pending: cursor.pending_gap() > 0,
            degraded: cursor.is_degraded(),
        })
    }

    /// The caller runs this off the async runtime: the worker's blocks leave
    /// the index inside the call.
    fn removed(&self, id: RowId) {
        let _ = self.removed_count(id);
    }

    fn removed_count(&self, id: RowId) -> usize {
        let Some(row) = self.row(id) else {
            return 0;
        };
        let _purge = row.purge.lock();
        let state = {
            let mut guard = row.state.lock();
            if guard.removed {
                return 0;
            }
            let taken = std::mem::take(&mut *guard);
            guard.removed = true;
            taken
        };
        let _clear = ClearRowOnDrop {
            sink: self,
            id,
            engine_key: row.engine_key.as_deref(),
        };
        row.refused_members.lock().clear();
        if let Some(targets) = state.targets {
            let count = targets.len();
            for t in targets.into_values() {
                Self::purge_target(&row.index, t);
            }
            count
        } else {
            let _worker = state.worker;
            Self::purge_worker(&row.index, row.worker_id, &row.worker_url, state.index);
            1
        }
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.block_sizes
            .get(model)
            .and_then(|size| u32::try_from(size.tokens).ok())
    }

    fn set_block_size(&self, model: &str, size: u32) {
        let known = self
            .block_sizes
            .entry(model.to_string())
            .or_insert(KvBlockSize {
                tokens: usize::try_from(size).unwrap_or(usize::MAX),
                source: BlockSizeSource::Seed,
            });
        // Under the entry's lock, as the learn site writes it, so a size a stream learns
        // meanwhile is not overwritten on the gauge by the seed.
        Metrics::set_kv_block_size(model, known.tokens);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/kv_events/event_monitor/index_sink/tests.rs"]
mod tests;
