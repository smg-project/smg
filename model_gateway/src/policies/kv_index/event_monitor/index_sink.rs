use std::{
    collections::{hash_map::Entry, HashMap},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use dashmap::DashMap;
use kv_index::WorkerIdExhausted;
use parking_lot::Mutex;
use rustc_hash::FxBuildHasher;
use smg_grpc_client::common_proto::{self, kv_cache_event, KvCacheEvent, KvEventBatch};
use smg_worker::{
    identity::endpoint::Endpoint,
    kv_events::{
        apply::{self, Admission, GroupsShown, WorkerIndexCounters, WorkerIndexState},
        MemberEnroll,
    },
    metrics::writers::Metrics,
};
use tracing::{debug, error, info, warn};

use super::{
    admission::{self, RankTarget, WorkerStreamState},
    port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
    recovery::GAP_CLEAR_THRESHOLD,
    KvBlockSize, KvEventMonitor,
};
use crate::policies::kv_index::index_backend::{KvIndex, WorkerBlocks};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RowId(u64);

enum EngineRow {
    Pending(u64, Vec<(String, i32)>),
    Open(RowId),
}

struct Row {
    index: Arc<KvIndex>,
    worker_id: u32,
    worker_url: String,
    engine_key: Option<String>,
    model_id: String,
    state: Mutex<WorkerStreamState>,
    shown: Mutex<(HashMap<i32, GroupsShown>, std::collections::HashSet<i32>)>,
    refused_members: Mutex<Vec<String>>,
}

const CLEAR: [KvCacheEvent; 1] = [KvCacheEvent {
    event_id: 0,
    data: Some(kv_cache_event::Data::Cleared(
        common_proto::KvCacheCleared { ownership: None },
    )),
}];

fn accepted_clear(e: &KvCacheEvent) -> bool {
    let Some(kv_cache_event::Data::Cleared(c)) = &e.data else {
        return false;
    };
    GroupsShown::default().admit(None, None, false, None, c.ownership.as_deref()) == Admission::Main
}

pub(crate) struct IndexSink {
    rows: DashMap<RowId, Arc<Row>, FxBuildHasher>,
    engine_rows: Mutex<HashMap<String, EngineRow>>,
    next_row: AtomicU64,
    next_pending: AtomicU64,
    block_sizes: Arc<DashMap<String, KvBlockSize>>,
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
        if let Some((_, row)) = self.sink.rows.remove(&self.id) {
            self.sink
                .clear_engine_row(row.engine_key.as_deref(), self.id);
        }
    }
}

impl KvEventMonitor {
    #[cfg(test)]
    pub(super) fn learn_block_size(
        block_sizes: &DashMap<String, KvBlockSize>,
        model_id: &str,
        batch: &KvEventBatch,
    ) {
        let mut s = GroupsShown::default();
        Self::learn_with(block_sizes, model_id, &mut s, &batch.events, false);
    }

    fn learn_with(
        block_sizes: &DashMap<String, KvBlockSize>,
        model_id: &str,
        shown: &mut GroupsShown,
        events: &[KvCacheEvent],
        indexed: bool,
    ) {
        let mut max_w = None;
        for (i, seg) in events.split(|e| indexed && accepted_clear(e)).enumerate() {
            if indexed {
                let _ = (i > 0).then(|| shown.show_batch(&CLEAR));
                shown.show_batch(seg);
            }
            for e in seg {
                let Some(kv_cache_event::Data::Stored(s)) = &e.data else {
                    continue;
                };
                let kind = s.kv_cache_spec_kind.as_deref();
                if !apply::tokenful(s) || (!indexed && kind.is_none() && s.group_idx.is_some()) {
                    continue;
                }
                let adm = shown.admit(kind, s.group_idx, true, s.locality, s.ownership.as_deref());
                let main = adm == Admission::Main
                    || indexed && matches!(adm, Admission::MainSignal | Admission::MainAndGroup(_));
                if main && apply::stored_tier(s).is_some() {
                    max_w = max_w.max(apply::store_width(s).and_then(|w| usize::try_from(w).ok()));
                }
            }
        }
        if let Some(tokens) = max_w {
            if block_sizes
                .get(model_id)
                .is_some_and(|size| size.from_events && tokens <= size.tokens)
            {
                return;
            }
            let mut entry = block_sizes
                .entry(model_id.to_string())
                .or_insert(KvBlockSize {
                    tokens: 0,
                    from_events: false,
                });
            if entry.from_events && tokens <= entry.tokens {
                return;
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
    pub(super) fn new(block_sizes: Arc<DashMap<String, KvBlockSize>>) -> Self {
        Self {
            rows: DashMap::with_hasher(FxBuildHasher),
            engine_rows: Mutex::new(HashMap::new()),
            next_row: AtomicU64::new(0),
            next_pending: AtomicU64::new(0),
            block_sizes,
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
    ) -> Option<Vec<(String, i32)>> {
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

    pub(super) fn open(
        self: &Arc<Self>,
        index: Arc<KvIndex>,
        model_id: &str,
        worker_url: &str,
        rank: Option<usize>,
        pending: Option<PendingEngine>,
    ) -> Result<OpenRow, WorkerIdExhausted> {
        debug_assert!(pending.as_ref().is_none_or(|p| Arc::ptr_eq(&p.sink, self)));
        let worker_id = match index.intern_worker(worker_url) {
            Ok(id) => id,
            Err(error) => {
                if let Some((engine, id)) = pending.and_then(PendingEngine::take) {
                    for (url, _) in self.take_pending(&engine, id, None).into_iter().flatten() {
                        warn!(worker_url = %Endpoint::redacted_str(&url), engine = %Endpoint::redacted_str(&engine), %error, "Dropping queued KV-event member: carrier intern failed");
                        Metrics::record_kv_event_subscription_failure(&url, "intern_failed");
                    }
                }
                return Err(error);
            }
        };
        let mut state = WorkerStreamState::of_rank(rank);
        if let Some(dp_rank) = state.rank.filter(|_| pending.is_some()) {
            state.targets = Some(HashMap::from([(
                dp_rank,
                RankTarget {
                    worker_id,
                    worker_url: worker_url.to_string(),
                    index: WorkerIndexState::default(),
                },
            )]));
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
            shown: Mutex::default(),
            refused_members: Mutex::new(Vec::new()),
        });
        let mut replaced = Vec::new();
        if let (Some(engine_key), Some(pending_id)) = (row.engine_key.as_deref(), pending_id) {
            // Hold row.state across publishing Open(id) so a concurrent remove_member waits.
            let mut state = row.state.lock();
            self.rows.insert(id, Arc::clone(&row));
            if let Some(members) = self.take_pending(engine_key, pending_id, Some(id)) {
                for (url, member_rank) in members {
                    let (outcome, old) = Self::attach_target(&row, &mut state, &url, member_rank);
                    if outcome == MemberEnroll::Full {
                        row.refused_members.lock().push(url);
                    }
                    if let Some(old) = old {
                        replaced.push(old);
                    }
                }
            } else {
                state.targets = None;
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
            Self::purge_worker(&row.index, old.worker_id, &old.worker_url, old.index);
        }
        Ok(OpenRow {
            sink: Arc::clone(self),
            id,
        })
    }

    fn attach_target(
        row: &Row,
        state: &mut WorkerStreamState,
        worker_url: &str,
        dp_rank: i32,
    ) -> (MemberEnroll, Option<RankTarget>) {
        let Some(targets) = &mut state.targets else {
            return (MemberEnroll::Unavailable, None);
        };
        if targets
            .get(&dp_rank)
            .is_some_and(|e| e.worker_url == worker_url)
        {
            return (MemberEnroll::Attached, None);
        }
        let Ok(worker_id) = row.index.intern_worker(worker_url).inspect_err(|error| {
            error!(worker_url = %Endpoint::redacted_str(worker_url), %error, "Failed to intern KV-event member");
            Metrics::record_kv_event_subscription_failure(worker_url, "intern_failed");
        }) else {
            return (MemberEnroll::Full, None);
        };
        let seen = state.ranks.contains_key(&dp_rank);
        let old = targets.insert(
            dp_rank,
            RankTarget {
                worker_id,
                worker_url: worker_url.to_string(),
                index: WorkerIndexState::default(),
            },
        );
        let (shown, live) = &mut *row.shown.lock();
        shown.remove(&dp_rank);
        live.remove(&dp_rank);
        let outcome = if seen {
            MemberEnroll::Resync
        } else {
            MemberEnroll::Attached
        };
        (outcome, old)
    }

    pub(super) fn enroll_member_checked(
        &self,
        engine_key: &str,
        worker_url: &str,
        rank: Option<usize>,
    ) -> MemberEnroll {
        let Some(dp_rank) = rank.and_then(|r| u16::try_from(r).ok()).map(i32::from) else {
            warn!(worker_url = %Endpoint::redacted_str(worker_url), ?rank, "Ignoring KV-event member: missing or out-of-range DP rank");
            return MemberEnroll::Unavailable;
        };
        let open_id = match self.engine_rows.lock().get_mut(engine_key) {
            Some(EngineRow::Pending(_, members)) => {
                if !members.iter().any(|(url, _)| url == worker_url) {
                    members.push((worker_url.to_string(), dp_rank));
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
            Self::attach_target(&row, &mut row.state.lock(), worker_url, dp_rank);
        if matches!(outcome, MemberEnroll::Attached | MemberEnroll::Resync) {
            row.refused_members.lock().retain(|u| u != worker_url);
        }
        if let Some(old) = replaced {
            Self::purge_worker(&row.index, old.worker_id, &old.worker_url, old.index);
        }
        outcome
    }

    /// Returns `true` if batches for this rank already arrived on the open stream before it joined.
    #[cfg(test)]
    pub(super) fn enroll_member(
        &self,
        engine_key: &str,
        worker_url: &str,
        rank: Option<usize>,
    ) -> bool {
        self.enroll_member_checked(engine_key, worker_url, rank) == MemberEnroll::Resync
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
                members.retain(|(url, _)| url != worker_url);
                return 0;
            }
            Some(EngineRow::Open(id)) => *id,
            None => return 0,
        };
        let Some(row) = self.row(open_id) else {
            return 0;
        };
        let removed = {
            let WorkerStreamState { ranks, targets, .. } = &mut *row.state.lock();
            targets.as_mut().and_then(|targets| {
                let rank = targets
                    .iter()
                    .find_map(|(&r, t)| (t.worker_url == worker_url).then_some(r))?;
                if let Some(cursor) = ranks.get_mut(&rank) {
                    cursor.clear_pending_replay();
                }
                let (shown, live) = &mut *row.shown.lock();
                shown.remove(&rank);
                live.remove(&rank);
                targets.remove(&rank)
            })
        };
        row.refused_members.lock().retain(|u| u != worker_url);
        if let Some(t) = removed {
            Self::purge_worker(&row.index, t.worker_id, &t.worker_url, t.index);
            return 1;
        }
        0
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

    #[cfg(test)]
    pub(super) fn shown_for(&self, id: RowId, key: i32) -> Option<GroupsShown> {
        self.row(id)?.shown.lock().0.get(&key).cloned()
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
        let (map, live) = &mut *row.shown.lock();
        let mut taken = false;
        let rank = batch.dp_rank.unwrap_or(0);
        let pre_clear = match &batch.snapshot {
            Some(c) => c.index == 0 || state.snapshot.is_none(),
            None if live.contains(&rank) => state.ranks.get(&rank).is_some_and(|c| {
                let l = c.resume_from();
                let g = c.pending_gap() > 0
                    && facts.sequence > l.saturating_add(GAP_CLEAR_THRESHOLD + 1);
                facts.sequence < l || (facts.sequence == l && facts.clears) || g
            }),
            None => false,
        };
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
        if taken {
            if pre_clear && batch.snapshot.is_some() {
                map.values_mut().for_each(|s| _ = s.show_batch(&CLEAR));
                live.clear();
            }
            let ok = state.rank.zip(batch.dp_rank).is_none_or(|(a, b)| a == b);
            let (fb, t) = (ok.then_some(-1), state.targets.as_ref());
            let key = t.map_or(fb, |t| t.contains_key(&rank).then_some(rank));
            let mut tmp = GroupsShown::default();
            let shown = key.map_or(&mut tmp, |k| map.entry(k).or_default());
            if key.is_some() && pre_clear && batch.snapshot.is_none() {
                shown.show_batch(&CLEAR);
                let _ = state.targets.is_none().then(|| live.clear());
            }
            live.insert(rank);
            let bs = &self.block_sizes;
            KvEventMonitor::learn_with(bs, &row.model_id, shown, &batch.events, key.is_some());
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
            row.state.lock().reconnected();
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
            row.shown.lock().1.clear();
            return;
        }
        KvEventMonitor::reset_worker(
            &row.index,
            row.worker_id,
            &mut state,
            &row.worker_url,
            reason,
        );
        let (map, live) = &mut *row.shown.lock();
        map.values_mut().for_each(|s| _ = s.show_batch(&CLEAR));
        live.clear();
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
        let _ = self.removed_count(id);
    }

    fn removed_count(&self, id: RowId) -> usize {
        let Some((_, row)) = self.rows.remove(&id) else {
            return 0;
        };
        self.clear_engine_row(row.engine_key.as_deref(), id);
        row.refused_members.lock().clear();
        let state = std::mem::take(&mut *row.state.lock());
        if let Some(targets) = state.targets {
            let count = targets.len();
            for t in targets.into_values() {
                Self::purge_worker(&row.index, t.worker_id, &t.worker_url, t.index);
            }
            count
        } else {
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
                from_events: false,
            });
        // Under the entry's lock, as the learn site writes it, so a size a stream learns
        // meanwhile is not overwritten on the gauge by the seed.
        Metrics::set_kv_block_size(model, known.tokens);
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/policies/kv_index/event_monitor/index_sink/tests.rs"]
mod tests;
